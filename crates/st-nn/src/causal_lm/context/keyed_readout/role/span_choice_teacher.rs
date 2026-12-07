//! Share only the physical history that the competing completed answers actually have in common.
use super::*;
use crate::causal_lm::span_response_route::NativeCausalLmInstructionPairFit as Fit;

struct Trace {
    base: Vec<f64>,
    role: Vec<f64>,
    response: Vec<f64>,
}
impl Trace {
    fn new(k: usize) -> Self {
        Self {
            base: Vec::with_capacity(k),
            role: Vec::with_capacity(k),
            response: Vec::with_capacity(k),
        }
    }
    fn push(&mut self, [b, r, e]: [f64; 3]) {
        self.base.push(b);
        self.role.push(r);
        self.response.push(e);
    }
    fn finish(self, command: SpanCommandDecision) -> RouteAnswer {
        RouteAnswer {
            branches: CausalLmSpanCommandRiskAnswer {
                command,
                base_nll: self.base,
                role_nll: Some(self.role),
            },
            response_nll: Some(self.response),
        }
    }
}

fn observe<const N: usize>(
    r: &FrozenResponse,
    ids: [usize; N],
    hidden: &Tensor,
    mut base: Tensor,
    role: Tensor,
) -> CausalLmResult<[[f64; 3]; N]> {
    let b = losses(&base, ids)?;
    let z = losses(&role, ids)?;
    r.apply(hidden.data(), base.data_mut())?;
    let e = losses(&base, ids)?;
    Ok(std::array::from_fn(|i| [b[i], z[i], e[i]]))
}

fn one(
    cursor: &mut NativeCausalLmBoundRoleGenerator,
    r: &FrozenResponse,
    id: usize,
) -> CausalLmResult<[f64; 3]> {
    Ok(cursor.observe_route_teacher(id, |h, b, z| observe(r, [id], h, b, z))?[0])
}

impl Fit {
    // IDs, termination, the four logical teacher budgets and the two-frontier cap are checked
    // by the caller before either command is evaluated. No records are inserted by this helper.
    pub(super) fn shared_choice_teacher(
        &self,
        pre: &NativeCausalLmBoundRolePrefix,
        wire: &[usize],
        a: &[usize],
        b: &[usize],
    ) -> CausalLmResult<([RouteAnswer; 2], bool)> {
        let span = self.head.query_span(self.policy)?;
        let (mut obs, slot, command) =
            self.head
                .frozen_command(&self.parent, self.policy, pre, wire, span)?;
        if command.score.is_none() || command.command_id != wire.first().copied() {
            return Err(
                "instruction pair requires a scored command bound to its physical query".into(),
            );
        }
        let eligible = self.field_tie.as_ref().is_none_or(|s| s.matches(slot));
        let offset = self.field_tie.as_ref().map_or(0, |s| s.start(pre));
        let Cursor::Located(mut left) = self.head.start_observed_query_from(
            &pre.cache,
            Some(pre),
            &mut obs,
            wire,
            a.len().max(b.len()),
            span,
            offset,
        )?
        else {
            return Err("scored choice lost its declared source location".into());
        };
        // Distinct delimiter-terminated answers with no internal delimiter must diverge
        // before either ends, even when one lexical answer is a prefix of the other.
        let split = a
            .iter()
            .zip(b)
            .position(|(x, y)| x != y)
            .ok_or("complete choices must diverge")?;
        let (mut x, mut y) = (Trace::new(a.len()), Trace::new(b.len()));
        for &id in &a[..split] {
            let v = one(&mut left, &self.response, id)?;
            x.push(v);
            y.push(v);
        }
        let fork = [a[split], b[split]];
        let ([x0, y0], mut right) = left.split_route_teacher(fork, |h, base, role| {
            observe(&self.response, fork, h, base, role)
        })?;
        x.push(x0);
        y.push(y0);
        for &id in &a[split + 1..] {
            x.push(one(&mut left, &self.response, id)?);
        }
        drop(left);
        for &id in &b[split + 1..] {
            y.push(one(&mut right, &self.response, id)?);
        }
        Ok(([x.finish(command.clone()), y.finish(command)], eligible))
    }
}
