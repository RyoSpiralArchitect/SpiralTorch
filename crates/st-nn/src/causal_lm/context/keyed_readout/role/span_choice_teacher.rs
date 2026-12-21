//! Share only the physical history that the competing completed answers actually have in common.
use super::*;
use crate::causal_lm::span_response_route::{
    ChoiceToken, ChoiceTrace, NativeCausalLmInstructionPairFit as Fit,
};

impl ChoiceToken {
    pub(crate) fn from_row<const N: usize>(
        row: &[f32],
        ids: [usize; N],
    ) -> CausalLmResult<[Self; N]> {
        let score = checked_score(row, ids)?;
        Ok(ids.map(|id| Self {
            target: row[id],
            max: row[score.top],
            centered_log_partition: score.centered_log_partition,
        }))
    }
}

fn observe<const N: usize>(
    r: &FrozenResponse,
    ids: [usize; N],
    hidden: &Tensor,
    mut base: Tensor,
    role: Tensor,
) -> CausalLmResult<[[ChoiceToken; 3]; N]> {
    let b = ChoiceToken::from_row(base.data(), ids)?;
    let z = ChoiceToken::from_row(role.data(), ids)?;
    r.apply(hidden.data(), base.data_mut())?;
    let e = ChoiceToken::from_row(base.data(), ids)?;
    Ok(std::array::from_fn(|i| [b[i], z[i], e[i]]))
}

fn one(
    cursor: &mut NativeCausalLmBoundRoleGenerator,
    r: &FrozenResponse,
    id: usize,
) -> CausalLmResult<[ChoiceToken; 3]> {
    Ok(cursor.observe_route_teacher(id, |h, b, z| observe(r, [id], h, b, z))?[0])
}

impl Fit {
    fn choice_cursor(
        &self,
        pre: &NativeCausalLmBoundRolePrefix,
        wire: &[usize],
        horizon: usize,
    ) -> CausalLmResult<(NativeCausalLmBoundRoleGenerator, SpanCommandDecision, bool)> {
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
        let Cursor::Located(cursor) = self.head.start_observed_query_from(
            &pre.cache,
            Some(pre),
            &mut obs,
            wire,
            horizon,
            span,
            offset,
        )?
        else {
            return Err("scored choice lost its declared source location".into());
        };
        Ok((cursor, command, eligible))
    }

    // The independent path never retains a second KV frontier.
    pub(super) fn choice_teacher(
        &self,
        pre: &NativeCausalLmBoundRolePrefix,
        wire: &[usize],
        targets: &[usize],
    ) -> CausalLmResult<(ChoiceTrace, bool)> {
        let (mut cursor, command, eligible) = self.choice_cursor(pre, wire, targets.len())?;
        let mut rows = Vec::with_capacity(targets.len());
        for &id in targets {
            rows.push(one(&mut cursor, &self.response, id)?);
        }
        Ok((ChoiceTrace { command, rows }, eligible))
    }

    // IDs, termination, the four logical teacher budgets and the two-frontier cap are
    // checked by the caller before either command is evaluated.
    pub(super) fn shared_choice_teacher(
        &self,
        pre: &NativeCausalLmBoundRolePrefix,
        wire: &[usize],
        a: &[usize],
        b: &[usize],
        split: usize,
    ) -> CausalLmResult<([ChoiceTrace; 2], bool)> {
        let (mut left, command, eligible) = self.choice_cursor(pre, wire, a.len().max(b.len()))?;
        let (mut x, mut y) = (Vec::with_capacity(a.len()), Vec::with_capacity(b.len()));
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
        Ok((
            [
                ChoiceTrace {
                    command: command.clone(),
                    rows: x,
                },
                ChoiceTrace { command, rows: y },
            ],
            eligible,
        ))
    }
}
