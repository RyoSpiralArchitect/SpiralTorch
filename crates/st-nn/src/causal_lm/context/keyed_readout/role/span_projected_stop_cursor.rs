//! Compare the endpoint on a single physical teacher trajectory; serving only ever sees its own IDs.
use super::*;
use crate::causal_lm::{
    context::AnswerCost,
    span_crossover::shifted,
    span_response_route::{
        projected_loss, CausalLmProjectedStopTrace as Trace, NativeCausalLmProjectedStopFit as Fit,
        NativeCausalLmSpanResponseRoute as Route,
    },
};

impl Route {
    pub(super) fn stop_eligible(
        &self,
        pre: &NativeCausalLmBoundRolePrefix,
        wire: &[usize],
        q: &NativeCausalLmSpanQueryGenerator,
    ) -> CausalLmResult<bool> {
        if !self.onset_eligible(
            pre,
            wire,
            q.command_decision().ok_or("missing stop command")?,
        )? {
            return Ok(false);
        }
        match &q.cursor {
            Cursor::Located(g) => g.active_projected_onset(),
            Cursor::Base(_) => Ok(false),
        }
    }
    pub fn projected_stop_generator(
        &self,
        pre: &NativeCausalLmBoundRolePrefix,
        wire: &[usize],
        h: usize,
        raw: &[u8],
        id: &str,
    ) -> CausalLmResult<NativeCausalLmSpanQueryGenerator> {
        let p = self.restore_stop(raw, id)?;
        self.stop_cursor(pre, wire, h, &p, id)
    }

    pub(super) fn stop_cursor(
        &self,
        pre: &NativeCausalLmBoundRolePrefix,
        wire: &[usize],
        h: usize,
        p: &crate::causal_lm::span_response_route::StopRecipe,
        id: &str,
    ) -> CausalLmResult<NativeCausalLmSpanQueryGenerator> {
        let mut q = self.onset_cursor(pre, wire, h, p.onset_ticks, &p.onset)?;
        if p.stop_ticks != 0 && self.stop_eligible(pre, wire, &q)? {
            let Cursor::Located(g) = &mut q.cursor else {
                return Err("missing projected stop source".into());
            };
            g.set_projected_stop_ticks(p.stop_ticks)?;
            let mut digest = Sha256::new();
            digest.update(b"spiraltorch.projected_stop_cursor.v1\0");
            digest.update(q.policy_id.as_bytes());
            digest.update(id.as_bytes());
            q.policy_id = format!("sha256:{:x}", digest.finalize());
        }
        Ok(q)
    }

    pub fn projected_stop_teacher(
        &self,
        pre: &NativeCausalLmBoundRolePrefix,
        wire: &[usize],
        targets: &[usize],
        raw: &[u8],
        id: &str,
    ) -> CausalLmResult<Trace> {
        let p = self.restore_stop(raw, id)?;
        Ok(self
            .stop_rows(
                pre,
                wire,
                targets,
                p.onset_ticks,
                &p.onset,
                &[0, p.stop_ticks],
            )?
            .0)
    }

    fn stop_rows(
        &self,
        pre: &NativeCausalLmBoundRolePrefix,
        wire: &[usize],
        targets: &[usize],
        onset: u16,
        pin: &str,
        grid: &[u16],
    ) -> CausalLmResult<(Trace, Vec<AnswerCost>)> {
        self.teacher_counts(pre, wire.len(), targets.len())?;
        let (head, _, _, policy) = self.components();
        learning::check_ids(head, policy, wire, targets)?;
        let delimiter = head.query_span(policy)?.delimiter;
        let mut q = self.onset_cursor(pre, wire, targets.len(), onset, pin)?;
        let eligible = self.stop_eligible(pre, wire, &q)?;
        let mut sums = vec![AnswerCost::default(); grid.len()];
        let mut out = Trace {
            schema: "spiraltorch.projected_addressed_stop_teacher.v1",
            eligible,
            delimiter,
            end_mass: Vec::new(),
            parent_nll: Vec::new(),
            nll: Vec::new(),
        };
        for &target in targets {
            let (mut row, mass) = match &mut q.cursor {
                Cursor::Located(g) => g.endpoint_teacher_row(target, eligible)?,
                Cursor::Base(b) => (b.teacher_row(target)?, 0.),
            };
            let z = row.data_mut();
            if z.iter().any(|v| !v.is_finite()) {
                return Err("nonfinite projected stop row".into());
            }
            let base = z[delimiter];
            let cost = projected_terms(z, target)?;
            let mut candidate = cost;
            for (&ticks, total) in grid.iter().zip(&mut sums) {
                candidate = if mass == 0. || ticks == 0 {
                    cost
                } else {
                    z[delimiter] = shifted(base, f64::from(ticks) / 1024., mass);
                    projected_terms(z, target)?
                };
                total.add_token(
                    targets.len(),
                    projected_loss(
                        z,
                        target,
                        &[(delimiter, base, z[delimiter])],
                        cost,
                        candidate,
                    ),
                );
            }
            out.end_mass.push(mass);
            out.parent_nll.push((cost[0] + cost[1]) + cost[2]);
            out.nll.push((candidate[0] + candidate[1]) + candidate[2]);
        }
        Ok((out, sums))
    }
}

impl Fit {
    pub fn add_answer(
        &mut self,
        pre: &NativeCausalLmBoundRolePrefix,
        wire: &[usize],
        targets: &[usize],
    ) -> CausalLmResult<usize> {
        self.input_counts(pre, wire.len(), targets.len())?;
        let key = pre.physical_query_digest(wire);
        if self.cases.contains_key(&key) {
            return Err("repeated projected stop prompt".into());
        }
        let (trace, costs) = self.route.stop_rows(
            pre,
            wire,
            targets,
            self.onset_ticks,
            &self.onset_id,
            &self.grid,
        )?;
        let active = trace.end_mass.iter().filter(|&&m| m > 0.).count();
        self.cases.insert(key, costs);
        self.decisions += targets.len();
        self.endpoint_positions += active;
        Ok(active)
    }
}
