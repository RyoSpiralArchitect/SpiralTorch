//! Train and serve on the same first source column, without inserting a token or masking a rival.
use super::super::continuation::raw_score;
use super::*;
use crate::causal_lm::{
    context::AnswerCost,
    span_crossover::shifted,
    span_response_route::{
        projected_loss, CausalLmSpanResponseRouteAnswer, NativeCausalLmProjectedOnsetFit as Fit,
        NativeCausalLmSpanResponseRoute as Route,
    },
};

impl Route {
    pub(super) fn onset_eligible(
        &self,
        pre: &NativeCausalLmBoundRolePrefix,
        wire: &[usize],
        cmd: &SpanCommandDecision,
    ) -> CausalLmResult<bool> {
        let Some(scope) = self.field_tie() else {
            return Ok(false);
        };
        if !cmd.allow_role
            || scope.start(pre) == 0
            || !self
                .onset_endpoints()
                .is_some_and(|ends| cmd.command_id.is_some_and(|id| ends.contains(&id)))
        {
            return Ok(false);
        }
        let (head, _, _, p) = self.components();
        let (_, slot) = p.locate_with_declaration(
            pre.token_count(),
            wire,
            pre.query_keys(),
            head.query_span(p)?,
        );
        Ok(scope.matches(slot))
    }

    pub(super) fn onset_cursor(
        &self,
        pre: &NativeCausalLmBoundRolePrefix,
        wire: &[usize],
        h: usize,
        ticks: u16,
        id: &str,
    ) -> CausalLmResult<NativeCausalLmSpanQueryGenerator> {
        let mut q = self.query_generator(pre, wire, h)?;
        if ticks != 0
            && self.onset_eligible(
                pre,
                wire,
                q.command_decision().ok_or("missing onset command")?,
            )?
        {
            let Cursor::Located(g) = &mut q.cursor else {
                return Err("active onset missing its source cursor".into());
            };
            if !g.active_projected_onset()? {
                return Ok(q);
            }
            g.set_projected_onset_ticks(ticks)?;
            let mut digest = Sha256::new();
            digest.update(b"spiraltorch.projected_onset_cursor.v1\0");
            digest.update(q.policy_id.as_bytes());
            digest.update(id.as_bytes());
            q.policy_id = format!("sha256:{:x}", digest.finalize());
        }
        Ok(q)
    }

    pub fn projected_onset_generator(
        &self,
        pre: &NativeCausalLmBoundRolePrefix,
        wire: &[usize],
        horizon: usize,
        raw: &[u8],
        id: &str,
    ) -> CausalLmResult<NativeCausalLmSpanQueryGenerator> {
        let ticks = self.restore_onset(raw, id)?;
        self.onset_cursor(pre, wire, horizon, ticks, id)
    }

    /// The extra weight does not enter KV. With the same gold first token the entire later
    /// teacher path is unchanged, so only a selected, qualified source's first NLL is replaced.
    pub fn projected_onset_teacher(
        &self,
        pre: &NativeCausalLmBoundRolePrefix,
        wire: &[usize],
        targets: &[usize],
        raw: &[u8],
        id: &str,
    ) -> CausalLmResult<CausalLmSpanResponseRouteAnswer> {
        let ticks = self.restore_onset(raw, id)?;
        let mut a = self.teacher_answer(pre, wire, targets)?;
        if ticks != 0 && self.onset_eligible(pre, wire, &a.branches.command)? {
            let mut q = self.onset_cursor(pre, wire, 1, ticks, id)?;
            let (_, z) = q.step_with_logits()?.ok_or("missing first source row")?;
            let first = a
                .branches
                .role_nll
                .as_mut()
                .and_then(|v| v.first_mut())
                .ok_or("missing first source cost")?;
            *first = raw_score(z.data(), targets[0]).nll;
        }
        Ok(a)
    }
}

impl Fit {
    pub fn add_first(
        &mut self,
        pre: &NativeCausalLmBoundRolePrefix,
        wire: &[usize],
        target: usize,
    ) -> CausalLmResult<bool> {
        self.input_count(pre, wire.len())?;
        if target >= self.route.components().0.payload.runtime.vocabulary {
            return Err("onset target outside vocabulary".into());
        }
        let key = pre.physical_query_digest(wire);
        if self.cases.contains_key(&key) {
            return Err("repeated projected onset prompt".into());
        }
        let mut q = self.route.query_generator(pre, wire, 1)?;
        let eligible = self.route.onset_eligible(
            pre,
            wire,
            q.command_decision().ok_or("missing onset command")?,
        )? && match &q.cursor {
            Cursor::Located(g) => g.active_projected_onset()?,
            Cursor::Base(_) => false,
        };
        let costs = if eligible {
            let Cursor::Located(g) = &q.cursor else {
                return Err("missing eligible onset source".into());
            };
            let (mut row, _) = g.direct_gain_projection(0.)?;
            let z = row.logits.data_mut();
            if z.iter().any(|x| !x.is_finite()) {
                return Err("nonfinite projected onset row".into());
            }
            let original = row.columns.map(|(i, _)| z[i]);
            let mut out = Vec::with_capacity(self.grid.len());
            let mut first = None;
            let mut start = [0.; 2];
            for &t in &self.grid {
                let w = (row.weight + f64::from(t) / 1024.) * row.deployed;
                for ((i, mass), base) in row.columns.into_iter().zip(original) {
                    if mass != 0. {
                        z[i] = shifted(base, w, mass);
                    }
                }
                let mut cost = AnswerCost::default();
                let candidate = projected_terms(z, target)?;
                if t == 0 {
                    start = row.columns.map(|(i, _)| z[i]);
                }
                let changes = std::array::from_fn::<_, 2, _>(|j| {
                    let i = row.columns[j].0;
                    (i, start[j], z[i])
                });
                let parent = *first.get_or_insert(candidate);
                cost.add_token(1, projected_loss(z, target, &changes, parent, candidate));
                out.push(cost);
            }
            out
        } else {
            let (_, z) = q.step_with_logits()?.ok_or("missing first fallback row")?;
            let mut cost = AnswerCost::default();
            cost.add_token(1, projected_terms(z.data(), target)?);
            vec![cost; self.grid.len()]
        };
        self.cases.insert(key, (eligible, costs));
        Ok(eligible)
    }
}
