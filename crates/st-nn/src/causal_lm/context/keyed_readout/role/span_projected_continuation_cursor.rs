//! Gold is consumed only after measuring the same physical history as the deployed greedy cursor.
use super::super::continuation::raw_score;
use super::*;
use crate::causal_lm::{
    span_response_route::{
        CausalLmProjectedContinuationMode as Mode, CausalLmProjectedContinuationTrace as Trace,
        ContinuationBasis, ContinuationKnob, NativeCausalLmProjectedContinuationFit as Fit,
        NativeCausalLmSpanResponseRoute as Route, ProgressPartition, StopRecipe,
    },
    sum::Sum,
};

impl Route {
    pub fn projected_continuation_generator(
        &self,
        pre: &NativeCausalLmBoundRolePrefix,
        wire: &[usize],
        h: usize,
        raw: &[u8],
        id: &str,
    ) -> CausalLmResult<NativeCausalLmSpanQueryGenerator> {
        let p = self.restore_continuation(raw, id)?;
        let mut q = self.stop_cursor(pre, wire, h, &p.parent, &p.stop_id)?;
        if p.ticks != 0 && self.stop_eligible(pre, wire, &q)? {
            let Cursor::Located(g) = &mut q.cursor else {
                return Err("missing projected continuation source".into());
            };
            g.set_continuation(ContinuationKnob {
                mode: p.mode,
                ticks: p.ticks,
                delimiter: q.eos,
            })?;
            let mut digest = Sha256::new();
            digest.update(b"spiraltorch.projected_continuation_cursor.v1\0");
            digest.update(q.policy_id.as_bytes());
            digest.update(id.as_bytes());
            q.policy_id = format!("sha256:{:x}", digest.finalize());
        }
        Ok(q)
    }

    fn walk_continuation_parent(
        &self,
        pre: &NativeCausalLmBoundRolePrefix,
        wire: &[usize],
        targets: &[usize],
        stop: &StopRecipe,
        id: &str,
        mut visit: impl FnMut(Tensor, ContinuationBasis, usize, usize) -> CausalLmResult<()>,
    ) -> CausalLmResult<(bool, usize)> {
        self.teacher_counts(pre, wire.len(), targets.len())?;
        let (head, _, _, policy) = self.components();
        learning::check_ids(head, policy, wire, targets)?;
        let mut q = self.stop_cursor(pre, wire, targets.len(), stop, id)?;
        let eligible = self.stop_eligible(pre, wire, &q)?;
        for &target in targets {
            let (z, b) = match &mut q.cursor {
                Cursor::Located(g) => g.continuation_teacher_row(target, eligible)?,
                Cursor::Base(b) => (b.teacher_row(target)?, ContinuationBasis::default()),
            };
            visit(z, b, target, q.eos)?;
        }
        Ok((eligible, q.eos))
    }
    pub fn projected_continuation_teacher(
        &self,
        pre: &NativeCausalLmBoundRolePrefix,
        wire: &[usize],
        targets: &[usize],
        raw: &[u8],
        id: &str,
    ) -> CausalLmResult<Trace> {
        let p = self.restore_continuation(raw, id)?;
        let (mut next_columns, mut parent_nll, mut nll) = (Vec::new(), Vec::new(), Vec::new());
        let (eligible, delimiter) = self.walk_continuation_parent(
            pre,
            wire,
            targets,
            &p.parent,
            &p.stop_id,
            |mut row, b, t, d| {
                let z = row.data_mut();
                if z.iter().any(|x| !x.is_finite()) {
                    return Err("nonfinite projected continuation parent".into());
                }
                let cost = raw_score(z, t).nll;
                parent_nll.push(cost);
                let columns: Vec<_> = b.columns().collect();
                nll.push(if columns.is_empty() || p.ticks == 0 {
                    cost
                } else {
                    b.apply(
                        z,
                        ContinuationKnob {
                            mode: p.mode,
                            ticks: p.ticks,
                            delimiter: d,
                        },
                        1.,
                    )?;
                    raw_score(z, t).nll
                });
                next_columns.push(columns);
                Ok(())
            },
        )?;
        Ok(Trace {
            schema: "spiraltorch.projected_addressed_continuation_teacher.v1",
            mode: p.mode,
            eligible,
            delimiter,
            next_columns,
            parent_nll,
            nll,
        })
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
            return Err("repeated projected continuation prompt".into());
        }
        let mut totals = [
            vec![Sum::default(); self.grid.len()],
            vec![Sum::default(); self.grid.len()],
        ];
        let mut moving = 0;
        self.route.walk_continuation_parent(
            pre,
            wire,
            targets,
            &self.parent,
            &self.stop_id,
            |z, b, t, d| {
                let row = z.data();
                if row.iter().any(|x| !x.is_finite()) {
                    return Err("nonfinite continuation training row".into());
                }
                let cost = raw_score(row, t).nll;
                let active = b.columns().next().is_some();
                moving += usize::from(active);
                for mode in Mode::ALL {
                    let part = (active && self.grid.len() > 1)
                        .then(|| ProgressPartition::capture(row, t, d, b, mode, cost))
                        .transpose()?;
                    for (&ticks, total) in self.grid.iter().zip(&mut totals[mode.index()]) {
                        let loss = match &part {
                            Some(p) if ticks != 0 => p.nll(ticks)?,
                            _ => cost,
                        };
                        if !loss.is_finite() {
                            return Err("nonfinite continuation loss".into());
                        }
                        total.add(loss);
                    }
                }
                Ok(())
            },
        )?;
        self.cases.insert(
            key,
            totals.map(|v| {
                v.into_iter()
                    .map(|s| s.mean(targets.len() as u64))
                    .collect()
            }),
        );
        self.decisions += targets.len();
        self.moving += moving;
        Ok(moving)
    }
}
