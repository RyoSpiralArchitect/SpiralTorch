//! The two losses are collected on the same record, under a fixed predecessor gate.
use super::*;
use crate::causal_lm::span_response_route::{
    CausalLmInstructionPairAnswer, CausalLmSpanResponseRouteAnswer as Answer,
    InstructionObservation as Obs, NativeCausalLmInstructionPairFit as Fit,
};
impl Fit {
    pub(super) fn instruction_teacher(
        &self,
        pre: &NativeCausalLmBoundRolePrefix,
        wire: &[usize],
        targets: &[usize],
    ) -> CausalLmResult<(Answer, bool)> {
        // Each candidate starts on the same frozen prompt; a rival never continues the gold history.
        let (answer, values) = self.head.score_frozen_answer(
            &self.parent,
            self.policy,
            Some(&self.response),
            pre,
            wire,
            targets,
            self.field_tie.as_ref().map_or(0, |s| s.start(pre)),
        )?;
        if answer.branches.command.score.is_none()
            || answer.branches.command.command_id != wire.first().copied()
        {
            return Err(
                "instruction pair requires a scored command bound to its physical query".into(),
            );
        }
        Ok((
            answer,
            self.field_tie.as_ref().is_none_or(|s| s.matches(values)),
        ))
    }
    pub fn input_counts(
        &self,
        pre: &NativeCausalLmBoundRolePrefix,
        tail: usize,
        first: usize,
        second: usize,
    ) -> CausalLmResult<()> {
        let n = tail
            .checked_add(1)
            .ok_or("instruction pair length overflow")?;
        if self.concordant_choices.is_some() {
            return Err("cannot mix absolute-answer and complete-choice supervision".into());
        }
        let count = 2 * self.cases.len();
        learning::admit_counts(
            &self.head,
            pre,
            self.policy,
            n,
            first,
            count,
            self.decisions,
        )?;
        learning::admit_counts(
            &self.head,
            pre,
            self.policy,
            n,
            second,
            count + 1,
            self.decisions + first,
        )
    }
    pub fn add_pair(
        &mut self,
        pre: &NativeCausalLmBoundRolePrefix,
        tail: &[usize],
        first: &[usize],
        second: &[usize],
    ) -> CausalLmResult<CausalLmInstructionPairAnswer> {
        self.input_counts(pre, tail.len(), first.len(), second.len())?;
        let [a, b] = self.axis.ends;
        let mut wire = Vec::with_capacity(1 + tail.len());
        wire.push(a);
        wire.extend_from_slice(tail);
        let digest = pre.physical_query_digest(&wire);
        if self.cases.contains_key(&digest) {
            return Err("duplicate physical instruction pair".into());
        }
        learning::check_ids(&self.head, self.policy, &wire, first)?;
        wire[0] = b;
        learning::check_ids(&self.head, self.policy, &wire, second)?;
        let mut collect = |end, id, target: &[usize]| -> CausalLmResult<(Answer, Obs, bool)> {
            wire[0] = id;
            let (
                Answer {
                    branches,
                    response_nll,
                },
                eligible,
            ) = self.instruction_teacher(pre, &wire, target)?;
            let s = branches
                .command
                .score
                .ok_or("instruction command was not scored")?;
            let o = Obs {
                score: s,
                cut: f64::from(branches.command.threshold_ticks.unwrap_or(0)) / TICK_SCALE,
                alignment: if eligible {
                    self.axis.endpoints[end]
                } else {
                    0.
                },
                ordinary: mean(&branches.base_nll),
                source: mean(
                    branches
                        .role_nll
                        .as_deref()
                        .ok_or("missing source teacher")?,
                ),
                response: mean(response_nll.as_deref().ok_or("missing response teacher")?),
            };
            Ok((
                Answer {
                    branches,
                    response_nll,
                },
                o,
                eligible,
            ))
        };
        let (first_answer, x, e) = collect(0, a, first)?;
        let (second_answer, y, f) = collect(1, b, second)?;
        if e != f {
            return Err("instruction pair changed its declared grade condition".into());
        }
        let alignments = [x.alignment, y.alignment];
        self.cases.insert(digest, [x, y]);
        self.tie_pairs += usize::from(self.field_tie.is_some() && e);
        self.decisions += first.len() + second.len();
        Ok(CausalLmInstructionPairAnswer {
            first: first_answer,
            second: second_answer,
            alignments,
        })
    }
}
