//! Score the two actual completions on each command; inputs and expert scope are frozen.
use super::*;
use crate::causal_lm::span_response_route::{
    CausalLmCompleteChoiceAnswer as Choice, CausalLmCompleteChoicePair as Pair,
    InstructionObservation as Obs, NativeCausalLmInstructionPairFit as Fit,
};

impl Fit {
    /// Admission charges all four teacher histories before a client copies token IDs.
    pub fn choice_input_counts(
        &self,
        pre: &NativeCausalLmBoundRolePrefix,
        tail: usize,
        a: usize,
        b: usize,
        correct: [usize; 2],
    ) -> CausalLmResult<()> {
        if correct.iter().any(|i| *i > 1) {
            return Err("complete-choice indices must be 0 or 1".into());
        }
        if !self.cases.is_empty() && self.concordant_choices.is_none() {
            return Err("cannot mix absolute-answer and complete-choice supervision".into());
        }
        let n = tail
            .checked_add(1)
            .ok_or("instruction pair length overflow")?;
        let mut decisions = self.decisions;
        for (i, k) in [a, b, a, b].into_iter().enumerate() {
            learning::admit_counts(
                &self.head,
                pre,
                self.policy,
                n,
                k,
                4 * self.cases.len() + i,
                decisions,
            )?;
            decisions = decisions
                .checked_add(k)
                .ok_or("complete-choice budget overflow")?;
        }
        Ok(())
    }

    /// Each command can prefer either candidate, including the same one as its twin.
    /// Only distinct, delimiter-terminated alternatives are comparable as complete events.
    pub fn add_choice_pair(
        &mut self,
        pre: &NativeCausalLmBoundRolePrefix,
        tail: &[usize],
        a: &[usize],
        b: &[usize],
        correct: [usize; 2],
    ) -> CausalLmResult<Pair> {
        self.choice_input_counts(pre, tail.len(), a.len(), b.len(), correct)?;
        let delimiter = self.head.query_span(self.policy)?.delimiter;
        if a == b || a.last() != Some(&delimiter) || b.last() != Some(&delimiter) {
            return Err("complete choices require two distinct terminated answers".into());
        }
        let ends = self.axis.ends;
        let mut wire = Vec::with_capacity(1 + tail.len());
        wire.push(ends[0]);
        wire.extend_from_slice(tail);
        let digest = pre.physical_query_digest(&wire);
        if self.cases.contains_key(&digest) {
            return Err("duplicate physical instruction pair".into());
        }
        for id in ends {
            wire[0] = id;
            for answer in [a, b] {
                learning::check_ids(&self.head, self.policy, &wire, answer)?;
            }
        }
        let alignments = self.axis.endpoints;
        let mut collect = |i: usize| -> CausalLmResult<(Choice, Obs)> {
            wire[0] = ends[i];
            let c = Choice::from_candidates(
                [
                    self.instruction_teacher(pre, &wire, a)?,
                    self.instruction_teacher(pre, &wire, b)?,
                ],
                correct[i],
            )?;
            let d = &c.candidates[0].branches.command;
            let x = Obs {
                score: d.score.ok_or("missing choice command score")?,
                cut: f64::from(d.threshold_ticks.unwrap_or(0)) / TICK_SCALE,
                alignment: alignments[i],
                ordinary: c.conditional_nll.ordinary,
                source: c.conditional_nll.source,
                response: c.conditional_nll.response,
            };
            Ok((c, x))
        };
        let (first, x) = collect(0)?;
        let (second, y) = collect(1)?;
        self.cases.insert(digest, [x, y]);
        self.decisions += 2 * (a.len() + b.len());
        *self.concordant_choices.get_or_insert(0) += usize::from(correct[0] == correct[1]);
        Ok(Pair {
            first,
            second,
            alignments,
        })
    }
}
