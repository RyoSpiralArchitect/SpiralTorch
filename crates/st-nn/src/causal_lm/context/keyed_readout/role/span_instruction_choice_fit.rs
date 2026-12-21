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

    fn choice_frontier_bound(
        &self,
        pre: &NativeCausalLmBoundRolePrefix,
        tail: usize,
        a: usize,
        b: usize,
    ) -> CausalLmResult<usize> {
        let n = tail
            .checked_add(1)
            .ok_or("instruction pair length overflow")?;
        pre.query_words(n, a)?
            .checked_add(pre.query_words(n, b)?)
            .ok_or_else(|| "choice cache bound overflow".into())
    }

    /// Persistent cache words for two candidate frontiers. The two commands still run in sequence.
    pub fn choice_pair_cache_values(
        &self,
        pre: &NativeCausalLmBoundRolePrefix,
        tail: usize,
        a: usize,
        b: usize,
    ) -> CausalLmResult<usize> {
        self.choice_input_counts(pre, tail, a, b, [0, 0])?;
        self.choice_frontier_bound(pre, tail, a, b)
    }

    pub fn shared_choice_input_counts(
        &self,
        pre: &NativeCausalLmBoundRolePrefix,
        tail: usize,
        a: usize,
        b: usize,
        correct: [usize; 2],
        cap: usize,
    ) -> CausalLmResult<()> {
        self.choice_input_counts(pre, tail, a, b, correct)?;
        if self.choice_frontier_bound(pre, tail, a, b)? > cap {
            return Err("shared choice exceeds two-frontier cache budget".into());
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
        self.collect_choices(pre, tail, a, b, correct, false)
    }

    /// Same learning rule and logical budgets as add_choice_pair; fork only the gold histories.
    pub fn add_shared_choice_pair(
        &mut self,
        pre: &NativeCausalLmBoundRolePrefix,
        tail: &[usize],
        a: &[usize],
        b: &[usize],
        correct: [usize; 2],
        max_pair_cache_values: usize,
    ) -> CausalLmResult<Pair> {
        self.shared_choice_input_counts(
            pre,
            tail.len(),
            a.len(),
            b.len(),
            correct,
            max_pair_cache_values,
        )?;
        self.collect_choices(pre, tail, a, b, correct, true)
    }

    fn collect_choices(
        &mut self,
        pre: &NativeCausalLmBoundRolePrefix,
        tail: &[usize],
        a: &[usize],
        b: &[usize],
        correct: [usize; 2],
        shared: bool,
    ) -> CausalLmResult<Pair> {
        let delimiter = self.head.query_span(self.policy)?.delimiter;
        if a.last() != Some(&delimiter) || b.last() != Some(&delimiter) {
            return Err("complete choices require two distinct terminated answers".into());
        }
        // With no internal delimiter, even a lexical prefix must fork by its terminator.
        let split = a
            .iter()
            .zip(b)
            .position(|(x, y)| x != y)
            .ok_or("complete choices must diverge")?;
        let ends = self.axis.ends;
        let mut wire = Vec::with_capacity(1 + tail.len());
        wire.push(ends[0]);
        wire.extend_from_slice(tail);
        let digest = pre.instruction_pair_digest(ends, tail);
        if self.cases.contains_key(&digest) {
            return Err("duplicate physical instruction pair".into());
        }
        for id in ends {
            wire[0] = id;
            for answer in [a, b] {
                learning::check_ids(&self.head, self.policy, &wire, answer)?;
            }
        }
        let mut collect = |i: usize| -> CausalLmResult<(Choice, Obs, bool)> {
            wire[0] = ends[i];
            let (traces, eligible) = if shared {
                self.shared_choice_teacher(pre, &wire, a, b, split)?
            } else {
                let (left, eligible) = self.choice_teacher(pre, &wire, a)?;
                let (right, other) = self.choice_teacher(pre, &wire, b)?;
                if eligible != other {
                    return Err("grade condition depends on the answer".into());
                }
                ([left, right], eligible)
            };
            let c = Choice::from_traces(traces, split, correct[i])?;
            let d = &c.candidates[0].branches.command;
            let x = Obs {
                score: d.score.ok_or("missing choice command score")?,
                cut: f64::from(d.threshold_ticks.unwrap_or(0)) / TICK_SCALE,
                alignment: if eligible { self.axis.endpoints[i] } else { 0. },
                ordinary: c.conditional_nll.ordinary,
                source: c.conditional_nll.source,
                response: c.conditional_nll.response,
                precise: None,
            };
            Ok((c, x, eligible))
        };
        let (first, x, e) = collect(0)?;
        let (second, y, f) = collect(1)?;
        if e != f {
            return Err("instruction pair changed its declared grade condition".into());
        }
        let alignments = [x.alignment, y.alignment];
        self.record_pair(
            digest,
            [x, y],
            [a.len(), b.len()],
            e,
            Some(correct[0] == correct[1]),
        )?;
        Ok(Pair {
            first,
            second,
            alignments,
        })
    }
}
