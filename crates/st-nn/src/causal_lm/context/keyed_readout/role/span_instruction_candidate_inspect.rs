use super::*;
use crate::causal_lm::span_response_route::NativeCausalLmInstructionCandidateScan;

impl NativeCausalLmInstructionCandidateScan {
    /// Inspect both endpoint commands using the same gate as the paired teacher. A prepared
    /// prefix is required, but no suffix prefill, decoder continuation or vocabulary projection.
    pub fn consider(
        &mut self,
        pre: &NativeCausalLmBoundRolePrefix,
        tail: &[usize],
    ) -> CausalLmResult<usize> {
        self.input_count(pre, tail.len())?;
        if tail
            .iter()
            .any(|&v| v >= self.head.payload.runtime.vocabulary)
        {
            return Err("out-of-vocabulary instruction candidate token".into());
        }
        let mut wire = Vec::with_capacity(tail.len() + 1);
        wire.push(self.axis.ends[0]);
        wire.extend_from_slice(tail);
        let digest = pre.instruction_pair_digest(self.axis.ends, tail);
        self.check_digest(&digest)?;
        let span = self.head.query_span(self.policy)?;
        let start = self.field_tie.as_ref().map_or(0, |s| s.start(pre));
        let mut rows = [[0.; 3]; 2];
        let mut eligible = [false; 2];
        for (i, end) in self.axis.ends.into_iter().enumerate() {
            wire[0] = end;
            let (_, slot, command) =
                self.head
                    .frozen_command(&self.parent, self.policy, pre, &wire, span)?;
            let score = command
                .score
                .filter(|_| command.command_id == Some(end))
                .ok_or("candidate needs a scored command bound to its physical query")?;
            if start != 0 && slot.and_then(|s| readable_items(s.values, start)).is_none() {
                return Err("requested field is absent from a declared value".into());
            }
            eligible[i] = self.field_tie.as_ref().is_none_or(|s| s.matches(slot));
            rows[i] = [
                score,
                if eligible[i] {
                    self.axis.endpoints[i]
                } else {
                    0.
                },
                f64::from(command.threshold_ticks.unwrap_or(0)) / TICK_SCALE,
            ];
        }
        if eligible[0] != eligible[1] {
            return Err("instruction candidate changed grade condition".into());
        }
        self.record_candidate(digest, eligible[0], rows)
    }
}
