//! Free greedy decoding when the whole span readout has been vetoed.
use super::*;
use st_core::inference::token_decoding::{greedy_token_id_f32, TokenDecodingConfig};

pub(super) struct BaseCursor {
    row: NativeCausalLmKeyedReadout,
    pending: Option<usize>,
    completed: usize,
}

impl BaseCursor {
    pub(super) fn new(row: NativeCausalLmKeyedReadout) -> Self {
        Self {
            row,
            pending: None,
            completed: 0,
        }
    }

    pub(super) fn finish_reason(&self, horizon: usize, eos: usize) -> Option<&'static str> {
        if self.pending == Some(eos) {
            Some("eos")
        } else if self.completed == horizon {
            Some("length")
        } else {
            None
        }
    }

    fn visit(
        &mut self,
        count: usize,
        horizon: usize,
        eos: usize,
        mut collect: impl FnMut(usize, Tensor),
    ) -> CausalLmResult<()> {
        if self.finish_reason(horizon, eos).is_some() {
            return Ok(());
        }
        // Borrow the original frontier until a pending ID actually needs evaluating.
        // All outputs and new KV branches stay private to this call until it succeeds.
        let mut staged: Option<NativeCausalLmKeyedReadout> = None;
        let mut pending = self.pending;
        let mut completed = self.completed;
        for _ in 0..count.min(horizon - completed) {
            if let Some(id) = pending {
                staged = Some(staged.as_ref().unwrap_or(&self.row).with_suffix(&[id])?);
            }
            let current = staged.as_ref().unwrap_or(&self.row);
            let scores = current.model.context_readout(&current.last)?;
            let id = greedy_token_id_f32(scores.data(), &[], &TokenDecodingConfig::default())?;
            collect(id, scores);
            completed += 1;
            pending = Some(id);
            if id == eos {
                break;
            }
        }
        if let Some(row) = staged {
            self.row = row;
        }
        self.pending = pending;
        self.completed = completed;
        Ok(())
    }

    pub(super) fn teacher_row(&mut self, target: usize) -> CausalLmResult<Tensor> {
        let staged = self
            .pending
            .map(|id| self.row.with_suffix(&[id]))
            .transpose()?;
        let row = staged.as_ref().unwrap_or(&self.row);
        let scores = row.model.context_readout(&row.last)?;
        if let Some(next) = staged {
            self.row = next;
        }
        self.pending = Some(target);
        self.completed += 1;
        Ok(scores)
    }

    pub(super) fn step_with_logits(
        &mut self,
        horizon: usize,
        eos: usize,
    ) -> CausalLmResult<Option<(CausalLmBoundRoleGenerationStep, Tensor)>> {
        let mut scored = None;
        self.visit(1, horizon, eos, |id, row| scored = Some((id, row)))?;
        Ok(scored.map(|(token_id, logits)| {
            let report = CausalLmBoundRoleGenerationStep {
                step: self.completed,
                token_id,
                logit: f64::from(logits.data()[token_id]),
                evaluated_tokens: self.row.token_count(),
                finish_reason: self.finish_reason(horizon, eos),
                decoding: None,
                sampling_uniform: None,
                role_scale: None,
            };
            (report, logits)
        }))
    }

    pub(super) fn step_token_id(
        &mut self,
        horizon: usize,
        eos: usize,
    ) -> CausalLmResult<Option<usize>> {
        let mut selected = None;
        self.visit(1, horizon, eos, |id, _| selected = Some(id))?;
        Ok(selected)
    }

    pub(super) fn advance_ids(
        &mut self,
        count: usize,
        horizon: usize,
        eos: usize,
    ) -> CausalLmResult<Vec<usize>> {
        NativeCausalLmBoundRoleGenerator::validate_length(count)?;
        let mut ids = Vec::new();
        if self.finish_reason(horizon, eos).is_none() {
            ids.try_reserve_exact(count.min(horizon - self.completed))?;
            self.visit(count, horizon, eos, |id, _| ids.push(id))?;
        }
        Ok(ids)
    }
}
