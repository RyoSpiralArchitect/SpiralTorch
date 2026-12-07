//! Free greedy decoding when the whole span readout has been vetoed.
use super::*;
use st_core::inference::token_decoding::{greedy_token_id_f32, TokenDecodingConfig};

pub(super) struct BaseCursor {
    row: NativeCausalLmKeyedReadout,
    response: Option<crate::causal_lm::span_delegate_response::NativeCausalLmSpanDelegateResponse>,
    pending: Option<usize>,
    completed: usize,
}

impl BaseCursor {
    pub(super) fn new(row: NativeCausalLmKeyedReadout) -> Self {
        Self {
            row,
            response: None,
            pending: None,
            completed: 0,
        }
    }

    pub(super) fn into_initial_row(self) -> CausalLmResult<NativeCausalLmKeyedReadout> {
        if self.pending.is_some() || self.completed != 0 || self.response.is_some() {
            return Err("paired comparison requires an untouched raw cursor".into());
        }
        Ok(self.row)
    }

    pub(super) fn attach_response(
        &mut self,
        response: crate::causal_lm::span_delegate_response::NativeCausalLmSpanDelegateResponse,
    ) {
        self.response = Some(response);
    }
    fn scores(&self, current: &NativeCausalLmKeyedReadout) -> CausalLmResult<Tensor> {
        let mut scores = current.model.context_readout(&current.last)?;
        if let Some(r) = &self.response {
            r.apply(current.last.data(), scores.data_mut())?
        }
        Ok(scores)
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
            let scores = self.scores(current)?;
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

    fn teacher<T>(
        &mut self,
        target: usize,
        consume: impl FnOnce(&Tensor, Tensor) -> T,
    ) -> CausalLmResult<T> {
        let staged = self
            .pending
            .map(|id| self.row.with_suffix(&[id]))
            .transpose()?;
        let row = staged.as_ref().unwrap_or(&self.row);
        let observed = consume(&row.last, self.scores(row)?);
        if let Some(next) = staged {
            self.row = next;
        }
        self.pending = Some(target);
        self.completed += 1;
        Ok(observed)
    }
    pub(super) fn teacher_row(&mut self, target: usize) -> CausalLmResult<Tensor> {
        self.teacher(target, |_, row| row)
    }
    pub(super) fn teacher_observation(
        &mut self,
        target: usize,
    ) -> CausalLmResult<(Vec<f32>, Tensor)> {
        self.teacher(target, |hidden, row| (hidden.data().to_vec(), row))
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
