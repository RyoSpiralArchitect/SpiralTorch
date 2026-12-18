// SPDX-License-Identifier: AGPL-3.0-or-later
//! Hide selected token identities from one chart, never from the decoder.
use super::*;

#[derive(Clone, Debug, Default)]
pub(super) struct ChartInput {
    pub(super) source: CausalEmbeddingSource,
    pub(super) mask: Arc<[usize]>,
}

impl ChartInput {
    pub(super) fn gather_at(
        &self,
        model: &NativeCausalLm,
        ids: &[usize],
        shape: [usize; 2],
        offset: usize,
    ) -> CausalLmResult<Tensor> {
        use CausalEmbeddingSource::{Position, Token};
        if self.mask.is_empty() || self.source == Position {
            return self.source.gather_at(model, ids, shape, offset);
        }
        let mut features = Token.gather_at(model, ids, shape, offset)?;
        for (&id, row) in ids
            .iter()
            .zip(features.data_mut().chunks_exact_mut(model.config.width))
        {
            if self.mask.binary_search(&id).is_ok() {
                row.fill(0.);
            }
        }
        if self.source == Token {
            return Ok(features);
        }
        let position = Position.gather_at(model, ids, shape, offset)?;
        Ok(features.add_with_backend(&position, TensorUtilBackend::Cpu)?)
    }
}

impl MetricEncoder {
    /// Maximum number of IDs in a replacement mask, before copying client data.
    pub fn chart_token_mask_limit(&self) -> usize {
        let c = &self.model.config;
        let used =
            self.parameters.len() + c.heads + 1 + self.policy_parameters().map_or(0, <[f32]>::len);
        MAX_VALUES
            .min(self.model.limits.max_parameter_elements)
            .saturating_sub(used)
            .min(c.vocabulary)
    }

    /// Replace the set of IDs whose token term is zero before the affine map.
    /// Position features and the affine intercept remain active. The mask is
    /// dormant on a position-only chart. An empty set restores normal lookup.
    pub fn with_masked_chart_tokens(&self, mut ids: Vec<usize>) -> CausalLmResult<Self> {
        if ids.len() > self.chart_token_mask_limit() {
            return Err("metric chart token mask too large".into());
        }
        ids.sort_unstable();
        if ids
            .last()
            .is_some_and(|&id| id >= self.model.config.vocabulary)
            || ids.windows(2).any(|p| p[0] == p[1])
        {
            return Err("expected distinct in-vocabulary chart token IDs".into());
        }
        let mut next = self.clone();
        next.input.mask = ids.into();
        Ok(next)
    }

    /// Sorted IDs. This is a chart setting, not a loss or attention mask.
    pub fn masked_chart_tokens(&self) -> &[usize] {
        &self.input.mask
    }
}
