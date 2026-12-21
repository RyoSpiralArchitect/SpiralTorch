// SPDX-License-Identifier: AGPL-3.0-or-later
use super::*;
use crate::causal_lm::query_geometry::blend::{
    BlendHistory, BlendMode, BlendPass, CueProjections, CueScope,
};

/// One K/V prefix with three frozen, independently advanced query histories.
#[derive(Clone, Debug)]
pub struct QueryGeometryBlendContext {
    inner: NativeCausalLmContext,
    blend: QueryGeometryBlend,
    history: BlendHistory,
    mode: BlendMode,
    last: Vec<f32>,
    pair_signal: Option<f32>,
}

impl QueryGeometryBlend {
    fn selector_words(&self) -> usize {
        self.parameters().len()
            + usize::from(self.query_axis().is_some())
            + self.query_directions().map_or(0, <[f32]>::len)
    }

    fn blend_words(&self, steps: usize) -> CausalLmResult<usize> {
        let c = &self.experts()[0].model.config;
        let mut count = self.selector_words() + 3 * c.heads;
        if self.uses_key_tilt() {
            count += product(&[steps, c.heads], MAX_VALUES, "blend source radii")?;
        }
        for gate in self.experts() {
            count += gate.parameters().len() + 6 + usize::from(gate.self_bias() != 0.) + c.width;
            count += product(
                &[steps, c.heads, gate.source_width()],
                MAX_VALUES,
                "blend history",
            )?;
        }
        Ok(count)
    }

    fn admit(&self, added: usize, steps: usize, budget: usize, signal: bool) -> CausalLmResult<()> {
        self.spec([1, added], steps)?;
        admit_capacity(
            &self.experts()[0].model,
            steps,
            self.blend_words(steps)? + usize::from(signal),
            budget,
        )
    }

    pub fn prefill_count(&self, count: usize, budget: usize) -> CausalLmResult<usize> {
        self.prefill_words(count, budget, false)
    }

    /// Validate a prefix that also retains one scalar for pair calibration.
    pub fn prefill_pair_count(&self, count: usize, budget: usize) -> CausalLmResult<usize> {
        self.prefill_words(count, budget, true)
    }

    fn prefill_words(&self, count: usize, budget: usize, signal: bool) -> CausalLmResult<usize> {
        self.experts()[0]
            .model
            .context_prefill_count(count, budget)?;
        self.admit(count, count, budget, signal)?;
        Ok(count)
    }

    pub fn prefill(
        &self,
        prompt: Vec<usize>,
        budget: usize,
    ) -> CausalLmResult<QueryGeometryBlendContext> {
        self.prefill_with_mode(prompt, budget, BlendMode::Soft)
    }

    /// Begin top-1 inference. Suffixes inherit this choice since later
    /// decoder blocks' cached keys and values may depend on it.
    pub fn prefill_top1(
        &self,
        prompt: Vec<usize>,
        budget: usize,
    ) -> CausalLmResult<QueryGeometryBlendContext> {
        self.prefill_with_mode(prompt, budget, BlendMode::Top1)
    }

    /// Pin the inference rule for this prefix and every fork of its KV cache.
    pub fn prefill_with_mode(
        &self,
        prompt: Vec<usize>,
        budget: usize,
        mode: BlendMode,
    ) -> CausalLmResult<QueryGeometryBlendContext> {
        self.prefill_inner(prompt, budget, mode, false)
    }

    /// Soft read with the same last-query signal as forward_pair_rows.
    /// Forked suffixes replace this scalar; earlier signals are not retained.
    pub fn prefill_pair(
        &self,
        prompt: Vec<usize>,
        budget: usize,
    ) -> CausalLmResult<QueryGeometryBlendContext> {
        self.prefill_inner(prompt, budget, BlendMode::Soft, true)
    }

    fn prefill_inner(
        &self,
        prompt: Vec<usize>,
        budget: usize,
        mode: BlendMode,
        signal: bool,
    ) -> CausalLmResult<QueryGeometryBlendContext> {
        let n = self.prefill_words(prompt.len(), budget, signal)?;
        let first = &self.experts()[0];
        let mut pass = BlendPass::new(self, [1, n], None, true, mode)?;
        let (branch, hidden) = NativeCausalLmContext::prefill_hidden(
            &first.model,
            &prompt,
            budget,
            LastBlockWork::Query {
                layer: first.config.layer,
                pass: &mut pass,
            },
        )?;
        let inner = NativeCausalLmContext::finish_prefill(
            (*first.model).clone(),
            prompt,
            budget,
            branch,
            hidden,
        )?;
        QueryGeometryBlendContext::finish(inner, self, pass, signal)
    }
}

impl QueryGeometryBlendContext {
    pub(in crate::causal_lm) fn binding_blend(&self) -> &QueryGeometryBlend {
        &self.blend
    }

    fn finish(
        inner: NativeCausalLmContext,
        blend: &QueryGeometryBlend,
        pass: BlendPass<'_>,
        signal: bool,
    ) -> CausalLmResult<Self> {
        let last = last_weights_from(pass.spec, pass.weights()?);
        let pair_signal = if signal {
            Some(pass.pair_signals()?[0])
        } else {
            None
        };
        let experts = pass
            .next
            .try_into()
            .map_err(|_| "incomplete blend history")?;
        Ok(Self {
            inner,
            blend: blend.clone(),
            mode: pass.mode,
            history: BlendHistory {
                experts,
                radii: pass.radii.into(),
            },
            last,
            pair_signal,
        })
    }
    /// None for ordinary prefill, including top-1 and key-margin caches.
    pub fn pair_signal(&self) -> Option<f32> {
        self.pair_signal
    }

    /// Project the cached final and strict-prefix values onto ordered token pairs.
    /// No decoder replay and no extra persistent KV storage.
    pub fn pair_value_contrasts(&self, pairs: &[usize]) -> CausalLmResult<Vec<f32>> {
        let layer = self.blend.experts()[0].config.layer;
        self.blend.value_contrasts(
            1,
            self.token_ids().len(),
            &self.inner.blocks[layer].value,
            pairs,
        )
    }

    /// Read cue and candidate coordinates from this prefix without a replay.
    pub fn pair_binding_features(
        &self,
        pairs: &[usize],
        positions: [usize; 3],
    ) -> CausalLmResult<Vec<f32>> {
        let layer = self.blend.experts()[0].config.layer;
        let expert = self.blend.binding_expert()?;
        self.blend.binding_features(
            1,
            &self.history.experts[expert],
            &self.inner.blocks[layer].value,
            pairs,
            positions,
        )
    }

    pub fn binding_attention_parameter_count(&self) -> CausalLmResult<usize> {
        self.blend.binding_attention_parameter_count()
    }

    /// Use the same frozen Q/K/V rows as a full soft read without replay.
    pub fn binding_attention(
        &self,
        pairs: &[usize],
        cue: usize,
        parameters: &[f32],
    ) -> CausalLmResult<QueryGeometryRead> {
        self.binding_read(pairs, cue, parameters, None)
            .map(|(read, _)| read)
    }

    pub(in crate::causal_lm) fn binding_read(
        &self,
        pairs: &[usize],
        cue: usize,
        parameters: &[f32],
        scope: Option<CueScope>,
    ) -> CausalLmResult<(QueryGeometryRead, Option<CueProjections>)> {
        if !matches!(self.mode, BlendMode::Soft) {
            return Err("binding attention requires a soft blend cache".into());
        }
        self.blend.check_attention_parameters(parameters)?;
        let expert = self.blend.binding_expert()?;
        let layer = self.blend.experts()[0].config.layer;
        let block = &self.inner.blocks[layer];
        let features = self.blend.binding_attention_features(
            1,
            &self.history.experts[expert],
            &block.key,
            &block.value,
            pairs,
            cue,
        )?;
        self.blend.cached_binding_attention(
            self.token_ids().len(),
            pairs,
            cue,
            &features,
            self.logit_values(),
            parameters,
            scope,
        )
    }

    pub fn logit_values(&self) -> &[f32] {
        self.inner.logit_values()
    }
    pub fn last_weights(&self) -> &[f32] {
        &self.last
    }
    pub fn token_ids(&self) -> &[usize] {
        self.inner.token_ids()
    }
    pub fn cache_values(&self) -> usize {
        self.inner.cache_values()
            + self.last.len()
            + usize::from(self.pair_signal.is_some())
            + self.blend.selector_words()
            + self.history.radii.len()
            + self
                .blend
                .experts()
                .iter()
                .zip(&self.history.experts)
                .map(|(g, h)| {
                    g.parameters().len() + 6 + usize::from(g.self_bias() != 0.) + h.values()
                })
                .sum::<usize>()
    }
    pub fn suffix_input_count(&self, added: usize) -> CausalLmResult<usize> {
        let budget = self.inner.max_cache_values;
        let steps = checked_suffix_end(&self.inner.model, self.token_ids().len(), added, budget)?;
        self.blend
            .admit(added, steps, budget, self.pair_signal.is_some())?;
        Ok(added)
    }
    pub fn with_suffix(&self, ids: &[usize]) -> CausalLmResult<Self> {
        let n = self.suffix_input_count(ids.len())?;
        let mut pass = BlendPass::new(&self.blend, [1, n], Some(&self.history), true, self.mode)?;
        let inner = self.inner.routed_suffix(
            ids,
            LastBlockWork::Query {
                layer: self.blend.experts()[0].config.layer,
                pass: &mut pass,
            },
        )?;
        Self::finish(inner, &self.blend, pass, self.pair_signal.is_some())
    }
}
