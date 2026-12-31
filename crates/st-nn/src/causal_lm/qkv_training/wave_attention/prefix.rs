// SPDX-License-Identifier: AGPL-3.0-or-later
//! Wave-aware incremental inference. Only the inner decoder owns the KV history.
use super::*;

#[derive(Clone, Debug)]
struct FrozenWave {
    id: String,
    layer: usize,
    config: CausalLmWaveConfig,
    weights: Tensor,
    geometry_steps: u32,
    qkv_steps: u32,
}

/// A branch pinned to one trained projection and wave field. This type does
/// not expose the unconditioned decoder cache, which would silently drop the
/// wave score on continuation.
#[derive(Clone, Debug)]
pub struct NativeCausalLmWaveContext {
    inner: NativeCausalLmContext,
    wave: Arc<FrozenWave>,
    points: Option<Tensor>,
}

fn admit_cache(
    model: &NativeCausalLm,
    config: &CausalLmWaveConfig,
    steps: usize,
    rows: usize,
    budget: usize,
) -> CausalLmResult<()> {
    let used = model.context_cache_values(steps, budget)?;
    let coordinates = config.admit_rows(model.config.heads, [1, steps], rows)?;
    if coordinates > budget - used {
        return Err("KV and wave history exceed cache budget".into());
    }
    Ok(())
}

impl NativeCausalLmWaveAttention {
    /// Identity of the forward map, including the sorted dictionary and all
    /// score coefficients. Clocks and optimizer moments do not affect logits.
    pub fn serving_id(&self) -> String {
        let mut h = Sha256::new();
        h.update(b"spiraltorch.wave_attention.f32.v1\0");
        h.update(self.qkv.serving_id().as_bytes());
        let c = &self.config;
        h.update(c.curvature.to_le_bytes());
        h.update(c.temperature.to_le_bytes());
        h.update((c.window as u64).to_le_bytes());
        for v in c.frame {
            h.update((v as u64).to_le_bytes());
        }
        h.update(c.active.map(u8::from));
        h.update((c.symbols.len() as u64).to_le_bytes());
        for s in &c.symbols {
            h.update((s.id as u64).to_le_bytes());
            h.update((s.text.len() as u64).to_le_bytes());
            h.update(s.text.as_bytes());
            for v in s.index {
                h.update((v as u64).to_le_bytes());
            }
        }
        for &v in self.coefficients() {
            h.update(v.to_le_bytes());
        }
        format!("sha256:{:x}", h.finalize())
    }

    /// Check all shape and persistent-cache limits before copying a prompt.
    pub fn prefill_input_count(
        &self,
        steps: usize,
        max_cache_values: usize,
    ) -> CausalLmResult<usize> {
        self.qkv.prefill_input_count(steps, max_cache_values)?;
        admit_cache(
            &self.qkv.model,
            &self.config,
            steps,
            steps,
            max_cache_values,
        )?;
        Ok(steps)
    }

    /// Take an inference-only snapshot. No AdamW state or dense pair tape
    /// is retained. The wave configuration is shared by all suffix branches.
    pub fn prefill(
        &self,
        prompt: Vec<usize>,
        max_cache_values: usize,
    ) -> CausalLmResult<NativeCausalLmWaveContext> {
        let t = self.prefill_input_count(prompt.len(), max_cache_values)?;
        let (bias, points) = self
            .config
            .field_rows(&self.weights, &prompt, [1, t], 0, None)?;
        let inner = NativeCausalLmContext::prefill_with_pair_scores(
            &self.qkv.model,
            prompt,
            max_cache_values,
            self.qkv.layer,
            bias.data(),
        )?;
        let wave = Arc::new(FrozenWave {
            id: self.serving_id(),
            layer: self.qkv.layer,
            config: self.config.clone(),
            weights: self.weights.clone(),
            geometry_steps: self.geometry_steps,
            qkv_steps: self.qkv.steps(),
        });
        Ok(NativeCausalLmWaveContext {
            inner,
            wave,
            points,
        })
    }
}

impl NativeCausalLmWaveContext {
    pub fn serving_id(&self) -> &str {
        &self.wave.id
    }

    pub fn geometry_steps(&self) -> u32 {
        self.wave.geometry_steps
    }

    pub fn qkv_steps(&self) -> u32 {
        self.wave.qkv_steps
    }

    pub fn token_ids(&self) -> &[usize] {
        self.inner.token_ids()
    }

    pub fn logit_values(&self) -> &[f32] {
        self.inner.logit_values()
    }

    /// Persistent decoder history plus wave coordinates in f32 words. As in
    /// the plain context, this excludes model parameters and transaction buffers.
    pub fn cache_values(&self) -> usize {
        self.inner.cache_values() + self.points.as_ref().map_or(0, |p| p.data().len())
    }

    pub fn max_cache_values(&self) -> usize {
        self.inner.max_cache_values()
    }

    pub fn suffix_input_count(&self, added: usize) -> CausalLmResult<usize> {
        self.inner.suffix_input_count(added)?;
        let steps = self.token_ids().len() + added;
        admit_cache(
            self.inner.decoder(),
            &self.wave.config,
            steps,
            added,
            self.max_cache_values(),
        )?;
        Ok(added)
    }

    /// Validate the joint work of all arms before copying a client's suffix.
    pub fn suffix_atlas_input_count(
        &self,
        added: usize,
        target: usize,
        alternative: usize,
    ) -> CausalLmResult<usize> {
        let m = self.inner.decoder();
        let arms = self.wave.config.atlas_arms(m, target, alternative)?;
        let n = self.suffix_input_count(added)?;
        // Every arm replays every block on the new rows, not on the old keys.
        product(
            &[
                arms,
                m.config.layers,
                m.config.heads,
                n,
                self.token_ids().len() + n,
            ],
            m.limits.max_attention_pairs,
            "wave suffix atlas total attention pairs",
        )?;
        Ok(n)
    }

    /// Ablate only the new queries. The zero arm still sees the deployed
    /// prefix through cached K/V in later blocks. Neither the cache nor the
    /// optimizer changes, and hypothetical branches cannot escape as normal KV.
    pub fn probe_suffix_atlas(
        &self,
        ids: &[usize],
        target: usize,
        alternative: usize,
    ) -> CausalLmResult<CausalLmWaveAtlas> {
        self.suffix_atlas_input_count(ids.len(), target, alternative)?;
        let start = self.token_ids().len();
        let all = [self.token_ids(), ids].concat();
        let w = &self.wave;
        let mut field = w.config.tape(
            &w.weights,
            &all,
            [1, all.len()],
            start,
            self.points.as_ref(),
        )?;
        CausalLmWaveAtlas::observe(
            w.layer,
            w.geometry_steps,
            w.qkv_steps,
            w.config.active,
            Some((start, &w.id)),
            CausalLmWavePair {
                ids: &all,
                target,
                alternative,
            },
            |keep| {
                field.reweight(&w.config, &w.weights, keep)?;
                let branch = self
                    .inner
                    .suffix_with_pair_scores(ids, w.layer, field.bias.data())?;
                Ok(branch.logits_tensor().clone())
            },
        )
    }

    /// Branch on a nonempty suffix. Scores use absolute key positions, even
    /// with key lag. Only the suffix queries consume DFT and pair-score work.
    pub fn with_suffix(&self, ids: &[usize]) -> CausalLmResult<Self> {
        self.suffix_input_count(ids.len())?;
        let start = self.token_ids().len();
        let all = [self.token_ids(), ids].concat();
        let (bias, points) = self.wave.config.field_rows(
            &self.wave.weights,
            &all,
            [1, all.len()],
            start,
            self.points.as_ref(),
        )?;
        let inner = self
            .inner
            .suffix_with_pair_scores(ids, self.wave.layer, bias.data())?;
        Ok(Self {
            inner,
            wave: Arc::clone(&self.wave),
            points,
        })
    }

    /// The original branch is unchanged if admission, scoring or decoding fails.
    pub fn append(&mut self, token: usize) -> CausalLmResult<&[f32]> {
        *self = self.with_suffix(&[token])?;
        Ok(self.logit_values())
    }
}
