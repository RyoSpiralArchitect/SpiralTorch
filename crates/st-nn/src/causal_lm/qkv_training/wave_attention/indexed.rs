// SPDX-License-Identifier: AGPL-3.0-or-later
//! One explicit token contrast. Only the two output columns receive a seed;
//! the hidden state and the attention field still see the complete prompt.
use super::*;

impl NativeCausalLmWaveAttention {
    pub fn indexed_input_count(
        &self,
        n: usize,
        target: usize,
        alternative: usize,
    ) -> CausalLmResult<usize> {
        self.qkv
            .model
            .next_token_contrast_input_count(n, target, alternative)?;
        let width = n.checked_add(1).ok_or("wave indexed width overflow")?;
        self.loss_input_count([1, width], true)?;
        Ok(n)
    }

    /// Last-position binary CE on the ordered pair. This is not a full-vocabulary
    /// loss. Neither ID is added to the decoder context or wave dictionary.
    pub fn indexed_gradients(
        &self,
        ids: &[usize],
        target: usize,
        alternative: usize,
    ) -> CausalLmResult<CausalLmWaveGradient> {
        self.indexed_pullback(ids, target, alternative, QueryCredit::All)
    }

    pub(super) fn indexed_pullback(
        &self,
        ids: &[usize],
        target: usize,
        alternative: usize,
        credit: QueryCredit<'_>,
    ) -> CausalLmResult<CausalLmWaveGradient> {
        let n = self.indexed_input_count(ids.len(), target, alternative)?;
        let mut window = Vec::with_capacity(n + 1);
        window.extend_from_slice(ids);
        window.push(target);
        let mut labels = vec![-100; n + 1];
        labels[n] = i64::try_from(target)?;
        let prepared = self.qkv.model.prepare_objective(
            &window,
            [1, n + 1],
            Some(&labels),
            Default::default(),
        )?;
        self.pullback(prepared, Some([target, alternative]), credit)
    }

    /// One joint update of the same state and clocks as step_windows. The
    /// reported shape includes the single held-out answer, not the rival.
    pub fn step_indexed(
        &mut self,
        ids: &[usize],
        target: usize,
        alternative: usize,
        geometry_rate: f32,
        qkv_step: AdamWStep,
    ) -> CausalLmResult<CausalLmWaveStep> {
        Self::validate_rate(geometry_rate)?;
        let g = self.indexed_gradients(ids, target, alternative)?;
        self.commit_gradient(g, [1, ids.len() + 1], 0., geometry_rate, qkv_step)
    }

    pub(super) fn indexed_loss(
        &self,
        logits: &Tensor,
        steps: usize,
        [target, alternative]: [usize; 2],
    ) -> CausalLmResult<(f32, Tensor, CausalLmTokenContrast)> {
        let model = &self.qkv.model;
        if logits.shape() != (1, model.config.vocabulary)
            || logits.data().iter().any(|x| !x.is_finite())
        {
            return Err("wave indexed objective requires one finite vocabulary row".into());
        }
        let row = NativeCausalLm::contrast_row(logits.data(), steps, target, alternative);
        let (loss, rival_mass) = paired_token_gap::softplus_sigmoid(-row.target_minus_alternative);
        // For finite logits both values are strictly positive. Do not
        // advance either clock if f64 exp or the f32 seed rounded to zero.
        let loss = loss as f32;
        let seed = rival_mass as f32;
        if !loss.is_finite() || loss <= 0. || seed <= 0. {
            return Err("wave indexed loss or gradient outside f32 range".into());
        }
        let mut entries = [(target, -seed), (alternative, seed)];
        entries.sort_unstable_by_key(|&(id, _)| id);
        let upstream = model.vocabulary_head_pullback_indexed(&entries)?;
        Ok((loss, upstream, row))
    }
}
