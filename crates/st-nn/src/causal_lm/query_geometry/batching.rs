// SPDX-License-Identifier: AGPL-3.0-or-later
//! Label-free prefix profiles and deterministic rank-stratified mini-batches.
use super::*;

impl QueryGeometryRouter {
    /// Maximum number of prefix profiles in one ordering request.
    pub const MAX_BATCH_PROFILES: usize = MAX_VALUES;

    /// Admit an unpadded prompt chunk before copying client token storage.
    /// No vocabulary head or query-pair tape is needed.
    pub fn prefix_energy_count(&self, shape: [usize; 2]) -> CausalLmResult<usize> {
        if shape[0] > Self::MAX_BATCH_PROFILES {
            return Err("too many prefix profiles".into());
        }
        self.model.qkv_input_count(shape, self.config.layer)
    }

    /// Admit the full feature output before clients copy tokens. Returns
    /// the number of input IDs, not the number of feature values.
    pub fn prefix_features_input_count(&self, shape: [usize; 2]) -> CausalLmResult<usize> {
        let n = self.prefix_energy_count(shape)?;
        product(
            &[shape[0], self.pivot_len()],
            MAX_VALUES,
            "query prefix features",
        )?;
        Ok(n)
    }

    /// Final query features for each unpadded prompt in flat `[B,H,F]`
    /// order. F is head width for components, one for squared energy.
    /// Neither the gate's parameters nor the score basis enter this pass.
    pub fn prefix_features(&self, ids: &[usize], shape: [usize; 2]) -> CausalLmResult<Vec<f32>> {
        let n = self.prefix_features_input_count(shape)?;
        if ids.len() != n {
            return Err("wrong query prefix input length".into());
        }
        let mut rows = Vec::with_capacity(shape[0] * self.pivot_len());
        self.visit_prefix_features(ids, shape, self.features, |_, v| rows.push(v))?;
        Ok(rows)
    }

    /// One score per unpadded prefix: the head-mean squared innovation
    /// norm at its final position, before mixing. Pass prompt IDs only,
    /// never an answer or padding. Scores do not depend on gate parameters,
    /// the selected score basis or whether the gate uses energy features.
    pub fn prefix_energy(&self, ids: &[usize], shape: [usize; 2]) -> CausalLmResult<Vec<f32>> {
        self.prefix_energy_count(shape)?;
        let mut scores = Vec::with_capacity(shape[0]);
        let heads = self.model.config.heads;
        let mut total = 0f64;
        self.visit_prefix_features(ids, shape, Features::Energy, |h, v| {
            total += f64::from(v);
            if h + 1 == heads {
                scores.push((total / heads as f64) as f32);
                total = 0.;
            }
        })?;
        Ok(scores)
    }

    // Caller has admitted shape. Only final prefix positions reach the sink.
    pub(super) fn visit_prefix_features(
        &self,
        ids: &[usize],
        shape: [usize; 2],
        kind: Features,
        mut visit: impl FnMut(usize, f32),
    ) -> CausalLmResult<()> {
        let layer = self.config.layer;
        let hidden = self
            .model
            .forward_blocks(self.model.embed(ids, shape)?, shape, 0..layer)?;
        let (_, fused) = self.model.normalized_qkv(layer, &hidden)?;
        drop(hidden);
        let steps = shape[1];
        let c = &self.model.config;
        let dim = c.width / c.heads;
        let mut mean = vec![0.; c.width];
        // Read Q directly from [B,T,3*width]. Do not split or retain K/V.
        for prefix in fused.data().chunks_exact(steps * 3 * c.width) {
            for (t, qkv) in prefix.chunks_exact(3 * c.width).enumerate() {
                let query = &qkv[..c.width];
                if query.iter().any(|v| !v.is_finite()) {
                    return Err("invalid prefix query input".into());
                }
                let last = t + 1 == steps;
                for (h, (row, m)) in query
                    .chunks_exact(dim)
                    .zip(mean.chunks_exact_mut(dim))
                    .enumerate()
                {
                    let mut energy = 0f64;
                    visit_innovation(row, m, t == 0, self.config.decay, |j, _, delta| {
                        if last {
                            match kind {
                                Features::Components => visit(h * dim + j, delta),
                                Features::Energy => energy += f64::from(delta).powi(2),
                            }
                        }
                    });
                    if last && kind == Features::Energy {
                        // Same per-head rounding as the training feature.
                        visit(h, energy as f32);
                    }
                }
            }
        }
        Ok(())
    }

    fn ranked_prefix(energies: &[f32], batch_size: usize) -> CausalLmResult<Vec<usize>> {
        let n = energies.len();
        if !(1..=Self::MAX_BATCH_PROFILES).contains(&n)
            || !(1..=Self::MAX_BATCH_PROFILES).contains(&batch_size)
            || energies.iter().any(|&x| !x.is_finite() || x < 0.)
        {
            return Err(
                "expected bounded nonempty nonnegative finite profiles and positive batch size"
                    .into(),
            );
        }
        let batches = n / batch_size;
        let full = batches * batch_size;
        if batch_size == 1 || batches < 2 || energies[..full].iter().all(|&x| x == energies[0]) {
            return Ok(Vec::new());
        }
        let mut ranked: Vec<_> = (0..full).collect();
        ranked.sort_unstable_by(|&i, &j| {
            energies[i]
                .partial_cmp(&energies[j])
                .unwrap()
                .then(i.cmp(&j))
        });
        Ok(ranked)
    }

    /// Zero-based energy stratum per input row of the full-batch portion,
    /// lowest first. Ties use input priority. The tail is validated but
    /// omitted. Returns an empty vector for constant full-prefix energies,
    /// width one, or fewer than two full batches (no stratification).
    pub fn energy_strata(energies: &[f32], batch_size: usize) -> CausalLmResult<Vec<usize>> {
        let ranked = Self::ranked_prefix(energies, batch_size)?;
        let batches = ranked.len() / batch_size;
        let mut strata = vec![0; ranked.len()];
        for (rank, row) in ranked.into_iter().enumerate() {
            strata[row] = rank / batches;
        }
        Ok(strata)
    }

    /// Return input-relative row indices. Shuffle the inputs first for
    /// randomized epochs. Each full batch receives one member of each
    /// equal-count energy stratum; all ties use original input priority.
    /// Keep the final partial batch unchanged. No sorting of labels or IDs.
    pub fn energy_batch_order(energies: &[f32], batch_size: usize) -> CausalLmResult<Vec<usize>> {
        let mut ranked = Self::ranked_prefix(energies, batch_size)?;
        let mut order: Vec<_> = (0..energies.len()).collect();
        if ranked.is_empty() {
            return Ok(order);
        }
        let full = ranked.len();
        let batches = full / batch_size;
        for (slot, stratum) in ranked.chunks_exact_mut(batches).enumerate() {
            // Rank decides membership only. Restore shuffle priority within
            // each stratum so epochs do not repeat the same rank pairings.
            stratum.sort_unstable();
            for (i, &index) in stratum.iter().enumerate() {
                order[i * batch_size + slot] = index;
            }
        }
        for batch in order[..full].chunks_exact_mut(batch_size) {
            batch.sort_unstable();
        }
        Ok(order)
    }
}
