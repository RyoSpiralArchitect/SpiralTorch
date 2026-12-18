// SPDX-License-Identifier: AGPL-3.0-or-later
//! Bind a cue to two candidate slots without changing the source odds within a pair.
use super::*;
mod alignment;
mod fit;
mod transport;
pub use fit::QueryBindingCalibration;
pub use transport::QueryBindingTransport;

fn check_positions(steps: usize, [cue, left, right]: [usize; 3]) -> CausalLmResult<()> {
    if cue.max(left).max(right) >= steps || cue == left || cue == right || left == right {
        return Err("expected distinct cue, left and right positions in the prefix".into());
    }
    Ok(())
}

fn norm(v: &[f32]) -> f64 {
    v.iter().map(|&x| f64::from(x).powi(2)).sum::<f64>().sqrt()
}

impl QueryGeometryBlend {
    pub(in crate::causal_lm::query_geometry::blend) fn check_binding_map(
        &self,
        weights: &[f32],
    ) -> CausalLmResult<()> {
        Self::validate_binding_weights(self.binding_weight_count()?, weights)
    }

    pub(in crate::causal_lm::query_geometry::blend) fn validate_binding_weights(
        count: usize,
        weights: &[f32],
    ) -> CausalLmResult<()> {
        if weights.len() != count || !(0.0..=8.00001).contains(&norm(weights)) {
            return Err("expected a finite binding map with norm at most eight".into());
        }
        Ok(())
    }

    pub(in crate::causal_lm) fn binding_expert(&self) -> CausalLmResult<usize> {
        self.experts
            .iter()
            .position(|g| !matches!(g.source, Source::Axis(_) | Source::Energy))
            .ok_or_else(|| "binding requires an expert with full query coordinates".into())
    }

    /// One row-major `[heads, head_width, head_width]` bilinear map.
    pub fn binding_weight_count(&self) -> CausalLmResult<usize> {
        let m = &self.experts[0].model;
        let c = &m.config;
        product(
            &[c.width, c.width / c.heads],
            MAX_VALUES.min(m.limits.max_parameter_elements),
            "binding weights",
        )
    }

    /// Row layout: cue Q, left - right Q, then one signed value per answer pair.
    pub fn binding_feature_count(&self, rows: usize, pair_ids: usize) -> CausalLmResult<usize> {
        let n = self.pair_mass_logit_count(rows)?;
        if pair_ids == 0 || !pair_ids.is_multiple_of(2) || pair_ids > n / rows {
            return Err("expected ordered token pairs".into());
        }
        let m = &self.experts[0].model;
        product(
            &[rows, self.binding_weight_count()?],
            16 * MAX_VALUES,
            "binding work",
        )?;
        product(
            &[rows, 2 * m.config.width + pair_ids / 2],
            MAX_VALUES.min(m.limits.max_activation_elements),
            "binding features",
        )
    }

    pub(in crate::causal_lm::query_geometry::blend) fn check_binding_features(
        &self,
        rows: usize,
        pair_ids: usize,
        features: &[f32],
    ) -> CausalLmResult<()> {
        if features.len() != self.binding_feature_count(rows, pair_ids)?
            || !features.iter().all(|x| x.abs() <= 1.)
        {
            return Err("expected bounded binding features".into());
        }
        let width = self.experts[0].model.config.width;
        for row in features.chunks_exact(features.len() / rows) {
            if norm(&row[..width]) > 1.000001 || norm(&row[width..2 * width]) > 1.000001 {
                return Err("binding coordinates exceed unit norm".into());
            }
        }
        Ok(())
    }

    /// Half the range of projected slot support across answer pairs per row.
    /// This label-free coordinate in `[0, 1]` ignores common shifts and slot
    /// orientation. A single pair or constant support has zero spread.
    /// Accepts both forward_pair_binding and cached pair_binding_features.
    pub fn binding_item_spreads(
        &self,
        rows: usize,
        pairs: &[usize],
        features: &[f32],
    ) -> CausalLmResult<Vec<f64>> {
        self.pair_contrast_count(rows, pairs)?;
        self.check_binding_features(rows, pairs.len(), features)?;
        let start = 2 * self.experts[0].model.config.width;
        Ok(features
            .chunks_exact(features.len() / rows)
            .map(|row| {
                let mut low = row[start];
                let mut high = low;
                for &v in &row[start + 1..] {
                    low = low.min(v);
                    high = high.max(v);
                }
                (f64::from(high) - f64::from(low)) * 0.5
            })
            .collect())
    }

    /// One soft read: as forward_pair_evidence, plus binding features for
    /// zero-based `[cue, left, right]` positions shared across the batch.
    #[allow(clippy::type_complexity)]
    pub fn forward_pair_binding(
        &self,
        ids: &[usize],
        shape: [usize; 2],
        pairs: &[usize],
        positions: [usize; 3],
    ) -> CausalLmResult<(Tensor, Vec<f32>, Vec<f32>, Vec<f32>)> {
        self.binding_feature_count(shape[0], pairs.len())?;
        self.pair_contrast_count(shape[0], pairs)?;
        check_positions(shape[1], positions)?;
        let probe = PairProbe {
            pairs,
            positions: Some(BindingSites::Pair(positions)),
        };
        let (logits, (s, v, f)) =
            self.read_with_probe(ids, shape, true, BlendMode::Soft, Some(probe), |pass| {
                Ok((pass.pair_signals()?, pass.contrasts, pass.binding_features))
            })?;
        Ok((logits, s, v, f))
    }

    pub(in crate::causal_lm) fn binding_features(
        &self,
        rows: usize,
        history: &QueryHistory,
        values: &[f32],
        pairs: &[usize],
        positions: [usize; 3],
    ) -> CausalLmResult<Vec<f32>> {
        let count = self.binding_feature_count(rows, pairs.len())?;
        self.pair_contrast_count(rows, pairs)?;
        let gate = &self.experts[0];
        let model = &gate.model;
        let width = model.config.width;
        let dim = width / model.config.heads;
        let steps = history.steps;
        check_positions(steps, positions)?;
        let [cue, left, right] = positions;
        if rows.checked_mul(steps).and_then(|n| n.checked_mul(width)) != Some(values.len())
            || history.sources.len() != values.len()
        {
            return Err("invalid head-major binding history".into());
        }
        let mut out = vec![0.; count];
        let mut diff = vec![0.; rows * width];
        // Q and V share [batch, head, time, dim]. Normalize whole vectors,
        // not individual heads: their relative amplitudes carry information.
        for (r, row) in out.chunks_exact_mut(count / rows).enumerate() {
            for j in 0..width {
                let at = |t| (r * width + (j / dim) * dim) * steps + t * dim + j % dim;
                row[j] = history.sources[at(cue)];
                row[j + width] = history.sources[at(left)] - history.sources[at(right)];
                diff[r * width + j] = values[at(left)] - values[at(right)];
            }
            for v in row[..2 * width].chunks_exact_mut(width) {
                let scale = norm(v);
                if !scale.is_finite() {
                    return Err("nonfinite binding coordinate".into());
                }
                if scale > 0. {
                    for a in v {
                        *a = (f64::from(*a) / scale) as f32;
                    }
                }
            }
        }
        if !diff.iter().all(|v| v.is_finite()) {
            return Err("nonfinite binding value difference".into());
        }
        self.fill_item_supports(rows, pairs, diff, &mut out)?;
        Ok(out)
    }

    fn fill_item_supports(
        &self,
        rows: usize,
        pairs: &[usize],
        diff: Vec<f32>,
        out: &mut [f32],
    ) -> CausalLmResult<()> {
        let gate = &self.experts[0];
        let model = &gate.model;
        let width = model.config.width;
        let projected = model.project_attention_displacement(
            gate.config.layer,
            &Tensor::from_vec(rows, width, diff)?,
        )?;
        let tokens = self.token_rows()?;
        for (row, delta) in out
            .chunks_exact_mut(2 * width + pairs.len() / 2)
            .zip(projected.data().chunks_exact(width))
        {
            for (dst, &[a, b]) in row[2 * width..].iter_mut().zip(pairs.as_chunks::<2>().0) {
                let mut gap = sum::Sum::default();
                for (j, &v) in delta.iter().enumerate() {
                    let centroid =
                        0.5 * (f64::from(tokens[a * width + j]) + f64::from(tokens[b * width + j]));
                    gap.add(centroid * f64::from(v));
                }
                *dst = bounded_support(gap.value())?;
            }
        }
        Ok(())
    }
}

fn bounded_support(d: f64) -> CausalLmResult<f32> {
    if !d.is_finite() {
        return Err("nonfinite binding support".into());
    }
    Ok((d / d.hypot(1.)) as f32)
}
