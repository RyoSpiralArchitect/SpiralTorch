// SPDX-License-Identifier: AGPL-3.0-or-later
//! Condition the two detached temperatures on the selector's primary coordinate.
use super::*;

impl BlendPass<'_> {
    pub(in crate::causal_lm) fn pair_signals(&self) -> CausalLmResult<Vec<f32>> {
        let [b, h, q, _, _] = self.spec.shape();
        let f = self.blend.selector.stride() - 1;
        // Features are [batch, query, head, feature], including for KV suffixes.
        if self.features.len() != b * q * h * f {
            return Err("missing query selector features".into());
        }
        self.features
            .chunks_exact(q * h * f)
            .map(|row| {
                let last = &row[(q - 1) * h * f..];
                let mean = last
                    .chunks_exact(f)
                    .map(|head| f64::from(head[0]))
                    .sum::<f64>()
                    / h as f64;
                if !mean.is_finite() {
                    return Err("nonfinite pair signal".into());
                }
                Ok(mean as f32)
            })
            .collect()
    }
}

fn validate_signals(rows: usize, signals: &[f32]) -> CausalLmResult<()> {
    if signals.len() != rows || signals.iter().any(|s| !s.is_finite()) {
        return Err("expected one finite pair signal per row".into());
    }
    Ok(())
}

fn apply(
    cols: usize,
    logits: &[f32],
    pairs: &[[usize; 2]],
    signals: &[f32],
    [a, b, c, d]: [f64; 4],
) -> CausalLmResult<Vec<f32>> {
    rescale_by(logits, cols, pairs, |i| {
        if signals[i] < 0. {
            [a, b]
        } else {
            [c, d]
        }
    })
}

impl QueryGeometryBlend {
    /// One soft read: final logits `[B,V]` and one scalar per prompt. The scalar is
    /// the head mean of the first selector feature (signed Q projection for
    /// axis/direction/alignment, key tilt for tilt-only, bounded radius otherwise).
    pub fn forward_pair_rows(
        &self,
        ids: &[usize],
        shape: [usize; 2],
    ) -> CausalLmResult<(Tensor, Vec<f32>)> {
        self.read_rows(ids, shape, true, BlendMode::Soft, |pass| {
            pass.pair_signals()
        })
    }

    /// Fit two independent full-vocabulary KL optima. Return between, within
    /// for the negative branch, then between, within for the nonnegative branch.
    /// Both branches require training rows; negative zero counts as nonnegative.
    pub fn fit_routed_pair_scales(
        &self,
        rows: usize,
        logits: &[f32],
        teacher: &[f32],
        pairs: &[usize],
        signals: &[f32],
    ) -> CausalLmResult<[f64; 4]> {
        let cols = self.validate_fit(rows, logits, teacher, pairs)?;
        validate_signals(rows, signals)?;
        if !signals.iter().any(|&s| s < 0.) || !signals.iter().any(|&s| s >= 0.) {
            return Err("pair calibration requires both signal branches".into());
        }
        let pairs = pairs.as_chunks::<2>().0;
        let branch = |negative| {
            fit::fit_rows(cols, logits, teacher, pairs, false, |i| {
                (signals[i] < 0.) == negative
            })
        };
        let [a, b] = branch(true);
        let [c, d] = branch(false);
        let scales = [a, b, c, d];
        apply(cols, logits, pairs, signals, scales)?;
        Ok(scales)
    }

    /// Apply a frozen routed fit without reordering or pooling the logit rows.
    pub fn routed_pair_logits(
        &self,
        rows: usize,
        logits: &[f32],
        pairs: &[usize],
        signals: &[f32],
        scales: [f64; 4],
    ) -> CausalLmResult<Vec<f32>> {
        let cols = self.pair_mass_logit_count(1)?;
        if logits.len() != self.pair_mass_logit_count(rows)? {
            return Err("expected one logit row per prompt".into());
        }
        pair_mass::validate_pairs(cols, pairs)?;
        validate_signals(rows, signals)?;
        if !scales.iter().all(|s| (0.0..=4.0).contains(s)) {
            return Err("expected four fitted pair scales in [0,4]".into());
        }
        apply(cols, logits, pairs.as_chunks::<2>().0, signals, scales)
    }
}
