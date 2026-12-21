// SPDX-License-Identifier: AGPL-3.0-or-later
//! Keep the direction of the displacement from the span midpoint.
use super::*;

impl QueryGeometryBlend {
    /// Interpolate `[low, high]` fractions from left to right across the span.
    /// A position outside the span uses the nearest endpoint fraction.
    pub fn signed_binding_path_mix_weights(
        &self,
        rows: usize,
        start: &[f64],
        end: &[f64],
        positions: &[f64],
        span: [f64; 2],
        fractions: [f64; 2],
    ) -> CausalLmResult<Vec<f64>> {
        self.path_profile_weights(
            rows,
            start,
            end,
            positions,
            span,
            fractions,
            PathAxis::Signed,
        )
    }

    /// Fit two fractions on separate calibration rows. Positions are
    /// label-free pre-binding coordinates, not probabilities of the target.
    /// Returns `[low, high, mean CE saved vs start in nats]`. Retain the
    /// scalar fit if the signed position is uninformative or saves <= 1e-12 extra.
    #[allow(clippy::too_many_arguments)]
    pub fn fit_soft_pair_binding_signed_path(
        &self,
        rows: usize,
        logits: &[f32],
        targets: &[usize],
        alternatives: &[usize],
        probabilities: &[f64],
        pairs: &[usize],
        features: &[f32],
        weights: &[f32],
        curves: [[f64; 3]; 2],
        coordinates: [Option<&[f64]>; 2],
        start: &[f64],
        end: &[f64],
        positions: &[f64],
        span: [f64; 2],
    ) -> CausalLmResult<[f64; 3]> {
        self.fit_path_profile(
            rows,
            logits,
            targets,
            alternatives,
            probabilities,
            pairs,
            features,
            weights,
            curves,
            coordinates,
            start,
            end,
            positions,
            span,
            PathAxis::Signed,
        )
    }
}
