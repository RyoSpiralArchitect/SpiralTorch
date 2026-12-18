// SPDX-License-Identifier: AGPL-3.0-or-later
//! One path fraction at the midpoint and another at either edge.
use super::*;

impl QueryGeometryBlend {
    /// Move from start to end with a fraction interpolated by distance from
    /// the span midpoint. At and beyond either bound use the edge fraction.
    pub fn radial_binding_path_mix_weights(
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
            PathAxis::Radius,
        )
    }

    /// Fit two fractions on separate calibration rows. Positions are
    /// label-free pre-binding coordinates, not probabilities of the target.
    /// Returns `[center, edge, mean CE saved vs start in nats]`. Retain the
    /// scalar fit if the radius is uninformative or saves <= 1e-12 extra.
    #[allow(clippy::too_many_arguments)]
    pub fn fit_soft_pair_binding_radial_path(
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
            PathAxis::Radius,
        )
    }
}
