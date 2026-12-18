// SPDX-License-Identifier: AGPL-3.0-or-later
//! Let a frozen mixture travel beyond both experts toward positive unit gain.
use super::*;

impl QueryGeometryBlend {
    /// Fit one fraction in `[0, 1]` on separate calibration rows. For each
    /// row, route is the second curve's weight and exposure is the maximum
    /// fraction of the remaining distance to +1. Both must be label-free.
    /// Returns `[fraction, mean token CE improvement over the frozen route]`.
    #[allow(clippy::too_many_arguments)]
    pub fn fit_soft_pair_binding_lift(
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
        route: &[f64],
        exposure: &[f64],
    ) -> CausalLmResult<[f64; 2]> {
        self.check_binding_path(rows, route, exposure)?;
        validate(rows, curves, coordinates)?;
        check_soft_labels(rows, alternatives, probabilities)?;
        let mut data = self.opposition_terms(rows, logits, targets, pairs, features, weights)?;
        let weight = MixWeight::Routed([0., 1.], route);
        for (i, (&c, row)) in data
            .x
            .iter()
            .zip(data.terms.chunks_exact_mut(data.count))
            .enumerate()
        {
            let base = mixed_gain(curves, coordinates, weight, i, c);
            // Absorb the base into the masses. Scale the residual slope
            // directly so a small exposure is not subtracted back out.
            for (mass, slope) in row {
                *mass *= (base * *slope).exp();
                *slope *= exposure[i] * (1. - base);
            }
        }
        soften(&mut data, pairs, alternatives, probabilities)?;
        data.fit_common_path()
    }

    /// Move the routed gain g toward +1 by fraction * exposure per row.
    /// Zero exposure preserves the original mixture. Normalize only once.
    #[allow(clippy::too_many_arguments)]
    pub fn lifted_binding_mix_logits(
        &self,
        rows: usize,
        logits: &[f32],
        pairs: &[usize],
        features: &[f32],
        weights: &[f32],
        curves: [[f64; 3]; 2],
        coordinates: [Option<&[f64]>; 2],
        route: &[f64],
        exposure: &[f64],
        fraction: f64,
    ) -> CausalLmResult<Vec<f32>> {
        self.check_binding_path(rows, route, exposure)?;
        validate(rows, curves, coordinates)?;
        if !(0.0..=1.0).contains(&fraction) {
            return Err("expected a finite lift fraction in [0, 1]".into());
        }
        self.check_binding_map(weights)?;
        let weight = MixWeight::Routed([0., 1.], route);
        let lift = Lift { exposure, fraction };
        self.binding(rows, logits, pairs, features)?.apply(
            logits,
            weights,
            Profile::Mixed(curves, coordinates, weight, Some(lift)),
            None,
        )
    }
}
