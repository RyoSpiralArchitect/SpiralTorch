// SPDX-License-Identifier: AGPL-3.0-or-later
//! Calibrate movement along row-specific paths between frozen routers.
use super::*;
mod focus;
mod lift;
mod radial;
mod signed;

enum PathAxis {
    Radius,
    Signed,
}

fn profile_axis(
    axis: PathAxis,
    rows: usize,
    positions: &[f64],
    span: [f64; 2],
) -> CausalLmResult<Vec<f64>> {
    check_coordinates(rows, Some(positions))?;
    let [lo, hi] = span;
    let mid = (lo + hi) * 0.5;
    if !(0. <= lo && lo < mid && mid < hi && hi <= 1.) {
        return Err("expected two ordered path bounds in [0, 1] with a distinct midpoint".into());
    }
    Ok(positions
        .iter()
        .map(|&x| {
            let x = x.clamp(lo, hi);
            match axis {
                PathAxis::Radius if x < mid => (mid - x) / (mid - lo),
                PathAxis::Radius => (x - mid) / (hi - mid),
                // Measure from lo directly so positions near lo do not
                // disappear through cancellation in (1 - radius) / 2.
                PathAxis::Signed if x < mid => 0.5 * ((x - lo) / (mid - lo)),
                PathAxis::Signed => 0.5 + 0.5 * ((x - mid) / (hi - mid)),
            }
        })
        .collect())
}

impl QueryGeometryBlend {
    #[allow(clippy::too_many_arguments)]
    fn path_profile_weights(
        &self,
        rows: usize,
        start: &[f64],
        end: &[f64],
        positions: &[f64],
        span: [f64; 2],
        fractions: [f64; 2],
        axis: PathAxis,
    ) -> CausalLmResult<Vec<f64>> {
        self.check_binding_path(rows, start, end)?;
        if !fractions.iter().all(|v| (0.0..=1.0).contains(v)) {
            return Err("expected two finite path fractions in [0, 1]".into());
        }
        let mut weights = profile_axis(axis, rows, positions, span)?;
        for ((r, &a), &b) in weights.iter_mut().zip(start).zip(end) {
            *r = MixWeight::routed([a, b], MixWeight::routed(fractions, *r));
        }
        Ok(weights)
    }

    #[allow(clippy::too_many_arguments)]
    fn fit_path_profile(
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
        axis: PathAxis,
    ) -> CausalLmResult<[f64; 3]> {
        self.pair_mass_logit_count(rows)?;
        let levels = profile_axis(axis, rows, positions, span)?;
        let data = self.path_terms(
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
        )?;
        let [common, gain] = data.fit_common_path()?;
        let fallback = [common, common, gain];
        if !data.has_span(|i, _| Some(levels[i])) {
            return Ok(fallback);
        }
        let fractions = fit_profile_from(&data.terms, data.count, &levels, 0.);
        let saved = data.path_gain(MixWeight::Routed(fractions, &levels))?;
        if saved <= gain + 1e-12 {
            return Ok(fallback);
        }
        Ok([fractions[0], fractions[1], saved])
    }

    fn check_binding_path(&self, rows: usize, start: &[f64], end: &[f64]) -> CausalLmResult<()> {
        self.pair_mass_logit_count(rows)?;
        check_coordinates(rows, Some(start))?;
        check_coordinates(rows, Some(end))
    }

    /// Interpolate between two label-free vectors of mixture weights. Pass
    /// the result to routed_binding_mix_logits with endpoints `[0, 1]`.
    pub fn binding_path_mix_weights(
        &self,
        rows: usize,
        start: &[f64],
        end: &[f64],
        fraction: f64,
    ) -> CausalLmResult<Vec<f64>> {
        self.check_binding_path(rows, start, end)?;
        if !(0.0..=1.0).contains(&fraction) {
            return Err("expected a finite path fraction in [0, 1]".into());
        }
        Ok(start
            .iter()
            .zip(end)
            .map(|(&a, &b)| MixWeight::routed([a, b], fraction))
            .collect())
    }

    /// Fit a single fraction on separate calibration rows. The start and
    /// end routers must mix the same two curves, before log normalization.
    /// Returns `[fraction, mean token CE improvement over start in nats]`.
    /// If there is no measurable improvement (<= 1e-12), keep the start.
    #[allow(clippy::too_many_arguments)]
    pub fn fit_soft_pair_binding_path(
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
    ) -> CausalLmResult<[f64; 2]> {
        let data = self.path_terms(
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
        )?;
        data.fit_common_path()
    }

    #[allow(clippy::too_many_arguments)]
    fn path_terms(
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
    ) -> CausalLmResult<ProfileTerms> {
        self.check_binding_path(rows, start, end)?;
        let mut data = self.soft_mixture_terms(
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
        )?;
        for ((&a, &b), row) in start
            .iter()
            .zip(end)
            .zip(data.terms.chunks_exact_mut(data.count))
        {
            rebase(row, [a, b]);
        }
        Ok(data)
    }
}

impl ProfileTerms {
    fn fit_common_path(&self) -> CausalLmResult<[f64; 2]> {
        // The second derivative is a sum of within-row slope variances,
        // even when different rows move in opposite directions.
        let fraction = solve(&self.terms, self.count, 0., 1.);
        if fraction == 0. {
            return Ok([0., 0.]);
        }
        let mean = self.path_gain(MixWeight::Fixed(fraction))?;
        Ok(if mean <= 1e-12 {
            [0., 0.]
        } else {
            [fraction, mean]
        })
    }

    fn path_gain(&self, fractions: MixWeight<'_>) -> CausalLmResult<f64> {
        let mut gain = sum::Sum::default();
        for (i, row) in self.terms.chunks_exact(self.count).enumerate() {
            gain.add(log_mass(row, 0.) - log_mass(row, fractions.at(i)));
        }
        let mean = gain.value() / self.x.len() as f64;
        if !mean.is_finite() || mean < -1e-12 {
            return Err("invalid binding path gain".into());
        }
        Ok(mean)
    }
}
