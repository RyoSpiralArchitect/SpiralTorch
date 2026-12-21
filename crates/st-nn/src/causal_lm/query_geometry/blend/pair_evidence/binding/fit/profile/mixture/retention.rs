// SPDX-License-Identifier: AGPL-3.0-or-later
//! Fit a bounded displacement between two already calibrated routers.
use super::*;
mod width;

// Affinity measurements round-trip through f32 logits. Keep a small flat
// region on both sides of each knot instead of testing for exact equality.
const KNOT_PAD: f64 = 1e-6;

fn transition_windows(knots: [f64; 4], width: f64) -> CausalLmResult<[[f64; 2]; 3]> {
    let mut windows = std::array::from_fn(|i| [knots[i] + KNOT_PAD, knots[i + 1] - KNOT_PAD]);
    if !knots.iter().all(|v| (0.0..=1.0).contains(v)) || windows.iter().any(|[lo, hi]| lo >= hi) {
        return Err("expected four ordered knots in [0, 1] with disjoint 1e-6 plateaus".into());
    }
    if !(0.0..=1.0).contains(&width) {
        return Err("expected a finite center width in [0, 1]".into());
    }
    // Leave the original arithmetic untouched for the full-width path.
    if width < 1. {
        let [lo, hi] = windows[1];
        let mid = (knots[1] + knots[2]) * 0.5;
        let left = mid - (mid - lo) * width;
        let right = mid + (hi - mid) * width;
        if mid <= lo || mid >= hi || (width > 0. && (left >= mid || right <= mid)) {
            return Err("center transition too narrow to resolve".into());
        }
        windows[1] = [left, right];
    }
    Ok(windows)
}

fn anchored_fraction(t: f64, windows: &[[f64; 2]; 3], retention: [f64; 2]) -> f64 {
    let values = [1., retention[0], retention[1], 1.];
    for (i, &[start, end]) in windows.iter().enumerate() {
        // A zero-width interval switches to the upper side at equality.
        if t < start {
            return values[i];
        }
        if t < end {
            return MixWeight::routed([values[i], values[i + 1]], (t - start) / (end - start));
        }
    }
    1.
}

fn check_retention(retention: [f64; 2]) -> CausalLmResult<()> {
    if !retention.iter().all(|v| (0.0..=1.0).contains(v)) {
        return Err("expected two finite retention fractions in [0, 1]".into());
    }
    Ok(())
}

fn routed_pair([pooled, conditional]: [[f64; 2]; 2], x: f64) -> [f64; 2] {
    [
        MixWeight::routed(pooled, x),
        MixWeight::routed(conditional, x),
    ]
}

fn apply_retention(
    rows: usize,
    route: &[f64],
    routers: [[f64; 2]; 2],
    coordinates: &[f64],
    retention: [f64; 2],
    fraction: impl Fn(f64) -> f64,
) -> CausalLmResult<Vec<f64>> {
    support::check_routers(rows, route, routers, coordinates)?;
    check_retention(retention)?;
    Ok(route
        .iter()
        .zip(coordinates)
        .map(|(&x, &t)| MixWeight::routed(routed_pair(routers, x), fraction(t)))
        .collect())
}

impl QueryGeometryBlend {
    /// Learn how far to move from the pooled router to the conditional one.
    /// Both routers use `route`. The two returned fractions correspond to
    /// `levels` 0 and 1; intermediate levels are fitted jointly. Use separate
    /// calibration labels, not the answers to the deployment examples.
    #[allow(clippy::too_many_arguments)]
    pub fn fit_soft_pair_binding_retention(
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
        routers: [[f64; 2]; 2],
        levels: &[f64],
    ) -> CausalLmResult<[f64; 2]> {
        self.pair_mass_logit_count(rows)?;
        support::check_routers(rows, route, routers, levels)?;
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
        for (&x, row) in route.iter().zip(data.terms.chunks_exact_mut(data.count)) {
            rebase(row, routed_pair(routers, x));
        }
        Ok(data.fit_router(levels))
    }

    /// Return per-row weights for routed_binding_mix_logits with endpoints
    /// `[0, 1]`. Both the original route and retention level are label-free.
    pub fn retained_binding_mix_weights(
        &self,
        rows: usize,
        route: &[f64],
        routers: [[f64; 2]; 2],
        levels: &[f64],
        retention: [f64; 2],
    ) -> CausalLmResult<Vec<f64>> {
        self.pair_mass_logit_count(rows)?;
        apply_retention(rows, route, routers, levels, retention, |t| {
            MixWeight::routed(retention, t)
        })
    }

    /// Preserve the conditional router at the outer anchors and beyond.
    /// At the two inner calibration knots use the fitted low/high fractions.
    /// Each row interpolates independently between the four plateaus (radius
    /// 1e-6). Pass pre-binding coordinates, not the binary calibration labels.
    /// Use the result as a route with identity endpoints `[0, 1]`.
    pub fn anchored_binding_mix_weights(
        &self,
        rows: usize,
        route: &[f64],
        routers: [[f64; 2]; 2],
        coordinates: &[f64],
        knots: [f64; 4],
        retention: [f64; 2],
    ) -> CausalLmResult<Vec<f64>> {
        self.anchored_binding_mix_weights_with_width(
            rows,
            route,
            routers,
            coordinates,
            knots,
            retention,
            1.,
        )
    }

    /// Scale only the transition between the two inner plateaus. A width of
    /// 1 reproduces [Self::anchored_binding_mix_weights]. At 0, coordinates
    /// below the inner midpoint use the low fraction and ties use the high
    /// fraction. The two outer ramps and their anchor protection never move.
    #[allow(clippy::too_many_arguments)]
    pub fn anchored_binding_mix_weights_with_width(
        &self,
        rows: usize,
        route: &[f64],
        routers: [[f64; 2]; 2],
        coordinates: &[f64],
        knots: [f64; 4],
        retention: [f64; 2],
        center_width: f64,
    ) -> CausalLmResult<Vec<f64>> {
        self.pair_mass_logit_count(rows)?;
        let windows = transition_windows(knots, center_width)?;
        apply_retention(rows, route, routers, coordinates, retention, |t| {
            anchored_fraction(t, &windows, retention)
        })
    }
}
