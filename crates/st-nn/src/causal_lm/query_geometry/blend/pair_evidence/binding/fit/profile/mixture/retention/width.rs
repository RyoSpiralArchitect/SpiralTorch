// SPDX-License-Identifier: AGPL-3.0-or-later
//! Select the inner transition on a separate soft-label calibration batch.
use super::*;

const BINS: usize = 32;
const TIE_NATS: f64 = 1e-12;

impl QueryGeometryBlend {
    /// Select a shared center width while keeping both routers and the
    /// retention fractions frozen. Use calibration rows, not check labels.
    /// Returns `[width, mean token CE improvement over width 1 in nats]`.
    /// Widths are 0, 1/32, ..., 1. Prefer the widest within 1e-12 of best.
    /// An uninformative batch therefore returns `[1, 0]`.
    #[allow(clippy::too_many_arguments)]
    pub fn fit_soft_pair_binding_width(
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
        curve_coordinates: [Option<&[f64]>; 2],
        route: &[f64],
        routers: [[f64; 2]; 2],
        coordinates: &[f64],
        knots: [f64; 4],
        retention: [f64; 2],
    ) -> CausalLmResult<[f64; 2]> {
        self.pair_mass_logit_count(rows)?;
        support::check_routers(rows, route, routers, coordinates)?;
        check_retention(retention)?;
        let width = |i: usize| i as f64 / BINS as f64;
        let windows = (0..=BINS)
            .map(|i| transition_windows(knots, width(i)))
            .collect::<CausalLmResult<Vec<_>>>()?;
        let data = self.soft_mixture_terms(
            rows,
            logits,
            targets,
            alternatives,
            probabilities,
            pairs,
            features,
            weights,
            curves,
            curve_coordinates,
        )?;
        let mut gains: [sum::Sum; BINS + 1] = std::array::from_fn(|_| sum::Sum::default());
        for ((&x, &t), row) in route
            .iter()
            .zip(coordinates)
            .zip(data.terms.chunks_exact(data.count))
        {
            let [lo, hi] = windows[BINS][1];
            if t <= lo || t >= hi {
                continue;
            }
            let ends = routed_pair(routers, x);
            let weight =
                |i: usize| MixWeight::routed(ends, anchored_fraction(t, &windows[i], retention));
            let original = weight(BINS);
            // The terms already subtract the soft target slope. The union
            // normalizer and the target offsets cancel across widths.
            let reference = log_mass(row, original);
            for (i, gain) in gains[..BINS].iter_mut().enumerate() {
                let w = weight(i);
                if w != original {
                    gain.add(reference - log_mass(row, w));
                }
            }
        }
        let means = gains.map(|g| g.value() / rows as f64);
        if !means.iter().all(|v| v.is_finite()) {
            return Err("non-finite binding width gain".into());
        }
        let best = means.iter().copied().fold(0., f64::max);
        let i = means
            .iter()
            .rposition(|&v| best - v <= TIE_NATS)
            .expect("the grid contains the finite maximum");
        Ok([width(i), means[i]])
    }
}
