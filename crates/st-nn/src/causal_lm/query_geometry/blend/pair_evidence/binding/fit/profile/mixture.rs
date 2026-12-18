// SPDX-License-Identifier: AGPL-3.0-or-later
//! Convex calibration between frozen binding curves.
use super::*;
mod path;
mod retention;

// Evaluate the soft-label partition function, up to a row constant.
fn log_mass(row: &[(f64, f64)], weight: f64) -> f64 {
    let mut total = sum::Sum::default();
    for &(mass, slope) in row {
        total.add(mass * (weight * slope).exp());
    }
    total.value().ln()
}

// Rebase m exp(u d) along the segment u = start + fraction * (end - start).
fn rebase(row: &mut [(f64, f64)], [start, end]: [f64; 2]) {
    for (mass, slope) in row {
        *mass *= (start * *slope).exp();
        *slope *= end - start;
    }
}

fn validate(
    rows: usize,
    curves: [[f64; 3]; 2],
    coordinates: [Option<&[f64]>; 2],
) -> CausalLmResult<()> {
    if !curves
        .as_flattened()
        .iter()
        .all(|v| (-1.0..=1.0).contains(v))
        || curves[0][0] != curves[1][0]
    {
        return Err("expected two bounded binding curves with the same reference gain".into());
    }
    for t in coordinates {
        check_coordinates(rows, t)?;
    }
    Ok(())
}

impl ProfileTerms {
    fn fit_router(&self, route: &[f64]) -> [f64; 2] {
        if !self.has_span(|i, _| Some(route[i])) {
            return [solve(&self.terms, self.count, 0., 1.); 2];
        }
        fit_profile_from(&self.terms, self.count, route, 0.)
    }
}

impl QueryGeometryBlend {
    /// Learn the weight of the second of two frozen curves, sharing one
    /// unscaled binding map and scalar reference. Use calibration labels
    /// separate from those used to fit the curves. A flat loss selects zero.
    /// Each None coordinate means opposition, as in curved_binding_logits_on.
    #[allow(clippy::too_many_arguments)]
    pub fn fit_pair_binding_mix(
        &self,
        rows: usize,
        logits: &[f32],
        targets: &[usize],
        pairs: &[usize],
        features: &[f32],
        weights: &[f32],
        curves: [[f64; 3]; 2],
        coordinates: [Option<&[f64]>; 2],
    ) -> CausalLmResult<f64> {
        let data = self.mixture_terms(
            rows,
            logits,
            targets,
            pairs,
            features,
            weights,
            curves,
            coordinates,
        )?;
        Ok(solve(&data.terms, data.count, 0., 1.))
    }

    /// Fit the second curve's weight at route 0 and 1. The route is a
    /// separate label-free covariate in `[0,1]`, not either curve's axis.
    /// If it has no span on informative rows, repeat the scalar fit.
    #[allow(clippy::too_many_arguments)]
    pub fn fit_pair_binding_router(
        &self,
        rows: usize,
        logits: &[f32],
        targets: &[usize],
        pairs: &[usize],
        features: &[f32],
        weights: &[f32],
        curves: [[f64; 3]; 2],
        coordinates: [Option<&[f64]>; 2],
        route: &[f64],
    ) -> CausalLmResult<[f64; 2]> {
        check_coordinates(rows, Some(route))?;
        let data = self.mixture_terms(
            rows,
            logits,
            targets,
            pairs,
            features,
            weights,
            curves,
            coordinates,
        )?;
        Ok(data.fit_router(route))
    }

    /// Calibrate the same router on a distribution over two target tokens
    /// per row. The alternative receives probability p and the primary 1-p.
    /// Both tokens must be in the pair union, even at p=0 or p=1. The
    /// probabilities are supervision only, never input to the deployed route.
    #[allow(clippy::too_many_arguments)]
    pub fn fit_soft_pair_binding_router(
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
    ) -> CausalLmResult<[f64; 2]> {
        check_coordinates(rows, Some(route))?;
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
            coordinates,
        )?;
        Ok(data.fit_router(route))
    }

    #[allow(clippy::too_many_arguments)]
    fn soft_mixture_terms(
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
    ) -> CausalLmResult<ProfileTerms> {
        check_soft_labels(rows, alternatives, probabilities)?;
        let mut data = self.mixture_terms(
            rows,
            logits,
            targets,
            pairs,
            features,
            weights,
            curves,
            coordinates,
        )?;
        soften(&mut data, pairs, alternatives, probabilities)?;
        Ok(data)
    }
}

fn check_soft_labels(
    rows: usize,
    alternatives: &[usize],
    probabilities: &[f64],
) -> CausalLmResult<()> {
    if alternatives.len() != rows
        || probabilities.len() != rows
        || !probabilities.iter().all(|p| (0.0..=1.0).contains(p))
    {
        return Err("expected one alternative and one finite probability in [0, 1] per row".into());
    }
    Ok(())
}

fn soften(
    data: &mut ProfileTerms,
    pairs: &[usize],
    alternatives: &[usize],
    probabilities: &[f64],
) -> CausalLmResult<()> {
    for ((row, &id), &p) in data
        .terms
        .chunks_exact_mut(data.count)
        .zip(alternatives)
        .zip(probabilities)
    {
        let k = pairs
            .chunks_exact(2)
            .position(|pair| pair.contains(&id))
            .ok_or("alternative binding target outside pairs")?;
        // d is relative to the primary target. Subtracting p*d_alt
        // from every slope adds exactly -u*p*d_alt to log-sum-exp.
        // The remaining target-dependent offset is constant in u.
        let shift = p * row[k].1;
        for (_, d) in row {
            *d -= shift;
        }
    }
    Ok(())
}

impl QueryGeometryBlend {
    #[allow(clippy::too_many_arguments)]
    fn mixture_terms(
        &self,
        rows: usize,
        logits: &[f32],
        targets: &[usize],
        pairs: &[usize],
        features: &[f32],
        weights: &[f32],
        curves: [[f64; 3]; 2],
        coordinates: [Option<&[f64]>; 2],
    ) -> CausalLmResult<ProfileTerms> {
        validate(rows, curves, coordinates)?;
        let mut data = self.opposition_terms(rows, logits, targets, pairs, features, weights)?;
        let [left, right] = curves;
        let [x, y] = coordinates;
        for (i, (&c, row)) in data
            .x
            .iter()
            .zip(data.terms.chunks_exact_mut(data.count))
            .enumerate()
        {
            let a = opposition(c, left[0]);
            let first = curve_gain(left, x, i, a);
            let second = curve_gain(right, y, i, a);
            // m exp(((1-u) first + u second) d) =
            // (m exp(first d)) exp(u (second-first) d), relative to the label.
            for (m, d) in row {
                *m *= (first * *d).exp();
                *d *= second - first;
            }
        }
        Ok(data)
    }

    /// Interpolate the two gains before normalizing the pair union once.
    /// The output is not an arithmetic mean of probabilities or logits.
    #[allow(clippy::too_many_arguments)]
    pub fn mixed_binding_logits(
        &self,
        rows: usize,
        logits: &[f32],
        pairs: &[usize],
        features: &[f32],
        weights: &[f32],
        curves: [[f64; 3]; 2],
        coordinates: [Option<&[f64]>; 2],
        second_weight: f64,
    ) -> CausalLmResult<Vec<f32>> {
        validate(rows, curves, coordinates)?;
        if !(0.0..=1.0).contains(&second_weight) {
            return Err("expected a finite second weight in [0, 1]".into());
        }
        self.check_binding_map(weights)?;
        self.binding(rows, logits, pairs, features)?.apply(
            logits,
            weights,
            Profile::Mixed(curves, coordinates, MixWeight::Fixed(second_weight), None),
            None,
        )
    }

    /// Interpolate between two fitted mixture weights, then apply one gain
    /// and one normalization per row. Both endpoints are always validated.
    #[allow(clippy::too_many_arguments)]
    pub fn routed_binding_mix_logits(
        &self,
        rows: usize,
        logits: &[f32],
        pairs: &[usize],
        features: &[f32],
        weights: &[f32],
        curves: [[f64; 3]; 2],
        coordinates: [Option<&[f64]>; 2],
        route: &[f64],
        endpoints: [f64; 2],
    ) -> CausalLmResult<Vec<f32>> {
        validate(rows, curves, coordinates)?;
        check_coordinates(rows, Some(route))?;
        if !endpoints.iter().all(|v| (0.0..=1.0).contains(v)) {
            return Err("expected two finite mixture weights in [0, 1]".into());
        }
        self.check_binding_map(weights)?;
        self.binding(rows, logits, pairs, features)?.apply(
            logits,
            weights,
            Profile::Mixed(
                curves,
                coordinates,
                MixWeight::Routed(endpoints, route),
                None,
            ),
            None,
        )
    }
}
