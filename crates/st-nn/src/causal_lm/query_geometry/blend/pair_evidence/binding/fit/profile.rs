// SPDX-License-Identifier: AGPL-3.0-or-later
//! Conditional calibration using the pre-binding decoder's signed V support.
use super::*;
mod coordinate;
mod design;
mod mixture;
mod support;
pub(super) use coordinate::check_coordinates;
use coordinate::coordinate;

fn interpolate([low, high]: [f64; 2], x: f64) -> f64 {
    (1. - x) * low + x * high
}

#[derive(Clone, Copy)]
pub(super) enum Axis {
    Commitment,
    Concordance,
    Opposition,
}

#[derive(Clone, Copy)]
pub(super) enum Profile<'a> {
    Linear(Axis, [f64; 2]),
    Curve([f64; 3], Option<&'a [f64]>),
    Mixed(
        [[f64; 3]; 2],
        [Option<&'a [f64]>; 2],
        MixWeight<'a>,
        Option<Lift<'a>>,
    ),
}

#[derive(Clone, Copy)]
pub(super) struct Lift<'a> {
    exposure: &'a [f64],
    fraction: f64,
}

#[derive(Clone, Copy)]
pub(super) enum MixWeight<'a> {
    Fixed(f64),
    Routed([f64; 2], &'a [f64]),
}

impl MixWeight<'_> {
    fn routed(ends: [f64; 2], x: f64) -> f64 {
        if ends[0] == ends[1] {
            ends[0]
        } else {
            interpolate(ends, x)
        }
    }

    fn at(self, i: usize) -> f64 {
        match self {
            Self::Fixed(u) => u,
            Self::Routed(ends, route) => Self::routed(ends, route[i]),
        }
    }
}

fn curve_gain([r, low, high]: [f64; 3], t: Option<&[f64]>, i: usize, a: f64) -> f64 {
    if a == 0. || (r == low && r == high) {
        return r;
    }
    let h = if low == high {
        low
    } else {
        interpolate([low, high], coordinate(t, i, a))
    };
    interpolate([r, h], a)
}

fn mixed_gain(
    [left, right]: [[f64; 3]; 2],
    [x, y]: [Option<&[f64]>; 2],
    weight: MixWeight<'_>,
    i: usize,
    c: f64,
) -> f64 {
    let a = opposition(c, left[0]);
    let first = curve_gain(left, x, i, a);
    let second = curve_gain(right, y, i, a);
    MixWeight::routed([first, second], weight.at(i))
}

impl Profile<'_> {
    pub(super) fn is_constant(&self) -> bool {
        let gains = self.gains();
        !matches!(self, Self::Mixed(_, _, _, Some(_))) && gains[1..].iter().all(|&g| g == gains[0])
    }

    pub(super) fn gains(&self) -> &[f64] {
        match self {
            Self::Linear(_, gains) => gains,
            Self::Curve(gains, _) => gains,
            Self::Mixed(gains, _, _, _) => gains.as_flattened(),
        }
    }

    pub(super) fn gain(self, i: usize, moment: f64, score: f64) -> f64 {
        match self {
            Self::Linear(axis, gains) => axis.gain(gains, moment, score),
            Self::Curve(g, t) => {
                let a = opposition(concordance(moment, score), g[0]);
                curve_gain(g, t, i, a)
            }
            Self::Mixed(curves, axes, weight, lift) => {
                let base = mixed_gain(curves, axes, weight, i, concordance(moment, score));
                lift.map_or(base, |l| {
                    MixWeight::routed([base, 1.], l.exposure[i] * l.fraction)
                })
            }
        }
    }
}

fn concordance(moment: f64, score: f64) -> f64 {
    // Both signs reverse on a slot swap. A zero map has no orientation.
    if score == 0. {
        0.
    } else {
        moment * score.signum()
    }
}

impl Axis {
    fn statistic(self, moment: f64, score: f64) -> f64 {
        match self {
            Self::Commitment => moment.abs(),
            Self::Concordance => 0.5 * (1. + concordance(moment, score)),
            // The sign of the reference is unknown until the first fit.
            Self::Opposition => concordance(moment, score),
        }
    }

    fn gain(self, gains: [f64; 2], moment: f64, score: f64) -> f64 {
        let x = self.statistic(moment, score);
        match self {
            Self::Opposition => interpolate(gains, opposition(x, gains[0])),
            _ => interpolate(gains, x),
        }
    }
}

fn opposition(c: f64, reference: f64) -> f64 {
    if reference == 0. {
        return 0.;
    }
    (-reference.signum() * c).max(0.)
}

impl Binding<'_> {
    pub(super) fn moment(&self, logits: &[f32], features: &[f32]) -> f64 {
        let mut moment = sum::Sum::default();
        let mut mass = sum::Sum::default();
        for (m, &v) in self.masses(logits).zip(&features[2 * self.width..]) {
            moment.add(m * f64::from(v));
            mass.add(m);
        }
        (moment.value() / mass.value()).clamp(-1., 1.)
    }
}

impl QueryGeometryBlend {
    /// Absolute mean signed slot support under the decoder distribution
    /// conditioned on the answer pairs. Not a probability of correctness.
    pub fn binding_pair_commitments(
        &self,
        rows: usize,
        logits: &[f32],
        pairs: &[usize],
        features: &[f32],
    ) -> CausalLmResult<Vec<f64>> {
        let data = self.binding(rows, logits, pairs, features)?;
        Ok(logits
            .chunks_exact(data.cols)
            .zip(data.rows())
            .map(|(z, f)| data.moment(z, f).abs())
            .collect())
    }

    /// Signed mean slot support oriented by the unscaled binding map.
    /// Negative means opposition, positive means agreement; zero includes
    /// zero contraction. This is not a probability of correctness.
    pub fn binding_pair_concordances(
        &self,
        rows: usize,
        logits: &[f32],
        pairs: &[usize],
        features: &[f32],
        weights: &[f32],
    ) -> CausalLmResult<Vec<f64>> {
        self.check_binding_map(weights)?;
        let data = self.binding(rows, logits, pairs, features)?;
        let map: Vec<_> = weights.iter().copied().map(f64::from).collect();
        Ok(logits
            .chunks_exact(data.cols)
            .zip(data.rows())
            .map(|(z, f)| concordance(data.moment(z, f), data.score(f, &map)))
            .collect())
    }

    /// Fit two signed endpoints in `[-1,1]` by token CE on labeled training
    /// rows. The supplied map is frozen. Use the same map at inference.
    pub fn fit_pair_binding_profile(
        &self,
        rows: usize,
        logits: &[f32],
        targets: &[usize],
        pairs: &[usize],
        features: &[f32],
        weights: &[f32],
    ) -> CausalLmResult<[f64; 2]> {
        self.check_binding_map(weights)?;
        let data = self.binding(rows, logits, pairs, features)?;
        data.fit(logits, targets, weights, Axis::Commitment)
    }

    /// Fit signed gains at concordance -1 and +1 respectively. Use only
    /// training labels, and pass the same frozen map to concordant_binding_logits.
    pub fn fit_pair_binding_concordance(
        &self,
        rows: usize,
        logits: &[f32],
        targets: &[usize],
        pairs: &[usize],
        features: &[f32],
        weights: &[f32],
    ) -> CausalLmResult<[f64; 2]> {
        self.check_binding_map(weights)?;
        let data = self.binding(rows, logits, pairs, features)?;
        data.fit(logits, targets, weights, Axis::Concordance)
    }

    /// Fit `[global gain, full-opposition gain]` by two consecutive token
    /// CE line searches. Agreement is relative to the calibrated map, so
    /// a negative global gain reverses which rows count as opposing.
    pub fn fit_pair_binding_opposition(
        &self,
        rows: usize,
        logits: &[f32],
        targets: &[usize],
        pairs: &[usize],
        features: &[f32],
        weights: &[f32],
    ) -> CausalLmResult<[f64; 2]> {
        let mut samples = self.opposition_terms(rows, logits, targets, pairs, features, weights)?;
        let r = samples.reference();
        Ok([r, samples.endpoint(r)])
    }

    /// Fit only the opposition endpoint, keeping a previously calibrated
    /// scalar fixed. The first returned gain is the supplied reference.
    #[allow(clippy::too_many_arguments)]
    pub fn fit_pair_binding_opposition_at(
        &self,
        rows: usize,
        logits: &[f32],
        targets: &[usize],
        pairs: &[usize],
        features: &[f32],
        weights: &[f32],
        reference_gain: f64,
    ) -> CausalLmResult<[f64; 2]> {
        check_reference(reference_gain)?;
        let mut samples = self.opposition_terms(rows, logits, targets, pairs, features, weights)?;
        Ok([reference_gain, samples.endpoint(reference_gain)])
    }

    /// Fit `[reference, weak, strong]` on training labels. Preserve the
    /// scalar reference on agreement and learn a continuous quadratic
    /// response on opposition. Use the same frozen map at inference.
    pub fn fit_pair_binding_curve(
        &self,
        rows: usize,
        logits: &[f32],
        targets: &[usize],
        pairs: &[usize],
        features: &[f32],
        weights: &[f32],
    ) -> CausalLmResult<[f64; 3]> {
        self.fit_pair_binding_curve_on(rows, logits, targets, pairs, features, weights, None, None)
    }

    /// Adapt the two control points without refitting the scalar or
    /// changing which side of the frozen map counts as opposition.
    #[allow(clippy::too_many_arguments)]
    pub fn fit_pair_binding_curve_at(
        &self,
        rows: usize,
        logits: &[f32],
        targets: &[usize],
        pairs: &[usize],
        features: &[f32],
        weights: &[f32],
        reference_gain: f64,
    ) -> CausalLmResult<[f64; 3]> {
        self.fit_pair_binding_curve_on(
            rows,
            logits,
            targets,
            pairs,
            features,
            weights,
            Some(reference_gain),
            None,
        )
    }

    /// Train `[reference, at_zero, at_one]`. Optional per-row coordinates
    /// interpolate the two controls; only opposition gates the correction.
    /// None uses opposition for both. Recompute the same coordinate at inference.
    #[allow(clippy::too_many_arguments)]
    pub fn fit_pair_binding_curve_on(
        &self,
        rows: usize,
        logits: &[f32],
        targets: &[usize],
        pairs: &[usize],
        features: &[f32],
        weights: &[f32],
        reference_gain: Option<f64>,
        coordinates: Option<&[f64]>,
    ) -> CausalLmResult<[f64; 3]> {
        if let Some(r) = reference_gain {
            check_reference(r)?;
        }
        check_coordinates(rows, coordinates)?;
        let samples = self.opposition_terms(rows, logits, targets, pairs, features, weights)?;
        let r = reference_gain.unwrap_or_else(|| samples.reference());
        Ok(samples.curve(r, coordinates))
    }

    fn opposition_terms(
        &self,
        rows: usize,
        logits: &[f32],
        targets: &[usize],
        pairs: &[usize],
        features: &[f32],
        weights: &[f32],
    ) -> CausalLmResult<ProfileTerms> {
        self.check_binding_map(weights)?;
        self.binding(rows, logits, pairs, features)?.profile_terms(
            logits,
            targets,
            weights,
            Axis::Opposition,
        )
    }
}

fn check_reference(r: f64) -> CausalLmResult<()> {
    if !(-1.0..=1.0).contains(&r) {
        return Err("expected finite reference gain in [-1, 1]".into());
    }
    Ok(())
}

struct ProfileTerms {
    terms: Vec<(f64, f64)>,
    x: Vec<f64>,
    count: usize,
}

impl Binding<'_> {
    fn profile_terms(
        &self,
        logits: &[f32],
        targets: &[usize],
        weights: &[f32],
        axis: Axis,
    ) -> CausalLmResult<ProfileTerms> {
        let count = self.pairs.len();
        let rows = logits.len() / self.cols;
        // Two nested bounded searches, each evaluating at most 35 points.
        product(&[rows, count], 1 << 17, "binding profile row-pairs")?;
        let mut terms = self.terms(logits, targets)?;
        let map: Vec<_> = weights.iter().copied().map(f64::from).collect();
        let mut x = Vec::with_capacity(rows);
        for ((z, f), row) in logits
            .chunks_exact(self.cols)
            .zip(self.rows())
            .zip(terms.chunks_exact_mut(count))
        {
            let score = self.project_row(f, row, &map);
            x.push(axis.statistic(self.moment(z, f), score));
        }
        Ok(ProfileTerms { terms, x, count })
    }

    fn fit(
        &self,
        logits: &[f32],
        targets: &[usize],
        weights: &[f32],
        axis: Axis,
    ) -> CausalLmResult<[f64; 2]> {
        let data = self.profile_terms(logits, targets, weights, axis)?;
        if !data.has_span(|_, x| Some(x)) {
            return Ok([data.reference(); 2]);
        }
        Ok(fit_profile(&data.terms, data.count, &data.x))
    }
}

impl ProfileTerms {
    fn reference(&self) -> f64 {
        calibration::signed_gain(&self.terms, self.count).0
    }

    fn has_span(&self, coordinate: impl Fn(usize, f64) -> Option<f64>) -> bool {
        let (mut lo, mut hi) = (1f64, 0f64);
        for (i, (&x, row)) in self
            .x
            .iter()
            .zip(self.terms.chunks_exact(self.count))
            .enumerate()
        {
            let Some(a) = coordinate(i, x) else {
                continue;
            };
            if row.iter().any(|&(_, d)| d != 0.) {
                lo = lo.min(a);
                hi = hi.max(a);
            }
        }
        hi - lo > 1e-6
    }

    fn endpoint(&mut self, r: f64) -> f64 {
        if r == 0. {
            return 0.;
        }
        // At endpoint h the logit displacement is r*d + (h-r)*a*d.
        for (&c, row) in self.x.iter().zip(self.terms.chunks_exact_mut(self.count)) {
            let a = opposition(c, r);
            for (m, d) in row {
                *m *= (r * *d).exp();
                *d *= a;
            }
        }
        calibration::centered_gain(&self.terms, self.count, r).0
    }

    fn curve(mut self, r: f64, coordinates: Option<&[f64]>) -> [f64; 3] {
        if r == 0. {
            return [0.; 3];
        }
        // A neutral row has no leverage on either control point. Only
        // distinct coordinates on opposing rows can identify a second parameter.
        if !self.has_span(|i, c| {
            let a = opposition(c, r);
            (a > 0.).then(|| coordinate(coordinates, i, a))
        }) {
            let h = self.endpoint(r);
            return [r, h, h];
        }
        // Absorb (1-a)*r*d into the masses. The remaining displacement
        // a*d*((1-t)*low + t*high) is affine in the two free gains.
        for (i, (x, row)) in self
            .x
            .iter_mut()
            .zip(self.terms.chunks_exact_mut(self.count))
            .enumerate()
        {
            let a = opposition(*x, r);
            *x = coordinate(coordinates, i, a);
            for (m, d) in row {
                *m *= ((1. - a) * r * *d).exp();
                *d *= a;
            }
        }
        let [weak, strong] = fit_profile(&self.terms, self.count, &self.x);
        [r, weak, strong]
    }
}

// For fixed high, minimize over low. The derivative of the minimized
// objective w.r.t. high is its partial derivative at this constrained low.
// Both one-dimensional objectives are convex, including at a box edge.
fn fit_profile(terms: &[(f64, f64)], count: usize, x: &[f64]) -> [f64; 2] {
    fit_profile_from(terms, count, x, -1.)
}

// Signed profiles allow [-1, 1]; mixture probabilities only allow [0, 1].
fn fit_profile_from(terms: &[(f64, f64)], count: usize, x: &[f64], lower: f64) -> [f64; 2] {
    let gradient = |gains| {
        let mut low = sum::Sum::default();
        let mut high = sum::Sum::default();
        for (&a, row) in x.iter().zip(terms.chunks_exact(count)) {
            let gain = interpolate(gains, a);
            let mut num = sum::Sum::default();
            let mut den = 0.;
            for &(m, d) in row {
                let w = m * (gain * d).exp();
                num.add(w * d);
                den += w;
            }
            let slope = num.value() / den;
            low.add((1. - a) * slope);
            high.add(a * slope);
        }
        [low.value(), high.value()]
    };
    let best_low = |high| minimum(lower, |low| gradient([low, high])[0]);
    // At binary coordinates each row involves just one endpoint. The low
    // optimum is independent of high, so don't re-solve it at every probe.
    if x.iter().all(|&a| a == 0. || a == 1.) {
        let low = best_low(0.);
        return [low, minimum(lower, |high| gradient([low, high])[1])];
    }
    let high = minimum(lower, |high| gradient([best_low(high), high])[1]);
    [best_low(high), high]
}

fn minimum(lower: f64, derivative: impl Fn(f64) -> f64) -> f64 {
    if lower < 0. && derivative(0.) == 0. {
        return 0.;
    }
    if derivative(lower) >= 0. {
        return lower;
    }
    if derivative(1.) <= 0. {
        return 1.;
    }
    let (mut lo, mut hi) = (lower, 1.);
    for _ in 0..32 {
        let mid = 0.5 * (lo + hi);
        if derivative(mid) < 0. {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    0.5 * (lo + hi)
}
