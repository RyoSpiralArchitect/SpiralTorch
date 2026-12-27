// SPDX-License-Identifier: AGPL-3.0-or-later
use super::{invalid, ChoicePatch, ChoicePatchGeometry, PureResult, MAX_SIZE};
use crate::choice_sum::Sum;

pub(super) struct Row {
    pub(super) output: Vec<f32>,
    peak_route: usize,
    // Keep the high and low part, not exp(gap) rounded to one. The
    // forward pass and the conditional pullback must agree on exact ties.
    log_terms: Vec<(f64, f64)>,
    peaks: Vec<usize>,
}

impl Row {
    pub(super) fn new(n: usize, k: usize) -> Self {
        Self {
            output: vec![0.; n],
            peak_route: 0,
            log_terms: vec![(0., 0.); n * k],
            peaks: vec![0; n],
        }
    }

    pub(super) fn evaluate(
        &mut self,
        plan: &ChoicePatch,
        x: &[f32],
        scores: &[f32],
    ) -> PureResult<()> {
        self.output.copy_from_slice(x);
        let k = scores.len();
        let beta = plan.beta();
        self.peak_route = (0..k)
            .max_by(|&a, &b| scores[a].total_cmp(&scores[b]))
            .unwrap();
        let peak = f64::from(scores[self.peak_route]);
        let mut absolute = [0.; MAX_SIZE];
        let mut correction = [0.; MAX_SIZE];
        for group in plan.components().iter().filter(|g| g.len() > 1) {
            if plan.deterministic(group) {
                for &j in group {
                    self.output[j] = x[plan.sources[0][j]];
                }
                continue;
            }
            let origin = group
                .iter()
                .map(|&i| f64::from(x[i]))
                .fold(f64::NEG_INFINITY, f64::max);
            let mut norm_before = 0.;
            let mut norm_after = 0.;
            for &j in group {
                let p = (f64::from(x[j]) - origin).exp();
                norm_before += p;

                // Work in log space even when a candidate receives vanishing
                // probability. The common route normalizer cancels below.
                let terms = &mut self.log_terms[j * k..(j + 1) * k];
                let mut best = 0;
                for (a, source) in plan.sources.iter().enumerate() {
                    terms[a] = two_sum(f64::from(scores[a]), beta * f64::from(x[source[j]]));
                    if terms[a] > terms[best] {
                        best = a;
                    }
                }
                let (top, residual) = terms[best];
                self.peaks[j] = best;
                let mut denom = 0.;
                for &(hi, lo) in terms.iter() {
                    denom += ((hi - top) + (lo - residual)).exp();
                }
                // Keep output and normalization in separate gauges. Adding
                // back a huge row peak would erase small nonwinning logits.
                absolute[j] = ((top - peak) + residual) / beta;
                correction[j] = denom.ln() / beta;
                let relative = (f64::from(x[plan.sources[best][j]]) - origin)
                    + (f64::from(scores[best]) - peak) / beta;
                norm_after += (relative + correction[j]).exp();
            }

            // Preserve logsumexp(x[group]); a single global normalization
            // would move mass even on unrelated fixed IDs.
            let shift = norm_before.ln() - norm_after.ln();
            let mut refine = false;
            for &i in group {
                self.output[i] = (absolute[i] + (correction[i] + shift)) as f32;
                refine |= self.output[i].abs() < 1e-6;
            }
            if refine {
                self.near_zero(plan, group, x, scores, peak, origin);
            }
            let mut represented = 0.;
            for &i in group {
                represented += (f64::from(self.output[i]) - origin).exp();
            }
            // An uncentered f32 input may not have enough mantissa for the
            // new relative logits. Reject rather than silently move mass.
            if !represented.is_finite()
                || (represented / norm_before - 1.).abs() > 32. * f64::from(f32::EPSILON)
            {
                return Err(invalid(
                    "choice patch precision: center logits before mixing",
                ));
            }
        }
        Ok(())
    }

    // At small logits, even a representable output contrast can disappear
    // when exp(x) rounds to one. Subtract the common normalizer *before*
    // collapsing the expansion and evaluating log1p.
    fn near_zero(
        &mut self,
        plan: &ChoicePatch,
        group: &[usize],
        x: &[f32],
        scores: &[f32],
        peak: f64,
        origin: f64,
    ) {
        if group.iter().all(|&i| x[i] == x[group[0]]) {
            for &i in group {
                self.output[i] = x[i];
            }
            return;
        }
        let weights: Vec<_> = scores
            .iter()
            .map(|&s| exp_gap::<false>((s.into(), 0.), (peak, 0.)))
            .collect();
        let root = matches!(plan.geometry, ChoicePatchGeometry::Root);
        let mut before = Sum::default();
        let mut normalizer = Sum::default();
        if root {
            // Compute both squared norms relative to the group maximum.
            // A large positive neighbour must not overflow either norm.
            let mut terms = vec![Sum::default(); x.len()];
            for &i in group {
                terms[i] = exp_gap::<false>((0.5 * f64::from(x[i]), 0.), (0.5 * origin, 0.));
                before.add_product_sum(&terms[i], &terms[i]);
            }
            for &j in group {
                let mut z = Sum::default();
                for (w, source) in weights.iter().zip(&plan.sources) {
                    z.add_product_sum(w, &terms[source[j]]);
                }
                normalizer.add_product_sum(&z, &z);
            }
        } else {
            for w in weights {
                normalizer.add_scaled(&w, 1.);
            }
        }
        // Only this output is close to zero. Form its numerator in its
        // own gauge, not by rescaling an underflowed group probability.
        let mut scratch = Vec::new();
        let k = scores.len();
        for &j in group {
            if self.output[j].abs() >= 1e-6 {
                continue;
            }
            let best = self.log_terms[j * k + self.peaks[j]];
            let denom = self.conditional::<false>(j, k, &mut scratch);
            let z = if best <= (peak, 0.) {
                denom.product(&exp_gap::<false>(best, (peak, 0.)))
            } else {
                denom.quotient::<false>(&exp_gap::<false>((peak, 0.), best))
            };
            let num = if root {
                z.product(&z).product(&before)
            } else {
                z
            };
            self.output[j] =
                (num.difference(&normalizer).total() / normalizer.total()).ln_1p() as f32;
        }
    }

    // Work in the same row-local gauge even if all the terms would
    // underflow in the gauge used to normalize the whole component.
    fn conditional<const RETAIN: bool>(&self, row: usize, k: usize, terms: &mut Vec<Sum>) -> Sum {
        let logs = &self.log_terms[row * k..(row + 1) * k];
        let mut z = Sum::default();
        terms.clear();
        for (i, &log) in logs.iter().enumerate() {
            let term = if i > 0 && logs[i - 1] == log {
                terms[i - 1].clone()
            } else {
                exp_gap::<RETAIN>(log, logs[self.peaks[row]])
            };
            z.add_scaled(&term, 1.);
            terms.push(term);
        }
        z
    }

    pub(super) fn pullback<const RETAIN: bool>(
        &self,
        plan: &ChoicePatch,
        x: &[f32],
        scores: &[f32],
        grad: &[f32],
        dx: &mut [Sum],
        dr: &mut [Sum],
    ) {
        let beta = plan.beta();
        let k = scores.len();
        let peak = f64::from(scores[self.peak_route]);
        let weights = scores
            .iter()
            .take(
                if !RETAIN
                    && dr.is_empty()
                    && matches!(plan.geometry, ChoicePatchGeometry::Probability)
                {
                    0
                } else {
                    k
                },
            )
            .map(|&v| exp_gap::<RETAIN>((f64::from(v), 0.), (peak, 0.)))
            .collect::<Vec<_>>();
        let mut weight_sum = Sum::default();
        for w in &weights {
            weight_sum.add_scaled(w, 1.);
        }
        let mut terms = Vec::with_capacity(k);
        let mut sources = vec![Sum::default(); x.len()];
        let mut conditional = vec![Sum::default(); dx.len()];
        for group in plan.components() {
            if plan.deterministic(group) {
                if !dx.is_empty() {
                    for &j in group {
                        dx[plan.sources[0][j]] = Sum::from(f64::from(grad[j]));
                    }
                }
                continue;
            }

            let same = plan.same_image(group, x);
            if same && !dx.is_empty() && scores.iter().all(|s| *s == scores[0]) {
                // Sum all exactly representable seeds before the common
                // division. Summing separate thirds can leave a signed zero.
                for src in &plan.sources {
                    for &j in group {
                        dx[src[j]].add(f64::from(grad[j]));
                    }
                }
                let count = Sum::from(k as f64);
                for &j in group {
                    dx[j] = dx[j].quotient::<RETAIN>(&count);
                }
                continue;
            }
            if same && (RETAIN || dx.is_empty()) {
                // At a common image both geometries have the same
                // Jacobian: the mixture of permutations. Route derivatives
                // are zero. Simplify common factors before bounding tails.
                if !dx.is_empty() {
                    uniform_pullback(plan, group, scores, &weights, &weight_sum, grad, dx);
                }
                continue;
            }

            // In the first state-only pass, Probability omits the route
            // weights. Keep its ordinary state VJP; a common image
            // contributes exactly zero to the (possibly shared) route VJP.
            let dr = if same { &mut dr[..0] } else { &mut *dr };
            let mut total = Sum::default();
            if matches!(plan.geometry, ChoicePatchGeometry::Root) {
                for &j in group {
                    total.add(f64::from(grad[j]));
                }
            }
            // A zero-sum seed annihilates both normalization terms
            // identically. Do not divide by the common mass and then
            // multiply it back into the retained rounding interval.
            if matches!(plan.geometry, ChoicePatchGeometry::Probability) || total.total() == 0. {
                // Every route permutes this component. For beta=1,
                // A = B * sum(w), exactly. Eliminate B *before* rounding
                // so a source not read by a row has an identically zero VJP.
                for &j in group {
                    if grad[j] == 0. {
                        continue;
                    }
                    let z = self.conditional::<RETAIN>(j, k, &mut terms);
                    let seed = Sum::from(f64::from(grad[j]));
                    if !dx.is_empty() || beta == 0.5 {
                        let scale = seed.quotient::<RETAIN>(&z);
                        if !dx.is_empty() {
                            for (src, term) in plan.sources.iter().zip(&terms) {
                                dx[src[j]].add_product_sum(term, &scale);
                            }
                        }
                        if beta == 0.5 {
                            let doubled = scale.product(&Sum::from(2.));
                            for (dst, term) in dr.iter_mut().zip(&terms) {
                                dst.add_product_sum(term, &doubled);
                            }
                            continue;
                        }
                    }
                    if dr.is_empty() {
                        continue;
                    }
                    // Use the row's gauge throughout. A peak in a source
                    // not read here must not change this conditional VJP.
                    let route_scale = seed.quotient::<RETAIN>(&z.product(&weight_sum));
                    for a in 0..k {
                        let delta = terms[a]
                            .product(&weight_sum)
                            .difference(&weights[a].product(&z));
                        dr[a].add_product_sum(&delta, &route_scale);
                    }
                }
                continue;
            }

            // In one common gauge, r_i = exp(beta*x_i), z_j = sum_a w_a r_src(j,a).
            // Preserve the component's mass: y_j = log(z_j^(1/beta)) + log(B/A),
            // B = sum_i r_i^(1/beta), A = sum_j z_j^(1/beta).
            let mut before = Sum::default();
            let origin = group
                .iter()
                .map(|&i| f64::from(x[i]))
                .fold(f64::NEG_INFINITY, f64::max);
            for &i in group {
                sources[i] = exp_gap::<RETAIN>((beta * f64::from(x[i]), 0.), (beta * origin, 0.));
                if !dx.is_empty() {
                    before.add_product_sum(&sources[i], &sources[i]);
                }
            }
            let mut after = Sum::default();
            let mut rows = Vec::with_capacity(group.len());
            for &j in group {
                let mut absolute = Sum::default();
                for (src, w) in plan.sources.iter().zip(&weights) {
                    absolute.add_product_sum(&sources[src[j]], w);
                }
                let mass = absolute.product(&absolute);
                after.add_scaled(&mass, 1.);
                rows.push(mass);
            }
            let mut routes = vec![Sum::default(); dr.len()];
            for (&j, mass) in group.iter().zip(rows) {
                let z = self.conditional::<RETAIN>(j, k, &mut terms);
                // A*g_j - mass_j*sum(g) is formed BEFORE either division.
                // Rounding mass_j/A first can reverse a rare-route derivative.
                let mut centered = Sum::default();
                centered.add_scaled(&after, f64::from(grad[j]));
                centered.add_scaled(&total.product(&mass), -1.);
                let scale = centered.quotient::<RETAIN>(&z);
                for (a, (src, term)) in plan.sources.iter().zip(&terms).enumerate() {
                    let share = scale.product(term);
                    if !dx.is_empty() {
                        conditional[src[j]].add_scaled(&share, 1.);
                    }
                    if !dr.is_empty() {
                        routes[a].add_scaled(&share, 1.);
                    }
                }
            }
            if !dx.is_empty() {
                let base = total.product(&after);
                let denominator = before.product(&after);
                for &i in group {
                    let mut numerator = conditional[i].product(&before);
                    numerator.add_product_sum(&base, &sources[i].product(&sources[i]));
                    dx[i] = numerator.quotient::<RETAIN>(&denominator);
                }
            }
            for (dst, part) in dr.iter_mut().zip(routes) {
                dst.add_scaled(&part.quotient::<RETAIN>(&after), beta.recip());
            }
        }
    }
}

fn uniform_pullback(
    plan: &ChoicePatch,
    group: &[usize],
    scores: &[f32],
    weights: &[Sum],
    normalizer: &Sum,
    grad: &[f32],
    dx: &mut [Sum],
) {
    let mut routes: Vec<_> = (0..scores.len()).collect();
    routes.sort_unstable_by(|&a, &b| scores[a].total_cmp(&scores[b]));
    // For a midpoint m use m + sum_a w_a (g_a - m) / Z.
    // The same small positive weight appears in both numerator and
    // denominator. Taking out m first keeps the direction of approach.
    let mut anchors = vec![0.; dx.len()];
    let mut sums = vec![Sum::default(); dx.len()];
    for (a, src) in plan.sources.iter().enumerate() {
        for &j in group {
            sums[src[j]].add_product(weights[a].total(), f64::from(grad[j]));
        }
    }
    for &i in group {
        anchors[i] = sums[i]
            .quotient::<false>(normalizer)
            .nearby_midpoint()
            .unwrap_or_default();
        sums[i].clear();
    }
    for level in routes.chunk_by(|&a, &b| scores[a] == scores[b]) {
        for &a in level {
            for &j in group {
                let i = plan.sources[a][j];
                sums[i].add(f64::from(grad[j]));
                sums[i].add(-anchors[i]);
            }
        }
        for &i in group {
            dx[i].add_product_sum(&sums[i], &weights[level[0]]);
            sums[i].clear();
        }
    }
    for &i in group {
        dx[i] = dx[i].divided_by(normalizer);
        dx[i].add(anchors[i]);
    }
}

fn exp_gap<const RETAIN: bool>((hi, lo): (f64, f64), (top, residual): (f64, f64)) -> Sum {
    let mut gap = Sum::from(hi);
    gap.add(-top);
    gap.add(lo);
    gap.add(-residual);
    if !RETAIN && gap.total() < -600. {
        Sum::default()
    } else {
        gap.exp_nonpositive()
    }
}

// Keep the low part when the shared route bias dwarfs a source logit
// (or vice versa). Both operands are finite f32 values scaled in f64.
fn two_sum(a: f64, b: f64) -> (f64, f64) {
    let high = a + b;
    let b_high = high - a;
    (high, (a - (high - b_high)) + (b - b_high))
}
