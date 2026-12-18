// SPDX-License-Identifier: AGPL-3.0-or-later
//! One steepest-descent direction at the identity, then a convex line search.
use super::*;
mod attention;
mod calibration;
mod item_mass;
mod profile;
pub use calibration::QueryBindingCalibration;
use profile::{Axis, Profile};

struct Binding<'a> {
    width: usize,
    dim: usize,
    cols: usize,
    pairs: &'a [[usize; 2]],
    features: &'a [f32],
}

impl QueryGeometryBlend {
    fn binding<'a>(
        &self,
        rows: usize,
        logits: &[f32],
        pairs: &'a [usize],
        features: &'a [f32],
    ) -> CausalLmResult<Binding<'a>> {
        let c = &self.experts[0].model.config;
        self.pair_contrast_count(rows, pairs)?;
        self.check_binding_features(rows, pairs.len(), features)?;
        if logits.len() != self.pair_mass_logit_count(rows)?
            || !logits.iter().all(|z| z.is_finite())
        {
            return Err("expected finite binding logits".into());
        }
        let width = c.width;
        Ok(Binding {
            width,
            dim: width / c.heads,
            cols: self.pair_mass_logit_count(1)?,
            pairs: pairs.as_chunks::<2>().0,
            features,
        })
    }

    /// Fit a head-local bilinear readout on paired labels, holding the decoder
    /// and within-pair odds fixed. Returns a flat map of Frobenius norm <= 8.
    pub fn fit_pair_binding(
        &self,
        rows: usize,
        logits: &[f32],
        targets: &[usize],
        pairs: &[usize],
        features: &[f32],
    ) -> CausalLmResult<Vec<f32>> {
        let data = self.binding(rows, logits, pairs, features)?;
        let mut terms = data.terms(logits, targets)?;
        let mut direction = vec![0f64; self.binding_weight_count()?];
        let mut total = 0.;
        for (f, row) in data.rows().zip(terms.chunks_exact(data.pairs.len())) {
            let mut numerator = sum::Sum::default();
            let mut denominator = 0.;
            for &(mass, delta) in row {
                numerator.add(-mass * delta);
                denominator += mass;
            }
            let scale = numerator.value() / denominator;
            total += scale.abs();
            data.outer(f, |j, v| direction[j] += scale * v);
        }
        let length = direction.iter().map(|x| x * x).sum::<f64>().sqrt();
        if length <= 32. * f64::EPSILON * rows as f64 * total {
            return Ok(vec![0.; direction.len()]);
        }
        for w in &mut direction {
            *w /= length;
        }
        data.project(&mut terms, &direction);
        let gain = solve(&terms, data.pairs.len(), 0., 8.);
        Ok(direction.iter().map(|w| (w * gain) as f32).collect())
    }

    /// Redistribute the union's mass between answer pairs, adding identical
    /// shifts within each pair. Reject shifts that cannot be represented in f32.
    pub fn binding_pair_logits(
        &self,
        rows: usize,
        logits: &[f32],
        pairs: &[usize],
        features: &[f32],
        weights: &[f32],
    ) -> CausalLmResult<Vec<f32>> {
        self.profiled_binding_logits(rows, logits, pairs, features, weights, [1., 1.])
    }

    /// Scale the frozen bilinear score by a fitted low/high commitment
    /// profile. The pre-binding row alone determines its interpolation.
    pub fn profiled_binding_logits(
        &self,
        rows: usize,
        logits: &[f32],
        pairs: &[usize],
        features: &[f32],
        weights: &[f32],
        gains: [f64; 2],
    ) -> CausalLmResult<Vec<f32>> {
        self.check_binding_map(weights)?;
        self.binding(rows, logits, pairs, features)?.apply(
            logits,
            weights,
            Profile::Linear(Axis::Commitment, gains),
            None,
        )
    }

    /// Interpolate between opposition and agreement gains on the signed
    /// concordance axis. Supplying a reference gain enables the same full
    /// winner-set check as guarded_binding_logits.
    #[allow(clippy::too_many_arguments)]
    pub fn concordant_binding_logits(
        &self,
        rows: usize,
        logits: &[f32],
        pairs: &[usize],
        features: &[f32],
        weights: &[f32],
        gains: [f64; 2],
        reference_gain: Option<f64>,
    ) -> CausalLmResult<Vec<f32>> {
        self.check_binding_map(weights)?;
        self.binding(rows, logits, pairs, features)?.apply(
            logits,
            weights,
            Profile::Linear(Axis::Concordance, gains),
            reference_gain,
        )
    }

    /// Apply `[global gain, full-opposition gain]` to the original unscaled
    /// map. Neutral and agreeing rows retain the global readout exactly.
    /// A zero global gain leaves every row unchanged.
    pub fn opposition_binding_logits(
        &self,
        rows: usize,
        logits: &[f32],
        pairs: &[usize],
        features: &[f32],
        weights: &[f32],
        gains: [f64; 2],
    ) -> CausalLmResult<Vec<f32>> {
        self.check_binding_map(weights)?;
        self.binding(rows, logits, pairs, features)?.apply(
            logits,
            weights,
            Profile::Linear(Axis::Opposition, gains),
            None,
        )
    }

    /// Apply `[reference, weak, strong]` from fit_pair_binding_curve.
    /// Tying weak and strong exactly recovers opposition_binding_logits.
    pub fn curved_binding_logits(
        &self,
        rows: usize,
        logits: &[f32],
        pairs: &[usize],
        features: &[f32],
        weights: &[f32],
        gains: [f64; 3],
    ) -> CausalLmResult<Vec<f32>> {
        self.curved_binding_logits_on(rows, logits, pairs, features, weights, gains, None)
    }

    /// Apply a fitted control pair using the same routing convention as training.
    /// Coordinates are pre-binding measurements, one per row, not labels.
    #[allow(clippy::too_many_arguments)]
    pub fn curved_binding_logits_on(
        &self,
        rows: usize,
        logits: &[f32],
        pairs: &[usize],
        features: &[f32],
        weights: &[f32],
        gains: [f64; 3],
        coordinates: Option<&[f64]>,
    ) -> CausalLmResult<Vec<f32>> {
        profile::check_coordinates(rows, coordinates)?;
        self.check_binding_map(weights)?;
        self.binding(rows, logits, pairs, features)?.apply(
            logits,
            weights,
            Profile::Curve(gains, coordinates),
            None,
        )
    }

    /// Use the profile only if its full-vocabulary set of maximizing f32
    /// logits equals the constant-gain reference's, including ties. This
    /// gives no guarantee after further logit processors or sampling.
    #[allow(clippy::too_many_arguments)]
    pub fn guarded_binding_logits(
        &self,
        rows: usize,
        logits: &[f32],
        pairs: &[usize],
        features: &[f32],
        weights: &[f32],
        gains: [f64; 2],
        reference_gain: f64,
    ) -> CausalLmResult<Vec<f32>> {
        self.check_binding_map(weights)?;
        self.binding(rows, logits, pairs, features)?.apply(
            logits,
            weights,
            Profile::Linear(Axis::Commitment, gains),
            Some(reference_gain),
        )
    }
}

fn same_winners(a: &[f32], b: &[f32]) -> bool {
    let peak = |row: &[f32]| row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let (u, v) = (peak(a), peak(b));
    a.iter().zip(b).all(|(&x, &y)| (x == u) == (y == v))
}

impl Binding<'_> {
    fn apply(
        &self,
        logits: &[f32],
        weights: &[f32],
        profile: Profile<'_>,
        reference: Option<f64>,
    ) -> CausalLmResult<Vec<f32>> {
        let gains = profile.gains();
        if !gains
            .iter()
            .chain(reference.iter())
            .all(|v| (-1.0..=1.0).contains(v))
        {
            return Err("expected finite binding gains in [-1, 1]".into());
        }
        let map: Vec<_> = weights.iter().copied().map(f64::from).collect();
        let constant = profile.is_constant();
        let mut out = logits.to_vec();
        // One scratch row, not a second batch or decoder read.
        let mut guard = reference.map(|r| (r, vec![0.; self.cols]));
        for (i, (row, f)) in out.chunks_exact_mut(self.cols).zip(self.rows()).enumerate() {
            let evidence = &f[2 * self.width..];
            let score = self.score(f, &map);
            if score == 0. || evidence.iter().all(|&x| x == evidence[0]) {
                continue;
            }
            let gain = if constant {
                gains[0]
            } else {
                profile.gain(i, self.moment(row, f), score)
            };
            if let Some((r, baseline)) = guard.as_mut().filter(|(r, _)| *r != gain) {
                baseline.copy_from_slice(row);
                self.shift(baseline, evidence, *r * score)?;
                self.shift(row, evidence, gain * score)?;
                if !same_winners(row, baseline) {
                    row.copy_from_slice(baseline);
                }
            } else {
                self.shift(row, evidence, gain * score)?;
            }
        }
        Ok(out)
    }

    fn shift(&self, row: &mut [f32], evidence: &[f32], score: f64) -> CausalLmResult<()> {
        shift_pairs(self.pairs, row, evidence, score)
    }
    // Both a fresh fit and calibration of a frozen direction optimize
    // token CE. Within-pair odds and the total union mass are constants.
    fn terms(&self, logits: &[f32], targets: &[usize]) -> CausalLmResult<Vec<(f64, f64)>> {
        if targets.len() != logits.len() / self.cols {
            return Err("expected one binding label per row".into());
        }
        let mut terms = Vec::with_capacity(targets.len() * self.pairs.len());
        for ((z, f), &id) in logits.chunks_exact(self.cols).zip(self.rows()).zip(targets) {
            let k = self
                .pairs
                .iter()
                .position(|pair| pair.contains(&id))
                .ok_or("binding target outside pairs")?;
            let evidence = &f[2 * self.width..];
            for (mass, &v) in self.masses(z).zip(evidence) {
                terms.push((mass, f64::from(v) - f64::from(evidence[k])));
            }
        }
        Ok(terms)
    }

    fn project(&self, terms: &mut [(f64, f64)], weights: &[f64]) {
        for (f, row) in self.rows().zip(terms.chunks_exact_mut(self.pairs.len())) {
            self.project_row(f, row, weights);
        }
    }

    fn project_row(&self, f: &[f32], row: &mut [(f64, f64)], weights: &[f64]) -> f64 {
        let score = self.score(f, weights);
        for (_, v) in row {
            *v *= score;
        }
        score
    }

    fn rows(&self) -> impl Iterator<Item = &[f32]> {
        self.features
            .chunks_exact(2 * self.width + self.pairs.len())
    }

    fn masses<'b>(&'b self, z: &'b [f32]) -> impl Iterator<Item = f64> + 'b {
        pair_masses(self.pairs, z)
    }

    // Visit only same-head products; never materialize [batch, heads, D, D].
    fn outer(&self, f: &[f32], mut add: impl FnMut(usize, f64)) {
        let (x, y) = f.split_at(self.width);
        for (i, &u) in x.iter().enumerate() {
            if u == 0. {
                continue;
            }
            let start = (i / self.dim) * self.dim;
            for (j, &v) in y[start..start + self.dim].iter().enumerate() {
                add(i * self.dim + j, f64::from(u) * f64::from(v));
            }
        }
    }

    fn score(&self, f: &[f32], weights: &[f64]) -> f64 {
        let mut score = sum::Sum::default();
        self.outer(f, |i, v| score.add(weights[i] * v));
        score.value()
    }
}

fn pair_masses<'b>(pairs: &'b [[usize; 2]], z: &'b [f32]) -> impl Iterator<Item = f64> + 'b {
    let peak = pairs
        .iter()
        .flatten()
        .map(|&i| z[i])
        .fold(f32::NEG_INFINITY, f32::max);
    let mass = move |i: usize| (f64::from(z[i]) - f64::from(peak)).exp();
    pairs.iter().map(move |&[a, b]| mass(a) + mass(b))
}

fn shift_pairs(
    pairs: &[[usize; 2]],
    row: &mut [f32],
    evidence: &[f32],
    score: f64,
) -> CausalLmResult<()> {
    if score == 0. {
        return Ok(());
    }
    let mut old = 0.;
    let mut new = 0.;
    for (mass, &v) in pair_masses(pairs, row).zip(evidence) {
        old += mass;
        new += mass * (score * f64::from(v)).exp();
    }
    let offset = (new / old).ln();
    for (&pair, &v) in pairs.iter().zip(evidence) {
        let shift = score * f64::from(v) - offset;
        for id in pair {
            let before = f64::from(row[id]);
            row[id] = (before + shift) as f32;
            if ((f64::from(row[id]) - before) - shift).abs() > 1e-5 {
                return Err("cannot preserve binding probabilities in f32".into());
            }
        }
    }

    Ok(())
}

// Deltas are relative to the label. The constant mass of the union drops
// out of token CE. Cache masses and contractions across all search steps.
fn solve(terms: &[(f64, f64)], pairs: usize, mut lo: f64, mut hi: f64) -> f64 {
    let gradient = |gain: f64| {
        let mut sum = sum::Sum::default();
        for row in terms.chunks_exact(pairs) {
            let mut num = sum::Sum::default();
            let mut den = 0.;
            for &(mass, d) in row {
                let p = mass * (gain * d).exp();
                num.add(p * d);
                den += p;
            }
            sum.add(num.value() / den);
        }
        sum.value()
    };
    if gradient(lo) >= 0. {
        return lo;
    }
    if gradient(hi) <= 0. {
        return hi;
    }
    for _ in 0..36 {
        let mid = 0.5 * (lo + hi);
        if gradient(mid) < 0. {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    0.5 * (lo + hi)
}
