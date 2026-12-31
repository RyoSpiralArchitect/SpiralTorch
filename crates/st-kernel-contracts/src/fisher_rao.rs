// SPDX-License-Identifier: AGPL-3.0-or-later
//! Categorical Fisher-Rao squared distance on rowwise softmax coordinates.
//! Scores are causal negative distances with learned positive softplus gains.
use crate::{
    compensated::{Acc, Sum},
    pair_bias::softplus_gain,
};
use num_traits::Zero;
use thiserror::Error;
mod close_chart;
mod retained;

#[derive(Debug, Error, PartialEq)]
pub enum FisherRaoError {
    #[error("Fisher-Rao bias needs nonempty [batch,time,categories] and heads")]
    Shape,
    #[error("Fisher-Rao dimensions exceed portable addressing")]
    Overflow,
    #[error("Fisher-Rao logit, gain or cotangent length mismatch")]
    Length,
    #[error("Fisher-Rao input, score or returned gradient is non-finite")]
    NonFinite,
    #[error("normalized nonnegative root-chord squared must be in [0,2]")]
    RootChord,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FisherRaoBiasSpec {
    shape: [usize; 3],
    heads: usize,
    coordinates: usize,
    pairs: usize,
    scores: usize,
}

fn logical_count(dims: &[usize]) -> Result<usize, FisherRaoError> {
    let n = dims
        .iter()
        .try_fold(1usize, |n, &d| n.checked_mul(d))
        .ok_or(FisherRaoError::Overflow)?;
    u32::try_from(n).map_err(|_| FisherRaoError::Overflow)?;
    Ok(n)
}

fn count<T>(dims: &[usize]) -> Result<usize, FisherRaoError> {
    count_below::<T>(dims, isize::MAX as usize)
}

fn count_below<T>(dims: &[usize], max_bytes: usize) -> Result<usize, FisherRaoError> {
    let n = logical_count(dims)?;
    if n > max_bytes / size_of::<T>() {
        return Err(FisherRaoError::Overflow);
    }
    Ok(n)
}

impl FisherRaoBiasSpec {
    pub fn new(shape: [usize; 3], heads: usize) -> Result<Self, FisherRaoError> {
        Self::checked_for_limit(shape, heads, isize::MAX as usize)
    }

    fn checked_for_limit(
        shape: [usize; 3],
        heads: usize,
        max_bytes: usize,
    ) -> Result<Self, FisherRaoError> {
        if shape.contains(&0) || heads == 0 {
            return Err(FisherRaoError::Shape);
        }
        count_below::<Gain>(&[heads], max_bytes)?;
        count_below::<Acc>(&[heads], max_bytes)?;
        count_below::<Acc>(&shape[1..], max_bytes)?;
        let pairs = logical_count(&[shape[0], shape[1], shape[1]])?;
        count_below::<PairMetric>(&[(pairs - shape[0] * shape[1]) / 2], max_bytes)?;
        Ok(Self {
            shape,
            heads,
            // Validate the widest element of each forward/backward allocation,
            // not just the flattened element count (especially on wasm32).
            coordinates: count_below::<f64>(&shape, max_bytes)?,
            pairs,
            scores: count_below::<f32>(&[shape[0], heads, shape[1], shape[1]], max_bytes)?,
        })
    }
    pub fn shape(self) -> [usize; 3] {
        self.shape
    }
    pub fn heads(self) -> usize {
        self.heads
    }
    pub fn coordinates_len(self) -> usize {
        self.coordinates
    }
    pub fn pairs_len(self) -> usize {
        self.pairs
    }
    pub fn scores_len(self) -> usize {
        self.scores
    }
    pub fn score_shape(self) -> [usize; 4] {
        [self.shape[0], self.heads, self.shape[1], self.shape[1]]
    }
}

/// Return squared radius-two spherical distance and its derivative with respect
/// to `t = sum((sqrt(p) - sqrt(q))^2)`, for normalized distributions.
/// This equals `4 * acos(sum(sqrt(p*q)))^2`, without cancellation at identity.
/// Callers may cap roundoff above two after establishing normalization.
pub fn squared_distance_from_root_chord(t: f64) -> Result<(f64, f64), FisherRaoError> {
    if !t.is_finite() || !(0.0..=2.0).contains(&t) {
        return Err(FisherRaoError::RootChord);
    }
    let z = t * 0.25;
    if z < 1e-4 {
        let ratio = 1. + z * (1. / 3. + z * (8. / 45. + z * (4. / 35. + z * 128. / 1575.)));
        let slope = 1. + z * (2. / 3. + z * (8. / 15. + z * (16. / 35. + z * 128. / 315.)));
        Ok((4. * t * ratio, 4. * slope))
    } else {
        let root = z.sqrt();
        let angle = root.asin();
        Ok((
            (16. * angle * angle).min(std::f64::consts::PI.powi(2)),
            4. * angle / (root * (1. - z).sqrt()),
        ))
    }
}

fn narrow(v: f64) -> Result<f32, FisherRaoError> {
    let f = v as f32;
    f.is_finite().then_some(f).ok_or(FisherRaoError::NonFinite)
}

fn add_pullback(acc: &mut Acc, term: f64, magnitude: f64, active: bool) {
    // A nonzero chord can disappear when squared, or an endpoint
    // projection can underflow even after lifting. Mark that
    // uncertainty without adding anything to the derivative itself.
    let uncertainty = if active && term.abs() < f64::MIN_POSITIVE {
        magnitude.max(f64::MIN_POSITIVE * 1048576.)
    } else {
        magnitude
    };
    acc.add_with_magnitude(term, uncertainty);
}

#[derive(Clone, Debug)]
struct Gain {
    value: f64,
    derivative: f64,
    raw: f32,
}

#[derive(Clone, Copy, Debug)]
struct PairMetric {
    squared: f64,
    slope: f64,
    // Preserve root-subtraction sensitivity for the raw-gain reduction.
    magnitude: f64,
}

#[derive(Clone, Debug)]
pub struct FisherRaoBiasForward {
    spec: FisherRaoBiasSpec,
    roots: Vec<f64>,
    logits: Vec<f32>,
    gains: Vec<Gain>,
    distances: Vec<PairMetric>,
    scores: Vec<f32>,
}

#[derive(Debug)]
pub struct FisherRaoBiasVjp {
    /// Cotangent of the supplied logits, including the simplex-map pullback.
    pub coordinates: Vec<f32>,
    pub raw_gain: Vec<f32>,
}

mod distance;
pub use distance::chart_distance;

/// Ungained squared Fisher-Rao distance between two logit rows.
pub fn chart_squared_distance(x: &[f32], y: &[f32]) -> Result<f64, FisherRaoError> {
    if x.len() != y.len() || x.len() < 2 {
        return Err(FisherRaoError::Shape);
    }
    if x.iter().chain(y).any(|v| !v.is_finite()) {
        return Err(FisherRaoError::NonFinite);
    }
    if x.len() > isize::MAX as usize / (2 * size_of::<f64>()) {
        return Err(FisherRaoError::Overflow);
    }
    let logits = [x, y].concat();
    let roots = normalized_roots(&logits, x.len());
    Ok(measure(&logits, &roots, x.len(), 0, x.len())?.squared)
}

fn normalized_roots(logits: &[f32], cols: usize) -> Vec<f64> {
    let mut roots = Vec::with_capacity(logits.len());
    for row in logits.chunks_exact(cols) {
        let max = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let start = roots.len();
        roots.extend(
            row.iter()
                .map(|&x| ((f64::from(x) - f64::from(max)) * 0.5).exp()),
        );
        let mut squared = Sum::default();
        for &root in &roots[start..] {
            squared.product(root, root);
        }
        let norm = squared.rounded_total().sqrt();
        for x in &mut roots[start..] {
            *x /= norm;
        }
    }
    roots
}

fn measure(
    logits: &[f32],
    roots: &[f64],
    cols: usize,
    qi: usize,
    ki: usize,
) -> Result<PairMetric, FisherRaoError> {
    let x = &logits[qi..qi + cols];
    let y = &logits[ki..ki + cols];
    if distance::same_chart(x, y) {
        return Ok(PairMetric {
            squared: 0.,
            slope: 4.,
            magnitude: 0.,
        });
    }
    // Nonnegative terms need only the running correction here. For a
    // vanishing chord we will return to the original logits below.
    let (mut chord, mut residual, mut sensitivity) = (0., 0., 0.);
    for i in 0..cols {
        let (u, v) = (roots[qi + i], roots[ki + i]);
        let d = u - v;
        sensitivity += 2. * d.abs() * (u + v);
        let term = d * d;
        let combined = chord + term;
        residual += if chord >= term {
            (chord - combined) + term
        } else {
            (term - combined) + chord
        };
        chord = combined;
    }
    let direct = chord + residual;
    // A very remote class can be different even when nearly the entire
    // distributions coincide. Raw root subtraction is then ill-conditioned
    // but a close-logit criterion alone need not hold in either direction.
    // Even a non-tiny chord can lose significant bits when nearly
    // equal roots dominate. Avoid that subtraction rather than carrying
    // its high condition number into every gain update.
    if direct <= 1e-12 || direct * 4096. <= sensitivity {
        if let Some(distance) = distance::common_distance(x, y) {
            let chord = 2. * (0.25 * distance).sin();
            let (_, slope) = squared_distance_from_root_chord(chord * chord)?;
            let squared = distance * distance;
            return Ok(PairMetric {
                squared,
                slope,
                magnitude: squared,
            });
        }
    }
    let (squared, slope) = squared_distance_from_root_chord(direct.min(2.))?;
    Ok(PairMetric {
        squared,
        slope,
        magnitude: slope * sensitivity,
    })
}

/// Causal scores for just the last `queries` rows, laid out `[B,H,Q,T]`.
/// Normalize all keys but do not allocate a training tape or visit prior
/// query rows. Shares the close-pair treatment with the full pullback.
pub fn fisher_rao_rows(
    [batch, time, cols]: [usize; 3],
    queries: usize,
    logits: &[f32],
    raw_gain: &[f32],
    output: &mut [f32],
) -> Result<(), FisherRaoError> {
    let heads = raw_gain.len();
    if [batch, time, cols, queries, heads].contains(&0) || queries > time {
        return Err(FisherRaoError::Shape);
    }
    count::<f64>(&[heads])?;
    if logits.len() != count::<f64>(&[batch, time, cols])?
        || output.len() != count::<f32>(&[batch, heads, queries, time])?
    {
        return Err(FisherRaoError::Length);
    }
    if logits.iter().chain(raw_gain).any(|x| !x.is_finite()) {
        return Err(FisherRaoError::NonFinite);
    }
    let roots = normalized_roots(logits, cols);
    let gains: Vec<_> = raw_gain.iter().map(|&x| softplus_gain(x).0).collect();
    output.fill(0.);
    for b in 0..batch {
        for local in 0..queries {
            let q = time - queries + local;
            let qi = (b * time + q) * cols;
            for k in 0..=q {
                let ki = (b * time + k) * cols;
                let distance = measure(logits, &roots, cols, qi, ki)?;
                let mut refined = None;
                for (h, &gain) in gains.iter().enumerate() {
                    output[((b * heads + h) * queries + local) * time + k] = retained::score(
                        distance,
                        &mut refined,
                        gain,
                        raw_gain[h],
                        &logits[qi..qi + cols],
                        &logits[ki..ki + cols],
                    )?;
                }
            }
        }
    }
    Ok(())
}

impl FisherRaoBiasForward {
    pub fn new(
        spec: FisherRaoBiasSpec,
        logits: &[f32],
        raw_gain: &[f32],
    ) -> Result<Self, FisherRaoError> {
        if logits.len() != spec.coordinates || raw_gain.len() != spec.heads {
            return Err(FisherRaoError::Length);
        }
        if logits.iter().chain(raw_gain).any(|x| !x.is_finite()) {
            return Err(FisherRaoError::NonFinite);
        }
        let [batch, time, cols] = spec.shape;
        let roots = normalized_roots(logits, cols);
        let gains: Vec<_> = raw_gain
            .iter()
            .map(|&raw| {
                let (value, derivative) = softplus_gain(raw);
                Gain {
                    value,
                    derivative,
                    raw,
                }
            })
            .collect();
        // Only strictly causal entries are used by backward. Packing the
        // triangle costs less than keeping two f64s for every square slot.
        let mut distances = Vec::with_capacity((spec.pairs - batch * time) / 2);
        let mut scores = vec![0.; spec.scores];
        for b in 0..batch {
            for q in 0..time {
                for k in 0..=q {
                    let qi = (b * time + q) * cols;
                    let ki = (b * time + k) * cols;
                    let distance = measure(logits, &roots, cols, qi, ki)?;
                    if k < q {
                        distances.push(distance);
                    }
                    let mut refined = None;
                    for h in 0..spec.heads {
                        scores[((b * spec.heads + h) * time + q) * time + k] = retained::score(
                            distance,
                            &mut refined,
                            gains[h].value,
                            gains[h].raw,
                            &logits[qi..qi + cols],
                            &logits[ki..ki + cols],
                        )?;
                    }
                }
            }
        }
        Ok(Self {
            spec,
            roots,
            logits: logits.to_vec(),
            gains,
            distances,
            scores,
        })
    }
    pub fn spec(&self) -> FisherRaoBiasSpec {
        self.spec
    }
    pub fn scores(&self) -> &[f32] {
        &self.scores
    }

    pub fn backward(&self, seed: &[f32]) -> Result<FisherRaoBiasVjp, FisherRaoError> {
        let s = self.spec;
        if seed.len() != s.scores {
            return Err(FisherRaoError::Length);
        }
        if seed.iter().any(|x| !x.is_finite()) {
            return Err(FisherRaoError::NonFinite);
        }
        let [batch, time, cols] = s.shape;
        // Only gains couple batches. Finish each batch's coordinate pullback
        // before reusing its scratch, not after retaining B*T*C expansions.
        let mut coordinates = Vec::new();
        coordinates
            .try_reserve_exact(s.coordinates)
            .map_err(|_| FisherRaoError::Overflow)?;
        let mut dx = Vec::new();
        dx.try_reserve_exact(time * cols)
            .map_err(|_| FisherRaoError::Overflow)?;
        let mut dg = Vec::new();
        dg.try_reserve_exact(s.heads)
            .map_err(|_| FisherRaoError::Overflow)?;
        dg.resize(s.heads, Acc::default());
        let mut precise = retained::PreciseGains::default();
        let mut pairs = self.distances.iter();
        for b in 0..batch {
            dx.clear();
            dx.resize(time * cols, Acc::default());
            let first = b * time * cols;
            let range = first..first + time * cols;
            let (roots, raised) = close_chart::projection_roots(
                &self.logits[range.clone()],
                &self.roots[range],
                cols,
                &seed[b * (s.scores / batch)..(b + 1) * (s.scores / batch)],
            )?;
            for q in 0..time {
                for k in 0..q {
                    let &PairMetric {
                        squared: distance,
                        slope,
                        magnitude,
                    } = pairs.next().ok_or(FisherRaoError::Length)?;
                    let qi = (b * time + q) * cols;
                    let ki = (b * time + k) * cols;
                    let x = &self.logits[qi..qi + cols];
                    let y = &self.logits[ki..ki + cols];
                    if distance == 0. && distance::same_retained_chart(x, y) {
                        continue;
                    }
                    let seed_at =
                        |h: usize| f64::from(seed[((b * s.heads + h) * time + q) * time + k]);
                    let mut scale = Acc::default();
                    let mut has_seed = false;
                    let mut lost_gain = false;
                    let tiny = f64::MIN_POSITIVE * 1048576.;
                    for (h, grad) in dg.iter_mut().enumerate() {
                        let g = seed_at(h);
                        has_seed |= g != 0.;
                        lost_gain |= g != 0. && self.gains[h].value < tiny;
                        scale.add(-g * self.gains[h].value);
                        let derivative = self.gains[h].derivative;
                        add_pullback(
                            grad,
                            -g * derivative * distance,
                            // Account for a lost distance or sigmoid before a
                            // large seed amplifies it, not just after the product.
                            g.abs() * derivative.max(tiny) * magnitude.max(tiny),
                            g != 0.,
                        );
                    }
                    if !has_seed {
                        continue;
                    }
                    // Softplus tails and head cancellation can erase a nonzero
                    // coefficient before projection. Only a fixed-point zero
                    // permits skipping the endpoints. Keep uncertainty, not a
                    // fictitious gradient, when conversion itself underflows.
                    let (scale, mass) = if lost_gain
                        || scale.magnitude < tiny
                        || scale.total().abs() <= 1e-5 * scale.magnitude
                    {
                        let fixed = precise.scale(&self.gains, seed_at);
                        if fixed.is_zero() {
                            continue;
                        }
                        let resolved = close_chart::real(&fixed, 2 * close_chart::BITS);
                        (resolved, resolved.abs().max(tiny))
                    } else {
                        (scale.total(), scale.magnitude)
                    };
                    let scale = scale * slope;
                    let mass = mass * slope.abs();
                    let a = &roots[q * cols..(q + 1) * cols];
                    let b = &roots[k * cols..(k + 1) * cols];
                    close_chart::visit_scaled(x, y, a, b, &raised, |i, x, y| {
                        add_pullback(
                            &mut dx[q * cols + i],
                            scale * x.value,
                            mass * x.magnitude,
                            x.value != 0. || x.magnitude != 0.,
                        );
                        add_pullback(
                            &mut dx[k * cols + i],
                            scale * y.value,
                            mass * y.magnitude,
                            y.value != 0. || y.magnitude != 0.,
                        );
                    });
                }
            }
            self.refine_batch(b, seed, &mut dx, &mut precise)?;
            drop(roots);
            for (value, &root) in dx.iter().zip(&self.roots[first..]) {
                coordinates.push(narrow(value.total() * close_chart::unlift(root))?);
            }
        }
        drop(dx);
        drop(precise);
        self.refine_gains(seed, &mut dg);
        Ok(FisherRaoBiasVjp {
            coordinates,
            raw_gain: dg
                .into_iter()
                .map(|s| narrow(s.total()))
                .collect::<Result<_, _>>()?,
        })
    }
}

#[cfg(test)]
mod tests;
