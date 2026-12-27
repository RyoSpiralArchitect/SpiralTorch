// SPDX-License-Identifier: AGPL-3.0-or-later
//! Causal Poincare squared-distance score bias and its Euclidean pullback.
//! Coordinates must already lie in the open ball. This is not a retraction,
//! Riemannian optimizer, tokenizer or replacement for Attention's causal mask.

use crate::pair_bias::softplus_gain as gain;
use thiserror::Error;

mod encoder;
mod interior;
pub use encoder::{BallEncoderSpec, BallEncoderVjp};
pub use interior::clip_chart_rows;
mod metric_pair;
mod odd;
pub use metric_pair::{metric_pair_vjp, poincare_vjp, MetricPairVjp};

#[derive(Debug, Error, PartialEq)]
pub enum PoincareError {
    #[error("Poincare bias needs nonempty [batch,time,coordinates] and heads")]
    Shape,
    #[error("Poincare curvature must be finite and strictly negative")]
    Curvature,
    #[error("Poincare dimensions exceed portable addressing")]
    Overflow,
    #[error("Poincare coordinate, gain or cotangent length mismatch")]
    Length,
    #[error("Poincare coordinates must lie strictly inside the curvature ball")]
    Domain,
    #[error("Poincare input, score or returned gradient is non-finite")]
    NonFinite,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PoincareBiasSpec {
    shape: [usize; 3],
    heads: usize,
    curvature: f32,
    coordinates: usize,
    pairs: usize,
    scores: usize,
}

impl PoincareBiasSpec {
    pub fn new(shape: [usize; 3], heads: usize, curvature: f32) -> Result<Self, PoincareError> {
        if shape.contains(&0) || heads == 0 {
            return Err(PoincareError::Shape);
        }
        if !curvature.is_finite() || curvature >= 0. {
            return Err(PoincareError::Curvature);
        }
        let count = |dims: &[usize]| {
            let n = dims
                .iter()
                .try_fold(1usize, |n, &d| n.checked_mul(d))
                .ok_or(PoincareError::Overflow)?;
            u32::try_from(n).map_err(|_| PoincareError::Overflow)?;
            Ok(n)
        };
        Ok(Self {
            shape,
            heads,
            curvature,
            coordinates: count(&shape)?,
            pairs: count(&[shape[0], shape[1], shape[1]])?,
            scores: count(&[shape[0], heads, shape[1], shape[1]])?,
        })
    }
    pub fn shape(self) -> [usize; 3] {
        self.shape
    }
    pub fn heads(self) -> usize {
        self.heads
    }
    pub fn curvature(self) -> f32 {
        self.curvature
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

fn narrow(v: f64) -> Result<f32, PoincareError> {
    let f = v as f32;
    f.is_finite().then_some(f).ok_or(PoincareError::NonFinite)
}

fn ball_margin(row: &[f32], curvature_magnitude: f64) -> f64 {
    margin_with_scratch(row, curvature_magnitude, &mut Vec::new())
}

fn margin_with_scratch(row: &[f32], curvature_magnitude: f64, partials: &mut Vec<f64>) -> f64 {
    // f32 squares are exact in f64. Preserve the residual of multiplying by
    // curvature, then sum signed terms before narrowing the tiny ball margin.
    partials.clear();
    partials.push(1.);
    for &x in row {
        let square = f64::from(x) * f64::from(x);
        let product = curvature_magnitude * square;
        let residual = curvature_magnitude.mul_add(square, -product);
        for mut value in [-product, -residual] {
            let mut kept = 0;
            for i in 0..partials.len() {
                let mut other = partials[i];
                if value.abs() < other.abs() {
                    std::mem::swap(&mut value, &mut other);
                }
                let sum = value + other;
                let error = other - (sum - value);
                if error != 0. {
                    partials[kept] = error;
                    kept += 1;
                }
                value = sum;
            }
            partials.truncate(kept);
            partials.push(value);
        }
    }
    partials.iter().sum()
}

// Keep the forward distance identical for the training tape and cached rows.
// Also return v and the radial derivative factor used by the full pullback.
fn pair_terms(square: f64, c: f64, a: f64, d: f64) -> (f64, f64, f64) {
    let v = c * square / (a * d);
    let (angle, kernel) = radial_terms(v);
    (4. * angle * angle / c, v, kernel)
}

fn radial_terms(v: f64) -> (f64, f64) {
    let root = v.sqrt();
    let angle = root.asinh();
    let kernel = if v == 0. {
        1.
    } else {
        angle / (root * (1. + v).sqrt())
    };
    (angle, kernel)
}

/// Ungained squared ball distance, before attention's f32 cast.
pub fn chart_squared_distance(x: &[f32], y: &[f32], curvature: f32) -> Result<f64, PoincareError> {
    if x.len() != y.len() || x.is_empty() {
        return Err(PoincareError::Shape);
    }
    if !curvature.is_finite() || curvature >= 0. {
        return Err(PoincareError::Curvature);
    }
    if x.iter().chain(y).any(|v| !v.is_finite()) {
        return Err(PoincareError::NonFinite);
    }
    let c = -f64::from(curvature);
    let a = ball_margin(x, c);
    let b = ball_margin(y, c);
    if a <= 0. || b <= 0. {
        return Err(PoincareError::Domain);
    }
    let square = x
        .iter()
        .zip(y)
        .map(|(&l, &r)| (f64::from(l) - f64::from(r)).powi(2))
        .sum();
    Ok(pair_terms(square, c, a, b).0)
}

/// Frozen `[Poincare, tangent Euclidean]` scores for the final Q queries
/// against all S slots. Coordinates are `[B,S,D]`, raw gains `[H]`, output
/// `[B,H,Q,S,2]`. The mask remains the attention operator's responsibility.
/// No square position tape is built. Discard the output on error.
pub fn metric_pair_rows(
    shape: [usize; 3],
    queries: usize,
    curvature: f32,
    coordinates: &[f32],
    raw_gain: &[f32],
    output: &mut [f32],
) -> Result<(), PoincareError> {
    metric_channel_rows(
        MetricChannels::Attractive,
        shape,
        queries,
        curvature,
        coordinates,
        raw_gain,
        output,
    )
}

/// The legacy pair mixes two attractive scores. Other pairs mix one
/// score with its negative; the gate can reverse the ordering.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MetricChannels {
    Attractive,
    SignedPoincare,
    SignedTangent,
    /// Half the squared distance to the antipode minus half the ordinary
    /// squared distance. Unlike the other channels, self scores can be nonzero.
    OddPoincare,
    /// Same contrast as OddPoincare for earlier positions. Both channels
    /// are zero on the diagonal; self attention remains eligible.
    OddPoincarePast,
}

/// As in [`metric_pair_rows`], with explicit channels. The same open-ball
/// validation applies to every mode. Only selected scores must fit in f32.
pub fn metric_channel_rows(
    channels: MetricChannels,
    shape: [usize; 3],
    queries: usize,
    curvature: f32,
    coordinates: &[f32],
    raw_gain: &[f32],
    output: &mut [f32],
) -> Result<(), PoincareError> {
    write_metric_rows(
        Some(channels),
        shape,
        queries,
        curvature,
        coordinates,
        raw_gain,
        output,
    )
}

/// Only the attractive ball score in `[batch, heads, queries, steps]` order.
/// The queries are the final rows of the supplied history. Future keys are zero.
pub fn poincare_rows(
    shape: [usize; 3],
    queries: usize,
    curvature: f32,
    coordinates: &[f32],
    raw_gain: &[f32],
    output: &mut [f32],
) -> Result<(), PoincareError> {
    write_metric_rows(
        None,
        shape,
        queries,
        curvature,
        coordinates,
        raw_gain,
        output,
    )
}

fn write_metric_rows(
    channels: Option<MetricChannels>,
    [batch, steps, dim]: [usize; 3],
    queries: usize,
    curvature: f32,
    coordinates: &[f32],
    raw_gain: &[f32],
    output: &mut [f32],
) -> Result<(), PoincareError> {
    let heads = raw_gain.len();
    if [batch, steps, dim, queries, heads].contains(&0) || queries > steps {
        return Err(PoincareError::Shape);
    }
    if !curvature.is_finite() || curvature >= 0. {
        return Err(PoincareError::Curvature);
    }
    let count = |dims: &[usize]| {
        dims.iter()
            .try_fold(1usize, |n, &d| n.checked_mul(d))
            .ok_or(PoincareError::Overflow)
    };
    let stride = if channels.is_some() { 2 } else { 1 };
    let past_only = channels == Some(MetricChannels::OddPoincarePast);
    let odd = past_only || channels == Some(MetricChannels::OddPoincare);
    if coordinates.len() != count(&[batch, steps, dim])?
        || output.len() != count(&[batch, heads, queries, steps, stride])?
    {
        return Err(PoincareError::Length);
    }
    if coordinates.iter().chain(raw_gain).any(|x| !x.is_finite()) {
        return Err(PoincareError::NonFinite);
    }
    let c = -f64::from(curvature);
    let gains: Vec<_> = raw_gain.iter().map(|&r| gain(r).0).collect();
    let mut dot = crate::compensated::Sum::default();
    let mut margins = Vec::with_capacity(steps);
    let mut scratch = Vec::new();
    for (b, points) in coordinates.chunks_exact(steps * dim).enumerate() {
        margins.clear();
        for row in points.chunks_exact(dim) {
            let margin = margin_with_scratch(row, c, &mut scratch);
            if margin <= 0. {
                return Err(PoincareError::Domain);
            }
            margins.push(margin);
        }
        for local in 0..queries {
            let q = steps - queries + local;
            let query = &points[q * dim..(q + 1) * dim];
            // Use the absolute query position even on a cached suffix.
            let end = q + usize::from(!past_only);
            for (k, key) in points.chunks_exact(dim).take(end).enumerate() {
                let (first, square) = if odd {
                    let pair = odd::Pair::new(query, key, c, margins[q], margins[k], &mut dot);
                    (pair.score(), 0.)
                } else {
                    let square = query
                        .iter()
                        .zip(key)
                        .map(|(&x, &y)| (f64::from(x) - f64::from(y)).powi(2))
                        .sum();
                    let cost = match channels {
                        Some(MetricChannels::SignedTangent) => 4. * square,
                        _ => pair_terms(square, c, margins[q], margins[k]).0,
                    };
                    (-cost, square)
                };
                for (h, &g) in gains.iter().enumerate() {
                    let i = ((b * heads + h) * queries + local) * steps + k;
                    let score = narrow(g * first)?;
                    output[stride * i] = score;
                    if let Some(pair) = channels {
                        output[stride * i + 1] = match pair {
                            MetricChannels::Attractive => narrow(-g * (4. * square))?,
                            _ => -score,
                        };
                    }
                }
            }
            for h in 0..heads {
                let start = ((b * heads + h) * queries + local) * steps;
                output[stride * (start + end)..stride * (start + steps)].fill(0.);
            }
        }
    }
    Ok(())
}

#[derive(Clone, Debug)]
pub struct PoincareBiasForward {
    spec: PoincareBiasSpec,
    coordinates: Vec<f32>,
    gains: Vec<(f64, f64)>,
    // d^2, 8*K/(A*B), 8*K*v/A, 8*K*v/B. Never round before contractions.
    pairs: Vec<[f64; 4]>,
    scores: Vec<f32>,
}

#[derive(Debug)]
pub struct PoincareBiasVjp {
    pub coordinates: Vec<f32>,
    pub raw_gain: Vec<f32>,
}

impl PoincareBiasForward {
    pub fn new(
        spec: PoincareBiasSpec,
        coordinates: &[f32],
        raw_gain: &[f32],
    ) -> Result<Self, PoincareError> {
        if coordinates.len() != spec.coordinates || raw_gain.len() != spec.heads {
            return Err(PoincareError::Length);
        }
        if coordinates.iter().chain(raw_gain).any(|x| !x.is_finite()) {
            return Err(PoincareError::NonFinite);
        }
        let [batch, time, cols] = spec.shape;
        let c = -f64::from(spec.curvature);
        let margins: Vec<_> = coordinates
            .chunks_exact(cols)
            .map(|row| ball_margin(row, c))
            .collect();
        if margins.iter().any(|&a| a <= 0.) {
            return Err(PoincareError::Domain);
        }
        let gains: Vec<_> = raw_gain.iter().map(|&r| gain(r)).collect();
        let mut pairs = vec![[0.; 4]; spec.pairs];
        let mut scores = vec![0.; spec.scores];
        for b in 0..batch {
            for q in 0..time {
                for k in 0..=q {
                    let (qi, ki) = ((b * time + q) * cols, (b * time + k) * cols);
                    let (a, d) = (margins[b * time + q], margins[b * time + k]);
                    let square: f64 = coordinates[qi..qi + cols]
                        .iter()
                        .zip(&coordinates[ki..ki + cols])
                        .map(|(&x, &y)| (f64::from(x) - f64::from(y)).powi(2))
                        .sum();
                    let (distance, v, kernel) = pair_terms(square, c, a, d);
                    pairs[(b * time + q) * time + k] = [
                        distance,
                        8. * kernel / (a * d),
                        8. * kernel * v / a,
                        8. * kernel * v / d,
                    ];
                    for (h, &(g, _)) in gains.iter().enumerate() {
                        scores[((b * spec.heads + h) * time + q) * time + k] =
                            narrow(-g * distance)?;
                    }
                }
            }
        }
        Ok(Self {
            spec,
            coordinates: coordinates.to_vec(),
            gains,
            pairs,
            scores,
        })
    }
    pub fn scores(&self) -> &[f32] {
        &self.scores
    }
    pub fn spec(&self) -> PoincareBiasSpec {
        self.spec
    }

    /// Sum both endpoint roles and all heads. Future scores have zero VJP;
    /// nevertheless every supplied cotangent must be finite.
    pub fn backward(&self, seed: &[f32]) -> Result<PoincareBiasVjp, PoincareError> {
        let s = self.spec;
        if seed.len() != s.scores {
            return Err(PoincareError::Length);
        }
        if seed.iter().any(|v| !v.is_finite()) {
            return Err(PoincareError::NonFinite);
        }
        let [batch, time, cols] = s.shape;
        let mut coordinates = vec![0f64; s.coordinates];
        let mut raw_gain = vec![0f64; s.heads];
        for b in 0..batch {
            for q in 0..time {
                for k in 0..=q {
                    let [distance, base, rx, ry] = self.pairs[(b * time + q) * time + k];
                    let mut scale = 0.;
                    for (h, (&(gain, derivative), grad)) in
                        self.gains.iter().zip(&mut raw_gain).enumerate()
                    {
                        let cotangent = f64::from(seed[((b * s.heads + h) * time + q) * time + k]);
                        scale -= cotangent * gain;
                        *grad -= cotangent * distance * derivative;
                    }
                    let (qi, ki) = ((b * time + q) * cols, (b * time + k) * cols);
                    for i in 0..cols {
                        let (x, y) = (
                            f64::from(self.coordinates[qi + i]),
                            f64::from(self.coordinates[ki + i]),
                        );
                        coordinates[qi + i] += scale * (base * (x - y) + rx * x);
                        coordinates[ki + i] += scale * (base * (y - x) + ry * y);
                    }
                }
            }
        }
        Ok(PoincareBiasVjp {
            coordinates: coordinates
                .into_iter()
                .map(narrow)
                .collect::<Result<_, _>>()?,
            raw_gain: raw_gain.into_iter().map(narrow).collect::<Result<_, _>>()?,
        })
    }
}

/// Coordinate-only VJP of full causal metric channels with a single
/// shared gain. Use a group per independent sequence/head. Return f64
/// so the caller can apply the ball map before narrowing.
pub fn metric_channel_vjp(
    channels: MetricChannels,
    shape: [usize; 3],
    curvature: f32,
    coordinates: &[f32],
    raw_gain: f32,
    seed: &[f64],
) -> Result<Vec<f64>, PoincareError> {
    let spec = PoincareBiasSpec::new(shape, 1, curvature)?;
    if coordinates.len() != spec.coordinates_len()
        || seed.len()
            != spec
                .scores_len()
                .checked_mul(2)
                .ok_or(PoincareError::Overflow)?
    {
        return Err(PoincareError::Length);
    }
    if !raw_gain.is_finite()
        || coordinates.iter().any(|x| !x.is_finite())
        || seed.iter().any(|x| !x.is_finite())
    {
        return Err(PoincareError::NonFinite);
    }
    let [_, steps, d] = shape;
    let c = -f64::from(curvature);
    let gain = gain(raw_gain).0;
    let mut out = vec![0.; coordinates.len()];
    let mut endpoints = vec![crate::compensated::Sum::default(); steps * d];
    let mut dot = crate::compensated::Sum::default();
    let mut margins = Vec::with_capacity(steps);
    let mut scratch = Vec::new();
    for (group, points) in coordinates.chunks_exact(steps * d).enumerate() {
        margins.clear();
        for row in points.chunks_exact(d) {
            let m = margin_with_scratch(row, c, &mut scratch);
            if m <= 0. {
                return Err(PoincareError::Domain);
            }
            margins.push(m);
        }
        for q in 0..steps {
            let qi = (group * steps + q) * d;
            // Only the inclusive odd score has a nonconstant diagonal.
            for k in 0..q + usize::from(channels == MetricChannels::OddPoincare) {
                let ki = (group * steps + k) * d;
                let i = ((group * steps + q) * steps + k) * 2;
                let (s, t) = (seed[i], seed[i + 1]);
                let (geo, tangent) = match channels {
                    MetricChannels::Attractive => (s, t),
                    MetricChannels::SignedPoincare => (s - t, 0.),
                    MetricChannels::SignedTangent => (0., s - t),
                    MetricChannels::OddPoincare | MetricChannels::OddPoincarePast => {
                        if s != t {
                            let x = &coordinates[qi..qi + d];
                            let y = &coordinates[ki..ki + d];
                            let pair = odd::Pair::new(x, y, c, margins[q], margins[k], &mut dot);
                            let [xx, yy, xy] = pair.partials();
                            let weight = gain * (s - t);
                            for j in 0..d {
                                let (u, v) = (f64::from(x[j]), f64::from(y[j]));
                                endpoints[q * d + j].add(weight * (xx * u + xy * v));
                                endpoints[k * d + j].add(weight * (yy * v + xy * u));
                            }
                        }
                        continue;
                    }
                };
                if geo == 0. && tangent == 0. {
                    continue;
                }
                let (a, b) = (margins[q], margins[k]);
                let square = (0..d)
                    .map(|j| {
                        (f64::from(coordinates[qi + j]) - f64::from(coordinates[ki + j])).powi(2)
                    })
                    .sum();
                let (_, v, kernel) = pair_terms(square, c, a, b);
                let radial = -8. * gain * geo * kernel;
                let base = radial / (a * b) - 8. * gain * tangent;
                for j in 0..d {
                    let (x, y) = (
                        f64::from(coordinates[qi + j]),
                        f64::from(coordinates[ki + j]),
                    );
                    endpoints[q * d + j].add(base * (x - y) + radial * v / a * x);
                    endpoints[k * d + j].add(base * (y - x) + radial * v / b * y);
                }
            }
        }
        for (slot, sum) in out[group * steps * d..].iter_mut().zip(&mut endpoints) {
            *slot = sum.total();
            sum.clear();
        }
    }
    if out.iter().any(|v| !v.is_finite()) {
        return Err(PoincareError::NonFinite);
    }
    Ok(out)
}

#[test]
fn metric_retains_small_endpoint_between_opposite_large_terms() {
    let mut seed = [0.; 32];
    seed[8] = 2f64.powi(60);
    seed[16] = 1.;
    seed[24] = -seed[8];
    let g = metric_channel_vjp(
        MetricChannels::SignedTangent,
        [1, 4, 1],
        -1.,
        &[0., 0.125, 0.125, 0.125],
        0.,
        &seed,
    )
    .unwrap();
    assert_eq!(g[0], gain(0.).0);
}

#[test]
fn metric_adjoint_matches_a_single_channel_tape_and_tangent() {
    let shape = [1, 2, 1];
    let x = [0.125, -0.25];
    let spec = PoincareBiasSpec::new(shape, 1, -0.75).unwrap();
    let reference = PoincareBiasForward::new(spec, &x, &[1.])
        .unwrap()
        .backward(&[0., 0., 2., 0.])
        .unwrap()
        .coordinates;
    let seed = [0., 0., 4., 5., 3., 1., 1., 0.];
    let vjp = |mode| metric_channel_vjp(mode, shape, -0.75, &x, 1., &seed).unwrap();
    assert_eq!(
        vjp(MetricChannels::SignedPoincare)
            .iter()
            .map(|&v| v as f32)
            .collect::<Vec<_>>(),
        reference
    );
    let g = gain(1.).0;
    let t = vjp(MetricChannels::SignedTangent);
    assert_eq!(t, [-6. * g, 6. * g]);
    for (i, &v) in vjp(MetricChannels::Attractive).iter().enumerate() {
        assert!((v - 1.5 * vjp(MetricChannels::SignedPoincare)[i] - 0.5 * t[i]).abs() < 1e-12);
    }
    assert!(metric_channel_vjp(
        MetricChannels::SignedTangent,
        shape,
        -1.,
        &[0., 1.],
        1.,
        &seed
    )
    .is_err());
}

#[cfg(test)]
mod tests;
