// SPDX-License-Identifier: AGPL-3.0-or-later
//! Categorical Fisher-Rao squared distance on rowwise softmax coordinates.
//! Scores are causal negative distances with learned positive softplus gains.
use crate::{compensated::Sum, pair_bias::softplus_gain};
use thiserror::Error;
mod close_chart;
use close_chart::CloseChart;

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

fn count(dims: &[usize]) -> Result<usize, FisherRaoError> {
    let n = dims
        .iter()
        .try_fold(1usize, |n, &d| n.checked_mul(d))
        .ok_or(FisherRaoError::Overflow)?;
    u32::try_from(n).map_err(|_| FisherRaoError::Overflow)?;
    Ok(n)
}

impl FisherRaoBiasSpec {
    pub fn new(shape: [usize; 3], heads: usize) -> Result<Self, FisherRaoError> {
        if shape.contains(&0) || heads == 0 {
            return Err(FisherRaoError::Shape);
        }
        Ok(Self {
            shape,
            heads,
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
        Ok((16. * angle * angle, 4. * angle / (root * (1. - z).sqrt())))
    }
}

fn narrow(v: f64) -> Result<f32, FisherRaoError> {
    let f = v as f32;
    f.is_finite().then_some(f).ok_or(FisherRaoError::NonFinite)
}

#[derive(Clone, Debug)]
pub struct FisherRaoBiasForward {
    spec: FisherRaoBiasSpec,
    roots: Vec<f64>,
    logits: Vec<f32>,
    close_pairs: Vec<bool>,
    gains: Vec<(f64, f64)>,
    distances: Vec<(f64, f64)>,
    scores: Vec<f32>,
}

#[derive(Debug)]
pub struct FisherRaoBiasVjp {
    /// Cotangent of the supplied logits, including the simplex-map pullback.
    pub coordinates: Vec<f32>,
    pub raw_gain: Vec<f32>,
}

/// Ungained squared Fisher-Rao distance between two logit rows.
pub fn chart_squared_distance(x: &[f32], y: &[f32]) -> Result<f64, FisherRaoError> {
    if x.len() != y.len() || x.len() < 2 {
        return Err(FisherRaoError::Shape);
    }
    if x.iter().chain(y).any(|v| !v.is_finite()) {
        return Err(FisherRaoError::NonFinite);
    }
    let logits = [x, y].concat();
    let roots = normalized_roots(&logits, x.len());
    let ((distance, _), _) = measure(&logits, &roots, x.len(), 0, x.len())?;
    Ok(distance)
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
        let norm = roots[start..].iter().map(|x| x * x).sum::<f64>().sqrt();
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
) -> Result<((f64, f64), bool), FisherRaoError> {
    let x = &logits[qi..qi + cols];
    let y = &logits[ki..ki + cols];
    let chart = CloseChart::new(x, y, &roots[ki..ki + cols]);
    let chord = (0..cols)
        .map(|i| {
            chart
                .map_or_else(
                    || roots[qi + i] - roots[ki + i],
                    |chart| chart.delta(x, y, roots[ki + i], i),
                )
                .powi(2)
        })
        .sum::<f64>();
    Ok((
        squared_distance_from_root_chord(chord.min(2.))?,
        chart.is_some(),
    ))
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
    if logits.len() != count(&[batch, time, cols])?
        || output.len() != count(&[batch, heads, queries, time])?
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
                let ((distance, _), _) = measure(logits, &roots, cols, qi, ki)?;
                for (h, &gain) in gains.iter().enumerate() {
                    output[((b * heads + h) * queries + local) * time + k] =
                        narrow(-gain * distance)?;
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
        let gains: Vec<_> = raw_gain.iter().map(|&r| softplus_gain(r)).collect();
        let mut distances = vec![(0., 0.); spec.pairs];
        let mut close_pairs = vec![false; spec.pairs];
        let mut scores = vec![0.; spec.scores];
        for b in 0..batch {
            for q in 0..time {
                for k in 0..=q {
                    let qi = (b * time + q) * cols;
                    let ki = (b * time + k) * cols;
                    let (distance, close) = measure(logits, &roots, cols, qi, ki)?;
                    close_pairs[(b * time + q) * time + k] = close;
                    distances[(b * time + q) * time + k] = distance;
                    for h in 0..spec.heads {
                        scores[((b * spec.heads + h) * time + q) * time + k] =
                            narrow(-gains[h].0 * distance.0)?;
                    }
                }
            }
        }
        Ok(Self {
            spec,
            roots,
            logits: logits.to_vec(),
            close_pairs,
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
        let mut dr = vec![0.; s.coordinates];
        let mut close_dx = vec![Sum::default(); s.coordinates];
        let mut dg = vec![0.; s.heads];
        for b in 0..batch {
            for q in 0..time {
                for k in 0..=q {
                    let (distance, slope) = self.distances[(b * time + q) * time + k];
                    let mut scale = 0.;
                    for h in 0..s.heads {
                        let g = f64::from(seed[((b * s.heads + h) * time + q) * time + k]);
                        scale -= g * self.gains[h].0;
                        dg[h] -= g * self.gains[h].1 * distance;
                    }
                    for i in 0..cols {
                        let qi = (b * time + q) * cols + i;
                        let ki = (b * time + k) * cols + i;
                        if self.close_pairs[(b * time + q) * time + k] {
                            let (dx, dy) = CloseChart::pullbacks(
                                &self.logits[qi - i..qi - i + cols],
                                &self.logits[ki - i..ki - i + cols],
                                i,
                            );
                            close_dx[qi].product(scale * slope, dx);
                            close_dx[ki].product(scale * slope, dy);
                            continue;
                        }
                        let delta = self.roots[qi] - self.roots[ki];
                        let d = scale * 2. * slope * delta;
                        dr[qi] += d;
                        dr[ki] -= d;
                    }
                }
            }
        }
        let mut dx = Vec::with_capacity(s.coordinates);
        for (roots, gradient) in self.roots.chunks_exact(cols).zip(dr.chunks_exact(cols)) {
            let pivot = (0..cols)
                .max_by(|&a, &b| roots[a].total_cmp(&roots[b]))
                .unwrap();
            // Remove a parallel component before the tangent projection. This
            // retains the high-probability logit's gradient near simplex edges.
            let residual: Vec<_> = roots
                .iter()
                .zip(gradient)
                .map(|(&r, &g)| {
                    let mut value = Sum::default();
                    value.product(g, roots[pivot]);
                    value.product(-gradient[pivot], r);
                    value.total() / roots[pivot]
                })
                .collect();
            let mut dot = Sum::default();
            for (&r, &g) in roots.iter().zip(&residual) {
                dot.product(r, g);
            }
            let dot = dot.total();
            for (&r, &g) in roots.iter().zip(&residual) {
                let mut value = close_dx[dx.len()].clone();
                value.add(0.5 * r * (g - r * dot));
                dx.push(narrow(value.total())?);
            }
        }
        Ok(FisherRaoBiasVjp {
            coordinates: dx,
            raw_gain: dg.into_iter().map(narrow).collect::<Result<_, _>>()?,
        })
    }
}

#[cfg(test)]
mod tests;
