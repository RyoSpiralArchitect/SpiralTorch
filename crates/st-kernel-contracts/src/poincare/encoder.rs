// SPDX-License-Identifier: AGPL-3.0-or-later
use super::{narrow, PoincareError};
use crate::compensated::Sum;

/// A row-local affine map followed by an open-ball chart. For curvature
/// k < 0 and radius fraction r, x = r u / sqrt(1 - k ||u||^2).
/// The fraction leaves headroom for f32 rounding even at saturation.
/// This is not the exponential map. Features and radius are fixed.
#[derive(Clone, Copy, Debug)]
pub struct BallEncoderSpec {
    width: usize,
    dimension: usize,
    curvature: f32,
    radius: f32,
}

#[derive(Debug)]
pub struct BallEncoderVjp {
    /// Row-major `[dimension, 1 + width]`, intercept first.
    pub parameters: Vec<f32>,
    /// Partial derivative through the chart, not through downstream scores.
    pub curvature: f32,
}

fn count(a: usize, b: usize) -> Result<usize, PoincareError> {
    a.checked_mul(b)
        .filter(|&n| u32::try_from(n).is_ok())
        .ok_or(PoincareError::Overflow)
}

fn buffer<T>(n: usize) -> Result<Vec<T>, PoincareError> {
    let mut values = Vec::new();
    values
        .try_reserve_exact(n)
        .map_err(|_| PoincareError::Overflow)?;
    Ok(values)
}

impl BallEncoderSpec {
    /// Evaluate a shared affine row on two features and subtract before
    /// rounding. The intercept cancels identically.
    pub fn slope_contrast(weights: &[f32], a: &[f32], b: &[f32]) -> Result<f64, PoincareError> {
        if weights.len() != a.len() || a.len() != b.len() || a.is_empty() {
            return Err(PoincareError::Length);
        }
        let mut sum = Sum::default();
        for ((&w, &l), &r) in weights.iter().zip(a).zip(b) {
            if !(w.is_finite() && l.is_finite() && r.is_finite()) {
                return Err(PoincareError::NonFinite);
            }
            sum.add(f64::from(w) * f64::from(l));
            sum.add(-f64::from(w) * f64::from(r));
        }
        Ok(sum.total())
    }

    pub fn new(
        width: usize,
        dimension: usize,
        curvature: f32,
        radius: f32,
    ) -> Result<Self, PoincareError> {
        if width == 0 || dimension == 0 {
            return Err(PoincareError::Shape);
        }
        count(
            width.checked_add(1).ok_or(PoincareError::Overflow)?,
            dimension,
        )?;
        if !curvature.is_finite() || curvature >= 0. {
            return Err(PoincareError::Curvature);
        }
        if !(radius > 0. && radius <= 0.99) {
            return Err(PoincareError::Domain);
        }
        Ok(Self {
            width,
            dimension,
            curvature,
            radius,
        })
    }

    pub fn parameter_count(self) -> usize {
        (1 + self.width) * self.dimension
    }

    fn validate(self, features: &[f32], parameters: &[f32]) -> Result<usize, PoincareError> {
        if features.is_empty()
            || !features.len().is_multiple_of(self.width)
            || parameters.len() != self.parameter_count()
        {
            return Err(PoincareError::Length);
        }
        let rows = features.len() / self.width;
        count(rows, self.width)?;
        let n = count(rows, self.dimension)?;
        if !features.iter().chain(parameters).all(|x| x.is_finite()) {
            return Err(PoincareError::NonFinite);
        }
        Ok(n)
    }

    /// Flat `[rows,width]` features; returns `[rows,dimension]`. Rows never interact.
    pub fn encode(self, features: &[f32], parameters: &[f32]) -> Result<Vec<f32>, PoincareError> {
        let n = self.validate(features, parameters)?;
        let mut out = buffer(n)?;
        let mut row = ChartRow::new(self.dimension)?;
        for f in features.chunks_exact(self.width) {
            row.evaluate(self, f, parameters);
            for &u in &row.affine {
                out.push(narrow(row.scale * u)?);
            }
        }
        Ok(out)
    }

    /// Pull back flat coordinate cotangents, summing over every row. Replays
    /// one affine row at a time instead of retaining a second coordinate tape.
    pub fn backward(
        self,
        features: &[f32],
        parameters: &[f32],
        seed: &[f32],
    ) -> Result<BallEncoderVjp, PoincareError> {
        if seed.len() != self.validate(features, parameters)? {
            return Err(PoincareError::Length);
        }
        if !seed.iter().all(|x| x.is_finite()) {
            return Err(PoincareError::NonFinite);
        }
        let mut grad = buffer(parameters.len())?;
        grad.resize_with(parameters.len(), Sum::default);
        let mut curvature = Sum::default();
        let mut row = ChartRow::new(self.dimension)?;
        let mut dot = Sum::default();
        let mut radial = Sum::default();
        for (f, dx) in features
            .chunks_exact(self.width)
            .zip(seed.chunks_exact(self.dimension))
        {
            row.evaluate(self, f, parameters);
            dot.clear();
            for (&u, &g) in row.affine.iter().zip(dx) {
                dot.product(u, f64::from(g));
            }
            let factor = row.scale / row.denominator;
            curvature.add_scaled(&dot, 0.5 * factor * row.norm.total());
            for ((p, &u), &g) in grad
                .chunks_exact_mut(self.width + 1)
                .zip(&row.affine)
                .zip(dx)
            {
                // Expand before scaling: in 1D the two radial terms cancel
                // exactly. Subtracting rounded dot products loses the entire
                // remaining derivative when -k ||u||^2 is very large.
                radial.clear();
                radial.add_scaled(&row.norm, f64::from(g));
                radial.add_scaled(&dot, -u);
                let du =
                    factor * (-f64::from(self.curvature)).mul_add(radial.total(), f64::from(g));
                p[0].add(du);
                for (v, &feature) in p[1..].iter_mut().zip(f) {
                    v.product(du, f64::from(feature));
                }
            }
        }
        Ok(BallEncoderVjp {
            parameters: grad
                .into_iter()
                .map(|x| narrow(x.total()))
                .collect::<Result<_, _>>()?,
            curvature: narrow(curvature.total())?,
        })
    }
}

struct ChartRow {
    affine: Vec<f64>,
    norm: Sum,
    scratch: Sum,
    scale: f64,
    denominator: f64,
}

impl ChartRow {
    fn new(dimension: usize) -> Result<Self, PoincareError> {
        let mut affine = buffer(dimension)?;
        affine.resize(dimension, 0.);
        Ok(Self {
            affine,
            norm: Sum::default(),
            scratch: Sum::default(),
            scale: 0.,
            denominator: 1.,
        })
    }

    fn evaluate(&mut self, spec: BallEncoderSpec, features: &[f32], parameters: &[f32]) {
        self.norm.clear();
        for (u, p) in self
            .affine
            .iter_mut()
            .zip(parameters.chunks_exact(spec.width + 1))
        {
            self.scratch.clear();
            self.scratch.add(f64::from(p[0]));
            for (&w, &f) in p[1..].iter().zip(features) {
                self.scratch.add(f64::from(w) * f64::from(f));
            }
            *u = self.scratch.total();
            self.norm.product(*u, *u);
        }
        self.denominator = 1. - f64::from(spec.curvature) * self.norm.total();
        self.scale = f64::from(spec.radius) / self.denominator.sqrt();
    }
}

#[cfg(test)]
mod tests;
