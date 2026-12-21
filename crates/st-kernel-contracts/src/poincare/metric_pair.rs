// SPDX-License-Identifier: AGPL-3.0-or-later
//! Joint pullback for the attractive ball and its origin-matched flat channel.
use super::{gain, margin_with_scratch, narrow, pair_terms, PoincareBiasSpec, PoincareError};
use crate::compensated::Sum;

#[derive(Debug)]
pub struct MetricPairVjp {
    pub coordinates: Vec<f32>,
    pub raw_gain: Vec<f32>,
    /// Derivative with respect to the signed, strictly negative curvature.
    pub curvature: f32,
}

// D = 4 u F(v), u = |x-y|^2 / (a b), v = c u, c = -curvature,
// F(v) = asinh(sqrt(v))^2 / v. The existing kernel is F + v F'.
// Subtracting F from the kernel loses the entire slope near the flat limit.
fn distance_slope(u: f64, v: f64, kernel: f64, distance: f64, radial: f64) -> f64 {
    let df = if v < 1e-4 {
        -1. / 3. + v * (16. / 45. - v * (12. / 35.))
    } else {
        (kernel - distance / (4. * u)) / v
    };
    4. * u * (kernel * radial + u * df)
}

/// VJP of the full causal `[B,H,T,T,2]` output of [`super::metric_pair_rows`].
/// The coordinates are shared across heads. Both channels use each head's
/// softplus gain. Sum both endpoints and channels before the only f32 cast.
pub fn metric_pair_vjp(
    spec: PoincareBiasSpec,
    coordinates: &[f32],
    raw_gain: &[f32],
    seed: &[f32],
) -> Result<MetricPairVjp, PoincareError> {
    pullback::<true>(spec, coordinates, raw_gain, seed)
}

/// Pull back just the attractive ball score, with a full `[B,H,T,T]` seed.
/// Equivalent to a zero flat-channel seed without allocating that channel.
pub fn poincare_vjp(
    spec: PoincareBiasSpec,
    coordinates: &[f32],
    raw_gain: &[f32],
    seed: &[f32],
) -> Result<MetricPairVjp, PoincareError> {
    pullback::<false>(spec, coordinates, raw_gain, seed)
}

fn pullback<const WITH_FLAT: bool>(
    spec: PoincareBiasSpec,
    coordinates: &[f32],
    raw_gain: &[f32],
    seed: &[f32],
) -> Result<MetricPairVjp, PoincareError> {
    let stride = if WITH_FLAT { 2 } else { 1 };
    let [_, steps, width] = spec.shape();
    let heads = spec.heads();
    if coordinates.len() != spec.coordinates_len()
        || raw_gain.len() != heads
        || seed.len()
            != spec
                .scores_len()
                .checked_mul(stride)
                .ok_or(PoincareError::Overflow)?
    {
        return Err(PoincareError::Length);
    }
    if coordinates
        .iter()
        .chain(raw_gain)
        .chain(seed)
        .any(|x| !x.is_finite())
    {
        return Err(PoincareError::NonFinite);
    }
    let c = -f64::from(spec.curvature());
    let gains: Vec<_> = raw_gain.iter().map(|&r| gain(r)).collect();
    let mut dg = vec![Sum::default(); heads];
    let mut dk = Sum::default();
    let mut dx = Vec::with_capacity(coordinates.len());
    let mut endpoints = vec![Sum::default(); steps * width];
    let mut margins = Vec::with_capacity(steps);
    let mut scratch = Vec::new();
    let mut ball = Sum::default();
    let mut flat = Sum::default();
    for (batch, points) in coordinates.chunks_exact(steps * width).enumerate() {
        margins.clear();
        for row in points.chunks_exact(width) {
            let margin = margin_with_scratch(row, c, &mut scratch);
            if margin <= 0. {
                return Err(PoincareError::Domain);
            }
            // Do not recover |x|^2 from 1 - margin at small curvature.
            let norm: f64 = row.iter().map(|&x| f64::from(x).powi(2)).sum();
            margins.push((margin, norm / margin));
        }
        for q in 0..steps {
            let x = &points[q * width..(q + 1) * width];
            let (a, nx) = margins[q];
            for (k, y) in points.chunks_exact(width).take(q).enumerate() {
                let (b, ny) = margins[k];
                let square = x
                    .iter()
                    .zip(y)
                    .map(|(&l, &r)| (f64::from(l) - f64::from(r)).powi(2))
                    .sum::<f64>();
                if square == 0. {
                    continue;
                }
                let (distance, v, kernel) = pair_terms(square, c, a, b);
                let tangent = 4. * square;
                // Near the flat limit keep D - tangent and kernel/(ab) - 1
                // separately: forming either ratio near 1 first can round
                // away the entire signal from opposed channel seeds.
                let residual = if v < 1e-4 && c * (nx + ny) < 1e-4 {
                    // 1/(ab) - 1, using nx = |x|^2/a and ny = |y|^2/b.
                    let extra = c * (nx + ny + c * nx * ny);
                    let f = v * (-1. / 3. + v * (8. / 45. - v * (4. / 35.)));
                    let k = v * (-2. / 3. + v * (8. / 15. - v * (16. / 35.)));
                    Some((tangent * (extra + f / (a * b)), extra + k / (a * b)))
                } else {
                    None
                };
                ball.clear();
                flat.clear();
                for (h, &(g, derivative)) in gains.iter().enumerate() {
                    let i = ((batch * heads + h) * steps + q) * steps + k;
                    let p = f64::from(seed[stride * i]);
                    narrow(-g * distance)?;
                    ball.product(p, g);
                    if let Some((difference, _)) = residual {
                        dg[h].product(p, -derivative * tangent);
                        dg[h].product(p, -derivative * difference);
                    } else {
                        dg[h].product(p, -derivative * distance);
                    }
                    if WITH_FLAT {
                        let t = f64::from(seed[stride * i + 1]);
                        narrow(-g * tangent)?;
                        flat.product(t, g);
                        dg[h].product(t, -derivative * tangent);
                    }
                }
                // The two minus signs in -gain * D(-curvature) cancel.
                let slope = distance_slope(square / (a * b), v, kernel, distance, nx + ny);
                dk.add_scaled(&ball, slope);
                for (j, (&l, &r)) in x.iter().zip(y).enumerate() {
                    let (l, r) = (f64::from(l), f64::from(r));
                    let delta = (l - r) / (a * b);
                    let left = &mut endpoints[q * width + j];
                    if let Some((_, correction)) = residual {
                        left.add_scaled(&ball, -8. * (l - r));
                        left.add_scaled(&ball, -8. * ((l - r) * correction + kernel * v * l / a));
                    } else {
                        left.add_scaled(&ball, -8. * kernel * (delta + v * l / a));
                    }
                    if WITH_FLAT {
                        left.add_scaled(&flat, -8. * (l - r));
                    }
                    let right = &mut endpoints[k * width + j];
                    if let Some((_, correction)) = residual {
                        right.add_scaled(&ball, 8. * (l - r));
                        right.add_scaled(&ball, -8. * ((r - l) * correction + kernel * v * r / b));
                    } else {
                        right.add_scaled(&ball, -8. * kernel * (-delta + v * r / b));
                    }
                    if WITH_FLAT {
                        right.add_scaled(&flat, 8. * (l - r));
                    }
                }
            }
        }
        for sum in &mut endpoints {
            dx.push(narrow(sum.total())?);
            sum.clear();
        }
    }
    Ok(MetricPairVjp {
        coordinates: dx,
        raw_gain: dg
            .iter()
            .map(|sum| narrow(sum.total()))
            .collect::<Result<_, _>>()?,
        curvature: narrow(dk.total())?,
    })
}

#[cfg(test)]
mod tests;
