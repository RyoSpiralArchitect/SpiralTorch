// SPDX-License-Identifier: AGPL-3.0-or-later
//! Frozen pair scores comparing each query with earlier queries, not keys.
use crate::{compensated::Sum, pair_bias::softplus_gain};
use thiserror::Error;

#[derive(Debug, Error, PartialEq)]
pub enum CosineError {
    #[error("expected positive [groups, steps, dim] and 1..=steps suffix queries")]
    Shape,
    #[error("cosine dimensions overflow")]
    Overflow,
    #[error("query or score buffer length mismatch")]
    Length,
    #[error("expected finite queries and raw gain")]
    NonFinite,
}

/// Fill `[groups, queries, steps, 2]` for the final queries of each group.
/// Channels are `[+g*cos, -g*cos]`, g=softplus(raw_gain). A zero vector is
/// neutral even against itself. Future slots are zero, not a causal mask.
/// All inputs are validated before writing. Finite f32 squares, including
/// those of subnormals, are representable in f64.
pub fn signed_cosine_rows(
    [groups, steps, dim]: [usize; 3],
    queries: usize,
    vectors: &[f32],
    raw_gain: f32,
    output: &mut [f32],
) -> Result<(), CosineError> {
    use CosineError::*;
    if [groups, steps, dim, queries].contains(&0) || queries > steps {
        return Err(Shape);
    }
    let n = groups.checked_mul(steps).ok_or(Overflow)?;
    let inputs = n.checked_mul(dim).ok_or(Overflow)?;
    let scores = n
        .checked_mul(queries)
        .and_then(|v| v.checked_mul(2))
        .ok_or(Overflow)?;
    if vectors.len() != inputs || output.len() != scores {
        return Err(Length);
    }
    if !raw_gain.is_finite() || vectors.iter().any(|x| !x.is_finite()) {
        return Err(NonFinite);
    }
    let gain = softplus_gain(raw_gain).0;
    let mut inverse = Vec::with_capacity(steps);
    let mut dot = Sum::default();
    for (group, block) in vectors
        .chunks_exact(steps * dim)
        .zip(output.chunks_exact_mut(queries * steps * 2))
    {
        inverse.clear();
        for row in group.chunks_exact(dim) {
            let n2 = row.iter().map(|&v| f64::from(v).powi(2)).sum::<f64>();
            inverse.push(if n2 == 0. { 0. } else { 1. / n2.sqrt() });
        }
        for (local, row) in block.chunks_exact_mut(steps * 2).enumerate() {
            let i = steps - queries + local;
            let query = &group[i * dim..(i + 1) * dim];
            let (visible, future) = row.split_at_mut((i + 1) * 2);
            future.fill(0.);
            for (j, (pair, source)) in visible
                .as_chunks_mut::<2>()
                .0
                .iter_mut()
                .zip(group.chunks_exact(dim))
                .enumerate()
            {
                // A large gain can make a small residual after cancellation visible.
                // Products of two f32 values are exact in f64.
                dot.clear();
                for (&x, &y) in query.iter().zip(source) {
                    dot.add(f64::from(x) * f64::from(y));
                }
                let cosine = (dot.total() * inverse[i] * inverse[j]).clamp(-1., 1.);
                let s = (gain * cosine) as f32;
                pair.copy_from_slice(&[s, -s]);
            }
        }
    }
    Ok(())
}

/// Pull back full causal `[groups,steps,steps,2]` score seeds to both
/// endpoints. The neutral zero-vector branch has a zero adjoint by
/// convention (cosine is not differentiable at the origin).
pub fn signed_cosine_vjp(
    [groups, steps, dim]: [usize; 3],
    vectors: &[f32],
    raw_gain: f32,
    seed: &[f64],
) -> Result<Vec<f64>, CosineError> {
    use CosineError::*;
    if [groups, steps, dim].contains(&0) {
        return Err(Shape);
    }
    let n = groups.checked_mul(steps).ok_or(Overflow)?;
    if n.checked_mul(dim).ok_or(Overflow)? != vectors.len()
        || n.checked_mul(steps)
            .and_then(|v| v.checked_mul(2))
            .ok_or(Overflow)?
            != seed.len()
    {
        return Err(Length);
    }
    if !raw_gain.is_finite()
        || vectors.iter().any(|x| !x.is_finite())
        || seed.iter().any(|x| !x.is_finite())
    {
        return Err(NonFinite);
    }
    let gain = softplus_gain(raw_gain).0;
    let mut out = vec![0.; vectors.len()];
    let mut dot = Sum::default();
    let mut residual = Sum::default();
    let mut norms = vec![Sum::default(); steps];
    let mut endpoints = vec![Sum::default(); steps * dim];
    for (g, group) in vectors.chunks_exact(steps * dim).enumerate() {
        for (norm, row) in norms.iter_mut().zip(group.chunks_exact(dim)) {
            norm.clear();
            for &v in row {
                norm.add(f64::from(v).powi(2));
            }
        }
        for i in 0..steps {
            let qi = g * steps + i;
            let nx = norms[i].total();
            if nx == 0. {
                continue;
            }
            // The diagonal score is constant, not two independent endpoints.
            for j in 0..i {
                let kj = g * steps + j;
                let ny = norms[j].total();
                let offset = (qi * steps + j) * 2;
                let scale = gain * (seed[offset] - seed[offset + 1]);
                if ny == 0. || scale == 0. {
                    continue;
                }
                let scale = scale / (nx.sqrt() * ny.sqrt());
                dot.clear();
                for k in 0..dim {
                    dot.add(f64::from(vectors[qi * dim + k]) * f64::from(vectors[kj * dim + k]));
                }
                for k in 0..dim {
                    let x = f64::from(vectors[qi * dim + k]);
                    let y = f64::from(vectors[kj * dim + k]);
                    // Keep the projection residual before division: tiny
                    // parallel vectors must not yield a huge false gradient.
                    residual.clear();
                    residual.add_scaled(&norms[i], y);
                    residual.add_scaled(&dot, -x);
                    endpoints[i * dim + k].add(scale * residual.total() / nx);
                    residual.clear();
                    residual.add_scaled(&norms[j], x);
                    residual.add_scaled(&dot, -y);
                    endpoints[j * dim + k].add(scale * residual.total() / ny);
                }
            }
        }
        for (slot, sum) in out[g * steps * dim..].iter_mut().zip(&mut endpoints) {
            *slot = sum.total();
            if !slot.is_finite() {
                return Err(NonFinite);
            }
            sum.clear();
        }
    }
    Ok(out)
}

#[test]
fn cosine_adjoint_uses_both_endpoints_and_no_future_or_self_term() {
    let g = softplus_gain(0.).0;
    let s = [2., 3., 100., 0., 2., 1., 3., 2.];
    let apply = |v: &[f32]| signed_cosine_vjp([1, 2, 2], v, 0., &s).unwrap();
    assert_eq!(apply(&[1., 0., 0., 2.]), [0., g, g / 2., 0.]);
    let t = f32::from_bits(1);
    assert_eq!(apply(&[t, 3. * t, 2. * t, 6. * t]), [0.; 4]);
    assert_eq!(apply(&[0., 0., t, 1.]), [0.; 4]);
    assert!(signed_cosine_vjp([1, 2, 2], &[1.; 4], 0., &[f64::NAN; 8]).is_err());
}

#[test]
fn cosine_retains_small_endpoint_between_opposite_large_terms() {
    let mut seed = [0.; 32];
    seed[8] = 2f64.powi(60);
    seed[16] = 1.;
    seed[24] = -seed[8];
    let g = signed_cosine_vjp([1, 4, 2], &[1., 0., 0., 1., 0., 1., 0., 1.], 0., &seed).unwrap();
    assert_eq!(g[1], softplus_gain(0.).0);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cancellation_before_large_gain_preserves_the_residual() {
        let t = 2f32.powi(-30);
        let x = [1., t, 1., 1., t, -1.];
        let mut out = [0.; 4];
        signed_cosine_rows([1, 2, 3], 1, &x, 2f32.powi(61), &mut out).unwrap();
        assert_eq!(&out[..2], &[1., -1.]);
    }

    #[test]
    fn suffix_is_causal_scale_free_and_zero_safe() {
        let tiny = f32::from_bits(1);
        let big = f32::MAX;
        let x = [tiny, 0., -big, 0., 3., 4., 0., 0., 0., 2., big, 0.];
        let mut out = [f32::NAN; 24];
        signed_cosine_rows([2, 3, 2], 2, &x, 0., &mut out).unwrap();
        let expected = [-1., 1., 0., 0.6, -0.6, 1., 0., 1., 0., 0., 0., 1.];
        for (&pair, cos) in out.as_chunks::<2>().0.iter().zip(expected) {
            let score = (std::f64::consts::LN_2 * cos) as f32;
            assert_eq!(pair, [score, -score]);
        }
        let mut full = [f32::NAN; 36];
        signed_cosine_rows([2, 3, 2], 3, &x, 0., &mut full).unwrap();
        assert_eq!(&full[18..24], &[0.; 6]);
        assert_eq!(&out[..12], &full[6..18]);
        assert_eq!(&out[12..], &full[24..]);
    }

    #[test]
    fn validate_even_cached_values_before_writing() {
        use CosineError::*;
        let mut out = [2.; 4];
        for (shape, q, x, g, error) in [
            ([0, 2, 1], 1, [0.; 2], 0., Shape),
            ([1, 2, 1], 0, [0.; 2], 0., Shape),
            ([1, 2, 1], 3, [0.; 2], 0., Shape),
            ([1, 2, 1], 2, [0.; 2], 0., Length),
            ([1, usize::MAX, 1], 1, [0.; 2], 0., Overflow),
            ([1, 2, usize::MAX], 1, [0.; 2], 0., Overflow),
            ([1, 2, 1], 1, [f32::NAN, 0.], 0., NonFinite),
            ([1, 2, 1], 1, [0.; 2], f32::INFINITY, NonFinite),
        ] {
            assert_eq!(signed_cosine_rows(shape, q, &x, g, &mut out), Err(error));
            assert_eq!(out, [2.; 4]);
        }
    }
}
