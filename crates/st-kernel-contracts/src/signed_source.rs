// SPDX-License-Identifier: AGPL-3.0-or-later
//! Distance-free pair channels from one bounded scalar per source position.
use crate::pair_bias::softplus_gain;
use thiserror::Error;

#[derive(Debug, Error, PartialEq)]
pub enum SignedSourceError {
    #[error("expected nonempty [groups, steps] with 1..=steps suffix queries")]
    Shape,
    #[error("signed source dimensions overflow")]
    Overflow,
    #[error("wrong source or pair buffer length")]
    Length,
    #[error("expected finite raw gain and source components in [-1,1]")]
    Domain,
}

/// Fill `[groups, queries, steps, 2]` with `[-g*u, +g*u]` from `[groups, steps]`.
/// Each group is one sequence and head. The query rows are the last
/// `queries` positions. Future scores are zero-filled, not a causal mask.
/// Validate before writing; |u| <= 1 keeps both channels finite.
pub fn signed_source_rows(
    [groups, steps]: [usize; 2],
    queries: usize,
    source: &[f32],
    raw_gain: f32,
    output: &mut [f32],
) -> Result<(), SignedSourceError> {
    use SignedSourceError::*;
    if groups == 0 || queries == 0 || queries > steps {
        return Err(Shape);
    }
    let n = groups.checked_mul(steps).ok_or(Overflow)?;
    let m = n
        .checked_mul(queries)
        .and_then(|v| v.checked_mul(2))
        .ok_or(Overflow)?;
    if source.len() != n || output.len() != m {
        return Err(Length);
    }
    if !raw_gain.is_finite() || !source.iter().all(|x| (-1.0..=1.0).contains(x)) {
        return Err(Domain);
    }
    let gain = softplus_gain(raw_gain).0;
    for (values, target) in source
        .chunks_exact(steps)
        .zip(output.chunks_exact_mut(queries * steps * 2))
    {
        // Every causal row is a prefix of the last row.
        let (prefix, full) = target.split_at_mut((queries - 1) * steps * 2);
        for (&u, pair) in values.iter().zip(full.as_chunks_mut::<2>().0) {
            let score = (gain * f64::from(u)) as f32;
            *pair = [-score, score];
        }
        for (i, row) in prefix.chunks_exact_mut(steps * 2).enumerate() {
            let end = (steps - queries + i + 1) * 2;
            row[..end].copy_from_slice(&full[..end]);
            row[end..].fill(0.);
        }
    }
    Ok(())
}

/// Cotangent of all causal signed-source pairs with respect to `[groups,steps]`
/// bounded scalars. The forward is linear in these inputs, independent of
/// the scalars themselves. Future slots are ignored after validation.
pub fn signed_source_vjp(
    [groups, steps]: [usize; 2],
    raw_gain: f32,
    seed: &[f64],
) -> Result<Vec<f64>, SignedSourceError> {
    use SignedSourceError::*;
    if groups == 0 || steps == 0 {
        return Err(Shape);
    }
    let len = groups.checked_mul(steps).ok_or(Overflow)?;
    if len
        .checked_mul(steps)
        .and_then(|v| v.checked_mul(2))
        .ok_or(Overflow)?
        != seed.len()
    {
        return Err(Length);
    }
    if !raw_gain.is_finite() || seed.iter().any(|v| !v.is_finite()) {
        return Err(Domain);
    }
    let gain = softplus_gain(raw_gain).0;
    let mut result = vec![0.; len];
    let mut sum = crate::compensated::Sum::default();
    for (g, rows) in seed.chunks_exact(steps * steps * 2).enumerate() {
        for j in 0..steps {
            sum.clear();
            for row in rows.chunks_exact(steps * 2).skip(j) {
                sum.add(row[2 * j + 1]);
                sum.add(-row[2 * j]);
            }
            let value = gain * sum.total();
            if !value.is_finite() {
                return Err(Domain);
            }
            result[g * steps + j] = value;
        }
    }
    Ok(result)
}

#[test]
fn signed_adjoint_counts_only_visible_slots() {
    let g = softplus_gain(0.).0;
    let s = [1., 4., 100., -100., 3., 1., 2., 1.];
    assert_eq!(signed_source_vjp([1, 2], 0., &s).unwrap(), [g, -g]);
    assert!(signed_source_vjp([1, 2], 0., &[f64::NAN; 8]).is_err());
    assert!(signed_source_vjp([1, 2], 0., &s[..7]).is_err());
}

/// In-place adjoint of q / sqrt(1 + q.q), for one bounded query row.
/// Preserve the unit term through cancellation in (1 + q.q)g - (q.g)q.
pub fn bounded_row_vjp(q: &[f32], gradient: &mut [f64]) -> Result<(), SignedSourceError> {
    use crate::compensated::Sum;
    if q.len() != gradient.len() {
        return Err(SignedSourceError::Length);
    }
    if q.iter().any(|x| !x.is_finite()) || gradient.iter().any(|x| !x.is_finite()) {
        return Err(SignedSourceError::Domain);
    }
    let mut square = Sum::default();
    let mut dot = Sum::default();
    square.add(1.);
    for (&v, &g) in q.iter().zip(gradient.iter()) {
        let v = f64::from(v);
        square.add(v * v);
        dot.product(v, g);
    }
    let scale = square.total() * square.total().sqrt();
    let mut residual = Sum::default();
    for (&v, g) in q.iter().zip(gradient) {
        residual.clear();
        residual.add_scaled(&square, *g);
        residual.add_scaled(&dot, -f64::from(v));
        *g = residual.total() / scale;
        if !g.is_finite() {
            return Err(SignedSourceError::Domain);
        }
    }
    Ok(())
}

#[test]
fn large_radial_gradient_retains_unit_term() {
    let mut g = [2f64.powi(81)];
    bounded_row_vjp(&[2f32.powi(27)], &mut g).unwrap();
    assert_eq!(g, [1.]);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn suffix_rows_use_absolute_positions_and_separate_groups() {
        let inputs = [0.5, -1., 1., -0.25, 0., 0.75];
        let mut out = [f32::NAN; 24];
        signed_source_rows([2, 3], 2, &inputs, 0., &mut out).unwrap();
        for (g, block) in out.as_chunks::<12>().0.iter().enumerate() {
            for (i, row) in block.as_chunks::<6>().0.iter().enumerate() {
                for (k, &pair) in row.as_chunks::<2>().0.iter().enumerate() {
                    let u = if k <= i + 1 { inputs[g * 3 + k] } else { 0. };
                    let expected = (std::f64::consts::LN_2 * f64::from(u)) as f32;
                    assert_eq!(pair, [-expected, expected]);
                }
            }
        }
    }

    #[test]
    fn invalid_inputs_leave_destination_intact() {
        use SignedSourceError::*;
        let mut out = [3.; 4];
        for (shape, q, src, gain, err) in [
            ([0, 2], 1, [0.; 2], 0., Shape),
            ([1, 1], 2, [0.; 2], 0., Shape),
            ([usize::MAX, 2], 1, [0.; 2], 0., Overflow),
            ([1, usize::MAX], 1, [0.; 2], 0., Overflow),
            ([1, 2], 2, [0.; 2], 0., Length),
            ([1, 2], 1, [1., f32::NAN], 0., Domain),
            ([1, 2], 1, [0., -1.01], 0., Domain),
            ([1, 2], 1, [0.; 2], f32::INFINITY, Domain),
        ] {
            assert_eq!(signed_source_rows(shape, q, &src, gain, &mut out), Err(err));
            assert_eq!(out, [3.; 4]);
        }
        signed_source_rows([1, 2], 1, &[1., -1.], f32::MAX, &mut out).unwrap();
        assert!(out.iter().all(|x| x.is_finite()));
    }
}
