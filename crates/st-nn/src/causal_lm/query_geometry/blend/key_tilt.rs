// SPDX-License-Identifier: AGPL-3.0-or-later
//! Contrast the source radii read by ordinary and sharpened strict-prefix QK.
use super::{decoder::QueryInput, radial_feature, CausalLmResult};
use st_kernel_contracts::attention::AttentionMask;

/// Returns head-major features (all queries or the last in each context)
/// and one radius per source slot. Keys are borrowed from the decoder.
pub(super) fn read(
    input: QueryInput<'_>,
    previous: &[f32],
    last_only: bool,
) -> CausalLmResult<(Vec<f32>, Vec<f32>)> {
    let QueryInput {
        query,
        key,
        spec,
        lag,
        ..
    } = input;
    let AttentionMask::Causal {
        query_offset: start,
    } = spec.mask()
    else {
        return Err("key tilt requires causal attention".into());
    };
    let (n, q, k, d) = (
        spec.contexts(),
        spec.queries(),
        spec.keys(),
        spec.head_dim(),
    );
    if q == 0
        || start + q != k
        || query.len() != n * q * d
        || key.len() != n * k * d
        || previous.len() != n * start
    {
        return Err("invalid key tilt prefix".into());
    }
    let mut radii = Vec::with_capacity(n * k);
    let mut output = Vec::with_capacity(if last_only { n } else { n * q });
    let mut scores = Vec::with_capacity(k);
    let first = if last_only { q - 1 } else { 0 };
    for ctx in 0..n {
        let queries = &query[ctx * q * d..(ctx + 1) * q * d];
        let keys = &key[ctx * k * d..(ctx + 1) * k * d];
        radii.extend_from_slice(&previous[ctx * start..(ctx + 1) * start]);
        radii.extend(queries.chunks_exact(d).map(radial_feature));
        for (i, row) in queries.chunks_exact(d).enumerate().skip(first) {
            let prefix = &radii[ctx * k..ctx * k + start + i];
            scores.clear();
            for j in 0..prefix.len() {
                // Lag moves only the key. Radius stays with the value slot.
                let offset = j.saturating_sub(lag) * d;
                let dot: f64 = row
                    .iter()
                    .zip(&keys[offset..offset + d])
                    .map(|(&x, &y)| f64::from(x) * f64::from(y))
                    .sum();
                scores.push(dot * f64::from(spec.scale()));
            }
            output.push(contrast(prefix, &scores));
        }
    }
    if !radii.iter().chain(&output).all(|x| x.is_finite()) {
        return Err("nonfinite key tilt feature".into());
    }
    Ok((output, radii))
}

fn contrast(radii: &[f32], scores: &[f64]) -> f32 {
    if radii.len() < 2 {
        return 0.;
    }
    // Squaring max-shifted weights gives softmax(2*s) after normalization.
    // Center on a source so identical radii give exactly zero at any scale.
    let max = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let (mut sum, mut sharp, mut mass, mut sharp_mass) = (0., 0., 0., 0.);
    for (&r, &s) in radii.iter().zip(scores) {
        let x = f64::from(r) - f64::from(radii[0]);
        let w = libm::exp(s - max);
        sum += w * x;
        sharp += w * w * x;
        mass += w;
        sharp_mass += w * w;
    }
    (0.5 * (sharp / sharp_mass - sum / mass)) as f32
}

#[cfg(test)]
mod tests {
    use super::*;
    use st_kernel_contracts::attention::AttentionSpec;

    #[test]
    fn swapping_only_keys_reverses_the_read_but_moving_both_preserves_it() {
        let shape = [1, 1, 4, 1];
        let spec = AttentionSpec::new(
            &shape,
            &shape,
            &shape,
            0.5,
            AttentionMask::Causal { query_offset: 0 },
        )
        .unwrap();
        let probe = |query: [f32; 4], key: [f32; 4], lag| {
            let input = QueryInput {
                query: &query,
                key: &key,
                value: &[0.; 4],
                spec,
                lag,
            };
            let (x, _) = read(input, &[], false).unwrap();
            assert_eq!(x[..2], [0., 0.]);
            assert_eq!(x[3], read(input, &[], true).unwrap().0[0]);
            x[2]
        };
        let q = [0., 2., 1., 3.];
        let s = 2. * std::f32::consts::LN_2;
        let x = probe(q, [0., s, 100., 0.], 0);
        // Current Q=1; second source gets 2/3 then 4/5. Radii are -1 and 0.6.
        assert!((x - 0.5 * (4. / 5. - 2. / 3.) * 1.6).abs() < 1e-7);
        assert_eq!(probe(q, [s, 0., 0., 0.], 0), -x);
        assert_eq!(probe([2., 0., 1., 0.], [s, 0., 0., 100.], 0), x);
        assert_eq!(probe(q, [0., s, 0., 0.], 1), 0.);
        assert_eq!(probe(q, [0., 0., s, 0.], 0), 0.);
        assert_eq!(probe([2., -2., 1., 0.], [0., s, 0., 0.], 0), 0.);
    }

    #[test]
    fn lag_shifts_keys_but_not_source_radii() {
        let spec = AttentionSpec::new(
            &[1, 1, 1, 1],
            &[1, 1, 4, 1],
            &[1, 1, 4, 1],
            1.,
            AttentionMask::Causal { query_offset: 3 },
        )
        .unwrap();
        let input = QueryInput {
            query: &[1.],
            key: &[0., 1., -10., 100.],
            value: &[0.; 4],
            spec,
            lag: 1,
        };
        assert!(read(input, &[-1., -1.], false).is_err());
        assert!(read(input, &[-1., -1., 1.], false).unwrap().0[0] > 0.);
        assert!(
            read(QueryInput { lag: 0, ..input }, &[-1., -1., 1.], false)
                .unwrap()
                .0[0]
                < 0.
        );
    }
}
