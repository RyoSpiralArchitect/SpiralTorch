use super::*;

#[test]
fn equal_keys_cancel_even_when_no_single_score_derivative_is_small() {
    let shape = [1, 1, 3, 1];
    let spec = AttentionSpec::new(
        &shape,
        &shape,
        &shape,
        1.,
        AttentionMask::Causal { query_offset: 0 },
    )
    .unwrap();
    let big = 2f32.powi(60);
    let k = [big; 3];
    let v = [1., 0., 0.];
    let up = [0., 0., 1.];
    let g = attention_key_lag_vjp_reference(spec, &[0.; 3], &k, &v, None, None, &up, 2).unwrap();
    assert_eq!(g.query, [0.; 3]);
    let materialized = attention_vjp_reference(spec, &[0.; 3], &k, &v, None, None, &up).unwrap();
    assert_eq!(materialized.query, g.query);
    for lag in [0, 2] {
        let (g, pair) =
            routed_attention_vjp_reference(spec, &[0.; 3], &k, &v, &[0.; 9], &up, lag).unwrap();
        assert_eq!(g.query, [0.; 3]);
        assert!(g.pair_bias.is_none());
        assert_eq!(pair, [0., 0., 0., 0., 0., 0., 2. / 9., -1. / 9., -1. / 9.]);
    }
}

#[test]
fn lag_matches_materialized_keys_and_their_scatter_adjoint() {
    let spec = AttentionSpec::new(
        &[2, 2, 2, 2],
        &[2, 2, 4, 2],
        &[2, 2, 4, 2],
        0.7,
        AttentionMask::Causal { query_offset: 2 },
    )
    .unwrap();
    let vals = |n, phase: f32| {
        (0..n)
            .map(|i| ((i as f32) * 0.79 + phase).sin())
            .collect::<Vec<_>>()
    };
    let (q, k, v, z, p, up) = (
        vals(16, 0.1),
        vals(32, -0.2),
        vals(32, 1.2),
        vals(16, 0.4),
        vals(32, -1.2),
        vals(16, 0.8),
    );
    for lag in [0, 1, 2, 7] {
        let mut shifted = k.clone();
        for c in 0..4 {
            for j in 0usize..4 {
                let a = 8 * c + 2 * j;
                let b = 8 * c + 2 * j.saturating_sub(lag);
                shifted[a..a + 2].copy_from_slice(&k[b..b + 2]);
            }
        }
        assert_eq!(
            attention_key_lag_reference(spec, &q, &k, &v, Some(&z), Some(&p), lag).unwrap(),
            attention_reference(spec, &q, &shifted, &v, Some(&z), Some(&p)).unwrap()
        );
        let actual =
            attention_key_lag_vjp_reference(spec, &q, &k, &v, Some(&z), Some(&p), &up, lag)
                .unwrap();
        let refg =
            attention_vjp_reference(spec, &q, &shifted, &v, Some(&z), Some(&p), &up).unwrap();
        assert_eq!(actual.query, refg.query);
        assert_eq!(actual.value, refg.value);
        assert_eq!(actual.z_bias, refg.z_bias);
        assert_eq!(actual.pair_bias, refg.pair_bias);
        let pair =
            attention_key_lag_pair_vjp_reference(spec, &q, &k, &v, Some(&z), &p, &up, lag).unwrap();
        assert_eq!(Some(pair), actual.pair_bias);
        let mut scatter = vec![0f64; 32];
        for c in 0..4 {
            for j in 0usize..4 {
                for d in 0..2 {
                    scatter[8 * c + 2 * j.saturating_sub(lag) + d] +=
                        f64::from(refg.key[8 * c + 2 * j + d]);
                }
            }
        }
        for (&a, b) in actual.key.iter().zip(scatter) {
            assert!((f64::from(a) - b).abs() < 1e-6);
        }
        if lag == 1 {
            let loss = |at: f32| {
                let mut keys = k.clone();
                keys[0] += at;
                attention_key_lag_reference(spec, &q, &keys, &v, Some(&z), Some(&p), 1)
                    .unwrap()
                    .iter()
                    .zip(&up)
                    .map(|(x, y)| f64::from(*x) * f64::from(*y))
                    .sum::<f64>()
            };
            assert!(((loss(0.005) - loss(-0.005)) / 0.01 - f64::from(actual.key[0])).abs() < 6e-5);
        }
    }
    let noncausal = AttentionSpec::new(
        &[2, 2, 2, 2],
        &[2, 2, 4, 2],
        &[2, 2, 4, 2],
        0.7,
        AttentionMask::None,
    )
    .unwrap();
    assert_eq!(
        attention_key_lag_reference(noncausal, &q, &k, &v, None, None, 1).unwrap_err(),
        AttentionError::KeyLagMask
    );
    assert_eq!(
        attention_key_lag_vjp_reference(noncausal, &q, &k, &v, None, None, &up, 1).unwrap_err(),
        AttentionError::KeyLagMask
    );
}

#[test]
fn common_key_components_cancel_independently_of_order() {
    let spec = AttentionSpec::new(
        &[1, 1, 1, 2],
        &[1, 1, 3, 2],
        &[1, 1, 3, 2],
        1.,
        AttentionMask::None,
    )
    .unwrap();
    let m = 2f32.powi(100);
    for (a, b) in [(0., 0.), (0., 1.), (1., 0.)] {
        let g = attention_vjp_reference(
            spec,
            &[0.; 2],
            &[m, 0., m, a, m, b],
            &[1., 0., 0., 0., 0., 0.],
            None,
            None,
            &[1., 0.],
        )
        .unwrap();
        assert_eq!(g.query, [0., -(a + b) / 9.]);
    }
}

#[test]
fn value_pullback_preserves_small_terms_across_query_rows() {
    let shape = [1, 1, 3, 1];
    let spec = AttentionSpec::new(
        &shape,
        &shape,
        &shape,
        1.,
        AttentionMask::Causal { query_offset: 0 },
    )
    .unwrap();
    let m = 2f32.powi(60);
    let g = attention_vjp_reference(
        spec,
        &[0.; 3],
        &[0.; 3],
        &[0.; 3],
        None,
        None,
        &[m, 2., -3. * m],
    )
    .unwrap();
    assert_eq!(g.value[0], 1.);
}

#[test]
fn cancellation_across_slots_precedes_division_for_the_query_and_reused_key() {
    let spec = AttentionSpec::new(
        &[1, 1, 1, 1],
        &[1, 1, 5, 1],
        &[1, 1, 5, 1],
        1.,
        AttentionMask::Causal { query_offset: 4 },
    )
    .unwrap();
    let big = 2f32.powi(100);
    let values = [1., 2., -3., 0., 0.];
    let g = attention_vjp_reference(spec, &[0.], &[big; 5], &values, None, None, &[big]).unwrap();
    assert_eq!(g.query, [0.]);
    let g = attention_key_lag_vjp_reference(spec, &[big], &[0.; 5], &values, None, None, &[big], 4)
        .unwrap();
    assert_eq!(g.key, [0.; 5]);
}

#[test]
fn subtracting_a_large_peak_value_must_not_erase_a_unit_contrast() {
    let spec = AttentionSpec::new(
        &[1, 1, 1, 2],
        &[1, 1, 2, 2],
        &[1, 1, 2, 2],
        1.,
        AttentionMask::None,
    )
    .unwrap();
    let big = 2f32.powi(60);
    let v = [big, -big, 1., 0.];
    let p = [0.; 2];
    for (gap, scale) in [(0., 1.), (40., big)] {
        let seed = [scale; 2];
        let q = [1., 0.];
        let k = [gap, 0., 0., 0.];
        let full = attention_vjp_reference(spec, &q, &k, &v, None, Some(&p), &seed).unwrap();
        let pair =
            attention_key_lag_pair_vjp_reference(spec, &q, &k, &v, None, &p, &seed, 0).unwrap();
        let e = adjoint_exp(-f64::from(gap));
        let expected = (f64::from(scale) * e / (1. + e).powi(2)) as f32;
        assert_eq!(pair, [-expected, expected]);
        assert_eq!(full.pair_bias.unwrap(), pair);
    }
}

#[test]
fn dominant_key_retains_the_opposite_of_the_tail_even_with_a_common_value() {
    let spec = AttentionSpec::new(
        &[1, 1, 1, 2],
        &[1, 1, 2, 2],
        &[1, 1, 2, 2],
        1.,
        AttentionMask::Causal { query_offset: 1 },
    )
    .unwrap();
    for peak in [0, 1] {
        let q = [1., 0.];
        let mut k = [0.; 4];
        k[peak * 2] = 40.;
        let v = [1e25, 1., 1e25, 0.];
        let seed = [1., 1e18];
        let p = [0.; 2];
        let full =
            attention_key_lag_vjp_reference(spec, &q, &k, &v, None, Some(&p), &seed, 0).unwrap();
        let pair =
            attention_key_lag_pair_vjp_reference(spec, &q, &k, &v, None, &p, &seed, 0).unwrap();
        let e = adjoint_exp(-40.);
        let expected = (f64::from(seed[1]) * e / (1. + e).powi(2)) as f32;
        assert!(expected > 4.);
        assert_eq!(pair, [expected, -expected]);
        assert_eq!(full.pair_bias.unwrap(), pair);
        assert_eq!(full.key, [expected, 0., -expected, 0.]);
    }
}

#[test]
fn frozen_inputs_do_not_require_representable_input_gradients() {
    let spec = AttentionSpec::new(
        &[1, 1, 1, 1],
        &[1, 1, 2, 1],
        &[1, 1, 2, 1],
        1.,
        AttentionMask::Causal { query_offset: 1 },
    )
    .unwrap();
    let (q, k, v, p) = ([0.], [f32::MAX, -f32::MAX], [0., 4.], [0.; 2]);
    // Equal scores, ds = [-1, 1] but dq = -2 * MAX.
    assert_eq!(
        attention_key_lag_vjp_reference(spec, &q, &k, &v, None, Some(&p), &[1.], 0).unwrap_err(),
        AttentionError::NonFinite
    );
    let pair =
        |seed: &[f32]| attention_key_lag_pair_vjp_reference(spec, &q, &k, &v, None, &p, seed, 0);
    assert_eq!(pair(&[1.]).unwrap(), [-1., 1.]);
    assert_eq!(pair(&[]), Err(AttentionError::Length));
    assert_eq!(pair(&[f32::NAN]), Err(AttentionError::NonFinite));
    assert_eq!(
        attention_key_lag_pair_vjp_reference(spec, &q, &k, &[0., 8.], None, &p, &[f32::MAX], 0),
        Err(AttentionError::NonFinite)
    );
}

#[test]
fn a_constructed_content_query_reads_the_successor_value_not_a_future_token() {
    let spec = AttentionSpec::new(
        &[1, 1, 8, 2],
        &[1, 1, 8, 2],
        &[1, 1, 8, 2],
        8.,
        AttentionMask::Causal { query_offset: 0 },
    )
    .unwrap();
    for first in 0..2 {
        for idle in 0..2 {
            for query in 0..2 {
                let mut q = [0.; 16];
                let mut k = [0.; 16];
                let mut v = [0.; 16];
                k[2 + first] = 1.;
                k[8 + 1 - first] = 1.;
                k[14 + query] = 1.;
                q[14 + query] = 1.;
                v[4] = if first == idle { 1. } else { -1. };
                v[10] = -v[4];
                let right = if query == idle { 1. } else { -1. };
                for lag in [0, 1, 2] {
                    let out =
                        attention_key_lag_reference(spec, &q, &k, &v, None, None, lag).unwrap();
                    if lag == 1 {
                        assert!(right * out[14] > 0.99);
                    } else {
                        assert!(out[14].abs() < 1e-6);
                    }
                    let mut future = v;
                    future[10] = 970.;
                    let changed =
                        attention_key_lag_reference(spec, &q, &k, &future, None, None, lag)
                            .unwrap();
                    assert_eq!(&out[..10], &changed[..10]);
                }
            }
        }
    }
}
