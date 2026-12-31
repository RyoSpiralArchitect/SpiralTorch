use super::*;
mod partition;

#[test]
fn replay_shared_key_denominator_tail() {
    // The first two rows leave a strictly negative residual below f64.
    // The final row either contributes zero or the exact overflow midpoint.
    let t = f32::from_bits(1);
    let p = |i| 2f32.powi(i);
    let (x, m) = (-124.5f32, -1000.);
    let (y, z) = (x + p(-17), x + p(-16));
    let kv = [1, 1, 20, 1];
    let s = AttentionSpec::new(
        &[1, 1, 3, 1],
        &kv,
        &kv,
        t,
        AttentionMask::Causal { query_offset: 17 },
    )
    .unwrap();
    let mut b = [m; 60];
    for i in [0usize, 20] {
        b[i..i + 18].copy_from_slice(&[x, y, z, x, z, 0., m, m, m, x, y, z, y, y, 0., m, m, m]);
    }
    b[26] = x;
    b[35] = x;
    for i in [7usize, 8, 16, 17] {
        b[40 + i] = 0.;
    }
    let mut v = [0.; 20];
    for (i, h) in [(0usize, 79), (9, 54)] {
        v[i..i + 3].copy_from_slice(&[t, -2. * t, t]);
        v[i + 7..i + 9].fill(p(h));
    }
    let got = [0., p(100)].map(|u| {
        linear_pair_attention_vjp_reference::<1>(
            s,
            &[t, -t, p(100)],
            &[0.; 20],
            &v,
            &b,
            &b,
            &[t, t, u],
            8,
        )
        .map(|(g, _)| g.key[0].to_bits())
    });
    assert_eq!(got, [Ok(0x80000000), Ok(f32::MAX.to_bits())]);
}

#[test]
fn replay_shared_key_nonretained_negative_zero() {
    let t = f32::from_bits(1);
    // Choose a fourth difference with a tiny nonzero residual D.
    // The groups have the same dot sum but differ in mass by D,
    // hence dK[0] = -D^2 * t^4 / Z^2, strictly negative.
    let c = [1i32, -4, 6, -4, 1];
    let x = (0..4096)
        .find_map(|i| {
            let x = [0, 1, 2, 3, 4].map(|j| -124.5f32 + (i + j) as f32 / 131072.);
            let r: i128 = x
                .into_iter()
                .zip(c)
                .map(|(z, m)| adjoint_exp(z.into()).to_bits() as i128 * m as i128)
                .sum();
            (1..=8).contains(&r.abs()).then_some(x)
        })
        .unwrap();
    let (mut b, mut v) = (vec![], vec![]);
    for side in [1, -1] {
        for (z, m) in x.into_iter().zip(c) {
            b.push(z);
            v.push(m as f32 * t);
            for _ in 0..side * m {
                b.push(z);
                v.push(0.);
            }
        }
        b.extend([0.; 1024]);
        v.extend([0.; 1024]);
    }
    let n = b.len();
    let kv = [1, 1, n, 1];
    let s = AttentionSpec::new(
        &[1, 1, 1, 1],
        &kv,
        &kv,
        t,
        AttentionMask::Causal {
            query_offset: n - 1,
        },
    )
    .unwrap();
    let (g, _) = linear_pair_attention_vjp_reference::<1>(
        s,
        &[t],
        &vec![0.; n],
        &v,
        &b,
        &b,
        &[t],
        n / 2 - 1,
    )
    .unwrap();
    assert_eq!(g.key[0].to_bits(), (-0f32).to_bits());
}

#[test]
fn replay_lagged_zero_sign_parity() {
    let kv = [1, 1, 3, 1];
    let s = AttentionSpec::new(
        &[1, 1, 1, 1],
        &kv,
        &kv,
        1.,
        AttentionMask::Causal { query_offset: 2 },
    )
    .unwrap();
    let (q, k, v) = ([1.], [1., 0., 0.], [-2., 2., 2.]);
    let (g, w) =
        linear_pair_attention_vjp_reference::<1>(s, &q, &k, &v, &[0.; 3], &[1.; 3], &[1.], 2)
            .unwrap();
    let b = [0., 0., -700.];
    let mut actual = vec![g.query[0].to_bits(), w[0].to_bits()];
    for sign in [1., -1.] {
        let u = [sign * f32::from_bits(1)];
        let full = attention_key_lag_vjp_reference(s, &q, &k, &v, None, Some(&b), &u, 2).unwrap();
        let pair = attention_key_lag_pair_vjp_reference(s, &q, &k, &v, None, &b, &u, 2).unwrap();
        actual.push(full.pair_bias.unwrap()[2].to_bits());
        actual.push(pair[2].to_bits());
    }
    let negative = (-0f32).to_bits();
    assert_eq!(actual, [0, 0, 0, 0, negative, negative]);
}

#[test]
fn replay_shared_value_underflows_before_multiplication() {
    let kv = [1, 1, 3, 1];
    let s = AttentionSpec::new(&[1, 1, 2, 1], &kv, &kv, 1., AttentionMask::None).unwrap();
    let m = 2f32.powi(53);
    let g = attention_vjp_reference(
        s,
        &[0.; 2],
        &[0.; 3],
        &[0.; 3],
        None,
        Some(&[0., 0., -743.75, 0., 0., -743.375]),
        &[-7. * m, 4. * m],
    )
    .unwrap();
    assert_eq!(g.value[2].to_bits(), (-0f32).to_bits());
}

#[test]
fn replay_lag_query_matches_coefficient_sign() {
    let kv = [1, 1, 3, 1];
    let s = AttentionSpec::new(
        &[1, 1, 1, 1],
        &kv,
        &kv,
        1.,
        AttentionMask::Causal { query_offset: 2 },
    )
    .unwrap();
    let (g, w) = linear_pair_attention_vjp_reference::<1>(
        s,
        &[1.],
        &[0., 1., 0.],
        &[0., 0., 1e-30],
        &[0., 0., -701.],
        &[0., 0., 1.],
        &[1.],
        1,
    )
    .unwrap();
    assert_eq!(g.query[0].to_bits(), w[0].to_bits());
    assert_eq!(g.query[0].to_bits(), 0);
}

#[test]
fn tiny_squared_mass_selects_the_finite_side_of_the_overflow_tie() {
    // Let A=1+exp(-36.625), e=exp(-380), T=MAX+2^103.
    // dQ_0 = T*(1-e^2/(2A+e)^2), just *below* overflow even though
    // evaluating e^2 directly in f64 loses the deciding bit.
    let spec = AttentionSpec::new(
        &[1, 1, 1, 2],
        &[1, 1, 5, 2],
        &[1, 1, 5, 2],
        1.,
        AttentionMask::None,
    )
    .unwrap();
    let p = [0., 1., 0., 1., 0.];
    let k = p.map(|x| [x, 0.]).concat();
    let v = p.map(|x| [4. * x; 2]).concat();
    let bias = [0., 0., -36.625, -36.625, -380.];
    let features = (0..5).flat_map(|i| [p[i], bias[i]]).collect::<Vec<_>>();
    for sign in [1., -1.] {
        let grad = [sign * f32::MAX, sign * 2f32.powi(103)];
        let g = attention_vjp_reference(spec, &[0.; 2], &k, &v, None, Some(&bias), &grad).unwrap();
        assert_eq!(g.query[0], sign * f32::MAX);
        let (_, w) = linear_pair_attention_vjp_reference::<2>(
            spec, &[0.; 2], &[0.; 10], &v, &bias, &features, &grad, 0,
        )
        .unwrap();
        assert_eq!(w[0], sign * f32::MAX);
    }
}

#[test]
fn shared_value_preserves_negative_zero_after_refinement() {
    let spec = AttentionSpec::new(
        &[1, 1, 1, 1],
        &[1, 1, 2, 1],
        &[1, 1, 2, 1],
        1.,
        AttentionMask::None,
    )
    .unwrap();
    let g = attention_vjp_reference(
        spec,
        &[0.],
        &[0.; 2],
        &[0.; 2],
        None,
        None,
        &[-f32::from_bits(1)],
    )
    .unwrap();
    for x in g.value {
        assert_eq!(x.to_bits(), (-0f32).to_bits());
    }
}

#[test]
fn paired_rows_cancel_before_expanding_unrelated_denominators() {
    let spec = AttentionSpec::new(
        &[1, 1, 96, 1],
        &[1, 1, 50, 1],
        &[1, 1, 50, 1],
        1.,
        AttentionMask::None,
    )
    .unwrap();
    let mut value = [0.; 50];
    value[0] = 1.;
    for adjacent in [false, true] {
        let mut bias = vec![-1000.; 96 * 50];
        let mut upstream = [0.; 96];
        for (i, row) in bias.as_chunks_mut::<50>().0.iter_mut().enumerate() {
            let pair = if adjacent { i / 2 } else { i % 48 };
            let negative = if adjacent { i % 2 == 1 } else { i >= 48 };
            row[..2].fill(0.);
            row[2..3 + pair].fill(-700.);
            upstream[i] = if negative { -1. } else { 1. };
        }
        let g = attention_vjp_reference(
            spec,
            &[1.; 96],
            &[0.; 50],
            &value,
            None,
            Some(&bias),
            &upstream,
        )
        .unwrap();
        assert_eq!(g.key, [0.; 50]);
        assert_eq!(g.value, [0.; 50]);
    }
}

#[test]
fn replay_lag_reduces_shared_key_slots_before_adding_a_row() {
    // dK[0] = -2 + 2. All rows after visible length four contribute
    // exactly zero even though the two individual derivatives are +/-1/n.
    const N: usize = 1027;
    let shape = [1, 1, N, 1];
    let spec = AttentionSpec::new(
        &shape,
        &shape,
        &shape,
        1.,
        AttentionMask::Causal { query_offset: 0 },
    )
    .unwrap();
    let mut value = [0.; N];
    value[..5].copy_from_slice(&[1., -1., 1., 0., -1.]);
    let mut seed = [1.; N];
    seed[2..4].copy_from_slice(&[9., -16.]);
    let grads =
        attention_key_lag_vjp_reference(spec, &[1.; N], &[0.; N], &value, None, None, &seed, 1)
            .unwrap();
    assert_eq!(grads.key[0].to_bits(), 0);
}

#[test]
fn replay_shared_key_preserves_negative_underflow_but_not_false_residues() {
    let run = |values: &[f32], bias: &[f32], basis: &[f32]| {
        let kv = [1, 1, values.len(), 1];
        let spec = AttentionSpec::new(
            &[1, 1, 1, 1],
            &kv,
            &kv,
            1.,
            AttentionMask::Causal {
                query_offset: values.len() - 1,
            },
        )
        .unwrap();
        linear_pair_attention_vjp_reference::<1>(
            spec,
            &[1.],
            &vec![0.; values.len()],
            values,
            bias,
            basis,
            &[1.],
            1,
        )
        .unwrap()
    };
    let (a, coefficient) = run(&[0., 0., 1e-30], &[700., 700., 0.], &[1., 1., 0.]);
    let (b, _) = run(&[2e-20, -2e-20], &[700., 0.], &[1., 0.]);
    let negative = (-0f32).to_bits();
    assert_eq!(
        [
            a.key[0].to_bits(),
            coefficient[0].to_bits(),
            b.key[0].to_bits()
        ],
        [negative, negative, 0],
    );
}

#[test]
fn replay_value_keeps_sign_of_nonzero_subnormal_products() {
    let spec = AttentionSpec::new(
        &[1, 1, 3, 1],
        &[1, 1, 2, 1],
        &[1, 1, 2, 1],
        1.,
        AttentionMask::None,
    )
    .unwrap();
    let g = attention_vjp_reference(
        spec,
        &[0.; 3],
        &[0.; 2],
        &[0.; 2],
        None,
        Some(&[0., -744.5, 0., -744.5, 0., -744.5]),
        &[-1.375, 0.625, 0.625],
    )
    .unwrap();
    assert_eq!(g.value[1].to_bits(), (-0.0_f32).to_bits());
}

#[test]
fn shared_value_preserves_negative_zero_on_underflowing_product() {
    let spec = AttentionSpec::new(
        &[1, 1, 1, 1],
        &[1, 1, 2, 1],
        &[1, 1, 2, 1],
        1.,
        AttentionMask::None,
    )
    .unwrap();
    let g = attention_vjp_reference(
        spec,
        &[0.],
        &[0.; 2],
        &[0.; 2],
        None,
        Some(&[0., -700.]),
        &[-f32::from_bits(1)],
    )
    .unwrap();
    assert_eq!(g.value[1].to_bits(), (-0.0_f32).to_bits());
}

#[test]
fn negative_residual_from_separately_divided_rows_preserves_its_sign() {
    // dV[0] = 1/(1+2*exp(-240)) - 1 < 0, even when adding three
    // truncated copies of -1/3 would place it on the other side of zero.
    let spec = AttentionSpec::new(
        &[1, 1, 4, 1],
        &[1, 1, 3, 1],
        &[1, 1, 3, 1],
        1.,
        AttentionMask::None,
    )
    .unwrap();
    let mut bias = [0.; 12];
    bias[1] = -240.;
    bias[2] = -240.;
    for sign in [1., -1.] {
        let v = attention_vjp_reference(
            spec,
            &[0.; 4],
            &[0.; 3],
            &[0.; 3],
            None,
            Some(&bias),
            &[sign, -sign, -sign, -sign],
        )
        .unwrap()
        .value;
        assert_eq!(v[0].to_bits(), (-sign * 0f32).to_bits());
    }
}

#[test]
fn linear_pair_parameter_bounds_precede_any_data_access() {
    let spec = |heads| {
        let shape = [1, heads, 1, 1];
        AttentionSpec::new(&shape, &shape, &shape, 1., AttentionMask::None).unwrap()
    };
    for bad in [
        linear_pair_attention_vjp_reference::<0>(spec(1), &[], &[], &[], &[], &[], &[], 0),
        linear_pair_attention_vjp_reference::<65>(spec(1), &[], &[], &[], &[], &[], &[], 0),
    ] {
        assert!(matches!(bad, Err(AttentionError::Shape)));
    }
    let heads = (1 << 14) + 1;
    let input = vec![0.; heads];
    assert!(matches!(
        linear_pair_attention_vjp_reference::<64>(
            spec(heads),
            &input,
            &input,
            &input,
            &input,
            &[0.; 64],
            &input,
            0
        ),
        Err(AttentionError::Length)
    ));
}

#[test]
fn thirds_at_overflow_tie() {
    // At uniform attention the slot-2 basis receives 2*u/3 and each value u/3.
    // Three identical divisions add to an exact integer multiple of u.
    let spec = AttentionSpec::new(
        &[1, 1, 7, 1],
        &[1, 1, 3, 1],
        &[1, 1, 3, 1],
        1.,
        AttentionMask::None,
    )
    .unwrap();
    let f = f32::MAX;
    let h = 2.0_f32.powi(103);
    for sign in [1., -1.] {
        let grad = [f / 2., f / 2., f / 2., h / 2., h / 2., h / 2., 0.].map(|x| sign * x);
        let keyed = |u: &[f32]| {
            linear_pair_attention_vjp_reference::<1>(
                spec,
                &[0.; 7],
                &[0.; 3],
                &[0., 0., 1.],
                &[0.; 21],
                &[0., 0., 3.].repeat(7),
                u,
                0,
            )
        };
        let value =
            |u: &[f32]| attention_vjp_reference(spec, &[0.; 7], &[0.; 3], &[0.; 3], None, None, u);
        let mut just_below = grad;
        just_below[6] = -sign * f32::from_bits(1);
        assert_eq!(keyed(&just_below).unwrap().1, [sign * f]);
        assert_eq!(
            value(&just_below.map(|u| 2. * u)).unwrap().value,
            [sign * f; 3]
        );
        assert!(matches!(keyed(&grad), Err(AttentionError::NonFinite)));
        assert!(matches!(
            value(&grad.map(|u| 2. * u)),
            Err(AttentionError::NonFinite)
        ));
    }
}

#[test]
fn query_and_pair_round_the_expanded_numerator() {
    let spec = AttentionSpec::new(
        &[1, 1, 1, 3],
        &[1, 1, 2, 3],
        &[1, 1, 2, 3],
        1.,
        AttentionMask::None,
    )
    .unwrap();
    let q = [0.; 3];
    let k = [0., 0., 0., 1., 0., 0.];
    let v = [0., 0., 0., 4., 4., 4.];
    for sign in [1., -1.] {
        let f = sign * f32::MAX;
        let h = sign * 2f32.powi(103);
        let seed = [f, h, -sign];
        let full = attention_vjp_reference(spec, &q, &k, &v, None, Some(&[0.; 2]), &seed).unwrap();
        assert_eq!(full.query, [f, 0., 0.]);
        assert_eq!(full.pair_bias.unwrap(), [-f, f]);
        let pair = |u: &[f32]| {
            attention_key_lag_pair_vjp_reference(spec, &q, &k, &v, None, &[0.; 2], u, 0)
        };
        assert_eq!(pair(&seed).unwrap(), [-f, f]);
        assert!(matches!(pair(&[f, h, 0.]), Err(AttentionError::NonFinite)));
        assert!(matches!(
            pair(&[f, h, sign]),
            Err(AttentionError::NonFinite)
        ));
    }
}

#[test]
fn scaled_repetition_keeps_normalizer_tail_across_rows() {
    // At rows 0 and 6 the partition sums are Z=2+exp(-36.25) and 3Z.
    // Rounding them separately to f64 before division destroys this ratio.
    let spec = AttentionSpec::new(
        &[1, 1, 7, 1],
        &[1, 1, 9, 1],
        &[1, 1, 9, 1],
        1.,
        AttentionMask::Causal { query_offset: 2 },
    )
    .unwrap();
    let key = [0., 0., -36.25].repeat(3);
    let value = [1., 0., 0.].repeat(3);
    let m = 2.0_f32.powi(60);
    for seed in [0., 2.0_f32.powi(-90)] {
        let grad = [m, 0., 0., seed, 0., 0., -3. * m];
        let plain =
            attention_vjp_reference(spec, &[1.; 7], &key, &value, Some(&[0.; 9]), None, &grad)
                .unwrap();
        let z = plain.z_bias.unwrap();
        for scale in [1., 2.0_f32.powi(124)] {
            let features = [0., scale, 0., 0., 0., 0., 0., 0., 0.].repeat(7);
            let (g, w) = linear_pair_attention_vjp_reference::<1>(
                spec, &[1.; 7], &key, &value, &[0.; 63], &features, &grad, 0,
            )
            .unwrap();
            // The only non-cancelling contribution visits two copies, hence
            // e.g. dK[1] = -2*seed / (2Z)^2, rounded here to f32.
            assert_eq!(
                (g.value[1], g.key[1], z[1], w[0]),
                (seed / 4., -seed / 8., -seed / 8., -seed / 8. * scale)
            );
        }
    }
}

#[test]
fn shared_values_do_not_round_up_to_overflow_at_a_midpoint_tail() {
    let spec = AttentionSpec::new(
        &[1, 1, 3, 1],
        &[1, 1, 1, 1],
        &[1, 1, 1, 1],
        1.,
        AttentionMask::None,
    )
    .unwrap();
    for sign in [1., -1.] {
        let run = |last| {
            attention_vjp_reference(
                spec,
                &[0.; 3],
                &[0.],
                &[0.],
                None,
                None,
                &[sign * f32::MAX, sign * 2.0_f32.powi(103), last],
            )
        };
        assert_eq!(run(-sign).unwrap().value, [sign * f32::MAX]);
        assert!(matches!(run(0.), Err(AttentionError::NonFinite)));
        assert!(matches!(run(sign), Err(AttentionError::NonFinite)));
    }
}

#[test]
fn across_rows_cancel_before_narrowing_geometry_key_and_value() {
    let shape = [1, 1, 6, 2];
    let spec = AttentionSpec::new(
        &shape,
        &shape,
        &shape,
        1.,
        AttentionMask::Causal { query_offset: 0 },
    )
    .unwrap();
    let m = 2.0_f32.powi(53);
    let q = [1., 0.].repeat(6);
    let mut v = [0.; 12];
    v[0] = 1.;
    let features = [0., 1., 1., 1., 1., 1.].repeat(6);
    let seed = [
        0.,
        0.,
        8. * m,
        -4. * m,
        m,
        4. * m,
        0.,
        0.,
        0.,
        0.,
        -16. * m,
        4. * m,
    ];
    // For lag 0: dK[0]=M(2+2/9-20/9), dV[1]=M(-2+4/3+2/3).
    // For either lag, d(coefficient)=-M(2+2/9-20/9).
    for lag in [0, 1] {
        let (g, w) = linear_pair_attention_vjp_reference::<1>(
            spec, &q, &[0.; 12], &v, &[0.; 36], &features, &seed, lag,
        )
        .unwrap();
        assert_eq!((w[0], g.value[1]), (0., 0.));
        // Lag 1 sends slots 0 and 1 to key 0: M(0 + 1/9 - 64/36).
        assert_eq!(g.key[0], if lag == 0 { 0. } else { -5. * m / 3. });
    }
    // A real very small residual must survive the same cancellation; this
    // is not a threshold that blindly sets near-zero gradients to zero.
    let mut perturbed = seed;
    let tiny = 2.0_f32.powi(-90);
    perturbed[6] = tiny;
    perturbed[7] = tiny;
    let (g, w) = linear_pair_attention_vjp_reference::<1>(
        spec, &q, &[0.; 12], &v, &[0.; 36], &features, &perturbed, 0,
    )
    .unwrap();
    assert_eq!(
        (w[0], g.key[0], g.value[1]),
        (-3. * tiny / 16., 3. * tiny / 16., tiny / 4.)
    );
    let plain =
        attention_vjp_reference(spec, &q, &[0.; 12], &v, Some(&[0.; 6]), None, &perturbed).unwrap();
    assert_eq!(plain.z_bias.unwrap()[0], 3. * tiny / 16.);
    assert_eq!(plain.key, g.key);
    assert_eq!(plain.value, g.value);
}

#[test]
fn linear_pair_attention_contracts_per_head_across_rectangular_batches() {
    let q = [2, 2, 1, 1];
    let kv = [2, 2, 3, 1];
    let spec =
        AttentionSpec::new(&q, &kv, &kv, 1., AttentionMask::Causal { query_offset: 1 }).unwrap();
    let features = [1., 6., 3., 6., 999., 999., -2., 1., 4., 0., 999., 999.];
    let v = [0., 2., -17.].repeat(4);
    let g = [1., 2., -1., 1.];
    let run = |features: &[f32]| {
        linear_pair_attention_vjp_reference::<2>(
            spec, &[0.; 4], &[0.; 12], &v, &[0.; 12], features, &g, 1,
        )
    };
    let (direct, weight) = run(&features).unwrap();
    assert_eq!(weight, [-2., 0.5, 5., -0.5]);
    assert!(direct.pair_bias.is_none());
    let plain = attention_key_lag_vjp_reference(
        spec,
        &[0.; 4],
        &[0.; 12],
        &v,
        None,
        Some(&[0.; 12]),
        &g,
        1,
    )
    .unwrap();
    assert_eq!(direct.query, plain.query);
    assert_eq!(direct.key, plain.key);
    assert_eq!(direct.value, plain.value);
    assert_eq!(run(&features[1..]).unwrap_err(), AttentionError::Length);
    let mut invalid = features;
    invalid[1] = f32::INFINITY;
    assert_eq!(run(&invalid).unwrap_err(), AttentionError::NonFinite);
}

#[test]
fn forward_exponential_policy_covers_the_recorded_last_key() {
    let arg = f32::from_bits(0xbd6c_f8da);
    if cfg!(feature = "portable-host-attention-exp") {
        assert_eq!(HOST_ATTENTION_EXP, "portable_libm_exp_f64.v1");
        assert_eq!(forward_exp(arg).to_bits(), 0x3f71_9c0b);
    } else {
        assert_eq!(HOST_ATTENTION_EXP, "platform_f32_f64.v1");
        assert_eq!(forward_exp(arg).to_bits(), arg.exp().to_bits());
    }
    assert_eq!(forward_exp(f32::NEG_INFINITY), 0.);
    assert_eq!(forward_exp(-0.), 1.);
    let query = [f32::from_bits(0xbe6b_20da)];
    let key = [0xbea5_84e9, 0x3bb7_97e0, 0xbd92_0fd6].map(f32::from_bits);
    let value = [0x3cc3_8580, 0xbeab_4c2b, 0x3e59_fd4a].map(f32::from_bits);
    let spec = AttentionSpec::new(
        &[1, 1, 1, 1],
        &[1, 1, 3, 1],
        &[1, 1, 3, 1],
        1.,
        AttentionMask::Causal { query_offset: 2 },
    )
    .unwrap();
    let out = attention_reference(spec, &query, &key, &value, None, None).unwrap();
    #[cfg(feature = "portable-host-attention-exp")]
    assert_eq!(out[0].to_bits(), 0xbcf3_d048);
    assert!(out[0].is_finite());
}

#[test]
fn backward_exponential_keeps_a_probability_below_the_smallest_f32() {
    let spec = AttentionSpec::new(
        &[1, 1, 1, 1],
        &[1, 1, 2, 1],
        &[1, 1, 2, 1],
        1.,
        AttentionMask::None,
    )
    .unwrap();
    let upstream = 2.0_f32.powi(80);
    let grad =
        attention_vjp_reference(spec, &[1.], &[0., -110.], &[0.; 2], None, None, &[upstream])
            .unwrap();
    let p = adjoint_exp(-110.);
    #[cfg(feature = "portable-host-attention-exp")]
    assert_eq!(p.to_bits(), libm::exp(-110.).to_bits());
    #[cfg(not(feature = "portable-host-attention-exp"))]
    assert_eq!(p.to_bits(), (-110f64).exp().to_bits());
    assert_eq!(p as f32, 0.);
    assert!(grad.value[1] > 0.);
    assert_eq!(
        grad.value[1].to_bits(),
        ((p / (1. + p) * f64::from(upstream)) as f32).to_bits()
    );
}

#[test]
fn attention_vjp_matches_all_input_finite_differences_with_batches_heads_and_offsets() {
    for mask in [
        AttentionMask::None,
        AttentionMask::Causal { query_offset: 1 },
    ] {
        let spec =
            AttentionSpec::new(&[2, 2, 2, 2], &[2, 2, 3, 2], &[2, 2, 3, 2], 0.7, mask).unwrap();
        let make = |n: usize, shift: f32| {
            (0..n)
                .map(|i| ((i as f32 + shift) * 0.3).sin())
                .collect::<Vec<_>>()
        };
        let fields = [
            make(16, 0.),
            make(24, 1.),
            make(24, 2.),
            make(12, 3.),
            make(24, 4.),
        ];
        let upstream = make(16, 5.);
        let g = attention_vjp_reference(
            spec,
            &fields[0],
            &fields[1],
            &fields[2],
            Some(&fields[3]),
            Some(&fields[4]),
            &upstream,
        )
        .unwrap();
        let grads = [
            g.query,
            g.key,
            g.value,
            g.z_bias.unwrap(),
            g.pair_bias.unwrap(),
        ];
        let loss = |f: &[Vec<f32>; 5]| {
            attention_reference(spec, &f[0], &f[1], &f[2], Some(&f[3]), Some(&f[4]))
                .unwrap()
                .iter()
                .zip(&upstream)
                .map(|(&a, &b)| f64::from(a) * f64::from(b))
                .sum::<f64>()
        };
        for field in 0..5 {
            for i in 0..fields[field].len() {
                let mut plus = fields.clone();
                let mut minus = fields.clone();
                plus[field][i] += 0.001;
                minus[field][i] -= 0.001;
                let numeric =
                    (loss(&plus) - loss(&minus)) / f64::from(plus[field][i] - minus[field][i]);
                assert!(
                    (numeric - f64::from(grads[field][i])).abs() < 0.0003,
                    "field={field} index={i} numerical={numeric} analytic={}",
                    grads[field][i]
                );
            }
        }
    }
}

#[test]
fn attention_vjp_preserves_causality_and_has_no_cross_batch_gradients() {
    let shape = [2, 1, 3, 1];
    let spec = AttentionSpec::new(
        &shape,
        &shape,
        &shape,
        0.5,
        AttentionMask::Causal { query_offset: 0 },
    )
    .unwrap();
    let g = attention_vjp_reference(
        spec,
        &[1.; 6],
        &[2.; 6],
        &[3.; 6],
        Some(&[0.; 6]),
        Some(&[0.; 18]),
        &[1., 0., 0., 0., 0., 0.],
    )
    .unwrap();
    assert_eq!(g.query, [0.; 6]);
    assert_eq!(g.key, [0.; 6]);
    assert_eq!(g.value, [1., 0., 0., 0., 0., 0.]);
    assert_eq!(g.pair_bias.unwrap(), [0.; 18]);
    assert_eq!(g.z_bias.unwrap(), [0.; 6]);
}

#[test]
fn attention_vjp_rejects_invalid_upstream_and_handles_empty_without_key_scratch() {
    let shape = [1, 1, 1, 1];
    let spec = AttentionSpec::new(&shape, &shape, &shape, 1., AttentionMask::None).unwrap();
    assert!(matches!(
        attention_vjp_reference(spec, &[1.], &[1.], &[1.], None, None, &[]),
        Err(AttentionError::Length)
    ));
    assert!(matches!(
        attention_vjp_reference(spec, &[1.], &[1.], &[1.], None, None, &[f32::NAN]),
        Err(AttentionError::NonFinite)
    ));
    let empty = [0, 1, usize::MAX, 1];
    let spec = AttentionSpec::new(&empty, &empty, &empty, 1., AttentionMask::None).unwrap();
    let g = attention_vjp_reference(spec, &[], &[], &[], None, None, &[]).unwrap();
    assert!(g.query.is_empty() && g.key.is_empty() && g.value.is_empty());
    assert!(g.z_bias.is_none() && g.pair_bias.is_none());
}

#[test]
fn merged_output_shape_checks_width_even_with_an_empty_batch() {
    for shape in [[2, 3, 5, 7], [0, 3, 5, 7], [2, 0, 5, 7], [2, 3, 0, 7]] {
        let key = [shape[0], shape[1], 6, shape[3]];
        let spec = AttentionSpec::new(&shape, &key, &key, 1., AttentionMask::None).unwrap();
        assert_eq!(
            spec.merged_output_shape().unwrap(),
            [shape[0], shape[2], shape[1] * shape[3]]
        );
    }
    let shape = [0, usize::MAX, 1, 2];
    let spec = AttentionSpec::new(&shape, &shape, &shape, 1., AttentionMask::None).unwrap();
    assert_eq!(spec.merged_output_shape(), Err(AttentionError::Overflow));
}

#[test]
fn causal_prefill_and_cached_query_offsets_are_not_interchangeable() {
    let shape = [1, 1, 3, 1];
    let spec = AttentionSpec::new(
        &shape,
        &shape,
        &shape,
        1.,
        AttentionMask::Causal { query_offset: 0 },
    )
    .unwrap();
    let output = attention_reference(spec, &[0.; 3], &[0.; 3], &[2., 4., 6.], None, None).unwrap();
    assert_eq!(output, [2., 3., 4.]);
    let spec = AttentionSpec::new(
        &[1, 1, 1, 1],
        &shape,
        &shape,
        1.,
        AttentionMask::Causal { query_offset: 2 },
    )
    .unwrap();
    assert_eq!(
        attention_reference(spec, &[0.], &[0.; 3], &[2., 4., 6.], None, None).unwrap(),
        [4.]
    );
}

#[test]
fn biases_are_post_scale_and_cannot_unmask_future_keys() {
    let shape = [1, 1, 2, 1];
    let spec = AttentionSpec::new(
        &shape,
        &shape,
        &shape,
        0.,
        AttentionMask::Causal { query_offset: 0 },
    )
    .unwrap();
    let output = attention_reference(
        spec,
        &[3.; 2],
        &[4.; 2],
        &[2., 10.],
        Some(&[0., 3f32.ln()]),
        Some(&[0., 100., 0., 0.]),
    )
    .unwrap();
    assert!((output[0] - 2.).abs() < 1e-6);
    assert!((output[1] - 8.).abs() < 1e-6);
}

#[test]
fn empty_queries_and_batches_are_valid_but_keys_and_head_dimensions_are_not_empty() {
    for shape in [[0, 2, 4, 3], [2, 0, 4, 3], [2, 2, 0, 3]] {
        let key = [shape[0], shape[1], 4, 3];
        let spec = AttentionSpec::new(&shape, &key, &key, 1., AttentionMask::None).unwrap();
        let kv = vec![0.; product(&key).unwrap()];
        assert!(attention_reference(spec, &[], &kv, &kv, None, None)
            .unwrap()
            .is_empty());
    }
    for shape in [[1, 1, 0, 2], [1, 1, 2, 0]] {
        assert_eq!(
            AttentionSpec::new(&shape, &shape, &shape, 1., AttentionMask::None).unwrap_err(),
            AttentionError::Shape
        );
    }
}

#[test]
fn shape_offset_scalar_and_bias_errors_fail_before_execution() {
    let shape = [1, 1, 2, 3];
    let spec = AttentionSpec::new(&shape, &shape, &shape, 1., AttentionMask::None).unwrap();
    assert_eq!(
        spec.validate_bias_shapes(Some(&[2]), None),
        Err(AttentionError::BiasShape)
    );
    assert_eq!(
        spec.validate_bias_shapes(None, Some(&[1, 1, 2, 3])),
        Err(AttentionError::BiasShape)
    );
    for offset in [1, usize::MAX] {
        assert_eq!(
            AttentionSpec::new(
                &shape,
                &shape,
                &shape,
                1.,
                AttentionMask::Causal {
                    query_offset: offset
                }
            )
            .unwrap_err(),
            AttentionError::QueryOffset
        );
    }
    assert_eq!(
        AttentionSpec::new(&shape, &shape, &shape, f32::NAN, AttentionMask::None).unwrap_err(),
        AttentionError::Scale
    );
    assert_eq!(
        AttentionSpec::new(
            &[2, usize::MAX, 2, 1],
            &[2, usize::MAX, 2, 1],
            &[2, usize::MAX, 2, 1],
            1.,
            AttentionMask::None
        )
        .unwrap_err(),
        AttentionError::Overflow
    );
    assert_eq!(
        AttentionSpec::new(
            &shape,
            &[1, 2, 2, 3],
            &[1, 2, 2, 3],
            1.,
            AttentionMask::None
        )
        .unwrap_err(),
        AttentionError::Shape
    );
}

#[test]
fn invalid_data_and_overflow_fail_closed() {
    let shape = [1, 1, 1, 1];
    let spec = AttentionSpec::new(&shape, &shape, &shape, 1., AttentionMask::None).unwrap();
    assert_eq!(
        attention_reference(spec, &[], &[1.], &[1.], None, None),
        Err(AttentionError::Length)
    );
    assert_eq!(
        attention_reference(spec, &[f32::NAN], &[1.], &[1.], None, None),
        Err(AttentionError::NonFinite)
    );
    assert_eq!(
        attention_reference(spec, &[f32::MAX], &[2.], &[1.], None, None),
        Err(AttentionError::NonFinite)
    );
    assert_eq!(
        attention_reference(spec, &[0.], &[1.], &[1.], Some(&[f32::INFINITY]), None),
        Err(AttentionError::NonFinite)
    );
}
