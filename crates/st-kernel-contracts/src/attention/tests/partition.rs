// SPDX-License-Identifier: AGPL-3.0-or-later
use super::*;

#[test]
fn span_preserves_the_sign_of_a_mass_product_below_f64() {
    let kv = [1, 2, 3, 1];
    let s = AttentionSpec::new(&[1, 2, 2, 1], &kv, &kv, 1., AttentionMask::None).unwrap();
    let q = [0., 1., 0., 1.];
    let k = [0., -380., -380., 0., 0., 0.];
    let f = [0., 1., 0., 0., 0., 1.];
    for sign in [1f32, -1.] {
        let (_, v) = linear_pair_attention_partition_vjp_reference::<1>(
            s,
            &q,
            &k,
            &[0., sign, 0., 0., 1., 0.],
            &[0.; 12],
            &f,
            &[1.; 4],
            0,
            &[1, 2],
        )
        .unwrap();
        // The second row on head 0 is -sign * e^2 / (1 + 2e)^2,
        // e = exp(-380). Keep both zero signs even though e^2 underflows.
        assert_eq!(
            bits(&v.by_span),
            bits(&[sign * 2. / 9., 2. / 9., -sign * 0., -1. / 9.])
        );
        assert_eq!(bits(&v.total), bits(&[sign * 2. / 9., 1. / 9.]));
    }
}

#[test]
fn a_masked_tiny_mass_preserves_the_isolated_zero_sign_for_its_head_only() {
    let kv = [1, 2, 3, 1];
    let s = AttentionSpec::new(
        &[1, 2, 2, 1],
        &kv,
        &kv,
        1.,
        AttentionMask::Causal { query_offset: 1 },
    )
    .unwrap();
    let q = [0., 1., 0., 1.];
    let k = [0., -200., 0., 0., 0., 0.];
    let v = [0.; 6];
    let bias = [0.; 12];
    let f = [0.; 6];
    let g = [1.; 4];
    // Both single-span feature masks are all zeros. Only the second query
    // of head 0 has a retained mass, even for the first span's masked VJP.
    let (_, isolated) =
        linear_pair_attention_vjp_reference::<1>(s, &q, &k, &v, &bias, &f, &g, 1).unwrap();
    let (_, joint) = linear_pair_attention_partition_vjp_reference::<1>(
        s,
        &q,
        &k,
        &v,
        &bias,
        &f,
        &g,
        1,
        &[1, 2],
    )
    .unwrap();
    assert_eq!(bits(&joint.total), bits(&isolated));
    assert_eq!(bits(&joint.by_span), bits(&isolated.repeat(2)));
}

#[test]
fn a_replay_can_belong_to_only_the_total_or_only_one_span() {
    // At probability 1/3 and V=[0,0,1.5] the first column contributes g/3.
    // 1 + 2^-24 is an f32 tie. The final row breaks it by one minimum subnormal.
    // The second column is constant within each row and never needs replay.
    let dims = [1, 1, 3, 1];
    let s = AttentionSpec::new(&[1, 1, 4, 1], &dims, &dims, 1., AttentionMask::None).unwrap();
    let f = [0., 3., 0., 3., 1., 3.].repeat(4);
    let half = 3. * 2f32.powi(-24);
    let next = f32::from_bits(1f32.to_bits() + 1);
    let odd = 9. * 2f32.powi(-24);
    let up = f32::from_bits(1f32.to_bits() + 2);
    let cases = [
        // Odd lower endpoint: a missing exact traversal picks the wrong side.
        ([1., 2., 0., odd], vec![1., 0., 3. * 2f32.powi(-24), 0.], up),
        (
            [1., 2., odd, 3.],
            vec![up, 0., 1., 0.],
            f32::from_bits(2f32.to_bits() + 1),
        ),
        ([1., 2., 0., half], vec![1., 0., 2f32.powi(-24), 0.], 1.),
        ([1., 2., half, 3.], vec![1., 0., 1., 0.], 2.),
        ([1., 2., half, -3.], vec![1., 0., -1., 0.], 2f32.powi(-24)),
        ([1., 2., half, 0.], vec![1., 0., 0., 0.], 1.),
        ([1., -1., 0., 3.], vec![0., 0., 1., 0.], 1.),
        (
            [1., 2., half, 3. * f32::from_bits(1)],
            vec![1., 0., f32::from_bits(1), 0.],
            next,
        ),
    ];
    for (g, w, total) in cases {
        let (_, v) = linear_pair_attention_partition_vjp_reference::<2>(
            s,
            &[0.; 4],
            &[0.; 3],
            &[0., 0., 1.5],
            &[0.; 12],
            &f,
            &g,
            0,
            &[3, 4],
        )
        .unwrap();
        assert_eq!(v.by_span, w);
        assert_eq!(v.total, [total, 0.]);
        // The calculus does not specify a zero sign; the existing API does.
        // Compare every lane including signed zero against isolated pulls.
        let isolated = |span: std::ops::Range<usize>| {
            let mut select = f.clone();
            let (rows, tail) = select.as_chunks_mut::<6>();
            assert!(tail.is_empty());
            for (i, features) in rows.iter_mut().enumerate() {
                if !span.contains(&i) {
                    features.fill(0.)
                }
            }
            linear_pair_attention_vjp_reference::<2>(
                s,
                &[0.; 4],
                &[0.; 3],
                &[0., 0., 1.5],
                &[0.; 12],
                &select,
                &g,
                0,
            )
            .unwrap()
            .1
        };
        assert_eq!(bits(&v.total), bits(&isolated(0..4)));
        assert_eq!(
            bits(&v.by_span),
            bits(&[isolated(0..3), isolated(3..4)].concat())
        );
    }
}

fn spec(q: usize) -> AttentionSpec {
    let keys = [1, 1, 2, 1];
    AttentionSpec::new(&[1, 1, q, 1], &keys, &keys, 1., AttentionMask::None).unwrap()
}

fn bits(xs: &[f32]) -> Vec<u32> {
    xs.iter().map(|x| x.to_bits()).collect()
}

#[test]
fn full_credit_is_not_the_sum_of_rounded_spans() {
    // At probability 1/2, d[softmax([0,beta]) dot [0,4]] / d beta = 1.
    let big = 2f32.powi(52);
    let g = [big, 1., -big];
    let (direct, credit) = linear_pair_attention_partition_vjp_reference::<1>(
        spec(3),
        &[0.; 3],
        &[0.; 2],
        &[0., 4.],
        &[0.; 6],
        &[0., 1.].repeat(3),
        &g,
        0,
        &[2, 3],
    )
    .unwrap();
    assert_eq!(credit.by_span, [big, -big]);
    assert_eq!(credit.by_span.iter().sum::<f32>(), 0.);
    assert_eq!(credit.total, [1.]);
    assert_eq!(direct.value, [0.5, 0.5]);
    assert!(direct.pair_bias.is_none());
}

#[test]
fn a_finite_global_derivative_does_not_hide_unrepresentable_spans() {
    let m = f32::MAX;
    let seed = [m, m, -m, -m];
    let f = [0., 1.].repeat(4);
    let (_, whole) = linear_pair_attention_vjp_reference::<1>(
        spec(4),
        &[0.; 4],
        &[0.; 2],
        &[0., 4.],
        &[0.; 8],
        &f,
        &seed,
        0,
    )
    .unwrap();
    assert_eq!(whole, [0.]);
    assert!(matches!(
        linear_pair_attention_partition_vjp_reference::<1>(
            spec(4),
            &[0.; 4],
            &[0.; 2],
            &[0., 4.],
            &[0.; 8],
            &f,
            &seed,
            0,
            &[2, 4],
        ),
        Err(AttentionError::NonFinite)
    ));
}

#[test]
fn compact_partitions_must_cover_all_queries_exactly_once() {
    for ends in [
        &[][..],
        &[0, 4],
        &[2, 2, 4],
        &[1, 2],
        &[3, 1, 4],
        &[1, 5],
        &[1, usize::MAX],
    ] {
        assert_eq!(
            linear_pair_span_count::<3>(4, 4, ends),
            Err(AttentionError::Shape)
        );
    }
    assert_eq!(
        linear_pair_span_count::<0>(1, 2, &[2]),
        Err(AttentionError::Shape)
    );
    assert_eq!(
        linear_pair_span_count::<65>(1, 2, &[2]),
        Err(AttentionError::Shape)
    );
    assert_eq!(
        linear_pair_span_count::<1>(0, 1, &[1]),
        Err(AttentionError::Shape)
    );
    assert_eq!(linear_pair_span_count::<64>(512, 2, &[1, 2]), Ok(65536));
    assert_eq!(
        linear_pair_span_count::<64>(513, 2, &[1, 2]),
        Err(AttentionError::Length)
    );
    assert_eq!(
        linear_pair_span_count::<2>(usize::MAX, 1, &[1]),
        Err(AttentionError::Overflow)
    );
}

#[test]
fn grouped_and_individual_credit_agree_at_every_query_boundary() {
    const B: usize = 2;
    const H: usize = 3;
    const Q: usize = 4;
    const K: usize = 6;
    const D: usize = 2;
    let query = [B, H, Q, D];
    let kv = [B, H, K, D];
    let data = |len: usize, seed: usize| {
        (0..len)
            .map(|i| (((i * seed + 17) % 37) as f32 - 18.) / 11.)
            .collect::<Vec<_>>()
    };
    let (q, k, v, g) = (
        data(B * H * Q * D, 3),
        data(B * H * K * D, 7),
        data(B * H * K * D, 11),
        data(B * H * Q * D, 13),
    );
    let f = data(B * Q * K * 3, 17);
    let bias = data(B * H * Q * K, 23);
    for lag in [0, 1, 4] {
        let s = AttentionSpec::new(
            &query,
            &kv,
            &kv,
            0.75,
            AttentionMask::Causal { query_offset: 2 },
        )
        .unwrap();
        let alone = |features: &[f32]| {
            linear_pair_attention_vjp_reference::<3>(s, &q, &k, &v, &bias, features, &g, lag)
                .unwrap()
        };
        let (direct, total) = alone(&f);
        for mask in 0..8 {
            let ends = (1..=Q)
                .filter(|i| *i == Q || mask & (1 << (i - 1)) != 0)
                .collect::<Vec<_>>();
            let (same, credit) = linear_pair_attention_partition_vjp_reference::<3>(
                s, &q, &k, &v, &bias, &f, &g, lag, &ends,
            )
            .unwrap();
            assert_eq!(bits(&same.query), bits(&direct.query));
            assert_eq!(bits(&same.key), bits(&direct.key));
            assert_eq!(bits(&same.value), bits(&direct.value));
            assert_eq!(bits(&credit.total), bits(&total));
            assert_eq!(credit.by_span.len(), ends.len() * 3 * H);
            let mut start = 0;
            let (spans, tail) = credit.by_span.as_chunks::<{ 3 * H }>();
            assert!(tail.is_empty());
            for (end, actual) in ends.into_iter().zip(spans) {
                let mut selected = f.clone();
                let (rows, tail) = selected.as_chunks_mut::<{ 3 * K }>();
                assert!(tail.is_empty());
                for (i, row) in rows.iter_mut().enumerate() {
                    if !(start..end).contains(&(i % Q)) {
                        row.fill(0.)
                    }
                }
                assert_eq!(bits(actual), bits(&alone(&selected).1));
                start = end;
            }
        }
    }
}
