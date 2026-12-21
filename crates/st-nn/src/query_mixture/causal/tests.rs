use super::*;
use crate::query_mixture::bounded_spec;

#[test]
fn joint_read_differentiates_each_independent_input_with_key_lag() {
    let spec = bounded_spec([1, 1, 2, 3, 2]).unwrap();
    let data = [
        vec![0.4, -0.2, 0.6, 0.7],
        vec![0.3, 0.5, 0.7, -0.4, 8., 9.],
        vec![1., -1., 0.3, 0.4, -0.7, 0.6],
        vec![1., -1., 0.3, -0.4, 8., 7., 0.2, 0., 0., 0.5, 0.4, -0.7],
        vec![0.2, -0.3, 0.1, 0.4],
    ];
    let read = |inputs: &[Vec<f32>; 5]| {
        let [q, k, v, features, projection] = inputs;
        ProjectedRouter::new(spec, features, projection.clone(), Some(vec![0.4, -0.2]))
            .unwrap()
            .causal_plan(2, 1, 1)
            .unwrap()
            .forward(q.clone(), k.clone(), v.clone())
            .unwrap()
    };
    let seed = [0.2, -0.6, 0.3, 0.7];
    let loss = |inputs: &[Vec<f32>; 5]| {
        read(inputs)
            .output()
            .iter()
            .zip(seed)
            .map(|(&x, y)| f64::from(x) * f64::from(y))
            .sum::<f64>()
    };
    let tape = read(&data);
    let g = tape.backward(&seed).unwrap();
    let frozen = tape.backward_router(&seed).unwrap();
    assert_eq!(
        g.router.sgd_shared_logits(0.1).unwrap(),
        frozen.sgd_shared_logits(0.1).unwrap()
    );
    assert_eq!(&g.router.components()[4..6], &[0.; 2]);
    assert_eq!(&g.key[4..], &[0.; 2]);
    let mut step = data.clone();
    for (axis, grad) in [
        g.query.as_slice(),
        &g.key,
        &g.value,
        g.router.components(),
        g.router.projection(),
    ]
    .into_iter()
    .enumerate()
    {
        assert_eq!(grad.len(), data[axis].len());
        for (i, &derivative) in grad.iter().enumerate() {
            let mut probe = data.clone();
            let h = 1. / 512.;
            probe[axis][i] += h;
            let plus = loss(&probe);
            probe[axis][i] -= 2. * h;
            let slope = (plus - loss(&probe)) / (2. * f64::from(h));
            assert!(
                (slope - f64::from(derivative)).abs() < 1e-4,
                "{axis}/{i}: {slope} vs {derivative}"
            );
            step[axis][i] -= 0.01 * derivative;
        }
    }
    assert!(loss(&step) < loss(&data));
}

#[test]
fn overflowing_query_gradient_does_not_prevent_a_frozen_read() {
    let read = ProjectedRouter::new(
        bounded_spec([1, 1, 1, 2, 2]).unwrap(),
        &[1., -1., -1., 1.],
        vec![0.; 2],
        None,
    )
    .unwrap()
    .causal_plan(1, 1, 0)
    .unwrap()
    .forward(vec![0.], vec![f32::MAX, -f32::MAX], vec![4., -4.])
    .unwrap();
    assert!(matches!(
        read.backward(&[1.]),
        Err(RouterError::Attention(AttentionError::NonFinite))
    ));
    assert_eq!(
        read.backward_router(&[1.]).unwrap().projection(),
        &[2., -2.]
    );
}

#[test]
fn read_error_selects_between_two_metrics_on_the_same_coordinates() {
    use st_kernel_contracts::{
        euclidean::{EuclideanBiasForward, EuclideanBiasSpec},
        poincare::{PoincareBiasForward, PoincareBiasSpec},
    };
    let coords = [0., 0.75];
    let ball = PoincareBiasForward::new(
        PoincareBiasSpec::new([1, 2, 1], 1, -1.).unwrap(),
        &coords,
        &[0.],
    )
    .unwrap();
    // Match the small-radius squared-distance scale at the origin.
    let flat = EuclideanBiasForward::new(
        EuclideanBiasSpec::new([1, 2, 1], 1, 4.).unwrap(),
        &coords,
        &[0.],
    )
    .unwrap();
    let scores: Vec<_> = ball
        .scores()
        .iter()
        .zip(flat.scores())
        .flat_map(|(&a, &b)| [a, b])
        .collect();
    let read = |table| {
        ProjectedRouter::new(
            bounded_spec([1, 1, 2, 2, 2]).unwrap(),
            &scores,
            vec![0.; 4],
            table,
        )
        .unwrap()
        .causal_plan(1, 0, 0)
        .unwrap()
        .forward(vec![1.; 2], vec![1.; 2], vec![1., 0.])
        .unwrap()
    };
    // The second query should suppress the distant value. The ball penalizes
    // this pair more strongly than the chord, despite their matched local scale.
    assert!(ball.scores()[2] < flat.scores()[2]);
    let initial = read(None);
    let grad = initial.backward_router(&[0., initial.output()[1]]).unwrap();
    let channel = |i| {
        grad.components()
            .iter()
            .skip(i)
            .step_by(2)
            .copied()
            .collect::<Vec<_>>()
    };
    assert!(ball.backward(&channel(0)).unwrap().raw_gain[0] < 0.);
    assert!(flat.backward(&channel(1)).unwrap().raw_gain[0] < 0.);
    let table = grad.sgd_shared_logits(1.).unwrap();
    assert!(table[0] > 0. && table[1] < 0.);
    let updated = read(Some(table));
    assert_eq!(updated.output()[0], initial.output()[0]);
    assert!(updated.output()[1] < initial.output()[1]);
}

#[test]
fn identical_bias_on_all_keys_cannot_move_the_router_at_a_saturated_read() {
    let mix = ProjectedRouter::new(
        bounded_spec([1, 1, 1, 2, 2]).unwrap(),
        &[2., -2., 2., -2.],
        vec![0.; 2],
        None,
    )
    .unwrap();
    let read = mix
        .causal_plan(1, 1, 0)
        .unwrap()
        .forward(vec![1.], vec![40., 0.], vec![1., 0.])
        .unwrap();
    let grad = read.backward_router(&[1e18]).unwrap();
    assert!(grad.components()[0] > 2.);
    assert_eq!(grad.components()[0], -grad.components()[2]);
    assert_eq!(grad.projection(), [0., 0.]);
    assert_eq!(grad.sgd_shared_logits(0.125).unwrap(), [0., 0.]);
}

#[test]
fn common_score_bias_has_no_router_gradient_after_independent_f32_rounding() {
    let mix = ProjectedRouter::new(
        bounded_spec([1, 1, 1, 3, 2]).unwrap(),
        &[2., -2., 2., -2., 2., -2.],
        vec![0.; 2],
        None,
    )
    .unwrap();
    let read = mix
        .causal_plan(1, 2, 0)
        .unwrap()
        .forward(vec![1.], vec![1., 0., -3.], vec![1., 0., 0.])
        .unwrap();
    let grad = read.backward_router(&[1e18]).unwrap();
    assert!(grad.components()[0] > 1e16);
    assert_eq!(grad.projection(), [0., 0.]);
    assert_eq!(grad.sgd_shared_logits(0.125).unwrap(), [0., 0.]);
    // No zero-sum assumption applies to the raw mixture.
    assert_eq!(mix.backward(&[1.; 3]).unwrap().projection(), [3., -3.]);
}

#[test]
fn cancelling_keys_do_not_inherit_the_rounding_errors_of_other_keys() {
    let mix = ProjectedRouter::new(
        bounded_spec([1, 1, 1, 5, 2]).unwrap(),
        &[2., -2., 2., -2., 0., 0., 0., 0., 0., 0.],
        vec![0.; 2],
        None,
    )
    .unwrap();
    let values = [8., -8., 3., 2., -5.].map(|x| x * 2f32.powi(25));
    let read = mix
        .causal_plan(1, 4, 0)
        .unwrap()
        .forward(vec![0.], vec![0.; 5], values.to_vec())
        .unwrap();
    let grad = read.backward_router(&[1.]).unwrap();
    assert!(grad.components()[0] > 1e7);
    assert_eq!(grad.components()[0], -grad.components()[2]);
    assert_eq!(grad.sgd_shared_logits(0.125).unwrap(), [0., 0.]);
}

#[test]
fn learn_from_one_read_and_reuse_the_table_with_a_cached_prefix() {
    let scores = [2., -2., -2., 2., 1000., 1000., 2., -2., -2., 2., 4., 0.];
    let read = |rows, table| {
        let spec = bounded_spec([1, 1, rows, 3, 2]).unwrap();
        let router =
            ProjectedRouter::new(spec, &scores[..rows * 6], vec![0.; 2 * rows], table).unwrap();
        router
            .causal_plan(1, 1, 1)
            .unwrap()
            .forward(vec![1.; rows], vec![1., -1., 9.], vec![0., 4., 12.])
            .unwrap()
    };
    let base = read(2, None);
    assert_eq!(base.output()[0], 2.);
    assert!((base.output()[1] - 16. / 3.).abs() < 1e-6);
    // d (0.5 * (first - 1)^2). Neither the hidden slot nor query 1 contributes.
    let grad = base.backward_router(&[base.output()[0] - 1., 0.]).unwrap();
    assert_eq!(
        grad.components(),
        [-0.5, -0.5, 0.5, 0.5, 0., 0., 0., 0., 0., 0., 0., 0.]
    );
    assert_eq!(grad.projection(), [-2., 2., 0., 0.]);
    let next = grad.sgd_shared_logits(0.125).unwrap();
    assert_eq!(next, [0.25, -0.25]);
    assert_eq!(grad.sgd_shared_logits(0.125).unwrap(), next);
    let full = read(2, Some(next.clone()));
    let cached = read(1, Some(next));
    assert_eq!(cached.output()[0].to_bits(), full.output()[0].to_bits());
    assert!((cached.output()[0] - 1.).abs() < 0.1);
    assert_eq!(base.output()[0], 2.);
}

#[test]
fn causal_read_pullback_matches_six_shared_logit_differences() {
    let spec = bounded_spec([2, 2, 2, 3, 3]).unwrap();
    let values = |n: usize, m: usize| {
        (0..n)
            .map(|i| ((i * m % 13) as f32 - 6.) / 4.)
            .collect::<Vec<_>>()
    };
    let table = [0.125, -0.5, 0.25, 0., 0.75, -0.25];
    let run = |t: [f32; 6]| {
        let router = ProjectedRouter::new(
            spec,
            &values(spec.len(), 3),
            values(spec.router_len(), 5),
            Some(t.to_vec()),
        )
        .unwrap();
        router
            .causal_plan(2, 1, 1)
            .unwrap()
            .forward(values(16, 4), values(24, 2), values(24, 7))
            .unwrap()
    };
    let seed = values(16, 11);
    let grad = run(table).backward_router(&seed).unwrap();
    let loss = |t| {
        run(t)
            .output()
            .iter()
            .zip(&seed)
            .map(|(&x, &s)| f64::from(x) * f64::from(s))
            .sum::<f64>()
    };
    let step = grad.sgd_shared_logits(0.125).unwrap();
    for (i, derivative) in grad
        .sum_for_shared_logits()
        .unwrap()
        .into_iter()
        .enumerate()
    {
        let (mut pos, mut neg) = (table, table);
        pos[i] += 1. / 256.;
        neg[i] -= 1. / 256.;
        let approx = (loss(pos) - loss(neg)) * 128.;
        assert!(
            (approx - f64::from(derivative)).abs() < 0.0003,
            "channel {i}"
        );
        assert_eq!(step[i], table[i] - 0.125 * derivative);
    }
}

#[test]
fn validation_precedes_copies_and_steps_are_all_or_nothing() {
    let spec = bounded_spec([1, 1, 1, 2, 2]).unwrap();
    let router =
        ProjectedRouter::new(spec, &[0., 8., 0., 0.], vec![0.; 2], Some(vec![-0., 0.])).unwrap();
    assert!(router.causal_plan(0, 0, 0).is_err());
    assert!(router.causal_plan(1, 2, 0).is_err());
    assert!(router.causal_plan(usize::MAX, 0, 0).is_err());
    assert!(matches!(
        router.causal_plan(MAX_VALUES, 0, 0),
        Err(RouterError::Budget)
    ));
    let plan = router.causal_plan(1, 0, 0).unwrap();
    assert_eq!((plan.query_len(), plan.key_value_len()), (1, 2));
    assert!(plan.forward(vec![1.], vec![1., 1.], vec![0.]).is_err());
    let grad = router.backward(&[1., 0.]).unwrap();
    for rate in [
        f64::NAN,
        -1.,
        1e-70,
        -1e-70,
        f64::INFINITY,
        f64::from(f32::MAX),
    ] {
        assert!(grad.sgd_shared_logits(rate).is_err());
    }
    assert_eq!(
        grad.sgd_shared_logits(0.).unwrap()[0].to_bits(),
        (-0f32).to_bits()
    );
    assert_eq!(grad.sgd_shared_logits(0.5).unwrap(), [1., -1.]);
    let spec = bounded_spec([1, 1, 128, 128, 2]).unwrap();
    let router = ProjectedRouter::new(
        spec,
        &vec![0.; spec.len()],
        vec![0.; spec.router_len()],
        None,
    )
    .unwrap();
    assert!(matches!(
        router.causal_plan(1025, 0, 0),
        Err(RouterError::Budget)
    ));
}
