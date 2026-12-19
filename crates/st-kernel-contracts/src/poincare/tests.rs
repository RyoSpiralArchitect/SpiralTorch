use super::*;

#[test]
fn suffix_pairs_match_both_square_tapes_in_each_batch_and_head() {
    use crate::euclidean::{EuclideanBiasForward, EuclideanBiasSpec};
    let shape = [2, 5, 3];
    let x: Vec<_> = (0..30).map(|i| (i as f32 - 11.) / 37.).collect();
    let gains = [-1., 0., 0.75];
    let ball =
        PoincareBiasForward::new(PoincareBiasSpec::new(shape, 3, -0.75).unwrap(), &x, &gains)
            .unwrap();
    let flat = EuclideanBiasForward::new(EuclideanBiasSpec::new(shape, 3, 4.).unwrap(), &x, &gains)
        .unwrap();
    for q in 1..=5 {
        let mut out = vec![f32::NAN; 2 * 3 * q * 5 * 2];
        metric_pair_rows(shape, q, -0.75, &x, &gains, &mut out).unwrap();
        let mut single = vec![f32::NAN; out.len() / 2];
        poincare_rows(shape, q, -0.75, &x, &gains, &mut single).unwrap();
        assert_eq!(
            poincare_rows(shape, q, -0.75, &x, &gains, &mut out),
            Err(PoincareError::Length)
        );
        for (i, pair) in out.as_chunks::<2>().0.iter().enumerate() {
            let j = (i / (5 * q)) * 25 + (5 - q) * 5 + i % (5 * q);
            assert_eq!(single[i].to_bits(), pair[0].to_bits());
            assert_eq!(pair[0].to_bits(), ball.scores()[j].to_bits());
            assert_eq!(pair[1].to_bits(), flat.scores()[j].to_bits());
        }
    }
}

#[test]
fn signed_channels_match_the_selected_distance_including_suffix_masks() {
    let shape = [2, 3, 1];
    let points = [0.5, 0.25, -0.3, 0., -0.2, 0.78];
    let gains = [-0.25, 1.3];
    for q in 1..=3 {
        let mut old = vec![0.; 2 * 2 * q * 3 * 2];
        metric_pair_rows(shape, q, -1., &points, &gains, &mut old).unwrap();
        for (i, basis) in [
            MetricChannels::SignedPoincare,
            MetricChannels::SignedTangent,
        ]
        .into_iter()
        .enumerate()
        {
            let mut out = vec![f32::NAN; old.len()];
            metric_channel_rows(basis, shape, q, -1., &points, &gains, &mut out).unwrap();
            for (a, &b) in old.as_chunks::<2>().0.iter().zip(out.as_chunks::<2>().0) {
                assert_eq!(b, [a[i], -a[i]]);
            }
        }
    }
    // The unused geodesic score overflows, the tangent score does not.
    let mut out = [0.; 4];
    let run = |basis, o: &mut [f32]| {
        metric_channel_rows(basis, [1, 2, 1], 1, -1., &[0., 0.99], &[f32::MAX / 8.], o)
    };
    assert_eq!(
        run(MetricChannels::SignedPoincare, &mut out),
        Err(PoincareError::NonFinite)
    );
    run(MetricChannels::SignedTangent, &mut out).unwrap();
    assert!(out.iter().all(|v| v.is_finite()));
}

#[test]
fn metric_pair_admission_checks_old_coordinates_and_rectangular_counts() {
    let mut out = [0.; 4];
    let run = |x: &[f32], q, out: &mut [f32]| metric_pair_rows([1, 2, 1], q, -1., x, &[0.], out);
    assert_eq!(run(&[1., 0.], 1, &mut out), Err(PoincareError::Domain));
    assert_eq!(
        run(&[f32::NAN, 0.], 1, &mut out),
        Err(PoincareError::NonFinite)
    );
    assert_eq!(run(&[0., 0.], 1, &mut out[..3]), Err(PoincareError::Length));
    assert_eq!(run(&[0., 0.], 3, &mut out), Err(PoincareError::Shape));
    assert_eq!(run(&[0., 0.], 0, &mut out), Err(PoincareError::Shape));
    assert_eq!(
        metric_pair_rows([1, usize::MAX, 2], 1, -1., &[], &[0.], &mut out),
        Err(PoincareError::Overflow)
    );
}

#[test]
fn exact_f32_open_ball_margin_survives_norm_cancellation() {
    let u = 2f32.powi(-24);
    let x = [
        1. - u,
        2f32.powi(-12) * (1. - u),
        2f32.powi(-12),
        u * (1. - u),
    ];
    let points: Vec<_> = x.into_iter().chain(x.map(|x| -x)).collect();
    let spec = PoincareBiasSpec::new([1, 2, 4], 1, -1.).unwrap();
    let f = PoincareBiasForward::new(spec, &points, &[0.]).unwrap();
    let a = f64::from(u).powi(3) * (1. - f64::from(u));
    let expected = -4. * gain(0.).0 * (4. * (1. - a) / (a * a)).sqrt().asinh().powi(2);
    assert!((f64::from(f.scores()[2]) / expected - 1.).abs() < 1e-6);
    let g = f.backward(&[0., 0., 1., 0.]).unwrap();
    assert!(g.coordinates.iter().all(|x| x.is_finite() && *x != 0.));
}

#[test]
fn metric_matches_radial_geodesic_and_both_endpoint_differences() {
    let s = PoincareBiasSpec::new([1, 2, 2], 2, -0.75).unwrap();
    let x = [0.1, -0.2, 0.3, 0.05];
    let gains = [-0.6, 0.4];
    let seed = [0.2, 7., -0.4, 0.3, -0.1, 8., 0.7, -0.2];
    let f = PoincareBiasForward::new(s, &x, &gains).unwrap();
    let g = f.backward(&seed).unwrap();
    let objective = |x: &[f32], gains: &[f32]| -> f64 {
        PoincareBiasForward::new(s, x, gains)
            .unwrap()
            .scores()
            .iter()
            .zip(seed)
            .map(|(&v, g)| f64::from(v) * f64::from(g))
            .sum()
    };
    for i in 0..6 {
        let (mut xp, mut xm, mut gp, mut gm) = (x, x, gains, gains);
        if i < 4 {
            xp[i] += 1e-3;
            xm[i] -= 1e-3;
        } else {
            gp[i - 4] += 1e-3;
            gm[i - 4] -= 1e-3;
        }
        let numeric = (objective(&xp, &gp) - objective(&xm, &gm)) / 0.002;
        let analytic = if i < 4 {
            g.coordinates[i]
        } else {
            g.raw_gain[i - 4]
        };
        assert!(
            (numeric - f64::from(analytic)).abs() < 2e-4,
            "{i}: {numeric} != {analytic}"
        );
    }
    let f = PoincareBiasForward::new(s, &[0., 0., 0.25, 0.], &gains).unwrap();
    let expected =
        -gain(gains[0]).0 * (2. * (0.75f64.sqrt() * 0.25).atanh() / 0.75f64.sqrt()).powi(2);
    assert!((f64::from(f.scores()[2]) - expected).abs() < 1e-7);
}

#[test]
fn coincidence_future_and_document_boundaries_have_exact_zero_vjps() {
    let s = PoincareBiasSpec::new([2, 3, 2], 2, -1.).unwrap();
    let x = [0.1, 0.2, 0.1, 0.2, -0.3, 0.1, 0.2, 0.1, 0.4, 0.2, 0.3, 0.2];
    let f = PoincareBiasForward::new(s, &x, &[0., 1.]).unwrap();
    let mut seed = vec![0.; s.scores_len()];
    seed[1] = f32::MAX; // masked future
    seed[3] = 1.; // identical distinct positions
    let g = f.backward(&seed).unwrap();
    assert!(g.coordinates.iter().chain(&g.raw_gain).all(|&v| v == 0.));
    seed[3] = 0.;
    seed[6] = 1.;
    let g = f.backward(&seed).unwrap();
    assert!(g.coordinates[..6].iter().any(|v| *v != 0.));
    assert!(g.coordinates[6..].iter().all(|&v| v == 0.));
    assert_eq!(g.raw_gain[1], 0.);
}

#[test]
fn tiny_separation_and_gain_keep_recoverable_gradients() {
    let s = PoincareBiasSpec::new([1, 2, 1], 1, -1.).unwrap();
    let f = PoincareBiasForward::new(s, &[0., 1e-25], &[0.]).unwrap();
    let g = f.backward(&[0., 0., 1e30, 0.]).unwrap();
    assert!(g.coordinates[0] > 1e5 && g.coordinates[1] < -1e5);
    assert!(g.raw_gain[0] < 0.);
    let s = PoincareBiasSpec::new([1, 2, 1], 1, -1e-30).unwrap();
    let f = PoincareBiasForward::new(s, &[0., 2e14], &[-110.]).unwrap();
    let g = f.backward(&[0., 0., 1., 0.]).unwrap();
    assert!(f.scores()[2] < 0. && g.raw_gain[0] < 0.);
    assert!(g.coordinates.iter().all(|v| v.is_finite() && *v != 0.));
}

#[test]
fn rejects_bad_shape_domain_finiteness_and_return_overflow() {
    assert_eq!(
        PoincareBiasSpec::new([1, 0, 2], 1, -1.),
        Err(PoincareError::Shape)
    );
    assert_eq!(
        PoincareBiasSpec::new([1, 2, 2], 0, -1.),
        Err(PoincareError::Shape)
    );
    assert_eq!(
        PoincareBiasSpec::new([1, 2, 2], 1, 0.),
        Err(PoincareError::Curvature)
    );
    assert_eq!(
        PoincareBiasSpec::new([1, usize::MAX, 2], 1, -1.),
        Err(PoincareError::Overflow)
    );
    let s = PoincareBiasSpec::new([1, 2, 1], 1, -1.).unwrap();
    for x in [[0., 1.], [0., 1.01]] {
        assert!(matches!(
            PoincareBiasForward::new(s, &x, &[0.]),
            Err(PoincareError::Domain)
        ));
    }
    assert!(matches!(
        PoincareBiasForward::new(s, &[0., f32::NAN], &[0.]),
        Err(PoincareError::NonFinite)
    ));
    assert!(matches!(
        PoincareBiasForward::new(s, &[0., 0.8], &[f32::MAX]),
        Err(PoincareError::NonFinite)
    ));
    let f = PoincareBiasForward::new(s, &[0., 0.8], &[0.]).unwrap();
    assert!(matches!(
        f.backward(&[0., f32::NAN, 0., 0.]),
        Err(PoincareError::NonFinite)
    ));
    assert!(matches!(
        f.backward(&[0., 0., f32::MAX, 0.]),
        Err(PoincareError::NonFinite)
    ));
}
