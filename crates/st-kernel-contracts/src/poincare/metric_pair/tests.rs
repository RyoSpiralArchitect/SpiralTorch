use super::*;
use crate::poincare::metric_pair_rows;

#[test]
fn opposing_channels_retain_the_first_curvature_term() {
    let m = 2f32.powi(60);
    let spec = PoincareBiasSpec::new([1, 2, 1], 1, -1. / m).unwrap();
    let seed = [0., 0., 0., 0., m, -m, 0., 0.];
    let grad = metric_pair_vjp(spec, &[0., 0.5], &[0.], &seed).unwrap();
    assert_eq!(grad.raw_gain, [-1. / 12.]);
    let g = std::f64::consts::LN_2;
    assert_eq!(grad.coordinates, [(g / 3.) as f32, (-4. * g / 3.) as f32]);
}

#[test]
fn ball_only_seed_matches_zero_flat_channel_bit_for_bit() {
    let x = [
        -0.5, 0.25, 0.5, 0., -0.5, 0.25, 0.25, -0.7, 0., 0.25, -0.18, 0.1,
    ];
    let gain = [-1., 0.5];
    let mut seed: Vec<_> = (0..36).map(|i| (i % 7) as f32 - 3.).collect();
    let paired: Vec<_> = seed.iter().flat_map(|&p| [p, 0.]).collect();
    for curvature in [-f32::from_bits(1), -0.75, -1.75] {
        let spec = PoincareBiasSpec::new([2, 3, 2], 2, curvature).unwrap();
        let expected = metric_pair_vjp(spec, &x, &gain, &paired).unwrap();
        let got = poincare_vjp(spec, &x, &gain, &seed).unwrap();
        let bits = |g: &MetricPairVjp| {
            g.coordinates
                .iter()
                .chain(&g.raw_gain)
                .chain([&g.curvature])
                .map(|v| v.to_bits())
                .collect::<Vec<_>>()
        };
        assert_eq!(bits(&got), bits(&expected));
        assert_eq!(
            poincare_vjp(spec, &x, &gain, &paired).unwrap_err(),
            PoincareError::Length
        );
    }
    let spec = PoincareBiasSpec::new([2, 3, 2], 2, -1.).unwrap();
    seed[1] = f32::NAN;
    assert_eq!(
        poincare_vjp(spec, &x, &gain, &seed).unwrap_err(),
        PoincareError::NonFinite
    );
}

#[test]
fn shared_endpoints_gains_and_signed_curvature_match_forward_differences() {
    let shape = [2, 3, 2];
    let x = vec![
        0.1, 0.2, 0.4, -0.25, -0.2, 0.3, -0.5, 0.25, -0.2, -0.4, 0.25, 0.1,
    ];
    let raw = vec![0.25, -0.75];
    let seed: Vec<_> = (0..72)
        .map(|i| ((i * 13 % 29) as f32 - 14.) / 16.)
        .collect();
    let loss = |inputs: &[Vec<f32>; 3]| {
        let [coords, g, curve] = inputs;
        let mut scores = vec![0.; seed.len()];
        metric_pair_rows(shape, 3, curve[0], coords, g, &mut scores).unwrap();
        scores
            .iter()
            .zip(&seed)
            .map(|(&s, &z)| f64::from(s) * f64::from(z))
            .sum::<f64>()
    };
    for curvature in [-0.125, -1.25] {
        let spec = PoincareBiasSpec::new(shape, 2, curvature).unwrap();
        let grad = metric_pair_vjp(spec, &x, &raw, &seed).unwrap();
        let data = [x.clone(), raw.clone(), vec![curvature]];
        for (axis, values) in [grad.coordinates, grad.raw_gain, vec![grad.curvature]]
            .iter()
            .enumerate()
        {
            assert_eq!(values.len(), data[axis].len());
            for (i, &actual) in values.iter().enumerate() {
                let mut probe = data.clone();
                let h = 1. / 1024.;
                probe[axis][i] += h;
                let plus = loss(&probe);
                probe[axis][i] -= 2. * h;
                let slope = (plus - loss(&probe)) / (2. * f64::from(h));
                assert!(
                    (slope - f64::from(actual)).abs() < 4e-4 * (1. + slope.abs()),
                    "{axis}/{i}: {slope} vs {actual}"
                );
            }
        }
    }
}

#[test]
fn flat_limit_preserves_curvature_and_ignores_future_and_diagonal() {
    // At +/- 1/2, dD/dc -> 4 * (1/2 - 1/3); gain is log 2.
    let x = [-0.5, 0.5];
    let mut seed = [f32::MAX; 8];
    seed[4] = 1.;
    seed[5] = 0.;
    let spec = PoincareBiasSpec::new([1, 2, 1], 1, -f32::from_bits(1)).unwrap();
    let g = metric_pair_vjp(spec, &x, &[0.], &seed).unwrap();
    assert_eq!(g.curvature, (2. * std::f64::consts::LN_2 / 3.) as f32);
    assert_eq!(g.raw_gain, [-2.]);
    let scale = (8. * std::f64::consts::LN_2) as f32;
    assert_eq!(g.coordinates, [scale, -scale]);
    seed[4] = 0.;
    seed[5] = 1.;
    let flat = metric_pair_vjp(spec, &x, &[0.], &seed).unwrap();
    assert_eq!(flat.curvature, 0.);
    assert_eq!(flat.coordinates, g.coordinates);
    assert_eq!(flat.raw_gain, g.raw_gain);
    let same = metric_pair_vjp(spec, &[0.5, 0.5], &[0.], &seed).unwrap();
    assert_eq!(same.coordinates, [0.; 2]);
    assert_eq!(same.raw_gain, [0.]);
    assert_eq!(same.curvature, 0.);
}

#[test]
fn small_head_between_opposing_heads_survives_contraction() {
    let spec = PoincareBiasSpec::new([1, 2, 1], 3, -1.).unwrap();
    let mut seed = [0.; 24];
    seed[4] = 1e30;
    seed[12] = 1.;
    seed[20] = -1e30;
    let x = [0., 0.75];
    let joint = metric_pair_vjp(spec, &x, &[0.; 3], &seed).unwrap();
    let one = PoincareBiasSpec::new([1, 2, 1], 1, -1.).unwrap();
    let expected = metric_pair_vjp(one, &x, &[0.], &seed[8..16]).unwrap();
    assert_ne!(expected.curvature, 0.);
    assert_eq!(joint.curvature, expected.curvature);
    assert_eq!(joint.coordinates, expected.coordinates);
}

#[test]
fn validates_inputs_and_checks_gradient_overflow_even_on_masked_shapes() {
    let spec = PoincareBiasSpec::new([1, 2, 1], 1, -1.).unwrap();
    let x = [0., 0.5];
    let check = |x: &[f32], s: &[f32]| metric_pair_vjp(spec, x, &[0.], s).unwrap_err();
    assert_eq!(check(&x, &[0.; 7]), PoincareError::Length);
    assert_eq!(check(&[0., 1.], &[0.; 8]), PoincareError::Domain);
    let mut seed = [0.; 8];
    seed[2] = f32::NAN;
    assert_eq!(check(&x, &seed), PoincareError::NonFinite);
    assert_eq!(check(&x, &[f32::MAX; 8]), PoincareError::NonFinite);
}
