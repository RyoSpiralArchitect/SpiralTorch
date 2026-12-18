// SPDX-License-Identifier: AGPL-3.0-or-later
use super::*;

#[test]
fn shared_affine_and_signed_curvature_match_central_differences() {
    let f = [0.25, -0.75, 0.5, 1., -1., 0.75];
    let x = [-0.5, 1., 0.25, 0.5, -0.25, -1., -1.5];
    let dx = [0.5, 0.75, 1., -2., -0.75, 1.5];
    let spec = |k| BallEncoderSpec::new(2, 2, k, 0.875).unwrap();
    let loss = |v: [f32; 7]| -> f64 {
        spec(v[6])
            .encode(&f, &v[..6])
            .unwrap()
            .iter()
            .zip(dx)
            .map(|(&a, b)| f64::from(a) * f64::from(b))
            .sum()
    };
    let g = spec(x[6]).backward(&f, &x[..6], &dx).unwrap();
    assert!(g.curvature.abs() > 0.01);
    for (i, d) in g.parameters.into_iter().chain([g.curvature]).enumerate() {
        let mut y = x;
        let h = 1. / 512.;
        y[i] += h;
        let plus = loss(y);
        y[i] -= 2. * h;
        let slope = (plus - loss(y)) / (2. * f64::from(h));
        assert!((slope - f64::from(d)).abs() < 7e-5, "{i}: {slope} vs {d}");
    }
}

#[test]
fn saturation_keeps_the_radial_derivative_and_points_inside() {
    let s = BallEncoderSpec::new(1, 1, -1., 0.5).unwrap();
    let g = s.backward(&[2.], &[1e10, 0.], &[1.]).unwrap();
    assert!((g.parameters[0] / 5e-31 - 1.).abs() < 1e-6);
    assert_eq!(g.parameters[1], 2. * g.parameters[0]);
    assert_eq!(g.curvature, 0.25);
    for k in [-f32::MAX, -1., -f32::from_bits(1)] {
        let s = BallEncoderSpec::new(1, 2, k, 0.99).unwrap();
        let x = s
            .encode(&[f32::MAX], &[0., f32::MAX, 0., -f32::MAX])
            .unwrap();
        let norm: f64 = x.iter().map(|&v| f64::from(v).powi(2)).sum();
        assert!(-f64::from(k) * norm < 1.);
    }
}

#[test]
fn slope_contrast_preserves_cancellation() {
    let m = 2f32.powi(60);
    let diff = BallEncoderSpec::slope_contrast(&[m, 1., -m], &[1.; 3], &[0.; 3]).unwrap();
    assert_eq!(diff, 1.);
}

#[test]
fn zero_rows_overflow_and_nonfinite_or_misaligned_inputs_are_rejected() {
    let oversized = isize::MAX as usize / size_of::<f32>() + 1;
    assert_eq!(
        buffer::<f32>(oversized).unwrap_err(),
        PoincareError::Overflow
    );
    assert!(BallEncoderSpec::new(usize::MAX, 2, -1., 0.9).is_err());
    assert!(BallEncoderSpec::new(1, 0, -1., 0.9).is_err());
    assert!(BallEncoderSpec::new(1, 1, -1., 1.).is_err());
    assert!(BallEncoderSpec::new(1, 1, 0., 0.9).is_err());
    let s = BallEncoderSpec::new(2, 1, -1., 0.5).unwrap();
    assert!(s.encode(&[], &[1.; 3]).is_err());
    assert!(s.encode(&[1.], &[1.; 3]).is_err());
    assert!(s.encode(&[1.; 2], &[1.; 2]).is_err());
    assert!(s.encode(&[1.; 2], &[f32::NAN; 3]).is_err());
    assert!(s.backward(&[1.; 2], &[1.; 3], &[]).is_err());
    assert!(s.backward(&[1.; 2], &[1.; 3], &[f32::INFINITY]).is_err());
    assert!(s.backward(&[f32::MAX; 2], &[0.; 3], &[f32::MAX]).is_err());
    let g = s.backward(&[1.; 2], &[0.; 3], &[1.]).unwrap();
    assert_eq!(g.parameters, [0.5; 3]);
    assert_eq!(g.curvature, 0.);
}
