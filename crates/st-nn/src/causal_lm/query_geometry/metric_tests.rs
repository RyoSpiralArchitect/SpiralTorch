// SPDX-License-Identifier: AGPL-3.0-or-later
use super::*;

const WINDOWS: [usize; 10] = [2, 4, 1, 8, 6, 1, 5, 2, 3, 7];
const INPUT: [usize; 8] = [2, 4, 1, 8, 1, 5, 2, 3];
const MASK: [i64; 10] = [2, -100, 1, -100, 6, 1, -100, -100, -100, 7];

#[test]
fn trace_matches_per_axis_log_odds_on_active_shifted_positions() {
    let model = gradient_model();
    for width in [1, 2] {
        let mut expected = [0.; 2];
        for axis in 0..width {
            let mut p = vec![0.; (width + 1) * 2];
            for head in p.chunks_exact_mut(width + 1) {
                head[axis + 1] = 1.;
            }
            let gate = if width == 1 {
                model.query_energy(cfg(1), p)
            } else {
                model.query_geometry(cfg(1), p)
            }
            .unwrap();
            let weights = gate.forward(&INPUT, [2, 4], false).unwrap().weights;
            for (h, v) in expected.iter_mut().enumerate() {
                let values = [1, 3, 7].map(|r| {
                    let i = ((r / 4 * 2 + h) * 4 + r % 4) * 2;
                    (f64::from(weights[i]) / f64::from(weights[i + 1])).ln()
                });
                let m = values.iter().sum::<f64>() / 3.;
                *v += values.iter().map(|x| (x - m).powi(2)).sum::<f64>() / 3.;
            }
            if axis + 1 == width {
                let loss = gate.loss_gradients(&WINDOWS, [2, 5], Some(&MASK)).unwrap();
                assert_eq!(loss.feature_variances().len(), 2);
                for (&v, want) in loss.feature_variances().iter().zip(expected) {
                    assert!(want > 0. && (v - want).abs() < 1e-6);
                }
            }
        }
    }
}

#[test]
fn distances_normalize_after_reconstructing_intercepts_across_heads() {
    let model = gradient_model();
    for base in [
        model.query_geometry(cfg(0), PARAMS.to_vec()).unwrap(),
        model
            .query_energy(cfg(1), vec![0.1, -0.3, 0.4, 0.7])
            .unwrap(),
    ] {
        let gate = base
            .with_score_basis(QueryScoreBasis::SignedPoincare)
            .unwrap();
        let saved = gate.parameters().to_vec();
        let loss = gate.loss_gradients(&WINDOWS, [2, 5], Some(&MASK)).unwrap();
        let distance = 1. / 32.;
        let width = loss.feature_centers().len() / 2;
        let gradients: Vec<f64> = loss.gradients().iter().copied().map(f64::from).collect();
        let plain = loss.step_at_distance(distance).unwrap();
        let centered = loss.step_centered_at_distance(distance).unwrap();
        let fixed = loss
            .step_variance_at_distance(distance, 0.125, Some(0.25))
            .unwrap();
        let local = loss
            .step_variance_at_distance(distance, 0.125, None)
            .unwrap();
        assert_ne!(local.parameters(), fixed.parameters());
        for (candidate, scale) in [
            (plain, None),
            (centered, Some([1.; 2])),
            (fixed, Some([0.375; 2])),
            (
                local,
                Some([
                    0.125 + loss.feature_variances()[0],
                    0.125 + loss.feature_variances()[1],
                ]),
            ),
        ] {
            let mut ray = gradients.clone();
            if let Some(denom) = scale {
                for (h, m) in loss.feature_centers().chunks_exact(width).enumerate() {
                    let k = h * (width + 1);
                    for (j, &mu) in m.iter().enumerate() {
                        let i = k + j + 1;
                        ray[i] = (gradients[i] - f64::from(mu) * gradients[k]) / denom[h];
                        ray[k] -= f64::from(mu) * ray[i];
                    }
                }
            }
            let norm = ray.iter().map(|v| v * v).sum::<f64>().sqrt();
            let mut dot = 0.;
            let mut length = 0.;
            for (i, &at) in candidate.parameters().iter().enumerate() {
                let delta = f64::from(at) - f64::from(saved[i]);
                assert!((delta + distance * ray[i] / norm).abs() < 2e-7);
                dot += delta * gradients[i];
                length += delta * delta;
            }
            assert!(dot < 0. && (length.sqrt() - distance).abs() < 2e-7);
            assert_eq!(candidate.score_basis(), gate.score_basis());
            let ctx = candidate
                .prefill(IDS[..3].to_vec(), 1024)
                .unwrap()
                .with_suffix(&IDS[3..])
                .unwrap();
            close(
                ctx.logit_values(),
                candidate.forward(&IDS, [1, 6], true).unwrap().logits.data(),
            );
        }
        assert_eq!(saved, gate.parameters());
    }
}

#[test]
fn constant_features_no_motion_and_unrepresentable_steps_are_explicit() {
    let gate = gradient_model()
        .query_energy(cfg(1), vec![0.1, -0.3, 0.4, 0.7])
        .unwrap()
        .with_score_basis(QueryScoreBasis::SignedCosine)
        .unwrap();
    let one = gate
        .loss_gradients(&WINDOWS[..5], [1, 5], Some(&[-100, -100, -100, -100, 6]))
        .unwrap();
    assert_eq!(one.feature_variances(), &[0., 0.]);
    let step = one.step_variance_at_distance(0.125, 1e-8, None).unwrap();
    for i in [1, 3] {
        assert_eq!(step.parameters()[i], gate.parameters()[i]);
    }
    for invalid in [-1., f64::NAN, f64::INFINITY, f64::MAX, 1e-120] {
        assert!(one.step_at_distance(invalid).is_err());
        assert!(one.step_centered_at_distance(invalid).is_err());
        assert!(one.step_variance_at_distance(invalid, 1., None).is_err());
    }
    for bad in [0., -1., 1e-100, f64::NAN, f64::INFINITY, f64::MAX] {
        assert!(one.step_variance_at_distance(0., bad, None).is_err());
    }
    for bad in [-1e-100, f64::NAN, f64::INFINITY, f64::MAX] {
        assert!(one.step_variance_at_distance(0., 1., Some(bad)).is_err());
    }
    let zero = gate.loss_gradients(&[2, 4], [1, 2], None).unwrap();
    assert_eq!(zero.gradients(), &[0.; 4]);
    assert!(zero.step_variance_at_distance(0.125, 1., None).is_err());
    assert_eq!(
        zero.step_variance_at_distance(0., 1., None)
            .unwrap()
            .parameters(),
        gate.parameters()
    );
    assert_eq!(
        one.step_at_distance(0.).unwrap().parameters(),
        gate.parameters()
    );
}
