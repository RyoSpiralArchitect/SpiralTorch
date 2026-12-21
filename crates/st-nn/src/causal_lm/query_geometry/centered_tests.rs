// SPDX-License-Identifier: AGPL-3.0-or-later
use super::*;

const WINDOWS: [usize; 10] = [2, 4, 1, 8, 6, 1, 5, 2, 3, 7];
const MASK: [i64; 10] = [2, -100, 1, -100, 6, 1, -100, -100, -100, 7];

#[test]
fn active_centers_match_gate_log_odds_with_unequal_target_counts() {
    let model = gradient_model();
    for width in [1, 2] {
        for axis in 0..width {
            let mut params = vec![0.; 2 * (width + 1)];
            for head in params.chunks_exact_mut(width + 1) {
                head[1 + axis] = 1.;
            }
            let gate = if width == 1 {
                model.query_energy(cfg(1), params)
            } else {
                model.query_geometry(cfg(1), params)
            }
            .unwrap();
            let weights = gate
                .forward(&[2, 4, 1, 8, 1, 5, 2, 3], [2, 4], false)
                .unwrap()
                .weights;
            let check = |labels: Option<&[i64]>, rows: &[usize]| {
                let step = gate.loss_gradients(&WINDOWS, [2, 5], labels).unwrap();
                assert_eq!(step.target_tokens, rows.len());
                assert_eq!(step.feature_centers().len(), 2 * width);
                for h in 0..2 {
                    let mean = rows
                        .iter()
                        .map(|&r| {
                            let i = ((r / 4 * 2 + h) * 4 + r % 4) * 2;
                            (weights[i] / weights[i + 1]).ln()
                        })
                        .sum::<f32>()
                        / rows.len() as f32;
                    assert!((step.feature_centers()[h * width + axis] - mean).abs() < 4e-7);
                }
            };
            check(None, &[0, 1, 2, 3, 4, 5, 6, 7]);
            check(Some(&MASK), &[1, 3, 7]);
            check(
                Some(&[2, 4, -100, -100, -100, 1, 5, -100, -100, -100]),
                &[0, 4],
            );
        }
    }
}

#[test]
fn one_direct_target_does_not_move_slopes_through_roundoff() {
    let model = gradient_model();
    for base in [
        model.query_geometry(cfg(1), vec![0.; 6]).unwrap(),
        model.query_energy(cfg(1), vec![0.; 4]).unwrap(),
    ] {
        let gate = base
            .with_score_basis(QueryScoreBasis::SignedCosine)
            .unwrap();
        let loss = gate
            .loss_gradients(&WINDOWS[..5], [1, 5], Some(&[-100, -100, -100, -100, 6]))
            .unwrap();
        let centered = loss.sgd_centered(1.).unwrap();
        let offsets = loss.sgd_intercepts(1.).unwrap();
        assert_ne!(loss.sgd(1.).unwrap().parameters(), offsets.parameters());
        assert_ne!(gate.parameters(), offsets.parameters());
        assert_eq!(centered.parameters(), offsets.parameters());
    }
}

#[test]
fn centered_step_matches_explicit_reparameterization_and_reuses_cache_layout() {
    let model = gradient_model();
    for base in [
        model
            .query_energy(cfg(1), vec![0.1, -0.3, 0.4, 0.7])
            .unwrap(),
        model.query_geometry(cfg(0), PARAMS.to_vec()).unwrap(),
    ] {
        let gate = base
            .with_score_basis(QueryScoreBasis::SignedPoincare)
            .unwrap();
        let original = gate.parameters().to_vec();
        let step = gate.loss_gradients(&WINDOWS, [2, 5], Some(&MASK)).unwrap();
        let width = step.feature_centers().len() / 2;
        let plain = step.sgd(0.25).unwrap();
        for rate in [-0.01, f64::NAN, f64::INFINITY, 1e-150] {
            assert!(step.sgd_centered(rate).is_err());
        }
        assert_eq!(step.sgd_centered(0.).unwrap().parameters(), original);
        let next = step.sgd_centered(0.25).unwrap();
        assert_ne!(next.parameters(), plain.parameters());
        assert_eq!(next.score_basis(), gate.score_basis());
        assert_eq!(next.uses_innovation_energy(), gate.uses_innovation_energy());
        for h in 0..2 {
            let i = h * (width + 1);
            let mut a = f64::from(original[i]);
            let gb = f64::from(step.gradients()[i]);
            for j in 0..width {
                let m = f64::from(step.feature_centers()[h * width + j]);
                let k = i + 1 + j;
                let w = f64::from(original[k]);
                let updated = w - 0.25 * (f64::from(step.gradients()[k]) - m * gb);
                assert!((f64::from(next.parameters()[k]) - updated).abs() < 1e-7);
                a += m * w - m * updated;
            }
            assert!((f64::from(next.parameters()[i]) - (a - 0.25 * gb)).abs() < 1e-7);
        }
        let prefix = next.prefill(IDS[..3].to_vec(), 1024).unwrap();
        let tail = prefix.with_suffix(&IDS[3..]).unwrap();
        close(
            tail.logit_values(),
            next.forward(&IDS, [1, 6], true).unwrap().logits.data(),
        );
        assert_eq!(gate.parameters(), original);
        assert_eq!(step.sgd(0.25).unwrap().parameters(), plain.parameters());
    }
}
