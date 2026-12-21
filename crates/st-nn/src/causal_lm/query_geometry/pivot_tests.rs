// SPDX-License-Identifier: AGPL-3.0-or-later
use super::*;

const INPUT: [usize; 8] = [2, 4, 1, 8, 1, 5, 2, 3];
const WINDOWS: [usize; 10] = [2, 4, 1, 8, 6, 1, 5, 2, 3, 7];
const LABELS: [i64; 10] = [-100, -100, -100, -100, 6, -100, -100, -100, -100, 7];

#[test]
fn prompt_pivots_keep_head_and_feature_axes_without_answers_or_logits() {
    let model = gradient_model();
    for layer in 0..2 {
        for gate in [
            model.query_energy(cfg(layer), vec![0.; 4]).unwrap(),
            model.query_geometry(cfg(layer), PARAMS.to_vec()).unwrap(),
        ] {
            #[cfg(not(target_arch = "wasm32"))]
            decoder::work_counts::take();
            let p = gate.prefix_pivot(&INPUT, [2, 4]).unwrap();
            #[cfg(not(target_arch = "wasm32"))]
            assert_eq!(decoder::work_counts::take(), [layer, 0, 0]);
            assert_eq!(p.len(), gate.pivot_len());
            assert_eq!(p.len(), gate.parameters().len() - 2);
            let loss = gate
                .loss_gradients(&WINDOWS, [2, 5], Some(&LABELS))
                .unwrap();
            assert_eq!(
                p.iter().map(|&x| x as f32).collect::<Vec<_>>(),
                loss.feature_centers()
            );
            let mut total = vec![0.; p.len()];
            for row in INPUT.chunks_exact(4) {
                let mut window = row.to_vec();
                window.push(6);
                let one = gate
                    .loss_gradients(&window, [1, 5], Some(&LABELS[..5]))
                    .unwrap();
                for (sum, &x) in total.iter_mut().zip(one.feature_centers()) {
                    *sum += f64::from(x) / 2.;
                }
            }
            for (&x, y) in p.iter().zip(total) {
                assert!((x - y).abs() < 1e-6);
            }
            let short = gate.prefix_pivot(&[3, 4], [2, 1]).unwrap();
            assert_eq!(short, vec![0.; p.len()]);
            assert!(gate.prefix_pivot(&INPUT, [2, 0]).is_err());
            assert!(gate.prefix_pivot(&INPUT, [2, 5]).is_err());
            assert!(gate.prefix_pivot(&[11], [1, 1]).is_err());
            let other = gate
                .with_score_basis(QueryScoreBasis::SignedCosine)
                .unwrap();
            assert_eq!(other.prefix_pivot(&INPUT, [2, 4]).unwrap(), p);
            assert_eq!(
                loss.step_pivot_at_distance(0.125, &p, 1.)
                    .unwrap()
                    .parameters(),
                loss.step_centered_at_distance(0.125).unwrap().parameters()
            );
        }
    }
}

#[test]
fn pivot_controls_the_log_odds_not_the_stored_intercept() {
    let model = gradient_model();
    for gate in [
        model
            .query_energy(cfg(1), vec![0.1, -0.3, 0.4, 0.7])
            .unwrap(),
        model.query_geometry(cfg(0), PARAMS.to_vec()).unwrap(),
    ] {
        let gate = gate
            .with_score_basis(QueryScoreBasis::SignedPoincare)
            .unwrap();
        let p = gate.prefix_pivot(&INPUT[..4], [1, 4]).unwrap();
        let width = p.len() / 2;
        let a = gate.pivot_logits(&p).unwrap();
        let loss = gate.loss_gradients(&WINDOWS, [2, 5], None).unwrap();
        let zero = vec![0.; p.len()];
        assert_eq!(
            loss.step_pivot_at_distance(0.125, &zero, 1.)
                .unwrap()
                .parameters(),
            loss.step_at_distance(0.125).unwrap().parameters()
        );
        for m in [0., 0.025, 1.] {
            let next = loss.step_pivot_at_distance(0.125, &p, m).unwrap();
            let b = next.pivot_logits(&p).unwrap();
            let mut ray = Vec::new();
            let mut moved = false;
            for (h, mu) in p.chunks_exact(width).enumerate() {
                let k = h * (width + 1);
                let gb = f64::from(loss.gradients()[k]);
                let slopes: Vec<_> = mu
                    .iter()
                    .enumerate()
                    .map(|(j, &x)| f64::from(loss.gradients()[k + j + 1]) - gb * x)
                    .collect();
                ray.push(m * gb - mu.iter().zip(&slopes).map(|(x, d)| x * d).sum::<f64>());
                ray.extend(slopes);
                if m == 0. {
                    assert!((b[h] - a[h]).abs() < 1e-7);
                }
                moved |= next.parameters()[k] != gate.parameters()[k];
            }
            assert!(moved);
            let norm = ray.iter().map(|x| x * x).sum::<f64>().sqrt();
            for (i, &x) in next.parameters().iter().enumerate() {
                let delta = f64::from(x) - f64::from(gate.parameters()[i]);
                assert!((delta + 0.125 * ray[i] / norm).abs() < 1e-6);
            }
            let ctx = next
                .prefill(IDS[..3].to_vec(), 1024)
                .unwrap()
                .with_suffix(&IDS[3..])
                .unwrap();
            close(
                ctx.logit_values(),
                next.forward(&IDS, [1, 6], true).unwrap().logits.data(),
            );
        }
        assert_eq!(gate.pivot_logits(&p).unwrap(), a);
    }
}

#[test]
fn invalid_pivot_requests_fail_even_when_no_motion_is_requested() {
    let gate = gradient_model().query_energy(cfg(1), vec![0.; 4]).unwrap();
    let loss = gate.loss_gradients(&[2, 4], [1, 2], None).unwrap();
    let p = [0., 0.];
    for bad in [
        vec![],
        vec![0.],
        vec![0.; 3],
        vec![0., f64::NAN],
        vec![f64::MAX, 1.],
        vec![0., f64::INFINITY],
    ] {
        assert!(gate.pivot_logits(&bad).is_err());
        assert!(loss.step_pivot_at_distance(0., &bad, 0.).is_err());
    }
    for m in [-1e-100, 1.01, f64::INFINITY, f64::NAN] {
        assert!(loss.step_pivot_at_distance(0., &p, m).is_err());
    }
    for d in [-1., f64::NAN, f64::MAX, 0.125] {
        assert!(loss.step_pivot_at_distance(d, &p, 0.).is_err());
    }
    assert_eq!(
        loss.step_pivot_at_distance(0., &p, 0.)
            .unwrap()
            .parameters(),
        gate.parameters()
    );
}
