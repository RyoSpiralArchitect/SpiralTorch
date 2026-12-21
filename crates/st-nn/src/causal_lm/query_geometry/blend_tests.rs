// SPDX-License-Identifier: AGPL-3.0-or-later
use super::*;
use sha2::{Digest, Sha256};

#[path = "blend/gram/tests.rs"]
mod gram;

#[path = "blend/axis_tests.rs"]
mod axis;

#[path = "blend/direction_tests.rs"]
mod direction;

#[path = "blend/frame/tests.rs"]
mod frame;

#[path = "blend/frame/alignment_tests.rs"]
mod alignment;

#[path = "blend/value_tests.rs"]
mod value;

#[path = "blend/pair_evidence/tests.rs"]
mod pair_evidence;

#[path = "blend/switch_gate_tests.rs"]
mod switch_gate;

#[path = "blend/teaching/tests.rs"]
mod teaching;

#[path = "blend/quadratic/tests.rs"]
mod quadratic;

#[test]
fn neutral_query_blend_keeps_binding_positions_and_restores_plain_attention() -> CausalLmResult<()>
{
    let m = gradient_model();
    let plain = m.logits(&X, [2, 5], false)?;
    let [a, b, c] = experts(&m);
    let metric = b
        .with_score_basis(QueryScoreBasis::Metric)?
        .with_self_bias(0.75)?;
    let ids = [2, 1, 0, 3, 2, 6, 0, 3];
    let pairs = [7, 1, 9, 0];
    for basis in [
        QueryScoreBasis::Metric,
        QueryScoreBasis::SignedTangent,
        QueryScoreBasis::SignedPoincare,
        QueryScoreBasis::OddPoincare,
        QueryScoreBasis::OddPoincarePast,
        QueryScoreBasis::SignedCosine,
        QueryScoreBasis::Energy,
    ] {
        let active = metric
            .blend(&a, &c.with_score_basis(basis)?, P.to_vec())?
            .with_key_tilt();
        let original = active.checkpoint()?;
        let control = active.without_query_bias();
        let (raw, id) = control.checkpoint()?;
        assert_eq!(
            control.without_query_bias().checkpoint()?,
            (raw.clone(), id.clone())
        );
        let restored = m.restore_query_blend(&raw, &id)?;
        let before = active.forward(&X, [2, 5], false)?;
        let read = restored.forward(&X, [2, 5], false)?;
        assert_ne!(before.logits.data(), plain.data());
        assert_eq!(before.weights, read.weights);
        assert!(read
            .logits
            .data()
            .iter()
            .zip(plain.data())
            .all(|(x, y)| (x - y).abs() < 1e-6));
        let ctx = restored
            .prefill_pair(X[..2].to_vec(), 4096)?
            .with_suffix(&X[2..5])?;
        let last = m.logits(&X[..5], [1, 5], true)?;
        assert!(ctx
            .logit_values()
            .iter()
            .zip(last.data())
            .all(|(x, y)| (x - y).abs() < 1e-6));
        let head = active.fit_matched_binding_attention(&ids, [2, 4], &[7, 9], &pairs, 1)?;
        let scan =
            |p: &QueryGeometryBlend| p.forward_binding_attention(&ids, [2, 4], &pairs, 1, &head);
        assert_eq!(scan(&active)?.weights, scan(&restored)?.weights);
        assert_eq!(active.checkpoint()?, original);
    }
    Ok(())
}

const X: [usize; 10] = [2, 4, 1, 8, 6, 1, 5, 2, 3, 7];
const P: [f32; 12] = [
    0.4, -0.5, -0.2, 0.7, 0.1, 0.2, -0.2, 0.3, 0.1, -0.6, 0.4, 0.1,
];

fn experts(m: &NativeCausalLm) -> [QueryGeometryRouter; 3] {
    let c = cfg(0);
    let gate = m.query_geometry(c, PARAMS.to_vec()).unwrap();
    [
        gate.with_signed_source_axis(1).unwrap(),
        gate.with_score_basis(QueryScoreBasis::SignedTangent)
            .unwrap(),
        m.query_energy(
            QueryGeometryConfig { decay: 0.875, ..c },
            vec![0.4, -0.7, 0.6, 1.],
        )
        .unwrap()
        .with_score_basis(QueryScoreBasis::SignedPoincare)
        .unwrap(),
    ]
}

#[test]
fn key_only_step_preserves_the_trained_radial_checkpoint_after_resume() -> CausalLmResult<()> {
    let m = gradient_model();
    let [a, b, c] = experts(&m);
    let base = a
        .blend(&b, &c, P.to_vec())?
        .paired_loss_gradients(&X, [2, 5], 0.5)?
        .step_at_distance(0.125, false)?;
    let anchor = base.checkpoint()?;
    for scalar in [base.clone(), base.with_key_tilt()] {
        assert!(scalar.without_key_residual().is_err());
        let loss = scalar.paired_loss_gradients(&X, [2, 5], 0.5)?;
        assert!(loss.step_key_residual_at_distance(0.).is_err());
    }
    for absolute in [false, true] {
        let dual = base.with_key_residual(&[0.; 6], absolute)?;
        let loss = dual.paired_loss_gradients(&X, [2, 5], 0.5)?;
        let updated = loss.step_key_residual_at_distance(0.125)?;
        let norm = loss
            .gradients()
            .iter()
            .skip(2)
            .step_by(3)
            .map(|&g| f64::from(g).powi(2))
            .sum::<f64>()
            .sqrt();
        assert!(norm > 0.);
        for (i, &v) in updated.parameters().iter().enumerate() {
            if i % 3 == 2 {
                assert!(
                    (f64::from(v) + 0.125 * f64::from(loss.gradients()[i]) / norm).abs() < 1e-6
                );
            } else {
                assert_eq!(v.to_bits(), dual.parameters()[i].to_bits());
            }
        }
        let (raw, id) = updated.checkpoint()?;
        let restored = m.restore_query_blend(&raw, &id)?;
        assert_eq!(restored.without_key_residual()?.checkpoint()?, anchor);
        let next = |gate: &QueryGeometryBlend| {
            gate.loss_gradients(&X, [2, 5], None)?
                .step_key_residual_at_distance(0.0625)
        };
        let resumed = next(&restored)?;
        assert_eq!(resumed.checkpoint()?, next(&updated)?.checkpoint()?);
        assert_eq!(resumed.without_key_residual()?.checkpoint()?, anchor);
        assert_eq!(
            loss.step_key_residual_at_distance(0.)?.checkpoint()?,
            dual.checkpoint()?
        );
        for bad in [-1., f64::INFINITY, f64::NAN] {
            assert!(loss.step_key_residual_at_distance(bad).is_err());
        }
        // A two-token prompt has at most one earlier slot: no tilt.
        let flat = dual.paired_loss_gradients(&[2, 4, 6, 1, 5, 7], [2, 3], 0.5)?;
        assert!(flat.gradients().iter().skip(2).step_by(3).all(|&x| x == 0.));
        assert!(flat.step_key_residual_at_distance(0.125).is_err());
        assert_eq!(
            flat.step_key_residual_at_distance(0.)?.checkpoint()?,
            dual.checkpoint()?
        );
    }
    assert_eq!(base.checkpoint()?, anchor);
    Ok(())
}

#[test]
fn rms_uses_only_shifted_targets_and_preserves_stored_distance() -> CausalLmResult<()> {
    let m = gradient_model().with_key_lag(CausalLmKeyLag { layer: 0, lag: 1 })?;
    let [a, b, c] = experts(&m);
    let base = a.blend(&b, &c, P.to_vec())?;
    let windows = X.repeat(4);
    let radial = base.calibrate_pairs(&windows, [8, 5], 0.5)?;
    let tilt = base
        .with_key_tilt()
        .calibrate_pairs(&windows, [8, 5], 0.5)?;
    let expected =
        |x: &[f32], h: usize| (f64::from(x[h]).powi(2) + f64::from(x[2 + h]).powi(2)) / 2.;
    let mut squares = Vec::new();
    for h in 0..2usize {
        squares.push(expected(radial.features(), h));
        squares.push(expected(tilt.features(), h));
    }
    let labels = [-100, -100, -100, -100, 6, -100, -100, -100, -100, 7];
    for absolute in [false, true] {
        let blend = base.with_key_residual(&[0.2; 6], absolute)?;
        let loss = blend.paired_loss_gradients(&X, [2, 5], 0.5)?;
        let ce = blend.loss_gradients(&X, [2, 5], Some(&labels))?;
        assert_eq!(loss.feature_mean_squares(), squares);
        assert_eq!(ce.feature_mean_squares(), squares);
        let first = blend.loss_gradients(
            &X,
            [2, 5],
            Some(&[-100, 4, -100, -100, -100, -100, -100, -100, -100, -100]),
        )?;
        assert_eq!(first.feature_mean_squares()[1], 0.);
        assert_eq!(first.feature_mean_squares()[3], 0.);
        assert_ne!(first.feature_mean_squares(), squares);
        let damp = 1. / 256.;
        let step = loss.step_rms_at_distance(0.125, damp)?;
        let direction: Vec<_> = loss
            .gradients()
            .iter()
            .enumerate()
            .map(|(i, &g)| {
                let ms = if i % 3 == 0 {
                    1.
                } else {
                    squares[2 * (i / 9) + i % 3 - 1]
                };
                f64::from(g) / (ms + damp)
            })
            .collect();
        let norm = |v: &[f64]| v.iter().map(|x| x * x).sum::<f64>().sqrt();
        let delta: Vec<_> = step
            .parameters()
            .iter()
            .zip(blend.parameters())
            .map(|(&x, &y)| f64::from(x) - f64::from(y))
            .collect();
        assert!((norm(&delta) - 0.125).abs() < 1e-6);
        for (&d, &g) in delta.iter().zip(&direction) {
            assert!((d + 0.125 * g / norm(&direction)).abs() < 1e-6);
        }
        assert_ne!(
            step.parameters(),
            loss.step_at_distance(0.125, false)?.parameters()
        );
        assert_eq!(
            loss.step_rms_at_distance(0., damp)?.checkpoint()?,
            blend.checkpoint()?
        );
        assert!(loss.step_rms_at_distance(-1., damp).is_err());
        for bad in [
            0.,
            -0.5,
            f64::NAN,
            f64::INFINITY,
            f64::MIN_POSITIVE,
            f64::MAX,
        ] {
            assert!(loss.step_rms_at_distance(0., bad).is_err());
        }
    }
    Ok(())
}

#[test]
fn slope_rms_preserves_intercepts_and_per_head_travel() -> CausalLmResult<()> {
    let m = gradient_model();
    let [a, b, c] = experts(&m);
    let base = a.blend(&b, &c, P.to_vec())?;
    let damping = 1. / 256.;
    for scalar in [base.clone(), base.with_key_tilt()] {
        let loss = scalar.paired_loss_gradients(&X, [2, 5], 0.5)?;
        assert_eq!(
            loss.step_at_distance(0.125, false)?.checkpoint()?,
            loss.step_slope_rms_at_distance(0.125, damping)?
                .checkpoint()?
        );
        assert!(loss.step_slope_rms_at_distance(0., 0.).is_err());
    }
    for absolute in [false, true] {
        let blend = base.with_key_residual(&[0.2; 6], absolute)?;
        let loss = blend.paired_loss_gradients(&X, [2, 5], 0.5)?;
        let raw = loss.step_at_distance(0.125, false)?;
        let rotated = loss.step_slope_rms_at_distance(0.125, damping)?;
        assert_ne!(raw.parameters(), rotated.parameters());
        assert_eq!(rotated.feature_kind(), blend.feature_kind());
        assert_eq!(
            blend.checkpoint()?,
            loss.step_slope_rms_at_distance(0., damping)?.checkpoint()?
        );
        assert!(loss.step_slope_rms_at_distance(-1., damping).is_err());
        assert!(loss.step_slope_rms_at_distance(0.125, f64::NAN).is_err());
        let mut total = 0.;
        let mut dot = 0.;
        for h in 0..2 {
            let mut plain2 = 0.;
            let mut actual2 = 0.;
            let mut reference = vec![];
            let mut actual = vec![];
            for j in 0..9 {
                let i = h * 9 + j;
                let old = f64::from(blend.parameters()[i]);
                let delta = f64::from(rotated.parameters()[i]) - old;
                let g = f64::from(loss.gradients()[i]);
                total += delta * delta;
                dot += g * delta;
                if j % 3 == 0 {
                    assert_eq!(
                        rotated.parameters()[i].to_bits(),
                        raw.parameters()[i].to_bits()
                    );
                } else {
                    plain2 += (f64::from(raw.parameters()[i]) - old).powi(2);
                    actual2 += delta * delta;
                    let ms = loss.feature_mean_squares()[h * 2 + j % 3 - 1];
                    reference.push(-g / (ms + damping));
                    actual.push(delta);
                }
            }
            assert!((actual2.sqrt() - plain2.sqrt()).abs() < 1e-6);
            let norm = reference.iter().map(|x| x * x).sum::<f64>().sqrt();
            for (value, g) in actual.into_iter().zip(reference) {
                assert!((value - plain2.sqrt() * g / norm).abs() < 1e-6);
            }
        }
        assert!((total.sqrt() - 0.125).abs() < 1e-6 && dot < 0.);
    }
    Ok(())
}

#[test]
fn blend_selector_matches_batched_two_head_finite_differences() -> CausalLmResult<()> {
    check_gradients(false, None, None)
}

#[test]
fn key_tilt_matches_batched_two_head_finite_differences() -> CausalLmResult<()> {
    check_gradients(true, None, None)
}

#[test]
fn residuals_match_batched_two_head_finite_differences() -> CausalLmResult<()> {
    check_gradients(true, Some(false), None)?;
    check_gradients(true, Some(true), None)
}

fn check_gradients(
    tilt: bool,
    residual: Option<bool>,
    quadratic: Option<bool>,
) -> CausalLmResult<()> {
    check_selector_gradients(tilt, residual, quadratic, None)
}

fn check_selector_gradients(
    tilt: bool,
    residual: Option<bool>,
    quadratic: Option<bool>,
    axis: Option<usize>,
) -> CausalLmResult<()> {
    let m = gradient_model().with_key_lag(CausalLmKeyLag { layer: 0, lag: 1 })?;
    let [a, b, c] = experts(&m);
    let stride = 2 + usize::from(residual.is_some()) + usize::from(quadratic.is_some());
    let init: Vec<_> = P
        .chunks_exact(2)
        .flat_map(|x| {
            [x[0], x[1], x[0] - x[1], x[0] + x[1]]
                .into_iter()
                .take(stride)
        })
        .collect();
    let bind = |p: &[f32]| {
        if let Some(magnitude) = residual {
            let base = p.chunks_exact(stride).flat_map(|x| [x[0], x[1]]).collect();
            let column = |i: usize| p.chunks_exact(stride).map(|x| x[i]).collect::<Vec<_>>();
            let dual = a
                .blend(&b, &c, base)?
                .with_key_residual(&column(2), magnitude)?;
            return match quadratic {
                Some(square) => dual.with_quadratic_residual(&column(3), square),
                None => Ok(dual),
            };
        }
        let value = a.blend(&b, &c, p.to_vec())?;
        if let Some(i) = axis {
            return value.with_query_axis(i);
        }
        Ok(if tilt { value.with_key_tilt() } else { value })
    };
    let blend = bind(&init)?;
    assert_eq!(blend.parameters(), init);
    let labels = [-100, -100, -100, -100, 6, -100, -100, -100, -100, 7];
    let ce = blend.loss_gradients(&X, [2, 5], Some(&labels))?;
    let zero = blend.paired_loss_gradients(&X, [2, 5], 0.)?;
    assert_eq!((ce.loss, ce.gradients()), (zero.loss, zero.gradients()));
    for mix in [0., 0.5, 1.] {
        let score = |p: &[f32]| -> CausalLmResult<f64> {
            let read = bind(p)?.forward(&[2, 4, 1, 8, 1, 5, 2, 3], [2, 4], true)?;
            let mut ce = 0.;
            let mut worst = f64::INFINITY;
            for (row, (good, foil)) in read.logits.data().chunks_exact(11).zip([(6, 7), (7, 6)]) {
                let good = f64::from(row[good]);
                ce += (row.iter().map(|&x| f64::from(x).exp()).sum::<f64>().ln() - good) / 2.;
                worst = worst.min(good - f64::from(row[foil]));
            }
            Ok((1. - mix) * ce + mix * (-worst).exp().ln_1p())
        };
        let loss = blend.paired_loss_gradients(&X, [2, 5], mix)?;
        assert_eq!(loss.target_tokens, 2);
        assert!((f64::from(loss.loss) - score(&init)?).abs() < 5e-7);
        assert_eq!(loss.gradients().len(), init.len());
        for head in loss.gradients().chunks_exact(3 * stride) {
            let floor = if tilt { 0. } else { 1e-6 };
            for j in 1..stride {
                assert!(head.iter().skip(j).step_by(stride).any(|x| x.abs() > floor));
            }
            for j in 0..stride {
                assert!((head[j] + head[j + stride] + head[j + 2 * stride]).abs() < 1e-6);
            }
        }
        for (i, &g) in loss.gradients().iter().enumerate() {
            let (mut plus, mut minus) = (init.clone(), init.clone());
            plus[i] += 0.01;
            minus[i] -= 0.01;
            let numeric = (score(&plus)? - score(&minus)?) / 0.02;
            assert!(
                (numeric - f64::from(g)).abs() < 5e-6 + 0.003 * numeric.abs(),
                "{mix} / {i}: {numeric} vs {g}"
            );
        }
        for locked in [true, false] {
            let next = loss.step_at_distance(0.125, locked)?;
            assert_eq!(next.uses_key_tilt(), tilt);
            assert_eq!(next.feature_kind(), blend.feature_kind());
            assert!(score(next.parameters())? < score(&init)?);
            if locked {
                for (u, v) in next
                    .parameters()
                    .chunks_exact(stride)
                    .zip(init.chunks_exact(stride))
                {
                    assert_eq!(&u[1..], &v[1..]);
                }
            }
            for (before, after) in blend.experts().iter().zip(next.experts()) {
                assert_eq!(before.checkpoint()?, after.checkpoint()?);
            }
        }
        assert!(loss.step_at_distance(f64::NAN, false).is_err());
    }
    Ok(())
}

#[test]
fn calibration_uses_real_pre_answer_features_and_the_paired_objective() -> CausalLmResult<()> {
    check_calibration(false)
}

#[test]
fn key_tilt_calibration_matches_the_read_without_using_labels() -> CausalLmResult<()> {
    check_calibration(true)
}

fn check_calibration(tilt: bool) -> CausalLmResult<()> {
    check_selector_calibration(tilt, None)
}

fn check_selector_calibration(tilt: bool, axis: Option<usize>) -> CausalLmResult<()> {
    let m = gradient_model();
    let [a, b, c] = experts(&m);
    let bind = |p| {
        let value = a.blend(&b, &c, p)?;
        if let Some(i) = axis {
            return value.with_query_axis(i);
        }
        Ok(if tilt { value.with_key_tilt() } else { value })
    };
    let blend = bind(P.to_vec())?;
    let windows: Vec<_> = (0..4)
        .flat_map(|i| {
            let mut row = X;
            row[3] = i;
            row[8] = i + 1;
            row
        })
        .collect();
    let fit = blend.calibrate_pairs(&windows, [8, 5], 0.5)?;
    let mut reversed = windows.clone();
    for pair in reversed.chunks_exact_mut(10) {
        pair.swap(4, 9);
    }
    let flipped = blend.calibrate_pairs(&reversed, [8, 5], 0.5)?;
    assert_eq!(fit.features(), flipped.features());
    assert_ne!(fit.risks(), flipped.risks());
    assert_eq!(
        (fit.features().len(), fit.choices().len(), fit.risks().len()),
        (16, 4, 12)
    );
    assert!(fit.features().iter().any(|&x| x.abs() > 1e-5));
    let probe = bind([0., 1., 0., 0., 0., 0.].repeat(2))?;
    for (row, x) in windows.chunks_exact(5).zip(fit.features().chunks_exact(2)) {
        let read = probe.forward(&row[..4], [1, 4], true)?;
        for (h, &feature) in x.iter().enumerate() {
            let w = &read.weights[h * 12 + 9..h * 12 + 12];
            assert!(((w[0] / w[1]).ln() - feature).abs() < 2e-6);
        }
    }
    for (i, g) in blend.experts().iter().enumerate() {
        for (row, cost) in windows.chunks_exact(10).zip(fit.risks().chunks_exact(3)) {
            let loss = g.paired_loss_gradients(row, [2, 5], 0.5)?;
            assert!((cost[i] - f64::from(loss.loss)).abs() < 2e-6);
        }
    }
    for swapped in [false, true] {
        let chosen = fit.selector(swapped);
        let (raw, pin) = chosen.checkpoint()?;
        let restored = m.restore_query_blend(&raw, &pin)?;
        assert_eq!(restored.uses_key_tilt(), tilt);
        assert_eq!(restored.query_axis(), axis);
        assert_eq!(restored.parameters(), chosen.parameters());
        close(
            restored.prefill(IDS.to_vec(), 4096)?.logit_values(),
            chosen.forward(&IDS, [1, 6], true)?.logits.data(),
        );
    }
    for (shape, mix) in [
        ([6, 5], 0.),
        ([9, 5], 0.),
        ([8, 1], 1.),
        ([8, 5], f64::NAN),
        ([4098, 5], 0.),
    ] {
        assert!(blend.calibration_input_count(shape, mix).is_err());
    }
    reversed[9] = reversed[4];
    assert!(blend.calibrate_pairs(&reversed, [8, 5], 0.).is_err());
    assert!(blend.calibrate_pairs(&windows[..39], [8, 5], 0.).is_err());
    Ok(())
}

#[test]
fn block_stability_matches_explicit_calibration_refits() -> CausalLmResult<()> {
    let m = gradient_model();
    let [a, b, c] = experts(&m);
    let blend = a.blend(&b, &c, P.to_vec())?;
    let windows: Vec<_> = (0..8)
        .flat_map(|i| {
            let mut row = X;
            row[3] = i;
            row[8] = i + 1;
            row
        })
        .collect();
    let fit = blend.calibrate_pairs(&windows, [16, 5], 0.5)?;
    let tilted = blend
        .with_key_tilt()
        .calibrate_pairs(&windows, [16, 5], 0.5)?;
    assert_eq!(fit.risks(), tilted.risks());
    assert_ne!(fit.features(), tilted.features());
    let before = fit.selector(false).checkpoint()?;
    for size in [1, 2, 4] {
        let stable = fit.block_stability(size)?;
        let tilted_stable = tilted.block_stability(size)?;
        assert_eq!(stable.blocks(), 8 / size);
        let mut counts = [0; 2];
        for omit in 0..stable.blocks() {
            let mut trimmed = windows.clone();
            trimmed.drain(10 * size * omit..10 * size * (omit + 1));
            let reduced = blend.calibrate_pairs(&trimmed, [16 - 2 * size, 5], 0.5)?;
            for (h, ids) in reduced.choices().chunks_exact(2).enumerate() {
                counts[h] += usize::from(ids == &fit.choices()[2 * h..2 * h + 2]);
            }
        }
        assert_eq!(stable.agreements(), counts);
        for swapped in [false, true] {
            let original = fit.selector(swapped);
            let selector = stable.selector(swapped);
            assert!(!selector.uses_key_tilt());
            assert!(tilted_stable.selector(swapped).uses_key_tilt());
            for (h, &matches) in counts.iter().enumerate() {
                let ids = 2 * h..2 * h + 2;
                let p = 6 * h..6 * h + 6;
                if matches == stable.blocks() {
                    assert_eq!(stable.choices()[ids.clone()], fit.choices()[ids]);
                    assert_eq!(selector.parameters()[p.clone()], original.parameters()[p]);
                } else {
                    let mut fallback = [-6., 0., -6., 0., -6., 0.];
                    fallback[2 * fit.best_expert()] = 6.;
                    assert_eq!(stable.choices()[ids], [fit.best_expert(); 2]);
                    assert_eq!(selector.parameters()[p], fallback);
                }
            }
            let (raw, pin) = selector.checkpoint()?;
            assert_eq!(
                m.restore_query_blend(&raw, &pin)?.parameters(),
                selector.parameters()
            );
        }
    }
    assert_eq!(before, fit.selector(false).checkpoint()?);
    Ok(())
}

#[test]
fn top1_uses_each_expert_without_changing_training_or_breaking_ties() -> CausalLmResult<()> {
    let gates = experts(&gradient_model());
    let [a, b, c] = &gates;
    for (i, expert) in gates.iter().enumerate() {
        let mut p = vec![0.; 12];
        for head in p.chunks_exact_mut(6) {
            head[2 * i] = 0.1;
        }
        let gate = a.blend(b, c, p)?;
        let before = gate.paired_loss_gradients(&X, [2, 5], 0.5)?;
        let hard = gate.forward_top1(&X, [2, 5], false)?;
        assert!(hard.weights.chunks_exact(3).all(|w| w[i] == 1.));
        close(
            hard.logits.data(),
            expert.forward(&X, [2, 5], false)?.logits.data(),
        );
        assert!(gate
            .forward(&X, [2, 5], false)?
            .weights
            .iter()
            .all(|&x| x > 0. && x < 1.));
        let after = gate.paired_loss_gradients(&X, [2, 5], 0.5)?;
        assert_eq!(before.gradients(), after.gradients());
    }
    let tied = a.blend(b, c, [0., 0., 0., 0., -1., 0.].repeat(2))?;
    let soft = tied.forward(&X, [2, 5], true)?;
    let hard = tied.forward_top1(&X, [2, 5], true)?;
    assert_eq!(hard.weights, soft.weights);
    assert_eq!(hard.logits.data(), soft.logits.data());
    Ok(())
}

#[test]
fn margin_blends_are_causal_and_keep_the_same_mode_through_cache_forks() -> CausalLmResult<()> {
    for bad in [0., f64::NAN, -1., 1.01] {
        assert!(QueryBlendMode::key_margin(bad).is_err());
    }
    let mode = QueryBlendMode::key_margin(0.5)?;
    for lag in [0, 1] {
        let m = if lag == 0 {
            gradient_model()
        } else {
            gradient_model().with_key_lag(CausalLmKeyLag { layer: 0, lag })?
        };
        let [a, b, c] = experts(&m);
        let base = a.blend(&b, &c, P.to_vec())?;
        let slopes = [2., -3., 1., -1., 2., -2.];
        let dual = base.with_key_residual(&slopes, false)?;
        for gate in [
            base.clone(),
            base.with_key_tilt(),
            dual.clone(),
            base.with_key_residual(&slopes, true)?,
            dual.with_quadratic_residual(&slopes, false)?,
            dual.with_quadratic_residual(&slopes, true)?,
        ] {
            let before = gate.checkpoint()?;
            let budget = gate.prefill(IDS.to_vec(), 4096)?.cache_values();
            assert!(gate
                .prefill_with_mode(IDS.to_vec(), budget - 1, mode)
                .is_err());
            let full = gate.forward_with_mode(&IDS, [1, 6], false, mode)?;
            let root = gate.prefill_with_mode(IDS[..2].to_vec(), budget, mode)?;
            let mut step = root.clone();
            for i in 2..6 {
                step = step.with_suffix(&IDS[i..=i])?;
                let fork = root.with_suffix(&IDS[2..=i])?;
                assert_eq!(fork.last_weights(), step.last_weights());
                close(
                    step.logit_values(),
                    &full.logits.data()[i * 11..(i + 1) * 11],
                );
                close(fork.logit_values(), step.logit_values());
                for h in 0..2 {
                    let offset = h * 18 + i * 3;
                    assert_eq!(
                        &step.last_weights()[h * 3..h * 3 + 3],
                        &full.weights[offset..offset + 3]
                    );
                }
            }
            assert_eq!(root.token_ids(), &IDS[..2]);
            assert_eq!(step.cache_values(), budget);
            assert_eq!(before, gate.checkpoint()?);
        }
        let tied = a.blend(&b, &c, vec![0.; 12])?;
        let read = tied.forward_with_mode(&X, [2, 5], false, mode)?;
        let soft = tied.forward(&X, [2, 5], false)?;
        assert_eq!(read.weights, soft.weights);
        assert_eq!(read.logits.data(), soft.logits.data());
    }
    Ok(())
}

#[test]
fn top1_survives_cached_forks_and_obeys_the_same_budget() -> CausalLmResult<()> {
    for lag in [0, 1] {
        let m = gradient_model();
        let m = if lag == 0 {
            m
        } else {
            m.with_key_lag(CausalLmKeyLag { layer: 0, lag })?
        };
        let [a, b, c] = experts(&m);
        let base = a.blend(&b, &c, P.to_vec())?;
        let slopes = [2., -3., 1., -1., 2., -2.];
        for gate in [
            base.clone(),
            base.with_key_tilt(),
            base.with_key_residual(&slopes, false)?,
            base.with_key_residual(&slopes, true)?,
            base.with_key_residual(&slopes, false)?
                .with_quadratic_residual(&slopes, false)?,
            base.with_key_residual(&slopes, false)?
                .with_quadratic_residual(&slopes, true)?,
        ] {
            let (raw, pin) = gate.checkpoint()?;
            let gate = m.restore_query_blend(&raw, &pin)?;
            let budget = gate.prefill(IDS.to_vec(), 4096)?.cache_values();
            assert!(gate.prefill_top1(IDS.to_vec(), budget - 1).is_err());
            let full = gate.forward_top1(&IDS, [1, 6], false)?;
            let soft = gate.forward(&IDS, [1, 6], false)?;
            for (w, original) in full
                .weights
                .chunks_exact(3)
                .zip(soft.weights.chunks_exact(3))
            {
                let max = original.iter().copied().fold(0., f32::max);
                let winners: Vec<_> = (0..3).filter(|&j| original[j] == max).collect();
                if let [j] = winners.as_slice() {
                    assert_eq!(w[*j], 1.);
                } else {
                    assert_eq!(w, original);
                }
            }
            let root = gate.prefill_top1(IDS[..2].to_vec(), budget)?;
            let mut step = root.clone();
            for i in 2..6 {
                step = step.with_suffix(&IDS[i..=i])?;
                let chunk = root.with_suffix(&IDS[2..=i])?;
                close(
                    step.logit_values(),
                    &full.logits.data()[i * 11..(i + 1) * 11],
                );
                close(chunk.logit_values(), step.logit_values());
                assert_eq!(chunk.last_weights(), step.last_weights());
                for h in 0..2 {
                    let offset = h * 18 + i * 3;
                    assert_eq!(
                        &step.last_weights()[h * 3..h * 3 + 3],
                        &full.weights[offset..offset + 3]
                    );
                }
            }
            assert_eq!(root.token_ids(), &IDS[..2]);
            assert_eq!(step.cache_values(), budget);
            assert!(step.with_suffix(&[0]).is_err());
            assert_eq!(gate.checkpoint()?, (raw, pin));
        }
    }
    Ok(())
}

#[test]
fn blend_extremes_recover_each_expert_and_suffixes_are_causal() -> CausalLmResult<()> {
    let gates = experts(&gradient_model());
    let [a, b, c] = &gates;
    for (i, expert) in gates.iter().enumerate() {
        let mut p = vec![0.; 12];
        for h in p.chunks_exact_mut(6) {
            h[i * 2] = 200.;
        }
        let read = a.blend(b, c, p)?.forward(&IDS, [1, 6], false)?;
        assert!(read.weights.chunks_exact(3).all(|row| row[i] == 1.));
        close(
            read.logits.data(),
            expert.forward(&IDS, [1, 6], false)?.logits.data(),
        );
    }
    let mix = a.blend(b, c, P.to_vec())?;
    let full = mix.forward(&IDS, [1, 6], false)?;
    let short = mix.forward(&IDS[..2], [1, 2], false)?;
    close(&full.logits.data()[..22], short.logits.data());
    let all = mix.prefill(IDS.to_vec(), 4096)?;
    let budget = all.cache_values();
    assert!(mix.prefill_count(6, budget - 1).is_err());
    let root = mix.prefill(IDS[..2].to_vec(), budget)?;
    let joined = root.with_suffix(&IDS[2..5])?.with_suffix(&IDS[5..])?;
    assert_eq!(root.token_ids(), &IDS[..2]);
    assert_eq!(joined.cache_values(), budget);
    assert!(joined.with_suffix(&[0]).is_err());
    close(joined.logit_values(), &full.logits.data()[55..]);
    close(joined.last_weights(), all.last_weights());
    for h in 0..2 {
        close(
            &short.weights[h * 6..h * 6 + 6],
            &full.weights[h * 18..h * 18 + 6],
        );
        close(
            &joined.last_weights()[h * 3..h * 3 + 3],
            &full.weights[h * 18 + 15..h * 18 + 18],
        );
    }
    Ok(())
}

#[test]
fn key_tilt_cache_charges_only_the_source_radii_and_branches_causally() -> CausalLmResult<()> {
    for lag in [0, 1] {
        let m = gradient_model();
        let m = if lag == 0 {
            m
        } else {
            m.with_key_lag(CausalLmKeyLag { layer: 0, lag })?
        };
        let [a, b, c] = experts(&m);
        let base = a.blend(&b, &c, P.to_vec())?;
        let mix = base.with_key_tilt();
        let (legacy, pin) = base.checkpoint()?;
        let (raw, id) = mix.checkpoint()?;
        assert!(legacy.starts_with(b"STQBLD01") && raw.starts_with(b"STQBLD02"));
        assert_eq!(&raw[8..], &legacy[8..]);
        assert!(!base.uses_key_tilt());
        assert!(m.restore_query_blend(&raw, &pin).is_err());
        let mix = m.restore_query_blend(&raw, &id)?;
        assert!(mix.uses_key_tilt());
        assert_eq!(mix.checkpoint()?, (raw, id));
        let budget = base.prefill(IDS.to_vec(), 4096)?.cache_values() + IDS.len() * 2;
        assert!(mix.prefill_count(6, budget - 1).is_err());
        let all = mix.prefill(IDS.to_vec(), budget)?;
        assert_eq!(all.cache_values(), budget);
        let root = mix.prefill(IDS[..1].to_vec(), budget)?;
        let mut step = root.clone();
        let full = mix.forward(&IDS, [1, 6], false)?;
        for i in 1..6 {
            step = step.with_suffix(&IDS[i..=i])?;
            let chunk = root.with_suffix(&IDS[1..=i])?;
            close(
                step.logit_values(),
                &full.logits.data()[i * 11..(i + 1) * 11],
            );
            close(chunk.last_weights(), step.last_weights());
            for h in 0..2 {
                let offset = h * 18 + i * 3;
                close(
                    &step.last_weights()[h * 3..h * 3 + 3],
                    &full.weights[offset..offset + 3],
                );
            }
        }
        assert_eq!(root.token_ids(), &IDS[..1]);
        assert_eq!(step.cache_values(), budget);
        assert!(step.with_suffix(&[0]).is_err());
    }
    Ok(())
}

#[test]
fn key_residual_preserves_radial_origin_and_roundtrips_with_cache() -> CausalLmResult<()> {
    let m = gradient_model();
    let [a, b, c] = experts(&m);
    let radial = a.blend(&b, &c, P.to_vec())?;
    let original = radial.forward(&IDS, [1, 6], false)?;
    assert_eq!(radial.key_residual_count()?, 6);
    assert_eq!(radial.feature_kind(), "radial");
    assert_eq!(radial.with_key_tilt().feature_kind(), "key_tilt");
    assert!(radial.with_key_tilt().key_residual_count().is_err());
    assert!(radial.with_key_residual(&[1.; 5], false).is_err());
    assert!(radial.with_key_residual(&[f32::NAN; 6], false).is_err());
    let mut previous = None;
    for (magnitude, kind, magic) in [
        (false, "radial_key_tilt", b"STQBLD03"),
        (true, "radial_key_magnitude", b"STQBLD04"),
    ] {
        let zero = radial.with_key_residual(&[0.; 6], magnitude)?;
        let origin = zero.forward(&IDS, [1, 6], false)?;
        assert_eq!(origin.weights, original.weights);
        assert_eq!(origin.logits.data(), original.logits.data());
        assert!(zero.calibration_input_count([8, 5], 0.5).is_err());
        assert!(zero.with_key_residual(&[1.; 6], magnitude).is_err());
        let mix = radial.with_key_residual(&[2., -3., 1., -1., 2., -2.], magnitude)?;
        let (raw, id) = mix.checkpoint()?;
        assert!(raw.starts_with(magic));
        let restored = m.restore_query_blend(&raw, &id)?;
        assert_eq!(restored.feature_kind(), kind);
        assert_eq!(restored.with_key_tilt().checkpoint()?, (raw.clone(), id));
        let mut bad = raw;
        bad[..8].copy_from_slice(b"STQBLD02");
        assert!(m
            .restore_query_blend(&bad, &format!("sha256:{:x}", Sha256::digest(&bad)))
            .is_err());
        let update = |s: &QueryGeometryBlend| {
            s.paired_loss_gradients(&X, [2, 5], 0.5)?
                .step_at_distance(0.125, false)?
                .checkpoint()
        };
        assert_eq!(update(&mix)?, update(&restored)?);
        let full = restored.forward(&IDS, [1, 6], true)?;
        assert_ne!(full.weights, original.weights);
        if let Some(weights) = previous {
            assert_ne!(full.weights, weights);
        }
        let budget = radial
            .with_key_tilt()
            .prefill(IDS.to_vec(), 4096)?
            .cache_values()
            + 6;
        assert!(restored.prefill_count(6, budget - 1).is_err());
        let tail = restored
            .prefill(IDS[..2].to_vec(), budget)?
            .with_suffix(&IDS[2..5])?
            .with_suffix(&IDS[5..])?;
        assert_eq!(tail.cache_values(), budget);
        close(tail.logit_values(), full.logits.data());
        for h in 0..2 {
            close(
                &tail.last_weights()[h * 3..h * 3 + 3],
                &full.weights[h * 18 + 15..h * 18 + 18],
            );
        }
        previous = Some(full.weights);
    }
    Ok(())
}

#[test]
fn blend_rejects_mixed_owners_and_replays_the_next_step_exactly() -> CausalLmResult<()> {
    let m = gradient_model();
    let [a, b, c] = experts(&m);
    let changed = a.qkv_loss_gradients(&X, [2, 5], None)?.sgd_joint(0., 0.5)?;
    assert_ne!(a.qkv_weights()?, changed.qkv_weights()?);
    for invalid in [
        changed,
        experts(&load())[1].clone(),
        m.query_geometry(cfg(1), PARAMS.to_vec())?,
    ] {
        assert!(a.blend(&b, &invalid, P.to_vec()).is_err());
    }
    assert!(a.blend(&b, &c, vec![0.; 11]).is_err());
    assert!(a.blend(&b, &c, vec![f32::NAN; 12]).is_err());
    let blend = a.blend(&b, &c, P.to_vec())?;
    let (bytes, id) = blend.checkpoint()?;
    assert!(m.restore_query_geometry(&bytes, &id).is_err());
    assert!(load().restore_query_blend(&bytes, &id).is_err());
    let restored = m.restore_query_blend(&bytes, &id)?;
    assert_eq!(restored.checkpoint()?, (bytes.clone(), id.clone()));
    let update = |x: &QueryGeometryBlend| {
        x.loss_gradients(&X, [2, 5], None)?
            .step_at_distance(0.1, false)?
            .checkpoint()
    };
    assert_eq!(update(&restored)?, update(&blend)?);
    for i in [0, 8, 12, 16, 20, bytes.len() - 4] {
        let mut bad = bytes.clone();
        bad[i..i + 4].fill(0xff);
        assert!(m.restore_query_blend(&bad, &id).is_err());
        assert!(m
            .restore_query_blend(&bad, &format!("sha256:{:x}", Sha256::digest(&bad)))
            .is_err());
    }
    Ok(())
}
