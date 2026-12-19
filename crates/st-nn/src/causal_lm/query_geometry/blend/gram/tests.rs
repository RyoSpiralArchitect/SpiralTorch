// SPDX-License-Identifier: AGPL-3.0-or-later
use super::*;

const DAMP: f64 = 1. / 256.;

// Check the normal equations from the *stored* displacement without
// sharing the production factorization or its normalization.
fn check_step(gate: &QueryGeometryBlend, loss: &QueryGeometryBlendLoss) -> CausalLmResult<()> {
    let n = gate.parameters().len() / 6;
    let grams = loss.feature_gram();
    assert_eq!(grams.len(), 2 * n * n);
    let next = loss.step_gram_at_distance(0.125, DAMP)?;
    let delta: Vec<_> = gate
        .parameters()
        .iter()
        .zip(next.parameters())
        .map(|(&x, &y)| f64::from(x) - f64::from(y))
        .collect();
    let mut mapped = Vec::new();
    for (h, block) in grams.chunks_exact(n * n).enumerate() {
        for expert in delta[h * 3 * n..(h + 1) * 3 * n].chunks_exact(n) {
            for (j, row) in block.chunks_exact(n).enumerate() {
                let v = row.iter().zip(expert).map(|(x, y)| x * y).sum::<f64>() + DAMP * expert[j];
                mapped.push(v);
            }
        }
    }
    let norm = |a: &[f64]| a.iter().map(|x| x * x).sum::<f64>().sqrt();
    let raw: Vec<_> = loss.gradients().iter().copied().map(f64::from).collect();
    let scale = norm(&mapped) / norm(&raw);
    assert!(scale > 0. && scale.is_finite());
    assert!((norm(&delta) - 0.125).abs() < 2e-7);
    for (x, y) in mapped.iter().zip(raw) {
        assert!((x - scale * y).abs() < 4e-7);
    }
    assert_eq!(
        gate.checkpoint()?,
        loss.step_gram_at_distance(0., DAMP)?.checkpoint()?
    );
    Ok(())
}

#[test]
fn supervised_gram_and_steps_match_both_heads_and_all_modes() -> CausalLmResult<()> {
    let m = gradient_model().with_key_lag(CausalLmKeyLag { layer: 0, lag: 1 })?;
    let [a, b, c] = experts(&m);
    let base = a.blend(&b, &c, P.to_vec())?;
    let slopes = [0.1, -0.2, 0.3, -0.2, 0.7, -0.1];
    let signed = base.with_key_residual(&slopes, false)?;
    let windows = X.repeat(4);
    let radius = base.calibrate_pairs(&windows, [8, 5], 0.5)?;
    let tilt = base
        .with_key_tilt()
        .calibrate_pairs(&windows, [8, 5], 0.5)?;
    for gate in [
        base.clone(),
        base.with_key_tilt(),
        signed.clone(),
        base.with_key_residual(&slopes, true)?,
        signed.with_quadratic_residual(&slopes, false)?,
        signed.with_quadratic_residual(&slopes, true)?,
    ] {
        let n = gate.parameters().len() / 6;
        let paired = gate.paired_loss_gradients(&X, [2, 5], 0.5)?;
        let teacher = gate.expert_contrast_gradients(&windows, [8, 5], 0.5, 0.5)?;
        let labels = [-100, -100, -100, -100, 6, -100, -100, -100, -100, 7];
        let ordinary = gate.loss_gradients(&X, [2, 5], Some(&labels))?;
        assert_eq!(ordinary.feature_gram(), paired.feature_gram());
        for h in 0..2 {
            let mut expected = vec![0.; n * n];
            for index in [h, h + 2] {
                let r = radius.features()[index];
                let t = tilt.features()[index];
                let x = match gate.feature_kind() {
                    "radial" => vec![1., r],
                    "key_tilt" => vec![1., t],
                    "radial_key_tilt" => vec![1., r, t],
                    "radial_key_magnitude" => vec![1., r, t.abs()],
                    "radial_key_interaction" => vec![1., r, t, r * t],
                    "radial_key_radius_squared" => vec![1., r, t, r * r],
                    other => panic!("unexpected basis {other}"),
                };
                for i in 0..n {
                    for j in 0..n {
                        expected[i * n + j] += f64::from(x[i]) * f64::from(x[j]) / 2.;
                    }
                }
            }
            assert_eq!(&paired.feature_gram()[h * n * n..(h + 1) * n * n], expected);
            for (i, &v) in expected.iter().enumerate() {
                assert!((teacher.feature_gram()[h * n * n + i] - v).abs() < 1e-14);
            }
            for i in 1..n {
                assert_eq!(
                    paired.feature_mean_squares()[h * (n - 1) + i - 1],
                    expected[i * n + i]
                );
            }
        }
        check_step(&gate, &paired)?;
        check_step(&gate, &ordinary)?;
        check_step(&gate, &teacher)?;
        let (bytes, id) = gate.checkpoint()?;
        let restored = m.restore_query_blend(&bytes, &id)?;
        let replay = restored.paired_loss_gradients(&X, [2, 5], 0.5)?;
        assert_eq!(
            replay.step_gram_at_distance(0.125, DAMP)?.checkpoint()?,
            paired.step_gram_at_distance(0.125, DAMP)?.checkpoint()?
        );
    }
    Ok(())
}

#[test]
fn single_supervised_query_is_rank_one_and_flat_teaching_cannot_step() -> CausalLmResult<()> {
    let m = gradient_model();
    let [a, b, c] = experts(&m);
    let gate = a
        .blend(&b, &c, P.to_vec())?
        .with_key_residual(&[0.; 6], false)?
        .with_quadratic_residual(&[0.; 6], false)?;
    let loss = gate.loss_gradients(
        &X,
        [2, 5],
        Some(&[-100, -100, -100, -100, 6, -100, -100, -100, -100, -100]),
    )?;
    for block in loss.feature_gram().chunks_exact(16) {
        assert_eq!(block[0], 1.);
        for i in 0..4 {
            for j in 0..4 {
                assert_eq!(block[4 * i + j], block[i] * block[j]);
            }
        }
    }
    check_step(&gate, &loss)?;
    for bad in [0., -1., 1e-12, f64::INFINITY, f64::NAN, f64::MAX] {
        assert!(loss.step_gram_at_distance(0., bad).is_err());
    }
    for bad in [f64::NAN, -1., f64::INFINITY] {
        assert!(loss.step_gram_at_distance(bad, DAMP).is_err());
    }
    for damping in [f64::from(f32::EPSILON), f64::from(f32::MAX)] {
        assert_eq!(
            loss.step_gram_at_distance(0., damping)?.checkpoint()?,
            gate.checkpoint()?
        );
    }
    let flat = gate.expert_contrast_gradients(&X.repeat(2), [4, 5], 0.5, 1.)?;
    assert!(flat.step_gram_at_distance(0.125, DAMP).is_err());
    assert_eq!(
        flat.step_gram_at_distance(0., DAMP)?.checkpoint()?,
        gate.checkpoint()?
    );
    Ok(())
}
