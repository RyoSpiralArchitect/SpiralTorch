// SPDX-License-Identifier: AGPL-3.0-or-later
use super::*;

const MATCHED: [usize; 20] = [2, 4, 1, 8, 6, 1, 5, 2, 3, 7, 2, 1, 4, 8, 6, 1, 2, 5, 3, 7];

#[test]
fn contrast_cancels_the_shared_intercept_and_radius_before_normalization() -> CausalLmResult<()> {
    let m = gradient_model();
    let [a, b, c] = experts(&m);
    let base = a.blend(&b, &c, P.to_vec())?;
    let radial = base.expert_contrast_gradients(&MATCHED, [4, 5], 0.5, 1.)?;
    assert!(radial.gradients().iter().all(|&x| x == 0.));
    assert!(radial.step_at_distance(0.125, false).is_err());
    let dual = base.with_key_residual(&[1., 2., 3., -2., 1., 0.], false)?;
    let loss = dual.expert_contrast_gradients(&MATCHED, [4, 5], 0.5, 1.)?;
    assert!(loss
        .gradients()
        .iter()
        .enumerate()
        .all(|(i, &g)| i % 3 == 2 || g == 0.));
    assert!(loss.gradients().iter().any(|&g| g.abs() > 1e-10));
    let next = loss.step_at_distance(0.125, false)?;
    assert_eq!(
        next.without_key_residual()?.checkpoint()?,
        base.checkpoint()?
    );
    let duplicate = dual.expert_contrast_gradients(&X.repeat(2), [4, 5], 0.5, 1.)?;
    assert_eq!(duplicate.loss, 0.);
    assert!(duplicate.gradients().iter().all(|&x| x == 0.));
    assert!(duplicate.step_at_distance(0.125, false).is_err());
    assert!(dual
        .paired_loss_gradients(&MATCHED, [4, 5], 0.5)?
        .expert_pair_risks()
        .is_none());
    Ok(())
}

#[test]
fn expert_targets_match_the_actual_reads_and_the_selector_derivative() -> CausalLmResult<()> {
    check_expert_targets(None)
}

#[test]
fn log_risk_matches_read_odds_and_finite_differences_in_all_six_bases() -> CausalLmResult<()> {
    check_expert_targets(Some(1. / 256.))
}

fn check_expert_targets(risk_offset: Option<f64>) -> CausalLmResult<()> {
    let fit_rows = |gate: &QueryGeometryBlend, rows: &[usize]| {
        let shape = [rows.len() / 5, 5];
        match risk_offset {
            None => gate.expert_contrast_gradients(rows, shape, 0.5, 0.4),
            Some(eps) => gate.expert_log_risk_gradients(rows, shape, 0.5, 0.4, eps),
        }
    };
    let m = gradient_model();
    let [a, b, c] = experts(&m);
    let mut ids = MATCHED;
    ids[13] = 5;
    ids[18] = 8;
    let inputs: Vec<_> = ids.chunks_exact(5).flat_map(|x| &x[..4]).copied().collect();
    let mut risks = vec![0.; 6];
    for (i, pair) in ids.chunks_exact(10).enumerate() {
        for (k, gate) in [&a, &b, &c].into_iter().enumerate() {
            risks[3 * i + k] = f64::from(gate.paired_loss_gradients(pair, [2, 5], 0.5)?.loss);
        }
    }
    for kind in 0..6 {
        let bind = |p: &[f32]| -> CausalLmResult<_> {
            let base = a.blend(&b, &c, p[..12].to_vec())?;
            match kind {
                0 => Ok(base),
                1 => Ok(base.with_key_tilt()),
                2 | 3 => base.with_key_residual(&p[12..], kind == 3),
                _ => base
                    .with_key_residual(&p[12..18], false)?
                    .with_quadratic_residual(&p[18..], kind == 5),
            }
        };
        let mut p = P.to_vec();
        if kind >= 2 {
            p.extend_from_slice(&[0.2, -0.5, 0.3, 0.1, 0.6, -0.25]);
        }
        if kind >= 4 {
            p.extend_from_slice(&[-0.4, 0.2, 0.15, 0.05, 0.7, -0.6]);
        }
        let gate = bind(&p)?;
        let fit = fit_rows(&gate, &ids)?;
        let costs = fit.expert_pair_risks().unwrap();
        assert_eq!(fit.target_tokens, 4);
        for (x, y) in costs.iter().zip(&risks) {
            assert!((x - y).abs() < 2e-6);
        }
        let w = gate.forward(&inputs, [4, 4], true)?.weights;
        let mut expected = 0.;
        for h in 0..2 {
            for cue in 0..2 {
                for (i, j) in [(0, 1), (0, 2), (1, 2)] {
                    let [u, v] = [0, 1].map(|group| {
                        let offset = ((2 * group + cue) * 2 + h) * 12 + 9;
                        let odds = (f64::from(w[offset + i]) / f64::from(w[offset + j])).ln();
                        let (a, b) = (costs[3 * group + i], costs[3 * group + j]);
                        odds + match risk_offset {
                            Some(eps) => ((a + eps) / (b + eps)).ln(),
                            None => a - b,
                        }
                    });
                    expected += (0.6 * (u * u + v * v) * 0.5 + 0.4 * (u - v).powi(2)) / 24.;
                }
            }
        }
        assert!((expected - f64::from(fit.loss)).abs() < 2e-6);
        for i in 0..p.len() {
            let mut plus = p.clone();
            let mut minus = p.clone();
            plus[i] += 0.01;
            minus[i] -= 0.01;
            let value = |p: &[f32]| -> CausalLmResult<_> { Ok(fit_rows(&bind(p)?, &ids)?.loss) };
            let numeric = (value(&plus)? - value(&minus)?) / (plus[i] - minus[i]);
            let stride = p.len() / 6;
            let j = if i < 12 {
                i / 2 * stride + i % 2
            } else {
                i % 6 * stride + i / 6
            };
            assert!(
                (fit.gradients()[j] - numeric).abs() < 2e-5,
                "kind={kind}, i={i}"
            );
        }
        let mut swapped = ids;
        swapped.rotate_left(10);
        let swapped = fit_rows(&gate, &swapped)?;
        assert_eq!(fit.loss, swapped.loss);
        close(fit.gradients(), swapped.gradients());
        let doubled = fit_rows(&gate, &ids.repeat(2))?;
        assert_eq!(fit.loss, doubled.loss);
        close(fit.gradients(), doubled.gradients());
    }
    Ok(())
}

#[test]
fn reject_invalid_expert_blocks_and_controls() -> CausalLmResult<()> {
    let [a, b, c] = experts(&gradient_model());
    let gate = a.blend(&b, &c, P.to_vec())?;
    assert_eq!(gate.expert_contrast_input_count([4, 5], 0., 1.)?, 20);
    for bad in [
        0.,
        -1.,
        f64::NAN,
        f64::INFINITY,
        f64::MIN_POSITIVE,
        f64::MAX,
    ] {
        assert!(gate
            .expert_log_risk_gradients(&MATCHED, [4, 5], 0.5, 0., bad)
            .is_err());
    }
    let duplicate = gate.expert_log_risk_gradients(&X.repeat(2), [4, 5], 0.5, 1., 1.)?;
    assert_eq!(duplicate.loss, 0.);
    assert!(duplicate.gradients().iter().all(|&x| x == 0.));
    for shape in [[0, 5], [2, 5], [6, 5], [4, 1], [4, usize::MAX], [4100, 2]] {
        assert!(gate.expert_contrast_input_count(shape, 0., 0.).is_err());
    }
    for bad in [f64::NAN, -1., 1.01, f64::INFINITY] {
        assert!(gate.expert_contrast_input_count([4, 5], bad, 0.).is_err());
        assert!(gate.expert_contrast_input_count([4, 5], 0., bad).is_err());
    }
    for i in [3, 4, 9, 14, 19] {
        let mut bad = MATCHED;
        bad[i] = if i == 3 { usize::MAX } else { 0 };
        assert!(gate
            .expert_contrast_gradients(&bad, [4, 5], 0.5, 0.)
            .is_err());
        assert!(gate
            .expert_log_risk_gradients(&bad, [4, 5], 0.5, 0., 1.)
            .is_err());
    }
    let mut same = MATCHED;
    same[9] = same[4];
    same[19] = same[14];
    assert!(gate
        .expert_contrast_gradients(&same, [4, 5], 0., 0.5)
        .is_err());
    assert!(gate
        .expert_contrast_gradients(&MATCHED[..19], [4, 5], 0., 1.)
        .is_err());
    Ok(())
}
