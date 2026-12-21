// SPDX-License-Identifier: AGPL-3.0-or-later
use super::*;

#[test]
fn both_quadratic_bases_match_two_head_decoder_finite_differences() -> CausalLmResult<()> {
    for square in [false, true] {
        check_gradients(true, Some(false), Some(square))?;
    }
    Ok(())
}

#[test]
fn quadratic_branch_preserves_signed_parent_and_resumes_with_cache() -> CausalLmResult<()> {
    let m = gradient_model();
    let [a, b, c] = experts(&m);
    let base = a.blend(&b, &c, P.to_vec())?;
    let key = [2., -3., 1., -1., 2., -2.];
    let dual = base.with_key_residual(&key, false)?;
    for invalid in [
        &base,
        &base.with_key_tilt(),
        &base.with_key_residual(&key, true)?,
    ] {
        assert!(invalid.quadratic_residual_count().is_err());
    }
    assert!(dual.without_quadratic_residual().is_err());
    assert!(dual
        .paired_loss_gradients(&X, [2, 5], 0.5)?
        .step_quadratic_residual_at_distance(0.)
        .is_err());
    assert_eq!(dual.quadratic_residual_count()?, 6);
    assert!(dual.with_quadratic_residual(&[1.; 5], false).is_err());
    assert!(dual
        .with_quadratic_residual(&[f32::INFINITY; 6], false)
        .is_err());
    let parent = dual.forward(&IDS, [1, 6], true)?;
    let radial = base.calibrate_pairs(&X.repeat(4), [8, 5], 0.5)?;
    let tilt = base
        .with_key_tilt()
        .calibrate_pairs(&X.repeat(4), [8, 5], 0.5)?;
    for (square, kind, tag) in [
        (false, "radial_key_interaction", b"STQBLD05"),
        (true, "radial_key_radius_squared", b"STQBLD06"),
    ] {
        let start = dual.with_quadratic_residual(&[0.; 6], square)?;
        assert!(start.with_quadratic_residual(&key, square).is_err());
        assert!(start.without_key_residual().is_err());
        assert!(start.calibration_input_count([8, 5], 0.5).is_err());
        let unchanged = start.forward(&IDS, [1, 6], true)?;
        assert_eq!(unchanged.weights, parent.weights);
        assert_eq!(unchanged.logits.data(), parent.logits.data());
        let loss = start.paired_loss_gradients(&X, [2, 5], 0.5)?;
        assert_eq!(loss.feature_mean_squares().len(), 6);
        for h in 0..2 {
            let expected = [h, h + 2].map(|i| {
                let r = radial.features()[i];
                let t = tilt.features()[i];
                f64::from(if square { r * r } else { r * t }).powi(2)
            });
            assert_eq!(
                loss.feature_mean_squares()[3 * h + 2],
                (expected[0] + expected[1]) / 2.
            );
        }
        let plain = loss.step_at_distance(0.125, false)?;
        let balanced = loss.step_slope_rms_at_distance(0.125, 1. / 256.)?;
        for h in 0..2 {
            let norm = |gate: &QueryGeometryBlend| -> f64 {
                (12 * h..12 * h + 12)
                    .filter(|i| i % 4 != 0)
                    .map(|i| {
                        (f64::from(gate.parameters()[i]) - f64::from(start.parameters()[i])).powi(2)
                    })
                    .sum()
            };
            assert!((norm(&plain) - norm(&balanced)).abs() < 1e-6);
            for j in (12 * h..12 * h + 12).step_by(4) {
                assert_eq!(plain.parameters()[j], balanced.parameters()[j]);
            }
        }
        assert!(loss.step_key_residual_at_distance(0.125).is_err());
        let next = loss.step_quadratic_residual_at_distance(0.125)?;
        let distance = next
            .parameters()
            .iter()
            .skip(3)
            .step_by(4)
            .map(|&v| f64::from(v).powi(2))
            .sum::<f64>()
            .sqrt();
        assert!((distance - 0.125).abs() < 1e-6);
        let (raw, id) = next.checkpoint()?;
        assert!(raw.starts_with(tag));
        let restored = m.restore_query_blend(&raw, &id)?;
        assert_eq!(restored.feature_kind(), kind);
        assert_eq!(
            restored.without_quadratic_residual()?.checkpoint()?,
            dual.checkpoint()?
        );
        let step = |g: &QueryGeometryBlend| {
            g.paired_loss_gradients(&X, [2, 5], 0.5)?
                .step_quadratic_residual_at_distance(0.125)?
                .checkpoint()
        };
        assert_eq!(step(&next)?, step(&restored)?);
        let budget = restored.prefill(IDS.to_vec(), 4096)?.cache_values();
        let cache = restored
            .prefill(IDS[..2].to_vec(), budget)?
            .with_suffix(&IDS[2..])?;
        let read = next.forward(&IDS, [1, 6], true)?;
        close(cache.logit_values(), read.logits.data());
        for h in 0..2 {
            close(
                &cache.last_weights()[3 * h..3 * h + 3],
                &read.weights[h * 18 + 15..h * 18 + 18],
            );
        }
        let mut bad = raw;
        bad[..8].copy_from_slice(b"STQBLD03");
        assert!(m
            .restore_query_blend(&bad, &format!("sha256:{:x}", Sha256::digest(&bad)))
            .is_err());
    }
    Ok(())
}
