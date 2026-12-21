// SPDX-License-Identifier: AGPL-3.0-or-later
use super::*;

#[test]
fn direction_fit_reset_cache_and_checkpoint() -> CausalLmResult<()> {
    let m = gradient_model();
    let [a, b, c] = experts(&m);
    let radial = a.blend(&b, &c, P.to_vec())?;
    let windows: Vec<_> = (0..4)
        .flat_map(|i| {
            let mut pair = X;
            pair[3] = i;
            pair[8] = i + 1;
            pair
        })
        .collect();
    let fitted = radial.fit_query_directions(&windows, [8, 5], 0.5)?;
    assert_eq!(fitted.parameters(), [0.; 12]);
    let directions = fitted.query_directions().unwrap();
    assert_eq!(directions.len(), 4);
    assert_eq!(fitted.feature_kind(), "query_directions");
    assert!(fitted.query_axis().is_none() && !fitted.uses_key_tilt());
    assert!(radial
        .fit_query_directions(&X.repeat(4), [8, 5], 0.5)
        .is_err());
    assert!(radial.fit_query_directions(&X, [2, 5], 0.5).is_err());
    assert!(radial
        .with_key_residual(&[0.; 6], false)?
        .with_query_directions(directions)
        .is_err());
    let trained = fitted
        .paired_loss_gradients(&X, [2, 5], 0.5)?
        .step_at_distance(0.125, false)?;
    assert_eq!(trained.query_directions(), Some(directions));
    let (bytes, pin) = trained.checkpoint()?;
    assert!(bytes.starts_with(b"STQBLD08"));
    let restored = m.restore_query_blend(&bytes, &pin)?;
    assert_eq!(restored.checkpoint()?, (bytes.clone(), pin));
    for mut bad in [bytes[..35].to_vec(), bytes.clone()] {
        if bad.len() == bytes.len() {
            bad[20..24].copy_from_slice(&f32::NAN.to_le_bytes());
        }
        let pin = format!("sha256:{:x}", Sha256::digest(&bad));
        assert!(m.restore_query_blend(&bad, &pin).is_err());
    }
    let words = radial.prefill(IDS.to_vec(), 4096)?.cache_values() + 4;
    assert!(restored.prefill(IDS.to_vec(), words - 1).is_err());
    let cache = restored
        .prefill(IDS[..2].to_vec(), words)?
        .with_suffix(&IDS[2..])?;
    assert_eq!(cache.cache_values(), words);
    close(
        cache.logit_values(),
        trained.forward(&IDS, [1, 6], true)?.logits.data(),
    );
    Ok(())
}

#[test]
fn directions_dispatch_per_head_in_loss_and_calibration() -> CausalLmResult<()> {
    let m = gradient_model();
    let [a, b, c] = experts(&m);
    let radial = a.blend(&b, &c, P.to_vec())?;
    for v in [
        &[0.; 3][..],
        &[0.; 4],
        &[1., 0., 1., 1.],
        &[0., 0., 1., f32::NAN],
    ] {
        assert!(radial.with_query_directions(v).is_err());
    }
    let one = radial.with_query_directions(&[1., 0., 1., 0.])?;
    let axis = radial.with_query_axis(0)?;
    assert_eq!(
        one.paired_loss_gradients(&X, [2, 5], 0.5)?.gradients(),
        axis.paired_loss_gradients(&X, [2, 5], 0.5)?.gradients()
    );
    let probe = a
        .blend(&b, &c, [0., 1., 0., 0., 0., 0.].repeat(2))?
        .with_query_directions(&[0.6, 0.8, -0.8, 0.6])?;
    let fit = probe.calibrate_pairs(&X.repeat(4), [8, 5], 0.5)?;
    assert_eq!(
        fit.selector(true).query_directions(),
        probe.query_directions()
    );
    let xs = axis.calibrate_pairs(&X.repeat(4), [8, 5], 0.5)?;
    let ys = radial
        .with_query_axis(1)?
        .calibrate_pairs(&X.repeat(4), [8, 5], 0.5)?;
    for (i, &v) in fit.features().iter().enumerate() {
        let (x, y) = (xs.features()[i], ys.features()[i]);
        let expected = if i % 2 == 0 {
            0.6 * x + 0.8 * y
        } else {
            -0.8 * x + 0.6 * y
        };
        assert!((v - expected).abs() < 2e-6);
        let row = i / 2 % 2 * 5;
        let read = probe.forward(&X[row..row + 4], [1, 4], true)?;
        let offset = i % 2 * 12 + 9;
        assert!(((read.weights[offset] / read.weights[offset + 1]).ln() - v).abs() < 2e-6);
    }
    Ok(())
}
