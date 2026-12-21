// SPDX-License-Identifier: AGPL-3.0-or-later
use super::*;

#[test]
fn signed_axis_matches_batched_derivatives_and_calibration() -> CausalLmResult<()> {
    for axis in 0..2 {
        check_selector_gradients(false, None, None, Some(axis))?;
        check_selector_calibration(false, Some(axis))?;
    }
    Ok(())
}

#[test]
fn signed_axis_preserves_the_experts_and_counts_one_cache_word() -> CausalLmResult<()> {
    let model = gradient_model();
    let [a, b, c] = experts(&model);
    let radial = a.blend(&b, &c, P.to_vec())?;
    let words = radial.prefill(IDS.to_vec(), 4096)?.cache_values();
    assert!(radial.query_axis().is_none());
    let signed = radial.with_key_tilt().with_query_axis(1)?;
    assert_eq!(signed.feature_kind(), "query_axis");
    assert_eq!(signed.query_axis(), Some(1));
    assert!(!signed.uses_key_tilt());
    assert!(signed.with_key_tilt().query_axis().is_none());
    assert_eq!(signed.parameters(), radial.parameters());
    assert!(signed.with_query_axis(2).is_err());
    assert!(signed.with_query_axis(usize::MAX).is_err());
    assert!(signed.with_key_residual(&[0.; 6], false).is_err());
    assert!(radial
        .with_key_residual(&[0.; 6], false)?
        .with_query_axis(0)
        .is_err());
    let (bytes, pin) = signed.checkpoint()?;
    assert!(bytes.starts_with(b"STQBLD07"));
    let restored = model.restore_query_blend(&bytes, &pin)?;
    assert_eq!(restored.query_axis(), Some(1));
    assert_eq!(restored.checkpoint()?, (bytes.clone(), pin.clone()));
    assert_ne!(restored.with_query_axis(0)?.checkpoint()?.1, pin);
    for (x, y) in restored.experts().iter().zip(radial.experts()) {
        assert_eq!(x.checkpoint()?, y.checkpoint()?);
    }
    let cached = restored
        .prefill(IDS[..2].to_vec(), words + 1)?
        .with_suffix(&IDS[2..])?;
    let full = signed.forward(&IDS, [1, 6], true)?;
    assert_eq!(cached.cache_values(), words + 1);
    assert!(restored.prefill(IDS.to_vec(), words).is_err());
    close(cached.logit_values(), full.logits.data());
    assert_ne!(full.weights, radial.forward(&IDS, [1, 6], true)?.weights);
    for mut bad in [bytes[..23].to_vec(), bytes.clone()] {
        if bad.len() >= 24 {
            bad[20..24].copy_from_slice(&2u32.to_le_bytes());
        }
        let repin = format!("sha256:{:x}", Sha256::digest(&bad));
        assert!(model.restore_query_blend(&bad, &repin).is_err());
    }
    Ok(())
}
