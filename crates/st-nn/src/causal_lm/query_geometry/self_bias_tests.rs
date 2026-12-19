// SPDX-License-Identifier: AGPL-3.0-or-later
use super::*;

#[test]
fn independent_diagonal_has_the_full_decoder_derivative() -> CausalLmResult<()> {
    let m = gradient_model().with_key_lag(CausalLmKeyLag { layer: 0, lag: 1 })?;
    for basis in BASES {
        let make = |model: &NativeCausalLm, params| {
            model
                .query_geometry(cfg(0), params)?
                .with_score_basis(basis)?
                .with_self_bias(-0.625)
        };
        let gate = make(&m, PARAMS.to_vec())?;
        let loss = gate.loss_gradients(&WINDOWS, [2, 5], Some(&LABELS))?;
        let joint = gate.qkv_loss_gradients(&WINDOWS, [2, 5], Some(&LABELS))?;
        assert_eq!(loss.self_bias_gradient(), joint.self_bias_gradient());
        assert_eq!(loss.raw_gain_gradient(), joint.raw_gain_gradient());
        let check = |v: f64, hi, lo| {
            let fd = (objective(&hi) - objective(&lo)) / 0.02;
            assert!(
                (v - fd).abs() < 1e-5 + 0.004 * fd.abs(),
                "{basis:?}: {v} vs {fd}"
            );
        };
        check(
            loss.self_bias_gradient(),
            gate.with_self_bias(-0.615)?,
            gate.with_self_bias(-0.635)?,
        );
        check(
            loss.raw_gain_gradient(),
            gate.with_raw_gain(-0.24)?,
            gate.with_raw_gain(-0.26)?,
        );
        for (j, &grad) in joint.gradients().iter().enumerate() {
            let moved = |delta| {
                let mut p = PARAMS;
                p[j] += delta;
                make(&m, p.to_vec())
            };
            check(grad.into(), moved(0.01)?, moved(-0.01)?);
        }
        for j in [0, 17, 34] {
            let moved = |delta| -> CausalLmResult<_> {
                let mut changed = m.clone();
                let mut w = gate.qkv_weights()?.to_vec();
                w[j] += delta;
                NativeCausalLmQkvAdamW::install_projection(&mut changed, 0, w)?;
                make(&changed, PARAMS.to_vec())
            };
            check(
                joint.qkv_gradients().unwrap()[j].into(),
                moved(0.01)?,
                moved(-0.01)?,
            );
        }
        let left = gate.loss_gradients(&WINDOWS[..5], [1, 5], Some(&LABELS[..5]))?;
        let right = gate.loss_gradients(&WINDOWS[5..], [1, 5], Some(&LABELS[5..]))?;
        assert!(
            (left.merge(&right)?.self_bias_gradient() - loss.self_bias_gradient()).abs() < 1e-6
        );
        assert!(left
            .merge(
                &gate
                    .with_self_bias(0.)?
                    .loss_gradients(&WINDOWS, [2, 5], None)?
            )
            .is_err());
    }
    Ok(())
}

#[test]
fn paired_step_spends_one_distance_and_preserves_legacy_snapshots() -> CausalLmResult<()> {
    let m = gradient_model();
    let gate = m
        .query_geometry(cfg(0), PARAMS.to_vec())?
        .with_score_basis(QueryScoreBasis::OddPoincarePast)?;
    assert_eq!(gate.self_bias(), 0.);
    let old = gate.checkpoint()?;
    assert_eq!(old, gate.with_self_bias(-0.)?.checkpoint()?);
    assert!(!old.0.windows(9).any(|v| v == b"self_bias"));
    assert_eq!(m.restore_query_geometry(&old.0, &old.1)?.checkpoint()?, old);
    let loss = gate.paired_loss_gradients(&WINDOWS, [2, 5], 0.5)?;
    let next = loss.step_with_gain_and_self_at_distance(0.125)?;
    assert_eq!(
        loss.step_with_gain_and_self_at_distance(0.)?.checkpoint()?,
        old
    );
    assert_eq!(loss.step_with_gain_at_distance(0.125)?.self_bias(), 0.);
    assert_eq!(next.qkv_weights()?, gate.qkv_weights()?);
    assert!(f64::from(next.self_bias()) * loss.self_bias_gradient() < 0.);
    let distance = gate
        .parameters()
        .iter()
        .zip(next.parameters())
        .map(|(&a, &b)| f64::from(a - b).powi(2))
        .sum::<f64>()
        + f64::from(next.config().raw_gain - gate.config().raw_gain).powi(2)
        + f64::from(next.self_bias()).powi(2);
    assert!((distance.sqrt() - 0.125).abs() < 1e-6);
    let (raw, pin) = next.checkpoint()?;
    let saved = m.restore_query_geometry(&raw, &pin)?;
    assert_eq!(saved.checkpoint()?, (raw, pin));
    let ctx = saved
        .prefill(IDS[..2].to_vec(), 4096)?
        .with_suffix(&IDS[2..])?;
    assert_eq!(
        ctx.logit_values(),
        next.forward(&IDS, [1, 6], true)?.logits.data()
    );
    assert_eq!(
        ctx.cache_values(),
        gate.prefill(IDS.to_vec(), 4096)?.cache_values() + 1
    );
    assert!(saved.prefill(IDS.to_vec(), ctx.cache_values() - 1).is_err());
    for bad in [f64::NAN, f64::INFINITY, 1e-100, -1e100] {
        assert!(gate.with_self_bias(bad).is_err());
    }
    Ok(())
}

#[test]
fn blend_keeps_each_experts_bias_across_restore_and_chunking() -> CausalLmResult<()> {
    let m = gradient_model();
    let a = m.query_geometry(cfg(0), PARAMS.to_vec())?;
    let blend = a.blend(
        &a.with_self_bias(1.)?,
        &a.with_self_bias(-0.25)?,
        vec![0.; 12],
    )?;
    let (raw, pin) = blend.checkpoint()?;
    let saved = m.restore_query_blend(&raw, &pin)?;
    assert_eq!(
        saved.experts().each_ref().map(|g| g.self_bias()),
        [0., 1., -0.25]
    );
    let ctx = saved
        .prefill(IDS[..2].to_vec(), 4096)?
        .with_suffix(&IDS[2..])?;
    assert_eq!(
        ctx.logit_values(),
        blend.forward(&IDS, [1, 6], true)?.logits.data()
    );
    let plain = a.blend(&a, &a, vec![0.; 12])?.prefill(IDS.to_vec(), 4096)?;
    assert_eq!(ctx.cache_values(), plain.cache_values() + 2);
    assert!(saved.prefill(IDS.to_vec(), ctx.cache_values() - 1).is_err());
    Ok(())
}
