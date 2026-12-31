// SPDX-License-Identifier: AGPL-3.0-or-later
use super::*;
use crate::causal_lm::tests::{artifact, load};

mod atlas;
mod credit;
mod guard;
mod prefix;
mod suffix_atlas;

const IDS: [usize; 10] = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10];
const LABELS: [i64; 10] = [-100, -100, -100, -100, 5, -100, -100, 8, 9, 10];

fn model(lag: usize) -> NativeCausalLm {
    let base = load();
    let base = if lag == 0 {
        base
    } else {
        base.with_key_lag(CausalLmKeyLag { layer: 0, lag }).unwrap()
    };
    base.with_lora(1, 2, 1.)
        .unwrap()
        .with_geometry(artifact(&base, "transformer.h.1.attn", 0.2))
        .unwrap()
}

fn config() -> CausalLmWaveConfig {
    CausalLmWaveConfig {
        curvature: -1.,
        temperature: 0.55,
        window: 3,
        frame: [5, 4, 7],
        active: [true; 3],
        symbols: (0..=10)
            .map(|id| CausalLmWaveSymbol {
                id,
                index: [id % 5, id % 4, (id * 3) % 7],
                text: char::from_u32(65 + id as u32 * 711).unwrap().to_string(),
            })
            .collect(),
    }
}

fn adapted(base: &NativeCausalLm, layer: usize, zero: bool) -> NativeCausalLmWaveAttention {
    NativeCausalLmWaveAttention::new(
        NativeCausalLmQkvAdamW::new(base, layer, AdamWConfig::default()).unwrap(),
        config(),
        (!zero).then(|| vec![0.4, -0.25, 0.2, -0.1, 0.3, 0.5]),
    )
    .unwrap()
}

#[test]
fn zero_bias_preserves_existing_qkv_path_and_frozen_adapters() -> CausalLmResult<()> {
    for lag in [0, 1] {
        let base = model(lag);
        for layer in [0, 1] {
            let mut wave = adapted(&base, layer, true);
            let mut plain = wave.qkv().clone();
            assert_eq!(
                wave.logits(&IDS, [2, 5], false)?.data(),
                base.logits(&IDS, [2, 5], false)?.data()
            );
            let g = wave.gradients(&IDS, [2, 5], Some(&LABELS), 0.1)?;
            let (loss, qkv, count) =
                plain.causal_loss_gradients(&IDS, [2, 5], Some(&LABELS), 0.1)?;
            assert_eq!(g.target_tokens, count);
            assert_eq!(g.objective_loss, loss);
            assert_eq!(g.qkv.data(), qkv.data());
            assert_eq!(g.atlas_volume, 6 + 8 * 6 + 2 * 4 * 4 * 5);
            let step = AdamWStep::new(0.01, 0.)?;
            plain.step_windows(&IDS, [2, 5], Some(&LABELS), 0.1, step)?;
            wave.step_windows(&IDS, [2, 5], Some(&LABELS), 0.1, 0., step)?;
            assert_eq!(wave.qkv().checkpoint()?, plain.checkpoint()?);
            assert_eq!(wave.geometry_steps(), 0);
        }
    }
    Ok(())
}

#[test]
fn no_future_or_cross_row_history_and_no_answer_dictionary_lookup() -> CausalLmResult<()> {
    let base = model(1);
    let wave = adapted(&base, 0, false);
    let logits = wave.logits(&IDS, [2, 5], false)?;
    assert_ne!(logits.data(), base.logits(&IDS, [2, 5], false)?.data());
    for (b, row) in IDS.chunks_exact(5).enumerate() {
        for n in 1..=5 {
            let prefix = wave.logits(&row[..n], [1, n], true)?;
            let start = (b * 5 + n - 1) * 11;
            assert_eq!(&logits.data()[start..start + 11], prefix.data());
        }
    }
    let mut sparse = config();
    sparse.symbols.retain(|s| s.id != 5 && s.id != 10);
    let subset = NativeCausalLmWaveAttention::new(
        wave.qkv().clone(),
        sparse,
        Some(wave.coefficients().to_vec()),
    )?;
    assert!(subset.logits(&IDS, [2, 5], false).is_err());
    let a = wave.gradients(&IDS, [2, 5], None, 0.)?;
    let b = subset.gradients(&IDS, [2, 5], None, 0.)?;
    assert_eq!(a.geometry.data(), b.geometry.data());
    assert_eq!(a.qkv.data(), b.qkv.data());
    Ok(())
}

#[test]
fn explicit_teacher_overrides_token_without_becoming_context() -> CausalLmResult<()> {
    let wave = adapted(&model(1), 0, false);
    let input = [1, 2, 3, 4, 5];
    let gold = [-100, -100, -100, -100, 8];
    let g = wave.gradients(&input, [1, 5], Some(&gold), 0.)?;
    let logits = wave.logits(&input[..4], [1, 4], true)?;
    let score = TargetClassScore::from_logits(logits.data(), 8)?;
    assert!((f64::from(g.objective_loss) - score.nll).abs() < 1e-6);
    let observed = wave.gradients(
        &input,
        [1, 5],
        Some(&gold.map(|x| if x == 8 { 5 } else { x })),
        0.,
    )?;
    assert_ne!(observed.geometry.data(), g.geometry.data());
    assert_ne!(observed.qkv.data(), g.qkv.data());
    let alt = wave.gradients(&[1, 2, 3, 4, 0], [1, 5], Some(&gold), 0.)?;
    assert_eq!(alt.geometry.data(), g.geometry.data());
    assert_eq!(alt.qkv.data(), g.qkv.data());
    Ok(())
}

// The oracle reads only the prefix ending before each answer and computes
// its log-softmax in f64. It never uses the routed training readout or VJP.
fn independent_loss(wave: &NativeCausalLmWaveAttention) -> CausalLmResult<f64> {
    let mut sum = 0.;
    for (row, labels) in IDS.chunks_exact(5).zip(LABELS.chunks_exact(5)) {
        for n in 1..5 {
            if labels[n] == -100 {
                continue;
            }
            let logits = wave.logits(&row[..n], [1, n], true)?;
            let z: f64 = logits.data().iter().map(|&x| f64::from(x).exp()).sum();
            sum += z.ln() - f64::from(logits.data()[labels[n] as usize]);
        }
    }
    Ok(sum / 4.)
}

#[test]
fn learned_attention_differentiates_both_paths_through_lag_and_geometry() -> CausalLmResult<()> {
    use crate::causal_lm::tests::value_read_gate::placed;
    use crate::geometry_artifact::AttentionValueRoute as Route;
    for route in [
        Route::Attention,
        Route::Uniform,
        Route::Fixed { position: 2 },
    ] {
        let m = load().with_key_lag(CausalLmKeyLag { layer: 1, lag: 1 })?;
        let base = placed(&m, route, 0.7);
        for layer in [0, 1] {
            check_derivatives(
                adapted(&base, layer, false),
                &format!("{route:?}/layer={layer}"),
            )?;
        }
    }
    for lag in [0, 1] {
        let base = model(lag);
        check_derivatives(adapted(&base, 0, false), &format!("lag={lag}"))?;
    }
    Ok(())
}

fn check_derivatives(wave: NativeCausalLmWaveAttention, case: &str) -> CausalLmResult<()> {
    let g = wave.gradients(&IDS, [2, 5], Some(&LABELS), 0.)?;
    assert!((independent_loss(&wave)? - f64::from(g.objective_loss)).abs() < 1e-6);
    for (kind, gradient) in [("geometry", g.geometry.data()), ("qkv", g.qkv.data())] {
        // The score features can move f32 logits by just a few ulps. Check
        // both sides of a two-scale finite difference, not a best-of fit.
        let widths: &[f32] = if kind == "geometry" {
            &[1. / 64., 1. / 32.]
        } else {
            &[0.005]
        };
        for &h in widths {
            let mut peak = 0.0_f64;
            let mut worst = 0.0_f64;
            for (i, &grad) in gradient.iter().enumerate() {
                let at = |delta: f32| -> CausalLmResult<f64> {
                    let mut alt = wave.clone();
                    if kind == "geometry" {
                        let mut v = alt.coefficients().to_vec();
                        v[i] += delta;
                        alt.weights = Tensor::from_vec(2, 3, v)?;
                    } else {
                        let mut v = alt.qkv.weights().to_vec();
                        v[i] += delta;
                        alt.qkv.install(v)?;
                    }
                    independent_loss(&alt)
                };
                let fd = (at(h)? - at(-h)?) / (2. * f64::from(h));
                peak = peak.max(fd.abs());
                let err = (fd - f64::from(grad)).abs();
                worst = worst.max(err);
                assert!(
                    err < 1e-5 + 0.015 * fd.abs(),
                    "{case} {kind}[{i}] fd={fd} analytic={grad}"
                );
            }
            eprintln!("{case} {kind} h={h}: peak={peak} max_error={worst}");
            assert!(peak > 1e-5 && worst < 0.05 * peak);
        }
    }
    Ok(())
}

#[test]
fn amega_only_and_joint_steps_resume_and_fail_atomically() -> CausalLmResult<()> {
    let source = model(1);
    let mut wave = adapted(&source, 0, true);
    let frozen = wave.qkv().checkpoint()?;
    let g = wave.gradients(&IDS, [2, 5], None, 0.)?;
    let mut expected = wave.weights.clone();
    let mut tape = AmegaHypergrad::with_topos(-1., 1., 2, 3, wave.config.guard()?)?;
    tape.accumulate_vjp(&g.geometry)?;
    tape.apply_projected(&mut expected)?;
    let frozen_step = AdamWStep::new(0., 0.)?;
    let step = AdamWStep::new(0.01, 0.01)?;
    let report = wave.step_windows(&IDS, [2, 5], None, 0., 1., frozen_step)?;
    assert_eq!((report.geometry_steps, report.qkv_steps), (1, 0));
    assert_eq!(report.geometry_gradient, g.geometry.data());
    assert_eq!(expected.data(), wave.coefficients());
    assert_eq!(frozen, wave.qkv().checkpoint()?);
    let after = wave.gradients(&IDS, [2, 5], None, 0.)?.objective_loss;
    assert!(after < g.objective_loss, "{} -> {after}", g.objective_loss);
    wave.step_windows(&IDS, [2, 5], Some(&LABELS), 0.05, 0.5, step)?;
    let (bytes, pin) = wave.checkpoint()?;
    let mut copy = NativeCausalLmWaveAttention::restore(&source, &bytes, &pin)?;
    assert_eq!(copy.checkpoint()?, (bytes.clone(), pin.clone()));
    assert_eq!(
        copy.logits(&IDS, [2, 5], true)?.data(),
        wave.logits(&IDS, [2, 5], true)?.data()
    );
    for w in [&mut copy, &mut wave] {
        let s = w.step_windows(&IDS, [2, 5], None, 0., 0.3, step)?;
        assert_eq!((s.geometry_steps, s.qkv_steps), (3, 2));
    }
    assert_eq!(copy.checkpoint()?, wave.checkpoint()?);
    assert!(NativeCausalLmWaveAttention::restore(&load(), &bytes, &pin).is_err());
    let mut malformed = bytes.clone();
    malformed[4..8].copy_from_slice(&u32::MAX.to_le_bytes());
    assert!(NativeCausalLmWaveAttention::restore(&source, &malformed, &pin).is_err());
    let seal = |x: &[u8]| format!("sha256:{:x}", Sha256::digest(x));
    assert!(NativeCausalLmWaveAttention::restore(&source, &malformed, &seal(&malformed)).is_err());
    let n = 12 + u32::from_le_bytes(bytes[4..8].try_into()?) as usize;
    let mut malformed = bytes;
    malformed[n..n + 4].copy_from_slice(&f32::NAN.to_le_bytes());
    assert!(NativeCausalLmWaveAttention::restore(&source, &malformed, &seal(&malformed)).is_err());
    for (a, b) in [(0, u32::MAX), (u32::MAX, 0)] {
        wave.geometry_steps = a;
        wave.qkv.steps = b;
        let before = wave.checkpoint()?;
        assert!(wave
            .step_windows(&IDS, [2, 5], None, 0., 0.3, step)
            .is_err());
        assert_eq!(wave.checkpoint()?, before);
    }
    Ok(())
}

#[test]
fn component_masks_remove_the_same_columns_from_scores_and_gradients() -> CausalLmResult<()> {
    let base = model(0);
    let wave = adapted(&base, 0, false);
    let original = wave.gradients(&IDS, [2, 5], None, 0.)?;
    for j in 0..3 {
        let mut cfg = config();
        cfg.active[j] = false;
        let make =
            |cfg, weights| NativeCausalLmWaveAttention::new(wave.qkv().clone(), cfg, Some(weights));
        assert!(make(cfg.clone(), wave.coefficients().to_vec()).is_err());
        let mut weights = wave.coefficients().to_vec();
        weights[j] = 0.;
        weights[j + 3] = 0.;
        let mut masked = make(cfg, weights.clone())?;
        let zero = make(config(), weights)?;
        assert_eq!(
            masked.logits(&IDS, [2, 5], false)?.data(),
            zero.logits(&IDS, [2, 5], false)?.data()
        );
        let g = masked.gradients(&IDS, [2, 5], None, 0.)?;
        assert_ne!(g.qkv.data(), original.qkv.data());
        assert_eq!((g.geometry.data()[j], g.geometry.data()[j + 3]), (0., 0.));
        masked.step_windows(&IDS, [2, 5], None, 0., 0.5, AdamWStep::new(0., 0.)?)?;
        assert_eq!(
            (masked.coefficients()[j], masked.coefficients()[j + 3]),
            (0., 0.)
        );
    }
    Ok(())
}

#[test]
fn boundary_maximum_window_can_train_and_infer() -> CausalLmResult<()> {
    let qkv = adapted(&model(0), 0, true).qkv;
    let mut cfg = config();
    cfg.window = 64;
    let w = NativeCausalLmWaveAttention::new(qkv, cfg, None)?;
    w.input_count([1, 1], true)?;
    w.logits(&[0], [1, 1], true)?;
    w.gradients(&[0, 1, 2], [1, 3], None, 0.)?;
    Ok(())
}

#[test]
fn boundary_constant_index_is_an_exact_null_direction() -> CausalLmResult<()> {
    use st_kernel_contracts::attention::{
        linear_pair_attention_vjp_reference, AttentionMask, AttentionSpec,
    };
    let mut cfg = config();
    for s in &mut cfg.symbols {
        s.index = [0; 3];
    }
    let wave = NativeCausalLmWaveAttention::new(adapted(&model(0), 0, true).qkv, cfg, None)?;
    let field = wave.field(&[1, 2, 3], [1, 3])?;
    let shape = [1, 2, 3, 1];
    let spec = AttentionSpec::new(
        &shape,
        &shape,
        &shape,
        1.,
        AttentionMask::Causal { query_offset: 0 },
    )?;
    let m = 2.0_f32.powi(54);
    for lag in [0, 1] {
        let (_, geometry) = linear_pair_attention_vjp_reference::<3>(
            spec,
            &[0.; 6],
            &[0.; 6],
            &[0., 1., 3., 0., 1., 3.],
            field.bias.data(),
            field.features.data(),
            &[0., 0., m, 0., 0., -m],
            lag,
        )?;
        assert_eq!((geometry[1], geometry[4]), (0., 0.));
        assert_ne!(geometry[0], 0.);
    }
    Ok(())
}

#[test]
fn boundary_admit_dictionary_while_parsing() {
    let mut cfg = config();
    cfg.symbols = vec![cfg.symbols[0].clone(); 200_000];
    let raw = serde_json::to_string(&cfg).unwrap();
    assert!(raw.len() < CausalLmWaveConfig::MAX_JSON_BYTES);
    assert!(
        CausalLmWaveConfig::from_json(&raw).is_err(),
        "oversized symbol list decoded"
    );
    cfg.symbols.truncate(1);
    cfg.symbols[0].text = "a".repeat(LanguageWaveEncoder::MAX_CAUSAL_BYTES + 1);
    assert!(CausalLmWaveConfig::from_json(&serde_json::to_string(&cfg).unwrap()).is_err());
}

#[test]
fn boundary_index_only_does_not_evaluate_disabled_wave() -> CausalLmResult<()> {
    let qkv = adapted(&model(0), 0, true).qkv;
    let mut cfg = config();
    cfg.window = 1;
    cfg.temperature = f32::MAX;
    cfg.active = [false, true, false];
    cfg.symbols[0].text = "\u{ff}".into();
    let w = NativeCausalLmWaveAttention::new(qkv, cfg, None)?;
    w.logits(&[0, 1], [1, 2], true)?;
    let g = w.gradients(&[0, 1, 2], [1, 3], None, 0.)?;
    for row in g.geometry.data().chunks_exact(3) {
        assert_eq!((row[0], row[2]), (0., 0.));
    }
    Ok(())
}

#[test]
fn boundary_reject_noncanonical_inner_before_resume() -> CausalLmResult<()> {
    let base = model(0);
    let (mut bytes, _) = adapted(&base, 0, false).checkpoint()?;
    let at = 12 + u32::from_le_bytes(bytes[4..8].try_into()?) as usize + 6 * 4;
    let n = u32::from_le_bytes(bytes[at..at + 4].try_into()?);
    bytes[at..at + 4].copy_from_slice(&(n + 1).to_le_bytes());
    bytes.insert(at + 4, b' ');
    let seal = |x: &[u8]| format!("sha256:{:x}", Sha256::digest(x));
    NativeCausalLmQkvAdamW::restore(&base, &bytes[at..], &seal(&bytes[at..]))?;
    assert!(NativeCausalLmWaveAttention::restore(&base, &bytes, &seal(&bytes)).is_err());
    Ok(())
}

#[test]
fn invalid_field_inputs_are_rejected_without_state_changes() -> CausalLmResult<()> {
    let base = model(0);
    let mut wave = adapted(&base, 0, true);
    let before = wave.checkpoint()?;
    let invalid = |cfg| NativeCausalLmWaveAttention::new(wave.qkv().clone(), cfg, None).is_err();
    let mut c = config();
    c.symbols[1].id = 0;
    assert!(invalid(c));
    let mut c = config();
    c.symbols[1].index[2] = 7;
    assert!(invalid(c));
    let mut c = config();
    c.window = 65;
    assert!(invalid(c));
    assert!(CausalLmWaveConfig::from_json("[]").is_err());
    assert!(
        NativeCausalLmWaveAttention::new(wave.qkv().clone(), config(), Some(vec![0.; 5])).is_err()
    );
    assert!(
        NativeCausalLmWaveAttention::new(wave.qkv().clone(), config(), Some(vec![1.; 6])).is_err()
    );
    assert!(wave.input_count([usize::MAX, 2], true).is_err());
    assert!(wave.loss_input_count([1, 0], false).is_err());
    assert!(wave
        .step_windows(&IDS, [2, 5], None, 0., f32::NAN, AdamWStep::new(0.1, 0.)?)
        .is_err());
    assert!(wave
        .step_windows(
            &IDS,
            [2, 5],
            Some(&[-100; 10]),
            0.,
            0.3,
            AdamWStep::new(0.1, 0.)?
        )
        .is_err());
    assert_eq!(wave.checkpoint()?, before);
    Ok(())
}
