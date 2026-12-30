// SPDX-License-Identifier: AGPL-3.0-or-later
use super::*;

#[test]
fn shared_gate_keeps_the_remainder_against_the_stored_gate() -> Result<()> {
    let mut council = ByteCouncil::new(ByteCouncilConfig {
        roundtable: false,
        golden: false,
        desire: false,
        topos: false,
        blackcat: false,
    })?;
    let mut row = [-1000.; VOCAB];
    row[..3].copy_from_slice(&[-0.25, 0., -60.]);
    council.observe(&[8, 9, 0, 7, 9], &row, 1)?;
    // At leading precision, 0.25 - 0.5 * p(0) cancels. The third
    // class leaves exp(-60)/[4*(2+exp(-60))] in the stored gate.
    assert_eq!(council.gates[8], (libm::exp(-60.) / 8.) as f32);
    Ok(())
}

#[test]
fn shared_gate_cancels_the_target_before_rounding_individual_probabilities() -> Result<()> {
    let mut council = ByteCouncil::new(ByteCouncilConfig {
        roundtable: false,
        golden: false,
        desire: false,
        topos: false,
        blackcat: false,
    })?;
    let probe = [8, 9, 0, 7, 9];
    let mut row = [-1000.; VOCAB];
    row[..2].copy_from_slice(&[-0.25, 0.]);
    council.observe(&probe, &row, 1)?;
    assert_eq!(council.gates[8], 0.);
    row[..4].copy_from_slice(&[0., 0., -20., -20.]);
    council.observe(&[8, 9, 0, 8, 9, 1, 8, 9, 2, 7, 9], &row, 0)?;
    // Gate 8 moves bytes 0,1,2 together. Only the mass outside
    // this set survives the cancellation with the target term.
    let e = libm::exp(-20.);
    let expected = (0.5 * f64::from(1f32 / 3.) * e / (2. + 2. * e)) as f32;
    assert_eq!(council.gates[8], expected);
    row[..2].fill(0.);
    assert_eq!(council.predict(&probe, &row)?.selected_byte, 0);
    Ok(())
}

fn binary() -> Vec<f32> {
    let mut x = vec![-16.0; VOCAB];
    x[0] = 0.0;
    x[255] = 0.0;
    x
}

#[test]
fn bounded_arbitrary_bytes_and_causal_ties() -> Result<()> {
    let council = ByteCouncil::new(ByteCouncilConfig::default())?;
    let logits = binary();
    let empty = council.predict(&[1], &logits)?;
    assert_eq!(
        (empty.raw_byte, empty.selected_byte, empty.matches),
        (0, 0, 0)
    );
    let found = council.predict(b"abc\xffabc", &logits)?;
    assert_eq!(found.matched_bytes, 3);
    assert_eq!(
        (found.matches, found.raw_byte, found.selected_byte),
        (1, 0, 255)
    );
    let overlap = council.predict(&[255; 512], &logits)?;
    assert_eq!(overlap.matched_bytes, DEPTH);
    assert_eq!(overlap.matches, 512 - DEPTH);
    assert!(overlap.logits.iter().all(|v| v.is_finite()));
    Ok(())
}

#[test]
fn no_hidden_observations_or_partial_updates() -> Result<()> {
    let mut council = ByteCouncil::new(ByteCouncilConfig::default())?;
    let window = b"abc\xffabc";
    let x = binary();
    let before = council.predict(window, &x)?;
    for size in [0, 513] {
        assert!(council.observe(&vec![4; size], &x, 255).is_err());
    }
    for size in [0, 255, 257] {
        assert!(council.observe(window, &vec![0.0; size], 255).is_err());
    }
    for value in [f32::INFINITY, f32::NEG_INFINITY, f32::NAN] {
        let mut bad = x.clone();
        bad[255] = value;
        assert!(council.observe(window, &bad, 0).is_err());
    }
    let _ = council.predict(&[0; 512], &x)?;
    assert_eq!(council.predict(window, &x)?.logits, before.logits);
    assert_eq!(council.observations(), 0);
    let mut extreme = vec![f32::MAX; 256];
    extreme[255] = -f32::MAX;
    let update = council.observe(window, &extreme, 255)?;
    assert!(update.raw_nll.is_finite() && update.selected_nll.is_finite());
    let saved = council.predict(window, &x)?;
    council.observations = u64::MAX;
    assert!(council.observe(window, &x, 0).is_err());
    assert_eq!(saved.logits, council.predict(window, &x)?.logits);
    Ok(())
}

#[test]
fn shared_gate_vjp_matches_finite_differences_including_guard() -> Result<()> {
    let window = b"xabc\xffxabc\xffyabc\x00!abc";
    let x = binary();
    for golden in [false, true] {
        for topos in [false, true] {
            let mut model = ByteCouncil::new(ByteCouncilConfig {
                golden,
                topos,
                blackcat: false,
                roundtable: false,
                ..Default::default()
            })?;
            let initial = model.clone();
            let update = model.observe(window, &x, 255)?;
            assert!(update.gate_step_l2 > 0.0);
            for gate in [b'x', b'y'] {
                let idx = gate as usize;
                let objective = |d: f32| -> Result<f64> {
                    let mut arm = initial.clone();
                    arm.gates[idx] += d;
                    Ok(loss(&arm.predict(window, &x)?.logits, 255)?.0)
                };
                let expected = (objective(0.001)? - objective(-0.001)?) / 0.002;
                let observed = f64::from(initial.gates[idx] - model.gates[idx]) / 0.5;
                assert!(
                    (expected - observed).abs() < 0.0002,
                    "{expected} != {observed}"
                );
            }
            assert_eq!(model.gates[VOCAB], initial.gates[VOCAB]);
        }
    }
    Ok(())
}

#[test]
fn log_gain_keeps_small_changes_without_rewarding_common_offsets() -> Result<()> {
    let mut raw = vec![-1e20; VOCAB];
    for i in [0, 1, 3] {
        raw[i] = 0.0;
    }
    let mut changed = raw.clone();
    changed[1] = 0.25;
    let expected = (3.0 / (2.0 + 0.25_f64.exp())).ln();
    let actual = log_probability_gain(&raw, &changed, 2)?;
    assert!((actual - expected).abs() < 1e-14);
    assert!((log_probability_gain(&raw, &changed, 1)? - actual - 0.25).abs() < 1e-14);
    for change in [-1e-12, 0.0, 1e-12] {
        changed[1] = change;
        let delta = log_probability_gain(&raw, &changed, 2)?;
        assert!((delta + f64::from(change) / 3.0).abs() < 1e-22);
    }
    let flat = vec![0.0; VOCAB];
    assert_eq!(log_probability_gain(&flat, &vec![-1.0; VOCAB], 8)?, 0.0);
    Ok(())
}

#[test]
fn confident_target_keeps_its_tail_and_gradient() -> Result<()> {
    for target in [0, VOCAB - 1] {
        let mut logits = vec![-44.0; VOCAB];
        logits[target] = 0.0;
        let (nll, grad) = loss(&logits, target)?;
        let tail = (VOCAB - 1) as f64 * libm::exp(-44.0);
        assert!(tail > 0.0 && 1.0 + tail == 1.0);
        assert!(
            (nll - libm::log1p(tail)).abs() <= tail * f64::EPSILON,
            "{nll:e}"
        );
        assert_eq!(grad[target], (-tail / (1.0 + tail)) as f32);
        assert_eq!(grad[(target + 1) % VOCAB], libm::exp(-44.0) as f32);

        let mut council = ByteCouncil::new(ByteCouncilConfig {
            roundtable: false,
            golden: false,
            desire: false,
            topos: false,
            blackcat: false,
        })?;
        council.gates.fill(0.0);
        let byte = target as u8;
        let step = council.observe(&[42, byte, 42], &logits, byte)?;
        assert_eq!(council.gates[VOCAB], -0.5 * grad[target]);
        assert!(step.gate_step_l2 > 0.0);
    }
    let flat = vec![0.0; VOCAB];
    let (nll, grad) = loss(&flat, 0)?;
    assert!((nll - libm::log(VOCAB as f64)).abs() <= 1e-14);
    assert_eq!(grad[0], -255.0 / 256.0);
    assert_eq!(grad[1], 1.0 / 256.0);
    Ok(())
}

#[test]
fn nonwinning_target_and_unselected_tie_keep_their_signs() -> Result<()> {
    let last = VOCAB - 1;
    let mut logits = vec![-1000.0; VOCAB];
    logits[0] = 0.0;
    logits[last] = 0.0;
    let (nll, grad) = loss(&logits, last)?;
    assert_eq!(nll, std::f64::consts::LN_2);
    assert_eq!((grad[0], grad[last]), (0.5, -0.5));

    logits[last] = -1.0;
    let (nll, grad) = loss(&logits, last)?;
    let winner = 1.0 / (1.0 + libm::exp(-1.0));
    assert!((nll - libm::log1p(libm::exp(1.0))).abs() < 1e-14);
    assert_eq!((grad[0], grad[last]), (winner as f32, -winner as f32));
    Ok(())
}

#[test]
fn confident_target_respects_storage_precision() -> Result<()> {
    let mut logits = vec![-44.0; VOCAB];
    logits[0] = 0.0;
    let mut council = ByteCouncil::new(ByteCouncilConfig {
        roundtable: false,
        golden: false,
        desire: false,
        topos: false,
        blackcat: false,
    })?;
    let step = council.observe(&[42, 0, 42], &logits, 0)?;
    assert!(step.raw_nll > 0.0 && step.selected_nll > 0.0);
    assert_eq!(step.gate_step_l2, 0.0);
    assert_eq!(council.gates[VOCAB], 0.25);

    logits[1..].fill(-110.0);
    let (nll, grad) = loss(&logits, 0)?;
    assert!(nll > 0.0 && nll < f64::from(f32::from_bits(1)) * 0.5);
    assert_eq!(grad[0], 0.0);
    Ok(())
}

#[test]
fn subnormal_tails_round_after_accumulation() -> Result<()> {
    // Nearest multiples of 2^-1074 for log(1 + 255 * exp(-gap)).
    for (gap, bits) in [(746.0, 54), (745.0, 146), (750.0, 1), (751.0, 0)] {
        let mut logits = vec![-gap; VOCAB];
        logits[0] = 0.0;
        let (nll, grad) = loss(&logits, 0)?;
        assert_eq!(nll.to_bits(), bits, "gap {gap}");
        assert!(grad.iter().all(|&x| x == 0.0));
    }
    Ok(())
}

#[test]
fn tiny_probability_mass_survives_the_blackcat_reward() -> Result<()> {
    // The target and its main competitor receive identical offsets. Only the
    // other 254 bytes (individually about exp(-20)) can move the posterior.
    let mut raw = vec![-20.0; VOCAB];
    raw[b'0' as usize] = 0.0;
    raw[b'1' as usize] = 0.0;
    let mut council = ByteCouncil::new(ByteCouncilConfig {
        roundtable: false,
        topos: false,
        ..Default::default()
    })?;
    council.observe(b"\x00K=1;\xffK=0;?K=", &raw, b'1')?;
    // The intercept has x[0] = 1, so it records the scalar reward directly.
    // Reference: tanh(log p_after(1) - log p_before(1)), at 96 and 128
    // decimal digits on the actual f32 logits. Allow one adjacent double.
    let intercept = council.arms[0].sufficient_statistics().1[0];
    assert!(
        intercept.to_bits().abs_diff(0x3e7f_3c41_21df_e520) <= 1,
        "{intercept:e}"
    );

    // Unequal corrections exercise cancellation with the opposite reward sign.
    let mut adjusted = raw.clone();
    adjusted[48] = f32::from_bits(0x3f0e_f9f1);
    adjusted[49] = f32::from_bits(0x3f40_c875);
    let loss = log_probability_gain(&raw, &adjusted, 48)?;
    assert!(libm::tanh(loss).to_bits().abs_diff(0xbfba_05c3_0c9c_8bab) <= 1);
    Ok(())
}

fn blackcat_only() -> Result<ByteCouncil> {
    ByteCouncil::new(ByteCouncilConfig {
        roundtable: false,
        golden: false,
        desire: false,
        topos: false,
        blackcat: true,
    })
}

#[test]
fn reward_keeps_an_advantage_lost_by_rounded_offsets() -> Result<()> {
    let mut council = blackcat_only()?;
    let window = &[2, 0, 2, 1, 2];
    let mut logits = vec![-60.0; VOCAB];
    logits[0] = 2.0_f32.powi(-60);
    logits[1] = 0.0;
    let adjusted = council.predict(window, &logits)?.logits;
    assert_eq!(adjusted[..2], [0.125; 2]);
    council.observe(window, &logits, 0)?;
    let intercept = council.arms[0].sufficient_statistics().1[0];
    logits[..2].copy_from_slice(&[0.0, 0.1875]);
    let next = council.predict(window, &logits)?;
    assert_eq!((next.gain, next.selected_byte), (0.0, 1), "{intercept:e}");
    assert!((intercept + 2.0_f64.powi(-61)).abs() < 2e-24);
    Ok(())
}

#[test]
fn reward_keeps_a_representable_aggregate_of_underflowing_terms() -> Result<()> {
    let mut council = blackcat_only()?;
    let mut logits = vec![-746.0; VOCAB];
    logits[0] = 0.0;
    council.observe(&[0, 0], &logits, 0)?;
    let intercept = council.arms[0].sufficient_statistics().1[0];
    let restored = ByteCouncil::from_bytes(&council.to_bytes()?)?;
    logits[1] = 0.375;
    for model in [&council, &restored] {
        let next = model.predict(&[0, 0], &logits)?;
        assert_eq!((next.gain, next.selected_byte), (2.0, 0), "{intercept:e}");
    }
    assert!(intercept > 0.0 && intercept.is_subnormal());
    Ok(())
}

#[test]
fn reward_distinguishes_a_tiny_preference_across_a_logit_exchange() -> Result<()> {
    let eps = 2.0_f32.powi(-60);
    for (shift, expected) in [(eps, (1.0, 1)), (-eps, (0.0, 0))] {
        let mut council = blackcat_only()?;
        let mut logits = vec![-64.0; VOCAB];
        logits[..3].copy_from_slice(&[shift, 0.0625, 1.0]);
        let window = &[4, 0, 4, 0, 4, 2, 4, 3, 4];
        let adjusted = council.predict(window, &logits)?.logits;
        assert_eq!(adjusted[..3], [0.125, 0.0625, 1.0625]);
        council.observe(window, &logits, 2)?;
        let restored = ByteCouncil::from_bytes(&council.to_bytes()?)?;
        let mut next = vec![-64.0; VOCAB];
        next[..2].copy_from_slice(&[0.125, 0.0]);
        for model in [&council, &restored] {
            let prediction = model.predict(&[9, 7, 1, 7], &next)?;
            assert_eq!(
                (prediction.gain, prediction.selected_byte),
                expected,
                "{shift:e}"
            );
        }
    }
    Ok(())
}

#[test]
fn reward_preserves_opposite_perturbations_below_the_peak() -> Result<()> {
    let eps = 2.0_f32.powi(-60);
    let mut council = blackcat_only()?;
    let mut logits = vec![-128.0; VOCAB];
    logits[..4].copy_from_slice(&[eps, -eps, 1.0, -eps * eps / 2.0]);
    council.observe(&[4, 0, 4, 1, 4, 2, 4, 3, 4], &logits, 2)?;
    let restored = ByteCouncil::from_bytes(&council.to_bytes()?)?;
    let mut next = vec![-128.0; VOCAB];
    next[..2].copy_from_slice(&[0.125, 0.0]);
    for model in [&council, &restored] {
        let prediction = model.predict(&[9, 7, 1, 7], &next)?;
        assert!(
            prediction.gain > 0.0 && prediction.selected_byte == 1,
            "{prediction:?}"
        );
        let intercept = model.arms[0].sufficient_statistics().1[0];
        // 2 cosh(eps) + exp(-eps^2 / 2) - 3 = eps^2 / 2 + O(eps^4).
        let gain = 0.5 * f64::from(eps).powi(2) / (libm::exp(1.0) + 3.0);
        assert!((intercept / gain - 1.0).abs() < 1e-14, "{intercept:e}");
    }
    Ok(())
}

#[test]
fn reward_preserves_the_small_target_after_opposing_shifts_cancel() -> Result<()> {
    let mut council = blackcat_only()?;
    let window = &[3, 0, 3, 1, 3, 2, 3];
    let mut logits = vec![-1000.0; VOCAB];
    let eps = 2.0_f32.powi(-60);
    logits[..3].copy_from_slice(&[eps, -eps, 2.0_f32.powi(-116)]);
    let adjusted = council.predict(window, &logits)?.logits;
    assert_eq!(adjusted[0], adjusted[1]);
    assert_eq!(adjusted[1], adjusted[2]);
    council.observe(window, &logits, 2)?;
    let intercept = council.arms[0].sufficient_statistics().1[0];
    logits[..3].copy_from_slice(&[0.125, 0.0, -1000.0]);
    let next = council.predict(&[0, 1, 0], &logits)?;
    assert_eq!((next.gain, next.selected_byte), (0.0, 0), "{intercept:e}");
    // log((exp(eps)+exp(-eps)+exp(16 eps^2))/3) - 16 eps^2.
    let leading = -31.0 * f64::from(eps).powi(2) / 3.0;
    assert!((intercept / leading - 1.0).abs() < 1e-14, "{intercept:e}");
    Ok(())
}

#[test]
fn posterior_can_refuse_a_bad_correction_without_self_rewards() -> Result<()> {
    let x = binary();
    let window = b"abc\xffabc";
    let mut council = ByteCouncil::new(ByteCouncilConfig::default())?;
    let prediction = council.predict(window, &x)?;
    assert_eq!(prediction.selected_byte, 255);
    let report = council.observe(window, &x, 0)?;
    assert_eq!(report.selected_byte, prediction.selected_byte);
    assert!(report.selected_nll > report.raw_nll);
    let next = council.predict(window, &x)?;
    assert_eq!(next.gain, 0.0);
    assert_eq!(next.logits, x);
    assert_eq!(next.selected_byte, 0);
    assert_eq!(council.observations(), 1);
    Ok(())
}

#[test]
fn each_operator_changes_a_real_prediction_or_gradient() -> Result<()> {
    let config = ByteCouncilConfig {
        blackcat: false,
        ..Default::default()
    };
    let mut control = ByteCouncil::new(config)?;
    let x = vec![0.0; VOCAB];
    let row = b"XA\x00QA\xffXABzA";
    let fixed = control.predict(row, &x)?;
    for changed in [
        ByteCouncilConfig {
            golden: false,
            ..config
        },
        ByteCouncilConfig {
            desire: false,
            ..config
        },
        ByteCouncilConfig {
            topos: false,
            ..config
        },
    ] {
        let alternate = ByteCouncil::new(changed)?.predict(row, &x)?;
        assert_ne!(alternate.logits, fixed.logits);
    }
    let mut no_split = ByteCouncil::new(ByteCouncilConfig {
        roundtable: false,
        ..config
    })?;
    let a = control.observe(row, &x, 7)?;
    let b = no_split.observe(row, &x, 7)?;
    assert_ne!(a.gate_step_l2, b.gate_step_l2);
    assert_ne!(
        control.predict(row, &x)?.logits,
        no_split.predict(row, &x)?.logits
    );
    Ok(())
}
