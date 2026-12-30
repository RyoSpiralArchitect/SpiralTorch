// SPDX-License-Identifier: AGPL-3.0-or-later
//! Separate test binary: the telemetry hub is intentionally process-global.
use st_core::backend::{
    device_caps::DeviceCaps,
    unison::{choose_unified_rank, RankKind},
};
use st_core::telemetry::hub::{get_last_realgrad, set_last_realgrad, RealGradPulse};
use st_nn::resident::{ByteCouncil, ByteCouncilConfig};

#[test]
fn unrelated_realgrad_cannot_change_predictions_or_prevent_resume() {
    assert!(get_last_realgrad().is_none());
    let mut before = ByteCouncil::new(ByteCouncilConfig::default()).unwrap();
    let logits = vec![0.0; 256];
    let row = b"aK=1.bK=0.?K=";
    before.observe(row, &logits, b'1').unwrap();
    let checkpoint = before.to_bytes().unwrap();
    let prediction = before.predict(row, &logits).unwrap().logits;
    let adaptive_slack = || {
        choose_unified_rank(1, 256, 8, DeviceCaps::cpu(), RankKind::MidK)
            .latency_window
            .unwrap()
            .slack
    };
    let original_slack = adaptive_slack();
    let pulse = RealGradPulse {
        gradient_norm: 1.0,
        gradient_sparsity: 0.1,
        ..Default::default()
    };
    set_last_realgrad(&pulse);
    assert_ne!(adaptive_slack(), original_slack);
    assert_eq!(before.predict(row, &logits).unwrap().logits, prediction);
    let mut after = ByteCouncil::from_bytes(&checkpoint).unwrap();
    assert_eq!(
        before.predict(row, &logits).unwrap().logits,
        after.predict(row, &logits).unwrap().logits
    );
    for model in [&mut before, &mut after] {
        model.observe(row, &logits, b'0').unwrap();
    }
    assert_eq!(before.to_bytes().unwrap(), after.to_bytes().unwrap());
    assert_eq!(
        get_last_realgrad().unwrap().gradient_norm,
        pulse.gradient_norm
    );
}

#[test]
fn rare_target_keeps_the_normalizer_difference_in_blackcat_rewards() {
    let mut c = ByteCouncil::new(ByteCouncilConfig {
        roundtable: false,
        golden: false,
        topos: false,
        desire: false,
        blackcat: true,
    })
    .unwrap();
    let context = [0, 1, 0];
    let mut raw = vec![-1e20; 256];
    for i in [0, 1, 3] {
        raw[i] = 0.0;
    }
    let before = c.predict(&context, &raw).unwrap();
    assert_eq!(before.logits[1], 0.25);
    assert_eq!(before.gain, 1.0);
    // The target logit stays at -1e20. Increasing a competitor strictly
    // increases its loss, even though the two absolute NLLs round identically.
    let first = c.observe(&context, &raw, 2).unwrap();
    assert_eq!(first.raw_nll, first.selected_nll);
    let next = c.predict(&context, &raw).unwrap();
    assert_eq!(next.gain, 0.0);
    assert_eq!(next.logits, raw);
}
