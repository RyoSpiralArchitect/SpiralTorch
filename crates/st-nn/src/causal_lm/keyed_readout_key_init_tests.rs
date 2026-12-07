use super::*;
use crate::causal_lm::CausalLmSuffixKeyValueInit::{self, *};

#[test]
fn selected_channels_are_frozen_before_attachment_and_round_trip_without_new_schema() {
    let m = model();
    let p = prefix(&m);
    let view = p.bind_suffix(&[2, 2, 5, 4, 6, 1, 6], route()).unwrap();
    let other = p.bind_suffix(&[2, 5, 2, 4, 6, 1, 6], route()).unwrap();
    let plain = residual(&view)
        .with_suffix_readout(Position, Scope)
        .unwrap();
    let shared = [0.25, -0.5, 0.75, -0.0];
    let signal = [0.5, 0.125, -0.25, -0.125];
    for channel in [Cue, BoundOrder] {
        let attach = |a: &NativeCausalLmBoundRoleArtifact, init, assignment| {
            a.with_suffix_key_value_readout_init([1, 2], [0, 2], assignment, init)
                .unwrap()
        };
        let full = mod_weights(
            &weighted(&plain, shared)
                .unwrap()
                .with_suffix_modulation(channel)
                .unwrap(),
            signal,
        )
        .unwrap();
        let saved = full.to_json().unwrap();
        for (init, ws, wm) in [
            (Keep, shared, signal),
            (SharedOnly, shared, [0.; 4]),
            (SignalOnly, [0.; 4], signal),
            (Zero, [0.; 4], [0.; 4]),
        ] {
            let reference = mod_weights(
                &weighted(&plain, ws)
                    .unwrap()
                    .with_suffix_modulation(channel)
                    .unwrap(),
                wm,
            )
            .unwrap();
            for assignment in [Aligned, BoundOrderControl] {
                let child = attach(&full, init, assignment);
                let expected = reference
                    .with_suffix_key_value_readout([1, 2], [0, 2], assignment)
                    .unwrap();
                assert_eq!(child.to_json().unwrap(), expected.to_json().unwrap());
                assert_eq!(
                    child.suffix_readout_weights().unwrap().map(f32::to_bits),
                    ws.map(f32::to_bits)
                );
                assert_eq!(
                    child.suffix_modulation_weights().unwrap().map(f32::to_bits),
                    wm.map(f32::to_bits)
                );
                assert_eq!(
                    child
                        .without_suffix_key_value_readout()
                        .unwrap()
                        .artifact_id(),
                    reference.artifact_id()
                );
                for v in [&view, &other] {
                    assert_eq!(
                        child.role_logits(v).unwrap(),
                        reference.role_logits(v).unwrap()
                    );
                }
                assert_eq!(
                    rehydrate(&child.to_json().unwrap()).unwrap().artifact_id(),
                    child.artifact_id()
                );
                assert!(child
                    .with_suffix_key_value_readout_init([1, 2], [0, 2], assignment, Zero)
                    .is_err());
            }
        }
        let legacy = full
            .with_suffix_key_value_readout([1, 2], [0, 2], Aligned)
            .unwrap();
        assert_eq!(
            legacy.artifact_id(),
            attach(&full, Keep, Aligned).artifact_id()
        );
        assert_eq!(full.to_json().unwrap(), saved);
    }
}
#[test]
fn init_never_creates_a_missing_channel_or_resets_an_invalid_parent() {
    let m = model();
    let p = prefix(&m);
    let v = p.bind_suffix(&[2, 2, 5, 4, 6, 1, 6], route()).unwrap();
    let plain = weighted(
        &residual(&v).with_suffix_readout(Position, Scope).unwrap(),
        [1., 2., 3., 4.],
    )
    .unwrap();
    let id = plain.artifact_id().to_owned();
    let attach = |mode| plain.with_suffix_key_value_readout_init([1, 2], [0, 2], Aligned, mode);
    assert!(attach(SignalOnly).is_err());
    assert_eq!(
        attach(SharedOnly).unwrap().artifact_id(),
        attach(Keep).unwrap().artifact_id()
    );
    let z = attach(Zero).unwrap();
    assert_eq!(z.suffix_readout_weights(), Some([0.; 4]));
    assert!(z.suffix_modulation_weights().is_none());
    assert!(plain
        .with_suffix_key_value_readout_init([2, 1], [0, 2], Aligned, Zero)
        .is_err());
    assert!(CausalLmSuffixKeyValueInit::from_name("infer").is_err());
    assert_eq!(CausalLmSuffixKeyValueInit::default(), Keep);
    assert_eq!(id, plain.artifact_id());
}
