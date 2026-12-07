use super::*;
use CausalLmSourcePlaneScope::{CueAnchors, CueAnchorsDistinctTail, CueAnchorsRepeatTail};

#[test]
fn post_cue_observation_is_segment_invariant_and_drives_training_and_inference() {
    let model =
        attach(load(), SITE).with_forward_readout_storage(CausalLmForwardStorage::OriginalPacked);
    let binding = CausalLmRoleBinding {
        positions: [0, 2],
        axes: vec![0, 1, 2, 3],
    };
    let route = CausalLmTokenCueRoute {
        position: 3,
        positive_id: 2,
        negative_id: 5,
    };
    let prefix = model
        .prepare_bound_role_prefix(SITE, &[7, 1, 3], CAP, binding.clone())
        .unwrap();
    let short = prefix.bind_suffix(&[2, 4], route).unwrap();
    let parent = residual(&short);
    let on = set_gains(&parent.with_source_plane().unwrap(), [0.5, 0.25])
        .with_source_plane_scope(CueAnchors)
        .unwrap();
    for (scope, wants_repeat) in [
        (CueAnchorsRepeatTail, true),
        (CueAnchorsDistinctTail, false),
    ] {
        let gate = on.with_source_plane_scope(scope).unwrap();
        assert_eq!(
            CausalLmSourcePlaneScope::from_name(scope.as_str()).unwrap(),
            scope
        );
        assert_eq!(
            gate.with_source_plane_scope(CueAnchors)
                .unwrap()
                .artifact_id(),
            on.artifact_id()
        );
        let saved = gate.to_json().unwrap();
        assert!(saved.contains("artifact.v13"));
        assert_eq!(rehydrate(&saved).unwrap().artifact_id(), gate.artifact_id());
        assert!(rehydrate(&saved.replace("artifact.v13", "artifact.v12")).is_err());
        for marker in [2, 5, 6] {
            for tail in [&[][..], &[4], &[4, 4], &[4, 6], &[4, 6, 6]] {
                let suffix = [&[marker][..], tail].concat();
                let ids = [&[7, 1, 3][..], &suffix].concat();
                let via = prefix.bind_suffix(&suffix, route).unwrap();
                let direct = model
                    .prepare_bound_role_readout(SITE, &ids, CAP, route, binding.clone())
                    .unwrap();
                let fork = if let Some((&last, rest)) = tail.split_last() {
                    prefix
                        .bind_suffix(&[&[marker][..], rest].concat(), route)
                        .unwrap()
                        .with_suffix(&[last])
                        .unwrap()
                } else {
                    via.clone()
                };
                let repeated = tail.windows(2).last().map(|q| q[0] == q[1]);
                let enable = marker != 6 && repeated == Some(wants_repeat);
                let expected = if enable { &on } else { &parent };
                for v in [&via, &direct, &fork] {
                    assert_eq!(
                        gate.role_logits(v).unwrap(),
                        expected.role_logits(v).unwrap()
                    );
                    let t = case(v, 6);
                    let u = t
                        .propose_source_plane_step(
                            &gate,
                            &[3, 6, 7],
                            CausalLmSourcePlaneObjective::Full,
                            None,
                            0.,
                        )
                        .unwrap();
                    assert_eq!(u.report.before.cue_anchor_matched, Some(marker != 6));
                    assert_eq!(u.report.before.post_cue_tail_repeated, repeated);
                    assert_eq!(u.report.before.tail_scope_applied, Some(enable));
                    if enable {
                        let base = t
                            .propose_source_plane_step(
                                &on,
                                &[3, 6, 7],
                                CausalLmSourcePlaneObjective::Full,
                                None,
                                0.,
                            )
                            .unwrap();
                        assert_eq!(u.report.logp_gradient, base.report.logp_gradient);
                        assert_ne!(u.report.logp_gradient, [0.; 2]);
                    } else {
                        assert_eq!(u.report.logp_gradient, [0.; 2]);
                        assert_eq!(
                            u.report.status,
                            CausalLmPairedRoleCommonStatus::NoActiveGradient
                        );
                    }
                }
            }
        }
        assert_eq!(
            gate.role_logits_after(&short, 1).unwrap(),
            parent.role_logits_after(&short, 1).unwrap()
        );
    }
}
