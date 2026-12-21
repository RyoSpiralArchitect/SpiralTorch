use super::*;
use CausalLmSuffixKeyValueAssignment::{Aligned, BoundOrderControl};
#[path = "keyed_readout_key_init_tests.rs"]
mod key_init_tests;
#[path = "keyed_readout_key_swap_tests.rs"]
mod key_swap_tests;
#[path = "keyed_readout_span_trajectory_tests.rs"]
mod span_trajectory_tests;

fn model() -> NativeCausalLm {
    let mut m = attach(load(), SITE);
    let n = m.config.positions;
    m.position = m
        .position
        .gather_rows(&(0..n + 8).map(|i| i % n).collect::<Vec<_>>())
        .unwrap();
    m.config.positions = n + 8;
    m
}
#[test]
fn prefix_key_spans_require_both_bound_observations_strictly_before_the_cue() {
    let m = model();
    let ids = [2, 2, 5, 2, 0, 4, 6, 1, 6];
    let binding = CausalLmRoleBinding {
        positions: [1, 2],
        axes: vec![0, 1, 2, 3],
    };
    let views = [0, 1, 2, 3].map(|position| {
        m.prepare_bound_role_readout(
            SITE,
            &ids,
            CAP,
            CausalLmTokenCueRoute {
                position,
                ..route()
            },
            binding.clone(),
        )
        .unwrap()
    });
    let role = NativeCausalLmBoundRoleArtifact::from_readouts(
        &views.iter().collect::<Vec<_>>(),
        &[0.; 4],
        &[0.; 16],
        1.,
        CausalLmRoleSite::Residual,
    )
    .unwrap()
    .with_suffix_readout(Position, Scope)
    .unwrap();
    let observed = role
        .with_observed_suffix_key_value_readout([0, 2], Aligned, CausalLmSuffixKeyValueInit::Keep)
        .unwrap();
    let observed_spans = observed.with_suffix_value_spans(0, 6, 2, true).unwrap();
    let role = role.with_suffix_value_spans(0, 6, 2, true).unwrap();
    let strict = role.with_span_prefix_keys(true).unwrap();
    for v in &views[..3] {
        assert!(role.role_logits(v).is_ok());
        assert!(strict.role_logits(v).is_err());
        assert!(v.observed_suffix_bound_keys().is_err());
        assert!(observed.role_logits(v).is_err());
        assert!(observed_spans.role_logits(v).is_err());
    }
    assert!(views[3].observed_suffix_bound_keys().is_ok());
    assert!(observed.role_logits(&views[3]).is_ok());
    assert!(observed_spans.role_logits(&views[3]).is_ok());
    let fork = m
        .prepare_bound_role_prefix(SITE, &ids[..3], CAP, binding)
        .unwrap()
        .bind_suffix_from_prefix_keys(&ids[3..], 3)
        .unwrap();
    assert_eq!(
        strict.role_logits(&views[3]).unwrap(),
        strict.role_logits(&fork).unwrap()
    );
}
#[test]
fn tail_values_cannot_select_their_own_header_keys() {
    let m = model();
    for first in [2, 3] {
        let view = m
            .prepare_bound_role_readout(
                SITE,
                &[2, 2, 5, 3, first, 6, 5, 6],
                CAP,
                CausalLmTokenCueRoute {
                    position: 0,
                    ..route()
                },
                CausalLmRoleBinding {
                    positions: [4, 6],
                    axes: vec![0, 1, 2, 3],
                },
            )
            .unwrap();
        assert!(view.observed_suffix_bound_keys().is_err());
    }
}
#[test]
fn cue_position_changes_a_physical_address_but_cache_segmentation_does_not() {
    let m = model();
    let p = prefix(&m);
    let ids = [2, 2, 5, 2, 4, 6, 1, 6];
    let [a, b] = [3, 4].map(|position| {
        p.bind_suffix(
            &ids,
            CausalLmTokenCueRoute {
                position,
                ..route()
            },
        )
        .unwrap()
    });
    let split = p
        .bind_suffix(&ids[..2], route())
        .unwrap()
        .with_suffix(&ids[2..])
        .unwrap();
    let parent = NativeCausalLmBoundRoleArtifact::from_readouts(
        &[&a, &b],
        &[0.; 4],
        &[0.; 16],
        1.,
        CausalLmRoleSite::Residual,
    )
    .unwrap();
    let role = parent
        .with_suffix_readout(Position, Scope)
        .unwrap()
        .with_suffix_key_value_readout([1, 2], [0, 2], Aligned)
        .unwrap();
    let ray = set_gains(&parent.with_source_plane().unwrap(), [0.5, -0.375]);
    let rows = [&a, &b, &split].map(|v| case(v, 4));
    for (other, valid) in [(1, true), (2, false)] {
        let pair = [&rows[0], &rows[other]];
        assert_eq!(
            role.propose_suffix_address_step(&pair, 0.125, CausalLmSuffixAddressFit::Joint)
                .is_ok(),
            valid
        );
        assert_eq!(ray.fit_source_plane_radius(&pair, 2., 0.).is_ok(), valid);
    }
}
#[test]
fn projected_fit_keeps_raw_credit_and_rejects_non_address_wires() {
    use CausalLmSuffixAddressFit::*;
    let m = model();
    let p = prefix(&m);
    let view = p.bind_suffix(&[2, 2, 5, 6, 4, 6, 1], route()).unwrap();
    let invalid = p.bind_suffix(&[2, 2, 5, 6, 4, 3, 1], route()).unwrap();
    let short = p.bind_suffix(&[2, 2, 6, 4, 6, 1], route()).unwrap();
    let row = case(&view, 4);
    let lex = residual(&view)
        .with_suffix_readout(Position, Scope)
        .unwrap();
    assert!(lex
        .propose_suffix_address_step(&[&row], 0.25, Joint)
        .is_err());
    for with_cue in [false, true] {
        let base = if with_cue {
            lex.with_suffix_modulation(Cue).unwrap()
        } else {
            rehydrate(&lex.to_json().unwrap()).unwrap()
        };
        let a = base
            .with_suffix_key_value_readout([1, 2], [1, 3], Aligned)
            .unwrap();
        let legacy = a.propose_suffix_readout_step(&[&row], 0.25).unwrap().report;
        assert!(legacy.address_step.is_none());
        for fit in [Joint, AddressOnly, ComplementOnly, EqualEnergy] {
            let u = a.propose_suffix_address_step(&[&row], 0.25, fit).unwrap();
            let h = u.report.address_step.as_ref().unwrap();
            assert_eq!(h.fit, fit);
            assert_eq!(h.witness_slots, [0, 2]);
            assert_eq!(u.report.logp_gradient, legacy.logp_gradient);
            assert_eq!(h.direction.len(), if with_cue { 8 } else { 4 });
            assert!(u.report.trial_nll.unwrap() < u.report.before_nll);
            let [na, nc] = h.trial_l2.unwrap();
            assert!((na.hypot(nc) - u.report.trial_distance).abs() < 1e-12);
            match fit {
                Joint => assert_eq!(u.report.deployed_id, legacy.deployed_id),
                AddressOnly => assert!(nc < 1e-7 && na > 0.24),
                ComplementOnly => assert!(na < 1e-7 && nc > 0.24),
                EqualEnergy => assert!((na - nc).abs() < 1e-7 && na > 0.1),
            }
        }
        for bad in [&invalid, &short] {
            assert!(a
                .propose_suffix_address_step(&[&case(bad, 4)], 0.25, Joint)
                .is_err());
        }
        assert!(a
            .propose_suffix_address_step(&[&row, &row], 0.25, Joint)
            .is_err());
    }
}
#[test]
fn address_is_anchored_and_sees_the_same_keys_across_physical_forks() {
    let m = model();
    let p = prefix(&m);
    let ids = [2, 2, 5, 4, 6, 1, 6];
    let v = p.bind_suffix(&ids, route()).unwrap();
    let lex = residual(&v)
        .with_suffix_readout(Position, Scope)
        .unwrap()
        .with_suffix_modulation(Cue)
        .unwrap();
    for (k, s) in [
        ([0, 2], [0, 2]),
        ([1, 9], [0, 2]),
        ([2, 2], [0, 2]),
        ([1, 2], [1, 4]),
        ([1, 2], [0, 0]),
    ] {
        assert!(lex.with_suffix_key_value_readout(k, s, Aligned).is_err());
    }
    let old = mod_weights(
        &weighted(&lex, [1., 2., 3., -1.]).unwrap(),
        [-0.25, 0.5, 1., 2.],
    )
    .unwrap();
    let a = old
        .with_suffix_key_value_readout([1, 2], [0, 2], Aligned)
        .unwrap();
    let raw = a.to_json().unwrap();
    assert!(raw.contains("artifact.v18"));
    assert_eq!(rehydrate(&raw).unwrap().artifact_id(), a.artifact_id());
    assert!(rehydrate(&raw.replace("artifact.v18", "artifact.v16")).is_err());
    assert!(rehydrate(&raw.replace("\"key_offsets\":[1,2]", "\"key_offsets\":[0,9]")).is_err());
    assert_eq!(
        a.without_suffix_key_value_readout().unwrap().artifact_id(),
        old.artifact_id()
    );
    assert!(
        a.without_suffix_occurrence_contrast().is_err() && a.without_suffix_modulation().is_err()
    );
    assert!(
        a.with_suffix_occurrence_contrast().is_err()
            && old.without_suffix_key_value_readout().is_err()
    );
    assert!(lex
        .with_suffix_occurrence_contrast()
        .unwrap()
        .without_suffix_key_value_readout()
        .is_err());
    assert_eq!(a.role_logits(&v).unwrap(), old.role_logits(&v).unwrap());
    let act = weighted(
        &lex.with_suffix_key_value_readout([1, 2], [0, 2], Aligned)
            .unwrap(),
        [0., 1., 0., -1.],
    )
    .unwrap();
    let plain = act.without_suffix_key_value_readout().unwrap();
    assert_ne!(act.role_logits(&v).unwrap(), plain.role_logits(&v).unwrap());
    let direct = m
        .prepare_bound_role_readout(
            SITE,
            &[7, 1, 3, 2, 2, 5, 4, 6, 1, 6],
            CAP,
            route(),
            CausalLmRoleBinding {
                positions: [0, 2],
                axes: vec![0, 1, 2, 3],
            },
        )
        .unwrap();
    let fork = p
        .bind_suffix(&ids[..2], route())
        .unwrap()
        .with_suffix(&ids[2..])
        .unwrap();
    assert_eq!(
        act.role_logits(&v).unwrap(),
        act.role_logits(&fork).unwrap()
    );
    assert_eq!(
        act.role_logits(&v).unwrap(),
        act.role_logits(&direct).unwrap()
    );
    for bad in [
        &[2, 2, 4, 6, 1, 6][..],
        &[2, 2, 5, 4, 3, 1, 6],
        &[2, 5, 5, 4, 6, 1, 6],
    ] {
        let off = p.bind_suffix(bad, route()).unwrap();
        assert_eq!(
            act.role_logits(&off).unwrap(),
            plain.role_logits(&off).unwrap()
        );
    }
}
#[test]
fn addressed_gradient_reverses_with_keys_or_assignment_and_matches_finite_differences() {
    let m = model();
    let p = prefix(&m);
    for (keys, polarity) in [([2, 5], 1.), ([5, 2], -1.)] {
        let ids = [2, keys[0], keys[1], 4, 6, 1, 6];
        let v = p.bind_suffix(&ids, route()).unwrap();
        let lex = residual(&v)
            .with_suffix_readout(Position, Scope)
            .unwrap()
            .with_suffix_modulation(Cue)
            .unwrap();
        let pair = p
            .prepare_suffix_position_pair(
                &ids,
                &[3, 4, 5, 6, 7, 8, 9],
                &[3, 4, 5, 7, 8, 9, 10],
                route(),
                4,
            )
            .unwrap();
        let lexical = pair.observe_credit(&lex).unwrap();
        // prefix() binds [7,3], so the reassignment control always swaps these two values.
        for (mode, sign) in [(Aligned, polarity), (BoundOrderControl, -polarity)] {
            let a = lex
                .with_suffix_key_value_readout([1, 2], [0, 2], mode)
                .unwrap();
            let obs = pair.observe_credit(&a).unwrap();
            for (side, c) in obs.views.iter().enumerate() {
                let g = lexical.views[side].logp_gradient;
                assert!((g[0] - g[2]).abs() > 1e-7);
                assert_eq!([c.logp_gradient[0], c.logp_gradient[2]], [g[0], g[2]]);
                assert!(
                    (c.logp_gradient[1] - c.logp_gradient[3] - sign * (g[0] - g[2])).abs() < 1e-12
                );
                for (i, d) in c
                    .logp_gradient
                    .iter()
                    .chain(&c.modulation_logp_gradient.unwrap())
                    .enumerate()
                {
                    let score = |eps| {
                        let mut ws = [0.; 4];
                        ws[i % 4] = eps;
                        let t = if i < 4 {
                            weighted(&a, ws)
                        } else {
                            mod_weights(&a, ws)
                        }
                        .unwrap();
                        let z = &pair.role_logits(&t).unwrap()[side];
                        let peak = f64::from(*z.iter().max_by(|x, y| x.total_cmp(y)).unwrap());
                        f64::from(z[4])
                            - peak
                            - z.iter()
                                .map(|x| (f64::from(*x) - peak).exp())
                                .sum::<f64>()
                                .ln()
                    };
                    assert!(
                        ((score(0.01) - score(-0.01)) / 0.02 - d).abs() < 4e-5,
                        "tap {i} side {side}"
                    );
                }
            }
        }
    }
}
