use super::*;
#[path = "keyed_readout_continuation_alternatives_tests.rs"]
mod continuation_alternatives;
#[path = "keyed_readout_crossed_first_tests.rs"]
mod crossed_first;
#[path = "keyed_readout_rival_transition_tests.rs"]
mod rival_transitions;
#[path = "keyed_readout_source_plane_tests.rs"]
mod source_plane_training;

fn view(ids: &[usize]) -> NativeCausalLmBoundRoleReadout {
    view_on_route(ids, [2, 5])
}

fn view_on_route(
    ids: &[usize],
    [positive_id, negative_id]: [usize; 2],
) -> NativeCausalLmBoundRoleReadout {
    attach(load(), SITE)
        .with_forward_readout_storage(CausalLmForwardStorage::OriginalPacked)
        .prepare_bound_role_readout(
            SITE,
            ids,
            CAP,
            CausalLmTokenCueRoute {
                position: 0,
                positive_id,
                negative_id,
            },
            CausalLmRoleBinding {
                positions: [2, 4],
                axes: vec![0, 1, 2, 3],
            },
        )
        .unwrap()
}

fn original(v: &NativeCausalLmBoundRoleReadout) -> NativeCausalLmBoundRoleArtifact {
    NativeCausalLmBoundRoleArtifact::from_readouts(
        &[v],
        &[0.25, -0.375, 0.125, 0.5],
        &[0.125, -0.125, 0.25, -0.0625].repeat(4),
        16.,
        CausalLmRoleSite::Normalized,
    )
    .unwrap()
    .with_content_contrast(Some(CausalLmBoundRoleContentContrast {
        space: CausalLmBoundRoleContentSpace::FullWidth,
        radius: 0.5,
    }))
    .unwrap()
    .with_observed_content_prefix(1)
    .unwrap()
}

#[test]
fn foil_guard_vetoes_a_later_regression_despite_lower_mean_nll() {
    let v = view(&[2, 1, 7, 0, 3]);
    let prior = original(&v);
    let sample = v
        .prepare_continuation(&CausalLmBoundRoleContinuationPlan {
            targets: [(7, Some(10)), (7, None), (1, Some(0))]
                .into_iter()
                .map(|(token_id, foil_id)| CausalLmBoundRoleContinuationTarget {
                    token_id,
                    foil_id,
                })
                .collect(),
        })
        .unwrap();
    let mut plan =
        CausalLmBoundRoleNllPlan::from_json(br#"{"cases":[{}],"max_distance":0.015625}"#).unwrap();
    let trial = prior
        .propose_continuation_nll_step(&[&sample], &plan)
        .unwrap();
    assert_eq!(
        trial.report.status,
        CausalLmPairedRoleCommonStatus::Accepted
    );
    let accepted = trial.artifact.unwrap();
    let check = &trial.report.checks[0];
    let after = check.trial.as_ref().unwrap();
    let gain = |i: usize| {
        after.steps[i].foil.as_ref().unwrap().margin
            - check.before.steps[i].foil.as_ref().unwrap().margin
    };
    assert!(check.nll_gain.unwrap() > 0.);
    assert!(gain(0) > 0. && after.steps[1].foil.is_none() && gain(2) < 0.);
    assert_eq!(check.min_foil_gain, Some(gain(2)));

    plan.cases[0].protect_foils = true;
    let veto = prior
        .propose_continuation_nll_step(&[&sample], &plan)
        .unwrap();
    assert_eq!(
        veto.report.status,
        CausalLmPairedRoleCommonStatus::WouldRegress
    );
    assert!(veto.artifact.is_none());
    assert!(veto.report.candidate_artifact_id.is_none());
    let blocked = &veto.report.checks[0];
    assert_eq!(
        blocked.trial.as_ref().unwrap().artifact_id,
        accepted.artifact_id()
    );
    assert_eq!(blocked.nll_gain, check.nll_gain);
    assert_eq!(blocked.min_foil_gain, check.min_foil_gain);
}

fn probe_matrix(
    a: &NativeCausalLmBoundRoleArtifact,
    role: &[f32],
) -> NativeCausalLmBoundRoleArtifact {
    use sha2::{Digest, Sha256};
    let old = serde_json::to_string(
        &a.role_parameters()
            .iter()
            .map(|x| x.to_bits())
            .collect::<Vec<_>>(),
    )
    .unwrap();
    let new = serde_json::to_string(&role.iter().map(|x| x.to_bits()).collect::<Vec<_>>()).unwrap();
    let wire = a.to_json().unwrap().replace(
        &format!("\"role_bits\":{old}"),
        &format!("\"role_bits\":{new}"),
    );
    let id = format!("sha256:{:x}", Sha256::digest(wire.as_bytes()));
    NativeCausalLmBoundRoleArtifact::from_json(wire.as_bytes(), &id).unwrap()
}

#[test]
fn centered_decision_pair_removes_common_bias_and_matches_finite_differences() {
    use sha2::{Digest, Sha256};
    let v = view(&[2, 1, 7, 0, 3, 4]);
    let prior = original(&v);
    let make = |noun, target, foil| {
        v.prepare_continuation(&CausalLmBoundRoleContinuationPlan {
            targets: vec![
                CausalLmBoundRoleContinuationTarget {
                    token_id: noun,
                    foil_id: None,
                },
                CausalLmBoundRoleContinuationTarget {
                    token_id: target,
                    foil_id: Some(foil),
                },
            ],
        })
        .unwrap()
    };
    let (a, b) = (make(7, 1, 2), make(3, 2, 1));
    let release = Some(CausalLmBoundRoleRelease {
        hold_steps: 1,
        fade_steps: 3,
        final_scale: 0.,
    });
    let bank = prior
        .with_decision_landmarks(
            &[&a, &b],
            CausalLmDecisionLandmarkPlan {
                decision: 2,
                sharpness: 4.,
                basis: CausalLmDecisionBasis::Uniform,
                scope: CausalLmDecisionScope::Selected,
            },
        )
        .unwrap();
    let common = a
        .propose_decision_landmark_step(&bank, 2, release, 0.25)
        .unwrap()
        .artifact
        .unwrap();
    assert!(common
        .with_decision_landmark_policy(
            CausalLmDecisionBasis::Angular,
            CausalLmDecisionScope::Selected
        )
        .unwrap()
        .with_centered_decision_residual()
        .is_err());
    let flat = a
        .propose_centered_decision_pair(&b, &common, 2, release, 1., 0.05)
        .unwrap();
    assert_eq!(
        flat.report.status,
        CausalLmPairedRoleCommonStatus::NoActiveGradient
    );
    assert_eq!(flat.report.gradient_l2, 0.);
    let split = common.with_centered_decision_residual().unwrap();
    assert!(split
        .to_json()
        .unwrap()
        .contains("spiraltorch.bound_role_artifact.v9"));
    assert!(a
        .propose_decision_landmark_step(&split, 2, release, 0.05)
        .is_err());
    let bad = make(3, 2, 4);
    assert!(a
        .score_centered_decision_pair(&bad, &split, 2, release, 0.5)
        .is_err());
    assert!(a
        .score_centered_decision_pair(&b, &split, 2, release, f64::NAN)
        .is_err());
    let step = a
        .propose_centered_decision_pair(&b, &split, 2, release, 0., 1. / 64.)
        .unwrap();
    let trained = step.artifact.unwrap();
    assert_eq!(
        trained
            .without_centered_decision_residual()
            .unwrap()
            .to_json()
            .unwrap(),
        common.to_json().unwrap()
    );
    assert_eq!(
        trained.without_decision_landmarks().unwrap().artifact_id(),
        prior.artifact_id()
    );
    let off = trained
        .with_centered_decision_policy(CausalLmCenteredDecisionPolicy::Muted)
        .unwrap();
    let flip = trained
        .with_centered_decision_policy(CausalLmCenteredDecisionPolicy::Reversed)
        .unwrap();
    for c in [&a, &b] {
        assert_eq!(
            c.decision_logits(&trained, 1, release).unwrap(),
            c.decision_logits(&common, 1, release).unwrap()
        );
        assert_eq!(
            c.decision_logits(&off, 2, release).unwrap(),
            c.decision_logits(&common, 2, release).unwrap()
        );
        assert_ne!(
            c.decision_logits(&flip, 2, release).unwrap(),
            c.decision_logits(&trained, 2, release).unwrap()
        );
    }
    let wire = trained.to_json().unwrap();
    let val: serde_json::Value = serde_json::from_str(&wire).unwrap();
    let bits: Vec<u32> =
        serde_json::from_value(val["decision_landmarks"]["centered"]["coefficient_bits"].clone())
            .unwrap();
    let field = serde_json::to_string(&bits).unwrap();
    let altered = |j: usize, d: f32| {
        let mut w = bits.clone();
        w[j] = (f32::from_bits(w[j]) + d).to_bits();
        let s = wire.replace(
            &format!("\"coefficient_bits\":{field}"),
            &format!(
                "\"coefficient_bits\":{}",
                serde_json::to_string(&w).unwrap()
            ),
        );
        assert_ne!(s, wire);
        let id = format!("sha256:{:x}", Sha256::digest(s.as_bytes()));
        NativeCausalLmBoundRoleArtifact::from_json(s.as_bytes(), &id).unwrap()
    };
    for mix in [0., 0.5, 1.] {
        let score = a
            .score_centered_decision_pair(&b, &trained, 2, release, mix)
            .unwrap();
        let ab = a.test_centered_pair_direction(&b, &trained, 2, release, mix);
        let ba = b.test_centered_pair_direction(&a, &trained, 2, release, mix);
        assert_eq!(
            score.objective,
            b.score_centered_decision_pair(&a, &trained, 2, release, mix)
                .unwrap()
                .objective
        );
        let (mut err, mut mass) = (0., 0.);
        for j in 0..bits.len() {
            assert!((ab[j] - ba[j]).abs() < 1e-12);
            let h = 1. / 64.;
            let f = |d| {
                a.score_centered_decision_pair(&b, &altered(j, d), 2, release, mix)
                    .unwrap()
                    .objective
            };
            let num = (f(-h) - f(h)) / (2. * f64::from(h));
            err += (num - ab[j]).powi(2);
            mass += num * num;
        }
        assert!(
            mass > 0. && (err / mass).sqrt() < 0.005,
            "{mix} {err}/{mass}"
        );
    }
}

#[test]
fn decision_landmarks_keep_first_prediction_and_train_only_the_chosen_row() {
    use CausalLmDecisionBasis::*;
    use CausalLmDecisionScope::*;
    let ids = [2, 1, 7, 0, 3, 4];
    let v = view(&ids).observe_companions(&ids, [1, 3], 1, 3).unwrap();
    let base = original(&v).with_companion_link(&v).unwrap();
    let prep = |tokens: [usize; 3]| {
        v.prepare_continuation(&CausalLmBoundRoleContinuationPlan {
            targets: tokens
                .map(|token_id| CausalLmBoundRoleContinuationTarget {
                    token_id,
                    foil_id: None,
                })
                .to_vec(),
        })
        .unwrap()
    };
    let a = prep([7, 1, 2]);
    let alt = prep([7, 4, 3]);
    let b = prep([3, 1, 2]);
    let plan = CausalLmDecisionLandmarkPlan {
        decision: 2,
        sharpness: 4.,
        basis: Angular,
        scope: Selected,
    };
    let fit = base.with_decision_landmarks(&[&a, &b], plan).unwrap();
    assert_eq!(
        fit.artifact_id(),
        base.with_decision_landmarks(&[&alt, &b], plan)
            .unwrap()
            .artifact_id()
    );
    assert!(base.with_decision_landmarks(&[&a, &alt], plan).is_err());
    assert!(fit.with_decision_landmarks(&[&a, &b], plan).is_err());
    let release = Some(CausalLmBoundRoleRelease {
        hold_steps: 1,
        fade_steps: 3,
        final_scale: 0.,
    });
    let row = |x: &NativeCausalLmBoundRoleArtifact, i: usize| {
        a.decision_logits(x, i, release)
            .unwrap()
            .into_iter()
            .map(f32::to_bits)
            .collect::<Vec<_>>()
    };
    for i in 1..=3 {
        assert_eq!(row(&fit, i), row(&base, i));
    }
    assert!(a.score_decision(&fit, 0, release).is_err());
    assert!(a.score_decision(&fit, 4, release).is_err());
    assert!(a
        .propose_decision_landmark_step(&fit, 1, release, 0.25)
        .is_err());
    for basis in [Angular, Uniform] {
        let start = fit.with_decision_landmark_policy(basis, Selected).unwrap();
        let step = a
            .propose_decision_landmark_step(&start, 2, release, 0.25)
            .unwrap();
        assert_eq!(step.report.status, CausalLmPairedRoleCommonStatus::Accepted);
        assert!((step.report.trial_distance - 0.25).abs() < 1e-6);
        let trained = step.artifact.unwrap();
        let trial = step.report.trial.unwrap();
        assert!(trial.active && trial.nll < step.report.before.nll);
        assert!((trial.role_scale - 2. / 3.).abs() < 1e-6);
        if basis == Uniform {
            assert_eq!(trial.weights, vec![0.5, 0.5]);
        } else {
            assert!(trial.weights[0] > 0.99);
        }
        assert_eq!(row(&trained, 1), row(&base, 1));
        assert_ne!(row(&trained, 2), row(&base, 2));
        assert_eq!(row(&trained, 3), row(&base, 3));
        assert_eq!(
            a.decision_logits(&trained, 2, release).unwrap(),
            alt.decision_logits(&trained, 2, release).unwrap()
        );
        assert_eq!(trained.role_parameters(), base.role_parameters());
        assert_eq!(
            trained
                .without_decision_landmarks()
                .unwrap()
                .to_json()
                .unwrap(),
            base.to_json().unwrap()
        );
        let muted = trained.with_decision_landmark_policy(basis, Muted).unwrap();
        assert_eq!(row(&muted, 2), row(&base, 2));
        assert!(a
            .propose_decision_landmark_step(&muted, 2, release, 0.25)
            .unwrap()
            .artifact
            .is_none());
        let all = trained.with_decision_landmark_policy(basis, All).unwrap();
        assert_ne!(row(&all, 1), row(&base, 1));
        assert_eq!(row(&all, 2), row(&trained, 2));
        let wire = trained.to_json().unwrap();
        let restored =
            NativeCausalLmBoundRoleArtifact::from_json(wire.as_bytes(), trained.artifact_id())
                .unwrap();
        assert_eq!(row(&restored, 2), row(&trained, 2));
        let mut gen = trained.greedy_generator(&v, 3, &[]).unwrap();
        gen.step().unwrap();
        let (cp, id) = gen.checkpoint_with_id().unwrap();
        let mut resumed = restored
            .restore_generator(&v, cp.as_bytes(), &id, vec![])
            .unwrap();
        assert!(muted
            .restore_generator(&v, cp.as_bytes(), &id, vec![])
            .is_err());
        assert_eq!(gen.step().unwrap(), resumed.step().unwrap());
        // Differentiate the rounded deployed projection at the learned, nonzero rows.
        let values: serde_json::Value = serde_json::from_str(&wire).unwrap();
        let stored: Vec<u32> =
            serde_json::from_value(values["decision_landmarks"]["row_bits"].clone()).unwrap();
        let bits = serde_json::to_string(&stored).unwrap();
        let deriv = a.test_landmark_direction(&trained, 2, release);
        let (mut err, mut mass) = (0., 0.);
        for j in 0..stored.len() {
            let nll = |d| {
                use sha2::{Digest, Sha256};
                let mut changed = stored.clone();
                changed[j] = (f32::from_bits(changed[j]) + d as f32).to_bits();
                let patched = wire.replace(
                    &format!("\"row_bits\":{bits}"),
                    &format!("\"row_bits\":{}", serde_json::to_string(&changed).unwrap()),
                );
                assert_ne!(wire, patched);
                let hash = format!("sha256:{:x}", Sha256::digest(patched.as_bytes()));
                a.score_decision(
                    &NativeCausalLmBoundRoleArtifact::from_json(patched.as_bytes(), &hash).unwrap(),
                    2,
                    release,
                )
                .unwrap()
                .nll
            };
            let h = 1. / 64.;
            let num = (nll(-h) - nll(h)) / (2. * h);
            err += (num - deriv[j]).powi(2);
            mass += num * num;
        }
        assert!(
            mass > 0. && (err / mass).sqrt() < 0.005,
            "{basis:?}: {err}/{mass}"
        );
    }
}

#[test]
fn prefix_cue_parity_changes_the_applied_logits_and_not_the_frozen_prior() {
    use CausalLmPrefixCueCarrier::*;
    let x = [2, 1, 7, 0, 3, 4];
    let (a, opposite) = (view(&x), view_on_route(&x, [5, 2]));
    let b = view(&[2, 1, 7, 0, 3, 6]);
    let prior = NativeCausalLmBoundRoleArtifact::from_readouts(
        &[&a, &opposite],
        &[0.; 4],
        &[0.; 16],
        0.,
        CausalLmRoleSite::Normalized,
    )
    .unwrap();
    assert!(prior.with_prefix_cue_carrier(RouteEven).is_err());
    let frame = prior.with_prefix_rotation(&a, &b, "contextual").unwrap();
    let initial = frame.with_prefix_cue_carrier(RouteEven).unwrap();
    assert_eq!(
        initial.role_parameters().len(),
        a.role_values() + 2 * a.width()
    );
    assert_eq!(
        initial.without_prefix_cue_carrier().unwrap().artifact_id(),
        frame.artifact_id()
    );
    assert_eq!(
        prior.role_logits(&a).unwrap(),
        initial.role_logits(&a).unwrap()
    );
    let mut w = initial.role_parameters().to_vec();
    w[a.role_values()] = 2.;
    w[a.role_values() + 5] = -3.;
    let even = probe_matrix(&initial, &w);
    let odd = even.with_prefix_cue_carrier(RouteOdd).unwrap();
    let muted = odd.with_prefix_cue_carrier(Muted).unwrap();
    assert_eq!(
        muted
            .with_prefix_cue_carrier(RouteEven)
            .unwrap()
            .artifact_id(),
        even.artifact_id()
    );
    assert!(even.role_distance_to(&odd).is_err());
    let base = prior.role_logits(&a).unwrap();
    let displaced = even.role_logits(&a).unwrap();
    assert_ne!(displaced, base);
    assert_eq!(even.role_logits(&opposite).unwrap(), displaced);
    assert_eq!(odd.role_logits(&a).unwrap(), displaced);
    assert_ne!(odd.role_logits(&opposite).unwrap(), displaced);
    for v in [&a, &opposite] {
        assert_eq!(muted.role_logits(v).unwrap(), base);
        assert_eq!(
            even.with_prefix_rotation_mode("static")
                .unwrap()
                .role_logits(v)
                .unwrap(),
            base
        );
    }
    assert_eq!(
        even.without_prefix_rotation().unwrap().artifact_id(),
        prior.artifact_id()
    );
    assert_eq!(
        even.without_prefix_cue_carrier().unwrap().artifact_id(),
        frame.artifact_id()
    );
    let wire = even.to_json().unwrap();
    assert!(wire.contains("spiraltorch.bound_role_artifact.v7"));
    let imported =
        NativeCausalLmBoundRoleArtifact::from_json(wire.as_bytes(), even.artifact_id()).unwrap();
    assert_eq!(imported.role_logits(&opposite).unwrap(), displaced);
    let mut gen = imported.greedy_generator(&opposite, 3, &[]).unwrap();
    gen.step().unwrap();
    let (cp, id) = gen.checkpoint_with_id().unwrap();
    assert!(odd
        .restore_generator(&opposite, cp.as_bytes(), &id, vec![])
        .is_err());
    let mut resumed = even
        .restore_generator(&opposite, cp.as_bytes(), &id, vec![])
        .unwrap();
    assert_eq!(gen.step().unwrap(), resumed.step().unwrap());
}

#[test]
fn identical_bound_keys_can_learn_a_paired_cue_without_lexical_gradients() {
    use CausalLmPrefixCueCarrier::*;
    let (x, y) = ([5, 1, 7, 0, 7, 4], [5, 1, 7, 0, 7, 6]);
    let (a, b) = (view(&x), view(&y));
    assert_eq!(a.features(), &[0.; 4]);
    let prior = original(&a);
    let pair = prior
        .prepare_matched_contrast(&a, &b, &x, &y, [7, 1])
        .unwrap();
    let frame = prior.with_prefix_rotation(&a, &b, "contextual").unwrap();
    for off in [&frame, &frame.with_prefix_cue_carrier(Muted).unwrap()] {
        let step = pair.propose(off, 0.5, 1. / 64.).unwrap();
        assert_eq!(
            step.report.status,
            CausalLmPairedRoleCommonStatus::NoActiveGradient
        );
        assert!(step.artifact.is_none());
    }
    for m in [RouteEven, RouteOdd] {
        let origin = frame.with_prefix_cue_carrier(m).unwrap();
        let weights = (0..origin.role_parameters().len())
            .map(|i| (i as f32 - 11.) / 8.)
            .collect::<Vec<_>>();
        let trained = probe_matrix(&origin, &weights);
        for mix in [0., 0.5, 1.] {
            let dir = pair.test_direction(&trained, mix);
            assert!(dir[..a.role_values()].iter().all(|v| *v == 0.));
            let (mut err, mut norm) = (0., 0.);
            for j in a.role_values()..dir.len() {
                let h = 1. / 128.;
                let val = |d| {
                    let mut w = weights.clone();
                    w[j] += d;
                    pair.score(&probe_matrix(&origin, &w), mix)
                        .unwrap()
                        .objective
                };
                let num = (val(-h) - val(h)) / (2. * f64::from(h));
                err += (num - dir[j]).powi(2);
                norm += num * num;
            }
            assert!(
                norm > 0. && (err / norm).sqrt() < 0.004,
                "{m:?} {mix} {err}/{norm}"
            );
        }
        let first = pair
            .propose(&origin, 0.5, 1. / 64.)
            .unwrap()
            .artifact
            .unwrap();
        assert!(first.role_parameters()[..a.role_values()]
            .iter()
            .all(|v| *v == 0.));
        assert!(first.role_parameters()[a.role_values()..]
            .iter()
            .any(|v| *v != 0.));
        let again = prior
            .prepare_matched_contrast(&view(&x), &view(&y), &x, &y, [7, 1])
            .unwrap();
        let recovered = NativeCausalLmBoundRoleArtifact::from_json(
            first.to_json().unwrap().as_bytes(),
            first.artifact_id(),
        )
        .unwrap();
        let next = |p: &NativeCausalLmPreparedBoundRoleMatch, artifact| {
            serde_json::to_value(p.propose(artifact, 0.5, 1. / 64.).unwrap().report).unwrap()
        };
        assert_eq!(next(&pair, &first), next(&again, &recovered));
    }
}

#[test]
fn prefix_rotation_preserves_prior_and_recomputes_on_the_live_causal_row() {
    let v = view(&[2, 1, 7, 0, 3]);
    let w = v.with_suffix(&[7]).unwrap();
    let prior = original(&v);
    assert!(prior.with_prefix_rotation(&v, &v, "static").is_err());
    assert!(prior.with_prefix_rotation(&v, &w, "automatic").is_err());
    assert!(prior
        .with_prefix_rotation(&v, &w.reversed_binding().unwrap(), "contextual")
        .is_err());
    let live = prior.with_prefix_rotation(&v, &w, "contextual").unwrap();
    assert!(live.with_prefix_rotation(&v, &w, "contextual").is_err());
    let fixed = live.with_prefix_rotation_mode("static").unwrap();
    assert_eq!(
        fixed.to_json().unwrap(),
        prior
            .with_prefix_rotation(&v, &w, "static")
            .unwrap()
            .to_json()
            .unwrap()
    );
    assert!(live.role_distance_to(&fixed).is_err());
    assert_eq!(
        live.without_prefix_rotation().unwrap().to_json().unwrap(),
        prior.to_json().unwrap()
    );
    for (i, site) in [&v, &w].into_iter().enumerate() {
        let (c, s, f) = live.prefix_rotation_observation(site).unwrap();
        assert!((c - std::f64::consts::FRAC_1_SQRT_2).abs() < 1e-6);
        assert!((s - [-c, c][i]).abs() < 1e-6);
        let norm = |x: &[f32]| x.iter().map(|&x| f64::from(x).powi(2)).sum::<f64>();
        assert!((norm(&f) - norm(site.features())).abs() < 1e-7);
        assert_eq!(
            fixed.prefix_rotation_observation(site).unwrap(),
            (1., 0., site.features().to_vec())
        );
        for a in [&live, &fixed] {
            let bits = |x: Vec<f32>| x.into_iter().map(f32::to_bits).collect::<Vec<_>>();
            assert_eq!(
                bits(a.role_logits_after(site, i).unwrap()),
                bits(prior.role_logits_after(site, i).unwrap())
            );
        }
    }
    let matrix: Vec<_> = (0..v.role_values())
        .map(|j| (j as f32 - 4.) / 16.)
        .collect();
    let learned = probe_matrix(&live, &matrix);
    let counter = learned.with_prefix_rotation_mode("static").unwrap();
    assert_eq!(counter.role_parameters(), learned.role_parameters());
    assert_ne!(
        learned.role_logits(&v).unwrap(),
        counter.role_logits(&v).unwrap()
    );
    let mut cursor = learned.greedy_generator(&v, 4, &[]).unwrap();
    let mut site = v.clone();
    for i in 0..4 {
        let (wire, id) = cursor.checkpoint_with_id().unwrap();
        assert!(counter
            .restore_generator(&v, wire.as_bytes(), &id, vec![])
            .is_err());
        let mut replay = learned
            .restore_generator(&v, wire.as_bytes(), &id, vec![])
            .unwrap();
        let z = learned.role_logits_after(&site, i).unwrap();
        let step = cursor.step().unwrap().unwrap();
        assert_eq!(step, replay.step().unwrap().unwrap());
        assert_eq!(f64::from(z[step.token_id]), step.logit);
        if i < 3 {
            site = site.with_suffix(&[step.token_id]).unwrap();
        }
    }
}

#[test]
fn prefix_rotation_training_gradient_matches_multistep_finite_differences() {
    let low = view(&[2, 1, 7, 0, 3]);
    let high = low.with_suffix(&[7]).unwrap();
    let prior = original(&low);
    let sample = low
        .prepare_continuation(&CausalLmBoundRoleContinuationPlan {
            targets: [7, 4]
                .map(|token_id| CausalLmBoundRoleContinuationTarget {
                    token_id,
                    foil_id: None,
                })
                .to_vec(),
        })
        .unwrap();
    let plan = CausalLmBoundRoleNllPlan {
        cases: vec![CausalLmBoundRoleNllCase {
            role_release: None,
            guard_only: false,
            protect_foils: false,
        }],
        max_distance: 0.015625,
    };
    for mode in ["contextual", "static"] {
        let origin = prior.with_prefix_rotation(&low, &high, mode).unwrap();
        let result = origin
            .propose_continuation_nll_step(&[&sample], &plan)
            .unwrap();
        let next = result.artifact.unwrap();
        let mut numer = Vec::new();
        for j in 0..low.role_values() {
            let score = |delta| {
                let mut row = vec![0.; low.role_values()];
                row[j] = delta;
                sample
                    .score(&probe_matrix(&origin, &row), None)
                    .unwrap()
                    .mean_nll
            };
            let h = 1. / 256.;
            numer.push((score(-h) - score(h)) / (2. * f64::from(h)));
        }
        let dir = next.role_parameters();
        let dot: f64 = numer.iter().zip(dir).map(|(a, &b)| a * f64::from(b)).sum();
        let product = (numer.iter().map(|x| x * x).sum::<f64>()
            * dir.iter().map(|&x| f64::from(x).powi(2)).sum::<f64>())
        .sqrt();
        assert!(dot / product > 0.999, "{mode}: {}", dot / product);
        assert_eq!(
            next.without_prefix_rotation().unwrap().to_json().unwrap(),
            prior.to_json().unwrap()
        );
    }
}

#[test]
fn matched_prefix_scores_are_reference_relative_and_static_interaction_cancels() {
    let x = [2, 1, 7, 0, 3, 4];
    let y = [2, 1, 7, 0, 3, 6];
    let (a, b) = (view(&x), view(&y));
    let prior = original(&a);
    let task = prior
        .prepare_matched_contrast(&a, &b, &x, &y, [7, 1])
        .unwrap();
    assert!(prior
        .prepare_matched_contrast(&a, &a, &x, &x, [7, 1])
        .is_err());
    assert!(prior
        .prepare_matched_contrast(&a, &b, &y, &x, [7, 1])
        .is_err());
    assert!(prior
        .prepare_matched_contrast(&a, &b, &x, &y, [7, 7])
        .is_err());
    let multi = [2, 1, 7, 1, 3, 6];
    assert!(prior
        .prepare_matched_contrast(&a, &view(&multi), &x, &multi, [7, 1])
        .is_err());
    let key = [2, 1, 8, 0, 3, 4];
    assert!(prior
        .prepare_matched_contrast(&a, &view(&key), &x, &key, [7, 1])
        .is_err());
    let other_seg = view(&x[..5]).with_suffix(&y[5..]).unwrap();
    assert!(prior
        .prepare_matched_contrast(&a, &other_seg, &x, &y, [7, 1])
        .is_err());
    let pair = prior.with_prefix_rotation(&a, &b, "contextual").unwrap();
    let fixed = pair.with_prefix_rotation_mode("static").unwrap();
    let zero = task.score(&pair, 0.5).unwrap();
    assert_eq!(zero.reference_logits, zero.logits);
    assert_eq!(zero.interaction, 0.);
    assert!((zero.contrast_nll - std::f64::consts::LN_2).abs() < 1e-15);
    for (k, v) in [&a, &b].into_iter().enumerate() {
        let t = zero.target_ids[k];
        let c = v
            .prepare_continuation(&CausalLmBoundRoleContinuationPlan {
                targets: vec![CausalLmBoundRoleContinuationTarget {
                    token_id: t,
                    foil_id: None,
                }],
            })
            .unwrap();
        assert_eq!(zero.nll[k], c.score(&pair, None).unwrap().mean_nll);
    }
    assert!(task.score(&prior, 0.).is_err());
    assert!(task.score(&pair, f64::NAN).is_err());
    let different = prior
        .with_content_contrast(None)
        .unwrap()
        .with_prefix_rotation(&a, &b, "contextual")
        .unwrap();
    assert!(task.propose(&different, 0.5, 0.1).is_err());
    let off = task.propose(&fixed, 1., 0.125).unwrap();
    assert_eq!(off.report.interaction_gradient_l2, 0.);
    assert!(off.artifact.is_none());
    assert_eq!(
        off.report.status,
        CausalLmPairedRoleCommonStatus::NoActiveGradient
    );
    let ce = task
        .propose(&fixed, 0., 0.015625)
        .unwrap()
        .artifact
        .unwrap();
    let mixed = task
        .propose(&fixed, 0.5, 0.015625)
        .unwrap()
        .artifact
        .unwrap();
    assert_eq!(ce.artifact_id(), mixed.artifact_id());
    assert_eq!(
        task.propose(&pair, 0.5, 0.).unwrap().report.status,
        CausalLmPairedRoleCommonStatus::RoundedToOrigin
    );
}

#[test]
fn matched_coupled_loss_gradient_matches_finite_differences_away_from_the_reference() {
    let (x, y) = ([2, 1, 7, 0, 3, 4], [2, 1, 7, 0, 3, 6]);
    let (a, b) = (view(&x), view(&y));
    let prior = original(&a);
    let forward = prior
        .prepare_matched_contrast(&a, &b, &x, &y, [7, 1])
        .unwrap();
    let reverse = prior
        .prepare_matched_contrast(&b, &a, &y, &x, [1, 7])
        .unwrap();
    assert_ne!(forward.preparation_id(), reverse.preparation_id());
    let initial = prior.with_prefix_rotation(&a, &b, "contextual").unwrap();
    let weights = (0..a.role_values())
        .map(|j| (j as f32 - 6.) * 0.1875)
        .collect::<Vec<_>>();
    let origin = probe_matrix(&initial, &weights);
    for mix in [0., 0.5, 1.] {
        let before = forward.score(&origin, mix).unwrap();
        assert!(before.interaction.abs() > 1e-5);
        let q = reverse.score(&origin, mix).unwrap();
        assert_eq!(q.interaction, before.interaction);
        assert_eq!(q.objective, before.objective);
        let dir = forward.test_direction(&origin, mix);
        let h = 1. / 128.;
        let mut num = Vec::new();
        for j in 0..weights.len() {
            let score = |d| {
                let mut w = weights.clone();
                w[j] += d;
                forward
                    .score(&probe_matrix(&initial, &w), mix)
                    .unwrap()
                    .objective
            };
            num.push((score(-h) - score(h)) / (2. * f64::from(h)));
        }
        let error = dir
            .iter()
            .zip(&num)
            .map(|(x, y)| (x - y).powi(2))
            .sum::<f64>()
            .sqrt();
        let norm = num.iter().map(|x| x * x).sum::<f64>().sqrt();
        assert!(error / norm < 0.003, "{mix}: {error}/{norm}");
        let step = forward.propose(&origin, mix, 0.015625).unwrap();
        assert!(step.report.interaction_gradient_l2 > 0.);
        if let Some(next) = step.artifact {
            let trial = forward.score(&next, mix).unwrap();
            assert_eq!(trial.objective, step.report.trial.unwrap().objective);
            assert!(trial.mean_nll <= before.mean_nll && trial.objective < before.objective);
            assert_eq!(
                next.without_prefix_rotation().unwrap().artifact_id(),
                prior.artifact_id()
            );
        }
    }
}

#[test]
fn causal_companion_has_one_trigger_two_columns_and_no_lookahead() {
    let model = attach(load(), SITE);
    let inputs = model.token.gather_rows(&[1, 0]).unwrap();
    let (a, b) = inputs.data().split_at(model.config.width);
    let delta: Vec<_> = a
        .iter()
        .zip(b)
        .map(|(&a, &b)| f64::from(a) - f64::from(b))
        .collect();
    let length = delta.iter().map(|v| v * v).sum::<f64>().sqrt();
    let head = model.head.as_slice();
    let w = model.config.width;
    let half = delta
        .iter()
        .enumerate()
        .map(|(i, d)| (f64::from(head[w + i]) - f64::from(head[i])) * 0.5 * d / length)
        .sum::<f64>()
        * 0.5;
    assert!(half.abs() > 1e-6);
    for marker in [2, 5] {
        let ids = [marker, 1, 7, 0, 3];
        let v = view(&ids);
        let base = original(&v);
        for (positions, order) in [([1, 3], 1.), ([3, 1], -1.)] {
            let v = v.observe_companions(&ids, positions, 1, 3).unwrap();
            let linked = base.with_companion_link(&v).unwrap();
            assert_eq!(
                linked.role_logits(&v).unwrap(),
                base.role_logits(&v).unwrap()
            );
            for (key, sign) in [(7, 1.), (3, -1.), (4, 0.)] {
                let one = v.with_suffix(&[key]).unwrap();
                assert_eq!(
                    linked.role_logits_after(&one, 1).unwrap(),
                    base.role_logits_after(&one, 1).unwrap()
                );
                for two in [
                    one.with_suffix(&[4]).unwrap(),
                    v.with_suffix(&[key, 4]).unwrap(),
                ] {
                    let normal = base.role_logits_after(&two, 2).unwrap();
                    #[cfg(not(target_arch = "wasm32"))]
                    decoder::work_counts::take();
                    let actual = linked.role_logits_after(&two, 2).unwrap();
                    #[cfg(not(target_arch = "wasm32"))]
                    assert_eq!(decoder::work_counts::take(), [0, 0, 1]);
                    for id in 0..actual.len() {
                        let shift = match id {
                            1 => half * order * sign,
                            0 => -half * order * sign,
                            _ => 0.,
                        };
                        if shift == 0. {
                            assert_eq!(normal[id].to_bits(), actual[id].to_bits());
                        } else {
                            assert!(
                                (f64::from(actual[id]) - f64::from(normal[id]) - shift).abs()
                                    < 2e-6
                            );
                        }
                    }
                }
            }
        }
    }
    let ids = [2, 1, 7, 0, 3];
    let v = view(&ids);
    let base = original(&v);
    let later = v.observe_companions(&ids, [1, 3], 2, 3).unwrap();
    let linked = base.with_companion_link(&later).unwrap();
    let past = later.with_suffix(&[7, 4]).unwrap();
    assert_eq!(
        linked.role_logits_after(&past, 2).unwrap(),
        base.role_logits_after(&past, 2).unwrap()
    );
    for ids in [[2, 1, 7, 1, 3], [2, 1, 7, 0, 7]] {
        let v = view(&ids);
        let base = original(&v);
        let v = v.observe_companions(&ids, [1, 3], 1, 2).unwrap();
        let next = v.with_suffix(&[7]).unwrap();
        assert_eq!(
            base.with_companion_link(&v)
                .unwrap()
                .role_logits_after(&next, 1)
                .unwrap(),
            base.role_logits_after(&next, 1).unwrap()
        );
    }
}

#[test]
fn companion_pins_coordinates_clock_and_causal_cursor_across_restore() {
    let ids = [2, 1, 7, 0, 3];
    let v = view(&ids);
    let base = original(&v);
    assert!(v
        .observe_companions(&[2, 9, 7, 0, 3], [1, 3], 1, 3)
        .is_err());
    for (pos, key, apply) in [
        ([1, 1], 1, 3),
        ([1, 2], 1, 3),
        ([1, 5], 1, 3),
        ([1, 3], 0, 3),
        ([1, 3], 2, 2),
        ([1, 3], 2, 1025),
    ] {
        assert!(v.observe_companions(&ids, pos, key, apply).is_err());
    }
    let obs = v.observe_companions(&ids, [1, 3], 1, 3).unwrap();
    let swap = v.observe_companions(&ids, [3, 1], 1, 3).unwrap();
    let role = base.with_companion_link(&obs).unwrap();
    assert!(base.with_companion_link(&v).is_err());
    assert!(base
        .with_content_contrast(None)
        .unwrap()
        .with_companion_link(&obs)
        .is_err());
    assert!(role.role_logits(&swap).is_err());
    assert!(role.role_logits(&v).is_err());
    assert_ne!(
        base.with_companion_link(&swap).unwrap().artifact_id(),
        role.artifact_id()
    );
    assert_eq!(
        role.without_companion_link().unwrap().to_json().unwrap(),
        base.to_json().unwrap()
    );
    assert_eq!(
        role.with_content_contrast(None).unwrap().to_json().unwrap(),
        base.with_content_contrast(None).unwrap().to_json().unwrap()
    );
    let advanced = obs.with_suffix(&[7]).unwrap();
    assert!(role.role_logits_after(&advanced, 0).is_err());
    assert!(role.greedy_generator(&advanced, 2, &[]).is_err());
    let wire = role.to_json().unwrap();
    let obj: serde_json::Value = serde_json::from_str(&wire).unwrap();
    assert_eq!(obj["schema"], "spiraltorch.bound_role_artifact.v5");
    assert_eq!(
        obj["companion_link"],
        serde_json::json!({"positions":[1,3],"key_decision":1,"apply_decision":3})
    );
    let role =
        NativeCausalLmBoundRoleArtifact::from_json(wire.as_bytes(), role.artifact_id()).unwrap();
    let mut cursor = role.greedy_generator(&obs, 4, &[]).unwrap();
    let mut advanced = obs.clone();
    for i in 0..4 {
        let (wire, pin) = cursor.checkpoint_with_id().unwrap();
        assert!(role
            .restore_generator(&swap, wire.as_bytes(), &pin, vec![])
            .is_err());
        let mut replay = role
            .restore_generator(&obs, wire.as_bytes(), &pin, vec![])
            .unwrap();
        let expected = role.role_logits_after(&advanced, i).unwrap();
        let step = cursor.step().unwrap().unwrap();
        assert_eq!(replay.step().unwrap().unwrap(), step);
        assert_eq!(f64::from(expected[step.token_id]), step.logit);
        if i < 3 {
            advanced = advanced.with_suffix(&[step.token_id]).unwrap();
        }
    }
}

#[test]
fn endpoint_caps_pin_the_full_contract_and_preserve_boundary_artifact_ids() {
    let ids = [2, 1, 7, 0, 3];
    let v = view(&ids).observe_companions(&ids, [1, 3], 1, 3).unwrap();
    let origin = original(&v).with_companion_link(&v).unwrap();
    let weights = [-0.5, 0.125, 0.0625, -0.125].repeat(4);
    let base = NativeCausalLmBoundRoleArtifact::from_readouts(
        &[&v],
        &[0.25, -0.375, 0.125, 0.5],
        &weights,
        16.,
        CausalLmRoleSite::Normalized,
    )
    .unwrap();
    let endpoint = base
        .with_content_contrast(Some(CausalLmBoundRoleContentContrast {
            space: CausalLmBoundRoleContentSpace::FullWidth,
            radius: 0.5,
        }))
        .unwrap()
        .with_observed_content_prefix(1)
        .unwrap()
        .with_companion_link(&v)
        .unwrap();
    let distance = origin.role_distance_to(&endpoint).unwrap();
    assert!(distance > 1.);
    assert_eq!(distance, endpoint.role_distance_to(&origin).unwrap());
    let candidate = origin.role_toward(&endpoint, distance / 2.).unwrap();
    let attained = origin.role_distance_to(&candidate).unwrap();
    assert!(attained <= distance / 2. && attained > distance * 0.49999);
    assert_eq!(
        candidate.role_logits(&v).unwrap().len(),
        origin.role_logits(&v).unwrap().len()
    );
    assert_eq!(
        origin.role_toward(&endpoint, 0.).unwrap().artifact_id(),
        origin.artifact_id()
    );
    assert_eq!(
        origin
            .role_toward(&endpoint, distance * 2.)
            .unwrap()
            .artifact_id(),
        endpoint.artifact_id()
    );
    for wrong in [&base, &origin.without_companion_link().unwrap()] {
        assert!(origin.role_distance_to(wrong).is_err());
        assert!(origin.role_toward(wrong, 0.).is_err());
    }
    for invalid in [f64::NAN, f64::INFINITY, -1., f64::MAX] {
        assert!(origin.role_toward(&endpoint, invalid).is_err());
    }
}

fn indexed_head_calls(op: impl FnOnce()) -> Vec<(u64, u64)> {
    let (tx, rx) = std::sync::mpsc::channel();
    let previous = st_tensor::set_thread_meta_observer(Some(std::sync::Arc::new(move |e| {
        if e.op_name == "matmul_prepacked"
            && e.data
                .get("kernel")
                .is_some_and(|k| k == "cpu_readout_indexed_row")
        {
            tx.send((
                e.data["active_columns"].as_u64().unwrap(),
                e.data["inner"].as_u64().unwrap(),
            ))
            .unwrap();
        }
    })));
    op();
    st_tensor::set_thread_meta_observer(previous);
    rx.try_iter().collect()
}

#[test]
fn grouped_continuation_dispatch_respects_target_side_and_guard_only_cases() {
    let v = view(&[2, 1, 7, 0, 3]);
    let prior = original(&v);
    let sample = |ids: &[usize]| {
        v.prepare_continuation(&CausalLmBoundRoleContinuationPlan {
            targets: ids
                .iter()
                .map(|&token_id| CausalLmBoundRoleContinuationTarget {
                    token_id,
                    foil_id: Some(1),
                })
                .collect(),
        })
        .unwrap()
    };
    let mixed = sample(&[7, 4]);
    let outside = sample(&[4, 0]);
    let guard = sample(&[7, 3]);
    let plan = CausalLmBoundRoleNllPlan::from_json(
        br#"{"cases":[{},{"guard_only":true,"protect_foils":true}],"max_distance":0.015625}"#,
    )
    .unwrap();
    let c = CausalLmBoundRoleObjective::from_json(br#"{"bound_pair":"conditional"}"#).unwrap();
    let m = CausalLmBoundRoleObjective::from_json(br#"{"bound_pair":"membership"}"#).unwrap();
    let vocab = prior.role_logits(&v).unwrap().len() as u64;
    for (train, obj, n) in [
        (&mixed, Some(c), 1),
        (&mixed, Some(m), 0),
        (&outside, Some(c), 0),
        (&mixed, None, 0),
    ] {
        let calls = indexed_head_calls(|| {
            let u = prior
                .propose_continuation_nll_with_objective(&[train, &guard], &plan, obj)
                .unwrap();
            assert_eq!(u.report.active_training_cases, 1);
            assert_eq!(u.report.checks[1].before.foil_count, 2);
            train.score_with_objective(&prior, None, obj).unwrap();
        });
        assert_eq!(calls, vec![(2, vocab); n]);
    }
    // The second target is a member, but release reaches zero on that decision.
    let muted = sample(&[4, 7]);
    let hold=CausalLmBoundRoleNllPlan::from_json(br#"{"cases":[{"role_release":{"hold_steps":1,"fade_steps":1,"final_scale":0.0}}],"max_distance":0.015625}"#).unwrap();
    assert!(indexed_head_calls(|| {
        prior
            .propose_continuation_nll_with_objective(&[&muted], &hold, Some(c))
            .unwrap();
    })
    .is_empty());
}

#[test]
fn group_steps_use_observed_ids_and_never_bypass_full_nll() {
    let v = view(&[2, 1, 7, 0, 3]);
    let role = original(&v);
    let plan =
        CausalLmBoundRoleNllPlan::from_json(br#"{"cases":[{}],"max_distance":0.015625}"#).unwrap();
    for invalid in [
        r#"{"bound_pair":"invalid"}"#,
        r#"{"bound_pair":"membership","target":7}"#,
        r#"{"bound_pair":"conditional","mix":0.5,"rivals":1}"#,
    ] {
        assert!(CausalLmBoundRoleObjective::from_json(invalid.as_bytes()).is_err());
    }
    for name in ["membership", "conditional"] {
        let recipe = CausalLmBoundRoleObjective::from_json(
            format!(r#"{{"bound_pair":"{name}"}}"#).as_bytes(),
        )
        .unwrap();
        let mut accepted = [0; 2];
        for t in 0..role.role_logits(&v).unwrap().len() {
            let sample = v
                .prepare_continuation(&CausalLmBoundRoleContinuationPlan {
                    targets: vec![CausalLmBoundRoleContinuationTarget {
                        token_id: t,
                        foil_id: None,
                    }],
                })
                .unwrap();
            let baseline = sample.score(&role, None).unwrap();
            let update = role
                .propose_continuation_nll_with_objective(&[&sample], &plan, Some(recipe))
                .unwrap();
            let check = &update.report.checks[0];
            let row = check.before.steps[0].bound_pair.unwrap();
            assert_eq!(row.bound_ids, [7, 3]);
            assert_eq!(row.target_in_pair, [7, 3].contains(&t));
            assert_eq!(check.before.mean_nll, baseline.mean_nll);
            assert!((row.membership_nll + row.conditional_nll - baseline.mean_nll).abs() < 1e-12);
            assert_eq!(
                check.before.mean_objective_nll,
                Some(if name == "membership" {
                    row.membership_nll
                } else {
                    row.conditional_nll
                })
            );
            if let Some(next) = update.artifact {
                accepted[usize::from(row.target_in_pair)] += 1;
                assert!(check.nll_gain.unwrap() > 0. && check.objective_gain.unwrap() > 0.);
                let fresh = sample
                    .score_with_objective(&next, None, Some(recipe))
                    .unwrap();
                assert_eq!(
                    fresh.mean_objective_nll,
                    check.trial.as_ref().unwrap().mean_objective_nll
                );
            }
        }
        assert!(accepted.iter().all(|&n| n > 0), "{name}: {accepted:?}");
    }
}

#[test]
fn rival_learning_uses_deployed_full_vocab_and_keeps_unfiltered_nll_guards() {
    let ids = [2, 1, 7, 0, 3];
    let root = view(&ids);
    let v = root.observe_companions(&ids, [1, 3], 1, 3).unwrap();
    let role = original(&v).with_companion_link(&v).unwrap();
    let z = role.role_logits(&v).unwrap();
    let recipe = RivalCrossEntropy {
        rivals: 1,
        mix: 0.5,
    };
    let plan =
        CausalLmBoundRoleNllPlan::from_json(br#"{"cases":[{}],"max_distance":0.015625}"#).unwrap();
    let mut accepted_different = false;
    let mut tested_guard = false;
    for t in 0..z.len() {
        let sample = v
            .prepare_continuation(&CausalLmBoundRoleContinuationPlan {
                targets: vec![CausalLmBoundRoleContinuationTarget {
                    token_id: t,
                    foil_id: None,
                }],
            })
            .unwrap();
        let scored = sample
            .score_with_competition(&role, None, Some(recipe))
            .unwrap();
        let rivals: Vec<_> = (0..z.len()).filter(|&i| i != t).collect();
        let best = *rivals
            .iter()
            .min_by(|&&a, &&b| z[b].partial_cmp(&z[a]).unwrap().then(a.cmp(&b)))
            .unwrap();
        let row = scored.steps[0].competition.unwrap();
        let margin = f64::from(z[t]) - f64::from(z[best]);
        assert_eq!(row.strongest_rival_id, best);
        assert_eq!(row.target_minus_best_rival, margin);
        assert!((row.rival_nll - (-margin).exp().ln_1p()).abs() < 1e-12);
        assert_eq!(scored.mean_nll, sample.score(&role, None).unwrap().mean_nll);
        assert_eq!(
            scored.mean_objective_nll,
            Some((scored.mean_nll + row.rival_nll) * 0.5)
        );
        let plain = role
            .propose_continuation_nll_step(&[&sample], &plan)
            .unwrap();
        let zero = role
            .propose_continuation_nll_with_competition(
                &[&sample],
                &plan,
                Some(RivalCrossEntropy { mix: 0., ..recipe }),
            )
            .unwrap();
        assert_eq!(
            plain.report.candidate_artifact_id,
            zero.report.candidate_artifact_id
        );
        let update = role
            .propose_continuation_nll_with_competition(&[&sample], &plan, Some(recipe))
            .unwrap();
        if let Some(next) = update.artifact {
            let check = &update.report.checks[0];
            assert!(check.nll_gain.unwrap() > 0. && check.objective_gain.unwrap() > 0.);
            let fresh = sample
                .score_with_competition(&next, None, Some(recipe))
                .unwrap();
            assert_eq!(
                check.trial.as_ref().unwrap().mean_objective_nll,
                fresh.mean_objective_nll
            );
            assert_eq!(
                serde_json::to_value(check.before.steps[0].competition).unwrap(),
                serde_json::to_value(Some(row)).unwrap()
            );
            assert!(next.to_json().unwrap().contains("companion_link"));
            if !tested_guard {
                let trial_z = next.role_logits(&v).unwrap();
                let other = (0..z.len())
                    .find(|&i| {
                        TargetClassScore::from_logits(&trial_z, i).unwrap().nll
                            > TargetClassScore::from_logits(&z, i).unwrap().nll
                    })
                    .unwrap();
                let guard = v
                    .prepare_continuation(&CausalLmBoundRoleContinuationPlan {
                        targets: vec![CausalLmBoundRoleContinuationTarget {
                            token_id: other,
                            foil_id: None,
                        }],
                    })
                    .unwrap();
                let guarded = CausalLmBoundRoleNllPlan::from_json(
                    br#"{"cases":[{},{"guard_only":true}],"max_distance":0.015625}"#,
                )
                .unwrap();
                let refused = role
                    .propose_continuation_nll_with_competition(
                        &[&sample, &guard],
                        &guarded,
                        Some(recipe),
                    )
                    .unwrap();
                assert_eq!(
                    refused.report.status,
                    CausalLmPairedRoleCommonStatus::WouldRegress
                );
                assert_eq!(refused.report.active_training_cases, 1);
                assert!(refused.report.checks[1].nll_gain.unwrap() < 0.);
                assert!(refused.artifact.is_none());
                tested_guard = true;
            }
            accepted_different |=
                Some(next.artifact_id()) != plain.report.candidate_artifact_id.as_deref();
        }
    }
    assert!(accepted_different && tested_guard);
    assert!(CausalLmBoundRoleNllPlan::competition_from_json(br#"{"rivals":0,"mix":0.5}"#).is_err());
    assert!(CausalLmBoundRoleNllPlan::competition_from_json(
        br#"{"rivals":1,"mix":0.5,"target":2}"#
    )
    .is_err());
}

#[test]
fn companion_training_scores_only_after_the_key_and_keeps_the_mapping() {
    let [a, b] = [2, 5].map(|marker| {
        let ids = [marker, 1, 7, 0, 3];
        view(&ids).observe_companions(&ids, [1, 3], 1, 3).unwrap()
    });
    let base = original(&a);
    let linked = base.with_companion_link(&a).unwrap();
    let pairs = [[7, 3], [4, 4], [1, 0]];
    let prepared = [&a, &b]
        .into_iter()
        .enumerate()
        .map(|(j, v)| {
            v.prepare_continuation(&CausalLmBoundRoleContinuationPlan {
                targets: pairs
                    .iter()
                    .map(|ids| CausalLmBoundRoleContinuationTarget {
                        token_id: ids[j],
                        foil_id: (ids[0] != ids[1]).then_some(ids[1 - j]),
                    })
                    .collect(),
            })
            .unwrap()
        })
        .collect::<Vec<_>>();
    let release = CausalLmBoundRoleRelease {
        hold_steps: 1,
        fade_steps: 2,
        final_scale: 0.5,
    };
    let plan = CausalLmBoundRoleReleasePlan {
        role_release: release,
        target_pairs: pairs.to_vec(),
        max_distance: 0.015625,
    };
    let proposal = linked.propose_release_step(&a, &b, &plan).unwrap();
    for (j, prepared) in prepared.iter().enumerate() {
        let score = prepared.score(&linked, Some(release)).unwrap();
        let plain = prepared.score(&base, Some(release)).unwrap();
        let flat = prepared
            .score(
                &linked,
                Some(CausalLmBoundRoleRelease {
                    final_scale: 0.,
                    ..release
                }),
            )
            .unwrap();
        let muted = prepared
            .score(
                &base,
                Some(CausalLmBoundRoleRelease {
                    final_scale: 0.,
                    ..release
                }),
            )
            .unwrap();
        assert_eq!(flat.steps[2].nll, muted.steps[2].nll);
        assert_eq!(score.steps[0].nll, plain.steps[0].nll);
        assert_eq!(score.steps[1].nll, plain.steps[1].nll);
        assert_ne!(score.steps[2].nll, plain.steps[2].nll);
        for (i, check) in [0, 2].into_iter().zip(&proposal.report.step.checks) {
            assert_eq!(
                check.before_logits[j],
                [
                    score.steps[i].target_logit,
                    score.steps[i].foil.as_ref().unwrap().logit
                ]
            );
        }
        let update = linked
            .propose_continuation_nll_step(
                &[prepared],
                &CausalLmBoundRoleNllPlan {
                    cases: vec![CausalLmBoundRoleNllCase {
                        role_release: Some(release),
                        guard_only: false,
                        protect_foils: false,
                    }],
                    max_distance: 0.015625,
                },
            )
            .unwrap();
        let next = update.artifact.unwrap();
        assert_ne!(next.artifact_id(), linked.artifact_id());
        assert_eq!(update.report.checks[0].before.mean_nll, score.mean_nll);
        assert_eq!(
            update.report.checks[0].trial.as_ref().unwrap().mean_nll,
            prepared.score(&next, Some(release)).unwrap().mean_nll
        );
        assert!(update.report.checks[0].nll_gain.unwrap() > 0.);
        assert!(next.to_json().unwrap().contains("\"companion_link\""));
    }
}
