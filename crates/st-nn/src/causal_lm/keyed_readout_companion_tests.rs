use super::*;

fn view(ids: &[usize]) -> NativeCausalLmBoundRoleReadout {
    attach(load(), SITE)
        .with_forward_readout_storage(CausalLmForwardStorage::OriginalPacked)
        .prepare_bound_role_readout(
            SITE,
            ids,
            CAP,
            CausalLmTokenCueRoute {
                position: 0,
                positive_id: 2,
                negative_id: 5,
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
