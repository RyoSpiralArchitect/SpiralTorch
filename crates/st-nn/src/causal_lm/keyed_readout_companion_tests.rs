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
