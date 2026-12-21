use super::*;
use sha2::{Digest, Sha256};

fn sample(
    v: &NativeCausalLmBoundRoleReadout,
    t: usize,
) -> NativeCausalLmPreparedBoundRoleContinuation {
    v.prepare_continuation(&CausalLmBoundRoleContinuationPlan {
        targets: vec![
            CausalLmBoundRoleContinuationTarget {
                token_id: t,
                foil_id: None,
            },
            CausalLmBoundRoleContinuationTarget {
                token_id: 2,
                foil_id: None,
            },
        ],
    })
    .unwrap()
}
fn gain(
    origin: &NativeCausalLmBoundRoleArtifact,
    xy: [f32; 2],
) -> CausalLmResult<NativeCausalLmBoundRoleArtifact> {
    let old = origin.to_json()?;
    let b = serde_json::to_string(&xy.map(f32::to_bits))?;
    let s = old.replace("\"gain_bits\":[0,0]", &format!("\"gain_bits\":{b}"));
    assert_ne!(old, s);
    let id = format!("sha256:{:x}", Sha256::digest(s.as_bytes()));
    NativeCausalLmBoundRoleArtifact::from_json(s.as_bytes(), &id)
}

#[test]
fn scored_generation_advances_once_and_returns_the_decoding_input() {
    let ids = [2, 1, 7, 0, 3, 4];
    let v = view(&ids);
    let base = NativeCausalLmBoundRoleArtifact::from_readouts(
        &[&v],
        &[0.125; 4],
        &[0.0625; 16],
        2.,
        CausalLmRoleSite::Normalized,
    )
    .unwrap();
    let a = gain(&base.with_source_plane().unwrap(), [0.25, -0.5]).unwrap();
    let cfg = CausalLmBoundRoleGenerationConfig::from_json(
        br#"{
        "max_new_tokens":3,"seed":71,"decoding":{"selection":"sample","top_k":3,
        "top_p":0.9,"distribution":{"kind":"softmax","temperature":0.7}},
        "role_release":{"hold_steps":1,"fade_steps":2,"final_scale":0}}"#,
    )
    .unwrap();
    let mut legacy = a.generator(&v, ids.to_vec(), cfg.clone()).unwrap();
    #[cfg(not(target_arch = "wasm32"))]
    {
        decoder::work_counts::take();
        decoder::work_counts::take_suffixes();
    }
    let first_scores = a.role_logits(&v).unwrap();
    let expected = (0..3)
        .map(|_| legacy.step().unwrap().unwrap())
        .collect::<Vec<_>>();
    #[cfg(not(target_arch = "wasm32"))]
    {
        assert_eq!(decoder::work_counts::take(), [0, 0, 4]);
        assert_eq!(decoder::work_counts::take_suffixes(), (2, 2));
    }
    let teacher = v
        .prepare_continuation(&CausalLmBoundRoleContinuationPlan {
            targets: expected
                .iter()
                .map(|e| CausalLmBoundRoleContinuationTarget {
                    token_id: e.token_id,
                    foil_id: None,
                })
                .collect(),
        })
        .unwrap();
    let expected_rows = (1..=3)
        .map(|n| teacher.decision_logits(&a, n, cfg.role_release).unwrap())
        .collect::<Vec<_>>();
    assert_eq!(expected_rows[0], first_scores);
    assert_ne!(first_scores, base.role_logits(&v).unwrap());
    let want_pin = legacy.checkpoint_with_id().unwrap();
    let mut cursor = a.generator(&v, ids.to_vec(), cfg).unwrap();
    #[cfg(not(target_arch = "wasm32"))]
    {
        decoder::work_counts::take();
        decoder::work_counts::take_suffixes();
    }
    let mut returned = Vec::new();
    for (step, want) in expected.iter().zip(&expected_rows) {
        let (seen, scores) = cursor.step_with_logits().unwrap().unwrap();
        assert_eq!(&seen, step);
        assert_eq!(scores.shape(), (1, want.len()));
        assert_eq!(seen.logit, f64::from(scores.data()[seen.token_id]));
        returned.push(scores);
    }
    assert!(cursor.step_with_logits().unwrap().is_none());
    #[cfg(not(target_arch = "wasm32"))]
    {
        assert_eq!(decoder::work_counts::take(), [0, 0, 3]);
        assert_eq!(decoder::work_counts::take_suffixes(), (2, 2));
    }
    assert_eq!(cursor.checkpoint_with_id().unwrap(), want_pin);
    for (row, target) in returned.iter().zip(&expected_rows) {
        assert!(row
            .data()
            .iter()
            .zip(target)
            .all(|(x, y)| x.to_bits() == y.to_bits()));
    }
    let first = a
        .greedy_generator(&v, 2, &[])
        .unwrap()
        .step_token_id()
        .unwrap()
        .unwrap();
    let mut eos = a.greedy_generator(&v, 2, &[first]).unwrap();
    let (event, _) = eos.step_with_logits().unwrap().unwrap();
    assert_eq!(event.finish_reason, Some("eos"));
    let stopped = eos.checkpoint_with_id().unwrap();
    assert!(eos.step_with_logits().unwrap().is_none());
    assert_eq!(eos.checkpoint_with_id().unwrap(), stopped);
}
#[test]
fn alternatives_share_only_the_origin_and_match_independent_training_steps() {
    let objectives = CausalLmSourcePlaneObjective::ALL;
    let v = view(&[2, 1, 7, 0, 3, 4]);
    let case = sample(&v, 6);
    let prior = NativeCausalLmBoundRoleArtifact::from_readouts(
        &[&v],
        &[0.125; 4],
        &[0.0625; 16],
        2.,
        CausalLmRoleSite::Normalized,
    )
    .unwrap();
    let a = gain(&prior.with_source_plane().unwrap(), [0.25, -0.125]).unwrap();
    let forms = [7, 6, 1, 3];
    let off = Some(CausalLmBoundRoleRelease {
        hold_steps: 0,
        fade_steps: 1,
        final_scale: 0.,
    });
    let faded = Some(CausalLmBoundRoleRelease {
        hold_steps: 0,
        fade_steps: 2,
        final_scale: 0.25,
    });
    let muted = a
        .with_source_plane_policy(CausalLmSourcePlanePolicy::Muted)
        .unwrap();
    for (plane, release, d) in [
        (&a, None, 0.125),
        (&a, faded, 0.125),
        (&a, None, 0.),
        (&a, off, 0.125),
        (&muted, None, 0.125),
    ] {
        let saved = plane.to_json().unwrap();
        #[cfg(not(target_arch = "wasm32"))]
        decoder::work_counts::take();
        let all = case
            .propose_source_plane_alternatives(plane, &forms, release, d)
            .unwrap();
        let trials = all.iter().filter(|u| u.report.trial.is_some()).count();
        #[cfg(not(target_arch = "wasm32"))]
        assert_eq!(decoder::work_counts::take(), [0, 0, 1 + trials]);
        for (o, u) in objectives.into_iter().zip(all) {
            let one = case
                .propose_source_plane_step(plane, &forms, o, release, d)
                .unwrap();
            assert_eq!(u.report.before.objective, o);
            assert_eq!(
                serde_json::to_vec(&u.report).unwrap(),
                serde_json::to_vec(&one.report).unwrap()
            );
            assert_eq!(
                u.artifact.as_ref().map(|a| a.artifact_id()),
                one.artifact.as_ref().map(|a| a.artifact_id())
            );
            if let Some(candidate) = u.artifact {
                assert_eq!(
                    candidate.without_source_plane().unwrap().to_json().unwrap(),
                    prior.to_json().unwrap()
                );
            }
        }
        #[cfg(not(target_arch = "wasm32"))]
        assert_eq!(decoder::work_counts::take(), [0, 0, 3 + trials]);
        assert_eq!(plane.to_json().unwrap(), saved);
    }
    for bad in [&[7, 7, 3, 6][..], &[7, 3, 6, 120], &[7, 3], &[1]] {
        assert!(case
            .propose_source_plane_alternatives(&a, bad, None, 0.1)
            .is_err());
    }
    assert!(case
        .propose_source_plane_alternatives(&prior, &forms, None, 0.1)
        .is_err());
    assert!(case
        .propose_source_plane_alternatives(&a, &forms, None, f64::NAN)
        .is_err());
}

#[test]
fn conditional_training_reads_only_declared_head_columns_but_keeps_full_trial_guards() {
    let v = view(&[2, 1, 7, 0, 3, 4]);
    let sample = sample(&v, 6);
    let role = original(&v).with_source_plane().unwrap();
    let forms = [7, 6, 1, 3];
    use CausalLmSourcePlaneObjective::*;
    let vocab = role.role_logits(&v).unwrap().len() as u64;
    for (objective, count) in [(Full, 0), (Membership, 0), (Conditional, 1)] {
        assert_eq!(
            indexed_head_calls(|| {
                sample
                    .propose_source_plane_step(&role, &forms, objective, None, 0.125)
                    .unwrap();
            }),
            vec![(4, vocab); count]
        );
    }
    assert_eq!(
        indexed_head_calls(|| {
            let rows = sample
                .propose_source_plane_alternatives(&role, &forms, None, 0.125)
                .unwrap();
            for u in rows {
                if let Some(a) = u.artifact {
                    let s = sample.score_source_plane(&a, &forms, Full, None).unwrap();
                    assert!(s.full_nll <= u.report.before.full_nll);
                    assert_eq!(s.full_nll, u.report.trial.unwrap().full_nll);
                }
            }
        }),
        vec![(4, vocab)]
    );
    let muted = role
        .with_source_plane_policy(CausalLmSourcePlanePolicy::Muted)
        .unwrap();
    assert!(indexed_head_calls(|| {
        sample
            .propose_source_plane_alternatives(&muted, &forms, None, 1.)
            .unwrap();
    })
    .is_empty());
}

#[test]
fn teacher_ids_distinguish_untied_heads_even_when_the_prompt_features_match() {
    let mut cfg = config();
    cfg["tie_word_embeddings"] = false.into();
    let prepare = |scale: f32| {
        let mut weights = parameters();
        let mut head = vec![0.; 44];
        head[7 * 4] = scale;
        weights.insert("lm_head.weight".into(), (vec![11, 4], head));
        let model = NativeCausalLm::from_gpt2_json(
            &serde_json::to_vec(&cfg).unwrap(),
            &archive(&weights),
            Default::default(),
        )
        .unwrap();
        let view = attach(model, SITE)
            .prepare_bound_role_readout(
                SITE,
                &[2, 1, 7, 0, 3],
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
            .unwrap();
        let prepared = sample(&view, 7);
        let logit = prepared.score(&original(&view), None).unwrap().steps[0].target_logit;
        (view.features().to_vec(), logit, prepared)
    };
    let (features, logit, first) = prepare(0.);
    let (other_features, other_logit, second) = prepare(1.);
    let (_, _, restored) = prepare(1.);
    assert_eq!(features, other_features);
    assert_ne!(logit, other_logit);
    assert_ne!(first.training_example_id(), second.training_example_id());
    assert_ne!(first.preparation_id(), second.preparation_id());
    assert_eq!(second.training_example_id(), restored.training_example_id());
    assert_eq!(second.preparation_id(), restored.preparation_id());
}

#[test]
fn preparations_distinguish_binding_slots_but_teacher_identity_ignores_foils() {
    let m = attach(load(), SITE)
        .with_readout_accumulator(CausalLmReadoutAccumulator::F64)
        .with_forward_readout_storage(CausalLmForwardStorage::OriginalPacked);
    let view = |positions| {
        m.prepare_bound_role_readout(
            SITE,
            &[2, 1, 7, 7, 3],
            CAP,
            CausalLmTokenCueRoute {
                position: 0,
                positive_id: 2,
                negative_id: 5,
            },
            CausalLmRoleBinding {
                positions,
                axes: vec![0, 1, 2, 3],
            },
        )
        .unwrap()
    };
    let prepare = |v: &NativeCausalLmBoundRoleReadout, token_id, foil_id| {
        v.prepare_continuation(&CausalLmBoundRoleContinuationPlan {
            targets: vec![CausalLmBoundRoleContinuationTarget { token_id, foil_id }],
        })
        .unwrap()
    };
    let left = view([2, 4]);
    let right = view([3, 4]);
    assert_eq!(left.features(), right.features());
    let a = prepare(&left, 7, None);
    let b = prepare(&right, 7, None);
    let foil = prepare(&left, 7, Some(3));
    assert_ne!(a.preparation_id(), b.preparation_id());
    assert_ne!(a.training_example_id(), b.training_example_id());
    assert_ne!(a.preparation_id(), foil.preparation_id());
    assert_eq!(a.training_example_id(), foil.training_example_id());
    assert_ne!(
        a.training_example_id(),
        prepare(&left, 3, None).training_example_id()
    );

    let repeated = view([2, 3]);
    let art = original(&repeated);
    let report = art.normalized_content_precision(&repeated).unwrap();
    let row = art.role_logits(&repeated).unwrap();
    assert_eq!(report.tokens, [7, 7]);
    assert_eq!(report.forward.reference_cast_logits, [f64::from(row[7]); 2]);
}

#[test]
fn companion_metadata_cannot_supply_an_independent_teacher() {
    let ids = [2, 1, 7, 0, 3];
    let v = view(&ids);
    let tagged = v.observe_companions(&ids, [1, 3], 1, 3).unwrap();
    let artifact = original(&v);
    let source = sample(&v, 7);
    let duplicate = sample(&tagged, 7);
    let other = sample(&v, 3);
    assert_ne!(source.preparation_id(), duplicate.preparation_id());
    assert_eq!(
        source.score(&artifact, None).unwrap().mean_nll,
        duplicate.score(&artifact, None).unwrap().mean_nll
    );
    let plan = crate::causal_lm::CausalLmRoleDoubletPlan::from_json(
        br#"{"max_distance":0,"policy":{"kind":"shared"}}"#,
    )
    .unwrap();
    assert!(source
        .propose_role_doublet(&duplicate, &artifact, &plan)
        .is_err());
    source
        .propose_role_doublet(&other, &artifact, &plan)
        .unwrap();
    let opposite = view_on_route(&ids, [5, 2]);
    let both = NativeCausalLmBoundRoleArtifact::from_readouts(
        &[&v, &opposite],
        &[0.25; 4],
        &[0.125; 16],
        1.,
        CausalLmRoleSite::Normalized,
    )
    .unwrap();
    source
        .propose_role_doublet(&sample(&opposite, 7), &both, &plan)
        .unwrap();
    let rivalry = st_tensor::classification::RivalCrossEntropy {
        rivals: 1,
        mix: 0.5,
    };
    for (s, witnesses) in [
        (&source, [&duplicate, &other]),
        (&other, [&source, &duplicate]),
    ] {
        assert!(s
            .propose_witnessed_successor_credit(&artifact, witnesses, rivalry, None, 0.)
            .is_err());
    }
}

#[test]
fn invalid_companion_origin_is_rejected_before_any_case_warms_the_head() {
    let m = attach(load(), SITE).with_readout_accumulator(CausalLmReadoutAccumulator::F64);
    let ids = [2, 1, 7, 0, 3];
    let v = m
        .prepare_bound_role_readout(
            SITE,
            &ids,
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
        .observe_companions(&ids, [1, 3], 1, 3)
        .unwrap();
    let artifact = original(&v).with_companion_link(&v).unwrap();
    let good = sample(&v, 3);
    let late = sample(&v.with_suffix(&[7]).unwrap(), 3);
    let bank =
        CausalLmBoundRoleNllPlan::from_json(br#"{"max_distance":0,"cases":[{},{}]}"#).unwrap();
    assert!(m.backward_head.get().is_none());
    assert!(artifact
        .propose_continuation_nll_step(&[&good, &late], &bank)
        .is_err());
    assert!(m.backward_head.get().is_none());
    let single =
        CausalLmBoundRoleNllPlan::from_json(br#"{"max_distance":0,"cases":[{}]}"#).unwrap();
    artifact
        .propose_continuation_nll_step(&[&good], &single)
        .unwrap();
    assert!(m.backward_head.get().is_some());
}

#[test]
fn content_precision_follows_the_deployed_source_plane_on_the_first_decision() {
    let v = attach(load(), SITE)
        .with_readout_accumulator(CausalLmReadoutAccumulator::F64)
        .with_forward_readout_storage(CausalLmForwardStorage::OriginalPacked)
        .prepare_bound_role_readout(
            SITE,
            &[2, 1, 7, 0, 3, 4],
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
        .unwrap();
    let origin = original(&v).with_source_plane().unwrap();
    let margins = [-32., 32.].map(|strength| {
        let artifact = gain(&origin, [0., strength]).unwrap();
        let probe = artifact.normalized_content_precision(&v).unwrap();
        let logits = artifact.role_logits(&v).unwrap();
        let expected = probe.tokens.map(|id| f64::from(logits[id]));
        assert_eq!(probe.forward.reference_cast_logits, expected);
        let [a, b] = expected;
        a - b
    });
    assert!(
        margins[0] * margins[1] < 0.,
        "the plane must reverse the actual preference: {margins:?}"
    );
}

#[test]
fn component_gradients_match_independent_losses_and_reconstruct_full_ce() {
    use CausalLmSourcePlaneObjective::*;
    let v = view(&[2, 1, 7, 0, 3, 4]);
    let case = sample(&v, 6);
    let a = original(&v).with_source_plane().unwrap();
    let forms = [7, 6, 3, 1];
    let base = gain(&a, [0.15, -0.22]).unwrap();
    let h = 1. / 64.;
    let mut grads = Vec::new();
    for o in [Membership, Conditional, Full] {
        let rep = case
            .propose_source_plane_step(&base, &forms, o, None, 0.)
            .unwrap()
            .report;
        let s = &rep.before;
        assert!((s.membership_nll + s.conditional_nll - s.full_nll).abs() < 1e-12);
        assert_eq!(s.form_ids, [1, 3, 6, 7]);
        assert_eq!(s.source_ids, [7, 3]);
        let row = case.decision_logits(&base, 1, None).unwrap();
        let max = f64::from(row.iter().copied().fold(f32::NEG_INFINITY, f32::max));
        let exp = |z: f32| (f64::from(z) - max).exp();
        let mass = forms.iter().map(|&i| exp(row[i])).sum::<f64>();
        assert!(
            ((row.iter().copied().map(exp).sum::<f64>() / mass).ln() - s.membership_nll).abs()
                < 1e-12
        );
        assert!(((mass / exp(row[6])).ln() - s.conditional_nll).abs() < 1e-12);
        for j in 0..2 {
            let loss = |delta| {
                let mut xy = [0.15, -0.22];
                xy[j] += delta;
                case.score_source_plane(&gain(&a, xy).unwrap(), &forms, o, None)
                    .unwrap()
                    .objective_nll
            };
            let num = (loss(-h) - loss(h)) / (2. * f64::from(h));
            assert!(
                (num - rep.logp_gradient[j]).abs() < 2e-4,
                "{o:?}/{j}: {num} vs {:?}",
                rep.logp_gradient
            );
        }
        grads.push(rep.logp_gradient);
    }
    for i in 0..2 {
        assert!((grads[0][i] + grads[1][i] - grads[2][i]).abs() < 2e-6);
    }
    assert!(gain(&a, [f32::NAN, 1.]).is_err());
    assert!(gain(&a, [0., 65.]).is_err());
}
#[test]
fn trained_source_plane_composes_with_later_landmarks_and_only_changes_first_decision() {
    use CausalLmSourcePlaneObjective::Full;
    use CausalLmSourcePlanePolicy::*;
    let v = view(&[2, 1, 7, 0, 3, 4]);
    let a = sample(&v, 7);
    let b = sample(&v, 3);
    let prior = original(&v);
    let p = prior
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
    let c = a
        .propose_decision_landmark_step(&p, 2, None, 1. / 64.)
        .unwrap()
        .artifact
        .unwrap()
        .with_centered_decision_residual()
        .unwrap();
    let zero = c.with_source_plane().unwrap();
    let forms = [1, 3, 5, 7];
    assert_eq!(
        zero.without_source_plane().unwrap().to_json().unwrap(),
        c.to_json().unwrap()
    );
    assert!(zero.with_source_plane().is_err());
    assert_eq!(zero.role_logits(&v).unwrap(), c.role_logits(&v).unwrap());
    let update = a
        .propose_source_plane_step(&zero, &forms, Full, None, 1. / 16.)
        .unwrap();
    let r = update.report;
    let trained = update.artifact.unwrap();
    assert_eq!(r.status, CausalLmPairedRoleCommonStatus::Accepted);
    assert!(r.trial_distance > 0. && r.trial_distance <= 1. / 16.);
    assert!(r.trial.unwrap().full_nll < r.before.full_nll);
    assert_ne!(trained.role_logits(&v).unwrap(), c.role_logits(&v).unwrap());
    assert_eq!(
        trained.role_logits(&v).unwrap(),
        a.decision_logits(&trained, 1, None).unwrap()
    );
    assert_eq!(
        a.decision_logits(&trained, 2, None).unwrap(),
        a.decision_logits(&c, 2, None).unwrap()
    );
    assert_eq!(
        trained.without_source_plane().unwrap().to_json().unwrap(),
        c.to_json().unwrap()
    );
    assert!(zero.role_distance_to(&trained).is_err());
    let off = trained.with_source_plane_policy(Muted).unwrap();
    assert_eq!(off.role_logits(&v).unwrap(), c.role_logits(&v).unwrap());
    assert_eq!(
        off.with_source_plane_policy(Joint).unwrap().artifact_id(),
        trained.artifact_id()
    );
    assert!(a
        .propose_source_plane_step(&off, &forms, Full, None, 1.)
        .unwrap()
        .artifact
        .is_none());
    for (mode, off_axis) in [(Common, 1), (Routed, 0)] {
        let role = zero.with_source_plane_policy(mode).unwrap();
        let q = a
            .propose_source_plane_step(&role, &forms, Full, None, 0.)
            .unwrap()
            .report;
        assert_eq!(q.logp_gradient[off_axis], 0.);
    }
    let invalid = Some(CausalLmBoundRoleRelease {
        hold_steps: 0,
        fade_steps: 0,
        final_scale: 0.,
    });
    assert!(a.decision_logits(&trained, 1, invalid).is_err());
    let z = Some(CausalLmBoundRoleRelease {
        hold_steps: 0,
        fade_steps: 1,
        final_scale: 0.,
    });
    let released = a.score_source_plane(&trained, &forms, Full, z).unwrap();
    let held = a.score_source_plane(&trained, &forms, Full, None).unwrap();
    assert_eq!(released.role_release, z);
    assert_eq!(released.role_scale, 0.);
    assert_eq!(held.role_release, None);
    assert_eq!(held.role_scale, 1.);
    assert_eq!(released.route_scale, held.route_scale);
    assert_eq!(
        a.decision_logits(&trained, 1, z).unwrap(),
        a.decision_logits(&c, 1, z).unwrap()
    );
    for ids in [
        &[3, 7, 7][..],
        &[7][..],
        &[1, 3, 5][..],
        &[3, 7, usize::MAX][..],
    ] {
        assert!(a.score_source_plane(&zero, ids, Full, None).is_err());
    }
    assert!(a
        .propose_source_plane_step(&zero, &forms, Full, None, f64::NAN)
        .is_err());
}
