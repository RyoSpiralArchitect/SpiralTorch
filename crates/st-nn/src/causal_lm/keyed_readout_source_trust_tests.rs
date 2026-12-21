use super::*;

#[test]
fn mixed_answer_trust_is_fitted_only_from_physical_tags_and_keeps_legacy_admission() {
    let mut m = model();
    // Include a long continuation that evicts its physical tag from recent history.
    let n = m.config.positions;
    m.position = m
        .position
        .gather_rows(&(0..n + 48).map(|i| i % n).collect::<Vec<_>>())
        .unwrap();
    m.config.positions = n + 48;
    let prefix = m
        .prepare_bound_role_prefix(
            SITE,
            &[2, 1, 5],
            CAP,
            CausalLmRoleBinding {
                positions: [0, 2],
                axes: vec![0, 1, 2, 3],
            },
        )
        .unwrap();
    let suffix = |extra: &[usize]| [&[2, 2, 5][..], extra, &[0, 4, 7, 6, 4, 1, 6]].concat();
    let view = |tags: &[usize]| {
        prefix
            .bind_suffix_from_prefix_keys(&suffix(tags), 3)
            .unwrap()
    };
    let a = view(&[3, 1]);
    let b = view(&[3, 7]);
    let none = view(&[]);
    let bad = view(&[3]);
    let copy = answers(&a, &[4, 7, 6]);
    let outside = answers(&b, &[4, 3, 6]);
    let unmarked = answers(&none, &[4, 3, 6]);
    let invalid = answers(&bad, &[4, 7, 6]);
    let duplicates = answers(&view(&[3, 1, 3, 7]), &[4, 7, 6]);
    let cases = [&copy, &outside];
    let root = residual(&a)
        .with_suffix_readout(Position, Scope)
        .unwrap()
        .with_observed_suffix_key_value_readout([0, 2], Aligned, CausalLmSuffixKeyValueInit::Keep)
        .unwrap()
        .with_suffix_value_spans(0, 6, 2, true)
        .unwrap()
        .with_span_prefix_keys(true)
        .unwrap();
    let init = root.with_span_successor("addressed_logit").unwrap();
    let raw = init.to_json().unwrap().replace(
        r#""mode":"addressed_logit","weight_bits":0"#,
        &format!(
            r#""mode":"addressed_logit","weight_bits":{}"#,
            4_f32.to_bits()
        ),
    );
    let source = rehydrate(&raw).unwrap();
    let deployment = root
        .bind_span_tap_update(&root)
        .unwrap()
        .with_span_successor_update(&source)
        .unwrap();
    assert!(init
        .with_span_successor_trust("constant", 3, [1, 7])
        .is_err());
    assert!(source.propose_span_successor_step(&cases, 0.2).is_err());
    let ordinary = source
        .with_span_successor_trust("tag_contrast", 3, [1, 7])
        .unwrap();
    let policy = crate::causal_lm::CausalLmSpanQueryPolicy {
        boundary_id: 3,
        max_query_tokens: 4,
    };
    assert!(source.span_query_input_count(&prefix, 2, policy, 1).is_ok());
    assert!(ordinary
        .span_query_input_count(&prefix, 2, policy, 1)
        .is_err());
    assert!(ordinary
        .span_query_input_count(
            &prefix,
            2,
            crate::causal_lm::CausalLmSpanQueryPolicy {
                boundary_id: 4,
                ..policy
            },
            1
        )
        .is_ok());
    let long = answers(&a, &[4; 30]);
    let first = ordinary.observe_span_successor_trust(&long, 1).unwrap();
    let late = ordinary.observe_span_successor_trust(&long, 30).unwrap();
    assert_eq!((late.state, late.tag_id), ("tagged", Some(1)));
    assert_eq!((late.coordinate, late.gain), (first.coordinate, first.gain));
    assert!(!late.eligible && late.applied_weight == 0.);
    assert_eq!(
        ordinary.to_json().unwrap(),
        source
            .with_span_successor_trust_transfer("tag_contrast", 3, [1, 7], "sigmoid")
            .unwrap()
            .to_json()
            .unwrap()
    );
    assert!(!ordinary.to_json().unwrap().contains("transfer"));
    assert!(source
        .with_span_successor_trust_transfer("tag_contrast", 3, [1, 7], "unknown")
        .is_err());
    {
        use crate::causal_lm::delegation::DelegationFit::{BypassGreedyCe, BypassMargin};
        let reference = ordinary.prepare_span_bypass_reference(&b, 3).unwrap();
        let report = reference.report();
        assert_eq!(report.bypass_id, root.artifact_id());
        let mut generator = root.greedy_generator(&b, 3, &[6]).unwrap();
        for d in &report.decisions {
            let (s, z) = generator.step_with_logits().unwrap().unwrap();
            let mut ranked = (0..z.data().len()).collect::<Vec<_>>();
            ranked.sort_by(|&i, &j| {
                z.data()[j]
                    .partial_cmp(&z.data()[i])
                    .unwrap()
                    .then(i.cmp(&j))
            });
            assert_eq!(
                (s.token_id, d.token_id, d.runner_up),
                (ranked[0], ranked[0], ranked[1])
            );
            assert_eq!(
                d.margin,
                f64::from(z.data()[ranked[0]]) - f64::from(z.data()[ranked[1]])
            );
        }
        assert_eq!(generator.finish_reason(), Some(report.finish));
        assert!(generator.step_token_id().unwrap().is_none());
        let refs = [&reference];
        let copies = [&copy];
        let distinct = prefix
            .bind_suffix_from_prefix_keys(&[2, 2, 5, 3, 1, 0, 4, 7, 6, 1, 3, 6], 3)
            .unwrap();
        let grounded = answers(&distinct, &[4, 7, 6]);
        let ungrounded = answers(&distinct, &[1, 3, 6]);
        assert!(ordinary
            .propose_span_delegation_step(&[&grounded], &refs, BypassGreedyCe, 0., 1)
            .is_ok());
        let err = ordinary
            .propose_span_delegation_step(&[&ungrounded], &refs, BypassGreedyCe, 0., 1)
            .err()
            .unwrap();
        assert!(err.to_string().contains("not the addressed source"));
        let raw = ordinary.to_json().unwrap();
        for fit in [BypassGreedyCe, BypassMargin] {
            let r = ordinary
                .propose_span_delegation_step(&copies, &refs, fit, 0., 4)
                .unwrap();
            assert!(r.artifact.is_none());
            assert_eq!(r.report.candidate_score_passes, 0);
            assert_eq!(
                r.report.before.loss,
                (r.report.before.copy_ce + r.report.before.delegate_loss) * 0.5
            );
            assert_eq!(r.report.decisions, [3, report.decisions.len()]);
            assert_eq!(r.report.delegate_references, [report.reference_id.clone()]);
            let pattern = r#""anchors":[1,7],"weight_bits":[0,0]"#;
            for i in 0..2 {
                let eval = |v: f32| {
                    let mut bits = [0; 2];
                    bits[i] = v.to_bits();
                    let h = rehydrate(&raw.replace(
                        pattern,
                        &format!(r#""anchors":[1,7],"weight_bits":[{},{}]"#, bits[0], bits[1]),
                    ))
                    .unwrap();
                    h.propose_span_delegation_step(&copies, &refs, fit, 0., 1)
                        .unwrap()
                        .report
                        .before
                        .loss
                };
                let dx = 1_f32 / 64.;
                let g = (eval(-dx) - eval(dx)) / (2. * f64::from(dx));
                assert!((g - r.report.ascent_gradient[i]).abs() < 0.002);
            }
            let u = ordinary
                .propose_span_delegation_step(&copies, &refs, fit, 0.25, 4)
                .unwrap();
            if let Some(child) = u.artifact {
                assert!(
                    u.report
                        .attempts
                        .last()
                        .unwrap()
                        .trial
                        .as_ref()
                        .unwrap()
                        .loss
                        < u.report.before.loss
                );
                assert_eq!(child.artifact_id(), u.report.deployed_id);
            }
            assert_eq!(ordinary.to_json().unwrap(), raw);
        }
        assert!(ordinary.prepare_span_bypass_reference(&none, 2).is_err());
        assert!(ordinary.prepare_span_bypass_reference(&b, 4).is_err());
        assert!(ordinary.prepare_span_bypass_reference(&b, 0).is_err());
        assert!(ordinary
            .propose_span_delegation_step(&[], &refs, BypassMargin, 1., 4)
            .is_err());
        assert!(ordinary
            .propose_span_delegation_step(&copies, &[], BypassMargin, 1., 4)
            .is_err());
        assert!(ordinary
            .propose_span_delegation_step(&copies, &[&reference, &reference], BypassMargin, 1., 4)
            .is_err());
        assert!(ordinary
            .propose_span_delegation_step(&[&outside], &refs, BypassMargin, 1., 4)
            .is_err());
        let duplicate = ordinary.prepare_span_bypass_reference(&a, 2).unwrap();
        assert!(ordinary
            .propose_span_delegation_step(&copies, &[&duplicate], BypassMargin, 1., 4)
            .is_err());
        let other = source
            .with_span_successor_trust("constant", 3, [1, 7])
            .unwrap();
        assert!(other
            .propose_span_delegation_step(&copies, &refs, BypassMargin, 1., 4)
            .is_err());
    }
    {
        use crate::causal_lm::delegation::{DelegationDirection::*, DelegationFit::BypassMargin};
        let head = source
            .with_span_successor_trust_transfer("tag_contrast", 3, [1, 7], "simplex_projection")
            .unwrap();
        let reference = head.prepare_span_bypass_reference(&b, 3).unwrap();
        let cs = [&copy];
        let rs = [&reference];
        let step = |h: &NativeCausalLmBoundRoleArtifact, r, path| {
            h.propose_span_delegation_step_with_direction(&cs, &rs, BypassMargin, r, 4, path)
                .unwrap()
        };
        let raw = head.to_json().unwrap();
        assert!(head.fit_span_gain_calibration(&[], &rs, 0.).is_err());
        assert!(head.fit_span_gain_calibration(&cs, &[], 0.).is_err());
        for gap in [-1., f64::NAN, f64::INFINITY] {
            assert!(head.fit_span_gain_calibration(&cs, &rs, gap).is_err());
        }
        assert!(head
            .fit_span_gain_calibration(&cs, &[&reference, &reference], 0.)
            .is_err());
        assert_eq!(head.to_json().unwrap(), raw);
        let legacy = head
            .propose_span_delegation_step(&cs, &rs, BypassMargin, 0.25, 4)
            .unwrap();
        let explicit = step(&head, 0.25, LossGradient);
        let json = serde_json::to_value(legacy.report).unwrap();
        assert_eq!(json, serde_json::to_value(explicit.report).unwrap());
        assert!(json.get("training_bipolar").is_none());
        let update = step(&head, 16., TrainingBipolar);
        assert_eq!(
            update.report.ascent_gradient,
            serde_json::from_value::<[f64; 2]>(json["ascent_gradient"].clone()).unwrap()
        );
        assert_eq!(update.report.schema, "spiraltorch.span_delegation_step.v2");
        let cert = update.report.training_bipolar.as_ref().unwrap();
        assert!(cert.support[0] > 0. && cert.support[1] < 0.);
        assert!(cert.search_radius < update.report.initial_radius);
        let oriented = step(&head, 16., TrainingOriented);
        assert_eq!(
            oriented.report.schema,
            "spiraltorch.span_delegation_step.v3"
        );
        assert!(
            oriented
                .report
                .training_bipolar
                .as_ref()
                .unwrap()
                .inferred_order
                .as_ref()
                .unwrap()
                .increasing
        );
        assert_eq!(oriented.report.deployed_id, update.report.deployed_id);
        let rev_copy = answers(&b, &[4, 7, 6]);
        let rev_ref = head.prepare_span_bypass_reference(&a, 3).unwrap();
        let reverse = head
            .propose_span_delegation_step_with_direction(
                &[&rev_copy],
                &[&rev_ref],
                BypassMargin,
                16.,
                4,
                TrainingOriented,
            )
            .unwrap();
        let rev = reverse.artifact.unwrap();
        let plan = reverse.report.training_bipolar.unwrap();
        assert!(!plan.inferred_order.unwrap().increasing && plan.target_weights[1] < 0.);
        assert_eq!(rev.observe_span_successor_trust(&copy, 2).unwrap().gain, 0.);
        assert_eq!(
            rev.observe_span_successor_trust(&outside, 2).unwrap().gain,
            1.
        );
        let child = update.artifact.unwrap();
        let saved = child.to_json().unwrap();
        assert_eq!(head.span_successor_trust_window().unwrap().midpoint, None);
        assert!(head.with_span_successor_trust_midpoint(0.).is_err());
        assert!(ordinary.span_successor_trust_window().is_err());
        assert!(root.span_successor_trust_window().is_err());
        let shifted = child.with_span_successor_trust_midpoint(0.375).unwrap();
        let window = shifted.span_successor_trust_window().unwrap();
        assert_eq!(window.midpoint, Some(0.375));
        assert_eq!(window.artifact_id, shifted.artifact_id());
        assert_eq!(
            shifted
                .without_span_successor_trust()
                .unwrap()
                .artifact_id(),
            source.artifact_id()
        );
        assert_eq!(
            shifted
                .with_span_successor_trust_midpoint(0.)
                .unwrap()
                .artifact_id(),
            child.artifact_id()
        );
        assert_eq!(child.to_json().unwrap(), saved);
        let trial = update.report.attempts.last().unwrap();
        assert_eq!(
            trial.trial_weights.as_deref(),
            Some(&cert.target_weights[..])
        );
        assert!(trial.trial.as_ref().unwrap().loss < update.report.before.loss);
        assert_eq!(head.to_json().unwrap(), raw);
        assert_eq!(
            child.observe_span_successor_trust(&copy, 2).unwrap().gain,
            1.
        );
        assert_eq!(
            child
                .observe_span_successor_trust(&outside, 2)
                .unwrap()
                .gain,
            0.
        );
        let at = step(&child, 16., TrainingBipolar);
        assert!(at.artifact.is_none() && at.report.training_bipolar.unwrap().already_at_target);
        assert_eq!(at.report.candidate_score_passes, 0);
        let dead = rehydrate(&raw.replace(
            r#""anchors":[1,7],"weight_bits":[0,0]"#,
            &format!(
                r#""anchors":[1,7],"weight_bits":[0,{}]"#,
                (-8_f32).to_bits()
            ),
        ))
        .unwrap();
        let flat = step(&dead, 0.25, TrainingBipolar);
        assert_eq!(flat.report.ascent_gradient, [0.; 2]);
        assert!(flat.artifact.is_none());
        assert_eq!(flat.report.candidate_score_passes, 4);
        assert!(flat
            .report
            .attempts
            .iter()
            .all(|t| t.trial.as_ref().unwrap().loss == flat.report.before.loss));
        assert!(step(&dead, 16., TrainingBipolar).artifact.is_some());
        assert!(step(&dead, 16., LossGradient).artifact.is_none());
        for (feat, link, anchors) in [
            ("tag_contrast", "sigmoid", [1, 7]),
            ("tag_identity", "simplex_projection", [1, 7]),
            ("tag_contrast", "simplex_projection", [7, 1]),
        ] {
            let wrong = source
                .with_span_successor_trust_transfer(feat, 3, anchors, link)
                .unwrap();
            let wrong_ref = wrong.prepare_span_bypass_reference(&b, 3).unwrap();
            assert!(wrong
                .propose_span_delegation_step_with_direction(
                    &cs,
                    &[&wrong_ref],
                    BypassMargin,
                    1.,
                    4,
                    TrainingBipolar
                )
                .is_err());
        }
    }
    let third = answers(&view(&[3, 4]), &[4, 3, 6]);
    for feat in ["tag_identity", "tag_contrast"] {
        let h = source
            .with_span_successor_trust_transfer(feat, 3, [1, 7], "simplex_projection")
            .unwrap();
        assert_eq!(
            h.span_successor_trust_policy(),
            Some((feat, "simplex_projection", 3, [1, 7]))
        );
        if feat == "tag_identity" {
            assert_eq!(
                h.observe_span_successor_trust(&third, 2)
                    .unwrap()
                    .coordinate,
                Some(0.)
            );
        }
        let raw = h.to_json().unwrap();
        assert!(
            raw.contains("artifact.v25")
                && rehydrate(&raw.replace("artifact.v25", "artifact.v24")).is_err()
        );
        let sat = rehydrate(&raw.replace(
            r#""anchors":[1,7],"weight_bits":[0,0]"#,
            &format!(r#""anchors":[1,7],"weight_bits":[0,{}]"#, 4_f32.to_bits()),
        ))
        .unwrap();
        assert_eq!(
            sat.observe_span_successor_trust(&outside, 2).unwrap().gain,
            0.
        );
        assert_eq!(sat.observe_span_successor_trust(&copy, 2).unwrap().gain, 1.);
        assert_eq!(
            outside
                .decision_logits(&sat, 2, None)
                .unwrap()
                .iter()
                .map(|x| x.to_bits())
                .collect::<Vec<_>>(),
            outside
                .decision_logits(&root, 2, None)
                .unwrap()
                .iter()
                .map(|x| x.to_bits())
                .collect::<Vec<_>>()
        );
        assert_eq!(
            copy.decision_logits(&sat, 2, None).unwrap(),
            copy.decision_logits(&source, 2, None).unwrap()
        );
        let stationary = sat.propose_span_successor_trust_step(&cases, 1.).unwrap();
        assert_eq!(stationary.report.logp_gradient, [0., 0.]);
        assert!(stationary.artifact.is_none());
        let flat = sat
            .propose_backtracked_span_successor_trust_step(&cases, 1., 4, None)
            .unwrap();
        assert!(flat.artifact.is_none());
        assert_eq!(flat.report.attempts.len(), 1);
        assert_eq!(flat.report.candidate_score_passes, 0);
        assert_eq!(
            serde_json::to_value(&stationary.report).unwrap(),
            serde_json::to_value(&flat.report.step).unwrap()
        );
        assert!(deployment
            .with_span_successor_trust_update(&ordinary)
            .unwrap()
            .with_span_successor_trust_update(&sat)
            .is_err());
    }
    for (marker, anchors) in [
        (0, [1, 7]),
        (6, [1, 7]),
        (3, [3, 7]),
        (3, [1, 1]),
        (99, [1, 7]),
    ] {
        assert!(source
            .with_span_successor_trust("tag_contrast", marker, anchors)
            .is_err());
    }
    for feature in ["constant", "tag_contrast"] {
        let head = source
            .with_span_successor_trust(feature, 3, [1, 7])
            .unwrap();
        assert_eq!(
            head.without_span_successor_trust().unwrap().artifact_id(),
            source.artifact_id()
        );
        assert_eq!(head.span_successor_trust_weights(), Some([0., 0.]));
        assert!(head
            .propose_span_successor_trust_step(&[&copy], 1.)
            .is_err());
        assert!(head
            .propose_span_successor_trust_step(&[&outside], 1.)
            .is_err());
        assert!(head
            .propose_span_successor_trust_step(&[&copy, &unmarked], 1.)
            .is_err());
        assert!(head
            .propose_span_successor_trust_step(&[&copy, &copy, &outside], 1.)
            .is_err());
        assert!(head.propose_span_successor_step(&[&copy], 1.).is_err());
        assert!(head.with_span_successor_trust(feature, 3, [7, 1]).is_err());
        let obs = |w, d| head.observe_span_successor_trust(w, d).unwrap();
        assert!(!obs(&copy, 1).eligible && obs(&copy, 2).eligible);
        assert_eq!(
            (obs(&copy, 2).tag_id, obs(&outside, 3).tag_id),
            (Some(1), Some(7))
        );
        assert!(!obs(&outside, 3).eligible && obs(&outside, 3).applied_weight == 0.);
        let yes = obs(&copy, 2);
        let no = obs(&outside, 2);
        assert_eq!((yes.gain, no.gain), (0.5, 0.5));
        if feature == "tag_contrast" {
            assert!(yes.coordinate.unwrap() > 0.9 && no.coordinate.unwrap() < -0.9);
        } else {
            assert_eq!((yes.coordinate, no.coordinate), (Some(0.), Some(0.)));
        }
        assert_eq!(obs(&unmarked, 2).state, "unmarked");
        for c in [&invalid, &duplicates] {
            assert_eq!(obs(c, 2).state, "invalid_tag");
            assert_eq!(
                c.decision_logits(&head, 2, None).unwrap(),
                c.decision_logits(&root, 2, None).unwrap()
            );
        }
        assert_eq!(
            unmarked.decision_logits(&head, 2, None).unwrap(),
            unmarked.decision_logits(&source, 2, None).unwrap()
        );
        for d in [1, 3] {
            assert_eq!(
                copy.decision_logits(&head, d, None).unwrap(),
                copy.decision_logits(&source, d, None).unwrap()
            );
        }
        let up = head
            .propose_span_successor_trust_step(&cases, 0.25)
            .unwrap();
        assert_eq!(up.report.mixed_credit_decisions, Some([1, 1]));
        assert_eq!(up.report.decision_partitions, None);
        let grouped = head
            .propose_partitioned_span_successor_trust_step(&cases, 1, 0.25)
            .unwrap();
        assert_eq!(grouped.report.decision_partitions, Some([3, 3]));
        assert_eq!(up.report.logp_gradient, grouped.report.logp_gradient);
        for (legacy, split) in [(&up, None), (&grouped, Some(1))] {
            let searched = head
                .propose_backtracked_span_successor_trust_step(&cases, 0.25, 1, split)
                .unwrap();
            assert_eq!(
                serde_json::to_value(&legacy.report).unwrap(),
                serde_json::to_value(&searched.report.step).unwrap()
            );
            assert_eq!(searched.report.parent_gradient_passes, 1);
            assert_eq!(searched.report.candidate_score_passes, 1);
            assert_eq!(searched.report.attempts.len(), 1);
            assert_eq!(
                searched.artifact.unwrap().to_json().unwrap(),
                legacy.artifact.as_ref().unwrap().to_json().unwrap()
            );
        }
        for (radius, limit, split) in [
            (1., 0, None),
            (1., 5, None),
            (f64::NAN, 4, None),
            (-1., 2, None),
            (0.25, 2, Some(0)),
            (0.25, 2, Some(2)),
        ] {
            assert!(head
                .propose_backtracked_span_successor_trust_step(&cases, radius, limit, split)
                .is_err());
        }
        assert_eq!(head.span_successor_trust_weights(), Some([0., 0.]));
        assert_eq!(up.report.deployed_id, grouped.report.deployed_id);
        assert_eq!(
            up.report.before.mean_answer_nll.to_bits(),
            grouped.report.before.mean_answer_nll.to_bits()
        );
        for split in [0, cases.len(), usize::MAX] {
            assert!(head
                .propose_partitioned_span_successor_trust_step(&cases, split, 0.25)
                .is_err());
        }
        assert!(head
            .propose_partitioned_span_successor_trust_step(&[&copy, &outside, &copy], 2, 0.25)
            .is_err());
        let raw = head.to_json().unwrap();
        assert!(rehydrate(&raw.replace("artifact.v24", "artifact.v23")).is_err());
        let pattern = r#""anchors":[1,7],"weight_bits":[0,0]"#;
        assert!(raw.contains(pattern));
        let loss = |h: &NativeCausalLmBoundRoleArtifact| {
            (copy.score(h, None).unwrap().mean_nll + outside.score(h, None).unwrap().mean_nll) * 0.5
        };
        for i in 0..2 {
            if feature == "constant" && i == 1 {
                assert_eq!(up.report.logp_gradient[1], 0.);
                continue;
            }
            let eval = |d: f32| {
                let mut w = [0; 2];
                w[i] = d.to_bits();
                loss(
                    &rehydrate(&raw.replace(
                        pattern,
                        &format!(r#""anchors":[1,7],"weight_bits":[{},{}]"#, w[0], w[1]),
                    ))
                    .unwrap(),
                )
            };
            let dx = 1_f32 / 64.;
            let numeric = (eval(-dx) - eval(dx)) / (2. * f64::from(dx));
            assert!((numeric - up.report.logp_gradient[i]).abs() < 4e-4);
        }
        let learned = up.artifact.unwrap();
        assert!(loss(&learned) < loss(&head));
        assert!(learned.without_span_successor().is_err());
        let paired = deployment
            .with_span_successor_trust_update(&learned)
            .unwrap();
        assert_eq!(paired.readout_head_id(), learned.artifact_id());
        assert_eq!(paired.source_head_id(), root.artifact_id());
        assert!(deployment.with_span_successor_update(&learned).is_err());
        assert!(paired
            .with_span_successor_trust_update(
                &source
                    .with_span_successor_trust(feature, 3, [7, 1])
                    .unwrap()
            )
            .is_err());
        assert!(deployment
            .with_span_successor_trust_update(&weighted(&learned, [1.; 4]).unwrap())
            .is_err());
    }
}
