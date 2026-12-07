use super::*;

#[test]
fn mixed_answer_trust_is_fitted_only_from_physical_tags_and_keeps_legacy_admission() {
    let mut m = model();
    // The duplicate-tag negative control includes four additional physical header tokens.
    let n = m.config.positions;
    m.position = m
        .position
        .gather_rows(&(0..n + 8).map(|i| i % n).collect::<Vec<_>>())
        .unwrap();
    m.config.positions = n + 8;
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
