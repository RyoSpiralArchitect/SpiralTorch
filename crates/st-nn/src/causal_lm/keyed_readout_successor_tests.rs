use super::*;

#[test]
fn successor_fit_matches_full_ce_differences_and_uses_only_causal_observations() {
    use crate::causal_lm::CausalLmBoundRoleRelease;
    let m = model();
    let p = m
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
    let view = |ids: &[usize]| p.bind_suffix_from_prefix_keys(ids, 3).unwrap();
    let a = view(&[2, 2, 5, 0, 4, 7, 6, 4, 1, 6]);
    let b = view(&[2, 5, 2, 0, 4, 6, 4, 1, 6]);
    let malformed = view(&[2, 2, 2, 0, 4, 7, 6, 4, 1, 6]);
    let fork = answers(&a, &[4, 7, 6]);
    let mixed = answers(&b, &[4, 1, 6]);
    let bad = answers(&malformed, &[4, 7, 6]);
    let off = answers(&a, &[3, 6]);
    let cases = [&fork, &mixed];
    let plain = residual(&a).with_suffix_readout(Position, Scope).unwrap();
    let root = plain
        .with_observed_suffix_key_value_readout([0, 2], Aligned, CausalLmSuffixKeyValueInit::Keep)
        .unwrap()
        .with_suffix_value_spans(0, 6, 2, true)
        .unwrap()
        .with_span_prefix_keys(true)
        .unwrap();
    let active = root.with_span_stop_phase("addressed_endpoint").unwrap();
    let deploy = root
        .bind_span_tap_update(&root)
        .unwrap()
        .with_span_stop_update(&active)
        .unwrap();
    let loss = |h: &NativeCausalLmBoundRoleArtifact| {
        (fork.score(h, None).unwrap().mean_nll + mixed.score(h, None).unwrap().mean_nll) * 0.5
    };
    assert!(plain.with_span_successor("uniform_logit").is_err());
    assert!(root.with_span_successor("target_only").is_err());
    assert!(active.propose_span_successor_step(&cases, 1.).is_err());
    for mode in [
        "uniform_embedding",
        "addressed_embedding",
        "uniform_logit",
        "addressed_logit",
    ] {
        let head = active.with_span_successor(mode).unwrap();
        assert_eq!(head.span_successor(), Some((mode, 0.)));
        assert_eq!(
            head.without_span_successor().unwrap().artifact_id(),
            active.artifact_id()
        );
        assert_eq!(loss(&head).to_bits(), loss(&active).to_bits());
        let raw = head.to_json().unwrap();
        assert!(rehydrate(&raw.replace("artifact.v23", "artifact.v22")).is_err());
        let with = |w: f32| {
            let before = format!(r#""mode":"{mode}","weight_bits":0"#);
            assert!(raw.contains(&before));
            rehydrate(&raw.replace(
                &before,
                &format!(r#""mode":"{mode}","weight_bits":{}"#, w.to_bits()),
            ))
        };
        assert!(with(f32::NAN).is_err());
        assert!(with(-65.).is_err());
        let varied = with(2.).unwrap();
        assert_eq!(
            varied.with_span_successor(mode).unwrap().artifact_id(),
            varied.artifact_id()
        );
        let up = head.propose_span_successor_step(&cases, 0.125).unwrap();
        let dx = 1_f32 / 64.;
        let numerical =
            (loss(&with(-dx).unwrap()) - loss(&with(dx).unwrap())) / (2. * f64::from(dx));
        assert!((numerical - up.report.logp_gradient[0]).abs() < 4e-4);
        assert_eq!(up.report.schema, "spiraltorch.span_successor_step.v1");
        assert!(loss(&up.artifact.unwrap()) < loss(&head));
        let z = |c: &NativeCausalLmPreparedBoundRoleContinuation, h, d| {
            c.decision_logits(h, d, None).unwrap()
        };
        for (wire, decision) in [(&fork, 1), (&fork, 3), (&bad, 2), (&off, 2)] {
            assert_eq!(z(wire, &head, decision), z(wire, &varied, decision));
        }
        let release = |scale| {
            Some(CausalLmBoundRoleRelease {
                hold_steps: 0,
                fade_steps: 1,
                final_scale: scale,
            })
        };
        assert_eq!(
            fork.decision_logits(&varied, 2, release(0.)).unwrap(),
            fork.decision_logits(&head, 2, release(0.)).unwrap()
        );
        if mode.ends_with("_logit") {
            let orig = z(&fork, &head, 2);
            let after = z(&fork, &varied, 2);
            let diff: Vec<_> = after.iter().zip(&orig).map(|(x, y)| x - y).collect();
            assert!((diff[7] + diff[1] - 2.).abs() < 2e-6);
            for i in 0..diff.len() {
                if i != 7 && i != 1 {
                    assert_eq!(after[i].to_bits(), orig[i].to_bits());
                }
            }
            if mode == "uniform_logit" {
                assert!((diff[7] - 1.).abs() < 2e-6 && (diff[1] - 1.).abs() < 2e-6);
            } else {
                assert!((diff[7] - diff[1]).abs() > 0.5);
            }
            let half = fork.decision_logits(&varied, 2, release(0.5)).unwrap();
            let control = fork.decision_logits(&head, 2, release(0.5)).unwrap();
            for i in 0..half.len() {
                assert!((half[i] - control[i] - 0.5 * diff[i]).abs() < 2e-6);
            }
        }
        let paired = deploy.with_span_successor_update(&varied).unwrap();
        assert_eq!(paired.source_head_id(), root.artifact_id());
        assert_eq!(paired.readout_head_id(), varied.artifact_id());
        assert!(root.bind_span_tap_update(&varied).is_err());
        assert!(deploy.with_span_stop_update(&varied).is_err());
        assert!(deploy
            .with_span_successor_update(&varied.without_span_stop_phase().unwrap())
            .is_err());
        let alt = if mode == "addressed_logit" {
            "uniform_logit"
        } else {
            "addressed_logit"
        };
        assert!(paired
            .with_span_successor_update(&active.with_span_successor(alt).unwrap())
            .is_err());
    }
}
