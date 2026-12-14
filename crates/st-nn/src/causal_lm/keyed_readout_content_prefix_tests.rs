use super::*;

fn fixture() -> (
    [NativeCausalLmBoundRoleReadout; 2],
    NativeCausalLmBoundRoleArtifact,
) {
    let model =
        attach(load(), SITE).with_forward_readout_storage(CausalLmForwardStorage::OriginalPacked);
    let views = [2, 5].map(|marker| {
        model
            .prepare_bound_role_readout(
                SITE,
                &[marker, 1, 7, 0, 3],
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
    });
    let base = NativeCausalLmBoundRoleArtifact::from_readouts(
        &[&views[0], &views[1]],
        &[0.25, -0.375, 0.125, 0.5],
        &[0.125, -0.125, 0.25, -0.0625].repeat(4),
        16.,
        CausalLmRoleSite::Normalized,
    )
    .unwrap();
    (views, base)
}

fn dense(base: &NativeCausalLmBoundRoleArtifact) -> NativeCausalLmBoundRoleArtifact {
    base.with_content_contrast(Some(CausalLmBoundRoleContentContrast {
        space: CausalLmBoundRoleContentSpace::FullWidth,
        radius: 0.5,
    }))
    .unwrap()
}

#[test]
fn prefix_wire_is_exclusive_bounded_reversible_and_pinned() {
    let (views, base) = fixture();
    let dense = dense(&base);
    let sparse = dense.with_content_output_scope("observed_tokens").unwrap();
    let prefix = sparse.with_observed_content_prefix(2).unwrap();
    let wire = prefix.to_json().unwrap();
    let id = prefix.artifact_id();
    let payload: serde_json::Value = serde_json::from_str(&wire).unwrap();
    assert_eq!(payload["schema"], "spiraltorch.bound_role_artifact.v4");
    assert_eq!(payload["observed_content_prefix_steps"], 2);
    assert!(payload.get("observed_content_only").is_none());
    assert_eq!(
        NativeCausalLmBoundRoleArtifact::from_json(wire.as_bytes(), id)
            .unwrap()
            .to_json()
            .unwrap(),
        wire
    );
    assert!(
        NativeCausalLmBoundRoleArtifact::from_json(wire.as_bytes(), sparse.artifact_id()).is_err()
    );
    assert_eq!(
        prefix
            .with_content_output_scope("vocabulary")
            .unwrap()
            .to_json()
            .unwrap(),
        dense.to_json().unwrap()
    );
    assert_eq!(
        prefix
            .with_content_output_scope("observed_tokens")
            .unwrap()
            .to_json()
            .unwrap(),
        sparse.to_json().unwrap()
    );
    assert_eq!(
        prefix
            .with_content_contrast(None)
            .unwrap()
            .to_json()
            .unwrap(),
        base.to_json().unwrap()
    );
    assert_ne!(
        prefix
            .with_observed_content_prefix(1)
            .unwrap()
            .artifact_id(),
        id
    );
    assert!(base.with_observed_content_prefix(1).is_err());
    assert!(dense.with_observed_content_prefix(0).is_err());
    let max = NativeCausalLmBoundRoleGenerator::MAX_NEW_TOKENS;
    assert!(dense.with_observed_content_prefix(max).is_ok());
    assert!(dense.with_observed_content_prefix(max + 1).is_err());
    assert!(prefix.role_logits_after(&views[0], max).is_err());
    assert_eq!(
        prefix.role_logits_after(&views[0], max - 1).unwrap(),
        dense.role_logits(&views[0]).unwrap()
    );
    for (field, invalid, message) in [
        (
            "observed_content_only",
            serde_json::json!(true),
            "conflicting",
        ),
        (
            "observed_content_prefix_steps",
            serde_json::json!(0),
            "invalid",
        ),
        (
            "site",
            serde_json::json!("residual"),
            "requires a normalized",
        ),
        (
            "content_contrast",
            serde_json::Value::Null,
            "requires a normalized",
        ),
        (
            "schema",
            serde_json::json!("spiraltorch.bound_role_artifact.v3"),
            "invalid bound role artifact runtime",
        ),
    ] {
        let mut bad = payload.clone();
        bad[field] = invalid;
        let error =
            NativeCausalLmBoundRoleArtifact::from_json(&serde_json::to_vec(&bad).unwrap(), id)
                .err()
                .unwrap();
        assert!(error.to_string().contains(message), "{field}: {error}");
    }
}

#[test]
fn prefix_scores_and_resumed_generation_switch_on_decisions_not_prompt_or_fade() {
    let (views, base) = fixture();
    let dense = dense(&base);
    let sparse = dense.with_content_output_scope("observed_tokens").unwrap();
    for view in &views {
        let prepared = view
            .prepare_continuation(&CausalLmBoundRoleContinuationPlan {
                targets: [0, 1, 4]
                    .map(|token_id| CausalLmBoundRoleContinuationTarget {
                        token_id,
                        foil_id: Some(2),
                    })
                    .into(),
            })
            .unwrap();
        for n in [1, 2] {
            let prefix = dense.with_observed_content_prefix(n).unwrap();
            assert_eq!(
                prefix.role_logits(view).unwrap(),
                sparse.role_logits(view).unwrap()
            );
            for release in [
                None,
                Some(CausalLmBoundRoleRelease {
                    hold_steps: 1,
                    fade_steps: 2,
                    final_scale: 0.5,
                }),
            ] {
                let actual = prepared.score(&prefix, release).unwrap();
                let alternatives = [&sparse, &dense].map(|a| prepared.score(a, release).unwrap());
                for (i, step) in actual.steps.iter().enumerate() {
                    let rows = alternatives
                        .each_ref()
                        .map(|r| serde_json::to_value(&r.steps[i]).unwrap());
                    assert_ne!(rows[0], rows[1], "fixture cannot discriminate step {i}");
                    assert_eq!(
                        serde_json::to_value(step).unwrap(),
                        rows[usize::from(i >= n)]
                    );
                }
            }
            let mut cursor = prefix.greedy_generator(view, 3, &[]).unwrap();
            let mut advanced = view.clone();
            for i in 0..3 {
                let (wire, pin) = cursor.checkpoint_with_id().unwrap();
                assert!(dense
                    .restore_generator(view, wire.as_bytes(), &pin, vec![])
                    .is_err());
                let mut replay = prefix
                    .restore_generator(view, wire.as_bytes(), &pin, vec![])
                    .unwrap();
                let selected = if i < n { &sparse } else { &dense };
                let expected = selected.role_logits(&advanced).unwrap();
                assert_eq!(prefix.role_logits_after(&advanced, i).unwrap(), expected);
                let step = cursor.step().unwrap().unwrap();
                assert_eq!(replay.step().unwrap().unwrap(), step);
                assert_eq!(step.logit, f64::from(expected[step.token_id]));
                assert_eq!(
                    step.logit,
                    expected
                        .into_iter()
                        .map(f64::from)
                        .fold(f64::NEG_INFINITY, f64::max)
                );
                if i < 2 {
                    advanced = advanced.with_suffix(&[step.token_id]).unwrap();
                }
            }
        }
    }
}

#[test]
fn release_learning_counts_skipped_context_before_the_first_contrast() {
    let ([a, b], base) = fixture();
    let dense = dense(&base);
    let sparse = dense.with_content_output_scope("observed_tokens").unwrap();
    let prefix = dense.with_observed_content_prefix(1).unwrap();
    let plan = CausalLmBoundRoleReleasePlan {
        target_pairs: vec![[4, 4], [0, 1]],
        max_distance: 0.125,
        role_release: CausalLmBoundRoleRelease {
            hold_steps: 1,
            fade_steps: 1,
            final_scale: 1.,
        },
    };
    let [expected, old, actual] =
        [&dense, &sparse, &prefix].map(|art| art.propose_release_step(&a, &b, &plan).unwrap());
    assert_eq!(actual.report.observations[0].decision, 2);
    assert_ne!(
        old.report.step.checks[0].before_logits,
        expected.report.step.checks[0].before_logits
    );
    assert_eq!(
        actual.report.step.status,
        CausalLmPairedRoleCommonStatus::Accepted
    );
    assert_eq!(
        serde_json::to_value(actual.report.step).unwrap(),
        serde_json::to_value(expected.report.step).unwrap()
    );
    let candidate = actual.artifact.unwrap();
    assert_eq!(
        candidate.role_parameters(),
        expected.artifact.unwrap().role_parameters()
    );
    assert_eq!(
        serde_json::from_str::<serde_json::Value>(&candidate.to_json().unwrap()).unwrap()
            ["observed_content_prefix_steps"],
        1
    );
}
