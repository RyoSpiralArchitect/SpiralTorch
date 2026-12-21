use super::*;
use crate::causal_lm::{
    CausalLmBoundRoleContinuationPlan, CausalLmBoundRoleContinuationTarget, CausalLmSpanFit,
    CausalLmSpanInventoryPolicy, NativeCausalLmBoundRolePrefix,
};

#[path = "keyed_readout_span_chunk_tests.rs"]
mod chunk_tests;
#[path = "keyed_readout_span_command_tests.rs"]
mod command_tests;

fn answers(
    view: &NativeCausalLmBoundRoleReadout,
    ids: &[usize],
) -> NativeCausalLmPreparedBoundRoleContinuation {
    view.prepare_continuation(&CausalLmBoundRoleContinuationPlan {
        targets: ids
            .iter()
            .map(|&token_id| CausalLmBoundRoleContinuationTarget {
                token_id,
                foil_id: None,
            })
            .collect(),
    })
    .unwrap()
}

#[test]
fn training_cache_quote_is_minimal_and_does_not_prefill_or_consume_the_last_target() {
    use crate::causal_lm::decoder::work_counts;
    let m = model();
    let pre = [2, 1, 5];
    let suffix = [2, 5];
    let binding = CausalLmRoleBinding {
        positions: [0, 2],
        axes: vec![0, 2],
    };
    let quote =
        |p, s, position, n| m.bound_role_continuation_budget(SITE, p, s, position, n, &binding);
    work_counts::take();
    let budgets = [1, 2, 3].map(|n| quote(pre.len(), suffix.len(), 3, n).unwrap());
    assert!(quote(3, 2, 3, 0).is_err());
    assert!(quote(3, 2, 3, 33).is_err());
    assert!(quote(3, 2, 2, 1).is_err());
    assert!(quote(3, 2, 5, 1).is_err());
    assert!(quote(3, 0, 3, 1).is_err());
    assert!(quote(3, usize::MAX, 3, 2).is_err());
    assert!(quote(2, 2, 2, 1).is_err()); // second anchor outside prefix
    assert!(m
        .bound_role_continuation_budget("not-a-site", 3, 2, 3, 1, &binding)
        .is_err());
    assert_eq!(work_counts::take(), [0, 0, 0]);
    for b in budgets {
        let end = pre.len() + suffix.len() + b.decisions - 1;
        assert_eq!(b.last_snapshot_tokens, end);
        assert_eq!(
            b.required_cache_values,
            m.context_cache_values(end, CAP).unwrap() + m.config.width + 3
        );
        assert_eq!(
            b.retained_snapshot_upper_values,
            b.required_cache_values * b.decisions
        );
        assert!(b.retained_snapshot_upper_values <= b.snapshot_limit_values);
        let prepare = |cap| -> crate::causal_lm::CausalLmResult<_> {
            let prefix = m.prepare_bound_role_prefix(SITE, &pre, cap, binding.clone())?;
            let v = prefix.bind_suffix_from_prefix_keys(&suffix, 3)?;
            v.prepare_continuation(&CausalLmBoundRoleContinuationPlan {
                targets: vec![
                    CausalLmBoundRoleContinuationTarget {
                        token_id: 4,
                        foil_id: None
                    };
                    b.decisions
                ],
            })
        };
        assert!(prepare(b.required_cache_values).is_ok());
        assert!(prepare(b.required_cache_values - 1).is_err());
    }
}

#[test]
fn full_span_ce_fits_through_the_stop_and_does_not_overweight_a_long_answer() {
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
    let a = p
        .bind_suffix_from_prefix_keys(&[2, 2, 5, 0, 4, 6, 4, 1, 6], 3)
        .unwrap();
    let b = p
        .bind_suffix_from_prefix_keys(&[2, 5, 2, 0, 4, 6, 4, 1, 6], 3)
        .unwrap();
    let short = answers(&a, &[4, 6]);
    let long = answers(&b, &[4, 1, 6]);
    let cases = [&short, &long];
    let root = residual(&a)
        .with_suffix_readout(Position, Scope)
        .unwrap()
        .with_suffix_modulation(Cue)
        .unwrap()
        .with_observed_suffix_key_value_readout([0, 2], Aligned, CausalLmSuffixKeyValueInit::Keep)
        .unwrap()
        .with_suffix_value_spans(0, 6, 2, true)
        .unwrap()
        .with_span_prefix_keys(true)
        .unwrap();
    let f = root
        .propose_span_trajectory_step(&cases, 0.125, CausalLmSpanFit::FullAnswer)
        .unwrap();
    let one = root
        .propose_span_trajectory_step(&cases, 0.125, CausalLmSpanFit::FirstToken)
        .unwrap();
    assert_eq!(f.report.answers, 2);
    assert_eq!(f.report.decisions, 5);
    assert_ne!(one.report.logp_gradient, f.report.logp_gradient);
    let metric = |a: &NativeCausalLmBoundRoleArtifact| {
        (short.score(a, None).unwrap().mean_nll + long.score(a, None).unwrap().mean_nll) / 2.
    };
    assert!((metric(&root) - f.report.before.mean_answer_nll).abs() < 1e-12);
    let child = f.artifact.unwrap();
    assert!(metric(&child) < metric(&root));
    assert_eq!(child.artifact_id(), f.report.deployed_id);
    let missing_end = answers(&b, &[4, 1]);
    let foreign = answers(&b, &[3, 6]);
    for bad in [&missing_end, &foreign] {
        assert!(root
            .propose_span_trajectory_step(&[bad], 0.125, CausalLmSpanFit::FullAnswer)
            .is_err());
    }
    assert!(root
        .propose_span_trajectory_step(&[&short, &short], 0.125, CausalLmSpanFit::FullAnswer)
        .is_err());
    for j in 0..8 {
        let loss = |d: f32| {
            let mut shared = [0.; 4];
            let mut modulation = [0.; 4];
            if j < 4 {
                shared[j] = d
            } else {
                modulation[j - 4] = d
            }
            metric(&mod_weights(&weighted(&root, shared).unwrap(), modulation).unwrap())
        };
        let h = 1_f32 / 64.;
        let logp = (loss(-h) - loss(h)) / (2. * f64::from(h));
        assert!((logp - f.report.logp_gradient[j]).abs() < 4e-4);
    }
}

#[test]
fn stop_phase_is_causal_differentiable_and_deploys_only_on_its_exact_parent() {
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
    let a = view(&[2, 2, 5, 0, 4, 6, 4, 1, 6]);
    let b = view(&[2, 5, 2, 0, 4, 6, 4, 1, 6]);
    let malformed = view(&[2, 2, 2, 0, 4, 6, 4, 1, 6]);
    let short = answers(&a, &[4, 6]);
    let long = answers(&b, &[4, 1, 6]);
    let cases = [&short, &long];
    let plain = residual(&a).with_suffix_readout(Position, Scope).unwrap();
    let root = plain
        .with_observed_suffix_key_value_readout([0, 2], Aligned, CausalLmSuffixKeyValueInit::Keep)
        .unwrap()
        .with_suffix_value_spans(0, 6, 2, true)
        .unwrap()
        .with_span_prefix_keys(true)
        .unwrap();
    let deploy = root.bind_span_tap_update(&root).unwrap();
    let loss = |h: &NativeCausalLmBoundRoleArtifact| {
        (short.score(h, None).unwrap().mean_nll + long.score(h, None).unwrap().mean_nll) * 0.5
    };
    assert!(plain.with_span_stop_phase("addressed_endpoint").is_err());
    assert!(root.with_span_stop_phase("teacher_length").is_err());
    assert!(root.propose_span_stop_step(&cases, 0.1).is_err());
    for mode in ["addressed_endpoint", "length_progress"] {
        let h = root.with_span_stop_phase(mode).unwrap();
        assert_eq!(h.span_stop_phase(), Some((mode, [0.; 2])));
        assert_eq!(loss(&root).to_bits(), loss(&h).to_bits());
        assert_eq!(
            h.without_span_stop_phase().unwrap().artifact_id(),
            root.artifact_id()
        );
        assert!(root.bind_span_tap_update(&h).is_err());
        assert!(h.with_span_prefix_keys(false).is_err());
        assert!(h.without_suffix_value_spans().is_err());
        let raw = h.to_json().unwrap();
        assert!(rehydrate(&raw.replace("artifact.v22", "artifact.v21")).is_err());
        let with = |w: [f32; 2]| {
            let from = format!(r#""mode":"{mode}","weight_bits":[0,0]"#);
            let to = format!(
                r#""mode":"{mode}","weight_bits":[{},{}]"#,
                w[0].to_bits(),
                w[1].to_bits()
            );
            assert!(raw.contains(&from));
            rehydrate(&raw.replace(&from, &to))
        };
        assert!(with([f32::NAN, 0.]).is_err());
        assert!(with([0., 65.]).is_err());
        let updated = h.propose_span_stop_step(&cases, 0.125).unwrap();
        let child = updated.artifact.unwrap();
        assert_eq!(updated.report.schema, "spiraltorch.span_stop_phase_step.v1");
        assert_eq!(updated.report.decisions, 5);
        for i in 0..2 {
            let eval = |v: f32| {
                let mut w = [0.; 2];
                w[i] = v;
                loss(&with(w).unwrap())
            };
            let dx = 1_f32 / 128.;
            let numeric = (eval(-dx) - eval(dx)) / (2. * f64::from(dx));
            assert!((numeric - updated.report.logp_gradient[i]).abs() < 4e-4);
        }
        assert!(loss(&child) < loss(&root));
        assert_eq!(
            child.role_logits(&malformed).unwrap(),
            root.role_logits(&malformed).unwrap()
        );
        assert_eq!(
            child.with_span_stop_phase(mode).unwrap().artifact_id(),
            child.artifact_id()
        );
        let paired = deploy.with_span_stop_update(&child).unwrap();
        assert_eq!(paired.source_head_id(), root.artifact_id());
        assert_eq!(paired.readout_head_id(), child.artifact_id());
        let other = if mode == "length_progress" {
            "addressed_endpoint"
        } else {
            "length_progress"
        };
        assert!(paired
            .with_span_stop_update(&root.with_span_stop_phase(other).unwrap())
            .is_err());
        assert!(deploy
            .with_span_stop_update(&weighted(&child, [1.; 4]).unwrap())
            .is_err());
    }
}

#[path = "keyed_readout_source_trust_tests.rs"]
mod source_trust_tests;
#[path = "keyed_readout_successor_tests.rs"]
mod successor_tests;

#[test]
fn span_tap_deployment_allows_only_shared_and_modulated_output_weights() {
    let m = model();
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
    let view = prefix
        .bind_suffix_from_prefix_keys(&[2, 2, 5, 0, 4, 6, 1, 6], 3)
        .unwrap();
    let plain = residual(&view);
    assert!(plain.bind_span_tap_update(&plain).is_err());
    let root = plain
        .with_suffix_readout(Position, Scope)
        .unwrap()
        .with_suffix_modulation(Cue)
        .unwrap()
        .with_suffix_value_spans(0, 6, 2, true)
        .unwrap()
        .with_span_prefix_keys(true)
        .unwrap();
    let changed = mod_weights(
        &weighted(&root, [1., -2., 3., -4.]).unwrap(),
        [2., 1., -1., 0.],
    )
    .unwrap();
    let deploy = root.bind_span_tap_update(&changed).unwrap();
    assert_eq!(deploy.source_head_id(), root.artifact_id());
    assert_eq!(deploy.readout_head_id(), changed.artifact_id());
    for (before, after) in [
        ("\"signal\":\"cue\"", "\"signal\":\"bound_order\""),
        ("\"gain_bits\":1065353216", "\"gain_bits\":1056964608"),
        ("\"max_tokens\":2", "\"max_tokens\":3"),
    ] {
        let raw = changed.to_json().unwrap();
        let altered = raw.replace(before, after);
        assert_ne!(altered, raw);
        assert!(root
            .bind_span_tap_update(&rehydrate(&altered).unwrap())
            .is_err());
    }
    assert!(root
        .bind_span_tap_update(&changed.with_span_prefix_keys(false).unwrap())
        .is_err());
    assert!(root.bind_span_tap_update(&plain).is_err());
}

#[test]
fn inferred_prefix_keys_do_not_unpin_cue_positions_or_accept_swapped_or_foreign_selectors() {
    let m = model();
    let prefix = |keys: [usize; 2]| {
        m.prepare_bound_role_prefix(
            SITE,
            &[keys[0], 1, keys[1]],
            CAP,
            CausalLmRoleBinding {
                positions: [0, 2],
                axes: vec![0, 1, 2, 3],
            },
        )
        .unwrap()
    };
    let old_view = prefix([2, 5])
        .bind_suffix_from_prefix_keys(&[2, 2, 5, 0, 4, 6, 1, 6], 3)
        .unwrap();
    let old = residual(&old_view)
        .with_suffix_readout(Position, Scope)
        .unwrap()
        .with_suffix_value_spans(0, 6, 2, true)
        .unwrap();
    let new = old.with_span_prefix_keys(true).unwrap();
    assert_eq!(
        new.with_span_prefix_keys(false).unwrap().artifact_id(),
        old.artifact_id()
    );
    let raw = new.to_json().unwrap();
    assert_eq!(rehydrate(&raw).unwrap().artifact_id(), new.artifact_id());
    assert!(rehydrate(&raw.replace("artifact.v21", "artifact.v20")).is_err());
    let p = prefix([7, 3]);
    let ids = [7, 7, 3, 0, 4, 6, 1, 6];
    let good = p.bind_suffix_from_prefix_keys(&ids, 3).unwrap();
    assert!(old.role_logits(&good).is_err());
    assert!(new.role_logits(&good).is_ok());
    assert!(new
        .role_logits(&p.bind_suffix_from_prefix_keys(&ids, 4).unwrap())
        .is_err());
    let reversed = p
        .bind_suffix(
            &ids,
            CausalLmTokenCueRoute {
                position: 3,
                positive_id: 3,
                negative_id: 7,
            },
        )
        .unwrap();
    assert!(new.role_logits(&reversed).is_err());
    assert!(p.bind_suffix_from_prefix_keys(&[1, 7, 3], 3).is_err());
}

#[test]
fn located_query_does_not_widen_its_parent_and_abstention_uses_the_original_decoder() {
    use crate::causal_lm::{CausalLmSpanQueryPolicy, NativeCausalLmContext};
    let m = model();
    let pre = [2, 1, 5];
    let prepare = |axes| {
        m.prepare_bound_role_prefix(
            SITE,
            &pre,
            CAP,
            CausalLmRoleBinding {
                positions: [0, 2],
                axes,
            },
        )
        .unwrap()
    };
    let p = prepare(vec![0, 1, 2, 3]);
    let v = p
        .bind_suffix_from_prefix_keys(&[2, 2, 5, 0, 4, 6, 1, 6], 3)
        .unwrap();
    let h = residual(&v)
        .with_suffix_readout(Position, Scope)
        .unwrap()
        .with_suffix_value_spans(0, 6, 2, true)
        .unwrap()
        .with_span_prefix_keys(true)
        .unwrap();
    let pin = h.to_json().unwrap();
    let policy = CausalLmSpanQueryPolicy {
        boundary_id: 3,
        max_query_tokens: 4,
    };
    let ids = [1, 2, 1, 3, 5, 2, 0, 4, 6, 1, 6];
    assert!(h
        .role_logits(&p.bind_suffix_from_prefix_keys(&ids, 4).unwrap())
        .is_err());
    let cursor = h.span_query_generator(&p, &ids, policy, 1).unwrap();
    assert_eq!(cursor.observation().cue_position, Some(4));
    assert!(cursor.successor_gain_crossover(4).is_err());
    assert!(cursor.successor_logits_at_gain(0.5).is_err());
    assert_eq!(cursor.finish_reason(), None);
    assert_eq!(cursor.observation().boundary_position, Some(6));
    assert_eq!(cursor.parent_id(), h.artifact_id());
    assert_ne!(
        cursor.policy_id(),
        h.span_query_generator(
            &p,
            &ids,
            CausalLmSpanQueryPolicy {
                max_query_tokens: 3,
                ..policy
            },
            1
        )
        .unwrap()
        .policy_id()
    );
    let bad = [2, 5, 3, 5, 2, 0, 4, 6, 1, 6];
    assert!(h
        .span_query_generator(&prepare(vec![0, 1]), &bad, policy, 2)
        .is_err());
    for policy in [
        CausalLmSpanQueryPolicy {
            boundary_id: 0,
            ..policy
        },
        CausalLmSpanQueryPolicy {
            max_query_tokens: usize::MAX,
            ..policy
        },
    ] {
        assert!(h.span_query_generator(&p, &bad, policy, 2).is_err());
    }
    let mut cursor = h.span_query_generator(&p, &bad, policy, 2).unwrap();
    assert_eq!(cursor.observation().reason, "ambiguous_query_key");
    assert!(cursor.successor_gain_crossover(4).is_err());
    assert!(cursor.successor_logits_at_gain(0.5).is_err());
    let mut ordinary = NativeCausalLmContext::new(m, pre.to_vec(), CAP)
        .unwrap()
        .with_suffix(&bad)
        .unwrap();
    while let Some((s, row)) = cursor.step_with_logits().unwrap() {
        assert_eq!(row.data(), ordinary.logit_values());
        if cursor.finish_reason().is_none() {
            ordinary.append(s.token_id).unwrap();
        }
    }
    assert!(cursor.successor_gain_crossover(4).unwrap().is_none());
    assert!(cursor.successor_logits_at_gain(0.5).unwrap().is_none());
    assert_eq!(pin, h.to_json().unwrap());
}

const REGISTERED: [usize; 4] = [0, 2, 5, 3];
const INVENTORY_POLICY: CausalLmSpanInventoryPolicy = CausalLmSpanInventoryPolicy {
    boundary_id: 3,
    max_query_tokens: 4,
    max_prefix_tokens: 16,
};

fn registered_head(
    m: &NativeCausalLm,
) -> (
    NativeCausalLmBoundRolePrefix,
    NativeCausalLmBoundRoleArtifact,
) {
    let prefix = m
        .prepare_bound_role_prefix(
            SITE,
            &REGISTERED,
            CAP,
            CausalLmRoleBinding {
                positions: [1, 2],
                axes: vec![0, 1, 2, 3],
            },
        )
        .unwrap();
    let view = prefix
        .bind_suffix_from_prefix_keys(&[2, 3, 5, 2, 0, 4, 6, 1, 6], REGISTERED.len())
        .unwrap();
    let head = residual(&view)
        .with_suffix_readout(Position, Scope)
        .unwrap()
        .with_suffix_value_spans(0, 6, 2, true)
        .unwrap()
        .with_span_prefix_keys(true)
        .unwrap();
    (prefix, head)
}

#[test]
fn fixed_and_inventory_queries_never_complete_a_key_across_a_second_boundary() {
    use crate::causal_lm::{CausalLmSpanQueryPolicy, NativeCausalLmContext};
    let m = model();
    let (prefix, head) = registered_head(&m);
    let policy = CausalLmSpanQueryPolicy {
        boundary_id: INVENTORY_POLICY.boundary_id,
        max_query_tokens: INVENTORY_POLICY.max_query_tokens,
    };
    let inv = head
        .prepare_span_inventory(&m, SITE, &REGISTERED, CAP, INVENTORY_POLICY)
        .unwrap();
    let run = |suffix: &[usize]| {
        [
            head.span_query_generator(&prefix, suffix, policy, 2)
                .unwrap(),
            head.inventory_query_generator(&inv, suffix, 2).unwrap(),
        ]
    };
    // A key repeated in a value and a boundary *in* a value do not spoil a valid header.
    let positive = [2, 3, 5, 2, 0, 2, 6, 3, 6];
    let [fixed, inferred] = run(&positive);
    assert_eq!(inferred.inventory().unwrap().token_ids, Some([2, 5]));
    for cursor in [fixed, inferred] {
        let q = cursor.observation();
        assert_eq!(
            (q.reason, q.cue_position, q.boundary_position),
            ("located", Some(4), Some(5))
        );
    }
    for (suffix, reasons) in [
        (
            &[2, 3, 5, 3, 2, 0, 2, 6, 3, 6][..],
            ["invalid_source_header"; 2],
        ),
        (
            &[2, 3, 5, 6, 2, 0, 2, 6, 3, 6],
            ["invalid_source_header"; 2],
        ),
        (
            &[2, 3, 5, 0, 2, 6, 3, 6],
            ["invalid_declarations_or_values", "missing_shared_keys"],
        ),
    ] {
        for (mut cursor, reason) in run(suffix).into_iter().zip(reasons) {
            let q = cursor.observation();
            assert_eq!(
                (q.reason, q.cue_position, q.boundary_position),
                (reason, None, Some(5))
            );
            if let Some(report) = cursor.inventory() {
                assert_eq!(
                    (report.status, report.positions, report.token_ids),
                    (reason, None, None)
                );
            }
            let mut ordinary = NativeCausalLmContext::new(m.clone(), REGISTERED.to_vec(), CAP)
                .unwrap()
                .with_suffix(suffix)
                .unwrap();
            while let Some((step, row)) = cursor.step_with_logits().unwrap() {
                assert_eq!(row.data(), ordinary.logit_values());
                if cursor.finish_reason().is_none() {
                    ordinary.append(step.token_id).unwrap();
                }
            }
        }
    }
}

#[test]
fn transferred_rank_gate_accepts_local_support_without_weakening_its_source_pins() {
    use crate::causal_lm::{CausalLmSpanKeyFitPlan, CausalLmSpanKeyResidualPlan};
    use sha2::{Digest, Sha256};

    let m = model();
    let (_, head) = registered_head(&m);
    let mut fit = CausalLmSpanKeyFitPlan::new("both", 32, 2., 0.125).unwrap();
    let mut labels = Vec::new();
    for [a, b, c] in [[2, 5, 7], [5, 7, 2], [7, 2, 5]] {
        fit.add_case(
            vec![0, 8, 1, a, 10, 1, b, 10, 8, c, 3],
            vec![9, a, 4, b, 4, c],
            Some(a),
        )
        .unwrap();
        labels.push(vec![a]);
    }
    for eligible in [vec![2, 5], vec![]] {
        fit.add_case(vec![0, 1, 2, 1, 5, 8, 7, 3], vec![4, 2, 4, 5, 4, 7], None)
            .unwrap();
        labels.push(eligible);
    }
    let prior = head
        .fit_span_key_selector(&m, SITE, INVENTORY_POLICY, &fit)
        .unwrap();
    let gate = prior
        .fit_rank_admission(&head, &m, SITE, &fit, "offset")
        .unwrap();
    let mut origin_fit = serde_json::to_value(&fit).unwrap();
    let first = origin_fit["cases"][0].clone();
    origin_fit["epochs"] = 16.into();
    let origin_fit =
        CausalLmSpanKeyFitPlan::from_json(&serde_json::to_vec(&origin_fit).unwrap()).unwrap();
    let origin = head
        .fit_span_key_selector(&m, SITE, INVENTORY_POLICY, &origin_fit)
        .unwrap();
    assert_ne!(origin.selector_id(), prior.selector_id());
    let plan = CausalLmSpanKeyResidualPlan::new(fit, "none", vec![])
        .unwrap()
        .with_modifier_basis("polarized_governed")
        .unwrap()
        .with_eligibility(labels, vec![])
        .unwrap();
    let scope = origin
        .fit_scope_residual(&head, &m, SITE, &plan)
        .unwrap()
        .with_scope_admission("gap_only")
        .unwrap();
    assert_eq!(scope.frozen_selector_id(), Some(origin.selector_id()));
    let transferred = prior
        .with_frozen_scope(&scope)
        .unwrap()
        .with_rank_admission(&gate)
        .unwrap();
    let support = serde_json::json!({"gap":1., "max_shift":0.5,
        "examples":[{"field":"prefix","governor":1,"rival":5,"case":first}]});
    let fitted = transferred
        .fit_governor_support(&head, &m, SITE, &serde_json::to_vec(&support).unwrap())
        .unwrap();
    let raw = fitted.to_json().unwrap();
    let restored =
        NativeCausalLmSpanKeySelector::from_json(raw.as_bytes(), fitted.selector_id()).unwrap();
    assert_eq!(
        restored.source_scope_selector_id(),
        Some(scope.selector_id())
    );
    assert_eq!(restored.frozen_selector_id(), Some(prior.selector_id()));
    assert_eq!(restored.to_json().unwrap(), raw);

    for (name, pin, error) in [
        (
            "source_scope_selector_id",
            scope.selector_id(),
            "transferred scope source pin mismatch",
        ),
        (
            "base_id",
            transferred.selector_id(),
            "local governor support base selector mismatch",
        ),
    ] {
        let needle = format!(r#""{name}":"{pin}""#);
        let altered = raw.replace(&needle, &format!(r#""{name}":"{}""#, prior.selector_id()));
        assert_ne!(altered, raw);
        let rehashed = format!("sha256:{:x}", Sha256::digest(altered.as_bytes()));
        let failure = NativeCausalLmSpanKeySelector::from_json(altered.as_bytes(), &rehashed)
            .err()
            .unwrap();
        assert_eq!(failure.to_string(), error);
    }
}

#[test]
fn rank_admission_distinguishes_an_absent_predecessor_from_an_observed_zero_embedding() {
    use crate::causal_lm::{CausalLmSpanKeyFitPlan, NativeCausalLmContext};
    let mut config = config();
    config["n_positions"] = 32.into();
    let mut weights = parameters();
    let (shape, positions) = weights.get_mut("wpe.weight").unwrap();
    shape[0] = 32;
    positions.resize(shape.iter().product(), 0.);
    let (shape, embeddings) = weights.get_mut("wte.weight").unwrap();
    for id in [8, 9] {
        embeddings[id * shape[1]..(id + 1) * shape[1]].fill(0.);
    }
    let m = attach(
        NativeCausalLm::from_gpt2_json(
            &serde_json::to_vec(&config).unwrap(),
            &archive(&weights),
            Default::default(),
        )
        .unwrap(),
        SITE,
    );
    let (_, head) = registered_head(&m);
    let mut plan = CausalLmSpanKeyFitPlan::new("both", 1, 4., 0.125).unwrap();
    for [a, b, c] in [
        [2, 5, 7],
        [2, 7, 5],
        [5, 2, 7],
        [5, 7, 2],
        [7, 2, 5],
        [7, 5, 2],
    ] {
        plan.add_case(
            vec![0, 8, a, 1, b, 1, c, 3],
            vec![9, a, 4, b, 4, c],
            Some(a),
        )
        .unwrap();
    }
    plan.add_case(vec![0, 1, 2, 1, 5, 1, 7, 3], vec![4, 2, 4, 5, 4, 7], None)
        .unwrap();
    let raw = head
        .fit_span_key_selector(&m, SITE, INVENTORY_POLICY, &plan)
        .unwrap();
    let gated = raw
        .fit_rank_admission(&head, &m, SITE, &plan, "offset")
        .unwrap();
    for selector in [&raw, &gated] {
        assert!(!selector.to_json().unwrap().contains("\"complete_markers\""));
    }
    let mut reference = None;
    for (prefix_marker, header_marker) in
        [(true, true), (false, true), (true, false), (false, false)]
    {
        let mut pre = vec![0];
        pre.extend(prefix_marker.then_some(8));
        pre.extend([2, 1, 5, 1, 7, 3]);
        let mut suffix = vec![5, 3];
        suffix.extend(header_marker.then_some(9));
        suffix.extend([2, 4, 5, 4, 7, 0, 8, 6, 9, 6]);
        let inv = head
            .prepare_span_inventory(&m, SITE, &pre, CAP, INVENTORY_POLICY)
            .unwrap();
        let plain = raw.query_generator(&head, &inv, &suffix, 1).unwrap();
        let mut strict = gated.query_generator(&head, &inv, &suffix, 1).unwrap();
        let r = plain.selection().unwrap();
        let g = strict.selection().unwrap();
        assert_eq!(g.candidate_ids, [2, 5, 7]);
        assert!(r.admission.is_none());
        assert_eq!(r.dropped_id, Some(2));
        assert_eq!(plain.observation().reason, "located");
        assert_eq!(r.scores, g.scores);
        assert!(g.best_gap >= g.required_gap);
        let gate = g.admission.as_ref().unwrap();
        let numeric = (g.scores, g.best_gap, gate.null_score);
        assert_eq!(numeric, *reference.get_or_insert(numeric));
        let complete = prefix_marker && header_marker;
        for decision in [r, g] {
            assert_eq!(decision.complete_markers, complete);
            let value = serde_json::to_value(decision).unwrap();
            let json: serde_json::Value =
                serde_json::from_str(&serde_json::to_string(decision).unwrap()).unwrap();
            assert_eq!(value["complete_markers"].as_bool(), Some(complete));
            assert_eq!(json["complete_markers"].as_bool(), Some(complete));
        }
        assert_eq!(gate.complete_markers, complete);
        assert_eq!(g.dropped_id, complete.then_some(2));
        if complete {
            assert_eq!(strict.observation().reason, "located");
            assert_eq!(strict.inventory().unwrap().token_ids, Some([5, 7]));
        } else {
            assert_eq!(strict.observation().reason, "selector_abstained");
            assert_eq!(strict.observation().cue_position, None);
            assert_eq!(strict.inventory().unwrap().token_ids, None);
            let base = NativeCausalLmContext::new(m.clone(), pre, CAP)
                .unwrap()
                .with_suffix(&suffix)
                .unwrap();
            let (_, row) = strict.step_with_logits().unwrap().unwrap();
            assert_eq!(row.data(), base.logit_values());
        }
    }
}

#[test]
fn inferred_prefix_coordinates_reproduce_explicit_rows_without_rewriting_the_saved_head() {
    use crate::causal_lm::{
        CausalLmSpanInventoryPolicy, CausalLmSpanQueryPolicy, NativeCausalLmContext,
    };
    let m = model();
    let binding = |positions| CausalLmRoleBinding {
        positions,
        axes: vec![0, 1, 2, 3],
    };
    let head = |v: &NativeCausalLmBoundRoleReadout| {
        residual(v)
            .with_suffix_readout(Position, Scope)
            .unwrap()
            .with_suffix_value_spans(0, 6, 2, true)
            .unwrap()
            .with_span_prefix_keys(true)
            .unwrap()
    };
    let orig = m
        .prepare_bound_role_prefix(SITE, &[2, 1, 5], CAP, binding([0, 2]))
        .unwrap();
    let suffix = [2, 3, 5, 2, 0, 4, 6, 1, 6];
    let parent = head(&orig.bind_suffix_from_prefix_keys(&suffix, 3).unwrap());
    let pre = [0, 1, 2, 7, 5, 3];
    let o = m
        .prepare_bound_role_prefix(SITE, &pre, CAP, binding([2, 4]))
        .unwrap();
    let v = o.bind_suffix_from_prefix_keys(&suffix, 6).unwrap();
    let oracle = head(&v);
    let policy = CausalLmSpanInventoryPolicy {
        boundary_id: 3,
        max_prefix_tokens: 9,
        max_query_tokens: 3,
    };
    let q = CausalLmSpanQueryPolicy {
        boundary_id: 3,
        max_query_tokens: 3,
    };
    let inv = parent
        .prepare_span_inventory(&m, SITE, &pre, CAP, policy)
        .unwrap();
    assert_eq!(inv.token_count(), pre.len());
    {
        use crate::causal_lm::decoder::work_counts;
        let size = |h| {
            parent.span_inventory_cache_requirement(&m, SITE, pre.len(), suffix.len(), h, policy)
        };
        work_counts::take();
        let one = size(1).unwrap();
        let two = size(2).unwrap();
        assert!(two > one);
        assert!(size(0).is_err());
        assert!(parent
            .span_inventory_cache_requirement(&m, SITE, pre.len(), usize::MAX, 1, policy)
            .is_err());
        assert!(parent
            .span_inventory_cache_requirement(
                &m,
                "not-a-keyed-site",
                pre.len(),
                suffix.len(),
                1,
                policy
            )
            .is_err());
        assert_eq!(work_counts::take(), [0, 0, 0]);
        for (h, need) in [(1, one), (2, two)] {
            let bounded = parent
                .prepare_span_inventory(&m, SITE, &pre, need, policy)
                .unwrap();
            let mut cursor = parent
                .inventory_query_generator(&bounded, &suffix, h)
                .unwrap();
            while cursor.step_with_logits().unwrap().is_some() {}
            let short = parent
                .prepare_span_inventory(&m, SITE, &pre, need - 1, policy)
                .unwrap();
            assert!(parent
                .inventory_query_input_count(&short, suffix.len(), h)
                .is_err());
        }
    }
    assert!(parent.span_query_generator(&o, &suffix, q, 2).is_err());
    assert!(oracle.inventory_query_generator(&inv, &suffix, 2).is_err());
    assert!(parent
        .span_inventory_input_count(&m, SITE, pre.len(), 1, policy)
        .is_err());
    assert!(parent
        .inventory_query_generator(&inv, &suffix, usize::MAX)
        .is_err());
    let mut a = parent.inventory_query_generator(&inv, &suffix, 2).unwrap();
    let mut b = oracle.span_query_generator(&o, &suffix, q, 2).unwrap();
    assert_eq!(a.parent_id(), parent.artifact_id());
    assert_eq!(a.inventory().unwrap().positions, Some([2, 4]));
    assert_ne!(a.policy_id(), b.policy_id());
    assert!(b.inventory().is_none());
    while let Some((step, row)) = a.step_with_logits().unwrap() {
        let (s, z) = b.step_with_logits().unwrap().unwrap();
        assert_eq!(step, s);
        assert_eq!(row.data(), z.data());
    }
    let short = [2, 1];
    let bad = parent
        .prepare_span_inventory(&m, SITE, &short, CAP, policy)
        .unwrap();
    let mut g = parent.inventory_query_generator(&bad, &suffix, 2).unwrap();
    assert_eq!(g.inventory().unwrap().status, "missing_prefix_opener");
    let mut ordinary = NativeCausalLmContext::new(m, short.to_vec(), CAP)
        .unwrap()
        .with_suffix(&suffix)
        .unwrap();
    while let Some((s, z)) = g.step_with_logits().unwrap() {
        assert_eq!(z.data(), ordinary.logit_values());
        if g.finish_reason().is_none() {
            ordinary.append(s.token_id).unwrap();
        }
    }
}

#[test]
fn optional_selector_fits_markers_restores_bits_and_does_not_override_duplicates() {
    check_selector_runtime(false);
}

#[test]
fn selected_but_coincident_anchor_embeddings_use_every_original_decoder_row() {
    check_selector_runtime(true);
}

fn check_selector_runtime(coincident: bool) {
    use crate::causal_lm::{
        CausalLmSpanInventoryPolicy, CausalLmSpanKeyFitPlan, NativeCausalLmSpanKeySelector,
    };
    let mut m = model();
    if coincident {
        let ids: Vec<_> = (0..m.config.vocabulary)
            .map(|id| if id == 7 { 5 } else { id })
            .collect();
        m.token = m.token.gather_rows(&ids).unwrap();
    }
    let n = m.config.positions;
    m.position = m
        .position
        .gather_rows(&(0..32).map(|i| i % n).collect::<Vec<_>>())
        .unwrap();
    m.config.positions = 32;
    let orig = m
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
    let view = orig
        .bind_suffix_from_prefix_keys(&[2, 3, 5, 2, 0, 4, 6, 1, 6], 3)
        .unwrap();
    let head = residual(&view)
        .with_suffix_readout(Position, Scope)
        .unwrap()
        .with_suffix_value_spans(0, 6, 2, true)
        .unwrap()
        .with_span_prefix_keys(true)
        .unwrap();
    let policy = CausalLmSpanInventoryPolicy {
        boundary_id: 3,
        max_prefix_tokens: 16,
        max_query_tokens: 4,
    };
    let mut plan = CausalLmSpanKeyFitPlan::new("both", 96, 2., 0.5).unwrap();
    for [a, b, c] in [[2, 5, 7], [5, 7, 2], [7, 2, 5]] {
        plan.add_case(vec![0, 1, a, 1, b, c, 3], vec![4, a, b, 4, c], Some(a))
            .unwrap();
        plan.add_case(vec![0, 1, a, b, c, 3], vec![a, b, 4, c], None)
            .unwrap();
    }
    let root = head.to_json().unwrap();
    let s = head.fit_span_key_selector(&m, SITE, policy, &plan).unwrap();
    assert!(s.report().final_mean_ce < s.report().initial_mean_ce);
    let raw = s.to_json().unwrap();
    assert!(NativeCausalLmSpanKeySelector::from_json(raw.as_bytes(), head.artifact_id()).is_err());
    let restored =
        NativeCausalLmSpanKeySelector::from_json(raw.as_bytes(), s.selector_id()).unwrap();
    assert_eq!(s.report(), restored.report());
    if !coincident {
        use crate::causal_lm::{decoder::work_counts, CausalLmSpanKeyResidualPlan as Plan};
        let fit = |bad: bool| {
            let mut plan = CausalLmSpanKeyFitPlan::new("both", 16, 2., 0.5).unwrap();
            let hdr = vec![2, 5, 7];
            plan.add_case(vec![0, 4, 1, 2, 1, 1, 5, 7, 3], hdr.clone(), Some(2))
                .unwrap();
            plan.add_case(
                if bad {
                    vec![0, 1, 4, 2, 1, 1, 5, 7, 3]
                } else {
                    vec![0, 1, 1, 2, 4, 1, 5, 7, 3]
                },
                hdr.clone(),
                Some(5),
            )
            .unwrap();
            plan.add_case(vec![0, 1, 2, 1, 5, 7, 3], hdr, None).unwrap();
            plan
        };
        assert!(Plan::new(fit(false), "aligned", vec![[0, 1], [1, 2]]).is_err());
        work_counts::take();
        let bad = Plan::new(fit(true), "aligned", vec![[0, 1]]).unwrap();
        assert!(s.fit_scope_residual(&head, &m, SITE, &bad).is_err());
        assert_eq!(work_counts::take(), [0, 0, 0]);
        let p = Plan::new(fit(false), "aligned", vec![[0, 1]]).unwrap();
        let sel = s.fit_scope_residual(&head, &m, SITE, &p).unwrap();
        let interaction = p.with_modifier_basis("governor_interaction").unwrap();
        let probe = s.fit_scope_residual(&head, &m, SITE, &interaction).unwrap();
        let mut rivals = crate::causal_lm::CausalLmSpanRivalPlan::default();
        // Two lengths in both fields, each with seven unique windows.
        // Each case runs independently, even when the fields repeat.
        for _ in 0..110 {
            rivals
                .add_case(
                    vec![0, 1, 1, 2, 1, 1, 1, 5, 7, 3],
                    vec![4, 4, 2, 4, 4, 4, 5, 7],
                    Some(2),
                )
                .unwrap();
        }
        work_counts::take();
        let err = probe
            .scope_rival_geometry(&head, &m, SITE, &rivals)
            .err()
            .unwrap();
        assert!(err.to_string().contains("decoder work budget"));
        assert_eq!(work_counts::take(), [0, 0, 0]);
        let saved = sel.to_json().unwrap();
        let restored =
            NativeCausalLmSpanKeySelector::from_json(saved.as_bytes(), sel.selector_id()).unwrap();
        assert_eq!(restored.frozen_selector_id(), Some(s.selector_id()));
        assert!(restored.with_scope_admission("singleton").is_err());
        let make_set = |labels, eq| {
            let mut f = fit(false);
            f.add_case(vec![0, 1, 2, 1, 1, 5, 7, 3], vec![2, 5, 7], Some(2))
                .unwrap();
            f.add_case(vec![0, 1, 2, 5, 7, 3], vec![2, 5, 7], None)
                .unwrap();
            Plan::new(f, "aligned", vec![[0, 1]])
                .unwrap()
                .with_eligibility(labels, eq)
        };
        let sets = vec![vec![2], vec![5], vec![2, 5], vec![2], vec![]];
        for (i, v) in [(0, vec![5]), (2, vec![2, 2]), (2, vec![2, 4]), (4, vec![2])] {
            let mut bad = sets.clone();
            bad[i] = v;
            let p = make_set(bad, vec![[0, 3]]).unwrap();
            work_counts::take();
            assert!(s.fit_scope_residual(&head, &m, SITE, &p).is_err());
            assert_eq!(work_counts::take(), [0, 0, 0]);
        }
        for eq in [vec![[3, 0]], vec![[0, 1]], vec![[2, 4]]] {
            let p = make_set(sets.clone(), eq).unwrap();
            work_counts::take();
            assert!(s.fit_scope_residual(&head, &m, SITE, &p).is_err());
            assert_eq!(work_counts::take(), [0, 0, 0]);
        }
        let p = make_set(sets, vec![[0, 3]]).unwrap();
        let set = s.fit_scope_residual(&head, &m, SITE, &p).unwrap();
        let report = set.eligibility_report().unwrap();
        assert_eq!(
            (report.empty_sets, report.multiple_sets, report.equivalences),
            (1, 1, 1)
        );
        let gap = set.with_scope_admission("gap_only").unwrap();
        assert_ne!(gap.selector_id(), set.selector_id());
        assert_eq!(
            gap.with_scope_admission("singleton")
                .unwrap()
                .to_json()
                .unwrap(),
            set.to_json().unwrap()
        );
        assert!(set.with_scope_admission("arbitrary").is_err());
        let plain = head
            .prepare_span_inventory(&m, SITE, &[0, 1, 2, 1, 5, 7, 3], CAP, policy)
            .unwrap();
        let suf = [5, 3, 4, 2, 5, 4, 7, 0, 4, 6, 1, 6];
        let a = set.query_generator(&head, &plain, &suf, 1).unwrap();
        let b = s.query_generator(&head, &plain, &suf, 1).unwrap();
        let decision = a.selection().unwrap();
        assert_eq!(decision.dropped_id, b.selection().unwrap().dropped_id);
        assert!(
            !decision.eligibility.as_ref().unwrap().scoped
                && !decision.eligibility.as_ref().unwrap().vetoed
        );
        assert_eq!(
            decision.scores.map(f64::to_bits),
            b.selection().unwrap().scores.map(f64::to_bits)
        );
        assert!(sel.fit_scope_residual(&head, &m, SITE, &p).is_err());
        assert_eq!(s.to_json().unwrap(), raw);
        assert!(sel.report().final_mean_ce < sel.report().initial_mean_ce);
        let inv = head
            .prepare_span_inventory(&m, SITE, &[0, 1, 2, 1, 5, 7, 3], CAP, policy)
            .unwrap();
        let ids = [5, 3, 4, 2, 5, 4, 7, 0, 4, 6, 1, 6];
        let mut base = s.query_generator(&head, &inv, &ids, 2).unwrap();
        let mut replay = restored.query_generator(&head, &inv, &ids, 2).unwrap();
        let dec = replay.selection().unwrap();
        assert_eq!(dec.scores, base.selection().unwrap().scores);
        assert_eq!(dec.residual.as_ref().unwrap().corrections, [0.; 3]);
        assert_eq!(dec.feature_work.as_ref().unwrap().windows, 0);
        while let Some((step, row)) = base.step_with_logits().unwrap() {
            let (other, copy) = replay.step_with_logits().unwrap().unwrap();
            assert_eq!((step, row.data()), (other, copy.data()));
        }
        let hdr = [5, 3, 2, 5, 7, 0, 4, 6, 1, 6];
        for pre in [[0, 4, 1, 2, 1, 1, 5, 7, 3], [0, 1, 1, 2, 4, 1, 5, 7, 3]] {
            let inv = head
                .prepare_span_inventory(&m, SITE, &pre, CAP, policy)
                .unwrap();
            let cached = inv.with_marker_cache(3).unwrap();
            let before = cached.marker_cache_report().unwrap().unwrap();
            let mut bad = hdr;
            bad[6] = m.config.vocabulary;
            work_counts::take();
            assert!(restored.query_generator(&head, &cached, &bad, 1).is_err());
            assert_eq!(work_counts::take(), [0, 0, 0]);
            assert_eq!(cached.marker_cache_report().unwrap(), Some(before));
            let a = restored.query_generator(&head, &inv, &hdr, 1).unwrap();
            let cold = restored.query_generator(&head, &cached, &hdr, 1).unwrap();
            assert_eq!(
                cold.selection().unwrap().scores,
                a.selection().unwrap().scores
            );
            let loaded = cached.marker_cache_report().unwrap().unwrap();
            assert_eq!(loaded.misses, 3);
            assert!(restored.query_generator(&head, &cached, &bad, 1).is_err());
            assert_eq!(cached.marker_cache_report().unwrap(), Some(loaded));
            let hit = restored.query_generator(&head, &cached, &hdr, 1).unwrap();
            assert_eq!(
                hit.selection().unwrap().scores,
                a.selection().unwrap().scores
            );
            let warm = cached.marker_cache_report().unwrap().unwrap();
            assert_eq!(warm.misses, loaded.misses);
            assert_eq!(warm.hits, loaded.hits + 3);
            let d = a.selection().unwrap();
            let decomp = d.residual.as_ref().unwrap();
            assert!(d.feature_work.as_ref().unwrap().windows > 0);
            assert!(decomp.corrections.iter().any(|v| *v != 0.));
            assert_eq!(
                d.scores,
                std::array::from_fn(|i| decomp.lexical_scores[i] + decomp.corrections[i])
            );
        }
    }
    let inv = head
        .prepare_span_inventory(&m, SITE, &[0, 1, 2, 1, 5, 7, 3], CAP, policy)
        .unwrap();
    let ids = [5, 3, 4, 2, 5, 4, 7, 0, 4, 6, 1, 6];
    let strict = head.inventory_query_generator(&inv, &ids, 2).unwrap();
    let mut a = s.query_generator(&head, &inv, &ids, 2).unwrap();
    let mut b = restored.query_generator(&head, &inv, &ids, 2).unwrap();
    assert!(strict.selection().is_none());
    assert_eq!(strict.observation().reason, "ambiguous_shared_keys");
    assert_eq!(a.selection().unwrap().dropped_id, Some(2));
    assert_eq!(
        a.observation().reason,
        if coincident {
            "coincident_anchor_embeddings"
        } else {
            "located"
        }
    );
    assert_eq!(a.observation().cue_position.is_some(), !coincident);
    assert_eq!(a.selection(), b.selection());
    let updated = weighted(&head, [3., -1., 2., 1.]).unwrap();
    let deployment = head.bind_span_tap_update(&updated).unwrap();
    assert!(s.query_generator(&updated, &inv, &ids, 2).is_err());
    let independently_refit = updated
        .fit_span_key_selector(&m, SITE, policy, &plan)
        .unwrap();
    let mut reference = independently_refit
        .query_generator(&updated, &inv, &ids, 2)
        .unwrap();
    assert!(deployment
        .query_generator(&independently_refit, &inv, &ids, 2)
        .is_err());
    let mut deployed = deployment.query_generator(&s, &inv, &ids, 2).unwrap();
    assert_eq!(deployed.parent_id(), updated.artifact_id());
    assert_ne!(deployed.policy_id(), reference.policy_id());
    assert_ne!(deployed.policy_id(), a.policy_id());
    assert_eq!(deployed.selection(), a.selection());
    assert_eq!(deployed.observation(), reference.observation());
    assert_eq!(deployed.inventory(), reference.inventory());
    while let Some((step, row)) = reference.step_with_logits().unwrap() {
        let (next, other) = deployed.step_with_logits().unwrap().unwrap();
        assert_eq!(step, next);
        assert_eq!(row.data(), other.data());
    }
    assert!(deployed.step_with_logits().unwrap().is_none());
    let mut plain =
        crate::causal_lm::NativeCausalLmContext::new(m.clone(), vec![0, 1, 2, 1, 5, 7, 3], CAP)
            .unwrap()
            .with_suffix(&ids)
            .unwrap();
    while let Some((step, row)) = a.step_with_logits().unwrap() {
        let (other, copy) = b.step_with_logits().unwrap().unwrap();
        assert_eq!(step, other);
        assert_eq!(row.data(), copy.data());
        if coincident {
            assert_eq!(row.data(), plain.logit_values());
            if a.finish_reason().is_none() {
                plain.append(step.token_id).unwrap();
            }
        }
    }
    if !coincident {
        use crate::causal_lm::decoder::work_counts;
        let bytes = serde_json::to_vec(&plan).unwrap();
        assert!(!raw.contains("feature_work") && !raw.contains("\"features\""));
        for name in [
            "causal_hidden",
            "masked_hidden",
            "causal_delta",
            "masked_delta",
        ] {
            let configured = CausalLmSpanKeyFitPlan::from_json(&bytes)
                .unwrap()
                .with_features(name)
                .unwrap();
            work_counts::take();
            let fitted = head
                .fit_span_key_selector(&m, SITE, policy, &configured)
                .unwrap();
            let [forward, back, heads] = work_counts::take();
            let work = fitted.report().feature_work.as_ref().unwrap();
            assert!(work.windows > 0);
            assert_eq!(
                (forward, back, heads),
                (work.windows * m.config.layers, 0, 0)
            );
            assert_eq!(work.block_tokens, work.tokens * m.config.layers);
            assert_eq!(fitted.feature_source(), name);
            assert_ne!(fitted.selector_id(), s.selector_id());
            let saved = fitted.to_json().unwrap();
            let restored =
                NativeCausalLmSpanKeySelector::from_json(saved.as_bytes(), fitted.selector_id())
                    .unwrap();
            let original = fitted.query_generator(&head, &inv, &ids, 1).unwrap();
            let mut different = ids;
            different[0] = 7;
            different[8] = 2;
            let updated = restored
                .query_generator(&head, &inv, &different, 1)
                .unwrap();
            assert_eq!(original.selection(), updated.selection());
            assert!(
                original
                    .selection()
                    .unwrap()
                    .feature_work
                    .as_ref()
                    .unwrap()
                    .windows
                    <= 12
            );
        }
    }
    for (duplicate, reason) in [
        ([5, 3, 2, 5, 5, 7, 0, 4, 6, 1, 6], "ambiguous_shared_keys"),
        ([5, 3, 2, 5, 3, 7, 0, 4, 6, 1, 6], "invalid_source_header"),
    ] {
        let bad = s.query_generator(&head, &inv, &duplicate, 1).unwrap();
        assert!(bad.selection().is_none());
        assert_eq!(bad.observation().reason, reason);
        assert_eq!(bad.observation().cue_position, None);
    }
    let other = head.without_suffix_readout().unwrap();
    assert!(s.query_generator(&other, &inv, &ids, 1).is_err());
    assert_eq!(root, head.to_json().unwrap());
}
