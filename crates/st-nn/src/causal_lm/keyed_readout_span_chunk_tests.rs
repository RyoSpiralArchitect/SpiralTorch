use super::*;
use crate::causal_lm::{
    span_command::{NativeCausalLmSpanCommandGate as Gate, SpanCommandMode as Mode},
    CausalLmSpanQueryPolicy,
};

#[path = "keyed_readout_span_response_route_tests.rs"]
mod paired_response;
const PRE: [usize; 3] = [2, 1, 5];
const WIRE: [usize; 10] = [1, 2, 3, 5, 2, 4, 7, 6, 1, 6];
const POLICY: CausalLmSpanQueryPolicy = CausalLmSpanQueryPolicy {
    boundary_id: 3,
    max_query_tokens: 4,
};

fn parts(
    fail_on_append: bool,
) -> (
    NativeCausalLmBoundRolePrefix,
    NativeCausalLmBoundRoleArtifact,
    Gate,
) {
    let (p, h, g, _) = parts_with_model(fail_on_append);
    (p, h, g)
}

fn parts_with_model(
    fail_on_append: bool,
) -> (
    NativeCausalLmBoundRolePrefix,
    NativeCausalLmBoundRoleArtifact,
    Gate,
    NativeCausalLm,
) {
    parts_configured(fail_on_append, false)
}
fn parts_configured(
    fail_on_append: bool,
    instructions: bool,
) -> (
    NativeCausalLmBoundRolePrefix,
    NativeCausalLmBoundRoleArtifact,
    Gate,
    NativeCausalLm,
) {
    let mut cfg = config();
    cfg["tie_word_embeddings"] = serde_json::json!(false);
    cfg["n_positions"] = serde_json::json!(24);
    let mut w = parameters();
    if instructions {
        let e = &mut w.get_mut("wte.weight").unwrap().1;
        for (i, row) in [
            (1, [1., 0., 0., 0.]),
            (7, [0., 1., 0., 0.]),
            (8, [0., 0., -1., 0.]),
            (9, [0., 0., 1., 0.]),
            (10, [0., 0., 0.5, 0.5]),
        ] {
            e[4 * i..4 * i + 4].copy_from_slice(&row)
        }
    }
    let mut pos = vec![0.; 24 * 4];
    if fail_on_append {
        // Token zero is first emitted, not in the prompt. Its next physical embedding
        // overflows only when the pending token and the next position are combined.
        w.get_mut("wte.weight").unwrap().1[3] = f32::MAX;
        pos[(PRE.len() + WIRE.len()) * 4 + 3] = f32::MAX;
    }
    w.insert("wpe.weight".into(), (vec![24, 4], pos));
    w.insert("lm_head.weight".into(), (vec![11, 4], vec![0.; 44]));
    let m = attach(
        NativeCausalLm::from_gpt2_json(
            &serde_json::to_vec(&cfg).unwrap(),
            &archive(&w),
            Default::default(),
        )
        .unwrap(),
        SITE,
    );
    let prefix = m
        .prepare_bound_role_prefix(
            SITE,
            &PRE,
            CAP,
            CausalLmRoleBinding {
                positions: [0, 2],
                axes: vec![0, 1, 2, 3],
            },
        )
        .unwrap();
    let view = prefix.bind_suffix_from_prefix_keys(&WIRE, 4).unwrap();
    let head = residual(&view)
        .with_suffix_readout(Position, Scope)
        .unwrap()
        .with_suffix_value_spans(4, 6, 2, true)
        .unwrap()
        .with_span_prefix_keys(true)
        .unwrap();
    let gate = Gate::fit(&m, &[1], &[7]).unwrap();
    (prefix, head, gate, m)
}

#[test]
fn rejected_teacher_branch_does_not_spend_the_physical_prompt_or_mask_base_loss() {
    let (pre, _, gate) = parts(true);
    let view = pre.bind_suffix_from_prefix_keys(&WIRE, 4).unwrap();
    let head = residual(&view)
        .with_suffix_readout(Position, Scope)
        .unwrap()
        .with_suffix_modulation(CausalLmSuffixSignal::Cue)
        .unwrap()
        .with_observed_suffix_key_value_readout(
            [0, 2],
            CausalLmSuffixKeyValueAssignment::Aligned,
            CausalLmSuffixKeyValueInit::Keep,
        )
        .unwrap()
        .with_suffix_value_spans(4, 6, 2, true)
        .unwrap()
        .with_span_prefix_keys(true)
        .unwrap()
        .with_span_successor("addressed_logit")
        .unwrap();
    for mode in [Mode::Geometry, Mode::Bypass] {
        let mut fit = head.command_successor_fit(&gate, POLICY, mode, 1.).unwrap();
        assert!(fit.propose_step().is_err());
        assert!(fit.add_answer(&pre, &WIRE, &[6, 2]).is_err());
        // The first target can be scored, but appending it overflows the next embedding.
        assert!(fit.add_answer(&pre, &WIRE, &[0, 2]).is_err());
        assert!(fit.propose_step().is_err());
        let a = fit.add_answer(&pre, &WIRE, &[3]).unwrap();
        assert_eq!(a.command.allow_role, mode == Mode::Geometry);
        assert_eq!(a.greedy_ids, [0]);
        assert!(a.nll[0] > 0.);
        assert!(fit.add_answer(&pre, &WIRE, &[9]).is_err());
        let u = fit.propose_step().unwrap();
        assert!(u.artifact.is_none());
        assert_eq!(u.report.answers, 1);
        assert_eq!(u.report.before_mean_nll, a.nll[0]);
        assert_eq!(u.report.before_mean_nll, u.report.deployed_mean_nll);
        assert_eq!(u.report.status, "no_active_successor");
        assert_eq!(u.report.deployed_id, head.artifact_id());
    }
}

#[test]
fn two_head_command_risk_uses_one_cache_and_commits_only_whole_answers() {
    use crate::causal_lm::decoder::work_counts;
    let (pre, head, gate) = parts(false);
    let mut fit = head.command_risk_fit(&gate, POLICY, 1023).unwrap();
    assert!(head.command_risk_fit(&gate, POLICY, 1024).is_err());
    work_counts::take_cache_rows();
    let mut g = head
        .command_query_generator(&gate, Mode::Geometry, &pre, &WIRE, POLICY, 3)
        .unwrap();
    let ids = g.advance_ids(3).unwrap();
    let reference = work_counts::take_cache_rows();
    assert!(reference.iter().all(|&n| n > 0));
    let a = fit.add_answer(&pre, &WIRE, &ids).unwrap();
    assert_eq!(work_counts::take_cache_rows(), reference);
    assert!(a.command.allow_role && a.role_nll.is_some());
    assert!(fit.add_answer(&pre, &WIRE, &[5]).is_err());
    let u = fit.propose_step().unwrap();
    assert_eq!(u.report.answers, 1);
    let pinned = gate
        .with_threshold(head.artifact_id(), POLICY, 512)
        .unwrap();
    assert!(head.command_risk_fit(&pinned, POLICY, 1023).is_err());
    let changed = CausalLmSpanQueryPolicy {
        max_query_tokens: 3,
        ..POLICY
    };
    for mode in [Mode::Geometry, Mode::SeenCopy, Mode::Bypass] {
        assert!(head
            .command_query_generator(&pinned, mode, &pre, &WIRE, changed, 1)
            .is_err());
    }

    let (pre, bad, gate) = parts(true);
    let mut broken = bad.command_risk_fit(&gate, POLICY, 1023).unwrap();
    assert!(broken.add_answer(&pre, &WIRE, &[0, 3]).is_err());
    assert!(broken.propose_step().is_err());
    assert!(broken.add_answer(&pre, &WIRE, &[2]).is_ok());
}

#[test]
fn mixed_span_chunks_emit_only_new_ids_and_preserve_the_diagnostic_frontier() {
    let (pre, head, gate) = parts(false);
    for mode in [Mode::Geometry, Mode::Bypass] {
        let cursor = || {
            head.command_query_generator(&gate, mode, &pre, &WIRE, POLICY, 4)
                .unwrap()
        };
        let mut x = cursor();
        let mut reference = cursor();
        assert_eq!(
            x.command_decision().unwrap().allow_role,
            mode == Mode::Geometry
        );
        assert!(x.advance_ids(0).is_err());
        assert!(x.advance_ids(1025).is_err());
        assert_eq!(
            x.step_token_id().unwrap(),
            reference.step_token_id().unwrap()
        );
        assert_eq!(
            x.advance_ids(2).unwrap(),
            [
                reference.step_token_id().unwrap().unwrap(),
                reference.step_token_id().unwrap().unwrap()
            ]
        );
        let (s, z) = x.step_with_logits().unwrap().unwrap();
        let (r, rz) = reference.step_with_logits().unwrap().unwrap();
        assert_eq!(s, r);
        assert_eq!(z.data(), rz.data());
        assert_eq!(s.evaluated_tokens, PRE.len() + WIRE.len() + 3);
        assert_eq!(s.finish_reason, Some("length"));
        assert_eq!(x.step_token_id().unwrap(), None);
        assert!(x.advance_ids(1024).unwrap().is_empty());
        assert!(x.advance_ids(0).is_err());
        assert_eq!(cursor().advance_ids(1024).unwrap(), [0, 0, 0, 0]);
    }
}

#[test]
fn span_chunk_discards_an_earlier_success_if_the_next_real_kv_query_fails() {
    let (pre, head, gate) = parts(true);
    for mode in [Mode::Geometry, Mode::Bypass] {
        let cursor = || {
            head.command_query_generator(&gate, mode, &pre, &WIRE, POLICY, 3)
                .unwrap()
        };
        let mut reference = cursor();
        let (first, logits) = reference.step_with_logits().unwrap().unwrap();
        assert_eq!(first.token_id, 0);
        assert!(reference.step_token_id().is_err());
        let mut x = cursor();
        assert!(x.advance_ids(3).is_err());
        assert_eq!(x.finish_reason(), None);
        let (s, z) = x.step_with_logits().unwrap().unwrap();
        assert_eq!(s, first);
        assert_eq!(z.data(), logits.data());
        assert!(x.advance_ids(1).is_err());
    }
}
