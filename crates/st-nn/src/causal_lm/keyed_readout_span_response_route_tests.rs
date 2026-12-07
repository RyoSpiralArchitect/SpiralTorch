use super::*;
use crate::causal_lm::decoder::work_counts;
use crate::causal_lm::span_delegate_response::{
    DelegateFeatures, NativeCausalLmSpanDelegateResponse,
};
use crate::causal_lm::span_response_route::NativeCausalLmSpanResponseRoute as Pair;
use sha2::{Digest, Sha256};
#[path = "keyed_readout_field_reader_tests.rs"]
mod field_reader;
#[path = "keyed_readout_fixed_response_tests.rs"]
mod fixed_response;
#[path = "keyed_readout_instruction_choice_tests.rs"]
mod instruction_choice;
#[path = "keyed_readout_instruction_pair_tests.rs"]
mod instruction_pair;
#[path = "keyed_readout_tied_field_tests.rs"]
mod tied_field;

fn expert(
    pre: &NativeCausalLmBoundRolePrefix,
    head: &NativeCausalLmBoundRoleArtifact,
    gate: &Gate,
) -> NativeCausalLmSpanDelegateResponse {
    let mut closed = WIRE;
    closed[0] = 7;
    let mut fit = head.delegate_response_fit(gate, POLICY).unwrap();
    fit.add_answer(pre, &closed, &[3, 6]).unwrap();
    fit.propose_step(DelegateFeatures::HiddenAffine, 4.)
        .unwrap()
        .response
        .unwrap()
}

#[test]
fn value_route_restores_only_against_its_original_model_and_contrast() {
    let (pre, head, g, m) = parts_with_model(false);
    let response = expert(&pre, &head, &g);
    let mut fit = response.route_fit(&head, &g, POLICY, 0).unwrap();
    let target = [3, 6];
    let mut ordinary = response.route_fit(&head, &g, POLICY, 0).unwrap();
    ordinary.add_answer(&pre, &WIRE, &target).unwrap();
    assert!(ordinary.propose_value_step(&m, 1.).is_err());
    assert!(ordinary.enable_value_contrast().is_err());
    fit.enable_value_contrast().unwrap();
    fit.add_answer(&pre, &WIRE, &target).unwrap();
    let unchanged = fit.propose_value_step(&m, 0.).unwrap();
    assert_eq!(unchanged.report.axis.status, "zero_budget");
    assert_eq!(
        unchanged.route.artifact_id(),
        ordinary.propose_step().unwrap().route.artifact_id()
    );
    let zero = unchanged.route.to_json().unwrap();
    assert!(Pair::from_model_json(
        &m,
        &head,
        &g,
        &response,
        zero.as_bytes(),
        unchanged.route.artifact_id()
    )
    .is_ok());
    assert!(fit.propose_value_step(&model(), 2.).is_err());

    let gate = (0..m.config.vocabulary)
        .find_map(|i| {
            g.restore_value_axis(&m, head.artifact_id(), POLICY, 128, &[(i, i16::MAX)])
                .ok()
        })
        .unwrap();
    let pair = Pair::bind_value(&head, &g, &response, POLICY, Some(gate.clone())).unwrap();
    let raw = pair.to_json().unwrap();
    let id = pair.artifact_id();
    assert!(raw.contains("value_terms") && raw.len() < Pair::MAX_JSON_BYTES);
    assert!(Pair::from_json(&head, &g, &response, raw.as_bytes(), id).is_err());
    assert!(Pair::from_model_json(&model(), &head, &g, &response, raw.as_bytes(), id).is_err());
    let same = Pair::from_model_json(&m, &head, &g, &response, raw.as_bytes(), id).unwrap();
    assert_eq!(same.to_json().unwrap(), raw);
    let ablated = same.query_without_response(&pre, &WIRE, 2).unwrap();
    let direct = head
        .command_query_generator(&gate, Mode::Geometry, &pre, &WIRE, POLICY, 2)
        .unwrap();
    assert_eq!(ablated.policy_id(), direct.policy_id());
    assert_eq!(ablated.command_decision().unwrap().gate_id, gate.gate_id());
    assert_ne!(gate.gate_id(), g.gate_id());
    assert_eq!(
        same.compare_response(&pre, &WIRE, 2, 2 * CAP, false)
            .unwrap()
            .command
            .gate_id,
        gate.gate_id()
    );
    let swapped = Gate::fit(&m, &[7], &[1]).unwrap();
    assert!(Pair::from_model_json(&m, &head, &swapped, &response, raw.as_bytes(), id).is_err());
    for altered in [
        raw.clone() + " ",
        raw.replace("\"ticks\":128", "\"ticks\":0"),
        raw.replace("32767", "32766"),
        raw.replace(same.components().1.gate_id(), g.gate_id()),
    ] {
        assert_ne!(altered, raw);
        let pin = format!("sha256:{:x}", Sha256::digest(altered.as_bytes()));
        assert!(Pair::from_model_json(&m, &head, &g, &response, altered.as_bytes(), &pin).is_err());
    }
}

#[test]
fn three_heads_share_the_teacher_frontier_and_zero_ticks_preserve_serving() {
    let (pre, head, g) = parts(false);
    let r = expert(&pre, &head, &g);
    let mut fit = r.route_fit(&head, &g, POLICY, 0).unwrap();
    let mut standard = head.command_risk_fit(&g, POLICY, 0).unwrap();
    assert!(fit.propose_step().is_err());
    work_counts::take_cache_rows();
    let base = standard.add_answer(&pre, &WIRE, &[3, 6]).unwrap();
    let normal_work = work_counts::take_cache_rows();
    let a = fit.add_answer(&pre, &WIRE, &[3, 6]).unwrap();
    assert_eq!(work_counts::take_cache_rows(), normal_work);
    assert!(!normal_work.is_empty() && base.command.allow_role);
    assert_eq!(a.branches.base_nll, base.base_nll);
    assert_eq!(a.branches.role_nll, base.role_nll);
    assert_ne!(a.response_nll.as_ref().unwrap(), &base.base_nll);
    assert!(fit.add_answer(&pre, &WIRE, &[6]).is_err());
    let mut invalid = WIRE;
    invalid[4] = invalid[3];
    let missing = fit.add_answer(&pre, &invalid, &[2, 6]).unwrap();
    assert!(missing.response_nll.is_none() && missing.branches.role_nll.is_none());
    let u = fit.propose_step().unwrap();
    assert_eq!(u.report.threshold.deployed_ticks, 0);
    assert_eq!(u.report.threshold.answers, 2);
    let bytes = u.route.to_json().unwrap();
    let pair = Pair::from_json(&head, &g, &r, bytes.as_bytes(), u.route.artifact_id()).unwrap();
    let mut closed = WIRE;
    closed[0] = 7;
    for wire in [WIRE, closed, invalid] {
        let mut prior = head
            .delegate_response_query_generator(&g, &r, &pre, &wire, POLICY, 3)
            .unwrap();
        let mut bound = pair.query_generator(&pre, &wire, 3).unwrap();
        assert_eq!(prior.policy_id(), bound.policy_id());
        assert_eq!(
            serde_json::to_vec(&prior.command_decision()).unwrap(),
            serde_json::to_vec(&bound.command_decision()).unwrap()
        );
        while prior.finish_reason().is_none() {
            let (a, x) = prior.step_with_logits().unwrap().unwrap();
            let (b, y) = bound.step_with_logits().unwrap().unwrap();
            assert_eq!(a, b);
            assert_eq!(
                x.data().iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                y.data().iter().map(|v| v.to_bits()).collect::<Vec<_>>()
            );
        }
        assert_eq!(prior.finish_reason(), bound.finish_reason());
    }
    let moved = g.with_threshold(head.artifact_id(), POLICY, 31).unwrap();
    assert!(Pair::from_json(&head, &moved, &r, bytes.as_bytes(), u.route.artifact_id()).is_err());
    for bad in [
        bytes.clone() + " ",
        bytes.replace("\"ticks\":0", "\"ticks\":1"),
        bytes.replace(g.gate_id(), "foreign"),
    ] {
        assert_ne!(bad, bytes);
        let id = format!("sha256:{:x}", Sha256::digest(bad.as_bytes()));
        assert!(Pair::from_json(&head, &g, &r, bad.as_bytes(), &id).is_err());
    }
}
#[test]
fn late_teacher_error_does_not_reserve_the_paired_prompt_or_admit_a_foreign_policy() {
    let (pre, head, g) = parts(true);
    let r = expert(&pre, &head, &g);
    assert!(r
        .route_fit(
            &head,
            &g,
            CausalLmSpanQueryPolicy {
                max_query_tokens: 3,
                ..POLICY
            },
            1
        )
        .is_err());
    let mut fit = r.route_fit(&head, &g, POLICY, 512).unwrap();
    assert!(fit.add_answer(&pre, &WIRE, &[0, 3]).is_err());
    assert!(fit.propose_step().is_err());
    assert!(fit.add_answer(&pre, &WIRE, &[2]).is_ok());
    assert_eq!(fit.propose_step().unwrap().report.threshold.decisions, 1);
}
