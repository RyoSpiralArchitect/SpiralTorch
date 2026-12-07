use super::*;
use crate::causal_lm::{tests::load, CausalLmRoleBinding, CausalLmTokenCueRoute};

fn selected(decision: usize, mix: f64) -> CausalLmBoundRoleObjective {
    CausalLmBoundRoleObjective::RivalAt {
        at_decision: decision,
        competition: RivalCrossEntropy { rivals: 1, mix },
    }
}

fn sample(
    view: &NativeCausalLmBoundRoleReadout,
    ids: &[usize],
) -> NativeCausalLmPreparedBoundRoleContinuation {
    view.prepare_continuation(&CausalLmBoundRoleContinuationPlan {
        targets: ids
            .iter()
            .map(|&token_id| CausalLmBoundRoleContinuationTarget {
                token_id,
                foil_id: Some(1),
            })
            .collect(),
    })
    .unwrap()
}

fn fixture() -> (
    NativeCausalLmBoundRoleReadout,
    NativeCausalLmBoundRoleArtifact,
) {
    let path = "transformer.h.1.mlp";
    let view = load()
        .with_keyed_damped_prefix_transport_json(
            path,
            br#"{"rotation":"quarter_turn","retention":0.75}"#,
        )
        .unwrap()
        .prepare_bound_role_readout(
            path,
            &[2, 1, 7, 0, 3],
            1024,
            CausalLmTokenCueRoute {
                position: 0,
                positive_id: 2,
                negative_id: 5,
            },
            CausalLmRoleBinding {
                positions: [2, 4],
                axes: vec![0, 2],
            },
        )
        .unwrap();
    let role = NativeCausalLmBoundRoleArtifact::from_readouts(
        &[&view],
        &[0.125; 4],
        &[0.0625; 8],
        1.,
        CausalLmRoleSite::Residual,
    )
    .unwrap();
    (view, role)
}

#[test]
fn decision_rival_loss_and_gradient_are_means_of_the_correct_single_decisions() {
    let (v, role) = fixture();
    let two = sample(&v, &[7, 4]);
    let a = sample(&v, &[7]);
    let b = sample(&v.with_suffix(&[7]).unwrap(), &[4]);
    let both = CausalLmBoundRoleObjective::Rival(RivalCrossEntropy {
        rivals: 1,
        mix: 0.5,
    });
    for k in [1, 2] {
        let pa = a
            .score_pass(&role, None, true, (k == 1).then_some(both))
            .unwrap();
        let pb = b
            .score_pass(&role, None, true, (k == 2).then_some(both))
            .unwrap();
        let mixed = two
            .score_pass(&role, None, true, Some(selected(k, 0.5)))
            .unwrap();
        assert_eq!(mixed.report.competition_decision, Some(k));
        let ga = pa.mean_logp_gradient.unwrap();
        let gb = pb.mean_logp_gradient.unwrap();
        let actual = mixed.mean_logp_gradient.unwrap();
        assert!(actual.iter().any(|g| g.abs() > 1e-6));
        for ((g, a), b) in actual.iter().zip(ga).zip(gb) {
            assert!((g - (a + b) * 0.5).abs() < 1e-12 * (1. + g.abs()));
        }
        let actual = mixed.report.mean_objective_nll.unwrap();
        let want = (pa.report.mean_objective_nll.unwrap_or(pa.report.mean_nll)
            + pb.report.mean_objective_nll.unwrap_or(pb.report.mean_nll))
            * 0.5;
        assert!((actual - want).abs() < 1e-14);
        assert_eq!(
            mixed.report.mean_nll,
            two.score(&role, None).unwrap().mean_nll
        );
        for s in &mixed.report.steps {
            assert_eq!(s.competition.is_some(), s.decision == k);
        }
    }
    // A one-token continuation at position one is the ordinary uniform objective.
    let one = a
        .score_pass(&role, None, true, Some(selected(1, 0.5)))
        .unwrap();
    let all = a.score_pass(&role, None, true, Some(both)).unwrap();
    assert_eq!(one.mean_logp_gradient, all.mean_logp_gradient);
    assert_eq!(one.report.mean_objective_nll, all.report.mean_objective_nll);
    let zero = two
        .score_pass(&role, None, true, Some(selected(2, 0.)))
        .unwrap();
    let base = two.score_pass(&role, None, true, None).unwrap();
    assert_eq!(zero.mean_logp_gradient, base.mean_logp_gradient);
    assert_eq!(zero.report.mean_objective_nll, Some(base.report.mean_nll));
    let plan =
        CausalLmBoundRoleNllPlan::from_json(br#"{"cases":[{}],"max_distance":0.015625}"#).unwrap();
    let update = |obj| {
        role.propose_continuation_nll_with_objective(&[&two], &plan, obj)
            .unwrap()
    };
    let full = update(None);
    let zer = update(Some(selected(2, 0.)));
    assert_eq!(full.report.status, zer.report.status);
    assert_eq!(
        full.report.candidate_artifact_id,
        zer.report.candidate_artifact_id
    );
    assert!(serde_json::to_value(base.report)
        .unwrap()
        .get("competition_decision")
        .is_none());
}

#[test]
fn decision_rival_rejects_missing_positions_and_invalid_banks_before_projection() {
    let parse = |s: &str| CausalLmBoundRoleObjective::from_json(s.as_bytes());
    for bad in [
        r#"{"at_decision":0,"competition":{"rivals":1,"mix":0.5}}"#,
        r#"{"at_decision":33,"competition":{"rivals":1,"mix":0.5}}"#,
        r#"{"at_decision":2,"competition":{"rivals":1,"mix":1.5}}"#,
        r#"{"at_decision":2,"rivals":1,"mix":0.5}"#,
        r#"{"at_decision":2,"bound_pair":"conditional"}"#,
    ] {
        assert!(parse(bad).is_err(), "{bad}");
    }
    let obj = parse(r#"{"at_decision":2,"competition":{"rivals":1,"mix":0.5}}"#).unwrap();
    let (v, role) = fixture();
    let one = sample(&v, &[7]);
    let two = sample(&v, &[7, 4]);
    #[cfg(not(target_arch = "wasm32"))]
    crate::causal_lm::decoder::work_counts::take();
    assert!(one.score_with_objective(&role, None, Some(obj)).is_err());
    let plan = CausalLmBoundRoleNllPlan::from_json(
        br#"{"cases":[{},{"guard_only":true}],"max_distance":0.015625}"#,
    )
    .unwrap();
    assert!(role
        .propose_continuation_nll_with_objective(&[&two, &one], &plan, Some(obj))
        .is_err());
    #[cfg(not(target_arch = "wasm32"))]
    assert_eq!(crate::causal_lm::decoder::work_counts::take(), [0; 3]);
}
