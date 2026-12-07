use super::*;

fn sample(
    v: &NativeCausalLmBoundRoleReadout,
    ids: &[usize],
    with_foils: bool,
) -> NativeCausalLmPreparedBoundRoleContinuation {
    v.prepare_continuation(&CausalLmBoundRoleContinuationPlan {
        targets: ids
            .iter()
            .map(|&token_id| CausalLmBoundRoleContinuationTarget {
                token_id,
                foil_id: with_foils.then_some(if token_id == 1 { 0 } else { 1 }),
            })
            .collect(),
    })
    .unwrap()
}

fn compare(
    a: &NativeCausalLmBoundRoleArtifact,
    cases: &[&NativeCausalLmPreparedBoundRoleContinuation],
    plan: &CausalLmBoundRoleNllPlan,
) {
    let wire = a.to_json().unwrap();
    #[cfg(not(target_arch = "wasm32"))]
    decoder::work_counts::take();
    let all = a
        .propose_continuation_nll_alternatives(cases, plan)
        .unwrap()
        .into_named();
    let n: usize = cases.iter().map(|s| s.target_count()).sum();
    let trials = all
        .iter()
        .filter(|(_, u)| u.report.checks[0].trial.is_some())
        .count();
    #[cfg(not(target_arch = "wasm32"))]
    assert_eq!(decoder::work_counts::take(), [0, 0, n * (1 + trials)]);
    for (name, u) in all {
        let recipe = (name != "full").then(|| {
            CausalLmBoundRoleObjective::from_json(
                format!(r#"{{"bound_pair":"{name}"}}"#).as_bytes(),
            )
            .unwrap()
        });
        let single = a
            .propose_continuation_nll_with_objective(cases, plan, recipe)
            .unwrap();
        assert_eq!(
            serde_json::to_vec(&u.report).unwrap(),
            serde_json::to_vec(&single.report).unwrap(),
            "{name}"
        );
        assert_eq!(
            u.artifact.map(|w| w.to_json().unwrap()),
            single.artifact.map(|w| w.to_json().unwrap())
        );
    }
    #[cfg(not(target_arch = "wasm32"))]
    assert_eq!(decoder::work_counts::take(), [0, 0, n * (3 + trials)]);
    assert_eq!(a.to_json().unwrap(), wire);
}

#[test]
fn shared_origins_match_single_trials_and_skip_two_full_projections_per_decision() {
    let (v, w) = (view(&[2, 1, 7, 0, 3]), view(&[5, 1, 7, 0, 3]));
    let (a, b, c) = (
        sample(&v, &[7, 4, 3], true),
        sample(&w, &[3, 7], true),
        sample(&v, &[4], true),
    );
    for site in [
        CausalLmRoleSite::History,
        CausalLmRoleSite::Residual,
        CausalLmRoleSite::Normalized,
    ] {
        let prior = NativeCausalLmBoundRoleArtifact::from_readouts(
            &[&v],
            &[0.25, -0.375, 0.125, 0.5],
            &[0.125, -0.125, 0.25, -0.0625].repeat(4),
            2.,
            site,
        )
        .unwrap();
        for (cases, json) in [
            (vec![&a], r#"{"cases":[{}],"max_distance":0.015625}"#),
            (
                vec![&a, &b, &c],
                r#"{"cases":[{"role_release":{"hold_steps":1,"fade_steps":1,"final_scale":0}},{"guard_only":true,"protect_foils":true},{"protect_foils":true}],"max_distance":0.015625}"#,
            ),
            (vec![&b], r#"{"cases":[{}],"max_distance":0}"#),
        ] {
            compare(
                &prior,
                &cases,
                &CausalLmBoundRoleNllPlan::from_json(json.as_bytes()).unwrap(),
            );
        }
    }
    // Scoped content uses the same full-vocabulary projection and a direct
    // column correction; the objective must not select a different forward.
    compare(
        &original(&v),
        &[&a],
        &CausalLmBoundRoleNllPlan::from_json(br#"{"cases":[{}],"max_distance":0.03125}"#).unwrap(),
    );
}

#[test]
fn singleton_conditional_is_independent_and_invalid_banks_do_no_projection() {
    let v = view(&[2, 1, 7, 0, 7]);
    let prior = NativeCausalLmBoundRoleArtifact::from_readouts(
        &[&v],
        &[0.; 4],
        &[0.; 16],
        1.,
        CausalLmRoleSite::Normalized,
    )
    .unwrap();
    let a = sample(&v, &[7], false);
    let plan = |s: &str| CausalLmBoundRoleNllPlan::from_json(s.as_bytes()).unwrap();
    let single = plan(r#"{"cases":[{}],"max_distance":0.015625}"#);
    let u = prior
        .propose_continuation_nll_alternatives(&[&a], &single)
        .unwrap();
    assert_eq!(
        u.conditional.report.status,
        CausalLmPairedRoleCommonStatus::NoActiveGradient
    );
    assert!(u.conditional.artifact.is_none());
    compare(&prior, &[&a], &single);
    #[cfg(not(target_arch = "wasm32"))]
    decoder::work_counts::take();
    for (cases, j) in [
        (vec![], r#"{"cases":[],"max_distance":1}"#),
        (
            vec![&a],
            r#"{"cases":[{"guard_only":true}],"max_distance":1}"#,
        ),
        (
            vec![&a, &a],
            r#"{"cases":[{},{"guard_only":true,"protect_foils":true}],"max_distance":1}"#,
        ),
        (
            vec![&a, &a],
            r#"{"cases":[{},{"role_release":{"hold_steps":1,"fade_steps":2,"final_scale":0}}],"max_distance":1}"#,
        ),
    ] {
        assert!(prior
            .propose_continuation_nll_alternatives(&cases, &plan(j))
            .is_err());
    }
    #[cfg(not(target_arch = "wasm32"))]
    assert_eq!(decoder::work_counts::take(), [0; 3]);
}
