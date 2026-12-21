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
fn foil_changes_cannot_supply_a_second_training_example_or_witness() {
    use crate::causal_lm::CausalLmRoleDoubletPlan;
    let (v, a) = fixture();
    let alternate = |foil_id| {
        v.prepare_continuation(&CausalLmBoundRoleContinuationPlan {
            targets: vec![
                CausalLmBoundRoleContinuationTarget {
                    token_id: 7,
                    foil_id,
                },
                CausalLmBoundRoleContinuationTarget {
                    token_id: 3,
                    foil_id: None,
                },
            ],
        })
        .unwrap()
    };
    let [x, y, w] = [None, Some(0), Some(1)].map(alternate);
    let independent = sample(&v, &[3, 7]);
    let plan =
        CausalLmRoleDoubletPlan::from_json(br#"{"max_distance":0,"policy":{"kind":"shared"}}"#)
            .unwrap();
    assert_ne!(x.preparation_id(), y.preparation_id());
    assert!(x.propose_role_doublet(&y, &a, &plan).is_err());
    let objective = RivalCrossEntropy {
        rivals: 1,
        mix: 0.5,
    };
    assert!(x
        .propose_witnessed_successor_credit(&a, [&y, &independent], objective, None, 0.)
        .is_err());
    assert!(independent
        .propose_witnessed_successor_credit(&a, [&y, &w], objective, None, 0.)
        .is_err());
}

#[test]
fn matched_doublet_fixes_each_rival_and_matches_manual_sequential_proposals() {
    use crate::causal_lm::{CausalLmRoleDoubletPlan, CausalLmRoleDoubletStatus::*};
    let (v, a) = fixture();
    let x = sample(&v, &[7, 3]);
    let y = sample(&v, &[3, 7]);
    let before = a.to_json().unwrap();
    for mode in ["ordered", "max_total_margin"] {
        let plan=CausalLmRoleDoubletPlan::from_json(format!(r#"{{"observe_intermediate":true,"max_distance":0.015625,"policy":{{"kind":"matched_outside","at_decision":2,"rivals":[0,4],"assignment":"{mode}"}}}}"#).as_bytes()).unwrap();
        let u = x.propose_role_doublet(&y, &a, &plan).unwrap();
        let assignment = u.report.assignment.as_ref().unwrap();
        let rows = [
            x.decision_logits(&a, 2, None).unwrap(),
            y.decision_logits(&a, 2, None).unwrap(),
        ];
        let z = rows.map(|v| [f64::from(v[0]), f64::from(v[4])]);
        assert_eq!(assignment.rival_logits, z);
        let swap = (z[0][1] - z[0][0]) + (z[1][0] - z[1][1]);
        let ids = if mode == "max_total_margin" && swap > 0. {
            [4, 0]
        } else {
            [0, 4]
        };
        assert_eq!(assignment.assigned, ids);
        let recipe = |id| {
            Some(CausalLmBoundRoleObjective::from_json(format!(r#"{{"at_decision":2,"outside_rival":{{"pool":[{id},3,7],"selection":"first_eligible"}}}}"#).as_bytes()).unwrap())
        };
        let single = plan.single().unwrap();
        let first = a
            .propose_continuation_nll_with_objective(&[&x], &single, recipe(ids[0]))
            .unwrap();
        assert_eq!(
            serde_json::to_value(&u.report.first).unwrap(),
            serde_json::to_value(&first.report).unwrap()
        );
        if let Some(mid) = first.artifact {
            assert_eq!(
                u.report.intermediate_json.as_deref(),
                Some(mid.to_json().unwrap().as_str())
            );
            let second = mid
                .propose_continuation_nll_with_objective(&[&y], &single, recipe(ids[1]))
                .unwrap();
            assert_eq!(
                serde_json::to_value(u.report.second).unwrap(),
                serde_json::to_value(second.report).unwrap()
            );
            assert_eq!(
                u.artifact.as_ref().map(|r| r.artifact_id()),
                second
                    .artifact
                    .as_ref()
                    .filter(|r| r.artifact_id() != a.artifact_id())
                    .map(|r| r.artifact_id())
            );
        } else {
            assert_eq!(u.report.status, FirstRefused);
            assert!(u.artifact.is_none() && u.report.second.is_none());
        }
        assert_eq!(a.to_json().unwrap(), before);
    }
    let plan = CausalLmRoleDoubletPlan::from_json(
        br#"{"max_distance":0.015625,"policy":{"kind":"shared"}}"#,
    )
    .unwrap();
    let u = x.propose_role_doublet(&y, &a, &plan).unwrap();
    assert_eq!(u.report.status, Accepted);
    assert!(u.report.intermediate_json.is_none());
    assert_eq!(
        u.report.first.candidate_artifact_id.as_deref(),
        Some(u.report.second.unwrap().origin_artifact_id.as_str())
    );
}

#[test]
fn doublet_refusals_do_not_publish_a_half_update_and_malformed_pairs_project_nothing() {
    use crate::causal_lm::{CausalLmRoleDoubletPlan, CausalLmRoleDoubletStatus::*};
    let (v, a) = fixture();
    let plan=CausalLmRoleDoubletPlan::from_json(br#"{"observe_intermediate":true,"max_distance":0.015625,"policy":{"kind":"shared","objective":{"bound_pair":"conditional"}}}"#).unwrap();
    let path = "transformer.h.1.mlp";
    let same = v
        .layout()
        .0
        .model
        .prepare_bound_role_readout(
            path,
            &[2, 1, 7, 0, 7],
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
    let frozen = sample(&same, &[7]);
    let prior = a.to_json().unwrap();
    let mut reached = false;
    for gold in [7, 3] {
        let active = sample(&v, &[gold]);
        let stop = frozen.propose_role_doublet(&active, &a, &plan).unwrap();
        assert_eq!(stop.report.status, FirstRefused);
        assert!(stop.artifact.is_none() && stop.report.second.is_none());
        let u = active.propose_role_doublet(&frozen, &a, &plan).unwrap();
        if u.report.status == SecondRefused {
            assert!(u.report.intermediate_json.is_some() && u.report.second.is_some());
            reached = true;
        }
        assert!(u.artifact.is_none() && u.report.candidate_artifact_id.is_none());
    }
    assert!(reached);
    assert_eq!(a.to_json().unwrap(), prior);
    let q = sample(&v, &[7]);
    let outside = sample(&v, &[4]);
    let rule=CausalLmRoleDoubletPlan::from_json(br#"{"max_distance":0.01,"policy":{"kind":"matched_outside","at_decision":1,"rivals":[0,4],"assignment":"ordered"}}"#).unwrap();
    #[cfg(not(target_arch = "wasm32"))]
    crate::causal_lm::decoder::work_counts::take();
    assert!(q.propose_role_doublet(&q, &a, &rule).is_err());
    assert!(q.propose_role_doublet(&outside, &a, &rule).is_err());
    assert!(q.propose_role_doublet(&frozen, &a, &rule).is_err());
    #[cfg(not(target_arch = "wasm32"))]
    assert_eq!(crate::causal_lm::decoder::work_counts::take(), [0; 3]);
}

#[test]
fn outside_rival_changes_only_supervised_in_pair_rows_and_rejects_bad_pools() {
    let (v, role) = fixture();
    let parse = CausalLmBoundRoleObjective::from_json;
    for s in [
        r#"{"at_decision":2,"outside_rival":{"selection":"invalid","pool":[0,2,3]}}"#,
        r#"{"at_decision":0,"outside_rival":{"selection":"hardest","pool":[0,2,3]}}"#,
        r#"{"at_decision":2,"outside_rival":{"selection":"hardest","pool":[0,2,2]}}"#,
        r#"{"at_decision":2,"outside_rival":{"selection":"hardest","pool":[0,2,3],"mask":true}}"#,
    ] {
        assert!(parse(s.as_bytes()).is_err());
    }
    let recipe =
        parse(br#"{"at_decision":2,"outside_rival":{"selection":"hardest","pool":[2,3,4,5,7]}}"#)
            .unwrap();
    let conditional = parse(br#"{"at_decision":2,"bound_pair":"conditional"}"#).unwrap();
    for y in [4, 7] {
        let two = sample(&v, &[3, y]);
        let alt = two.score_pass(&role, None, true, Some(recipe)).unwrap();
        let base = two
            .score_pass(&role, None, true, Some(conditional))
            .unwrap();
        assert_eq!(alt.report.mean_nll, base.report.mean_nll);
        assert_eq!(alt.report.bound_pair_decision, Some(2));
        assert!(
            alt.report.steps[0].outside_rival.is_none() && alt.report.steps[0].bound_pair.is_none()
        );
        assert_eq!(alt.report.steps[1].outside_rival.is_some(), y == 7);
        if y == 4 {
            assert_eq!(
                alt.report.mean_objective_nll,
                base.report.mean_objective_nll
            );
            assert_eq!(alt.mean_logp_gradient, base.mean_logp_gradient);
        } else {
            let loss = alt.report.steps[1].outside_rival.as_ref().unwrap().nll;
            assert_eq!(
                alt.report.mean_objective_nll,
                Some((alt.report.steps[0].nll + loss) / 2.)
            );
            assert_ne!(alt.mean_logp_gradient, base.mean_logp_gradient);
        }
    }
    let invalid =
        parse(br#"{"at_decision":2,"outside_rival":{"selection":"hardest","pool":[0,3,999]}}"#)
            .unwrap();
    let two = sample(&v, &[3, 4]);
    let one = sample(&v, &[7]);
    let plan = CausalLmBoundRoleNllPlan::from_json(br#"{"cases":[{},{}],"max_distance":0.015625}"#)
        .unwrap();
    #[cfg(not(target_arch = "wasm32"))]
    crate::causal_lm::decoder::work_counts::take();
    assert!(two
        .score_with_objective(&role, None, Some(invalid))
        .is_err());
    assert!(role
        .propose_continuation_nll_with_objective(&[&two, &one], &plan, Some(recipe))
        .is_err());
    #[cfg(not(target_arch = "wasm32"))]
    assert_eq!(crate::causal_lm::decoder::work_counts::take(), [0; 3]);
}

#[test]
fn selected_pair_keeps_other_decisions_on_full_ce_in_loss_and_pullback() {
    let (v, role) = fixture();
    let two = sample(&v, &[7, 4]); // The first gold is in the bound pair; the second is outside.
    let first = sample(&v, &[7]);
    let second = sample(&v.with_suffix(&[7]).unwrap(), &[4]);
    let full = two.score(&role, None).unwrap();
    for component in [
        BoundPairComponent::Membership,
        BoundPairComponent::Conditional,
    ] {
        let all = Some(CausalLmBoundRoleObjective::BoundPair {
            bound_pair: component,
        });
        for k in [1, 2] {
            let obj = Some(CausalLmBoundRoleObjective::BoundPairAt {
                at_decision: k,
                bound_pair: component,
            });
            let a = first
                .score_pass(&role, None, true, if k == 1 { all } else { None })
                .unwrap();
            let b = second
                .score_pass(&role, None, true, if k == 2 { all } else { None })
                .unwrap();
            let actual = two.score_pass(&role, None, true, obj).unwrap();
            let report = actual.report;
            assert_eq!(
                report.schema,
                "spiraltorch.bound_role_continuation_decision_pair_score.v1"
            );
            assert_eq!(report.bound_pair_decision, Some(k));
            assert_eq!(report.mean_nll, full.mean_nll);
            assert!(report.competition_decision.is_none());
            let expected = (a.report.mean_objective_nll.unwrap_or(a.report.mean_nll)
                + b.report.mean_objective_nll.unwrap_or(b.report.mean_nll))
                / 2.;
            assert!((report.mean_objective_nll.unwrap() - expected).abs() < 1e-14);
            for (s, base) in report.steps.iter().zip(&full.steps) {
                assert_eq!(
                    (s.target_logit, s.target_rank, s.greedy_token_id, s.nll),
                    (
                        base.target_logit,
                        base.target_rank,
                        base.greedy_token_id,
                        base.nll
                    )
                );
                assert_eq!(s.bound_pair.is_some(), s.decision == k);
                if let Some(pair) = &s.bound_pair {
                    assert_eq!(pair.target_in_pair, k == 1);
                    assert!((pair.membership_nll + pair.conditional_nll - s.nll).abs() < 1e-13);
                }
            }
            for ((g, x), y) in actual
                .mean_logp_gradient
                .unwrap()
                .into_iter()
                .zip(a.mean_logp_gradient.unwrap())
                .zip(b.mean_logp_gradient.unwrap())
            {
                assert!((g - (x + y) / 2.).abs() < 1e-12 * (1. + g.abs()));
            }
        }
    }
    assert!(serde_json::to_value(full)
        .unwrap()
        .get("bound_pair_decision")
        .is_none());
}

#[test]
fn decision_pair_rejects_invalid_and_missing_positions_before_training() {
    let parse = CausalLmBoundRoleObjective::from_json;
    for s in [
        r#"{"at_decision":0,"bound_pair":"membership"}"#,
        r#"{"at_decision":33,"bound_pair":"conditional"}"#,
        r#"{"at_decision":1,"bound_pair":"conditional","competition":{"rivals":1,"mix":0.5}}"#,
    ] {
        assert!(parse(s.as_bytes()).is_err());
    }
    let (v, role) = fixture();
    let a = sample(&v, &[7]);
    let b = sample(&v, &[7, 4]);
    let r = parse(br#"{"at_decision":2,"bound_pair":"membership"}"#).unwrap();
    assert!(a.score_with_objective(&role, None, Some(r)).is_err());
    let plan = CausalLmBoundRoleNllPlan::from_json(br#"{"cases":[{},{}],"max_distance":0.015625}"#)
        .unwrap();
    assert!(role
        .propose_continuation_nll_with_objective(&[&b, &a], &plan, Some(r))
        .is_err());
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
fn decision_components_recover_production_means_and_single_token_pullbacks() {
    let (v, role) = fixture();
    let two = sample(&v, &[7, 4]);
    let singles = [
        sample(&v, &[7]),
        sample(&v.with_suffix(&[7]).unwrap(), &[4]),
    ];
    let r = RivalCrossEntropy {
        rivals: 1,
        mix: 0.5,
    };
    let obj = Some(CausalLmBoundRoleObjective::Rival(r));
    let report = two.decision_gradient_components(&role, r, None).unwrap();
    assert_eq!(
        report.mean_full,
        two.score_pass(&role, None, true, None)
            .unwrap()
            .mean_logp_gradient
            .unwrap()
    );
    assert_eq!(
        report.mean_mixed,
        two.score_pass(&role, None, true, obj)
            .unwrap()
            .mean_logp_gradient
            .unwrap()
    );
    for (s, one) in report.decisions.iter().zip(singles) {
        assert_eq!(
            s.full,
            one.score_pass(&role, None, true, None)
                .unwrap()
                .mean_logp_gradient
                .unwrap()
        );
        assert_eq!(
            s.mixed,
            one.score_pass(&role, None, true, obj)
                .unwrap()
                .mean_logp_gradient
                .unwrap()
        );
    }
    let rel = Some(CausalLmBoundRoleRelease {
        hold_steps: 0,
        fade_steps: 2,
        final_scale: 0.,
    });
    let zero_mix = RivalCrossEntropy { rivals: 1, mix: 0. };
    let faded = two
        .decision_gradient_components(&role, zero_mix, rel)
        .unwrap();
    assert_eq!(faded.mean_full, faded.mean_mixed);
    assert_eq!(faded.decisions[0].role_scale, 0.5);
    assert!(faded.decisions[0].full.iter().any(|g| *g != 0.));
    assert_eq!(faded.decisions[1].full, vec![0.; 8]);
    for s in &faded.decisions {
        assert_eq!(s.full, s.mixed);
    }
    for (g, f) in faded.mean_full.iter().zip(&faded.decisions[0].full) {
        assert_eq!(*g, f * 0.5);
    }
    assert!(two
        .decision_gradient_components(
            &role,
            RivalCrossEntropy {
                rivals: 0,
                mix: 0.5
            },
            None
        )
        .is_err());
}

#[test]
fn decision_components_predict_independent_finite_differences_with_release() {
    let (v, role) = fixture();
    let two = sample(&v, &[7, 4]);
    let r = RivalCrossEntropy {
        rivals: 1,
        mix: 0.5,
    };
    let rel = Some(CausalLmBoundRoleRelease {
        hold_steps: 0,
        fade_steps: 2,
        final_scale: 0.5,
    });
    let report = two.decision_gradient_components(&role, r, rel).unwrap();
    for (i, s) in report.decisions.iter().enumerate() {
        for (mixed, g) in [(false, &s.full), (true, &s.mixed)] {
            let k = (0..g.len())
                .max_by(|&a, &b| g[a].abs().total_cmp(&g[b].abs()))
                .unwrap();
            let h = 1. / 1024.;
            let objective = |step| {
                let mut params = role.role_parameters().to_vec();
                params[k] += step;
                let candidate = NativeCausalLmBoundRoleArtifact::from_readouts(
                    &[&v],
                    &[0.125; 4],
                    &params,
                    1.,
                    CausalLmRoleSite::Residual,
                )
                .unwrap();
                let score = two
                    .score_with_competition(&candidate, rel, Some(r))
                    .unwrap();
                let row = &score.steps[i];
                if mixed {
                    -(row.nll + row.competition.as_ref().unwrap().rival_nll) * 0.5
                } else {
                    -row.nll
                }
            };
            let observed = (objective(h) - objective(-h)) / (2. * f64::from(h));
            assert!(
                (g[k] - observed).abs() < 4e-4 * (1. + g[k].abs()),
                "{i} {mixed} {} {observed}",
                g[k]
            );
        }
    }
}

#[test]
fn finite_gradient_controls_recover_the_training_trials_for_either_decision() {
    let (v, a) = fixture();
    let s = sample(&v, &[7, 4]);
    let r = RivalCrossEntropy {
        rivals: 1,
        mix: 0.5,
    };
    let plan =
        CausalLmBoundRoleNllPlan::from_json(br#"{"cases":[{}],"max_distance":0.015625}"#).unwrap();
    let trial_id = |recipe| {
        let step = a
            .propose_continuation_nll_with_objective(&[&s], &plan, Some(recipe))
            .unwrap();
        step.report.checks[0]
            .trial
            .as_ref()
            .unwrap()
            .artifact_id
            .clone()
    };
    for k in [1, 2] {
        let trials = s
            .decision_gradient_trials(&a, k, r, None, plan.max_distance)
            .unwrap()
            .unwrap();
        assert_eq!(
            trials.baseline.artifact_id(),
            trial_id(selected(3 - k, 0.5))
        );
        assert_eq!(
            trials.both.artifact_id(),
            trial_id(CausalLmBoundRoleObjective::Rival(r))
        );
        let g = s.decision_gradient_components(&a, r, None).unwrap();
        let cur = &g.decisions[k - 1];
        let other = &g.decisions[2 - k].mixed;
        let len = |v: &[f64]| v.iter().map(|x| x * x).sum::<f64>().sqrt();
        let u = len(&cur.mixed) / len(&cur.full);
        for (t, src, factor) in [
            (&trials.norm_only, &cur.full, u),
            (&trials.direction_only, &cur.mixed, 1. / u),
        ] {
            let expected: Vec<_> = src.iter().zip(other).map(|(x, y)| factor * x + y).collect();
            let actual: Vec<_> = a
                .role_parameters()
                .iter()
                .zip(t.role_parameters())
                .map(|(o, n)| f64::from(*n) - f64::from(*o))
                .collect();
            assert!(a.role_distance_to(t).unwrap() <= plan.max_distance);
            assert!(len(&actual) > 0.99 * plan.max_distance);
            for (x, y) in actual.iter().zip(&expected) {
                assert!((x / len(&actual) - y / len(&expected)).abs() < 1e-5);
            }
        }
    }
}

#[test]
fn gradient_trials_distinguish_no_direction_zero_radius_and_invalid_requests() {
    let (v, a) = fixture();
    let s = sample(&v, &[7, 4]);
    let r = RivalCrossEntropy { rivals: 1, mix: 0. };
    let all = s
        .decision_gradient_trials(&a, 1, r, None, 0.01)
        .unwrap()
        .unwrap();
    let id = all.baseline.artifact_id().to_string();
    assert!(all.into_named().iter().all(|(_, t)| t.artifact_id() == id));
    let zero = s
        .decision_gradient_trials(&a, 2, r, None, 0.)
        .unwrap()
        .unwrap();
    assert!(zero
        .into_named()
        .iter()
        .all(|(_, t)| t.artifact_id() == a.artifact_id()));
    let fade = Some(CausalLmBoundRoleRelease {
        hold_steps: 1,
        fade_steps: 1,
        final_scale: 0.,
    });
    assert!(s
        .decision_gradient_trials(&a, 2, r, fade, 0.01)
        .unwrap()
        .is_none());
    assert!(s.decision_gradient_trials(&a, 3, r, None, 0.01).is_err());
    assert!(s.decision_gradient_trials(&a, 0, r, None, 0.01).is_err());
    assert!(s
        .decision_gradient_trials(&a, 1, r, None, f64::NAN)
        .is_err());
    assert!(sample(&v, &[7])
        .decision_gradient_trials(&a, 1, r, None, 0.01)
        .is_err());
}

#[test]
fn decision_rival_rejects_missing_positions_and_invalid_banks_before_projection() {
    let parse = |s: &str| CausalLmBoundRoleObjective::from_json(s.as_bytes());
    for bad in [
        r#"{"at_decision":0,"competition":{"rivals":1,"mix":0.5}}"#,
        r#"{"at_decision":33,"competition":{"rivals":1,"mix":0.5}}"#,
        r#"{"at_decision":2,"competition":{"rivals":1,"mix":1.5}}"#,
        r#"{"at_decision":2,"rivals":1,"mix":0.5}"#,
        r#"{"at_decision":2,"bound_pair":"unknown"}"#,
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

#[test]
fn successor_credit_uses_the_deployed_baseline_and_returns_only_the_selected_artifact() {
    use crate::causal_lm::{
        CausalLmSuccessorCreditChoice as Ch, CausalLmSuccessorCreditPolicy as Pol,
    };
    let (v, role) = fixture();
    let two = sample(&v, &[7, 4]);
    let r = RivalCrossEntropy {
        rivals: 1,
        mix: 0.5,
    };
    let plan =
        CausalLmBoundRoleNllPlan::from_json(br#"{"cases":[{}],"max_distance":0.015625}"#).unwrap();
    let standard = role
        .propose_continuation_nll_with_objective(&[&two], &plan, Some(selected(2, 0.5)))
        .unwrap();
    let t = two
        .decision_gradient_trials(&role, 1, r, None, plan.max_distance)
        .unwrap()
        .unwrap();
    for policy in [Pol::OriginGuarded, Pol::BaselineProtected] {
        let step = two
            .propose_successor_credit(&role, r, policy, None, plan.max_distance)
            .unwrap();
        let rep = step.report;
        let b = rep.baseline.as_ref().unwrap();
        let n = rep.norm_trial.as_ref().unwrap();
        assert_eq!(rep.before.artifact_id, role.artifact_id());
        assert_eq!(rep.baseline_eligible, standard.artifact.is_some());
        assert_eq!(
            b.artifact_id,
            standard.report.checks[0]
                .trial
                .as_ref()
                .unwrap()
                .artifact_id
        );
        assert_eq!(b.artifact_id, t.baseline.artifact_id());
        assert_eq!(n.artifact_id, t.norm_only.artifact_id());
        for (probe, a) in [(b, &t.baseline), (n, &t.norm_only)] {
            let score = two.score(a, None).unwrap();
            assert_eq!(
                (probe.mean_nll, probe.second_nll),
                (score.mean_nll, score.steps[1].nll)
            );
        }
        let expected = match rep.choice {
            Ch::Hold => None,
            Ch::Baseline => Some(b.artifact_id.as_str()),
            Ch::NormOnly => Some(n.artifact_id.as_str()),
        };
        assert_eq!(step.artifact.as_ref().map(|a| a.artifact_id()), expected);
    }
    let still = two
        .propose_successor_credit(&role, r, Pol::BaselineProtected, None, 0.)
        .unwrap();
    assert_eq!(still.report.choice, Ch::Hold);
    assert!(still.artifact.is_none());
    assert!(sample(&v, &[7])
        .propose_successor_credit(&role, r, Pol::BaselineProtected, None, 0.)
        .is_err());
    assert!(two
        .propose_successor_credit(&role, r, Pol::BaselineProtected, None, f64::INFINITY)
        .is_err());
}

#[test]
fn witnesses_score_the_same_real_finite_endpoints_and_never_rescue_a_source() {
    use crate::causal_lm::{
        CausalLmSuccessorCreditChoice as Ch, CausalLmSuccessorCreditPolicy as Pol,
    };
    let (v, a) = fixture();
    let (l, h) = (sample(&v, &[5, 3]), sample(&v, &[3, 5]));
    let r = RivalCrossEntropy {
        rivals: 1,
        mix: 0.5,
    };
    let mut checked = 0;
    for i in [0, 2, 3, 4, 6, 7] {
        for j in [0, 2, 3, 4, 6, 7] {
            let s = sample(&v, &[i, j]);
            let u = s
                .propose_witnessed_successor_credit(&a, [&l, &h], r, None, 1. / 64.)
                .unwrap();
            let plain = s
                .propose_successor_credit(&a, r, Pol::BaselineProtected, None, 1. / 64.)
                .unwrap();
            assert_eq!(u.report.source.choice, plain.report.choice);
            if plain.report.choice != Ch::NormOnly {
                assert!(u.report.witnesses.iter().all(|w| w.comparison.is_none()));
                assert_eq!(u.report.choice, plain.report.choice);
                assert_eq!(
                    u.artifact.as_ref().map(|x| x.artifact_id()),
                    plain.artifact.as_ref().map(|x| x.artifact_id())
                );
                continue;
            }
            checked += 1;
            let t = s
                .decision_gradient_trials(&a, 1, r, None, 1. / 64.)
                .unwrap()
                .unwrap();
            let mut pass = true;
            for (w, z) in [&l, &h].into_iter().zip(&u.report.witnesses) {
                assert_eq!(w.preparation_id(), z.preparation_id);
                let x = z.comparison.as_ref().unwrap();
                let b = w.score(&t.baseline, None).unwrap();
                let n = w.score(&t.norm_only, None).unwrap();
                assert_eq!(
                    (x.baseline.mean_nll, x.alternative.second_nll),
                    (b.mean_nll, n.steps[1].nll)
                );
                let yes = n.mean_nll <= b.mean_nll && n.steps[1].nll < b.steps[1].nll;
                assert_eq!(yes, x.passed);
                pass &= yes;
            }
            assert_eq!(
                u.report.choice,
                if pass { Ch::NormOnly } else { Ch::Baseline }
            );
            assert_eq!(
                u.artifact.unwrap().artifact_id(),
                if pass {
                    t.norm_only.artifact_id()
                } else {
                    t.baseline.artifact_id()
                }
            );
        }
    }
    assert!(checked > 0);
}
