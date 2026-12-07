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
