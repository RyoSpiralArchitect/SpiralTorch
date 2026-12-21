use super::*;
use crate::causal_lm::RivalCrossEntropy;

fn independent(z: &[f32], g: usize, k: usize, mix: f64) -> (f64, usize) {
    let mut wrong: Vec<_> = (0..z.len()).filter(|&i| i != g).collect();
    wrong.sort_by(|&i, &j| z[j].total_cmp(&z[i]).then(i.cmp(&j)));
    let loss = |ids: &[usize]| {
        let best = ids
            .iter()
            .map(|&i| f64::from(z[i]))
            .fold(f64::from(z[g]), f64::max);
        best - f64::from(z[g])
            + ((f64::from(z[g]) - best).exp()
                + ids
                    .iter()
                    .map(|&i| (f64::from(z[i]) - best).exp())
                    .sum::<f64>())
            .ln()
    };
    (
        (1. - mix) * loss(&wrong) + mix * loss(&wrong[..k]),
        wrong[0],
    )
}
#[test]
fn suffix_rival_seed_and_true_candidate_loss_match_independent_full_head() {
    let m =
        attach(load(), SITE).with_forward_readout_storage(CausalLmForwardStorage::OriginalPacked);
    let binding = CausalLmRoleBinding {
        positions: [0, 2],
        axes: vec![0, 1, 2, 3],
    };
    let route = CausalLmTokenCueRoute {
        position: 3,
        positive_id: 2,
        negative_id: 5,
    };
    let p = m
        .prepare_bound_role_prefix(SITE, &[7, 1, 3], CAP, binding)
        .unwrap();
    let views = [
        p.bind_suffix(&[2, 4, 6, 1, 6], route).unwrap(),
        p.bind_suffix(&[5, 4, 6, 1, 6], route).unwrap(),
    ];
    let gold = [1, 4];
    let cases = std::array::from_fn::<_, 2, _>(|i| case(&views[i], gold[i]));
    let a = residual(&views[0])
        .with_suffix_readout(Position, Scope)
        .unwrap()
        .with_suffix_modulation(Cue)
        .unwrap();
    let run = |rivals, mix| {
        a.propose_suffix_readout_step_with_competition(
            &cases.each_ref(),
            0.25,
            Some(RivalCrossEntropy { rivals, mix }),
        )
        .unwrap()
    };
    let full = a
        .propose_suffix_readout_step(&cases.each_ref(), 0.25)
        .unwrap();
    let direct = a
        .propose_suffix_readout_step_with_competition(&cases.each_ref(), 0.25, None)
        .unwrap();
    assert_eq!(
        serde_json::to_value(&full.report).unwrap(),
        serde_json::to_value(&direct.report).unwrap()
    );
    let vocab = a.role_logits(&views[0]).unwrap().len();
    for (k, mix) in [(1, 0.), (vocab - 1, 0.5)] {
        let z = run(k, mix);
        assert_eq!(z.report.deployed_id, full.report.deployed_id);
        assert_eq!(z.report.logp_gradient, full.report.logp_gradient);
        assert_eq!(
            z.report.modulation.unwrap().logp_gradient,
            full.report.modulation.as_ref().unwrap().logp_gradient
        );
        assert_eq!(
            z.report.competition.unwrap().before.mean_objective_nll,
            z.report.before_nll
        );
    }
    for recipe in [
        RivalCrossEntropy {
            rivals: 0,
            mix: 0.5,
        },
        RivalCrossEntropy {
            rivals: vocab,
            mix: 0.5,
        },
        RivalCrossEntropy {
            rivals: 1,
            mix: f64::NAN,
        },
    ] {
        assert!(a
            .propose_suffix_readout_step_with_competition(&cases.each_ref(), 1., Some(recipe))
            .is_err());
    }
    let calc = |role: &NativeCausalLmBoundRoleArtifact| {
        let q: Vec<_> = views
            .iter()
            .zip(gold)
            .map(|(v, g)| independent(&role.role_logits(v).unwrap(), g, 1, 0.5))
            .collect();
        ((q[0].0 + q[1].0) / 2., [q[0].1, q[1].1])
    };
    let u = run(1, 0.5);
    let q = u.report.competition.unwrap();
    let (raw, ids) = calc(&a);
    assert!((raw - q.before.mean_objective_nll).abs() < 1e-12);
    assert_eq!(ids.as_slice(), q.before.strongest_rival_ids);
    let trial = u.artifact.unwrap();
    let (raw, ids) = calc(&trial);
    let report = q.trial.unwrap();
    assert!(
        (raw - report.mean_objective_nll).abs() < 1e-12
            && report.mean_objective_nll < q.before.mean_objective_nll
    );
    assert_eq!(ids.as_slice(), report.strongest_rival_ids);
    assert!(u.report.trial_nll.unwrap() < u.report.before_nll && u.report.trial_distance <= 0.25);
    for (j, &g) in u
        .report
        .logp_gradient
        .iter()
        .chain(&u.report.modulation.unwrap().logp_gradient)
        .enumerate()
    {
        let f = |x| {
            let mut w = [0.; 4];
            w[j % 4] = x;
            let v = if j < 4 {
                weighted(&a, w)
            } else {
                mod_weights(&a, w)
            }
            .unwrap();
            calc(&v).0
        };
        assert!(((f(-0.002) - f(0.002)) / 0.004 - g).abs() < 8e-5);
    }
    let off = p.bind_suffix(&[6, 4, 6, 1, 6], route).unwrap();
    let u = a
        .propose_suffix_readout_step_with_competition(
            &[&case(&off, 1)],
            1.,
            Some(RivalCrossEntropy { rivals: 1, mix: 1. }),
        )
        .unwrap();
    assert!(u.artifact.is_none() && u.report.active_cases == 0);
    assert_eq!(
        u.report
            .competition
            .unwrap()
            .before
            .strongest_rival_ids
            .len(),
        1
    );
}
