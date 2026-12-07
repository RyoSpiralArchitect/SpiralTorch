use super::*;

fn logp(z: &[f32], target: usize) -> f64 {
    let max = f64::from(*z.iter().max_by(|a, b| a.total_cmp(b)).unwrap());
    f64::from(z[target])
        - max
        - z.iter()
            .map(|&x| (f64::from(x) - max).exp())
            .sum::<f64>()
            .ln()
}

#[test]
fn each_view_credit_matches_its_own_finite_difference_and_averages_to_the_fit() {
    let m =
        attach(load(), SITE).with_forward_readout_storage(CausalLmForwardStorage::OriginalPacked);
    let p = prefix(&m);
    let ids = [2, 4, 6, 1, 6];
    let l = [3, 4, 5, 6, 7];
    let r = [3, 3, 4, 5, 6];
    let mk = |a: &[usize], b: &[usize]| {
        p.prepare_suffix_position_pair(&ids, a, b, route(), 1)
            .unwrap()
    };
    let pair = mk(&l, &r);
    let view = p.bind_suffix(&ids, route()).unwrap();
    let art = residual(&view)
        .with_suffix_readout(Position, Scope)
        .unwrap()
        .with_suffix_modulation(Cue)
        .unwrap();
    let payload = art.to_json().unwrap();
    let before = p.cache_values();
    let report = pair.observe_credit(&art).unwrap();
    assert_eq!(report.parent_id, art.artifact_id());
    assert_eq!(report.prompt_id, pair.prompt_id());
    assert_eq!(report.target_id, 1);
    assert_eq!(report.modulation_signal, Some(Cue));
    assert_ne!(report.preparation_ids[0], report.preparation_ids[1]);
    let reverse = mk(&r, &l).observe_credit(&art).unwrap();
    let control = mk(&l, &l).observe_credit(&art).unwrap();
    assert_eq!(
        reverse.preparation_ids,
        [&report.preparation_ids[1], &report.preparation_ids[0]].map(|s| s.to_string())
    );
    assert_eq!(control.preparation_ids[0], control.preparation_ids[1]);
    let direct = p.probe_suffix_positions(&ids, &r, route()).unwrap();
    let project = |a: &NativeCausalLmBoundRoleArtifact, i: usize| {
        if i == 0 {
            a.role_logits(&view).unwrap()
        } else {
            direct.role_logits(a).unwrap()
        }
    };
    let batch = art
        .propose_suffix_position_pair_step(&[&pair], 0.25)
        .unwrap()
        .report;
    for i in 0..2 {
        let v = &report.views[i];
        let rev = &reverse.views[1 - i];
        assert!(v.active);
        assert_eq!(v.logp_gradient, rev.logp_gradient);
        assert_eq!(v.modulation_logp_gradient, rev.modulation_logp_gradient);
        assert_eq!(v.nll, rev.nll);
        assert!((v.nll + logp(&project(&art, i), 1)).abs() < 1e-12);
        for (j, &g) in v
            .logp_gradient
            .iter()
            .chain(v.modulation_logp_gradient.as_ref().unwrap())
            .enumerate()
        {
            let score = |s| {
                let mut w = [0.; 4];
                w[j % 4] = s;
                let alt = if j < 4 {
                    weighted(&art, w)
                } else {
                    mod_weights(&art, w)
                }
                .unwrap();
                logp(&project(&alt, i), 1)
            };
            assert!(
                ((score(0.01) - score(-0.01)) / 0.02 - g).abs() < 3e-5,
                "view {i} tap {j}"
            );
        }
    }
    assert!(report.views[0].logp_gradient != report.views[1].logp_gradient);
    for i in 0..4 {
        assert!(
            ((report.views[0].logp_gradient[i] + report.views[1].logp_gradient[i]) / 2.
                - batch.logp_gradient[i])
                .abs()
                < 1e-13
        );
        assert!(
            ((report.views[0].modulation_logp_gradient.unwrap()[i]
                + report.views[1].modulation_logp_gradient.unwrap()[i])
                / 2.
                - batch.modulation.as_ref().unwrap().logp_gradient[i])
                .abs()
                < 1e-13
        );
    }
    assert_eq!(art.to_json().unwrap(), payload);
    assert_eq!(p.cache_values(), before);
}

#[test]
fn inactive_and_absent_are_distinct_and_an_incompatible_artifact_cannot_score() {
    let m = attach(load(), SITE);
    let p = prefix(&m);
    let ids = [2, 4, 6, 1, 1];
    let natural = [3, 4, 5, 6, 7];
    let v = p.bind_suffix(&ids, route()).unwrap();
    let base = residual(&v);
    let pair = p
        .prepare_suffix_position_pair(&ids, &natural, &natural, route(), 1)
        .unwrap();
    assert!(pair.observe_credit(&base).is_err());
    let a = base.with_suffix_readout(Position, Scope).unwrap();
    for art in [a.with_suffix_modulation(Cue).unwrap(), a] {
        let cr = pair.observe_credit(&art).unwrap();
        for x in cr.views {
            assert!(!x.active && x.nll > 0.);
            assert_eq!(x.logp_gradient, [0.; 4]);
            assert_eq!(
                x.modulation_logp_gradient,
                art.suffix_modulation_weights().map(|_| [0.; 4])
            );
        }
    }
    let other = m
        .prepare_bound_role_prefix(
            SITE,
            &[7, 1, 3],
            CAP,
            CausalLmRoleBinding {
                positions: [1, 2],
                axes: vec![0, 1, 2, 3],
            },
        )
        .unwrap();
    let foreign = residual(&other.bind_suffix(&ids, route()).unwrap())
        .with_suffix_readout(Position, Scope)
        .unwrap();
    assert!(pair.observe_credit(&foreign).is_err());
}
