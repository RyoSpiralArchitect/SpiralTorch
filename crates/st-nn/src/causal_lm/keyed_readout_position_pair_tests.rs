use super::*;
#[path = "keyed_readout_address_tests.rs"]
mod address;
#[path = "keyed_readout_position_credit_tests.rs"]
mod credit;
#[path = "keyed_readout_occurrence_tests.rs"]
mod occurrence;

fn prefix(m: &NativeCausalLm) -> NativeCausalLmBoundRolePrefix {
    m.prepare_bound_role_prefix(
        SITE,
        &[7, 1, 3],
        CAP,
        CausalLmRoleBinding {
            positions: [0, 2],
            axes: vec![0, 1, 2, 3],
        },
    )
    .unwrap()
}

fn route() -> CausalLmTokenCueRoute {
    CausalLmTokenCueRoute {
        position: 3,
        positive_id: 2,
        negative_id: 5,
    }
}

#[test]
fn independent_position_pair_finite_difference_and_matched_control() {
    let m =
        attach(load(), SITE).with_forward_readout_storage(CausalLmForwardStorage::OriginalPacked);
    let p = prefix(&m);
    let ids = [2, 4, 6, 1, 6];
    let natural = [3, 4, 5, 6, 7];
    let other = [3, 3, 4, 5, 6];
    let normal = p.bind_suffix(&ids, route()).unwrap();
    let a = residual(&normal)
        .with_suffix_readout(Position, Scope)
        .unwrap()
        .with_suffix_modulation(Cue)
        .unwrap();
    let c = case(&normal, 1);
    let control = p
        .prepare_suffix_position_pair(&ids, &natural, &natural, route(), 1)
        .unwrap();
    let pair = p
        .prepare_suffix_position_pair(&ids, &natural, &other, route(), 1)
        .unwrap();
    let u = a
        .propose_suffix_position_pair_step(&[&control], 0.25)
        .unwrap();
    let old = a.propose_suffix_readout_step(&[&c], 0.25).unwrap();
    assert_eq!(u.report.schema, "spiraltorch.suffix_readout_step.v4");
    assert_eq!(old.report.schema, "spiraltorch.suffix_readout_step.v2");
    assert_eq!(
        u.artifact.unwrap().to_json().unwrap(),
        old.artifact.unwrap().to_json().unwrap()
    );
    assert_eq!(u.report.before_nll, old.report.before_nll);
    assert_eq!(u.report.preparation_ids, [c.preparation_id(); 2]);
    assert_eq!(control.prompt_id(), pair.prompt_id());
    assert!(a
        .propose_suffix_position_pair_step(&[&control, &pair], 0.25)
        .is_err());
    let wrong_target = p
        .prepare_suffix_position_pair(&ids, &other, &other, route(), 4)
        .unwrap();
    assert!(a
        .propose_suffix_position_pair_step(&[&pair, &wrong_target], 0.25)
        .is_err());
    assert!(a.propose_suffix_readout_step(&[&c, &c], 0.25).is_err());
    let v = p.probe_suffix_positions(&ids, &other, route()).unwrap();
    let z = pair.role_logits(&a).unwrap();
    assert_eq!(
        z,
        [a.role_logits(&normal).unwrap(), v.role_logits(&a).unwrap()]
    );
    assert_ne!(z[0], z[1]);
    let h = a
        .propose_suffix_position_pair_step(&[&pair], 0.25)
        .unwrap()
        .report;
    assert_eq!(h.active_cases, 2);
    assert_ne!(h.preparation_ids[0], h.preparation_ids[1]);
    assert_eq!(h.position_pair_prompt_ids.unwrap(), [control.prompt_id()]);
    assert!(h.trial_distance <= 0.25 && (h.trial_distance - 0.25).abs() < 1e-6);
    let mean_logp = |artifact: &NativeCausalLmBoundRoleArtifact| {
        [
            artifact.role_logits(&normal).unwrap(),
            v.role_logits(artifact).unwrap(),
        ]
        .iter()
        .map(|z| {
            let max = f64::from(*z.iter().max_by(|x, y| x.total_cmp(y)).unwrap());
            f64::from(z[1])
                - max
                - z.iter()
                    .map(|x| (f64::from(*x) - max).exp())
                    .sum::<f64>()
                    .ln()
        })
        .sum::<f64>()
            / 2.
    };
    assert!((h.before_nll + mean_logp(&a)).abs() < 1e-12);
    for (i, g) in h
        .logp_gradient
        .iter()
        .chain(h.modulation.as_ref().unwrap().logp_gradient.iter())
        .enumerate()
    {
        let score = |d| {
            let mut w = [0.; 4];
            w[i % 4] = d;
            let art = if i < 4 {
                weighted(&a, w)
            } else {
                mod_weights(&a, w)
            }
            .unwrap();
            mean_logp(&art)
        };
        assert!(
            ((score(0.01) - score(-0.01)) / 0.02 - g).abs() < 3e-5,
            "tap {i}"
        );
    }
}

#[test]
fn position_seal_distinguishes_equal_embedding_rows_and_rejects_invalid_views() {
    let mut m = attach(load(), SITE);
    m.position = m
        .position
        .gather_rows(&vec![0; m.config.positions])
        .unwrap();
    let p = prefix(&m);
    let ids = [2, 4, 6, 1, 6];
    let natural = [3, 4, 5, 6, 7];
    let other = [3, 3, 4, 5, 6];
    let a = residual(&p.bind_suffix(&ids, route()).unwrap())
        .with_suffix_readout(Position, Scope)
        .unwrap();
    let pair = p
        .prepare_suffix_position_pair(&ids, &natural, &other, route(), 1)
        .unwrap();
    let z = pair.role_logits(&a).unwrap();
    assert_eq!(z[0], z[1]);
    let h = a
        .propose_suffix_position_pair_step(&[&pair], 0.25)
        .unwrap()
        .report;
    assert_ne!(h.preparation_ids[0], h.preparation_ids[1]);
    for bad in [&[][..], &natural[..4], &[3, 4, 5, 6, 8], &[usize::MAX; 5]] {
        assert!(p
            .prepare_suffix_position_pair(&ids, bad, &natural, route(), 1)
            .is_err());
        assert!(p
            .prepare_suffix_position_pair(&ids, &natural, bad, route(), 1)
            .is_err());
    }
    assert!(p
        .prepare_suffix_position_pair(&ids, &natural, &other, route(), m.config.vocabulary)
        .is_err());
    assert!(a.propose_suffix_position_pair_step(&[], 0.25).is_err());
    assert!(a
        .propose_suffix_position_pair_step(&[&pair], f64::NAN)
        .is_err());
}
