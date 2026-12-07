use super::*;

#[test]
fn order_control_permutates_context_not_the_cue_lexical_axes_or_backbone() {
    let m = attach(load(), SITE);
    for bound in [[3, 7], [7, 3]] {
        let prefix = m
            .prepare_bound_role_prefix(
                SITE,
                &[bound[0], 1, bound[1]],
                CAP,
                CausalLmRoleBinding {
                    positions: [0, 2],
                    axes: vec![0, 1, 2, 3],
                },
            )
            .unwrap();
        let ids = [2, 4, 6, 1, 6];
        let view = prefix.bind_suffix(&ids, route()).unwrap();
        let pair = prefix
            .prepare_suffix_position_pair(&ids, &[3, 4, 5, 6, 7], &[3, 3, 4, 5, 6], route(), 1)
            .unwrap();
        let lex = residual(&view)
            .with_suffix_readout(Position, Scope)
            .unwrap()
            .with_suffix_modulation(Cue)
            .unwrap();
        let factual = lex.with_suffix_occurrence_contrast().unwrap();
        let sham = lex.with_suffix_occurrence_order_control().unwrap();
        let raw = sham.to_json().unwrap();
        assert!(
            raw.contains("bound_role_artifact.v17")
                && raw.contains("reverse_on_descending_binding")
        );
        assert!(!factual
            .to_json()
            .unwrap()
            .contains("reverse_on_descending_binding"));
        assert!(rehydrate(&raw.replace("artifact.v17", "artifact.v16")).is_err());
        assert_eq!(rehydrate(&raw).unwrap().artifact_id(), sham.artifact_id());
        assert_eq!(
            sham.without_suffix_occurrence_contrast()
                .unwrap()
                .artifact_id(),
            lex.artifact_id()
        );
        assert!(sham.with_suffix_occurrence_order_control().is_err());
        assert_eq!(
            pair.role_logits(&sham).unwrap(),
            pair.role_logits(&lex).unwrap()
        );
        let real = pair.observe_credit(&factual).unwrap();
        let ctrl = pair.observe_credit(&sham).unwrap();
        let idx = if bound[0] > bound[1] {
            [0, 3, 2, 1]
        } else {
            [0, 1, 2, 3]
        };
        for (r, s) in real.views.iter().zip(ctrl.views.iter()) {
            assert_eq!(s.nll, r.nll);
            assert_eq!(s.logp_gradient, idx.map(|i| r.logp_gradient[i]));
            assert_eq!(
                s.modulation_logp_gradient.unwrap(),
                idx.map(|i| r.modulation_logp_gradient.unwrap()[i])
            );
        }
        let weights = [0.5, -0.75, 0.25, 1.0];
        let a = weighted(&sham, weights).unwrap();
        let b = weighted(&factual, idx.map(|i| weights[i])).unwrap();
        assert_eq!(pair.role_logits(&a).unwrap(), pair.role_logits(&b).unwrap());
    }
}

#[test]
fn occurrence_is_a_reversible_bound_origin_not_an_extra_parameter() {
    let m = attach(load(), SITE);
    let p = prefix(&m);
    let ids = [2, 4, 6, 1, 6];
    let v = p.bind_suffix(&ids, route()).unwrap();
    let base = residual(&v);
    assert!(base.with_suffix_occurrence_contrast().is_err());
    assert!(base
        .with_suffix_readout(IdRank, Scope)
        .unwrap()
        .with_suffix_occurrence_contrast()
        .is_err());
    let lexical = base.with_suffix_readout(Position, Scope).unwrap();
    let shared = lexical.with_suffix_occurrence_contrast().unwrap();
    assert!(shared.with_suffix_modulation(Cue).is_err());
    let old = mod_weights(
        &weighted(
            &lexical.with_suffix_modulation(Cue).unwrap(),
            [1., 2., 3., -1.],
        )
        .unwrap(),
        [-0.25, 0.5, 0.75, 1.],
    )
    .unwrap();
    let ctx = old.with_suffix_occurrence_contrast().unwrap();
    assert!(
        ctx.with_suffix_occurrence_contrast().is_err() && ctx.without_suffix_modulation().is_err()
    );
    assert_eq!(
        ctx.without_suffix_occurrence_contrast()
            .unwrap()
            .artifact_id(),
        old.artifact_id()
    );
    let raw = ctx.to_json().unwrap();
    assert!(raw.contains("bound_role_artifact.v16"));
    assert!(rehydrate(&raw.replace("artifact.v16", "artifact.v15")).is_err());
    assert!(
        rehydrate(&raw.replace("\"shared_bits\":[1065353216", "\"shared_bits\":[2139095040"))
            .is_err()
    );
    assert!(rehydrate(&raw.replace("\"mode\":\"position\"", "\"mode\":\"id_rank\"")).is_err());
    let pair = p
        .prepare_suffix_position_pair(&ids, &[3, 4, 5, 6, 7], &[3, 3, 4, 5, 6], route(), 1)
        .unwrap();
    assert_eq!(
        pair.role_logits(&old).unwrap(),
        pair.role_logits(&rehydrate(&raw).unwrap()).unwrap()
    );
    // Zeroing the live taps must not drop a nonzero contextual difference to the frozen origin.
    let live = raw
        .replace(
            "\"tap_bits\":[1065353216,1073741824,1077936128,3212836864]",
            "\"tap_bits\":[0,0,0,0]",
        )
        .replace(
            "\"weight_bits\":[3196059648,1056964608,1061158912,1065353216]",
            "\"weight_bits\":[0,0,0,0]",
        );
    let zero = rehydrate(&live).unwrap();
    assert_eq!(zero.suffix_readout_weights(), Some([0.; 4]));
    assert_eq!(zero.suffix_modulation_weights(), Some([0.; 4]));
    assert_ne!(
        pair.role_logits(&zero).unwrap(),
        pair.role_logits(&zero.without_suffix_occurrence_contrast().unwrap())
            .unwrap()
    );
    let fork = p
        .bind_suffix(&ids[..3], route())
        .unwrap()
        .with_suffix(&ids[3..])
        .unwrap();
    assert_eq!(
        zero.role_logits(&v).unwrap(),
        zero.role_logits(&fork).unwrap()
    );
}
#[test]
fn duplicate_columns_split_and_both_views_have_the_right_eight_derivatives() {
    let m = attach(load(), SITE);
    let p = prefix(&m);
    let ids = [2, 4, 6, 1, 6];
    let l = [3, 4, 5, 6, 7];
    let r = [3, 3, 4, 5, 6];
    let old = residual(&p.bind_suffix(&ids, route()).unwrap())
        .with_suffix_readout(Position, Scope)
        .unwrap()
        .with_suffix_modulation(Cue)
        .unwrap();
    let a = old.with_suffix_occurrence_contrast().unwrap();
    let pair = p
        .prepare_suffix_position_pair(&ids, &l, &r, route(), 1)
        .unwrap();
    let orig = pair.observe_credit(&old).unwrap();
    let obs = pair.observe_credit(&a).unwrap();
    for j in 0..2 {
        let g = orig.views[j].logp_gradient;
        let v = &obs.views[j];
        let h = v.logp_gradient;
        assert_eq!(g[1], g[3]);
        assert!((h[1] - h[3]).abs() > 1e-8);
        assert!((g[1] + g[3] - h[1] - h[3]).abs() < 1e-11);
        assert_eq!([g[0], g[2]], [h[0], h[2]]);
        for (k, &d) in h
            .iter()
            .chain(v.modulation_logp_gradient.as_ref().unwrap())
            .enumerate()
        {
            let f = |delta| {
                let mut ws = [0.; 4];
                ws[k % 4] = delta;
                let t = if k < 4 {
                    weighted(&a, ws)
                } else {
                    mod_weights(&a, ws)
                }
                .unwrap();
                let z = &pair.role_logits(&t).unwrap()[j];
                let max = f64::from(*z.iter().max_by(|a, b| a.total_cmp(b)).unwrap());
                f64::from(z[1])
                    - max
                    - z.iter()
                        .map(|&x| (f64::from(x) - max).exp())
                        .sum::<f64>()
                        .ln()
            };
            assert!(
                ((f(0.01) - f(-0.01)) / 0.02 - d).abs() < 3e-5,
                "view {j} tap {k}"
            );
        }
    }
    let unique = [2, 4, 6, 1, 3];
    let u = p
        .prepare_suffix_position_pair(&unique, &l, &r, route(), 1)
        .unwrap();
    let w = weighted(&a, [1., 0.5, 0., -0.5]).unwrap();
    let plain = w.without_suffix_occurrence_contrast().unwrap();
    assert_eq!(u.role_logits(&w).unwrap(), u.role_logits(&plain).unwrap());
    assert_eq!(
        u.observe_credit(&w).unwrap().views[0].logp_gradient,
        u.observe_credit(&plain).unwrap().views[0].logp_gradient
    );
}
