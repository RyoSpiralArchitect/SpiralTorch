use super::*;
#[path = "keyed_readout_position_pair_tests.rs"]
mod position_pairs;
#[path = "keyed_readout_position_probe_tests.rs"]
mod positioned;
#[path = "keyed_readout_suffix_rival_tests.rs"]
mod rivals;
use CausalLmSuffixSignal::{BoundOrder, Cue};

fn mod_weights(
    a: &NativeCausalLmBoundRoleArtifact,
    w: [f32; 4],
) -> CausalLmResult<NativeCausalLmBoundRoleArtifact> {
    let b = serde_json::to_string(&w.map(f32::to_bits)).unwrap();
    rehydrate(
        &a.to_json()?
            .replace("\"weight_bits\":[0,0,0,0]", &format!("\"weight_bits\":{b}")),
    )
}
#[test]
fn cue_and_sham_are_observed_at_inference_and_joint_vjp_matches_finite_difference() {
    let model =
        attach(load(), SITE).with_forward_readout_storage(CausalLmForwardStorage::OriginalPacked);
    let b = CausalLmRoleBinding {
        positions: [0, 2],
        axes: vec![0, 1, 2, 3],
    };
    let route = CausalLmTokenCueRoute {
        position: 3,
        positive_id: 2,
        negative_id: 5,
    };
    let prefix = model
        .prepare_bound_role_prefix(SITE, &[7, 1, 3], CAP, b.clone())
        .unwrap();
    let plus = prefix.bind_suffix(&[2, 4, 6, 1, 6], route).unwrap();
    let minus = prefix.bind_suffix(&[5, 4, 6, 1, 6], route).unwrap();
    let flip = model
        .prepare_bound_role_prefix(SITE, &[3, 1, 7], CAP, b)
        .unwrap()
        .bind_suffix(&[2, 4, 6, 1, 6], route)
        .unwrap();
    let fork = prefix
        .bind_suffix(&[2, 4, 6], route)
        .unwrap()
        .with_suffix(&[1, 6])
        .unwrap();
    let warm = residual(&plus);
    let static_zero = warm.with_suffix_readout(Position, Scope).unwrap();
    let shared = weighted(&static_zero, [0.5, -0.25, 0., 0.125]).unwrap();
    assert!(warm.with_suffix_modulation(Cue).is_err());
    assert!(shared.without_suffix_modulation().is_err());
    assert!(CausalLmSuffixSignal::from_name("gold").is_err());
    let rows = [&plus, &minus, &flip];
    let ids = [1, 4, 1];
    let bank = std::array::from_fn::<_, 3, _>(|i| case(rows[i], ids[i]));
    let refs = bank.each_ref();
    for (signal, signs) in [(Cue, [1_f32, -1., 1.]), (BoundOrder, [-1., -1., 1.])] {
        let a = shared.with_suffix_modulation(signal).unwrap();
        assert_eq!(
            a.without_suffix_modulation().unwrap().to_json().unwrap(),
            shared.to_json().unwrap()
        );
        assert_eq!(a.suffix_modulation_weights(), Some([0.; 4]));
        assert!(a.with_suffix_modulation(signal).is_err());
        let saved = a.to_json().unwrap();
        assert!(
            saved.contains("artifact.v15")
                && rehydrate(&saved.replace("artifact.v15", "artifact.v14")).is_err()
        );
        assert_eq!(rehydrate(&saved).unwrap().artifact_id(), a.artifact_id());
        for bad in [f32::NAN, f32::INFINITY, 65.] {
            assert!(mod_weights(&a, [bad; 4]).is_err());
        }
        let m = mod_weights(&a, [0.25, 0.125, -0.5, 0.25]).unwrap();
        for (v, s) in rows.iter().zip(signs) {
            let expected = weighted(
                &static_zero,
                [
                    0.5 + 0.25 * s,
                    -0.25 + 0.125 * s,
                    -0.5 * s,
                    0.125 + 0.25 * s,
                ],
            )
            .unwrap();
            assert_eq!(m.role_logits(v).unwrap(), expected.role_logits(v).unwrap());
            assert_eq!(a.role_logits(v).unwrap(), shared.role_logits(v).unwrap());
            assert_eq!(
                m.role_logits_after(v, 1).unwrap(),
                warm.role_logits_after(v, 1).unwrap()
            );
        }
        assert_eq!(m.role_logits(&plus).unwrap(), m.role_logits(&fork).unwrap());
        let a = static_zero.with_suffix_modulation(signal).unwrap();
        let joint = a.propose_suffix_readout_step(&refs, 0.25).unwrap();
        let trial = joint.artifact.unwrap();
        let h = joint.report;
        assert_eq!(h.schema, "spiraltorch.suffix_readout_step.v2");
        assert!(h.trial_nll.unwrap() < h.before_nll);
        let mg = h.modulation.unwrap();
        assert_eq!(mg.signal, signal);
        assert_eq!(trial.suffix_modulation_weights(), mg.trial_weights);
        let b = trial.suffix_readout_weights().unwrap();
        let m = mg.trial_weights.unwrap();
        let dist = b
            .into_iter()
            .chain(m)
            .map(|x| f64::from(x).powi(2))
            .sum::<f64>()
            .sqrt();
        assert!(dist > 0. && dist <= 0.25 && (dist - h.trial_distance).abs() < 1e-14);
        for (j, &g) in h.logp_gradient.iter().chain(&mg.logp_gradient).enumerate() {
            let score = |s| {
                let mut w = [0_f32; 4];
                w[j % 4] = s;
                let alt = if j < 4 {
                    weighted(&a, w)
                } else {
                    mod_weights(&a, w)
                }
                .unwrap();
                rows.iter()
                    .zip(ids)
                    .map(|(v, i)| {
                        let z = alt.role_logits(v).unwrap();
                        let m = f64::from(*z.iter().max_by(|a, b| a.total_cmp(b)).unwrap());
                        f64::from(z[i])
                            - m
                            - z.iter()
                                .map(|&x| (f64::from(x) - m).exp())
                                .sum::<f64>()
                                .ln()
                    })
                    .sum::<f64>()
                    / rows.len() as f64
            };
            assert!(((score(0.01) - score(-0.01)) / 0.02 - g).abs() < 3e-5);
        }
        for s in [&[6, 4, 6, 1, 6][..], &[2, 4, 6, 1, 1], &[2, 4, 6, 1]] {
            let v = prefix.bind_suffix(s, route).unwrap();
            assert_eq!(
                trial.role_logits(&v).unwrap(),
                warm.role_logits(&v).unwrap()
            );
            let u = trial
                .propose_suffix_readout_step(&[&case(&v, 1)], 0.25)
                .unwrap();
            assert!(u.artifact.is_none());
            assert_eq!(u.report.active_cases, 0);
            assert_eq!(u.report.modulation.unwrap().logp_gradient, [0.; 4]);
        }
    }
}

#[test]
fn continuous_scope_uses_the_embedding_bisector_not_just_cue_id_or_sign() {
    let mut weights = parameters();
    let table = &mut weights.get_mut("wte.weight").unwrap().1;
    for (id, x) in [(3, 0.125), (5, -0.125), (9, 0.0625), (2, 0.)] {
        table[4 * id..4 * id + 4].copy_from_slice(&[x, 0.03125, 0., 0.]);
    }
    let model = attach(
        NativeCausalLm::from_gpt2_json(
            &serde_json::to_vec(&config()).unwrap(),
            &archive(&weights),
            Default::default(),
        )
        .unwrap(),
        SITE,
    )
    .with_forward_readout_storage(CausalLmForwardStorage::OriginalPacked);
    let b = CausalLmRoleBinding {
        positions: [0, 2],
        axes: vec![0, 1, 2, 3],
    };
    let route = CausalLmTokenCueRoute {
        position: 3,
        positive_id: 3,
        negative_id: 5,
    };
    let prefix = model
        .prepare_bound_role_prefix(SITE, &[7, 1, 4], CAP, b)
        .unwrap();
    let first = prefix.bind_suffix(&[3, 6, 10, 8, 10], route).unwrap();
    let saturated = prefix
        .bind_suffix(
            &[3, 6, 10, 8, 10],
            CausalLmTokenCueRoute {
                positive_id: 9,
                negative_id: 2,
                ..route
            },
        )
        .unwrap();
    let parent = NativeCausalLmBoundRoleArtifact::from_readouts(
        &[&first, &saturated],
        &[0.; 4],
        &[0.; 16],
        1.,
        CausalLmRoleSite::Residual,
    )
    .unwrap();
    let rows = [case(&first, 6), case(&saturated, 6)];
    let batch = rows.each_ref();
    let ray = set_gains(&parent.with_source_plane().unwrap(), [0.5, 0.125]);
    for scope in [
        CausalLmSourcePlaneScope::Continuous,
        CausalLmSourcePlaneScope::CueAnchors,
    ] {
        let taps = parent.with_suffix_readout(Position, scope).unwrap();
        let fit = taps.propose_suffix_readout_step(&batch, 0.125);
        let radius = ray
            .with_source_plane_scope(scope)
            .unwrap()
            .fit_source_plane_radius(&batch, 2., 0.);
        if scope == CausalLmSourcePlaneScope::CueAnchors {
            assert_eq!(fit.unwrap().report.active_cases, 1);
            assert!(radius.is_ok());
        } else {
            assert!(fit.is_err() && radius.is_err());
        }
    }
    let zero = residual(&first)
        .with_suffix_readout(Position, CausalLmSourcePlaneScope::Continuous)
        .unwrap();
    let modulated =
        mod_weights(&zero.with_suffix_modulation(Cue).unwrap(), [1., 0., 0., 0.]).unwrap();
    for (id, s) in [(3, 1.), (5, -1.), (9, 0.5), (2, 0.)] {
        let v = prefix.bind_suffix(&[id, 6, 10, 8, 10], route).unwrap();
        let expected = weighted(&zero, [s, 0., 0., 0.]).unwrap();
        let actual = modulated.role_logits(&v).unwrap();
        assert_eq!(actual, expected.role_logits(&v).unwrap());
        if s != 0. {
            assert_ne!(actual, zero.role_logits(&v).unwrap());
        }
    }
}
