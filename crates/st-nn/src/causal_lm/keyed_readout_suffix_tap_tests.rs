use super::*;
#[path = "keyed_readout_suffix_modulation_tests.rs"]
mod modulation;
use CausalLmSourcePlaneScope::CueAnchorsDistinctTail as Scope;
use CausalLmSuffixReadoutMode::{IdRank, Position};

fn weighted(
    a: &NativeCausalLmBoundRoleArtifact,
    w: [f32; 4],
) -> CausalLmResult<NativeCausalLmBoundRoleArtifact> {
    let bits = serde_json::to_string(&w.map(f32::to_bits)).unwrap();
    rehydrate(
        &a.to_json()?
            .replace("\"tap_bits\":[0,0,0,0]", &format!("\"tap_bits\":{bits}")),
    )
}
#[test]
fn suffix_taps_have_real_gradients_and_restore_exactly() {
    let model =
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
    let prefix = model
        .prepare_bound_role_prefix(SITE, &[7, 1, 3], CAP, binding.clone())
        .unwrap();
    let suffix = [2, 4, 6, 1, 6];
    let v = prefix.bind_suffix(&suffix, route).unwrap();
    let fork = prefix
        .bind_suffix(&suffix[..3], route)
        .unwrap()
        .with_suffix(&suffix[3..])
        .unwrap();
    let direct = model
        .prepare_bound_role_readout(SITE, &[7, 1, 3, 2, 4, 6, 1, 6], CAP, route, binding)
        .unwrap();
    let warm = residual(&v);
    assert!(warm.suffix_readout_weights().is_none() && warm.without_suffix_readout().is_err());
    let c = case(&v, 1);
    let split = case(&fork, 1);
    let unsplit = case(&direct, 1);
    assert_ne!(split.preparation_id(), unsplit.preparation_id());
    let radius = set_gains(&warm.with_source_plane().unwrap(), [0.5, -0.375]);
    assert!(radius.fit_source_plane_radius(&[&split], 2., 0.).is_ok());
    assert!(radius
        .fit_source_plane_radius(&[&unsplit, &split], 2., 0.)
        .is_err());
    for mode in [Position, IdRank] {
        let zero = warm.with_suffix_readout(mode, Scope).unwrap();
        assert_eq!(zero.suffix_readout_weights(), Some([0.; 4]));
        assert_eq!(zero.role_logits(&v).unwrap(), warm.role_logits(&v).unwrap());
        let saved = zero.to_json().unwrap();
        assert!(saved.contains("artifact.v14"));
        assert!(rehydrate(&saved.replace("artifact.v14", "artifact.v13")).is_err());
        for bad in [65., f32::NAN, f32::INFINITY] {
            assert!(weighted(&zero, [bad; 4]).is_err());
        }
        assert!(zero.with_suffix_readout(mode, Scope).is_err());
        assert!(zero.propose_suffix_readout_step(&[&c, &c], 0.1).is_err());
        assert!(zero
            .propose_suffix_readout_step(&[&unsplit, &split], 0.1)
            .is_err());
        assert!(zero.propose_suffix_readout_step(&[], 0.1).is_err());
        assert!(zero.propose_suffix_readout_step(&[&c], f64::NAN).is_err());
        let u = zero.propose_suffix_readout_step(&[&c], 0.25).unwrap();
        let a = u.artifact.unwrap();
        let h = u.report;
        assert_eq!(h.active_cases, 1);
        assert!(
            h.trial_nll.unwrap() < h.before_nll
                && h.trial_distance > 0.
                && h.trial_distance <= 0.25
        );
        assert_eq!(h.deployed_id, a.artifact_id());
        assert_eq!(h.parent_id, zero.artifact_id());
        assert_eq!(h.preparation_ids, [c.preparation_id()]);
        assert!(a.role_distance_to(&zero).is_err());
        assert_eq!(
            a.without_suffix_readout().unwrap().to_json().unwrap(),
            warm.to_json().unwrap()
        );
        for i in 0..4 {
            let logp = |s: f32| {
                let mut w = [0.; 4];
                w[i] = s;
                let z = weighted(&zero, w).unwrap().role_logits(&v).unwrap();
                let m = f64::from(*z.iter().max_by(|a, b| a.total_cmp(b)).unwrap());
                f64::from(z[1])
                    - m
                    - z.iter()
                        .map(|&x| (f64::from(x) - m).exp())
                        .sum::<f64>()
                        .ln()
            };
            assert!(((logp(0.01) - logp(-0.01)) / 0.02 - h.logp_gradient[i]).abs() < 3e-5);
        }
        for view in [&v, &fork, &direct] {
            assert_eq!(a.role_logits(view).unwrap(), a.role_logits(&v).unwrap());
            assert_eq!(
                a.role_logits_after(view, 1).unwrap(),
                warm.role_logits_after(view, 1).unwrap()
            );
        }
        for tail in [&[2, 6, 1, 6][..], &[2, 4, 1, 6, 6], &[6, 4, 6, 1, 6]] {
            let off = prefix.bind_suffix(tail, route).unwrap();
            assert_eq!(
                a.role_logits(&off).unwrap(),
                warm.role_logits(&off).unwrap()
            );
            let u = a
                .propose_suffix_readout_step(&[&case(&off, 1)], 0.25)
                .unwrap();
            assert_eq!(u.report.active_cases, 0);
            assert_eq!(u.report.logp_gradient, [0.; 4]);
            assert!(u.artifact.is_none());
        }
    }
    let swapped = prefix.bind_suffix(&[2, 1, 6, 4, 6], route).unwrap();
    let delta = |v: &NativeCausalLmBoundRoleReadout, mode| {
        let a = weighted(
            &warm.with_suffix_readout(mode, Scope).unwrap(),
            [1., 0., 0., 0.],
        )
        .unwrap();
        a.role_logits(v)
            .unwrap()
            .iter()
            .zip(warm.role_logits(v).unwrap())
            .map(|(&x, y)| f64::from(x) - f64::from(y))
            .collect::<Vec<_>>()
    };
    let gap = |mode| {
        delta(&v, mode)
            .iter()
            .zip(delta(&swapped, mode))
            .map(|(a, b)| (a - b).abs())
            .fold(0., f64::max)
    };
    assert!(gap(IdRank) < 2e-6 && gap(Position) > 1e-4);
}
