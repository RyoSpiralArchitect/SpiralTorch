use super::*;

#[test]
fn transition_matches_actual_rows_and_protects_the_prepared_snapshot() {
    use st_tensor::classification::TargetRivalRank;
    let v = view(&[2, 1, 7, 0, 3]);
    let x = v
        .prepare_continuation(
            &CausalLmBoundRoleContinuationPlan::from_json(
                br#"{"targets":[{"token_id":7,"foil_id":3},{"token_id":1}]}"#,
            )
            .unwrap(),
        )
        .unwrap();
    let make = |site, readout: &NativeCausalLmBoundRoleReadout| {
        NativeCausalLmBoundRoleArtifact::from_readouts(
            &[readout],
            &[0.25, -0.375, 0.125, 0.5],
            &[0.125, -0.125, 0.25, -0.0625].repeat(4),
            2.,
            site,
        )
        .unwrap()
    };
    let release = CausalLmBoundRoleRelease {
        hold_steps: 0,
        fade_steps: 2,
        final_scale: 0.25,
    };
    let a = original(&v);
    for site in [
        CausalLmRoleSite::History,
        CausalLmRoleSite::Residual,
        CausalLmRoleSite::Normalized,
    ] {
        let b = make(site, &v);
        let (origin, trial) = (a.to_json().unwrap(), b.to_json().unwrap());
        for (d, t) in [(1, 7), (2, 1)] {
            let p = x.decision_logits(&a, d, Some(release)).unwrap();
            let q = x.decision_logits(&b, d, Some(release)).unwrap();
            #[cfg(not(target_arch = "wasm32"))]
            decoder::work_counts::take();
            let r = x.compare_decision_rivals(&a, &b, d, Some(release)).unwrap();
            #[cfg(not(target_arch = "wasm32"))]
            assert_eq!(decoder::work_counts::take(), [0, 0, 2]);
            assert_eq!(
                (r.before, r.after),
                (
                    TargetRivalRank::from_logits(&p, t).unwrap(),
                    TargetRivalRank::from_logits(&q, t).unwrap()
                )
            );
            assert_eq!(
                (r.origin_rival_logit_after, r.trial_rival_logit_before),
                (
                    f64::from(q[r.before.strongest_rival_id]),
                    f64::from(p[r.after.strongest_rival_id])
                )
            );
            assert_eq!(
                (r.decision, r.role_scale, r.bound_ids),
                (d, [0.625, 0.25][d - 1], [7, 3])
            );
            assert_eq!(
                (
                    r.origin_artifact_id.as_str(),
                    r.trial_artifact_id.as_str(),
                    r.preparation_id.as_str()
                ),
                (a.artifact_id(), b.artifact_id(), x.preparation_id())
            );
            assert_eq!(r.fixed_rival_gain - r.takeover_cost, r.realized_gain);
        }
        assert_eq!(
            (a.to_json().unwrap(), b.to_json().unwrap()),
            (origin, trial)
        );
    }
    #[cfg(not(target_arch = "wasm32"))]
    decoder::work_counts::take();
    let same = x.compare_decision_rivals(&a, &a, 1, None).unwrap();
    assert_eq!(same.before, same.after);
    assert_eq!(
        (
            same.fixed_rival_gain,
            same.takeover_cost,
            same.realized_gain
        ),
        (0., 0., 0.)
    );
    #[cfg(not(target_arch = "wasm32"))]
    assert_eq!(decoder::work_counts::take(), [0, 0, 1]);
    let incompatible = make(
        CausalLmRoleSite::Residual,
        &view_on_route(&[2, 1, 7, 0, 3], [5, 2]),
    );
    #[cfg(not(target_arch = "wasm32"))]
    decoder::work_counts::take();
    for (b, d, s) in [
        (&a, 0, None),
        (&a, 3, None),
        (
            &a,
            1,
            Some(CausalLmBoundRoleRelease {
                fade_steps: 3,
                ..release
            }),
        ),
        (&incompatible, 1, None),
    ] {
        assert!(x.compare_decision_rivals(&a, b, d, s).is_err());
    }
    #[cfg(not(target_arch = "wasm32"))]
    assert_eq!(decoder::work_counts::take(), [0; 3]);
}
