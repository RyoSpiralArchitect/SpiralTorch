use super::*;
#[path = "keyed_readout_suffix_tap_tests.rs"]
mod suffix_taps;
#[path = "keyed_readout_source_tail_tests.rs"]
mod tail;
use sha2::{Digest, Sha256};

fn rehydrate(s: &str) -> CausalLmResult<NativeCausalLmBoundRoleArtifact> {
    NativeCausalLmBoundRoleArtifact::from_json(
        s.as_bytes(),
        &format!("sha256:{:x}", Sha256::digest(s.as_bytes())),
    )
}
fn set_gains(
    zero: &NativeCausalLmBoundRoleArtifact,
    g: [f32; 2],
) -> NativeCausalLmBoundRoleArtifact {
    let s = zero.to_json().unwrap();
    let b = serde_json::to_string(&g.map(f32::to_bits)).unwrap();
    let t = s.replace("\"gain_bits\":[0,0]", &format!("\"gain_bits\":{b}"));
    assert_ne!(s, t);
    rehydrate(&t).unwrap()
}
fn residual(v: &NativeCausalLmBoundRoleReadout) -> NativeCausalLmBoundRoleArtifact {
    let row = (0..16)
        .map(|i| ((i % 5) as f32 - 2.) / 8.)
        .collect::<Vec<_>>();
    NativeCausalLmBoundRoleArtifact::from_readouts(
        &[v],
        &[0.125; 4],
        &row,
        1.,
        CausalLmRoleSite::Residual,
    )
    .unwrap()
}
#[test]
fn shared_radius_vetoes_opposing_targets_and_matches_single_parent() {
    let v = view(&WIRES[0]);
    let warm = residual(&v);
    let zero = warm.with_source_plane().unwrap();
    let a = set_gains(&zero, [1.0, 0.75]);
    let b = a.with_source_plane_scale(0.25).unwrap();
    let z = zero.role_logits(&v).unwrap();
    let y = a.role_logits(&v).unwrap();
    let slopes = y
        .iter()
        .zip(z)
        .map(|(&j, k)| f64::from(j) - f64::from(k))
        .collect::<Vec<_>>();
    let mut ids = (0..slopes.len()).collect::<Vec<_>>();
    ids.sort_unstable_by(|&i, &j| slopes[i].total_cmp(&slopes[j]));
    let up = case(&v, *ids.last().unwrap());
    let down = case(&v, ids[0]);
    let ua = [&up];
    let db = [&down];
    let u = a.fit_source_plane_radius(&ua, 3., 0.125).unwrap();
    let single =
        NativeCausalLmBoundRoleArtifact::fit_source_radius_cohort(&[(&a, &ua)], 3., 0.125).unwrap();
    assert_eq!(single.report.proposed_scale, u.report.proposed_scale);
    assert_eq!(single.report.members[0].deployed_id, u.report.deployed_id);
    assert_eq!(single.artifacts.is_some(), u.artifact.is_some());
    let opposed = NativeCausalLmBoundRoleArtifact::fit_source_radius_cohort(
        &[(&a, &ua), (&b, &db)],
        3.,
        0.125,
    )
    .unwrap();
    assert!(opposed.report.mean_nll_gain > opposed.report.trial_penalty);
    assert!(opposed
        .report
        .members
        .iter()
        .any(|m| m.trial_nll > m.before_nll));
    assert_eq!(
        opposed.report.status,
        CausalLmPairedRoleCommonStatus::WouldRegress
    );
    assert_eq!(opposed.report.deployed_scale, 1.);
    let extra = case(&v, ids[1]);
    let unequal = NativeCausalLmBoundRoleArtifact::fit_source_radius_cohort(
        &[(&a, &ua), (&b, &[&down, &extra])],
        3.,
        0.125,
    )
    .unwrap()
    .report;
    let (g1, g2) = (
        unequal.members[0].derivative_at_one,
        unequal.members[1].derivative_at_one,
    );
    assert!((unequal.derivative_at_one - (g1 + g2) * 0.5).abs() < 1e-12);
    assert!((unequal.derivative_at_one - (g1 + 2. * g2) / 3.).abs() > 1e-8);
    assert!(
        opposed.artifacts.is_none()
            && opposed
                .report
                .members
                .iter()
                .all(|m| m.deployed_id == m.parent_id)
    );
    assert!(NativeCausalLmBoundRoleArtifact::fit_source_radius_cohort(
        &[(&a, &ua), (&a, &db)],
        3.,
        0.
    )
    .is_err());
    assert!(NativeCausalLmBoundRoleArtifact::fit_source_radius_cohort(&[], 3., 0.).is_err());
}
#[test]
fn fit_radius_uses_real_rows_preserves_parent_and_rejects_ambiguous_examples() {
    let views = WIRES.map(|w| view(&w));
    let cs = std::array::from_fn::<_, 4, _>(|i| case(&views[i], GOLD[i]));
    let warm = residual(&views[0]);
    let zero = warm.with_source_plane().unwrap();
    let parent = set_gains(&zero, [0.5, -0.375])
        .with_source_plane_scope(CausalLmSourcePlaneScope::CueAnchors)
        .unwrap();
    let original = parent.to_json().unwrap();
    let input = cs.each_ref();
    let u = parent.fit_source_plane_radius(&input, 4., 0.125).unwrap();
    let report = u.report;
    let direct = |a: &NativeCausalLmBoundRoleArtifact| {
        views
            .iter()
            .zip(GOLD)
            .map(|(v, t)| {
                let row = a.role_logits(v).unwrap();
                let peak = f64::from(row.iter().copied().fold(f32::NEG_INFINITY, f32::max));
                peak - f64::from(row[t])
                    + row
                        .iter()
                        .map(|&x| (f64::from(x) - peak).exp())
                        .sum::<f64>()
                        .ln()
            })
            .sum::<f64>()
            / 4.
    };
    assert_eq!(parent.to_json().unwrap(), original);
    assert!((report.before_nll - direct(&parent)).abs() < 1e-12);
    let trial = parent
        .with_source_plane_scale(report.proposed_scale)
        .unwrap();
    assert!((report.trial_nll - direct(&trial)).abs() < 1e-12);
    assert_eq!(
        u.artifact.is_some(),
        report.before_nll - report.trial_nll > report.trial_penalty
    );
    let deployed = u.artifact.as_ref().unwrap_or(&parent);
    assert_eq!(report.deployed_id, deployed.artifact_id());
    assert_eq!(
        deployed.without_source_plane().unwrap().artifact_id(),
        warm.artifact_id()
    );
    assert_eq!(deployed.source_plane_scope(), parent.source_plane_scope());
    assert!(zero.fit_source_plane_radius(&input, 4., 0.).is_err());
    assert!(parent.fit_source_plane_radius(&[], 4., 0.).is_err());
    assert!(parent
        .fit_source_plane_radius(&[input[0], input[0]], 4., 0.)
        .is_err());
    let foil = views[0]
        .prepare_continuation(&CausalLmBoundRoleContinuationPlan {
            targets: vec![CausalLmBoundRoleContinuationTarget {
                token_id: 7,
                foil_id: Some(3),
            }],
        })
        .unwrap();
    assert!(parent.fit_source_plane_radius(&[&foil], 4., 0.).is_err());
    for (cap, l2) in [
        (0.5, 1.),
        (65., 0.),
        (2., -1.),
        (f64::NAN, 0.),
        (2., f64::INFINITY),
    ] {
        assert!(parent.fit_source_plane_radius(&input, cap, l2).is_err());
    }
    let mut wire = WIRES[0];
    wire[0] = 6;
    let off = case(&view(&wire), 3);
    let u = parent.fit_source_plane_radius(&[&off], 4., 0.).unwrap();
    assert!(
        u.artifact.is_none() && u.report.derivative_at_one == 0. && u.report.deployed_scale == 1.
    );
}
#[test]
fn stored_residual_plane_is_added_after_normalization_only_on_first_decision() {
    let views = WIRES.map(|w| view(&w));
    let warm = residual(&views[0]);
    let flat = probe_matrix(&warm, &[0.; 16]);
    let zero = warm.with_source_plane().unwrap();
    assert!(zero.to_json().unwrap().contains("bound_role_artifact.v11"));
    assert!(rehydrate(
        &zero
            .to_json()
            .unwrap()
            .replace("artifact.v11", "artifact.v10")
    )
    .is_err());
    assert_eq!(
        warm.to_json().unwrap(),
        zero.without_source_plane().unwrap().to_json().unwrap()
    );
    let hist = NativeCausalLmBoundRoleArtifact::from_readouts(
        &[&views[0]],
        &[0.; 4],
        &[0.; 16],
        1.,
        CausalLmRoleSite::History,
    )
    .unwrap();
    assert!(hist.with_source_plane().is_err());
    let norm = original(&views[0]).with_source_plane().unwrap();
    assert!(norm.to_json().unwrap().contains("artifact.v10"));
    let trained = set_gains(&zero, [0.5, -0.375]);
    let other = set_gains(&flat.with_source_plane().unwrap(), [0.5, -0.375]);
    let common = trained
        .with_source_plane_policy(CausalLmSourcePlanePolicy::Common)
        .unwrap();
    let muted = trained
        .with_source_plane_policy(CausalLmSourcePlanePolicy::Muted)
        .unwrap();
    let mut changed = false;
    for v in &views {
        let z = warm.role_logits(v).unwrap();
        let z0 = flat.role_logits(v).unwrap();
        changed |= z != z0;
        assert_eq!(z, zero.role_logits(v).unwrap());
        assert_eq!(z, muted.role_logits(v).unwrap());
        let y = trained.role_logits(v).unwrap();
        let y0 = other.role_logits(v).unwrap();
        assert_ne!(y, z);
        // If the nonzero residual role accidentally moves to the other side of layer norm, this identity breaks.
        for i in 0..z.len() {
            assert!(((y[i] as f64 - z[i] as f64) - (y0[i] as f64 - z0[i] as f64)).abs() < 3e-5);
        }
        let c = common.role_logits(v).unwrap();
        assert!(((c[7] as f64 - c[3] as f64) - (z[7] as f64 - z[3] as f64)).abs() < 3e-5);
        assert_eq!(
            warm.role_logits_after(v, 1).unwrap(),
            trained.role_logits_after(v, 1).unwrap()
        );
    }
    assert!(changed);
}
#[test]
fn gain_turn_is_an_immutable_trainable_artifact_not_a_logit_patch() {
    let views = WIRES.map(|w| view(&w));
    let cases = std::array::from_fn::<_, 4, _>(|i| case(&views[i], GOLD[i]));
    for base in [residual(&views[0]), original(&views[0])] {
        assert!(base.source_plane_gains().is_none());
        assert!(base.with_source_plane_turn(0.).is_err());
        let zero = base.with_source_plane().unwrap();
        assert_eq!(
            zero.with_source_plane_turn(0.125).unwrap().artifact_id(),
            zero.artifact_id()
        );
        let start = set_gains(&zero, [0.5, -0.375]);
        let p = start.with_source_plane_turn(0.25).unwrap();
        assert_eq!(p.source_plane_gains(), Some([0.375, 0.5]));
        assert_eq!(
            p.with_source_plane_turn(-0.25).unwrap().artifact_id(),
            start.artifact_id()
        );
        assert_eq!(
            p.without_source_plane().unwrap().artifact_id(),
            base.artifact_id()
        );
        let copy = rehydrate(&p.to_json().unwrap()).unwrap();
        assert_eq!(
            copy.role_logits(&views[0]).unwrap(),
            p.role_logits(&views[0]).unwrap()
        );
        assert_ne!(
            p.role_logits(&views[0]).unwrap(),
            start.role_logits(&views[0]).unwrap()
        );
        assert_eq!(
            p.role_logits_after(&views[0], 1).unwrap(),
            base.role_logits_after(&views[0], 1).unwrap()
        );
        let check = p
            .propose_crossed_source_plane_step(
                cases.each_ref(),
                &WIRES[0],
                CausalLmCrossedPlaneFit::Full,
                0.,
            )
            .unwrap();
        assert_eq!(check.report.before.gains, [0.375, 0.5]);
        assert_eq!(check.report.before.artifact_id, p.artifact_id());
        assert!(p
            .with_source_plane_policy(CausalLmSourcePlanePolicy::Common)
            .unwrap()
            .with_source_plane_turn(0.)
            .is_err());
    }
}
#[test]
fn source_strength_and_cue_scope_are_orthogonal_and_durable() {
    use CausalLmSourcePlaneScope::{Continuous, CueAnchors};
    let on = view(&WIRES[0]);
    let opposite = view(&WIRES[1]);
    let mut other = WIRES[0];
    other[0] = 6;
    let off = view(&other);
    for warm in [residual(&on), original(&on)] {
        assert_eq!(warm.source_plane_scope(), None);
        assert!(warm.with_source_plane_scale(2.).is_err());
        let zero = warm.with_source_plane().unwrap();
        let a = set_gains(&zero, [0.5, -0.25]);
        assert_eq!(
            a.with_source_plane_scale(1.).unwrap().artifact_id(),
            a.artifact_id()
        );
        assert_eq!(
            a.with_source_plane_scale(0.).unwrap().artifact_id(),
            zero.artifact_id()
        );
        let strong = a.with_source_plane_scale(2.).unwrap();
        let scoped = strong.with_source_plane_scope(CueAnchors).unwrap();
        assert_eq!(scoped.source_plane_scope(), Some(CueAnchors));
        assert_eq!(
            scoped.artifact_id(),
            a.with_source_plane_scope(CueAnchors)
                .unwrap()
                .with_source_plane_scale(2.)
                .unwrap()
                .artifact_id()
        );
        assert_eq!(
            strong.artifact_id(),
            scoped
                .with_source_plane_scope(Continuous)
                .unwrap()
                .artifact_id()
        );
        assert_eq!(
            scoped.without_source_plane().unwrap().artifact_id(),
            warm.artifact_id()
        );
        let saved = scoped.to_json().unwrap();
        assert_eq!(
            rehydrate(&saved).unwrap().artifact_id(),
            scoped.artifact_id()
        );
        assert!(saved.contains("artifact.v12"));
        for legacy in ["artifact.v10", "artifact.v11"] {
            assert!(rehydrate(&saved.replace("artifact.v12", legacy)).is_err());
        }
        for v in [&on, &opposite] {
            assert_eq!(
                scoped.role_logits(v).unwrap(),
                strong.role_logits(v).unwrap()
            );
            assert_ne!(scoped.role_logits(v).unwrap(), warm.role_logits(v).unwrap());
        }
        assert_eq!(
            scoped.role_logits(&off).unwrap(),
            warm.role_logits(&off).unwrap()
        );
        assert_eq!(
            scoped.role_logits_after(&on, 1).unwrap(),
            warm.role_logits_after(&on, 1).unwrap()
        );
        let cp = scoped
            .greedy_generator(&on, 1, &[])
            .unwrap()
            .checkpoint_with_id()
            .unwrap();
        assert!(strong
            .prepare_generator_restore(&on, cp.0.as_bytes(), &cp.1)
            .is_err());
        for policy in [
            CausalLmSourcePlanePolicy::Common,
            CausalLmSourcePlanePolicy::Routed,
            CausalLmSourcePlanePolicy::Reversed,
        ] {
            let v = scoped.with_source_plane_policy(policy).unwrap();
            assert_eq!(v.source_plane_scope(), Some(CueAnchors));
            assert_eq!(
                v.role_logits(&off).unwrap(),
                warm.role_logits(&off).unwrap()
            );
            assert!(v.with_source_plane_scale(2.).is_err());
        }
        let c = case(&off, 6);
        let inactive = c
            .propose_source_plane_alternatives(&scoped, &[3, 6, 7], None, 0.125)
            .unwrap();
        for trial in inactive {
            assert!(trial.artifact.is_none());
            assert_eq!(trial.report.before.cue_anchor_matched, Some(false));
            assert_eq!(trial.report.logp_gradient, [0.; 2]);
            assert_eq!(
                trial.report.status,
                CausalLmPairedRoleCommonStatus::NoActiveGradient
            );
        }
        let c = case(&on, 7);
        let active = c
            .propose_source_plane_alternatives(&scoped, &[3, 7], None, 0.)
            .unwrap();
        let usual = c
            .propose_source_plane_alternatives(&strong, &[3, 7], None, 0.)
            .unwrap();
        for (v, w) in active.iter().zip(usual) {
            assert_eq!(v.report.before.cue_anchor_matched, Some(true));
            assert_eq!(w.report.before.cue_anchor_matched, None);
            assert_eq!(v.report.logp_gradient, w.report.logp_gradient);
        }
    }
}
#[test]
fn crossed_plane_factor_credit_matches_independent_gain_derivatives() {
    let views = WIRES.map(|w| view(&w));
    let cases = std::array::from_fn::<_, 4, _>(|i| case(&views[i], GOLD[i]));
    let warm = residual(&views[0]);
    let zero = warm.with_source_plane().unwrap();
    let start = [0.3125, -0.125];
    let a = set_gains(&zero, start);
    let objective = |gains| {
        let a = set_gains(&zero, gains);
        let mut sums = [0.; 3];
        for (i, v) in views.iter().enumerate() {
            let z = a.role_logits(v).unwrap();
            let peak = z.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
            let mass = z.iter().map(|&v| (v as f64 - peak).exp()).sum::<f64>().ln() + peak;
            let two = ((z[7] as f64 - peak).exp() + (z[3] as f64 - peak).exp()).ln() + peak;
            let y = z[GOLD[i]] as f64;
            for (s, x) in sums.iter_mut().zip([mass - y, mass - two, two - y]) {
                *s += x / 4.;
            }
        }
        sums
    };
    let check = a
        .propose_crossed_source_plane_step(
            cases.each_ref(),
            &WIRES[0],
            CausalLmCrossedPlaneFit::Factorized,
            1. / 256.,
        )
        .unwrap();
    let r = check.report;
    assert_eq!(r.direction, [r.credit[1][0], r.credit[2][1]]);
    let losses = objective(start);
    for (v, w) in losses.into_iter().zip([
        r.before.full_nll,
        r.before.membership_nll,
        r.before.conditional_nll,
    ]) {
        assert!((v - w).abs() < 1e-7);
    }
    for axis in 0..2 {
        let h = 1. / 128.;
        let mut plus = start;
        plus[axis] += h;
        let mut minus = start;
        minus[axis] -= h;
        let hi = objective(plus);
        let lo = objective(minus);
        for j in 0..3 {
            let fd = (lo[j] - hi[j]) / f64::from(2. * h);
            assert!((fd - r.credit[j][axis]).abs() < 1e-4 + 0.001 * fd.abs());
        }
    }
    assert!(r.credit[2][0].abs() < 2e-6);
    let c = check.artifact.unwrap();
    assert_eq!(
        c.without_source_plane().unwrap().to_json().unwrap(),
        warm.to_json().unwrap()
    );
    assert!(r.trial.as_ref().unwrap().full_nll < r.before.full_nll);
    for d in r.lane_shift_distances {
        assert!((d - r.trial_distance).abs() < 1e-7);
    }
    let full = a
        .propose_crossed_source_plane_step(
            cases.each_ref(),
            &WIRES[0],
            CausalLmCrossedPlaneFit::Full,
            0.,
        )
        .unwrap();
    assert_eq!(full.report.direction, full.report.credit[0]);
    assert!(full.artifact.is_none());
    let [w, x, y, z] = cases.each_ref();
    assert!(a
        .propose_crossed_source_plane_step(
            [w, y, x, z],
            &WIRES[0],
            CausalLmCrossedPlaneFit::Full,
            1.
        )
        .is_err());
    for invalid in [
        warm,
        a.with_source_plane_policy(CausalLmSourcePlanePolicy::Muted)
            .unwrap(),
    ] {
        assert!(invalid
            .propose_crossed_source_plane_step(
                cases.each_ref(),
                &WIRES[0],
                CausalLmCrossedPlaneFit::Full,
                1.
            )
            .is_err());
    }
}
