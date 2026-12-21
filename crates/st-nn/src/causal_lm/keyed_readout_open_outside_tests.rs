use super::*;

#[test]
fn decoder_open_outside_vjp_matches_independent_endpoints_and_displacements() {
    let views = WIRES.map(|w| view(&w));
    let cs = std::array::from_fn::<_, 4, _>(|i| case(&views[i], GOLD[i]));
    let a = NativeCausalLmBoundRoleArtifact::from_readouts(
        &[&views[0]],
        &[0.125; 4],
        &[0.0625; 16],
        1.,
        CausalLmRoleSite::Residual,
    )
    .unwrap();
    let origin = a.artifact_id().to_owned();
    for policy in [OpenOutsidePressure::Hardest, OpenOutsidePressure::Uniform] {
        let objective = |a: &NativeCausalLmBoundRoleArtifact| {
            let mut binding = 0.;
            let mut full = 0.;
            let mut ext = 0.;
            let mut best = [0; 4];
            for (i, v) in views.iter().enumerate() {
                let row = a.role_logits(v).unwrap();
                let gold = f64::from(row[GOLD[i]]);
                binding += [1., -1., -1., 1.][i] * (f64::from(row[7]) - f64::from(row[3])) / 4.;
                full += row
                    .iter()
                    .map(|&z| (f64::from(z) - gold).exp())
                    .sum::<f64>()
                    .ln()
                    / 4.;
                let allowed = (0..row.len()).filter(|j| ![7, 3].contains(j));
                let peak = allowed
                    .clone()
                    .map(|j| row[j])
                    .fold(f32::NEG_INFINITY, f32::max);
                best[i] = allowed.clone().find(|&j| row[j] == peak).unwrap();
                let val = |z: f32| (f64::from(z) - gold).exp().ln_1p();
                ext += match policy {
                    OpenOutsidePressure::Hardest => val(peak),
                    OpenOutsidePressure::Uniform => {
                        allowed.map(|j| val(row[j])).sum::<f64>() / (row.len() - 2) as f64
                    }
                } / 4.;
            }
            (
                0.5 * full + 0.25 * (-binding).exp().ln_1p() + 0.25 * ext,
                best,
            )
        };
        let u = a
            .propose_crossed_first_outside_step(
                cs.each_ref(),
                &WIRES[0],
                0.25,
                policy,
                0.25,
                1. / 1024.,
            )
            .unwrap();
        let (expected, ids) = objective(&a);
        assert!((u.report.before.objective_loss - expected).abs() < 1e-6);
        assert_eq!(
            u.report
                .before
                .outside_rows
                .unwrap()
                .map(|r| r.strongest_id),
            ids
        );
        let fd: Vec<_> = (0..16)
            .map(|i| {
                let h = 1. / 512.;
                let mut w = a.role_parameters().to_vec();
                w[i] += h;
                let hi = objective(&probe_matrix(&a, &w)).0;
                w[i] -= 2. * h;
                (objective(&probe_matrix(&a, &w)).0 - hi) / f64::from(2. * h)
            })
            .collect();
        let n = fd.iter().map(|v| v * v).sum::<f64>().sqrt();
        assert!(n > 1e-5 && (n - u.report.descent_norm).abs() < 1e-4 + n * 0.015);
        let c = u.artifact.unwrap();
        let (trial, ids) = objective(&c);
        let s = u.report.trial.unwrap();
        assert!((trial - s.objective_loss).abs() < 1e-6 && trial < expected);
        assert_eq!(s.outside_rows.unwrap().map(|r| r.strongest_id), ids);
        let dot = fd
            .iter()
            .zip(a.role_parameters().iter().zip(c.role_parameters()))
            .map(|(g, (&x, &y))| g * f64::from(y - x))
            .sum::<f64>();
        assert!(dot / (n * u.report.trial_distance) > 0.995);
    }
    assert_eq!(a.artifact_id(), origin);
    for (m, w) in [
        (0.5, 0.51),
        (0., 0.),
        (-1., 0.5),
        (0., f64::NAN),
        (f64::NAN, 0.5),
    ] {
        assert!(a
            .propose_crossed_first_outside_step(
                cs.each_ref(),
                &WIRES[0],
                m,
                OpenOutsidePressure::Uniform,
                w,
                0.1
            )
            .is_err());
    }
}
