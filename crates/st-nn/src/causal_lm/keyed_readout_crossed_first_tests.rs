use super::*;
#[path = "keyed_readout_factorized_source_tests.rs"]
mod factorized_source;
#[path = "keyed_readout_open_outside_tests.rs"]
mod outsiders;

const WIRES: [[usize; 6]; 4] = [
    [2, 1, 7, 0, 3, 4],
    [5, 1, 7, 0, 3, 4],
    [2, 1, 3, 0, 7, 4],
    [5, 1, 3, 0, 7, 4],
];
const GOLD: [usize; 4] = [7, 3, 3, 7];

fn case(
    v: &NativeCausalLmBoundRoleReadout,
    token_id: usize,
) -> NativeCausalLmPreparedBoundRoleContinuation {
    v.prepare_continuation(&CausalLmBoundRoleContinuationPlan {
        targets: vec![CausalLmBoundRoleContinuationTarget {
            token_id,
            foil_id: None,
        }],
    })
    .unwrap()
}

#[test]
fn decoder_crossed_step_matches_full_vocabulary_and_role_finite_differences() {
    let views = WIRES.map(|w| view(&w));
    let cases = std::array::from_fn::<_, 4, _>(|i| case(&views[i], GOLD[i]));
    let a = NativeCausalLmBoundRoleArtifact::from_readouts(
        &[&views[0]],
        &[0.125; 4],
        &[0.0625; 16],
        1.,
        CausalLmRoleSite::Residual,
    )
    .unwrap();
    let objective = |art: &NativeCausalLmBoundRoleArtifact, m: f64| {
        let mut nll = 0.;
        let mut binding = 0.;
        for (i, v) in views.iter().enumerate() {
            let row = art.role_logits(v).unwrap();
            let g = f64::from(row[GOLD[i]]);
            nll += row
                .iter()
                .map(|&z| (f64::from(z) - g).exp())
                .sum::<f64>()
                .ln()
                / 4.;
            binding += [1., -1., -1., 1.][i] * (f64::from(row[7]) - f64::from(row[3])) / 4.;
        }
        (1. - m) * nll + m * (-binding).exp().ln_1p()
    };
    for mix in [0., 0.5, 1.] {
        let u = a
            .propose_crossed_first_step(cases.each_ref(), &WIRES[0], mix, 1. / 1024.)
            .unwrap();
        assert!((u.report.before.objective_loss - objective(&a, mix)).abs() < 1e-12);
        let mut fd = Vec::new();
        for i in 0..16 {
            let h = 1. / 512.;
            let mut w = a.role_parameters().to_vec();
            w[i] += h;
            let hi = objective(&probe_matrix(&a, &w), mix);
            w[i] -= 2. * h;
            let lo = objective(&probe_matrix(&a, &w), mix);
            fd.push((lo - hi) / f64::from(2. * h));
        }
        let fd_norm = fd.iter().map(|x| x * x).sum::<f64>().sqrt();
        assert!(fd_norm > 1e-5);
        assert!(
            (fd_norm - u.report.descent_norm).abs() < 1e-4 + fd_norm * 0.015,
            "{fd_norm} {:?}",
            u.report
        );
        if let Some(dest) = u.artifact {
            let dot = fd
                .iter()
                .zip(dest.role_parameters().iter().zip(a.role_parameters()))
                .map(|(g, (&y, &x))| g * f64::from(y - x))
                .sum::<f64>();
            assert!(dot / (fd_norm * u.report.trial_distance) > 0.995);
            assert!((1. / 1024. * 0.9999..=1. / 1024.).contains(&u.report.trial_distance));
            assert!(objective(&dest, mix) < objective(&a, mix));
        } else {
            assert_ne!(mix, 0.);
        }
    }
}

#[test]
fn decoder_crossed_step_rejects_hidden_prompt_changes_order_targets_and_wrong_site() {
    let views = WIRES.map(|w| view(&w));
    let cases = std::array::from_fn::<_, 4, _>(|i| case(&views[i], GOLD[i]));
    let a = NativeCausalLmBoundRoleArtifact::from_readouts(
        &[&views[0]],
        &[0.; 4],
        &[0.; 16],
        1.,
        CausalLmRoleSite::Residual,
    )
    .unwrap();
    let run = |cs, p: &[usize], m| a.propose_crossed_first_step(cs, p, m, 0.);
    assert!(run(cases.each_ref(), &WIRES[0], 0.5)
        .unwrap()
        .artifact
        .is_none());
    assert!(run(cases.each_ref(), &WIRES[1], 0.).is_err());
    assert!(run(cases.each_ref(), &WIRES[0], f64::NAN).is_err());
    let [w, x, y, z] = cases.each_ref();
    assert!(run([w, y, x, z], &WIRES[0], 0.5).is_err());
    let bad = case(&view(&[5, 1, 3, 1, 7, 4]), GOLD[3]);
    assert!(run([w, x, y, &bad], &WIRES[0], 0.5).is_err());
    let bad = case(&views[1], GOLD[0]);
    assert!(run([w, &bad, y, z], &WIRES[0], 0.5).is_err());
    assert!(original(&views[0])
        .propose_crossed_first_step(cases.each_ref(), &WIRES[0], 0.5, 1.)
        .is_err());
}
