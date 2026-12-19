// SPDX-License-Identifier: AGPL-3.0-or-later
use super::*;

const ENERGY: [f32; 4] = [0.1, 1.3, -0.5, -0.8];
const SIGNED: [QueryScoreBasis; 5] = [
    QueryScoreBasis::SignedCosine,
    QueryScoreBasis::SignedTangent,
    QueryScoreBasis::SignedPoincare,
    QueryScoreBasis::OddPoincare,
    QueryScoreBasis::OddPoincarePast,
];

#[test]
fn score_keys_are_canonical_and_axis_is_checked_against_the_head() {
    let base = load().query_energy(cfg(0), ENERGY.to_vec()).unwrap();
    assert_eq!(base.score_basis(), QueryScoreBasis::Metric);
    for key in [
        "",
        "energy ",
        "SignedCosine",
        "axis:",
        "axis:00",
        "axis:+1",
        "axis:-1",
        "axis:4294967296",
    ] {
        assert!(key.parse::<QueryScoreBasis>().is_err());
    }
    assert!(base.with_score_basis("axis:2".parse().unwrap()).is_err());
    for key in [
        "metric",
        "axis:0",
        "energy",
        "signed_cosine",
        "signed_tangent",
        "signed_poincare",
        "odd_poincare",
        "odd_past",
    ] {
        let gate = base.with_score_basis(key.parse().unwrap()).unwrap();
        assert_eq!(gate.score_basis().key(), key);
        assert_eq!(gate.parameters(), base.parameters());
    }
}

#[test]
fn energy_reads_before_updating_and_rotates_with_the_frame() {
    let cfg = QueryGeometryConfig {
        decay: 0.25,
        raw_gain: 0.,
        ..cfg(0)
    };
    let m = load();
    let base = m.query_energy(cfg, vec![0., 1., 0., 1.]).unwrap();
    let read = |gate: &QueryGeometryRouter, q: &[f32]| {
        let mut pass = query_geometry::QueryPass::new(gate, [1, 3], None, false).unwrap();
        let out = pass.route(q).unwrap().to_vec();
        (out, pass.tape().unwrap().mixture().weights().to_vec())
    };
    // First head: u=(.6,0), (0,.6), (0,0); second head always zero.
    let q = [0.75, 0., 0., 0.75, 0., 0., 0., 0., 0., 0., 0., 0.];
    let rotated = [0.45, 0.6, -0.6, 0.45, 0., 0., 0., 0., 0., 0., 0., 0.];
    let radial = base.with_signed_source_energy();
    let (scores, weights) = read(&radial, &q);
    let p = |e: f32| 1. / (1. + (-e).exp());
    let (a, b) = (p(0.72), p(0.15 * 0.15 + 0.45 * 0.45));
    close(
        &weights,
        &[0.5, 0.5, a, 1. - a, b, 1. - b, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5],
    );
    let bias = |p: f32| (1. - 2. * p) * std::f32::consts::LN_2 * 0.36;
    close(
        &scores[..9],
        &[0., 0., 0., bias(a), bias(a), 0., bias(b), bias(b), 0.],
    );
    let signed = SIGNED.map(|basis| base.with_score_basis(basis).unwrap());
    for gate in [&base, &radial].into_iter().chain(&signed) {
        let (out, w) = read(gate, &q);
        let (after, wa) = read(gate, &rotated);
        close(&out, &after);
        close(&w, &wa);
    }
    let axis = radial.with_signed_source_axis(0).unwrap();
    assert!(!axis.uses_source_energy());
    assert_eq!(axis.with_signed_source_energy().source_axis(), None);
    assert_ne!(read(&axis, &q).0, read(&axis, &rotated).0);
    // Component slopes must rotate with the queries; unrotated slopes do not.
    let original = m.query_geometry(cfg, vec![0., 1., 0., 0., 0., 0.]).unwrap();
    let transported = m
        .query_geometry(cfg, vec![0., 0.6, 0.8, 0., 0., 0.])
        .unwrap();
    let (out, w) = read(&original, &q);
    let (other, wt) = read(&transported, &rotated);
    close(&out, &other);
    close(&w, &wt);
    assert_ne!(w, read(&original, &rotated).1);
}

#[test]
fn masked_energy_sgd_matches_ce_and_preserves_both_feature_choices() {
    let model = gradient_model();
    let ids = [2, 4, 1, 8, 6, 1, 5, 2, 3, 7];
    let labels = [-100, -100, 1, -100, 6, -100, -100, -100, 3, 7];
    for layer in 0..2 {
        for (source, basis) in [
            QueryScoreBasis::Metric,
            QueryScoreBasis::Axis(1),
            QueryScoreBasis::Energy,
        ]
        .into_iter()
        .chain(SIGNED)
        .enumerate()
        {
            let build = |p: &[f32]| {
                let gate = model.query_energy(cfg(layer), p.to_vec()).unwrap();
                gate.with_score_basis(basis).unwrap()
            };
            let objective = |p: &[f32]| {
                let read = build(p)
                    .forward(&[2, 4, 1, 8, 1, 5, 2, 3], [2, 4], false)
                    .unwrap();
                let mut total = 0.;
                for (row, target) in [(1, 1), (3, 6), (6, 3), (7, 7)] {
                    let z = &read.logits.data()[row * 11..row * 11 + 11];
                    total += z.iter().map(|&v| f64::from(v).exp()).sum::<f64>().ln()
                        - f64::from(z[target]);
                }
                total / 4.
            };
            let loss = build(&ENERGY)
                .loss_gradients(&ids, [2, 5], Some(&labels))
                .unwrap();
            assert_eq!((loss.target_tokens, loss.gradients().len()), (4, 4));
            assert!((objective(&ENERGY) - f64::from(loss.loss)).abs() < 5e-7);
            let update = loss.sgd(0.25).unwrap();
            let offsets = loss.sgd_intercepts(0.25).unwrap();
            assert!(loss
                .gradients()
                .iter()
                .skip(1)
                .step_by(2)
                .any(|g| g.abs() > 1e-5));
            for (i, &grad) in loss.gradients().iter().enumerate() {
                let (mut a, mut b) = (ENERGY, ENERGY);
                a[i] += 0.01;
                b[i] -= 0.01;
                let numeric = (objective(&a) - objective(&b)) / 0.02;
                assert!(
                    (numeric - f64::from(grad)).abs() < 4e-6 + numeric.abs() * 0.002,
                    "layer={layer} source={source} i={i}: {grad} vs {numeric}"
                );
                let value = ENERGY[i] - 0.25 * grad;
                assert_eq!(update.parameters()[i], value);
                assert_eq!(
                    offsets.parameters()[i],
                    if i % 2 == 0 { value } else { ENERGY[i] }
                );
            }
            for gate in [update, offsets] {
                assert_eq!(gate.score_basis(), basis);
                assert!(gate.uses_innovation_energy());
                assert_eq!(gate.uses_source_energy(), source == 2);
                assert_eq!(gate.source_axis(), (source == 1).then_some(1));
            }
        }
    }
}

#[test]
fn compact_gate_and_radial_cache_have_exact_budgets_and_frozen_forks() {
    let model = load();
    assert_eq!(model.query_energy_parameter_count(cfg(0)).unwrap(), 4);
    assert!(model.query_energy_parameter_count(cfg(2)).is_err());
    assert!(model.query_energy(cfg(0), vec![f32::NAN; 4]).is_err());
    assert!(model.query_energy(cfg(0), vec![0.; 6]).is_err());
    let energy = model.query_energy(cfg(1), ENERGY.to_vec()).unwrap();
    let linear = model.query_geometry(cfg(1), PARAMS.to_vec()).unwrap();
    // 16 KV per token. Fixed state: mean 4, probs 4, config 4, parameters
    // 4 or 6, plus one word each for energy gate and signed source.
    for (gate, per_step, fixed) in [
        (energy.clone(), 20, 17),
        (energy.with_signed_source_energy(), 18, 18),
        (energy.with_signed_source_axis(1).unwrap(), 18, 18),
        (linear.with_signed_source_energy(), 18, 19),
    ]
    .into_iter()
    .chain(SIGNED.map(|basis| (energy.with_score_basis(basis).unwrap(), 20, 18)))
    {
        let n = IDS.len();
        let capacity = n * per_step + fixed;
        assert!(gate.prefill(IDS.to_vec(), capacity - 1).is_err());
        let reference = gate.forward(&IDS, [1, n], true).unwrap();
        for split in 1..n {
            let prefix = IDS[..split].to_vec();
            let tight = gate.prefill(prefix.clone(), capacity - 1).unwrap();
            assert!(tight.with_suffix(&IDS[split..]).is_err());
            let root = gate.prefill(prefix, capacity).unwrap();
            let tail = root.with_suffix(&IDS[split..]).unwrap();
            assert_eq!(tail.cache_values(), capacity);
            close(tail.logit_values(), reference.logits.data());
            close(
                tail.last_weights(),
                &[&reference.weights[10..12], &reference.weights[22..]].concat(),
            );
            assert_eq!(root.token_ids(), &IDS[..split]);
            assert_eq!(root.cache_values(), split * per_step + fixed);
        }
    }
}
