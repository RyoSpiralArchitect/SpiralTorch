// SPDX-License-Identifier: AGPL-3.0-or-later
use super::*;
use crate::geometry_artifact::AttentionValueRoute;
use crate::query_mixture::{bounded_spec, MetricPairPlan, ProjectedRouter};

const WINDOWS: [usize; 10] = [2, 4, 1, 8, 6, 1, 5, 2, 3, 7];
const CONTEXT: [usize; 8] = [2, 4, 1, 8, 1, 5, 2, 3];
const LABELS: [i64; 10] = [2, -100, 1, -100, 6, 1, -100, -100, 3, -100];
const TABLE: [f32; 4] = [0.2, -0.3, -0.25, 0.125];

fn route(table: [f32; 4], future: f32) -> ProjectedRouter {
    let spec = bounded_spec([2, 2, 4, 4, 2]).unwrap();
    let mut components = Vec::new();
    for row in 0..16 {
        for j in 0..4 {
            let score = if j > row % 4 {
                future
            } else {
                ((row * 13 + j * 7) % 17) as f32 * 0.25 - 2.
            };
            components.extend([score, -score]);
        }
    }
    let projection = (0..32).map(|i| ((i * 3) % 7) as f32 / 16.).collect();
    ProjectedRouter::new(spec, &components, projection, Some(table.to_vec())).unwrap()
}

#[test]
fn masked_lm_loss_reaches_shared_metric_parameters_across_batches() {
    let m = load()
        .with_key_lag(CausalLmKeyLag { layer: 0, lag: 1 })
        .unwrap();
    let mut inputs = [
        0., 0.5, -0.375, 0.625, -0.5, 0.25, 0.125, -0.75, 0., 0.5, -1.,
    ];
    let build = |p: &[f32]| {
        MetricPairPlan::new([2, 2, 4, 1], p[10])
            .unwrap()
            .project(&p[..8], &p[8..10], vec![0.; 32], Some(TABLE.to_vec()))
            .unwrap()
    };
    let loss = |r: &ProjectedRouter| {
        let logits = m.router(0, r).unwrap().logits(&CONTEXT, false).unwrap();
        let mut ce = 0.;
        for (row, id) in [(1, 1), (3, 6), (6, 3)] {
            let z = &logits.data()[row * 11..(row + 1) * 11];
            ce += z.iter().map(|&x| f64::from(x).exp()).sum::<f64>().ln() - f64::from(z[id]);
        }
        ce / 3.
    };
    let r = build(&inputs);
    let g = m
        .router(0, &r)
        .unwrap()
        .loss_gradients(&WINDOWS, Some(&LABELS))
        .unwrap()
        .gradients
        .metric_gradients()
        .unwrap();
    assert_eq!(g.coordinates()[7], 0.); // after the last selected label of batch 2
    for (i, &derivative) in g
        .coordinates()
        .iter()
        .chain(g.raw_gain())
        .chain([&g.curvature()])
        .enumerate()
    {
        let h = 1. / 256.;
        let mut probe = inputs;
        probe[i] += h;
        let plus = loss(&build(&probe));
        probe[i] -= 2. * h;
        let slope = (plus - loss(&build(&probe))) / (2. * f64::from(h));
        assert!(
            (f64::from(derivative) - slope).abs() < 2e-5 + 0.003 * slope.abs(),
            "parameter {i}: {slope} vs {derivative}"
        );
    }
    // ||g||^2 is about 1e-8 on this tiny decoder. A unit step predicts
    // less than one f32 ulp of improvement at CE ~2.39.
    let candidate = g.sgd(128., 128., 128.).unwrap();
    inputs[..8].copy_from_slice(&candidate.coordinates);
    inputs[8..10].copy_from_slice(&candidate.raw_gain);
    inputs[10] = candidate.curvature;
    let before = loss(&r);
    let after = loss(&build(&inputs));
    assert!(
        before - after >= 2. * f64::from(f32::EPSILON),
        "{before} -> {after}"
    );
}

#[test]
fn replay_matches_the_derivative_of_masked_lm_loss_at_both_blocks() {
    let mut cfg = config();
    cfg["scale_attn_weights"] = json!(false);
    cfg["scale_attn_by_inverse_layer_idx"] = json!(true);
    let base = NativeCausalLm::from_gpt2_json(
        &serde_json::to_vec(&cfg).unwrap(),
        &archive(&parameters()),
        Default::default(),
    )
    .unwrap();
    for layer in 0..2 {
        let m = base.with_key_lag(CausalLmKeyLag { layer, lag: 1 }).unwrap();
        let m = value_read_gate::placed(&m, AttentionValueRoute::Attention, 0.7);
        let mix = route(TABLE, 0.);
        let plan = m.router(layer, &mix).unwrap();
        let result = plan.loss_gradients(&WINDOWS, Some(&LABELS)).unwrap();
        assert_eq!(result.target_tokens, 3);
        // Independent readout: the two rows have different numbers of targets.
        let loss = |table| {
            let r = route(table, 0.);
            let logits = m
                .router(layer, &r)
                .unwrap()
                .logits(&CONTEXT, false)
                .unwrap();
            let mut nll = 0.;
            for (row, id) in [(1, 1), (3, 6), (6, 3)] {
                let z = &logits.data()[row * 11..(row + 1) * 11];
                nll += z.iter().map(|&x| f64::from(x).exp()).sum::<f64>().ln() - f64::from(z[id]);
            }
            nll / 3.
        };
        assert!((loss(TABLE) - f64::from(result.loss)).abs() < 5e-7);
        let gradient = result.gradients.sum_for_shared_logits().unwrap();
        assert!(gradient.iter().any(|g| g.abs() > 1e-5));
        for (i, &d) in gradient.iter().enumerate() {
            let (mut hi, mut lo) = (TABLE, TABLE);
            hi[i] += 0.01;
            lo[i] -= 0.01;
            let numeric = (loss(hi) - loss(lo)) / 0.02;
            assert!(
                (numeric - f64::from(d)).abs() < 6e-6 + numeric.abs() * 0.002,
                "layer {layer}, logit {i}: {numeric} vs {d}"
            );
        }
        let updated = result.gradients.sgd_shared_logits(1.).unwrap();
        assert!(loss(updated.try_into().unwrap()) < loss(TABLE));
        let changed = route(TABLE, 1000.);
        let unaffected = m
            .router(layer, &changed)
            .unwrap()
            .loss_gradients(&WINDOWS, Some(&LABELS))
            .unwrap();
        assert_eq!(unaffected.loss, result.loss);
        assert_eq!(
            unaffected.gradients.projection(),
            result.gradients.projection()
        );
        for row in 0..16 {
            for slot in (row % 4 + 1)..4 {
                let at = 2 * (4 * row + slot);
                assert_eq!(&result.gradients.components()[at..at + 2], &[0., 0.]);
            }
        }
    }
}

#[test]
fn no_route_leaks_into_subsequent_inference_or_earlier_prefixes() {
    let m = load();
    let original = m.logits(&CONTEXT, [2, 4], false).unwrap();
    let mix = route(TABLE, 0.);
    let plan = m.router(0, &mix).unwrap();
    let full = plan.logits(&CONTEXT, false).unwrap();
    let last = plan.logits(&CONTEXT, true).unwrap();
    assert_ne!(original.data(), full.data());
    assert_eq!(last.data(), full.gather_rows(&[3, 7]).unwrap().data());
    let mut changed = CONTEXT;
    changed[3] = 9;
    let after = plan.logits(&changed, false).unwrap();
    assert_eq!(&after.data()[..33], &full.data()[..33]);
    assert_eq!(&after.data()[44..], &full.data()[44..]);
    let zero = ProjectedRouter::new(
        bounded_spec([2, 2, 4, 4, 2]).unwrap(),
        &[0.; 128],
        vec![0.; 32],
        None,
    )
    .unwrap();
    let control = m.router(0, &zero).unwrap();
    assert_eq!(
        control.logits(&CONTEXT, false).unwrap().data(),
        original.data()
    );
    let train = control.loss_gradients(&WINDOWS, None).unwrap();
    assert_eq!(train.target_tokens, 8);
    assert_eq!(
        train.loss,
        m.next_token_loss_with_objective(&WINDOWS, [2, 5], None, Default::default())
            .unwrap()
    );
    assert_eq!(train.gradients.sum_for_shared_logits().unwrap(), [0.; 4]);
    assert_eq!(
        m.logits(&CONTEXT, [2, 4], false).unwrap().data(),
        original.data()
    );
}

#[test]
fn rejects_incompatible_routes_and_obeys_native_admission_limits() {
    let mut m = load();
    let mix = route(TABLE, 0.);
    assert!(m.router(2, &mix).is_err());
    for shape in [[2, 1, 4, 4, 2], [2, 2, 2, 4, 2], [1, 2, 9, 9, 2]] {
        let spec = bounded_spec(shape).unwrap();
        let bad = ProjectedRouter::new(
            spec,
            &vec![0.; spec.len()],
            vec![0.; spec.router_len()],
            None,
        )
        .unwrap();
        assert!(m.router(0, &bad).is_err());
    }
    let plan = m.router(0, &mix).unwrap();
    assert!(plan.logits(&WINDOWS, true).is_err());
    assert!(plan.loss_gradients(&CONTEXT, None).is_err());
    assert!(plan.loss_gradients(&WINDOWS, Some(&[-100; 10])).is_err());
    m.limits.max_training_checkpoint_elements = 63;
    let plan = m.router(1, &mix).unwrap();
    assert!(plan.loss_input_count(false).is_err());
    assert!(plan.loss_input_count(true).is_err());
    m.limits.max_training_checkpoint_elements = 64;
    assert_eq!(
        m.router(1, &mix).unwrap().loss_input_count(false).unwrap(),
        10
    );
    m.limits.max_logit_elements = 33;
    assert!(m.router(0, &mix).unwrap().loss_input_count(true).is_err());
    let plan = m.router(1, &mix).unwrap();
    assert!(plan.input_count(false).is_err());
    assert_eq!(plan.input_count(true).unwrap(), 8);
    assert!(plan.loss_input_count(false).is_err());
    assert_eq!(plan.loss_input_count(true).unwrap(), 10);
    assert!(plan.loss_gradients(&WINDOWS, Some(&[1; 10])).is_err());
    assert_eq!(
        plan.loss_gradients(&WINDOWS, Some(&LABELS))
            .unwrap()
            .target_tokens,
        3
    );
}
