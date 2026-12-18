// SPDX-License-Identifier: AGPL-3.0-or-later
use super::*;

const CONTEXT: [usize; 8] = [2, 4, 1, 8, 1, 5, 2, 3];
const TOKEN: [f32; 8] = [0.125, -2., 3., 1., -0.5, -1., 2., -0.625];
const GATE: [f32; 6] = [0.25, 2., -3., -0.125, -1.5, 2.5];
const ENERGY: [f32; 4] = [0.25, 2., -0.125, -1.5];

fn factors(m: &NativeCausalLm, p: &[f32]) -> (MetricEncoder, MetricEncoder) {
    let a = bind(m, &p[..13]).with_chart_source(CausalEmbeddingSource::Position);
    let b = m
        .metric_encoder(
            MetricEncoderConfig {
                layer: 0,
                dimension: 1,
                curvature: p[20],
                radius: 0.9375,
            },
            p[13..18].to_vec(),
            p[18..20].to_vec(),
        )
        .unwrap()
        .with_chart_source(CausalEmbeddingSource::Token);
    let cfg = QueryGeometryConfig {
        layer: 0,
        curvature: -1.,
        radius: 0.9,
        raw_gain: 0.,
        decay: 0.5,
    };
    let params = p[21..].to_vec();
    let policy = if params.len() == 4 {
        m.query_energy(cfg, params)
    } else {
        m.query_geometry(cfg, params)
    }
    .unwrap();
    (a.with_query_policy(&policy).unwrap(), b)
}

fn nll(pair: &MetricProduct) -> f64 {
    let z = pair.forward(&CONTEXT, [2, 4], false).unwrap().logits;
    let mut ce = 0.;
    for (row, target) in [(1, 1), (3, 6), (6, 3)] {
        let v = &z.data()[row * 11..(row + 1) * 11];
        ce += v.iter().map(|&x| f64::from(x).exp()).sum::<f64>().ln() - f64::from(v[target]);
    }
    ce / 3.
}

#[test]
fn product_metric_switches_do_not_replace_the_chart_or_the_standalone_read() {
    use ProductMetric::*;
    let m = load();
    let (a, b) = factors(&m, &[&PARAMS[..], &TOKEN, &GATE].concat());
    assert_eq!(a.product_metric(), Poincare);
    for mode in [Poincare, FisherRao, ComplexProjective] {
        assert_eq!(mode.key().parse::<ProductMetric>().unwrap(), mode);
        assert!(mode.key().len() <= ProductMetric::MAX_KEY_BYTES);
    }
    for key in ["fisher", "Fisher_Rao", "fisher_rao ", "", "poincare\0"] {
        assert!(key.parse::<ProductMetric>().is_err());
    }
    assert!(b.with_product_metric(FisherRao).is_err());
    assert!(b.with_product_metric(ComplexProjective).is_err());
    let f = a.with_product_metric(FisherRao).unwrap();
    assert_eq!(
        a.coordinates(&CONTEXT, [2, 4]).unwrap(),
        f.coordinates(&CONTEXT, [2, 4]).unwrap()
    );
    assert_eq!(
        a.logits(&CONTEXT, [2, 4], false).unwrap().data(),
        f.logits(&CONTEXT, [2, 4], false).unwrap().data()
    );
    let read = |left: &MetricEncoder| {
        left.product(&b)
            .unwrap()
            .forward(&CONTEXT, [2, 4], false)
            .unwrap()
    };
    let default = read(&a);
    let fisher = read(&f);
    assert_eq!(default.weights, fisher.weights);
    assert_ne!(default.logits.data(), fisher.logits.data());
    let projective = read(&a.with_product_metric(ComplexProjective).unwrap());
    assert_eq!(default.weights, projective.weights);
    assert_ne!(default.logits.data(), projective.logits.data());
    assert_ne!(fisher.logits.data(), projective.logits.data());
    assert_eq!(
        default.logits.data(),
        read(&f.with_product_metric(Poincare).unwrap())
            .logits
            .data()
    );
    // A wide chart fits for inference but not for the quadratic pullback.
    let wide = m
        .metric_encoder(
            MetricEncoderConfig {
                dimension: 1024,
                ..a.config()
            },
            vec![0.; 5120],
            vec![0.; 2],
        )
        .unwrap();
    let dense = a
        .product(&wide.with_product_metric(FisherRao).unwrap())
        .unwrap();
    assert!(dense.input_count([2, 4], true).is_ok());
    assert!(dense.loss_input_count([2, 5], true).is_err());
    let wedges = a
        .product(&wide.with_product_metric(ComplexProjective).unwrap())
        .unwrap();
    assert!(wedges.input_count([2, 4], true).is_err());
    assert!(wedges.loss_input_count([2, 5], true).is_err());
    assert!(wedges.input_count([1, 1], true).is_ok());
    assert!(a
        .product(&wide)
        .unwrap()
        .loss_input_count([2, 5], true)
        .is_ok());
}

fn complex_fixture() -> (NativeCausalLm, MetricEncoder, Vec<f32>) {
    let mut weights = parameters();
    // Increase value contrast before attention, not the final logit scale.
    let qkv = &mut weights.get_mut("h.0.attn.c_attn.weight").unwrap().1;
    assert_eq!(qkv.len(), 4 * 12);
    for row in qkv.chunks_mut(12) {
        for value in &mut row[8..] {
            *value *= 8.;
        }
    }
    let m = NativeCausalLm::from_gpt2_json(
        &serde_json::to_vec(&config()).unwrap(),
        &archive(&weights),
        Default::default(),
    )
    .unwrap()
    .with_key_lag(CausalLmKeyLag { layer: 0, lag: 1 })
    .unwrap();
    let (a, _) = factors(&m, &[&PARAMS[..], &TOKEN, &GATE].concat());
    let p = [
        &PARAMS[..10],
        &[0.5, 1., -2., 2., -1., 0.125, -2., 3., 1., -0.5],
        &[8., 8., -1.25],
    ]
    .concat();
    (m, a, p)
}

fn complex_factor(m: &NativeCausalLm, a: &MetricEncoder, p: &[f32]) -> MetricEncoder {
    m.metric_encoder(
        MetricEncoderConfig {
            dimension: 4,
            curvature: p[22],
            ..a.config()
        },
        p[..20].to_vec(),
        p[20..22].to_vec(),
    )
    .unwrap()
    .with_product_metric(ProductMetric::ComplexProjective)
    .unwrap()
}

#[test]
fn two_complex_components_backpropagate_through_the_bounded_map() {
    let (m, a, p) = complex_fixture();
    let build = |p: &[f32]| a.product(&complex_factor(&m, &a, p)).unwrap();
    let pair = build(&p);
    let (_, b) = pair.loss_gradients(&IDS, [2, 5], Some(&LABELS)).unwrap();
    assert!((nll(&pair) - f64::from(b.loss)).abs() < 5e-7);
    let mut grad = b.gradients().to_vec();
    grad.extend_from_slice(b.raw_gain_gradients());
    grad.push(b.curvature_gradient());
    assert_eq!(grad.len(), p.len());
    for (axis, row) in grad[..20].chunks(5).enumerate() {
        assert!(
            row.iter().any(|g| g.abs() > 1e-6),
            "silent chart axis {axis}: {row:?}"
        );
    }
    for (i, &v) in grad.iter().enumerate() {
        let mut probe = p.clone();
        let h = 1. / 64.;
        probe[i] += h;
        let plus = nll(&build(&probe));
        probe[i] -= 2. * h;
        let slope = (plus - nll(&build(&probe))) / (2. * f64::from(h));
        assert!(
            (slope - f64::from(v)).abs() < 1.5e-6 + 0.006 * slope.abs(),
            "complex chart {i}: {slope} vs {v}"
        );
    }
}

#[test]
fn plane_probe_uses_the_masked_training_loss_without_backward() {
    let (m, base, p) = complex_fixture();
    let right = complex_factor(&m, &base, &p)
        .with_masked_chart_tokens(vec![8])
        .unwrap();
    let gate = base.without_query_policy();
    let policy = m
        .query_geometry(
            QueryGeometryConfig {
                layer: 0,
                curvature: -1.,
                radius: 0.9,
                raw_gain: 0.,
                decay: 0.5,
            },
            GATE.to_vec(),
        )
        .unwrap();
    for factor in [0, 1] {
        let (a, b) = if factor == 1 {
            (base.clone(), right.clone())
        } else {
            (right.with_query_policy(&policy).unwrap(), gate.clone())
        };
        let pair = a.product(&b).unwrap();
        let source = if factor == 0 { &a } else { &b };
        for labels in [None, Some(&LABELS[..])] {
            #[cfg(not(target_arch = "wasm32"))]
            decoder::work_counts::take();
            let probe = pair
                .probe_projective_plane(&IDS, [2, 5], labels, factor, [1, 3], 0.25)
                .unwrap();
            #[cfg(not(target_arch = "wasm32"))]
            {
                let [forward, replay, _] = decoder::work_counts::take();
                assert_eq!((forward, replay), (6, 0));
            }
            assert_eq!(probe.target_tokens, if labels.is_some() { 3 } else { 8 });
            for (angle, loss) in [-0.25, 0., 0.25].into_iter().zip(probe.losses) {
                let e = source.rotated_projective_plane(1, 3, angle).unwrap();
                let trial = if factor == 0 {
                    e.product(&b)
                } else {
                    a.product(&e)
                }
                .unwrap();
                assert_eq!(
                    trial.loss_gradients(&IDS, [2, 5], labels).unwrap().0.loss,
                    loss
                );
            }
            let reverse = pair
                .probe_projective_plane(&IDS, [2, 5], labels, factor, [3, 1], 0.25)
                .unwrap();
            assert_eq!(
                probe.losses,
                [reverse.losses[2], reverse.losses[1], reverse.losses[0]]
            );
            assert_eq!(probe.angle, -reverse.angle);
            assert_eq!(probe.encoder.parameters(), reverse.encoder.parameters());
            assert_eq!(
                probe.encoder.policy_parameters(),
                source.policy_parameters()
            );
            assert_eq!(
                probe.encoder.masked_chart_tokens(),
                source.masked_chart_tokens()
            );
        }
    }
}

#[test]
fn adaptive_plane_uses_one_objective_and_reuses_the_center() {
    let (m, base, p) = complex_fixture();
    let policy = m
        .query_geometry(
            QueryGeometryConfig {
                layer: 0,
                curvature: -1.,
                radius: 0.9,
                raw_gain: 0.,
                decay: 0.5,
            },
            GATE.to_vec(),
        )
        .unwrap();
    let mut silent = p.clone();
    silent[..20].fill(0.);
    let mut real = p.clone();
    real[5..10].fill(0.);
    real[15..20].fill(0.);
    let mut paired = real.clone();
    paired[5..15].rotate_left(5);
    let mut seen = [false; 2];
    for params in [&p, &silent, &real, &paired] {
        let chart = complex_factor(&m, &base, params);
        for factor in [0, 1] {
            let (left, right) = if factor == 1 {
                (base.clone(), chart.clone())
            } else {
                (
                    chart.with_query_policy(&policy).unwrap(),
                    base.without_query_policy(),
                )
            };
            let pair = left.product(&right).unwrap();
            let radius = std::f64::consts::FRAC_PI_4;
            let labels = Some(&LABELS[..]);
            let ordinary = pair.loss_gradients(&IDS, [2, 5], labels).unwrap();
            let part = if factor == 0 {
                &ordinary.0
            } else {
                &ordinary.1
            };
            let projected = f64::from(part.projective_plane_gradient(1, 2).unwrap()).abs() * radius;
            let guard = 8. * f64::from(f32::EPSILON) * f64::from(part.loss).max(1.);
            #[cfg(not(target_arch = "wasm32"))]
            decoder::work_counts::take();
            let (a, b, probe) = pair
                .adaptive_projective_gradients(&IDS, [2, 5], labels, factor, [1, 2], radius)
                .unwrap();
            assert_eq!(probe.is_some(), projected <= guard);
            let moved = probe.as_ref().is_some_and(|x| x.angle != 0.);
            if !moved {
                seen[usize::from(probe.is_some())] = true;
            }
            #[cfg(not(target_arch = "wasm32"))]
            {
                let [forward, replay, _] = decoder::work_counts::take();
                let passes = 1 + usize::from(moved);
                assert_eq!(forward, 2 * passes + 4 * usize::from(probe.is_some()));
                assert_eq!(replay, 2 * passes);
            }
            let expected = if let Some(trial) = probe {
                let manual = pair
                    .probe_projective_plane(&IDS, [2, 5], labels, factor, [1, 2], radius)
                    .unwrap();
                assert_eq!(trial.losses, manual.losses);
                assert_eq!(trial.angle, manual.angle);
                let next = if factor == 0 {
                    manual.encoder.product(&right)
                } else {
                    left.product(&manual.encoder)
                }
                .unwrap();
                next.loss_gradients(&IDS, [2, 5], labels).unwrap()
            } else {
                ordinary
            };
            for (got, want) in [(a, expected.0), (b, expected.1)] {
                assert_eq!(got.loss, want.loss);
                assert_eq!(got.target_tokens, 3);
                assert_eq!(got.gradients(), want.gradients());
                assert_eq!(got.policy_gradients(), want.policy_gradients());
                assert_eq!(
                    got.sgd(0., 0., 0.).unwrap().parameters(),
                    want.sgd(0., 0., 0.).unwrap().parameters()
                );
            }
        }
    }
    assert_eq!(seen, [true; 2], "must exercise both skipping and rejection");
}

fn turn_fixture(
    value_scale: f32,
) -> (NativeCausalLm, MetricEncoder, Vec<f32>, QueryGeometryRouter) {
    turn_at(value_scale, 0)
}

fn turn_at(
    value_scale: f32,
    layer: usize,
) -> (NativeCausalLm, MetricEncoder, Vec<f32>, QueryGeometryRouter) {
    // Token 0 alone contributes a value, token 1 requests it. With zero
    // imaginary rows, rotating either way increases their chord overlap.
    let mut weights = parameters();
    for (name, (_, w)) in &mut weights {
        if !name.contains("ln_") || !name.ends_with("weight") {
            w.fill(0.);
        }
    }
    weights.get_mut("wte.weight").unwrap().1[..8]
        .copy_from_slice(&[1., -1., 0., 0., 0., 0., 1., -1.]);
    for block in 0..=layer {
        let scale = if block == layer { value_scale } else { 0.125 };
        for i in 0..2 {
            weights
                .get_mut(&format!("h.{block}.attn.c_attn.weight"))
                .unwrap()
                .1[12 * i + 8 + i] = scale;
            weights
                .get_mut(&format!("h.{block}.attn.c_proj.weight"))
                .unwrap()
                .1[4 * i + i] = 1.;
        }
    }
    let m = NativeCausalLm::from_gpt2_json(
        &serde_json::to_vec(&config()).unwrap(),
        &archive(&weights),
        Default::default(),
    )
    .unwrap();
    let mut p = vec![0.; 20];
    p[3] = 1.;
    p[11] = 1.;
    p.extend_from_slice(&[8., 8., -1.]);
    let neutral = m
        .metric_encoder(
            MetricEncoderConfig {
                layer,
                dimension: 2,
                curvature: -1.,
                radius: 0.875,
            },
            vec![0.; 10],
            vec![0.; 2],
        )
        .unwrap();
    let gate = m
        .query_geometry(
            QueryGeometryConfig {
                layer,
                curvature: -1.,
                radius: 0.9,
                raw_gain: 0.,
                decay: 0.5,
            },
            vec![0.; 6],
        )
        .unwrap();
    (m, neutral, p, gate)
}

#[test]
#[cfg(not(target_arch = "wasm32"))]
fn tangent_reuses_only_the_prefix_and_fixed_column_not_its_gradient() {
    use ProductMetric::*;
    let (m, neutral, p, gate) = turn_at(1., 1);
    let ids = [0, 1, 0, 0, 1, 2];
    let labels = Some(&[-100, -100, 0, -100, 1, -100][..]);
    let moving = complex_factor(&m, &neutral, &p)
        .rotated_projective_plane(1, 2, 0.25)
        .unwrap();
    let fixed = m
        .metric_encoder(
            neutral.config(),
            vec![0., 0.3, 0., 0., 0., 0., -0.1, 0., 0., 0.],
            vec![0.; 2],
        )
        .unwrap()
        .with_chart_source(CausalEmbeddingSource::Token)
        .with_masked_chart_tokens(vec![1])
        .unwrap();
    for metric in [Poincare, FisherRao, ComplexProjective] {
        let fixed = fixed.with_product_metric(metric).unwrap();
        for side in [0, 1] {
            let build = |e: &MetricEncoder| {
                let (l, r) = if side == 0 { (e, &fixed) } else { (&fixed, e) };
                l.with_query_policy(&gate).unwrap().product(r).unwrap()
            };
            let pair = build(&moving);
            let origin = pair.loss_gradients(&ids, [2, 3], labels).unwrap();
            decoder::work_counts::take();
            MetricEncoder::take_training_columns();
            let (a, b, step) = pair
                .search_projective_tangent(&ids, [2, 3], labels, side, 0.5)
                .unwrap();
            assert_ne!(step.selected, 0);
            let n = step.forward_passes();
            let mut columns = [1; 2];
            columns[side] = n;
            assert_eq!(MetricEncoder::take_training_columns(), columns);
            // One real prefix, n routed blocks, two routed backward replays.
            assert_eq!(decoder::work_counts::take(), [1 + n, 2, n]);
            let (fresh_a, fresh_b) = build(&step.encoder)
                .loss_gradients(&ids, [2, 3], labels)
                .unwrap();
            let old = if side == 0 { &origin.1 } else { &origin.0 };
            let new = if side == 0 { &b } else { &a };
            assert_ne!(new.gradients(), old.gradients(), "{metric:?}, side {side}");
            for (got, fresh) in [(a, fresh_a), (b, fresh_b)] {
                assert_eq!(got.loss, fresh.loss);
                assert_eq!(got.target_tokens, 2);
                assert_eq!(got.gradients(), fresh.gradients());
                assert_eq!(got.policy_gradients(), fresh.policy_gradients());
                assert_eq!(got.raw_gain_gradients(), fresh.raw_gain_gradients());
                assert_eq!(got.curvature_gradient(), fresh.curvature_gradient());
            }
        }
    }
}

#[test]
fn tangent_rebuilds_an_earlier_winner_but_never_backpropagates_a_rejected_trial() {
    let ids = [0, 1, 0];
    for (scale, start, label, radius, winner, forwards, backwards) in [
        // The quadratic predicts an interior improvement, but the boundary wins.
        (4., 0.8, 2, 0.75, 1, 4, 2),
        // Nonzero derivative, uphill boundary, unresolved interior prediction.
        (1., std::f64::consts::FRAC_PI_2 - 0.0007, 0, 0.5, 0, 2, 1),
    ] {
        let (m, neutral, p, gate) = turn_fixture(scale);
        let left = neutral.with_query_policy(&gate).unwrap();
        let right = complex_factor(&m, &neutral, &p)
            .rotated_projective_plane(1, 2, start)
            .unwrap();
        let pair = left.product(&right).unwrap();
        let labels = [-100, -100, label];
        #[cfg(not(target_arch = "wasm32"))]
        MetricEncoder::take_training_columns();
        #[cfg(not(target_arch = "wasm32"))]
        decoder::work_counts::take();
        let (a, b, step) = pair
            .search_projective_tangent(&ids, [1, 3], Some(&labels), 1, radius)
            .unwrap();
        #[cfg(not(target_arch = "wasm32"))]
        assert_eq!(
            decoder::work_counts::take(),
            [2 * forwards, 2 * backwards, forwards]
        );
        #[cfg(not(target_arch = "wasm32"))]
        assert_eq!(MetricEncoder::take_training_columns(), [1, forwards]);
        assert_eq!(
            (step.forward_passes(), step.backward_passes()),
            (forwards, backwards)
        );
        assert_eq!(step.selected, winner);
        assert_eq!(step.losses.len(), if winner == 0 { 2 } else { 3 });
        if winner == 0 {
            assert!(step.losses[1] > step.losses[0]);
            assert_eq!(step.encoder.parameters(), right.parameters());
        } else {
            assert!(step.losses[1] < step.losses[2]);
            let (_, original) = pair.loss_gradients(&ids, [1, 3], Some(&labels)).unwrap();
            let edge = original.sgd_projective_tangent(256., radius).unwrap();
            assert_eq!(step.encoder.parameters(), edge.parameters());
        }
        let fresh = left.product(&step.encoder).unwrap();
        let logits = fresh.forward(&ids[..2], [1, 2], true).unwrap().logits;
        let ce = logits
            .cross_entropy_with_logits(&[label], CausalLmObjective::default().kernel_config())
            .unwrap()
            .data()[0];
        assert_eq!(ce, step.losses[winner]);
        let (x, y) = fresh.loss_gradients(&ids, [1, 3], Some(&labels)).unwrap();
        assert_eq!(a.policy_gradients(), x.policy_gradients());
        for (got, expected) in [(a, x), (b, y)] {
            assert_eq!(got.loss, expected.loss);
            assert_eq!(got.gradients(), expected.gradients());
            assert_eq!(got.raw_gain_gradients(), expected.raw_gain_gradients());
            assert_eq!(got.curvature_gradient(), expected.curvature_gradient());
        }
    }
}

#[test]
fn adaptive_turn_refreshes_both_chart_and_gate_gradients() {
    let (m, neutral, p, gate) = turn_fixture(1.);
    let chart = complex_factor(&m, &neutral, &p);
    let ids = [0, 1, 0];
    let labels = Some(&[-100, -100, 0][..]);
    for factor in [0, 1] {
        let build = |e: &MetricEncoder| {
            if factor == 1 {
                neutral
                    .with_query_policy(&gate)
                    .unwrap()
                    .product(e)
                    .unwrap()
            } else {
                e.with_query_policy(&gate)
                    .unwrap()
                    .product(&neutral)
                    .unwrap()
            }
        };
        let pair = build(&chart);
        let old = pair.loss_gradients(&ids, [1, 3], labels).unwrap();
        #[cfg(not(target_arch = "wasm32"))]
        decoder::work_counts::take();
        let (_, _, stationary) = pair
            .search_projective_tangent(&ids, [1, 3], labels, factor, 0.5)
            .unwrap();
        #[cfg(not(target_arch = "wasm32"))]
        assert_eq!(decoder::work_counts::take(), [2, 2, 1]);
        assert_eq!(
            (stationary.forward_passes(), stationary.backward_passes()),
            (1, 1)
        );
        assert_eq!(stationary.lengths, [0.]);
        assert_eq!(stationary.losses, [old.0.loss]);
        assert_eq!(stationary.selected, 0);
        assert_eq!(stationary.encoder.parameters(), chart.parameters());

        // A step from 0.25 moves downhill all the way to the boundary.
        // Near pi/2 a full step overshoots; an interior step is better.
        for (start, selected) in [(0.25, 1), (1.45, 2)] {
            let tilted = chart.rotated_projective_plane(1, 2, start).unwrap();
            let before = build(&tilted);
            let initial = before.loss_gradients(&ids, [1, 3], labels).unwrap();
            #[cfg(not(target_arch = "wasm32"))]
            decoder::work_counts::take();
            let (a, b, step) = before
                .search_projective_tangent(&ids, [1, 3], labels, factor, 0.5)
                .unwrap();
            #[cfg(not(target_arch = "wasm32"))]
            {
                let [forward, replay, heads] = decoder::work_counts::take();
                assert_eq!(
                    (forward, replay, heads),
                    (2 * step.lengths.len(), 4, step.lengths.len())
                );
                assert_eq!(
                    (step.forward_passes(), step.backward_passes()),
                    (heads, replay / 2)
                );
            }
            assert_eq!(step.selected, selected, "{step:?}");
            assert_eq!(step.target_tokens, 1);
            assert_eq!(step.losses[0], initial.0.loss);
            assert_eq!(step.lengths[..2], [0., 0.5]);
            assert_eq!(a.loss, step.losses[selected]);
            assert!(a.loss < initial.0.loss);
            if selected == 2 {
                assert!(step.losses[1] > initial.0.loss);
                assert!((0.0..0.5).contains(&step.lengths[2]));
            }
            let expected = build(&step.encoder)
                .loss_gradients(&ids, [1, 3], labels)
                .unwrap();
            assert_eq!(a.policy_gradients(), expected.0.policy_gradients());
            assert_eq!(a.gradients(), expected.0.gradients());
            assert_eq!(b.gradients(), expected.1.gradients());
            assert_ne!(a.policy_gradients(), initial.0.policy_gradients());
            assert_eq!(
                before.loss_gradients(&ids, [1, 3], labels).unwrap().0.loss,
                initial.0.loss
            );
        }
        let turned = chart.rotated_projective_plane(1, 2, 0.25).unwrap();
        let expected = build(&turned).loss_gradients(&ids, [1, 3], labels).unwrap();
        assert!(expected.0.loss < old.0.loss);
        #[cfg(not(target_arch = "wasm32"))]
        decoder::work_counts::take();
        let (left, right, probe) = pair
            .adaptive_projective_gradients(&ids, [1, 3], labels, factor, [1, 2], 0.25)
            .unwrap();
        #[cfg(not(target_arch = "wasm32"))]
        {
            let [forward, replay, _] = decoder::work_counts::take();
            assert_eq!((forward, replay), (8, 4));
        }
        let probe = probe.unwrap();
        assert_eq!(probe.angle, 0.25);
        #[cfg(not(target_arch = "wasm32"))]
        decoder::work_counts::take();
        let (sa, sb, choice) = pair
            .select_projective_gradients(&ids, [1, 3], labels, factor, 0.25, 2)
            .unwrap();
        #[cfg(not(target_arch = "wasm32"))]
        {
            let [forward, replay, _] = decoder::work_counts::take();
            // One ordinary pass, two endpoints for each plane, one fresh pass.
            assert_eq!((forward, replay), (12, 4));
        }
        assert_eq!(choice.candidates, 2);
        assert_eq!(choice.axes, [1, 2]);
        assert_eq!(choice.initial_gradient, 0.);
        assert_eq!(choice.probe.unwrap().losses, probe.losses);
        assert_eq!(sa.policy_gradients(), left.policy_gradients());
        assert_eq!(sa.gradients(), left.gradients());
        assert_eq!(sb.gradients(), right.gradients());
        assert_eq!(probe.losses, [expected.0.loss, old.0.loss, expected.0.loss]);
        assert_eq!(probe.encoder.parameters(), turned.parameters());
        assert_ne!(left.policy_gradients(), old.0.policy_gradients());
        assert_eq!(left.policy_gradients(), expected.0.policy_gradients());
        for (got, want) in [(left, expected.0), (right, expected.1)] {
            assert_eq!(got.loss, want.loss);
            assert_eq!(got.gradients(), want.gradients());
            assert_eq!(
                got.sgd(0., 0., 0.).unwrap().parameters(),
                want.sgd(0., 0., 0.).unwrap().parameters()
            );
        }

        // Two acceptable turns. The later plane contributes more overlap.
        let mut split = p.clone();
        split[11] = 0.6;
        split[16] = 0.8;
        let both = build(&complex_factor(&m, &neutral, &split));
        let first = both
            .probe_projective_plane(&ids, [1, 3], labels, factor, [1, 2], 0.25)
            .unwrap();
        let (_, _, best) = both
            .select_projective_gradients(&ids, [1, 3], labels, factor, 0.25, 2)
            .unwrap();
        assert_eq!(first.angle, 0.25);
        assert_eq!(best.axes, [1, 3]);
        assert!(best.probe.unwrap().losses[2] < first.losses[2]);

        #[cfg(not(target_arch = "wasm32"))]
        decoder::work_counts::take();
        let (ga, gb, signal) = build(&turned)
            .select_projective_gradients(&ids, [1, 3], labels, factor, 0.25, 2)
            .unwrap();
        #[cfg(not(target_arch = "wasm32"))]
        {
            let [forward, replay, _] = decoder::work_counts::take();
            assert_eq!((forward, replay), (2, 2));
        }
        assert_eq!(signal.axes, [1, 2]);
        assert!(signal.probe.is_none());
        let chosen = if factor == 0 { ga } else { gb };
        assert_eq!(
            signal.initial_gradient,
            chosen.projective_plane_gradient(1, 2).unwrap()
        );

        let flat = complex_factor(&m, &neutral, &[&[0.; 20][..], &[8., 8., -1.]].concat());
        let (_, _, tie) = build(&flat)
            .select_projective_gradients(&ids, [1, 3], labels, factor, 0.25, 2)
            .unwrap();
        assert_eq!(tie.axes, [1, 2]);
        assert_eq!(tie.probe.unwrap().angle, 0.);
    }
}

#[test]
fn plane_probe_rejects_bad_axes_steps_and_objectives_before_decoding() {
    let (m, a, p) = complex_fixture();
    let pair = a.product(&complex_factor(&m, &a, &p)).unwrap();
    #[cfg(not(target_arch = "wasm32"))]
    decoder::work_counts::take();
    for (factor, limit) in [(0, 2), (2, 2), (1, 0), (1, 1), (1, 33), (1, usize::MAX)] {
        assert!(pair
            .select_projective_gradients(&IDS, [2, 5], None, factor, 0.25, limit)
            .is_err());
    }
    for (factor, radius) in [(0, 0.25), (2, 0.25), (1, 0.0009), (1, 1.01), (1, f64::NAN)] {
        assert!(pair
            .search_projective_tangent(&IDS, [2, 5], None, factor, radius)
            .is_err());
    }
    assert!(pair
        .search_projective_tangent(&IDS, [2, 5], Some(&[-100; 10]), 1, 0.25)
        .is_err());
    assert!(pair
        .select_projective_gradients(&IDS, [2, 5], None, 1, f64::NAN, 2)
        .is_err());
    for (factor, axes) in [(0, [0, 2]), (2, [1, 3]), (1, [2, 3]), (1, [0, 4])] {
        assert!(pair
            .adaptive_projective_gradients(&IDS, [2, 5], None, factor, axes, 0.25)
            .is_err());
        assert!(pair
            .probe_projective_plane(&IDS, [2, 5], None, factor, axes, 0.25)
            .is_err());
    }
    for radius in [-1., 0., 1e-8, 0.8, f64::INFINITY, f64::NAN] {
        assert!(pair
            .adaptive_projective_gradients(&IDS, [2, 5], None, 1, [1, 3], radius)
            .is_err());
        assert!(pair
            .probe_projective_plane(&IDS, [2, 5], None, 1, [1, 3], radius)
            .is_err());
    }
    for labels in [&[-100; 10][..], &[11; 10], &LABELS[..9]] {
        assert!(pair
            .adaptive_projective_gradients(&IDS, [2, 5], Some(labels), 1, [1, 3], 0.25)
            .is_err());
        assert!(pair
            .probe_projective_plane(&IDS, [2, 5], Some(labels), 1, [1, 3], 0.25)
            .is_err());
    }
    #[cfg(not(target_arch = "wasm32"))]
    assert_eq!(decoder::work_counts::take(), [0; 3]);
}

#[test]
fn tangent_step_follows_the_joint_loss_and_keeps_old_prefixes() {
    let (m, left, p) = complex_fixture();
    let right = complex_factor(&m, &left, &p)
        .with_masked_chart_tokens(vec![8])
        .unwrap();
    let pair = left.product(&right).unwrap();
    let old = pair.prefill(vec![2, 4], 512).unwrap();
    let (a, b) = pair.loss_gradients(&IDS, [2, 5], Some(&LABELS)).unwrap();
    let standalone = right.loss_gradients(&IDS, [2, 5], Some(&LABELS)).unwrap();
    for bad in [&a, &standalone] {
        assert!(bad.projective_tangent_gradients().is_err());
        assert!(bad.sgd_projective_tangent(0., 0.25).is_err());
    }
    for (rate, bound) in [
        (-1., 0.25),
        (1e-100, 1.),
        (f64::NAN, 1.),
        (0., 0.),
        (1., 1.01),
    ] {
        assert!(b.sgd_projective_tangent(rate, bound).is_err());
    }
    let frozen = b.sgd_projective_tangent(0., 0.25).unwrap();
    assert!(frozen
        .parameters()
        .iter()
        .zip(right.parameters())
        .all(|(x, y)| x.to_bits() == y.to_bits()));
    let gs = b.projective_tangent_gradients().unwrap();
    assert_eq!(gs.len(), 2);
    for (axis, g) in [2, 3].into_iter().zip(&gs) {
        let loss = |angle| {
            nll(&left
                .product(&right.rotated_projective_plane(1, axis, angle).unwrap())
                .unwrap())
        };
        let h = 1. / 32.;
        let numerical = (loss(h) - loss(-h)) / (2. * h);
        assert!((numerical - f64::from(*g)).abs() < 1.5e-6 + 0.006 * numerical.abs());
    }
    let next = b.sgd_projective_tangent(128., 0.25).unwrap();
    let large = b.sgd_projective_tangent(f64::from(f32::MAX), 0.25).unwrap();
    let clipped = b.sgd_projective_tangent(1e30, 0.25).unwrap();
    assert_eq!(large.parameters(), clipped.parameters());
    assert_ne!(next.parameters(), right.parameters());
    assert_eq!(next.masked_chart_tokens(), &[8]);
    assert_eq!(next.raw_gain(), right.raw_gain());
    assert_eq!(next.config().curvature, right.config().curvature);
    let updated = left.product(&next).unwrap();
    let new = updated.prefill(vec![2, 4], 512).unwrap();
    assert_eq!(old.cache_values(), new.cache_values());
    for (pair, prefix) in [(pair, old), (updated, new)] {
        let suffix = prefix.with_suffix(&[1, 8]).unwrap();
        close(
            pair.forward(suffix.token_ids(), [1, 4], true)
                .unwrap()
                .logits
                .data(),
            suffix.logit_values(),
        );
    }
}

#[test]
fn angular_sgd_matches_the_loss_and_keeps_old_prefixes() {
    let (m, left, p) = complex_fixture();
    let right = complex_factor(&m, &left, &p)
        .with_masked_chart_tokens(vec![8])
        .unwrap();
    let pair = left.product(&right).unwrap();
    let root = pair.prefill(vec![2, 4], 512).unwrap();
    let (a, b) = pair.loss_gradients(&IDS, [2, 5], Some(&LABELS)).unwrap();
    assert!(a.sgd_projective_plane(0, 2, 0.).is_err());
    let alone = right.loss_gradients(&IDS, [2, 5], Some(&LABELS)).unwrap();
    assert!(alone.projective_plane_gradient(1, 3).is_err());
    assert!(alone.sgd_projective_plane(1, 3, 1.).is_err());
    assert!(b.sgd_projective_plane(0, 1, 1.).is_err());
    for bad in [-1., f64::NAN, f64::INFINITY, 1e-100] {
        assert!(b.sgd_projective_plane(1, 3, bad).is_err());
    }
    let frozen = b.sgd_projective_plane(1, 3, 0.).unwrap();
    assert!(frozen
        .parameters()
        .iter()
        .zip(right.parameters())
        .all(|(x, y)| x.to_bits() == y.to_bits()));
    let mut peak = 0f32;
    for (i, j) in [(0, 2), (0, 3), (1, 2), (1, 3)] {
        let slope = b.projective_plane_gradient(i, j).unwrap();
        assert_eq!(slope, -b.projective_plane_gradient(j, i).unwrap());
        peak = peak.max(slope.abs());
        let loss = |angle| {
            nll(&left
                .product(&right.rotated_projective_plane(i, j, angle).unwrap())
                .unwrap())
        };
        let h = 1. / 32.;
        let fd = (loss(h) - loss(-h)) / (2. * h);
        assert!(
            (fd - f64::from(slope)).abs() < 1.5e-6 + 0.006 * fd.abs(),
            "({i},{j}) {fd} vs {slope}"
        );
    }
    assert!(peak > 1e-6, "silent angular gradient: {peak}");
    let updated = b.sgd_projective_plane(1, 3, 128.).unwrap();
    assert_eq!(updated.product_metric(), ProductMetric::ComplexProjective);
    assert_eq!(updated.masked_chart_tokens(), &[8]);
    assert_eq!(updated.raw_gain(), right.raw_gain());
    assert_eq!(updated.config().curvature, right.config().curvature);
    assert_eq!(
        updated.parameters(),
        b.sgd_projective_plane(3, 1, 128.).unwrap().parameters()
    );
    let next = left.product(&updated).unwrap();
    let fresh = next.prefill(vec![2, 4], 512).unwrap();
    assert_eq!(fresh.cache_values(), root.cache_values());
    for (encoder, prefix) in [(&next, &fresh), (&pair, &root)] {
        let child = prefix.with_suffix(&[1, 8]).unwrap();
        close(
            encoder
                .forward(child.token_ids(), [1, 4], true)
                .unwrap()
                .logits
                .data(),
            child.logit_values(),
        );
    }
}

#[test]
fn product_factors_use_both_endpoints_and_correct_metric_after_sgd() {
    use ProductMetric::*;
    let m = load()
        .with_key_lag(CausalLmKeyLag { layer: 0, lag: 1 })
        .unwrap();
    for (left, right) in [
        (Poincare, FisherRao),
        (FisherRao, Poincare),
        (FisherRao, FisherRao),
        (ComplexProjective, Poincare),
        (Poincare, ComplexProjective),
        (ComplexProjective, FisherRao),
        (FisherRao, ComplexProjective),
        (ComplexProjective, ComplexProjective),
    ] {
        let build = |p: &[f32]| {
            let (a, _) = factors(&m, &[&p[..13], &TOKEN, &p[26..]].concat());
            let b = bind(&m, &p[13..26])
                .with_chart_source(CausalEmbeddingSource::Token)
                .with_masked_chart_tokens(vec![1, 8])
                .unwrap();
            a.with_product_metric(left)
                .unwrap()
                .product(&b.with_product_metric(right).unwrap())
                .unwrap()
        };
        let p = [&PARAMS[..], &PARAMS, &GATE].concat();
        let pair = build(&p);
        let (a, b) = pair.loss_gradients(&IDS, [2, 5], Some(&LABELS)).unwrap();
        assert!((nll(&pair) - f64::from(a.loss)).abs() < 5e-7);
        let mut grad = Vec::new();
        for g in [&a, &b] {
            grad.extend_from_slice(g.gradients());
            grad.extend_from_slice(g.raw_gain_gradients());
            grad.push(g.curvature_gradient());
        }
        grad.extend_from_slice(a.policy_gradients().unwrap());
        assert_eq!(grad.len(), p.len());
        for (i, &v) in grad.iter().enumerate() {
            let mut probe = p.clone();
            let h = if i < 26 { 1. / 64. } else { 1. / 16. };
            probe[i] += h;
            let plus = nll(&build(&probe));
            probe[i] -= 2. * h;
            let slope = (plus - nll(&build(&probe))) / (2. * f64::from(h));
            assert!(
                (slope - f64::from(v)).abs() < 1.5e-6 + 0.006 * slope.abs(),
                "{left:?}/{right:?} {i}: {slope} vs {v}"
            );
        }
        let x = a.sgd_joint(8., 1., 1., 8.).unwrap();
        let y = b.sgd(8., 1., 1.).unwrap();
        assert_eq!((x.product_metric(), y.product_metric()), (left, right));
        let next = x.product(&y).unwrap();
        let prefix = next.prefill(vec![2, 4], 512).unwrap();
        for suffix in [[1, 8, 2], [5, 7, 9]] {
            let child = prefix.with_suffix(&suffix).unwrap();
            let full = next.forward(child.token_ids(), [1, 5], true).unwrap();
            close(full.logits.data(), child.logit_values());
            for (i, head) in full.weights.chunks(10).enumerate() {
                close(&head[8..], &child.last_weights()[i * 2..i * 2 + 2]);
            }
        }
    }
}

#[test]
fn product_partials_share_one_masked_pass_and_match_logit_differences() {
    let m = load()
        .with_key_lag(CausalLmKeyLag { layer: 0, lag: 1 })
        .unwrap();
    let build = |p: &[f32]| {
        let (a, b) = factors(&m, p);
        a.product(&b).unwrap()
    };
    for policy in [&GATE[..], &ENERGY[..]] {
        let p = [&PARAMS[..], &TOKEN, policy].concat();
        let pair = build(&p);
        #[cfg(not(target_arch = "wasm32"))]
        decoder::work_counts::take();
        let (a, b) = pair.loss_gradients(&IDS, [2, 5], Some(&LABELS)).unwrap();
        #[cfg(not(target_arch = "wasm32"))]
        assert_eq!(decoder::work_counts::take()[0], 2);
        assert_eq!((a.loss, a.target_tokens), (b.loss, 3));
        assert_eq!(b.target_tokens, 3);
        assert!(b.policy_gradients().is_none());
        assert!((nll(&pair) - f64::from(a.loss)).abs() < 5e-7);
        let mut grad = Vec::new();
        for part in [&a, &b] {
            grad.extend_from_slice(part.gradients());
            grad.extend_from_slice(part.raw_gain_gradients());
            grad.push(part.curvature_gradient());
        }
        grad.extend_from_slice(a.policy_gradients().unwrap());
        assert_eq!(grad.len(), p.len());
        for (i, &v) in grad.iter().enumerate() {
            let mut probe = p.clone();
            let h = if i < 21 { 1. / 64. } else { 1. / 16. };
            probe[i] += h;
            let plus = nll(&build(&probe));
            probe[i] -= 2. * h;
            let slope = (plus - nll(&build(&probe))) / (2. * f64::from(h));
            assert!(
                (slope - f64::from(v)).abs() < 1.5e-6 + 0.006 * slope.abs(),
                "parameter {i}: {slope} vs {v}"
            );
        }
        let norm = grad
            .iter()
            .map(|&g| f64::from(g).powi(2))
            .sum::<f64>()
            .sqrt();
        let r = 0.01 / norm;
        let next_a = a.sgd_joint(r, r, r, r).unwrap();
        let next_b = b.sgd(r, r, r).unwrap();
        assert_ne!(next_a.parameters(), &p[..10]);
        assert_ne!(next_b.parameters(), &p[13..18]);
        assert_ne!(next_a.policy_parameters().unwrap(), policy);
        assert!(nll(&next_a.product(&next_b).unwrap()) < nll(&pair));
        let frozen = b.sgd(0., 0., 0.).unwrap();
        assert_eq!(frozen.parameters(), &p[13..18]);
        assert_ne!(nll(&next_a.product(&frozen).unwrap()), nll(&pair));
    }
}

#[test]
fn product_cache_counts_both_charts_and_never_replays_previous_queries() {
    let ids = [9, 0, 10, 9, 10];
    let m = load();
    for policy in [&GATE[..], &ENERGY[..]] {
        let (a, b) = factors(&m, &[&PARAMS[..], &TOKEN, policy].concat());
        let pair = a.product(&b).unwrap();
        // 80 KV, 15 coordinates, 15 affine, 4 gains, 4 chart scalars,
        // 4 last weights, 4 policy controls, 4 means, then gate parameters.
        let budget = 130 + policy.len();
        assert!(pair.prefill_count(5, budget - 1).is_err());
        let short = pair.prefill(ids[..2].to_vec(), budget - 1).unwrap();
        assert!(short.with_suffix(&ids[2..]).is_err());
        let root = pair.prefill(ids[..2].to_vec(), budget).unwrap();
        let check = |branch: &MetricProductContext| {
            let n = branch.token_ids().len();
            let read = pair.forward(branch.token_ids(), [1, n], true).unwrap();
            close(read.logits.data(), branch.logit_values());
            for (i, head) in read.weights.chunks(2 * n).enumerate() {
                close(&head[2 * n - 2..], &branch.last_weights()[2 * i..2 * i + 2]);
            }
        };
        #[cfg(not(target_arch = "wasm32"))]
        {
            decoder::work_counts::take_cache_rows();
            decoder::work_counts::take_suffixes();
        }
        let tail = root.with_suffix(&ids[2..]).unwrap();
        #[cfg(not(target_arch = "wasm32"))]
        {
            assert_eq!(decoder::work_counts::take_cache_rows(), [6, 6]);
            assert_eq!(decoder::work_counts::take_suffixes(), (1, 3));
        }
        assert_eq!(tail.cache_values(), budget);
        check(&tail);
        check(
            &root
                .with_suffix(&[1])
                .unwrap()
                .with_suffix(&[2, 3])
                .unwrap(),
        );
        assert!(root.with_suffix(&[11]).is_err());
        assert!(tail.with_suffix(&[1]).is_err());
        check(&root);
    }
}

#[test]
fn product_keeps_independent_masks_across_updates_and_forks() {
    let m = load();
    let p = [&PARAMS[..], &TOKEN, &GATE].concat();
    let (a, b) = factors(&m, &p);
    let build = |p: &[f32]| {
        let (a, b) = factors(&m, p);
        a.with_chart_source(CausalEmbeddingSource::Combined)
            .with_masked_chart_tokens(vec![2])
            .unwrap()
            .product(&b.with_masked_chart_tokens(vec![1, 8]).unwrap())
            .unwrap()
    };
    let pair = build(&p);
    let (l, r) = pair.loss_gradients(&IDS, [2, 5], Some(&LABELS)).unwrap();
    assert!((nll(&pair) - f64::from(l.loss)).abs() < 5e-7);
    for (i, &v) in l
        .gradients()
        .iter()
        .enumerate()
        .chain(r.gradients().iter().enumerate().map(|(i, g)| (13 + i, g)))
    {
        let mut probe = p.clone();
        let h = 1. / 64.;
        probe[i] += h;
        let plus = nll(&build(&probe));
        probe[i] -= 2. * h;
        let slope = (plus - nll(&build(&probe))) / (2. * f64::from(h));
        assert!(
            (slope - f64::from(v)).abs() < 1.5e-6 + 0.006 * slope.abs(),
            "{i}: {slope} vs {v}"
        );
    }
    let next_l = l.sgd_joint(8., 0., 0., 8.).unwrap();
    let next_r = r.sgd(8., 0., 0.).unwrap();
    assert_eq!(next_l.masked_chart_tokens(), [2]);
    assert_eq!(next_r.masked_chart_tokens(), [1, 8]);
    let next = next_l.product(&next_r).unwrap();
    let budget = 130 + GATE.len() + 3;
    assert!(next.prefill_count(5, budget - 1).is_err());
    let prefix = next.prefill(vec![1, 3], budget).unwrap();
    for suffix in [[2, 8, 1], [1, 2, 8]] {
        let child = prefix.with_suffix(&suffix).unwrap();
        let read = next.forward(child.token_ids(), [1, 5], true).unwrap();
        close(child.logit_values(), read.logits.data());
        assert_eq!(child.cache_values(), budget);
    }
    let mut small = load();
    small.limits.max_parameter_elements = 27;
    let (local, _) = factors(&small, &p);
    assert!(local
        .product(&b.with_masked_chart_tokens(vec![0]).unwrap())
        .is_err());
    let mut narrow = load();
    narrow.config.vocabulary = 10;
    let (local, _) = factors(&narrow, &p);
    assert!(local
        .product(&b.with_masked_chart_tokens(vec![10]).unwrap())
        .is_err());
    assert!(a
        .product(&b.with_masked_chart_tokens(vec![10]).unwrap())
        .is_ok());
}

#[test]
fn product_requires_one_local_policy_and_combined_admission() {
    let p = [&PARAMS[..], &TOKEN, &GATE].concat();
    let mut m = load();
    let (a, b) = factors(&m, &p);
    assert!(a.product(&a).is_err());
    assert!(b.product(&a).is_err());
    assert!(b.product(&b).is_err());
    let wrong = m
        .metric_encoder(
            MetricEncoderConfig {
                layer: 1,
                ..b.config()
            },
            b.parameters().to_vec(),
            b.raw_gain().to_vec(),
        )
        .unwrap();
    assert!(a.product(&wrong).is_err());
    m.limits.max_parameter_elements = 26;
    let (a, b) = factors(&m, &p);
    assert!(a.product(&b).is_err());
    m.limits.max_parameter_elements = 27;
    m.limits.max_training_checkpoint_elements = 5 * 2 * 4 * 4;
    let (a, b) = factors(&m, &p);
    assert!(a.loss_input_count([2, 5], true).is_ok());
    let pair = a.product(&b).unwrap();
    assert!(pair.loss_input_count([2, 5], true).is_err());
    assert!(pair.forward(&[11], [1, 1], true).is_err());
    assert!(pair.forward(&[1], [1, usize::MAX], true).is_err());
}
