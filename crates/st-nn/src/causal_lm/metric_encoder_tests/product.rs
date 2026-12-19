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
    turn_with_anchor(value_scale, layer, [0.; 4])
}

fn turn_with_anchor(
    value_scale: f32,
    layer: usize,
    anchor: [f32; 4],
) -> (NativeCausalLm, MetricEncoder, Vec<f32>, QueryGeometryRouter) {
    turn_with_keys(value_scale, layer, anchor, [0.; 4])
}

fn turn_with_keys(
    value_scale: f32,
    layer: usize,
    anchor: [f32; 4],
    extra: [f32; 4],
) -> (NativeCausalLm, MetricEncoder, Vec<f32>, QueryGeometryRouter) {
    // In the default fixture token 0 contributes a value and 1 requests it. With zero
    // imaginary rows, rotating either way increases their chord overlap.
    let mut weights = parameters();
    for (name, (_, w)) in &mut weights {
        if !name.contains("ln_") || !name.ends_with("weight") {
            w.fill(0.);
        }
    }
    weights.get_mut("wte.weight").unwrap().1[..8]
        .copy_from_slice(&[1., -1., 0., 0., 0., 0., 1., -1.]);
    weights.get_mut("wte.weight").unwrap().1[8..12].copy_from_slice(&anchor);
    weights.get_mut("wte.weight").unwrap().1[12..16].copy_from_slice(&extra);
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
#[cfg(not(target_arch = "wasm32"))]
fn plane_search_shares_prefix_across_trials_and_refreshes_only_the_winner() {
    let (m, neutral, p, gate) = turn_at(1., 1);
    let left = neutral.with_query_policy(&gate).unwrap();
    let moving = complex_factor(&m, &neutral, &p);
    let pair = left.product(&moving).unwrap();
    let ids = [0, 1, 0];
    let labels = Some(&[-100, -100, 0][..]);
    decoder::work_counts::take();
    MetricEncoder::take_training_columns();
    let probe = pair
        .probe_projective_plane(&ids, [1, 3], labels, 1, [1, 2], 0.25)
        .unwrap();
    assert_eq!(decoder::work_counts::take(), [4, 0, 3]);
    assert_eq!(MetricEncoder::take_training_columns(), [0, 0]);
    let (a, b, choice) = pair
        .select_projective_gradients(&ids, [1, 3], labels, 1, 0.25, 2)
        .unwrap();
    assert_eq!(choice.axes, [1, 2]);
    assert_ne!(probe.angle, 0.);
    assert_eq!(choice.probe.unwrap().losses, probe.losses);
    // One prefix, center + four endpoints + winner, two suffix pullbacks.
    assert_eq!(decoder::work_counts::take(), [7, 2, 6]);
    assert_eq!(MetricEncoder::take_training_columns(), [1, 2]);
    let (x, y) = left
        .product(&probe.encoder)
        .unwrap()
        .loss_gradients(&ids, [1, 3], labels)
        .unwrap();
    assert_eq!(a.policy_gradients(), x.policy_gradients());
    assert_eq!(b.gradients(), y.gradients());
    let mut inference = m;
    inference.limits.max_training_checkpoint_elements = 0;
    let e = inference
        .metric_encoder(
            neutral.config(),
            neutral.parameters().to_vec(),
            neutral.raw_gain().to_vec(),
        )
        .unwrap();
    let no_tape = e
        .with_query_policy(&gate)
        .unwrap()
        .product(&moving)
        .unwrap();
    assert!(no_tape.loss_input_count([1, 3], true).is_err());
    assert_eq!(
        no_tape
            .probe_projective_plane(&ids, [1, 3], labels, 1, [1, 2], 0.25)
            .unwrap()
            .losses,
        probe.losses
    );
}

#[test]
fn metric_choice_matches_independent_distances_and_full_winner_pullback() {
    use ProductMetric::*;
    let (m, neutral, p, gate) = turn_at(1., 1);
    let ids = [0, 1, 0, 0, 1, 2];
    let mut winners = [false; 3];
    for metric in [Poincare, FisherRao, ComplexProjective] {
        let moving = complex_factor(&m, &neutral, &p)
            .with_product_metric(metric)
            .unwrap()
            .with_chart_source(CausalEmbeddingSource::Token)
            .with_masked_chart_tokens(vec![2])
            .unwrap();
        let fixed = neutral.with_product_metric(FisherRao).unwrap();
        for side in [0, 1] {
            let pair = |e: &MetricEncoder| {
                let (l, r) = if side == 0 { (e, &fixed) } else { (&fixed, e) };
                l.with_query_policy(&gate).unwrap().product(r).unwrap()
            };
            for label in [0, 2] {
                let targets = [-100, -100, label, -100, 1, -100];
                let labels = Some(&targets[..]);
                let original = pair(&moving);
                #[cfg(not(target_arch = "wasm32"))]
                decoder::work_counts::take();
                let (a, b, choice) = original
                    .select_metric_gradients(&ids, [2, 3], labels, side)
                    .unwrap();
                let f = choice.forward_passes();
                #[cfg(not(target_arch = "wasm32"))]
                assert_eq!(decoder::work_counts::take(), [1 + f, 1, f]);
                assert_eq!(f, if choice.selected == 2 { 3 } else { 4 });
                winners[choice.selected] = true;
                let expected = std::iter::once(metric)
                    .chain(
                        [Poincare, FisherRao, ComplexProjective]
                            .into_iter()
                            .filter(|&x| x != metric),
                    )
                    .collect::<Vec<_>>();
                assert_eq!(choice.metrics, expected);
                assert_eq!(choice.target_tokens, 2);
                assert_eq!(choice.encoder.parameters(), moving.parameters());
                assert_eq!(choice.encoder.masked_chart_tokens(), [2]);
                assert_eq!(choice.encoder.product_metric(), expected[choice.selected]);
                assert_eq!(choice.encoder.policy_parameters().is_some(), side == 0);
                let mut fresh = Vec::new();
                for candidate in expected {
                    let alt = pair(&moving.with_product_metric(candidate).unwrap());
                    fresh.push(alt.loss_gradients(&ids, [2, 3], labels).unwrap());
                }
                assert_eq!(
                    choice.losses,
                    fresh.iter().map(|x| x.0.loss).collect::<Vec<_>>()
                );
                let best = fresh
                    .iter()
                    .position(|v| fresh.iter().all(|other| v.0.loss <= other.0.loss))
                    .unwrap();
                assert_eq!(choice.selected, best);
                let (x, y) = &fresh[best];
                for (got, want) in [(&a, x), (&b, y)] {
                    assert_eq!(got.loss, want.loss);
                    assert_eq!(got.gradients(), want.gradients());
                    assert_eq!(got.policy_gradients(), want.policy_gradients());
                    assert_eq!(got.raw_gain_gradients(), want.raw_gain_gradients());
                    assert_eq!(got.curvature_gradient(), want.curvature_gradient());
                    assert_eq!(
                        got.sgd(0., 0., 0.).unwrap().product_metric(),
                        want.sgd(0., 0., 0.).unwrap().product_metric()
                    );
                }
            }
        }
    }
    assert!(
        winners[0] && winners[2],
        "must test both replay and direct use: {winners:?}"
    );
}

#[test]
fn metric_fit_shares_one_prefix_but_never_a_learned_policy() {
    use ProductMetric::*;
    let (m, neutral, p, gate) = turn_at(1., 1);
    let moving = complex_factor(&m, &neutral, &p)
        .with_chart_source(CausalEmbeddingSource::Token)
        .with_masked_chart_tokens(vec![2])
        .unwrap();
    let ids = [0, 1, 0, 0, 1, 2];
    let labels = Some(&[-100, -100, 0, -100, 1, -100][..]);
    for side in [0, 1] {
        let (l, r) = if side == 0 {
            (&moving, &neutral)
        } else {
            (&neutral, &moving)
        };
        let left = l.with_query_policy(&gate).unwrap();
        let original = left.product(r).unwrap();
        let before = original.forward(&ids, [2, 3], false).unwrap();
        let rates = [0.125, 0.5];
        #[cfg(not(target_arch = "wasm32"))]
        {
            decoder::work_counts::take();
            MetricEncoder::take_training_columns();
        }
        let fit = original
            .fit_metric_policy(&ids, [2, 3], labels, side, 3, rates)
            .unwrap();
        assert_eq!(fit.metrics, [ComplexProjective, Poincare, FisherRao]);
        assert_eq!((fit.steps, fit.target_tokens), (3, 2));
        assert_eq!((fit.forward_passes(), fit.backward_passes()), (12, 9));
        #[cfg(not(target_arch = "wasm32"))]
        {
            assert_eq!(decoder::work_counts::take(), [13, 9, 12]);
            assert_eq!(MetricEncoder::take_training_columns(), [0; 2]);
        }
        let mut policies = Vec::new();
        for (i, &metric) in fit.metrics.iter().enumerate() {
            let candidate = moving.with_product_metric(metric).unwrap();
            let (mut a, b) = if side == 0 {
                (candidate.with_query_policy(&gate).unwrap(), &neutral)
            } else {
                (left.clone(), &candidate)
            };
            for step in 0..=3 {
                let (loss, _) = a
                    .product(b)
                    .unwrap()
                    .loss_gradients(&ids, [2, 3], labels)
                    .unwrap();
                assert_eq!(fit.trace[i * 4 + step], loss.loss);
                if step != 3 {
                    a = loss.sgd_policy(rates[0], rates[1]).unwrap();
                } else {
                    assert_eq!(fit.losses[i], loss.loss);
                }
            }
            policies.push(a.policy_parameters().unwrap().to_vec());
        }
        assert!(policies.windows(2).any(|p| p[0] != p[1]));
        let expected = fit
            .losses
            .iter()
            .enumerate()
            .min_by(|a, b| a.1.total_cmp(b.1))
            .unwrap()
            .0;
        assert_eq!(fit.selected, expected);
        assert_eq!(
            fit.left.policy_parameters(),
            Some(policies[expected].as_slice())
        );
        assert!(fit.right.policy_parameters().is_none());
        for (i, (out, input)) in [(&fit.left, &left), (&fit.right, r)]
            .into_iter()
            .enumerate()
        {
            assert_eq!(out.parameters(), input.parameters());
            assert_eq!(out.masked_chart_tokens(), input.masked_chart_tokens());
            assert_eq!(out.raw_gain(), input.raw_gain());
            assert_eq!(
                out.product_metric(),
                if i == side {
                    fit.metrics[expected]
                } else {
                    input.product_metric()
                }
            );
        }
        let winner = fit.left.product(&fit.right).unwrap();
        assert_eq!(
            winner.loss_gradients(&ids, [2, 3], labels).unwrap().0.loss,
            fit.losses[expected]
        );
        let after = original.forward(&ids, [2, 3], false).unwrap();
        assert_eq!(before.logits.data(), after.logits.data());
        assert_eq!(before.weights, after.weights);
    }
}

#[test]
fn metric_race_measures_only_live_prefixes_and_keeps_the_selected_gate() {
    let (m, neutral, p, gate) = turn_at(1., 1);
    let moving = complex_factor(&m, &neutral, &p)
        .with_chart_source(CausalEmbeddingSource::Token)
        .with_masked_chart_tokens(vec![2])
        .unwrap();
    let ids = [0, 1, 0, 0, 1, 2];
    let mut pruned = false;
    for side in [0, 1] {
        let (l, r) = if side == 0 {
            (&moving, &neutral)
        } else {
            (&neutral, &moving)
        };
        let left = l.with_query_policy(&gate).unwrap();
        let original = left.product(r).unwrap();
        let before = original.forward(&ids, [2, 3], false).unwrap();
        for (h, rates) in [(1, [0., 1.]), (4, [0.125, 0.5]), (8, [0., 0.])] {
            for y in [0, 2] {
                let targets = [-100, -100, y, -100, 1, -100];
                let labels = Some(&targets[..]);
                let full = original
                    .fit_metric_policy(&ids, [2, 3], labels, side, h, rates)
                    .unwrap();
                #[cfg(not(target_arch = "wasm32"))]
                decoder::work_counts::take();
                let race = original
                    .race_metric_policy(&ids, [2, 3], labels, side, h, rates)
                    .unwrap();
                let f = race.forward_passes();
                let b = race.backward_passes();
                #[cfg(not(target_arch = "wasm32"))]
                assert_eq!(decoder::work_counts::take(), [1 + f, b, f]);
                assert_eq!(f, b + full.metrics.len());
                assert_eq!(race.target_tokens, 2);
                assert_eq!(race.metrics, full.metrics);
                assert_eq!(race.updates.len(), full.metrics.len());
                assert_eq!(race.updates[race.selected], h);
                let mut offset = 0;
                for (i, &n) in race.updates.iter().enumerate() {
                    assert!((1..=h).contains(&n));
                    let start = i * (h + 1);
                    assert_eq!(
                        &race.trace[offset..=offset + n],
                        &full.trace[start..=start + n]
                    );
                    offset += n + 1;
                }
                assert_eq!(offset, race.trace.len());
                pruned |= b < full.backward_passes();
                if h == 1 || rates == [0.; 2] {
                    assert_eq!(race.selected, full.selected);
                    assert_eq!(race.left.policy_parameters(), full.left.policy_parameters());
                }
                let winner = race.left.product(&race.right).unwrap();
                assert_eq!(
                    winner.loss_gradients(&ids, [2, 3], labels).unwrap().0.loss,
                    full.losses[race.selected]
                );
                let metric = race.metrics[race.selected];
                assert_eq!([&race.left, &race.right][side].product_metric(), metric);
                let (fixed_l, fixed_r) = if side == 0 {
                    (left.with_product_metric(metric).unwrap(), r.clone())
                } else {
                    (left.clone(), r.with_product_metric(metric).unwrap())
                };
                let mut control = fixed_l;
                for _ in 0..h {
                    let loss = control
                        .product(&fixed_r)
                        .unwrap()
                        .loss_gradients(&ids, [2, 3], labels)
                        .unwrap()
                        .0;
                    control = loss.sgd_policy(rates[0], rates[1]).unwrap();
                }
                assert_eq!(race.left.policy_parameters(), control.policy_parameters());
            }
        }
        let after = original.forward(&ids, [2, 3], false).unwrap();
        assert_eq!(before.logits.data(), after.logits.data());
        assert_eq!(before.weights, after.weights);
    }
    assert!(pruned, "exercise an actual elimination");
}

#[test]
fn bank_scores_the_right_gate_and_recalls_without_reading_a_target() {
    let (m, neutral, p, gate) = turn_at(1., 1);
    let moving = complex_factor(&m, &neutral, &p).with_chart_source(CausalEmbeddingSource::Token);
    let rates = [0.125, 0.5];
    let mut switched = false;
    for (side, l, r) in [(0, &moving, &neutral), (1, &neutral, &moving)] {
        let left = l.with_query_policy(&gate).unwrap();
        let pair = left.product(r).unwrap();
        for separate in [false, true] {
            for suffix in [0, 1] {
                let mut bank = pair.policy_bank(side, suffix, separate).unwrap();
                let initial = bank.clone();
                let all = bank.metrics().to_vec();
                let mut gates = vec![left.clone(); all.len()];
                let mut routes = [0; 4];
                for (cue, y) in [(1, 0), (2, 2), (1, 2), (2, 0), (1, 0), (3, 2), (1, 2)] {
                    let ids = [0, cue, y, 0, cue, y];
                    let labels = [-100, -100, y as i64, -100, -100, y as i64];
                    let key = if suffix == 0 { 0 } else { cue };
                    let (a, b) = bank.recall(&[0, cue]).unwrap();
                    assert_eq!([&a, &b][side].product_metric(), all[routes[key]]);
                    assert_eq!(
                        a.policy_parameters(),
                        gates[routes[key]].policy_parameters()
                    );
                    #[cfg(not(target_arch = "wasm32"))]
                    {
                        decoder::work_counts::take();
                        MetricEncoder::take_training_columns();
                    }
                    let next = bank.step(&ids, [2, 3], rates).unwrap();
                    let work = next.metrics().len() + usize::from(next.selected() + 1 != all.len());
                    #[cfg(not(target_arch = "wasm32"))]
                    {
                        assert_eq!(decoder::work_counts::take(), [1 + work, 1, work]);
                        assert_eq!(MetricEncoder::take_training_columns(), [0; 2]);
                    }
                    assert_eq!(next.metrics()[0], all[routes[key]]);
                    assert_eq!(next.forward_passes(), bank.forward_passes() + work);
                    assert_eq!(next.steps(), bank.steps() + 1);
                    let mut proposals = Vec::new();
                    for (&metric, &ce) in next.metrics().iter().zip(next.losses()) {
                        let slot = all.iter().position(|&m| m == metric).unwrap();
                        let a = &gates[slot];
                        let fixed = if side == 0 {
                            a.with_product_metric(metric).unwrap().product(r)
                        } else {
                            a.product(&r.with_product_metric(metric).unwrap())
                        }
                        .unwrap();
                        let loss = fixed.loss_gradients(&ids, [2, 3], Some(&labels)).unwrap().0;
                        assert_eq!(loss.loss, ce);
                        proposals.push(loss.sgd_policy(rates[0], rates[1]).unwrap());
                    }
                    let metric = next.metrics()[next.selected()];
                    let slot = all.iter().position(|&m| m == metric).unwrap();
                    switched |= routes[key] != slot;
                    routes[key] = slot;
                    if separate {
                        gates[slot] = proposals[next.selected()].clone();
                    } else {
                        gates.fill(proposals[next.selected()].clone());
                    }
                    let (a, b) = next.recall(&[2, cue]).unwrap();
                    assert_eq!([&a, &b][side].product_metric(), metric);
                    assert_eq!(a.policy_parameters(), gates[slot].policy_parameters());
                    bank = next;
                }
                assert_eq!(bank.contexts(), if suffix == 0 { 1 } else { 3 });
                assert_eq!(initial.contexts(), 0);
                assert_eq!(
                    initial.recall(&[0, 1]).unwrap().0.policy_parameters(),
                    left.policy_parameters()
                );
            }
        }
    }
    assert!(switched);
}

#[test]
fn refine_registered_metric_and_compare_specialized_candidates() {
    let (m, neutral, p, gate) = turn_at(1., 1);
    let moving = complex_factor(&m, &neutral, &p).with_chart_source(CausalEmbeddingSource::Token);
    let ids = [0, 1, 0];
    for (side, l, r) in [(0, &moving, &neutral), (1, &neutral, &moving)] {
        let pair = l.with_query_policy(&gate).unwrap().product(r).unwrap();
        for separate in [false, true] {
            let start = pair.policy_bank(side, 1, separate).unwrap();
            assert!(start.refine_chart(&ids, [1, 3], 0.1).is_err());
            let bank = start.step(&ids, [1, 3], [0.; 2]).unwrap();
            let original = bank.recall(&[1]).unwrap();
            let trained = original.0.product(&original.1).unwrap();
            let partials = trained
                .loss_gradients(&ids, [1, 3], Some(&[-100, -100, 0]))
                .unwrap();
            let grad = [&partials.0, &partials.1][side].gradients();
            let norm = grad
                .iter()
                .enumerate()
                .filter(|(i, _)| i % 5 != 0)
                .map(|(_, x)| f64::from(*x).powi(2))
                .sum::<f64>()
                .sqrt();
            assert!(norm > 0.);
            #[cfg(not(target_arch = "wasm32"))]
            decoder::work_counts::take();
            let fit = bank.refine_chart(&ids, [1, 3], 0.0625).unwrap();
            #[cfg(not(target_arch = "wasm32"))]
            assert_eq!(decoder::work_counts::take(), [3, 1, 2]);
            assert_eq!(fit.gradient_norm, norm);
            assert_eq!(fit.before, partials.0.loss);
            assert!(fit.applied && fit.proposal < fit.before);
            let after = fit.bank.recall(&[1]).unwrap();
            let pre = [&original.0, &original.1][side];
            let post = [&after.0, &after.1][side];
            assert_eq!(fit.metric, pre.product_metric());
            assert_eq!(post.product_metric(), fit.metric);
            assert_eq!(after.0.policy_parameters(), original.0.policy_parameters());
            assert_eq!(post.raw_gain(), pre.raw_gain());
            assert_eq!(post.config().curvature, pre.config().curvature);
            for (i, (&value, &g)) in pre.parameters().iter().zip(grad).enumerate() {
                let expected = if i % 5 == 0 {
                    value
                } else {
                    (f64::from(value) - 0.0625 * (f64::from(g) / norm)) as f32
                };
                assert_eq!(post.parameters()[i], expected);
            }
            assert_eq!(fit.bank.forward_passes(), bank.forward_passes() + 2);
            assert_eq!(
                (
                    fit.bank.refinements(),
                    fit.bank.steps(),
                    fit.bank.contexts()
                ),
                (1, 1, 1)
            );
            let fallback = fit.bank.recall(&[2]).unwrap();
            assert_eq!(
                [&fallback.0, &fallback.1][side].parameters(),
                moving.parameters()
            );
            for cue in [1, 2] {
                let batch = [0, cue, 0];
                let next = fit.bank.step(&batch, [1, 3], [0.; 2]).unwrap();
                for (&metric, &loss) in next.metrics().iter().zip(next.losses()) {
                    let chart = if metric == fit.metric { post } else { &moving };
                    let chart = chart.with_product_metric(metric).unwrap();
                    let check = if side == 0 {
                        chart.with_query_policy(&gate).unwrap().product(&neutral)
                    } else {
                        neutral.with_query_policy(&gate).unwrap().product(&chart)
                    }
                    .unwrap();
                    let reference = check
                        .loss_gradients(&batch, [1, 3], Some(&[-100, -100, 0]))
                        .unwrap();
                    assert_eq!(loss, reference.0.loss);
                    if cue == 1 && metric == fit.metric {
                        assert_eq!(loss, fit.proposal);
                    }
                }
            }
            let tiny = fit.bank.refine_chart(&ids, [1, 3], 1e-30).unwrap();
            assert!(!tiny.applied);
            assert_eq!(tiny.before, fit.proposal);
            let kept = tiny.bank.recall(&[1]).unwrap();
            assert_eq!([&kept.0, &kept.1][side].parameters(), post.parameters());
            assert_eq!(bank.refinements(), 0);
            for radius in [f64::NAN, f64::INFINITY, 0., -1., 1.001] {
                assert!(bank.refinement_input_count([1, 3], radius).is_err());
            }
            assert!(bank.refine_chart(&[0, 2, 1], [1, 3], 0.1).is_err());
            assert!(bank.refine_chart(&[0, 1, 0, 0, 2, 1], [2, 3], 0.1).is_err());
            assert!(bank.refine_chart(&ids, [1, 2], 0.1).is_err());
        }
    }
}

#[test]
fn ranked_refinement_checks_actual_logits_and_never_chains_rejected_steps() {
    let ids = [0, 1, 0];
    let refs = [1, 1, 0, 1];
    let build = |scale, side| {
        let (m, neutral, p, gate) = turn_fixture(scale);
        let moving =
            complex_factor(&m, &neutral, &p).with_chart_source(CausalEmbeddingSource::Token);
        let (l, r) = if side == 0 {
            (&moving, &neutral)
        } else {
            (&neutral, &moving)
        };
        l.with_query_policy(&gate)
            .unwrap()
            .product(r)
            .unwrap()
            .policy_bank(side, 1, true)
            .unwrap()
            .step(&ids, [1, 3], [0.; 2])
            .unwrap()
    };
    let logits = |bank: &ProductMetricBank| {
        let (a, b) = bank.recall(&[0, 1]).unwrap();
        let z = a
            .product(&b)
            .unwrap()
            .forward(&[0, 1], [1, 2], true)
            .unwrap()
            .logits;
        [z.data()[0], z.data()[1]]
    };
    // Only token 0 emits a value. Scaling its value projection scales
    // z[0]/z[1] linearly (the final normalization cancels). Put the
    // ranking boundary between the initial and full-step ratios.
    let radius = 0.125;
    let unit = build(1., 1);
    let plain = unit.refine_chart(&ids, [1, 3], radius).unwrap();
    let [a, b] = logits(&unit);
    let [c, d] = logits(&plain.bank);
    assert!(a > 0. && a / b < c / d);
    let scale = 2. / (a / b + c / d);
    for side in [0, 1] {
        let bank = build(scale, side);
        let initial = logits(&bank);
        let full = bank.refine_chart(&ids, [1, 3], radius).unwrap();
        let unrestricted = logits(&full.bank);
        assert!(initial[1] > initial[0] && unrestricted[1] < unrestricted[0]);
        assert_eq!(
            (full.trials, full.applied_radius, full.retained_margin),
            (1, radius, None)
        );
        let ranked = |retain| {
            bank.refine_chart_ranked(&ids, [1, 3], (&refs, [2, 2]), None, radius, retain)
                .unwrap()
        };
        #[cfg(not(target_arch = "wasm32"))]
        decoder::work_counts::take();
        let safe = ranked(0.);
        #[cfg(not(target_arch = "wasm32"))]
        assert_eq!(decoder::work_counts::take()[1], 2); // one backward through two blocks
        assert!(safe.applied && safe.proposal < safe.before);
        assert!((2..=5).contains(&safe.trials));
        assert_eq!(safe.rank_rejections, safe.trials - 1);
        assert_eq!(
            safe.applied_radius,
            radius / (1 << (safe.trials - 1)) as f64
        );
        assert_eq!(
            safe.bank.forward_passes() - bank.forward_passes(),
            2 + 2 * safe.trials
        );
        assert_eq!((safe.bank.refinements(), bank.refinements()), (1, 0));
        let after = logits(&safe.bank);
        assert!(after[1] > after[0]);
        let gap = |z: [f32; 2]| f64::from(z[1]) - f64::from(z[0]);
        assert_eq!(safe.retained_margin, Some(gap(after) / gap(initial)));
        let direct = bank
            .refine_chart(&ids, [1, 3], safe.applied_radius)
            .unwrap();
        assert_eq!(direct.proposal, safe.proposal);
        let params = |b: &ProductMetricBank| {
            let (a, b) = b.recall(&[1]).unwrap();
            [a, b][side].parameters().to_vec()
        };
        assert_eq!(params(&direct.bank), params(&safe.bank));
        let frozen = ranked(1.);
        assert!(!frozen.applied && frozen.proposal < frozen.before);
        assert_eq!(
            (frozen.trials, frozen.rank_rejections, frozen.applied_radius),
            (5, 5, 0.)
        );
        assert_eq!(frozen.bank.forward_passes() - bank.forward_passes(), 12);
        assert_eq!(params(&frozen.bank), params(&bank));
        assert_eq!(logits(&frozen.bank), initial);
        assert_eq!(logits(&bank), initial);
    }
}

#[test]
fn steered_rank_step_matches_finite_differences_at_the_same_radius() {
    let (m, neutral, p, gate) = turn_with_anchor(0.25, 1, [0.6, -0.6, 0.8, 0.8]);
    let moving = complex_factor(&m, &neutral, &p).with_chart_source(CausalEmbeddingSource::Token);
    let ids = [0, 1, 0];
    let refs = [2, 1, 2, 1];
    let step = RankedChartStep {
        radius: 0.0625,
        retain: 0.,
        max_unseen_norm: Some(1.),
        margin_steering: 1.,
    };
    for (side, l, r) in [(0, &moving, &neutral), (1, &neutral, &moving)] {
        let bank = l
            .with_query_policy(&gate)
            .unwrap()
            .product(r)
            .unwrap()
            .policy_bank(side, 1, true)
            .unwrap()
            .step(&ids, [1, 3], [0.; 2])
            .unwrap();
        let (a, b) = bank.recall(&[1]).unwrap();
        let pair = a.product(&b).unwrap();
        let chart = [&a, &b][side];
        let fit = |config| {
            bank.refine_chart_ranked_step(&ids, [1, 3], (&refs, [2, 2]), None, config)
                .unwrap()
        };
        let ordinary = fit(RankedChartStep {
            margin_steering: 0.,
            ..step
        });
        assert!(
            ordinary.applied
                && ordinary.margin_cosine.is_none()
                && ordinary.margin_gradient_norm.is_none()
        );
        assert_eq!(ordinary.bank.forward_passes() - bank.forward_passes(), 4);
        #[cfg(not(target_arch = "wasm32"))]
        decoder::work_counts::take();
        let guided = fit(step);
        #[cfg(not(target_arch = "wasm32"))]
        assert_eq!(decoder::work_counts::take()[1], 2); // two pullbacks through the last block
        assert!(guided.applied && guided.proposal < guided.before);
        assert_eq!(
            (guided.trials, guided.applied_radius),
            (1, ordinary.applied_radius)
        );
        assert_eq!(guided.bank.forward_passes() - bank.forward_passes(), 5);
        assert_eq!(guided.margin_conflicts, None);
        // Duplicating a reference changes neither the direction nor the
        // decoder work. The two initial negative cosines are counted.
        let both = bank
            .refine_chart_ranked_step(
                &ids,
                [1, 3],
                (&refs, [2, 2]),
                None,
                RankedChartUpdate::PerPrompt(step),
            )
            .unwrap();
        assert_eq!(both.margin_conflicts, Some(2));
        assert_eq!(both.applied_radius, guided.applied_radius);
        assert_eq!(both.bank.forward_passes(), guided.bank.forward_passes());
        assert!((both.margin_cosine.unwrap() - guided.margin_cosine.unwrap()).abs() < 1e-6);
        assert!((both.gradient_norm / guided.gradient_norm - 1.).abs() < 1e-6);
        assert_eq!(both.proposal, guided.proposal);
        let measure = |i, delta| {
            let mut params = chart.parameters().to_vec();
            params[i] += delta;
            let other = m
                .metric_encoder(chart.config(), params, chart.raw_gain().to_vec())
                .unwrap()
                .with_chart_source(CausalEmbeddingSource::Token)
                .with_product_metric(chart.product_metric())
                .unwrap();
            let test = if side == 0 {
                other.with_query_policy(&gate).unwrap().product(&b).unwrap()
            } else {
                a.product(&other).unwrap()
            };
            let mut z = test
                .forward(&[2, 1], [1, 2], true)
                .unwrap()
                .logits
                .data()
                .to_vec();
            z.sort_by(|x, y| y.total_cmp(x));
            f64::from(z[1]) - f64::from(z[0])
        };
        let h = 1. / 512.;
        let reference: Vec<_> = (0..chart.parameters().len())
            .map(|i| {
                if i % 5 == 0 {
                    0.
                } else {
                    (measure(i, h) - measure(i, -h)) / (2. * f64::from(h))
                }
            })
            .collect();
        let (left, right) = pair
            .loss_gradients(&ids, [1, 3], Some(&[-100, -100, 0]))
            .unwrap();
        let training: Vec<_> = [left, right][side]
            .gradients()
            .iter()
            .enumerate()
            .map(|(i, &g)| if i % 5 == 0 { 0. } else { f64::from(g) })
            .collect();
        let dot = |x: &[f64], y: &[f64]| x.iter().zip(y).map(|(a, b)| a * b).sum::<f64>();
        let norm = |x: &[f64]| dot(x, x).sqrt();
        let cosine = dot(&reference, &training) / (norm(&reference) * norm(&training));
        assert!((-0.99..-0.01).contains(&cosine), "{cosine}");
        assert!((guided.margin_cosine.unwrap() - cosine).abs() < 0.005);
        assert!((guided.margin_gradient_norm.unwrap() / norm(&reference) - 1.).abs() < 0.005);
        let coeff = dot(&reference, &training) / dot(&reference, &reference);
        let target: Vec<_> = training
            .iter()
            .zip(&reference)
            .map(|(g, q)| g - coeff * q)
            .collect();
        let (after_a, after_b) = guided.bank.recall(&[1]).unwrap();
        let after = [&after_a, &after_b][side];
        let change: Vec<_> = chart
            .parameters()
            .iter()
            .zip(after.parameters())
            .map(|(&x, &y)| f64::from(x) - f64::from(y))
            .collect();
        assert!((norm(&change) - step.radius).abs() < 1e-6);
        assert!(dot(&change, &target) / (norm(&change) * norm(&target)) > 0.9999);
        assert!(dot(&change, &reference).abs() < 0.005 * step.radius * norm(&reference));
        assert!(guided.retained_margin.unwrap() > ordinary.retained_margin.unwrap());
        assert_eq!(after_a.policy_parameters(), a.policy_parameters());
        let protected = bank
            .refine_chart_ranked_step(&ids, [1, 3], (&refs, [2, 2]), Some((&[2], [1, 1])), step)
            .unwrap();
        assert_eq!(protected.protected_rank, 1);
        assert!(protected.anchor_drift <= 8. * f64::from(f32::EPSILON));
        let blocked = fit(RankedChartStep {
            max_unseen_norm: Some(0.),
            ..step
        });
        assert_eq!(
            (
                blocked.visibility_rejections,
                blocked.trials,
                blocked.applied
            ),
            (5, 5, false)
        );
        let no_signal = bank
            .refine_chart_ranked_step(&ids, [1, 3], (&[1], [1, 1]), None, step)
            .unwrap();
        assert_eq!(
            (no_signal.margin_gradient_norm, no_signal.margin_cosine),
            (Some(0.), None)
        );
        for bad in [f64::NAN, f64::INFINITY, -0.01, 1.01] {
            assert!(bank
                .ranked_step_counts(
                    [1, 3],
                    [2, 2],
                    None,
                    RankedChartStep {
                        margin_steering: bad,
                        ..step
                    }
                )
                .is_err());
        }
    }
}

#[test]
fn mirrored_poincare_keys_expose_a_conflict_hidden_by_the_mean() {
    // The affine chart places tokens 0 and 2 at +1 and -1, with equal
    // distance to query 1 at the origin. Token 3 trains from +0.5.
    let (m, neutral, _, gate) = turn_with_keys(0.25, 0, [1., -1., 0.8, 0.8], [1., -1., 0.2, 0.2]);
    let chart = m
        .metric_encoder(
            MetricEncoderConfig {
                dimension: 1,
                ..neutral.config()
            },
            vec![0., 0.5, -0.5, -1.25, -1.25],
            vec![0.; 2],
        )
        .unwrap()
        .with_chart_source(CausalEmbeddingSource::Token);
    let ids = [3, 1, 0];
    let bank = neutral
        .with_query_policy(&gate)
        .unwrap()
        .product(&chart)
        .unwrap()
        .policy_bank(1, 1, true)
        .unwrap()
        .step(&ids, [1, 3], [0.; 2])
        .unwrap();
    let step = RankedChartStep {
        radius: 1. / 64.,
        retain: 0.,
        max_unseen_norm: None,
        margin_steering: 1.,
    };
    let update = |refs: &[usize], scope: &str| {
        bank.refine_chart_ranked_step(
            &ids,
            [1, 3],
            (refs, [refs.len() / 2, 2]),
            None,
            step.with_margin_scope(scope).unwrap(),
        )
        .unwrap()
    };
    let refs = [0, 1, 2, 1, 2, 1];
    let mean = update(&refs, "mean");
    let separate = update(&refs, "per_prompt");
    let unique = update(&refs[..4], "per_prompt");
    assert!(mean.margin_cosine.unwrap() > 0.);
    assert_eq!(separate.margin_conflicts, Some(1));
    assert!(separate.margin_cosine.unwrap() < 0.);
    for fit in [&mean, &separate, &unique] {
        assert_eq!(fit.metric, ProductMetric::Poincare);
        assert_eq!(fit.applied_radius, step.radius);
        assert!(fit.before > fit.proposal);
    }
    let weights =
        |fit: &ProductMetricRefinement| fit.bank.recall(&[1]).unwrap().1.parameters().to_vec();
    assert_eq!(weights(&separate), weights(&unique));
    assert_ne!(weights(&separate), weights(&mean));
    assert!(mean.retained_margin.unwrap() < 1.);
    assert!(separate.retained_margin.unwrap() > mean.retained_margin.unwrap());
    #[cfg(not(target_arch = "wasm32"))]
    decoder::work_counts::take();
    let paired = update(&refs, "paired");
    #[cfg(not(target_arch = "wasm32"))]
    assert_eq!(decoder::work_counts::take()[1], 3 * m.config.layers);
    assert_eq!(paired.applied_margin_scope, Some("per_prompt"));
    assert_eq!(paired.margin_conflicts, Some(1));
    assert_eq!((paired.trials, paired.radii_tried), (2, 1));
    assert_eq!(paired.bank.forward_passes() - bank.forward_passes(), 8);
    assert_eq!(paired.proposal, separate.proposal);
    assert_eq!(paired.retained_margin, separate.retained_margin);
    assert_eq!(weights(&paired), weights(&separate));
    // At the same radius only the second candidate clears this threshold.
    let between = (mean.retained_margin.unwrap() + separate.retained_margin.unwrap()) / 2.;
    assert!(between < 1.);
    let constrained = bank
        .refine_chart_ranked_step(
            &ids,
            [1, 3],
            (&refs, [3, 2]),
            None,
            RankedChartUpdate::Paired(RankedChartStep {
                retain: between,
                ..step
            }),
        )
        .unwrap();
    assert_eq!(constrained.rank_rejections, 1);
    assert_eq!(constrained.applied_radius, step.radius);
    assert_eq!(weights(&constrained), weights(&separate));
    let strict = bank
        .refine_chart_ranked_step(
            &ids,
            [1, 3],
            (&refs, [3, 2]),
            None,
            RankedChartUpdate::PerPrompt(RankedChartStep { retain: 1., ..step }),
        )
        .unwrap();
    if strict.applied {
        assert!(strict.retained_margin.unwrap() >= 1.);
    } else {
        assert_eq!(weights(&strict), chart.parameters());
    }
}

#[test]
fn paired_proposals_agree_with_independent_fits_on_both_factors() {
    let m = load();
    let (a, b) = factors(&m, &[&PARAMS[..], &TOKEN, &GATE].concat());
    let ids = [1, 2, 3, 4, 5, 6, 2, 3, 4, 7];
    let refs = [8, 2, 3, 4, 1, 2, 3, 4];
    let step = RankedChartStep {
        radius: 0.125,
        retain: 0.,
        max_unseen_norm: Some(1.),
        margin_steering: 0.5,
    };
    for side in 0..=1 {
        let bank = a
            .product(&b)
            .unwrap()
            .policy_bank(side, 3, true)
            .unwrap()
            .step(&ids, [2, 5], [0.25, 2.])
            .unwrap();
        let params = |b: &ProductMetricBank| {
            let (left, right) = b.recall(&refs[..4]).unwrap();
            [left, right][side].parameters().to_vec()
        };
        for anchors in [None, Some((&[2][..], [1, 1]))] {
            let run = |prompts: &[usize], update| {
                bank.refine_chart_ranked_step(
                    &ids,
                    [2, 5],
                    (prompts, [prompts.len() / 4, 4]),
                    anchors,
                    update,
                )
                .unwrap()
            };
            for config in [
                step,
                RankedChartStep { retain: 1., ..step },
                RankedChartStep {
                    max_unseen_norm: Some(0.),
                    ..step
                },
            ] {
                let mean = run(&refs, RankedChartUpdate::Mean(config));
                let per = run(&refs, RankedChartUpdate::PerPrompt(config));
                let paired = run(&refs, RankedChartUpdate::Paired(config));
                assert_eq!(paired.bank.refinements(), 1);
                assert_eq!(
                    paired.bank.forward_passes() - bank.forward_passes(),
                    4 + 2 * paired.trials
                );
                assert_eq!(paired.radii_tried, mean.radii_tried.min(per.radii_tried));
                assert!((paired.radii_tried..=2 * paired.radii_tried).contains(&paired.trials));
                assert_eq!(
                    paired.applied_radius,
                    mean.applied_radius.max(per.applied_radius)
                );
                if !mean.applied && !per.applied {
                    assert!(!paired.applied);
                    assert_eq!(paired.applied_margin_scope, None);
                    assert_eq!(params(&paired.bank), params(&bank));
                    continue;
                }
                let best = if per.applied_radius != mean.applied_radius {
                    if per.applied_radius > mean.applied_radius {
                        &per
                    } else {
                        &mean
                    }
                } else if per.retained_margin > mean.retained_margin
                    || per.retained_margin == mean.retained_margin && per.proposal < mean.proposal
                {
                    &per
                } else {
                    &mean
                };
                assert_eq!(paired.applied_margin_scope, best.applied_margin_scope);
                assert_eq!(params(&paired.bank), params(&best.bank));
                assert_eq!(paired.proposal, best.proposal);
                assert_eq!(paired.retained_margin, best.retained_margin);
                assert_eq!(paired.margin_conflicts, best.margin_conflicts);
                assert_eq!(paired.margin_gradient_norm, best.margin_gradient_norm);
                assert_eq!(paired.margin_cosine, best.margin_cosine);
                assert_eq!(paired.gradient_norm, best.gradient_norm);
                assert_eq!(paired.anchor_drift, best.anchor_drift);
                assert_eq!(paired.unseen_norm, best.unseen_norm);
                assert_eq!(paired.visible_fraction, best.visible_fraction);
            }
            let single = run(&refs[..4], RankedChartUpdate::Paired(step));
            let direct = run(&refs[..4], RankedChartUpdate::Mean(step));
            assert_eq!(params(&single.bank), params(&direct.bank));
            assert_eq!(single.bank.forward_passes(), direct.bank.forward_passes());
            assert_eq!(single.trials, single.radii_tried);
            let off = run(
                &refs,
                RankedChartUpdate::Paired(RankedChartStep {
                    margin_steering: 0.,
                    ..step
                }),
            );
            assert_eq!(off.applied_margin_scope, None);
            assert_eq!(off.trials, off.radii_tried);
            assert_eq!(
                off.bank.forward_passes() - bank.forward_passes(),
                2 + 2 * off.trials
            );
        }
    }
}

#[test]
fn per_prompt_gradients_match_single_reads_before_chart_reduction() {
    let m = load();
    let (a, b) = factors(&m, &[&PARAMS[..], &TOKEN, &GATE].concat());
    let ids = [1, 2, 3, 4, 5, 6, 2, 3, 4, 7];
    let first = [8, 2, 3, 4];
    let second = [1, 2, 3, 4];
    let step = RankedChartStep {
        radius: 0.125,
        retain: 0.,
        max_unseen_norm: Some(1.),
        margin_steering: 0.5,
    };
    assert!(step.with_margin_scope("other").is_err());
    for side in 0..=1 {
        let bank = a
            .product(&b)
            .unwrap()
            .policy_bank(side, 3, true)
            .unwrap()
            .step(&ids, [2, 5], [0.25, 2.])
            .unwrap();
        for anchors in [None, Some((&[2][..], [1, 1]))] {
            let run = |refs: &[usize], update| {
                bank.refine_chart_ranked_step(
                    &ids,
                    [2, 5],
                    (refs, [refs.len() / 4, 4]),
                    anchors,
                    update,
                )
                .unwrap()
            };
            let mean = step.with_margin_scope("mean").unwrap();
            let x = run(&first, mean);
            let y = run(&second, mean);
            let mut rows = [x, y];
            rows.sort_by(|x, y| {
                x.margin_cosine
                    .unwrap()
                    .total_cmp(&y.margin_cosine.unwrap())
            });
            let expected = rows
                .iter()
                .filter(|r| r.margin_cosine.unwrap() < 0.)
                .count();
            let separate = step.with_margin_scope("per_prompt").unwrap();
            #[cfg(not(target_arch = "wasm32"))]
            decoder::work_counts::take();
            let fit = run(&[first, second].concat(), separate);
            #[cfg(not(target_arch = "wasm32"))]
            assert_eq!(
                decoder::work_counts::take()[1],
                2 * (m.config.layers - a.config().layer)
            ); // training and reference, each replaying the suffix once
            assert_eq!(fit.margin_conflicts, Some(expected));
            assert!((fit.margin_cosine.unwrap() - rows[0].margin_cosine.unwrap()).abs() < 1e-6);
            assert!(
                (fit.margin_gradient_norm.unwrap() / rows[0].margin_gradient_norm.unwrap() - 1.)
                    .abs()
                    < 1e-6
            );
            assert_eq!(
                fit.bank.forward_passes() - bank.forward_passes(),
                3 + 2 * fit.trials
            );
            let rev = run(&[second, first].concat(), separate);
            assert_eq!(rev.margin_conflicts, Some(expected));
            assert_eq!(rev.applied_radius, fit.applied_radius);
            assert!((rev.gradient_norm / fit.gradient_norm - 1.).abs() < 1e-6);
            assert_eq!(rev.retained_margin, fit.retained_margin);
            assert_eq!(fit.protected_rank, usize::from(anchors.is_some()));
            let off = run(
                &[first, second].concat(),
                RankedChartUpdate::PerPrompt(RankedChartStep {
                    margin_steering: 0.,
                    ..step
                }),
            );
            assert_eq!(
                (off.margin_gradient_norm, off.margin_conflicts),
                (None, None)
            );
            assert_eq!(
                off.bank.forward_passes() - bank.forward_passes(),
                2 + 2 * off.trials
            );
        }
    }
}

#[test]
fn slope_limit_backtracks_on_the_rounded_endpoint_even_when_the_gap_is_fixed() {
    let (m, neutral, p, gate) = turn_with_anchor(1., 1, [-0.6, 0.6, 0.8, 0.8]);
    let moving = complex_factor(&m, &neutral, &p).with_chart_source(CausalEmbeddingSource::Token);
    let ids = [0, 1, 0];
    for side in [0, 1] {
        let (a, b) = if side == 0 {
            (&moving, &neutral)
        } else {
            (&neutral, &moving)
        };
        let bank = a
            .with_query_policy(&gate)
            .unwrap()
            .product(b)
            .unwrap()
            .policy_bank(side, 1, false)
            .unwrap()
            .step(&ids, [1, 3], [0.; 2])
            .unwrap();
        let params = |state: &ProductMetricBank| {
            let (l, r) = state.recall(&[1]).unwrap();
            [l, r][side].parameters().to_vec()
        };
        let fit = |radius, limit| {
            bank.refine_chart_ranked_with_limit(
                &ids,
                [1, 3],
                (&[1, 1], [2, 1]),
                Some((&[2], [1, 1])),
                radius,
                1.,
                limit,
            )
            .unwrap()
        };
        let ordinary = fit(0.0625, None);
        assert_eq!(
            (
                ordinary.reference_rank,
                ordinary.unseen_norm,
                ordinary.visible_fraction
            ),
            (None, None, None)
        );
        let measured = fit(0.0625, Some(2.));
        assert_eq!(params(&ordinary.bank), params(&measured.bank));
        assert_eq!(
            (measured.reference_rank, measured.protected_rank),
            (Some(1), 1)
        );
        assert!(measured.applied && measured.trials == 1);
        // Token 1 has row [0,0,1,-1]. Remove only that component from
        // each *returned* slope row to independently recover the residual.
        let mut squared = 0.;
        let mut visible = 0.;
        for (old, new) in params(&bank)
            .as_chunks::<5>()
            .0
            .iter()
            .zip(params(&measured.bank).as_chunks::<5>().0)
        {
            assert_eq!(old[0], new[0]);
            let d = |i: usize| f64::from(new[i]) - f64::from(old[i]);
            squared += d(1).powi(2) + d(2).powi(2) + (d(3) + d(4)).powi(2) / 2.;
            visible += (d(3) - d(4)).powi(2) / 2.;
        }
        let norm = measured.unseen_norm.unwrap();
        assert!(norm > 0. && (norm - squared.sqrt()).abs() < 1e-12);
        assert!(
            (measured.visible_fraction.unwrap() - (visible / (visible + squared)).sqrt()).abs()
                < 1e-12
        );
        assert_eq!(fit(0.0625, Some(norm)).applied_radius, 0.0625);
        let half = fit(0.0625, Some(norm * 0.75));
        assert_eq!(
            (half.applied_radius, half.trials, half.visibility_rejections),
            (0.03125, 2, 1)
        );
        assert_eq!((half.retained_margin, half.rank_rejections), (Some(1.), 0));
        assert_eq!(params(&half.bank), params(&fit(0.03125, None).bank));
        assert_eq!(half.bank.forward_passes() - bank.forward_passes(), 6);
        let stopped = fit(0.0625, Some(0.));
        assert_eq!(
            (stopped.applied_radius, stopped.visibility_rejections),
            (0., 5)
        );
        assert_eq!(params(&stopped.bank), params(&bank));
        assert_eq!(stopped.unseen_norm, fit(0.0625 / 16., Some(1.)).unseen_norm);
        assert_eq!(stopped.bank.forward_passes() - bank.forward_passes(), 12);
        let null = bank
            .refine_chart_ranked_with_limit(
                &ids,
                [1, 3],
                (&[1], [1, 1]),
                Some((&[0, 1], [1, 2])),
                0.125,
                0.,
                Some(0.),
            )
            .unwrap();
        assert_eq!(
            (
                null.reference_rank,
                null.unseen_norm,
                null.visible_fraction,
                null.trials
            ),
            (Some(1), None, None, 0)
        );
        for limit in [-1., f64::INFINITY, f64::NAN] {
            assert!(bank
                .ranked_refinement_counts_with_limit([1, 3], [1, 1], None, 1., 0., Some(limit))
                .is_err());
        }
    }
}

#[test]
fn rejected_rank_and_slope_trials_are_counted_independently() {
    // The projected step improves the training answer (token 0) but
    // narrows token 1's lead and moves outside both token rows.
    let (m, neutral, p, gate) = turn_with_anchor(0.125, 1, [-0.6, 0.6, 0.8, 0.8]);
    let moving = complex_factor(&m, &neutral, &p).with_chart_source(CausalEmbeddingSource::Token);
    let ids = [0, 1, 0];
    let bank = neutral
        .with_query_policy(&gate)
        .unwrap()
        .product(&moving)
        .unwrap()
        .policy_bank(1, 1, true)
        .unwrap()
        .step(&ids, [1, 3], [0.; 2])
        .unwrap();
    let result = bank
        .refine_chart_ranked_with_limit(
            &ids,
            [1, 3],
            (&[0, 1], [1, 2]),
            Some((&[2], [1, 1])),
            0.125,
            1.,
            Some(0.),
        )
        .unwrap();
    assert_eq!(result.reference_rank, Some(2));
    assert_eq!(result.protected_rank, 1);
    assert_eq!(
        (
            result.trials,
            result.rank_rejections,
            result.visibility_rejections
        ),
        (5, 5, 5)
    );
    assert!(result.proposal < result.before && !result.applied);
}

#[test]
fn reference_span_respects_the_selected_charts_token_mask() {
    let (m, neutral, p, gate) = turn_fixture(1.);
    let moving = complex_factor(&m, &neutral, &p)
        .with_chart_source(CausalEmbeddingSource::Token)
        .with_masked_chart_tokens(vec![1])
        .unwrap();
    let ids = [0, 1, 0];
    let bank = neutral
        .with_query_policy(&gate)
        .unwrap()
        .product(&moving)
        .unwrap()
        .policy_bank(1, 1, true)
        .unwrap()
        .step(&ids, [1, 3], [0.; 2])
        .unwrap();
    let result = bank
        .refine_chart_ranked_with_limit(&ids, [1, 3], (&[1], [1, 1]), None, 0.125, 0., Some(0.))
        .unwrap();
    assert_eq!(result.reference_rank, Some(0));
    assert_eq!(result.visible_fraction, Some(0.));
    assert_eq!(result.visibility_rejections, 5);
    assert!(result.unseen_norm.unwrap() > 0. && !result.applied);
}

#[test]
fn ranked_refinement_admits_only_recalled_prompts_and_composes_with_anchors() {
    let (m, neutral, p, gate) = turn_with_anchor(1., 1, [-0.6, 0.6, 0.8, 0.8]);
    let moving = complex_factor(&m, &neutral, &p).with_chart_source(CausalEmbeddingSource::Token);
    let ids = [0, 1, 0];
    let bank = neutral
        .with_query_policy(&gate)
        .unwrap()
        .product(&moving)
        .unwrap()
        .policy_bank(1, 1, false)
        .unwrap()
        .step(&ids, [1, 3], [0.; 2])
        .unwrap();
    let ranked = |refs: &[usize], shape, anchors: &[usize], dims, retain| {
        bank.refine_chart_ranked(
            &ids,
            [1, 3],
            (refs, shape),
            Some((anchors, dims)),
            0.0625,
            retain,
        )
    };
    let safe = ranked(&[1], [1, 1], &[2], [1, 1], 1.).unwrap();
    let direct = bank
        .refine_chart_protected(&ids, [1, 3], &[2], [1, 1], 0.0625)
        .unwrap();
    assert!(safe.applied);
    assert_eq!(
        (safe.trials, safe.protected_rank, safe.retained_margin),
        (1, 1, Some(1.))
    );
    assert_eq!(safe.gradient_norm, direct.gradient_norm);
    assert_eq!(safe.anchor_drift, direct.anchor_drift);
    assert_eq!(safe.proposal, direct.proposal);
    let null = ranked(&[1], [1, 1], &[0, 1], [1, 2], 0.).unwrap();
    assert!(!null.applied);
    assert_eq!(
        (null.trials, null.rank_rejections, null.retained_margin),
        (0, 0, None)
    );
    assert_eq!(null.bank.forward_passes(), bank.forward_passes() + 2);
    for retain in [-1., f64::NAN, f64::INFINITY, 1.01] {
        assert!(ranked(&[1], [1, 1], &[2], [1, 1], retain).is_err());
    }
    for (refs, shape) in [
        (vec![1, 0], [2, 1]),
        (vec![], [1, 0]),
        (vec![1], [2, 1]),
        (vec![1; 129], [129, 1]),
        (vec![usize::MAX, 1], [1, 2]),
    ] {
        assert!(ranked(&refs, shape, &[2], [1, 1], 0.).is_err());
    }
    assert!(ranked(&[1], [1, 1], &[], [1, 1], 0.).is_err());
    assert!(bank
        .ranked_refinement_counts([1, 3], [usize::MAX, 2], None, 1., 0.)
        .is_err());
}

#[test]
fn protected_refinement_projects_before_normalizing_on_either_factor() {
    let anchor = [-0.6, 0.6, 0.8, 0.8];
    let (m, neutral, p, gate) = turn_with_anchor(1., 1, anchor);
    let moving = complex_factor(&m, &neutral, &p).with_chart_source(CausalEmbeddingSource::Token);
    let ids = [0, 1, 0];
    for (side, left, right) in [(0, &moving, &neutral), (1, &neutral, &moving)] {
        let bank = left
            .with_query_policy(&gate)
            .unwrap()
            .product(right)
            .unwrap()
            .policy_bank(side, 1, true)
            .unwrap()
            .step(&ids, [1, 3], [0.; 2])
            .unwrap();
        let (a, b) = bank.recall(&[1]).unwrap();
        let before = [&a, &b][side];
        let partials = a
            .product(&b)
            .unwrap()
            .loss_gradients(&ids, [1, 3], Some(&[-100, -100, 0]))
            .unwrap();
        let grad = [&partials.0, &partials.1][side].gradients();
        let v = anchor.map(f64::from);
        let mut free = Vec::new();
        for row in grad.as_chunks::<5>().0 {
            let dot = row[1..]
                .iter()
                .zip(v)
                .map(|(&g, x)| f64::from(g) * x)
                .sum::<f64>();
            let scale = dot / v.iter().map(|x| x * x).sum::<f64>();
            free.extend(
                row[1..]
                    .iter()
                    .zip(v)
                    .map(|(&g, x)| f64::from(g) - scale * x),
            );
        }
        let norm = free.iter().map(|x| x * x).sum::<f64>().sqrt();
        let plain = bank.refine_chart(&ids, [1, 3], 0.0625).unwrap();
        assert!(norm > 0. && norm < plain.gradient_norm);
        let fit = bank
            .refine_chart_protected(&ids, [1, 3], &[2, 2], [2, 1], 0.0625)
            .unwrap();
        assert!(fit.applied && fit.proposal < fit.before);
        assert_eq!(fit.protected_rank, 1);
        assert!((fit.gradient_norm - norm).abs() < 1e-10);
        assert_eq!(fit.bank.forward_passes(), bank.forward_passes() + 2);
        let (l, r) = fit.bank.recall(&[1]).unwrap();
        let after = [&l, &r][side];
        let projected = after.parameters().as_chunks::<5>().0.iter();
        for ((new, old), g) in projected
            .zip(before.parameters().as_chunks::<5>().0)
            .zip(free.as_chunks::<4>().0)
        {
            assert_eq!(new[0], old[0]);
            for ((x, y), z) in new[1..].iter().zip(&old[1..]).zip(g) {
                let expected = (f64::from(*y) - 0.0625 * z / norm) as f32;
                assert!((*x - expected).abs() < 1e-7);
            }
        }
        let at = |c: &MetricEncoder| c.coordinates(&[2], [1, 1]).unwrap();
        let drift = at(after)
            .iter()
            .zip(at(before))
            .map(|(&x, y)| (f64::from(x) - f64::from(y)).abs())
            .fold(0., f64::max);
        assert_eq!(fit.anchor_drift, drift);
        assert!(drift <= 8. * f64::from(f32::EPSILON));
        let (l, r) = plain.bank.recall(&[1]).unwrap();
        assert_ne!(at([&l, &r][side]), at(before));

        let blocked = bank
            .refine_chart_protected(&ids, [1, 3], &[0, 1], [1, 2], 0.0625)
            .unwrap();
        assert_eq!(
            (
                blocked.protected_rank,
                blocked.gradient_norm,
                blocked.applied
            ),
            (2, 0., false)
        );
        assert_eq!(blocked.before, blocked.proposal);
        assert_eq!(blocked.bank.forward_passes(), bank.forward_passes() + 1);
        assert_eq!(blocked.bank.refinements(), 1);
        assert_eq!(bank.refinements(), 0);
        assert!(bank
            .protected_refinement_counts([1, 3], [129, 1], 0.1)
            .is_err());
        assert!(bank
            .protected_refinement_counts([1, 3], [0, 1], 0.1)
            .is_err());
        assert!(bank
            .refine_chart_protected(&ids, [1, 3], &[0], [1, 2], 0.1)
            .is_err());
        assert!(bank
            .refine_chart_protected(&ids, [1, 3], &[usize::MAX], [1, 1], 0.1)
            .is_err());
    }
}

#[test]
fn masked_anchors_preserve_the_unconstrained_update() {
    let (m, neutral, p, gate) = turn_with_anchor(1., 1, [1., -1., 0., 0.]);
    let moving = complex_factor(&m, &neutral, &p)
        .with_chart_source(CausalEmbeddingSource::Token)
        .with_masked_chart_tokens(vec![2])
        .unwrap();
    let ids = [0, 1, 0];
    let bank = neutral
        .with_query_policy(&gate)
        .unwrap()
        .product(&moving)
        .unwrap()
        .policy_bank(1, 1, false)
        .unwrap()
        .step(&ids, [1, 3], [0.; 2])
        .unwrap();
    let plain = bank.refine_chart(&ids, [1, 3], 0.0625).unwrap();
    let fit = bank
        .refine_chart_protected(&ids, [1, 3], &[2], [1, 1], 0.0625)
        .unwrap();
    assert_eq!((fit.protected_rank, fit.anchor_drift), (0, 0.));
    assert_eq!(fit.gradient_norm, plain.gradient_norm);
    assert_eq!(fit.proposal, plain.proposal);
    assert!(fit.applied);
    assert_eq!(
        fit.bank.recall(&[1]).unwrap().1.parameters(),
        plain.bank.recall(&[1]).unwrap().1.parameters()
    );
}

#[test]
fn alignment_preserves_the_bank_and_solves_the_projected_ridge_problem() {
    let mut weights = parameters();
    weights.get_mut("wte.weight").unwrap().1[..32].copy_from_slice(&[
        1., 0., 0., 0., -1., 0., 0., 0., 1., 1., 0., 0., -1., -1., 0., 0., 0., 0., 1., 0., 1., 1.,
        1., 0., 1., -1., 0., 0., -1., 1., 0., 0.,
    ]);
    let m = NativeCausalLm::from_gpt2_json(
        &serde_json::to_vec(&config()).unwrap(),
        &archive(&weights),
        Default::default(),
    )
    .unwrap();
    let (a, b) = factors(&m, &[&PARAMS[..], &TOKEN, &GATE].concat());
    let pair = a.product(&b).unwrap();
    let bank = pair
        .policy_bank(0, 2, true)
        .unwrap()
        .step(&[0, 1, 1], [1, 3], [0.25, 0.125])
        .unwrap()
        .step(&[4, 4, 0], [1, 3], [0.25, 0.125])
        .unwrap();
    let params = [
        0.125, 0.5, -1., 0.25, 0., -0.25, -0.5, 1., -0.25, 0., 1., 2., -1.,
    ];
    let search = bind(&m, &params).with_chart_source(CausalEmbeddingSource::Token);
    let saved = bank.recall(&[0, 1]).unwrap().0;
    #[cfg(not(target_arch = "wasm32"))]
    decoder::work_counts::take();
    for metric in [
        ProductMetric::Poincare,
        ProductMetric::FisherRao,
        ProductMetric::ComplexProjective,
    ] {
        let c = search.with_product_metric(metric).unwrap();
        let fit = bank.align_chart(&c, &[2, 3], &[0, 1], 0.25).unwrap();
        assert!(fit.applied && fit.proposal_squared < fit.before_squared);
        assert_eq!(
            (fit.protected_rank, fit.paired_tokens, fit.anchor_drift),
            (2, 2, 0.)
        );
        // Only feature one is free and present. Mean ridge shrinks its
        // coefficient from +/-1 to +/-(1 - 1/(1+0.25)).
        let mut expected = params[..10].to_vec();
        expected[2] = -0.2;
        expected[7] = 0.2;
        assert_eq!(fit.chart.parameters(), expected);
        assert_eq!(fit.chart.raw_gain(), c.raw_gain());
        assert_eq!(fit.chart.product_metric(), metric);
        let read = bank.recall_nearby(&[2, 3], &fit.chart, 100., 0.).unwrap();
        assert_eq!(read.source, RecallSource::Neighbor);
        assert_eq!(read.nearest_squared, Some(fit.proposal_squared));
        assert_eq!(read.left.policy_parameters(), saved.policy_parameters());
        assert_eq!(c.parameters(), &params[..10]);

        // The views disagree by +/-2 along the free axis. No registered
        // target is supplied; both endpoints move. Ridge 1 leaves 1/5.
        let views = bank.align_views(&c, &[2, 3], &[6, 7], 1.).unwrap();
        let reverse = bank.align_views(&c, &[6, 7], &[2, 3], 1.).unwrap();
        assert!(views.applied && views.proposal_squared < views.before_squared);
        assert_eq!(views.chart.parameters(), expected);
        assert_eq!(views.chart.parameters(), reverse.chart.parameters());
        assert_eq!(views.anchor_drift, 0.);
        assert_eq!(views.protected_rank, 2);
        assert_eq!(views.paired_tokens, 2);
        // Incorrect pairing differs only along the protected cue axis.
        let crossed = bank.align_views(&c, &[2, 3], &[7, 6], 1.).unwrap();
        assert!(!crossed.applied && crossed.before_squared > 0.);
        assert_eq!(crossed.chart.parameters(), c.parameters());
        assert_eq!(crossed.before_squared, crossed.proposal_squared);
    }
    // Key [4,4] is never a target. Its axis must stay fixed even when
    // present in the training alias.
    let fit = bank.align_chart(&search, &[5, 3], &[0, 1], 0.25).unwrap();
    assert!(fit.applied);
    assert_eq!(fit.chart.parameters()[3], 0.25);
    assert_eq!(fit.chart.parameters()[2], -0.3);
    let masked = search.with_masked_chart_tokens(vec![2, 3]).unwrap();
    let idle = bank.align_chart(&masked, &[2, 3], &[0, 1], 1e-300).unwrap();
    assert!(!idle.applied && idle.before_squared > 0.);
    assert_eq!(idle.chart.parameters(), masked.parameters());
    assert_eq!(idle.chart.masked_chart_tokens(), &[2, 3]);
    assert_eq!((bank.steps(), bank.contexts()), (2, 2));
    #[cfg(not(target_arch = "wasm32"))]
    assert_eq!(decoder::work_counts::take(), [0; 3]);
}

#[test]
fn alignment_rejects_bad_pairs_before_fitting() {
    let (a, b) = factors(&load(), &[&PARAMS[..], &TOKEN, &GATE].concat());
    let pair = a.product(&b).unwrap();
    let empty = pair.policy_bank(0, 2, false).unwrap();
    let global = pair
        .policy_bank(0, 0, false)
        .unwrap()
        .step(&[0, 1], [1, 2], [0.; 2])
        .unwrap();
    assert!(empty.check_alignment(&a, 2, 0.5).is_err());
    assert!(global.check_alignment(&a, 2, 0.5).is_err());
    let bank = empty.step(&[0, 1, 2], [1, 3], [0.; 2]).unwrap();
    for n in [0, 1, 3, 129, 130, usize::MAX] {
        assert!(bank.check_alignment(&a, n, 1.).is_err());
    }
    for bad in [0., -1., f64::NAN, f64::INFINITY, f64::MAX] {
        assert!(bank.check_alignment(&a, 2, bad).is_err());
    }
    assert!(bank.align_chart(&a, &[0, 1], &[0, 1], 1.).is_err());
    assert!(bank.align_chart(&a, &[2, 3], &[1, 0], 1.).is_err());
    assert!(bank.align_chart(&a, &[2, 3], &[0], 1.).is_err());
    assert!(bank
        .align_chart(&a, &[2, 3, 2, 3], &[0, 1, 0, 1], 1.)
        .is_err());
    assert!(bank.align_chart(&a, &[11, 0], &[0, 1], 1.).is_err());
    for (first, second) in [
        (&[0, 1][..], &[2, 3][..]),
        (&[2, 3], &[0, 1]),
        (&[2, 3], &[2, 3]),
        (&[2, 3], &[4]),
        (&[2, 3], &[4, 11]),
        (&[2, 3, 4, 5], &[6, 7, 6, 7]),
        (&[2, 3, 4, 5], &[4, 5, 6, 7]),
    ] {
        assert!(bank.align_views(&a, first, second, 1.).is_err());
    }
    for n in [0, 1, 3, 129, usize::MAX] {
        assert!(bank.check_view_alignment(&a, n, 1.).is_err());
    }
    assert!(bank.check_view_alignment(&a, 2, f64::NAN).is_err());
}

#[test]
fn nearby_recall_uses_position_aligned_squared_distances_without_gains() {
    use ProductMetric::*;
    use RecallSource::*;
    let (m, neutral, p, gate) = turn_at(1., 1);
    let chart = complex_factor(&m, &neutral, &p).with_chart_source(CausalEmbeddingSource::Token);
    let projective = chart.with_product_metric(ComplexProjective).unwrap();
    let squared = projective
        .chart_squared_distance(&[1., 0., 0., 0.], &[-1., 0., 0., 0.])
        .unwrap();
    assert_eq!(squared, 1.);
    let pair = neutral
        .with_query_policy(&gate)
        .unwrap()
        .product(&chart)
        .unwrap();
    let bank = pair.policy_bank(1, 2, true).unwrap();
    let read = bank.recall_nearby(&[0, 1], &chart, 0., 0.).unwrap();
    assert_eq!(
        (read.source, read.nearest_squared, read.rival_squared),
        (Empty, None, None)
    );
    let bank = bank.step(&[0, 1, 0], [1, 3], [0.125, 0.5]).unwrap();
    let exact = bank.recall_nearby(&[2, 0, 1], &chart, 0., 0.).unwrap();
    assert_eq!((exact.source, exact.nearest_squared), (Exact, None));
    let coords = chart.coordinates(&[1, 2], [1, 2]).unwrap();
    assert!(coords[0] > 0. && coords[1..].iter().all(|&x| x == 0.));
    let x = f64::from(coords[0]);
    let overlap = ((x * 0.5).exp() + 3.) / (2. * (x.exp() + 3.).sqrt());
    #[cfg(not(target_arch = "wasm32"))]
    decoder::work_counts::take();
    for (metric, square) in [
        (Poincare, (2. * x.atanh()).powi(2)),
        (FisherRao, (2. * overlap.acos()).powi(2)),
        (ComplexProjective, x * x / (1. + x * x)),
    ] {
        let c = chart.with_product_metric(metric).unwrap();
        let read = bank.recall_nearby(&[9, 0, 2], &c, 100., 0.).unwrap();
        assert_eq!((read.source, read.rival_squared), (Neighbor, None));
        let d = read.nearest_squared.unwrap();
        assert!((d - 0.5 * square).abs() < 1e-6 * square);
        assert_eq!(read.right.product_metric(), exact.right.product_metric());
        assert_eq!(
            read.left.policy_parameters(),
            exact.left.policy_parameters()
        );
        let at = bank.recall_nearby(&[0, 2], &c, d, 0.).unwrap();
        assert_eq!(at.source, Neighbor);
        let far = bank.recall_nearby(&[0, 2], &c, d * 0.99, 0.).unwrap();
        assert_eq!(far.source, Distant);
        assert_eq!(far.right.product_metric(), chart.product_metric());
        assert_eq!(
            far.left.policy_parameters(),
            bank.recall(&[0, 2]).unwrap().0.policy_parameters()
        );
    }
    for invalid in [f64::NAN, f64::INFINITY, -0.5] {
        assert!(bank.recall_nearby(&[0, 1], &chart, invalid, 0.).is_err());
        assert!(bank.recall_nearby(&[0, 1], &chart, 0., invalid).is_err());
    }
    assert!(bank.recall_nearby(&[11, 0, 1], &chart, 0., 0.).is_err());
    assert!(bank.recall_nearby(&[1], &chart, 0., 0.).is_err());
    assert_eq!((bank.steps(), bank.contexts()), (1, 1));
    #[cfg(not(target_arch = "wasm32"))]
    assert_eq!(decoder::work_counts::take(), [0; 3]);
}

#[test]
fn nearby_recall_competes_between_metrics_not_duplicate_votes() {
    use RecallSource::*;
    let (m, neutral, p, gate) = turn_at(1., 1);
    let chart = complex_factor(&m, &neutral, &p).with_chart_source(CausalEmbeddingSource::Token);
    for side in [0, 1] {
        let (a, b) = if side == 0 {
            (&chart, &neutral)
        } else {
            (&neutral, &chart)
        };
        let pair = a.with_query_policy(&gate).unwrap().product(b).unwrap();
        let mut bank = pair.policy_bank(side, 1, true).unwrap();
        for ids in [[0, 1, 0], [0, 2, 2], [0, 3, 2]] {
            bank = bank.step(&ids, [1, 3], [0.125, 0.5]).unwrap();
        }
        let metric = |r: &ProductMetricRecall| [&r.left, &r.right][side].product_metric();
        let get = |id, c: &MetricEncoder, gap| bank.recall_nearby(&[id], c, 100., gap).unwrap();
        let one = get(1, &chart, 0.);
        let two = get(2, &chart, 0.);
        assert_ne!(metric(&one), metric(&two));
        assert_eq!(metric(&two), metric(&get(3, &chart, 0.)));
        let accepted = get(4, &chart, 0.);
        assert_eq!(
            (accepted.source, accepted.nearest_squared),
            (Neighbor, Some(0.))
        );
        assert_eq!(metric(&accepted), metric(&two));
        assert_eq!(
            accepted.left.policy_parameters(),
            two.left.policy_parameters()
        );
        let gap = accepted.rival_squared.unwrap();
        assert!(gap > 0.);
        assert_eq!(get(4, &chart, gap).source, Ambiguous);
        let masked = chart.with_masked_chart_tokens(vec![1]).unwrap();
        let tied = get(4, &masked, 0.);
        assert_eq!((tied.source, tied.rival_squared), (Ambiguous, Some(0.)));
        assert_eq!(metric(&tied), chart.product_metric());
        assert_eq!(get(1, &masked, gap).source, Exact);
    }
}

#[test]
fn bank_admits_one_context_per_batch_and_never_evicts_silently() {
    let m = load();
    let (left, right) = factors(&m, &[&PARAMS[..], &TOKEN, &ENERGY].concat());
    let pair = left.product(&right).unwrap();
    assert!(pair.policy_bank(2, 1, true).is_err());
    assert!(pair.policy_bank(0, 9, true).is_err());
    let mut bank = pair.policy_bank(1, 3, true).unwrap();
    #[cfg(not(target_arch = "wasm32"))]
    decoder::work_counts::take();
    assert!(bank.step(&IDS, [2, 5], [0.; 2]).is_err());
    assert!(bank.step(&[0, 1, 2], [1, 3], [0.; 2]).is_err());
    assert!(bank.step(&[], [0, 4], [0.; 2]).is_err());
    assert!(bank.step(&[0, 1, 2, usize::MAX], [1, 4], [0.; 2]).is_err());
    assert!(bank.step(&[0, 1, 2, 3], [1, 4], [-1., 0.]).is_err());
    assert!(bank.recall(&[0, 1]).is_err());
    assert!(bank.recall(&[usize::MAX, 0, 1, 2]).is_err());
    #[cfg(not(target_arch = "wasm32"))]
    assert_eq!(decoder::work_counts::take(), [0; 3]);
    for i in 0..256 {
        let ids = [i / 100, (i / 10) % 10, i % 10, 0];
        bank = bank.step(&ids, [1, 4], [0.; 2]).unwrap();
    }
    assert_eq!(bank.contexts(), 256);
    assert!(bank.step(&[2, 5, 6, 0], [1, 4], [0.; 2]).is_err());
    let again = bank.step(&[0, 0, 0, 1], [1, 4], [0.; 2]).unwrap();
    assert_eq!(again.contexts(), 256);
    assert_eq!(again.steps(), 257);
    assert_eq!(again.forward_passes(), 257);
}

#[test]
fn tracking_uses_one_policy_pullback_and_the_incoming_gate_on_both_sides() {
    let (m, neutral, p, gate) = turn_at(1., 1);
    let moving = complex_factor(&m, &neutral, &p).with_chart_source(CausalEmbeddingSource::Token);
    let ids = [0, 1, 0, 0, 1, 2];
    let rates = [0.125, 0.5];
    let mut switched = false;
    for (side, l, r) in [(0, &moving, &neutral), (1, &neutral, &moving)] {
        let pair = l.with_query_policy(&gate).unwrap().product(r).unwrap();
        let initial = pair.track_metric_policy(side, 0.).unwrap();
        for cost in [0., 0.02, 1e6] {
            let mut state = pair.track_metric_policy(side, cost).unwrap();
            let mut count = 0;
            for y in [0, 2, 2, 0, 0, 2] {
                let targets = [-100, -100, y, -100, -100, y];
                let labels = Some(&targets[..]);
                let old = state.left().product(state.right()).unwrap();
                let (a, _, choice) = old
                    .select_metric_gradients(&ids, [2, 3], labels, side)
                    .unwrap();
                #[cfg(not(target_arch = "wasm32"))]
                {
                    decoder::work_counts::take();
                    MetricEncoder::take_training_columns();
                }
                let next = state.step(&ids, [2, 3], labels, rates).unwrap();
                let n = next.metrics().len();
                let selected = next.selected();
                let work = n + usize::from(selected + 1 != n);
                #[cfg(not(target_arch = "wasm32"))]
                {
                    assert_eq!(decoder::work_counts::take(), [1 + work, 1, work]);
                    assert_eq!(MetricEncoder::take_training_columns(), [0; 2]);
                }
                assert_eq!(next.forward_passes(), state.forward_passes() + work);
                assert_eq!(next.steps(), state.steps() + 1);
                assert_eq!(next.target_tokens(), 2);
                assert_eq!(next.losses(), choice.losses);
                assert_eq!(next.metrics(), choice.metrics);
                if cost == 0. {
                    assert_eq!(selected, choice.selected);
                    assert_eq!(
                        next.left().policy_parameters(),
                        a.sgd_policy(rates[0], rates[1])
                            .unwrap()
                            .policy_parameters()
                    );
                } else if cost > 100. {
                    assert_eq!(selected, 0);
                }
                if selected != 0 {
                    switched = true;
                    count += 1;
                    assert_eq!(next.credit(), vec![0.; n]);
                }
                assert_eq!(next.switches(), count);
                let metric = choice.metrics[selected];
                let fixed = if side == 0 {
                    state
                        .left()
                        .with_product_metric(metric)
                        .unwrap()
                        .product(state.right())
                } else {
                    state
                        .left()
                        .product(&state.right().with_product_metric(metric).unwrap())
                }
                .unwrap();
                let loss = fixed.loss_gradients(&ids, [2, 3], labels).unwrap().0;
                let expected = loss.sgd_policy(rates[0], rates[1]).unwrap();
                assert_eq!(
                    next.left().policy_parameters(),
                    expected.policy_parameters()
                );
                assert_eq!([next.left(), next.right()][side].product_metric(), metric);
                state = next;
            }
        }
        assert_eq!(initial.steps(), 0);
        assert!(initial.losses().is_empty());
        assert_eq!(
            initial.left().policy_parameters(),
            l.with_query_policy(&gate).unwrap().policy_parameters()
        );
    }
    assert!(switched);
}

#[test]
fn tracking_rejects_bad_inputs_before_decoder_work_and_keeps_single_candidate() {
    let m = load();
    let (left, right) = factors(&m, &[&PARAMS[..], &TOKEN, &ENERGY].concat());
    let pair = left.product(&right).unwrap();
    for cost in [-1., f64::INFINITY, f64::NAN] {
        assert!(pair.track_metric_policy(1, cost).is_err());
    }
    assert!(pair.track_metric_policy(2, 0.).is_err());
    let t = pair.track_metric_policy(1, 1.).unwrap();
    #[cfg(not(target_arch = "wasm32"))]
    decoder::work_counts::take();
    for rates in [[-1., 0.], [0., f64::NAN], [0., 1e-100]] {
        assert!(t.step_input_count([2, 5], false, rates).is_err());
        assert!(t.step(&IDS, [2, 5], None, rates).is_err());
    }
    assert!(t.step(&IDS, [2, 5], Some(&[-100; 10]), [0.; 2]).is_err());
    #[cfg(not(target_arch = "wasm32"))]
    assert_eq!(decoder::work_counts::take(), [0; 3]);
    let next = t.step(&IDS, [2, 5], None, [0.; 2]).unwrap();
    assert_eq!(next.metrics(), [ProductMetric::Poincare]);
    assert_eq!(next.forward_passes(), 1);
    assert_eq!(next.credit(), [0.]);
    assert_eq!(next.switches(), 0);
}

#[test]
fn metric_budget_matches_direct_training_at_decision_and_final_updates() {
    let (m, neutral, p, gate) = turn_at(1., 1);
    let moving = complex_factor(&m, &neutral, &p)
        .with_chart_source(CausalEmbeddingSource::Token)
        .with_masked_chart_tokens(vec![2])
        .unwrap();
    let ids = [0, 1, 0, 0, 1, 2];
    let targets = [-100, -100, 2, -100, 1, -100];
    let labels = Some(&targets[..]);
    let rates = [0.125, 0.5];
    for (side, l, r) in [(0, &moving, &neutral), (1, &neutral, &moving)] {
        let left = l.with_query_policy(&gate).unwrap();
        let pair = left.product(r).unwrap();
        for budget in [3, 4, 8, 16, 24] {
            #[cfg(not(target_arch = "wasm32"))]
            decoder::work_counts::take();
            let run = pair
                .budget_metric_policy(&ids, [2, 3], labels, side, budget, rates)
                .unwrap();
            let search = &run.search;
            let f = run.forward_passes();
            #[cfg(not(target_arch = "wasm32"))]
            assert_eq!(decoder::work_counts::take(), [1 + f, budget, f]);
            assert_eq!(run.backward_passes(), budget);
            assert_eq!(f, budget + 3 - usize::from(run.reused_endpoint));
            let n = search.updates[search.selected];
            assert_eq!(run.horizons.len(), n + 1);
            assert_eq!(run.horizons[0], budget / 3);
            assert_eq!(run.reused_endpoint, n < run.horizons[n]);
            assert!(run.horizons.windows(2).all(|p| p[0] <= p[1] && p[1] <= 8));
            let metric = search.metrics[search.selected];
            let (mut control, right) = if side == 0 {
                (left.with_product_metric(metric).unwrap(), r.clone())
            } else {
                (left.clone(), r.with_product_metric(metric).unwrap())
            };
            assert_eq!(run.right().product_metric(), right.product_metric());
            let start = search.updates[..search.selected].iter().sum::<usize>() + search.selected;
            if let Some(&first) = run.continuation.first() {
                assert_eq!(first, search.trace[start + n]);
            }
            for (step, &ce) in search.trace[start..start + n]
                .iter()
                .chain(&run.continuation)
                .enumerate()
            {
                if step == n {
                    assert_eq!(search.left.policy_parameters(), control.policy_parameters());
                }
                let loss = control
                    .product(&right)
                    .unwrap()
                    .loss_gradients(&ids, [2, 3], labels)
                    .unwrap()
                    .0;
                assert_eq!(loss.loss, ce);
                control = loss.sgd_policy(rates[0], rates[1]).unwrap();
            }
            assert_eq!(run.left.policy_parameters(), control.policy_parameters());
            if budget == 3 {
                assert!(run.continuation.is_empty());
                assert_eq!(search.left.policy_parameters(), control.policy_parameters());
            }
        }
    }
}

#[test]
fn metric_fit_accepts_frozen_energy_and_rejects_bad_plans_before_decoding() {
    let m = load();
    let (left, right) = factors(&m, &[&PARAMS[..], &TOKEN, &ENERGY].concat());
    let pair = left.product(&right).unwrap();
    let fit = pair
        .fit_metric_policy(&IDS, [2, 5], None, 1, 8, [0.; 2])
        .unwrap();
    assert_eq!(fit.metrics, [ProductMetric::Poincare]);
    assert_eq!(fit.selected, 0);
    assert_eq!(fit.trace, vec![fit.losses[0]; 9]);
    assert_eq!(fit.left.policy_parameters(), left.policy_parameters());
    let initial = pair
        .select_metric_gradients(&IDS, [2, 5], None, 0)
        .unwrap()
        .2;
    let frozen = pair
        .fit_metric_policy(&IDS, [2, 5], None, 0, 1, [0.; 2])
        .unwrap();
    assert_eq!(frozen.losses, initial.losses);
    assert_eq!(frozen.selected, initial.selected);
    #[cfg(not(target_arch = "wasm32"))]
    decoder::work_counts::take();
    for (side, steps, rates) in [
        (2, 1, [0.; 2]),
        (1, 0, [0.; 2]),
        (0, 9, [0.; 2]),
        (0, usize::MAX, [0.; 2]),
        (1, 1, [-1., 0.]),
        (1, 1, [0., f64::NAN]),
        (0, 1, [f64::MAX, 1.]),
        (1, 2, [0., 1e-100]),
    ] {
        assert!(pair
            .metric_fit_input_count([2, 5], false, side, steps, rates)
            .is_err());
        assert!(pair
            .fit_metric_policy(&IDS, [2, 5], None, side, steps, rates)
            .is_err());
        assert!(pair
            .race_metric_policy(&IDS, [2, 5], None, side, steps, rates)
            .is_err());
    }
    assert!(pair
        .fit_metric_policy(&IDS, [2, 5], Some(&[-100; 10]), 0, 1, [0., 1.])
        .is_err());
    for (side, budget, rates) in [
        (0, 2, [0.; 2]),
        (1, 0, [0.; 2]),
        (1, 25, [0.; 2]),
        (0, usize::MAX, [0.; 2]),
        (0, 3, [0., -1.]),
    ] {
        assert!(pair
            .metric_budget_input_count([2, 5], false, side, budget, rates)
            .is_err());
        assert!(pair
            .budget_metric_policy(&IDS, [2, 5], None, side, budget, rates)
            .is_err());
    }
    #[cfg(not(target_arch = "wasm32"))]
    assert_eq!(decoder::work_counts::take(), [0; 3]);
}

#[test]
fn metric_choice_filters_only_by_dimension_and_preflights_every_backward() {
    use ProductMetric::*;
    let m = load();
    let (left, _) = factors(&m, &[&PARAMS[..], &TOKEN, &GATE].concat());
    let pair = |dimension| {
        let right = m
            .metric_encoder(
                MetricEncoderConfig {
                    dimension,
                    ..left.config()
                },
                vec![0.; dimension * 5],
                vec![0.; 2],
            )
            .unwrap();
        left.product(&right).unwrap()
    };
    for (d, expected) in [(1, vec![Poincare]), (3, vec![Poincare, FisherRao])] {
        let (a, b, c) = pair(d)
            .select_metric_gradients(&IDS, [2, 5], None, 1)
            .unwrap();
        assert_eq!(c.metrics, expected);
        assert_eq!(c.selected, 0);
        assert_eq!(c.losses, vec![a.loss; c.metrics.len()]);
        assert_eq!(b.loss, a.loss);
        let race = pair(d)
            .race_metric_policy(&IDS, [2, 5], None, 1, 3, [0.; 2])
            .unwrap();
        assert_eq!(race.metrics, expected);
        assert_eq!(race.updates, vec![3; expected.len()]);
        assert_eq!(race.trace, vec![a.loss; 4 * expected.len()]);
        assert_eq!(race.selected, 0);
        for b in expected.len()..=24 {
            let run = pair(d)
                .budget_metric_policy(&IDS, [2, 5], None, 1, b, [0.; 2])
                .unwrap();
            let h = (b / expected.len()).min(8);
            let n = if d == 1 { 0 } else { h };
            assert_eq!(run.search.updates, vec![n; expected.len()]);
            assert_eq!(run.horizons, vec![h; n + 1]);
            assert_eq!(run.search.selected, 0);
            assert_eq!(run.reused_endpoint, d == 1);
            assert_eq!(run.continuation, vec![a.loss; b - n * expected.len()]);
            assert_eq!(run.backward_passes(), b);
        }
    }
    #[cfg(not(target_arch = "wasm32"))]
    decoder::work_counts::take();
    let large = pair(1024);
    assert!(large.loss_input_count([2, 5], true).is_ok());
    assert!(large.metric_selection_input_count([2, 5], true, 1).is_err());
    assert!(large
        .metric_fit_input_count([2, 5], true, 1, 2, [0., 1.])
        .is_err());
    assert!(large
        .select_metric_gradients(&IDS, [2, 5], Some(&LABELS), 1)
        .is_err());
    assert!(pair(2)
        .select_metric_gradients(&IDS, [2, 5], None, 2)
        .is_err());
    assert!(pair(2)
        .select_metric_gradients(&IDS, [2, 5], Some(&[-100; 10]), 1)
        .is_err());
    #[cfg(not(target_arch = "wasm32"))]
    assert_eq!(decoder::work_counts::take(), [0; 3]);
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
