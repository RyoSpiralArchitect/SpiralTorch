// SPDX-License-Identifier: AGPL-3.0-or-later
use super::*;
use crate::geometry_artifact::AttentionValueRoute;

#[path = "query_geometry/batch_tests.rs"]
mod batches;
#[path = "query_geometry/blend_tests.rs"]
mod blend;
#[path = "query_geometry/joint_tests.rs"]
mod joint;

#[path = "query_geometry/centered_tests.rs"]
mod centered;
#[path = "query_energy_tests.rs"]
mod energy;
#[path = "query_geometry/metric_tests.rs"]
mod metric;
#[path = "query_geometry/paired_tests.rs"]
mod paired;
#[path = "query_geometry/pivot_tests.rs"]
mod pivot;

fn cfg(layer: usize) -> QueryGeometryConfig {
    QueryGeometryConfig {
        layer,
        curvature: -0.75,
        radius: 0.9,
        raw_gain: -0.25,
        decay: 0.5,
    }
}
const PARAMS: [f32; 6] = [0.2, 0.75, -0.25, -0.375, -0.5, 0.875];
const IDS: [usize; 6] = [2, 4, 1, 8, 6, 3];

#[test]
fn head_local_scores_match_radial_distances_and_the_previous_mean() {
    let gate = load()
        .query_geometry(
            QueryGeometryConfig {
                layer: 0,
                curvature: -1.,
                radius: 0.75,
                raw_gain: 0.,
                decay: 0.25,
            },
            vec![0., 1., 0., 0., 0., 1.],
        )
        .unwrap();
    let mut pass = query_geometry::QueryPass::new(&gate, [1, 3], None, false).unwrap();
    // Head 0: origin, bounded x = 0.6, origin. Head 1 never leaves the origin.
    let scores = pass
        .route(&[0., 0., 0.75, 0., 0., 0., 0., 0., 0., 0., 0., 0.])
        .unwrap();
    let r = 0.45_f64;
    let score = |z: f64| {
        let p = 1. / (1. + (-z).exp());
        (-std::f64::consts::LN_2 * 4. * (p * r.atanh().powi(2) + (1. - p) * r * r)) as f32
    };
    // D(0,r) = 2 atanh(r). With 25% retained, the return query sees 0.75*0.6.
    close(
        &scores[..9],
        &[0., 0., 0., score(0.6), 0., 0., 0., score(-0.45), 0.],
    );
    close(&scores[9..], &[0.; 9]);
}

#[test]
fn signed_source_uses_bounded_head_axis_and_keeps_the_innovation_gate() {
    let m = load();
    let params = vec![3f32.ln(), 0., 0., 3f32.ln(), 0., 0.];
    let metric = m
        .query_geometry(
            QueryGeometryConfig {
                raw_gain: 0.,
                ..cfg(0)
            },
            params,
        )
        .unwrap();
    let axis = metric.with_signed_source_axis(1).unwrap();
    let mut pass = query_geometry::QueryPass::new(&axis, [1, 2], None, false).unwrap();
    let scores = pass
        .route(&[0., 0.75, 0., -0.75, 0.75, 0., 0., 0.])
        .unwrap();
    // Channel 0 mass = 3/4. Signed pair mixture = -0.5 ln(2) u_source.
    let x = 0.3 * std::f32::consts::LN_2;
    close(scores, &[-x, 0., -x, x, 0., 0., 0., 0.]);
    assert_eq!(metric.source_axis(), None);
    assert!(metric.with_signed_source_axis(2).is_err());
    assert!(metric.with_signed_source_axis(usize::MAX).is_err());
    let gate = m.query_geometry(cfg(0), PARAMS.to_vec()).unwrap();
    let signed = gate.with_signed_source_axis(1).unwrap();
    let read = signed.forward(&IDS, [1, 6], false).unwrap();
    let normal = gate.forward(&IDS, [1, 6], false).unwrap();
    assert_eq!(normal.weights, read.weights);
    assert_ne!(normal.logits.data(), read.logits.data());
    let other = m
        .query_geometry(
            QueryGeometryConfig {
                radius: 0.2,
                curvature: -3.,
                ..cfg(0)
            },
            PARAMS.to_vec(),
        )
        .unwrap()
        .with_signed_source_axis(1)
        .unwrap();
    assert_eq!(
        read.logits.data(),
        other.forward(&IDS, [1, 6], false).unwrap().logits.data()
    );
    let neutral = m
        .query_geometry(cfg(0), vec![0.; 6])
        .unwrap()
        .with_signed_source_axis(0)
        .unwrap();
    close(
        neutral.forward(&IDS, [1, 6], true).unwrap().logits.data(),
        m.next_token_logits(&IDS).unwrap().data(),
    );
}

#[test]
fn signed_history_budgets_one_coordinate_per_head_but_full_mean() {
    // 16 KV + 2 signed values per step; 4 mean + 6 params + 4 controls + 1 axis + 4 probabilities.
    let gate = load()
        .query_geometry(cfg(0), PARAMS.to_vec())
        .unwrap()
        .with_signed_source_axis(0)
        .unwrap();
    assert!(gate.prefill(IDS[..2].to_vec(), 54).is_err());
    let root = gate.prefill(IDS[..2].to_vec(), 55).unwrap();
    assert_eq!(root.cache_values(), 55);
    assert!(root.with_suffix(&IDS[2..3]).is_err());
    let root = gate.prefill(IDS[..2].to_vec(), 126).unwrap();
    assert!(root.with_suffix(&IDS[2..]).is_err());
    let root = gate.prefill(IDS[..2].to_vec(), 127).unwrap();
    let branch = root.with_suffix(&IDS[2..]).unwrap();
    assert_eq!(branch.cache_values(), 127);
    assert_eq!(root.cache_values(), 55);
    close(
        branch.logit_values(),
        gate.forward(&IDS, [1, 6], true).unwrap().logits.data(),
    );
}

#[test]
fn causal_gate_responds_to_history_with_the_current_query_fixed() {
    // At block zero, embeddings for equal token and position give the same Q.
    let m = load();
    let read = |weights: Vec<f32>, ids: &[usize]| {
        m.query_geometry(cfg(0), weights)
            .unwrap()
            .forward(ids, [1, 4], false)
            .unwrap()
    };
    let base = read(PARAMS.to_vec(), &IDS[..4]);
    let changed = read(PARAMS.to_vec(), &[5, 4, 1, 8]);
    let future = read(PARAMS.to_vec(), &[2, 4, 1, 9]);
    for head in 0..2 {
        let offset = head * 8;
        assert_eq!(
            &base.weights[offset..offset + 6],
            &future.weights[offset..offset + 6]
        );
        assert_eq!(
            &base.weights[offset..offset + 2],
            &changed.weights[offset..offset + 2]
        );
        assert!((base.weights[offset + 6] - changed.weights[offset + 6]).abs() > 1e-6);
    }
    close(&base.logits.data()[..33], &future.logits.data()[..33]);
    let flat = read(vec![0.; 6], &IDS[..4]);
    assert_eq!(flat.weights, vec![0.5; 16]);
    assert_ne!(base.logits.data(), flat.logits.data());
    let joined = m
        .query_geometry(cfg(0), PARAMS.to_vec())
        .unwrap()
        .forward(&[2, 4, 1, 8, 5, 4, 1, 8], [2, 4], false)
        .unwrap();
    close(&joined.logits.data()[44..], changed.logits.data());
    assert_eq!(joined.weights, [base.weights, changed.weights].concat());
}

fn gradient_model() -> NativeCausalLm {
    let mut weights = parameters();
    // The generic sinusoidal QKV fixture has nearly collinear projections.
    // Give each channel its own axis and keep Q off the ball boundary.
    for (i, v) in weights
        .get_mut("wte.weight")
        .unwrap()
        .1
        .iter_mut()
        .enumerate()
    {
        *v = ((i * i + 3 * i + 7) % 23) as f32 / 24. - 0.5;
    }
    for layer in 0..2 {
        let qkv = &mut weights
            .get_mut(&format!("h.{layer}.attn.c_attn.weight"))
            .unwrap()
            .1;
        for (j, row) in qkv.chunks_exact_mut(12).enumerate() {
            row.fill(0.);
            row[j] = 0.6;
            row[4 + j] = 0.25;
            row[8 + j] = 0.45;
        }
        let output = &mut weights
            .get_mut(&format!("h.{layer}.attn.c_proj.weight"))
            .unwrap()
            .1;
        for (j, row) in output.chunks_exact_mut(4).enumerate() {
            row.fill(0.);
            row[j] = 0.35;
        }
    }
    NativeCausalLm::from_gpt2_json(
        &serde_json::to_vec(&config()).unwrap(),
        &archive(&weights),
        Default::default(),
    )
    .unwrap()
}

#[test]
fn masked_gradient_tracks_the_true_objective_per_head_and_layer() {
    let m = gradient_model();
    for (layer, axis) in [(0, None), (1, None), (0, Some(0)), (1, Some(1))] {
        let m = m.with_key_lag(CausalLmKeyLag { layer, lag: 1 }).unwrap();
        let m = value_read_gate::placed(&m, AttentionValueRoute::Attention, 0.7);
        let ids = [2, 4, 1, 8, 6, 1, 5, 2, 3, 7];
        let labels = [-100, -100, 1, -100, 6, -100, -100, -100, 3, 7];
        let build = |params: &[f32]| {
            let gate = m.query_geometry(cfg(layer), params.to_vec()).unwrap();
            match axis {
                None => gate,
                Some(i) => gate.with_signed_source_axis(i).unwrap(),
            }
        };
        let gate = build(&PARAMS);
        let objective = |params: &[f32]| {
            let read = build(params)
                .forward(&[2, 4, 1, 8, 1, 5, 2, 3], [2, 4], false)
                .unwrap();
            let mut total = 0.;
            for (row, id) in [(1, 1), (3, 6), (6, 3), (7, 7)] {
                let z = &read.logits.data()[row * 11..(row + 1) * 11];
                total += z.iter().map(|&v| f64::from(v).exp()).sum::<f64>().ln() - f64::from(z[id]);
            }
            total / 4.
        };
        let result = gate.loss_gradients(&ids, [2, 5], Some(&labels)).unwrap();
        assert_eq!(result.target_tokens, 4);
        assert!((objective(&PARAMS) - f64::from(result.loss)).abs() < 5e-7);
        assert_eq!(result.gradients().len(), 6);
        for head in result.gradients().chunks_exact(3) {
            assert!(head[1..].iter().any(|v| v.abs() > 1e-5), "{head:?}");
        }
        for (i, &value) in result.gradients().iter().enumerate() {
            let (mut plus, mut minus) = (PARAMS, PARAMS);
            plus[i] += 0.01;
            minus[i] -= 0.01;
            let numeric = (objective(&plus) - objective(&minus)) / 0.02;
            assert!(
                (numeric - f64::from(value)).abs() < 4e-6 + numeric.abs() * 0.002,
                "layer {layer} parameter {i}: {value} vs {numeric}"
            );
        }
        let updated = result.sgd(8.).unwrap();
        let offsets = result.sgd_intercepts(8.).unwrap();
        assert_eq!(offsets.source_axis(), axis);
        assert_eq!(updated.source_axis(), axis);
        for (i, &value) in offsets.parameters().iter().enumerate() {
            let expected = if i % 3 == 0 {
                PARAMS[i] - 8. * result.gradients()[i]
            } else {
                PARAMS[i]
            };
            assert_eq!(value.to_bits(), expected.to_bits());
        }
        assert_ne!(offsets.parameters(), updated.parameters());
        assert_eq!(result.sgd_intercepts(0.).unwrap().parameters(), PARAMS);
        assert!(objective(updated.parameters()) < objective(&PARAMS));
        assert_eq!(gate.parameters(), PARAMS);
        assert_eq!(result.sgd(0.).unwrap().parameters(), PARAMS);
        for rate in [-1., f64::NAN, f64::INFINITY, 1e-100] {
            assert!(result.sgd(rate).is_err());
            assert!(result.sgd_intercepts(rate).is_err());
        }
    }
}

#[test]
fn every_partition_matches_full_routing_and_a_frozen_parent() {
    for (layer, axis) in [(0, None), (1, None), (0, Some(1)), (1, Some(0))] {
        let model = load()
            .with_key_lag(CausalLmKeyLag { layer, lag: 1 })
            .unwrap();
        let model = value_read_gate::placed(&model, AttentionValueRoute::Attention, 0.7);
        let initial = model.query_geometry(cfg(layer), PARAMS.to_vec()).unwrap();
        let gate = match axis {
            None => initial,
            Some(i) => initial.with_signed_source_axis(i).unwrap(),
        }
        .loss_gradients(&IDS, [1, 6], None)
        .unwrap()
        .sgd(8.)
        .unwrap();
        let reference = gate.forward(&IDS, [1, 6], true).unwrap();
        for mask in 1..32 {
            let mut stops = (1..=6).filter(|i| *i == 6 || (mask & (1 << (i - 1))) != 0);
            let first = stops.next().unwrap();
            let root = gate.prefill(IDS[..first].to_vec(), 4096).unwrap();
            let mut branch = root.clone();
            #[cfg(not(target_arch = "wasm32"))]
            decoder::work_counts::take_cache_rows();
            for end in stops {
                branch = branch
                    .with_suffix(&IDS[branch.token_ids().len()..end])
                    .unwrap();
            }
            #[cfg(not(target_arch = "wasm32"))]
            assert_eq!(
                decoder::work_counts::take_cache_rows(),
                [2 * (6 - first); 2]
            );
            close(branch.logit_values(), reference.logits.data());
            close(
                branch.last_weights(),
                &[&reference.weights[10..12], &reference.weights[22..]].concat(),
            );
            assert_eq!(root.token_ids(), &IDS[..first]);
            let fork = root.with_suffix(&[9]).unwrap();
            close(
                fork.logit_values(),
                gate.forward(fork.token_ids(), [1, first + 1], true)
                    .unwrap()
                    .logits
                    .data(),
            );
        }
    }
}

#[test]
fn budgets_cover_gate_history_and_training_innovations() {
    let mut model = load();
    model.limits.max_attention_pairs = 24;
    let gate = model.query_geometry(cfg(0), PARAMS.to_vec()).unwrap();
    // 16 KV + 4 coordinates per token, 4 mean, 6 params, 4 scalars, 4 probabilities.
    assert!(gate.prefill(vec![2, 4], 57).is_err());
    let root = gate.prefill(vec![2, 4], 77).unwrap();
    assert_eq!(root.cache_values(), 58);
    assert!(root.with_suffix(&[1]).is_err());
    let mut cache = gate.prefill(vec![2, 4], 138).unwrap();
    assert!(cache.with_suffix(&[1, 8]).is_err());
    assert!(cache.with_suffix(&[]).is_err());
    assert!(cache.with_suffix(&[11]).is_err());
    assert!(cache.suffix_input_count(usize::MAX).is_err());
    for id in &IDS[2..] {
        cache = cache.with_suffix(&[*id]).unwrap();
    }
    assert_eq!(cache.cache_values(), 138);
    assert!(gate.forward(&IDS, [1, 6], true).is_err());
    close(
        cache.logit_values(),
        load()
            .query_geometry(cfg(0), PARAMS.to_vec())
            .unwrap()
            .forward(&IDS, [1, 6], true)
            .unwrap()
            .logits
            .data(),
    );
    for bound in [31, 32] {
        model.limits.max_training_checkpoint_elements = bound;
        let gate = model.query_geometry(cfg(0), PARAMS.to_vec()).unwrap();
        assert_eq!(gate.loss_input_count([1, 3], false).is_ok(), bound == 32);
    }
}

#[test]
fn invalid_parameters_and_shapes_fail_before_a_read() {
    let m = load();
    let controls = |radius, decay| QueryGeometryConfig::from_f64(0, -1., radius, 0., decay);
    assert!(controls(0.99, 0.).is_ok());
    assert!(controls(0.990000001, 0.).is_err());
    for d in [-1e-50, 1e-50, 1. - 1e-12] {
        assert!(controls(0.99, d).is_err());
    }
    for bad in [
        cfg(2),
        QueryGeometryConfig {
            decay: 1.,
            ..cfg(0)
        },
        QueryGeometryConfig {
            decay: f32::NAN,
            ..cfg(0)
        },
        QueryGeometryConfig {
            curvature: 0.,
            ..cfg(0)
        },
        QueryGeometryConfig {
            radius: 1.,
            ..cfg(0)
        },
        QueryGeometryConfig {
            raw_gain: f32::INFINITY,
            ..cfg(0)
        },
    ] {
        assert!(m.query_geometry(bad, PARAMS.to_vec()).is_err());
    }
    assert!(m.query_geometry(cfg(0), vec![0.; 5]).is_err());
    assert!(m.query_geometry(cfg(0), vec![f32::NAN; 6]).is_err());
    let g = m.query_geometry(cfg(0), PARAMS.to_vec()).unwrap();
    assert!(g.input_count([usize::MAX, usize::MAX], false).is_err());
    assert!(g.loss_input_count([1, 0], false).is_err());
    assert!(g.forward(&[0], [1, 2], true).is_err());
    assert!(g.loss_gradients(&IDS, [1, 6], Some(&[-100; 6])).is_err());
}
