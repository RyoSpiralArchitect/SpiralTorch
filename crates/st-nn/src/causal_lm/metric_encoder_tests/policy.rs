// SPDX-License-Identifier: AGPL-3.0-or-later
use super::*;

const CONTEXT: [usize; 8] = [2, 4, 1, 8, 1, 5, 2, 3];
const GATE: [f32; 6] = [0.25, 2., -3., -0.125, -1.5, 2.5];
const ENERGY: [f32; 4] = [0.25, 2., -0.125, -1.5];

fn donor(m: &NativeCausalLm, layer: usize, p: &[f32]) -> QueryGeometryRouter {
    let cfg = QueryGeometryConfig {
        layer,
        curvature: -0.5,
        radius: 0.25,
        raw_gain: -2.,
        decay: 0.625,
    };
    if p.len() == 4 {
        m.query_energy(cfg, p.to_vec())
    } else {
        m.query_geometry(cfg, p.to_vec())
    }
    .unwrap()
}

fn loss(e: &MetricEncoder) -> MetricEncoderLoss {
    e.loss_gradients(&IDS, [2, 5], Some(&LABELS)).unwrap()
}

#[test]
fn split_policy_sgd_uses_the_right_stride_and_freezes_the_other_group() {
    let m = load();
    let chart = bind(&m, &PARAMS);
    assert!(loss(&chart).sgd_policy(0., 0.).is_err());
    for (gate, stride) in [(&GATE[..], 3), (&ENERGY[..], 2)] {
        let e = chart.with_query_policy(&donor(&m, 0, gate)).unwrap();
        let g = loss(&e);
        let both = g.sgd_joint(0., 0., 0., 128.).unwrap();
        assert_eq!(
            g.sgd_policy(128., 128.).unwrap().policy_parameters(),
            both.policy_parameters()
        );
        for (bias, slopes) in [(0., 128.), (64., 0.), (64., 128.)] {
            let next = g.sgd_policy(bias, slopes).unwrap();
            assert_eq!(next.parameters(), chart.parameters());
            assert_eq!(next.raw_gain(), chart.raw_gain());
            assert_eq!(next.config().curvature, chart.config().curvature);
            for (i, &v) in next.policy_parameters().unwrap().iter().enumerate() {
                let rate = if i % stride == 0 { bias } else { slopes };
                let expected = gate[i] - (rate as f32 * g.policy_gradients().unwrap()[i]);
                assert_eq!(v.to_bits(), expected.to_bits());
            }
        }
        for bad in [-1., 1e-100, f64::INFINITY, f64::NAN] {
            assert!(g.sgd_policy(1., bad).is_err());
            assert!(g.sgd_policy(bad, 1.).is_err());
        }
        assert_eq!(e.policy_parameters().unwrap(), gate);
        let zero = vec![-0.; gate.len()];
        let neutral = chart.with_query_policy(&donor(&m, 0, &zero)).unwrap();
        let frozen = loss(&neutral).sgd_policy(128., 0.).unwrap();
        for row in frozen.policy_parameters().unwrap().chunks_exact(stride) {
            assert!(row[1..].iter().all(|v| v.to_bits() == (-0f32).to_bits()));
        }
        let weights = frozen.forward(&CONTEXT, [2, 4], false).unwrap().weights;
        assert_eq!(weights.len(), 2 * 2 * 4 * 2);
        for head in weights.chunks(8) {
            assert!(head.chunks(2).all(|pair| pair == &head[..2]));
        }
    }
}

#[test]
fn neutral_gate_reproduces_metric_and_zero_rates_preserve_bits() {
    let m = load();
    let fixed = bind(&m, &PARAMS);
    let g = loss(&fixed);
    assert!(g.policy_gradients().is_none());
    assert!(g.sgd_joint(0., 0., 0., 0.).is_err());
    let e = fixed.with_query_policy(&donor(&m, 0, &[-0.; 6])).unwrap();
    let r = e.forward(&CONTEXT, [2, 4], false).unwrap();
    assert_eq!(r.weights, [0.5; 32]);
    assert_eq!(
        r.logits.data(),
        fixed.logits(&CONTEXT, [2, 4], false).unwrap().data()
    );
    let joint = loss(&e);
    assert_eq!(g.loss, joint.loss);
    assert_eq!(g.gradients(), joint.gradients());
    assert_eq!(g.raw_gain_gradients(), joint.raw_gain_gradients());
    assert_eq!(g.curvature_gradient(), joint.curvature_gradient());
    assert!(joint.policy_gradients().unwrap().iter().any(|&v| v != 0.));
    let metric_only = joint.sgd(1., 1., 1.).unwrap();
    assert!(metric_only
        .policy_parameters()
        .unwrap()
        .iter()
        .all(|v| v.to_bits() == (-0f32).to_bits()));
    let policy_only = joint.sgd_joint(0., 0., 0., 128.).unwrap();
    assert_eq!(policy_only.parameters(), fixed.parameters());
    assert_eq!(policy_only.raw_gain(), fixed.raw_gain());
    assert_eq!(policy_only.config().curvature, fixed.config().curvature);
    assert_ne!(policy_only.policy_parameters(), e.policy_parameters());
    assert_eq!(loss(&policy_only.without_query_policy()).loss, g.loss);
    assert!(joint.sgd_joint(1., 1., 1., 1e-100).is_err());
    assert!(joint.sgd_joint(1., 1., 1., f64::NAN).is_err());
    assert_eq!(loss(&e).loss, g.loss);
}

#[test]
fn masked_joint_gradients_match_independent_logit_differences_in_both_modes() {
    for source in SOURCES {
        check_joint_gradients(source);
    }
}

fn check_joint_gradients(source: CausalEmbeddingSource) {
    let m = load()
        .with_key_lag(CausalLmKeyLag { layer: 0, lag: 1 })
        .unwrap();
    for gate in [&GATE[..], &ENERGY[..]] {
        let p = [&PARAMS[..], gate].concat();
        let build = |p: &[f32]| {
            bind(&m, &p[..13])
                .with_chart_source(source)
                .with_query_policy(&donor(&m, 0, &p[13..]))
                .unwrap()
        };
        let nll = |e: &MetricEncoder| {
            let logits = e.logits(&CONTEXT, [2, 4], false).unwrap();
            let mut ce = 0.;
            for (row, target) in [(1, 1), (3, 6), (6, 3)] {
                let z = &logits.data()[row * 11..(row + 1) * 11];
                ce +=
                    z.iter().map(|&x| f64::from(x).exp()).sum::<f64>().ln() - f64::from(z[target]);
            }
            ce / 3.
        };
        let e = build(&p);
        #[cfg(not(target_arch = "wasm32"))]
        decoder::work_counts::take();
        let g = loss(&e);
        #[cfg(not(target_arch = "wasm32"))]
        assert_eq!(decoder::work_counts::take()[0], 2);
        assert_eq!(g.target_tokens, 3);
        assert!((nll(&e) - f64::from(g.loss)).abs() < 5e-7);
        let policy = g.policy_gradients().unwrap();
        assert_eq!(policy.len(), gate.len());
        assert!(policy[1].abs() > 1e-10);
        for (i, &v) in g
            .gradients()
            .iter()
            .chain(g.raw_gain_gradients())
            .chain([&g.curvature_gradient()])
            .chain(policy)
            .enumerate()
        {
            let mut probe = p.clone();
            let h = if i < 13 { 1. / 64. } else { 1. / 16. };
            probe[i] += h;
            let plus = nll(&build(&probe));
            probe[i] -= 2. * h;
            let slope = (plus - nll(&build(&probe))) / (2. * f64::from(h));
            assert!(
                (slope - f64::from(v)).abs() < 1.5e-6 + 0.006 * slope.abs(),
                "{i}: {slope} vs {v}"
            );
        }
        // Keep the original combined-feature regression. On other inputs,
        // check local descent at a fixed joint displacement, not a fixed rate.
        let norm = g
            .gradients()
            .iter()
            .chain(g.raw_gain_gradients())
            .chain([&g.curvature_gradient()])
            .chain(policy)
            .map(|&v| f64::from(v).powi(2))
            .sum::<f64>()
            .sqrt();
        let rate = if source == CausalEmbeddingSource::Combined {
            128.
        } else {
            0.01 / norm
        };
        let updated = g.sgd_joint(rate, rate, rate, rate).unwrap();
        assert_eq!(updated.chart_source(), source);
        assert!(nll(&updated) < nll(&e));
        assert_ne!(updated.policy_parameters(), e.policy_parameters());
        assert_ne!(updated.parameters(), e.parameters());
    }
}

#[test]
fn policy_only_transfer_preserves_local_decoder_and_uses_actual_query_rows() {
    let m = load();
    let base = bind(&m, &PARAMS);
    let mut weights = parameters();
    weights
        .get_mut("h.0.attn.c_attn.weight")
        .unwrap()
        .1
        .fill(0.);
    let other = NativeCausalLm::from_gpt2_json(
        &serde_json::to_vec(&config()).unwrap(),
        &archive(&weights),
        Default::default(),
    )
    .unwrap();
    let foreign = donor(&other, 0, &GATE).with_signed_source_energy();
    let local = donor(&m, 0, &GATE);
    let e = base.with_query_policy(&foreign).unwrap();
    let r = e.forward(&CONTEXT, [2, 4], false).unwrap();
    assert_ne!(
        r.weights,
        foreign.forward(&CONTEXT, [2, 4], false).unwrap().weights
    );
    assert_eq!(
        r.weights,
        local.forward(&CONTEXT, [2, 4], false).unwrap().weights
    );
    assert_eq!(
        r.logits.data(),
        base.with_query_policy(&local)
            .unwrap()
            .logits(&CONTEXT, [2, 4], false)
            .unwrap()
            .data()
    );
    assert_ne!(
        r.logits.data(),
        base.logits(&CONTEXT, [2, 4], false).unwrap().data()
    );
    assert_eq!(e.policy_decay(), Some(0.625));
    assert_eq!(e.policy_uses_energy(), Some(false));
    assert_eq!(base.policy_parameters(), None);
    assert!(base.with_query_policy(&donor(&m, 1, &GATE)).is_err());
    let mut small = load();
    small.limits.max_parameter_elements = 18;
    assert!(bind(&small, &PARAMS).with_query_policy(&local).is_err());
    small.limits.max_parameter_elements = 19;
    small.limits.max_training_checkpoint_elements = 4 * 4 * 8;
    let e = bind(&small, &PARAMS).with_query_policy(&local).unwrap();
    assert!(e.loss_input_count([2, 5], true).is_err());
    assert!(e
        .without_query_policy()
        .loss_input_count([2, 5], true)
        .is_ok());
}

#[test]
fn immutable_policy_cache_retains_mean_without_replaying_old_rows() {
    for source in SOURCES {
        check_policy_cache(source);
    }
}

fn check_policy_cache(source: CausalEmbeddingSource) {
    let ids = [9, 0, 10, 9, 10];
    for layer in [0, 1] {
        let m = load()
            .with_key_lag(CausalLmKeyLag { layer, lag: 1 })
            .unwrap();
        for p in [&GATE[..], &ENERGY[..]] {
            let e = m
                .metric_encoder(
                    MetricEncoderConfig {
                        layer,
                        ..bind(&m, &PARAMS).config()
                    },
                    PARAMS[..10].to_vec(),
                    PARAMS[10..12].to_vec(),
                )
                .unwrap()
                .with_query_policy(&donor(&m, layer, p))
                .unwrap()
                .with_chart_source(source);
            let budget = 108 + 4 + 4 + p.len();
            assert!(e.prefill_count(5, budget - 1).is_err());
            let too_small = e.prefill(ids[..2].to_vec(), budget - 1).unwrap();
            assert!(too_small.with_suffix(&ids[2..]).is_err());
            let root = e.prefill(ids[..2].to_vec(), budget).unwrap();
            let updated = loss(&e).sgd_joint(128., 0., 0., 128.).unwrap();
            let compare = |enc: &MetricEncoder, cache: &MetricEncoderContext| {
                let n = cache.token_ids().len();
                let full = enc.forward(&ids[..n], [1, n], true).unwrap();
                close(cache.logit_values(), full.logits.data());
                for (i, head) in full.weights.chunks_exact(2 * n).enumerate() {
                    close(&cache.last_weights()[i * 2..i * 2 + 2], &head[2 * n - 2..]);
                }
            };
            #[cfg(not(target_arch = "wasm32"))]
            {
                decoder::work_counts::take_cache_rows();
                decoder::work_counts::take_suffixes();
            }
            let chunk = root.with_suffix(&ids[2..]).unwrap();
            #[cfg(not(target_arch = "wasm32"))]
            {
                assert_eq!(decoder::work_counts::take_cache_rows(), [6, 6]);
                assert_eq!(decoder::work_counts::take_suffixes(), (1, 3));
            }
            assert_eq!(chunk.cache_values(), budget);
            compare(&e, &chunk);
            let mut walk = root.clone();
            for id in &ids[2..] {
                walk = walk.with_suffix(&[*id]).unwrap();
                compare(&e, &walk);
            }
            assert!(walk.with_suffix(&[0]).is_err());
            assert!(root.with_suffix(&[11]).is_err());
            compare(&e, &root);
            compare(&updated, &updated.prefill(ids.to_vec(), budget).unwrap());
        }
    }
}
