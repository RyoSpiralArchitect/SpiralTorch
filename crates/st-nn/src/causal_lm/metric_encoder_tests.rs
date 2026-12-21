// SPDX-License-Identifier: AGPL-3.0-or-later
use super::*;

#[path = "metric_encoder_tests/mask.rs"]
mod mask;
#[path = "metric_encoder_tests/product.rs"]
mod metric_product;
#[path = "metric_encoder_tests/policy.rs"]
mod policy;
#[path = "metric_encoder_tests/source.rs"]
mod source;

const SOURCES: [CausalEmbeddingSource; 3] = [
    CausalEmbeddingSource::Combined,
    CausalEmbeddingSource::Position,
    CausalEmbeddingSource::Token,
];

const IDS: [usize; 10] = [2, 4, 1, 8, 6, 1, 5, 2, 3, 7];
const LABELS: [i64; 10] = [-100, -100, 1, -100, 6, -100, -100, -100, 3, -100];
const PARAMS: [f32; 13] = [
    0.25, 3., -4., 1., -2., -0., 1.5, 2., -3., 4., 1., 0.5, -1.25,
];

fn bind(m: &NativeCausalLm, p: &[f32]) -> MetricEncoder {
    m.metric_encoder(
        MetricEncoderConfig {
            layer: 0,
            dimension: 2,
            curvature: p[12],
            radius: 0.875,
        },
        p[..10].to_vec(),
        p[10..12].to_vec(),
    )
    .unwrap()
}

#[test]
fn masked_loss_derivatives_include_chart_and_metric_across_batches() {
    let m = load()
        .with_key_lag(CausalLmKeyLag { layer: 0, lag: 1 })
        .unwrap();
    let encoder = bind(&m, &PARAMS);
    let loss = encoder.loss_gradients(&IDS, [2, 5], Some(&LABELS)).unwrap();
    assert_eq!(loss.target_tokens, 3);
    let nll = |e: &MetricEncoder| {
        let logits = e.logits(&[2, 4, 1, 8, 1, 5, 2, 3], [2, 4], false).unwrap();
        let mut ce = 0.;
        for (row, id) in [(1, 1), (3, 6), (6, 3)] {
            let z = &logits.data()[row * 11..(row + 1) * 11];
            ce += z.iter().map(|&x| f64::from(x).exp()).sum::<f64>().ln() - f64::from(z[id]);
        }
        ce / 3.
    };
    assert!((nll(&encoder) - f64::from(loss.loss)).abs() < 5e-7);
    for (i, &g) in loss
        .gradients()
        .iter()
        .chain(loss.raw_gain_gradients())
        .chain([&loss.curvature_gradient()])
        .enumerate()
    {
        let mut probe = PARAMS;
        let h = 1. / 64.;
        probe[i] += h;
        let plus = nll(&bind(&m, &probe));
        probe[i] -= 2. * h;
        let slope = (plus - nll(&bind(&m, &probe))) / (2. * f64::from(h));
        assert!(
            (slope - f64::from(g)).abs() < 4e-6 + 0.005 * slope.abs(),
            "{i}: {slope} vs {g}"
        );
    }
    let frozen = loss.sgd(0., 0., 0.).unwrap();
    assert_eq!(frozen.parameters()[5].to_bits(), (-0f32).to_bits());
    let updated = loss.sgd(128., 0., 0.).unwrap();
    assert_eq!(updated.raw_gain(), encoder.raw_gain());
    assert_eq!(updated.config().curvature, encoder.config().curvature);
    assert_ne!(updated.parameters(), encoder.parameters());
    assert!(nll(&updated) < nll(&encoder));
    let mut changed = IDS;
    changed[4] = 0;
    changed[8] = 9;
    changed[9] = 10;
    let other = encoder
        .loss_gradients(&changed, [2, 5], Some(&LABELS))
        .unwrap();
    assert_eq!(other.gradients(), loss.gradients());
    assert_eq!(other.curvature_gradient(), loss.curvature_gradient());
}

#[test]
fn chart_transfers_to_new_tokens_and_immutable_kv_forks_use_absolute_positions() {
    let m = load();
    let e = bind(&m, &PARAMS);
    let ids = [9, 0, 10, 9, 10];
    let full = e.coordinates(&ids, [1, 5]).unwrap();
    assert_eq!(&full[..4], e.coordinates(&ids[..2], [1, 2]).unwrap());
    assert_ne!(&full[..2], &full[6..8]);
    let root = e.prefill(ids[..2].to_vec(), 108).unwrap();
    assert_eq!(root.cache_values(), 54);
    assert!(e.prefill_count(2, 53).is_err());
    assert!(e
        .prefill(ids[..2].to_vec(), 54)
        .unwrap()
        .with_suffix(&[10])
        .is_err());
    let loss = e.loss_gradients(&IDS, [2, 5], None).unwrap();
    let next = loss.sgd(256., 0., 0.).unwrap();
    assert_ne!(next.coordinates(&ids, [1, 5]).unwrap(), full);
    assert_ne!(
        next.logits(&ids, [1, 5], true).unwrap().data(),
        e.logits(&ids, [1, 5], true).unwrap().data()
    );
    let chunk = root.with_suffix(&ids[2..]).unwrap();
    assert_eq!(chunk.cache_values(), 108);
    assert!(chunk.with_suffix(&[1]).is_err());
    let split = root
        .with_suffix(&ids[2..3])
        .unwrap()
        .with_suffix(&ids[3..])
        .unwrap();
    let new = next
        .prefill(ids[..1].to_vec(), 108)
        .unwrap()
        .with_suffix(&ids[1..])
        .unwrap();
    assert_eq!(root.token_ids(), &ids[..2]);
    for (enc, cache) in [(&e, &chunk), (&e, &split), (&next, &new)] {
        assert_eq!(cache.token_ids(), &ids);
        close(
            cache.logit_values(),
            enc.logits(&ids, [1, 5], true).unwrap().data(),
        );
    }
}

#[test]
fn invalid_controls_and_excess_work_do_not_change_the_snapshot() {
    let mut m = load();
    let e = bind(&m, &PARAMS);
    let loss = e.loss_gradients(&IDS, [2, 5], None).unwrap();
    assert!(loss.sgd(1., f64::NAN, 0.).is_err());
    assert!(loss.sgd(1., 0., 1e-100).is_err());
    assert!(loss.sgd(-1., 0., 0.).is_err());
    assert!(e.loss_gradients(&IDS, [2, 5], Some(&[-100; 10])).is_err());
    assert!(e.loss_input_count([1, 0], false).is_err());
    assert!(e.coordinates(&[11], [1, 1]).is_err());
    assert!(e.coordinate_input_count([usize::MAX, 2]).is_err());
    assert!(e.prefill_count(0, 100).is_err());
    assert!(e.prefill(vec![1], 128).unwrap().with_suffix(&[]).is_err());
    assert!(MetricEncoderConfig::from_f64(0, 2, -1., 0.990000001).is_err());
    assert!(MetricEncoderConfig::from_f64(0, 2, -1e-100, 0.9).is_err());
    assert!(m
        .metric_encoder(e.config(), vec![1.; 10], vec![0.])
        .is_err());
    m.limits.max_parameter_elements = 12;
    assert!(m.metric_encoder_parameter_count(e.config()).is_err());
    m.limits.max_parameter_elements = 13;
    assert_eq!(m.metric_encoder_parameter_count(e.config()).unwrap(), 10);
    m.limits.max_training_checkpoint_elements = 3 * 4 * 8;
    assert!(bind(&m, &PARAMS).loss_input_count([2, 5], false).is_err());
    assert_eq!(e.parameters(), &PARAMS[..10]);
}
