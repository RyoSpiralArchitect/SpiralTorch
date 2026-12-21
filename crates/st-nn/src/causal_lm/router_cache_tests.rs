// SPDX-License-Identifier: AGPL-3.0-or-later
use super::*;
use crate::geometry_artifact::AttentionValueRoute;
use crate::query_mixture::{bounded_spec, MetricPairPlan, ProjectedRouter};

const IDS: [usize; 6] = [2, 4, 1, 8, 6, 3];
const X: [f32; 6] = [0., 0.75, -0.375, 0.625, -0.25, 0.3125];

fn projection(start: usize, end: usize, k: usize) -> Vec<f32> {
    (start * 2 * k..end * 2 * k)
        .map(|i| ((i * 5) % 13) as f32 * 0.125)
        .collect()
}

fn metric(n: usize, table: &[f32]) -> ProjectedRouter {
    MetricPairPlan::new([1, 2, n, 1], -1.)
        .unwrap()
        .project(
            &X[..n],
            &[0., 0.5],
            projection(0, n, 2),
            Some(table.to_vec()),
        )
        .unwrap()
}

fn compare(
    m: &NativeCausalLm,
    layer: usize,
    cache: &NativeCausalLmRouterContext,
    full: &ProjectedRouter,
) {
    let n = cache.token_ids().len();
    assert_eq!(cache.token_ids(), &IDS[..n]);
    let logits = m
        .router(layer, full)
        .unwrap()
        .logits(&IDS[..n], true)
        .unwrap();
    close(logits.data(), cache.logit_values());
    let k = full.mixture().spec().shape()[4];
    let w = full.mixture().weights();
    assert_eq!(
        cache.last_weights(),
        [&w[(n - 1) * k..n * k], &w[(2 * n - 1) * k..]].concat()
    );
}

#[test]
fn learned_table_survives_lag_value_read_and_chunking_at_either_layer() {
    for layer in 0..2 {
        let m = load()
            .with_key_lag(CausalLmKeyLag { layer, lag: 1 })
            .unwrap();
        let m = value_read_gate::placed(&m, AttentionValueRoute::Attention, 0.7);
        let train = metric(4, &[0.; 4]);
        let gradients = m
            .router(layer, &train)
            .unwrap()
            .loss_gradients(&IDS[..5], None)
            .unwrap()
            .gradients;
        let table = gradients.sgd_shared_logits(16.).unwrap();
        assert!(table.iter().any(|&v| v != 0.));
        let root = NativeCausalLmRouterContext::new(
            &m,
            layer,
            &metric(2, &table),
            IDS[..2].to_vec(),
            4096,
        )
        .unwrap();
        let extend = |cache: &NativeCausalLmRouterContext, end| {
            let start = cache.token_ids().len();
            cache
                .metric_suffix(end - start)
                .unwrap()
                .forward(&IDS[start..end], &X[start..end], projection(start, end, 2))
                .unwrap()
        };
        #[cfg(not(target_arch = "wasm32"))]
        {
            decoder::work_counts::take_cache_rows();
            decoder::work_counts::take_suffixes();
        }
        let chunk = extend(&root, 6);
        #[cfg(not(target_arch = "wasm32"))]
        {
            assert_eq!(decoder::work_counts::take_cache_rows(), [8, 8]);
            assert_eq!(decoder::work_counts::take_suffixes(), (1, 4));
        }
        let mut single = root.clone();
        for end in 3..=6 {
            single = extend(&single, end);
            compare(&m, layer, &single, &metric(end, &table));
        }
        compare(&m, layer, &chunk, &metric(6, &table));
        compare(&m, layer, &root, &metric(2, &table));
        assert_ne!(
            chunk.logit_values(),
            m.logits(&IDS, [1, 6], true).unwrap().data()
        );
    }
}

#[test]
fn metric_cache_counts_history_and_admits_only_rectangular_work() {
    let mut m = load();
    let table = [0.25, -0.25, -0.5, 0.5];
    let prefix = metric(2, &table);
    let prefill = |m: &NativeCausalLm, budget| {
        NativeCausalLmRouterContext::new(m, 0, &prefix, IDS[..2].to_vec(), budget)
    };
    // 16 KV and 1 coordinate per token, 4 probabilities, 4 offsets, 2 gains and curvature.
    assert!(prefill(&m, 44).is_err());
    let exact = prefill(&m, 45).unwrap();
    assert_eq!(exact.cache_values(), 45);
    assert!(exact.metric_suffix(1).is_err());
    // Three tokens fit the KV limit alone (48), but need 14 router values too.
    assert!(prefill(&m, 61).unwrap().metric_suffix(1).is_err());
    let third = prefill(&m, 62)
        .unwrap()
        .metric_suffix(1)
        .unwrap()
        .forward(&IDS[2..3], &X[2..3], projection(2, 3, 2))
        .unwrap();
    assert_eq!(third.cache_values(), 62);
    compare(&m, 0, &third, &metric(3, &table));
    m.limits.max_attention_pairs = 24;
    let root = prefill(&m, 113).unwrap();
    assert!(root.metric_suffix(2).is_err());
    assert!(root.metric_suffix(0).is_err());
    assert!(root.metric_suffix(usize::MAX).is_err());
    assert!(root.score_suffix(1).is_err());
    let fork = |ids: &[usize], x: &[f32], p| root.metric_suffix(1).unwrap().forward(ids, x, p);
    assert!(fork(&[1], &[1.], vec![0.; 4]).is_err());
    assert!(fork(&[1], &[], vec![0.; 4]).is_err());
    assert!(fork(&[1], &[0.], vec![f32::NAN; 4]).is_err());
    assert!(fork(&[1], &[0.], vec![0.; 3]).is_err());
    assert!(fork(&[11], &[0.], vec![0.; 4]).is_err());
    assert!(fork(&[], &[0.], vec![0.; 4]).is_err());
    let mut cache = root;
    for i in 2..6 {
        cache = cache
            .metric_suffix(1)
            .unwrap()
            .forward(&IDS[i..=i], &X[i..=i], projection(i, i + 1, 2))
            .unwrap();
    }
    assert_eq!(cache.cache_values(), 113);
    let full = metric(6, &table);
    assert!(m.router(0, &full).is_err());
    compare(&load(), 0, &cache, &full);
}

#[test]
fn external_scores_route_only_the_new_rows_and_fix_component_order() {
    let features = |start, end| {
        let mut rows = Vec::new();
        for h in 0..2 {
            for t in start..end {
                for j in 0..end {
                    let x = if j > t {
                        1000.
                    } else {
                        ((t * 3 + j * 5 + h * 7) % 11) as f32 * 0.25
                    };
                    rows.extend([x, -x, 0.]);
                }
            }
        }
        rows
    };
    let route = |n| {
        ProjectedRouter::new(
            bounded_spec([1, 2, n, n, 3]).unwrap(),
            &features(0, n),
            projection(0, n, 3),
            None,
        )
        .unwrap()
    };
    let m = load();
    let cache = NativeCausalLmRouterContext::new(&m, 0, &route(2), IDS[..2].to_vec(), 102).unwrap();
    assert!(cache.metric_suffix(1).is_err());
    let plan = cache.score_suffix(4).unwrap();
    assert_eq!((plan.feature_len(), plan.projection_len()), (144, 24));
    let fork = plan
        .forward(&IDS[2..], &features(2, 6), projection(2, 6, 3))
        .unwrap();
    assert_eq!(fork.cache_values(), 102);
    compare(&m, 0, &cache, &route(2));
    compare(&m, 0, &fork, &route(6));
    let batch = ProjectedRouter::new(
        bounded_spec([2, 2, 1, 1, 2]).unwrap(),
        &[0.; 8],
        vec![0.; 8],
        None,
    )
    .unwrap();
    assert!(NativeCausalLmRouterContext::new(&m, 0, &batch, vec![1, 2], 102).is_err());
}
