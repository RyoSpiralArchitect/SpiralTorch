// SPDX-License-Identifier: AGPL-3.0-or-later
use super::*;

#[test]
fn hiding_token_terms_preserves_position_intercept_and_decoder_input() {
    use CausalEmbeddingSource::*;
    let m = load();
    let base = bind(&m, &PARAMS);
    let ids = [2, 4, 1, 8, 1, 5, 2, 3];
    let coords = |e: &MetricEncoder| e.coordinates(&ids, [2, 4]).unwrap();
    let original = coords(&base);
    let masked = base.with_masked_chart_tokens(vec![2, 1]).unwrap();
    assert_eq!(masked.masked_chart_tokens(), [1, 2]);
    assert!(base.masked_chart_tokens().is_empty());
    let position = base.with_chart_source(Position);
    let visibility = masked.with_chart_source(Position);
    assert_eq!(coords(&position), coords(&visibility));
    assert_eq!(
        coords(&visibility.with_chart_source(Combined)),
        coords(&masked)
    );
    let token = masked.with_chart_source(Token);
    let all = token.with_masked_chart_tokens((0..11).collect()).unwrap();
    let neutral = coords(&all);
    assert_ne!(neutral[0], 0.);
    assert_eq!(neutral, neutral[..2].repeat(ids.len()));
    for source in [Token, Combined] {
        let got = coords(&masked.with_chart_source(source));
        let full = coords(&base.with_chart_source(source));
        let hidden = if source == Token {
            neutral.clone()
        } else {
            coords(&position)
        };
        for (i, &id) in ids.iter().enumerate() {
            let expected = if id == 1 || id == 2 { &hidden } else { &full };
            assert_eq!(got[2 * i..2 * i + 2], expected[2 * i..2 * i + 2]);
        }
    }
    assert_eq!(coords(&base), original);
    assert_eq!(
        coords(&masked.with_masked_chart_tokens(vec![]).unwrap()),
        original
    );
    assert_eq!(
        all.logits(&ids, [2, 4], false).unwrap().data(),
        m.logits(&ids, [2, 4], false).unwrap().data()
    );
    assert!(masked.coordinates(&[11], [1, 1]).is_err());
    assert!(masked.with_masked_chart_tokens(vec![11]).is_err());
    assert!(masked.with_masked_chart_tokens(vec![1, 1]).is_err());
}

#[test]
fn masked_gradients_and_prefixes_share_the_same_absolute_rows() {
    let m = load();
    let ids = [2, 4, 1, 8, 1];
    let base = bind(&m, &PARAMS);
    let masked = base.with_masked_chart_tokens(vec![1, 8]).unwrap();
    let gate = m
        .query_energy(
            QueryGeometryConfig {
                layer: 0,
                curvature: -1.,
                radius: 0.875,
                raw_gain: 0.,
                decay: 0.5,
            },
            vec![0.25, 2., -0.125, -1.5],
        )
        .unwrap();
    let all = masked.with_masked_chart_tokens((0..11).collect()).unwrap();
    let g = all
        .with_chart_source(CausalEmbeddingSource::Token)
        .loss_gradients(&IDS, [2, 5], Some(&LABELS))
        .unwrap();
    assert_eq!(g.target_tokens, 3);
    assert!(g.gradients().iter().all(|&x| x == 0.));
    let grad = |e: &MetricEncoder| e.loss_gradients(&IDS, [2, 5], Some(&LABELS)).unwrap();
    let reference = grad(&base.with_chart_source(CausalEmbeddingSource::Position));
    assert_eq!(grad(&all).gradients(), reference.gradients());
    assert_eq!(grad(&all).loss, reference.loss);
    for e in [masked.clone(), masked.with_query_policy(&gate).unwrap()] {
        let next = grad(&e).sgd(8., 0., 0.).unwrap();
        assert_eq!(next.masked_chart_tokens(), [1, 8]);
        let budget = next
            .with_masked_chart_tokens(vec![])
            .unwrap()
            .prefill(ids.to_vec(), 512)
            .unwrap()
            .cache_values()
            + 2;
        assert!(next.prefill_count(5, budget - 1).is_err());
        let root = next.prefill(ids[..2].to_vec(), budget).unwrap();
        let short = next.prefill(ids[..2].to_vec(), budget - 1).unwrap();
        assert!(short.with_suffix(&ids[2..]).is_err());
        let child = root.with_suffix(&ids[2..]).unwrap();
        assert_eq!(child.cache_values(), budget);
        assert_eq!(child.token_ids(), ids);
        close(
            child.logit_values(),
            next.logits(&ids, [1, 5], true).unwrap().data(),
        );
        assert_eq!(root.token_ids(), &ids[..2]);
    }
    let mut small = load();
    small.limits.max_parameter_elements = 18; // 13 chart + 4 policy + one ID
    let small = bind(&small, &PARAMS);
    assert_eq!(
        small
            .with_query_policy(&gate)
            .unwrap()
            .chart_token_mask_limit(),
        1
    );
    assert!(small
        .with_masked_chart_tokens(vec![1, 2])
        .unwrap()
        .with_query_policy(&gate)
        .is_err());
    let one = small
        .with_query_policy(&gate)
        .unwrap()
        .with_masked_chart_tokens(vec![1])
        .unwrap();
    assert!(one.with_masked_chart_tokens(vec![2, 3]).is_err());
    assert_eq!(
        one.with_masked_chart_tokens(vec![0])
            .unwrap()
            .masked_chart_tokens(),
        [0]
    );
}
