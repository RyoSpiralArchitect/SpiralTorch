// SPDX-License-Identifier: AGPL-3.0-or-later
use super::*;

const BUDGET: usize = 1 << 20;

// Independent full forward: splice two *square* score matrices at the
// absolute query boundary, without the cached or rectangular routes.
fn mixed_reference(
    wave: &NativeCausalLmWaveAttention,
    ids: &[usize],
    start: usize,
    mask: u8,
) -> CausalLmResult<Tensor> {
    let n = ids.len();
    let shape = [1, n];
    let mut muted = wave.clone();
    for (i, weight) in muted.weights.data_mut().iter_mut().enumerate() {
        if mask & (1 << (i % 3)) == 0 {
            *weight = 0.;
        }
    }
    let mut scores = wave.field(ids, shape)?.bias;
    let suffix = muted.field(ids, shape)?.bias;
    for (head, other) in scores
        .data_mut()
        .chunks_exact_mut(n * n)
        .zip(suffix.data().chunks_exact(n * n))
    {
        head[start * n..].copy_from_slice(&other[start * n..]);
    }
    let m = &wave.qkv.model;
    let layer = wave.qkv.layer;
    let prefix = m.forward_blocks(m.embed(ids, shape)?, shape, 0..layer)?;
    let hidden = m.routed_suffix(
        shape,
        layer,
        prefix,
        decoder::PairBias::Fixed(Some(scores.data())),
        None,
    )?;
    m.logits_from_hidden(hidden, shape, true)
}

#[test]
fn suffix_arms_match_mixed_square_rows_not_refitted_history() -> CausalLmResult<()> {
    let ids = &IDS[..6];
    let mut saw_history = false;
    for lag in 0..=1 {
        for layer in 0..2 {
            let mut wave = adapted(&model(lag), layer, false);
            wave.config.symbols[2].text = "ab\u{301}\u{1f41a}".into();
            let global = wave.probe_atlas(ids, 10, 7)?;
            assert_eq!(global.fixed_prefix(), None);
            assert!(serde_json::to_value(&global)?.get("fixed_prefix").is_none());
            for start in [2, 4, 5] {
                let prefix = wave.prefill(ids[..start].to_vec(), BUDGET)?;
                let saved = prefix.logit_values().to_vec();
                decoder::work_counts::take_cache_rows();
                let probe = prefix.probe_suffix_atlas(&ids[start..], 10, 7)?;
                let rows = 8 * 2 * (ids.len() - start);
                assert_eq!(decoder::work_counts::take_cache_rows(), [rows, rows]);
                assert_eq!(probe.fixed_prefix(), Some((start, prefix.serving_id())));
                assert_eq!(probe.arms().len(), 8);
                assert_eq!(probe.arms()[7].contrast, global.arms()[7].contrast);
                let frame = probe.to_frame(1.)?;
                assert_eq!(frame.metrics.len(), 8);
                assert!(frame
                    .metrics
                    .iter()
                    .all(|m| m.name.starts_with("wave_attention_suffix.")));
                let mut zero = None;
                for arm in probe.arms() {
                    let actual = mixed_reference(&wave, ids, start, arm.mask)?;
                    assert_eq!(
                        arm.contrast,
                        NativeCausalLm::contrast_row(actual.data(), ids.len(), 10, 7)
                    );
                    let score = TargetClassScore::from_logits(actual.data(), 10)?;
                    assert_eq!(arm.target_nll, score.nll);
                    assert_eq!(arm.target_rank, score.target_rank);
                    let baseline: &Tensor = zero.get_or_insert_with(|| actual.clone());
                    let distance = st_kernel_contracts::fisher_rao::chart_distance(
                        baseline.data(),
                        actual.data(),
                    )?;
                    assert_eq!(arm.fisher_rao_from_zero, distance);
                }
                // With a last-block intervention old K/V cannot depend on the
                // biased attention output. Earlier blocks can leave an imprint.
                if layer == 1 {
                    assert_eq!(
                        serde_json::to_value(probe.arms())?,
                        serde_json::to_value(global.arms())?
                    );
                } else {
                    saw_history |= probe.arms()[0].contrast != global.arms()[0].contrast;
                }
                assert_eq!(prefix.token_ids(), &ids[..start]);
                assert_eq!(prefix.logit_values(), saved);
            }
        }
    }
    assert!(saw_history);
    Ok(())
}

#[test]
fn suffix_index_uses_the_slot_even_with_a_lagged_key() -> CausalLmResult<()> {
    let m = model(1);
    let mut cfg = config();
    cfg.active = [false, true, false];
    let bands = [0usize, 4, 2, 0];
    cfg.symbols.retain(|s| (1..=4).contains(&s.id));
    for (symbol, &band) in cfg.symbols.iter_mut().zip(&bands) {
        symbol.index = [band, 0, 0];
    }
    let wave = NativeCausalLmWaveAttention::new(
        NativeCausalLmQkvAdamW::new(&m, 0, AdamWConfig::default())?,
        cfg,
        Some(vec![0., 0.5, 0., 0., -0.25, 0.]),
    )?;
    let prefix = wave.prefill(vec![1, 2], BUDGET)?;
    let result = prefix.probe_suffix_atlas(&[3, 4], 10, 7)?;
    let shape = [1, 4];
    // Neither the field builder nor its kernel is used for these scores.
    // Default ARD length and amplitude are 1; only the band differs.
    for arm in result.arms() {
        let mut bias = [0.; 32];
        for (h, beta) in [0.5, -0.25].into_iter().enumerate() {
            for q in 0..4 {
                if q < 2 || arm.mask == 2 {
                    for k in 0..=q {
                        let d = bands[q].abs_diff(bands[k]) as f32 * (1. / 2.2);
                        bias[(4 * h + q) * 4 + k] = beta * (-0.5 * d.powi(2)).exp();
                    }
                }
            }
        }
        let hidden = m.routed_suffix(
            shape,
            0,
            m.embed(&IDS[..4], shape)?,
            decoder::PairBias::Fixed(Some(&bias)),
            None,
        )?;
        let logits = m.logits_from_hidden(hidden, shape, true)?;
        assert_eq!(
            arm.contrast,
            NativeCausalLm::contrast_row(logits.data(), 4, 10, 7)
        );
    }
    assert_ne!(result.arms()[0].contrast, result.arms()[1].contrast);
    Ok(())
}

#[test]
fn noncontiguous_suffix_columns_do_not_require_answer_symbols() -> CausalLmResult<()> {
    let seed = adapted(&model(1), 0, false);
    let mut cfg = config();
    cfg.symbols.retain(|s| s.id <= 5);
    cfg.active = [true, false, true];
    let wave =
        NativeCausalLmWaveAttention::new(seed.qkv, cfg, Some(vec![0.4, 0., 0.2, -0.1, 0., 0.5]))?;
    let prefix = wave.prefill(IDS[..2].to_vec(), BUDGET)?;
    let result = prefix.probe_suffix_atlas(&IDS[2..5], 10, 7)?;
    let mut gaps = [0.; 4];
    for (i, mask) in [0, 1, 4, 5].into_iter().enumerate() {
        let reference = mixed_reference(&wave, &IDS[..5], 2, mask)?;
        let contrast = NativeCausalLm::contrast_row(reference.data(), 5, 10, 7);
        assert_eq!(result.arms()[i].mask, mask);
        assert_eq!(result.arms()[i].contrast, contrast);
        gaps[i] = contrast.target_minus_alternative;
    }
    let [base, w, wi, both] = gaps;
    assert_ne!(base, both);
    let expected = [
        0.5 * ((w - base) + (both - wi)),
        0.,
        0.5 * ((wi - base) + (both - w)),
    ];
    for (x, y) in result.margin_contributions().into_iter().zip(expected) {
        assert!((x - y).abs() < 1e-12);
    }
    Ok(())
}

#[test]
fn suffix_atlas_budgets_include_all_cached_decodes() -> CausalLmResult<()> {
    for active in 0u8..8 {
        let mut wave = adapted(&model(0), 1, true);
        wave.config.active = std::array::from_fn(|i| active & (1 << i) != 0);
        let arms = 1usize << active.count_ones();
        let pairs = arms * 2 * 2 * 3 * 5;
        let logits = arms * 11;
        wave.qkv.model.limits.max_attention_pairs = pairs;
        wave.qkv.model.limits.max_logit_elements = logits;
        let prefill = |w: &NativeCausalLmWaveAttention| w.prefill(vec![1, 2], BUDGET);
        let prefix = prefill(&wave)?;
        let report = prefix.probe_suffix_atlas(&IDS[2..5], 10, 7)?;
        assert_eq!(report.arms().len(), arms);
        assert_eq!(report.arms().last().unwrap().mask, active);
        assert_eq!(report.margin_contributions(), [0.; 3]);
        assert!(prefix.probe_suffix_atlas(&[], 10, 7).is_err());
        assert!(prefix.probe_suffix_atlas(&[usize::MAX], 10, 7).is_err());
        assert!(prefix.probe_suffix_atlas(&[3], 10, 10).is_err());
        assert!(prefix.probe_suffix_atlas(&[3], 10, 11).is_err());
        assert!(prefix.suffix_atlas_input_count(usize::MAX, 10, 7).is_err());
        wave.qkv.model.limits.max_attention_pairs -= 1;
        assert!(prefill(&wave)?.suffix_atlas_input_count(3, 10, 7).is_err());
        if arms > 1 {
            wave.qkv.model.limits.max_attention_pairs = pairs;
            wave.qkv.model.limits.max_logit_elements -= 1;
            assert!(prefill(&wave)?.suffix_atlas_input_count(3, 10, 7).is_err());
        }
    }
    Ok(())
}
