// SPDX-License-Identifier: AGPL-3.0-or-later
use super::*;

const BUDGET: usize = 1 << 20;
fn bits(xs: &[f32]) -> Vec<u32> {
    xs.iter().map(|x| x.to_bits()).collect()
}

fn check_full(
    wave: &NativeCausalLmWaveAttention,
    prefix: &NativeCausalLmWaveContext,
) -> CausalLmResult<()> {
    let n = prefix.token_ids().len();
    let reference = wave.logits(prefix.token_ids(), [1, n], true)?;
    assert_eq!(
        bits(prefix.logit_values()),
        bits(reference.data()),
        "prefix={n} layer={} mask={:?} window={}",
        wave.qkv.layer,
        wave.config.active,
        wave.config.window
    );
    Ok(())
}

#[test]
fn every_mask_matches_whole_prefix_with_unicode_and_key_lag() -> CausalLmResult<()> {
    for lag in 0..=1 {
        let base = model(lag);
        for layer in 0..2 {
            for w in [1, 3, 64] {
                for mask in 0..8 {
                    let mut cfg = config();
                    cfg.window = w;
                    cfg.symbols[1].text = "ab\u{301}".into();
                    cfg.symbols[2].text = "\u{1f41a}\0".into();
                    cfg.symbols[5].text = "\u{200d}\u{98a8}".into();
                    cfg.active = std::array::from_fn(|j| mask & (1 << j) != 0);
                    let seed = adapted(&base, layer, false);
                    let weights = seed
                        .coefficients()
                        .iter()
                        .enumerate()
                        .map(|(i, v)| if cfg.active[i % 3] { *v } else { 0. })
                        .collect();
                    let wave = NativeCausalLmWaveAttention::new(seed.qkv, cfg, Some(weights))?;
                    let first = wave.prefill(IDS[..2].to_vec(), BUDGET)?;
                    check_full(&wave, &first)?;
                    let mut branch = first.clone();
                    for (i, &id) in IDS[2..8].iter().enumerate() {
                        let n = i + 3;
                        decoder::work_counts::take_cache_rows();
                        decoder::work_counts::take_suffixes();
                        branch.append(id)?;
                        assert_eq!(decoder::work_counts::take_cache_rows(), [2, 2]);
                        assert_eq!(decoder::work_counts::take_suffixes(), (1, 1));
                        assert_eq!(branch.token_ids(), &IDS[..n]);
                        check_full(&wave, &branch)?;
                        let extra = if mask & 5 != 0 { n * 2 * w } else { 0 };
                        assert_eq!(
                            branch.cache_values(),
                            base.context_cache_values(n, BUDGET)? + extra
                        );
                        let together = first.with_suffix(&IDS[2..n])?;
                        assert_eq!(bits(together.logit_values()), bits(branch.logit_values()));
                        assert_eq!(together.serving_id(), branch.serving_id());
                    }
                    assert_eq!(first.token_ids(), &IDS[..2]);
                    check_full(&wave, &first)?;
                }
            }
        }
    }
    Ok(())
}

#[test]
fn cache_budget_and_unmapped_inputs_fail_without_advancing() -> CausalLmResult<()> {
    let base = model(0);
    let mut wave = adapted(&base, 1, false);
    wave.config.symbols.retain(|s| s.id != 3);
    let limit = base.context_cache_values(3, BUDGET)? + 6 * 3;
    assert!(wave.prefill_input_count(3, limit - 1).is_err());
    assert!(wave.prefill(vec![1, 2, 3], limit).is_err());
    let mut prefix = wave.prefill(vec![1, 2], limit)?;
    let old = bits(prefix.logit_values());
    for id in [3, usize::MAX, 11] {
        assert!(prefix.append(id).is_err());
    }
    for n in [0, 2, usize::MAX] {
        assert!(prefix.suffix_input_count(n).is_err());
    }
    assert!(prefix.with_suffix(&[]).is_err());
    assert_eq!(prefix.token_ids(), [1, 2]);
    assert_eq!(bits(prefix.logit_values()), old);
    prefix.append(4)?;
    assert_eq!(prefix.cache_values(), limit);
    assert_eq!(prefix.max_cache_values(), limit);
    assert!(prefix.append(1).is_err());
    check_full(&wave, &prefix)?;
    let mut cfg = config();
    cfg.symbols[1].text = "x".repeat(LanguageWaveEncoder::MAX_CAUSAL_BYTES / 2 + 1);
    let wave = NativeCausalLmWaveAttention::new(wave.qkv, cfg, None)?;
    let first = wave.prefill(vec![1], BUDGET)?;
    assert!(first.with_suffix(&[1]).is_err());
    check_full(&wave, &first)?;

    // An index-only field never expands the repeated text into wave coordinates.
    let mut index = wave.config.clone();
    index.active = [false, true, false];
    let index = NativeCausalLmWaveAttention::new(wave.qkv, index, None)?;
    let mut kept = index.prefill(vec![1], BUDGET)?;
    kept.append(1)?;
    assert_eq!(kept.cache_values(), base.context_cache_values(2, BUDGET)?);
    check_full(&index, &kept)
}

#[test]
fn published_wave_snapshots_survive_joint_steps_and_checkpoint_restore() -> CausalLmResult<()> {
    let base = model(1);
    let mut wave = adapted(&base, 0, false);
    let initial = wave.clone();
    let mut old = wave.prefill(IDS[..2].to_vec(), BUDGET)?;
    let id = initial.serving_id();
    assert_eq!(old.serving_id(), id);
    let mut same = initial.clone();
    same.config.symbols.reverse();
    let canonical = NativeCausalLmWaveAttention::new(
        same.qkv,
        same.config,
        Some(initial.coefficients().to_vec()),
    )?;
    assert_eq!(canonical.serving_id(), id);
    let mut changed = initial.clone();
    changed.config.symbols[0].text.push('x');
    assert_ne!(changed.serving_id(), id);
    wave.step_windows(&IDS, [2, 5], None, 0., 0.05, AdamWStep::new(0., 0.)?)?;
    assert_ne!(id, wave.serving_id());
    assert_eq!(wave.qkv().serving_id(), initial.qkv().serving_id());
    let middle = wave.serving_id();
    let before_qkv = wave.prefill(IDS[..2].to_vec(), BUDGET)?;
    let held = wave.clone();
    wave.step_windows(&IDS, [2, 5], None, 0., 0., AdamWStep::new(0.01, 0.01)?)?;
    assert_eq!(
        (before_qkv.geometry_steps(), before_qkv.qkv_steps()),
        (1, 0)
    );
    check_full(&held, &before_qkv.with_suffix(&IDS[2..6])?)?;
    assert_ne!(middle, wave.serving_id());
    let (bytes, pin) = wave.checkpoint()?;
    let restored = NativeCausalLmWaveAttention::restore(&base, &bytes, &pin)?;
    let new = restored
        .prefill(IDS[..2].to_vec(), BUDGET)?
        .with_suffix(&IDS[2..5])?;
    assert_eq!(new.serving_id(), wave.serving_id());
    assert_eq!((new.geometry_steps(), new.qkv_steps()), (1, 1));
    old.append(3)?;
    assert_eq!(old.serving_id(), id);
    assert_eq!((old.geometry_steps(), old.qkv_steps()), (0, 0));
    check_full(&initial, &old)?;
    check_full(&wave, &new)?;
    assert_ne!(
        bits(old.with_suffix(&[4, 5])?.logit_values()),
        bits(new.logit_values())
    );
    Ok(())
}

#[test]
fn serving_id_binds_lag_without_any_adapters() -> CausalLmResult<()> {
    let base = load();
    let lagged = base.with_key_lag(CausalLmKeyLag { layer: 0, lag: 1 })?;
    let source = adapted(&base, 0, false);
    let other = adapted(&lagged, 0, false);
    assert_ne!(source.serving_id(), other.serving_id());
    let (payload, pin) = source.checkpoint()?;
    assert!(NativeCausalLmWaveAttention::restore(&lagged, &payload, &pin).is_err());
    Ok(())
}

#[test]
fn suffix_can_cross_full_wave_distance_limit() -> CausalLmResult<()> {
    let base = crate::causal_lm::tests::load_long_wave_fixture(725);
    let mut wave = adapted(&base, 0, false);
    wave.config.window = 64;
    // At 128 coordinates, the conservative 725x725 rectangle exceeds 2^26.
    // Actual causal distances are triangular. Both split rectangles fit.
    assert_eq!(base.context_prefill_count(725, BUDGET)?, 725);
    assert!(wave.prefill_input_count(725, BUDGET).is_err());
    let ids: Vec<_> = (0..724).map(|i| i % 11).collect();
    // Exactly the same final length, on opposite sides of the rectangular cap.
    assert!(wave
        .prefill(vec![ids[0]], BUDGET)?
        .suffix_input_count(724)
        .is_err());
    assert_eq!(
        wave.prefill(ids[..2].to_vec(), BUDGET)?
            .suffix_input_count(723)?,
        723
    );
    let paired = wave
        .prefill(ids[..723].to_vec(), BUDGET)?
        .with_suffix(&[ids[723], 3])?;
    let mut prefix = wave.prefill(ids, BUDGET)?;
    assert_eq!(prefix.suffix_input_count(1)?, 1);
    decoder::work_counts::take_cache_rows();
    assert!(prefix.append(3)?.iter().all(|v| v.is_finite()));
    assert_eq!(decoder::work_counts::take_cache_rows(), [2, 2]);
    assert_eq!(prefix.token_ids().len(), 725);
    assert_eq!(prefix.token_ids(), paired.token_ids());
    assert_eq!(bits(prefix.logit_values()), bits(paired.logit_values()));
    assert_eq!(
        prefix.cache_values(),
        base.context_cache_values(725, BUDGET)? + 725 * 128
    );
    Ok(())
}
