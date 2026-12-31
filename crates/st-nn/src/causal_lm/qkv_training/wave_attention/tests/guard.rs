// SPDX-License-Identifier: AGPL-3.0-or-later
use super::*;

#[test]
fn invalid_control_before_backward_pack() -> CausalLmResult<()> {
    let mut wave = adapted(&model(0), 1, false);
    wave.config.symbols.retain(|s| s.id != 9);
    assert!(wave.qkv.model.backward_head.get().is_none());
    let bad = CausalLmWavePair { ids: &[9], ..STILL };
    assert!(wave.step_guarded_indexed(EDIT, bad, STRICT).is_err());
    assert!(wave.qkv.model.backward_head.get().is_none());
    Ok(())
}

const EDIT: CausalLmWavePair<'static> = CausalLmWavePair {
    ids: &[1, 2, 3, 4, 5],
    target: 10,
    alternative: 7,
};
const STILL: CausalLmWavePair<'static> = CausalLmWavePair {
    ids: &[3],
    target: 7,
    alternative: 10,
};
const STRICT: CausalLmWaveGuard<'static> = CausalLmWaveGuard {
    heads: &[0, 1],
    geometry_rate: 64.,
    min_gain: 0.,
    max_margin_drop: 0.,
    max_fisher_rao: 0.,
};

#[test]
fn each_control_order_check_can_veto_on_its_own() -> CausalLmResult<()> {
    let wave = adapted(&model(0), 0, false);
    let edit = [[0., 1.], [1., 0.]].map(|r| NativeCausalLm::contrast_row(&r, 1, 0, 1));
    let control = CausalLmWavePair {
        ids: &[3],
        target: 0,
        alternative: 1,
    };
    let policy = CausalLmWaveGuard {
        max_margin_drop: 10.,
        max_fisher_rao: 4.,
        ..STRICT
    };
    for (before, after, ordered, greedy) in [
        ([2., 1., 0.], [2., 1., 3.], true, false),
        ([1., 1., 3.], [2., 1., 3.], false, true),
        ([2., 1., 3.], [1., 1., 3.], false, true),
        ([2., 1., 3.], [2., 0., 3.], true, true),
    ] {
        let a = Tensor::from_vec(1, 3, before.to_vec())?;
        let b = Tensor::from_vec(1, 3, after.to_vec())?;
        let d = wave.assess_proposal(policy, 1, edit, control, [&a, &b])?;
        assert!(d.edit_improved && d.control_margin_kept && d.control_distribution_kept);
        assert_eq!(
            (d.control_order_kept, d.control_greedy_kept),
            (ordered, greedy)
        );
        assert_eq!(d.accepted, ordered && greedy);
        assert_eq!(d.geometry_steps, u32::from(d.accepted));
    }
    Ok(())
}

#[test]
fn guarded_proposal_matches_full_step_or_leaves_every_byte_untouched() -> CausalLmResult<()> {
    for lag in [0, 1] {
        let base = model(lag);
        let mut candidate = adapted(&base, 0, false);
        let start = candidate.checkpoint()?;
        let reversed = CausalLmWavePair {
            ids: EDIT.ids,
            ..STILL
        };
        let rejected = candidate.step_guarded_indexed(EDIT, reversed, STRICT)?;
        assert!(rejected.edit_improved);
        assert_eq!(rejected.edit_gain, -rejected.control_change);
        assert!(!rejected.control_margin_kept && !rejected.control_distribution_kept);
        assert!(!rejected.accepted);
        assert_eq!(candidate.checkpoint()?, start);

        let high = CausalLmWaveGuard {
            min_gain: rejected.edit_gain.next_up(),
            ..STRICT
        };
        assert!(!candidate.step_guarded_indexed(EDIT, STILL, high)?.accepted);
        assert_eq!(candidate.checkpoint()?, start);
        let mut direct = candidate.clone();
        let same = candidate.step_guarded_indexed(EDIT, STILL, STRICT)?;
        assert!(same.accepted && same.control_logits_identical);
        assert_eq!(same.edit_gain, rejected.edit_gain);
        assert_eq!(same.control_fisher_rao, 0.);
        assert_eq!((same.geometry_steps, same.qkv_steps), (1, 0));
        direct.step_indexed(
            EDIT.ids,
            EDIT.target,
            EDIT.alternative,
            STRICT.geometry_rate,
            AdamWStep::new(0., 0.)?,
        )?;
        assert_eq!(candidate.checkpoint()?, direct.checkpoint()?);
        let (raw, id) = candidate.checkpoint()?;
        let restored = NativeCausalLmWaveAttention::restore(&base, &raw, &id)?;
        assert_eq!(
            restored
                .probe_atlas(EDIT.ids, 10, 7)?
                .arms()
                .last()
                .unwrap()
                .contrast,
            same.edit_candidate
        );
    }
    Ok(())
}

#[test]
fn positive_bounds_are_inclusive_without_mutating_a_warm_qkv() -> CausalLmResult<()> {
    let base = model(0);
    let mut wave = adapted(&base, 0, false);
    wave.step_indexed(EDIT.ids, 10, 7, 0., AdamWStep::new(0.001, 0.01)?)?;
    let checkpoint = wave.checkpoint()?;
    let qkv = wave.qkv.checkpoint()?;
    let reversed = CausalLmWavePair {
        ids: EDIT.ids,
        ..STILL
    };
    let rejected = wave.step_guarded_indexed(EDIT, reversed, STRICT)?;
    assert!(!rejected.accepted && rejected.edit_improved);
    assert!(rejected.control_order_kept && rejected.control_greedy_kept);
    let drop = -rejected.control_change;
    let limit = rejected.control_fisher_rao;
    assert!(drop > 0. && limit > 0.);
    let edge = CausalLmWaveGuard {
        min_gain: rejected.edit_gain,
        max_margin_drop: drop,
        max_fisher_rao: limit,
        ..STRICT
    };
    for policy in [
        CausalLmWaveGuard {
            min_gain: edge.min_gain.next_up(),
            ..edge
        },
        CausalLmWaveGuard {
            max_margin_drop: drop.next_down(),
            ..edge
        },
        CausalLmWaveGuard {
            max_fisher_rao: limit.next_down(),
            ..edge
        },
    ] {
        let d = wave.step_guarded_indexed(EDIT, reversed, policy)?;
        assert!(!d.accepted);
        assert_eq!((d.geometry_steps, d.qkv_steps), (0, 1));
        assert_eq!(wave.checkpoint()?, checkpoint);
    }
    let accepted = wave.step_guarded_indexed(EDIT, reversed, edge)?;
    assert!(accepted.accepted && !accepted.control_logits_identical);
    assert_eq!((accepted.geometry_steps, accepted.qkv_steps), (1, 1));
    assert_eq!(wave.qkv.checkpoint()?, qkv);
    let (bytes, id) = wave.checkpoint()?;
    let mut resumed = NativeCausalLmWaveAttention::restore(&base, &bytes, &id)?;
    for model in [&mut wave, &mut resumed] {
        model.step_indexed(EDIT.ids, 7, 10, 0., AdamWStep::new(0.001, 0.01)?)?;
    }
    assert_eq!(wave.checkpoint()?, resumed.checkpoint()?);
    Ok(())
}

#[test]
fn indexed_heads_execute_only_the_selected_rows() -> CausalLmResult<()> {
    let source = adapted(&model(0), 0, false);
    let mut full = source.clone();
    full.step_indexed(
        EDIT.ids,
        10,
        7,
        STRICT.geometry_rate,
        AdamWStep::new(0., 0.)?,
    )?;
    for head in 0..2 {
        let mut selected = source.clone();
        let heads = [head];
        let decision = selected.step_guarded_indexed(
            EDIT,
            STILL,
            CausalLmWaveGuard {
                heads: &heads,
                ..STRICT
            },
        )?;
        assert!(decision.accepted);
        for i in 0..2 {
            let from = if i == head { &full } else { &source };
            assert_eq!(
                selected.weights.data()[3 * i..3 * i + 3],
                from.weights.data()[3 * i..3 * i + 3]
            );
        }
        assert_eq!(selected.qkv.checkpoint()?, source.qkv.checkpoint()?);
    }
    // A one-token query has no score sensitivity. It must not consume a step.
    let mut wave = source.clone();
    let no_effect = wave.step_guarded_indexed(STILL, EDIT, STRICT)?;
    assert!(!no_effect.accepted && !no_effect.edit_improved);
    assert_eq!(wave.checkpoint()?, source.checkpoint()?);
    Ok(())
}

#[test]
fn guarded_admission_and_failures_are_atomic() -> CausalLmResult<()> {
    let mut wave = adapted(&model(0), 1, false);
    let start = wave.checkpoint()?;
    for heads in [&[][..], &[1, 0], &[1, 1], &[2], &[0, 1, 2], &[usize::MAX]] {
        assert!(wave
            .step_guarded_indexed(EDIT, STILL, CausalLmWaveGuard { heads, ..STRICT })
            .is_err());
    }
    for bad in [
        CausalLmWaveGuard {
            geometry_rate: 0.,
            ..STRICT
        },
        CausalLmWaveGuard {
            max_margin_drop: f64::NAN,
            ..STRICT
        },
        CausalLmWaveGuard {
            max_fisher_rao: f64::INFINITY,
            ..STRICT
        },
        CausalLmWaveGuard {
            min_gain: -1.,
            ..STRICT
        },
    ] {
        assert!(wave.step_guarded_indexed(EDIT, STILL, bad).is_err());
    }
    for bad in [
        CausalLmWavePair { ids: &[], ..STILL },
        CausalLmWavePair {
            ids: &[11],
            ..STILL
        },
        CausalLmWavePair {
            target: 10,
            ..STILL
        },
        CausalLmWavePair {
            target: 11,
            ..STILL
        },
    ] {
        assert!(wave.step_guarded_indexed(EDIT, bad, STRICT).is_err());
        assert!(wave.step_guarded_indexed(bad, EDIT, STRICT).is_err());
    }
    assert_eq!(wave.checkpoint()?, start);
    // Two layers; the readouts share the first layer within each pair.
    let pairs = (5 * 5 * 5 + 3) * 2;
    let logits = 5 * 11;
    wave.qkv.model.limits.max_attention_pairs = pairs - 1;
    wave.qkv.model.limits.max_logit_elements = logits;
    assert!(wave.step_guarded_indexed(EDIT, STILL, STRICT).is_err());
    wave.qkv.model.limits.max_attention_pairs = pairs;
    wave.qkv.model.limits.max_logit_elements -= 1;
    assert!(wave.step_guarded_indexed(EDIT, STILL, STRICT).is_err());
    wave.qkv.model.limits.max_logit_elements = logits;
    wave.step_guarded_indexed(EDIT, STILL, STRICT)?;
    Ok(())
}
