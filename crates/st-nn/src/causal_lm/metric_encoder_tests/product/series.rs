// SPDX-License-Identifier: AGPL-3.0-or-later
use super::*;

const IDS: [usize; 10] = [1, 2, 3, 4, 5, 6, 2, 3, 4, 7];
const REFS: [usize; 8] = [8, 2, 3, 4, 1, 2, 3, 4];

fn fixture_pair() -> MetricProduct {
    // Generate the bindings' three-head cache fixture without reading their
    // files. Its sine inputs and scaling are f64 before storage as f32.
    let weights = decoder_parameters(3, |i, j| {
        (((i * 7 + j * 3) as f64 * 0.23).sin() * 0.15) as f32
    });
    let mut cfg = config();
    cfg["n_embd"] = json!(3);
    cfg["n_head"] = json!(3);
    let m = NativeCausalLm::from_gpt2_json(
        &serde_json::to_vec(&cfg).unwrap(),
        &archive(&weights),
        Default::default(),
    )
    .unwrap();
    let gate = m
        .query_geometry(
            QueryGeometryConfig {
                layer: 0,
                curvature: -0.75,
                radius: 0.9,
                raw_gain: 0.25,
                decay: 0.5,
            },
            vec![0.25, 1.5, -0.125, -0.75, 0.5, 1.],
        )
        .unwrap();
    let chart = m
        .metric_encoder(
            MetricEncoderConfig {
                layer: 0,
                dimension: 2,
                curvature: -1.25,
                radius: 0.875,
            },
            vec![0.25, 3., -4., 1., -0.5, 1.5, 2., -3.],
            vec![0., 0.5, -0.5],
        )
        .unwrap();
    let a = chart.with_query_policy(&gate).unwrap();
    let b = chart.with_chart_source(CausalEmbeddingSource::Token);
    a.product(&b).unwrap()
}

fn registered() -> ProductMetricBank {
    fixture_pair()
        .policy_bank(1, 3, true)
        .unwrap()
        .step(&IDS, [2, 5], [0.25, 2.])
        .unwrap()
}

fn update(retain: f64) -> RankedChartUpdate {
    RankedChartUpdate::Paired(RankedChartStep {
        radius: 0.125,
        retain,
        max_unseen_norm: None,
        margin_steering: 0.5,
    })
}

fn fit(bank: &ProductMetricBank, retain: f64, steps: usize) -> ProductMetricRefinement {
    bank.refine_chart_ranked_steps(&IDS, [2, 5], (&REFS, [2, 4]), None, update(retain), steps)
        .unwrap()
}

fn weights(bank: &ProductMetricBank) -> Vec<f32> {
    bank.recall(&REFS[..4]).unwrap().1.parameters().to_vec()
}

fn ratio(original: &ProductMetricBank, current: &ProductMetricBank) -> f64 {
    [&REFS[..4], &REFS[4..]]
        .into_iter()
        .map(|ids| {
            let read = |bank: &ProductMetricBank| {
                let (a, b) = bank.recall(ids).unwrap();
                a.product(&b)
                    .unwrap()
                    .forward(ids, [1, 4], true)
                    .unwrap()
                    .logits
            };
            let start = read(original);
            let winner = start
                .data()
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .unwrap()
                .0;
            let gap = |z: &[f32]| {
                let rival = z
                    .iter()
                    .enumerate()
                    .filter(|(i, _)| *i != winner)
                    .map(|(_, x)| *x)
                    .fold(f32::NEG_INFINITY, f32::max);
                f64::from(z[winner]) - f64::from(rival)
            };
            gap(read(current).data()) / gap(start.data())
        })
        .fold(f64::INFINITY, f64::min)
}

#[test]
fn bank_roundtrip_preserves_every_expert_and_future_updates() {
    let other = [8, 3, 2, 1, 6];
    let original = fixture_pair();
    for (factor, suffix, separate) in [(0, 3, false), (1, 3, true), (0, 0, true), (1, 1, false)] {
        let fresh = || {
            fixture_pair()
                .policy_bank(factor, suffix, separate)
                .unwrap()
        };
        let base = original.policy_bank(factor, suffix, separate).unwrap();
        let trained = base.step(&IDS, [2, 5], [0.25, 2.]).unwrap();
        let refined = fit(&trained, 0., 1).bank;
        let dual = refined.step(&other, [1, 5], [0.75, 1.]).unwrap();
        for state in [&base, &trained, &refined, &dual] {
            let (bytes, pin) = state.checkpoint().unwrap();
            let loaded = fresh().restore_checkpoint(&bytes, &pin).unwrap();
            assert_eq!(loaded.metrics(), state.metrics());
            assert_eq!(loaded.losses(), state.losses());
            assert_eq!(loaded.checkpoint().unwrap(), (bytes, pin));
            for ids in [&REFS[..4], &other[..4], &[7, 1, 3, 8]] {
                let tail = |b: &ProductMetricBank| {
                    b.prefill(ids.to_vec(), 512)
                        .unwrap()
                        .with_suffix(&[7])
                        .unwrap()
                        .logit_values()
                        .to_vec()
                };
                assert_eq!(tail(state), tail(&loaded));
            }
            let next = |b: &ProductMetricBank| {
                b.step(&IDS, [2, 5], [0.25, 2.])
                    .unwrap()
                    .checkpoint()
                    .unwrap()
            };
            assert_eq!(next(state), next(&loaded));
        }
    }
}

#[test]
fn bank_checkpoint_rejects_rebinding_and_malformed_payloads() {
    use sha2::{Digest, Sha256};
    let pair = fixture_pair();
    let fresh = pair.policy_bank(1, 3, true).unwrap();
    let source = registered();
    let branch = fit(&source, 0.995, 2);
    assert_eq!(branch.applied_steps, 2);
    let (bytes, pin) = branch.bank.checkpoint().unwrap();
    assert!(fresh
        .restore_checkpoint(&bytes, &source.checkpoint().unwrap().1)
        .is_err());
    let (l, r) = fresh.recall(&REFS[..4]).unwrap();
    let masked = l
        .product(&r.with_masked_chart_tokens(vec![3]).unwrap())
        .unwrap();
    for mismatch in [
        source,
        pair.policy_bank(0, 3, true).unwrap(),
        pair.policy_bank(1, 1, true).unwrap(),
        pair.policy_bank(1, 3, false).unwrap(),
        masked.policy_bank(1, 3, true).unwrap(),
    ] {
        assert!(mismatch.restore_checkpoint(&bytes, &pin).is_err());
    }
    let reject = |raw: &[u8]| {
        let pin = format!("sha256:{:x}", Sha256::digest(raw));
        assert!(fresh.restore_checkpoint(raw, &pin).is_err());
    };
    for n in 0..bytes.len() {
        reject(&bytes[..n]);
    }
    // Magic, owner digest, seven counters, then one CE per candidate.
    let selected =
        b"spiraltorch.product_metric_bank.v1\0".len() + 32 + 4 * (7 + branch.bank.selected());
    let mut negative = bytes.clone();
    negative[selected..selected + 4].copy_from_slice(&(-1f32).to_le_bytes());
    reject(&negative);
    let mut broken = bytes.clone();
    broken.extend_from_slice(&0u32.to_le_bytes());
    reject(&broken);
    // The selected chart may be followed by gates for other metrics.
    let chart: Vec<u8> = weights(&branch.bank)
        .into_iter()
        .flat_map(f32::to_le_bytes)
        .collect();
    let offsets: Vec<_> = bytes
        .windows(chart.len())
        .enumerate()
        .filter_map(|(i, part)| (part == chart).then_some(i))
        .collect();
    assert_eq!(offsets.len(), 1);
    for (p, value) in [(bytes.len() - 4, f32::NAN), (offsets[0], 42.)] {
        let mut bad = bytes.clone();
        bad[p..p + 4].copy_from_slice(&value.to_le_bytes());
        reject(&bad);
    }
    assert_eq!(fresh.contexts(), 0);
    assert_eq!(
        fresh
            .restore_checkpoint(&bytes, &pin)
            .unwrap()
            .checkpoint()
            .unwrap(),
        (bytes, pin)
    );
}

#[test]
#[cfg(feature = "portable-host-lm")]
fn portable_session_uses_both_shared_host_primitives() {
    let m = load();
    assert_eq!(m.host_attention_exp(), "portable_libm_exp_f64.v1");
    assert_eq!(m.host_gelu_tanh(), "portable_libm_tanh_f32.v1");
    let bank = registered();
    let root = bank
        .ranked_chart_session((&REFS, [2, 4]), None, update(0.995))
        .unwrap();
    let first = root.advance(&IDS, [2, 5]).unwrap();
    for next in [
        first.advance(&IDS, [2, 5]).unwrap(),
        first.advance(&[2, 1, 2, 3, 4, 5], [1, 6]).unwrap(),
    ] {
        assert_eq!(next.applied_steps(), 2);
        assert!(next.committed_margin() >= 0.995);
        assert_eq!(next.committed_margin(), ratio(&bank, next.bank()));
        for ids in [&REFS[..4], &REFS[4..]] {
            let ctx = next
                .bank()
                .prefill(ids.to_vec(), 512)
                .unwrap()
                .with_suffix(&[7])
                .unwrap();
            let (left, right) = next.bank().recall(ids).unwrap();
            let read = left
                .product(&right)
                .unwrap()
                .forward(ctx.token_ids(), [1, 5], true)
                .unwrap();
            close(ctx.logit_values(), read.logits.data());
        }
    }
}

#[test]
fn session_branches_share_one_origin_not_the_training_batch() {
    let bank = registered();
    let mut ids = REFS;
    let root = bank
        .ranked_chart_session((&ids, [2, 4]), None, update(0.995))
        .unwrap();
    ids.fill(0);
    assert!(root.last().is_none());
    assert_eq!(root.committed_margin(), 1.);
    assert_eq!(root.remaining_steps(), 16);
    assert_eq!(root.bank().forward_passes(), bank.forward_passes() + 1);
    let first = root.advance(&IDS, [2, 5]).unwrap();
    assert_eq!(first.applied_steps(), 1);
    assert_eq!(first.remaining_steps(), 15);
    let repeated = first.advance(&IDS, [2, 5]).unwrap();
    let fixed = fit(&bank, 0.995, 2);
    assert_eq!(weights(repeated.bank()), weights(&fixed.bank));
    assert_eq!(
        repeated.bank().forward_passes(),
        fixed.bank.forward_passes()
    );
    assert_eq!(repeated.committed_margin(), fixed.committed_margin.unwrap());
    assert_eq!(repeated.last().unwrap().applied_steps, 1);
    assert_eq!(repeated.last().unwrap().initial_loss, fixed.before);
    assert_eq!(repeated.last().unwrap().final_loss(), fixed.final_loss());

    // Same suffix, but one longer row and a different target distribution.
    let next = [2, 1, 2, 3, 4, 5];
    let branch = first.advance(&next, [1, 6]).unwrap();
    let local = first
        .bank()
        .refine_chart_ranked_step(&next, [1, 6], (&REFS, [2, 4]), None, update(0.995))
        .unwrap();
    let report = branch.last().unwrap();
    assert_eq!(report.before, local.before);
    assert_eq!(report.gradient_norm, local.gradient_norm);
    assert_ne!(report.before, fixed.before);
    assert!(report.applied && report.final_loss() < report.initial_loss);
    assert_eq!(branch.applied_steps(), 2);
    assert_ne!(weights(branch.bank()), weights(repeated.bank()));
    assert_eq!(branch.committed_margin(), ratio(&bank, branch.bank()));
    assert!(branch.committed_margin() >= 0.995);
    assert_eq!(
        branch.bank().forward_passes() - first.bank().forward_passes(),
        3 + 2 * report.trials
    );
    assert_eq!(weights(root.bank()), weights(&bank));
    assert_eq!(weights(first.bank()), weights(&fit(&bank, 0.995, 1).bank));
}

#[test]
fn session_rejection_and_input_errors_do_not_advance_the_parent() {
    let bank = registered();
    let floor = fit(&bank, 0., 1).committed_margin.unwrap();
    let start = bank
        .ranked_chart_session((&REFS, [2, 4]), None, update(floor))
        .unwrap();
    let first = start.advance(&IDS, [2, 5]).unwrap();
    assert!(first.advance(&IDS[..9], [2, 5]).is_err());
    assert!(first.advance(&[1, 2, 3, 5, 4], [1, 5]).is_err());
    assert!(first.advance(&[2, 3, 4, 99], [1, 4]).is_err());
    assert!(first.batch_input_count([usize::MAX, 5]).is_err());
    let stop = first.advance(&IDS, [2, 5]).unwrap();
    assert!(!stop.last().unwrap().applied);
    assert_eq!(stop.committed_margin(), floor);
    assert_eq!(stop.last().unwrap().committed_margin, Some(floor));
    assert_eq!(stop.applied_steps(), 1);
    assert_eq!(stop.bank().refinements(), 2);
    assert_eq!(stop.remaining_steps(), 0);
    assert_eq!(weights(stop.bank()), weights(first.bank()));
    assert!(stop.batch_input_count([2, 5]).is_err());
    assert!(stop.advance(&IDS, [2, 5]).is_err());
    assert_eq!(first.remaining_steps(), 15);
    assert!(bank
        .ranked_chart_session((&REFS, [0, 4]), None, update(0.))
        .is_err());
    assert!(bank
        .ranked_chart_session((&REFS[..7], [2, 4]), None, update(0.))
        .is_err());
    assert!(bank
        .ranked_chart_session((&[8, 2, 3, 4, 1, 2, 3, 5], [2, 4]), None, update(0.))
        .is_err());
    assert!(bank
        .ranked_chart_session((&REFS, [2, 4]), Some((&[], [1, 1])), update(0.))
        .is_err());
}

#[test]
fn session_budget_is_enforced_on_the_seventeenth_batch() {
    let bank = registered();
    let mut branch = bank
        .ranked_chart_session((&REFS, [2, 4]), None, update(0.))
        .unwrap();
    for i in 0..16 {
        assert_eq!(branch.remaining_steps(), 16 - i);
        branch = branch.advance(&IDS, [2, 5]).unwrap();
        assert_eq!(branch.applied_steps(), i + 1);
        assert_eq!(branch.committed_margin(), ratio(&bank, branch.bank()));
    }
    assert_eq!(branch.remaining_steps(), 0);
    assert!(branch.batch_input_count([2, 5]).is_err());
    assert!(branch.advance(&IDS, [2, 5]).is_err());
    assert_eq!(branch.bank().refinements(), 16);
}

#[test]
fn session_preserves_anchors_and_visibility_in_each_scope() {
    let bank = registered();
    let options = RankedChartStep {
        radius: 0.125,
        retain: 0.,
        max_unseen_norm: Some(0.05),
        margin_steering: 0.5,
    };
    for mode in ["mean", "per_prompt", "paired"] {
        let update = options.with_margin_scope(mode).unwrap();
        let anchors = Some((&[1][..], [1, 1]));
        let root = bank
            .ranked_chart_session((&REFS, [2, 4]), anchors, update)
            .unwrap();
        let one = root.advance(&IDS, [2, 5]).unwrap();
        let fixed = bank
            .refine_chart_ranked_step(&IDS, [2, 5], (&REFS, [2, 4]), anchors, update)
            .unwrap();
        let report = one.last().unwrap();
        assert_eq!(report.anchor_drift, fixed.anchor_drift);
        assert_eq!(report.protected_rank, 1);
        assert_eq!(report.unseen_norm, fixed.unseen_norm);
        assert_eq!(report.visibility_rejections, fixed.visibility_rejections);
        assert_eq!(report.bank.forward_passes(), fixed.bank.forward_passes());
        assert_eq!(weights(one.bank()), weights(&fixed.bank));
    }
}

#[test]
fn keep_the_original_gap_even_when_two_local_checks_would_pass() {
    let bank = registered();
    let first = fit(&bank, 0.995, 1);
    let rolling = fit(&first.bank, 0.995, 1);
    assert!(first.applied && rolling.applied);
    assert!(rolling.retained_margin.unwrap() >= 0.995);
    assert!(ratio(&bank, &rolling.bank) < 0.995);

    let second = fit(&bank, 0.995, 2);
    assert!(second.applied);
    assert_eq!(second.applied_steps, 2);
    assert_eq!(second.initial_loss, first.before);
    assert_eq!(second.before, first.proposal);
    assert_eq!(second.final_loss(), second.proposal);
    assert_eq!(second.gradient_norm, rolling.gradient_norm);
    assert_eq!(second.margin_cosine, rolling.margin_cosine);
    assert!(second.applied_radius < rolling.applied_radius);
    assert_ne!(weights(&second.bank), weights(&rolling.bank));
    assert_eq!(second.committed_margin, Some(ratio(&bank, &second.bank)));
    assert!(second.committed_margin.unwrap() >= 0.995);
    // One capture, two training and four reference primals, two passes per trial.
    assert_eq!(
        second.bank.forward_passes() - bank.forward_passes(),
        7 + 2 * (first.trials + second.trials)
    );
    assert_eq!(bank.refinements(), 0);
}

#[test]
fn rejected_trial_never_overwrites_a_committed_margin() {
    let bank = registered();
    let first = fit(&bank, 0., 1);
    let floor = first.retained_margin.unwrap();
    let stopped = fit(&bank, floor, 16);
    assert!(!stopped.applied);
    assert_eq!(stopped.applied_steps, 1);
    assert_eq!(stopped.bank.refinements(), 2);
    assert_eq!(stopped.committed_margin, Some(floor));
    assert_eq!(stopped.final_loss(), first.proposal);
    assert_eq!(stopped.initial_loss, first.before);
    assert_eq!(weights(&stopped.bank), weights(&first.bank));
    assert!(stopped.retained_margin.unwrap() < floor);
    let none = fit(&bank, 1., 16);
    assert_eq!(none.applied_steps, 0);
    assert_eq!(none.bank.refinements(), 1);
    assert_eq!(none.committed_margin, Some(1.));
    assert_eq!(none.final_loss(), none.initial_loss);
    for n in [0, 17, usize::MAX] {
        assert!(bank
            .ranked_series_counts([2, 5], [2, 4], None, update(0.), n)
            .is_err());
        assert!(bank
            .refine_chart_ranked_steps(&IDS, [2, 5], (&REFS, [2, 4]), None, update(0.), n)
            .is_err());
    }
}

#[test]
fn prefill_pins_the_recalled_chart_until_the_next_prefill() {
    let bank = registered();
    let prompt = &REFS[..4];
    let old = bank.prefill(prompt.to_vec(), 512).unwrap();
    let after = fit(&bank, 0.995, 2).bank;
    let new = after.prefill(prompt.to_vec(), 512).unwrap();
    assert_ne!(old.logit_values(), new.logit_values());
    let check = |state: &ProductMetricBank, ctx: &MetricProductContext| {
        let (a, b) = state.recall(prompt).unwrap();
        let product = a.product(&b).unwrap();
        let full = product.forward(prompt, [1, 4], true).unwrap();
        close(full.logits.data(), ctx.logit_values());
        // The extra ID makes an unregistered suffix. The cache must not
        // fall back midway through the continuation.
        let suffix = ctx.with_suffix(&[7]).unwrap();
        let expected = product.forward(suffix.token_ids(), [1, 5], true).unwrap();
        close(expected.logits.data(), suffix.logit_values());
    };
    check(&bank, &old);
    check(&after, &new);
    let unknown = vec![8, 2, 3, 7];
    assert_eq!(
        bank.prefill(unknown.clone(), 512).unwrap().logit_values(),
        after.prefill(unknown, 512).unwrap().logit_values()
    );
    assert!(after.prefill_count(2, 512).is_err());
    assert!(after.prefill(prompt.to_vec(), 1).is_err());
    assert!(after.prefill(vec![1, 2, usize::MAX], 512).is_err());
}
