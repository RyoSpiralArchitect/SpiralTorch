use super::*;
use crate::geometry_artifact::{DampedPrefixTransportConfig, PrefixRotation};

// Enumerate all stored rows at their original lag, without writing the cue.
fn read_lags(rows: &Tensor, cue: &[f64], retention: f64) -> Vec<f64> {
    let (steps, width) = rows.shape();
    let mut out = vec![0.; width];
    for i in (0..width).step_by(2) {
        let n = (width - i).min(2);
        let q = [cue[i], if n == 2 { cue[i + 1] } else { 0. }];
        let len = |v: [f64; 2]| (1. + v[0] * v[0] + v[1] * v[1]).sqrt();
        let (mut sum, mut mass) = ([0.; 2], 0.);
        for (t, row) in rows.data().chunks_exact(width).enumerate() {
            let x = [
                f64::from(row[i]),
                if n == 2 { f64::from(row[i + 1]) } else { 0. },
            ];
            let lag = steps - 1 - t;
            let w = retention.powi(lag as i32)
                * (1. + 0.75 * (x[0] * q[0] + x[1] * q[1]) / (len(x) * len(q)));
            let [a, b] = x;
            let v = match if n == 2 { lag % 4 } else { 0 } {
                0 => [a, b],
                1 => [-b, a],
                2 => [-a, -b],
                _ => [b, -a],
            };
            mass += w;
            for j in 0..n {
                sum[j] += w * v[j];
            }
        }
        for j in 0..n {
            out[i + j] = sum[j] / mass;
        }
    }
    out
}

#[test]
fn query_cached_geometry_reads_the_named_site_without_writing_or_decoding() {
    // Block output cannot share a placement with its own attention or MLP.
    let paths = [
        "transformer.h.0.attn",
        "transformer.h.0.mlp",
        "transformer.h.1",
    ];
    // The read is pre-gate and still useful when the intervention is disabled.
    let mut model = load();
    for (i, path) in paths.iter().enumerate() {
        model = model
            .with_keyed_damped_prefix_transport(
                path,
                DampedPrefixTransportConfig {
                    rotation: PrefixRotation::QuarterTurn,
                    retention: 0.75,
                    strength: if i == 1 { 0. } else { 0.5 },
                    ..Default::default()
                },
            )
            .unwrap();
    }
    let ids = [2, 4, 6, 7, 3, 1];
    let shape = [1, ids.len()];
    let budget = NativeCausalLmContext::DEFAULT_MAX_CACHE_VALUES;
    let ctx = NativeCausalLmContext::new(model.clone(), ids.to_vec(), budget).unwrap();
    let root = NativeCausalLmContext::new(model.clone(), ids[..3].to_vec(), budget).unwrap();
    let branch = root.with_suffix(&ids[3..]).unwrap();
    let limits = CausalLmChunkedPrefillLimits {
        max_chunk_steps: 2,
        max_total_attention_pairs: 128,
        max_total_geometry_work: 0,
        max_kv_prefix_copy_values: 128,
    };
    assert_eq!(
        model
            .context_chunked_prefill_plan(ids.len(), budget, limits)
            .unwrap()
            .chunks,
        3
    );
    let chunked =
        NativeCausalLmContext::new_chunked_prefill(model.clone(), ids.to_vec(), budget, limits)
            .unwrap();
    let last = NativeCausalLmContext::new_chunked_prefill_last_output(
        model.clone(),
        ids.to_vec(),
        budget,
        limits,
    )
    .unwrap();
    let saved = (ctx.logit_values().to_vec(), ctx.cache_values());
    let cues = [[0.; 4], [1., -2., 3., -4.], [-1., 2., -3., 4.]];
    for path in paths {
        let mut captured = None;
        let mut hidden = model.embed(&ids, shape).unwrap();
        for layer in 0..model.config.layers {
            hidden = model
                .run_block(
                    layer,
                    hidden,
                    shape,
                    decoder::BlockPass::CaptureGeometry {
                        path,
                        snapshot: &mut captured,
                    },
                )
                .unwrap()
                .output;
        }
        let rows = captured.unwrap().0;
        assert_eq!(ctx.keyed_prefix_width(path).unwrap(), rows.shape().1);
        let retention = model.damped_prefix_transport_retention(path).unwrap();
        for cue in cues {
            let q = cue.map(f64::from);
            let expected: Vec<_> = read_lags(&rows, &q, retention)
                .into_iter()
                .map(|v| v as f32)
                .collect();
            let upstream = [0.25, -0.75, 1., 0.5];
            let objective = |q: &[f64]| {
                read_lags(&rows, q, retention)
                    .iter()
                    .zip(upstream)
                    .map(|(v, d)| v * f64::from(d))
                    .sum::<f64>()
            };
            let numeric = std::array::from_fn::<_, 4, _>(|i| {
                let (mut a, mut b) = (q, q);
                a[i] += 1e-5;
                b[i] -= 1e-5;
                (objective(&a) - objective(&b)) / 2e-5
            });
            for prepared in [&ctx, &branch, &chunked, &last] {
                close(&prepared.read_keyed_prefix(path, &cue).unwrap(), &expected);
                let dq = prepared
                    .read_keyed_prefix_cue_vjp(path, &cue, &upstream)
                    .unwrap();
                for (d, reference) in dq.iter().zip(numeric) {
                    assert!(
                        (f64::from(*d) - reference).abs() < 1e-9 + reference.abs() * 2e-5,
                        "{path}: {d} vs {reference}"
                    );
                }
            }
        }
        assert_ne!(
            ctx.read_keyed_prefix(path, &cues[1]).unwrap(),
            ctx.read_keyed_prefix(path, &cues[2]).unwrap()
        );
    }
    #[cfg(not(target_arch = "wasm32"))]
    decoder::work_counts::take();
    for path in [
        "transformer.h.1.mlp",
        "transformer.h.01",
        "transformer.h.+1.attn",
        "transformer.h.1.",
        "transformer.h.8",
    ] {
        assert!(ctx.read_keyed_prefix(path, &cues[0]).is_err());
    }
    assert!(ctx.read_keyed_prefix(paths[0], &[f32::NAN; 4]).is_err());
    assert!(ctx.read_keyed_prefix(paths[0], &[0.; 3]).is_err());
    let before = root.read_keyed_prefix(paths[1], &cues[2]).unwrap();
    let _ = branch
        .read_keyed_prefix_cue_vjp(paths[1], &cues[1], &cues[2])
        .unwrap();
    let _ = branch.read_keyed_prefix(paths[1], &cues[0]).unwrap();
    assert_eq!(root.read_keyed_prefix(paths[1], &cues[2]).unwrap(), before);
    #[cfg(not(target_arch = "wasm32"))]
    assert_eq!(decoder::work_counts::take(), [0; 3]);
    assert_eq!(ctx.token_ids(), ids);
    assert_eq!(ctx.logit_values(), saved.0);
    assert_eq!(ctx.cache_values(), saved.1);
    let other = load()
        .with_damped_prefix_transport(paths[0], Default::default())
        .unwrap();
    let other = NativeCausalLmContext::new(other, ids.to_vec(), budget).unwrap();
    assert!(other.keyed_prefix_width(paths[0]).is_err());
}

#[test]
fn keyed_transport_has_distinct_ownership_and_matched_trainable_capacity() {
    let base = load();
    let site = "transformer.h.1.mlp";
    let opt = br#"{"retention":0.75,"initial_gate":0.75,"learnable_retention":false}"#;
    let std = base.with_damped_prefix_transport_json(site, opt).unwrap();
    let keyed = base
        .with_keyed_damped_prefix_transport_json(site, opt)
        .unwrap();
    let (a, b) = (
        std.geometry_artifact().unwrap(),
        keyed.geometry_artifact().unwrap(),
    );
    assert_eq!(a.trainable_values(), b.trainable_values());
    assert_eq!(a.trainable_values(), 2 * 4);
    assert_ne!(a.artifact_id(), b.artifact_id());
    assert_ne!(a.layout_id().unwrap(), b.layout_id().unwrap());
    assert!(keyed.with_damped_prefix_transport_json(site, opt).is_err());
    assert!(base
        .with_keyed_damped_prefix_transport_json(site, br#"{"unknown":0}"#)
        .is_err());
    let ids = [2, 4, 6, 7, 3, 1];
    let g = keyed.geometry_loss_gradients(&ids, [1, ids.len()]).unwrap();
    assert!(std.step_geometry_sgd(&g, 0.125).is_err());
    let end = keyed.step_geometry_sgd(&g, 0.125).unwrap();
    assert_ne!(end.geometry_artifact_id(), keyed.geometry_artifact_id());
    assert_eq!(
        end.damped_prefix_transport_retention(site).unwrap(),
        keyed.damped_prefix_transport_retention(site).unwrap()
    );
    let saved = end.geometry_artifact().unwrap();
    let restored = base
        .with_geometry(
            GeometryAdapterArtifact::from_json(
                saved.to_json().as_bytes(),
                saved.artifact_id(),
                base.base_model_identity(),
            )
            .unwrap(),
        )
        .unwrap();
    let full = end.logits(&ids, [1, ids.len()], true).unwrap();
    assert_eq!(restored.logits(&ids, [1, ids.len()], true).unwrap(), full);
    assert_ne!(
        std.logits(&ids, [1, ids.len()], true).unwrap(),
        keyed.logits(&ids, [1, ids.len()], true).unwrap()
    );
    let budget = 2 * 2 * ids.len() * 4 + 34;
    assert_eq!(end.context_cache_values(ids.len(), budget).unwrap(), budget);
    assert!(end.context_cache_values(ids.len(), budget - 1).is_err());
    let limits = CausalLmChunkedPrefillLimits {
        max_chunk_steps: 2,
        max_total_attention_pairs: 128,
        max_total_geometry_work: 0,
        max_kv_prefix_copy_values: 128,
    };
    let ctx = NativeCausalLmContext::new_chunked_prefill_last_output(
        restored,
        ids.to_vec(),
        budget,
        limits,
    )
    .unwrap();
    assert_eq!(ctx.cache_values(), budget);
    close(ctx.logit_values(), full.data());
}

#[test]
fn damped_transport_learns_and_restores_through_causal_decoder() {
    let base = load();
    let first = "transformer.h.0.attn";
    let last = "transformer.h.1.mlp";
    let config = DampedPrefixTransportConfig {
        retention: 0.5,
        initial_gate: 0.75,
        ..Default::default()
    };
    let one = base.with_damped_prefix_transport(first, config).unwrap();
    let model = one
        .with_damped_prefix_transport(
            last,
            DampedPrefixTransportConfig {
                rotation: PrefixRotation::InverseQuarterTurn,
                ..config
            },
        )
        .unwrap();
    assert_eq!(model.base_model_identity(), base.base_model_identity());
    assert_eq!(
        one.geometry_artifact().unwrap().record().placements.len(),
        1
    );
    assert_eq!(
        model.geometry_artifact().unwrap().record().placements.len(),
        2
    );

    let train = [2, 4, 6, 7, 3, 2, 7, 1, 4, 3];
    let g = model.geometry_loss_gradients(&train, [2, 5]).unwrap();
    assert!(g.loss().is_finite());
    for site in [first, last] {
        assert!(g.parameters()[site]["retention_logit"][0].abs() > 1e-7);
    }
    let learned = model.step_geometry_sgd(&g, 0.125).unwrap();
    for site in [first, last] {
        assert_eq!(model.damped_prefix_transport_retention(site).unwrap(), 0.5);
        assert_ne!(
            learned.damped_prefix_transport_retention(site).unwrap(),
            0.5
        );
    }
    assert!(learned.step_geometry_sgd(&g, 0.125).is_err());
    let a = learned.geometry_artifact().unwrap();
    let restored = base
        .with_geometry(
            GeometryAdapterArtifact::from_json(
                a.to_json().as_bytes(),
                a.artifact_id(),
                base.base_model_identity(),
            )
            .unwrap(),
        )
        .unwrap();
    let ids = [2, 4, 6, 7, 3, 1];
    let expected = learned.logits(&ids, [1, ids.len()], true).unwrap();
    assert_eq!(
        restored.logits(&ids, [1, ids.len()], true).unwrap(),
        expected
    );
    assert_ne!(model.logits(&ids, [1, ids.len()], true).unwrap(), expected);
    let cache_words = |steps| 2 * 2 * steps * 4 + 2 * (2 * 4 + 2);
    let budget = cache_words(ids.len());
    let root = NativeCausalLmContext::new(restored.clone(), ids[..2].to_vec(), budget).unwrap();
    let branch = root.with_suffix(&ids[2..]).unwrap();
    assert_eq!(root.cache_values(), cache_words(2));
    assert_eq!(branch.cache_values(), budget);
    assert_eq!(
        restored.context_cache_values(ids.len(), budget).unwrap(),
        budget
    );
    assert!(restored
        .context_cache_values(ids.len(), budget - 1)
        .is_err());
    assert!(branch.with_suffix(&[0]).is_err());
    close(branch.logit_values(), expected.data());
    let limits = CausalLmChunkedPrefillLimits {
        max_chunk_steps: 2,
        max_total_attention_pairs: 128,
        max_total_geometry_work: 0,
        max_kv_prefix_copy_values: 128,
    };
    let plan = restored
        .context_chunked_prefill_plan(ids.len(), budget, limits)
        .unwrap();
    assert_eq!(plan.geometry_prefix_work, 0);
    let chunked = NativeCausalLmContext::new_chunked_prefill_last_output(
        restored,
        ids.to_vec(),
        budget,
        limits,
    )
    .unwrap();
    assert_eq!(chunked.cache_values(), budget);
    close(chunked.logit_values(), expected.data());
}

#[test]
fn damped_transport_initializer_rejects_ambiguous_or_out_of_bounds_attachments() {
    let base = load();
    let site = "transformer.h.1.attn";
    let model = base.with_damped_prefix_transport_json(site, b"{}").unwrap();
    assert_eq!(
        model.geometry_artifact_id(),
        base.with_damped_prefix_transport(site, DampedPrefixTransportConfig::default(),)
            .unwrap()
            .geometry_artifact_id()
    );
    assert!(model
        .with_damped_prefix_transport_json(site, b"{}")
        .is_err());
    assert!(model
        .with_damped_prefix_transport_json("transformer.h.1", b"{}")
        .is_err());
    assert!(base.damped_prefix_transport_retention(site).is_err());
    for invalid in [
        r#"{"retention":0}"#,
        r#"{"retention":1}"#,
        r#"{"retention":1e-12}"#,
        r#"{"rotation":"none"}"#,
        r#"{"max_values":3}"#,
        r#"{"learnable_retention":1}"#,
        r#"{"typo":0}"#,
    ] {
        assert!(
            base.with_damped_prefix_transport_json(site, invalid.as_bytes())
                .is_err(),
            "{invalid}"
        );
    }
    let oversized = vec![b' '; NativeCausalLm::MAX_DAMPED_OPTIONS_BYTES + 1];
    assert!(base
        .with_damped_prefix_transport_json(site, &oversized)
        .is_err());
    let mut record = model.geometry_artifact().unwrap().record().clone();
    record.training = false;
    let frozen = base
        .with_geometry(GeometryAdapterArtifact::create(record).unwrap())
        .unwrap();
    assert!(frozen
        .with_damped_prefix_transport_json("transformer.h.0.mlp", b"{}")
        .is_err());
}

#[test]
fn fixed_retention_preserves_the_primal_and_factual_vjp_but_not_optimizer_ownership() {
    let base = load();
    let site = "transformer.h.1.mlp";
    let fixed = base
        .with_damped_prefix_transport_json(site, br#"{"learnable_retention":false}"#)
        .unwrap();
    let learned = base.with_damped_prefix_transport_json(site, b"{}").unwrap();
    let a = fixed.geometry_artifact().unwrap();
    let b = learned.geometry_artifact().unwrap();
    assert_ne!(a.layout_id().unwrap(), b.layout_id().unwrap());
    let mut normalized = a.record().clone();
    let tensor = normalized.placements[0]
        .tensors
        .iter_mut()
        .find(|t| t.name == "retention_logit")
        .unwrap();
    assert!(!tensor.requires_grad);
    tensor.requires_grad = true;
    assert_eq!(
        GeometryAdapterArtifact::create(normalized)
            .unwrap()
            .artifact_id(),
        b.artifact_id()
    );
    let ids = [2, 4, 6, 7, 3];
    let g = fixed.geometry_loss_gradients(&ids, [1, 5]).unwrap();
    let h = learned.geometry_loss_gradients(&ids, [1, 5]).unwrap();
    assert_eq!(g.loss(), h.loss());
    assert_eq!(g.parameters(), h.parameters());
    assert!(g.parameters()[site]["retention_logit"][0].abs() > 1e-7);
    assert!(learned.step_geometry_sgd(&g, 0.25).is_err());
    let next = fixed.step_geometry_sgd(&g, 0.25).unwrap();
    assert_ne!(fixed.geometry_artifact_id(), next.geometry_artifact_id());
    let other = learned.step_geometry_sgd(&h, 0.25).unwrap();
    let value = fixed.damped_prefix_transport_retention(site).unwrap();
    assert_eq!(next.damped_prefix_transport_retention(site).unwrap(), value);
    assert_ne!(
        other.damped_prefix_transport_retention(site).unwrap(),
        value
    );
    for (x, y) in next.geometry_artifact().unwrap().record().placements[0]
        .tensors
        .iter()
        .zip(&other.geometry_artifact().unwrap().record().placements[0].tensors)
    {
        assert_eq!(x.name, y.name);
        if x.name != "retention_logit" {
            assert_eq!(x.values, y.values);
        }
    }
}
