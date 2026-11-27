use super::*;
use crate::geometry_artifact::{DampedPrefixTransportConfig, PrefixRotation};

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
