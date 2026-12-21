use super::*;

#[test]
fn projective_single_headwise_shared_and_query_topologies_roundtrip() {
    use ByteDecoderPairMetric::*;
    let p = super::super::tests::plan(AttentionMask::Causal { query_offset: 0 }, 2).unwrap();
    let g = super::super::tests::geometry_for(&p);
    let mixture = g
        .clone()
        .with_mixture(
            &[
                PoincareSquared,
                EuclideanChordSquared,
                CategoricalFisherRaoSquared,
                ComplexProjectiveChordSquared,
            ],
            &vec![vec![0.; 8]; 2],
            &vec![vec![1.; 8]; 2],
        )
        .unwrap();
    let query = InferencePlan::from_operations(
        g.projection().output_layout().clone(),
        vec![InferenceOp::Linear {
            weight: Tensor::from_vec(4, 8, vec![0.02; 32]).unwrap(),
            bias: Tensor::from_vec(1, 8, vec![0.; 8]).unwrap(),
        }],
    )
    .unwrap();
    let headwise = g
        .clone()
        .with_head_pair_metrics(&[
            vec![ComplexProjectiveChordSquared, PoincareSquared],
            vec![EuclideanChordSquared, ComplexProjectiveChordSquared],
        ])
        .unwrap();
    for (geometry, schema) in [
        (
            g.with_pair_metric(ComplexProjectiveChordSquared),
            BYTE_DECODER_METRIC_CHECKPOINT_SCHEMA,
        ),
        (headwise, BYTE_DECODER_HEADWISE_CHECKPOINT_SCHEMA),
        (mixture.clone(), BYTE_DECODER_MIXTURE_CHECKPOINT_SCHEMA),
        (
            mixture
                .with_query_projections(&[query.clone(), query])
                .unwrap(),
            BYTE_DECODER_QUERY_MIXTURE_CHECKPOINT_SCHEMA,
        ),
    ] {
        let plan = p.clone().with_causal_geometry(geometry).unwrap();
        let text = plan.initial_checkpoint().to_json().unwrap();
        let value: serde_json::Value = serde_json::from_str(&text).unwrap();
        assert_eq!(value["schema"], schema);
        assert!(text.contains("complex_projective_chord_squared.v1"));
        let restored = ByteDecoderCheckpoint::from_json(&text).unwrap();
        assert_eq!(restored.to_json().unwrap(), text);
        assert_eq!(restored.plan().parameter_layout(), plan.parameter_layout());
        assert!(ByteDecoderCheckpoint::from_json(&text.replace(
            "complex_projective_chord_squared.v1",
            "complex_projective_chord_squared.v2"
        ))
        .is_err());
    }
}

#[test]
fn checkpoint_rejects_disappearing_weights_in_tables_graphs_and_geometry() {
    let p = super::super::tests::plan(AttentionMask::Causal { query_offset: 0 }, 2).unwrap();
    let g = super::super::tests::query_geometry_for(&p);
    let p = p.with_causal_geometry(g).unwrap();
    let text = p.initial_checkpoint().to_json().unwrap();
    for pointer in [
        "/model/token/values/0",
        "/model/position/values/0",
        "/model/geometry/raw_decay/0",
        "/model/geometry/raw_phase/0",
        "/model/geometry/raw_gains/0/0",
        "/model/geometry/mixture/raw_logits/0/0",
        "/model/geometry/mixture/query_projections/0/parameters/0/values/0",
        "/model/blocks/0/qkv/parameters/0/values/0",
        "/model/head/parameters/0/values/0",
    ] {
        let mut value: serde_json::Value = serde_json::from_str(&text).unwrap();
        *value.pointer_mut(pointer).unwrap() = json!("WEIGHT");
        let template = value.to_string();
        let parse =
            |raw: &str| ByteDecoderCheckpoint::from_json(&template.replace(r#""WEIGHT""#, raw));
        assert!(parse("1e-45").is_ok(), "{pointer}");
        for raw in ["1e-50", "-1e-500"] {
            let error = parse(raw).err().unwrap();
            assert!(
                error
                    .to_string()
                    .contains("model parameter underflows float32"),
                "{pointer}: {error}"
            );
        }
        for raw in ["1e99", r#""0""#, "true", "[1]"] {
            assert!(parse(raw).is_err(), "{pointer}: {raw}");
        }
    }
}

#[test]
fn contextual_checkpoint_preserves_router_graphs_and_refuses_schema_downgrades() {
    let p = super::super::tests::plan(AttentionMask::Causal { query_offset: 0 }, 2).unwrap();
    let g = super::super::tests::query_geometry_for(&p);
    let p = p.with_causal_geometry(g).unwrap();
    let text = p.initial_checkpoint().to_json().unwrap();
    let value: serde_json::Value = serde_json::from_str(&text).unwrap();
    assert_eq!(
        value["schema"],
        BYTE_DECODER_QUERY_MIXTURE_CHECKPOINT_SCHEMA
    );
    let restored = ByteDecoderCheckpoint::from_json(&text).unwrap();
    assert_eq!(restored.to_json().unwrap(), text);
    assert_eq!(restored.plan().parameter_layout(), p.parameter_layout());
    for variant in 0..5 {
        let mut bad = value.clone();
        let mixture = &mut bad["model"]["geometry"]["mixture"];
        match variant {
            0 => bad["schema"] = json!(BYTE_DECODER_MIXTURE_CHECKPOINT_SCHEMA),
            1 => mixture["query_projections"] = serde_json::Value::Null,
            2 => mixture["query_projections"] = json!([]),
            3 => {
                mixture["query_projections"].as_array_mut().unwrap().pop();
            }
            _ => {
                mixture.as_object_mut().unwrap().remove("query_projections");
            }
        }
        assert!(
            ByteDecoderCheckpoint::from_json(&bad.to_string()).is_err(),
            "variant {variant}"
        );
    }
}

#[test]
fn mixture_checkpoint_is_versioned_and_binds_fixed_scales_and_router_values() {
    use ByteDecoderPairMetric::*;
    let p = super::super::tests::plan(AttentionMask::Causal { query_offset: 0 }, 2).unwrap();
    let g = super::super::tests::geometry_for(&p)
        .with_mixture(
            &[
                PoincareSquared,
                EuclideanChordSquared,
                CategoricalFisherRaoSquared,
            ],
            &vec![vec![-0., 0.2, 0.5, 0.1, -0.3, 0.4]; 2],
            &vec![vec![1., 0.8, 24., 1., 1.2, 48.]; 2],
        )
        .unwrap();
    let p = p.with_causal_geometry(g).unwrap();
    let checkpoint = p.initial_checkpoint();
    let text = checkpoint.to_json().unwrap();
    let value: serde_json::Value = serde_json::from_str(&text).unwrap();
    assert_eq!(value["schema"], BYTE_DECODER_MIXTURE_CHECKPOINT_SCHEMA);
    assert!(value["model"]["geometry"].get("pair_metric").is_none());
    assert!(value["model"]["geometry"]
        .get("head_pair_metrics")
        .is_none());
    let decoded = ByteDecoderCheckpoint::from_json(&text).unwrap();
    assert_eq!(decoded.to_json().unwrap(), text);
    assert_eq!(decoded.plan.parameter_layout(), p.parameter_layout());
    assert_eq!(
        decoded
            .plan
            .geometry
            .as_ref()
            .unwrap()
            .mixture()
            .unwrap()
            .raw_logits()[0][0]
            .to_bits(),
        (-0f32).to_bits()
    );
    for variant in 0..11 {
        let mut bad = value.clone();
        match variant {
            0 => bad["schema"] = json!(BYTE_DECODER_HEADWISE_CHECKPOINT_SCHEMA),
            1 => bad["model"]["geometry"]["pair_metric"] = json!("euclidean_chord_squared.v1"),
            2 => {
                bad["model"]["geometry"]["head_pair_metrics"] =
                    json!(vec![vec!["poincare_squared.v1"; 2]; 2])
            }
            3 => bad["model"]["geometry"]["mixture"] = serde_json::Value::Null,
            4 => bad["model"]["geometry"]["mixture"]["raw_logits"] = json!([[0.1, 0.2, 0.3]]),
            5 => bad["model"]["geometry"]["mixture"]["scales"][0][0] = json!(-1.),
            6 => bad["model"]["geometry"]["mixture"]["scales"][0][0] = json!(0.),
            7 => bad["model"]["geometry"]["mixture"]["metrics"][1] = json!("poincare_squared.v1"),
            8 => bad["model"]["geometry"]["mixture"]["scales"] = json!([]),
            9 => bad["model"]["geometry"]["mixture"]["temperature"] = json!(1.),
            _ => bad["model"]["geometry"]["mixture"]["raw_logits"][0][0] = json!(true),
        }
        assert!(
            ByteDecoderCheckpoint::from_json(&bad.to_string()).is_err(),
            "variant {variant}"
        );
    }
    #[cfg(feature = "wgpu")]
    {
        let mut changed = value.clone();
        changed["model"]["geometry"]["mixture"]["raw_logits"][0][0] = json!(0.4);
        let other = ByteDecoderCheckpoint::from_json(&changed.to_string()).unwrap();
        assert_eq!(
            checkpoint.topology_json().unwrap(),
            other.topology_json().unwrap()
        );
        changed["model"]["geometry"]["mixture"]["scales"][0][0] = json!(2.);
        let other = ByteDecoderCheckpoint::from_json(&changed.to_string()).unwrap();
        assert_ne!(
            checkpoint.topology_json().unwrap(),
            other.topology_json().unwrap()
        );
    }
}
use serde_json::json;

fn checkpoint() -> ByteDecoderCheckpoint {
    let plan = super::super::tests::plan(AttentionMask::Causal { query_offset: 0 }, 2).unwrap();
    let geometry = super::super::tests::geometry_for(&plan);
    plan.with_causal_geometry(geometry)
        .unwrap()
        .initial_checkpoint()
}

#[test]
fn initial_gain_replacement_preserves_every_other_checkpoint_field() {
    for metric in [
        ByteDecoderPairMetric::PoincareSquared,
        ByteDecoderPairMetric::EuclideanChordSquared,
        ByteDecoderPairMetric::CategoricalFisherRaoSquared,
        ByteDecoderPairMetric::ComplexProjectiveChordSquared,
    ] {
        let mut plan = checkpoint().plan;
        plan.geometry = plan.geometry.take().map(|g| g.with_pair_metric(metric));
        let original = plan.initial_checkpoint().to_json().unwrap();
        let raw = vec![vec![-0., 0.75], vec![2.5, -0.25]];
        let changed = plan.clone().with_initial_geometry_raw_gains(&raw).unwrap();
        assert_eq!(changed.parameter_layout(), plan.parameter_layout());
        assert_eq!(
            changed.causal_geometry().unwrap().pair_metric(),
            Some(metric)
        );
        let payload = changed.initial_checkpoint().to_json().unwrap();
        let restored = ByteDecoderCheckpoint::from_json(&payload).unwrap();
        assert_eq!(restored.to_json().unwrap(), payload);
        assert_eq!(
            restored.plan().causal_geometry().unwrap().raw_gains()[0][0].to_bits(),
            (-0f32).to_bits()
        );
        let mut expected: serde_json::Value = serde_json::from_str(&original).unwrap();
        expected["model"]["geometry"]["raw_gains"] = json!(raw);
        assert_eq!(
            serde_json::from_str::<serde_json::Value>(&payload).unwrap(),
            expected
        );
        for bad in [
            vec![],
            vec![vec![1.]],
            vec![vec![1., 2.]; 3],
            vec![vec![1.], vec![1., 2.]],
            vec![vec![1., 2.], vec![1., 2., 3.]],
            vec![vec![1., 2.], vec![0., f32::NAN]],
        ] {
            assert!(plan.clone().with_initial_geometry_raw_gains(&bad).is_err());
            assert_eq!(plan.initial_checkpoint().to_json().unwrap(), original);
        }
    }
    let ordinary = super::super::tests::plan(AttentionMask::Causal { query_offset: 0 }, 1).unwrap();
    assert!(ordinary.causal_geometry().is_none());
    assert!(ordinary
        .with_initial_geometry_raw_gains(&[vec![0., 0.]])
        .is_err());
}

#[test]
fn flat_metric_checkpoint_is_explicit_and_keeps_the_same_parameter_owner() {
    let old = checkpoint();
    let mut flat = old.clone();
    flat.plan.geometry = flat
        .plan
        .geometry
        .take()
        .map(|g| g.with_pair_metric(ByteDecoderPairMetric::EuclideanChordSquared));
    let payload = flat.to_json().unwrap();
    let value: serde_json::Value = serde_json::from_str(&payload).unwrap();
    assert_eq!(value["schema"], BYTE_DECODER_METRIC_CHECKPOINT_SCHEMA);
    assert_eq!(
        value["model"]["geometry"]["pair_metric"],
        "euclidean_chord_squared.v1"
    );
    assert_eq!(old.plan.parameter_layout(), flat.plan.parameter_layout());
    let restored = ByteDecoderCheckpoint::from_json(&payload).unwrap();
    assert_eq!(restored.to_json().unwrap(), payload);
    assert_eq!(
        restored.plan.geometry.unwrap().pair_metric(),
        Some(ByteDecoderPairMetric::EuclideanChordSquared)
    );
    for variant in 0..5 {
        let mut bad = value.clone();
        match variant {
            0 => bad["schema"] = json!(BYTE_DECODER_CHECKPOINT_SCHEMA),
            1 => bad["model"]["geometry"]["pair_metric"] = json!("unknown"),
            2 => bad["model"]["geometry"]["pair_metric"] = serde_json::Value::Null,
            3 => {
                bad["model"]["geometry"]
                    .as_object_mut()
                    .unwrap()
                    .remove("pair_metric");
            }
            _ => bad["model"]["geometry"]["pair_metric"] = json!("poincare_squared.v1"),
        }
        assert!(ByteDecoderCheckpoint::from_json(&bad.to_string()).is_err());
    }
    let old_json = old.to_json().unwrap();
    assert!(!old_json.contains("pair_metric"));
    assert!(old_json.contains(BYTE_DECODER_CHECKPOINT_SCHEMA));
    assert_eq!(
        ByteDecoderCheckpoint::from_json(&old_json)
            .unwrap()
            .to_json()
            .unwrap(),
        old_json
    );
}

#[test]
fn fisher_metric_checkpoint_remains_explicit_and_rejects_legacy_schema() {
    let mut checkpoint = checkpoint();
    checkpoint.plan.geometry = checkpoint
        .plan
        .geometry
        .take()
        .map(|g| g.with_pair_metric(ByteDecoderPairMetric::CategoricalFisherRaoSquared));
    let payload = checkpoint.to_json().unwrap();
    let restored = ByteDecoderCheckpoint::from_json(&payload).unwrap();
    assert_eq!(restored.to_json().unwrap(), payload);
    assert_eq!(
        restored.plan.geometry.unwrap().pair_metric(),
        Some(ByteDecoderPairMetric::CategoricalFisherRaoSquared)
    );
    let mut bad: serde_json::Value = serde_json::from_str(&payload).unwrap();
    assert_eq!(bad["schema"], BYTE_DECODER_METRIC_CHECKPOINT_SCHEMA);
    assert_eq!(
        bad["model"]["geometry"]["pair_metric"],
        "categorical_fisher_rao_squared.v1"
    );
    bad["schema"] = json!(BYTE_DECODER_CHECKPOINT_SCHEMA);
    assert!(ByteDecoderCheckpoint::from_json(&bad.to_string()).is_err());
}

#[test]
fn headwise_checkpoint_binds_every_metric_and_retains_canonical_legacy_encodings() {
    use ByteDecoderPairMetric::*;
    let mut original = checkpoint();
    let routing = vec![
        vec![PoincareSquared, CategoricalFisherRaoSquared],
        vec![EuclideanChordSquared, PoincareSquared],
    ];
    original.plan.geometry = original
        .plan
        .geometry
        .take()
        .map(|g| g.with_head_pair_metrics(&routing).unwrap());
    let payload = original.to_json().unwrap();
    let restored = ByteDecoderCheckpoint::from_json(&payload).unwrap();
    assert_eq!(restored.to_json().unwrap(), payload);
    assert_eq!(
        restored.plan.parameter_layout(),
        original.plan.parameter_layout()
    );
    assert_eq!(
        restored
            .plan
            .geometry
            .as_ref()
            .unwrap()
            .head_pair_metrics()
            .unwrap(),
        routing
    );
    let value: serde_json::Value = serde_json::from_str(&payload).unwrap();
    assert_eq!(value["schema"], BYTE_DECODER_HEADWISE_CHECKPOINT_SCHEMA);
    assert!(value["model"]["geometry"].get("pair_metric").is_none());
    assert_eq!(
        value["model"]["geometry"]["head_pair_metrics"],
        json!(routing)
    );
    for variant in 0..11 {
        let mut bad = value.clone();
        match variant {
            0 => bad["schema"] = json!(BYTE_DECODER_CHECKPOINT_SCHEMA),
            1 => bad["schema"] = json!(BYTE_DECODER_METRIC_CHECKPOINT_SCHEMA),
            2 => bad["model"]["geometry"]["head_pair_metrics"] = serde_json::Value::Null,
            3 => bad["model"]["geometry"]["head_pair_metrics"] = json!([]),
            4 => bad["model"]["geometry"]["head_pair_metrics"] = json!([["poincare_squared.v1"]]),
            5 => bad["model"]["geometry"]["head_pair_metrics"][1][0] = json!("unknown"),
            6 => bad["model"]["geometry"]["pair_metric"] = json!("euclidean_chord_squared.v1"),
            7 => {
                bad["model"]["geometry"]
                    .as_object_mut()
                    .unwrap()
                    .remove("head_pair_metrics");
            }
            8 => {
                bad["model"]["geometry"]["head_pair_metrics"] =
                    json!(vec![vec![PoincareSquared; 2]; 2])
            }
            9 => {
                bad["model"]["geometry"]["head_pair_metrics"] =
                    json!(vec![vec![EuclideanChordSquared; 2]; 2])
            }
            _ => {
                bad["model"]["geometry"]["head_pair_metrics"] =
                    json!(vec![vec![CategoricalFisherRaoSquared; 2]; 2])
            }
        }
        assert!(
            ByteDecoderCheckpoint::from_json(&bad.to_string()).is_err(),
            "mutation {variant}"
        );
    }
    let duplicate = payload.replacen(
        "\"head_pair_metrics\":",
        "\"head_pair_metrics\":[],\"head_pair_metrics\":",
        1,
    );
    assert!(ByteDecoderCheckpoint::from_json(&duplicate).is_err());
    let changed = original
        .plan
        .with_initial_geometry_raw_gains(&[vec![0.1, -0.2], vec![0.3, -0.4]])
        .unwrap();
    assert_eq!(
        changed
            .causal_geometry()
            .unwrap()
            .head_pair_metrics()
            .unwrap(),
        routing
    );
}

#[cfg(feature = "wgpu")]
#[test]
fn changing_any_head_changes_topology_without_changing_parameter_values() {
    use ByteDecoderPairMetric::*;
    let mut original = checkpoint();
    let routing = vec![
        vec![PoincareSquared, CategoricalFisherRaoSquared],
        vec![EuclideanChordSquared, PoincareSquared],
    ];
    original.plan.geometry = original
        .plan
        .geometry
        .take()
        .map(|g| g.with_head_pair_metrics(&routing).unwrap());
    let before = original.topology_json().unwrap();
    for block in 0..2 {
        for head in 0..2 {
            let mut changed = original.clone();
            let mut grid = routing.clone();
            grid[block][head] = match grid[block][head] {
                PoincareSquared => EuclideanChordSquared,
                _ => PoincareSquared,
            };
            changed.plan.geometry = changed
                .plan
                .geometry
                .take()
                .map(|g| g.with_head_pair_metrics(&grid).unwrap());
            assert!(original.geometry_parameters_match(&changed).unwrap());
            assert_ne!(before, changed.topology_json().unwrap());
        }
    }
}

#[test]
fn portable_checkpoint_roundtrip_preserves_full_geometry_and_parameter_order() {
    for mut checkpoint in [
        checkpoint(),
        super::super::tests::plan(AttentionMask::Causal { query_offset: 0 }, 1)
            .unwrap()
            .initial_checkpoint(),
    ] {
        for revision in [0, 1, (1u64 << 53) + 1, u64::MAX] {
            checkpoint.attempted_revision = revision;
            let json = checkpoint.to_json().unwrap();
            let restored = ByteDecoderCheckpoint::from_json(&json).unwrap();
            assert_eq!(restored.attempted_revision(), revision);
            assert_eq!(restored.to_json().unwrap(), json);
            assert_eq!(
                restored.plan().parameter_layout(),
                checkpoint.plan().parameter_layout()
            );
            assert_eq!(
                restored.plan().input_layout(),
                checkpoint.plan().input_layout()
            );
            assert_eq!(
                restored.plan().position_capacity(),
                checkpoint.plan().position_capacity()
            );
        }
    }
}

#[test]
fn portable_checkpoint_preserves_f32_bits_without_a_json_value_intermediate() {
    let mut checkpoint = checkpoint();
    let values = [
        0.,
        -0.,
        f32::from_bits(1),
        -f32::from_bits(1),
        f32::MIN_POSITIVE,
        f32::from_bits(0x3f7fffff),
        f32::MAX,
    ];
    checkpoint.plan.token.values[..values.len()].copy_from_slice(&values);
    let restored = ByteDecoderCheckpoint::from_json(&checkpoint.to_json().unwrap()).unwrap();
    assert_eq!(
        restored.plan.token.values[..values.len()]
            .iter()
            .map(|v| v.to_bits())
            .collect::<Vec<_>>(),
        values.map(f32::to_bits)
    );
}

#[test]
fn malformed_checkpoints_reject_topology_semantics_and_noncanonical_clocks() {
    let payload = checkpoint().to_json().unwrap();
    let valid: serde_json::Value = serde_json::from_str(&payload).unwrap();
    for (pointer, value) in [
        ("/schema", json!("unknown")),
        ("/update_rule", json!("adam")),
        ("/window_state", json!("streaming")),
        ("/attempted_revision", json!(1)),
        ("/attempted_revision", json!("01")),
        ("/attempted_revision", json!("+1")),
        ("/attempted_revision", json!("-1")),
        ("/attempted_revision", json!("18446744073709551616")),
        ("/model/token/shape", json!([255, 4])),
        ("/model/position/shape", json!([u32::MAX, 4])),
        ("/model/token/values", json!([0.])),
        ("/model/blocks", json!([])),
        ("/model/blocks/0/heads", json!(0)),
        ("/model/blocks/0/heads", json!(3)),
        ("/model/blocks/0/qkv/parameters/0/role", json!("gain")),
        ("/model/blocks/0/qkv/stages/0/gelu", json!(true)),
        ("/model/blocks/0/output/input_shape", json!([3, 2, 4])),
        ("/model/geometry/curvature", json!(0.)),
        ("/model/geometry/raw_decay", json!([0.])),
        ("/model/geometry/raw_phase", json!([])),
        ("/model/geometry/raw_gains", json!([[0., 0.]])),
        ("/model/geometry/projection/input_shape", json!([1, 6, 4])),
        ("/model/head/parameters/1/values", json!([0.])),
    ] {
        let mut bad = valid.clone();
        *bad.pointer_mut(pointer).unwrap() = value;
        assert!(
            ByteDecoderCheckpoint::from_json(&bad.to_string()).is_err(),
            "{pointer}"
        );
    }
    for pointer in [
        "",
        "/model",
        "/model/blocks/0",
        "/model/geometry",
        "/model/token",
        "/model/head",
        "/model/head/parameters/0",
    ] {
        let mut bad = valid.clone();
        bad.pointer_mut(pointer)
            .unwrap()
            .as_object_mut()
            .unwrap()
            .insert("unknown".into(), json!(true));
        assert!(
            ByteDecoderCheckpoint::from_json(&bad.to_string()).is_err(),
            "{pointer}"
        );
    }
    assert!(ByteDecoderCheckpoint::from_json_with_limit(&payload, payload.len() - 1).is_err());
    assert!(ByteDecoderCheckpoint::from_json(&payload.replace("0.1", "1e100")).is_err());
    assert!(ByteDecoderCheckpoint::from_json(
        &payload.replace("\"schema\":", "\"schema\":\"extra\",\"schema\":")
    )
    .is_err());
}

#[test]
fn checkpoint_import_does_not_drop_richer_attention_projection_operations() {
    let mut record: serde_json::Value =
        serde_json::from_str(&checkpoint().to_json().unwrap()).unwrap();
    record["model"]["blocks"][0]["qkv"]["stages"]
        .as_array_mut()
        .unwrap()
        .push(json!({
            "kind":"pointwise", "parameters":[], "steps":[{"op":"relu", "rhs":null}]
        }));
    assert!(ByteDecoderCheckpoint::from_json(&record.to_string()).is_err());
}

#[test]
fn all_graph_ranks_are_rejected_before_generic_layout_expansion() {
    let valid: serde_json::Value = serde_json::from_str(&checkpoint().to_json().unwrap()).unwrap();
    for pointer in [
        "/model/blocks/0/pre",
        "/model/blocks/0/qkv",
        "/model/blocks/0/output",
        "/model/blocks/0/feed_forward",
        "/model/geometry/projection",
        "/model/head",
    ] {
        let mut bad = valid.clone();
        bad.pointer_mut(pointer).unwrap()["input_shape"] = json!([1, 4]);
        assert!(
            matches!(
                ByteDecoderCheckpoint::from_json(&bad.to_string()),
                Err(InferenceError::ByteDecoder(
                    "checkpoint graph rank must be three"
                ))
            ),
            "{pointer}"
        );
    }
    let mut amplified = valid;
    let pre = &mut amplified["model"]["blocks"][0]["pre"];
    pre["input_shape"] = json!(vec![1; 200_000]);
    pre["parameters"] = json!([]);
    pre["stages"] = json!(vec![
        json!({"kind":"pointwise", "parameters":[],
        "steps":[{"op":"identity", "rhs":null}]});
        4096
    ]);
    let payload = amplified.to_string();
    assert!(payload.len() < 1024 * 1024);
    assert!(matches!(
        ByteDecoderCheckpoint::from_json(&payload),
        Err(InferenceError::ByteDecoder(
            "checkpoint graph rank must be three"
        ))
    ));
}

#[cfg(feature = "wgpu")]
#[test]
fn live_checkpoint_template_has_no_host_weight_allocations() {
    let mut template = CheckpointTemplate::new(checkpoint().plan()).unwrap();
    assert_eq!(template.0.values_mut().count(), 18);
    assert!(template
        .0
        .values_mut()
        .all(|v| v.is_empty() && v.capacity() == 0));
}
