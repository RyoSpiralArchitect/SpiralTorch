use super::*;
use crate::resident::byte_study::{
    optimizer::tests::{designs, recipe, synthetic, wrap},
    tests::valid,
};

fn active() -> Value {
    json!({"kind":"active_global_l2.v1", "max_norm":0.01})
}

fn bind(mut request: Value, clip: Value) -> Value {
    request["schema"] = json!(REQUEST_SCHEMA);
    request["gradient_clip"] = clip;
    request
}

#[test]
fn prepared_contextual_advance_owns_exact_checked_models_and_histories() {
    let design = designs().pop().unwrap();
    let request = bind(wrap(design, recipe()), active()).to_string();
    let study = ByteCorpusStudy::from_json(request.as_bytes()).unwrap();
    let mut saved = synthetic(&study, 1);
    assert_eq!(saved.cases.len(), 25);
    saved.cases[23].training[0].ce = -0.0;
    saved.cases[23].validation[0].batch_losses[0] = f32::from_bits(1);
    let original = saved.to_json().unwrap();
    let prepared = study.prepare_advance(Some(&saved), 2).unwrap();
    assert_eq!(saved.to_json().unwrap(), original);
    assert_eq!((prepared.start, prepared.stop_after), (1, 2));
    study.check_prepared(&prepared).unwrap();

    // Request identity is over the original bytes, not equivalent decoded JSON.
    let other = ByteCorpusStudy::from_json(format!(" {request}").as_bytes()).unwrap();
    assert!(other.check_prepared(&prepared).is_err());
    let cases = prepared.restored.unwrap();
    assert_eq!(cases.len(), saved.cases.len());
    for (case, expected) in cases.iter().zip(&saved.cases) {
        assert_eq!(case.model.to_json().unwrap(), expected.model_json);
        assert_eq!(case.model.attempted_revision(), 1);
        assert!(case.model.adamw_state().is_some());
    }
    saved.cases.last_mut().unwrap().model_json.clear();
    assert!(study.prepare_advance(Some(&saved), 2).is_err());
    drop(saved);
    assert_eq!(cases[23].training[0].ce.to_bits(), (-0.0f32).to_bits());
    assert_eq!(cases[23].validation[0].batch_losses[0].to_bits(), 1);
}

#[test]
fn checkpoint_comparison_tracks_contextual_weights_and_moments_independently() {
    let request = bind(wrap(designs().pop().unwrap(), recipe()), active());
    let study = ByteCorpusStudy::from_json(request.to_string().as_bytes()).unwrap();
    let mut left = synthetic(&study, 2);
    assert_eq!(left.cases.len(), 25);
    let query = study.request.cases[23]
        .parameters
        .iter()
        .position(|p| p.name == "geometry.query_projection.0.weight")
        .unwrap();
    left.cases[23].training[1].ce = 0.;
    let mut right = left.clone();
    let case = &mut right.cases[23];
    case.training[1].ce = -0.;
    case.validation[1].batch_losses[0] = 0.25;
    let mut model: Value = serde_json::from_str(&case.model_json).unwrap();
    model["model"]["token"]["values"][17] = json!(0.75);
    let projection = &mut model["model"]["geometry"]["mixture"]["query_projections"][0];
    projection["parameters"][0]["values"][0] = json!(-0.0);
    projection["parameters"][0]["values"][1] = json!(0.5);
    model["optimizer"]["slots"][query]["first"][1] = json!(0.25);
    model["optimizer"]["slots"][0]["second"][17] = json!(0.125);
    case.model_json = model.to_string();

    let comparison = study.compare_checkpoints(&left, &right).unwrap();
    let diff: Value = serde_json::from_str(&comparison).unwrap();
    let split: Value = serde_json::from_str(
        &study
            .compare_resume_checkpoints(&synthetic(&study, 1), &left, &right)
            .unwrap(),
    )
    .unwrap();
    assert_eq!(split["terminal"], diff);
    let history = &split["checkpoint_loss_history"];
    assert_eq!(history["saved_vs_full"]["different"], 0);
    assert_eq!(history["saved_vs_resumed"]["different"], 0);
    assert_eq!(history["after_cursor"]["different"], 2);
    assert_eq!(
        history["after_cursor"]["first"],
        json!({"case":23,"revision":2,"metric":"training_ce"})
    );
    assert_eq!(diff["state_bits_equal"], false);
    assert_eq!(diff["model_json_differences"], 1);
    assert_eq!(diff["training"]["compared"], 50);
    assert_eq!(
        diff["training"]["first"],
        json!({"case_index":23,"revision":2})
    );
    assert_eq!(
        diff["validation"]["first"],
        json!({"case_index":23,"revision":2,"batch_index":0})
    );
    assert_eq!(diff["geometry"]["differing"], 2);
    assert_eq!(
        diff["geometry"]["first"],
        json!({"case_index":23,"parameter_index":query,"word_index":0})
    );
    assert_eq!(
        diff["adamw_first"]["first"],
        json!({"case_index":23,"parameter_index":query,"word_index":1})
    );
    assert_eq!(
        diff["backbone"]["first"],
        json!({"case_index":23,"parameter_index":0,"word_index":17})
    );
    assert_eq!(diff["adamw_second"]["first"], diff["backbone"]["first"]);
    for group in [
        "training",
        "validation",
        "backbone",
        "adamw_first",
        "adamw_second",
    ] {
        assert_eq!(diff[group]["differing"], 1);
    }
    // A difference in an earlier case must not hide a rejected update later.
    let last = &mut right.cases[24].model_json;
    let mut model: Value = serde_json::from_str(last).unwrap();
    model["optimizer"]["slots"][0]["steps"] = json!(1);
    *last = model.to_string();
    assert!(study.compare_checkpoints(&left, &right).is_err());
    assert!(study.compare_checkpoints(&right, &left).is_err());
}

#[test]
fn captured_contextual_models_bind_readback_clock_and_noop_optimizer() {
    let request = bind(wrap(designs().pop().unwrap(), recipe()), active());
    let study = ByteCorpusStudy::from_json(request.to_string().as_bytes()).unwrap();
    let saved = synthetic(&study, 1);
    let r = &study.request;
    for (case, record) in r.cases.iter().zip(&saved.cases) {
        let values: Vec<_> = case.parameters.iter().map(|p| p.values.clone()).collect();
        let prior = ByteDecoderCheckpoint::from_json(&record.model_json).unwrap();
        let observed = r
            .checked_final_model(
                case,
                1,
                Some(&prior),
                &values,
                FinalModel::Save {
                    unchanged: Some(&prior),
                },
            )
            .unwrap()
            .unwrap();
        assert_eq!(observed, record.model_json);
        assert!(r
            .checked_final_model(case, 1, Some(&prior), &values, FinalModel::ReportOnly)
            .unwrap()
            .is_none());
    }

    let case = &r.cases[23];
    let values: Vec<_> = case.parameters.iter().map(|p| p.values.clone()).collect();
    let json = &saved.cases[23].model_json;
    let prior = ByteDecoderCheckpoint::from_json(json).unwrap();
    let mut record: Value = serde_json::from_str(json).unwrap();
    record["optimizer"]["slots"][0]["steps"] = json!(0);
    let stale = ByteDecoderCheckpoint::from_json(&record.to_string()).unwrap();
    let mut different = values.clone();
    different[0][0] = f32::from_bits(different[0][0].to_bits() ^ 1);
    let frozen = case
        .parameters
        .iter()
        .position(|p| case.parameter_frozen(&p.name))
        .unwrap();
    record["optimizer"]["slots"][frozen]["steps"] = json!(1);
    record["optimizer"]["slots"][0]["steps"] = json!(1);
    let thawed = ByteDecoderCheckpoint::from_json(&record.to_string()).unwrap();
    record["optimizer"]["slots"][frozen]["steps"] = json!(0);
    record["optimizer"]["beta1"] = json!(0.5);
    let foreign = ByteDecoderCheckpoint::from_json(&record.to_string()).unwrap();
    for output in [FinalModel::ReportOnly, FinalModel::Save { unchanged: None }] {
        let verify = |cursor, snapshot: Option<&ByteDecoderCheckpoint>, words: &[Vec<f32>]| {
            r.checked_final_model(case, cursor, snapshot, words, output)
        };
        assert!(verify(1, None, &values).is_err());
        assert!(verify(2, Some(&prior), &values).is_err());
        assert!(verify(1, Some(&stale), &values).is_err());
        assert!(verify(1, Some(&thawed), &values).is_err());
        assert!(verify(1, Some(&foreign), &values).is_err());
        assert!(verify(1, Some(&prior), &different).is_err());
    }
    record["optimizer"]["beta1"] = recipe()["beta1"].clone();
    record["optimizer"]["slots"][0]["first"][0] = json!(0.25);
    let changed = ByteDecoderCheckpoint::from_json(&record.to_string()).unwrap();
    r.checked_final_model(
        case,
        1,
        Some(&changed),
        &values,
        FinalModel::Save { unchanged: None },
    )
    .unwrap();
    assert!(r
        .checked_final_model(
            case,
            1,
            Some(&changed),
            &values,
            FinalModel::Save {
                unchanged: Some(&prior)
            }
        )
        .is_err());
}

#[test]
fn only_stateless_reports_can_omit_the_second_readback() {
    let design = designs().remove(0);
    for request in [
        design.clone(),
        bind(wrap(design, json!({"kind":"stateless_sgd.v1"})), active()),
    ] {
        let study = ByteCorpusStudy::from_json(request.to_string().as_bytes()).unwrap();
        let r = &study.request;
        let case = &r.cases[0];
        let values: Vec<_> = case.parameters.iter().map(|p| p.values.clone()).collect();
        assert!(r
            .checked_final_model(case, 1, None, &values, FinalModel::ReportOnly)
            .unwrap()
            .is_none());
        assert!(r
            .checked_final_model(case, 1, None, &values, FinalModel::Save { unchanged: None })
            .is_err());
    }
}

#[test]
fn explicit_clipping_is_orthogonal_to_all_geometry_designs_and_optimizers() {
    for design in designs() {
        let legacy = ByteCorpusStudy::from_json(design.to_string().as_bytes()).unwrap();
        assert_eq!(
            legacy.gradient_clip_recipe_json().unwrap(),
            r#"{"kind":"disabled.v1"}"#
        );
        for optimizer in [json!({"kind":"stateless_sgd.v1"}), recipe()] {
            let v9 = wrap(design.clone(), optimizer);
            assert!(valid(&v9));
            for policy in [json!({"kind":"disabled.v1"}), active()] {
                let request = bind(v9.clone(), policy);
                let study = ByteCorpusStudy::from_json(request.to_string().as_bytes()).unwrap();
                assert_eq!(study.design_schema(), legacy.design_schema());
                assert_eq!(
                    study.request.arms_per_seed(),
                    legacy.request.arms_per_seed()
                );
                assert_eq!(
                    study.request.checkpoint_schema(),
                    "spiraltorch.byte_corpus.checkpoint.v10"
                );
                assert_eq!(
                    study.request.report_schema(true),
                    "spiraltorch.byte_corpus.result.v10"
                );
                assert_eq!(
                    study.request.report_schema(false),
                    "spiraltorch.byte_corpus.partial.v10"
                );
                for cursor in 0..=study.total_updates() {
                    let saved = synthetic(&study, cursor).to_json().unwrap();
                    let decoded = study.checkpoint_from_json(saved.as_bytes()).unwrap();
                    study.validate_segment(Some(&decoded), cursor).unwrap();
                    assert!(saved.len() < study.checkpoint_size_bound().unwrap());
                }
            }
        }
    }
}

#[test]
fn clipping_cannot_be_implicit_lossy_null_or_ignored_by_legacy_requests() {
    let designs = designs();
    let base = bind(wrap(designs[0].clone(), recipe()), active());
    for field in ["gradient_clip", "optimizer", "design_schema"] {
        let mut value = base.clone();
        value.as_object_mut().unwrap().remove(field);
        assert!(!valid(&value));
        value[field] = Value::Null;
        assert!(!valid(&value));
    }
    for bad in [
        json!({}),
        json!({"kind":"unknown"}),
        json!({"kind":"active_global_l2.v1"}),
        json!({"kind":"disabled.v1","max_norm":1.}),
        json!({"kind":"active_global_l2.v1","max_norm":1.,"extra":0}),
    ] {
        let mut value = base.clone();
        value["gradient_clip"] = bad;
        assert!(!valid(&value));
    }
    for bad in [
        json!(0.),
        json!(-0.),
        json!(-1.),
        json!(true),
        Value::Null,
        json!(1e100),
        json!(1e-100),
        json!(1e-40),
    ] {
        let mut value = base.clone();
        value["gradient_clip"]["max_norm"] = bad;
        assert!(!valid(&value));
    }
    for mut legacy in designs.into_iter().chain([wrap(base_design(), recipe())]) {
        assert!(valid(&legacy));
        legacy["gradient_clip"] = active();
        assert!(!valid(&legacy));
        legacy["gradient_clip"] = Value::Null;
        assert!(!valid(&legacy));
    }
    for bad in [REQUEST_SCHEMA, optimizer::REQUEST_SCHEMA, "unknown"] {
        let mut value = base.clone();
        value["design_schema"] = json!(bad);
        assert!(!valid(&value));
    }
}

fn base_design() -> Value {
    crate::resident::byte_study::tests::fixture()
}

#[test]
fn resume_binds_the_exact_clipping_policy_and_envelope() {
    let request = bind(wrap(base_design(), recipe()), active());
    let study = ByteCorpusStudy::from_json(request.to_string().as_bytes()).unwrap();
    let checkpoint = synthetic(&study, 1);
    let saved = checkpoint.to_json().unwrap();
    for policy in [
        json!({"kind":"disabled.v1"}),
        json!({"kind":"active_global_l2.v1","max_norm":0.02}),
    ] {
        let mut changed = request.clone();
        changed["gradient_clip"] = policy;
        let other = ByteCorpusStudy::from_json(changed.to_string().as_bytes()).unwrap();
        assert!(other.checkpoint_from_json(saved.as_bytes()).is_err());
    }
    let mut changed = checkpoint.clone();
    changed.schema = "spiraltorch.byte_corpus.checkpoint.v9".into();
    assert!(study
        .checkpoint_from_json(changed.to_json().unwrap().as_bytes())
        .is_err());
    let mut v9 = request;
    v9["schema"] = json!(optimizer::REQUEST_SCHEMA);
    v9.as_object_mut().unwrap().remove("gradient_clip");
    let other = ByteCorpusStudy::from_json(v9.to_string().as_bytes()).unwrap();
    assert!(other.checkpoint_from_json(saved.as_bytes()).is_err());
}

#[cfg(all(feature = "wgpu", not(target_arch = "wasm32")))]
fn learning_design() -> Value {
    let mut request = designs()[1].clone();
    request["config"]["width"] = json!(4);
    request["config"]["hidden"] = json!(4);
    // The structural fixture is all 0.1: its symmetry can erase geometry VJPs.
    // Keep paired arms identical but make positions, channels and tokens distinct.
    for case in request["cases"].as_array_mut().unwrap() {
        for parameter in case["parameters"].as_array_mut().unwrap() {
            let name = parameter["name"].as_str().unwrap().to_owned();
            let shape: Vec<usize> = match name.as_str() {
                "token_embedding" => vec![256, 4],
                "position_embedding" => vec![2, 4],
                "geometry.projection.weight" => vec![4, 2],
                _ if name.starts_with("geometry.") => parameter["shape"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|n| n.as_u64().unwrap() as usize)
                    .collect(),
                _ => parameter["shape"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|n| match n.as_u64().unwrap() {
                        2 => 4,
                        6 => 12,
                        n => n as usize,
                    })
                    .collect(),
            };
            let phase = name.bytes().map(u32::from).sum::<u32>() as f32;
            let values: Vec<f32> = (0..shape.iter().product())
                .map(|i| {
                    if name.ends_with(".gain") {
                        1.
                    } else if name.ends_with(".bias") {
                        0.
                    } else {
                        0.35 * (phase + i as f32 * 0.71).sin()
                    }
                })
                .collect();
            parameter["shape"] = json!(shape);
            parameter["values"] = json!(values);
        }
    }
    request
}

#[cfg(all(feature = "wgpu", not(target_arch = "wasm32")))]
#[test]
fn clipped_studies_update_geometry_freeze_and_resume_without_changing_legacy() {
    if std::env::var("SPIRALTORCH_RUN_WGPU_RUNTIME_TESTS").as_deref() != Ok("1") {
        return;
    }
    let runtime = st_backend_wgpu::runtime::ensure_default_runtime_blocking("byte.study.clip")
        .unwrap()
        .0;
    for optimizer in [json!({"kind":"stateless_sgd.v1"}), recipe()] {
        let v9 = wrap(learning_design(), optimizer);
        let legacy = ByteCorpusStudy::from_json(v9.to_string().as_bytes()).unwrap();
        let old = pollster::block_on(legacy.advance(runtime.clone(), None, 2)).unwrap();
        let disabled = ByteCorpusStudy::from_json(
            bind(v9.clone(), json!({"kind":"disabled.v1"}))
                .to_string()
                .as_bytes(),
        )
        .unwrap();
        let off = pollster::block_on(disabled.advance(runtime.clone(), None, 2)).unwrap();
        assert_eq!(off.report["cases"], old.report["cases"]);
        for (a, b) in off.checkpoint.cases.iter().zip(&old.checkpoint.cases) {
            assert_eq!(a.model_json, b.model_json);
        }
        let study = ByteCorpusStudy::from_json(bind(v9, active()).to_string().as_bytes()).unwrap();
        let full = pollster::block_on(study.advance(runtime.clone(), None, 2)).unwrap();
        assert_ne!(
            full.report["cases"][0]["final_parameters"], off.report["cases"][0]["final_parameters"],
            "clipping must affect actual learning"
        );
        let partial = pollster::block_on(study.advance(runtime.clone(), None, 1)).unwrap();
        let checkpoint = study
            .checkpoint_from_json(partial.checkpoint.to_json().unwrap().as_bytes())
            .unwrap();
        let resumed =
            pollster::block_on(study.advance(runtime.clone(), Some(&checkpoint), 2)).unwrap();
        assert_eq!(full.report, resumed.report);
        assert_eq!(
            full.checkpoint.to_json().unwrap(),
            resumed.checkpoint.to_json().unwrap()
        );
        let noop = pollster::block_on(study.advance(runtime.clone(), Some(&resumed.checkpoint), 2))
            .unwrap();
        assert_eq!(full.report, noop.report);
        assert_eq!(
            full.checkpoint.to_json().unwrap(),
            noop.checkpoint.to_json().unwrap()
        );
        for (case, model) in study
            .request
            .cases
            .iter()
            .zip(study.checked_models(&full.checkpoint).unwrap())
        {
            if case.geometry {
                assert_eq!(
                    model
                        .geometry_parameters_match(&study.request.initial_checkpoint(case).unwrap())
                        .unwrap(),
                    case.frozen(),
                    "geometry update policy for {}",
                    case.name
                );
            }
        }
    }
}
