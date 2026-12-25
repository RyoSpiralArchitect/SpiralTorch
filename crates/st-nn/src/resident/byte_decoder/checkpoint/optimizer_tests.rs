use super::*;
use serde_json::json;
use st_kernel_contracts::adamw::{AdamWConfig, AdamWSlot};

fn checkpoint() -> ByteDecoderCheckpoint {
    let plan = super::super::tests::plan(AttentionMask::Causal { query_offset: 0 }, 2).unwrap();
    let geometry = super::super::tests::query_geometry_for(&plan);
    let mut c = plan
        .with_causal_geometry(geometry)
        .unwrap()
        .initial_checkpoint();
    c.attempted_revision = 3;
    c.optimizer = Some(AdamWState {
        config: AdamWConfig::default(),
        slots: c
            .plan
            .parameter_shapes()
            .unwrap()
            .into_iter()
            .map(|shape| {
                let len = shape.iter().product();
                AdamWSlot {
                    shape,
                    first: vec![-0.0; len],
                    second: vec![0.001; len],
                    steps: 2,
                }
            })
            .collect(),
    });
    c
}

#[test]
fn adamw_checkpoint_preserves_full_topology_history_and_exact_float_bits() {
    let c = checkpoint();
    let text = c.to_json().unwrap();
    assert!(text.contains(BYTE_DECODER_ADAMW_CHECKPOINT_SCHEMA));
    assert!(text.contains("adamw_zero_rate_freeze.v1"));
    let decoded = ByteDecoderCheckpoint::from_json(&text).unwrap();
    assert_eq!(decoded.to_json().unwrap(), text);
    assert_eq!(
        decoded.adamw_state().unwrap().slots[0].first[0].to_bits(),
        (-0.0f32).to_bits()
    );
    assert!(c.escaped_json_size_bound().unwrap() >= serde_json::to_string(&text).unwrap().len());
    assert_eq!(decoded.topology_json().unwrap(), c.topology_json().unwrap());
}

#[test]
fn adamw_checkpoint_rejects_moments_that_would_resume_different_words() {
    let original = checkpoint().to_json().unwrap();
    for field in ["first", "second"] {
        let mut data: serde_json::Value = serde_json::from_str(&original).unwrap();
        let slot = &mut data["optimizer"]["slots"][0];
        slot["steps"] = json!(2);
        slot[field][0] = json!("word");
        let text = data.to_string();
        let read =
            |literal: &str| ByteDecoderCheckpoint::from_json(&text.replace(r#""word""#, literal));
        for literal in [
            "1.0000000596046448",
            "1.000000059604644775390626",
            "18446745173221179393",
            "340282356779733661637539395458142568447",
        ] {
            let error = read(literal).err().unwrap().to_string();
            assert!(
                error.contains("ambiguous optimizer moment"),
                "{field}={literal}: {error}"
            );
        }
        if field == "first" {
            assert!(read("-1.0000000596046448").is_err());
        }
        for (literal, word) in [
            ("1.000000059604644775390625", 1f32),
            ("1.0000000596046449", 1. + f32::EPSILON),
            ("1e-45", f32::from_bits(1)),
            ("-0.0", -0.0),
        ] {
            let restored = read(literal).unwrap();
            let state = restored.adamw_state().unwrap();
            let slot = &state.slots[0];
            let value = if field == "first" {
                slot.first[0]
            } else {
                slot.second[0]
            };
            assert_eq!(value.to_bits(), word.to_bits());
        }
    }
}

#[test]
fn adamw_checkpoint_cannot_narrow_a_nonzero_beta_to_zero() {
    let original: serde_json::Value =
        serde_json::from_str(&checkpoint().to_json().unwrap()).unwrap();
    for key in ["beta1", "beta2"] {
        for tiny in [1e-60, -1e-60] {
            let mut changed = original.clone();
            changed["optimizer"][key] = json!(tiny);
            assert!(ByteDecoderCheckpoint::from_json(&changed.to_string()).is_err());
        }
    }
}

#[test]
fn adamw_unstarted_slot_checks_the_original_decimal() {
    let mut model: serde_json::Value =
        serde_json::from_str(&checkpoint().to_json().unwrap()).unwrap();
    let slot = &mut model["optimizer"]["slots"][0];
    slot["steps"] = json!(0);
    for field in ["first", "second"] {
        slot[field].as_array_mut().unwrap().fill(json!(0.0));
    }
    for field in ["first", "second"] {
        let mut changed = model.clone();
        changed["optimizer"]["slots"][0][field][0] = json!("testword");
        let text = changed.to_string();
        let read = |s: &str| ByteDecoderCheckpoint::from_json(&text.replace("\"testword\"", s));
        read("0e-500").unwrap();
        for value in ["1e-400", "-1E-400"] {
            assert!(read(value).is_err(), "{field}: {value}");
        }
    }
}

#[test]
fn adamw_checkpoint_cannot_erase_nonzero_moments_when_narrowing() {
    let original: serde_json::Value =
        serde_json::from_str(&checkpoint().to_json().unwrap()).unwrap();
    for steps in [0, 2] {
        for field in ["first", "second"] {
            for tiny in [1e-60, -1e-60, 2f64.powi(-150)] {
                let mut changed = original.clone();
                let slot = &mut changed["optimizer"]["slots"][0];
                slot["steps"] = json!(steps);
                for name in ["first", "second"] {
                    slot[name].as_array_mut().unwrap().fill(json!(0.0));
                }
                assert!(ByteDecoderCheckpoint::from_json(&changed.to_string()).is_ok());
                changed["optimizer"]["slots"][0][field][0] = json!(tiny);
                assert!(ByteDecoderCheckpoint::from_json(&changed.to_string()).is_err());
            }
        }
    }
}

#[test]
fn adamw_raw_decimal_transport_rejects_underflow_before_f64_rounding() {
    let raw = checkpoint().to_json().unwrap();
    for key in ["first", "second", "beta1", "beta2"] {
        let mut model: serde_json::Value = serde_json::from_str(&raw).unwrap();
        let optimizer = &mut model["optimizer"];
        let moment = matches!(key, "first" | "second");
        if moment {
            optimizer["slots"][0][key][0] = json!("testword");
        } else {
            optimizer[key] = json!("testword");
        }
        let text = model.to_string();
        let read = |literal: &str| {
            ByteDecoderCheckpoint::from_json(&text.replace("\"testword\"", literal))
        };
        read("0e-500").unwrap();
        for tiny in ["1e-400", "-1e-400"] {
            assert!(read(tiny).is_err(), "{key}: {tiny}");
        }
        if moment {
            let ambiguous = read("1.000000059604644775390626").err().unwrap();
            assert!(ambiguous.to_string().contains("ambiguous optimizer moment"));
            let restored = read("1.0000000596046449").unwrap();
            let slot = &restored.adamw_state().unwrap().slots[0];
            let actual = if key == "first" {
                slot.first[0]
            } else {
                slot.second[0]
            };
            assert_eq!(actual.to_bits(), 1_f32.to_bits() + 1);
        }
    }
}

#[test]
fn adamw_checkpoint_round_trips_representable_subnormal_moments() {
    let mut c = checkpoint();
    let slot = &mut c.optimizer.as_mut().unwrap().slots[0];
    slot.first[0] = -f32::from_bits(1);
    slot.second[0] = f32::from_bits(1);
    let decoded = ByteDecoderCheckpoint::from_json(&c.to_json().unwrap()).unwrap();
    let restored = &decoded.adamw_state().unwrap().slots[0];
    assert_eq!(restored.first[0].to_bits(), 0x8000_0001);
    assert_eq!(restored.second[0].to_bits(), 1);
}

#[test]
fn adamw_checkpoint_rejects_missing_downgraded_and_malformed_state() {
    let original: serde_json::Value =
        serde_json::from_str(&checkpoint().to_json().unwrap()).unwrap();
    for kind in 0..16 {
        let mut bad = original.clone();
        match kind {
            0 => {
                bad.as_object_mut().unwrap().remove("optimizer");
            }
            1 => bad["optimizer"] = json!(null),
            2 => bad["schema"] = json!(BYTE_DECODER_QUERY_MIXTURE_CHECKPOINT_SCHEMA),
            3 => bad["update_rule"] = json!("stateless_sgd.v1"),
            4 => bad["optimizer"]["beta1"] = json!(1.0),
            5 => bad["optimizer"]["epsilon"] = json!(0.0),
            6 => bad["optimizer"]["slots"][0]["second"][0] = json!(-0.1),
            7 => bad["optimizer"]["slots"][0]["steps"] = json!(4),
            8 => bad["optimizer"]["slots"][0]["steps"] = json!(0),
            9 => bad["optimizer"]["slots"][0]["shape"] = json!([1]),
            10 => bad["optimizer"]["slots"][0]["first"] = json!([]),
            11 => bad["optimizer"]["slots"].as_array_mut().unwrap().clear(),
            12 => bad["optimizer"]["unknown"] = json!(true),
            13 => {
                bad.as_object_mut().unwrap().remove("model_schema");
            }
            14 => bad["model_schema"] = json!(null),
            _ => bad["model_schema"] = json!(BYTE_DECODER_CHECKPOINT_SCHEMA),
        }
        assert!(
            ByteDecoderCheckpoint::from_json(&bad.to_string()).is_err(),
            "variant {kind}"
        );
    }
    let old = checkpoint().plan.initial_checkpoint().to_json().unwrap();
    assert!(!old.contains("optimizer"));
    let mut bad: serde_json::Value = serde_json::from_str(&old).unwrap();
    bad["optimizer"] = json!(null);
    assert!(ByteDecoderCheckpoint::from_json(&bad.to_string()).is_err());
}

#[test]
fn adamw_geometry_discriminators_cannot_disappear_on_resume() {
    let p = super::super::tests::plan(AttentionMask::Causal { query_offset: 0 }, 2).unwrap();
    let g = super::super::tests::geometry_for(&p);
    for (geometry, omitted) in [
        (
            g.clone()
                .with_pair_metric(ByteDecoderPairMetric::EuclideanChordSquared),
            "pair_metric",
        ),
        (
            g.clone()
                .with_pair_metric(ByteDecoderPairMetric::CategoricalFisherRaoSquared),
            "pair_metric",
        ),
        (
            g.with_head_pair_metrics(&vec![
                vec![
                    ByteDecoderPairMetric::EuclideanChordSquared,
                    ByteDecoderPairMetric::PoincareSquared
                ];
                2
            ])
            .unwrap(),
            "head_pair_metrics",
        ),
    ] {
        let mut c = p
            .clone()
            .with_causal_geometry(geometry)
            .unwrap()
            .initial_checkpoint();
        c.optimizer = Some(AdamWState {
            config: AdamWConfig::default(),
            slots: c
                .plan
                .parameter_shapes()
                .unwrap()
                .into_iter()
                .map(|shape| {
                    let len = shape.iter().product();
                    AdamWSlot {
                        shape,
                        first: vec![0.0; len],
                        second: vec![0.0; len],
                        steps: 0,
                    }
                })
                .collect(),
        });
        let text = c.to_json().unwrap();
        assert_eq!(
            ByteDecoderCheckpoint::from_json(&text)
                .unwrap()
                .to_json()
                .unwrap(),
            text
        );
        let mut bad: serde_json::Value = serde_json::from_str(&text).unwrap();
        assert!(bad["model"]["geometry"]
            .as_object_mut()
            .unwrap()
            .remove(omitted)
            .is_some());
        assert!(
            ByteDecoderCheckpoint::from_json(&bad.to_string()).is_err(),
            "missing {omitted}"
        );
    }
}
