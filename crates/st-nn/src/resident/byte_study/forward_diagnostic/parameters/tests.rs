use super::*;
use crate::resident::byte_study::optimizer::tests::{designs, recipe, synthetic, wrap};

fn fixture() -> (ByteCorpusStudy, ByteCorpusStudyCheckpoint, Value, Value) {
    let mut request = wrap(designs().pop().unwrap(), recipe());
    request["schema"] = json!("spiraltorch.byte_corpus.request.v10");
    request["gradient_clip"] = json!({"kind":"active_global_l2.v1","max_norm":0.01});
    let study = ByteCorpusStudy::from_json(request.to_string().as_bytes()).unwrap();
    let saved = synthetic(&study, 1);
    let case = &study.request.cases[23];
    let model = study.case_checkpoint(&saved, &case.name).unwrap();
    let (direct, expected) = roster(model.plan().parameter_layout());
    let forwards =
        (2 + saved.cases[23].validation.len() * study.request.validation_batches.len()).to_string();
    let mut bytes = 0;
    let mut graphs = vec![];
    for graph in expected {
        let mut shapes = vec![];
        let mut bits = vec![];
        let slots: Vec<_> = graph.slots.chain(graph.router).collect();
        for &slot in &slots {
            let p = &case.parameters[slot];
            shapes.push(if graph.router == Some(slot) {
                vec![p.values.len()]
            } else {
                p.shape.clone()
            });
            bits.push(p.values.iter().map(|x| x.to_bits()).collect::<Vec<_>>());
            bytes += 4 * p.values.len();
        }
        // Independent wire fixture: one batch, two positions, width two.
        let query_width = 2 * case.mixture.as_ref().unwrap().metrics.len();
        let query_widths = [2, query_width, query_width];
        let widths: &[usize] = match graph.name.as_str() {
            "geometry.projection" | "block.0.pre" | "block.0.attention.output" => &[2, 2],
            "geometry.query.0" => &query_widths,
            "block.0.attention.qkv" => &[2, 6],
            "block.0.feed_forward" => &[2, 2, 2, 2],
            "head" => &[2, 2, 256],
            _ => panic!("unexpected graph"),
        };
        let activation_shapes: Vec<_> = widths.iter().map(|&w| [1, 2, w]).collect();
        let activation_bits: Vec<_> = widths.iter().map(|&w| vec![0u32; 2 * w]).collect();
        let flags = vec![0u32; widths.len() + 3];
        bytes += 4 * (flags.len() + 1 + activation_bits.iter().map(Vec::len).sum::<usize>());
        graphs.push(json!({"name":graph.name,"model_slots":slots,"diagnostic":{
            "parameter_shapes":shapes,"parameter_bits":bits,"parameter_revision":"2",
            "input_generation":forwards,"submitted_forward":forwards,"submitted_backwards_at_capture":"1",
            "activation_shapes":activation_shapes, "activation_bits":activation_bits,
            "forward_flags":flags,"prediction_flags":0}}));
    }
    assert_eq!(
        bytes,
        study.forward_comparison_capture_bytes(&case.name).unwrap()
    );
    let capture = json!({
        "schema":"spiraltorch.byte_decoder_graph_diagnostic.v1","value_encoding":"f32_raw_u32_bits",
        "counter_encoding":"u64_decimal_strings","diagnostic_only":true,"release_ready":false,
        "parameter_revision":"1","submitted_forward":forwards,"captured_bytes":bytes,"direct_model_slots":direct,
        "model_parameter_shapes":case.parameters.iter().map(|p| &p.shape).collect::<Vec<_>>(),
        "graphs":graphs});
    let outcome = study.forward_diagnostic_outcome(
        &case.name,
        (0, None),
        2,
        bytes,
        Err("later synthetic failure".into()),
        &ForwardCapture::Captured(()),
    );
    (study, saved, outcome, capture)
}

#[test]
fn comparison_budget_counts_lowered_graphs_only() {
    let input = crate::resident::byte_study::tests::fixture();
    let study = ByteCorpusStudy::from_json(input.to_string().as_bytes()).unwrap();
    // Pre, fused QKV, output, feed (GELU folded into up), head.
    let plain = 4 * (18 + 40 + 20 + 40 + 1299);
    assert_eq!(
        study.forward_comparison_capture_bytes("plain").unwrap(),
        plain
    );
    assert_eq!(
        study.forward_comparison_capture_bytes("geometry").unwrap(),
        plain + 80
    );
    assert!(study.forward_comparison_capture_bytes("unknown").is_err());

    let (study, _, _, _) = fixture();
    let fixed = &study.request.cases[10];
    let query = &study.request.cases[23];
    let outputs = study.request.config.heads * query.mixture.as_ref().unwrap().metrics.len();
    // Fixed logits are direct. Query adds two output rows twice, input,
    // linear weights and bias, the bound logits and seven guard words.
    assert_eq!(
        study.forward_comparison_capture_bytes(&fixed.name).unwrap(),
        plain + 80
    );
    assert_eq!(
        study.forward_comparison_capture_bytes(&query.name).unwrap(),
        plain + 80 + 4 * (11 + 8 * outputs)
    );
}

#[test]
fn comparison_budget_checks_worst_case_encoding_before_multiplication() {
    let last = (ByteCorpusStudy::FORWARD_COMPARISON_MAX_JSON_BYTES - CAPTURE_METADATA_BYTES)
        / JSON_BYTES_PER_WORD;
    assert_eq!(portable_capture_bytes(last).unwrap(), 4 * last);
    for words in [0, last + 1, 8_388_608, usize::MAX] {
        assert!(portable_capture_bytes(words).is_err());
    }
}

fn files(outcome: &Value, capture: &Value) -> Result<[Vec<u8>; 3]> {
    let report = outcome
        .get("report")
        .map(|r| digest(r.to_string().as_bytes()));
    let outcome = serde_json::to_vec(outcome)?;
    let capture = serde_json::to_vec(capture)?;
    let mut files = json!({"capture.json":digest(&capture),"run-outcome.json":digest(&outcome)});
    if let Some(hash) = report {
        files["report.json"] = json!(hash);
    }
    let receipt =
        serde_json::to_vec(&json!({"schema":"spiraltorch.byte_forward_files.v1","files":files}))?;
    Ok([receipt, outcome, capture])
}

fn compare(
    study: &ByteCorpusStudy,
    saved: &ByteCorpusStudyCheckpoint,
    outcome: &Value,
    capture: &Value,
) -> Result<Value> {
    let [receipt, outcome, capture] = files(outcome, capture)?;
    Ok(serde_json::from_str(&study.compare_forward_parameters(
        saved,
        &receipt,
        &digest(&receipt),
        &outcome,
        &capture,
    )?)?)
}

fn loss(study: &ByteCorpusStudy, outcome: &Value, capture: &Value) -> Result<Value> {
    let [receipt, outcome, capture] = files(outcome, capture)?;
    Ok(serde_json::from_str(&study.compare_forward_loss(
        &receipt,
        &digest(&receipt),
        &outcome,
        &capture,
    )?)?)
}

#[test]
fn loss_uses_selected_report_revision_and_shifted_window_not_owner_weights() {
    let (study, _, mut outcome, mut capture) = fixture();
    let partial = loss(&study, &outcome, &capture).unwrap();
    assert_eq!(partial["run_status"], "error");
    assert!(partial["reported_ce_f32_bits"].is_null() && partial["comparison"].is_null());
    complete(&study, &mut outcome);
    outcome["report"]["cases"][23]["training"][1]["ce"] = json!(1.25);
    let uniform = loss(&study, &outcome, &capture).unwrap();
    assert_eq!(uniform["reported_ce_f32_bits"], 1.25_f32.to_bits());
    assert_eq!(uniform["comparison"]["rows"], 2);
    let ln_vocab = 256_f64.ln() as f32;
    assert_eq!(uniform["comparison"]["cpu_ce_f32_bits"], ln_vocab.to_bits());
    assert_eq!(uniform["comparison"]["same_f32_bits"], false);
    assert_eq!(
        uniform["comparison"]["reported_minus_cpu"],
        1.25 - f64::from(ln_vocab)
    );
    let head = capture["graphs"].as_array().unwrap().len() - 1;
    // The selected window begins at offset two, not zero. Its first label
    // is the byte at offset three and the final input's label is at four.
    assert_eq!(study.request.train_batches[1], vec![(0, 2)]);
    assert_eq!(&study.request.train_documents[0][3..5], &[4, 5]);
    capture["graphs"][head]["diagnostic"]["activation_bits"][2][4] = json!(1000_f32.to_bits());
    let half = loss(&study, &outcome, &capture).unwrap();
    assert_eq!(
        half["comparison"]["cpu_ce_f32_bits"],
        (ln_vocab / 2.).to_bits()
    );
    capture["graphs"][head]["diagnostic"]["activation_bits"][2][261] = json!(1000_f32.to_bits());
    outcome["report"]["cases"][23]["training"][1]["ce"] = json!(-0.0);
    let zero = loss(&study, &outcome, &capture).unwrap();
    assert_eq!(zero["reported_ce_f32_bits"], (-0.0_f32).to_bits());
    assert_eq!(zero["comparison"]["cpu_ce_f32_bits"], 0);
    assert_eq!(zero["comparison"]["same_f32_bits"], false);
    outcome["report"]["cases"][23]["training"][1]["ce"] = json!(0.);
    assert_eq!(
        loss(&study, &outcome, &capture).unwrap()["comparison"]["same_f32_bits"],
        true
    );
}

#[test]
fn loss_comparison_preserves_guards_and_rejects_repinned_bad_layouts() {
    let (study, _, mut outcome, capture) = fixture();
    complete(&study, &mut outcome);
    let mut guarded = capture.clone();
    guarded["graphs"][0]["diagnostic"]["forward_flags"][0] = json!(1);
    let result = loss(&study, &outcome, &guarded).unwrap();
    assert!(result["comparison"].is_null());
    assert_eq!(result["guarded_graphs"], json!(["geometry.projection"]));
    let mut bad = capture.clone();
    let head = bad["graphs"].as_array().unwrap().len() - 1;
    bad["graphs"][head]["diagnostic"]["activation_bits"][2][0] = json!(f32::NAN.to_bits());
    let result = loss(&study, &outcome, &bad).unwrap();
    assert!(result["comparison"].is_null());
    assert_eq!(result["nonfinite_graph_words"], true);
    for (field, value) in [
        (
            "activation_shapes",
            json!([[1, 2, 2], [1, 2, 2], [2, 1, 256]]),
        ),
        ("submitted_forward", json!("1")),
        ("parameter_bits", json!([])),
    ] {
        let mut wrong = capture.clone();
        wrong["graphs"][head]["diagnostic"][field] = value;
        assert!(loss(&study, &outcome, &wrong).is_err(), "{field}");
    }
    for (field, value) in [
        ("requested_before_update", json!(0)),
        ("start_after_update", json!(2)),
        ("resume_checkpoint_json_sha256", json!("not a pin")),
        ("case", json!("not a case")),
    ] {
        let mut wrong = outcome.clone();
        wrong[field] = value;
        assert!(loss(&study, &wrong, &capture).is_err(), "{field}");
    }
}

#[test]
fn direct_resume_requires_every_saved_history_even_with_fresh_digests() {
    let (study, saved, mut outcome, mut capture) = fixture();
    complete(&study, &mut outcome);
    outcome["start_after_update"] = json!(1);
    outcome["resume_checkpoint_json_sha256"] = json!(resume_digest(Some(&saved)).unwrap());
    capture["submitted_forward"] = json!("1");
    for graph in capture["graphs"].as_array_mut().unwrap() {
        let d = &mut graph["diagnostic"];
        d["submitted_forward"] = json!("1");
        d["input_generation"] = json!("1");
        d["parameter_revision"] = json!("1");
        d["submitted_backwards_at_capture"] = json!("0");
    }
    for (row, old) in outcome["report"]["cases"]
        .as_array_mut()
        .unwrap()
        .iter_mut()
        .zip(&saved.cases)
    {
        row["training"][0] = json!(old.training[0]);
        for (i, point) in old.validation.iter().enumerate() {
            row["validation"][i] = point.report(&study.request);
        }
    }
    assert_eq!(
        compare(&study, &saved, &outcome, &capture).unwrap()["reference_relation"],
        "immediate_resume_input"
    );
    let mut prefix_only = outcome.clone();
    prefix_only["report"]["cases"][0]["validation"] = json!(saved.cases[0].validation);
    assert!(compare(&study, &saved, &prefix_only, &capture).is_err());
    for path in [
        "/report/cases/23/training/0/ce",
        "/report/cases/0/training/0/ce",
        "/report/cases/0/validation/0/batch_losses/0",
    ] {
        let mut wrong = outcome.clone();
        *wrong.pointer_mut(path).unwrap() = json!(12.5);
        assert!(compare(&study, &saved, &wrong, &capture).is_err(), "{path}");
    }
}

#[test]
fn pre_backward_comparison_rejects_mixed_boundaries() {
    let (study, saved, outcome, capture) = fixture();
    for (name, value) in [
        ("selected_update", json!(2)),
        ("accepted_ce_f32_bits", json!(0)),
        ("accepted_ce_f32_bits", Value::Null),
    ] {
        let mut mixed = outcome.clone();
        mixed[name] = value.clone();
        assert!(compare(&study, &saved, &mixed, &capture).is_err(), "{name}");
        let mut mixed = capture.clone();
        mixed[name] = value;
        assert!(compare(&study, &saved, &outcome, &mixed).is_err(), "{name}");
    }
}

#[test]
fn checkpoint_loss_cannot_hide_a_negative_value_by_narrowing() {
    let (study, saved, _, _) = fixture();
    for path in [
        "/cases/0/training/0/ce",
        "/cases/0/validation/0/batch_losses/0",
    ] {
        let mut input = serde_json::to_value(&saved).unwrap();
        *input.pointer_mut(path).unwrap() = json!("loss-placeholder");
        let template = input.to_string();
        let parse = |s: &str| {
            study.checkpoint_from_json(template.replace("\"loss-placeholder\"", s).as_bytes())
        };
        let restored = parse("-0.0").unwrap();
        assert_eq!(
            serde_json::to_value(restored)
                .unwrap()
                .pointer(path)
                .unwrap()
                .as_f64()
                .unwrap()
                .to_bits(),
            (-0.0f64).to_bits()
        );
        for value in ["-1e-50", "-1E-400"] {
            assert!(parse(value).is_err(), "{path}: {value}");
        }
    }
}

#[test]
fn contextual_bindings_distinguish_reference_from_actual_resume() {
    let (study, saved, mut outcome, mut capture) = fixture();
    let reference = compare(&study, &saved, &outcome, &capture).unwrap();
    assert_eq!(reference["reference_relation"], "same_cursor_reference");
    assert_eq!(reference["run_status"], "error");
    assert_eq!(reference["word_differences"], 0);
    assert_eq!(reference["release_ready"], false);
    let direct = reference["direct_model_slots_not_compared"]
        .as_array()
        .unwrap();
    assert_eq!(&direct[..4], &[json!(0), json!(1), json!(4), json!(5)]);
    let mut different = saved.clone();
    let mut record: Value = serde_json::from_str(&saved.cases[23].model_json).unwrap();
    record["model"]["head"]["parameters"][0]["values"][0] = json!(0.25);
    different.cases[23].model_json = record.to_string();
    let drift = compare(&study, &different, &outcome, &capture).unwrap();
    assert_eq!(drift["word_differences"], 1);
    assert_eq!(drift["mismatches"][0]["parameter"], "head.gain");

    outcome["start_after_update"] = json!(1);
    outcome["resume_checkpoint_json_sha256"] = json!(resume_digest(Some(&saved)).unwrap());
    // The same case, revision, weights and correct checkpoint digest are
    // insufficient: this is still the uninterrupted capture.
    assert!(compare(&study, &saved, &outcome, &capture)
        .unwrap_err()
        .to_string()
        .contains("submission differs"));
    capture["submitted_forward"] = json!("1");
    for graph in capture["graphs"].as_array_mut().unwrap() {
        let d = &mut graph["diagnostic"];
        d["submitted_forward"] = json!("1");
        d["input_generation"] = json!("1");
        d["parameter_revision"] = json!("1");
        d["submitted_backwards_at_capture"] = json!("0");
    }
    assert!(compare(&study, &different, &outcome, &capture).is_err());
    let query = &mut capture["graphs"][1];
    assert_eq!(query["name"], "geometry.query.0");
    assert_eq!(query["model_slots"].as_array().unwrap().len(), 3);
    let router = query["model_slots"][2].as_u64().unwrap() as usize;
    assert_eq!(
        study.request.cases[23].parameters[router].name,
        "geometry.mixture_logits.0"
    );
    let bound = &mut query["diagnostic"]["parameter_bits"][2][0];
    *bound = json!(bound.as_u64().unwrap() ^ 1);
    query["diagnostic"]["prediction_flags"] = json!(1);
    let drift = compare(&study, &saved, &outcome, &capture).unwrap();
    assert_eq!(drift["reference_relation"], "immediate_resume_input");
    assert_eq!(drift["guarded_graphs"], json!(["geometry.query.0"]));
    assert_eq!(drift["mismatches"][0]["model_slot"], router);
    assert_eq!(drift["word_differences"], 1);
    let counts = drift["initial_word_counts"]
        .as_array()
        .unwrap()
        .iter()
        .find(|row| row["model_slot"] == router)
        .unwrap();
    assert_eq!(counts["only_bound_differs"], 1);
}

#[test]
fn compare_initial_words_distinguishes_partial_binding_patterns() {
    let (study, mut saved, outcome, mut capture) = fixture();
    let mut record: Value = serde_json::from_str(&saved.cases[23].model_json).unwrap();
    let reference = &mut record["model"]["head"]["parameters"][3]["values"];
    let head = capture["graphs"]
        .as_array_mut()
        .unwrap()
        .last_mut()
        .unwrap();
    let slot = head["model_slots"][3].clone();
    let bound = &mut head["diagnostic"]["parameter_bits"][3];
    // Start from 256 identical 0.1 words; no inference about how they got there.
    for i in [0usize, 1, 2, 6] {
        reference[i] = json!(0.25);
    }
    bound[0] = json!(0.25_f32.to_bits());
    for i in [3usize, 4, 5] {
        bound[i] = json!(f32::NAN.to_bits());
    }
    bound[6] = json!(0.5_f32.to_bits());
    saved.cases[23].model_json = record.to_string();
    let result = compare(&study, &saved, &outcome, &capture).unwrap();
    let rows = result["initial_word_counts"].as_array().unwrap();
    let slots: Vec<_> = capture["graphs"]
        .as_array()
        .unwrap()
        .iter()
        .flat_map(|graph| graph["model_slots"].as_array().unwrap())
        .collect();
    assert!(rows.iter().map(|row| &row["model_slot"]).eq(slots));
    assert_eq!(
        rows.last().unwrap(),
        &json!({"model_slot":slot, "all_equal":249, "only_initial_differs":1,
            "only_reference_differs":2, "only_bound_differs":3, "all_distinct":1})
    );
    assert_eq!(result["word_differences"], 6);
    assert_eq!(result["mismatches"][0]["first_flat_index"], 1);
}

fn complete(study: &ByteCorpusStudy, outcome: &mut Value) {
    outcome["status"] = json!("completed");
    outcome["all_cases_completed"] = json!(true);
    outcome.as_object_mut().unwrap().remove("error");
    let training: Vec<_> = (1..=study.total_updates())
        .map(|i| json!({"revision":i,"ce":0.0}))
        .collect();
    let validation: Vec<_> = (0..=study.total_updates())
        .filter(|&i| study.evaluation_boundary(i))
        .map(|i| {
            EvaluationPoint {
                revision: i as u32,
                batch_losses: vec![0.0; study.request.validation_batches.len()],
            }
            .report(&study.request)
        })
        .collect();
    outcome["report"] = json!({"request_sha256":study.request_sha256(),"engine":"spiraltorch",
        "schema":study.request.report_schema(true),
        "cases":study.request.cases.iter().map(|c|json!({"name":c.name,"training":training,
            "validation":validation})).collect::<Vec<_>>()});
}

#[test]
fn completed_report_requires_full_validation_even_in_an_unselected_case() {
    let (study, saved, mut outcome, capture) = fixture();
    complete(&study, &mut outcome);
    assert!(compare(&study, &saved, &outcome, &capture).is_ok());
    let mut missing = outcome.clone();
    missing["report"]["cases"][0]
        .as_object_mut()
        .unwrap()
        .remove("validation");
    assert!(compare(&study, &saved, &missing, &capture).is_err());
    for (field, bad) in [
        ("revision", json!(1)),
        ("batch_losses", json!([])),
        ("batch_losses", json!([-0.25])),
    ] {
        let mut incomplete = outcome.clone();
        incomplete["report"]["cases"][0]["validation"][0][field] = bad;
        assert!(
            compare(&study, &saved, &incomplete, &capture).is_err(),
            "{field}"
        );
    }
}

#[test]
fn malformed_first_record_fails_before_scanning_the_tail() {
    let error = serde_json::from_str::<Report>(r#"{"cases":[0,]}"#)
        .err()
        .unwrap();
    assert!(error.to_string().contains("expected a named report record"));
    let cases = vec![json!({"name":"x","training":[],"validation":[]}); 76];
    let raw = json!({"cases":cases}).to_string();
    let error = serde_json::from_str::<Report>(&raw).err().unwrap();
    assert!(error.to_string().contains("too many report records"));
}

#[test]
fn positional_json_cannot_impersonate_a_named_report_record() {
    let (study, saved, mut outcome, capture) = fixture();
    complete(&study, &mut outcome);
    for (field, array) in [
        ("training", json!([1, 0.0])),
        (
            "validation",
            json!([0, vec![0.0; study.request.validation_batches.len()]]),
        ),
    ] {
        let mut wrong = outcome.clone();
        wrong["report"]["cases"][23][field][0] = array;
        assert!(
            compare(&study, &saved, &wrong, &capture).is_err(),
            "{field}"
        );
    }
}

#[test]
fn completed_capture_keeps_zero_signs_and_rejects_a_same_shape_swap() {
    let (study, mut saved, mut outcome, mut capture) = fixture();
    complete(&study, &mut outcome);
    let mut model: Value = serde_json::from_str(&saved.cases[23].model_json).unwrap();
    model["model"]["head"]["parameters"][1]["values"][0] = json!(0.0);
    saved.cases[23].model_json = model.to_string();
    let head = capture["graphs"].as_array().unwrap().len() - 1;
    capture["graphs"][head]["diagnostic"]["parameter_bits"][1][0] = json!((-0.0f32).to_bits());
    let result = compare(&study, &saved, &outcome, &capture).unwrap();
    assert_eq!(result["run_status"], "completed");
    assert_eq!(result["word_differences"], 1);
    assert_eq!(result["mismatches"][0]["signed_zero_only"], 1);
    let rows = result["initial_word_counts"].as_array().unwrap();
    let slot = &result["mismatches"][0]["model_slot"];
    let bias = rows.iter().find(|row| &row["model_slot"] == slot).unwrap();
    assert_eq!(bias["all_distinct"], 1);
    capture["graphs"][head]["model_slots"]
        .as_array_mut()
        .unwrap()
        .swap(0, 1);
    assert!(compare(&study, &saved, &outcome, &capture).is_err());
}

#[test]
fn report_pin_covers_the_original_bytes_not_equivalent_json() {
    let (study, _, mut outcome, _) = fixture();
    complete(&study, &mut outcome);
    let pin = digest(outcome["report"].to_string().as_bytes());
    let raw = outcome.to_string();
    let selection: Selection<'_> = serde_json::from_str(&raw).unwrap();
    selection.check_report(&study, Some(&pin), None).unwrap();
    let different = raw.replacen("\"ce\":0.0", "\"ce\":0.00", 1);
    assert_ne!(raw, different);
    let selection: Selection<'_> = serde_json::from_str(&different).unwrap();
    assert!(selection.check_report(&study, Some(&pin), None).is_err());
    for (path, bad) in [
        ("/report/request_sha256", json!("0".repeat(64))),
        ("/report/cases/0/name", json!("another")),
        ("/report/cases/23/training/1/revision", json!(1)),
        ("/report/cases/23/training/1/ce", json!(-0.1)),
        ("/report", Value::Null),
    ] {
        let mut changed = outcome.clone();
        *changed.pointer_mut(path).unwrap() = bad;
        let raw = changed.to_string();
        let selection: Selection<'_> = serde_json::from_str(&raw).unwrap();
        let pin = digest(changed["report"].to_string().as_bytes());
        assert!(
            selection.check_report(&study, Some(&pin), None).is_err(),
            "{path}"
        );
    }
}

#[test]
fn clock_counts_skip_restored_boundaries_and_include_each_validation_batch() {
    let mut request = crate::resident::byte_study::tests::fixture();
    request["train_batches"] = json!(vec![request["train_batches"][0].clone(); 6]);
    request["validation_batches"] = json!(vec![request["validation_batches"][0].clone(); 3]);
    let study = ByteCorpusStudy::from_json(request.to_string().as_bytes()).unwrap();
    // Before update 5: evaluation at 0, 2, 4 on a fresh model and only at
    // boundaries strictly after the cursor on a restored model.
    for (start, fresh, forwards, backwards) in [
        (0, true, 14, 4),
        (0, false, 11, 4),
        (1, false, 10, 3),
        (2, false, 6, 2),
        (4, false, 1, 0),
    ] {
        let counts = ExecutionCounts::before_backward(&study, start, 4, fresh);
        assert_eq!(counts.submitted_forward, forwards.to_string());
        assert_eq!(counts.submitted_backwards_at_capture, backwards.to_string());
        assert_eq!(counts.graph_parameter_revision, (backwards + 1).to_string());
    }
}

#[test]
fn capture_layout_is_bound_to_lowering_even_when_rehashed_and_equal_in_size() {
    let (study, saved, outcome, mut capture) = fixture();
    let qkv = &mut capture["graphs"][3];
    assert_eq!(qkv["name"], "block.0.attention.qkv");
    qkv["diagnostic"]["activation_shapes"][1] = json!([2, 1, 6]);
    let error = compare(&study, &saved, &outcome, &capture).unwrap_err();
    assert!(error.to_string().contains("activation layout"));

    // Preserve the stage widths but exchange the input and output arrays.
    let d = &mut capture["graphs"][3]["diagnostic"];
    d["activation_shapes"][1] = json!([1, 2, 6]);
    d["activation_bits"].as_array_mut().unwrap().swap(0, 1);
    assert!(compare(&study, &saved, &outcome, &capture).is_err());

    // Nonfinite activations and nonzero guards are evidence, not bad shapes.
    let d = &mut capture["graphs"][3]["diagnostic"];
    d["activation_bits"].as_array_mut().unwrap().swap(0, 1);
    d["activation_bits"][1][0] = json!(0x7fc0_1234u32);
    d["forward_flags"][0] = json!(1);
    let result = compare(&study, &saved, &outcome, &capture).unwrap();
    assert_eq!(result["guarded_graphs"], json!(["block.0.attention.qkv"]));
    assert_eq!(result["word_differences"], 0);
}

#[test]
fn contextual_bindings_reject_foreign_boundaries_and_malformed_graphs() {
    let (study, mut saved, outcome, capture) = fixture();
    for (path, value) in [
        ("/requested_before_update", json!(1)),
        ("/request_sha256", json!("0".repeat(64))),
        ("/start_after_update", json!(1)),
        (
            "/boundary",
            json!("after_accepted_update_before_evaluation"),
        ),
    ] {
        let mut bad = outcome.clone();
        *bad.pointer_mut(path).unwrap() = value;
        assert!(compare(&study, &saved, &bad, &capture).is_err(), "{path}");
    }
    let unflattened = capture["graphs"][1]["model_slots"][2].as_u64().unwrap() as usize;
    for (path, value) in [
        (
            "/graphs/1/diagnostic/parameter_shapes/2",
            capture["model_parameter_shapes"][unflattened].clone(),
        ),
        ("/graphs/1/diagnostic/parameter_bits/2/0", json!(false)),
        ("/graphs/1/diagnostic/parameter_bits/2", json!([])),
        ("/graphs/0/model_slots", json!([3, 2])),
        (
            "/graphs/0/diagnostic/submitted_backwards_at_capture",
            json!("0"),
        ),
        ("/graphs/1/diagnostic/input_generation", json!("01")),
        ("/graphs/1/diagnostic/submitted_forward", json!("1")),
        ("/graphs/1/diagnostic/parameter_revision", json!("1")),
        ("/direct_model_slots/0", json!(1)),
        ("/parameter_revision", json!("2")),
        ("/captured_bytes", json!(4)),
        ("/graphs/1/diagnostic/forward_flags", json!([0, 0, 0, 0, 0])),
        ("/graphs/1/diagnostic/activation_shapes", json!([[1, 2, 2]])),
        ("/graphs/1/diagnostic/activation_bits", json!([])),
        (
            "/graphs/0/diagnostic/activation_shapes/0",
            json!([usize::MAX, 2]),
        ),
    ] {
        let mut bad = capture.clone();
        *bad.pointer_mut(path).unwrap() = value;
        assert!(compare(&study, &saved, &outcome, &bad).is_err(), "{path}");
    }
    saved.cases[0].model_json.clear();
    assert!(compare(&study, &saved, &outcome, &capture).is_err());
}
