use super::*;

#[test]
fn rejected_residual_guard_labels_keep_order_and_absence_distinct() {
    let after = PostRejectionGuards::from(Ok(([1, 2, 4, 8, 16, 32, 64], None)));
    let pending = PostRejectionGuards::from(Ok(([0; 7], Some([0, 0xffff]))));
    assert!(pending
        .to_string()
        .ends_with("second_add_visits=[writer=0x0, verifier=0xffff]"));
    assert_eq!(after.to_string(), "post_rejection_last_block=[input=0x1, attention=0x2, first_add=0x4, feed_input=0x8, feed=0x10, second_add=0x20, head_input=0x40]");
    let stale = st_backend_wgpu::resident_training::TrainingError::StaleForward;
    assert_eq!(
        PostRejectionGuards::from(Err(stale.into())).to_string(),
        "post_rejection_last_block=unavailable"
    );
}

#[test]
fn rejected_feed_keeps_the_first_skip_clear() -> Result<()> {
    // The first skip is ordinary. Only the feed projection overflows:
    // GELU(8) times the largest finite weight in both columns.
    let mut fixture = tests::fixture();
    for case in fixture["cases"].as_array_mut().unwrap() {
        for p in case["parameters"].as_array_mut().unwrap() {
            let value = match p["name"].as_str().unwrap() {
                "block.0.up.weight" => 0.,
                "block.0.up.bias" => 8.,
                "block.0.down.weight" => f32::MAX,
                _ => continue,
            };
            p["values"].as_array_mut().unwrap().fill(json!(value));
        }
    }
    let study = ByteCorpusStudy::from_json(&serde_json::to_vec(&fixture)?)?;
    let r = &study.request;
    let decoder = plan(&r.config, &r.cases[0])?;
    let docs: Vec<_> = r.train_documents.iter().map(Vec::as_slice).collect();
    let batch = ByteLmBatch::from_documents(&docs, &r.train_batches[0], r.config.steps)?;
    if std::env::var("SPIRALTORCH_RUN_WGPU_RUNTIME_TESTS").as_deref() != Ok("1") {
        return Ok(());
    }
    let (runtime, _) =
        st_backend_wgpu::runtime::ensure_default_runtime_blocking("byte.rejected.feed")?;
    let mut model = decoder.compile_training_wgpu(runtime)?;
    let resident = model.prepare_batch(&batch)?;
    let tape = model.forward(&resident)?;
    let ce = tape.next_byte_graph_loss(CrossEntropySpec::new(ClassReduction::Mean, -100, 0.)?)?;
    let gradients = model.backward(&tape, ce.loss().prediction_gradient())?;
    let update = model.sgd(&gradients, r.rate)?;
    let receipt = model.snapshot_training_ce(&update, &ce)?;
    let mut evidence = None;
    let source =
        pollster::block_on(receipt.read_observing_rejection(|s| evidence = Some(s))).unwrap_err();
    let summary = evidence.expect("expected a verified parameter rejection");
    let context = pollster::block_on(annotate_rejection(
        1,
        1,
        summary,
        source,
        model.rejected_residual_guards(&tape, summary.attempted_revision),
    ));
    let error = context.downcast_ref::<RejectedStudyUpdate>().unwrap();
    let guards = error.after.0.expect("the rejected forward is still bound");
    let [writer, verifier] = error.after.1.expect("compact terminal visit masks");
    // Both phases must retire every visit, leaving only inherited failure.
    assert_eq!([writer, verifier, guards[5]], [0x8000_0000; 3], "{error}");
    assert_eq!(
        guards.map(|g| g != 0),
        [false, false, false, false, true, true, true],
        "{error}"
    );
    Ok(())
}

#[test]
fn observer_accepts_locally_owned_state_without_a_send_requirement() {
    let _compile_only = |study: &ByteCorpusStudy, runtime: WgpuRuntime| {
        let count = std::rc::Rc::new(std::cell::Cell::new(0));
        let _future = study.run_with_update_observer(runtime, move |_, _, _| {
            count.set(count.get() + 1);
            Ok(())
        });
    };
}

#[test]
fn forward_observer_accepts_locally_owned_state_without_running_a_future() {
    let _compile_only = |study: &ByteCorpusStudy, runtime: WgpuRuntime| {
        let count = std::rc::Rc::new(std::cell::Cell::new(0));
        let _future = study.execute(
            runtime,
            None,
            study.total_updates(),
            StudyOutput::Report,
            None::<UpdateObserverFn>,
            Some(
                move |_: &str, _, _: &ResidentByteDecoder, _: &ResidentByteDecoderForward| {
                    count.set(count.get() + 1);
                    Ok(())
                },
            ),
        );
    };
}

#[test]
#[ignore = "Requires a separately authorized real-GPU diagnostic run"]
fn retained_advance_reads_the_previous_owner_after_full_checkpoint() {
    let (runtime, _) =
        st_backend_wgpu::runtime::ensure_default_runtime_blocking("byte.retained.advance").unwrap();
    let study = request(true);
    let segment =
        pollster::block_on(study.advance_with_retained_boundary(runtime.clone(), "geometry", 2))
            .unwrap();
    let outcome = &segment.observation.run_outcome;
    assert_eq!(outcome["status"], "completed");
    assert_eq!(outcome["capture_status"], "retained");
    let terminal = segment.checkpoint.unwrap();
    assert_eq!(terminal.completed_updates(), study.total_updates());
    let first = pollster::block_on(study.advance(runtime.clone(), None, 1)).unwrap();
    let resumed =
        pollster::block_on(study.advance(runtime, Some(&first.checkpoint), study.total_updates()))
            .unwrap();
    let owner = segment
        .observation
        .boundary
        .unwrap()
        .snapshot()
        .unwrap()
        .read()
        .unwrap();
    assert_eq!(owner.attempted_revision(), 1);
    assert!(owner.adamw_state().is_some());
    assert_eq!(
        owner.to_json().unwrap(),
        study
            .case_checkpoint(&first.checkpoint, "geometry")
            .unwrap()
            .to_json()
            .unwrap()
    );
    assert_eq!(outcome["report"], resumed.report);
    assert_eq!(
        terminal.to_json().unwrap(),
        resumed.checkpoint.to_json().unwrap()
    );
}

#[test]
#[ignore = "Requires a separately authorized real-GPU diagnostic run"]
fn forward_diagnostic_captures_before_second_backward_and_reads_after_model_drop() {
    let (runtime, _) =
        st_backend_wgpu::runtime::ensure_default_runtime_blocking("byte.forward.diagnostic")
            .unwrap();
    let study = request(true);
    let budget = study.forward_comparison_capture_bytes("frozen").unwrap();
    let observation =
        pollster::block_on(study.run_with_forward_diagnostic(runtime, None, "frozen", 2, budget))
            .unwrap();
    assert_eq!(observation.run_outcome["status"], "completed");
    assert_eq!(
        observation.run_outcome["capture_status"],
        "copies_submitted"
    );
    assert_eq!(observation.run_outcome["release_ready"], false);
    let original = observation.run_outcome.to_string();
    drop(study);
    let diagnostic = observation.diagnostic.unwrap().read().unwrap();
    assert_eq!(diagnostic.captured_bytes, budget);
    assert!(
        diagnostic.to_json().unwrap().len() <= ByteCorpusStudy::FORWARD_COMPARISON_MAX_JSON_BYTES
    );
    assert_eq!(diagnostic.parameter_revision, 1);
    assert_eq!(diagnostic.graphs.len(), 6);
    for graph in diagnostic.graphs {
        assert_eq!(graph.diagnostic.submitted_backwards_at_capture, 1);
        assert_eq!(graph.diagnostic.prediction_flags, 0);
        assert!(graph
            .diagnostic
            .forward_flags
            .iter()
            .all(|&flags| flags == 0));
        assert!(!graph.diagnostic.activation_bits.is_empty());
    }
    assert_eq!(observation.run_outcome.to_string(), original);
}

#[test]
#[ignore = "Requires a separately authorized real-GPU diagnostic run"]
fn embedding_probe_reads_the_selected_step_after_later_updates_and_model_drop() {
    let (runtime, _) =
        st_backend_wgpu::runtime::ensure_default_runtime_blocking("byte.embedding.probe").unwrap();
    let study = request(false);
    let observed = pollster::block_on(
        study
            .embedding_update_probe("geometry", 1, 2, 0)
            .unwrap()
            .run(runtime),
    )
    .unwrap();
    assert_eq!(observed.run_outcome["status"], "completed");
    assert_eq!(observed.run_outcome["capture_status"], "views_retained");
    drop(study);
    let bits = observed.views.unwrap().read_bits().unwrap();
    assert_eq!(bits["attempted_revisions"], json!([0, 1]));
    assert_eq!(bits["selection"], observed.run_outcome["selection"]);
    let values = &bits["f32_bits"];
    let initial = (0.1 + 4.0f32 * 0.01).to_bits();
    assert_eq!(values["weight_before"], initial);
    let input = f32::from_bits(values["embedding_output_gradient"].as_u64().unwrap() as u32);
    // The embedding kernel starts at +0, including for a single -0 contribution.
    assert_eq!(
        values["token_parameter_gradient"],
        (0.0f32 + input).to_bits()
    );
    let geometry = &observed.run_outcome["report"]["cases"][1];
    // Token 2 is absent in the second update; its final weight is the first update's result.
    assert_eq!(
        values["weight_after"],
        (geometry["final_parameters"][0][4].as_f64().unwrap() as f32).to_bits()
    );
}

fn request(adamw: bool) -> ByteCorpusStudy {
    let mut value = optimizer::tests::designs()[1].clone();
    for case in value["cases"].as_array_mut().unwrap() {
        for parameter in case["parameters"].as_array_mut().unwrap() {
            for (i, number) in parameter["values"]
                .as_array_mut()
                .unwrap()
                .iter_mut()
                .enumerate()
            {
                *number = json!(0.1 + (i % 7) as f32 * 0.01);
            }
        }
    }
    if adamw {
        value = optimizer::tests::wrap(value, optimizer::tests::recipe());
    }
    ByteCorpusStudy::from_json(value.to_string().as_bytes()).unwrap()
}

#[test]
fn update_observer_freezes_first_boundary_without_reading_until_completion() {
    if std::env::var("SPIRALTORCH_RUN_WGPU_RUNTIME_TESTS").as_deref() != Ok("1") {
        return;
    }
    let (runtime, _) =
        st_backend_wgpu::runtime::ensure_default_runtime_blocking("byte.observer.boundary")
            .unwrap();
    for adamw in [false, true] {
        let study = request(adamw);
        let mut events = Vec::new();
        let mut snapshots = Vec::new();
        let observed = pollster::block_on(study.run_with_update_observer(
            runtime.clone(),
            |name, step, model| {
                events.push((name.to_owned(), step));
                if step == 1 {
                    snapshots.push((name.to_owned(), model.checkpoint_snapshot()?));
                }
                Ok(())
            },
        ))
        .unwrap();
        let expected: Vec<_> = ["plain", "geometry", "frozen"]
            .into_iter()
            .flat_map(|name| [1, 2].map(|step| (name.to_owned(), step)))
            .collect();
        assert_eq!(events, expected);
        // No snapshot is mapped until every case has finished both updates.
        let snapshots: Vec<_> = snapshots
            .into_iter()
            .map(|(name, snapshot)| (name, snapshot.read().unwrap()))
            .collect();
        let ordinary = pollster::block_on(study.run(runtime.clone())).unwrap();
        assert_eq!(observed, ordinary, "instrumented fixture, adamw={adamw}");
        let first = pollster::block_on(study.advance(runtime.clone(), None, 1)).unwrap();
        for (name, snapshot) in snapshots {
            assert_eq!(snapshot.attempted_revision(), 1);
            assert_eq!(snapshot.adamw_state().is_some(), adamw);
            assert_eq!(
                snapshot.to_json().unwrap(),
                study
                    .case_checkpoint(&first.checkpoint, &name)
                    .unwrap()
                    .to_json()
                    .unwrap(),
                "first-boundary weights, moments and clocks, case={name}, adamw={adamw}"
            );
        }
    }
}

#[test]
fn update_observer_retains_first_boundary_without_copying_until_completion() {
    if std::env::var("SPIRALTORCH_RUN_WGPU_RUNTIME_TESTS").as_deref() != Ok("1") {
        return;
    }
    let (runtime, _) =
        st_backend_wgpu::runtime::ensure_default_runtime_blocking("byte.observer.retained")
            .unwrap();
    for adamw in [false, true] {
        let study = request(adamw);
        let mut handles = Vec::new();
        let observed = pollster::block_on(study.run_with_update_observer(
            runtime.clone(),
            |name, step, model| {
                if step == 1 {
                    handles.push((name.to_owned(), model.retain_checkpoint()?));
                }
                Ok(())
            },
        ))
        .unwrap();
        assert_eq!(handles.len(), 3);
        // All model owners have been dropped, and each has submitted update 2.
        // Only now do we submit diagnostic copies, then map their results.
        let boundaries: Vec<_> = handles
            .into_iter()
            .map(|(name, handles)| (name, handles.snapshot().unwrap().read().unwrap()))
            .collect();
        assert_eq!(
            observed,
            pollster::block_on(study.run(runtime.clone())).unwrap(),
            "retained-handle fixture, adamw={adamw}"
        );
        let first = pollster::block_on(study.advance(runtime.clone(), None, 1)).unwrap();
        for (name, boundary) in boundaries {
            assert_eq!(boundary.attempted_revision(), 1);
            assert_eq!(boundary.adamw_state().is_some(), adamw);
            assert_eq!(
                boundary.to_json().unwrap(),
                study
                    .case_checkpoint(&first.checkpoint, &name)
                    .unwrap()
                    .to_json()
                    .unwrap(),
                "retained first-boundary weights, moments and clocks, case={name}, adamw={adamw}"
            );
        }
    }
}

#[test]
fn update_observer_error_aborts_before_the_next_callback() {
    if std::env::var("SPIRALTORCH_RUN_WGPU_RUNTIME_TESTS").as_deref() != Ok("1") {
        return;
    }
    let (runtime, _) =
        st_backend_wgpu::runtime::ensure_default_runtime_blocking("byte.observer.error").unwrap();
    let study = request(true);
    let first = pollster::block_on(study.advance(runtime.clone(), None, 1)).unwrap();
    let before = first.checkpoint.to_json().unwrap();
    let mut events = Vec::new();
    let mut snapshot = None;
    let error = pollster::block_on(
        study.run_with_update_observer(runtime, |name, step, model| {
            events.push((name.to_owned(), step));
            snapshot = Some(model.checkpoint_snapshot()?);
            Err("intentional observer error".into())
        }),
    )
    .unwrap_err();
    assert_eq!(error.to_string(), "intentional observer error");
    assert_eq!(events, vec![("plain".to_owned(), 1)]);
    assert_eq!(
        snapshot.unwrap().read().unwrap().to_json().unwrap(),
        study
            .case_checkpoint(&first.checkpoint, "plain")
            .unwrap()
            .to_json()
            .unwrap()
    );
    assert_eq!(first.checkpoint.to_json().unwrap(), before);
}

#[test]
fn retained_boundary_client_preserves_outcome_and_matches_selected_first_state() {
    if std::env::var("SPIRALTORCH_RUN_WGPU_RUNTIME_TESTS").as_deref() != Ok("1") {
        return;
    }
    let (runtime, _) =
        st_backend_wgpu::runtime::ensure_default_runtime_blocking("byte.boundary.client").unwrap();
    for adamw in [false, true] {
        let study = request(adamw);
        let first = pollster::block_on(study.advance(runtime.clone(), None, 1)).unwrap();
        let reference = study.case_checkpoint(&first.checkpoint, "frozen").unwrap();
        let saved = first.checkpoint.to_json().unwrap();
        let observed = pollster::block_on(study.run_with_retained_boundary(
            runtime.clone(),
            &first.checkpoint,
            "frozen",
        ))
        .unwrap();
        assert_eq!(observed.run_outcome["status"], "completed");
        assert_eq!(observed.run_outcome["all_cases_completed"], true);
        assert_eq!(observed.run_outcome["boundary_captured"], true);
        assert_eq!(observed.run_outcome["release_ready"], false);
        assert_eq!(observed.run_outcome["case"], "frozen");
        assert_eq!(
            observed.run_outcome["request_sha256"],
            study.request_sha256()
        );
        assert_eq!(
            observed.run_outcome["report"],
            pollster::block_on(study.run(runtime.clone())).unwrap()
        );
        assert_eq!(first.checkpoint.to_json().unwrap(), saved);
        drop(study);
        let boundary = observed
            .boundary
            .unwrap()
            .snapshot()
            .unwrap()
            .read()
            .unwrap();
        assert_eq!(boundary.to_json().unwrap(), reference.to_json().unwrap());
        assert_eq!(boundary.attempted_revision(), 1);
        assert_eq!(boundary.adamw_state().is_some(), adamw);
        // Reading diagnostic state cannot replace the completed study outcome.
        assert_eq!(observed.run_outcome["status"], "completed");
    }
}

#[test]
fn retained_boundary_keeps_real_study_errors_before_and_after_capture() {
    if std::env::var("SPIRALTORCH_RUN_WGPU_RUNTIME_TESTS").as_deref() != Ok("1") {
        return;
    }
    let (runtime, _) =
        st_backend_wgpu::runtime::ensure_default_runtime_blocking("byte.boundary.failure").unwrap();
    for fail_before_capture in [true, false] {
        let mut value = tests::fixture();
        value["rate"] = json!(f32::MAX);
        // All-equal extreme head biases keep the initial softmax finite. SGD's
        // target-bias increase then overflows. Extreme head weights additionally
        // force initial evaluation to fail, before the selected update exists.
        for case in value["cases"].as_array_mut().unwrap() {
            let parameters = case["parameters"].as_array_mut().unwrap();
            let last = parameters.len() - 1;
            for slot in [last, last - 1] {
                if slot == last || fail_before_capture {
                    for number in parameters[slot]["values"].as_array_mut().unwrap() {
                        *number = json!(f32::MAX);
                    }
                }
            }
        }
        let study = ByteCorpusStudy::from_json(value.to_string().as_bytes()).unwrap();
        if !fail_before_capture {
            assert!(study.total_updates() > 1);
            assert!(!study.evaluation_boundary(1));
            let mut forwards = Vec::new();
            let run = pollster::block_on(study.execute(
                runtime.clone(),
                None,
                study.total_updates(),
                StudyOutput::Report,
                None::<UpdateObserverFn>,
                Some(
                    |name: &str,
                     update,
                     _: &ResidentByteDecoder,
                     _: &ResidentByteDecoderForward| {
                        forwards.push((name.to_owned(), update));
                        Ok(())
                    },
                ),
            ));
            let error = match run {
                Ok(_) => panic!("the first update should be rejected"),
                Err(error) => error,
            };
            assert!(
                matches!(
                    error.downcast_ref::<st_backend_wgpu::resident_training::TrainingError>(),
                    Some(st_backend_wgpu::resident_training::TrainingError::Rejected { .. })
                ),
                "{error}"
            );
            assert_eq!(forwards, [(String::from("plain"), 1)]);

            let prepared = study
                .prepare_advance(None, 1)
                .unwrap()
                .with_rejection_context();
            let Err(context) =
                pollster::block_on(study.advance_prepared(runtime.clone(), prepared))
            else {
                panic!("context must not admit a rejected update");
            };
            let rejected = context.downcast_ref::<RejectedStudyUpdate>().unwrap();
            assert_eq!((rejected.case, rejected.update), (1, 1));
            assert_eq!(rejected.summary.attempted_revision, 1);
            assert!(rejected.summary.scalar_finite);
            assert!(rejected.summary.scalar_guard_clear);
            let ce = rejected.summary.cross_entropy.unwrap();
            assert_eq!((ce.local, ce.prediction, ce.target), (0, 0, 0));
            let graph = rejected.summary.graph.unwrap();
            assert_eq!(graph.first_stage | graph.later_stages | graph.prediction, 0);
            assert_eq!(graph.tail, [0; 4]);
            assert_eq!(rejected.after.0, Some([0; 7]));
            assert_eq!(rejected.after.1, Some([0; 2]));
            assert!(context
                .to_string()
                .contains("post_rejection_last_block=[input=0x0, attention=0x0"));
            assert!(context.to_string().contains("graph_prediction=0x0"));
            assert!(context.to_string().contains("byte study case 1, update 1:"));
            // A rebind can invalidate the extra read. The original verified
            // rejection, not the failed observation, must remain the source.
            let rejected = context.downcast::<RejectedStudyUpdate>().unwrap();
            let original = rejected.source.to_string();
            let stale = st_backend_wgpu::resident_training::TrainingError::StaleForward;
            let context = pollster::block_on(annotate_rejection(
                rejected.case,
                rejected.update,
                rejected.summary,
                rejected.source,
                std::future::ready(Err(stale.into())),
            ));
            assert_eq!(context.source().unwrap().to_string(), original);
            assert_eq!(
                context
                    .downcast_ref::<RejectedStudyUpdate>()
                    .unwrap()
                    .summary,
                rejected.summary
            );
            assert!(context
                .to_string()
                .contains("post_rejection_last_block=unavailable"));
            assert!(matches!(
                context.source().and_then(
                    |e| e.downcast_ref::<st_backend_wgpu::resident_training::TrainingError>()
                ),
                Some(st_backend_wgpu::resident_training::TrainingError::Rejected { .. })
            ));
        }
        let reference = tests::saved(&study, 1); // Structural reference, not a training claim.
        let observed = pollster::block_on(study.run_with_retained_boundary(
            runtime.clone(),
            &reference,
            "plain",
        ))
        .unwrap();
        assert_eq!(
            observed.run_outcome["status"], "error",
            "before={fail_before_capture}"
        );
        assert_eq!(observed.run_outcome["all_cases_completed"], false);
        assert_eq!(
            observed.run_outcome["boundary_captured"],
            !fail_before_capture
        );
        assert!(observed.run_outcome["error"]
            .as_str()
            .is_some_and(|e| !e.is_empty()));
        let original = observed.run_outcome.to_string();
        eprintln!("diagnostic failure fixture before_capture={fail_before_capture}: {original}");
        if let Some(handles) = observed.boundary {
            // Rejected SGD preserves the old valid weights and still advances
            // the attempted revision. Readable state is NOT an accepted update.
            let boundary = handles
                .snapshot()
                .and_then(|capture| capture.read())
                .unwrap();
            assert_eq!(boundary.attempted_revision(), 1);
            assert_eq!(
                boundary.to_json().unwrap(),
                study
                    .case_checkpoint(&reference, "plain")
                    .unwrap()
                    .to_json()
                    .unwrap()
            );
        } else {
            assert!(fail_before_capture);
        }
        assert_eq!(observed.run_outcome.to_string(), original);
    }
}
