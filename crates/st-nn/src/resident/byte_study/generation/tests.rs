use super::*;

fn validate(prompts: &[Vec<u8>], shape: &[usize], count: usize) -> Result<()> {
    validate_lengths(prompts.iter().map(Vec::len), shape, count)
}

#[test]
fn borrowed_lengths_reject_without_materializing_oversized_prompts() {
    assert!(validate_lengths([usize::MAX; 32].into_iter(), &[32, 512, 8], 1).is_err());
    assert!(validate_lengths([2; 33].into_iter(), &[1, 2, 8], 1).is_err());
}

#[test]
fn decoding_is_bounded_and_never_pads_or_truncates_prompts() {
    assert!(validate(&[vec![0, 255], vec![128, 1]], &[2, 2, 8], 1).is_ok());
    assert!(validate(&vec![vec![255; 512]; 32], &[32, 512, 8], 256).is_ok());
    for count in [0, 257, usize::MAX] {
        assert!(validate(&[vec![0, 1]], &[1, 2, 8], count).is_err());
    }
    for prompts in [
        vec![],
        vec![vec![]],
        vec![vec![1]],
        vec![vec![1, 2, 3]],
        vec![vec![1, 2], vec![3, 4]],
    ] {
        assert!(validate(&prompts, &[1, 2, 8], 1).is_err());
    }
    for shape in [
        vec![],
        vec![1, 2],
        vec![1, 2, 8, 1],
        vec![0, 2, 8],
        vec![33, 2, 8],
        vec![1, 513, 8],
    ] {
        assert!(validate(&[vec![0, 1]], &shape, 1).is_err());
    }
}

fn two_byte_control() -> ByteCouncil {
    ByteCouncil::new(ByteCouncilConfig {
        golden: false,
        topos: false,
        blackcat: false,
        roundtable: false,
        desire: true,
    })
    .unwrap()
}

// T=2: distinct IDs each pay 0.25. For an identical pair the one suffix
// vote (+0.25) and two penalties (-0.50) give the same cost exactly once.
fn two_byte_oracle(window: &[u8], logits: &[f32]) -> Vec<f32> {
    assert_eq!(window.len(), 2);
    logits
        .iter()
        .enumerate()
        .map(|(i, &x)| {
            x + if window.contains(&(i as u8)) {
                -0.25
            } else {
                0.0
            }
        })
        .collect()
}

#[test]
fn two_byte_reference_changes_the_next_window_for_both_rows() -> Result<()> {
    let model = two_byte_control();
    let mut trace = CouncilTrace::new(&model, 2)?;
    let mut windows = vec![vec![0, 0], vec![0, 1]];
    let mut outputs = vec![vec![], vec![]];
    let row = vec![0.0; 256];
    let hash = format!("{:x}", Sha256::digest([0_u8; 512 * 4]));
    for expected in [[[0, 1], [1, 2]], [[1, 2], [2, 0]]] {
        for window in &windows {
            assert_eq!(
                two_byte_oracle(window, &row),
                model.predict(window, &row)?.logits
            );
        }
        let raw = advance_windows(
            &mut windows,
            &mut outputs,
            &row.repeat(2),
            Some((&model, &mut trace)),
        )?;
        assert_eq!(raw, hash);
        assert_eq!(windows, expected);
    }
    assert_eq!(outputs, [[1, 2], [2, 0]]);
    assert_eq!(trace.raw_argmax_by_step, [vec![0, 0], vec![0, 0]]);
    Ok(())
}

#[test]
fn batch_step_leaves_windows_outputs_and_trace_untouched_on_invalid_last_row() -> Result<()> {
    let model = two_byte_control();
    for enabled in [false, true] {
        let mut trace = CouncilTrace::new(&model, 2)?;
        let mut windows = vec![vec![9], vec![7]];
        let mut outputs = vec![vec![], vec![]];
        let mut values = vec![0.0; 512];
        values[2] = 4.0;
        values[511] = 4.0;
        advance_windows(
            &mut windows,
            &mut outputs,
            &values,
            enabled.then_some((&model, &mut trace)),
        )?;
        let progress = serde_json::to_string(&trace)?;
        values[3] = 6.0;
        values[511] = f32::NAN;
        assert!(advance_windows(
            &mut windows,
            &mut outputs,
            &values,
            enabled.then_some((&model, &mut trace)),
        )
        .is_err());
        assert_eq!(windows, [[2], [255]]);
        assert_eq!(outputs, [[2], [255]]);
        assert_eq!(serde_json::to_string(&trace)?, progress);
    }
    Ok(())
}

#[test]
fn council_trace_matches_independent_rows_and_commits_only_valid_steps() -> Result<()> {
    let model = ByteCouncil::new(ByteCouncilConfig::default())?;
    let saved = model.to_bytes()?;
    let mut trace = CouncilTrace::new(&model, 3)?;
    assert_eq!(
        trace.adapter_sha256,
        format!("{:x}", Sha256::digest(&saved))
    );
    let windows = vec![b"ab\xffab".to_vec(), b"ab\0ab".to_vec()];
    let mut row = vec![-20.0; 256];
    row[0] = 0.0;
    row[255] = 0.0;
    let values = row.repeat(2);
    assert_eq!(trace.choose(&model, &windows, &values)?, [255, 0]);
    assert_eq!(trace.raw_argmax_by_step, [vec![0, 0]]);
    assert_eq!(trace.gain_by_step, [vec![1.0, 1.0]]);
    let mut corrected = Sha256::new();
    for window in &windows {
        for x in model.predict(window, &row)?.logits {
            corrected.update(x.to_le_bytes());
        }
    }
    assert_eq!(
        trace.corrected_logits_f32le_sha256,
        [format!("{:x}", corrected.finalize())]
    );
    let progress = serde_json::to_string(&trace)?;
    assert!(trace.choose(&model, &windows, &values[..511]).is_err());
    let mut bad = values.clone();
    bad[511] = f32::NAN;
    assert!(trace.choose(&model, &windows, &bad).is_err());
    assert_eq!(progress, serde_json::to_string(&trace)?);
    let reversed = windows.into_iter().rev().collect::<Vec<_>>();
    assert_eq!(trace.choose(&model, &reversed, &values)?, [0, 255]);
    assert_eq!(saved, model.to_bytes()?);
    Ok(())
}

#[test]
fn greedy_uses_lowest_byte_id_and_rejects_every_nonfinite_logit() {
    let mut scores = vec![-3.; 256];
    assert_eq!(greedy(&scores).unwrap(), 0);
    scores[255] = 2.;
    assert_eq!(greedy(&scores).unwrap(), 255);
    scores[17] = 2.;
    assert_eq!(greedy(&scores).unwrap(), 17);
    scores.fill(-0.);
    scores[3] = 0.;
    assert_eq!(greedy(&scores).unwrap(), 0);
    for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        scores[128] = bad;
        assert!(greedy(&scores).is_err());
    }
    for count in [0, 255, 257] {
        assert!(greedy(&vec![0.; count]).is_err());
    }
}

#[cfg(all(feature = "wgpu", not(target_arch = "wasm32")))]
#[test]
fn batched_generation_matches_full_forward_oracle_and_preserves_owner() {
    if std::env::var("SPIRALTORCH_RUN_WGPU_RUNTIME_TESTS").as_deref() != Ok("1") {
        return;
    }
    let (runtime, _) =
        st_backend_wgpu::runtime::ensure_default_runtime_blocking("byte.generation.test").unwrap();
    let mut request = super::super::tests::fixture();
    request["config"]["batch"] = json!(2);
    request["train_batches"] = json!([[[0, 0], [0, 2]], [[0, 2], [0, 0]]]);
    request["validation_batches"] = json!([[[0, 0], [0, 0]]]);
    let study = ByteCorpusStudy::from_json(request.to_string().as_bytes()).unwrap();
    let trained = pollster::block_on(study.advance(runtime.clone(), None, 2)).unwrap();
    for name in ["plain", "geometry"] {
        let artifact = study
            .case_artifact(
                &trained.checkpoint,
                name,
                ByteCorpusInferencePolicy::FixedWindowFrozenV1,
            )
            .unwrap();
        let model_before = artifact.checkpoint().to_json().unwrap();
        let mut owner = artifact.restore_wgpu(runtime.clone()).unwrap();
        let mut reference = artifact.restore_wgpu(runtime.clone()).unwrap();
        let prompts = vec![vec![0, 255], vec![128, 1]];
        let result = pollster::block_on(owner.generate_greedy(&prompts, 5)).unwrap();
        assert_eq!(result.artifact_id(), artifact.artifact_id());
        assert_eq!(result.revision, "2");
        assert_eq!(
            result.prompt_sha256[0],
            format!("{:x}", Sha256::digest(&prompts[0]))
        );
        assert!(result.serving.is_none());
        let mut windows = prompts.clone();
        let mut oracle = vec![Vec::new(); 2];
        for step in 0..5 {
            // A nonzero placeholder must not affect inputs or the selected logits.
            let mut rows = windows.clone();
            for row in &mut rows {
                row.push(255);
            }
            let host =
                ByteLmBatch::from_windows(&rows.iter().map(Vec::as_slice).collect::<Vec<_>>())
                    .unwrap();
            assert_eq!(host.input_bytes(), windows.concat());
            let batch = reference.prepare_batch(&host).unwrap();
            let forward = reference.forward(&batch).unwrap();
            let logits = forward
                .forward()
                .prediction()
                .snapshot()
                .unwrap()
                .read()
                .unwrap();
            let mut hash = Sha256::new();
            for row in 0..2 {
                let last = &logits[(row * 2 + 1) * 256..(row * 2 + 2) * 256];
                for value in last {
                    hash.update(value.to_le_bytes());
                }
                let highest = last.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let next = last.iter().position(|&v| v == highest).unwrap() as u8;
                oracle[row].push(next);
                windows[row] = vec![windows[row][1], next];
            }
            assert_eq!(
                result.next_logits_f32le_sha256[step],
                format!("{:x}", hash.finalize())
            );
        }
        assert_eq!(result.generated_bytes(), oracle);
        assert_eq!(
            pollster::block_on(owner.generate_greedy(&prompts, 5))
                .unwrap()
                .to_json()
                .unwrap(),
            result.to_json().unwrap()
        );
        assert!(pollster::block_on(owner.generate_greedy(&prompts[..1], 5)).is_err());
        assert!(!result.to_json().unwrap().contains("\"council\""));

        let model = two_byte_control();
        let adapter = model.to_bytes().unwrap();
        let corrected =
            pollster::block_on(owner.generate_with_council(&prompts, 2, &model)).unwrap();
        let trace = corrected.council.as_ref().unwrap();
        assert_eq!(
            trace.adapter_sha256,
            format!("{:x}", Sha256::digest(&adapter))
        );
        assert_eq!(
            corrected.next_logits_f32le_sha256[0],
            result.next_logits_f32le_sha256[0]
        );
        let mut windows = prompts.clone();
        for step in 0..2 {
            let mut rows = windows.clone();
            for row in &mut rows {
                row.push(255);
            }
            let host =
                ByteLmBatch::from_windows(&rows.iter().map(Vec::as_slice).collect::<Vec<_>>())
                    .unwrap();
            let batch = reference.prepare_batch(&host).unwrap();
            let forward = reference.forward(&batch).unwrap();
            let full = forward
                .forward()
                .prediction()
                .snapshot()
                .unwrap()
                .read()
                .unwrap();
            let raw = pollster::block_on(owner.next_byte_logits(&windows)).unwrap();
            assert_eq!(raw.len(), 512);
            let mut raw_hash = Sha256::new();
            let mut selected_hash = Sha256::new();
            for (i, (window, row)) in windows.iter_mut().zip(raw.chunks_exact(256)).enumerate() {
                let last = &full[(i * 2 + 1) * 256..(i * 2 + 2) * 256];
                assert_eq!(last, row);
                let logits = two_byte_oracle(window, last);
                let winner = |values: &[f32]| {
                    let top = values.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                    values.iter().position(|&x| x == top).unwrap() as u8
                };
                let expected = winner(&logits);
                assert_eq!(expected, corrected.generated_bytes()[i][step]);
                assert_eq!(winner(last), trace.raw_argmax_by_step[step][i]);
                assert_eq!(1.0, trace.gain_by_step[step][i]);
                for value in last {
                    raw_hash.update(value.to_le_bytes());
                }
                for value in logits {
                    selected_hash.update(value.to_le_bytes());
                }
                *window = vec![window[1], expected];
            }
            assert_eq!(
                corrected.next_logits_f32le_sha256[step],
                format!("{:x}", raw_hash.finalize())
            );
            assert_eq!(
                trace.corrected_logits_f32le_sha256[step],
                format!("{:x}", selected_hash.finalize())
            );
        }
        assert_eq!(model.to_bytes().unwrap(), adapter);
        assert!(pollster::block_on(owner.next_byte_logits(&prompts[..1])).is_err());
        assert_eq!(owner.attempted_revision(), 2);
        assert_eq!(artifact.checkpoint().to_json().unwrap(), model_before);
    }
}
