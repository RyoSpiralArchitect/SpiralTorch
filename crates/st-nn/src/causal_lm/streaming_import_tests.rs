use super::*;
use half::{bf16, f16};
use std::ops::Range;

#[path = "streaming_untied_tests.rs"]
mod untied;

type Entry = (Vec<usize>, &'static str, Vec<u8>);

fn entries(vocab: usize) -> BTreeMap<String, Entry> {
    let mut w = parameters();
    let (shape, table) = w.get_mut("wte.weight").unwrap();
    shape[0] = vocab;
    *table = (0..vocab * 4)
        .map(|i| ((i % 47) as f32 - 23.) / 128.)
        .collect();
    table[0] = -0.;
    w.into_iter()
        .map(|(name, (shape, values))| {
            (
                name,
                (
                    shape,
                    "F32",
                    values.into_iter().flat_map(f32::to_le_bytes).collect(),
                ),
            )
        })
        .collect()
}

fn file_bytes(weights: &BTreeMap<String, Entry>, reverse: bool) -> Vec<u8> {
    let mut body = Vec::new();
    let mut header = serde_json::Map::new();
    let mut ordered: Vec<_> = weights.iter().collect();
    if reverse {
        ordered.reverse();
    }
    for (name, (shape, dtype, raw)) in ordered {
        let first = body.len();
        body.extend_from_slice(raw);
        header.insert(
            name.clone(),
            json!({
                "shape":shape, "dtype":dtype, "data_offsets":[first,body.len()],
            }),
        );
    }
    let header = serde_json::to_vec(&header).unwrap();
    let mut file = (header.len() as u64).to_le_bytes().to_vec();
    file.extend(header);
    file.extend(body);
    file
}

fn stream(
    cfg: &[u8],
    file: &[u8],
    limits: CausalLmLimits,
    archive_limits: WeightLoadLimits,
    trace: &mut Vec<Range<usize>>,
) -> CausalLmResult<NativeCausalLm> {
    pollster::block_on(NativeCausalLm::from_gpt2_tied_stream(
        cfg,
        file.len(),
        limits,
        archive_limits,
        |range| {
            trace.push(range.clone());
            std::future::ready(Ok(file[range].to_vec()))
        },
    ))
}

fn bits(values: &[f32]) -> Vec<u32> {
    values.iter().map(|v| v.to_bits()).collect()
}

#[test]
fn regular_file_pin_gates_assembly_and_matches_the_owned_archive() {
    use sha2::{Digest, Sha256};
    let cfg = serde_json::to_vec(&config()).unwrap();
    let file = file_bytes(&entries(11), false);
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("model.safetensors");
    std::fs::write(&path, &file).unwrap();
    let pin = format!("sha256:{:x}", Sha256::digest(&file));
    let mut events = Vec::new();
    let result = NativeCausalLm::from_gpt2_file_observed(
        &cfg,
        &path,
        &pin,
        Default::default(),
        Default::default(),
        |p| {
            events.push(p);
            Ok(())
        },
    )
    .unwrap();
    assert_eq!(events.last().unwrap().phase, CausalLmGpt2ImportPhase::Ready);
    let eager = NativeCausalLm::from_gpt2_json(
        &cfg,
        &SafeTensorArchive::from_bytes(&file, Default::default()).unwrap(),
        Default::default(),
    )
    .unwrap();
    assert_eq!(result.base_model_identity(), eager.base_model_identity());
    assert_eq!(
        bits(result.logits(&[1, 2, 3], [1, 3], true).unwrap().data()),
        bits(eager.logits(&[1, 2, 3], [1, 3], true).unwrap().data()),
    );
    events.clear();
    let rejected = NativeCausalLm::from_gpt2_file_observed(
        &cfg,
        &path,
        &format!("sha256:{}", "0".repeat(64)),
        Default::default(),
        Default::default(),
        |p| {
            events.push(p);
            Ok(())
        },
    );
    assert!(rejected
        .err()
        .unwrap()
        .to_string()
        .contains("pinned archive identity"));
    assert_eq!(events.last().unwrap().bytes_read, file.len());
    assert_eq!(
        events.last().unwrap().phase,
        CausalLmGpt2ImportPhase::Tensors
    );
}

#[test]
fn staged_observer_reports_progress_and_can_decline_payload_reads() {
    use CausalLmGpt2ImportPhase::{Assembly, Header, Ready, Tensors};

    let cfg = serde_json::to_vec(&config()).unwrap();
    let weights = entries(11);
    let file = file_bytes(&weights, false);
    let mut trace = Vec::new();
    let mut progress = Vec::new();
    let model = pollster::block_on(NativeCausalLm::from_gpt2_tied_stream_observed(
        &cfg,
        file.len(),
        Default::default(),
        Default::default(),
        |range| {
            trace.push(range.clone());
            std::future::ready(Ok(file[range].to_vec()))
        },
        |event| {
            progress.push(event);
            Ok(())
        },
    ))
    .unwrap();
    let ordinary = NativeCausalLm::from_gpt2_json(
        &cfg,
        &SafeTensorArchive::from_bytes(&file, Default::default()).unwrap(),
        Default::default(),
    )
    .unwrap();
    assert_eq!(model.base_model_identity(), ordinary.base_model_identity());
    assert_eq!(progress[0].phase, Header);
    assert_eq!(progress[0].bytes_read, 0);
    assert_eq!(progress[0].total_tensors, None);
    let first = progress.iter().find(|p| p.phase == Tensors).unwrap();
    assert_eq!(first.bytes_read, trace[1].end);
    assert_eq!(first.tensors_prepared, 0);
    assert_eq!(first.total_tensors, Some(weights.len()));
    let last = progress.last().unwrap();
    assert_eq!(progress[progress.len() - 2].phase, Assembly);
    assert_eq!(last.phase, Ready);
    assert_eq!(last.bytes_read, file.len());
    assert_eq!(last.tensors_prepared, weights.len());
    assert!(progress.iter().all(|e| e.total_bytes == file.len()));
    assert!(progress
        .windows(2)
        .all(|p| p[0].bytes_read <= p[1].bytes_read
            && p[0].tensors_prepared <= p[1].tensors_prepared));

    let mut aborted = Vec::new();
    let result = pollster::block_on(NativeCausalLm::from_gpt2_tied_stream_observed(
        &cfg,
        file.len(),
        Default::default(),
        Default::default(),
        |range| {
            aborted.push(range.clone());
            std::future::ready(Ok(file[range].to_vec()))
        },
        |event| match event.phase {
            Header => Ok(()),
            Tensors => Err("declined before reading weights".into()),
            _ => panic!("observer declined all payload reads"),
        },
    ));
    assert_eq!(
        result.err().unwrap().to_string(),
        "declined before reading weights"
    );
    assert_eq!(aborted, trace[..2]);
}

#[test]
fn staged_and_owned_ingress_match_both_tied_orders_and_all_f32_dtypes() {
    let vocab = 65_537;
    let mut cfg = config();
    cfg["vocab_size"] = json!(vocab);
    cfg["model_type"] = json!(CausalLmKeyLag::MODEL_TYPE);
    cfg["spiraltorch_key_lag"] = json!({"layer":0,"lag":2});
    let cfg = serde_json::to_vec(&cfg).unwrap();
    let mut weights = entries(vocab);
    let (shape, _, raw) = &weights["wte.weight"];
    let head = raw
        .chunks_exact(4)
        .flat_map(|word| {
            let v = f32::from_le_bytes(word.try_into().unwrap());
            f16::from_f32(if v == 0. { 0. } else { v })
                .to_bits()
                .to_le_bytes()
        })
        .collect();
    weights.insert("lm_head.weight".into(), (shape.clone(), "F16", head));
    for (name, dtype) in [("h.0.attn.bias", "BOOL"), ("h.1.attn.bias", "BF16")] {
        let mask = (0..64).map(|i| u8::from(i / 8 >= i % 8));
        let values = if dtype == "BOOL" {
            mask.collect()
        } else {
            mask.flat_map(|x| bf16::from_f32(f32::from(x)).to_bits().to_le_bytes())
                .collect()
        };
        weights.insert(name.into(), (vec![1, 1, 8, 8], dtype, values));
    }
    for reverse in [false, true] {
        let bytes = file_bytes(&weights, reverse);
        let owned = SafeTensorArchive::from_bytes(&bytes, Default::default()).unwrap();
        let snapshot = NativeCausalLm::from_gpt2_json(&cfg, &owned, Default::default()).unwrap();
        let mut trace = Vec::new();
        let staged = stream(
            &cfg,
            &bytes,
            Default::default(),
            Default::default(),
            &mut trace,
        )
        .unwrap();
        assert_eq!(staged.base_model_identity(), snapshot.base_model_identity());
        assert_eq!(staged.token.data()[0].to_bits(), (-0.0_f32).to_bits());
        assert_eq!(trace[0], 0..8);
        assert_eq!(trace.last().unwrap().end, bytes.len());
        assert!(trace.windows(2).all(|pair| pair[0].end == pair[1].start));
        assert!(trace[2..].iter().all(|r| r.len() <= 1 << 20));
        assert!(trace[2..].iter().any(|r| r.len() == 1 << 20));
        let eager = |m: &NativeCausalLm| {
            bits(
                m.logits(&[1, 2, vocab - 1, 3], [1, 4], false)
                    .unwrap()
                    .data(),
            )
        };
        assert_eq!(eager(&staged), eager(&snapshot));
        let cached = |m| {
            NativeCausalLmContext::new(m, vec![1, 2, 3], 4096)
                .unwrap()
                .with_suffix(&[vocab - 1, 4])
                .unwrap()
        };
        let a = cached(staged);
        let b = cached(snapshot);
        assert_eq!(a.cache_values(), b.cache_values());
        assert_eq!(bits(a.logit_values()), bits(b.logit_values()));
    }
}

#[test]
fn staged_header_and_budgets_are_checked_before_first_payload_read() {
    let cfg = serde_json::to_vec(&config()).unwrap();
    let weights = entries(11);
    let valid = file_bytes(&weights, false);
    let mut wrong_shape = weights.clone();
    wrong_shape.get_mut("wte.weight").unwrap().0.swap(0, 1);
    let mut with_trailer = valid.clone();
    with_trailer.push(0);
    for (bytes, limits, archive_limits, error) in [
        (
            file_bytes(&wrong_shape, false),
            CausalLmLimits::default(),
            WeightLoadLimits::default(),
            "weight shape",
        ),
        (
            with_trailer,
            Default::default(),
            Default::default(),
            "payload length",
        ),
        (
            valid.clone(),
            CausalLmLimits {
                max_parameter_elements: 256,
                ..Default::default()
            },
            Default::default(),
            "parameters exceed budget",
        ),
        (
            valid,
            Default::default(),
            WeightLoadLimits {
                max_tensor_elements: 32,
                ..Default::default()
            },
            "tensor exceeds element budget",
        ),
    ] {
        let mut trace = Vec::new();
        let result = stream(&cfg, &bytes, limits, archive_limits, &mut trace);
        let message = result.unwrap_err().to_string();
        assert!(message.contains(error), "{message}");
        assert_eq!(trace.len(), 2, "{message}");
    }
    let mut cfg = config();
    cfg["tie_word_embeddings"] = json!(false);
    let mut trace = Vec::new();
    assert!(stream(
        &serde_json::to_vec(&cfg).unwrap(),
        &file_bytes(&weights, false),
        Default::default(),
        Default::default(),
        &mut trace
    )
    .unwrap_err()
    .to_string()
    .contains("tied"));
    assert!(trace.is_empty());
}

#[test]
fn raw_causal_masks_do_not_consume_the_f32_materialization_budget() {
    let mut cfg = config();
    cfg["n_positions"] = json!(32);
    let cfg = serde_json::to_vec(&cfg).unwrap();
    let mut weights = entries(11);
    weights.insert(
        "wpe.weight".into(),
        (vec![32, 4], "F32", vec![0; 32 * 4 * 4]),
    );
    let limits = WeightLoadLimits {
        max_tensor_elements: 128,
        ..Default::default()
    };
    for dtype in ["BOOL", "U8", "F32"] {
        let mask = (0..1024).map(|i| u8::from(i % 32 <= i / 32));
        let raw = if dtype == "F32" {
            mask.flat_map(|v| f32::from(v).to_le_bytes()).collect()
        } else {
            mask.collect()
        };
        weights.insert("h.0.attn.bias".into(), (vec![1, 1, 32, 32], dtype, raw));
        let bytes = file_bytes(&weights, false);
        let owned = SafeTensorArchive::from_bytes(&bytes, limits).unwrap();
        let eager = NativeCausalLm::from_gpt2_json(&cfg, &owned, Default::default());
        let mut ranges = Vec::new();
        let staged = stream(&cfg, &bytes, Default::default(), limits, &mut ranges);
        if dtype == "F32" {
            assert!(eager.is_err() && staged.is_err());
            assert_eq!(ranges.len(), 2);
        } else {
            assert_eq!(
                eager.unwrap().base_model_identity(),
                staged.unwrap().base_model_identity()
            );
        }
    }
}

#[test]
fn cancelling_after_a_payload_window_does_not_read_the_next_range() {
    let file = file_bytes(&entries(11), false);
    let header_end = 8 + u64::from_le_bytes(file[..8].try_into().unwrap()) as usize;
    let mut ranges = Vec::new();
    let mut events = Vec::new();
    let result = pollster::block_on(NativeCausalLm::from_gpt2_tied_stream_observed(
        &serde_json::to_vec(&config()).unwrap(),
        file.len(),
        Default::default(),
        Default::default(),
        |range| {
            ranges.push(range.clone());
            std::future::ready(Ok(file[range].to_vec()))
        },
        |event| {
            events.push(event);
            if event.bytes_read > header_end {
                Err("cancelled after payload".into())
            } else {
                Ok(())
            }
        },
    ));
    assert_eq!(result.unwrap_err().to_string(), "cancelled after payload");
    assert_eq!(ranges.len(), 3);
    assert_eq!(ranges[2].start, header_end);
    let last = events.last().unwrap();
    assert_eq!(last.phase, CausalLmGpt2ImportPhase::Tensors);
    assert_eq!(last.bytes_read, ranges[2].end);
    assert!(last.bytes_read < file.len());
}

#[test]
fn staged_payload_rejects_short_reads_nonfinite_words_and_bad_duplicate_heads() {
    let cfg = serde_json::to_vec(&config()).unwrap();
    let mut weights = entries(11);
    let valid = file_bytes(&weights, false);
    let short = pollster::block_on(NativeCausalLm::from_gpt2_tied_stream(
        &cfg,
        valid.len(),
        Default::default(),
        Default::default(),
        |range| {
            let end = if range.start > 8 {
                range.end - 1
            } else {
                range.end
            };
            std::future::ready(Ok(valid[range.start..end].to_vec()))
        },
    ));
    assert!(short.unwrap_err().to_string().contains("wrong byte count"));
    let (shape, dtype, raw) = &weights["wte.weight"];
    let mut different = raw.clone();
    different[..4].copy_from_slice(&1f32.to_le_bytes());
    weights.insert("lm_head.weight".into(), (shape.clone(), dtype, different));
    for reverse in [false, true] {
        let res = stream(
            &cfg,
            &file_bytes(&weights, reverse),
            Default::default(),
            Default::default(),
            &mut Vec::new(),
        );
        assert!(res.unwrap_err().to_string().contains("differs"));
    }
    weights.remove("lm_head.weight");
    weights.get_mut("wte.weight").unwrap().2[8..12].copy_from_slice(&f32::NAN.to_le_bytes());
    let res = stream(
        &cfg,
        &file_bytes(&weights, false),
        Default::default(),
        Default::default(),
        &mut Vec::new(),
    );
    assert!(res.unwrap_err().to_string().contains("flat index 2"));
}
