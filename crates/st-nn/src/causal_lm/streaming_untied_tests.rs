use super::*;

fn configured(
    cfg: &[u8],
    file: &[u8],
    limits: CausalLmLimits,
    trace: &mut Vec<Range<usize>>,
) -> CausalLmResult<NativeCausalLm> {
    pollster::block_on(NativeCausalLm::from_gpt2_stream(
        cfg,
        file.len(),
        limits,
        Default::default(),
        |range| {
            trace.push(range.clone());
            std::future::ready(Ok(file[range].to_vec()))
        },
    ))
}

fn separate(vocab: usize, dtype: &'static str) -> (Vec<u8>, BTreeMap<String, Entry>, Vec<f32>) {
    let mut cfg = config();
    cfg["tie_word_embeddings"] = json!(false);
    cfg["vocab_size"] = json!(vocab);
    let mut w = entries(vocab);
    // The last normalized vector is e_2. Every output logit is known independently
    // of the decoder, the embedding table and either importer's packing code.
    w.get_mut("ln_f.weight").unwrap().2.fill(0);
    w.get_mut("ln_f.bias").unwrap().2 = [0f32, 0., 1., 0.]
        .into_iter()
        .flat_map(f32::to_le_bytes)
        .collect();
    let value = |i: usize| (((i * 13) % 29) as f32 - 14.5) / 32.;
    let mut bytes = Vec::new();
    for i in 0..4 * vocab {
        let x = value(i);
        match dtype {
            "F32" => bytes.extend(x.to_le_bytes()),
            "F16" => bytes.extend(f16::from_f32(x).to_le_bytes()),
            "BF16" => bytes.extend(bf16::from_f32(x).to_le_bytes()),
            _ => unreachable!(),
        }
    }
    w.insert("lm_head.weight".into(), (vec![vocab, 4], dtype, bytes));
    let expected = (0..vocab).map(|i| value(4 * i + 2)).collect();
    (serde_json::to_vec(&cfg).unwrap(), w, expected)
}

#[test]
fn distinct_output_rows_survive_window_splits_file_order_and_dtype() {
    let vocab = 65_539;
    for dtype in ["F32", "F16", "BF16"] {
        let (cfg, w, expected) = separate(vocab, dtype);
        for reverse in [false, true] {
            let file = file_bytes(&w, reverse);
            let owned = NativeCausalLm::from_gpt2_json(
                &cfg,
                &SafeTensorArchive::from_bytes(&file, Default::default()).unwrap(),
                Default::default(),
            )
            .unwrap();
            let mut reads = Vec::new();
            let staged = configured(&cfg, &file, Default::default(), &mut reads).unwrap();
            assert_eq!(staged.base_model_identity(), owned.base_model_identity());
            assert_eq!(reads[0], 0..8);
            assert_eq!(reads.last().unwrap().end, file.len());
            assert!(reads.windows(2).all(|r| r[0].end == r[1].start));
            assert!(reads[2..].iter().all(|r| r.len() <= 1 << 20));
            let header: serde_json::Value =
                serde_json::from_slice(&file[reads[1].clone()]).unwrap();
            let offsets = &header["lm_head.weight"]["data_offsets"];
            let begin = reads[1].end + offsets[0].as_u64().unwrap() as usize;
            let end = reads[1].end + offsets[1].as_u64().unwrap() as usize;
            let head: Vec<_> = reads
                .iter()
                .filter(|r| begin <= r.start && r.end <= end)
                .collect();
            assert!(head.len() > 1);
            assert_eq!((head[0].start, head.last().unwrap().end), (begin, end));
            let ids = [1, 2, vocab - 1];
            for m in [owned, staged] {
                let z = m.logits(&ids, [1, 3], true).unwrap();
                assert_eq!(bits(z.data()), bits(&expected));
                let ctx = NativeCausalLmContext::new(m, ids.to_vec(), 4096)
                    .unwrap()
                    .with_suffix(&[3])
                    .unwrap();
                assert_eq!(bits(ctx.logit_values()), bits(&expected));
            }
        }
    }
}

#[test]
fn separate_output_table_is_required_counted_and_validated_before_packing() {
    let (cfg, weights, _) = separate(11, "F32");
    let total: usize = weights
        .values()
        .map(|e| e.0.iter().product::<usize>())
        .sum();
    let file = file_bytes(&weights, false);
    let budget = |n| CausalLmLimits {
        max_parameter_elements: n,
        ..Default::default()
    };
    assert!(configured(&cfg, &file, budget(total), &mut Vec::new()).is_ok());
    let mut reads = Vec::new();
    let e = configured(&cfg, &file, budget(total - 1), &mut reads).unwrap_err();
    assert!(e.to_string().contains("parameters exceed budget"));
    assert_eq!(reads.len(), 2);

    for case in ["missing", "shape", "dtype"] {
        let mut bad = weights.clone();
        match case {
            "missing" => {
                bad.remove("lm_head.weight");
            }
            "shape" => bad.get_mut("lm_head.weight").unwrap().0.swap(0, 1),
            _ => bad.get_mut("lm_head.weight").unwrap().1 = "I32",
        }
        reads.clear();
        let e = configured(&cfg, &file_bytes(&bad, false), budget(total), &mut reads).unwrap_err();
        assert!(e.to_string().contains("lm_head.weight"), "{e}");
        assert_eq!(reads.len(), 2);
    }
    let mut bad = weights;
    bad.get_mut("lm_head.weight").unwrap().2[4..8].copy_from_slice(&f32::NAN.to_le_bytes());
    let e = configured(
        &cfg,
        &file_bytes(&bad, true),
        budget(total),
        &mut Vec::new(),
    )
    .unwrap_err();
    assert!(e.to_string().contains("lm_head.weight") && e.to_string().contains("flat index 1"));

    // Existing explicitly tied-only clients still get the refusal before any reader call.
    reads.clear();
    assert!(
        stream(&cfg, &file, budget(total), Default::default(), &mut reads)
            .unwrap_err()
            .to_string()
            .contains("requires tied")
    );
    assert!(reads.is_empty());
}
