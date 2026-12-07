use super::*;

#[test]
fn rectangular_projection_matches_eager_bits_across_partial_rows() {
    let (rows, cols) = (519, 511);
    let n = rows * cols;
    assert!(n > CHUNK_VALUES && !CHUNK_VALUES.is_multiple_of(cols));
    let values: Vec<_> = (0..n)
        .map(|i| if i == CHUNK_VALUES { -0.0 } else { i as f32 })
        .collect();
    let raw: Vec<_> = values.iter().copied().flat_map(f32::to_le_bytes).collect();
    let expected = PackedB::from_tensor(
        &Tensor::from_vec(rows, cols, values).unwrap(),
        Tile::col_major(),
    )
    .unwrap();
    let mut windows = Vec::new();
    let total = raw.len();
    let mut reader = Reader {
        read: |range: Range<usize>| {
            windows.push(range.clone());
            std::future::ready(Ok(raw[range].to_vec()))
        },
        observe: |_| Ok(()),
        progress: CausalLmGpt2ImportProgress {
            phase: CausalLmGpt2ImportPhase::Tensors,
            bytes_read: 0,
            total_bytes: total,
            tensors_prepared: 0,
            total_tensors: Some(1),
        },
        digest: Sha256::new(),
    };
    let info = TensorInfo {
        dtype: Dtype::F32,
        shape: vec![rows, cols],
        data_offsets: (0, total),
    };
    let spec = TensorSpec::projection(rows, cols);
    let Prepared::Packed(packed) =
        pollster::block_on(reader.tensor("projection", &info, &spec)).unwrap()
    else {
        panic!("projection was not packed");
    };
    assert_eq!(windows, [0..PAYLOAD_BYTES, PAYLOAD_BYTES..total]);
    assert_eq!((packed.inner(), packed.cols()), (rows, cols));
    assert!(packed
        .as_slice()
        .iter()
        .map(|x| x.to_bits())
        .eq(expected.as_slice().iter().map(|x| x.to_bits())));
}
