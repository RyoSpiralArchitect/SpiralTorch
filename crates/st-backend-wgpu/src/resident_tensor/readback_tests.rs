use super::*;

fn bytes(words: &[u32]) -> Vec<u8> {
    words.iter().flat_map(|word| word.to_le_bytes()).collect()
}

// Decode has already checked the span. Inspect both regions of that same map:
// a failed aggregate guard can coexist with non-finite output values.
pub(super) fn failure_indices(bytes: &[u8], len: usize) -> (Option<usize>, Option<usize>) {
    let (values, guards) = bytes.split_at(len * 4);
    let guard = guards.iter().position(|&b| b != 0).map(|i| i / 4);
    let (words, _) = values.as_chunks::<4>();
    let value = words
        .iter()
        .position(|&b| !f32::from_le_bytes(b).is_finite());
    (guard, value)
}

#[test]
fn failed_snapshot_distinguishes_guard_and_value_indices() {
    let nan = f32::NAN.to_bits();
    for (words, len, indices) in [
        ([0, 0, 0, 0x8000_0000], 0, (Some(3), None)),
        ([0, nan, 0, 0], 2, (None, Some(1))),
        ([nan, 0, 0, 0x100], 2, (Some(1), Some(0))),
    ] {
        let data = bytes(&words);
        assert!(matches!(
            TensorReadback::decode(&data, len, words.len() - len),
            Err(TensorError::NonFinite)
        ));
        assert_eq!(failure_indices(&data, len), indices);
    }
}

#[test]
fn every_guard_word_matters_even_for_empty_values() {
    for len in [0, 1, 5] {
        let layout = NdLayout::contiguous(&[len]).unwrap();
        for bit in [1, 0x100, 0x10000, 0x8000_0000] {
            for position in 0..3 {
                let mut flags = vec![0; 3];
                flags[position] = bit;
                let mut words = vec![0; len];
                words.extend_from_slice(&flags);
                assert!(matches!(
                    TensorReadback::decode(&bytes(&words), len, 3),
                    Err(TensorError::NonFinite)
                ));
                assert!(matches!(
                    TensorReadbackBatch::decode(
                        vec![vec![0; len], flags],
                        std::slice::from_ref(&layout),
                        &[3],
                    ),
                    Err(TensorError::NonFinite)
                ));
            }
        }
    }
}

#[test]
fn valid_shared_guards_preserve_order_and_value_bits() {
    let layouts = [
        NdLayout::contiguous(&[2]).unwrap(),
        NdLayout::contiguous(&[0]).unwrap(),
        NdLayout::contiguous(&[]).unwrap(),
    ];
    let negative_zero = (-0.0f32).to_bits();
    let last = 3.25f32.to_bits();
    let single = TensorReadback::decode(&bytes(&[negative_zero, 0, 0, 0]), 2, 2).unwrap();
    assert_eq!(single[0].to_bits(), negative_zero);
    assert_eq!(single[1].to_bits(), 0);
    let mut spans = vec![
        vec![negative_zero.to_le(), 0],
        vec![],
        vec![last.to_le()],
        vec![0; 2],
        vec![0; 3],
    ];
    let batch = TensorReadbackBatch::decode(spans.clone(), &layouts, &[2, 3]).unwrap();
    assert_eq!(batch[0][0].to_bits(), negative_zero);
    assert_eq!(batch[0][1].to_bits(), 0);
    assert!(batch[1].is_empty());
    assert_eq!(batch[2], [3.25]);
    spans[4][2] = 1;
    assert!(matches!(
        TensorReadbackBatch::decode(spans, &layouts, &[2, 3]),
        Err(TensorError::NonFinite)
    ));
    assert!(TensorReadbackBatch::decode(vec![], &[], &[])
        .unwrap()
        .is_empty());
}

#[test]
fn clean_guards_do_not_hide_nonfinite_values() {
    for value in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        let bits = value.to_bits();
        assert!(matches!(
            TensorReadback::decode(&bytes(&[bits, 0, 0]), 1, 2),
            Err(TensorError::NonFinite)
        ));
        assert!(matches!(
            TensorReadbackBatch::decode(
                vec![vec![bits.to_le()], vec![0; 2]],
                &[NdLayout::contiguous(&[]).unwrap()],
                &[2],
            ),
            Err(TensorError::NonFinite)
        ));
    }
}

#[test]
fn malformed_guard_and_value_spans_fail_closed() {
    for size in [0, 1, 3, 5] {
        assert!(matches!(
            guard_word_count(size),
            Err(TensorError::StorageBounds)
        ));
    }
    assert_eq!(guard_word_count(12).unwrap(), 3);
    for (size, len, guards) in [
        (0, 0, 0),
        (4, 1, 0),
        (7, 1, 1),
        (12, 1, 1),
        (8, 1, 2),
        (0, usize::MAX, 1),
        (0, usize::MAX / 4, 1),
    ] {
        assert!(matches!(
            TensorReadback::decode(&vec![0; size], len, guards),
            Err(TensorError::Readback)
        ));
    }
    let layouts = [NdLayout::contiguous(&[1]).unwrap()];
    for (spans, counts) in [
        (vec![vec![0]], vec![]),
        (vec![vec![0]], vec![1]),
        (vec![vec![0], vec![]], vec![0]),
        (vec![vec![0], vec![0]], vec![2]),
        (vec![vec![0], vec![0, 0]], vec![1]),
        (vec![vec![], vec![0]], vec![1]),
        (vec![vec![0], vec![0], vec![0]], vec![1]),
        (vec![vec![0], vec![0], vec![0]], vec![1, 1]),
    ] {
        assert!(matches!(
            TensorReadbackBatch::decode(spans, &layouts, &counts),
            Err(TensorError::Readback)
        ));
    }
}

#[cfg(not(target_arch = "wasm32"))]
#[test]
fn stamped_snapshot_distinguishes_blank_maps_from_zero_values_on_real_gpu() {
    if std::env::var("SPIRALTORCH_RUN_WGPU_RUNTIME_TESTS").as_deref() != Ok("1") {
        return;
    }
    let (runtime, _) = runtime::ensure_default_runtime_blocking("snapshot.blank").unwrap();
    assert_ne!(runtime.adapter_info().device_type, wgpu::DeviceType::Cpu);
    let device = TensorDevice::new(runtime).unwrap();
    let empty = device.snapshot_many(&[]).unwrap();
    assert_eq!(empty.staging_buffer_count(), 0);
    assert!(empty.read().unwrap().is_empty());
    assert!(device.0.readback_stamp.get().is_none());
    let zero = device.upload(&[1], &[0.0]).unwrap();
    let context = device.runtime().context();
    let original = zero.snapshot().unwrap();
    let damaged = zero.snapshot().unwrap();
    let damaged_batch = device.snapshot_many(&[&zero, &zero]).unwrap();
    let mut encoder = context.device().create_command_encoder(&Default::default());
    encoder.clear_buffer(damaged.staging.buffer(), 0, None);
    damaged_batch.batch.clear_first_map_for_test(&mut encoder);
    context.queue().submit(Some(encoder.finish()));
    assert_eq!(original.read().unwrap(), [0.0]);
    assert!(
        matches!(damaged.read(), Err(TensorError::Runtime(WgpuRuntimeError::Map { message, .. }))
        if message.contains("missing tensor readback stamp"))
    );
    assert!(
        matches!(damaged_batch.read(), Err(TensorError::Runtime(WgpuRuntimeError::Map { message, .. }))
        if message.contains("missing tensor readback stamp"))
    );

    // Force the guard copy to straddle two maps without a device-sized allocation.
    let split = |last: u32| {
        let gpu = context.device();
        let source = runtime::upload_slice(
            gpu,
            "snapshot.split",
            &[(-3.5f32).to_bits().to_le(), 0, last.to_le()],
            wgpu::BufferUsages::COPY_SRC,
        )
        .unwrap();
        let mut staging = runtime::StagingChunk::new(gpu, "split", 12, 12, true).unwrap();
        assert_eq!(staging.maps(), 2);
        let mut encoder = gpu.create_command_encoder(&Default::default());
        staging.copy_from(&mut encoder, &source, 0, 0, 4);
        staging.copy_from(&mut encoder, &source, 4, 4, 8);
        staging.stamp(&mut encoder, device.readback_stamp());
        context.queue().submit(Some(encoder.finish()));
        let bytes = staging.read(context, "split").unwrap();
        TensorReadback::decode(&bytes, 1, 2)
    };
    assert_eq!(split(0).unwrap(), [-3.5]);
    assert!(matches!(split(1), Err(TensorError::NonFinite)));
}

#[cfg(not(target_arch = "wasm32"))]
#[test]
fn snapshots_share_only_effective_guards_on_real_gpu() {
    if std::env::var("SPIRALTORCH_RUN_WGPU_RUNTIME_TESTS").as_deref() != Ok("1") {
        return;
    }
    let (runtime, _) = runtime::ensure_default_runtime_blocking("tensor.snapshot.guards").unwrap();
    assert_ne!(runtime.adapter_info().device_type, wgpu::DeviceType::Cpu);
    let device = TensorDevice::new(runtime).unwrap();
    let root = device.upload(&[2, 2], &[1., 2., 3., 4.]).unwrap();
    let guarded = |words: &[u32]| ResidentTensor {
        validation: Some(Shared::new(
            runtime::upload_slice(
                device.runtime().context().device(),
                "test.snapshot.guard",
                words,
                wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            )
            .unwrap(),
        )),
        ..root.clone()
    };
    let ok = guarded(&[0, 0, 0]);
    let offset = ok.narrow(0, 1, 1).unwrap();
    let other = device.upload(&[], &[7.]).unwrap();
    let shared = ResidentTensor {
        validation: ok.validation.clone(),
        ..other
    };
    let batch = device
        .snapshot_many(&[&offset, &shared, &ok, &offset])
        .unwrap();
    assert_eq!(batch.guard_words, [3]);
    assert_eq!(
        batch.read().unwrap(),
        [vec![3., 4.], vec![7.], vec![1., 2., 3., 4.], vec![3., 4.]]
    );
    assert_eq!(offset.snapshot().unwrap().read().unwrap(), [3., 4.]);
    let bad = guarded(&[0, 0, 1]);
    assert!(ok.shares_storage_with(&bad));
    for view in [
        bad.clone(),
        bad.narrow(0, 1, 1).unwrap(),
        bad.narrow(0, 2, 0).unwrap(),
        bad.permute(&[1, 0]).unwrap(),
    ] {
        assert!(matches!(
            view.snapshot().unwrap().read(),
            Err(TensorError::NonFinite)
        ));
        let batch = device.snapshot_many(&[&ok, &view, &offset]).unwrap();
        assert_eq!(batch.guard_words.len(), 2);
        assert!(matches!(batch.read(), Err(TensorError::NonFinite)));
    }
}
