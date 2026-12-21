use super::super::visit_guard::pending_words;
use super::*;

mod gather;

#[test]
fn embedding_masks_require_each_visit_and_exclude_dispatch_padding() {
    let all = INVALID_TENSOR_FLAG - 1;
    assert_eq!(pending_words(0, 1), [2]);
    assert_eq!(pending_words(1, 1), [1]);
    assert_eq!(pending_words(16, 1), [0xffff]);
    assert_eq!(pending_words(31, 1), [all]);
    assert_eq!(pending_words(32, 1), [1, u32::MAX]);
    assert_eq!(pending_words(33, 1), [2, u32::MAX, 1]);
    assert_eq!(pending_words(62, 1), [2, u32::MAX, 0x3fff_ffff]);
    assert_eq!(pending_words(256, 1)[0], 8);
    assert_eq!(pending_words(256, 1)[1..], [u32::MAX; 8]);
    assert_eq!(pending_words(257, 2), [3]);
    assert_eq!(pending_words(1024, 4), [15]);
    assert_eq!(pending_words(1025, 5), [31]); // 3 x 2 grid, last group is padding
    assert_eq!(pending_words(31 * 256 + 1, 32), [1, u32::MAX]);
    assert_eq!(pending_words(32 * 256 + 1, 33), [2, u32::MAX, 1]);
    let largest = pending_words(u32::MAX as usize, 1 << 24);
    assert_eq!(largest[0], 1 << 19);
    assert_eq!(largest.len(), 1 + (1 << 19));
    assert!(largest[1..].iter().all(|&word| word == u32::MAX));
}

#[test]
fn incomplete_embeddings_are_not_empty_rows_or_cancelled_gradients_on_real_gpu() {
    let Some(runtime) = runtime::resident_test_runtime("embedding.coverage") else {
        return;
    };
    let device = TensorDevice::new(runtime).unwrap();
    let gpu = device.runtime().context().device();
    let rejected = |tensor: &ResidentTensor| {
        assert!(matches!(
            tensor.snapshot().unwrap().read(),
            Err(TensorError::NonFinite)
        ));
    };
    for (tokens, rows, cols) in [(0, 2, 3), (4, 256, 4), (4, 4, 8), (2, 2049, 4)] {
        let indices = device
            .upload_embedding_indices(&[tokens], rows, &vec![rows - 1; tokens])
            .unwrap();
        let table = device
            .upload(&[rows, cols], &vec![0.; rows * cols])
            .unwrap();
        let tape = table.embedding(&indices).unwrap();
        let seed = device
            .upload(&[tokens, 1], &[1., -1.].repeat(tokens / 2))
            .unwrap()
            .broadcast_to(&[tokens, cols])
            .unwrap();
        let mut dropped = gpu.create_command_encoder(&Default::default());
        let missing = encode_embedding(
            &mut dropped,
            &indices,
            &table,
            tape.prediction().layout(),
            cols,
            None,
        )
        .unwrap();
        let missing_vjp = encode_embedding(
            &mut dropped,
            &indices,
            &seed,
            table.layout(),
            cols,
            Some(tape.prediction()),
        )
        .unwrap();
        drop(dropped);
        rejected(&missing);
        rejected(&missing_vjp);
        rejected(&tape.backward(&missing).unwrap());
        let bad = ResidentEmbeddingForward {
            prediction: missing,
            ..tape.clone()
        };
        rejected(&bad.backward(&seed).unwrap());

        let read = |t: &ResidentTensor| t.snapshot().unwrap().read().unwrap();
        assert_eq!(read(tape.prediction()), vec![0.; tokens * cols]);
        assert_eq!(read(&tape.backward(&seed).unwrap()), vec![0.; rows * cols]);
        let ones = device
            .upload(&[tokens, cols], &vec![1.; tokens * cols])
            .unwrap();
        let late_error = |t: &ResidentTensor| ResidentTensor {
            validation: Some(Shared::new(
                runtime::upload_slice(
                    gpu,
                    "embedding.test.late_error",
                    &[0u32, 1],
                    wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
                )
                .unwrap(),
            )),
            ..t.clone()
        };
        rejected(&tape.backward(&late_error(&seed)).unwrap());
        let late = late_error(&seed);
        for group in [vec![&late], vec![&seed, &late, &ones]] {
            for value in device.guard_together(&group).unwrap() {
                rejected(&value);
            }
        }
        let bad_tape = ResidentEmbeddingForward {
            prediction: late_error(tape.prediction()),
            ..tape.clone()
        };
        rejected(&bad_tape.backward(&ones).unwrap());
        if tokens > 1 {
            let huge = device
                .upload(&[tokens, cols], &vec![f32::MAX; tokens * cols])
                .unwrap();
            rejected(&tape.backward(&huge).unwrap());
        }
        let mut expected = vec![0.; rows * cols];
        expected[(rows - 1) * cols..].fill(tokens as f32);
        assert_eq!(read(&tape.backward(&ones).unwrap()), expected);
    }
}

#[test]
fn shader_validates_without_a_device() {
    let source = shader_source();
    let module = naga::front::wgsl::parse_str(&source)
        .unwrap_or_else(|e| panic!("{}", e.emit_to_string(&source)));
    naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        naga::valid::Capabilities::empty(),
    )
    .validate(&module)
    .unwrap();
}

#[test]
fn preflight_rejects_missing_uniform_bindings_before_pipeline_creation() {
    for shape in [&[1, 1][..], &[0, 3][..]] {
        let layout = NdLayout::contiguous(shape).unwrap();
        let limits = wgpu::Limits {
            max_uniform_buffers_per_shader_stage: 0,
            ..Default::default()
        };
        assert!(matches!(
            preflight(&layout, &limits),
            Err(TensorError::Limit("embedding uniform"))
        ));
        let limits = wgpu::Limits {
            max_uniform_buffer_binding_size: std::mem::size_of::<Params>() as u32 - 1,
            ..Default::default()
        };
        assert!(matches!(
            preflight(&layout, &limits),
            Err(TensorError::Limit("embedding uniform"))
        ));
        let mut limits = wgpu::Limits {
            max_compute_workgroup_storage_size: 1023,
            ..Default::default()
        };
        assert!(matches!(
            preflight(&layout, &limits),
            Err(TensorError::Limit("embedding pullback scratch"))
        ));
        limits.max_compute_workgroup_storage_size = 1024;
        assert!(preflight(&layout, &limits).is_ok());
    }
}

#[test]
fn preflight_uses_two_dimensional_dispatch_and_rejects_oversize_grids() {
    let limits = wgpu::Limits {
        max_compute_workgroups_per_dimension: 3,
        ..Default::default()
    };
    assert_eq!(
        preflight(&NdLayout::contiguous(&[1025]).unwrap(), &limits).unwrap(),
        [3, 2, 5]
    );
    assert!(preflight(&NdLayout::contiguous(&[2305]).unwrap(), &limits).is_err());
    assert_eq!(
        preflight(&NdLayout::contiguous(&[0]).unwrap(), &limits).unwrap(),
        [1, 1, 1]
    );
}
