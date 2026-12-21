use super::*;

#[test]
fn shader_and_portable_addressing_are_checked() {
    let module = naga::front::wgsl::parse_str(&source()).unwrap();
    naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        naga::valid::Capabilities::all(),
    )
    .validate(&module)
    .unwrap();
    let limits = wgpu::Limits::default();
    let view = NdLayout::contiguous(&[3, 4])
        .unwrap()
        .narrow(0, 2, 1)
        .unwrap();
    assert!(validate_view(&view, 12, &limits).is_ok());
    assert!(matches!(
        validate_view(&view, 4, &limits),
        Err(TensorError::StorageBounds)
    ));
    assert!(NdLayout::contiguous(&[u32::MAX as usize, 2])
        .map_err(TensorError::from)
        .and_then(|layout| validate_view(&layout, 0, &limits))
        .is_err());
    let small = wgpu::Limits {
        max_compute_workgroups_per_dimension: 2,
        ..limits
    };
    assert_eq!(grid(1024, &small).unwrap(), [2, 2, 4]);
    assert!(grid(1025, &small).is_err());
    let large = wgpu::Limits::default();
    let [x, y, count] = grid(u32::MAX as usize, &large).unwrap();
    assert!(u64::from(x) * u64::from(y) >= u64::from(count));
    assert!(u64::from(count - 1) * 256 + 255 <= u64::from(u32::MAX));
}

fn residual_without_last_store() -> String {
    let store = "out[i] = checked_apply(OP_ADD, a[at.x], b[at.y]);";
    let shader = include_str!("../shaders/resident_tensor.wgsl");
    assert_eq!(shader.matches(store).count(), 1);
    // Preserve the completion count and all flags, omitting only one write.
    substitute_ops(
        shader
            .replace(store, &format!("if (i + 1u < params[0]) {{ {store} }}"))
            .replace(
                "CHECKED_ELEMENTWISE",
                include_str!("../shaders/checked_elementwise.wgsl"),
            ),
    )
}

#[test]
fn residual_store_fault_shader_is_portable() {
    for src in [source(), residual_without_last_store()] {
        let module = naga::front::wgsl::parse_str(&src).unwrap();
        naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::empty(),
        )
        .validate(&module)
        .unwrap();
        let entry = module
            .entry_points
            .iter()
            .find(|e| e.name == "residual_add")
            .unwrap();
        assert_eq!(entry.workgroup_size, [256, 1, 1]);
    }
}

#[cfg(not(target_arch = "wasm32"))]
impl TensorDevice {
    pub(crate) fn missing_residual_store_for_test(runtime: WgpuRuntime) -> Self {
        let device = Self::new(runtime).unwrap();
        let pipeline = elementwise_pipeline(
            device.runtime().context().device(),
            &device.0.layout,
            &residual_without_last_store(),
            "residual_add",
        );
        device.0.residual_add.set(pipeline).unwrap();
        device
    }
}

#[test]
#[cfg(not(target_arch = "wasm32"))]
fn residual_store_check_covers_odd_tails_and_offset_views() {
    let Some(runtime) = runtime::resident_test_runtime("residual.store") else {
        return;
    };
    let normal = TensorDevice::new(runtime.clone()).unwrap();
    let base = normal.upload(&[2, 3], &[1., 2., 3., 4., 5., 6.]).unwrap();
    let view = base.permute(&[1, 0]).unwrap();
    let row = normal.upload(&[2], &[1., -1.]).unwrap();
    assert!(matches!(
        view.residual_add(&row),
        Err(TensorError::Operands)
    ));
    let rhs = row.broadcast_to(&[3, 2]).unwrap();
    assert_eq!(
        view.residual_add(&rhs)
            .unwrap()
            .snapshot()
            .unwrap()
            .read()
            .unwrap(),
        view.add(&row).unwrap().snapshot().unwrap().read().unwrap()
    );
    let device = TensorDevice::missing_residual_store_for_test(runtime);
    let context = device.runtime().context();
    for n in [1, 16, 255, 256, 257, 513] {
        let mut shifted = vec![1.; n + 1];
        shifted[0] = 42.;
        let x = device
            .upload(&[n + 1], &shifted)
            .unwrap()
            .narrow(0, 1, n)
            .unwrap();
        let minus = device.upload(&[n], &vec![-1.; n]).unwrap();
        let mut encoder = context.device().create_command_encoder(&Default::default());
        let bad = x.residual_add_into(&mut encoder, &x).unwrap();
        let valid_zero = x.residual_add_into(&mut encoder, &minus).unwrap();
        context.queue().submit(Some(encoder.finish()));
        assert!(matches!(
            bad.snapshot().unwrap().read(),
            Err(TensorError::NonFinite)
        ));
        assert_eq!(valid_zero.snapshot().unwrap().read().unwrap(), vec![0.; n]);
        assert_eq!(
            x.add(&x).unwrap().snapshot().unwrap().read().unwrap(),
            vec![2.; n]
        );
    }
}

#[test]
fn checked_import_shader_is_valid_wgsl() {
    let module = naga::front::wgsl::parse_str(include_str!("shaders/checked_import.wgsl")).unwrap();
    naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        naga::valid::Capabilities::all(),
    )
    .validate(&module)
    .unwrap();
}

#[test]
#[cfg(not(target_arch = "wasm32"))]
fn checked_import_flags_external_nonfinite_values_on_real_gpu() {
    if std::env::var("SPIRALTORCH_RUN_WGPU_RUNTIME_TESTS").as_deref() != Ok("1") {
        return;
    }
    let (runtime, _) = runtime::ensure_default_runtime_blocking("tensor.checked_import").unwrap();
    let device = TensorDevice::new(runtime.clone()).unwrap();
    let values = runtime::upload_slice(
        runtime.context().device(),
        "tensor.checked_import.test_values",
        &[f32::NAN],
        wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
    )
    .unwrap();
    let imported = device
        .adopt_checked_values(runtime.context(), &[1], values)
        .unwrap();
    assert!(matches!(
        imported.relu().unwrap().snapshot().unwrap().read(),
        Err(TensorError::NonFinite)
    ));
}

#[test]
#[cfg(not(target_arch = "wasm32"))]
fn resident_views_broadcasts_chains_and_failures_on_real_gpu() {
    if std::env::var("SPIRALTORCH_RUN_WGPU_RUNTIME_TESTS").as_deref() != Ok("1") {
        return;
    }
    let (runtime, _) = runtime::ensure_default_runtime_blocking("tensor.nd.tests").unwrap();
    assert_ne!(runtime.adapter_info().device_type, wgpu::DeviceType::Cpu);
    let device = TensorDevice::new(runtime).unwrap();
    let data: Vec<_> = (0..24).map(|i| i as f32 / 8. - 1.5).collect();
    let root = device.upload(&[2, 3, 4], &data).unwrap();
    let view = root.permute(&[1, 0, 2]).unwrap().narrow(0, 1, 2).unwrap();
    assert!(view.shares_storage_with(&root));
    let bias = device.upload(&[4], &[0.1, 0.2, -0.3, -0.4]).unwrap();
    let gain = device.upload(&[], &[0.25]).unwrap();
    let mut output = view.clone();
    let mut expected: Vec<_> = (0..view.layout.len())
        .map(|i| data[view.layout.storage_index(i).unwrap()])
        .collect();
    for _ in 0..20 {
        output = output
            .add(&bias)
            .unwrap()
            .mul(&gain)
            .unwrap()
            .gelu()
            .unwrap();
        for (i, v) in expected.iter_mut().enumerate() {
            *v = ElementwiseOp::Gelu
                .apply((*v + [0.1, 0.2, -0.3, -0.4][i % 4]) * 0.25, 0.)
                .unwrap();
        }
    }
    let snapshot = output.snapshot().unwrap();
    drop(output);
    drop(view);
    for (a, b) in snapshot.read().unwrap().iter().zip(&expected) {
        assert!((a - b).abs() <= 1e-6);
    }
    assert_eq!(root.snapshot().unwrap().read().unwrap(), data);
    let empty = device
        .upload(&[1, 3], &[1.; 3])
        .unwrap()
        .broadcast_to(&[0, 3])
        .unwrap();
    assert!(empty
        .relu()
        .unwrap()
        .snapshot()
        .unwrap()
        .read()
        .unwrap()
        .is_empty());
    let scalar = device.upload(&[], &[-0.]).unwrap();
    assert_eq!(
        scalar.snapshot().unwrap().read().unwrap()[0].to_bits(),
        (-0f32).to_bits()
    );
    let invalid = device
        .upload(&[1], &[-f32::MAX])
        .unwrap()
        .mul(&device.upload(&[], &[2.]).unwrap())
        .unwrap();
    for out in [
        invalid.relu().unwrap(),
        invalid.broadcast_to(&[0]).unwrap().relu().unwrap(),
    ] {
        assert!(matches!(
            out.snapshot().unwrap().read(),
            Err(TensorError::NonFinite)
        ));
    }
    assert!(device.upload(&[1], &[f32::NAN]).is_err());
}

#[test]
#[cfg(not(target_arch = "wasm32"))]
fn tensor_snapshots_preserve_versions_and_guards_on_real_gpu() {
    if std::env::var("SPIRALTORCH_RUN_WGPU_RUNTIME_TESTS").as_deref() != Ok("1") {
        return;
    }
    let (runtime, _) =
        runtime::ensure_default_runtime_blocking("tensor.snapshot.versions").unwrap();
    let device = TensorDevice::new(runtime).unwrap();
    let root = device.upload(&[2, 2], &[1., 2., 3., 4.]).unwrap();
    let first = root.snapshot().unwrap();
    assert_eq!(first.read().unwrap(), [1., 2., 3., 4.]);
    let second = root.snapshot().unwrap();
    assert_eq!(second.read().unwrap(), [1., 2., 3., 4.]);
    let held = root.snapshot().unwrap();
    let held_id = held.staging.buffer().global_id();
    let other = device.clone().upload(&[4], &[9.; 4]).unwrap();
    let different = other.snapshot().unwrap();
    assert_ne!(different.staging.buffer().global_id(), held_id);
    assert_eq!(different.read().unwrap(), [9.; 4]);
    assert_eq!(held.read().unwrap(), [1., 2., 3., 4.]);
    let old = root.permute(&[1, 0]).unwrap().snapshot().unwrap();
    for length in [0, 1, 4, 9, 4, 1, 0] {
        let current = device.upload(&[length], &vec![17.; length]).unwrap();
        drop(current.snapshot().unwrap());
        assert_eq!(
            current.snapshot().unwrap().read().unwrap(),
            vec![17.; length]
        );
    }
    let bad = device
        .upload(&[4], &[-f32::MAX; 4])
        .unwrap()
        .mul(&device.upload(&[], &[2.]).unwrap())
        .unwrap()
        .relu()
        .unwrap();
    let invalid = bad.snapshot().unwrap();
    assert_eq!(root.snapshot().unwrap().read().unwrap(), [1., 2., 3., 4.]);
    assert!(matches!(invalid.read(), Err(TensorError::NonFinite)));
    assert_eq!(root.snapshot().unwrap().read().unwrap(), [1., 2., 3., 4.]);
    let invalid = bad.snapshot().unwrap();
    assert!(matches!(invalid.read(), Err(TensorError::NonFinite)));
    assert_eq!(root.snapshot().unwrap().read().unwrap(), [1., 2., 3., 4.]);
    let cleared = root.snapshot().unwrap();
    assert_eq!(cleared.read().unwrap(), [1., 2., 3., 4.]);
    drop(device);
    drop(root);
    drop(other);
    drop(bad);
    assert_eq!(old.read().unwrap(), [1., 3., 2., 4.]);
}

#[test]
#[cfg(not(target_arch = "wasm32"))]
fn tensor_batch_snapshots_preserve_views_order_and_guards_on_real_gpu() {
    if std::env::var("SPIRALTORCH_RUN_WGPU_RUNTIME_TESTS").as_deref() != Ok("1") {
        return;
    }
    let (runtime, _) = runtime::ensure_default_runtime_blocking("tensor.snapshot.batch").unwrap();
    let device = TensorDevice::new(runtime).unwrap();
    let root = device.upload(&[3, 2], &[1., 2., 3., 4., 5., 6.]).unwrap();
    let slice = root.narrow(0, 1, 1).unwrap();
    assert!(slice.layout.is_contiguous());
    assert_eq!(slice.layout.offset(), 2);
    assert_eq!(slice.snapshot().unwrap().read().unwrap(), [3., 4.]);
    let transposed = root.permute(&[1, 0]).unwrap();
    let empty = root.narrow(0, 3, 0).unwrap();
    let scalar = device.upload(&[], &[-0.]).unwrap();
    let pending = device
        .snapshot_many(&[&slice, &transposed, &empty, &scalar])
        .unwrap();
    assert_eq!(pending.staging_buffer_count(), 1);
    assert_eq!(
        pending
            .layouts()
            .iter()
            .map(|layout| layout.shape())
            .collect::<Vec<_>>(),
        [&[1, 2][..], &[2, 3][..], &[0, 2][..], &[][..]]
    );
    let next = device.snapshot_many(&[&root]).unwrap();
    drop(root);
    drop(slice);
    drop(transposed);
    drop(empty);
    drop(scalar);
    assert_eq!(next.read().unwrap(), [vec![1., 2., 3., 4., 5., 6.]]);
    let values = pending.read().unwrap();
    assert_eq!(values[0], [3., 4.]);
    assert_eq!(values[1], [1., 3., 5., 2., 4., 6.]);
    assert!(values[2].is_empty());
    assert_eq!(values[3][0].to_bits(), (-0f32).to_bits());
    assert_eq!(
        device.snapshot_many(&[]).unwrap().read().unwrap(),
        Vec::<Vec<f32>>::new()
    );

    let bad = device
        .upload(&[1], &[-f32::MAX])
        .unwrap()
        .mul(&device.upload(&[], &[2.]).unwrap())
        .unwrap();
    let bad_empty = bad.broadcast_to(&[0]).unwrap();
    assert!(matches!(
        device.snapshot_many(&[&bad_empty]).unwrap().read(),
        Err(TensorError::NonFinite)
    ));
    let healthy = device.upload(&[1], &[7.]).unwrap();
    assert!(matches!(
        device.snapshot_many(&[&healthy, &bad]).unwrap().read(),
        Err(TensorError::NonFinite)
    ));
    assert_eq!(
        device.snapshot_many(&[&healthy]).unwrap().read().unwrap(),
        [vec![7.]]
    );
}

#[test]
#[cfg(not(target_arch = "wasm32"))]
fn tensor_batch_rejects_mixed_contexts_before_submission_on_real_gpu() {
    if std::env::var("SPIRALTORCH_RUN_WGPU_RUNTIME_TESTS").as_deref() != Ok("1") {
        return;
    }
    let first = pollster::block_on(WgpuRuntime::request_headless("tensor.batch.first")).unwrap();
    let second = pollster::block_on(WgpuRuntime::request_headless("tensor.batch.second")).unwrap();
    let first = TensorDevice::new(first).unwrap();
    let second = TensorDevice::new(second).unwrap();
    let a = first.upload(&[1], &[1.]).unwrap();
    let b = second.upload(&[1], &[2.]).unwrap();
    assert!(matches!(
        first.snapshot_many(&[&a, &b]),
        Err(TensorError::DeviceMismatch)
    ));
    assert_eq!(
        first.snapshot_many(&[&a]).unwrap().read().unwrap(),
        [vec![1.]]
    );
}
