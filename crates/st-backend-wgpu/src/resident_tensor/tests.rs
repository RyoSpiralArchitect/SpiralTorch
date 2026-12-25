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

#[test]
fn visits_count_live_lanes_or_logical_groups_not_grid_padding() {
    let limits = wgpu::Limits::default();
    for (len, expected) in [
        (0, 1),
        (1, 1),
        (16, 16),
        (255, 255),
        (256, 256),
        (257, 2),
        (512, 2),
        (513, 3),
        (u32::MAX as usize, 1 << 24),
    ] {
        let [_, _, groups] = grid(len, &limits).unwrap();
        let pending = pending_visits(len, groups);
        assert_eq!(pending, expected);
        assert!(pending < INVALID_TENSOR_FLAG);
    }
    let small = wgpu::Limits {
        max_compute_workgroups_per_dimension: 2,
        ..limits
    };
    let [x, y, groups] = grid(513, &small).unwrap();
    assert_eq!([x, y, groups], [2, 2, 3]);
    assert_eq!(pending_visits(513, groups), 3);
}

fn residual_without_last_store() -> String {
    residual_without_store("i + 1u < params[0]")
}

fn residual_without_store(keep: &str) -> String {
    let store = "out[i] = checked_apply(OP_ADD, a[at.x], b[at.y]);";
    let shader = include_str!("../shaders/resident_tensor.wgsl");
    assert_eq!(shader.matches(store).count(), 1);
    // Preserve the completion count and all flags, omitting only one write.
    substitute_ops(
        shader
            .replace(store, &format!("if ({keep}) {{ {store} }}"))
            .replace(
                "CHECKED_ELEMENTWISE",
                include_str!("../shaders/checked_elementwise.wgsl"),
            ),
    )
}

fn missing_residual_visit(check: bool) -> String {
    let src = if check {
        residual_check_source()
    } else {
        source()
    };
    let visit = "finish_residual_visit(i, params[0]);";
    assert_eq!(src.matches(visit).count(), 1);
    // Cover odd tails, a non-leader in group two, and duplicate retirement.
    src.replace(
        visit,
        &format!(
            r#"
        if (params[0] == 31u || params[0] == 257u || params[0] == 258u || params[0] == 259u) {{
            if (i + 1u != params[0]) {{ {visit} }}
        }} else if (params[0] == 260u) {{
            {visit}
            if (i == 257u) {{ {visit} }}
        }} else if (i != 0u) {{ {visit} }}
    "#
        ),
    )
}

fn verifier_without_retirement() -> String {
    let src = residual_check_source();
    let visit = "finish_residual_visit(i, params[0]);";
    assert_eq!(src.matches(visit).count(), 1);
    src.replace(visit, "")
}

fn wrong_residual_extent(check: bool) -> String {
    let (src, extent) = if check {
        (residual_check_source(), "arrayLength(&stored)")
    } else {
        (source(), "arrayLength(&out)")
    };
    assert!(src.contains(extent));
    src.replace(extent, &format!("({extent} + 1u)"))
}

fn unchecked_tail() -> String {
    let src = residual_check_source();
    let check = "if (i < params[0]) {";
    assert_eq!(src.matches(check).count(), 1);
    src.replace(check, "if (i == 257u) { return; } if (i < params[0]) {")
}

#[test]
fn residual_store_fault_shader_is_portable() {
    for (src, name) in [
        (source(), "residual_add"),
        (residual_without_last_store(), "residual_add"),
        (residual_without_store("i != 0u"), "residual_add"),
        (
            residual_without_store("i != params[0] / 2u"),
            "residual_add",
        ),
        (missing_residual_visit(false), "residual_add"),
        (residual_check_source(), "verify_residual"),
        (missing_residual_visit(true), "verify_residual"),
        (unchecked_tail(), "verify_residual"),
        (wrong_residual_extent(false), "residual_add"),
        (wrong_residual_extent(true), "verify_residual"),
        (verifier_without_retirement(), "verify_residual"),
    ] {
        let module = naga::front::wgsl::parse_str(&src).unwrap();
        naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::empty(),
        )
        .validate(&module)
        .unwrap();
        let entry = module.entry_points.iter().find(|e| e.name == name).unwrap();
        assert_eq!(entry.workgroup_size, [256, 1, 1]);
        if name == "verify_residual" {
            let mut slots = Vec::new();
            for (_, global) in module.global_variables.iter() {
                let Some(slot) = &global.binding else {
                    continue;
                };
                let naga::AddressSpace::Storage { access } = global.space else {
                    panic!("storage only")
                };
                assert_eq!(
                    access.contains(naga::StorageAccess::STORE),
                    slot.binding == 5
                );
                slots.push(slot.binding);
            }
            slots.sort_unstable();
            assert_eq!(slots, [0, 1, 2, 3, 4, 5]);
        }
    }
}

#[test]
#[cfg(not(target_arch = "wasm32"))]
fn compact_residual_separates_writer_verifier_and_published_summary() {
    use crate::resident_training::graph::ForwardValueSource;
    let Some(runtime) = runtime::resident_test_runtime("residual.publication") else {
        return;
    };
    let context = runtime.context();
    let gpu = context.device();
    let bad = INVALID_TENSOR_FLAG;
    let pending = 0xffff;
    for (len, initial) in [
        (0, 2),
        (1, 1),
        (16, pending),
        (31, bad - 1),
        (32, 1),
        (257, 9),
    ] {
        let (guard, writer) = visit_guard::VisitGuard::residual_pair(gpu, len).unwrap();
        let mut encoder = gpu.create_command_encoder(&Default::default());
        let observe = |encoder: &mut wgpu::CommandEncoder| {
            runtime::ReadbackBatch::<u32>::encode_spans(
                context,
                &[(guard.binding(), 0, 1), (&guard.result, 0, 1)],
                "residual.unpublished",
                encoder,
            )
            .unwrap()
        };
        let before = observe(&mut encoder);
        guard.finish(&mut encoder);
        let after = observe(&mut encoder);
        context.queue().submit(Some(encoder.finish()));
        assert_eq!(
            before.read().unwrap(),
            [vec![initial.to_le()], vec![bad.to_le()]]
        );
        assert_eq!(
            after.read().unwrap(),
            [vec![initial.to_le()], vec![initial.to_le()]]
        );
        assert_eq!(guard.into_residual_parts(writer).1.is_some(), len < 32);
    }

    // Test a terminal add, with no other dispatch or copy after publication.
    for (submit, writer, verifier, expected) in [
        (false, None, None, [pending, pending, bad]),
        (true, None, None, [0, 0, 0]),
        (
            true,
            Some(missing_residual_visit(false)),
            None,
            [1, bad, bad],
        ),
        (
            true,
            None,
            Some(verifier_without_retirement()),
            [0, pending, pending],
        ),
        (
            true,
            Some(wrong_residual_extent(false)),
            None,
            [bad | pending, bad, bad],
        ),
        (
            true,
            None,
            Some(wrong_residual_extent(true)),
            [0, bad | pending, bad | pending],
        ),
    ] {
        let device = TensorDevice::new(runtime.clone()).unwrap();
        if let Some(shader) = writer {
            device
                .0
                .residual_add
                .set(elementwise_pipeline(
                    gpu,
                    &device.0.layout,
                    &shader,
                    "residual_add",
                ))
                .unwrap();
        }
        if let Some(shader) = verifier {
            let layout = elementwise_layout(gpu, 6, &[5]);
            let pipeline = elementwise_pipeline(gpu, &layout, &shader, "verify_residual");
            device
                .0
                .residual_check
                .set(ResidualCheck { layout, pipeline })
                .unwrap();
        }
        // The injected shaders above target the layout-aware path. Keep the
        // same 16 values but a nonzero offset so they always run.
        let x = device
            .upload(&[2, 4, 4], &[1.; 32])
            .unwrap()
            .narrow(0, 1, 1)
            .unwrap();
        assert!(packed_residual::Join::new(&x, &x).is_none());
        let mut encoder = gpu.create_command_encoder(&Default::default());
        let out = x.residual_add_into(&mut encoder, &x).unwrap();
        if submit {
            context.queue().submit(Some(encoder.finish()));
        } else {
            drop(encoder);
        }
        let [w, v] = out.compact_residual_visits().unwrap();
        let result = out.flags();
        assert_eq!(result.size(), 4);
        let mut read = gpu.create_command_encoder(&Default::default());
        let snapshot = runtime::ReadbackBatch::<u32>::encode_spans(
            context,
            &[(w, 0, 1), (v, 0, 1), (result, 0, 1)],
            "residual.phases",
            &mut read,
        )
        .unwrap();
        context.queue().submit(Some(read.finish()));
        assert_eq!(
            snapshot.read().unwrap(),
            expected.map(|word| vec![word.to_le()])
        );
        // Exercise the same source selection and decoding as the rejected
        // study. Missing writes distinguish writer from verifier, while
        // abandoning the encoder distinguishes verifier from publication.
        let sources = [
            ForwardValueSource::Tensor(&out),
            ForwardValueSource::Tensor(&x),
        ];
        let observe = |index| {
            pollster::block_on(ForwardValueSource::read_single_guards_with_visits(
                &sources,
                &[1, 4, 4],
                Some(index),
            ))
            .unwrap()
        };
        let [writer, verifier, published] = expected;
        assert_eq!(observe(0), ([published, 0], Some([writer, verifier])));
        assert_eq!(observe(1), ([published, 0], None));
        if !submit {
            // Same finite ones on both sides. Only the right alias carries a
            // failed guard, so nonfinite arithmetic cannot mask lost inheritance.
            let aliases = device.guard_together(&[&x, &out]).unwrap();
            let rhs = &aliases[0];
            assert!(rhs.shares_storage_with(&x));
            let inherited = x.residual_add(rhs).unwrap();
            let sources = [&x, rhs, &inherited].map(ForwardValueSource::Tensor);
            assert_eq!(
                pollster::block_on(ForwardValueSource::read_single_guards_with_visits(
                    &sources,
                    &[1, 4, 4],
                    Some(2),
                ))
                .unwrap(),
                ([0, bad, bad], Some([bad, bad]))
            );
        }
        let values = out.snapshot().unwrap().read();
        if expected[2] == 0 {
            assert_eq!(values.unwrap(), [2.; 16]);
            assert!(out
                .narrow(1, 0, 1)
                .unwrap()
                .compact_residual_visits()
                .is_none());
            assert!(out
                .reshape(&[16])
                .unwrap()
                .compact_residual_visits()
                .is_some());
            let aliases = device.guard_together(&[&out, &x]).unwrap();
            assert!(aliases[0].compact_residual_visits().is_none());
        } else {
            assert!(matches!(values, Err(TensorError::NonFinite)));
        }
    }
}

#[test]
#[cfg(not(target_arch = "wasm32"))]
fn residual_phases_reject_independent_missing_visits_on_real_gpu() {
    let Some(runtime) = runtime::resident_test_runtime("residual.phases") else {
        return;
    };
    for check in [false, true] {
        let device = TensorDevice::new(runtime.clone()).unwrap();
        let gpu = device.runtime().context().device();
        let shader = missing_residual_visit(check);
        if check {
            let layout = elementwise_layout(gpu, 6, &[5]);
            let pipeline = elementwise_pipeline(gpu, &layout, &shader, "verify_residual");
            device
                .0
                .residual_check
                .set(ResidualCheck { layout, pipeline })
                .unwrap();
        } else {
            device
                .0
                .residual_add
                .set(elementwise_pipeline(
                    gpu,
                    &device.0.layout,
                    &shader,
                    "residual_add",
                ))
                .unwrap();
        }
        for n in [0, 16, 31, 32, 257, 258, 259, 260] {
            let x = device
                .upload(&[n + 1], &vec![0.; n + 1])
                .unwrap()
                .narrow(0, 1, n)
                .unwrap();
            assert!(packed_residual::Join::new(&x, &x).is_none());
            let output = x.residual_add(&x).unwrap();
            assert!(matches!(
                output.snapshot().unwrap().read(),
                Err(TensorError::NonFinite)
            ));
        }
    }
    // A nonzero last sum is never stored, and its verifier does not run.
    // The writer's visit alone must not be enough to accept the result.
    let device = TensorDevice::missing_residual_store_for_test(runtime);
    let gpu = device.runtime().context().device();
    let layout = elementwise_layout(gpu, 6, &[5]);
    let pipeline = elementwise_pipeline(gpu, &layout, &unchecked_tail(), "verify_residual");
    device
        .0
        .residual_check
        .set(ResidualCheck { layout, pipeline })
        .unwrap();
    let x = device.upload(&[258], &[1.; 258]).unwrap();
    let y = x.residual_add(&x).unwrap();
    assert!(matches!(
        y.snapshot().unwrap().read(),
        Err(TensorError::NonFinite)
    ));
}

#[test]
#[cfg(not(target_arch = "wasm32"))]
fn residual_phases_keep_guarded_and_clean_sums_separate_on_real_gpu() {
    let Some(runtime) = runtime::resident_test_runtime("residual.reuse") else {
        return;
    };
    let device = TensorDevice::new(runtime).unwrap();
    let context = device.runtime().context();
    for n in [0, 1, 16, 31, 32, 33, 255, 256, 257, 258, 259, 7937] {
        let a = device.upload(&[n], &vec![1.; n]).unwrap();
        let b = device.upload(&[n], &vec![-1.; n]).unwrap();
        let missing = {
            let mut abandon = context.device().create_command_encoder(&Default::default());
            a.residual_add_into(&mut abandon, &b).unwrap()
        };
        let mut run = context.device().create_command_encoder(&Default::default());
        let bad = missing.residual_add_into(&mut run, &b).unwrap();
        let zero = a.residual_add_into(&mut run, &b).unwrap();
        assert_eq!(zero.compact_residual_visits().is_some(), n < 32);
        let clean = zero.residual_add_into(&mut run, &a).unwrap();
        context.queue().submit(Some(run.finish()));
        assert!(matches!(
            bad.snapshot().unwrap().read(),
            Err(TensorError::NonFinite)
        ));
        assert_eq!(zero.snapshot().unwrap().read().unwrap(), vec![0.; n]);
        assert_eq!(clean.snapshot().unwrap().read().unwrap(), vec![1.; n]);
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
        // Inject on first use for every packed length as well as on views.
        packed_residual::tests::drop_last_store(&device);
        device
    }
}

#[cfg(not(target_arch = "wasm32"))]
#[test]
fn layout_residual_verifier_rejects_missing_first_middle_and_last_stores() {
    use crate::resident_training::graph::ForwardValueSource;
    let Some(runtime) = runtime::resident_test_runtime("residual.store.positions") else {
        return;
    };
    let bad = INVALID_TENSOR_FLAG;
    for keep in [Some("i != 0u"), Some("i != params[0] / 2u"), None] {
        let device = if let Some(keep) = keep {
            let device = TensorDevice::new(runtime.clone()).unwrap();
            let pipeline = elementwise_pipeline(
                device.runtime().context().device(),
                &device.0.layout,
                &residual_without_store(keep),
                "residual_add",
            );
            device.0.residual_add.set(pipeline).unwrap();
            device
        } else {
            TensorDevice::missing_residual_store_for_test(runtime.clone())
        };
        for n in [16, 31] {
            let x = device
                .upload(&[n + 1], &vec![1.; n + 1])
                .unwrap()
                .narrow(0, 1, n)
                .unwrap();
            let exact = device.upload(&[n], &vec![1.; n]).unwrap();
            assert!(packed_residual::Join::new(&x, &x).is_none());
            let check = |t: &ResidentTensor| {
                let out = t.residual_add(t).unwrap();
                let proof = pollster::block_on(ForwardValueSource::read_single_guards_with_visits(
                    &[ForwardValueSource::Tensor(&out)],
                    &[n],
                    Some(0),
                ))
                .unwrap();
                assert_eq!(proof, ([bad], Some([0, bad])));
                assert!(matches!(
                    out.snapshot().unwrap().read(),
                    Err(TensorError::NonFinite)
                ));
            };
            check(&x);
            if keep.is_none() {
                assert!(packed_residual::Join::new(&exact, &exact).is_some());
                check(&exact);
            }
        }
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
    for n in [1, 16, 31, 255, 256, 257, 259, 513] {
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
fn elementwise_guards_reject_partial_completion_and_sticky_errors() {
    for len in [0, 1, 16, 31, 32, 33, 256, 257, 513] {
        check_elementwise_readback(len);
    }
}

fn check_elementwise_readback(len: usize) {
    let shape = NdLayout::contiguous(&[len]).unwrap();
    let [_, _, groups] = grid(len, &wgpu::Limits::default()).unwrap();
    let visits = pending_visits(len, groups);
    let mut pending = visit_guard::pending_words(len, groups);
    for completed in 0..=visits {
        for error in [0, INVALID_TENSOR_FLAG] {
            let flag = pending[0] | error;
            let mut bytes = vec![0u8; (len + 1) * 4];
            bytes[len * 4..].copy_from_slice(&flag.to_le_bytes());
            let single = TensorReadback::decode(&bytes, len, 1);
            let batch = TensorReadbackBatch::decode(
                vec![vec![0; len], vec![flag.to_le()]],
                std::slice::from_ref(&shape),
                &[1],
            );
            if completed == visits && error == 0 {
                assert_eq!(single.unwrap(), vec![0.; len]);
                assert_eq!(batch.unwrap(), [vec![0.; len]]);
            } else {
                assert!(matches!(single, Err(TensorError::NonFinite)));
                assert!(matches!(batch, Err(TensorError::NonFinite)));
            }
        }
        if completed < visits {
            let slot = if visits < 32 {
                0
            } else {
                1 + completed as usize / 32
            };
            let bit = if len == 0 { 2 } else { 1 << (completed % 32) };
            assert_ne!(pending[slot] & bit, 0);
            pending[slot] &= !bit;
            if slot != 0 && pending[slot] == 0 {
                pending[0] -= 1;
            }
        }
    }
}

#[test]
#[cfg(not(target_arch = "wasm32"))]
fn unsubmitted_elementwise_work_is_not_a_valid_zero_on_real_gpu() {
    if std::env::var("SPIRALTORCH_RUN_WGPU_RUNTIME_TESTS").as_deref() != Ok("1") {
        return;
    }
    let (runtime, _) =
        runtime::ensure_default_runtime_blocking("tensor.elementwise.guard").unwrap();
    assert_ne!(runtime.adapter_info().device_type, wgpu::DeviceType::Cpu);
    let device = TensorDevice::new(runtime).unwrap();
    let context = device.runtime().context();
    let one = device.upload(&[], &[1.]).unwrap();
    for len in [0, 16, 257] {
        let zero = device.upload(&[len], &vec![0.; len]).unwrap();
        let mut submitted = context.device().create_command_encoder(&Default::default());
        let mut dropped = context.device().create_command_encoder(&Default::default());
        let mut good = Vec::new();
        let mut missing = Vec::new();
        for (op, rhs) in [
            (ElementwiseOp::Identity, None),
            (ElementwiseOp::Add, Some(&zero)),
            (ElementwiseOp::Multiply, Some(&one)),
            (ElementwiseOp::Subtract, Some(&zero)),
            (ElementwiseOp::Divide, Some(&one)),
            (ElementwiseOp::Relu, None),
            (ElementwiseOp::Gelu, None),
        ] {
            good.push(zero.apply_into(&mut submitted, op, rhs).unwrap());
            missing.push((op, zero.apply_into(&mut dropped, op, rhs).unwrap()));
        }
        drop(dropped);
        context.queue().submit(Some(submitted.finish()));
        let batch = device
            .snapshot_many(&good.iter().collect::<Vec<_>>())
            .unwrap();
        assert_eq!(batch.read().unwrap(), vec![vec![0.; len]; good.len()]);
        for (op, tensor) in missing {
            assert!(
                matches!(
                    tensor.snapshot().unwrap().read(),
                    Err(TensorError::NonFinite)
                ),
                "unsubmitted {op:?}, length {len}"
            );
        }
    }
}

#[test]
#[cfg(not(target_arch = "wasm32"))]
fn querywise_routing_rejects_unsubmitted_logit_and_seed_packs_on_real_gpu() {
    if std::env::var("SPIRALTORCH_RUN_WGPU_RUNTIME_TESTS").as_deref() != Ok("1") {
        return;
    }
    let (runtime, _) = runtime::ensure_default_runtime_blocking("tensor.pack.guard").unwrap();
    assert_ne!(runtime.adapter_info().device_type, wgpu::DeviceType::Cpu);
    let device = TensorDevice::new(runtime).unwrap();
    let gpu = device.runtime().context().device();
    for queries in [2, 65] {
        // Projection [B,Q,H,K] -> [B,H,Q,K]. With two keys its shape is
        // also valid for the cotangent; both can genuinely be all zero.
        let projection = device
            .upload(&[1, queries, 2, 2], &vec![0.; queries * 4])
            .unwrap();
        let view = projection.permute(&[0, 2, 1, 3]).unwrap();
        let mut encoder = gpu.create_command_encoder(&Default::default());
        let missing = view.contiguous_into(&mut encoder).unwrap();
        let alias = projection.contiguous_into(&mut encoder).unwrap();
        drop(encoder);
        assert!(alias.shares_storage_with(&projection));
        assert!(!missing.shares_storage_with(&projection));
        let complete = view.contiguous().unwrap();
        let input = device
            .upload(&[2], &[1., -1.])
            .unwrap()
            .broadcast_to(&[1, 2, queries, 2, 2])
            .unwrap();
        let good = input.querywise_mixture(&complete).unwrap();
        let bad = input.querywise_mixture(&missing).unwrap();
        let bad_forward = bad.backward(&complete).unwrap();
        let bad_seed = good.backward(&missing).unwrap();
        for tensor in [
            &missing,
            bad.output(),
            bad.weights(),
            bad_forward.components(),
            bad_forward.logits(),
            bad_seed.components(),
            bad_seed.logits(),
        ] {
            assert!(matches!(
                tensor.snapshot().unwrap().read(),
                Err(TensorError::NonFinite)
            ));
        }
        assert!(matches!(
            device.snapshot_many(&[&alias, &missing]).unwrap().read(),
            Err(TensorError::NonFinite)
        ));
        let gradient = good.backward(&complete).unwrap();
        let zeros = [
            &alias,
            &complete,
            good.output(),
            gradient.components(),
            gradient.logits(),
        ];
        for values in device.snapshot_many(&zeros).unwrap().read().unwrap() {
            assert!(values.iter().all(|&v| v == 0.));
        }
        assert_eq!(
            good.weights().snapshot().unwrap().read().unwrap(),
            vec![0.5; queries * 4]
        );
    }
}

#[test]
#[cfg(not(target_arch = "wasm32"))]
fn add_distinguishes_unsubmitted_output_from_cancellation_on_real_gpu() {
    if std::env::var("SPIRALTORCH_RUN_WGPU_RUNTIME_TESTS").as_deref() != Ok("1") {
        return;
    }
    let (runtime, _) = runtime::ensure_default_runtime_blocking("tensor.add.guard").unwrap();
    let device = TensorDevice::new(runtime).unwrap();
    let bias = device.upload(&[], &[-1.]).unwrap();
    for shape in [&[0][..], &[1], &[1, 4, 4], &[256], &[257], &[512], &[513]] {
        let len = shape.iter().product();
        let x = device.upload(shape, &vec![1.; len]).unwrap();
        assert_eq!(
            x.add(&bias).unwrap().snapshot().unwrap().read().unwrap(),
            vec![0.; len]
        );
        let mut encoder = device
            .runtime()
            .context()
            .device()
            .create_command_encoder(&Default::default());
        let missing = x
            .apply_into(&mut encoder, ElementwiseOp::Add, Some(&bias))
            .unwrap();
        drop(encoder);
        let inherited = missing.add(&x).unwrap();
        for bad in [missing, inherited] {
            assert!(matches!(
                bad.snapshot().unwrap().read(),
                Err(TensorError::NonFinite)
            ));
        }
    }

    // A non-leader error must survive every leader's subtraction.
    for len in [16, 258] {
        let mut values = vec![1.; len];
        values[len - 1] = f32::MAX;
        let huge = device.upload(&[len], &values).unwrap();
        let bad = huge.add(&huge).unwrap();
        assert!(matches!(
            bad.snapshot().unwrap().read(),
            Err(TensorError::NonFinite)
        ));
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
