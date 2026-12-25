use super::*;

#[test]
fn requires_whole_dense_values_and_single_guards() {
    for n in 0..=33 {
        let layout = NdLayout::contiguous(&[1, n]).unwrap();
        let bytes = n as u64 * 4;
        assert_eq!(exact(&layout, bytes.max(4), 4), (1..32).contains(&n));
        assert!(!exact(&layout, bytes + 4, 4));
        assert!(!exact(&layout, bytes.saturating_sub(4), 4));
        assert!(!exact(&layout, bytes, 8));
        let offset = NdLayout::contiguous(&[n + 1])
            .unwrap()
            .narrow(0, 1, n)
            .unwrap();
        assert!(!exact(&offset, bytes, 4));
    }
    let transposed = NdLayout::contiguous(&[4, 4])
        .unwrap()
        .permute(&[1, 0])
        .unwrap();
    assert!(!exact(&transposed, 64, 4));
    let disabled = wgpu::Limits {
        max_compute_workgroups_per_dimension: 0,
        ..wgpu::Limits::default()
    };
    for n in 1..=MAX {
        assert_eq!(grid(n, &wgpu::Limits::default()).unwrap(), [1, 1, 1]);
        assert!(matches!(grid(n, &disabled), Err(TensorError::Limit(_))));
    }
}

fn validate(shader: &str, n: usize) {
    let module = naga::front::wgsl::parse_str(shader).unwrap();
    let info = naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        naga::valid::Capabilities::empty(),
    )
    .validate(&module)
    .unwrap();
    let mut layout = naga::proc::Layouter::default();
    layout.update(module.to_ctx()).unwrap();
    assert_eq!(module.entry_points.len(), 2);
    for (i, entry) in module.entry_points.iter().enumerate() {
        assert_eq!(entry.workgroup_size, [32, 1, 1]);
        let uses = info.get_entry_point(i);
        let mut slots = Vec::new();
        for (h, var) in module
            .global_variables
            .iter()
            .filter(|(h, _)| !uses[*h].is_empty())
        {
            let binding = var.binding.as_ref().unwrap();
            let id = binding.binding;
            let naga::AddressSpace::Storage { access } = var.space else {
                panic!("storage only")
            };
            assert_eq!(binding.group, 0);
            assert_eq!(layout[var.ty].size, if id <= 3 { n as u32 * 4 } else { 4 });
            assert_eq!(
                access.contains(naga::StorageAccess::STORE),
                id == 2 || id == 6
            );
            assert_eq!(
                uses[h].contains(naga::valid::GlobalUse::WRITE),
                id == 2 || id == 6
            );
            slots.push(id);
        }
        slots.sort_unstable();
        match entry.name.as_str() {
            "write_sum" => assert_eq!(slots, [0, 1, 2, 4, 5, 6]),
            "check_sum" => {
                assert_eq!(slots, [0, 1, 3, 4, 6]);
                let expressions = &entry.function.expressions;
                assert!(expressions.iter().any(|(_, expr)| matches!(
                    *expr,
                    naga::Expression::Binary { op: naga::BinaryOperator::ExclusiveOr, left, right }
                        if matches!(expressions[left], naga::Expression::FunctionArgument(0))
                        && matches!(expressions[right], naga::Expression::Literal(naga::Literal::U32(1)))
                )));
            }
            _ => panic!("unexpected entry"),
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub(super) enum Fault {
    Store,
    FirstStore,
    MiddleStore,
    Writer,
    Verifier,
    Peer,
    Duplicate,
}

pub(super) fn inject(n: usize, fault: Fault) -> String {
    let shader = source(n);
    let visit = "retire(i);";
    assert_eq!(shader.matches(visit).count(), 2);
    let (index, from, to) = match fault {
        Fault::Store => (0, "out[i] = value;", "if (i + 1u != N) { out[i] = value; }"),
        Fault::FirstStore => (0, "out[i] = value;", "if (i != 0u) { out[i] = value; }"),
        Fault::MiddleStore => (0, "out[i] = value;", "if (i != N / 2u) { out[i] = value; }"),
        Fault::Writer | Fault::Verifier => (
            usize::from(matches!(fault, Fault::Verifier)),
            visit,
            "if (i + 1u != N) { retire(i); }",
        ),
        Fault::Peer => (1, visit, "if (lane != 0u) { retire(i); }"),
        Fault::Duplicate => (1, visit, "retire(i); if (i == 0u) { retire(i); }"),
    };
    let pos = shader.match_indices(from).nth(index).unwrap().0;
    format!("{}{}{}", &shader[..pos], to, &shader[pos + from.len()..])
}

#[test]
fn exact_bindings_and_peer_lanes_validate_without_an_adapter() {
    for n in 1..=MAX {
        let shader = source(n);
        assert!(!shader.contains("arrayLength"));
        validate(&shader, n);
        let peers = (0..32).map(|i| i ^ 1).filter(|&i| i < n);
        assert_eq!(peers.fold(0u32, |bits, i| bits | (1 << i)), (1 << n) - 1);
    }
    for fault in [
        Fault::Store,
        Fault::FirstStore,
        Fault::MiddleStore,
        Fault::Writer,
        Fault::Verifier,
        Fault::Peer,
        Fault::Duplicate,
    ] {
        validate(&inject(17, fault), 17);
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn install(device: &TensorDevice, fault: Fault) {
    let cache = &device.0.packed_residual;
    assert!(cache.pairs.iter().all(|p| p.get().is_none()));
    cache.fault.set(fault).unwrap();
}

#[cfg(not(target_arch = "wasm32"))]
pub(in crate::resident_tensor) fn drop_last_store(device: &TensorDevice) {
    install(device, Fault::Store);
}

#[cfg(not(target_arch = "wasm32"))]
#[test]
fn packed_sum_matches_layout_pair_and_rejects_overflow() {
    use crate::resident_training::graph::ForwardValueSource;
    let Some(runtime) = runtime::resident_test_runtime("packed.sums") else {
        return;
    };
    let device = TensorDevice::new(runtime).unwrap();
    let read = |t: &ResidentTensor| t.snapshot().unwrap().read();
    for n in [1, 2, 15, 16, 17, 30, 31] {
        let data = (0..n).map(|i| (i as f32 - 3.) / 7.).collect::<Vec<_>>();
        let x = device.upload(&[n], &data).unwrap();
        // Neither input can be broadcast from its first word. The extra
        // prefix also makes skipping the view offset observable.
        let rhs = (0..n).map(|i| (9. - i as f32) / 8.).collect::<Vec<_>>();
        let y = device.upload(&[n], &rhs).unwrap();
        let padded = [vec![23.], rhs.clone()].concat();
        let offset = device
            .upload(&[n + 1], &padded)
            .unwrap()
            .narrow(0, 1, n)
            .unwrap();
        assert!(Join::new(&x, &y).is_some());
        assert!(Join::new(&x, &offset).is_none());
        let sum = x.residual_add(&y).unwrap();
        assert!(device.0.packed_residual.pairs[n - 1].get().is_some());
        let reference = x.residual_add(&offset).unwrap();
        let actual = read(&sum).unwrap();
        assert_eq!(actual, read(&reference).unwrap());
        let expected = data
            .iter()
            .zip(rhs)
            .map(|(&a, b)| (a + b).to_bits())
            .collect::<Vec<_>>();
        assert_eq!(
            actual.into_iter().map(f32::to_bits).collect::<Vec<_>>(),
            expected
        );
        let high = device.upload(&[n], &vec![f32::MAX; n]).unwrap();
        let overflow = high.residual_add(&high).unwrap();
        // Reject in the GPU writer and verifier, not just in the subsequent
        // CPU value reader.
        let proof = pollster::block_on(ForwardValueSource::read_single_guards_with_visits(
            &[ForwardValueSource::Tensor(&overflow)],
            &[n],
            Some(0),
        ))
        .unwrap();
        assert_eq!(
            proof,
            ([INVALID_TENSOR_FLAG], Some([INVALID_TENSOR_FLAG; 2]))
        );
        assert!(matches!(read(&overflow), Err(TensorError::NonFinite)));
    }
}

#[cfg(not(target_arch = "wasm32"))]
#[test]
fn packed_rejection_preserves_independent_phase_masks() {
    use crate::resident_training::graph::ForwardValueSource;
    let Some(runtime) = runtime::resident_test_runtime("packed.phases") else {
        return;
    };
    let bad = INVALID_TENSOR_FLAG;
    for n in [16, 31] {
        let tail = 1u32 << (n - 1);
        for (fault, expected) in [
            (Fault::Writer, [tail, bad]),
            (Fault::Verifier, [0, tail]),
            // Physical checker lane zero must retire logical element one.
            (Fault::Peer, [0, 2]),
            (Fault::Store, [0, bad]),
            (Fault::FirstStore, [0, bad]),
            (Fault::MiddleStore, [0, bad]),
            (Fault::Duplicate, [0, bad]),
        ] {
            let device = TensorDevice::new(runtime.clone()).unwrap();
            install(&device, fault);
            let x = device.upload(&[n], &vec![1.; n]).unwrap();
            let out = x.residual_add(&x).unwrap();
            let proof = pollster::block_on(ForwardValueSource::read_single_guards_with_visits(
                &[ForwardValueSource::Tensor(&out)],
                &[n],
                Some(0),
            ))
            .unwrap();
            assert_eq!(proof, ([expected[1]], Some(expected)));
            assert!(matches!(
                out.snapshot().unwrap().read(),
                Err(TensorError::NonFinite)
            ));
        }
    }
}

#[cfg(not(target_arch = "wasm32"))]
#[test]
fn packed_join_inherits_the_effective_guard_of_either_alias() {
    use crate::resident_training::graph::ForwardValueSource;
    let Some(runtime) = runtime::resident_test_runtime("packed.alias") else {
        return;
    };
    let device = TensorDevice::new(runtime).unwrap();
    let x = device.upload(&[1, 4, 4], &[1.; 16]).unwrap();
    let abandoned = {
        let mut encoder = device
            .runtime()
            .context()
            .device()
            .create_command_encoder(&Default::default());
        x.residual_add_into(&mut encoder, &x).unwrap()
    };
    let bad = INVALID_TENSOR_FLAG;
    let aliases = device.guard_together(&[&x, &abandoned]).unwrap();
    let alias = &aliases[0];
    assert!(x.shares_storage_with(alias));
    let read = |t: &ResidentTensor| {
        let sources = [&x, alias, t].map(ForwardValueSource::Tensor);
        pollster::block_on(ForwardValueSource::read_single_guards_with_visits(
            &sources,
            &[1, 4, 4],
            Some(2),
        ))
        .unwrap()
    };
    assert_eq!(read(&abandoned), ([0, bad, bad], Some([0xffff; 2])));
    for (a, b) in [(&x, alias), (alias, &x)] {
        assert!(Join::new(a, b).is_some());
        let sum = a.residual_add(b).unwrap();
        assert_eq!(read(&sum), ([0, bad, bad], Some([bad; 2])));
    }
    assert_eq!(
        read(&x.residual_add(&x).unwrap()),
        ([0, bad, 0], Some([0; 2]))
    );
}
