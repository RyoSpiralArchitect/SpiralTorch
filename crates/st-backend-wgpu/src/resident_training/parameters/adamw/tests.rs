use super::*;

use super::super::tests::stores;

#[test]
fn snapshots_require_complete_clean_revision_guards() {
    let slot = vec![
        0.25f32.to_bits().to_le(),
        0.5f32.to_bits().to_le(),
        1u32.to_le(),
    ];
    let decode = |sizes: &[usize], guards: Vec<Vec<u32>>| {
        let mut data = vec![slot.clone(), slot.clone()];
        data.extend(guards);
        ResidentAdamWReadback::decode(
            AdamWConfig::default(),
            vec![vec![1], vec![]],
            2,
            sizes,
            data,
        )
    };
    for (sizes, guards) in [
        (vec![1], vec![vec![0]]),
        (vec![1, 2], vec![vec![0], vec![0, 0]]),
    ] {
        let state = decode(&sizes, guards).unwrap();
        assert_eq!(state.slots[0].first, [0.25]);
        assert_eq!(state.slots[1].steps, 1);
    }
    for (sizes, guards) in [
        (vec![], vec![]),
        (vec![1], vec![]),
        (vec![0], vec![vec![]]),
        (vec![2], vec![vec![0]]),
        (vec![1], vec![vec![0], vec![0]]),
        (vec![1], vec![vec![1]]),
        (vec![1, 2], vec![vec![0], vec![0, INVALID_TENSOR_FLAG]]),
    ] {
        assert!(matches!(
            decode(&sizes, guards),
            Err(TrainingError::InvalidReadback)
        ));
    }
}

fn missing_stores() -> Vec<(&'static str, String)> {
    let prepare = source(false);
    let commit = source(true);
    let clock = |src: &str, store: &str| {
        assert_eq!(src.matches(store).count(), 1);
        src.replace(store, &format!("if (p.index != 0u) {{ {store} }}"))
    };
    let mut faults = vec![("prepare", stores::omit_last_preparation(&prepare))];
    faults.push(("commit", stores::omit_retirement(&commit)));
    for store in [
        "candidates[i] = bitcast<u32>(c.value);",
        "candidates[p.len + i] = bitcast<u32>(c.first);",
        "candidates[2u*p.len + i] = bitcast<u32>(c.second);",
    ] {
        faults.push(("prepare", stores::omit(prepare.clone(), store)));
    }
    faults.push((
        "prepare",
        clock(&prepare, "candidates[3u*p.len] = c.steps;"),
    ));
    for store in [
        "output[i] = select(old[i], candidates[i], accepted);",
        "next_state[i] = select(state[i], candidates[p.len + i], accepted);",
        "next_state[p.len + i] = select(state[p.len + i], candidates[2u*p.len + i], accepted);",
    ] {
        faults.push(("commit", stores::omit(commit.clone(), store)));
    }
    faults.push((
        "commit",
        clock(
            &commit,
            "next_state[2u*p.len] = select(state[2u*p.len], candidates[3u*p.len], accepted);",
        ),
    ));
    faults
}

#[test]
fn adamw_store_fault_shaders_validate_without_a_device() {
    for (_, text) in missing_stores() {
        let module = naga::front::wgsl::parse_str(&text).unwrap();
        naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::empty(),
        )
        .validate(&module)
        .unwrap();
    }
}

#[test]
fn adamw_store_faults_invalidate_both_receipts_and_the_next_lookup() {
    let Some(runtime) = runtime::resident_test_runtime("parameters.adamw.stores") else {
        return;
    };
    let device = TensorDevice::new(runtime).unwrap();
    let gpu = device.runtime().context().device();
    let seed = device.upload(&[1], &[1.]).unwrap();
    let table = device.upload(&[257, 1], &[1.; 257]).unwrap();
    for (entry, text) in missing_stores() {
        let mut owner = ResidentParameters::new(vec![table.clone(), seed.clone()]).unwrap();
        owner.enable_adamw(AdamWConfig::default()).unwrap();
        let kernels = &mut owner.adamw.as_mut().unwrap().kernels;
        if entry == "prepare" {
            kernels.prepare = stores::replace_pipeline(gpu, &kernels.prepare_layout, text, entry);
        } else {
            kernels.commit = stores::replace_pipeline(gpu, &kernels.commit_layout, text, entry);
        }
        let gradients = owner
            .snapshot()
            .bind_gradients(vec![table.clone(), seed.clone()])
            .unwrap();
        let update = owner
            .adamw(&gradients, AdamWStep::new(0.125, 0.).unwrap())
            .unwrap();
        let direct = owner.adamw_snapshot().unwrap().unwrap();
        let retained = owner.retain_adamw_snapshot().unwrap();
        stores::check_fault(&update, &owner, &seed);
        drop(owner);
        for snapshot in [direct, retained.snapshot().unwrap()] {
            assert!(matches!(
                snapshot.read(),
                Err(TrainingError::InvalidReadback)
            ));
        }
    }
}

mod checks {
    use crate as st_backend_wgpu;
    include!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/examples/support/resident_adamw_checks.rs"
    ));
}

mod numerics_checks {
    use crate as st_backend_wgpu;
    include!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/examples/support/resident_adamw_numerics.rs"
    ));
}

#[test]
fn adamw_shaders_validate() {
    for commit in [false, true] {
        let module = naga::front::wgsl::parse_str(&source(commit)).unwrap();
        let entries = module
            .entry_points
            .iter()
            .map(|entry| (entry.name.as_str(), entry.workgroup_size))
            .collect::<Vec<_>>();
        let has_candidate = module
            .functions
            .iter()
            .any(|(_, f)| f.name.as_deref() == Some("adamw_candidate"));
        if commit {
            assert_eq!(entries, [("commit", [256, 1, 1])]);
            assert!(!has_candidate);
        } else {
            assert_eq!(entries.len(), 2);
            assert!(entries.contains(&("prepare", [256, 1, 1])));
            assert!(entries.contains(&("decide", [1, 1, 1])));
            assert!(has_candidate);
        }
        naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::all(),
        )
        .validate(&module)
        .unwrap();
    }
}

#[test]
fn retained_adamw_handles_survive_updates_and_owner_drop() {
    if std::env::var("SPIRALTORCH_RUN_WGPU_RUNTIME_TESTS").as_deref() != Ok("1") {
        return;
    }
    let (runtime, _) = runtime::ensure_default_runtime_blocking("adamw.retained").unwrap();
    assert_ne!(runtime.adapter_info().device_type, wgpu::DeviceType::Cpu);
    let device = TensorDevice::new(runtime).unwrap();
    let mut owner = ResidentParameters::new(vec![
        device.upload(&[2], &[1.0, -2.0]).unwrap(),
        device.upload(&[1], &[0.5]).unwrap(),
    ])
    .unwrap();
    assert!(owner.retain_adamw_snapshot().is_none());
    owner
        .enable_adamw(AdamWConfig::new(0.9, 0.999, 1e-5).unwrap())
        .unwrap();
    let mut retained = Vec::new();
    let mut copied = Vec::new();
    for step in 0..=2 {
        retained.push(owner.retain_adamw_snapshot().unwrap());
        copied.push(owner.adamw_snapshot().unwrap().unwrap());
        if step < 2 {
            let gradient = owner
                .snapshot()
                .bind_gradients(vec![
                    device.upload(&[2], &[0.25 + step as f32, -0.5]).unwrap(),
                    device.upload(&[1], &[0.125]).unwrap(),
                ])
                .unwrap();
            owner
                .adamw_with_steps(
                    &gradient,
                    &[
                        AdamWStep::new(0.01, 0.01).unwrap(),
                        AdamWStep::new(0.0, 0.0).unwrap(),
                    ],
                )
                .unwrap();
        }
    }
    drop(owner);
    drop(device);
    // Delayed copies must use the retained shapes, moments and individual clocks,
    // not the final owner state. No readback occurs before both updates finish.
    for (step, (handles, copied)) in retained.into_iter().zip(copied).enumerate() {
        let state = handles.snapshot().unwrap().read().unwrap();
        let expected = copied.read().unwrap();
        assert_eq!(state.config, expected.config);
        for (actual, expected) in state.slots.iter().zip(&expected.slots) {
            assert_eq!(actual.shape, expected.shape);
            assert_eq!(actual.steps, expected.steps);
            assert!(actual
                .first
                .iter()
                .chain(&actual.second)
                .zip(expected.first.iter().chain(&expected.second))
                .all(|(a, b)| a.to_bits() == b.to_bits()));
        }
        assert_eq!(state.slots.len(), 2);
        assert_eq!(state.slots[0].steps, step as u32);
        assert_eq!(state.slots[1].steps, 0);
    }
}

#[test]
fn adamw_native_matches_torch_and_preserves_transactional_history() {
    if std::env::var("SPIRALTORCH_RUN_WGPU_RUNTIME_TESTS").as_deref() != Ok("1") {
        return;
    }
    let (runtime, _) = runtime::ensure_default_runtime_blocking("adamw.contract").unwrap();
    assert_ne!(runtime.adapter_info().device_type, wgpu::DeviceType::Cpu);
    let result = pollster::block_on(checks::run(&TensorDevice::new(runtime).unwrap())).unwrap();
    assert_eq!(result["status"], "passed");
}

#[test]
fn adamw_native_same_gradient_long_replay_matches_torch() {
    if std::env::var("SPIRALTORCH_RUN_WGPU_RUNTIME_TESTS").as_deref() != Ok("1") {
        return;
    }
    let (runtime, _) = runtime::ensure_default_runtime_blocking("adamw.numerics").unwrap();
    assert_ne!(runtime.adapter_info().device_type, wgpu::DeviceType::Cpu);
    let result =
        pollster::block_on(numerics_checks::run(&TensorDevice::new(runtime).unwrap())).unwrap();
    assert_eq!(result["status"], "passed", "{result}");
    assert_eq!(result["updates_per_case"], 1024);
    assert_eq!(result["cases"].as_array().unwrap().len(), 3);
    assert_eq!(result["restored_clock_probes"].as_array().unwrap().len(), 8);
}
