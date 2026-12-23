use super::*;

#[test]
fn parameter_clip_shader_validates() {
    let module = naga::front::wgsl::parse_str(&source()).unwrap();
    assert_eq!(module.entry_points.len(), 3);
    for entry in &module.entry_points {
        assert_eq!(entry.workgroup_size, [CLIP_GROUP_SIZE as u32, 1, 1]);
    }
    naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        naga::valid::Capabilities::all(),
    )
    .validate(&module)
    .unwrap();
}

#[test]
fn clip_pending_counts_exclude_grid_padding_and_preserve_sticky_errors() {
    assert!(pending_groups(0).is_err());
    assert!(pending_groups(INVALID_TENSOR_FLAG / 2).is_err());
    assert!(pending_groups(u32::MAX).is_err());
    assert_eq!(
        pending_groups(INVALID_TENSOR_FLAG / 2 - 1).unwrap(),
        INVALID_TENSOR_FLAG - 1
    );
    let limits = wgpu::Limits {
        max_compute_workgroups_per_dimension: 2,
        ..Default::default()
    };
    // 513 needs three groups, not all four positions in the 2x2 grid.
    assert_eq!(groups(513, &limits).unwrap(), [2, 2, 1]);
    let partials = 513usize.div_ceil(CLIP_GROUP_SIZE) as u32 + 1;
    let pending = pending_groups(partials).unwrap();
    assert_eq!(pending, 9);
}

mod checks {
    use crate as st_backend_wgpu;
    include!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/examples/support/resident_parameter_clip.rs"
    ));
}

#[test]
fn frozen_guard_check_distinguishes_rejection_from_a_broken_receipt() {
    let rejection = |stage, flags| Err(TrainingError::Rejected { stage, flags });
    checks::require_frozen_rejection(rejection(0, INVALID_TENSOR_FLAG)).unwrap();
    for other in [
        Ok(1),
        rejection(1, INVALID_TENSOR_FLAG),
        rejection(0, st_kernel_contracts::adamw::ADAMW_INVALID_ARITHMETIC),
        rejection(
            0,
            INVALID_TENSOR_FLAG | st_kernel_contracts::adamw::ADAMW_INVALID_INPUT,
        ),
    ] {
        assert!(checks::require_frozen_rejection(other).is_err());
    }
    let error = checks::require_frozen_rejection(Err(TrainingError::InvalidReadback)).unwrap_err();
    assert!(matches!(
        error.downcast_ref::<TrainingError>(),
        Some(TrainingError::InvalidReadback)
    ));
}

#[test]
fn parameter_clip_global_norm_freeze_guards_and_optimizer_updates() {
    if std::env::var("SPIRALTORCH_RUN_WGPU_RUNTIME_TESTS").as_deref() != Ok("1") {
        return;
    }
    let runtime = runtime::ensure_default_runtime_blocking("parameters.clip")
        .unwrap()
        .0;
    assert_ne!(runtime.adapter_info().device_type, wgpu::DeviceType::Cpu);
    let report = pollster::block_on(checks::run(&TensorDevice::new(runtime).unwrap())).unwrap();
    assert_eq!(report["passed"], true);
}

#[test]
fn omitted_clip_groups_reject_even_zero_gradients_and_preserve_history() {
    use st_kernel_contracts::adamw::{AdamWConfig, AdamWStep};
    if std::env::var("SPIRALTORCH_RUN_WGPU_RUNTIME_TESTS").as_deref() != Ok("1") {
        return;
    }
    let (runtime, _) = runtime::ensure_default_runtime_blocking("parameters.clip.pending").unwrap();
    assert_ne!(runtime.adapter_info().device_type, wgpu::DeviceType::Cpu);
    let device = TensorDevice::new(runtime).unwrap();
    let clip = GlobalNormClip::new(1.).unwrap();
    let steps = [
        AdamWStep::new(0.1, 0.).unwrap(),
        AdamWStep::new(0., 0.).unwrap(),
    ];
    let history =
        |owner: &ResidentParameters| owner.adamw_snapshot().unwrap().map(|s| s.read().unwrap());
    for adamw in [false, true] {
        let initial = [vec![1.; 257], vec![-2.]];
        let mut owner = ResidentParameters::from_restored_values(
            initial
                .iter()
                .map(|v| device.upload(&[v.len()], v).unwrap())
                .collect(),
            1,
        )
        .unwrap();
        if adamw {
            // A rollback that zeroes the moments must not pass. Zero net
            // momentum on the active slot also keeps the control weights fixed.
            owner
                .restore_adamw(&AdamWState {
                    config: AdamWConfig::default(),
                    slots: initial
                        .iter()
                        .zip([0., 0.5])
                        .map(|(v, m)| AdamWSlot {
                            shape: vec![v.len()],
                            first: vec![m; v.len()],
                            second: vec![0.25; v.len()],
                            steps: 1,
                        })
                        .collect(),
                })
                .unwrap();
        }
        let zero = vec![
            device.upload(&[257], &[0.; 257]).unwrap(),
            device.upload(&[1], &[0.]).unwrap(),
        ];
        let before = history(&owner);
        // Partial(active, frozen), reduce, apply(active, frozen). Trim only the
        // tail group of the active tensor. The last attempt is the control.
        // Case 5 repeats the first group in place of its missing tail.
        // Case 6 duplicates the frozen partial instead of reducing.
        assert_eq!(owner.snapshot().revision(), 1);
        for omitted in 0..=7 {
            let raw = owner.snapshot().bind_gradients(zero.clone()).unwrap();
            let mut call = 0;
            let clipped = owner
                .clip_with_dispatch(&raw, clip, &[true, false], |pass, [x, y, z]| {
                    assert_eq!(
                        [x, y, z],
                        [if call == 0 || call == 3 { 2 } else { 1 }, 1, 1]
                    );
                    if (omitted == 5 && call == 0) || (omitted == 6 && call == 1) {
                        pass.dispatch_workgroups(1, 1, 1);
                        pass.dispatch_workgroups(1, 1, 1);
                        call += 1;
                        return;
                    }
                    let count = if call == omitted { x - 1 } else { x };
                    if count != 0 && !(omitted == 6 && call == 2) {
                        // Oversubscribe only the control's two multi-group passes.
                        // Empty groups must not discharge pending work.
                        let rows = if omitted == 7 && x == 2 { 2 } else { y };
                        pass.dispatch_workgroups(count, rows, z);
                    }
                    call += 1;
                })
                .unwrap();
            assert_eq!(call, 5);
            let update = if adamw {
                owner.adamw_with_steps(&clipped, &steps)
            } else {
                owner.sgd_with_rates(&clipped, &[0.1, 0.])
            }
            .unwrap();
            // Even rejected submissions advance the attempted revision.
            let revision = 2 + omitted as u64;
            assert_eq!(update.revision(), revision);
            assert_eq!(owner.snapshot().revision(), revision);
            let receipt = update.snapshot().unwrap().read();
            if omitted < 7 {
                assert!(
                    matches!(
                        receipt,
                        Err(TrainingError::Rejected {
                            stage: 0,
                            flags: INVALID_TENSOR_FLAG
                        })
                    ),
                    "adamw={adamw}, omitted={omitted}: {receipt:?}"
                );
                assert_eq!(history(&owner), before);
                for tensor in clipped.values() {
                    assert!(matches!(
                        tensor.snapshot().unwrap().read(),
                        Err(TensorError::NonFinite)
                    ));
                }
            } else {
                assert_eq!(receipt.unwrap(), 9);
                if adamw {
                    let state = history(&owner).unwrap();
                    assert_eq!(state.slots[0].steps, 2);
                    assert_eq!(state.slots[1], before.as_ref().unwrap().slots[1]);
                }
            }
            let current = owner.snapshot();
            for (tensor, expected) in current.values().iter().zip(&initial) {
                assert_eq!(&tensor.snapshot().unwrap().read().unwrap(), expected);
            }
        }
    }
}
