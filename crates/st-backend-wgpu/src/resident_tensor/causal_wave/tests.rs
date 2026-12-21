use super::*;
use st_kernel_contracts::causal_wave::CausalWaveForward;

mod reduction;

#[test]
fn nested_batch_cancellation_keeps_the_last_parameter_signal() {
    let Some(d) = device() else { return };
    let raw = d.upload(&[1], &[0.]).unwrap();
    let f = d
        .upload(&[5, 1, 2], &[0.; 10])
        .unwrap()
        .causal_zspace_wave(
            &raw,
            &raw,
            &d.upload(&[5, 2], &[1., 0., 1., 0., 1., 0., 1., 0., 1., 0.])
                .unwrap(),
            -1.,
        )
        .unwrap();
    let seed = d.upload(&[5, 1, 2], &[0.; 10]).unwrap();
    let small = 2f64.powi(-128) as f32;
    for channel in 0..2 {
        let mut terminal = [0.; 10];
        for (b, value) in [2f32.powi(124), 0.25, small, -0.25, -2f32.powi(124)]
            .into_iter()
            .enumerate()
        {
            terminal[2 * b + channel] = value;
        }
        let g = f
            .backward(&seed, &d.upload(&[5, 2], &terminal).unwrap())
            .unwrap();
        let rho = st_kernel_contracts::causal_wave::MAX_DECAY;
        let coefficient = if channel == 0 {
            f64::from(rho * 0.25)
        } else {
            f64::from(rho * 0.5) * f64::from(std::f32::consts::PI)
        };
        let expected = (coefficient * f64::from(small)) as f32;
        let actual = read(if channel == 0 {
            g.raw_decay()
        } else {
            g.raw_phase()
        })[0];
        assert_eq!(
            actual.to_bits(),
            expected.to_bits(),
            "channel={channel}: {actual} != {expected}"
        );
    }
}

#[test]
fn time_partials_survive_later_batch_cancellation() {
    let Some(d) = device() else { return };
    let large = 2f32.powi(124);
    let raw = d.upload(&[1], &[0.]).unwrap();
    let f = d
        .upload(&[2, 2, 2], &[large, 0., 0., 0., large, 0., 0., 0.])
        .unwrap()
        .causal_zspace_wave(
            &raw,
            &raw,
            &d.upload(&[2, 2], &[1., 0., 0., 0.]).unwrap(),
            -1.,
        )
        .unwrap();
    let g = f
        .backward(
            &d.upload(&[2, 2, 2], &[0.; 8]).unwrap(),
            &d.upload(&[2, 2], &[0., 1., 0., -1.]).unwrap(),
        )
        .unwrap();
    let rho = f64::from(st_kernel_contracts::causal_wave::MAX_DECAY * 0.5);
    let expected = (rho * rho * f64::from(std::f32::consts::PI)) as f32;
    let actual = read(g.raw_phase())[0];
    assert_eq!(
        actual.to_bits(),
        expected.to_bits(),
        "{actual} != {expected}"
    );
}

#[test]
fn dynamic_range_batch_cancellation_preserves_small_parameter_gradients() {
    let Some(device) = device() else { return };
    let raw = device.upload(&[1], &[0.]).unwrap();
    let drive = device.upload(&[3, 1, 2], &[0.; 6]).unwrap();
    let initial = device.upload(&[3, 2], &[1., 0., 1., 0., 1., 0.]).unwrap();
    let seed = device.upload(&[3, 1, 2], &[0.; 6]).unwrap();
    let forward = drive.causal_zspace_wave(&raw, &raw, &initial, -1.).unwrap();
    let permutations = [
        [0, 1, 2],
        [0, 2, 1],
        [1, 0, 2],
        [1, 2, 0],
        [2, 0, 1],
        [2, 1, 0],
    ];
    for large in [2f32.powi(24), 2f32.powi(48), 2f32.powi(96), 2f32.powi(124)] {
        for order in permutations {
            for channel in 0..2 {
                let values = [large, 1., -large];
                let mut terminal = [0.; 6];
                for (b, i) in order.iter().enumerate() {
                    terminal[2 * b + channel] = values[*i];
                }
                let g = forward
                    .backward(&seed, &device.upload(&[3, 2], &terminal).unwrap())
                    .unwrap();
                let expected = if channel == 0 {
                    st_kernel_contracts::causal_wave::MAX_DECAY * 0.25
                } else {
                    (f64::from(st_kernel_contracts::causal_wave::MAX_DECAY * 0.5)
                        * f64::from(std::f32::consts::PI)) as f32
                };
                let actual = read(if channel == 0 {
                    g.raw_decay()
                } else {
                    g.raw_phase()
                })[0];
                assert_eq!(
                    actual.to_bits(),
                    expected.to_bits(),
                    "large={large}, order={order:?}, channel={channel}: {actual} != {expected}"
                );
            }
        }
    }
}

#[test]
fn finite_batch_cancellation_can_recover_overflowed_parameter_partials() {
    let Some(device) = device() else { return };
    let raw = device.upload(&[1], &[0.]).unwrap();
    let drive = device.upload(&[2, 1, 2], &[0.; 4]).unwrap();
    let seed = device.upload(&[2, 1, 2], &[0.; 4]).unwrap();
    for channel in 0..2 {
        let x = if channel == 0 { 8. } else { 1. };
        let initial = device.upload(&[2, 2], &[x, 0., x, 0.]).unwrap();
        let forward = drive.causal_zspace_wave(&raw, &raw, &initial, -1.).unwrap();
        let mut terminal = [0.; 4];
        terminal[channel] = f32::MAX;
        terminal[2 + channel] = -f32::MAX;
        let g = forward
            .backward(&seed, &device.upload(&[2, 2], &terminal).unwrap())
            .unwrap();
        assert_eq!(read(g.raw_decay()), vec![0.]);
        assert_eq!(read(g.raw_phase()), vec![0.]);
        assert!(read(g.drive())
            .iter()
            .chain(&read(g.initial_state()))
            .all(|v| v.is_finite()));
        terminal[2 + channel] = f32::MAX;
        let g = forward
            .backward(&seed, &device.upload(&[2, 2], &terminal).unwrap())
            .unwrap();
        for t in [g.drive(), g.raw_decay(), g.raw_phase(), g.initial_state()] {
            assert!(matches!(
                t.snapshot().unwrap().read(),
                Err(TensorError::NonFinite)
            ));
        }
    }
}

#[test]
fn shaders_validate_without_a_device() {
    for template in [
        include_str!("../shaders/causal_wave.wgsl"),
        include_str!("../shaders/causal_wave_backward.wgsl"),
    ] {
        let s = source(template);
        let module =
            naga::front::wgsl::parse_str(&s).unwrap_or_else(|e| panic!("{}", e.emit_to_string(&s)));
        naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::empty(),
        )
        .validate(&module)
        .unwrap();
    }
}

#[test]
fn storage_uniform_and_grid_limits_are_checked_before_execution() {
    let spec = CausalWaveSpec::new([2, 7, 4], -1.).unwrap();
    assert_eq!(
        preflight_sizes(spec, &wgpu::Limits::default()).unwrap(),
        (74, 68)
    );
    for limits in [
        wgpu::Limits {
            max_storage_buffers_per_shader_stage: 7,
            ..Default::default()
        },
        wgpu::Limits {
            max_bindings_per_bind_group: 8,
            ..Default::default()
        },
        wgpu::Limits {
            max_uniform_buffers_per_shader_stage: 0,
            ..Default::default()
        },
        wgpu::Limits {
            max_uniform_buffer_binding_size: 63,
            ..Default::default()
        },
        wgpu::Limits {
            max_buffer_size: 128,
            ..Default::default()
        },
        wgpu::Limits {
            max_compute_workgroups_per_dimension: 0,
            ..Default::default()
        },
    ] {
        assert!(preflight_sizes(spec, &limits).is_err());
    }
    // Wide chart adjoints need 16 bytes/value, even when the packed f32
    // forward and gradient buffers fit in the same binding limit.
    let small_binding = wgpu::Limits {
        max_storage_buffer_binding_size: 1024,
        max_buffer_size: 1024,
        ..Default::default()
    };
    assert!(preflight_sizes(
        CausalWaveSpec::new([1, 64, 2], -1.).unwrap(),
        &small_binding
    )
    .is_err());
    // A one-step, larger batch used to fit. Its extended parameter partials
    // must be included in the same scratch binding preflight now.
    let short = CausalWaveSpec::new([32, 1, 2], -1.).unwrap();
    assert!(preflight_sizes(short, &small_binding).is_err());
    assert!(preflight_sizes(
        short,
        &wgpu::Limits {
            max_storage_buffer_binding_size: 2592,
            max_buffer_size: 2592,
            ..Default::default()
        }
    )
    .is_ok());
}

fn device() -> Option<TensorDevice> {
    if std::env::var("SPIRALTORCH_RUN_WGPU_RUNTIME_TESTS").as_deref() != Ok("1") {
        return None;
    }
    let (runtime, _) = runtime::ensure_default_runtime_blocking("causal_wave.tests").unwrap();
    Some(TensorDevice::new(runtime).unwrap())
}
fn read(t: &ResidentTensor) -> Vec<f32> {
    t.snapshot().unwrap().read().unwrap()
}

// Removing a tail from a single-group pass omits it entirely. With 257
// visits only the last invocation is lost. Duplicates must also fail.
fn corrupt_pass(which: usize, duplicate: bool) -> impl FnMut(&mut wgpu::ComputePass<'_>, [u32; 2]) {
    let mut next = 0;
    move |pass, [x, y]| {
        assert_eq!(y, 1);
        if next != which {
            issue(pass, [x, y]);
        } else if duplicate {
            issue(pass, [x, y]);
            issue(pass, [x, y]);
        } else if x > 1 {
            issue(pass, [x - 1, y]);
        }
        next += 1;
    }
}

#[test]
fn wave_pass_coverage_rejects_incomplete_zero_results_and_isolates_pullbacks() {
    let Some(device) = device() else { return };
    let invalid = |tensor: &ResidentTensor| {
        assert!(matches!(
            tensor.snapshot().unwrap().read(),
            Err(TensorError::NonFinite)
        ));
    };
    let rejected = |g: &ResidentCausalWaveVjp| {
        for t in [g.drive(), g.initial_state(), g.raw_decay(), g.raw_phase()] {
            invalid(t);
        }
    };
    for shape in [[1, 4, 2], [257, 1, 2], [1, 1, 514]] {
        let [batch, steps, cols] = shape;
        let x = device
            .upload(&shape, &vec![0.; batch * steps * cols])
            .unwrap();
        let state = device
            .upload(&[batch, cols], &vec![0.; batch * cols])
            .unwrap();
        let coeff = device.upload(&[cols / 2], &vec![0.; cols / 2]).unwrap();
        let valid = x.causal_zspace_wave(&coeff, &coeff, &state, -1.).unwrap();
        for duplicate in [false, true] {
            for stage in 0..2 {
                let bad = x
                    .wave_with_dispatch(&coeff, &coeff, &state, -1., corrupt_pass(stage, duplicate))
                    .unwrap();
                invalid(bad.features());
                invalid(bad.final_state());
                rejected(&bad.backward(&x, &state).unwrap());
            }
            for stage in 0..3 {
                rejected(
                    &valid
                        .backward_with_dispatch(&x, &state, corrupt_pass(stage, duplicate))
                        .unwrap(),
                );
            }
        }
        let huge = device.upload(&[1], &[f32::MAX]).unwrap();
        let failed = huge.mul(&huge).unwrap();
        let poisoned = device.guard_together(&[&x, &state, &failed]).unwrap();
        rejected(&valid.backward(&poisoned[0], &state).unwrap());
        rejected(&valid.backward(&x, &poisoned[1]).unwrap());
        let clean = valid.backward(&x, &state).unwrap();
        for t in [
            valid.features(),
            valid.final_state(),
            clean.drive(),
            clean.initial_state(),
            clean.raw_decay(),
            clean.raw_phase(),
        ] {
            assert_eq!(read(t), vec![0.; t.layout().len()]);
        }
    }
}

fn close(a: &[f32], b: &[f32]) {
    assert_eq!(a.len(), b.len());
    for (&a, &b) in a.iter().zip(b) {
        assert!(
            a.is_finite() && (a - b).abs() <= 3e-6 + 8e-5 * b.abs(),
            "{a} != {b}"
        );
    }
}

#[test]
fn native_values_and_four_vjps_match_shared_contract_with_strided_views() {
    let Some(device) = device() else { return };
    for shape in [[1, 1, 2], [2, 3, 4], [2, 7, 6], [1, 31, 8]] {
        let [batch, steps, cols] = shape;
        let n = batch * steps * cols;
        let x: Vec<_> = (0..n).map(|i| ((i * 7 % 29) as f32 - 14.) * 0.04).collect();
        let raw: Vec<_> = (0..cols / 2).map(|i| i as f32 * 0.2 - 0.5).collect();
        let phase: Vec<_> = (0..cols / 2).map(|i| i as f32 * 0.3 - 0.2).collect();
        let initial = vec![0.1; batch * cols];
        let seed = vec![0.2; n];
        let end = vec![-0.1; batch * cols];
        let spec = CausalWaveSpec::new(shape, -0.75).unwrap();
        let cpu = CausalWaveForward::new(spec, &x, &raw, &phase, &initial).unwrap();
        let reference = cpu.backward(&seed, &end).unwrap();
        let mut strided = vec![0.; n];
        for b in 0..batch {
            for t in 0..steps {
                for c in 0..cols {
                    strided[(b * cols + c) * steps + t] = x[(b * steps + t) * cols + c];
                }
            }
        }
        let input = device
            .upload(&[batch, cols, steps], &strided)
            .unwrap()
            .permute(&[0, 2, 1])
            .unwrap();
        let decay = device.upload(&[cols / 2], &raw).unwrap();
        let phase = device.upload(&[cols / 2], &phase).unwrap();
        let state = device.upload(&[batch, cols], &initial).unwrap();
        let output = input
            .causal_zspace_wave(&decay, &phase, &state, -0.75)
            .unwrap();
        close(&read(output.features()), cpu.features());
        close(&read(output.final_state()), cpu.final_state());
        let cot = device.upload(&shape, &seed).unwrap();
        let terminal = device.upload(&[batch, cols], &end).unwrap();
        let g = output.backward(&cot, &terminal).unwrap();
        for (tensor, expected) in [
            (g.drive(), &reference.drive),
            (g.raw_decay(), &reference.raw_decay),
            (g.raw_phase(), &reference.raw_phase),
            (g.initial_state(), &reference.initial_state),
        ] {
            close(&read(tensor), expected);
        }
        let frozen = read(g.drive());
        let huge = device.upload(&[1], &[f32::MAX]).unwrap();
        let invalid = huge.mul(&huge).unwrap();
        let bad = device.guard_together(&[&cot, &invalid]).unwrap().remove(0);
        let failed = output.backward(&bad, &terminal).unwrap();
        for tensor in [
            failed.drive(),
            failed.raw_decay(),
            failed.raw_phase(),
            failed.initial_state(),
        ] {
            assert!(matches!(
                tensor.snapshot().unwrap().read(),
                Err(TensorError::NonFinite)
            ));
        }
        assert_eq!(read(g.drive()), frozen);
        let fresh = output.backward(&cot, &terminal).unwrap();
        close(&read(fresh.drive()), &frozen);
        let other = device.upload(&shape, &vec![0.7; n]).unwrap();
        let changed = other
            .causal_zspace_wave(&decay, &phase, &state, -0.75)
            .unwrap();
        assert_ne!(read(changed.features()), read(output.features()));
        close(&read(output.features()), cpu.features());
    }
}

#[test]
fn every_forward_operand_guard_and_late_batch_reduction_failure_propagate() {
    let Some(device) = device() else { return };
    let values = [
        device.upload(&[1, 2, 2], &[0.2; 4]).unwrap(),
        device.upload(&[1], &[0.]).unwrap(),
        device.upload(&[1], &[0.]).unwrap(),
        device.upload(&[1, 2], &[0.; 2]).unwrap(),
    ];
    let huge = device.upload(&[1], &[f32::MAX]).unwrap();
    let failed = huge.mul(&huge).unwrap();
    for slot in 0..4 {
        let mut inputs = values.clone();
        inputs[slot] = device
            .guard_together(&[&inputs[slot], &failed])
            .unwrap()
            .remove(0);
        let f = inputs[0]
            .causal_zspace_wave(&inputs[1], &inputs[2], &inputs[3], -1.)
            .unwrap();
        for tensor in [f.features(), f.final_state()] {
            assert!(matches!(
                tensor.snapshot().unwrap().read(),
                Err(TensorError::NonFinite)
            ));
        }
    }
    for batch in [1, 16] {
        let x = device.upload(&[batch, 1, 2], &vec![0.; batch * 2]).unwrap();
        let init = device.upload(&[batch, 2], &[1., 0.].repeat(batch)).unwrap();
        let f = x
            .causal_zspace_wave(&values[1], &values[2], &init, -1.)
            .unwrap();
        let cot = device.upload(&[batch, 1, 2], &vec![0.; batch * 2]).unwrap();
        let end = device
            .upload(&[batch, 2], &[1e38, 0.].repeat(batch))
            .unwrap();
        let g = f.backward(&cot, &end).unwrap();
        for t in [g.drive(), g.raw_decay(), g.raw_phase(), g.initial_state()] {
            let r = t.snapshot().unwrap().read();
            if batch == 1 {
                assert!(r.is_ok());
            } else {
                assert!(matches!(r, Err(TensorError::NonFinite)));
            }
        }
    }
}
