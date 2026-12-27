use super::*;
use crate::resident_tensor::pass_coverage::probe;
use st_kernel_contracts::attention::{attention_vjp_reference, AttentionGradients};

mod guard_trace;

thread_local! {
    static SUBMISSIONS: std::cell::Cell<(usize, usize)> = const { std::cell::Cell::new((0, 0)) };
}

pub(super) fn record_submission(buffers: usize) {
    let (calls, commands) = SUBMISSIONS.get();
    SUBMISSIONS.set((calls + 1, commands + buffers));
}

fn check_submission(expected: usize) {
    assert_eq!(SUBMISSIONS.take(), (1, expected));
}

fn device() -> Option<TensorDevice> {
    if std::env::var("SPIRALTORCH_RUN_WGPU_RUNTIME_TESTS").as_deref() != Ok("1") {
        return None;
    }
    let (runtime, _) =
        runtime::ensure_default_runtime_blocking("tensor.attention.vjp.tests").unwrap();
    assert_ne!(runtime.adapter_info().device_type, wgpu::DeviceType::Cpu);
    eprintln!(
        "resident attention VJP adapter: {:?}",
        runtime.adapter_info()
    );
    Some(TensorDevice::new(runtime).unwrap())
}

fn read(value: &ResidentTensor) -> Vec<f32> {
    value.snapshot().unwrap().read().unwrap()
}

fn close(actual: &[f32], expected: &[f32]) {
    assert_eq!(actual.len(), expected.len());
    for (index, (&a, &e)) in actual.iter().zip(expected).enumerate() {
        assert!(
            a.is_finite()
                && e.is_finite()
                && (f64::from(a) - f64::from(e)).abs() <= 3e-6 + 5e-5 * f64::from(e).abs(),
            "[{index}] {a} != {e}"
        );
    }
}

fn compare(actual: &ResidentAttentionGradients, expected: &AttentionGradients) {
    close(&read(&actual.query), &expected.query);
    close(&read(&actual.key), &expected.key);
    close(&read(&actual.value), &expected.value);
    for (a, e) in [
        (&actual.z_bias, &expected.z_bias),
        (&actual.pair_bias, &expected.pair_bias),
    ] {
        assert_eq!(a.is_some(), e.is_some());
        if let (Some(a), Some(e)) = (a, e) {
            close(&read(a), e);
        }
    }
}

fn data(len: usize, phase: f32) -> Vec<f32> {
    (0..len)
        .map(|i| (i as f32 * 0.17 + phase).sin() * 0.5)
        .collect()
}

#[test]
fn normalized_pullbacks_preserve_value_and_score_shift_directions() {
    let Some(device) = device() else { return };
    let mut passed = true;
    for count in [8, 16, 32, 64, 257] {
        let q = device.upload(&[1, 1, 1, 1], &[1.0]).unwrap();
        let k = device
            .upload(
                &[1, 1, count, 1],
                &(0..count).map(|i| i as f32 / 32.0).collect::<Vec<_>>(),
            )
            .unwrap();
        let v = device
            .upload(
                &[1, 1, count, 1],
                &(0..count).map(|i| i as f32 / 8.0).collect::<Vec<_>>(),
            )
            .unwrap();
        let pair = device.upload(&[1, 1, 1, count], &vec![0.0; count]).unwrap();
        let gradients = q
            .scaled_dot_attention_vjp(&k, &v, &q, 1.0, AttentionMask::None, None, Some(&pair))
            .unwrap();
        for (name, data, expected) in [
            ("value", read(&gradients.value), 1.0),
            ("key", read(&gradients.key), 0.0),
            ("pair", read(gradients.pair_bias.as_ref().unwrap()), 0.0),
        ] {
            let sum: f64 = data.iter().map(|&v| f64::from(v)).sum();
            // Allow final f32 narrowing, but not a biased normalization before it.
            let rounding: f64 = data
                .iter()
                .map(|v| f64::from(v.abs().next_up()) - f64::from(v.abs()))
                .sum();
            let bound = rounding + 2e-12;
            eprintln!("K={count} {name}: sum={sum:e}, expected={expected:e}, bound={bound:e}");
            passed &= (sum - expected).abs() <= bound;
        }
    }
    assert!(
        passed,
        "normalization residual exceeds final-narrowing budget"
    );
}

#[test]
fn normalization_keeps_the_aggregate_of_tiny_denominator_weights() {
    let Some(device) = device() else { return };
    for count in [9, 17, 33] {
        let q = device.upload(&[1, 1, 1, 1], &[0.]).unwrap();
        let k = device
            .upload(&[1, 1, count, 1], &vec![2f32.powi(127); count])
            .unwrap();
        let mut values = vec![1.; count];
        values[0] = 0.;
        let v = device.upload(&[1, 1, count, 1], &values).unwrap();
        let mut bias = vec![-85.; count];
        bias[0] = 0.;
        let p = device.upload(&[1, 1, 1, count], &bias).unwrap();
        let u = device.upload(&[1, 1, 1, 1], &[2f32.powi(120)]).unwrap();
        let g = q
            .scaled_dot_attention_vjp(&k, &v, &u, 1., AttentionMask::None, None, Some(&p))
            .unwrap();
        // Inspect the actual packed scratch tail without subtracting near-one
        // host floats. The power-of-two upstream recovers the shader weight;
        // its normalization correction is far below one output f32 ULP.
        let stats = g
            .query
            .view(
                NdLayout::contiguous(&[14])
                    .unwrap()
                    .narrow(0, 1, 4)
                    .unwrap(),
            )
            .unwrap();
        let sum = read(&stats);
        assert_eq!(sum[0], 0.5);
        assert_eq!(sum[2].to_bits(), 1);
        let tail = 2. * (f64::from(sum[1]) + f64::from(sum[3]));
        let weight = f64::from(read(&g.value)[1]) * 2f64.powi(-120);
        assert!(weight.is_finite() && weight > 0.0);
        assert_eq!(tail, (count - 1) as f64 * weight);
    }
}

#[test]
fn packed_stats_keep_integer_metadata_in_word_storage() {
    let module = naga::front::wgsl::parse_str(&shader_source()).unwrap();
    let output = module
        .global_variables
        .iter()
        .map(|(_, v)| v)
        .find(|v| {
            v.binding
                .as_ref()
                .is_some_and(|b| b.group == 0 && b.binding == 6)
        })
        .unwrap();
    let naga::TypeInner::Array { base, stride, .. } = module.types[output.ty].inner else {
        panic!("packed gradients and statistics must be an array");
    };
    assert_eq!(stride, 4);
    assert!(
        matches!(
            module.types[base].inner,
            naga::TypeInner::Scalar(naga::Scalar {
                kind: naga::ScalarKind::Uint,
                width: 4
            })
        ),
        "signed exponents and key indices must never pass through float storage"
    );
}

#[test]
fn shader_abi_and_workgroup_storage_validate_without_an_adapter() {
    let source = shader_source();
    let module = naga::front::wgsl::parse_str(&source)
        .unwrap_or_else(|e| panic!("{}", e.emit_to_string(&source)));
    naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        naga::valid::Capabilities::empty(),
    )
    .validate(&module)
    .unwrap_or_else(|e| panic!("{}", e.emit_to_string(&source)));
    assert_eq!(std::mem::size_of::<VjpParams>(), 256);
    let ty = module
        .types
        .iter()
        .find(|(_, ty)| ty.name.as_deref() == Some("VjpParams"))
        .unwrap()
        .1;
    let naga::TypeInner::Struct { members, span } = &ty.inner else {
        panic!("uniform struct")
    };
    assert_eq!(*span, 256);
    for (name, offset) in [
        ("groups_x", std::mem::offset_of!(VjpParams, groups_x)),
        ("row_base", std::mem::offset_of!(VjpParams, row_base)),
        ("query", std::mem::offset_of!(VjpParams, query)),
        ("upstream", std::mem::offset_of!(VjpParams, upstream)),
    ] {
        assert_eq!(
            members
                .iter()
                .find(|m| m.name.as_deref() == Some(name))
                .unwrap()
                .offset as usize,
            offset
        );
    }
    let mut layouter = naga::proc::Layouter::default();
    layouter.update(module.to_ctx()).unwrap();
    let storage: u32 = module
        .global_variables
        .iter()
        .filter(|(_, v)| v.space == naga::AddressSpace::WorkGroup)
        .map(|(_, v)| layouter[v.ty].size.next_multiple_of(16))
        .sum();
    assert!(
        storage <= VJP_WORKGROUP_BYTES,
        "{storage} exceeds preflight bound"
    );
    assert_eq!(module.entry_points.len(), 3);
}

#[test]
fn complete_allocation_and_both_grids_are_preflighted() {
    let qs = [1, 1, 2, 3];
    let ks = [1, 1, 7, 3];
    let spec = AttentionSpec::new(&qs, &ks, &ks, 1., AttentionMask::None).unwrap();
    let mut limits = wgpu::Limits::default();
    let packed = PackedLayout::new(spec, true, true, &limits).unwrap();
    assert_eq!(packed.total, 28 + 6 + 21 + 21 + 7 + 14);
    assert_eq!(packed.offsets, [28, 34, 55, 76, 83]);
    limits.max_storage_buffer_binding_size = (packed.total * 4 - 1) as u32;
    assert!(validate_vjp_limits(spec, true, true, &limits).is_err());
    limits.max_storage_buffer_binding_size += 1;
    assert!(validate_vjp_limits(spec, true, true, &limits).is_ok());
    limits.max_compute_workgroups_per_dimension = 2;
    assert!(validate_vjp_limits(spec, false, false, &limits).is_err());
    limits.max_compute_workgroups_per_dimension = 3;
    assert_eq!(
        PackedLayout::new(spec, false, false, &limits)
            .unwrap()
            .key_grid,
        [3, 3]
    );
    for bad in [
        wgpu::Limits {
            max_storage_buffers_per_shader_stage: 7,
            ..Default::default()
        },
        wgpu::Limits {
            max_bindings_per_bind_group: 8,
            ..Default::default()
        },
        wgpu::Limits {
            max_uniform_buffer_binding_size: 255,
            ..Default::default()
        },
        wgpu::Limits {
            max_compute_workgroup_storage_size: VJP_WORKGROUP_BYTES - 1,
            ..Default::default()
        },
        wgpu::Limits {
            max_compute_invocations_per_workgroup: 63,
            ..Default::default()
        },
    ] {
        assert!(validate_vjp_limits(spec, false, false, &bad).is_err());
    }
}

#[test]
fn observed_metal_projection_never_issues_one_128_row_sweep() {
    let shape = [1, 1, 128, 4];
    let spec = AttentionSpec::new(&shape, &shape, &shape, 0.25, AttentionMask::None).unwrap();
    let phases = command_phases(wgpu::Backend::Metal, spec);
    let commands = phases.commands([[128, 1]; 3]).collect::<Vec<_>>();
    assert_eq!(commands.len(), 24);
    for stage in 0..3 {
        for (i, c) in commands[stage * 8..][..8].iter().enumerate() {
            assert_eq!(c.indices, [stage]);
            assert_eq!(c.row_base, 16 * i as u32);
            assert_eq!(c.grids[stage], [16, 1]);
        }
    }
}

#[test]
fn metal_vjps_split_ordered_phases_and_preserve_every_sweep() {
    use wgpu::Backend::{BrowserWebGpu, Metal, Vulkan};
    for (contexts, queries, keys, backend, stripes) in [
        (1, 128, 128, Metal, 8),
        (1, 127, 129, Metal, 8),
        (2, 64, 128, Metal, 8),
        (2, 128, 64, Metal, 8),
        (1, 32, 64, Metal, 1),
        (1, 32, 65, Metal, 2),
        (1, 0, 128, Metal, 1),
        (1, 128, 128, Vulkan, 1),
        (1, 128, 128, BrowserWebGpu, 1),
    ] {
        let q = [1, contexts, queries, 4];
        let kv = [1, contexts, keys, 4];
        let spec = AttentionSpec::new(&q, &kv, &kv, 0.25, AttentionMask::None).unwrap();
        let phases = command_phases(backend, spec);
        let expected = if stripes == 1 { ONE_BUFFER } else { PER_PHASE };
        assert_eq!(phases.stages, expected.stages);
        assert_eq!(phases.stripes, stripes);
        assert_eq!(phases.stages.concat(), [0, 1, 2]);
        let sweeps = phases
            .stages
            .iter()
            .map(|ids| ids.iter().map(|&i| [2, 1, 1][i]).sum::<usize>())
            .collect::<Vec<_>>();
        assert_eq!(sweeps.iter().sum::<usize>(), 4);
        assert_eq!(
            sweeps.into_iter().max(),
            Some(if stripes == 1 { 4 } else { 2 })
        );
    }
}

#[test]
fn issuing_padded_and_asymmetric_grids_visits_absolute_rows_once_in_order() {
    let limits = wgpu::Limits {
        max_compute_workgroups_per_dimension: 17,
        ..wgpu::Limits::default()
    };
    for (queries, keys) in [(0, 3), (33, 5), (15, 98), (127, 129), (9, 2), (289, 288)] {
        let q = [1, 1, queries, 4];
        let kv = [1, 1, keys, 4];
        let spec = AttentionSpec::new(&q, &kv, &kv, 0.25, AttentionMask::None).unwrap();
        let packed = PackedLayout::new(spec, true, true, &limits).unwrap();
        let grids = [packed.query_grid, packed.query_grid, packed.key_grid];
        let pitch = packed.groups_x();
        let rows = [queries as u32, queries as u32, keys as u32];
        for plan in [
            ONE_BUFFER,
            PER_PHASE,
            STRIPED,
            command_phases(wgpu::Backend::Metal, spec),
        ] {
            let mut visits = Vec::new();
            for c in plan.commands(grids) {
                for &stage in c.indices {
                    let [x, y] = c.grids[stage];
                    for j in 0..y {
                        for i in 0..x {
                            let row = c.row_base + j * pitch + i;
                            if row < rows[stage] {
                                visits.push((stage, row));
                            }
                        }
                    }
                }
            }
            let expected = rows
                .into_iter()
                .enumerate()
                .flat_map(|(stage, n)| (0..n).map(move |row| (stage, row)));
            assert!(visits.into_iter().eq(expected), "{queries} x {keys}");
        }
    }
}

#[test]
fn vjp_phase_boundaries_preserve_bits_and_reject_missing_work() {
    let Some(device) = device() else { return };
    let x = device.upload(&[1, 2, 3, 1], &data(6, 0.3)).unwrap();
    let u = device.upload(&[1, 2, 3, 1], &data(6, -0.6)).unwrap();
    let z = device.upload(&[1, 2, 3], &[0.; 6]).unwrap();
    let pair = device.upload(&[1, 2, 3, 3], &[0.; 18]).unwrap();
    let run =
        |groups: PhaseGroups, omit: Option<usize>, repeat: Option<usize>, skip_query_row: bool| {
            x.vjp_with_dispatch::<ResidentAttentionQkvGradients>(
                &x,
                &x,
                &u,
                0.25,
                AttentionMask::None,
                Some(&z),
                Some(&pair),
                |_, _| groups,
                |index, pass, grid, start| {
                    if Some(index) != omit && !(skip_query_row && index == 1 && start == 2) {
                        coverage::issue(pass, grid);
                    }
                    if Some(index) == repeat && start == 2 {
                        coverage::issue(pass, [1, 1]);
                    }
                },
            )
            .unwrap()
        };
    let bits = |g: &ResidentTensor| read(g).into_iter().map(f32::to_bits).collect::<Vec<_>>();
    let all = |groups| {
        let out = run(groups, None, None, false);
        [
            bits(&out.qkv),
            bits(&out.z_bias.unwrap()),
            bits(&out.pair_bias.unwrap()),
        ]
    };
    let baseline = all(ONE_BUFFER);
    for field in &baseline {
        assert!(field.iter().any(|&v| f32::from_bits(v) != 0.));
    }
    assert_eq!(all(PER_PHASE), baseline);
    assert_eq!(all(STRIPED), baseline);
    for stage in 0..3 {
        for groups in [PER_PHASE, STRIPED] {
            let (output, guard) = probe::one(|| run(groups, Some(stage), None, false));
            guard_trace::check_omission(&output.qkv, &guard, stage);
        }
        let (output, guard) = probe::one(|| run(STRIPED, None, Some(stage), false));
        guard_trace::check_striped_rejection(&output.qkv, &guard, 1, 0);
    }
    // Drop just Q row 2. Later Q and all K/V rows must still complete.
    let (output, guard) = probe::one(|| run(STRIPED, None, None, true));
    guard_trace::check_striped_rejection(&output.qkv, &guard, 0, 1 << 2);
}

#[test]
fn projection_moves_statistics_behind_qkv_without_moving_biases_or_growing_storage() {
    let limits = wgpu::Limits::default();
    for shape in [[2, 3, 5, 7], [1, 2, 128, 4], [0, 3, 5, 7], [2, 0, 5, 7]] {
        let [batch, heads, sequence, dim] = shape;
        let spec = AttentionSpec::new(&shape, &shape, &shape, 1., AttentionMask::None).unwrap();
        let packed = PackedLayout::new(spec, true, true, &limits).unwrap();
        let (output, writes) = packed.projection(spec).unwrap();
        let width = heads * dim;
        let rows = batch * heads * sequence;
        assert_eq!(output, [batch, sequence, 3 * width]);
        assert_eq!(writes.qkv, [0, width, 2 * width]);
        assert_eq!(writes.stats, 3 * dim * rows);
        assert_eq!(writes.stats + 14 * rows, packed.offsets[3]);
        assert_eq!(packed.offsets[3] + rows, packed.offsets[4]);
        assert_eq!(packed.offsets[4] + rows * sequence, packed.total);
    }
    let q = [1, 2, 3, 4];
    let k = [1, 2, 5, 4];
    let spec = AttentionSpec::new(&q, &k, &k, 1., AttentionMask::None).unwrap();
    let packed = PackedLayout::new(spec, false, false, &limits).unwrap();
    assert!(packed.projection(spec).is_err());
}

#[test]
fn narrow_projection_oracle_rejects_all_zero_agreement() {
    for (mask, z, pair) in [
        (AttentionMask::None, false, false),
        (AttentionMask::None, true, false),
        (AttentionMask::None, false, true),
        (AttentionMask::Causal { query_offset: 0 }, true, true),
    ] {
        let expected = narrow_projection_reference(mask, z, pair);
        let (tokens, tail) = expected.qkv.as_chunks::<12>();
        assert!(tail.is_empty());
        assert_eq!(tokens.len(), 128);
        for (bias, size) in [
            (expected.z, z.then_some(128)),
            (expected.pair, pair.then_some(128 * 128)),
        ] {
            assert_eq!(bias.as_ref().map(Vec::len), size);
            if let Some(bias) = bias {
                assert!(bias.iter().any(|v| v.abs() > 1e-4));
            }
        }
        for field in 0..3 {
            assert!(tokens.iter().any(|qkv| {
                qkv[4 * field..4 * (field + 1)]
                    .iter()
                    .any(|v| v.abs() > 1e-4)
            }));
        }
    }
}

struct NarrowReference {
    qkv: Vec<f32>,
    z: Option<Vec<f32>>,
    pair: Option<Vec<f32>>,
}

// For the 8-lane case direct and joined both use the same Metal command
// grouping. Compare their existing bits to an independent host calculation.
fn narrow_projection_reference(mask: AttentionMask, z: bool, pair: bool) -> NarrowReference {
    let shape = [1, 1, 128, 4];
    let spec = AttentionSpec::new(&shape, &shape, &shape, 0.25, mask).unwrap();
    let packed = data(128 * 12, 0.1);
    let (tokens, tail) = packed.as_chunks::<12>();
    assert!(tail.is_empty());
    assert_eq!(tokens.len(), 128);
    let [q, k, v] = [0, 4, 8].map(|start| {
        tokens
            .iter()
            .flat_map(|row| row[start..start + 4].iter().copied())
            .collect::<Vec<_>>()
    });
    let grad = attention_vjp_reference(
        spec,
        &q,
        &k,
        &v,
        z.then(|| data(128, -0.4)).as_deref(),
        pair.then(|| data(128 * 128, 0.6)).as_deref(),
        &data(128 * 4, 0.9),
    )
    .unwrap();
    let mut expected = Vec::with_capacity(packed.len());
    for token in 0..128 {
        for field in [&grad.query, &grad.key, &grad.value] {
            expected.extend_from_slice(&field[4 * token..4 * (token + 1)]);
        }
    }
    NarrowReference {
        qkv: expected,
        z: grad.z_bias,
        pair: grad.pair_bias,
    }
}

#[test]
fn projection_matches_separate_pullback_and_concatenation_bit_for_bit() {
    let Some(device) = device() else { return };
    let backend = device.runtime().adapter_info().backend;
    #[cfg(target_os = "macos")]
    assert_eq!(backend, wgpu::Backend::Metal);
    SUBMISSIONS.set((0, 0));
    for (b, h, n, d) in [(2, 3, 5, 7), (1, 2, 3, 65), (1, 1, 128, 4)] {
        let narrow = (b, h, n, d) == (1, 1, 128, 4);
        let commands = if narrow && backend == wgpu::Backend::Metal {
            24
        } else {
            1
        };
        let input = device
            .upload(&[b, n, 3, h, d], &data(b * n * 3 * h * d, 0.1))
            .unwrap();
        let head = |i| input.select(2, i).unwrap().permute(&[0, 2, 1, 3]).unwrap();
        let [q, k, v] = [0, 1, 2].map(head);
        let u = device
            .upload(&[b, n, h, d], &data(b * n * h * d, 0.9))
            .unwrap()
            .permute(&[0, 2, 1, 3])
            .unwrap();
        let z = device
            .upload(&[n], &data(n, -0.4))
            .unwrap()
            .broadcast_to(&[b, h, n])
            .unwrap();
        let pair = device
            .upload(&[n, n], &data(n * n, 0.6))
            .unwrap()
            .broadcast_to(&[b, h, n, n])
            .unwrap();
        for (mask, z, pair) in [
            (AttentionMask::None, None, None),
            (AttentionMask::None, Some(&z), None),
            (AttentionMask::None, None, Some(&pair)),
            (
                AttentionMask::Causal { query_offset: 0 },
                Some(&z),
                Some(&pair),
            ),
        ] {
            let (direct, guard) = probe::one(|| {
                q.scaled_dot_attention_qkv_vjp(&k, &v, &u, 0.25, mask, z, pair)
                    .unwrap()
            });
            check_submission(commands);
            let split = q
                .scaled_dot_attention_vjp(&k, &v, &u, 0.25, mask, z, pair)
                .unwrap();
            check_submission(commands);
            let [dq, dk, dv] =
                [&split.query, &split.key, &split.value].map(|g| g.permute(&[0, 2, 1, 3]).unwrap());
            let joined = ResidentTensor::concatenate(&[&dq, &dk, &dv], 2).unwrap();
            assert_eq!(direct.qkv.layout().shape(), [b, n, 3 * h * d]);
            assert_eq!(direct.qkv.layout().offset(), 0);
            assert!(direct
                .qkv
                .contiguous()
                .unwrap()
                .shares_storage_with(&direct.qkv));
            let bits = |role: &str, t: &ResidentTensor| {
                let result = if role == "direct.qkv" {
                    guard_trace::observe(t, &guard, b * h * n, z.is_some(), pair.is_some())
                } else {
                    t.snapshot().and_then(TensorReadback::read)
                };
                result
                    .unwrap_or_else(|err| {
                        panic!(
                            "{role}: b={b} h={h} n={n} d={d} mask={mask:?} z={} pair={}: {err:?}",
                            z.is_some(),
                            pair.is_some()
                        )
                    })
                    .into_iter()
                    .map(f32::to_bits)
                    .collect::<Vec<_>>()
            };
            let actual = bits("direct.qkv", &direct.qkv);
            assert_eq!(actual, bits("joined", &joined));
            let reference =
                narrow.then(|| narrow_projection_reference(mask, z.is_some(), pair.is_some()));
            let compare_bits = |a: &[u32], e: &[f32]| {
                close(
                    &a.iter().copied().map(f32::from_bits).collect::<Vec<_>>(),
                    e,
                );
            };
            if let Some(expected) = &reference {
                compare_bits(&actual, &expected.qkv);
                if z.is_some() && pair.is_some() {
                    // Same boundary without a diagnostic guard or extra source usage.
                    let ordinary = q
                        .scaled_dot_attention_qkv_vjp(&k, &v, &u, 0.25, mask, z, pair)
                        .unwrap();
                    check_submission(commands);
                    assert_eq!(bits("ordinary.qkv", &ordinary.qkv), actual);
                    for (left, right) in [
                        (&ordinary.z_bias, &expected.z),
                        (&ordinary.pair_bias, &expected.pair),
                    ] {
                        close(&read(left.as_ref().unwrap()), right.as_ref().unwrap());
                    }
                }
            }
            for (left, actual, right, expected, host) in [
                (
                    "direct.z",
                    direct.z_bias,
                    "split.z",
                    split.z_bias,
                    reference.as_ref().map(|r| &r.z),
                ),
                (
                    "direct.pair",
                    direct.pair_bias,
                    "split.pair",
                    split.pair_bias,
                    reference.as_ref().map(|r| &r.pair),
                ),
            ] {
                let observed = actual.as_ref().map(|t| bits(left, t));
                assert_eq!(observed, expected.as_ref().map(|t| bits(right, t)));
                if let Some(bias) = host {
                    assert_eq!(observed.is_some(), bias.is_some());
                    if let (Some(a), Some(e)) = (&observed, bias) {
                        compare_bits(a, e);
                    }
                }
                if let Some(t) = actual {
                    assert!(direct.qkv.shares_storage_with(&t));
                }
            }
        }
    }
}

#[test]
fn direct_qkv_and_both_biases_inherit_incomplete_pullback_stages() {
    let Some(device) = device() else { return };
    let x = device.upload(&[1, 2, 3, 1], &[0.; 6]).unwrap();
    let z = device.upload(&[1, 2, 3], &[0.; 6]).unwrap();
    let p = device.upload(&[1, 2, 3, 3], &[0.; 18]).unwrap();
    for omitted in 0..3 {
        let (out, guard) = probe::one(|| {
            x.vjp_with_dispatch::<ResidentAttentionQkvGradients>(
                &x,
                &x,
                &x,
                1.,
                AttentionMask::None,
                Some(&z),
                Some(&p),
                command_phases,
                |index, pass, grid, _| {
                    if index != omitted {
                        coverage::issue(pass, grid);
                    }
                },
            )
            .unwrap()
        });
        guard_trace::check_omission(&out.qkv, &guard, omitted);
        for t in [&out.qkv, &out.z_bias.unwrap(), &out.pair_bias.unwrap()] {
            assert!(matches!(
                t.snapshot().unwrap().read(),
                Err(TensorError::NonFinite)
            ));
        }
    }
}

#[test]
fn gradients_match_shared_reference_for_biases_masks_batches_and_dimension_tails() {
    let Some(device) = device() else { return };
    for d in [1, 7, 65, 256] {
        let qs = [2, 2, 3, d];
        let ks = [2, 2, 5, d];
        let q = data(12 * d, 0.1);
        let k = data(20 * d, 1.2);
        let v = data(20 * d, -0.7);
        let u = data(12 * d, 2.1);
        let z = data(20, 0.4);
        let pair = data(60, -0.5);
        let qg = device.upload(&qs, &q).unwrap();
        let kg = device.upload(&ks, &k).unwrap();
        let vg = device.upload(&ks, &v).unwrap();
        let ug = device.upload(&qs, &u).unwrap();
        let zg = device.upload(&[2, 2, 5], &z).unwrap();
        let pg = device.upload(&[2, 2, 3, 5], &pair).unwrap();
        for mask in [
            AttentionMask::None,
            AttentionMask::Causal { query_offset: 0 },
            AttentionMask::Causal { query_offset: 2 },
        ] {
            for mode in 0..4 {
                let spec = AttentionSpec::new(&qs, &ks, &ks, 0.375, mask).unwrap();
                let expected = attention_vjp_reference(
                    spec,
                    &q,
                    &k,
                    &v,
                    (mode & 1 != 0).then_some(z.as_slice()),
                    (mode & 2 != 0).then_some(pair.as_slice()),
                    &u,
                )
                .unwrap();
                let actual = qg
                    .scaled_dot_attention_vjp(
                        &kg,
                        &vg,
                        &ug,
                        0.375,
                        mask,
                        (mode & 1 != 0).then_some(&zg),
                        (mode & 2 != 0).then_some(&pg),
                    )
                    .unwrap();
                compare(&actual, &expected);
                assert_eq!(actual.query.layout.shape(), qs);
                assert_eq!(actual.key.layout.shape(), ks);
                if let (AttentionMask::Causal { query_offset }, Some(pair)) =
                    (mask, &actual.pair_bias)
                {
                    let values = read(pair);
                    let (rows, remainder) = values.as_chunks::<5>();
                    assert!(remainder.is_empty());
                    for (index, row) in rows.iter().enumerate() {
                        assert!(row[query_offset + index % 3 + 1..].iter().all(|&v| v == 0.));
                    }
                }
            }
        }
    }
}

#[test]
fn all_strided_inputs_and_broadcast_biases_keep_logical_gradients_owned() {
    let Some(device) = device() else { return };
    let make = |len, phase| {
        device
            .upload(&[1, 2, 7, len + 2], &data(14 * (len + 2), phase))
            .unwrap()
            .permute(&[0, 1, 3, 2])
            .unwrap()
            .narrow(2, 1, len)
            .unwrap()
            .broadcast_to(&[2, 2, len, 7])
            .unwrap()
    };
    let q = make(3, 0.1);
    let k = make(5, 0.2);
    let v = make(5, 0.3);
    let u = make(3, 0.4);
    let z = device
        .upload(&[7], &data(7, 0.5))
        .unwrap()
        .narrow(0, 1, 5)
        .unwrap()
        .broadcast_to(&[2, 2, 5])
        .unwrap();
    let pair = device
        .upload(&[5, 3], &data(15, 0.6))
        .unwrap()
        .permute(&[1, 0])
        .unwrap()
        .broadcast_to(&[2, 2, 3, 5])
        .unwrap();
    let mask = AttentionMask::Causal { query_offset: 1 };
    let spec = AttentionSpec::new(
        q.layout.shape(),
        k.layout.shape(),
        v.layout.shape(),
        -0.25,
        mask,
    )
    .unwrap();
    let expected = attention_vjp_reference(
        spec,
        &read(&q),
        &read(&k),
        &read(&v),
        Some(&read(&z)),
        Some(&read(&pair)),
        &read(&u),
    )
    .unwrap();
    let actual = q
        .scaled_dot_attention_vjp(&k, &v, &u, -0.25, mask, Some(&z), Some(&pair))
        .unwrap();
    let later = q
        .scaled_dot_attention_vjp(&k, &v, &u, 0., mask, None, None)
        .unwrap();
    close(&read(&later.query), &vec![0.; expected.query.len()]);
    let consumed = actual.query.relu().unwrap();
    drop((q, k, v, u, z, pair, later));
    compare(&actual, &expected);
    close(
        &read(&consumed),
        &expected.query.iter().map(|v| v.max(0.)).collect::<Vec<_>>(),
    );
}

#[test]
fn wide_intermediates_and_underflowing_probabilities_keep_finite_gradients() {
    let Some(device) = device() else { return };
    let qs = [1, 1, 1, 1];
    let ks = [1, 1, 2, 1];
    let q = device.upload(&qs, &[1e-38]).unwrap();
    let k = device.upload(&ks, &[-1e-38, 1e-38]).unwrap();
    let v = device.upload(&ks, &[-1e38, 1e38]).unwrap();
    let u = device.upload(&qs, &[1e38]).unwrap();
    let spec = AttentionSpec::new(&qs, &ks, &ks, 0.5, AttentionMask::None).unwrap();
    let expected =
        attention_vjp_reference(spec, &read(&q), &read(&k), &read(&v), None, None, &read(&u))
            .unwrap();
    let actual = q
        .scaled_dot_attention_vjp(&k, &v, &u, 0.5, AttentionMask::None, None, None)
        .unwrap();
    compare(&actual, &expected);
    let z = device.upload(&[1, 1, 2], &[0., 0.]).unwrap();
    let requested_overflow = q
        .scaled_dot_attention_vjp(&k, &v, &u, 0.5, AttentionMask::None, Some(&z), None)
        .unwrap();
    for output in [
        &requested_overflow.query,
        &requested_overflow.key,
        &requested_overflow.value,
        requested_overflow.z_bias.as_ref().unwrap(),
    ] {
        assert!(matches!(
            output.snapshot().unwrap().read(),
            Err(TensorError::NonFinite)
        ));
    }
    let q = device.upload(&qs, &[0.]).unwrap();
    let k = device.upload(&ks, &[1., 0.]).unwrap();
    let v = device.upload(&ks, &[1e38, 0.]).unwrap();
    let pair = device.upload(&[1, 1, 1, 2], &[-120., 0.]).unwrap();
    let spec = AttentionSpec::new(&qs, &ks, &ks, 1., AttentionMask::None).unwrap();
    let expected = attention_vjp_reference(
        spec,
        &[0.],
        &[1., 0.],
        &[1e38, 0.],
        None,
        Some(&[-120., 0.]),
        &[1e38],
    )
    .unwrap();
    assert!(expected.query[0] > 1e20);
    let actual = q
        .scaled_dot_attention_vjp(&k, &v, &u, 1., AttentionMask::None, None, Some(&pair))
        .unwrap();
    compare(&actual, &expected);
}

#[test]
fn vjp_scores_preserve_the_forward_key_tile_reduction_under_cancellation() {
    let Some(device) = device() else { return };
    let d = 24;
    for count in [127, 128, 131] {
        let q = device.upload(&[1, 1, 1, d], &vec![1.; d]).unwrap();
        let mut keys = vec![0.; count * d];
        keys[0] = 16_777_216.;
        keys[8] = 1.;
        keys[16] = -16_777_216.;
        let mut values = vec![0.; count * d];
        values[0] = 1.;
        let mut seed = vec![0.; d];
        seed[0] = 1.;
        let k = device.upload(&[1, 1, count, d], &keys).unwrap();
        let v = device.upload(&[1, 1, count, d], &values).unwrap();
        let u = device.upload(&[1, 1, 1, d], &seed).unwrap();
        let probability = read(
            &q.scaled_dot_attention(&k, &v, 1., AttentionMask::None, None, None)
                .unwrap(),
        )[0];
        let expected = if count >= 128 {
            1. / count as f32
        } else {
            1f32.exp() / (count as f32 - 1. + 1f32.exp())
        };
        close(&[probability], &[expected]);
        let result = q
            .scaled_dot_attention_vjp(&k, &v, &u, 1., AttentionMask::None, None, None)
            .unwrap();
        close(&[read(&result.value)[0]], &[probability]);
    }
}

#[test]
fn missing_statistics_query_or_key_rows_reject_the_entire_zero_pullback() {
    let Some(device) = device() else { return };
    for (queries, keys) in [(0, 3), (0, 33), (1, 1), (2, 33), (33, 32)] {
        let q = device
            .upload(&[1, 1, queries, 1], &vec![0.; queries])
            .unwrap();
        let kv = device.upload(&[1, 1, keys, 1], &vec![0.; keys]).unwrap();
        let z = device.upload(&[1, 1, keys], &vec![0.; keys]).unwrap();
        let pair = device
            .upload(&[1, 1, queries, keys], &vec![0.; queries * keys])
            .unwrap();
        let rows = [queries, queries, keys];
        // Three is the positive control: omit nothing.
        for omitted in 0..=3 {
            if rows.get(omitted) == Some(&0) {
                continue;
            }
            let g = q
                .vjp_with_dispatch::<ResidentAttentionGradients>(
                    &kv,
                    &kv,
                    &q,
                    1.,
                    AttentionMask::None,
                    Some(&z),
                    Some(&pair),
                    command_phases,
                    |index, pass, [x, y], start| {
                        assert_eq!(y, 1);
                        let last = start + x == rows[index] as u32;
                        let count = x - u32::from(index == omitted && last);
                        if count > 0 {
                            pass.dispatch_workgroups(count, y, 1);
                        }
                    },
                )
                .unwrap();
            for gradient in [
                g.query,
                g.key,
                g.value,
                g.z_bias.unwrap(),
                g.pair_bias.unwrap(),
            ] {
                let result = gradient.snapshot().unwrap().read();
                if omitted == 3 {
                    assert_eq!(result.unwrap(), vec![0.; gradient.layout().len()]);
                } else {
                    assert!(matches!(result, Err(TensorError::NonFinite)));
                }
            }
        }
    }
}

#[test]
fn replaying_a_row_cannot_mask_a_missing_row_in_any_pullback_pass() {
    let Some(device) = device() else { return };
    // Across heads: three words for statistics, three for Q, two for K/V.
    let q = device.upload(&[1, 3, 22, 1], &[0.; 66]).unwrap();
    let kv = device.upload(&[1, 3, 11, 1], &[0.; 33]).unwrap();
    let faults = (0..3).flat_map(|pass| [Some((pass, true)), Some((pass, false))]);
    for replay in faults.chain([None]) {
        let g = q
            .vjp_with_dispatch::<ResidentAttentionGradients>(
                &kv,
                &kv,
                &q,
                1.,
                AttentionMask::None,
                None,
                None,
                command_phases,
                |index, pass, [x, y], start| {
                    assert_eq!(y, 1);
                    if let Some((_, omit_tail)) = replay.filter(|&(stage, _)| stage == index) {
                        // A pure duplicate must fail even with every bit retired.
                        let last = start + x == [66, 66, 33][index];
                        let count = x - u32::from(omit_tail && last);
                        if count > 0 {
                            pass.dispatch_workgroups(count, y, 1);
                        }
                        if start == 0 {
                            pass.dispatch_workgroups(1, 1, 1);
                        }
                    } else {
                        pass.dispatch_workgroups(x, y, 1);
                    }
                },
            )
            .unwrap();
        let result = g.value.snapshot().unwrap().read();
        if replay.is_some() {
            assert!(matches!(result, Err(TensorError::NonFinite)));
        } else {
            assert_eq!(result.unwrap(), [0.; 33]);
        }
    }
}

#[test]
fn empty_queries_return_zero_key_gradients_and_validate_shape_before_dispatch() {
    let Some(device) = device() else { return };
    for qs in [[0, 2, 3, 7], [2, 0, 3, 7], [2, 2, 0, 7]] {
        let ks = [qs[0], qs[1], 5, 7];
        let q = device.upload(&qs, &[]).unwrap();
        let kv = device.upload(&ks, &vec![1.; ks.iter().product()]).unwrap();
        let actual = q
            .scaled_dot_attention_vjp(&kv, &kv, &q, 1., AttentionMask::None, None, None)
            .unwrap();
        assert!(read(&actual.query).is_empty());
        close(&read(&actual.key), &vec![0.; ks.iter().product()]);
        close(&read(&actual.value), &vec![0.; ks.iter().product()]);
    }
    let q = device.upload(&[1, 1, 1, 3], &[0.; 3]).unwrap();
    let bad = device.upload(&[3], &[0.; 3]).unwrap();
    assert!(q
        .scaled_dot_attention_vjp(&q, &q, &bad, 1., AttentionMask::None, None, None)
        .is_err());
    assert!(q
        .scaled_dot_attention_vjp(&q, &q, &q, f32::NAN, AttentionMask::None, None, None)
        .is_err());
    assert!(q
        .scaled_dot_attention_vjp(
            &q,
            &q,
            &q,
            1.,
            AttentionMask::Causal { query_offset: 1 },
            None,
            None
        )
        .is_err());
}

#[test]
fn every_cropped_failed_operand_taints_all_gradients_even_when_empty() {
    let Some(device) = device() else { return };
    let good = device.upload(&[1], &[0.]).unwrap();
    let failed = device
        .upload(&[2], &[0., f32::MAX])
        .unwrap()
        .mul(&device.upload(&[2], &[1., 2.]).unwrap())
        .unwrap()
        .narrow(0, 0, 1)
        .unwrap();
    for queries in [0, 1] {
        for slot in 0..6 {
            let input = |which, shape: &[usize]| {
                (if slot == which { &failed } else { &good })
                    .broadcast_to(shape)
                    .unwrap()
            };
            let q = input(0, &[2, 2, queries, 1]);
            let k = input(1, &[2, 2, 3, 1]);
            let v = input(2, &[2, 2, 3, 1]);
            let z = input(3, &[2, 2, 3]);
            let pair = input(4, &[2, 2, queries, 3]);
            let u = input(5, &[2, 2, queries, 1]);
            let result = q
                .scaled_dot_attention_vjp(
                    &k,
                    &v,
                    &u,
                    1.,
                    AttentionMask::Causal { query_offset: 0 },
                    Some(&z),
                    Some(&pair),
                )
                .unwrap();
            for output in [
                &result.query,
                &result.key,
                &result.value,
                result.z_bias.as_ref().unwrap(),
                result.pair_bias.as_ref().unwrap(),
            ] {
                assert!(matches!(
                    output.snapshot().unwrap().read(),
                    Err(TensorError::NonFinite)
                ));
                assert!(matches!(
                    output.relu().unwrap().snapshot().unwrap().read(),
                    Err(TensorError::NonFinite)
                ));
            }
        }
    }
}
