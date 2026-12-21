use super::*;
use st_kernel_contracts::mixture::HeadwiseMixtureForward;
use st_kernel_contracts::mixture::{QuerywiseMixtureForward, QuerywiseMixtureSpec};

mod exact;

fn omit_last_group(
    which: usize,
    replay_first: bool,
) -> impl FnMut(&mut wgpu::ComputePass<'_>, [u32; 3]) {
    let mut call = 0;
    move |pass, [x, y, _]| {
        assert_eq!(y, 1);
        let groups = if call == which { x - 1 } else { x };
        if groups > 0 {
            pass.dispatch_workgroups(groups, y, 1);
        }
        if call == which && replay_first {
            assert!(groups > 0);
            pass.dispatch_workgroups(1, 1, 1);
        }
        call += 1;
    }
}

#[test]
fn mixture_missing_or_replayed_work_invalidates_the_whole_family_even_for_zero_results() {
    let Some(d) = device() else { return };
    // The projection has 258 router rows and 516 component derivatives.
    // Replacing the last group with group zero preserves the old count.
    for (plan, replay) in [
        (
            MixturePlan::Grouped(HeadwiseMixtureSpec::new([1, 4, 4, 2]).unwrap()),
            false,
        ),
        (
            MixturePlan::Grouped(HeadwiseMixtureSpec::new([1, 257, 1, 2]).unwrap()),
            false,
        ),
        (
            MixturePlan::Projection(QuerywiseMixtureSpec::new([1, 2, 129, 1, 2]).unwrap()),
            true,
        ),
    ] {
        let [_, heads, positions, _] = plan.grouped().shape();
        let rows = heads * positions;
        let values = [1., -1.].repeat(rows);
        let raw = vec![0.; heads * 2];
        let (input, logits) = match plan {
            MixturePlan::Grouped(spec) => (
                d.upload(&spec.shape(), &values).unwrap(),
                d.upload(&[heads, 2], &raw).unwrap(),
            ),
            MixturePlan::Projection(spec) => (
                d.upload(&spec.shape(), &values).unwrap(),
                d.upload(&spec.projection_shape(), &raw).unwrap(),
            ),
        };
        let seed = d.upload(&[1, heads, positions], &vec![0.; rows]).unwrap();
        let valid = input.mixture_with_dispatch(&logits, plan, issue).unwrap();
        let rejected = |tensor: &ResidentTensor| {
            assert!(matches!(
                tensor.snapshot().unwrap().read(),
                Err(TensorError::NonFinite)
            ));
        };
        for pass in 0..2 {
            let incomplete = input
                .mixture_with_dispatch(&logits, plan, omit_last_group(pass, replay))
                .unwrap();
            rejected(&incomplete.input);
            rejected(incomplete.weights());
            rejected(incomplete.output());
            let inherited = incomplete.backward(&seed).unwrap();
            let partial = valid
                .backward_with_dispatch(&seed, omit_last_group(pass, replay))
                .unwrap();
            for gradient in [inherited, partial] {
                rejected(gradient.components());
                rejected(gradient.logits());
            }
        }
        assert_eq!(read(&input), values);
        assert_eq!(read(&logits), raw);
        assert_eq!(read(valid.weights()), vec![0.5; heads * 2]);
        assert_eq!(read(valid.output()), vec![0.; rows]);
        let gradient = valid.backward(&seed).unwrap();
        assert_eq!(read(gradient.components()), vec![0.; rows * 2]);
        assert_eq!(read(gradient.logits()), vec![0.; heads * 2]);
    }
}

#[test]
fn nested_cancellation_retains_a_finite_router_gradient() {
    let Some(d) = device() else { return };
    let large = 2f32.powi(124);
    let small = 2f64.powi(-124) as f32;
    let f = d
        .upload(&[1, 1, 5, 2], &[0., 2f32.powi(120)].repeat(5))
        .unwrap()
        .headwise_mixture(&d.upload(&[1, 2], &[0., 0.]).unwrap())
        .unwrap();
    let g = f
        .backward(
            &d.upload(&[1, 1, 5], &[large, 1., small, -1., -large])
                .unwrap(),
        )
        .unwrap();
    assert_eq!(read(g.logits()), [-0.015625, 0.015625]);
}

#[test]
fn nested_router_cancellation_is_invariant_to_all_position_permutations() {
    let Some(d) = device() else { return };
    let mut orders = Vec::new();
    for a in 0..5 {
        for b in 0..5 {
            for c in 0..5 {
                for e in 0..5 {
                    for f in 0..5 {
                        let order = [a, b, c, e, f];
                        if (0..5).all(|i| order.iter().filter(|&&j| j == i).count() == 1) {
                            orders.push(order);
                        }
                    }
                }
            }
        }
    }
    assert_eq!(orders.len(), 120);
    let terms = [
        2f32.powi(124),
        1.,
        2f64.powi(-124) as f32,
        -1.,
        -2f32.powi(124),
    ];
    let seed: Vec<_> = orders
        .iter()
        .flat_map(|order| order.map(|i| terms[i]))
        .collect();
    let input = [0., 2f32.powi(120)].repeat(5 * orders.len());
    let logits = [0.; 2].repeat(orders.len());
    let expected = [-0.015625, 0.015625].repeat(orders.len());
    let shared = d
        .upload(&[1, orders.len(), 5, 2], &input)
        .unwrap()
        .headwise_mixture(&d.upload(&[orders.len(), 2], &logits).unwrap())
        .unwrap();
    assert_eq!(
        read(
            shared
                .backward(&d.upload(&[1, orders.len(), 5], &seed).unwrap())
                .unwrap()
                .logits()
        ),
        expected
    );
    let query = d
        .upload(&[1, 1, orders.len(), 5, 2], &input)
        .unwrap()
        .querywise_mixture(&d.upload(&[1, 1, orders.len(), 2], &logits).unwrap())
        .unwrap();
    assert_eq!(
        read(
            query
                .backward(&d.upload(&[1, 1, orders.len(), 5], &seed).unwrap())
                .unwrap()
                .logits()
        ),
        expected
    );
    let cpu = HeadwiseMixtureForward::new(
        HeadwiseMixtureSpec::new([1, orders.len(), 5, 2]).unwrap(),
        &input,
        &logits,
    )
    .unwrap();
    assert_eq!(cpu.backward(&seed).unwrap().logits, expected);
}

#[test]
fn shared_params_keep_both_dispatch_domains_on_padded_grids() {
    let limits = wgpu::Limits {
        max_compute_workgroups_per_dimension: 5,
        ..Default::default()
    };
    for heads in [1, 257, 1281] {
        let spec = HeadwiseMixtureSpec::new([1, heads, 2, 2]).unwrap();
        let plan = MixturePlan::Grouped(spec);
        for work in [[heads, spec.output_len()], [spec.len(), heads]] {
            let grids = work.map(|len| grid(len, &limits).unwrap());
            let params = pair_params(plan, grids[0], grids[1]);
            for ([width, height, _], len) in grids.into_iter().zip(work) {
                let mut next = 0;
                for y in 0..height {
                    for x in 0..width {
                        let group = y * params.groups_x + x;
                        if group < params.groups {
                            for lane in 0..256 {
                                let id = (group * 256 + lane) as usize;
                                if id < len {
                                    assert_eq!(id, next);
                                    next += 1;
                                }
                            }
                        }
                    }
                }
                assert_eq!(next, len);
            }
        }
    }
}

#[test]
fn projected_router_uses_the_original_uniform_size_and_group_count() {
    let spec = QuerywiseMixtureSpec::new([2, 3, 4, 5, 3]).unwrap();
    let plan = MixturePlan::Projection(spec);
    assert_eq!(std::mem::size_of::<Params>(), 32);
    assert_eq!(plan.grouped().shape(), [1, 24, 5, 3]);
    assert_eq!(plan.projection_axes(), [3, 4]);
    assert_eq!(
        MixturePlan::Grouped(spec.grouped_spec()).projection_axes(),
        [0, 0]
    );
}

#[test]
fn projected_router_matches_transposed_forward_and_pullback_without_repacking() {
    let Some(d) = device() else { return };
    for shape in [[1, 2, 4, 4, 3], [2, 3, 5, 4, 8], [1, 2, 129, 1, 2]] {
        let [b, h, q, s, k] = shape;
        let spec = QuerywiseMixtureSpec::new(shape).unwrap();
        let values = |n| {
            (0..n)
                .map(|i| ((i * 11 % 37) as f32 - 18.) / 16.)
                .collect::<Vec<_>>()
        };
        let input = values(spec.len());
        let upstream = values(spec.output_len());
        let projected = values(spec.router_len());
        let cpu = QuerywiseMixtureForward::from_projection(spec, &input, &projected).unwrap();
        let cpu_grad = cpu.backward_projection(&upstream).unwrap();
        let x = d.upload(&shape, &input).unwrap();
        let seed = d.upload(&[b, h, q, s], &upstream).unwrap();
        let projection = d.upload(&spec.projection_shape(), &projected).unwrap();
        let logical = projection
            .reshape(&[b, q, h, k])
            .unwrap()
            .permute(&[0, 2, 1, 3])
            .unwrap();
        assert!(x.querywise_mixture_from_projection(&logical).is_err());
        assert!(x
            .querywise_mixture_from_projection(&projection.reshape(&[b, h, q * k]).unwrap())
            .is_err());
        let reference = x.querywise_mixture(&logical).unwrap();
        let direct = x.querywise_mixture_from_projection(&projection).unwrap();
        assert_eq!(read(direct.weights()), read(reference.weights()));
        assert_eq!(read(direct.output()), read(reference.output()));
        let expected = reference.backward(&seed).unwrap();
        let grad = direct.backward(&seed).unwrap();
        assert_eq!(read(grad.components()), read(expected.components()));
        assert_eq!(grad.logits().layout().shape(), [b, h, q, k]);
        assert_eq!(read(grad.logits()), read(expected.logits()));
        let raw = grad.projection_gradient().unwrap();
        assert_eq!(raw.layout().shape(), projection.layout().shape());
        assert!(raw.layout().is_contiguous());
        assert!(raw.shares_storage_with(grad.logits()));
        let oracle = expected.logits().permute(&[0, 2, 1, 3]).unwrap();
        assert_eq!(read(&raw), read(&oracle));
        close(&read(direct.weights()), cpu.weights());
        close(&read(direct.output()), cpu.output());
        close(&read(grad.components()), &cpu_grad.input);
        close(&read(&raw), &cpu_grad.projection);
    }
}

#[test]
fn querywise_decoder_projection_keeps_batch_head_and_query_local() {
    let Some(d) = device() else { return };
    // Decoder projections arrive in [B,Q,H,K] order before the transpose.
    // Only batch 1, head 0, query 2 has a balanced router.
    let mut projected = [0., -160.].repeat(12);
    projected[2 * 10 + 1] = 0.;
    let projection = d.upload(&[2, 3, 2, 2], &projected).unwrap();
    let logits = projection.permute(&[0, 2, 1, 3]).unwrap();
    let input = d
        .upload(&[2], &[1., -1.])
        .unwrap()
        .broadcast_to(&[2, 2, 3, 2, 2])
        .unwrap();
    assert!(input.querywise_mixture(&projection).is_err());
    let forward = input.querywise_mixture(&logits).unwrap();
    let seed = d.upload(&[], &[1.]).unwrap();
    assert!(forward
        .backward(&seed.broadcast_to(&[2, 3, 2, 2]).unwrap())
        .is_err());
    let gradient = forward
        .backward(&seed.broadcast_to(&[2, 2, 3, 2]).unwrap())
        .unwrap();
    let weights = read(forward.weights());
    let output = read(forward.output());
    let components = read(gradient.components());
    let router = read(gradient.logits());
    for group in 0..12 {
        let (mass, value, slope) = if group == 8 {
            ([0.5, 0.5], 0., [1., -1.])
        } else {
            ([1., 0.], 1., [0., 0.])
        };
        assert_eq!(weights[2 * group..][..2], mass);
        assert_eq!(output[2 * group..][..2], [value; 2]);
        assert_eq!(components[4 * group..][..4], mass.repeat(2));
        assert_eq!(router[2 * group..][..2], slope);
    }
}

#[test]
fn querywise_strides_and_local_pullbacks_preserve_all_axes() {
    let Some(d) = device() else { return };
    for shape in [[1, 1, 1, 1, 2], [2, 3, 4, 5, 3], [2, 2, 3, 7, 8]] {
        let s = QuerywiseMixtureSpec::new(shape).unwrap();
        let [b, h, q, keys, k] = shape;
        let x: Vec<_> = (0..s.len()).map(|i| (i as f32 * 0.3).sin()).collect();
        let logits: Vec<_> = (0..s.router_len())
            .map(|i| (i as f32 * 0.7).cos())
            .collect();
        let seed: Vec<_> = (0..s.output_len())
            .map(|i| (i as f32 * 0.4).cos())
            .collect();
        let strided = |shape: &[usize], values: &[f32]| {
            let shape = [shape, &[2]].concat();
            d.upload(
                &shape,
                &values.iter().flat_map(|&v| [99., v]).collect::<Vec<_>>(),
            )
            .unwrap()
            .select(shape.len() - 1, 1)
            .unwrap()
        };
        let oracle = QuerywiseMixtureForward::new(s, &x, &logits).unwrap();
        let f = strided(&shape, &x)
            .querywise_mixture(&strided(&[b, h, q, k], &logits))
            .unwrap();
        assert_eq!(f.output().layout().shape(), [b, h, q, keys]);
        assert_eq!(f.weights().layout().shape(), [b, h, q, k]);
        close(&read(f.output()), oracle.output());
        close(&read(f.weights()), oracle.weights());
        let expected = oracle.backward(&seed).unwrap();
        let seed = strided(&[b, h, q, keys], &seed);
        let g = f.backward(&seed).unwrap();
        assert_eq!(g.components().layout().shape(), shape);
        assert_eq!(g.logits().layout().shape(), [b, h, q, k]);
        close(&read(g.components()), &expected.input);
        close(&read(g.logits()), &expected.logits);
        assert_eq!(read(g.logits()), read(f.backward(&seed).unwrap().logits()));
    }
}

#[test]
fn querywise_wrong_shapes_and_guarded_zero_mass_components_reject() {
    let Some(d) = device() else { return };
    let x = d.upload(&[2, 1, 2, 1, 2], &[1.; 8]).unwrap();
    let logits = d
        .upload(&[2, 1, 2, 2], &[f32::MAX, -f32::MAX].repeat(4))
        .unwrap();
    assert!(x
        .querywise_mixture(&d.upload(&[1, 2], &[0., 0.]).unwrap())
        .is_err());
    assert!(x
        .reshape(&[2, 1, 2, 2])
        .unwrap()
        .querywise_mixture(&logits)
        .is_err());
    let f = x.querywise_mixture(&logits).unwrap();
    let seed = d.upload(&[2, 1, 2, 1], &[1.; 4]).unwrap();
    assert!(f.backward(&seed.reshape(&[2, 2, 1]).unwrap()).is_err());
    assert_eq!(read(f.output()), [1.; 4]);
    let huge = d.upload(&[1], &[f32::MAX]).unwrap();
    let bad = huge.add(&huge).unwrap();
    let projection = logits.reshape(&[2, 2, 2]).unwrap();
    let guarded = d.guard_together(&[&projection, &bad]).unwrap();
    let invalid = x.querywise_mixture_from_projection(&guarded[0]).unwrap();
    let cotangent = invalid
        .backward(&seed)
        .unwrap()
        .projection_gradient()
        .unwrap();
    for t in [invalid.weights(), invalid.output(), &cotangent] {
        assert!(matches!(
            t.snapshot().unwrap().read(),
            Err(TensorError::NonFinite)
        ));
    }
    for operand in 0..3 {
        let failed = |v: &ResidentTensor| d.guard_together(&[v, &bad]).unwrap()[0].clone();
        let forward = if operand == 0 { failed(&x) } else { x.clone() }
            .querywise_mixture(&if operand == 1 {
                failed(&logits)
            } else {
                logits.clone()
            })
            .unwrap();
        let g = forward
            .backward(&if operand == 2 {
                failed(&seed)
            } else {
                seed.clone()
            })
            .unwrap();
        for value in [g.components(), g.logits()] {
            assert!(matches!(
                value.snapshot().unwrap().read(),
                Err(TensorError::NonFinite)
            ));
        }
        if operand != 2 {
            assert!(matches!(
                forward.output().snapshot().unwrap().read(),
                Err(TensorError::NonFinite)
            ));
            assert!(matches!(
                forward.weights().snapshot().unwrap().read(),
                Err(TensorError::NonFinite)
            ));
        }
    }
    assert_eq!(read(f.output()), [1.; 4]);
    assert_eq!(read(f.backward(&seed).unwrap().logits()), [0.; 8]);
}

#[test]
fn mixture_shaders_validate_without_a_device() {
    for template in [
        include_str!("../shaders/mixture.wgsl"),
        include_str!("../shaders/mixture_backward.wgsl"),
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
fn mixture_limits_are_preflighted() {
    let s = HeadwiseMixtureSpec::new([2, 3, 7, 3]).unwrap();
    preflight(s, &wgpu::Limits::default()).unwrap();
    for limits in [
        wgpu::Limits {
            max_storage_buffers_per_shader_stage: 5,
            ..Default::default()
        },
        wgpu::Limits {
            max_bindings_per_bind_group: 6,
            ..Default::default()
        },
        wgpu::Limits {
            max_uniform_buffers_per_shader_stage: 0,
            ..Default::default()
        },
        wgpu::Limits {
            max_uniform_buffer_binding_size: 31,
            ..Default::default()
        },
        wgpu::Limits {
            max_buffer_size: 32,
            ..Default::default()
        },
        wgpu::Limits {
            max_compute_workgroups_per_dimension: 0,
            ..Default::default()
        },
    ] {
        assert!(preflight(s, &limits).is_err());
    }
}

fn device() -> Option<TensorDevice> {
    if std::env::var("SPIRALTORCH_RUN_WGPU_RUNTIME_TESTS").as_deref() != Ok("1") {
        return None;
    }
    let (runtime, _) = runtime::ensure_default_runtime_blocking("mixture.tests").unwrap();
    Some(TensorDevice::new(runtime).unwrap())
}
fn read(t: &ResidentTensor) -> Vec<f32> {
    t.snapshot().unwrap().read().unwrap()
}
fn close(a: &[f32], b: &[f32]) {
    assert_eq!(a.len(), b.len());
    for (a, b) in a.iter().zip(b) {
        assert!(
            a.is_finite() && (a - b).abs() <= 3e-6 + 5e-5 * b.abs(),
            "{a} != {b}"
        );
    }
}

#[test]
fn mixture_native_forward_and_vjps_support_strided_inputs_and_repeated_backward() {
    let Some(d) = device() else { return };
    for shape in [[1, 1, 1, 2], [2, 3, 7, 3], [2, 2, 17, 8]] {
        let s = HeadwiseMixtureSpec::new(shape).unwrap();
        let [b, h, p, k] = shape;
        let x: Vec<_> = (0..s.len())
            .map(|i| ((i * 7 % 31) as f32 - 15.) * 0.11)
            .collect();
        let l: Vec<_> = (0..s.router_len())
            .map(|i| (i as f32 * 0.3).cos())
            .collect();
        let seed: Vec<_> = (0..s.output_len())
            .map(|i| (i as f32 * 0.7).sin())
            .collect();
        let padded = |v: &[f32]| {
            v.chunks_exact(k)
                .flat_map(|row| row.iter().copied().chain([99.]))
                .collect::<Vec<_>>()
        };
        let x_gpu = d
            .upload(&[b, h, p, k + 1], &padded(&x))
            .unwrap()
            .narrow(3, 0, k)
            .unwrap();
        let l_gpu = d
            .upload(&[h, k + 1], &padded(&l))
            .unwrap()
            .narrow(1, 0, k)
            .unwrap();
        let seed_gpu = d
            .upload(&[b + 1, h, p], &[vec![99.; h * p], seed.clone()].concat())
            .unwrap()
            .narrow(0, 1, b)
            .unwrap();
        let oracle = HeadwiseMixtureForward::new(s, &x, &l).unwrap();
        let f = x_gpu.headwise_mixture(&l_gpu).unwrap();
        close(&read(f.output()), oracle.output());
        close(&read(f.weights()), oracle.weights());
        let expected = oracle.backward(&seed).unwrap();
        let g = f.backward(&seed_gpu).unwrap();
        close(&read(g.components()), &expected.input);
        close(&read(g.logits()), &expected.logits);
        let again = f.backward(&seed_gpu).unwrap();
        assert_eq!(read(g.logits()), read(again.logits()));
        assert_eq!(read(g.components()), read(again.components()));
    }
}

#[test]
fn extreme_router_gaps_preserve_weights_and_amplified_vjps() {
    let Some(d) = device() else { return };
    let large = 2f32.powi(120);
    for logits in [
        [-f32::MAX, f32::MAX],
        [-f32::MAX, f32::MAX / 4.],
        [-f32::MAX / 4., f32::MAX],
        [-f32::MAX, -f32::MAX / 2.],
        [f32::MAX / 2., f32::MAX],
        [-f32::MAX, -f32::MAX],
        [f32::MAX, f32::MAX],
        [-128., f32::MIN_POSITIVE],
        [-f32::MIN_POSITIVE, 128.],
        [-64., 64.],
        [-129., -128.],
        [-128., -127.],
        [127., 128.],
        [128., 129.],
        [-40., 40.],
        [-80., 0.],
    ] {
        let oracle = HeadwiseMixtureForward::new(
            HeadwiseMixtureSpec::new([1, 1, 1, 2]).unwrap(),
            &[0., large],
            &logits,
        )
        .unwrap();
        let expected = oracle.backward(&[1.]).unwrap();
        let shared = d
            .upload(&[1, 1, 1, 2], &[0., large])
            .unwrap()
            .headwise_mixture(&d.upload(&[1, 2], &logits).unwrap())
            .unwrap();
        close(&read(shared.weights()), oracle.weights());
        close(&read(shared.output()), oracle.output());
        let gradient = shared
            .backward(&d.upload(&[1, 1, 1], &[1.]).unwrap())
            .unwrap();
        close(&read(gradient.components()), &expected.input);
        close(&read(gradient.logits()), &expected.logits);
        if oracle.weights()[0] == 0. {
            assert_eq!(read(shared.weights()), [0., 1.]);
            assert_eq!(read(gradient.logits()), [0., 0.]);
        }
        let query = d
            .upload(&[1, 1, 1, 1, 2], &[0., large])
            .unwrap()
            .querywise_mixture(&d.upload(&[1, 1, 1, 2], &logits).unwrap())
            .unwrap();
        close(&read(query.weights()), oracle.weights());
        close(&read(query.output()), oracle.output());
        let gradient = query
            .backward(&d.upload(&[1, 1, 1, 1], &[1.]).unwrap())
            .unwrap();
        close(&read(gradient.components()), &expected.input);
        close(&read(gradient.logits()), &expected.logits);
        if oracle.weights()[0] == 0. {
            assert_eq!(read(query.weights()), [0., 1.]);
            assert_eq!(read(gradient.logits()), [0., 0.]);
        }
    }
}

#[test]
fn mixture_extreme_logits_do_not_hide_inherited_failures() {
    let Some(d) = device() else { return };
    let x = d.upload(&[2, 1, 1, 3], &[1., 2., 3., 4., 5., 6.]).unwrap();
    let l = d.upload(&[1, 3], &[-f32::MAX, f32::MAX, 0.]).unwrap();
    let f = x.headwise_mixture(&l).unwrap();
    assert_eq!(read(f.weights()), [0., 1., 0.]);
    assert_eq!(read(f.output()), [2., 5.]);
    let large = d.upload(&[1], &[f32::MAX]).unwrap();
    let invalid = large.add(&large).unwrap();
    let guarded = d.guard_together(&[&x, &invalid]).unwrap();
    let broken = guarded[0].headwise_mixture(&l).unwrap();
    for v in [broken.weights(), broken.output()] {
        assert!(matches!(
            v.snapshot().unwrap().read(),
            Err(TensorError::NonFinite)
        ));
    }
    let s = d.upload(&[2, 1, 1], &[2., 3.]).unwrap();
    let g = broken.backward(&s).unwrap();
    for v in [g.components(), g.logits()] {
        assert!(matches!(
            v.snapshot().unwrap().read(),
            Err(TensorError::NonFinite)
        ));
    }
    let g = f
        .backward(&d.guard_together(&[&s, &invalid]).unwrap()[0])
        .unwrap();
    for v in [g.components(), g.logits()] {
        assert!(matches!(
            v.snapshot().unwrap().read(),
            Err(TensorError::NonFinite)
        ));
    }
}

#[test]
fn mixture_wide_centering_accepts_finite_final_derivatives_only() {
    let Some(d) = device() else { return };
    let logits = d.upload(&[1, 2], &[0., 0.]).unwrap();
    let seed = d.upload(&[1, 1, 1], &[f32::MAX]).unwrap();
    let mixed = d
        .upload(&[1, 1, 1, 2], &[1., 2.])
        .unwrap()
        .headwise_mixture(&logits)
        .unwrap();
    assert_eq!(read(mixed.output()), [1.5]);
    let gradient = mixed.backward(&seed).unwrap();
    close(&read(gradient.components()), &[f32::MAX / 2.; 2]);
    close(&read(gradient.logits()), &[-f32::MAX / 4., f32::MAX / 4.]);
    let same = d
        .upload(&[2, 1, 1, 3], &[f32::MAX; 6])
        .unwrap()
        .headwise_mixture(&d.upload(&[1, 3], &[-0.3, 0.2, 0.7]).unwrap())
        .unwrap();
    assert_eq!(
        read(
            same.backward(&d.upload(&[2, 1, 1], &[f32::MAX; 2]).unwrap())
                .unwrap()
                .logits()
        ),
        [0.; 3]
    );
    let bad = d
        .upload(&[1, 1, 1, 2], &[1., 10.])
        .unwrap()
        .headwise_mixture(&logits)
        .unwrap()
        .backward(&seed)
        .unwrap();
    for tensor in [bad.components(), bad.logits()] {
        assert!(matches!(
            tensor.snapshot().unwrap().read(),
            Err(TensorError::NonFinite)
        ));
    }
}

#[test]
fn mixture_centering_precedes_position_and_batch_reduction() {
    let Some(d) = device() else { return };
    let logits = d.upload(&[1, 2], &[0., 0.]).unwrap();
    for shape in [[1, 1, 2, 2], [2, 1, 1, 2]] {
        let forward = d
            .upload(&shape, &[f32::MAX, f32::MAX, 1., 2.])
            .unwrap()
            .headwise_mixture(&logits)
            .unwrap();
        assert_eq!(read(forward.output()), [f32::MAX, 1.5]);
        let gradient = forward
            .backward(&d.upload(&shape[..3], &[1., 1.]).unwrap())
            .unwrap();
        assert_eq!(read(gradient.components()), [0.5; 4]);
        assert_eq!(read(gradient.logits()), [-0.25, 0.25]);
    }
}

#[test]
fn dynamic_range_router_reduction_keeps_cancelled_residual() {
    let Some(d) = device() else { return };
    let logits = d.upload(&[1, 2], &[0., 0.]).unwrap();
    for large in [2f32.powi(60), 2f32.powi(124)] {
        let f = d
            .upload(&[1, 1, 3, 2], &[0., 2., 0., 2., 0., 2.])
            .unwrap()
            .headwise_mixture(&logits)
            .unwrap();
        let g = f
            .backward(&d.upload(&[1, 1, 3], &[large, 1., -large]).unwrap())
            .unwrap();
        assert_eq!(read(g.logits()), [-0.5, 0.5], "large={large}");
    }
}
