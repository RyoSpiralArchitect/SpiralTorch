use super::*;
use st_kernel_contracts::{
    elementwise::ElementwiseOp,
    pointwise::{PointwiseChain, PointwiseStep},
};

fn runtime() -> Option<WgpuRuntime> {
    if std::env::var("SPIRALTORCH_RUN_WGPU_RUNTIME_TESTS").as_deref() != Ok("1") {
        return None;
    }
    let (runtime, _) = runtime::ensure_default_runtime_blocking("graph.direct_vjp.tests").unwrap();
    assert_ne!(runtime.adapter_info().device_type, wgpu::DeviceType::Cpu);
    Some(runtime)
}

fn graph(runtime: WgpuRuntime, rows: usize, dense: bool) -> ResidentGraphAutograd {
    let (stages, parameters) = if dense {
        (
            vec![GraphStage::Linear {
                weight: 0,
                bias: 1,
                gelu: false,
            }],
            vec![
                GraphParameter {
                    role: ParameterRole::Weight,
                    shape: vec![2, 3],
                    values: vec![1.; 6],
                },
                GraphParameter {
                    role: ParameterRole::Bias,
                    shape: vec![3],
                    values: vec![0.; 3],
                },
            ],
        )
    } else {
        (
            vec![GraphStage::Pointwise {
                chain: PointwiseChain::new(
                    2,
                    vec![PointwiseStep {
                        op: ElementwiseOp::Multiply,
                        rhs: Some(1),
                    }],
                )
                .unwrap(),
                parameters: vec![0],
            }],
            vec![GraphParameter {
                role: ParameterRole::Gain,
                shape: vec![2],
                values: vec![2.; 2],
            }],
        )
    };
    let definition = GraphDefinition::new(
        NdLayout::contiguous(&[1, rows, 2]).unwrap(),
        stages,
        parameters,
    )
    .unwrap();
    let mut g = ResidentGraphAutograd::new(
        runtime,
        definition,
        Default::default(),
        MatmulKernel::Scalar,
        Default::default(),
    )
    .unwrap();
    g.upload(&vec![1.; rows * 2]).unwrap();
    // A single-stage VJP needs no graph-owned gradient buffers at all.
    assert!(g.graph.raw_gradients.is_empty());
    assert!(g.graph.gradients.input.is_none());
    assert!(g.graph.gradients.stages.is_empty());
    g
}

fn backward(g: &mut ResidentGraphAutograd, f: &GraphForward, seed: f32) -> GraphGradients {
    let seed = g
        .tensor_device()
        .upload(
            g.output_layout().shape(),
            &vec![seed; g.output_layout().len()],
        )
        .unwrap();
    g.backward(f, &seed).unwrap()
}

fn check(gradients: &GraphGradients, rows: usize, dense: bool, seed: f32) {
    assert_eq!(
        gradients.input.snapshot().unwrap().read().unwrap(),
        vec![if dense { 3. * seed } else { 2. * seed }; rows * 2]
    );
    for p in &gradients.parameters {
        assert_eq!(
            p.snapshot().unwrap().read().unwrap(),
            vec![rows as f32 * seed; p.layout().len()]
        );
    }
}

#[test]
fn linear_identity_keeps_subnormal_seeds_and_distinct_invalid_masks() {
    let Some(runtime) = runtime() else { return };
    let mut g = graph(runtime, 2, true);
    let Node::Linear {
        tape,
        backward: passes,
        ..
    } = &g.graph.nodes[0]
    else {
        unreachable!()
    };
    assert!(tape.is_none());
    assert_eq!(passes.len(), 3);
    let f = g.forward().unwrap();
    let tiny = backward(&mut g, &f, f32::from_bits(1)).parameters[1]
        .snapshot()
        .unwrap()
        .read()
        .unwrap();
    assert_eq!(tiny.iter().map(|v| v.to_bits()).collect::<Vec<_>>(), [2; 3]);

    // Inject directly into private scratch: public uploads reject non-finites.
    // The other case overflows only in reduction, not in the input check.
    assert!(g.cotangent_scratch.is_none());
    let scratch = g.pointwise_seed().unwrap();
    for (seed, expected) in [(f32::INFINITY, 1024 | 2048), (f32::MAX, 2048)] {
        let submission = g.check_backward(&f).unwrap();
        let encoder = g.begin_backward();
        g.tensor_device().runtime().context().queue().write_buffer(
            &scratch,
            0,
            bytemuck::cast_slice(&[seed; 6]),
        );
        let out = g
            .submit_backward(&f, submission, encoder, &scratch)
            .unwrap();
        let raw = readback::capture_new(
            g.tensor_device().runtime().context(),
            &[&g.graph.validation],
        )
        .unwrap()
        .read()
        .unwrap();
        let flags = u32::from_le_bytes(raw[..4].try_into().unwrap());
        assert_eq!(flags & (1024 | 2048), expected);
        for t in std::iter::once(&out.input).chain(&out.parameters) {
            assert!(matches!(
                t.snapshot().unwrap().read(),
                Err(TensorError::NonFinite)
            ));
        }
    }
    check(&backward(&mut g, &f, 1.), 2, true, 1.);
}

#[test]
fn terminal_linear_borrows_only_seed_prefix_and_refreshes_all_bindings() {
    let Some(runtime) = runtime() else { return };
    let mut g = graph(runtime, 2, true);
    let d = g.tensor_device().clone();
    let f = g.forward().unwrap();
    assert!(g.cotangent_scratch.is_none());
    let scratch = g.pointwise_seed().unwrap();
    let sentinel = [0x7fc0_0123u32; 6];
    let context = d.runtime().context();
    context
        .queue()
        .write_buffer(&scratch, 0, bytemuck::cast_slice(&sentinel));

    // As in the fused QKV VJP, the contiguous projection is only a prefix.
    let prefix = d
        .upload(&[9], &[1., 2., 3., 4., 5., 6., 77., 88., 99.])
        .unwrap()
        .narrow(0, 0, 6)
        .unwrap()
        .reshape(&[1, 2, 3])
        .unwrap();
    let first = g.backward(&f, &prefix).unwrap();
    let read = |t: &ResidentTensor| t.snapshot().unwrap().read().unwrap();
    assert_eq!(read(&first.input), [6., 6., 15., 15.]);
    assert_eq!(read(&first.parameters[0]), [5., 7., 9., 5., 7., 9.]);
    assert_eq!(read(&first.parameters[1]), [5., 7., 9.]);
    drop(first);

    // Reuse the same output version with a different storage, stride and offset.
    let strided = d
        .upload(&[1, 3, 3], &[77., -1., 4., 88., -2., 5., 99., -3., 6.])
        .unwrap()
        .narrow(2, 1, 2)
        .unwrap()
        .permute(&[0, 2, 1])
        .unwrap();
    let second = g.backward(&f, &strided).unwrap();
    assert_eq!((g.outputs.allocations, g.outputs.reuses), (1, 1));
    assert_eq!(read(&second.input), [-6., -6., 15., 15.]);
    assert_eq!(read(&second.parameters[0]), [3.; 6]);
    assert_eq!(read(&second.parameters[1]), [3.; 3]);
    drop(second);

    // A numerically masked failure must propagate even without the value copy.
    let huge = d.upload(&[1, 2, 3], &[f32::MAX; 6]).unwrap();
    let bad = huge
        .mul(&d.upload(&[], &[-2.]).unwrap())
        .unwrap()
        .relu()
        .unwrap();
    let rejected = g.backward(&f, &bad).unwrap();
    check(&backward(&mut g, &f, 1.), 2, true, 1.);
    for t in std::iter::once(&rejected.input).chain(&rejected.parameters) {
        assert!(matches!(
            t.snapshot().unwrap().read(),
            Err(TensorError::NonFinite)
        ));
    }
    let raw = readback::capture_new(context, &[&scratch])
        .unwrap()
        .read()
        .unwrap();
    assert_eq!(raw.as_slice(), bytemuck::cast_slice::<u32, u8>(&sentinel));
}

#[test]
fn terminal_seed_drives_the_preceding_linear_through_intermediate_dx() {
    let Some(runtime) = runtime() else { return };
    let parameter = |role, shape, values| GraphParameter {
        role,
        shape,
        values,
    };
    let definition = GraphDefinition::new(
        NdLayout::contiguous(&[1, 2, 2]).unwrap(),
        vec![
            GraphStage::Linear {
                weight: 0,
                bias: 1,
                gelu: false,
            },
            GraphStage::Linear {
                weight: 2,
                bias: 3,
                gelu: false,
            },
        ],
        vec![
            parameter(ParameterRole::Weight, vec![2, 2], vec![1., 2., 3., 4.]),
            parameter(ParameterRole::Bias, vec![2], vec![0.; 2]),
            parameter(
                ParameterRole::Weight,
                vec![2, 3],
                vec![1., 0., -1., 0., 1., 2.],
            ),
            parameter(ParameterRole::Bias, vec![3], vec![0.; 3]),
        ],
    )
    .unwrap();
    let mut g = ResidentGraphAutograd::new(
        runtime,
        definition,
        Default::default(),
        MatmulKernel::Register2x2,
        Default::default(),
    )
    .unwrap();
    g.upload(&[1., 0., 0., 1.]).unwrap();
    let f = g.forward().unwrap();
    let seed = g
        .tensor_device()
        .upload(&[1, 2, 3], &[1., 2., 3., 4., 5., 6.])
        .unwrap();
    let out = g.backward(&f, &seed).unwrap();
    let read = |t: &ResidentTensor| t.snapshot().unwrap().read().unwrap();
    assert!(g.graph.gradients.input.is_none());
    assert_eq!(g.graph.gradients.stages.len(), 1);
    assert_eq!(read(&out.input), [14., 26., 32., 62.]);
    assert_eq!(read(&out.parameters[0]), [-2., 8., -2., 17.]);
    assert_eq!(read(&out.parameters[1]), [-4., 25.]);
    assert_eq!(read(&out.parameters[2]), [13., 17., 21., 18., 24., 30.]);
    assert_eq!(read(&out.parameters[3]), [5., 7., 9.]);
}

#[test]
fn direct_vjp_reuses_owning_destinations_not_terminal_scratch() {
    let Some(runtime) = runtime() else {
        return;
    };
    for dense in [true, false] {
        // Nonbroadcast, one-pass and two-pass pointwise reductions, and GEMM tails.
        for rows in [1, 3, 258] {
            let mut g = graph(runtime.clone(), rows, dense);
            let f = g.forward().unwrap();
            let first = backward(&mut g, &f, 1.);
            let pending = first.input.snapshot().unwrap();
            let held = first.parameters[0]
                .reshape(&[first.parameters[0].layout().len()])
                .unwrap();
            drop(first);
            let bad = backward(&mut g, &f, f32::MAX);
            let bad_reads: Vec<_> = std::iter::once(&bad.input)
                .chain(&bad.parameters)
                .map(|t| t.snapshot().unwrap())
                .collect();
            let bad_consumer = bad
                .input
                .mul(&g.tensor_device().upload(&[], &[0.]).unwrap())
                .unwrap()
                .snapshot()
                .unwrap();
            drop(bad);
            let zero = backward(&mut g, &f, 0.);
            check(&zero, rows, dense, 0.);
            drop(zero);
            let recovered = backward(&mut g, &f, 2.);
            assert_eq!((g.outputs.allocations, g.outputs.reuses), (2, 2));
            check(&recovered, rows, dense, 2.);
            assert!(g.graph.raw_gradients.is_empty());
            assert!(g.graph.gradients.input.is_none());
            assert!(g.graph.gradients.stages.is_empty());
            drop(g);
            assert_eq!(
                pending.read().unwrap(),
                vec![if dense { 3. } else { 2. }; rows * 2]
            );
            assert_eq!(
                held.snapshot().unwrap().read().unwrap(),
                vec![rows as f32; held.layout().len()]
            );
            check(&recovered, rows, dense, 2.);
            for read in bad_reads.into_iter().chain([bad_consumer]) {
                assert!(matches!(read.read(), Err(TensorError::NonFinite)));
            }
        }
    }
}

#[test]
fn owning_vjp_skips_raw_storage_and_matches_fixed_training() {
    use st_kernel_contracts::topos_resonator::ToposResonatorKernel;

    let Some(runtime) = runtime() else { return };
    // Direct, single-reduction and two-reduction pointwise/Topos destinations.
    for rows in [1, 3, 257] {
        let vector = |role, values| GraphParameter {
            role,
            shape: vec![3],
            values,
        };
        let definition = GraphDefinition::new(
            NdLayout::contiguous(&[rows, 2]).unwrap(),
            vec![
                GraphStage::Linear {
                    weight: 0,
                    bias: 1,
                    gelu: true,
                },
                GraphStage::LayerNorm {
                    gain: 2,
                    bias: 3,
                    epsilon: 1e-5,
                },
                GraphStage::Pointwise {
                    chain: PointwiseChain::new(
                        2,
                        vec![PointwiseStep::named("multiply", Some(1)).unwrap()],
                    )
                    .unwrap(),
                    parameters: vec![4],
                },
                GraphStage::ToposResonator {
                    gate: 5,
                    kernel: ToposResonatorKernel::new(0.2, 1., 0.3, 5).unwrap(),
                    max_volume: rows * 3,
                },
            ],
            vec![
                GraphParameter {
                    role: ParameterRole::Weight,
                    shape: vec![2, 3],
                    values: vec![1., -0.5, 0.125, -0.25, 1., 0.75],
                },
                vector(ParameterRole::Bias, vec![0.25, 0.5, -0.125]),
                vector(ParameterRole::Gain, vec![1., 0.75, -1.]),
                vector(ParameterRole::Bias, vec![0.125, 0., 0.25]),
                vector(ParameterRole::Gain, vec![0.25, -1., 0.75]),
                vector(ParameterRole::Gate, vec![0.5, 0.75, -0.25]),
            ],
        )
        .unwrap();
        let x: Vec<_> = (0..rows * 2).map(|i| (i % 13) as f32 / 8. - 0.5).collect();
        let mut fixed = ResidentGraphTraining::new(
            runtime.clone(),
            definition.clone(),
            GraphGradientPolicy::Exact,
            Default::default(),
            MatmulKernel::Scalar,
            Default::default(),
        )
        .unwrap();
        fixed.upload_batch(&x, &vec![0.25; rows * 3]).unwrap();
        assert!(fixed.activations.input.is_some());
        assert_eq!(fixed.activations.stages.len(), fixed.stage_count());
        assert!(fixed.gradients.input.is_some());
        assert_eq!(fixed.gradients.stages.len(), fixed.stage_count());
        fixed.step(0.03125).unwrap();
        let expected = fixed.state_snapshot().unwrap().read().unwrap();
        // Reuse the actual GPU MSE seed rather than rounding it on the host.
        let seed = fixed
            .device
            .capture(
                fixed.output_layout(),
                &fixed.gradients[fixed.stage_count()],
                &fixed.validation,
            )
            .unwrap();
        let mut frozen = ResidentGraphAutograd::new(
            runtime.clone(),
            definition.clone(),
            Default::default(),
            MatmulKernel::Scalar,
            Default::default(),
        )
        .unwrap();
        assert!(frozen.graph.raw_gradients.is_empty());
        frozen.upload(&x).unwrap();
        let forward = frozen.forward().unwrap();
        let gradients = frozen.backward(&forward, &seed).unwrap();
        assert!(frozen.graph.activations.input.is_some());
        assert_eq!(
            frozen.graph.activations.stages.len(),
            frozen.stage_count() - 1
        );
        assert!(frozen.graph.gradients.input.is_none());
        assert_eq!(
            frozen.graph.gradients.stages.len(),
            frozen.stage_count() - 1
        );
        assert!(frozen.cotangent_scratch.is_none());
        let read = |t: &ResidentTensor| t.snapshot().unwrap().read().unwrap();
        assert_eq!(read(gradients.input_gradient()), expected.input_gradient);
        assert_eq!(gradients.parameter_gradients().len(), 6);
        assert_eq!(expected.raw_gradients.len(), 6);
        for (actual, reference) in gradients
            .parameter_gradients()
            .iter()
            .zip(&expected.raw_gradients)
        {
            assert_eq!(&read(actual), reference);
        }
        assert!(frozen.graph.raw_gradients.is_empty());

        // A missing second affine pass must not expose the first VJP's values.
        drop(gradients);
        frozen.outputs.omit_affine = true;
        let omitted = backward(&mut frozen, &forward, 0.);
        assert!(frozen.outputs.reuses > 0);
        for tensor in std::iter::once(&omitted.input).chain(&omitted.parameters) {
            assert!(matches!(
                tensor.snapshot().unwrap().read(),
                Err(TensorError::NonFinite)
            ));
        }
        drop(omitted);
        frozen.outputs.omit_affine = false;
        let recovered = backward(&mut frozen, &forward, 0.);
        assert_eq!(read(&recovered.parameters[3]), vec![0.; 3]);

        let mut learner = ResidentGraphLearner::new(
            runtime.clone(),
            definition,
            GraphGradientPolicy::Exact,
            Default::default(),
            MatmulKernel::Scalar,
            Default::default(),
        )
        .unwrap();
        learner.upload(&x).unwrap();
        let forward = learner.forward().unwrap();
        let gradients = learner.backward(&forward, &seed).unwrap();
        learner.sgd(&gradients, 0.03125).unwrap();
        learner.update_snapshot().unwrap().read().unwrap();
        let updated = learner.parameter_snapshot().unwrap().read().unwrap();
        assert_eq!(updated.parameters().len(), 6);
        for (actual, reference) in updated.parameters().iter().zip(expected.graph.parameters()) {
            assert_eq!(actual.values, reference.values);
        }
    }
}

#[test]
fn direct_vjp_busy_versions_spill_and_zero_retention_never_reuses() {
    let Some(runtime) = runtime() else {
        return;
    };
    for dense in [true, false] {
        let mut g = graph(runtime.clone(), 258, dense);
        let f = g.forward().unwrap();
        let mut retained: Vec<_> = (1..=6).map(|i| backward(&mut g, &f, i as f32)).collect();
        assert_eq!(g.outputs.versions.len(), 4);
        assert_eq!((g.outputs.allocations, g.outputs.reuses), (6, 0));
        drop(retained.remove(0));
        let reused = backward(&mut g, &f, 7.);
        assert_eq!((g.outputs.allocations, g.outputs.reuses), (6, 1));
        drop(g);
        for (i, version) in retained.iter().enumerate() {
            check(version, 258, dense, (i + 2) as f32);
        }
        check(&reused, 258, dense, 7.);
        let mut g = graph(runtime.clone(), 3, dense);
        g.outputs.limit = 0;
        let f = g.forward().unwrap();
        for _ in 0..8 {
            drop(backward(&mut g, &f, 1.));
        }
        assert!(g.outputs.versions.is_empty());
        assert_eq!((g.outputs.allocations, g.outputs.reuses), (8, 0));
    }
}
