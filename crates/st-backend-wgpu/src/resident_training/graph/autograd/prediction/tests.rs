use super::*;
use st_kernel_contracts::pointwise::{PointwiseChain, PointwiseStep};

mod direct;
mod input;
mod residual;

fn runtime() -> Option<WgpuRuntime> {
    runtime::resident_test_runtime("graph.prediction.tests")
}

fn definition(rows: usize, kind: usize) -> GraphDefinition {
    let dense = GraphStage::Linear {
        weight: 0,
        bias: 1,
        gelu: kind == 1 || kind == 4,
    };
    let pointwise = |parameters, inputs, steps: &[(&str, Option<usize>)]| GraphStage::Pointwise {
        chain: PointwiseChain::new(
            inputs,
            steps
                .iter()
                .map(|(op, rhs)| PointwiseStep::named(op, *rhs).unwrap())
                .collect(),
        )
        .unwrap(),
        parameters,
    };
    let mut parameters = vec![
        GraphParameter {
            role: ParameterRole::Weight,
            shape: vec![2, 2],
            values: vec![2., 0., 0., 2.],
        },
        GraphParameter {
            role: ParameterRole::Bias,
            shape: vec![2],
            values: vec![0.; 2],
        },
    ];
    let stages = match kind {
        0 | 1 => vec![dense],
        2 => {
            parameters.clear();
            parameters.push(GraphParameter {
                role: ParameterRole::Gain,
                shape: vec![2],
                values: vec![2.; 2],
            });
            vec![pointwise(
                vec![0],
                2,
                &[("multiply", Some(1)), ("relu", None)],
            )]
        }
        3 => vec![dense, pointwise(vec![], 1, &[("relu", None)])],
        4 => vec![pointwise(vec![], 1, &[("add", Some(0))]), dense],
        _ => unreachable!(),
    };
    GraphDefinition::new(
        NdLayout::contiguous(&[1, rows, 2]).unwrap(),
        stages,
        parameters,
    )
    .unwrap()
}

fn tape(runtime: WgpuRuntime, rows: usize, kind: usize) -> ResidentGraphAutograd {
    ResidentGraphAutograd::new(
        runtime,
        definition(rows, kind),
        Default::default(),
        MatmulKernel::Register2x2,
        Default::default(),
    )
    .unwrap()
}

fn read(tensor: &ResidentTensor) -> Vec<f32> {
    tensor.snapshot().unwrap().read().unwrap()
}

// Keep a separate fixed MSE workspace as the terminal-scratch oracle.
fn fixed_tape(runtime: WgpuRuntime, rows: usize, kind: usize) -> ResidentGraphAutograd {
    let graph = ResidentGraphTraining::new(
        runtime,
        definition(rows, kind),
        GraphGradientPolicy::Exact,
        Default::default(),
        MatmulKernel::Register2x2,
        Default::default(),
    )
    .unwrap();
    ResidentGraphAutograd::from_prepared(graph).unwrap()
}

#[test]
fn embedding_sum_store_guard_reaches_both_readers_and_table_pullbacks() {
    use crate::resident_tensor::TensorDevice;

    let Some(runtime) = runtime() else { return };
    let mut geometry = tape(runtime.clone(), 8, 0);
    let mut block = tape(runtime.clone(), 8, 0);
    let normal = geometry.tensor_device().clone();
    let faulty = TensorDevice::missing_residual_store_for_test(runtime);
    let seed = normal.upload(&[1, 8, 2], &[1.; 16]).unwrap();
    let rejected = |t: &ResidentTensor| {
        assert!(matches!(
            t.snapshot().unwrap().read(),
            Err(crate::resident_tensor::TensorError::NonFinite)
        ));
    };
    // The injected kernel drops the last store, not the completion flag.
    // A missing zero on cancellation must remain numerically admissible.
    for (device, offset, valid) in [
        (&faulty, 1., false),
        (&faulty, -1., true),
        (&normal, 1., true),
    ] {
        let tokens = device
            .upload_embedding_indices(&[1, 8], 2, &[0, 1].repeat(4))
            .unwrap();
        let positions = device
            .upload_embedding_indices(&[1, 8], 8, &(0..8).collect::<Vec<_>>())
            .unwrap();
        let token = device
            .upload(&[2, 2], &[1.; 4])
            .unwrap()
            .embedding(&tokens)
            .unwrap();
        let position = device
            .upload(&[8, 2], &[offset; 16])
            .unwrap()
            .embedding(&positions)
            .unwrap();
        let sum = token
            .prediction()
            .residual_add(position.prediction())
            .unwrap();
        geometry.set_input_tensor(&sum).unwrap();
        block.set_input_tensor(&sum).unwrap();
        let a = geometry.forward().unwrap();
        let b = block.forward().unwrap();
        if valid {
            assert_eq!(read(&sum), [1. + offset; 16]);
        } else {
            rejected(&sum);
        }
        for (graph, pass) in [(&mut geometry, &a), (&mut block, &b)] {
            let gradients = graph.backward(pass, &seed).unwrap();
            let dt = token.backward(gradients.input_gradient()).unwrap();
            let dp = position.backward(gradients.input_gradient()).unwrap();
            if valid {
                assert_eq!(read(pass.prediction()), [2. * (1. + offset); 16]);
                assert_eq!(read(&dt), [8.; 4]);
                assert_eq!(read(&dp), [2.; 16]);
            } else {
                rejected(pass.prediction());
                rejected(gradients.input_gradient());
                rejected(&dt);
                rejected(&dp);
            }
        }
    }
}

fn reference(g: &ResidentGraphAutograd) -> Vec<f32> {
    let graph = &g.graph;
    assert!(graph.activations.input.is_some());
    assert_eq!(graph.activations.stages.len(), graph.stage_count());
    let context = g.tensor_device().runtime().context();
    let mut encoder = context.device().create_command_encoder(&Default::default());
    encoder.clear_buffer(&graph.validation, 0, None);
    encoder.clear_buffer(&graph.pointwise_flags, 0, None);
    graph.encode_forward(&mut encoder, &mut Default::default());
    let output = g
        .tensor_device()
        .capture_into(
            &mut encoder,
            g.output_layout(),
            &graph.activations[graph.stage_count()],
            &graph.validation,
        )
        .unwrap();
    context.queue().submit(Some(encoder.finish()));
    read(&output)
}

#[test]
fn owning_predictions_bypass_terminal_scratch_and_preserve_the_vjp_tape() {
    let Some(runtime) = runtime() else { return };
    for kind in 0..5 {
        for rows in [1, 3, 258] {
            let mut g = tape(runtime.clone(), rows, kind);
            let device = g.tensor_device().clone();
            let source = device
                .upload(
                    &[2, 1, rows + 1],
                    &[vec![-0.25; rows + 1], vec![0.5; rows + 1]].concat(),
                )
                .unwrap()
                .narrow(2, 1, rows)
                .unwrap()
                .permute(&[1, 2, 0])
                .unwrap();
            g.set_input_tensor(&source).unwrap();
            let mut fixed = fixed_tape(runtime.clone(), rows, kind);
            fixed.set_input_tensor(&source).unwrap();
            let expected = reference(&fixed);
            let scratch = &fixed.graph.activations[fixed.stage_count()];
            device.runtime().context().queue().write_buffer(
                scratch,
                0,
                bytemuck::cast_slice(&vec![f32::NAN; g.output_layout().len()]),
            );
            let first = g.forward().unwrap();
            let fixed_forward = fixed.forward().unwrap();
            assert_eq!(read(first.prediction()), expected);
            assert_eq!(read(fixed_forward.prediction()), expected);
            let seed = device
                .upload(
                    g.output_layout().shape(),
                    &vec![0.5; g.output_layout().len()],
                )
                .unwrap();
            let direct = g.backward(&first, &seed).unwrap();
            let actual: Vec<_> = std::iter::once(direct.input_gradient())
                .chain(direct.parameter_gradients())
                .map(read)
                .collect();
            // No terminal-value copy or producer touched the old destination.
            let context = device.runtime().context();
            let mut encoder = context.device().create_command_encoder(&Default::default());
            let untouched = device
                .capture_into(
                    &mut encoder,
                    g.output_layout(),
                    &fixed.graph.activations[fixed.stage_count()],
                    &fixed.graph.validation,
                )
                .unwrap();
            context.queue().submit(Some(encoder.finish()));
            assert!(matches!(
                untouched.snapshot().unwrap().read(),
                Err(TensorError::NonFinite)
            ));
            assert_eq!(reference(&fixed), expected);
            // Even when a fixed input-gradient buffer exists, an owning
            // backward must leave it alone and write the result version.
            let poison = vec![0x7fc0_0026u32; g.input_layout().len()];
            context.queue().write_buffer(
                &fixed.graph.gradients[0],
                0,
                bytemuck::cast_slice(&poison),
            );
            let legacy_tape = fixed.backward(&fixed_forward, &seed).unwrap();
            let raw = readback::capture_new(context, &[&fixed.graph.gradients[0]])
                .unwrap()
                .read()
                .unwrap();
            assert_eq!(raw.as_slice(), bytemuck::cast_slice::<u32, u8>(&poison));
            assert_eq!(
                actual,
                std::iter::once(legacy_tape.input_gradient())
                    .chain(legacy_tape.parameter_gradients())
                    .map(read)
                    .collect::<Vec<_>>()
            );
            assert_eq!(g.predictions.allocations, 1);
        }
    }
}

#[test]
fn prediction_views_pin_versions_and_pending_reads_survive_reuse() {
    let Some(runtime) = runtime() else { return };
    for kind in 0..5 {
        let mut g = tape(runtime.clone(), 3, kind);
        g.upload(&[0.5; 6]).unwrap();
        let mut fixed = fixed_tape(runtime.clone(), 3, kind);
        fixed.upload(&[0.5; 6]).unwrap();
        let expected = reference(&fixed);
        let first = g.forward().unwrap();
        let view = first.prediction().reshape(&[6]).unwrap();
        let pending = first.prediction().snapshot().unwrap();
        drop(first);
        g.upload(&[0.; 6]).unwrap();
        drop(g.forward().unwrap());
        let next = g.forward().unwrap();
        assert_eq!((g.predictions.allocations, g.predictions.reuses), (2, 1));
        assert_eq!(read(next.prediction()), vec![0.; 6]);
        drop(g);
        assert_eq!(pending.read().unwrap(), expected);
        assert_eq!(read(&view), expected);
        assert_eq!(read(next.prediction()), vec![0.; 6]);
    }
}

#[test]
fn prediction_guards_survive_masking_and_recycled_versions_recover() {
    let Some(runtime) = runtime() else { return };
    for kind in 0..5 {
        let mut g = tape(runtime.clone(), 3, kind);
        g.upload(&[f32::MAX; 6]).unwrap();
        let bad = g.forward().unwrap();
        let pending = bad.prediction().snapshot().unwrap();
        let zero = g.tensor_device().upload(&[], &[0.]).unwrap();
        let masked = bad.prediction().mul(&zero).unwrap();
        drop(bad);
        g.upload(&[0.; 6]).unwrap();
        let good = g.forward().unwrap();
        assert_eq!((g.predictions.allocations, g.predictions.reuses), (1, 1));
        assert_eq!(read(good.prediction()), vec![0.; 6]);
        let d = g.tensor_device();
        let huge = d.upload(&[1, 3, 2], &[f32::MAX; 6]).unwrap();
        let poisoned = huge
            .mul(&d.upload(&[], &[-2.]).unwrap())
            .unwrap()
            .relu()
            .unwrap();
        g.set_input_tensor(&poisoned).unwrap();
        let inherited = g.forward().unwrap();
        let seed = zero.broadcast_to(&[1, 3, 2]).unwrap();
        let gradients = g.backward(&inherited, &seed).unwrap();
        drop(g);
        assert!(matches!(pending.read(), Err(TensorError::NonFinite)));
        for tensor in [&masked, inherited.prediction(), gradients.input_gradient()]
            .into_iter()
            .chain(gradients.parameter_gradients())
        {
            assert!(matches!(
                tensor.snapshot().unwrap().read(),
                Err(TensorError::NonFinite)
            ));
        }
        assert_eq!(read(good.prediction()), vec![0.; 6]);
    }
}

#[test]
fn unfinished_add_rejects_graph_updates_but_true_cancellation_trains() {
    let Some(runtime) = runtime() else { return };
    // Cover both live-lane counting and a partial second workgroup.
    for rows in [8, 129] {
        check_add_updates(runtime.clone(), rows);
    }
}

fn check_add_updates(runtime: WgpuRuntime, rows: usize) {
    use crate::resident_tensor::INVALID_TENSOR_FLAG;
    use crate::resident_training::parameters::ResidentParameters;
    use st_kernel_contracts::adamw::{AdamWConfig, AdamWStep};
    use st_kernel_contracts::elementwise::ElementwiseOp;

    let mut graph = tape(runtime, rows, 0);
    let device = graph.tensor_device().clone();
    let ones = device.upload(&[1, rows, 2], &vec![1.; rows * 2]).unwrap();
    let minus_one = device.upload(&[], &[-1.]).unwrap();
    let mut encoder = device
        .runtime()
        .context()
        .device()
        .create_command_encoder(&Default::default());
    let missing = ones
        .apply_into(&mut encoder, ElementwiseOp::Add, Some(&minus_one))
        .unwrap();
    drop(encoder);
    let zero = ones.add(&minus_one).unwrap();

    for adamw in [false, true] {
        let mut owner = ResidentParameters::new(vec![
            device.upload(&[2, 2], &[2., 0., 0., 2.]).unwrap(),
            device.upload(&[2], &[0.; 2]).unwrap(),
        ])
        .unwrap();
        if adamw {
            owner
                .enable_adamw(AdamWConfig::new(0.9, 0.999, 1e-5).unwrap())
                .unwrap();
        }
        // Reject both before and after a valid step. Resetting the owner to
        // zero would otherwise look like a successful rollback.
        let mut accepted_bias = vec![0.; 2];
        let mut accepted_state = None;
        for (input, complete) in [(&missing, false), (&zero, true), (&missing, false)] {
            let snapshot = owner.snapshot();
            graph.set_parameter_tensors(snapshot.values()).unwrap();
            graph.set_input_tensor(input).unwrap();
            let forward = graph.forward().unwrap();
            let vjp = graph.backward(&forward, &ones).unwrap();
            let gradients = snapshot
                .bind_gradients(vjp.parameter_gradients().to_vec())
                .unwrap();
            // Freeze the first tensor, but still validate its derivative.
            let update = if adamw {
                owner
                    .adamw_with_steps(
                        &gradients,
                        &[
                            AdamWStep::new(0., 0.).unwrap(),
                            AdamWStep::new(0.125, 0.).unwrap(),
                        ],
                    )
                    .unwrap()
            } else {
                owner.sgd_with_rates(&gradients, &[0., 0.125]).unwrap()
            };
            let plain = update.snapshot().unwrap().read();
            let paired = update.snapshot_with_scalar(&minus_one).unwrap().read();
            let after = owner.snapshot();
            assert_eq!(read(&after.values()[0]), [2., 0., 0., 2.]);
            if complete {
                assert_eq!(plain.unwrap(), 2);
                assert_eq!(paired.unwrap(), (2, -1.));
                accepted_bias = read(&after.values()[1]);
                assert!(accepted_bias.iter().all(|v| *v < 0.));
            } else {
                for result in [plain, paired.map(|v| v.0)] {
                    assert!(matches!(
                        result,
                        Err(TrainingError::Rejected {
                            stage: 0,
                            flags: INVALID_TENSOR_FLAG
                        })
                    ));
                }
                assert_eq!(read(&after.values()[1]), accepted_bias);
            }
            if adamw {
                let state = owner.adamw_snapshot().unwrap().unwrap().read().unwrap();
                assert_eq!(state.slots[0].steps, 0);
                if complete {
                    let bias = &state.slots[1];
                    assert_eq!(bias.steps, 1);
                    assert!(bias.first.iter().chain(&bias.second).all(|v| *v > 0.));
                    accepted_state = Some(state);
                } else if let Some(expected) = &accepted_state {
                    assert_eq!(&state, expected);
                } else {
                    assert_eq!(state.slots[1].steps, 0);
                    for slot in state.slots {
                        assert!(slot.first.iter().chain(&slot.second).all(|v| *v == 0.));
                    }
                }
            }
        }
    }
}

#[test]
fn prediction_retention_is_bounded_and_input_aliases_do_not_recycle() {
    let Some(runtime) = runtime() else { return };
    let mut g = tape(runtime.clone(), 3, 0);
    g.upload(&[1.; 6]).unwrap();
    let held: Vec<_> = (0..6).map(|_| g.forward().unwrap()).collect();
    assert_eq!(g.predictions.versions.len(), 4);
    assert_eq!((g.predictions.allocations, g.predictions.reuses), (6, 0));
    for f in &held {
        assert_eq!(read(f.prediction()), vec![2.; 6]);
    }
    drop(held);
    let f = g.forward().unwrap();
    g.set_input_tensor(f.prediction()).unwrap();
    drop(f);
    let next = g.forward().unwrap();
    assert_eq!(read(next.prediction()), vec![4.; 6]);
    assert!(!next
        .prediction()
        .shares_storage_with(g.input.source().unwrap()));
    let mut g = tape(runtime, 3, 0);
    g.predictions.limit = 0;
    g.upload(&[1.; 6]).unwrap();
    for _ in 0..8 {
        drop(g.forward().unwrap());
    }
    assert!(g.predictions.versions.is_empty());
    assert_eq!((g.predictions.allocations, g.predictions.reuses), (8, 0));
}
