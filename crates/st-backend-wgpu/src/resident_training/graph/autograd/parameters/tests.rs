use super::*;

#[test]
fn dense_bias_reduction_retains_cancellation_residuals() {
    if std::env::var("SPIRALTORCH_RUN_WGPU_RUNTIME_TESTS").as_deref() != Ok("1") {
        return;
    }
    let (runtime, _) = runtime::ensure_default_runtime_blocking("graph.bias.cancellation").unwrap();
    let definition = GraphDefinition::new(
        NdLayout::contiguous(&[3, 1]).unwrap(),
        vec![GraphStage::Linear {
            weight: 0,
            bias: 1,
            gelu: false,
        }],
        vec![
            GraphParameter {
                role: ParameterRole::Weight,
                shape: vec![1, 3],
                values: vec![0.; 3],
            },
            GraphParameter {
                role: ParameterRole::Bias,
                shape: vec![3],
                values: vec![0.; 3],
            },
        ],
    )
    .unwrap();
    let mut graph = ResidentGraphAutograd::new(
        runtime,
        definition,
        Default::default(),
        MatmulKernel::Scalar,
        Default::default(),
    )
    .unwrap();
    graph.upload(&[0.; 3]).unwrap();
    let tiny = 2f32.powi(-25);
    let large = 2f32.powi(24);
    let seed = graph
        .tensor_device()
        .upload(&[3, 3], &[1., large, 1., tiny, 1., -1., -1., -large, tiny])
        .unwrap();
    let forward = graph.forward().unwrap();
    let gradients = graph.backward(&forward, &seed).unwrap();
    let actual = gradients.parameter_gradients()[1]
        .snapshot()
        .unwrap()
        .read()
        .unwrap();
    assert_eq!(actual, vec![tiny, 1., tiny]);
}

#[test]
fn resident_parameter_rebinding_invalidates_tape_and_preserves_guards() {
    if std::env::var("SPIRALTORCH_RUN_WGPU_RUNTIME_TESTS").as_deref() != Ok("1") {
        return;
    }
    let (runtime, _) = runtime::ensure_default_runtime_blocking("graph.parameters").unwrap();
    assert_ne!(runtime.adapter_info().device_type, wgpu::DeviceType::Cpu);
    let definition = GraphDefinition::new(
        NdLayout::contiguous(&[1, 2]).unwrap(),
        vec![GraphStage::Linear {
            weight: 0,
            bias: 1,
            gelu: false,
        }],
        vec![
            GraphParameter {
                role: ParameterRole::Weight,
                shape: vec![2, 2],
                values: vec![1., 0., 0., 1.],
            },
            GraphParameter {
                role: ParameterRole::Bias,
                shape: vec![2],
                values: vec![0.; 2],
            },
        ],
    )
    .unwrap();
    let mut graph = ResidentGraphAutograd::new(
        runtime,
        definition,
        Default::default(),
        MatmulKernel::Scalar,
        Default::default(),
    )
    .unwrap();
    graph.upload(&[1., 2.]).unwrap();
    let device = graph.tensor_device().clone();
    let seed = device.upload(&[1, 2], &[1., 1.]).unwrap();
    let original = graph.forward().unwrap();
    assert!(matches!(
        graph.set_parameter_tensors(&[]),
        Err(TrainingError::ParameterLayout)
    ));
    graph.backward(&original, &seed).unwrap();
    let replacement = device.upload(&[2, 2], &[2.0; 4]).unwrap();
    assert!(matches!(
        graph.set_parameter_tensors(&[
            replacement.clone(),
            device.upload(&[1, 2], &[0.0; 2]).unwrap(),
        ]),
        Err(TrainingError::ParameterLayout)
    ));
    let other = TensorDevice::new(
        pollster::block_on(WgpuRuntime::request_headless("graph.parameters.other")).unwrap(),
    )
    .unwrap();
    assert!(matches!(
        graph.set_parameter_tensors(&[replacement, other.upload(&[2], &[0.0; 2]).unwrap()]),
        Err(TrainingError::Tensor(
            crate::resident_tensor::TensorError::DeviceMismatch
        ))
    ));
    let preserved = graph.backward(&original, &seed).unwrap();
    assert_eq!(
        preserved
            .input_gradient()
            .snapshot()
            .unwrap()
            .read()
            .unwrap(),
        vec![1.0; 2]
    );
    let weight = device
        .upload(&[2, 2], &[2., 4., 3., 5.])
        .unwrap()
        .permute(&[1, 0])
        .unwrap();
    let bias = device
        .upload(&[3], &[99., 1., -1.])
        .unwrap()
        .narrow(0, 1, 2)
        .unwrap();
    graph
        .set_parameter_tensors(&[weight.clone(), bias.clone()])
        .unwrap();
    assert!(matches!(
        graph.backward(&original, &seed),
        Err(TrainingError::StaleForward)
    ));
    let forward = graph.forward().unwrap();
    assert_eq!(
        forward.prediction().snapshot().unwrap().read().unwrap(),
        vec![11., 12.]
    );
    let gradients = graph.backward(&forward, &seed).unwrap();
    assert_eq!(
        gradients
            .input_gradient()
            .snapshot()
            .unwrap()
            .read()
            .unwrap(),
        vec![5., 9.]
    );
    assert_eq!(
        original.prediction().snapshot().unwrap().read().unwrap(),
        vec![1., 2.]
    );
    let bad = device
        .upload(&[2], &[-f32::MAX; 2])
        .unwrap()
        .mul(&device.upload(&[2], &[2.; 2]).unwrap())
        .unwrap()
        .relu()
        .unwrap();
    graph.set_parameter_tensors(&[weight.clone(), bad]).unwrap();
    let invalid = graph.forward().unwrap();
    assert!(invalid.prediction().snapshot().unwrap().read().is_err());
    let bad_gradients = graph.backward(&invalid, &seed).unwrap();
    for tensor in
        std::iter::once(bad_gradients.input_gradient()).chain(bad_gradients.parameter_gradients())
    {
        assert!(tensor.snapshot().unwrap().read().is_err());
    }
    graph.set_parameter_tensors(&[weight, bias]).unwrap();
    let recovered = graph.forward().unwrap();
    assert_eq!(
        recovered.prediction().snapshot().unwrap().read().unwrap(),
        vec![11., 12.]
    );
    assert_eq!(
        gradients
            .input_gradient()
            .snapshot()
            .unwrap()
            .read()
            .unwrap(),
        vec![5., 9.]
    );
}

#[test]
fn resident_parameter_guards_survive_layer_norm_and_recover() {
    if std::env::var("SPIRALTORCH_RUN_WGPU_RUNTIME_TESTS").as_deref() != Ok("1") {
        return;
    }
    let (runtime, _) = runtime::ensure_default_runtime_blocking("graph.parameters.norm").unwrap();
    let definition = GraphDefinition::new(
        NdLayout::contiguous(&[1, 2]).unwrap(),
        vec![GraphStage::LayerNorm {
            gain: 0,
            bias: 1,
            epsilon: 1e-3,
        }],
        vec![
            GraphParameter {
                role: ParameterRole::Gain,
                shape: vec![2],
                values: vec![1.0; 2],
            },
            GraphParameter {
                role: ParameterRole::Bias,
                shape: vec![2],
                values: vec![0.0; 2],
            },
        ],
    )
    .unwrap();
    let mut graph = ResidentGraphAutograd::new(
        runtime,
        definition,
        Default::default(),
        MatmulKernel::Scalar,
        Default::default(),
    )
    .unwrap();
    graph.upload(&[1.0, 2.0]).unwrap();
    let device = graph.tensor_device().clone();
    let seed = device.upload(&[1, 2], &[0.5, 1.0]).unwrap();
    let gain = device.upload(&[2], &[2.0; 2]).unwrap();
    let bad_bias = device
        .upload(&[2], &[-f32::MAX; 2])
        .unwrap()
        .mul(&gain)
        .unwrap()
        .relu()
        .unwrap();
    graph
        .set_parameter_tensors(&[gain.clone(), bad_bias])
        .unwrap();
    let bad = graph.forward().unwrap();
    assert!(bad.prediction().snapshot().unwrap().read().is_err());
    let vjp = graph.backward(&bad, &seed).unwrap();
    for tensor in std::iter::once(vjp.input_gradient()).chain(vjp.parameter_gradients()) {
        assert!(tensor.snapshot().unwrap().read().is_err());
    }
    graph
        .set_parameter_tensors(&[gain, device.upload(&[2], &[0.0; 2]).unwrap()])
        .unwrap();
    let good = graph.forward().unwrap();
    assert!(good.prediction().snapshot().unwrap().read().is_ok());
    let vjp = graph.backward(&good, &seed).unwrap();
    for tensor in std::iter::once(vjp.input_gradient()).chain(vjp.parameter_gradients()) {
        assert!(tensor.snapshot().unwrap().read().is_ok());
    }
}

#[test]
fn missing_layer_norm_tail_rejects_replayed_vjps_and_preserves_adamw() {
    use crate::resident_tensor::INVALID_TENSOR_FLAG;
    use crate::resident_training::parameters::ResidentParameters;
    use st_kernel_contracts::adamw::{AdamWConfig, AdamWStep};
    use st_kernel_contracts::pointwise::{PointwiseChain, PointwiseStep};

    if std::env::var("SPIRALTORCH_RUN_WGPU_RUNTIME_TESTS").as_deref() != Ok("1") {
        return;
    }
    let (runtime, _) = runtime::ensure_default_runtime_blocking("graph.norm.tail").unwrap();
    assert_ne!(runtime.adapter_info().device_type, wgpu::DeviceType::Cpu);
    const ROWS: usize = 257;
    let shape = [ROWS, 2];
    let definition = GraphDefinition::new(
        NdLayout::contiguous(&shape).unwrap(),
        vec![
            GraphStage::Pointwise {
                chain: PointwiseChain::new(1, vec![PointwiseStep::named("relu", None).unwrap()])
                    .unwrap(),
                parameters: vec![],
            },
            GraphStage::LayerNorm {
                gain: 0,
                bias: 1,
                epsilon: 1.,
            },
        ],
        vec![
            GraphParameter {
                role: ParameterRole::Gain,
                shape: vec![2],
                values: vec![1.; 2],
            },
            GraphParameter {
                role: ParameterRole::Bias,
                shape: vec![2],
                values: vec![0.; 2],
            },
        ],
    )
    .unwrap();
    let mut graph = ResidentGraphAutograd::new(
        runtime,
        definition,
        Default::default(),
        MatmulKernel::Scalar,
        Default::default(),
    )
    .unwrap();
    let device = graph.tensor_device().clone();
    let mut owner = ResidentParameters::new(vec![
        device.upload(&[2], &[1.; 2]).unwrap(),
        device.upload(&[2], &[0.; 2]).unwrap(),
    ])
    .unwrap();
    owner
        .enable_adamw(AdamWConfig::new(0.9, 0.999, 1e-5).unwrap())
        .unwrap();
    let rate = AdamWStep::new(0.125, 0.).unwrap();
    let ones = device.upload(&shape, &[1.; ROWS * 2]).unwrap();
    let zero = device.upload(&shape, &[0.; ROWS * 2]).unwrap();
    graph.upload(&[1., 3.].repeat(ROWS)).unwrap();
    let read = |t: &ResidentTensor| t.snapshot().unwrap().read();
    let state =
        |owner: &ResidentParameters| owner.adamw_snapshot().unwrap().unwrap().read().unwrap();
    for attempt in 1..=3 {
        let before = owner.snapshot();
        let previous = state(&owner);
        graph.set_parameter_tensors(before.values()).unwrap();
        let missing = attempt == 2;
        if missing {
            // The last row retains a plausible inverse from attempt 1 unless
            // cleared. Its check must stride beyond the 256 launched lanes.
            let Node::LayerNorm(node) = &mut graph.graph.nodes[1] else {
                unreachable!()
            };
            assert_eq!(node.row_grid, [ROWS as u32, 1]);
            node.row_grid[0] -= 1;
        }
        let forward = graph.forward().unwrap();
        if missing {
            // Only the forward is short; neither VJP may lose its rejection.
            let Node::LayerNorm(node) = &mut graph.graph.nodes[1] else {
                unreachable!()
            };
            node.row_grid[0] += 1;
            let flags =
                readback::capture_new(device.runtime().context(), &[&graph.forward_validation])
                    .unwrap()
                    .read()
                    .unwrap();
            assert_eq!(
                flags.as_slice(),
                bytemuck::bytes_of(&[0u32, 1, 0, 0, 0, 0].map(u32::to_le))
            );
            assert!(matches!(
                read(forward.prediction()),
                Err(TensorError::NonFinite)
            ));
            let first = graph.backward(&forward, &ones).unwrap();
            for t in std::iter::once(first.input_gradient()).chain(first.parameter_gradients()) {
                assert!(matches!(read(t), Err(TensorError::NonFinite)));
            }
        } else {
            read(forward.prediction()).unwrap();
        }
        let vjp = graph
            .backward(&forward, if missing { &zero } else { &ones })
            .unwrap();
        let gradients = before
            .bind_gradients(vjp.parameter_gradients().to_vec())
            .unwrap();
        let receipt = owner
            .adamw(&gradients, rate)
            .unwrap()
            .snapshot()
            .unwrap()
            .read();
        let after = owner.snapshot();
        let current = state(&owner);
        assert_eq!(after.revision(), attempt);
        if missing {
            for t in std::iter::once(vjp.input_gradient()).chain(vjp.parameter_gradients()) {
                assert!(matches!(read(t), Err(TensorError::NonFinite)));
            }
            assert!(matches!(
                receipt,
                Err(TrainingError::Rejected {
                    stage: 0,
                    flags: INVALID_TENSOR_FLAG
                })
            ));
            for (old, new) in before.values().iter().zip(after.values()) {
                assert_eq!(read(old).unwrap(), read(new).unwrap());
            }
            assert_eq!(current, previous);
        } else {
            assert_eq!(receipt.unwrap(), attempt);
            for (i, slot) in current.slots.iter().enumerate() {
                assert_eq!(slot.steps, previous.slots[i].steps + 1);
                assert!(slot.first.iter().all(|v| *v != 0.));
                assert!(slot.second.iter().all(|v| *v > 0.));
                assert_ne!(
                    read(&after.values()[i]).unwrap(),
                    read(&before.values()[i]).unwrap()
                );
            }
        }
    }
}
