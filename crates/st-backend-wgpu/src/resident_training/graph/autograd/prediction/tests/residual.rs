use super::*;

fn feed_graph(runtime: WgpuRuntime, rows: usize) -> ResidentGraphAutograd {
    use ParameterRole::{Bias, Gain, Weight};
    let param = |role, shape, values| GraphParameter {
        role,
        shape,
        values,
    };
    let weights = |n: usize| (0..n).map(|i| ((i * 5 % 13) as f32 - 6.) / 16.).collect();
    let definition = GraphDefinition::new(
        NdLayout::contiguous(&[1, rows, 4]).unwrap(),
        vec![
            GraphStage::LayerNorm {
                gain: 0,
                bias: 1,
                epsilon: 1e-5,
            },
            GraphStage::Linear {
                weight: 2,
                bias: 3,
                gelu: true,
            },
            GraphStage::Linear {
                weight: 4,
                bias: 5,
                gelu: false,
            },
        ],
        vec![
            param(Gain, vec![4], vec![1.; 4]),
            param(Bias, vec![4], vec![0.; 4]),
            param(Weight, vec![4, 8], weights(32)),
            param(Bias, vec![8], vec![0.; 8]),
            param(Weight, vec![8, 4], weights(32)),
            param(Bias, vec![4], vec![0.125, 0., -0.25, 0.]),
        ],
    )
    .unwrap();
    ResidentGraphAutograd::new(
        runtime,
        definition,
        Default::default(),
        MatmulKernel::Register2x2,
        Default::default(),
    )
    .unwrap()
}

fn words(output: &ResidentTensor, feed: &GraphForward, vjp: &GraphGradients) -> Vec<Vec<u32>> {
    let mut tensors = vec![output, feed.prediction(), vjp.input_gradient()];
    assert_eq!(vjp.parameter_gradients().len(), 6);
    tensors.extend(vjp.parameter_gradients());
    output
        .device()
        .snapshot_many(&tensors)
        .unwrap()
        .read()
        .unwrap()
        .into_iter()
        .map(|v| v.into_iter().map(f32::to_bits).collect())
        .collect()
}

#[test]
fn residual_submission_matches_separate_adds_binding_and_feed_vjp() {
    let Some(runtime) = runtime() else { return };
    for rows in [4, 65] {
        let mut g = feed_graph(runtime.clone(), rows);
        let device = g.tensor_device().clone();
        let shape = [1, rows, 4];
        let x = device
            .upload(
                &[1, 4, rows + 1],
                &(0..4 * (rows + 1))
                    .map(|i| i as f32 / 32.)
                    .collect::<Vec<_>>(),
            )
            .unwrap()
            .narrow(2, 1, rows)
            .unwrap()
            .permute(&[0, 2, 1])
            .unwrap();
        let offsets = [-0.5f32, 0.25, -0.125, 0.5].repeat(rows);
        let branch = device.upload(&shape, &offsets).unwrap();
        let seed = device
            .upload(&shape, &[0.5, -0.25, 0.125, 0.].repeat(rows))
            .unwrap();

        // Retain the old route as a reference without mapping between submissions.
        let skip = x.residual_add(&branch).unwrap();
        g.set_input_tensor(&skip).unwrap();
        let old = g.forward().unwrap();
        assert!(!ForwardValueSource::BoundInput(&g, &old)
            .reads_directly_from(&ForwardValueSource::Tensor(&skip))
            .unwrap());
        let expected = skip.residual_add(old.prediction()).unwrap();
        let old_vjp = g.backward(&old, &seed).unwrap();
        let (feed, output) = g.forward_residual(&x, &branch).unwrap();
        let new_vjp = g.backward(&feed, &seed).unwrap();
        assert_eq!((feed.input_generation(), feed.submitted_forward()), (2, 2));
        assert!(matches!(
            g.backward(&old, &seed),
            Err(TrainingError::StaleForward)
        ));

        let sources = [
            ForwardValueSource::input_source(&g, &feed).unwrap(),
            ForwardValueSource::BoundInput(&g, &feed),
        ];
        assert!(sources[1].reads_directly_from(&sources[0]).unwrap());
        // Same sum, separate dispatch. Equality of values cannot establish aliasing.
        assert!(!sources[1]
            .reads_directly_from(&ForwardValueSource::Tensor(&skip))
            .unwrap());
        assert!(matches!(
            ForwardValueSource::BoundInput(&g, &old).reads_directly_from(&sources[0]),
            Err(TrainingError::StaleForward)
        ));
        let pairs = ForwardValueSource::snapshot(&sources, &shape, 2 * (rows * 4 + 1) * 4)
            .unwrap()
            .read()
            .unwrap();
        let first: Vec<_> = offsets
            .iter()
            .enumerate()
            .map(|(i, &b)| {
                let source = (i % 4) * (rows + 1) + 1 + i / 4;
                (source as f32 / 32. + b).to_bits()
            })
            .collect();
        assert_eq!(pairs, [first.clone(), vec![0], first, vec![0]]);
        assert_eq!(
            words(&output, &feed, &new_vjp),
            words(&expected, &old, &old_vjp)
        );
    }
}

#[test]
fn residual_rejects_broadcast_without_invalidating_the_current_tape() {
    let Some(runtime) = runtime() else { return };
    let mut g = tape(runtime, 3, 0);
    let d = g.tensor_device().clone();
    let x = d.upload(&[1, 3, 2], &[1.; 6]).unwrap();
    let branch = d.upload(&[1, 3, 2], &[-0.25; 6]).unwrap();
    let scalar = d.upload(&[], &[1.]).unwrap();
    let (feed, output) = g.forward_residual(&x, &branch).unwrap();
    for (left, right) in [(&x, &scalar), (&scalar, &x)] {
        assert!(matches!(
            g.forward_residual(left, right),
            Err(TrainingError::Dense(DenseError::InvalidLayout))
        ));
    }
    assert_eq!((g.input_generation(), g.submitted_forwards()), (1, 1));
    assert_eq!(
        read(g.backward(&feed, &x).unwrap().input_gradient()),
        [2.; 6]
    );
    assert_eq!(read(&output), [2.25; 6]);
    assert_eq!(read(g.forward().unwrap().prediction()), [1.5; 6]);
}

#[test]
fn residual_inherits_new_guard_then_recovers_on_real_cancellation() {
    use st_kernel_contracts::elementwise::ElementwiseOp;

    let Some(runtime) = runtime() else { return };
    let mut g = tape(runtime, 8, 0);
    let device = g.tensor_device().clone();
    let ones = device.upload(&[1, 8, 2], &[1.; 16]).unwrap();
    let minus = device.upload(&[1, 8, 2], &[-1.; 16]).unwrap();
    let mut encoder = device
        .runtime()
        .context()
        .device()
        .create_command_encoder(&Default::default());
    let missing = ones
        .apply_into(&mut encoder, ElementwiseOp::Add, Some(&minus))
        .unwrap();
    drop(encoder);
    let zero = device.upload(&[1, 8, 2], &[0.; 16]).unwrap();

    let (bad, rejected) = g.forward_residual(&zero, &missing).unwrap();
    let gradients = g.backward(&bad, &ones).unwrap();
    let (good, accepted) = g.forward_residual(&ones, &minus).unwrap();
    for tensor in [bad.prediction(), &rejected, gradients.input_gradient()]
        .into_iter()
        .chain(gradients.parameter_gradients())
    {
        assert!(matches!(
            tensor.snapshot().unwrap().read(),
            Err(TensorError::NonFinite)
        ));
    }
    assert_eq!(read(&accepted), [0.; 16]);
    assert_eq!(read(good.prediction()), [0.; 16]);
    assert_eq!(
        read(g.backward(&good, &ones).unwrap().input_gradient()),
        [2.; 16]
    );
}
