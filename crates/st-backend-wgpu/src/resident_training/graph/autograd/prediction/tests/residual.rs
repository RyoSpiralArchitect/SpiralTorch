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
fn projected_residual_preserves_both_tapes_strided_features_and_pullbacks() {
    let Some(runtime) = runtime() else { return };
    let rows = 65;
    let mut feed = feed_graph(runtime.clone(), rows);
    let definition = GraphDefinition::new(
        NdLayout::contiguous(&[1, rows, 3]).unwrap(),
        vec![GraphStage::Linear {
            weight: 0,
            bias: 1,
            gelu: false,
        }],
        vec![
            GraphParameter {
                role: ParameterRole::Weight,
                shape: vec![3, 4],
                values: vec![1., 0., 0., 1., 0., 1., 0., 1., 0., 0., 1., 1.],
            },
            GraphParameter {
                role: ParameterRole::Bias,
                shape: vec![4],
                values: vec![0., 0., 0., -0.25],
            },
        ],
    )
    .unwrap();
    let mut projection = ResidentGraphAutograd::new(
        runtime,
        definition,
        Default::default(),
        MatmulKernel::Register2x2,
        Default::default(),
    )
    .unwrap();
    let device = feed.tensor_device().clone();
    let shape = [1, rows, 4];
    let x = device
        .upload(&shape, &[1., -1., 0., 0.5].repeat(rows))
        .unwrap();
    let source: Vec<_> = (0..3 * (rows + 1)).map(|i| i as f32 / 256.).collect();
    let features = device
        .upload(&[1, 3, rows + 1], &source)
        .unwrap()
        .narrow(2, 1, rows)
        .unwrap()
        .permute(&[0, 2, 1])
        .unwrap();
    let seed = device
        .upload(&shape, &[0.5, -0.5, 0., 1.].repeat(rows))
        .unwrap();
    let old = projection.forward_with_input(&features).unwrap();
    let (old_feed, expected) = feed.forward_residual(&x, old.prediction()).unwrap();
    let old_vjp = feed.backward(&old_feed, &seed).unwrap();
    let old_branch = projection
        .backward(&old, &seed.add(old_vjp.input_gradient()).unwrap())
        .unwrap();

    let (branch, tape, output) = feed
        .forward_projected_residual(&x, &mut projection, &features)
        .unwrap();
    // A broadcastable skip or an incompatible feature tensor must not
    // replace either binding, even when the other input is valid.
    let scalar = device.upload(&[], &[1.]).unwrap();
    for (skip, values) in [(&scalar, &features), (&x, &x)] {
        assert!(matches!(
            feed.forward_projected_residual(skip, &mut projection, values),
            Err(TrainingError::Dense(DenseError::InvalidLayout))
        ));
    }
    for graph in [&feed, &projection] {
        assert_eq!(
            (graph.input_generation(), graph.submitted_forwards()),
            (2, 2)
        );
    }
    assert!(matches!(
        projection.backward(&old, &seed),
        Err(TrainingError::StaleForward)
    ));
    assert!(matches!(
        feed.backward(&old_feed, &seed),
        Err(TrainingError::StaleForward)
    ));
    let vjp = feed.backward(&tape, &seed).unwrap();
    let branch_vjp = projection
        .backward(&branch, &seed.add(vjp.input_gradient()).unwrap())
        .unwrap();
    assert_eq!(
        words(&output, &tape, &vjp),
        words(&expected, &old_feed, &old_vjp)
    );
    let branch_words = |projected: &GraphForward, gradients: &GraphGradients| {
        let mut tensors = vec![projected.prediction(), gradients.input_gradient()];
        tensors.extend(gradients.parameter_gradients());
        device
            .snapshot_many(&tensors)
            .unwrap()
            .read()
            .unwrap()
            .into_iter()
            .flatten()
            .map(f32::to_bits)
            .collect::<Vec<_>>()
    };
    assert_eq!(
        branch_words(&branch, &branch_vjp),
        branch_words(&old, &old_branch)
    );
    let a = source[1];
    let b = source[rows + 2];
    let c = source[2 * rows + 3];
    assert_eq!(
        &read(branch.prediction())[..4],
        &[a, b, c, a + b + c - 0.25]
    );
}

#[test]
fn projected_residual_propagates_invalid_features_and_accepts_true_cancellation() {
    use st_kernel_contracts::elementwise::ElementwiseOp;

    let Some(runtime) = runtime() else { return };
    let mut projection = tape(runtime.clone(), 4, 0);
    let mut feed = tape(runtime, 4, 0);
    let device = feed.tensor_device().clone();
    let ones = device.upload(&[1, 4, 2], &[1.; 8]).unwrap();
    let minus_half = device.upload(&[1, 4, 2], &[-0.5; 8]).unwrap();
    let mut encoder = device
        .runtime()
        .context()
        .device()
        .create_command_encoder(&Default::default());
    let missing = ones
        .apply_into(&mut encoder, ElementwiseOp::Identity, None)
        .unwrap();
    drop(encoder);
    let (bad, bad_feed, rejected) = feed
        .forward_projected_residual(&ones, &mut projection, &missing)
        .unwrap();
    let bad_vjp = feed.backward(&bad_feed, &ones).unwrap();
    let (good, good_feed, output) = feed
        .forward_projected_residual(&ones, &mut projection, &minus_half)
        .unwrap();
    for tensor in [
        bad.prediction(),
        bad_feed.prediction(),
        &rejected,
        bad_vjp.input_gradient(),
    ] {
        assert!(matches!(
            tensor.snapshot().unwrap().read(),
            Err(TensorError::NonFinite)
        ));
    }
    assert_eq!(read(good.prediction()), [-1.; 8]);
    assert_eq!(read(good_feed.prediction()), [0.; 8]);
    assert_eq!(read(&output), [0.; 8]);
    assert_eq!(
        read(feed.backward(&good_feed, &ones).unwrap().input_gradient()),
        [2.; 8]
    );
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
        let a = geometry.forward_with_input(&sum).unwrap();
        let b = block.forward_with_input(&sum).unwrap();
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

#[test]
fn missing_residual_store_rejects_feed_vjp_and_adamw_then_recovers() {
    use crate::resident_tensor::TensorDevice;
    use crate::resident_training::parameters::ResidentParameters;
    use st_kernel_contracts::adamw::{AdamWConfig, AdamWStep};

    let Some(runtime) = runtime() else { return };
    let mut graph = tape(runtime.clone(), 8, 0);
    let mut successor = tape(runtime.clone(), 8, 0);
    let device = graph.tensor_device().clone();
    let faulty = TensorDevice::missing_residual_store_for_test(runtime);
    let mut owner = ResidentParameters::new(vec![
        device.upload(&[2, 2], &[2., 0., 0., 2.]).unwrap(),
        device.upload(&[2], &[0.25; 2]).unwrap(),
    ])
    .unwrap();
    owner
        .enable_adamw(AdamWConfig::new(0.9, 0.999, 1e-5).unwrap())
        .unwrap();
    let step = AdamWStep::new(0.01, 0.).unwrap();
    let moments = |p: &ResidentParameters| p.adamw_snapshot().unwrap().unwrap().read().unwrap();
    let shape = [1, 8, 2];
    let ones = device.upload(&shape, &[1.; 16]).unwrap();
    let minus = device.upload(&shape, &[-1.; 16]).unwrap();
    let faulty_ones = faulty.upload(&shape, &[1.; 16]).unwrap();
    let rejected = |tensor: &ResidentTensor| {
        assert!(matches!(
            tensor.snapshot().unwrap().read(),
            Err(TensorError::NonFinite)
        ));
    };
    // Both faulty joins omit the last store. With cancellation the first
    // zero is correct, but the second sum must retain the nonzero feed bias.
    let cases = [(false, false), (true, false), (true, true), (false, true)];
    for (i, (missing, cancel)) in cases.into_iter().enumerate() {
        let attempt = i as u64 + 1;
        let input = if missing { &faulty_ones } else { &ones };
        let branch = if cancel { &minus } else { &ones };
        let before = owner.snapshot();
        let old = moments(&owner);
        graph.set_parameter_tensors(before.values()).unwrap();
        let (feed, output) = graph.forward_residual(input, branch).unwrap();
        let head = successor.forward_with_input(&output).unwrap();
        let downstream = successor.backward(&head, &ones).unwrap();
        // A standalone block has no successor to carry the output guard.
        let seed = device.guard_together(&[&ones, &output]).unwrap();
        let guarded = graph.backward(&feed, &seed[0]).unwrap();
        let independent = graph.backward(&feed, &ones).unwrap();
        // First pair: isolate the feed's own guard, without the output's
        // guard masking a missed failure. Second pair: require the outer guard.
        let vjp = if cancel { &guarded } else { &independent };
        let bound = before
            .bind_gradients(vjp.parameter_gradients().to_vec())
            .unwrap();
        let result = owner
            .adamw(&bound, step)
            .unwrap()
            .snapshot()
            .unwrap()
            .read();
        let now = moments(&owner);
        let after = owner.snapshot();
        assert_eq!(after.revision(), attempt);
        if missing && !cancel {
            for t in [feed.prediction(), independent.input_gradient()]
                .into_iter()
                .chain(independent.parameter_gradients())
            {
                rejected(t);
            }
        } else {
            // The outer join cannot poison the earlier tape or its next VJP.
            assert!(read(independent.input_gradient())
                .iter()
                .all(|v| v.is_finite()));
            if cancel {
                let bias = read(&before.values()[1]);
                assert_ne!(bias[1], 0.);
                assert_eq!(read(feed.prediction()), bias.repeat(8));
                assert_eq!(read(&independent.parameter_gradients()[1]), [8.; 2]);
            }
        }
        if missing {
            for t in [
                &output,
                head.prediction(),
                downstream.input_gradient(),
                &seed[0],
                guarded.input_gradient(),
            ]
            .into_iter()
            .chain(downstream.parameter_gradients())
            .chain(guarded.parameter_gradients())
            {
                rejected(t);
            }
            assert!(matches!(result, Err(TrainingError::Rejected { .. })));
            assert_eq!(old, now);
            for (a, b) in before.values().iter().zip(after.values()) {
                assert_eq!(read(a), read(b));
            }
        } else {
            assert_eq!(result.unwrap(), attempt);
            let sum = read(&output);
            assert!(sum.iter().all(|&v| v > 0.));
            if cancel {
                assert_eq!(sum, read(feed.prediction()));
            }
            assert_eq!(
                read(head.prediction()),
                sum.iter().map(|v| 2. * v).collect::<Vec<_>>()
            );
            assert_eq!(read(downstream.input_gradient()), [2.; 16]);
            assert_eq!(
                read(guarded.input_gradient()),
                read(independent.input_gradient())
            );
            for (a, b) in old.slots.iter().zip(&now.slots) {
                assert_eq!(b.steps, a.steps + 1);
            }
        }
    }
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
