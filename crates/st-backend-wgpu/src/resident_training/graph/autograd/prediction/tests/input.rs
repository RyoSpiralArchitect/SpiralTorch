use super::*;

fn projection(runtime: WgpuRuntime) -> ResidentGraphAutograd {
    let definition = GraphDefinition::new(
        NdLayout::contiguous(&[1, 3, 2]).unwrap(),
        vec![GraphStage::Linear {
            weight: 0,
            bias: 1,
            gelu: false,
        }],
        vec![
            GraphParameter {
                role: ParameterRole::Weight,
                shape: vec![2, 6],
                values: vec![0.; 12],
            },
            GraphParameter {
                role: ParameterRole::Bias,
                shape: vec![6],
                values: vec![0.; 6],
            },
        ],
    )
    .unwrap();
    ResidentGraphAutograd::new(
        runtime,
        definition,
        Default::default(),
        MatmulKernel::Scalar,
        Default::default(),
    )
    .unwrap()
}

#[test]
fn bound_projection_matches_split_and_fresh_after_rebinding() {
    let Some(runtime) = runtime() else { return };
    let mut reused = projection(runtime.clone());
    let mut fresh = projection(runtime);
    let d = reused.tensor_device().clone();
    let input = d
        .upload(&[1, 2, 4], &[-8., 1., 2., 3., -9., 4., 5., 6.])
        .unwrap()
        .narrow(2, 1, 3)
        .unwrap()
        .permute(&[0, 2, 1])
        .unwrap();
    let seed = d
        .upload(&[1, 3, 6], &[1., 2., 3., 4., 5., 6.].repeat(3))
        .unwrap();
    let parameters = [
        d.upload(&[2, 6], &[1., 0., 2., 0., 3., 0., 0., 1., 0., 2., 0., 3.])
            .unwrap(),
        d.upload(&[6], &[1.; 6]).unwrap(),
    ];

    // Start one graph with a different activation and different parameters.
    reused.upload(&[-1.; 6]).unwrap();
    let warm = reused.forward().unwrap();
    reused.set_parameter_tensors(&parameters).unwrap();
    fresh.set_parameter_tensors(&parameters).unwrap();
    let current = reused.forward_with_input(&input).unwrap();
    let grads = reused.backward(&current, &seed).unwrap();
    fresh.set_input_tensor(&input).unwrap();
    let split = fresh.forward().unwrap();
    let split_grads = fresh.backward(&split, &seed).unwrap();
    let again = fresh.forward_with_input(&input).unwrap();
    let again_grads = fresh.backward(&again, &seed).unwrap();
    assert_eq!(
        (current.input_generation(), current.submitted_forward()),
        (2, 2)
    );
    assert_eq!(
        (split.input_generation(), split.submitted_forward()),
        (1, 1)
    );
    assert_eq!(
        (again.input_generation(), again.submitted_forward()),
        (2, 2)
    );
    assert!(matches!(
        fresh.backward(&split, &seed),
        Err(TrainingError::StaleForward)
    ));

    // No host reads between the three paths. Q=x+1, K=2x+1, V=3x+1;
    // X^T dY uses input column sums 6 and 15, dX = dY W^T.
    let expected = [
        vec![
            2., 5., 3., 9., 4., 13., 3., 6., 5., 11., 7., 16., 4., 7., 7., 13., 10., 19.,
        ],
        [22., 28.].repeat(3),
        vec![6., 12., 18., 24., 30., 36., 15., 30., 45., 60., 75., 90.],
        vec![3., 6., 9., 12., 15., 18.],
    ]
    .map(|v| v.into_iter().map(f32::to_bits).collect::<Vec<_>>());
    for (forward, vjp) in [
        (&current, &grads),
        (&split, &split_grads),
        (&again, &again_grads),
    ] {
        let mut tensors = vec![forward.prediction(), vjp.input_gradient()];
        tensors.extend(vjp.parameter_gradients());
        let actual = d
            .snapshot_many(&tensors)
            .unwrap()
            .read()
            .unwrap()
            .into_iter()
            .map(|v| v.into_iter().map(f32::to_bits).collect::<Vec<_>>())
            .collect::<Vec<_>>();
        assert_eq!(actual, expected);
    }
    assert_eq!(read(warm.prediction()), [0.; 18]);
    let sources = [
        ForwardValueSource::input_source(&reused, &current).unwrap(),
        ForwardValueSource::BoundInput(&reused, &current),
    ];
    assert!(sources[1].reads_directly_from(&sources[0]).unwrap());
    assert!(!sources[1]
        .reads_directly_from(&ForwardValueSource::Tensor(&input))
        .unwrap());
    let bound = ForwardValueSource::snapshot(&sources, &[1, 3, 2], 56)
        .unwrap()
        .read()
        .unwrap();
    let packed = [1., 4., 2., 5., 3., 6.].map(f32::to_bits).to_vec();
    assert_eq!(bound, [packed.clone(), vec![0], packed, vec![0]]);
}

#[test]
fn bound_input_rejects_wrong_shape_and_preserves_own_prediction_as_next_input() {
    let Some(runtime) = runtime() else { return };
    let mut graph = tape(runtime, 3, 0);
    let d = graph.tensor_device().clone();
    let input = d.upload(&[1, 3, 2], &[1.; 6]).unwrap();
    let first = graph.forward_with_input(&input).unwrap();
    let wrong = input.reshape(&[3, 2]).unwrap();
    assert!(matches!(
        graph.forward_with_input(&wrong),
        Err(TrainingError::Dense(DenseError::InvalidLayout))
    ));
    assert_eq!(
        (graph.input_generation(), graph.submitted_forwards()),
        (1, 1)
    );
    let gradients = graph.backward(&first, &input).unwrap();
    let second = graph.forward_with_input(first.prediction()).unwrap();
    let replay = graph.forward().unwrap();
    assert_eq!(
        (replay.input_generation(), replay.submitted_forward()),
        (2, 3)
    );
    assert_eq!(read(gradients.input_gradient()), [2.; 6]);
    assert_eq!(read(first.prediction()), [2.; 6]);
    assert_eq!(read(second.prediction()), [4.; 6]);
    assert_eq!(read(replay.prediction()), [4.; 6]);
}

#[test]
fn bound_input_carries_invalid_guard_through_packing_and_recovers() {
    let Some(runtime) = runtime() else { return };
    let mut graph = tape(runtime, 3, 0);
    let d = graph.tensor_device().clone();
    let poisoned = d
        .upload(&[1, 2, 3], &[f32::MAX; 6])
        .unwrap()
        .mul(&d.upload(&[], &[-2.]).unwrap())
        .unwrap()
        .relu()
        .unwrap()
        .permute(&[0, 2, 1])
        .unwrap();
    let zeros = d.upload(&[1, 3, 2], &[0.; 6]).unwrap();
    let bad = graph.forward_with_input(&poisoned).unwrap();
    let gradients = graph.backward(&bad, &zeros).unwrap();
    let good = graph.forward_with_input(&zeros).unwrap();
    for tensor in [bad.prediction(), gradients.input_gradient()]
        .into_iter()
        .chain(gradients.parameter_gradients())
    {
        assert!(matches!(
            tensor.snapshot().unwrap().read(),
            Err(TensorError::NonFinite)
        ));
    }
    assert_eq!(read(good.prediction()), [0.; 6]);
    assert_eq!(
        read(graph.backward(&good, &zeros).unwrap().input_gradient()),
        [0.; 6]
    );
}
