use super::*;
use crate::resident_tensor::attention::AttentionMask;

fn runtime() -> Option<WgpuRuntime> {
    if std::env::var("SPIRALTORCH_RUN_WGPU_RUNTIME_TESTS").as_deref() != Ok("1") {
        return None;
    }
    let (runtime, _) = runtime::ensure_default_runtime_blocking("attention.block").unwrap();
    assert_ne!(runtime.adapter_info().device_type, wgpu::DeviceType::Cpu);
    Some(runtime)
}

fn linear(runtime: &WgpuRuntime, weights: &[f32]) -> ResidentGraphAutograd {
    let cols = weights.len() / 2;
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
                shape: vec![2, cols],
                values: weights.to_vec(),
            },
            GraphParameter {
                role: ParameterRole::Bias,
                shape: vec![cols],
                values: vec![0.; cols],
            },
        ],
    )
    .unwrap();
    ResidentGraphAutograd::new(
        runtime.clone(),
        definition,
        Default::default(),
        MatmulKernel::Scalar,
        Default::default(),
    )
    .unwrap()
}

fn workspaces(runtime: &WgpuRuntime) -> [ResidentGraphAutograd; 4] {
    let identity = || linear(runtime, &[1., 0., 0., 1.]);
    // Q = K = 0. Each of the two V heads selects one input channel.
    let qkv = linear(runtime, &[0., 0., 0., 0., 1., 0., 0., 0., 0., 0., 0., 1.]);
    [identity(), qkv, identity(), identity()]
}

fn block(graphs: &mut [ResidentGraphAutograd; 4]) -> ResidualAttentionGraphs<'_> {
    let [pre, qkv, projection, feed] = graphs;
    ResidualAttentionGraphs {
        pre,
        qkv,
        projection,
        feed,
    }
}

fn spec() -> AttentionSpec {
    let shape = [1, 2, 3, 1];
    AttentionSpec::new(
        &shape,
        &shape,
        &shape,
        1.,
        AttentionMask::Causal { query_offset: 0 },
    )
    .unwrap()
}

fn read(t: &ResidentTensor) -> Vec<f32> {
    t.snapshot().unwrap().read().unwrap()
}

#[test]
fn rejected_block_keeps_four_bindings_and_success_replaces_all_four() {
    let Some(runtime) = runtime() else { return };
    let mut graphs = workspaces(&runtime);
    let d = graphs[0].tensor_device().clone();
    let x = d
        .upload(&[1, 2, 3], &[2., 4., 6., 10., 14., 18.])
        .unwrap()
        .permute(&[0, 2, 1])
        .unwrap();
    let other = d.upload(&[1, 3, 2], &[1.; 6]).unwrap();
    let first = block(&mut graphs).forward(&x, spec(), None, None).unwrap();
    // Wrong pair shape is detected after encoding both pre and QKV.
    assert!(matches!(
        block(&mut graphs).forward(&other, spec(), None, Some(&other)),
        Err(TrainingError::Tensor(TensorError::Attention(
            st_kernel_contracts::attention::AttentionError::BiasShape
        )))
    ));
    // Force a later failure, after attention but before submission of the tail.
    graphs[3].forwards = u64::MAX;
    assert!(matches!(
        block(&mut graphs).forward(&other, spec(), None, None),
        Err(TrainingError::Overflow)
    ));
    graphs[3].forwards = 1;
    let tokens = [&first.pre, &first.qkv, &first.projection, &first.feed];
    let input_sums = [[12., 42.], [12., 42.], [9., 36.], [21., 78.]];
    for ((g, tape), sums) in graphs.iter_mut().zip(tokens).zip(input_sums) {
        assert_eq!((g.input_generation(), g.submitted_forwards()), (1, 1));
        let seed = d
            .upload(
                g.output_layout().shape(),
                &vec![1.; g.output_layout().len()],
            )
            .unwrap();
        let gradients = g.backward(tape, &seed).unwrap();
        // dW captures which bound input survived, not just whether its token matched.
        let columns = g.output_layout().shape()[2];
        let expected = sums
            .into_iter()
            .flat_map(|value| vec![value; columns])
            .collect::<Vec<_>>();
        assert_eq!(read(&gradients.parameter_gradients()[0]), expected);
    }
    let next = block(&mut graphs)
        .forward(&other, spec(), None, None)
        .unwrap();
    for (g, tape) in graphs.iter_mut().zip(tokens) {
        assert_eq!((g.input_generation(), g.submitted_forwards()), (2, 2));
        assert!(matches!(
            g.backward(tape, &other),
            Err(TrainingError::StaleForward)
        ));
    }
    assert_eq!(read(&next.prediction), [4.; 6]);
    assert_eq!(read(&first.prediction), [8., 40., 14., 52., 20., 64.]);
}

#[test]
fn block_keeps_both_bias_inputs_and_rejects_a_missing_bias_dispatch() {
    use st_kernel_contracts::elementwise::ElementwiseOp;
    let Some(runtime) = runtime() else { return };
    let mut graphs = workspaces(&runtime);
    let d = graphs[0].tensor_device().clone();
    let x = d.upload(&[1, 3, 2], &[2., 10., 4., 14., 6., 18.]).unwrap();
    let z = d.upload(&[1, 2, 3], &[10., -10., 0., 0., 0., 0.]).unwrap();
    let pair = d
        .upload(
            &[1, 2, 3, 3],
            &[
                0., 100., 100., 0., 0., 100., 0., 0., 0., 0., 100., 100., -10., 10., 100., -10.,
                10., 0.,
            ],
        )
        .unwrap();
    let mut encoder = d
        .runtime()
        .context()
        .device()
        .create_command_encoder(&Default::default());
    let missing = z
        .apply_into(&mut encoder, ElementwiseOp::Identity, None)
        .unwrap();
    drop(encoder);
    let bad = block(&mut graphs)
        .forward(&x, spec(), Some(&missing), Some(&pair))
        .unwrap();
    let ok = block(&mut graphs)
        .forward(&x, spec(), Some(&z), Some(&pair))
        .unwrap();
    for value in [
        &bad.merged,
        bad.projection.prediction(),
        bad.feed.prediction(),
        &bad.prediction,
    ] {
        assert!(matches!(
            value.snapshot().unwrap().read(),
            Err(TensorError::NonFinite)
        ));
    }
    assert!(ok
        .heads
        .iter()
        .all(|h| h.shares_storage_with(ok.qkv.prediction())));
    assert_eq!(read(&ok.heads[2]), [2., 4., 6., 10., 14., 18.]);
    let merged = read(&ok.merged);
    assert_eq!(&merged[..2], &[2., 10.]); // Future scores of 100 stay masked.
    assert!(merged[2] < 2.01 && merged[3] > 13.99);
    assert_eq!(
        read(&ok.prediction),
        read(&x)
            .iter()
            .zip(merged)
            .map(|(x, p)| 2. * (*x + p))
            .collect::<Vec<_>>()
    );

    let wrong = d.upload(&[3, 1, 6], &[0.; 18]).unwrap();
    assert!(wrong.self_attention_heads(spec()).is_err());
}
