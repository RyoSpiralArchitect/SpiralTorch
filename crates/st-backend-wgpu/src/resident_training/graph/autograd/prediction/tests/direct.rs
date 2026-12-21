use super::*;
use st_kernel_contracts::topos_resonator::ToposResonatorKernel;

fn geometry(runtime: WgpuRuntime, topos: bool, stacked: bool) -> ResidentGraphAutograd {
    let param = |role, values| GraphParameter {
        role,
        shape: vec![2],
        values,
    };
    let (stage, params) = if topos {
        (
            GraphStage::ToposResonator {
                gate: 0,
                kernel: ToposResonatorKernel::new(0.2, 1., 0.3, 5).unwrap(),
                max_volume: 6,
            },
            vec![param(ParameterRole::Gate, vec![0.8, -0.4])],
        )
    } else {
        (
            GraphStage::LayerNorm {
                gain: 0,
                bias: 1,
                epsilon: 1e-5,
            },
            vec![
                param(ParameterRole::Gain, vec![0.75, -0.5]),
                param(ParameterRole::Bias, vec![0.1, 0.25]),
            ],
        )
    };
    let mut stages = Vec::new();
    if stacked {
        stages.push(GraphStage::Pointwise {
            chain: PointwiseChain::new(1, vec![PointwiseStep::named("add", Some(0)).unwrap()])
                .unwrap(),
            parameters: vec![],
        });
    }
    stages.push(stage);
    let definition =
        GraphDefinition::new(NdLayout::contiguous(&[1, 3, 2]).unwrap(), stages, params).unwrap();
    ResidentGraphAutograd::new(
        runtime,
        definition,
        Default::default(),
        MatmulKernel::Scalar,
        Default::default(),
    )
    .unwrap()
}

fn bits(g: &mut ResidentGraphAutograd, f: &GraphForward, seed: &ResidentTensor) -> Vec<Vec<u32>> {
    let result = g.backward(f, seed).unwrap();
    result_bits(g, f, &result)
}

fn result_bits(
    g: &ResidentGraphAutograd,
    f: &GraphForward,
    result: &GraphGradients,
) -> Vec<Vec<u32>> {
    let mut tensors = vec![f.prediction(), result.input_gradient()];
    tensors.extend(result.parameter_gradients());
    g.tensor_device()
        .snapshot_many(&tensors)
        .unwrap()
        .read()
        .unwrap()
        .into_iter()
        .map(|v| v.into_iter().map(f32::to_bits).collect())
        .collect()
}

#[test]
fn direct_input_uses_actual_values_for_replay_gradients_and_diagnostics() {
    let Some(runtime) = runtime() else { return };
    for kind in 0..9 {
        let mut g = match kind {
            0..=4 => tape(runtime.clone(), 3, kind),
            _ => geometry(runtime.clone(), kind == 6 || kind == 8, kind >= 7),
        };
        let device = g.tensor_device().clone();
        let context = device.runtime().context();
        let shape = [1, 3, 2];
        let seed = device
            .upload(&shape, &[1., 0.25, -1., 2., -0.5, 0.75])
            .unwrap();
        let values = [0.5, -1., 2., 1., -0.25, 3.];
        let prefix = device
            .upload(&[8], &[0.5, -1., 2., 1., -0.25, 3., 99., 77.])
            .unwrap()
            .narrow(0, 0, 6)
            .unwrap()
            .reshape(&shape)
            .unwrap();
        let strided = device
            .upload(&[1, 2, 4], &[99., 0.5, 2., -0.25, 77., -1., 1., 3.])
            .unwrap()
            .narrow(2, 1, 3)
            .unwrap()
            .permute(&[0, 2, 1])
            .unwrap();
        // Start in joined mode. A rejected upload or copy must neither install
        // a private input nor invalidate the retained tensor and its VJP.
        assert!(g.graph.activations.input.is_none());
        let direct = g.forward_with_input(&strided).unwrap();
        let pending = g
            .forward_diagnostic_snapshot(&direct, g.forward_diagnostic_bytes(&direct).unwrap())
            .unwrap();
        assert!(g.upload(&[f32::NAN; 6]).is_err());
        assert!(g
            .set_input_tensor(&prefix.reshape(&[3, 2]).unwrap())
            .is_err());
        assert!(g.graph.activations.input.is_none());
        let borrowed = bits(&mut g, &direct, &seed);
        let replay = g.forward().unwrap();
        assert_eq!(bits(&mut g, &replay, &seed), borrowed);
        assert!(g.graph.activations.input.is_none());
        drop((direct, replay));

        // Keep the explicit input-copy path as an independent reference.
        g.set_input_tensor(&prefix).unwrap();
        assert!(g.graph.activations.input.is_some());
        let copied = g.forward().unwrap();
        let expected = bits(&mut g, &copied, &seed);
        assert_eq!(borrowed, expected);
        drop(copied);
        let poison = [0x7fc0_0011u32; 6];
        context
            .queue()
            .write_buffer(&g.graph.activations[0], 0, bytemuck::cast_slice(&poison));
        for source in [&prefix, &strided] {
            let current = g.forward_with_input(source).unwrap();
            assert_eq!(bits(&mut g, &current, &seed), expected);
            let snapshot = g
                .forward_diagnostic_snapshot(
                    &current,
                    g.forward_diagnostic_bytes(&current).unwrap(),
                )
                .unwrap();
            let replay = g.forward().unwrap();
            assert_eq!(current.input_generation(), replay.input_generation());
            assert_eq!(bits(&mut g, &replay, &seed), expected);
            let frozen = snapshot.read().unwrap();
            assert_eq!(frozen.activation_bits.len(), g.stage_count() + 1);
            assert_eq!(frozen.activation_bits[0], values.map(f32::to_bits));
            assert_eq!(frozen.activation_bits.last().unwrap(), &expected[0]);
            assert!(frozen.forward_flags.iter().all(|&word| word == 0));
        }
        let raw = readback::capture_new(context, &[&g.graph.activations[0]])
            .unwrap()
            .read()
            .unwrap();
        assert_eq!(raw.as_slice(), bytemuck::cast_slice::<u32, u8>(&poison));

        // Leave direct mode, including on recycled prediction/gradient versions.
        g.upload(&[0.; 6]).unwrap();
        let uploaded = g.forward().unwrap();
        let zeros = bits(&mut g, &uploaded, &seed);
        assert_ne!(zeros, expected);
        let initial = pending.read().unwrap();
        assert_eq!(initial.activation_bits.len(), g.stage_count() + 1);
        assert_eq!(initial.activation_bits[0], values.map(f32::to_bits));
        assert_eq!(initial.activation_bits.last().unwrap(), &expected[0]);
        drop(uploaded);
        g.set_input_tensor(&strided).unwrap();
        let rebound = g.forward().unwrap();
        assert_eq!(bits(&mut g, &rebound, &seed), expected);
    }
}

#[test]
fn terminal_seeds_match_private_tape_without_touching_its_values() {
    let Some(runtime) = runtime() else { return };
    for kind in 0..9 {
        let mut g = match kind {
            0..=4 => tape(runtime.clone(), 3, kind),
            _ => geometry(runtime.clone(), kind == 6 || kind == 8, kind >= 7),
        };
        let d = g.tensor_device().clone();
        let context = d.runtime().context();
        let shape = [1, 3, 2];
        let prefix = d
            .upload(&[8], &[0.5, -1., 2., 1., -0.25, 3., 99., 77.])
            .unwrap()
            .narrow(0, 0, 6)
            .unwrap()
            .reshape(&shape)
            .unwrap();
        let strided = d
            .upload(&[1, 2, 4], &[99., 1., -2., 3., 77., 4., 0.5, -1.])
            .unwrap()
            .narrow(2, 1, 3)
            .unwrap()
            .permute(&[0, 2, 1])
            .unwrap();
        // The first seed aliases the retained input. The second needs packing.
        let f = g.forward_with_input(&prefix).unwrap();
        assert!(g.graph.activations.input.is_none());
        assert_eq!(g.graph.activations.stages.len(), g.stage_count() - 1);
        assert!(g.graph.gradients.input.is_none());
        assert_eq!(g.graph.gradients.stages.len(), g.stage_count() - 1);
        let borrowed = bits(&mut g, &f, &prefix);
        assert!(g.cotangent_scratch.is_none());
        let staged = |g: &mut ResidentGraphAutograd, seed: &ResidentTensor| {
            let identity = PointwisePlan::new(
                d.clone(),
                PointwiseChain::new(1, vec![PointwiseStep::named("identity", None).unwrap()])
                    .unwrap(),
                vec![seed.layout().clone()],
            )
            .unwrap();
            let vjp = g.backward_pointwise(&f, &identity, &[seed]).unwrap();
            result_bits(g, &f, &vjp)
        };
        let first = staged(&mut g, &prefix);
        assert_eq!(first, borrowed, "first use {kind}");
        let scratch = g.cotangent_scratch.as_ref().unwrap().clone();
        let second = staged(&mut g, &strided);
        assert!(Shared::ptr_eq(
            &scratch,
            g.cotangent_scratch.as_ref().unwrap()
        ));
        assert_ne!(first, second, "insensitive fixture {kind}");
        let sentinel = [0x7fc0_0023u32; 6];
        context
            .queue()
            .write_buffer(&scratch, 0, bytemuck::cast_slice(&sentinel));
        assert_eq!(bits(&mut g, &f, &prefix), first, "packed {kind}");
        assert_eq!(bits(&mut g, &f, &strided), second, "strided {kind}");

        // A finite-looking seed still carries the producer's failure guard.
        let bad = d
            .upload(&shape, &[f32::MAX; 6])
            .unwrap()
            .mul(&d.upload(&[], &[-2.]).unwrap())
            .unwrap()
            .relu()
            .unwrap();
        let rejected = g.backward(&f, &bad).unwrap();
        let raw = readback::capture_new(context, &[&scratch])
            .unwrap()
            .read()
            .unwrap();
        assert_eq!(raw.as_slice(), bytemuck::cast_slice::<u32, u8>(&sentinel));
        for t in std::iter::once(rejected.input_gradient()).chain(rejected.parameter_gradients()) {
            assert!(matches!(
                t.snapshot().unwrap().read(),
                Err(TensorError::NonFinite)
            ));
        }
        drop(rejected);
        assert_eq!(staged(&mut g, &prefix), first, "restored {kind}");
        assert!(Shared::ptr_eq(
            &scratch,
            g.cotangent_scratch.as_ref().unwrap()
        ));
        assert_eq!(bits(&mut g, &f, &strided), second, "rebound {kind}");
        assert!(g.graph.activations.input.is_none());
    }
}
