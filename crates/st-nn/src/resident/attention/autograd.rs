//! Reusable attention execution without an optimizer or parameter owner.
use super::*;
use crate::resident::diagnostic::GraphDiagnosticSource;
use crate::resident::submission::GraphSubmission;
use st_backend_wgpu::{
    resident_matmul::{MatmulAccumulation, MatmulKernel, MatmulTile},
    resident_tensor::{ResidentTensor, TensorDevice},
    resident_training::{
        graph::{GraphForward, ResidentGraphAutograd, ResidualAttentionGraphs},
        TrainingError,
    },
    runtime::WgpuRuntime,
};

pub(crate) struct AttentionTape {
    qkv: GraphForward,
    output: GraphForward,
    // Opt-in only: the output graph replaces its input on the next forward.
    #[cfg(all(test, not(target_arch = "wasm32")))]
    merged: Option<ResidentTensor>,
    heads: [ResidentTensor; 3],
    z_bias: Option<ResidentTensor>,
    pair_bias: Option<ResidentTensor>,
}

impl AttentionTape {
    pub(crate) fn prediction(&self) -> &ResidentTensor {
        self.output.prediction()
    }

    #[cfg(all(test, not(target_arch = "wasm32")))]
    pub(in crate::resident) fn retained_heads(&self) -> (&ResidentTensor, Option<&ResidentTensor>) {
        (self.qkv.prediction(), self.merged.as_ref())
    }
}

pub(crate) struct AttentionGradients {
    pub input: ResidentTensor,
    pub parameters: Vec<ResidentTensor>,
    pub z_bias: Option<ResidentTensor>,
    pub pair_bias: Option<ResidentTensor>,
}

pub(crate) struct AttentionAutograd {
    qkv: ResidentGraphAutograd,
    output: ResidentGraphAutograd,
    spec: AttentionSpec,
    #[cfg(all(test, not(target_arch = "wasm32")))]
    pub(in crate::resident) retain_merged_for_test: bool,
}

impl AttentionAutograd {
    pub(crate) fn new(
        plan: &AttentionInferencePlan,
        runtime: WgpuRuntime,
        tile: MatmulTile,
        kernel: MatmulKernel,
        accumulation: MatmulAccumulation,
    ) -> Result<Self, InferenceError> {
        st_backend_wgpu::resident_tensor::attention::validate_limits(
            plan.spec,
            &runtime.context().device().limits(),
        )?;
        let [qkv, output] = plan.graph_parts()?;
        Ok(Self {
            qkv: ResidentGraphAutograd::new(runtime.clone(), qkv, tile, kernel, accumulation)?,
            output: ResidentGraphAutograd::new(runtime, output, tile, kernel, accumulation)?,
            spec: plan.spec,
            #[cfg(all(test, not(target_arch = "wasm32")))]
            retain_merged_for_test: false,
        })
    }

    pub(crate) fn input_layout(&self) -> &NdLayout {
        self.qkv.input_layout()
    }

    pub(crate) fn output_layout(&self) -> &NdLayout {
        self.output.output_layout()
    }

    pub(crate) fn tensor_device(&self) -> &TensorDevice {
        self.qkv.tensor_device()
    }

    pub(crate) fn attention_spec(&self) -> AttentionSpec {
        self.spec
    }

    pub(crate) fn validate_input(
        &self,
        input: &ResidentTensor,
        z_bias: Option<&ResidentTensor>,
        pair_bias: Option<&ResidentTensor>,
    ) -> Result<(), InferenceError> {
        if input.layout().shape() != self.input_layout().shape() {
            return Err(InferenceError::InvalidLayout);
        }
        self.spec.validate_bias_shapes(
            z_bias.map(|b| b.layout().shape()),
            pair_bias.map(|b| b.layout().shape()),
        )?;
        for tensor in [Some(input), z_bias, pair_bias].into_iter().flatten() {
            if !tensor
                .device()
                .runtime()
                .context()
                .shares_handles_with(self.tensor_device().runtime().context())
            {
                return Err(st_backend_wgpu::resident_tensor::TensorError::DeviceMismatch.into());
            }
        }
        Ok(())
    }

    // Only model-owned snapshots with fixed shapes reach this private boundary.
    pub(crate) fn set_parameters(
        &mut self,
        values: &[ResidentTensor],
    ) -> Result<(), InferenceError> {
        if values.len() != 4 {
            return Err(TrainingError::ParameterLayout.into());
        }
        self.qkv.set_parameter_tensors(&values[..2])?;
        self.output.set_parameter_tensors(&values[2..])?;
        Ok(())
    }

    pub(crate) fn diagnostic_graphs<'a>(
        &'a self,
        tape: &'a AttentionTape,
        prefix: &str,
        first_slot: usize,
    ) -> Result<Vec<GraphDiagnosticSource<'a>>, InferenceError> {
        let middle = first_slot.checked_add(2).ok_or(TrainingError::Overflow)?;
        let end = middle.checked_add(2).ok_or(TrainingError::Overflow)?;
        Ok(vec![
            GraphDiagnosticSource::new(
                format!("{prefix}.qkv"),
                first_slot..middle,
                None,
                &self.qkv,
                &tape.qkv,
            )?,
            GraphDiagnosticSource::new(
                format!("{prefix}.output"),
                middle..end,
                None,
                &self.output,
                &tape.output,
            )?,
        ])
    }

    pub(crate) fn forward(
        &mut self,
        input: &ResidentTensor,
        z_bias: Option<&ResidentTensor>,
        pair_bias: Option<&ResidentTensor>,
        schedule: &mut impl GraphSubmission,
    ) -> Result<AttentionTape, InferenceError> {
        self.validate_input(input, z_bias, pair_bias)?;
        let qkv = schedule.bind(&mut self.qkv, input)?;
        let heads = qkv.prediction().self_attention_heads(self.spec)?;
        let merged = heads[0].scaled_dot_attention_merged_heads(
            &heads[1],
            &heads[2],
            self.spec.scale(),
            self.spec.mask(),
            z_bias,
            pair_bias,
        )?;
        let output = schedule.bind(&mut self.output, &merged)?;
        Ok(self.tape(qkv, heads, merged, output, z_bias, pair_bias))
    }

    pub(in crate::resident) fn residual_graphs<'a>(
        &'a mut self,
        pre: &'a mut ResidentGraphAutograd,
        feed: &'a mut ResidentGraphAutograd,
    ) -> ResidualAttentionGraphs<'a> {
        ResidualAttentionGraphs {
            pre,
            qkv: &mut self.qkv,
            projection: &mut self.output,
            feed,
        }
    }

    pub(in crate::resident) fn tape(
        &self,
        qkv: GraphForward,
        heads: [ResidentTensor; 3],
        _merged: ResidentTensor,
        output: GraphForward,
        z_bias: Option<&ResidentTensor>,
        pair_bias: Option<&ResidentTensor>,
    ) -> AttentionTape {
        AttentionTape {
            qkv,
            output,
            #[cfg(all(test, not(target_arch = "wasm32")))]
            merged: self.retain_merged_for_test.then_some(_merged),
            heads,
            z_bias: z_bias.cloned(),
            pair_bias: pair_bias.cloned(),
        }
    }

    pub(crate) fn backward(
        &mut self,
        tape: &AttentionTape,
        cotangent: &ResidentTensor,
    ) -> Result<AttentionGradients, InferenceError> {
        let output = self.output.backward(&tape.output, cotangent)?;
        let [batch, heads, sequence, dim] = self.spec.query_shape();
        let seed = output
            .input_gradient()
            .reshape(&[batch, sequence, heads, dim])?
            .permute(&[0, 2, 1, 3])?;
        let attention = tape.heads[0].scaled_dot_attention_qkv_vjp(
            &tape.heads[1],
            &tape.heads[2],
            &seed,
            self.spec.scale(),
            self.spec.mask(),
            tape.z_bias.as_ref(),
            tape.pair_bias.as_ref(),
        )?;
        let qkv = self.qkv.backward(&tape.qkv, &attention.qkv)?;
        Ok(AttentionGradients {
            input: qkv.input_gradient().clone(),
            parameters: qkv
                .parameter_gradients()
                .iter()
                .chain(output.parameter_gradients())
                .cloned()
                .collect(),
            z_bias: attention.z_bias,
            pair_bias: attention.pair_bias,
        })
    }
}

#[cfg(all(test, not(target_arch = "wasm32")))]
#[test]
fn direct_qkv_prefix_and_split_seed_agree_through_both_linear_pullbacks() {
    if std::env::var("SPIRALTORCH_RUN_WGPU_RUNTIME_TESTS").as_deref() != Ok("1") {
        return;
    }
    let (runtime, _) =
        st_backend_wgpu::runtime::ensure_default_runtime_blocking("attention.qkv.training")
            .unwrap();
    assert_ne!(format!("{:?}", runtime.adapter_info().device_type), "Cpu");
    let device = TensorDevice::new(runtime.clone()).unwrap();
    let input = device.upload(&[1, 2, 1], &[0., 1.]).unwrap();
    let upstream = device.upload(&[1, 2, 1], &[1.; 2]).unwrap();
    let words = |t: &ResidentTensor| {
        t.snapshot()
            .unwrap()
            .read()
            .unwrap()
            .into_iter()
            .map(f32::to_bits)
            .collect::<Vec<_>>()
    };
    for (q, k) in [(0., 0.), (0.5, -0.75)] {
        let weights = [q, k, 0.25, 1.].map(|w| Tensor::from_vec(1, 1, vec![w]).unwrap());
        let zero = Tensor::from_vec(1, 1, vec![0.]).unwrap();
        let plan = AttentionInferencePlan::from_parameters(
            NdLayout::contiguous(&[1, 2, 1]).unwrap(),
            1,
            AttentionMask::None,
            std::array::from_fn(|i| (&weights[i], &zero)),
        )
        .unwrap();
        let [qkv, output] = plan.graph_parts().unwrap();
        let parameters = qkv
            .parameters()
            .iter()
            .chain(output.parameters())
            .map(|p| device.upload(&p.shape, &p.values).unwrap())
            .collect::<Vec<_>>();
        let setup = || {
            let mut graph = AttentionAutograd::new(
                &plan,
                runtime.clone(),
                Default::default(),
                MatmulKernel::Scalar,
                Default::default(),
            )
            .unwrap();
            graph.set_parameters(&parameters).unwrap();
            let tape = graph
                .forward(&input, None, None, &mut crate::resident::submission::Joined)
                .unwrap();
            (graph, tape)
        };
        let (mut direct, direct_tape) = setup();
        let actual = direct.backward(&direct_tape, &upstream).unwrap();

        // The separate pullback consumes a compact allocation with no statistics tail.
        let (mut split, tape) = setup();
        let out = split.output.backward(&tape.output, &upstream).unwrap();
        let seed = out
            .input_gradient()
            .reshape(&[1, 2, 1, 1])
            .unwrap()
            .permute(&[0, 2, 1, 3])
            .unwrap();
        let grads = tape.heads[0]
            .scaled_dot_attention_vjp(
                &tape.heads[1],
                &tape.heads[2],
                &seed,
                split.spec.scale(),
                split.spec.mask(),
                None,
                None,
            )
            .unwrap();
        let [dq, dk, dv] =
            [&grads.query, &grads.key, &grads.value].map(|t| t.permute(&[0, 2, 1, 3]).unwrap());
        let joined = ResidentTensor::concatenate(&[&dq, &dk, &dv], 2)
            .unwrap()
            .reshape(split.qkv.output_layout().shape())
            .unwrap();
        let fused = split.qkv.backward(&tape.qkv, &joined).unwrap();
        assert_eq!(words(&actual.input), words(fused.input_gradient()));
        if q == 0. {
            assert_eq!(words(&actual.input), [0.25_f32.to_bits(); 2]);
        }
        let expected = fused
            .parameter_gradients()
            .iter()
            .chain(out.parameter_gradients());
        assert_eq!(actual.parameters.len(), 4);
        assert_eq!(
            actual.parameters.iter().map(words).collect::<Vec<_>>(),
            expected.map(words).collect::<Vec<_>>()
        );
    }
}
