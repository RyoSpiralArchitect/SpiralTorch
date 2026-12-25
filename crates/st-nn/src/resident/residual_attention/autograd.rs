//! Reusable residual execution. Parameter ownership belongs to the outer model.
use super::*;
use crate::resident::attention::{AttentionAutograd, AttentionTape};
use crate::resident::diagnostic::GraphDiagnosticSource;
use crate::resident::submission::GraphSubmission;
use st_backend_wgpu::{
    resident_matmul::{MatmulAccumulation, MatmulKernel, MatmulTile},
    resident_tensor::{ResidentTensor, TensorDevice, TensorError},
    resident_training::{
        graph::{ForwardValueSource, GraphForward, GraphGradients, ResidentGraphAutograd},
        TrainingError,
    },
    runtime::WgpuRuntime,
};

pub(crate) struct ResidualTape {
    pre: GraphForward,
    attention: AttentionTape,
    feed_forward: GraphForward,
    prediction: ResidentTensor,
}

impl ResidualTape {
    pub(crate) fn prediction(&self) -> &ResidentTensor {
        &self.prediction
    }

    #[cfg(all(test, not(target_arch = "wasm32")))]
    pub(crate) fn retained_test_predictions(&self) -> [(&'static str, &ResidentTensor); 4] {
        // Unlike graph scratch, these outputs still belong to this particular forward.
        [
            ("pre", self.pre.prediction()),
            ("attention", self.attention.prediction()),
            ("feed_forward", self.feed_forward.prediction()),
            ("output", self.prediction()),
        ]
    }

    #[cfg(all(test, not(target_arch = "wasm32")))]
    pub(in crate::resident) fn retained_heads(&self) -> (&ResidentTensor, Option<&ResidentTensor>) {
        self.attention.retained_heads()
    }
}

pub(crate) struct ResidualGradients {
    pub input: ResidentTensor,
    pub parameters: Vec<ResidentTensor>,
    pub z_bias: Option<ResidentTensor>,
    pub pair_bias: Option<ResidentTensor>,
}

pub(crate) struct ResidualAutograd {
    pre: ResidentGraphAutograd,
    attention: AttentionAutograd,
    feed_forward: ResidentGraphAutograd,
    pre_parameters: usize,
    parameters: usize,
}

impl ResidualAutograd {
    #[cfg(all(test, not(target_arch = "wasm32")))]
    pub(in crate::resident) fn retain_merged_for_test(&mut self) {
        self.attention.retain_merged_for_test = true;
    }

    pub(crate) fn new(
        plan: &ResidualAttentionPlan,
        runtime: WgpuRuntime,
        tile: MatmulTile,
        kernel: MatmulKernel,
        accumulation: MatmulAccumulation,
    ) -> Result<Self, InferenceError> {
        let pre = plan.pre.graph_definition()?;
        let feed = plan.feed_forward.graph_definition()?;
        Ok(Self {
            pre_parameters: pre.parameters().len(),
            parameters: pre.parameters().len() + 4 + feed.parameters().len(),
            pre: ResidentGraphAutograd::new(runtime.clone(), pre, tile, kernel, accumulation)?,
            attention: AttentionAutograd::new(
                &plan.attention,
                runtime.clone(),
                tile,
                kernel,
                accumulation,
            )?,
            feed_forward: ResidentGraphAutograd::new(runtime, feed, tile, kernel, accumulation)?,
        })
    }

    pub(crate) fn input_layout(&self) -> &NdLayout {
        self.pre.input_layout()
    }
    pub(crate) fn output_layout(&self) -> &NdLayout {
        self.feed_forward.output_layout()
    }
    pub(crate) fn attention_spec(&self) -> AttentionSpec {
        self.attention.attention_spec()
    }
    pub(crate) fn tensor_device(&self) -> &TensorDevice {
        self.pre.tensor_device()
    }

    pub(crate) fn validate_biases(
        &self,
        z_bias: Option<&ResidentTensor>,
        pair_bias: Option<&ResidentTensor>,
    ) -> Result<(), InferenceError> {
        self.attention_spec().validate_bias_shapes(
            z_bias.map(|b| b.layout().shape()),
            pair_bias.map(|b| b.layout().shape()),
        )?;
        for tensor in [z_bias, pair_bias].into_iter().flatten() {
            if !tensor
                .device()
                .runtime()
                .context()
                .shares_handles_with(self.tensor_device().runtime().context())
            {
                return Err(TensorError::DeviceMismatch.into());
            }
        }
        Ok(())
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
        self.validate_biases(z_bias, pair_bias)?;
        if !input
            .device()
            .runtime()
            .context()
            .shares_handles_with(self.tensor_device().runtime().context())
        {
            return Err(TensorError::DeviceMismatch.into());
        }
        Ok(())
    }

    pub(crate) fn set_parameters(
        &mut self,
        values: &[ResidentTensor],
    ) -> Result<(), InferenceError> {
        if values.len() != self.parameters {
            return Err(TrainingError::ParameterLayout.into());
        }
        let n = self.pre_parameters;
        self.pre.set_parameter_tensors(&values[..n])?;
        self.attention.set_parameters(&values[n..n + 4])?;
        self.feed_forward.set_parameter_tensors(&values[n + 4..])?;
        Ok(())
    }

    pub(crate) fn diagnostic_graphs<'a>(
        &'a self,
        tape: &'a ResidualTape,
        prefix: &str,
        range: std::ops::Range<usize>,
    ) -> Result<Vec<GraphDiagnosticSource<'a>>, InferenceError> {
        if range.end.checked_sub(range.start) != Some(self.parameters) {
            return Err(TrainingError::ParameterLayout.into());
        }
        let attention_start = range
            .start
            .checked_add(self.pre_parameters)
            .ok_or(TrainingError::Overflow)?;
        let feed_start = attention_start
            .checked_add(4)
            .ok_or(TrainingError::Overflow)?;
        let mut graphs = vec![GraphDiagnosticSource::new(
            format!("{prefix}.pre"),
            range.start..attention_start,
            None,
            &self.pre,
            &tape.pre,
        )?];
        graphs.extend(self.attention.diagnostic_graphs(
            &tape.attention,
            &format!("{prefix}.attention"),
            attention_start,
        )?);
        graphs.push(GraphDiagnosticSource::new(
            format!("{prefix}.feed_forward"),
            feed_start..range.end,
            None,
            &self.feed_forward,
            &tape.feed_forward,
        )?);
        Ok(graphs)
    }

    pub(crate) fn forward(
        &mut self,
        input: &ResidentTensor,
        z_bias: Option<&ResidentTensor>,
        pair_bias: Option<&ResidentTensor>,
        schedule: &mut impl GraphSubmission,
    ) -> Result<ResidualTape, InferenceError> {
        self.validate_input(input, z_bias, pair_bias)?;
        let spec = self.attention_spec();
        let graphs = self
            .attention
            .residual_graphs(&mut self.pre, &mut self.feed_forward);
        let pass = schedule.block(graphs, input, spec, z_bias, pair_bias)?;
        let attention = self.attention.tape(
            pass.qkv,
            pass.heads,
            pass.merged,
            pass.projection,
            z_bias,
            pair_bias,
        );
        Ok(ResidualTape {
            pre: pass.pre,
            attention,
            feed_forward: pass.feed,
            prediction: pass.prediction,
        })
    }

    pub(crate) fn residual_value_sources<'a>(
        &'a self,
        tape: &'a ResidualTape,
    ) -> Result<[ForwardValueSource<'a>; 6], TrainingError> {
        use ForwardValueSource::{BoundInput, Tensor};
        // Joined submissions bind the skip directly. Keep both observations:
        // the bound guard is a separate word even if the values alias.
        Ok([
            ForwardValueSource::input_source(&self.pre, &tape.pre)?,
            Tensor(tape.attention.prediction()),
            ForwardValueSource::input_source(&self.feed_forward, &tape.feed_forward)?,
            BoundInput(&self.feed_forward, &tape.feed_forward),
            Tensor(tape.feed_forward.prediction()),
            Tensor(tape.prediction()),
        ])
    }

    pub(crate) fn pre_input_source<'a>(&'a self, tape: &'a ResidualTape) -> ForwardValueSource<'a> {
        ForwardValueSource::BoundInput(&self.pre, &tape.pre)
    }

    pub(crate) fn backward(
        &mut self,
        tape: &ResidualTape,
        cotangent: &ResidentTensor,
    ) -> Result<ResidualGradients, InferenceError> {
        self.backward_with_feed(tape, cotangent, ResidentGraphAutograd::backward)
    }

    pub(crate) fn backward_with_feed(
        &mut self,
        tape: &ResidualTape,
        cotangent: &ResidentTensor,
        feed_vjp: impl FnOnce(
            &mut ResidentGraphAutograd,
            &GraphForward,
            &ResidentTensor,
        ) -> Result<GraphGradients, TrainingError>,
    ) -> Result<ResidualGradients, InferenceError> {
        let guarded = self
            .tensor_device()
            .guard_together(&[cotangent, tape.prediction()])?;
        let cotangent = &guarded[0];
        let feed_forward = feed_vjp(&mut self.feed_forward, &tape.feed_forward, cotangent)?;
        let residual = cotangent.residual_add(feed_forward.input_gradient())?;
        let attention = self.attention.backward(&tape.attention, &residual)?;
        let pre = self.pre.backward(&tape.pre, &attention.input)?;
        let input = residual.residual_add(pre.input_gradient())?;
        let parameters: Vec<_> = pre
            .parameter_gradients()
            .iter()
            .chain(&attention.parameters)
            .chain(feed_forward.parameter_gradients())
            .cloned()
            .collect();
        let has_z = attention.z_bias.is_some();
        let has_pair = attention.pair_bias.is_some();
        let mut family = vec![input];
        family.extend(parameters);
        family.extend(attention.z_bias);
        family.extend(attention.pair_bias);
        let mut family = self
            .tensor_device()
            .guard_together(&family.iter().collect::<Vec<_>>())?;
        let pair_bias = if has_pair { family.pop() } else { None };
        let z_bias = if has_z { family.pop() } else { None };
        let input = family.remove(0);
        Ok(ResidualGradients {
            input,
            parameters: family,
            z_bias,
            pair_bias,
        })
    }
}
