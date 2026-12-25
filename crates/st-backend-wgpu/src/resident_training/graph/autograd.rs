//! Loss-independent resident VJPs of a frozen graph. No optimizer is executed.
use super::*;
use crate::resident_tensor::guard_capture::GuardCapture;
use crate::resident_training::parameters::ParameterVersion as ParameterState;
mod attention_block;
pub use attention_block::{ResidualAttentionGraphs, ResidualAttentionPass};
mod cotangent;
mod diagnostic;
mod diagnostic_values;
mod forward_loss;
mod learner;
mod normalized_linear_trace;
mod outputs;
mod parameters;
mod prediction;
#[cfg(all(test, not(target_arch = "wasm32")))]
mod topos_tests;
pub use diagnostic::{
    GraphForwardDiagnostic, GraphForwardDiagnosticReadback, GRAPH_FORWARD_DIAGNOSTIC_MAX_BYTES,
};
pub use diagnostic_values::ForwardValueSource;
pub use forward_loss::GraphCrossEntropy;
pub use learner::{
    GraphGradientAccumulator, GraphGradientBatch, GraphUpdateReadback, ResidentGraphLearner,
};
pub use normalized_linear_trace::NormalizedLinearTraceReadback;

struct ForwardIdentity {
    generation: u64,
    submission: u64,
    parameters: ParameterState,
}

/// Owning prediction and opaque identity of one workspace's latest forward.
/// The prediction survives reuse/drop; only the latest token can reuse its tape.
#[derive(Clone)]
pub struct GraphForward {
    identity: Shared<ForwardIdentity>,
    prediction: ResidentTensor,
}

impl GraphForward {
    pub fn prediction(&self) -> &ResidentTensor {
        &self.prediction
    }
    pub fn input_generation(&self) -> u64 {
        self.identity.generation
    }
    pub fn submitted_forward(&self) -> u64 {
        self.identity.submission
    }
}

/// Immutable, whole-VJP-guarded tensors in the graph's stable parameter order.
/// A submission is not numerical acceptance; guarded tensor reads prove that.
#[derive(Clone)]
pub struct GraphGradients {
    input: ResidentTensor,
    parameters: Vec<ResidentTensor>,
    forward: Shared<ForwardIdentity>,
    submission: u64,
}

impl GraphGradients {
    pub fn input_gradient(&self) -> &ResidentTensor {
        &self.input
    }
    pub fn parameter_gradients(&self) -> &[ResidentTensor] {
        &self.parameters
    }
    pub fn input_generation(&self) -> u64 {
        self.forward.generation
    }
    pub fn submitted_forward(&self) -> u64 {
        self.forward.submission
    }
    pub fn submitted_backward(&self) -> u64 {
        self.submission
    }
}

// Only a joined forward bypasses activations[0]. Retain the packed owner
// through replay and all VJPs, including when it is our previous prediction.
enum InputBinding {
    Uploaded,
    Copied(ResidentTensor),
    Direct(ResidentTensor),
}

impl InputBinding {
    fn source(&self) -> Option<&ResidentTensor> {
        match self {
            Self::Uploaded => None,
            Self::Copied(t) | Self::Direct(t) => Some(t),
        }
    }

    fn direct(&self) -> Option<&wgpu::Buffer> {
        match self {
            Self::Direct(t) => Some(t.values()),
            _ => None,
        }
    }
}

/// Separate forward and arbitrary-cotangent backward on the same GPU tape.
/// Parameters are frozen per forward; explicit resident rebinding invalidates its tape.
/// VJPs share only intermediate scratch;
/// returned gradients own their output version. No implicit accumulation,
/// batch normalization, loss scaling, or optimizer is applied.
pub struct ResidentGraphAutograd {
    graph: ResidentGraphTraining,
    outputs: outputs::GradientOutputs,
    predictions: prediction::PredictionOutputs,
    forward_validation: wgpu::Buffer,
    cotangent_scratch: Option<Shared<wgpu::Buffer>>,
    cotangent_inherited: Option<wgpu::Buffer>,
    input: InputBinding,
    parameter_guard: Option<wgpu::Buffer>,
    parameter_capture: Option<GuardCapture>,
    current: Option<Shared<ForwardIdentity>>,
    parameters: ParameterState,
    forwards: u64,
    backwards: u64,
}

impl ResidentGraphAutograd {
    pub fn new(
        runtime: WgpuRuntime,
        definition: GraphDefinition,
        tile: MatmulTile,
        kernel: MatmulKernel,
        accumulation: MatmulAccumulation,
    ) -> Result<Self, TrainingError> {
        Self::from_prepared(ResidentGraphTraining::prepare(
            runtime,
            definition,
            Preparation::Autograd,
            tile,
            kernel,
            accumulation,
        )?)
    }

    fn from_prepared(graph: ResidentGraphTraining) -> Result<Self, TrainingError> {
        let outputs = outputs::GradientOutputs::new(&graph)?;
        let predictions = prediction::PredictionOutputs::new(&graph);
        let forward_validation = runtime::empty_buffer::<u32>(
            graph.device.runtime().context().device(),
            "graph.autograd.forward_flags",
            graph.nodes.len() + 4,
            wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST,
        )?;
        Ok(Self {
            graph,
            outputs,
            predictions,
            forward_validation,
            cotangent_scratch: None,
            cotangent_inherited: None,
            input: InputBinding::Uploaded,
            parameter_guard: None,
            parameter_capture: None,
            current: None,
            parameters: ParameterState::new(),
            forwards: 0,
            backwards: 0,
        })
    }

    pub fn input_layout(&self) -> &NdLayout {
        self.graph.input_layout()
    }
    pub fn output_layout(&self) -> &NdLayout {
        self.graph.output_layout()
    }
    pub fn stage_count(&self) -> usize {
        self.graph.stage_count()
    }
    pub fn parameter_count(&self) -> usize {
        self.graph.parameter_count()
    }
    pub fn tensor_device(&self) -> &TensorDevice {
        &self.graph.device
    }
    pub fn adapter_info(&self) -> &wgpu::AdapterInfo {
        self.graph.adapter_info()
    }
    pub fn input_generation(&self) -> u64 {
        self.graph.batch_generation
    }
    pub fn submitted_forwards(&self) -> u64 {
        self.forwards
    }
    pub fn submitted_backwards(&self) -> u64 {
        self.backwards
    }

    /// Validate before replacing the input or invalidating the current tape.
    pub fn upload(&mut self, values: &[f32]) -> Result<(), TrainingError> {
        if values.len() != self.input_layout().len() {
            return Err(DenseError::InputLength {
                expected: self.input_layout().len(),
                actual: values.len(),
            }
            .into());
        }
        if values.iter().any(|v| !v.is_finite()) {
            return Err(DenseError::NonFiniteInput("input").into());
        }
        let generation = self
            .input_generation()
            .checked_add(1)
            .ok_or(TrainingError::Overflow)?;
        self.prepare_input_slot()?;
        self.graph.device.runtime().context().queue().write_buffer(
            &self.graph.activations[0],
            0,
            bytemuck::cast_slice(values),
        );
        self.graph.batch_generation = generation;
        self.input = InputBinding::Uploaded;
        self.current = None;
        Ok(())
    }

    fn next_input_generation(&self, input: &ResidentTensor) -> Result<u64, TrainingError> {
        input.require_context(self.graph.device.runtime().context())?;
        if input.layout().shape() != self.input_layout().shape() {
            return Err(DenseError::InvalidLayout.into());
        }
        self.input_generation()
            .checked_add(1)
            .ok_or(TrainingError::Overflow)
    }

    pub fn set_input_tensor(&mut self, input: &ResidentTensor) -> Result<(), TrainingError> {
        let generation = self.next_input_generation(input)?;
        let input = input.contiguous()?;
        self.prepare_input_slot()?;
        let context = self.graph.device.runtime().context();
        let mut encoder = context.device().create_command_encoder(&Default::default());
        self.encode_input_copy(&mut encoder, &input);
        context.queue().submit(Some(encoder.finish()));
        self.graph.batch_generation = generation;
        self.input = InputBinding::Copied(input);
        self.current = None;
        Ok(())
    }

    fn encode_input_copy(&self, encoder: &mut wgpu::CommandEncoder, input: &ResidentTensor) {
        debug_assert!(input.layout().is_contiguous() && input.layout().offset() == 0);
        encoder.copy_buffer_to_buffer(
            input.values(),
            0,
            &self.graph.activations[0],
            0,
            self.input_layout().len() as u64 * 4,
        );
    }

    fn next_submission(&self) -> Result<u64, TrainingError> {
        self.forwards.checked_add(1).ok_or(TrainingError::Overflow)
    }

    /// Bind a resident input and run the graph in one queue submission.
    /// The graph reads the retained tensor directly. Only a strided or offset
    /// view needs packing, in the same encoder as the prediction and guard.
    /// A preparation error preserves the previous input and tape.
    pub fn forward_with_input(
        &mut self,
        input: &ResidentTensor,
    ) -> Result<GraphForward, TrainingError> {
        let generation = self.next_input_generation(input)?;
        let submission = self.next_submission()?;
        let context = self.graph.device.runtime().context();
        let mut encoder = context.device().create_command_encoder(&Default::default());
        let input = input.contiguous_into(&mut encoder)?;
        let prediction = self.encode_forward(&mut encoder, Some(&input))?;
        Ok(self.submit_forward(encoder, submission, prediction, Some((generation, input))))
    }

    /// Write an owning prediction directly with the shared forward kernels.
    pub fn forward(&mut self) -> Result<GraphForward, TrainingError> {
        if self.input_generation() == 0 {
            return Err(TrainingError::MissingInput);
        }
        let submission = self.next_submission()?;
        let context = self.graph.device.runtime().context();
        let mut encoder = context.device().create_command_encoder(&Default::default());
        let prediction = self.encode_forward(&mut encoder, None)?;
        Ok(self.submit_forward(encoder, submission, prediction, None))
    }

    /// Submit `r = input + branch`, the graph on `r`, and `r + graph(r)` together.
    /// All shapes must match; the additions are separate, ordered f32 kernels.
    /// Each add uses a separate verification pass and a peer read to compare the
    /// stored sum with a recomputed sum at that point, without a CPU readback.
    /// The returned tape and its VJP cover only the graph. The caller owns the
    /// outer skip connection and must add its cotangent separately.
    pub fn forward_residual(
        &mut self,
        input: &ResidentTensor,
        branch: &ResidentTensor,
    ) -> Result<(GraphForward, ResidentTensor), TrainingError> {
        let context = self.graph.device.runtime().context();
        branch.require_context(context)?;
        let generation = self.residual_generation(input, branch.layout())?;
        let submission = self.next_submission()?;
        let mut encoder = context.device().create_command_encoder(&Default::default());
        let (skip, prediction, output) = self.encode_residual(&mut encoder, input, branch)?;
        let feed = self.submit_forward(encoder, submission, prediction, Some((generation, skip)));
        Ok((feed, output))
    }

    /// Project `features` and run this feed graph's residual pair in one submission.
    /// Returns the projection tape, feed tape and final sum, in that order.
    /// The two graphs retain independent inputs and VJPs. As with
    /// [`Self::forward_residual`], the caller differentiates the additions.
    /// Preparation errors leave both previous tapes usable.
    pub fn forward_projected_residual(
        &mut self,
        input: &ResidentTensor,
        projection: &mut Self,
        features: &ResidentTensor,
    ) -> Result<(GraphForward, GraphForward, ResidentTensor), TrainingError> {
        let encoder = self
            .graph
            .device
            .runtime()
            .context()
            .device()
            .create_command_encoder(&Default::default());
        self.submit_projected_residual(encoder, input, projection, features)
    }

    fn submit_projected_residual(
        &mut self,
        mut encoder: wgpu::CommandEncoder,
        input: &ResidentTensor,
        projection: &mut Self,
        features: &ResidentTensor,
    ) -> Result<(GraphForward, GraphForward, ResidentTensor), TrainingError> {
        let context = self.graph.device.runtime().context();
        let generation = self.residual_generation(input, projection.output_layout())?;
        let submission = self.next_submission()?;
        features.require_context(context)?;
        let projected_generation = projection.next_input_generation(features)?;
        let projected_submission = projection.next_submission()?;

        let features = features.contiguous_into(&mut encoder)?;
        let branch = projection.encode_forward(&mut encoder, Some(&features))?;
        let (skip, prediction, output) = self.encode_residual(&mut encoder, input, &branch)?;
        // Neither workspace may publish a forward before all four operations
        // have been encoded and their single command buffer submitted.
        let feed = self.submit_forward(encoder, submission, prediction, Some((generation, skip)));
        let projected = projection.record_forward(
            projected_submission,
            branch,
            Some((projected_generation, features)),
        );
        Ok((projected, feed, output))
    }

    fn residual_generation(
        &self,
        input: &ResidentTensor,
        branch: &NdLayout,
    ) -> Result<u64, TrainingError> {
        let shape = self.input_layout().shape();
        if branch.shape() != shape || self.output_layout().shape() != shape {
            return Err(DenseError::InvalidLayout.into());
        }
        self.next_input_generation(input)
    }

    fn encode_residual(
        &mut self,
        encoder: &mut wgpu::CommandEncoder,
        input: &ResidentTensor,
        branch: &ResidentTensor,
    ) -> Result<(ResidentTensor, ResidentTensor, ResidentTensor), TrainingError> {
        let skip = input.residual_add_into(encoder, branch)?;
        let prediction = self.encode_forward(encoder, Some(&skip))?;
        let output = skip.residual_add_into(encoder, &prediction)?;
        Ok((skip, prediction, output))
    }

    fn encode_forward(
        &mut self,
        encoder: &mut wgpu::CommandEncoder,
        new_input: Option<&ResidentTensor>,
    ) -> Result<ResidentTensor, TrainingError> {
        let g = &self.graph;
        encoder.clear_buffer(&g.validation, 0, None);
        encoder.clear_buffer(&g.pointwise_flags, 0, None);
        if let Some(guard) = &self.parameter_guard {
            encoder.copy_buffer_to_buffer(guard, 0, &g.validation, 0, 4);
        }
        if let Some(input) = new_input.or_else(|| self.input.source()) {
            encoder.copy_buffer_to_buffer(
                input.flags(),
                0,
                &g.validation,
                (g.nodes.len() + 1) as u64 * 4,
                4,
            );
        }
        let direct = new_input
            .map(ResidentTensor::values)
            .or_else(|| self.input.direct());
        let prediction = self.predictions.encode(g, encoder, direct)?;
        // Only the graph prefix belongs to the forward. The optional suffix
        // is re-armed separately for every direct LayerNorm pullback.
        encoder.copy_buffer_to_buffer(
            &g.validation,
            0,
            &self.forward_validation,
            0,
            self.forward_validation.size(),
        );
        Ok(prediction)
    }

    fn submit_forward(
        &mut self,
        encoder: wgpu::CommandEncoder,
        submission: u64,
        prediction: ResidentTensor,
        binding: Option<(u64, ResidentTensor)>,
    ) -> GraphForward {
        self.graph
            .device
            .runtime()
            .context()
            .queue()
            .submit(Some(encoder.finish()));
        self.record_forward(submission, prediction, binding)
    }

    fn record_forward(
        &mut self,
        submission: u64,
        prediction: ResidentTensor,
        binding: Option<(u64, ResidentTensor)>,
    ) -> GraphForward {
        if let Some((generation, input)) = binding {
            self.graph.batch_generation = generation;
            self.input = InputBinding::Direct(input);
        }
        let identity = Shared::new(ForwardIdentity {
            generation: self.input_generation(),
            submission,
            parameters: self.parameters.clone(),
        });
        self.current = Some(identity.clone());
        self.forwards = submission;
        GraphForward {
            identity,
            prediction,
        }
    }

    /// Exact VJP seeded by a same-device, same-logical-shape resident tensor.
    /// Repeat with independent band/cotangent tensors on the current forward.
    /// Terminal stages read the packed prefix directly. Offset and strided
    /// views are packed in this submission; no seed is retained by the tape.
    pub fn backward(
        &mut self,
        forward: &GraphForward,
        cotangent: &ResidentTensor,
    ) -> Result<GraphGradients, TrainingError> {
        let submission = self.check_backward(forward)?;
        let g = &self.graph;
        cotangent.require_context(g.device.runtime().context())?;
        if cotangent.layout().shape() != self.output_layout().shape() {
            return Err(DenseError::InvalidLayout.into());
        }
        let mut encoder = self.begin_backward();
        let cotangent = cotangent.contiguous_into(&mut encoder)?;
        encoder.copy_buffer_to_buffer(
            cotangent.flags(),
            0,
            &g.validation,
            g.nodes.len() as u64 * 4,
            4,
        );
        self.submit_backward(forward, submission, encoder, cotangent.values())
    }

    fn check_backward(&self, forward: &GraphForward) -> Result<u64, TrainingError> {
        if !self
            .current
            .as_ref()
            .is_some_and(|id| Shared::ptr_eq(id, &forward.identity))
        {
            return Err(TrainingError::StaleForward);
        }
        self.backwards.checked_add(1).ok_or(TrainingError::Overflow)
    }

    fn begin_backward(&self) -> wgpu::CommandEncoder {
        let g = &self.graph;
        let context = g.device.runtime().context();
        let mut encoder = context.device().create_command_encoder(&Default::default());
        // Restore forward-only guards: a bad seed must not poison future VJPs,
        // and a good seed must never mask an already-invalid forward.
        encoder.copy_buffer_to_buffer(
            &self.forward_validation,
            0,
            &g.validation,
            0,
            self.forward_validation.size(),
        );
        encoder.clear_buffer(&g.pointwise_flags, 0, None);
        encoder
    }

    fn submit_backward(
        &mut self,
        forward: &GraphForward,
        submission: u64,
        mut encoder: wgpu::CommandEncoder,
        terminal_seed: &wgpu::Buffer,
    ) -> Result<GraphGradients, TrainingError> {
        let g = &self.graph;
        let mut captured = self
            .outputs
            .encode(g, &mut encoder, self.input.direct(), terminal_seed)?
            .into_iter();
        let input = captured.next().expect("prepared input gradient capture");
        let parameters = captured.collect();
        g.device
            .runtime()
            .context()
            .queue()
            .submit(Some(encoder.finish()));
        self.backwards = submission;
        Ok(GraphGradients {
            input,
            parameters,
            forward: forward.identity.clone(),
            submission,
        })
    }
}
