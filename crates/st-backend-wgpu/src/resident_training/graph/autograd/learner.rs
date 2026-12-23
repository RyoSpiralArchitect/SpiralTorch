//! Explicit custom-loss SGD on the resident graph, not a ModuleTrainer policy.
use super::*;
mod composition;
use composition::Composition;
mod accumulator;
pub use accumulator::GraphGradientAccumulator;
mod clipping;
use clipping::Clipping;
use st_kernel_contracts::gradient_clip::GlobalNormClip;
mod momentum;
use momentum::Momentum;
use st_kernel_contracts::momentum::EmaMomentum;

const MAX_TERMS: usize = 256;

/// Owning same-forward contributions; assembling a batch does no GPU work.
#[derive(Default)]
pub struct GraphGradientBatch {
    terms: Vec<(GraphGradients, f32)>,
}
impl GraphGradientBatch {
    pub fn new() -> Self {
        Self::default()
    }
    pub fn len(&self) -> usize {
        self.terms.len()
    }
    pub fn is_empty(&self) -> bool {
        self.terms.is_empty()
    }
    pub fn add(&mut self, gradients: &GraphGradients, weight: f32) -> Result<(), TrainingError> {
        if self.terms.len() == MAX_TERMS || !weight.is_finite() {
            return Err(TrainingError::GradientTerms);
        }
        if self
            .terms
            .first()
            .is_some_and(|(g, _)| !Shared::ptr_eq(&g.forward, &gradients.forward))
        {
            return Err(TrainingError::StaleForward);
        }
        self.terms.push((gradients.clone(), weight));
        Ok(())
    }
}

/// Mutable counterpart of the frozen autograd workspace. Derivatives remain
/// exact; the explicitly selected gain normalization applies only at SGD.
pub struct ResidentGraphLearner {
    autograd: ResidentGraphAutograd,
    update_validation: wgpu::Buffer,
    composition: Composition,
    updates: u64,
    last_update: Option<(u64, u64)>,
    grad_clip: Option<GlobalNormClip>,
    clipping: Option<Clipping>,
    momentum_damping: Option<EmaMomentum>,
    momentum: Option<Momentum>,
}

impl ResidentGraphLearner {
    pub fn new(
        runtime: WgpuRuntime,
        definition: GraphDefinition,
        policy: GraphGradientPolicy,
        tile: MatmulTile,
        kernel: MatmulKernel,
        accumulation: MatmulAccumulation,
    ) -> Result<Self, TrainingError> {
        let graph = ResidentGraphTraining::prepare(
            runtime,
            definition,
            Preparation::Learner(policy),
            tile,
            kernel,
            accumulation,
        )?;
        let update_validation = runtime::empty_buffer::<u32>(
            graph.device.runtime().context().device(),
            "graph.learner.update_flags",
            graph.nodes.len() + 4,
            wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST,
        )?;
        let composition = Composition::new(&graph)?;
        Ok(Self {
            autograd: ResidentGraphAutograd::from_prepared(graph)?,
            update_validation,
            composition,
            updates: 0,
            last_update: None,
            grad_clip: None,
            clipping: None,
            momentum_damping: None,
            momentum: None,
        })
    }

    pub fn input_layout(&self) -> &NdLayout {
        self.autograd.input_layout()
    }
    pub fn output_layout(&self) -> &NdLayout {
        self.autograd.output_layout()
    }
    pub fn stage_count(&self) -> usize {
        self.autograd.stage_count()
    }
    pub fn parameter_count(&self) -> usize {
        self.autograd.parameter_count()
    }
    pub fn tensor_device(&self) -> &TensorDevice {
        self.autograd.tensor_device()
    }
    pub fn adapter_info(&self) -> &wgpu::AdapterInfo {
        self.autograd.adapter_info()
    }
    pub fn input_generation(&self) -> u64 {
        self.autograd.input_generation()
    }
    pub fn submitted_forwards(&self) -> u64 {
        self.autograd.submitted_forwards()
    }
    pub fn submitted_backwards(&self) -> u64 {
        self.autograd.submitted_backwards()
    }
    pub fn submitted_updates(&self) -> u64 {
        self.updates
    }
    pub fn gradient_policy(&self) -> GraphGradientPolicy {
        self.autograd.graph.policy
    }

    pub fn grad_clip_max_norm(&self) -> Option<f32> {
        self.grad_clip.map(GlobalNormClip::max_norm)
    }

    /// Clip the global norm after the selected gain policy and before SGD.
    /// Invalid configuration preserves the previous setting and parameter state.
    pub fn set_grad_clip_max_norm(&mut self, max_norm: f32) -> Result<(), TrainingError> {
        let clip = GlobalNormClip::new(max_norm)?;
        if self.clipping.is_none() {
            self.clipping = Some(Clipping::new(&self.autograd.graph)?);
        }
        if let Some(momentum) = &mut self.momentum {
            momentum.prepare_clipped(&self.autograd.graph, self.clipping.as_ref().unwrap())?;
        }
        self.grad_clip = Some(clip);
        Ok(())
    }

    pub fn clear_grad_clip(&mut self) {
        self.grad_clip = None;
    }

    pub fn momentum_damping(&self) -> Option<f32> {
        self.momentum_damping.map(EmaMomentum::damping)
    }

    /// Topos EMA, not heavy-ball momentum. Changing damping preserves history;
    /// enabling from a disabled state starts with zero history.
    pub fn set_momentum_damping(&mut self, damping: f32) -> Result<(), TrainingError> {
        let config = EmaMomentum::new(damping)?;
        let reset = self.momentum.is_some() && self.momentum_damping.is_none();
        if self.momentum.is_none() {
            self.momentum = Some(Momentum::new(&self.autograd.graph)?);
        }
        if let Some(clip) = &self.clipping {
            self.momentum
                .as_mut()
                .unwrap()
                .prepare_clipped(&self.autograd.graph, clip)?;
        }
        if reset {
            self.momentum.as_ref().unwrap().reset(&self.autograd.graph);
        }
        self.momentum_damping = Some(config);
        Ok(())
    }

    /// Disable history updates. Re-enabling resets history, rather than applying
    /// momentum from before intervening plain-SGD steps.
    pub fn clear_momentum(&mut self) {
        self.momentum_damping = None;
    }

    pub fn reset_momentum(&mut self) -> Result<(), TrainingError> {
        self.momentum_damping
            .ok_or(TrainingError::MissingMomentum)?;
        self.momentum.as_ref().unwrap().reset(&self.autograd.graph);
        Ok(())
    }

    /// Owning snapshots of the last committed history, including after a failed
    /// attempt. These are not an optimizer checkpoint or update-acceptance receipt.
    pub fn momentum_tensors(&self) -> Result<Vec<ResidentTensor>, TrainingError> {
        self.momentum_damping
            .ok_or(TrainingError::MissingMomentum)?;
        self.momentum
            .as_ref()
            .unwrap()
            .snapshot(&self.autograd.graph)
    }
    pub fn upload(&mut self, input: &[f32]) -> Result<(), TrainingError> {
        self.autograd.upload(input)
    }
    pub fn set_input_tensor(&mut self, input: &ResidentTensor) -> Result<(), TrainingError> {
        self.autograd.set_input_tensor(input)
    }
    /// Bind and predict in one submission, without changing the optimizer state.
    pub fn forward_with_input(
        &mut self,
        input: &ResidentTensor,
    ) -> Result<GraphForward, TrainingError> {
        self.autograd.forward_with_input(input)
    }
    pub fn forward(&mut self) -> Result<GraphForward, TrainingError> {
        self.autograd.forward()
    }
    pub fn backward(
        &mut self,
        forward: &GraphForward,
        cotangent: &ResidentTensor,
    ) -> Result<GraphGradients, TrainingError> {
        self.autograd.backward(forward, cotangent)
    }

    /// Checked seed evaluation and exact graph VJP in one GPU submission.
    /// See [ResidentGraphAutograd::backward_pointwise].
    pub fn backward_pointwise(
        &mut self,
        forward: &GraphForward,
        plan: &crate::resident_tensor::pointwise::PointwisePlan,
        inputs: &[&ResidentTensor],
    ) -> Result<GraphGradients, TrainingError> {
        self.autograd.backward_pointwise(forward, plan, inputs)
    }

    pub fn sgd(&mut self, gradients: &GraphGradients, rate: f32) -> Result<u64, TrainingError> {
        self.sgd_weighted(&[(gradients, 1.)], rate)
    }

    pub fn sgd_batch(
        &mut self,
        batch: &GraphGradientBatch,
        rate: f32,
    ) -> Result<u64, TrainingError> {
        self.sgd_weighted(
            &batch.terms.iter().map(|(g, w)| (g, *w)).collect::<Vec<_>>(),
            rate,
        )
    }

    /// Ordered sum of weight * exact VJP, then explicit gain policy and SGD.
    /// No gradient may come from a different workspace, input or parameter state.
    /// A zero coefficient does not erase an invalid source/intermediate.
    pub fn sgd_weighted(
        &mut self,
        terms: &[(&GraphGradients, f32)],
        rate: f32,
    ) -> Result<u64, TrainingError> {
        SgdStep::new(rate).map_err(|_| TrainingError::LearningRate)?;
        if terms.is_empty()
            || terms.len() > MAX_TERMS
            || terms.iter().any(|(_, weight)| !weight.is_finite())
        {
            return Err(TrainingError::GradientTerms);
        }
        let current = self
            .autograd
            .current
            .as_ref()
            .ok_or(TrainingError::StaleForward)?;
        if terms
            .iter()
            .any(|(g, _)| !Shared::ptr_eq(current, &g.forward))
        {
            return Err(TrainingError::StaleForward);
        }
        let attempt = self.updates.checked_add(1).ok_or(TrainingError::Overflow)?;
        let g = &self.autograd.graph;
        let context = g.device.runtime().context();
        let mut encoder = context.device().create_command_encoder(&Default::default());
        encoder.clear_buffer(&g.validation, 0, None);
        let weights = self.composition.encode(g, terms, &mut encoder);
        let source = (current.generation, current.submission);
        self.composition.write_weights(context.queue(), &weights);
        self.submit_update(encoder, rate, attempt, source);
        Ok(attempt)
    }

    fn submit_update(
        &mut self,
        mut encoder: wgpu::CommandEncoder,
        rate: f32,
        attempt: u64,
        source: (u64, u64),
    ) {
        let g = &self.autograd.graph;
        let context = g.device.runtime().context();
        if let Some(momentum) = self.momentum_damping {
            let workspace = self.momentum.as_ref().expect("prepared momentum workspace");
            workspace.encode(g, self.grad_clip.and(self.clipping.as_ref()), &mut encoder);
            workspace.write_config(g, rate, momentum.damping(), self.grad_clip.is_some());
        } else if self.grad_clip.is_some() {
            self.clipping
                .as_ref()
                .expect("prepared clipping workspace")
                .encode(g, &mut encoder);
            g.encode_passes(
                &mut encoder,
                &g.update_passes[g.parameters.len()..],
                &mut Default::default(),
            );
        } else {
            g.encode_passes(&mut encoder, &g.update_passes, &mut Default::default());
        }
        if let Some(clip) = self.grad_clip {
            let (mantissa, exponent) = clip.binary_parts();
            context.queue().write_buffer(
                &g.step_config,
                8,
                bytemuck::cast_slice(&[mantissa, exponent as f32]),
            );
        }
        // Only the stage and update flags belong to the receipt. The
        // trailing LayerNorm completion masks are backward scratch space.
        encoder.copy_buffer_to_buffer(
            &g.validation,
            0,
            &self.update_validation,
            0,
            self.update_validation.size(),
        );
        // Nothing fallible remains after changing a queue-visible learning rate.
        g.write_rate(rate);
        context.queue().submit(Some(encoder.finish()));
        self.last_update = Some(source);
        self.updates = attempt;
        self.autograd.current = None;
        self.autograd.parameters.revision = attempt;
    }

    /// Receipt of the latest attempted update, retained across later forwards.
    pub fn update_snapshot(&self) -> Result<GraphUpdateReadback, TrainingError> {
        let (generation, forward) = self.last_update.ok_or(TrainingError::MissingUpdate)?;
        Ok(GraphUpdateReadback {
            raw: readback::capture_new(
                self.autograd.graph.device.runtime().context(),
                &[&self.update_validation],
            )?,
            stages: self.autograd.graph.nodes.len() + 2,
            update: self.updates,
            generation,
            forward,
        })
    }

    /// Weight-only checkpoint; rejected transactions leave every parameter intact.
    pub fn parameter_snapshot(&self) -> Result<GraphParameterReadback, TrainingError> {
        self.autograd.graph.parameter_snapshot()
    }
}

/// An owning acceptance receipt, with no invented objective value.
pub struct GraphUpdateReadback {
    raw: readback::RawSnapshot,
    stages: usize,
    update: u64,
    generation: u64,
    forward: u64,
}
impl GraphUpdateReadback {
    pub fn submitted_update(&self) -> u64 {
        self.update
    }
    pub fn input_generation(&self) -> u64 {
        self.generation
    }
    pub fn submitted_forward(&self) -> u64 {
        self.forward
    }
    fn decode(bytes: &[u8], stages: usize, update: u64) -> Result<u64, TrainingError> {
        if readback::validation_flags(bytes, stages)? != bytes.len() {
            return Err(TrainingError::InvalidReadback);
        }
        Ok(update)
    }
    #[cfg(not(target_arch = "wasm32"))]
    pub fn read(self) -> Result<u64, TrainingError> {
        let Self {
            raw,
            stages,
            update,
            ..
        } = self;
        let bytes = raw.read()?;
        Self::decode(&bytes, stages, update)
    }
    #[cfg(target_arch = "wasm32")]
    pub async fn read_async(self) -> Result<u64, TrainingError> {
        let Self {
            raw,
            stages,
            update,
            ..
        } = self;
        let bytes = raw.read_async().await?;
        Self::decode(&bytes, stages, update)
    }
}
