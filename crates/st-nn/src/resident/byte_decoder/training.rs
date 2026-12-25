use super::*;
use crate::resident::residual_attention::{ResidualAutograd, ResidualTape};
use crate::resident::submission::{GraphSubmission, Joined};
use st_backend_wgpu::{
    resident_matmul::{MatmulAccumulation, MatmulKernel, MatmulTile},
    resident_tensor::{
        embedding::{ResidentEmbeddingForward, ResidentEmbeddingIndices},
        loss::ResidentLoss,
        ResidentTensor, TensorDevice, TensorError as GpuTensorError,
    },
    resident_training::{
        graph::{GraphCrossEntropy, GraphForward, GraphGradients, ResidentGraphAutograd},
        parameters::{
            ResidentParameterGradients, ResidentParameterScalarReadback, ResidentParameterSnapshot,
            ResidentParameterUpdate, ResidentParameters,
        },
        TrainingError,
    },
    runtime::WgpuRuntime,
};
use st_kernel_contracts::adamw::{AdamWConfig, AdamWState, AdamWStep};
use st_kernel_contracts::classification::CrossEntropySpec;
use st_kernel_contracts::gradient_clip::GlobalNormClip;

mod geometry;
use geometry::{GeometryAutograd, GeometryTape, RouterVjp};
mod diagnostic;
mod residual_edges;
pub use diagnostic::{
    ByteDecoderGraphDiagnostic, ByteDecoderGraphDiagnosticReadback, ByteDecoderNamedGraphDiagnostic,
};
pub use residual_edges::ByteDecoderResidualReadback;

/// An explicit stop-gradient control, not a different forward or a freeze of
/// router parameters. The caller must reapply its choice after checkpoint load.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ByteDecoderQueryPullback {
    #[default]
    Full,
    /// Keep query-graph parameter VJPs and every metric VJP, but stop the query
    /// graph's input VJP at the shared causal coordinates.
    StopCoordinates,
}

/// Optional resident observations for one backward. Reapply after restore.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ByteDecoderBackwardOptions {
    pub query_pullback: ByteDecoderQueryPullback,
    /// Keep the two embedding VJP summands and the shared wave drive VJP.
    pub retain_geometry_split: bool,
    /// Keep the [batch, heads, time, time] score VJP for one geometry block.
    /// Independent of the split: this can extend a quadratic buffer's lifetime.
    pub retain_geometry_pair_block: Option<usize>,
    /// Keep one mixture's pre-softmax logit VJP: [heads, components] for a
    /// shared router, [batch, heads, time, components] for a contextual one.
    pub retain_geometry_router_block: Option<usize>,
}

#[derive(Clone)]
pub struct ResidentByteBatch {
    indices: ResidentEmbeddingIndices,
    targets: ResidentTensor,
}

impl ResidentByteBatch {
    pub fn targets(&self) -> &ResidentTensor {
        &self.targets
    }
    pub fn shape(&self) -> &[usize] {
        self.indices.layout().shape()
    }
}

/// Optional caller-owned score biases. A causal mask cannot prevent leakage
/// from biases computed using future bytes. The producer owns that contract.
#[derive(Clone, Copy, Default)]
pub struct ByteDecoderBias<'a> {
    pub z_bias: Option<&'a ResidentTensor>,
    pub pair_bias: Option<&'a ResidentTensor>,
}

pub struct ByteDecoderBiasGradient {
    z_bias: Option<ResidentTensor>,
    // The derivative of an added pair score is shared by both summands.
    // Keep exactly one entry in the final gradient guard family.
    pair_bias: Option<ResidentTensor>,
    external_pair: bool,
    retain_geometry_pair: bool,
}

impl ByteDecoderBiasGradient {
    pub fn z_bias(&self) -> Option<&ResidentTensor> {
        self.z_bias.as_ref()
    }
    /// Gradient of a caller-supplied pair bias only, as before.
    pub fn pair_bias(&self) -> Option<&ResidentTensor> {
        self.pair_bias.as_ref().filter(|_| self.external_pair)
    }
    /// Cotangent entering the internal pair metric, before its own pullback.
    /// Only present for the selected block. Masked future keys have zero VJP.
    pub fn geometry_pair_bias(&self) -> Option<&ResidentTensor> {
        self.pair_bias
            .as_ref()
            .filter(|_| self.retain_geometry_pair)
    }
}

pub struct ResidentByteDecoderForward {
    parameters: ResidentParameterSnapshot,
    submission: u64,
    token: ResidentEmbeddingForward,
    position: ResidentEmbeddingForward,
    geometry: Option<GeometryTape>,
    external_pair_biases: Vec<bool>,
    blocks: Vec<ResidualTape>,
    head: GraphForward,
    targets: ResidentTensor,
}

impl ResidentByteDecoderForward {
    pub fn prediction(&self) -> &ResidentTensor {
        self.head.prediction()
    }
    pub fn parameter_revision(&self) -> u64 {
        self.parameters.revision()
    }
    /// The immutable weights used by this forward, even after its owner's next update.
    pub fn parameter_snapshot(&self) -> &ResidentParameterSnapshot {
        &self.parameters
    }
    /// This forward's internal geometry scores `[batch,heads,time,time]`, before
    /// external biases or QK content. No readback or normalization is implicit.
    /// Ordinary models and out-of-range blocks return None.
    pub fn geometry_pair_bias(&self, block: usize) -> Option<&ResidentTensor> {
        self.geometry.as_ref()?.get_bias(block)
    }
    /// Resident softmax masses from this exact forward's router.
    /// Fixed-routing and ordinary models return None; reading is explicit.
    /// Shared weights are `[H,K]`; contextual weights are `[B,H,Q,K]`.
    pub fn geometry_mixture_weights(&self, block: usize) -> Option<&ResidentTensor> {
        self.geometry.as_ref()?.mixture_weights(block)
    }
    /// The shifted labels are captured from this forward's own byte batch.
    pub fn next_byte_loss(&self, spec: CrossEntropySpec) -> Result<ResidentLoss, InferenceError> {
        Ok(self.next_byte_graph_loss(spec)?.into_loss())
    }

    pub(in crate::resident) fn next_byte_graph_loss(
        &self,
        spec: CrossEntropySpec,
    ) -> Result<GraphCrossEntropy, InferenceError> {
        require_uncommitted_route()?;
        Ok(self.head.cross_entropy_with_logits(&self.targets, spec)?)
    }
}

pub struct ResidentByteDecoderVjp {
    parameters: Vec<ResidentTensor>,
    bound: ResidentParameterGradients,
    embedding_output: ResidentTensor,
    geometry_split: Option<Box<GeometrySplit>>,
    router_logits: Option<Box<(usize, ResidentTensor)>>,
    biases: Vec<ByteDecoderBiasGradient>,
    query_pullback: ByteDecoderQueryPullback,
}

struct GeometrySplit {
    blocks: ResidentTensor,
    geometry: ResidentTensor,
    drive: ResidentTensor,
}

impl ResidentByteDecoderVjp {
    pub fn query_pullback(&self) -> ByteDecoderQueryPullback {
        self.query_pullback
    }

    pub fn parameter_gradients(&self) -> &[ResidentTensor] {
        &self.parameters
    }
    /// Gradient of the summed byte/position vectors, not a derivative of byte IDs.
    pub fn embedding_output_gradient(&self) -> &ResidentTensor {
        &self.embedding_output
    }
    /// First summand of the embedding VJP when retaining the split. The block
    /// stack still saw the geometry-biased forward; this is not an ablation.
    pub fn block_stack_input_gradient(&self) -> Option<&ResidentTensor> {
        self.geometry_split.as_ref().map(|s| &s.blocks)
    }
    /// Second summand: the input gradient of the shared geometry projection.
    /// Like the block gradient, this precedes embedding scatter and clipping.
    pub fn geometry_input_gradient(&self) -> Option<&ResidentTensor> {
        self.geometry_split.as_ref().map(|s| &s.geometry)
    }
    /// Cotangent entering projection backward from the causal wave. Its last
    /// dimension is the drive width, not necessarily the embedding width.
    pub fn geometry_drive_gradient(&self) -> Option<&ResidentTensor> {
        self.geometry_split.as_ref().map(|s| &s.drive)
    }
    /// Seeded gradient of pre-softmax mixture logits in the same logical
    /// order as the forward's mixture weights. A contextual router retains
    /// individual queries, before reduction to the shared logit parameter.
    /// Returns None for any block not requested in this backward.
    pub fn geometry_router_logits_gradient(&self, block: usize) -> Option<&ResidentTensor> {
        let (selected, gradient) = self.router_logits.as_deref()?;
        (*selected == block).then_some(gradient)
    }
    pub fn bias_gradients(&self) -> &[ByteDecoderBiasGradient] {
        &self.biases
    }
}

/// One owner/revision and one update decision across tables, geometry, blocks and head.
pub struct ResidentByteDecoder {
    checkpoint_template: super::checkpoint::CheckpointTemplate,
    parameters: ResidentParameters,
    parameter_layout: ByteDecoderParameterLayout,
    positions: ResidentEmbeddingIndices,
    geometry: Option<GeometryAutograd>,
    blocks: Vec<ResidualAutograd>,
    head: ResidentGraphAutograd,
    bound_revision: Option<u64>,
    forwards: u64,
    latest: Option<u64>,
}

impl ByteDecoderPlan {
    pub fn compile_training_wgpu(
        &self,
        runtime: WgpuRuntime,
    ) -> Result<ResidentByteDecoder, InferenceError> {
        self.compile_training_wgpu_with_options(
            runtime,
            Default::default(),
            MatmulKernel::Scalar,
            Default::default(),
        )
    }
    pub fn compile_training_wgpu_with_options(
        &self,
        runtime: WgpuRuntime,
        tile: MatmulTile,
        kernel: MatmulKernel,
        accumulation: MatmulAccumulation,
    ) -> Result<ResidentByteDecoder, InferenceError> {
        self.compile_training_wgpu_at_revision(runtime, tile, kernel, accumulation, 0)
    }

    pub(super) fn compile_training_wgpu_at_revision(
        &self,
        runtime: WgpuRuntime,
        tile: MatmulTile,
        kernel: MatmulKernel,
        accumulation: MatmulAccumulation,
        attempted_revision: u64,
    ) -> Result<ResidentByteDecoder, InferenceError> {
        require_uncommitted_route()?;
        let checkpoint_template = super::checkpoint::CheckpointTemplate::new(self)?;
        let device = TensorDevice::new(runtime.clone())?;
        let mut values = vec![
            device.upload(&self.token.shape, &self.token.values)?,
            device.upload(&self.position.shape, &self.position.values)?,
        ];
        let geometry = match (&self.geometry, self.parameters.geometry()) {
            (Some(plan), Some(layout)) => {
                for p in plan.parameter_values()? {
                    values.push(device.upload(&p.shape, &p.values)?);
                }
                Some(GeometryAutograd::new(
                    plan,
                    layout.clone(),
                    &device,
                    tile,
                    kernel,
                    accumulation,
                )?)
            }
            (None, None) => None,
            _ => return Err(TrainingError::ParameterLayout.into()),
        };
        let mut blocks = Vec::new();
        for block in &self.blocks {
            for p in block.parameter_values()? {
                values.push(device.upload(&p.shape, &p.values)?);
            }
            blocks.push(ResidualAutograd::new(
                block,
                runtime.clone(),
                tile,
                kernel,
                accumulation,
            )?);
        }
        let head = self.head.graph_definition()?;
        for p in head.parameters() {
            values.push(device.upload(&p.shape, &p.values)?);
        }
        if values.len() != self.parameters.len() {
            return Err(TrainingError::ParameterLayout.into());
        }
        let [batch, sequence, _] = <[usize; 3]>::try_from(self.input_layout().shape()).unwrap();
        let positions: Vec<_> = (0..batch).flat_map(|_| 0..sequence).collect();
        Ok(ResidentByteDecoder {
            checkpoint_template,
            positions: device.upload_embedding_indices(
                &[batch, sequence],
                self.position.shape[0],
                &positions,
            )?,
            parameters: ResidentParameters::from_restored_values(values, attempted_revision)?,
            parameter_layout: self.parameters.clone(),
            geometry,
            blocks,
            head: ResidentGraphAutograd::new(runtime, head, tile, kernel, accumulation)?,
            bound_revision: None,
            forwards: 0,
            latest: None,
        })
    }
}

impl ResidentByteDecoder {
    pub(in crate::resident) fn snapshot_training_ce(
        &self,
        update: &ResidentParameterUpdate,
        loss: &GraphCrossEntropy,
    ) -> Result<ResidentParameterScalarReadback, TrainingError> {
        self.head.snapshot_update_with_ce(update, loss)
    }

    /// Retain a complete immutable model revision without submitting GPU
    /// commands or mapping memory. Call `snapshot()` on the returned handles
    /// later to copy it. This still extends GPU resource lifetimes.
    pub fn retain_checkpoint(&self) -> Result<ByteDecoderCheckpointHandles, InferenceError> {
        require_uncommitted_route()?;
        Ok(self.checkpoint_template.retain(
            self.tensor_device(),
            self.parameter_snapshot(),
            self.parameters.retain_adamw_snapshot(),
        ))
    }

    /// Submit one complete immutable model capture without mapping GPU memory.
    /// Read it explicitly (asynchronously in a browser) to obtain a checkpoint.
    pub fn checkpoint_snapshot(&self) -> Result<ByteDecoderCheckpointReadback, InferenceError> {
        require_uncommitted_route()?;
        self.checkpoint_template.capture(
            self.tensor_device(),
            self.parameter_snapshot(),
            self.parameters.adamw_snapshot()?,
        )
    }

    pub fn adamw_config(&self) -> Option<AdamWConfig> {
        self.parameters.adamw_config()
    }

    /// Start zero history once. Geometry and ordinary parameters share the same
    /// owner; explicit per-tensor zero rates freeze moments and accepted clocks.
    pub fn enable_adamw(&mut self, config: AdamWConfig) -> Result<(), InferenceError> {
        require_uncommitted_route()?;
        Ok(self.parameters.enable_adamw(config)?)
    }

    pub(in crate::resident::byte_decoder) fn restore_adamw(
        &mut self,
        state: &AdamWState,
    ) -> Result<(), InferenceError> {
        Ok(self.parameters.restore_adamw(state)?)
    }

    pub fn adamw(
        &mut self,
        gradients: &ResidentByteDecoderVjp,
        step: AdamWStep,
    ) -> Result<ResidentParameterUpdate, InferenceError> {
        require_uncommitted_route()?;
        let update = self.parameters.adamw(&gradients.bound, step)?;
        self.latest = None;
        Ok(update)
    }

    pub fn adamw_with_steps(
        &mut self,
        gradients: &ResidentByteDecoderVjp,
        steps: &[AdamWStep],
    ) -> Result<ResidentParameterUpdate, InferenceError> {
        require_uncommitted_route()?;
        let update = self.parameters.adamw_with_steps(&gradients.bound, steps)?;
        self.latest = None;
        Ok(update)
    }

    /// Apply one explicit global clip across nonzero-rate model/geometry
    /// parameters before AdamW moments. Frozen derivatives still validate.
    /// Retain and reapply this caller-owned training recipe after checkpoint load.
    pub fn adamw_with_steps_clipped(
        &mut self,
        gradients: &ResidentByteDecoderVjp,
        steps: &[AdamWStep],
        clip: GlobalNormClip,
    ) -> Result<ResidentParameterUpdate, InferenceError> {
        require_uncommitted_route()?;
        let update = self
            .parameters
            .adamw_with_steps_clipped(&gradients.bound, steps, clip)?;
        self.latest = None;
        Ok(update)
    }

    pub fn tensor_device(&self) -> &TensorDevice {
        self.parameters.tensor_device()
    }
    pub fn input_layout(&self) -> &NdLayout {
        self.blocks[0].input_layout()
    }
    pub fn output_layout(&self) -> &NdLayout {
        self.head.output_layout()
    }
    pub fn parameter_layout(&self) -> &ByteDecoderParameterLayout {
        &self.parameter_layout
    }
    pub fn parameter_snapshot(&self) -> ResidentParameterSnapshot {
        self.parameters.snapshot()
    }

    pub fn prepare_batch(&self, batch: &ByteLmBatch) -> Result<ResidentByteBatch, InferenceError> {
        require_uncommitted_route()?;
        if batch.shape.as_slice() != &self.input_layout().shape()[..2] {
            return Err(InferenceError::ByteDecoder(
                "batch shape differs from the compiled model",
            ));
        }
        let ids: Vec<_> = batch.input.iter().map(|&b| usize::from(b)).collect();
        let targets: Vec<_> = batch.targets.iter().map(|&b| f32::from(b)).collect();
        Ok(ResidentByteBatch {
            indices: self.tensor_device().upload_embedding_indices(
                &batch.shape,
                BYTE_LM_VOCAB,
                &ids,
            )?,
            targets: self.tensor_device().upload(&batch.shape, &targets)?,
        })
    }

    pub fn forward(
        &mut self,
        batch: &ResidentByteBatch,
    ) -> Result<ResidentByteDecoderForward, InferenceError> {
        self.forward_with_external_biases(
            batch,
            &vec![ByteDecoderBias::default(); self.blocks.len()],
        )
    }

    /// Advanced seam: causality is conditional on each external bias producer.
    /// Use `forward` for the self-contained causal byte model.
    pub fn forward_with_external_biases(
        &mut self,
        batch: &ResidentByteBatch,
        biases: &[ByteDecoderBias<'_>],
    ) -> Result<ResidentByteDecoderForward, InferenceError> {
        self.forward_scheduled(batch, biases, &mut Joined)
    }

    fn forward_scheduled(
        &mut self,
        batch: &ResidentByteBatch,
        biases: &[ByteDecoderBias<'_>],
        schedule: &mut impl GraphSubmission,
    ) -> Result<ResidentByteDecoderForward, InferenceError> {
        require_uncommitted_route()?;
        if batch.shape() != &self.input_layout().shape()[..2] || biases.len() != self.blocks.len() {
            return Err(InferenceError::ByteDecoder(
                "batch or bias count differs from the compiled model",
            ));
        }
        if !batch
            .indices
            .device()
            .runtime()
            .context()
            .shares_handles_with(self.tensor_device().runtime().context())
        {
            return Err(GpuTensorError::DeviceMismatch.into());
        }
        for (block, bias) in self.blocks.iter().zip(biases) {
            block.validate_biases(bias.z_bias, bias.pair_bias)?;
        }
        let submission = self
            .forwards
            .checked_add(1)
            .ok_or(TrainingError::Overflow)?;
        self.latest = None;
        let parameters = self.parameters.snapshot();
        if self.bound_revision != Some(parameters.revision()) {
            if let Some(geometry) = &mut self.geometry {
                geometry.set_parameters(parameters.values())?;
            }
            for (block, range) in self.blocks.iter_mut().zip(self.parameter_layout.blocks()) {
                block.set_parameters(&parameters.values()[range.clone()])?;
            }
            self.head
                .set_parameter_tensors(&parameters.values()[self.parameter_layout.head()])?;
            self.bound_revision = Some(parameters.revision());
        }
        let token = parameters.values()[0].embedding(&batch.indices)?;
        let position = parameters.values()[1].embedding(&self.positions)?;
        let mut input = schedule.embedding_sum(token.prediction(), position.prediction())?;
        let geometry = self
            .geometry
            .as_mut()
            .map(|g| g.forward(&input, parameters.values(), schedule))
            .transpose()?;
        let mut blocks = Vec::new();
        for (index, (block, bias)) in self.blocks.iter_mut().zip(biases).enumerate() {
            let pair = match (&geometry, bias.pair_bias) {
                (Some(g), Some(external)) => Some(g.bias(index).add(external)?),
                (Some(g), None) => Some(g.bias(index).clone()),
                (None, external) => external.cloned(),
            };
            let tape = block.forward(&input, bias.z_bias, pair.as_ref(), schedule)?;
            input = tape.prediction().clone();
            blocks.push(tape);
        }
        let head = schedule.bind(&mut self.head, &input)?;
        self.forwards = submission;
        self.latest = Some(submission);
        Ok(ResidentByteDecoderForward {
            parameters,
            submission,
            token,
            position,
            geometry,
            external_pair_biases: biases.iter().map(|b| b.pair_bias.is_some()).collect(),
            blocks,
            head,
            targets: batch.targets.clone(),
        })
    }

    pub fn backward(
        &mut self,
        forward: &ResidentByteDecoderForward,
        cotangent: &ResidentTensor,
    ) -> Result<ResidentByteDecoderVjp, InferenceError> {
        self.backward_with_query_pullback(forward, cotangent, ByteDecoderQueryPullback::Full)
    }

    /// Apply an intentional query-coordinate stop-gradient for training or
    /// paired ablation. This does not change the captured forward or weights.
    /// StopCoordinates requires an actual contextual router. The ordinary
    /// backward path always uses Full; checkpoint schemas are unchanged.
    pub fn backward_with_query_pullback(
        &mut self,
        forward: &ResidentByteDecoderForward,
        cotangent: &ResidentTensor,
        query_pullback: ByteDecoderQueryPullback,
    ) -> Result<ResidentByteDecoderVjp, InferenceError> {
        self.backward_with_options(
            forward,
            cotangent,
            ByteDecoderBackwardOptions {
                query_pullback,
                ..Default::default()
            },
        )
    }

    /// Retain both operands of the embedding gradient sum and the wave drive
    /// cotangent from this backward. Requires causal geometry. The three extra
    /// resident handles share the final gradient guard; no replay or readback.
    /// Only the original parameter gradients participate in clipping/updates.
    pub fn backward_with_geometry_split(
        &mut self,
        forward: &ResidentByteDecoderForward,
        cotangent: &ResidentTensor,
        query_pullback: ByteDecoderQueryPullback,
    ) -> Result<ResidentByteDecoderVjp, InferenceError> {
        self.backward_with_options(
            forward,
            cotangent,
            ByteDecoderBackwardOptions {
                query_pullback,
                retain_geometry_split: true,
                ..Default::default()
            },
        )
    }

    /// Select optional geometry cotangents from the same VJP. These are not
    /// optimizer slots and require no extra forward, backward or host read.
    pub fn backward_with_options(
        &mut self,
        forward: &ResidentByteDecoderForward,
        cotangent: &ResidentTensor,
        options: ByteDecoderBackwardOptions,
    ) -> Result<ResidentByteDecoderVjp, InferenceError> {
        self.backward_with_feed_vjp(forward, cotangent, options, |_, g, t, c| g.backward(t, c))
    }

    pub(crate) fn backward_with_feed_vjp(
        &mut self,
        forward: &ResidentByteDecoderForward,
        cotangent: &ResidentTensor,
        options: ByteDecoderBackwardOptions,
        mut feed_vjp: impl FnMut(
            usize,
            &mut ResidentGraphAutograd,
            &GraphForward,
            &ResidentTensor,
        ) -> Result<GraphGradients, TrainingError>,
    ) -> Result<ResidentByteDecoderVjp, InferenceError> {
        require_uncommitted_route()?;
        if self.latest != Some(forward.submission)
            || !self.parameters.is_current(&forward.parameters)
        {
            return Err(TrainingError::StaleForward.into());
        }
        let ByteDecoderBackwardOptions {
            query_pullback,
            retain_geometry_split,
            retain_geometry_pair_block,
            retain_geometry_router_block,
        } = options;
        if let Some(block) = retain_geometry_router_block {
            if forward.geometry_mixture_weights(block).is_none() {
                return Err(InferenceError::ByteDecoder(
                    "geometry router retention requires an existing mixture block",
                ));
            }
        }
        if let Some(block) = retain_geometry_pair_block {
            if forward.geometry_pair_bias(block).is_none() {
                return Err(InferenceError::ByteDecoder(
                    "geometry pair retention requires an existing causal geometry block",
                ));
            }
        }
        if retain_geometry_split && self.geometry.is_none() {
            return Err(InferenceError::ByteDecoder(
                "geometry split requires causal geometry",
            ));
        }
        if query_pullback == ByteDecoderQueryPullback::StopCoordinates
            && !self
                .parameter_layout
                .geometry()
                .is_some_and(|g| !g.query_projections().is_empty())
        {
            return Err(InferenceError::ByteDecoder(
                "query stop-gradient requires contextual routing",
            ));
        }
        let guarded = self
            .tensor_device()
            .guard_together(&[cotangent, forward.prediction()])?;
        let head = self.head.backward(&forward.head, &guarded[0])?;
        let mut input = head.input_gradient().clone();
        let mut block_parameters = Vec::new();
        let mut biases = Vec::new();
        for (i, (block, tape)) in self
            .blocks
            .iter_mut()
            .zip(&forward.blocks)
            .enumerate()
            .rev()
        {
            let gradient =
                block.backward_with_feed(tape, &input, |g, t, c| feed_vjp(i, g, t, c))?;
            input = gradient.input;
            block_parameters.push(gradient.parameters);
            biases.push(ByteDecoderBiasGradient {
                z_bias: gradient.z_bias,
                pair_bias: gradient.pair_bias,
                external_pair: forward.external_pair_biases[i],
                retain_geometry_pair: retain_geometry_pair_block == Some(i),
            });
        }
        block_parameters.reverse();
        biases.reverse();
        let mut parameters = Vec::new();
        let (geometry_split, router) = match (&mut self.geometry, &forward.geometry) {
            (Some(geometry), Some(tape)) => {
                let gradient = geometry.backward(tape, &biases, options)?;
                let sum = input.residual_add(&gradient.input)?;
                parameters.extend(gradient.parameters);
                let split = gradient.drive.map(|drive| {
                    Box::new(GeometrySplit {
                        blocks: input,
                        geometry: gradient.input,
                        drive,
                    })
                });
                input = sum;
                (split, gradient.router)
            }
            (None, None) => (None, None),
            _ => return Err(TrainingError::ParameterLayout.into()),
        };
        for bias in &mut biases {
            if !bias.external_pair && !bias.retain_geometry_pair {
                bias.pair_bias = None;
            }
        }
        parameters.extend(block_parameters.into_iter().flatten());
        parameters.extend(head.parameter_gradients().iter().cloned());
        let mut vjp = self.bind_vjp(forward, input, parameters, biases, geometry_split, router)?;
        vjp.query_pullback = query_pullback;
        Ok(vjp)
    }

    fn bind_vjp(
        &self,
        forward: &ResidentByteDecoderForward,
        input: ResidentTensor,
        trailing_parameters: Vec<ResidentTensor>,
        mut biases: Vec<ByteDecoderBiasGradient>,
        mut geometry_split: Option<Box<GeometrySplit>>,
        router: Option<RouterVjp>,
    ) -> Result<ResidentByteDecoderVjp, InferenceError> {
        let mut parameters = vec![
            forward.token.backward(&input)?,
            forward.position.backward(&input)?,
        ];
        parameters.extend(trailing_parameters);
        let count = parameters.len();
        if count != self.parameter_layout.len() {
            return Err(TrainingError::ParameterLayout.into());
        }
        // Join AFTER embedding accumulation: a late repeated-ID overflow must
        // invalidate every earlier head/block/input/geometry derivative too.
        let mut family = parameters;
        family.push(input);
        for bias in &biases {
            family.extend(bias.z_bias.iter().cloned());
            family.extend(bias.pair_bias.iter().cloned());
        }
        if let Some(split) = &geometry_split {
            family.extend([
                split.blocks.clone(),
                split.geometry.clone(),
                split.drive.clone(),
            ]);
        }
        if let Some(RouterVjp::Query { logits, .. }) = &router {
            family.push(logits.clone());
        }
        let mut family = self
            .tensor_device()
            .guard_together(&family.iter().collect::<Vec<_>>())?
            .into_iter();
        let parameters: Vec<_> = family.by_ref().take(count).collect();
        let embedding_output = family.next().unwrap();
        for bias in &mut biases {
            if bias.z_bias.is_some() {
                bias.z_bias = family.next();
            }
            if bias.pair_bias.is_some() {
                bias.pair_bias = family.next();
            }
        }
        if let Some(split) = &mut geometry_split {
            split.blocks = family.next().ok_or(TrainingError::ParameterLayout)?;
            split.geometry = family.next().ok_or(TrainingError::ParameterLayout)?;
            split.drive = family.next().ok_or(TrainingError::ParameterLayout)?;
        }
        // The shared logit gradient is already a guarded parameter. Only
        // contextual routing has a separate, unreduced tensor to rebind.
        let router_logits = match router {
            Some(RouterVjp::Shared { block, slot }) => {
                let logits = parameters.get(slot).ok_or(TrainingError::ParameterLayout)?;
                Some(Box::new((block, logits.clone())))
            }
            Some(RouterVjp::Query { block, .. }) => {
                let logits = family.next().ok_or(TrainingError::ParameterLayout)?;
                Some(Box::new((block, logits)))
            }
            None => None,
        };
        let bound = forward.parameters.bind_gradients(parameters.clone())?;
        Ok(ResidentByteDecoderVjp {
            query_pullback: ByteDecoderQueryPullback::Full,
            parameters,
            bound,
            embedding_output,
            geometry_split,
            router_logits,
            biases,
        })
    }

    pub fn sgd(
        &mut self,
        gradients: &ResidentByteDecoderVjp,
        rate: f32,
    ) -> Result<ResidentParameterUpdate, InferenceError> {
        require_uncommitted_route()?;
        let update = self.parameters.sgd(&gradients.bound, rate)?;
        self.latest = None;
        Ok(update)
    }

    /// Apply one rate per tensor in `parameter_layout()` order under the same
    /// model-wide acceptance decision as `sgd`. Zero freezes values, not VJPs:
    /// geometry can keep contributing to embedding gradients while its own
    /// parameters remain unchanged. Frozen derivatives still participate in
    /// finite-value/validity checks. Callers retain the rate policy for resume;
    /// the model checkpoint stores values and revision, not per-step rates.
    pub fn sgd_with_rates(
        &mut self,
        gradients: &ResidentByteDecoderVjp,
        rates: &[f32],
    ) -> Result<ResidentParameterUpdate, InferenceError> {
        require_uncommitted_route()?;
        let update = self.parameters.sgd_with_rates(&gradients.bound, rates)?;
        self.latest = None;
        Ok(update)
    }

    /// Explicit global clipping before per-parameter SGD; zero-rate geometry
    /// remains frozen without hiding invalid derivatives. No implicit readback.
    /// Like rates, the clip is a caller-owned step input, not checkpoint state.
    pub fn sgd_with_rates_clipped(
        &mut self,
        gradients: &ResidentByteDecoderVjp,
        rates: &[f32],
        clip: GlobalNormClip,
    ) -> Result<ResidentParameterUpdate, InferenceError> {
        require_uncommitted_route()?;
        let update = self
            .parameters
            .sgd_with_rates_clipped(&gradients.bound, rates, clip)?;
        self.latest = None;
        Ok(update)
    }
}

#[cfg(all(test, not(target_arch = "wasm32")))]
mod tests;
