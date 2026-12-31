//! Exact first-order LM-loss pullback through a frozen decoder into geometry.
//! Checkpoint block boundaries; replay only one block's internal tape at a time.
use super::*;
use crate::geometry_artifact::GeometryAdapterTensorRole;
use crate::geometry_runtime::{NativeGeometryBatch, ParameterGradients as Parameters};
use crate::query_mixture::{ProjectedRouter, RouterGradients};
use st_kernel_contracts::attention::attention_key_lag_vjp_reference;
use std::collections::BTreeMap;

mod accumulation;
pub use accumulation::NativeCausalLmAccumulator;

/// Sealed gradients from one model/artifact snapshot, not a caller-authored update.
#[derive(Debug)]
pub struct NativeCausalLmGradients {
    base_id: String,
    readout_accumulator: CausalLmReadoutAccumulator,
    geometry_id: String,
    shape: [usize; 2],
    target_tokens: usize,
    objective: CausalLmObjective,
    loss: f32,
    causal_loss: f32,
    parameters: Parameters,
    causal_parameters: Option<Parameters>,
    repetition: Option<RepetitionGradients>,
    repetition_denominator: usize,
}

#[derive(Debug)]
struct RepetitionGradients {
    loss: f32,
    active_positions: usize,
    parameters: Parameters,
}

impl NativeCausalLmGradients {
    pub fn loss(&self) -> f32 {
        self.loss
    }
    pub fn causal_loss(&self) -> f32 {
        self.causal_loss
    }
    pub fn repetition_loss(&self) -> f32 {
        self.repetition.as_ref().map_or(0., |r| r.loss)
    }
    pub fn repetition_positions(&self) -> usize {
        self.repetition.as_ref().map_or(0, |r| r.active_positions)
    }
    /// Divisor of the negative loss, including exempt active positions when requested.
    pub fn repetition_denominator(&self) -> usize {
        self.repetition_denominator
    }
    pub fn base_model_identity(&self) -> &str {
        &self.base_id
    }
    pub fn readout_accumulator(&self) -> CausalLmReadoutAccumulator {
        self.readout_accumulator
    }
    pub fn geometry_artifact_id(&self) -> &str {
        &self.geometry_id
    }
    pub fn window_shape(&self) -> [usize; 2] {
        self.shape
    }
    pub fn target_tokens(&self) -> usize {
        self.target_tokens
    }
    pub fn objective(&self) -> CausalLmObjective {
        self.objective
    }
    pub fn parameters(&self) -> &Parameters {
        &self.parameters
    }
}

/// Primal checkpoints and the native CE seed. Only an auxiliary objective
/// needs to retain logits after this point.
pub(super) struct TrainingReadout {
    pub checkpoints: Vec<Tensor>,
    pub hidden_rows: usize,
    pub selected: Tensor,
    pub logits: Tensor,
    pub d_normalized: Tensor,
    pub loss: f32,
    pub competition: Option<objective::CompetitionReport>,
}

pub(super) struct TrainingPrimal {
    pub checkpoints: Vec<Tensor>,
    pub hidden_rows: usize,
    pub selected: Tensor,
    pub logits: Tensor,
}

pub(super) fn frozen_pullback(
    weight: &PackedB,
    cache: &OnceLock<Result<PackedB, String>>,
    upstream: &Tensor,
    precision: CausalLmHeadPrecision,
) -> CausalLmResult<Tensor> {
    // Serialize construction, not just publication: concurrent first calls must
    // not each allocate a vocabulary-sized transpose. Frozen layout errors are
    // deterministic, so they can be retained alongside successful initialization.
    let weight = cache
        .get_or_init(|| weight.transposed().map_err(|e| e.to_string()))
        .as_ref()
        .map_err(|e| e.clone())?;
    precision.multiply(upstream, weight)
}

impl Dense {
    fn backward_input(&self, upstream: &Tensor) -> CausalLmResult<Tensor> {
        frozen_pullback(
            &self.weight,
            &self.backward_weight,
            upstream,
            CausalLmHeadPrecision::F32,
        )
    }
}

impl DecoderBlock {
    /// Shared MLP branch of the decoder VJP. A production step supplies a no-op
    /// visitor; a read-only probe can copy individual adjoints before they drop.
    pub(super) fn mlp_input_pullback(
        &self,
        pre_gelu: &Tensor,
        after_attention: &Tensor,
        upstream: &Tensor,
        epsilon: f32,
        mut visit: impl FnMut(&'static str, &Tensor) -> CausalLmResult<()>,
    ) -> CausalLmResult<Tensor> {
        let d_gelu = self.contract.backward_input(upstream)?;
        visit("mlp_contract_input", &d_gelu)?;
        let d_expand = pre_gelu.gelu_backward_with_backend(&d_gelu, TensorUtilBackend::Cpu)?;
        visit("gelu_input", &d_expand)?;
        let d_norm = self.expand.backward_input(&d_expand)?;
        visit("mlp_expand_input", &d_norm)?;
        let d_residual =
            after_attention.layer_norm_input_backward(&self.second_norm.gamma, &d_norm, epsilon)?;
        visit("mlp_norm_input", &d_residual)?;
        Ok(d_residual)
    }
}

pub(super) fn ordinary_loss_seed(
    logits: &Tensor,
    labels: &[i64],
    config: CrossEntropyConfig,
) -> CausalLmResult<(f32, Tensor)> {
    let loss = logits.cross_entropy_with_logits(labels, config)?.data()[0];
    let seed = Tensor::from_vec(1, 1, vec![1.])?;
    Ok((
        loss,
        logits.cross_entropy_with_logits_backward(labels, config, &seed)?,
    ))
}

pub(super) enum DecoderTarget<'a> {
    GeometryFrom(&'a str),
    Lora,
    Joint,
    Projection(&'a mut dyn projection_probe::ProjectionCapture),
    QkvWeight(&'a mut Option<Tensor>),
    WaveQkv {
        bias: &'a [f32],
        features: &'a [f32],
        geometry: &'a mut Option<Vec<f32>>,
        partition: Option<(&'a [usize], &'a mut Vec<f32>)>,
        weight: &'a mut Option<Tensor>,
    },
    Router(
        &'a ProjectedRouter,
        &'a mut Option<RouterGradients>,
        Option<query_geometry::QueryTarget<'a>>,
    ),
}

fn geometry_pullback(
    path: String,
    tape: &mut Option<NativeGeometryBatch>,
    upstream: Tensor,
    parameters: &mut Parameters,
    target: &DecoderTarget<'_>,
    trace: Option<&mut observation::AdaptationTrace>,
    last_lane: bool,
) -> CausalLmResult<Option<Tensor>> {
    // The last cotangent consumes the tape, just as in the single-objective path.
    let owned = if last_lane { tape.take() } else { None };
    if let Some(batch) = owned.as_ref().or(tape.as_ref()) {
        if matches!(
            target,
            DecoderTarget::Lora
                | DecoderTarget::Projection(_)
                | DecoderTarget::QkvWeight(_)
                | DecoderTarget::WaveQkv { .. }
                | DecoderTarget::Router(..)
        ) {
            let input = batch.vjp_input(upstream.data())?;
            if let Some(t) = trace {
                t.pullback(&path, batch, &upstream, Some(&input))?;
            }
            return Ok(Some(input));
        }
        let (input, gradient) = if matches!(target, DecoderTarget::GeometryFrom(first) if path == *first)
        {
            (None, batch.vjp_parameters(upstream.data())?)
        } else {
            let gradient = batch.vjp(upstream.data())?;
            (Some(gradient.input), gradient.parameters)
        };
        if let Some(t) = trace {
            t.pullback(&path, batch, &upstream, input.as_ref())?;
        }
        if parameters.insert(path, gradient).is_some() {
            return Err("duplicate geometry gradient placement".into());
        }
        return Ok(input);
    }
    Ok(Some(upstream))
}

impl NativeCausalLm {
    /// Adjoint of the attention displacement, including active or frozen LoRA.
    pub(super) fn attention_output_pullback(
        &self,
        index: usize,
        upstream: &Tensor,
    ) -> CausalLmResult<Tensor> {
        let base = self.blocks[index].output.backward_input(upstream)?;
        match self.output_lora_at(index) {
            Some(adapter) => adapter.add_input_vjp(upstream, base),
            None => Ok(base),
        }
    }

    pub(super) fn vocabulary_head_pullback(&self, seed: &Tensor) -> CausalLmResult<Tensor> {
        self.vocabulary_head_pullback_as(seed, self.readout_accumulator.backward_precision())
    }
    pub(super) fn first_geometry_site(&self) -> CausalLmResult<(usize, String)> {
        let runtime = self
            .geometry
            .as_ref()
            .ok_or("native LM has no attached geometry")?;
        for layer in 0..self.config.layers {
            for suffix in [".attn", ".mlp", ""] {
                let path = format!("transformer.h.{layer}{suffix}");
                if runtime
                    .artifact()
                    .record()
                    .placements
                    .iter()
                    .any(|p| p.path == path)
                {
                    return Ok((layer, path));
                }
            }
        }
        Err("native LM has no participating geometry site".into())
    }

    /// Admit a complete labeled window before a binding extracts any IDs.
    /// Existing forward/geometry limits apply to each replay; checkpoints have
    /// an additional aggregate element bound. This is not a peak-RSS guarantee.
    pub fn geometry_gradient_input_count(&self, shape: [usize; 2]) -> CausalLmResult<usize> {
        self.geometry_objective_input_count(shape, false)
    }

    pub fn geometry_objective_input_count(
        &self,
        shape: [usize; 2],
        has_labels: bool,
    ) -> CausalLmResult<usize> {
        if self.lora.is_some() {
            return Err("use adaptation_loss_gradients for a composed model".into());
        }
        let runtime = self
            .geometry
            .as_ref()
            .ok_or("native LM has no attached geometry")?;
        if !runtime.artifact().record().placements.iter().any(|p| {
            p.tensors
                .iter()
                .any(|t| t.role == GeometryAdapterTensorRole::Parameter && t.requires_grad)
        }) {
            return Err("attached geometry has no trainable parameters".into());
        }
        let count = self.loss_objective_input_count(shape, has_labels)?;
        let steps = shape[1] - 1;
        let (first_layer, _) = self.first_geometry_site()?;
        product(
            &[
                self.config.layers - first_layer + 1,
                shape[0],
                steps,
                self.config.width,
            ],
            self.limits.max_training_checkpoint_elements,
            "training checkpoints",
        )?;
        Ok(count)
    }

    /// Mean next-token NLL and all placement parameter gradients, with base
    /// weights frozen. Gradients include frozen parameters for inspection; SGD
    /// respects each parameter's requires_grad flag and never updates buffers.
    pub fn geometry_loss_gradients(
        &self,
        windows: &[usize],
        window_shape: [usize; 2],
    ) -> CausalLmResult<NativeCausalLmGradients> {
        self.geometry_loss_gradients_with_objective(
            windows,
            window_shape,
            None,
            CausalLmObjective::default(),
        )
    }

    pub fn geometry_loss_gradients_with_objective(
        &self,
        windows: &[usize],
        window_shape: [usize; 2],
        labels: Option<&[i64]>,
        objective: CausalLmObjective,
    ) -> CausalLmResult<NativeCausalLmGradients> {
        objective.validate()?;
        self.geometry_objective_input_count(window_shape, labels.is_some())?;
        let prepared = self.prepare_objective(windows, window_shape, labels, objective)?;
        self.geometry_loss_gradients_prepared(prepared, None)
    }

    fn geometry_loss_gradients_prepared(
        &self,
        prepared: PreparedCausalWindow,
        observations: Option<&mut observation::ResidualSums>,
    ) -> CausalLmResult<NativeCausalLmGradients> {
        let hidden = self.embed(&prepared.input, prepared.shape)?;
        let (first, _) = self.first_geometry_site()?;
        let TrainingReadout {
            checkpoints,
            hidden_rows,
            selected,
            logits,
            d_normalized,
            loss: causal_loss,
            ..
        } = self.training_readout(&prepared, hidden, 0, first, observations)?;
        let PreparedCausalWindow {
            shape,
            window_shape,
            target_tokens,
            selected_rows,
            objective,
            repetition,
            ..
        } = prepared;
        let runtime = self.geometry.as_ref().unwrap();
        let (repetition, repetition_denominator) = match repetition {
            Some(window) => {
                let auxiliary =
                    window.loss_gradient(&logits, selected_rows.as_deref(), shape[1])?;
                let pullback = if auxiliary.active_positions == 0 {
                    None
                } else {
                    let d_normalized = self.vocabulary_head_pullback(&auxiliary.gradient)?;
                    Some((auxiliary.loss, auxiliary.active_positions, d_normalized))
                };
                (pullback, auxiliary.denominator)
            }
            None => (None, 0),
        };
        drop(logits);
        let auxiliary_checkpoints = repetition.as_ref().map(|_| checkpoints.clone());
        let auxiliary_selected = repetition.as_ref().map(|_| selected.clone());
        let causal_parameters = self.parameter_pullback(
            checkpoints,
            hidden_rows,
            selected,
            shape,
            selected_rows.as_deref(),
            d_normalized,
        )?;
        let repetition = match repetition {
            Some((loss, active_positions, gradient)) => Some(RepetitionGradients {
                loss,
                active_positions,
                parameters: self.parameter_pullback(
                    auxiliary_checkpoints.unwrap(),
                    hidden_rows,
                    auxiliary_selected.unwrap(),
                    shape,
                    selected_rows.as_deref(),
                    gradient,
                )?,
            }),
            None => None,
        };
        let mut parameters = causal_parameters;
        let causal_parameters = repetition.as_ref().map(|_| parameters.clone());
        let mut loss = causal_loss;
        if let Some(auxiliary) = &repetition {
            let strength = objective.repetition.unwrap().config().strength;
            loss = (f64::from(causal_loss) + strength * f64::from(auxiliary.loss)) as f32;
            for (path, group) in &mut parameters {
                for (name, values) in group {
                    for (value, &other) in values.iter_mut().zip(&auxiliary.parameters[path][name])
                    {
                        *value = (f64::from(*value) + strength * f64::from(other)) as f32;
                        if !value.is_finite() {
                            return Err("nonfinite combined repetition gradient".into());
                        }
                    }
                }
            }
        }
        if !loss.is_finite() {
            return Err("nonfinite combined repetition loss".into());
        }
        Ok(NativeCausalLmGradients {
            base_id: self.base_id.clone(),
            readout_accumulator: self.readout_accumulator,
            geometry_id: runtime.artifact().artifact_id().to_owned(),
            shape: window_shape,
            target_tokens,
            objective,
            loss,
            causal_loss,
            parameters,
            causal_parameters,
            repetition,
            repetition_denominator,
        })
    }

    pub(super) fn checkpointed_hidden(
        &self,
        mut hidden: Tensor,
        shape: [usize; 2],
        start_layer: usize,
        first_trainable: usize,
        mut observations: Option<&mut observation::ResidualSums>,
    ) -> CausalLmResult<(Tensor, Vec<Tensor>)> {
        if start_layer > first_trainable || first_trainable >= self.config.layers {
            return Err("training prefix crosses an adaptation site".into());
        }
        let mut checkpoints = Vec::with_capacity(self.config.layers - first_trainable);
        for index in start_layer..self.config.layers {
            if index >= first_trainable {
                checkpoints.push(hidden.clone());
            }
            let pass = match observations.as_deref_mut() {
                Some(sums) => decoder::BlockPass::Observe(sums),
                None => decoder::BlockPass::Forward,
            };
            hidden = self.run_block(index, hidden, shape, pass)?.output;
        }
        Ok((hidden, checkpoints))
    }

    pub(super) fn training_selected(
        &self,
        prepared: &PreparedCausalWindow,
        hidden: Tensor,
        start_layer: usize,
        first_trainable: usize,
        observations: Option<&mut observation::ResidualSums>,
    ) -> CausalLmResult<(Vec<Tensor>, usize, Tensor)> {
        let (hidden, checkpoints) = self.checkpointed_hidden(
            hidden,
            prepared.shape,
            start_layer,
            first_trainable,
            observations,
        )?;
        let hidden_rows = hidden.shape().0;
        let selected = match &prepared.selected_rows {
            Some(rows) => hidden.gather_rows(rows)?,
            None => hidden,
        };
        Ok((checkpoints, hidden_rows, selected))
    }

    pub(super) fn training_primal(
        &self,
        prepared: &PreparedCausalWindow,
        hidden: Tensor,
        start_layer: usize,
        first_trainable: usize,
        observations: Option<&mut observation::ResidualSums>,
    ) -> CausalLmResult<TrainingPrimal> {
        let (checkpoints, hidden_rows, selected) =
            self.training_selected(prepared, hidden, start_layer, first_trainable, observations)?;
        let normalized = self
            .final_norm
            .forward(&selected, self.config.norm_epsilon)?;
        let logits = self.project_readout(&normalized)?;
        Ok(TrainingPrimal {
            checkpoints,
            hidden_rows,
            selected,
            logits,
        })
    }

    pub(super) fn training_readout(
        &self,
        prepared: &PreparedCausalWindow,
        hidden: Tensor,
        start_layer: usize,
        first_trainable: usize,
        observations: Option<&mut observation::ResidualSums>,
    ) -> CausalLmResult<TrainingReadout> {
        let TrainingPrimal {
            checkpoints,
            hidden_rows,
            selected,
            logits,
        } = self.training_primal(prepared, hidden, start_layer, first_trainable, observations)?;
        let config = prepared.objective.kernel_config();
        let (loss, d_logits, competition) = if let Some(c) = &prepared.competition {
            match c {
                objective::PreparedCompetition::PairedGap { tokens, objective } => {
                    let (report, seed) = paired_token_gap::gradient(&logits, *tokens, *objective)?;
                    (
                        report.loss as f32,
                        seed,
                        Some(objective::CompetitionReport::PairedGap(report)),
                    )
                }
                objective::PreparedCompetition::ContextToken { target, margin } => {
                    let (report, grad) =
                        logits.context_token_preference_gradient(*target, *margin)?;
                    let loss = report.loss as f32;
                    if !loss.is_finite() {
                        return Err(
                            "context preference loss exceeds the finite f32 training domain".into(),
                        );
                    }
                    (
                        loss,
                        grad,
                        Some(objective::CompetitionReport::ContextToken(report)),
                    )
                }
                objective::PreparedCompetition::LineSubset(plan) => {
                    let (report, grad) = plan.loss_gradient(&logits)?;
                    (
                        report.loss,
                        grad,
                        Some(objective::CompetitionReport::LineSubset(report)),
                    )
                }
                objective::PreparedCompetition::LineSet(plan) => {
                    let (report, grad) = plan.loss_gradient(&logits)?;
                    (
                        report.loss,
                        grad,
                        Some(objective::CompetitionReport::LineSet(report)),
                    )
                }
                objective::PreparedCompetition::LineMenu(plan) => {
                    let (report, grad) = plan.loss_gradient(&logits)?;
                    (
                        report.loss,
                        grad,
                        Some(objective::CompetitionReport::LineMenu(report)),
                    )
                }
                objective::PreparedCompetition::Top { recipe, guard } => {
                    let (report, grad) = match guard {
                        Some((reference, guard)) => logits
                            .guarded_rival_cross_entropy_mean_gradient(
                                &prepared.labels,
                                *recipe,
                                reference,
                                *guard,
                            )?,
                        None => {
                            logits.rival_cross_entropy_mean_gradient(&prepared.labels, *recipe)?
                        }
                    };
                    (
                        report.loss,
                        grad,
                        Some(objective::CompetitionReport::Top(report)),
                    )
                }
                objective::PreparedCompetition::Declared { selected, mix } => {
                    let (report, grad) = logits.declared_rival_cross_entropy_mean_gradient(
                        &prepared.labels,
                        selected,
                        *mix,
                    )?;
                    (
                        report.loss,
                        grad,
                        Some(objective::CompetitionReport::Declared(report)),
                    )
                }
            }
        } else {
            let (loss, grad) = ordinary_loss_seed(&logits, &prepared.labels, config)?;
            (loss, grad, None)
        };
        let d_normalized = self.vocabulary_head_pullback(&d_logits)?;
        Ok(TrainingReadout {
            checkpoints,
            hidden_rows,
            selected,
            logits,
            d_normalized,
            loss,
            competition,
        })
    }

    fn parameter_pullback(
        &self,
        checkpoints: Vec<Tensor>,
        hidden_rows: usize,
        selected: Tensor,
        shape: [usize; 2],
        selected_rows: Option<&[usize]>,
        d_normalized: Tensor,
    ) -> CausalLmResult<Parameters> {
        let (first_layer, first_site) = self.first_geometry_site()?;
        let parameters = self.decoder_parameter_pullback(
            checkpoints,
            hidden_rows,
            selected,
            shape,
            selected_rows,
            d_normalized,
            first_layer,
            DecoderTarget::GeometryFrom(&first_site),
            None,
        )?;
        if parameters.len()
            != self
                .geometry
                .as_ref()
                .unwrap()
                .artifact()
                .record()
                .placements
                .len()
        {
            return Err("not all native geometry placements received a loss gradient".into());
        }
        Ok(parameters)
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn decoder_parameter_pullback(
        &self,
        checkpoints: Vec<Tensor>,
        hidden_rows: usize,
        selected: Tensor,
        shape: [usize; 2],
        selected_rows: Option<&[usize]>,
        d_normalized: Tensor,
        first_layer: usize,
        target: DecoderTarget<'_>,
        trace: Option<&mut observation::AdaptationTrace>,
    ) -> CausalLmResult<Parameters> {
        let c = &self.config;
        let d_selected = selected.layer_norm_input_backward(
            &self.final_norm.gamma,
            &d_normalized,
            c.norm_epsilon,
        )?;
        drop((selected, d_normalized));
        self.decoder_parameter_pullback_from_selected(
            checkpoints,
            hidden_rows,
            shape,
            selected_rows,
            d_selected,
            first_layer,
            target,
            trace,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn decoder_parameter_pullback_from_selected(
        &self,
        checkpoints: Vec<Tensor>,
        hidden_rows: usize,
        shape: [usize; 2],
        selected_rows: Option<&[usize]>,
        d_selected: Tensor,
        first_layer: usize,
        target: DecoderTarget<'_>,
        trace: Option<&mut observation::AdaptationTrace>,
    ) -> CausalLmResult<Parameters> {
        let [parameters] = self.decoder_pullback_lanes_from_selected(
            checkpoints,
            hidden_rows,
            shape,
            selected_rows,
            [d_selected],
            first_layer,
            target,
            trace,
        )?;
        Ok(parameters)
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn decoder_pullback_lanes_from_selected<const N: usize>(
        &self,
        mut checkpoints: Vec<Tensor>,
        hidden_rows: usize,
        shape: [usize; 2],
        selected_rows: Option<&[usize]>,
        d_selected: [Tensor; N],
        first_layer: usize,
        mut target: DecoderTarget<'_>,
        mut trace: Option<&mut observation::AdaptationTrace>,
    ) -> CausalLmResult<[Parameters; N]> {
        debug_assert!(
            N == 1
                || (N == 2 && trace.is_none() && matches!(target, DecoderTarget::GeometryFrom(_)))
        );
        let mut gradients = d_selected.map(Some);
        if let Some(rows) = selected_rows {
            for g in &mut gradients {
                *g = Some(g.take().unwrap().scatter_add_rows(rows, hidden_rows)?);
            }
        }
        let mut parameters = std::array::from_fn(|_| BTreeMap::new());
        for index in (first_layer..self.config.layers).rev() {
            let input = checkpoints.pop().unwrap();
            let pair_bias = match &target {
                DecoderTarget::WaveQkv { bias, .. } if index == first_layer => Some(*bias),
                DecoderTarget::Router(router, ..) if index == first_layer => {
                    Some(router.mixture().output())
                }
                _ => None,
            };
            let mut cache = self
                .run_block_with_bias(
                    index,
                    input.clone(),
                    shape,
                    decoder::BlockPass::BackwardReplay,
                    pair_bias,
                )?
                .cache
                .unwrap();
            for (lane, (g, p)) in gradients.iter_mut().zip(&mut parameters).enumerate() {
                if let Some(upstream) = g.take() {
                    *g = self.block_parameter_pullback(
                        index,
                        &input,
                        shape,
                        &mut cache,
                        upstream,
                        first_layer,
                        &mut target,
                        p,
                        trace.as_deref_mut(),
                        lane + 1 == N,
                    )?;
                }
            }
            if gradients.iter().all(Option::is_none) {
                break;
            }
        }
        Ok(parameters)
    }

    #[allow(clippy::too_many_arguments)]
    fn block_parameter_pullback(
        &self,
        index: usize,
        input: &Tensor,
        shape: [usize; 2],
        cache: &mut decoder::BlockCache,
        gradient: Tensor,
        first_layer: usize,
        target: &mut DecoderTarget<'_>,
        parameters: &mut Parameters,
        mut trace: Option<&mut observation::AdaptationTrace>,
        last_lane: bool,
    ) -> CausalLmResult<Option<Tensor>> {
        let c = &self.config;
        let block = &self.blocks[index];
        let path = format!("transformer.h.{index}");
        let Some(residual) = geometry_pullback(
            path.clone(),
            &mut cache.block_geometry,
            gradient,
            parameters,
            target,
            trace.as_deref_mut(),
            last_lane,
        )?
        else {
            return Ok(None);
        };
        // This side connection bypasses the MLP and the attention output projection.
        // A gate-only terminal update must not evaluate its unused source adjoint.
        let reach_values = index > first_layer
            || matches!(
                target,
                DecoderTarget::QkvWeight(_)
                    | DecoderTarget::WaveQkv { .. }
                    | DecoderTarget::Router(_, _, Some(query_geometry::QueryTarget::Joint { .. }))
            )
            || matches!(target,DecoderTarget::Projection(p) if p.site()!=CausalLmProjectionSite::Output);
        // The attention-valued side read depends on the score router. A
        // fixed or uniform read only depends on V, which stays frozen here.
        let value_side = if reach_values || matches!(target, DecoderTarget::Router(..)) {
            cache
                .mlp_geometry
                .as_ref()
                .and_then(|b| b.value_read_route().map(|r| (b, r)))
                .filter(|(_, r)| {
                    reach_values || *r == crate::geometry_artifact::AttentionValueRoute::Attention
                })
                .map(|(b, r)| b.vjp_value_source(residual.data()).map(|g| (r, g)))
                .transpose()?
        } else {
            None
        };
        let Some(mlp) = geometry_pullback(
            format!("{path}.mlp"),
            &mut cache.mlp_geometry,
            residual.clone(),
            parameters,
            target,
            trace.as_deref_mut(),
            last_lane,
        )?
        else {
            return Ok(None);
        };
        let d_residual = block.mlp_input_pullback(
            &cache.pre_gelu,
            &cache.after_attention,
            &mlp,
            c.norm_epsilon,
            |_, _| Ok(()),
        )?;
        let residual = residual.add_with_backend(&d_residual, TensorUtilBackend::Cpu)?;
        let Some(attention) = geometry_pullback(
            format!("{path}.attn"),
            &mut cache.attention_geometry,
            residual.clone(),
            parameters,
            target,
            trace.as_deref_mut(),
            last_lane,
        )?
        else {
            return Ok(None);
        };
        if matches!(target, DecoderTarget::Lora | DecoderTarget::Joint) && index == first_layer {
            let adapter = self.lora.as_ref().ok_or("missing native LoRA adapter")?;
            let (a, b) = adapter.vjp_parameters(&cache.attention_input, &attention)?;
            parameters.insert(
                adapter.path(),
                BTreeMap::from([
                    ("a".to_owned(), a.data().to_vec()),
                    ("b".to_owned(), b.data().to_vec()),
                ]),
            );
            return Ok(None);
        }
        if let DecoderTarget::Projection(probe) = target {
            if index == first_layer && probe.site() == CausalLmProjectionSite::Output {
                probe.record(&cache.attention_input, &attention)?;
                return Ok(None);
            }
        }
        let mut d_merge = self.attention_output_pullback(index, &attention)?;
        if let Some((crate::geometry_artifact::AttentionValueRoute::Attention, extra)) = &value_side
        {
            d_merge = d_merge.add_with_backend(extra, TensorUtilBackend::Cpu)?;
        }
        let [d_heads] = self.split_heads::<1>(&d_merge, shape)?;
        let spec = self.attention_spec(index, shape)?;
        let lag = self.key_lag_at(index);
        let [query, key, value] = &cache.qkv;
        let mut d_qkv = match target {
            DecoderTarget::WaveQkv {
                bias,
                features,
                geometry,
                partition,
                ..
            } if index == first_layer => {
                use st_kernel_contracts::attention::{
                    linear_pair_attention_partition_vjp_reference,
                    linear_pair_attention_vjp_reference,
                };
                let (direct, gradient) = if let Some((ends, spans)) = partition {
                    let (direct, credit) = linear_pair_attention_partition_vjp_reference::<3>(
                        spec, query, key, value, bias, features, &d_heads, lag, ends,
                    )?;
                    **spans = credit.by_span;
                    (direct, credit.total)
                } else {
                    linear_pair_attention_vjp_reference::<3>(
                        spec, query, key, value, bias, features, &d_heads, lag,
                    )?
                };
                **geometry = Some(gradient);
                direct
            }
            DecoderTarget::Router(router, result, path) if index == first_layer => {
                use query_geometry::QueryTarget;
                let mix = router.mixture();
                let (pass, controls) = match path {
                    None => {
                        let local =
                            mix.backward_attention(spec, query, key, value, &d_heads, lag)?;
                        **result = Some(router.gradients(local));
                        return Ok(None);
                    }
                    Some(QueryTarget::Gate(controls)) => {
                        let (local, ds) = mix.backward_attention_and_controls(
                            spec, query, key, value, &d_heads, lag,
                        )?;
                        **controls = ds;
                        **result = Some(router.gradients(local));
                        return Ok(None);
                    }
                    Some(QueryTarget::Joint { pass, controls, .. }) => (pass, controls),
                };
                let (local, mut direct, scores, ds) = mix
                    .backward_attention_with_scores_and_controls(
                        spec, query, key, value, &d_heads, lag,
                    )?;
                **controls = ds;
                let gradient = router.gradients(local);
                pass.add_query_vjp(query, &gradient, scores, &mut direct.query)?;
                **result = Some(gradient);
                direct
            }
            _ => {
                attention_key_lag_vjp_reference(spec, query, key, value, None, None, &d_heads, lag)?
            }
        };
        if let Some((route, extra)) = value_side {
            if route != crate::geometry_artifact::AttentionValueRoute::Attention {
                let [adj] = self.split_heads::<1>(&extra, shape)?;
                value_read::add_control_vjp(
                    route,
                    &adj,
                    &mut d_qkv.value,
                    shape[1],
                    c.width / c.heads,
                )?;
            }
        }
        if let DecoderTarget::Projection(probe) = target {
            if index == first_layer {
                let separated = match probe.site() {
                    CausalLmProjectionSite::Query => d_qkv.query.as_slice(),
                    CausalLmProjectionSite::Key => d_qkv.key.as_slice(),
                    CausalLmProjectionSite::Value => d_qkv.value.as_slice(),
                    CausalLmProjectionSite::Output => {
                        unreachable!("output gradient captured before attention")
                    }
                };
                let adjoint = self.merge_heads([separated], shape)?;
                let source = block.first_norm.forward(input, c.norm_epsilon)?;
                probe.record(&source, &adjoint)?;
                return Ok(None);
            }
        }
        let d_fused = self.merge_heads(
            [
                d_qkv.query.as_slice(),
                d_qkv.key.as_slice(),
                d_qkv.value.as_slice(),
            ],
            shape,
        )?;
        if let DecoderTarget::QkvWeight(slot)
        | DecoderTarget::WaveQkv { weight: slot, .. }
        | DecoderTarget::Router(
            _,
            _,
            Some(query_geometry::QueryTarget::Joint { weight: slot, .. }),
        ) = target
        {
            if index == first_layer {
                let source = block.first_norm.forward(input, c.norm_epsilon)?;
                // Directly produce [Q/K/V output channel, input channel], matching PackedB.
                **slot = Some(d_fused.matmul_lhs_transpose_scaled_with_backend(
                    &source,
                    1.,
                    MatmulBackend::CpuSimd,
                )?);
                return Ok(None);
            }
        }
        let d_norm = block.qkv.backward_input(&d_fused)?;
        let d_input =
            input.layer_norm_input_backward(&block.first_norm.gamma, &d_norm, c.norm_epsilon)?;
        Ok(Some(
            residual.add_with_backend(&d_input, TensorUtilBackend::Cpu)?,
        ))
    }

    /// Atomic stateless SGD across every trainable placement. Return a new
    /// model sharing frozen base storage; the original model remains unchanged.
    pub fn step_geometry_sgd(
        &self,
        gradients: &NativeCausalLmGradients,
        learning_rate: f32,
    ) -> CausalLmResult<Self> {
        self.with_geometry_sgd(
            &gradients.base_id,
            gradients.readout_accumulator,
            &gradients.geometry_id,
            &gradients.parameters,
            learning_rate,
        )
    }

    fn with_geometry_sgd(
        &self,
        base_id: &str,
        accumulator: CausalLmReadoutAccumulator,
        geometry_id: &str,
        parameters: &Parameters,
        learning_rate: f32,
    ) -> CausalLmResult<Self> {
        if self.lora.is_some() {
            return Err("use step_adaptation_sgd for a composed model".into());
        }
        if base_id != self.base_id || accumulator != self.readout_accumulator {
            return Err(
                "LM gradients belong to a different base model or readout accumulator".into(),
            );
        }
        let runtime = self
            .geometry
            .as_ref()
            .ok_or("native LM has no attached geometry")?;
        let geometry = runtime.with_gradients_sgd(geometry_id, parameters, learning_rate)?;
        let mut next = self.clone();
        next.geometry = Some(Arc::new(geometry));
        Ok(next)
    }

    /// Geometry-only AdamW with shared native clipping, moments and clocks.
    /// Both returned owners commit together; the original pair and base stay unchanged.
    pub fn step_geometry_adamw(
        &self,
        gradients: &NativeCausalLmGradients,
        optimizer: &crate::geometry_runtime::NativeGeometryAdamW,
        step: crate::geometry_runtime::AdamWStep,
    ) -> CausalLmResult<(Self, crate::geometry_runtime::NativeGeometryAdamW)> {
        self.with_geometry_adamw(
            &gradients.base_id,
            gradients.readout_accumulator,
            &gradients.geometry_id,
            &gradients.parameters,
            optimizer,
            step,
        )
    }

    fn with_geometry_adamw(
        &self,
        base_id: &str,
        accumulator: CausalLmReadoutAccumulator,
        geometry_id: &str,
        parameters: &Parameters,
        optimizer: &crate::geometry_runtime::NativeGeometryAdamW,
        step: crate::geometry_runtime::AdamWStep,
    ) -> CausalLmResult<(Self, crate::geometry_runtime::NativeGeometryAdamW)> {
        if self.lora.is_some() {
            return Err("use step_adaptation_sgd for a composed model".into());
        }
        if base_id != self.base_id || accumulator != self.readout_accumulator {
            return Err(
                "LM gradients belong to a different base model or readout accumulator".into(),
            );
        }
        let runtime = self
            .geometry
            .as_ref()
            .ok_or("native LM has no attached geometry")?;
        let (geometry, optimizer) =
            runtime.with_gradients_adamw(geometry_id, parameters, optimizer, step)?;
        let mut next = self.clone();
        next.geometry = Some(Arc::new(geometry));
        Ok((next, optimizer))
    }
}
