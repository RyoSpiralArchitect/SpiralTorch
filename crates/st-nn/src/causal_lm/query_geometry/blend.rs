// SPDX-License-Identifier: AGPL-3.0-or-later
//! Mix three frozen query policies inside the decoder, before attention.
use super::*;
use st_kernel_contracts::mixture::{KeyMargin, QuerywiseMixtureForward, QuerywiseSelection};
mod amplitude;
mod binding_readout;
pub use binding_readout::{
    QueryBindingReadout, QueryCueLagSupport, QueryCueResponse, QueryCueStatus, QueryCueSupport,
    QueryFieldRule, QueryRecordAlias, QueryRecordBoundary, QuerySourceRule,
};
mod calibration;
mod checkpoint;
mod direction;
mod discovery;
mod distill;
mod frame;
mod gram;
mod key_tilt;
mod pair_evidence;
mod pair_mass;
mod pair_scale;
mod quadratic;
mod rms;
mod switch_gate;
mod teaching;
mod value;
pub use calibration::{QueryGeometryCalibration, QueryGeometryStability};
pub use frame::QueryFrameAlignment;
pub use pair_evidence::{QueryBindingCalibration, QueryBindingTransport};
pub use value::QueryValueAlignment;

// Includes the intercept. Shared by the Gram solve and expert teaching.
const MAX_STRIDE: usize = 5;

#[derive(Clone, Copy)]
pub(in crate::causal_lm) enum CueScope {
    Prefix,
    Sites([usize; 2]),
    // Keep corresponding fields separate until the two orders are pooled.
    Fields { start: usize, span: usize },
}

// Keep the strict-prefix witness alongside its score on both decoder
// and probe paths. Lag zero means no positive representable projection.
pub(in crate::causal_lm) struct CueProjections {
    scores: Vec<f32>,
    lags: Vec<usize>,
}

enum BlendTarget<'a> {
    Tokens,
    Paired(f64),
    PairMass(f64, pair_mass::Reference<'a>),
    Teacher(&'a [f32]),
}

fn radial_feature(query: &[f32]) -> f32 {
    let norm2 = query.iter().map(|&v| f64::from(v).powi(2)).sum::<f64>();
    ((norm2 - 1.) / (norm2 + 1.)) as f32
}

#[derive(Debug, Clone, PartialEq)]
enum Selector {
    Radial,
    QueryAxis(usize),
    Directions(Arc<[f32]>),
    Aligned(Arc<[f32]>, QueryValueAlignment),
    Tilt,
    RadialTilt,
    RadialMagnitude,
    RadialInteraction,
    RadialSquare,
}

impl Selector {
    fn uses_key_tilt(&self) -> bool {
        !matches!(
            self,
            Self::Radial | Self::QueryAxis(_) | Self::Directions(_) | Self::Aligned(..)
        )
    }

    // Shared by ordinary reads, cached suffixes and expert calibration.
    fn query_input(&self, query: &[f32], head: usize) -> f32 {
        match self {
            Self::Radial => radial_feature(query),
            Self::QueryAxis(axis) => {
                let n2 = query.iter().map(|&v| f64::from(v).powi(2)).sum::<f64>();
                (f64::from(query[*axis]) / (1. + n2).sqrt()) as f32
            }
            Self::Directions(values) | Self::Aligned(values, _) => {
                let start = head * query.len();
                let mut dot = 0.;
                let mut n2 = 0.;
                for (&q, &w) in query.iter().zip(&values[start..start + query.len()]) {
                    let x = f64::from(q);
                    n2 += x * x;
                    dot += x * f64::from(w);
                }
                (dot / (1. + n2).sqrt()) as f32
            }
            _ => unreachable!("key-aware selector requires the prefix"),
        }
    }

    fn inputs(&self, radius: f32, tilt: f32) -> [f32; 3] {
        match self {
            Self::Radial | Self::QueryAxis(_) | Self::Directions(_) | Self::Aligned(..) => {
                unreachable!("expected a key-aware selector")
            }
            Self::Tilt => [tilt, 0., 0.],
            Self::RadialTilt => [radius, tilt, 0.],
            Self::RadialMagnitude => [radius, tilt.abs(), 0.],
            Self::RadialInteraction => [radius, tilt, radius * tilt],
            Self::RadialSquare => [radius, tilt, radius * radius],
        }
    }

    fn stride(&self) -> usize {
        match self {
            Self::Radial | Self::Tilt | Self::QueryAxis(_) | Self::Directions(_) => 2,
            Self::Aligned(_, QueryValueAlignment::Additive) => 3,
            Self::Aligned(_, QueryValueAlignment::RadialOdd | QueryValueAlignment::RadialEven) => 5,
            Self::Aligned(..) => 4,
            Self::RadialTilt | Self::RadialMagnitude => 3,
            Self::RadialInteraction | Self::RadialSquare => 4,
        }
    }
}

/// Per head, three affine logits. Each row is an intercept followed by
/// one to four slopes, in the order reported by `feature_kind`.
#[derive(Debug, Clone)]
pub struct QueryGeometryBlend {
    experts: [QueryGeometryRouter; 3],
    parameters: Arc<Vec<f32>>,
    selector: Selector,
}

#[derive(Debug)]
pub struct QueryGeometryBlendLoss {
    pub loss: f32,
    pub target_tokens: usize,
    blend: QueryGeometryBlend,
    pullback: GatePullback,
    moments: gram::FeatureMoments,
    expert_pair_risks: Option<Vec<f64>>,
}

impl QueryGeometryRouter {
    pub fn blend_parameter_count(&self) -> CausalLmResult<usize> {
        self.selector_count(&Selector::Radial)
    }

    fn selector_count(&self, selector: &Selector) -> CausalLmResult<usize> {
        if let Selector::QueryAxis(axis) = selector {
            if *axis >= self.model.config.width / self.model.config.heads {
                return Err("selector axis must be inside a query head".into());
            }
        }
        let reserved = if let Selector::Directions(v) | Selector::Aligned(v, _) = selector {
            direction::validate(v, self.model.config.width, self.model.config.heads)?;
            v.len()
        } else {
            0
        };
        product(
            &[self.model.config.heads, 3, selector.stride()],
            MAX_VALUES
                .min(self.model.limits.max_parameter_elements)
                .saturating_sub(reserved),
            "query blend parameters",
        )
    }

    /// Ordered experts may differ in basis, gate features and controls.
    /// Never silently discard a donor's separately trained QKV projection.
    pub fn blend(
        &self,
        second: &Self,
        third: &Self,
        parameters: Vec<f32>,
    ) -> CausalLmResult<QueryGeometryBlend> {
        self.bind_selector(second, third, parameters, Selector::Radial)
    }

    fn bind_selector(
        &self,
        second: &Self,
        third: &Self,
        parameters: Vec<f32>,
        selector: Selector,
    ) -> CausalLmResult<QueryGeometryBlend> {
        if parameters.len() != self.selector_count(&selector)?
            || !parameters.iter().all(|v| v.is_finite())
        {
            return Err(format!(
                "expected finite [heads,3,{}] blend parameters",
                selector.stride()
            )
            .into());
        }
        let m = &self.model;
        let bind = |expert: &Self| -> CausalLmResult<Self> {
            let other = &expert.model;
            if self.config.layer != expert.config.layer
                || m.base_id != other.base_id
                || m.lora_artifact_id() != other.lora_artifact_id()
                || m.geometry_artifact_id() != other.geometry_artifact_id()
                || m.readout_accumulator != other.readout_accumulator
                || self.qkv_weights()? != expert.qkv_weights()?
                || m.gate_count(expert.config, expert.features)? != expert.parameters.len()
            {
                return Err("query blend needs the same layer, decoder, adapters and QKV".into());
            }
            Ok(Self {
                model: m.clone(),
                ..expert.clone()
            })
        };
        Ok(QueryGeometryBlend {
            experts: [self.clone(), bind(second)?, bind(third)?],
            parameters: Arc::new(parameters),
            selector,
        })
    }
}

impl QueryGeometryBlend {
    /// Frozen control: remove the additive query scores, keeping the decoder,
    /// QKV, adapters, selector and binding coordinates. Rebuild prefix caches
    /// for the control. This is not a training constraint or a fast path.
    pub fn without_query_bias(&self) -> Self {
        let mut control = self.clone();
        for gate in &mut control.experts {
            // A zero raw gain still has a positive softplus. Instead mix
            // opposite scores equally. Metric alone has two attractive
            // channels; signed tangent uses the same bounded Q coordinates.
            if gate.source == Source::Metric {
                gate.source = Source::SignedTangent;
            }
            gate.parameters = Arc::new(vec![0.; gate.parameters.len()]);
            gate.self_bias = 0.;
        }
        control
    }

    /// Replace the scalar selector input by Q`[axis]` / sqrt(1 + ||Q||^2)
    /// within each head. The axis is shared; slopes and intercepts are
    /// independent per head and expert. No expert or coefficient changes.
    pub fn with_query_axis(&self, axis: usize) -> CausalLmResult<Self> {
        if self.selector.stride() != 2 {
            return Err("remove selector residuals before choosing a query axis".into());
        }
        let selector = Selector::QueryAxis(axis);
        self.experts[0].selector_count(&selector)?;
        Ok(Self {
            selector,
            ..self.clone()
        })
    }

    pub fn query_axis(&self) -> Option<usize> {
        match self.selector {
            Selector::QueryAxis(axis) => Some(axis),
            _ => None,
        }
    }

    /// Replace the selector input, not its coefficients, with half the change
    /// in expected source radius when strict-prefix QK scores are doubled.
    /// Refit or recalibrate slopes learned on the default radial input.
    /// Key-aware and expanded value selectors are returned unchanged.
    pub fn with_key_tilt(&self) -> Self {
        let mut next = self.clone();
        if !self.uses_key_tilt() && self.selector.stride() == 2 {
            next.selector = Selector::Tilt;
        }
        next
    }

    pub fn uses_key_tilt(&self) -> bool {
        self.selector.uses_key_tilt()
    }

    pub fn feature_kind(&self) -> &'static str {
        match self.selector {
            Selector::Radial => "radial",
            Selector::QueryAxis(_) => "query_axis",
            Selector::Directions(_) => "query_directions",
            Selector::Aligned(_, mode) => mode.feature_kind(),
            Selector::Tilt => "key_tilt",
            Selector::RadialTilt => "radial_key_tilt",
            Selector::RadialMagnitude => "radial_key_magnitude",
            Selector::RadialInteraction => "radial_key_interaction",
            Selector::RadialSquare => "radial_key_radius_squared",
        }
    }

    /// Number of additional slopes, after checking the expanded parameter budget.
    pub fn key_residual_count(&self) -> CausalLmResult<usize> {
        if self.selector != Selector::Radial {
            return Err("key residual requires a radial blend".into());
        }
        Ok(self.experts[0].selector_count(&Selector::RadialTilt)? / 3)
    }

    /// Append one slope per `[head, expert]`. Zero preserves the radial function.
    /// The matched magnitude-only control uses abs(tilt) instead of tilt.
    pub fn with_key_residual(&self, slopes: &[f32], magnitude_only: bool) -> CausalLmResult<Self> {
        if slopes.len() != self.key_residual_count()? || !slopes.iter().all(|v| v.is_finite()) {
            return Err("expected finite [heads,3] key residual slopes".into());
        }
        let parameters = self
            .parameters
            .chunks_exact(2)
            .zip(slopes)
            .flat_map(|(p, &w)| [p[0], p[1], w])
            .collect();
        Ok(Self {
            selector: if magnitude_only {
                Selector::RadialMagnitude
            } else {
                Selector::RadialTilt
            },
            parameters: Arc::new(parameters),
            experts: self.experts.clone(),
        })
    }

    /// Remove the key column from a two-feature selector, keeping its current
    /// intercepts and radial slopes. This does not undo joint training.
    pub fn without_key_residual(&self) -> CausalLmResult<Self> {
        if !matches!(
            self.selector,
            Selector::RadialTilt | Selector::RadialMagnitude
        ) {
            return Err("expected a radial blend with a key residual".into());
        }
        let parameters = self
            .parameters
            .chunks_exact(3)
            .flat_map(|p| [p[0], p[1]])
            .collect();
        Ok(Self {
            selector: Selector::Radial,
            parameters: Arc::new(parameters),
            experts: self.experts.clone(),
        })
    }

    pub fn parameters(&self) -> &[f32] {
        &self.parameters
    }

    pub fn experts(&self) -> &[QueryGeometryRouter; 3] {
        &self.experts
    }

    pub(in crate::causal_lm) fn spec(
        &self,
        [b, q]: [usize; 2],
        steps: usize,
    ) -> CausalLmResult<QuerywiseMixtureSpec> {
        let c = &self.experts[0].model.config;
        let spec = bounded_spec([b, c.heads, q, steps, 3])?;
        check_read_budget(spec, c.width / c.heads)?;
        Ok(spec)
    }

    pub fn input_count(&self, shape: [usize; 2], last_only: bool) -> CausalLmResult<usize> {
        self.spec(shape, shape[1])?;
        self.experts[0].model.input_count(shape, last_only)
    }

    pub fn forward(
        &self,
        ids: &[usize],
        shape: [usize; 2],
        last_only: bool,
    ) -> CausalLmResult<QueryGeometryRead> {
        self.forward_with_mode(ids, shape, last_only, BlendMode::Soft)
    }

    /// Select one expert per head and query before attention. Tied maximum
    /// f32 weights retain the soft mixture. All experts still run.
    pub fn forward_top1(
        &self,
        ids: &[usize],
        shape: [usize; 2],
        last_only: bool,
    ) -> CausalLmResult<QueryGeometryRead> {
        self.forward_with_mode(ids, shape, last_only, BlendMode::Top1)
    }

    /// Run inference with an explicit composition rule. Returns effective
    /// per-query weights, not the pre-adjustment softmax probabilities.
    pub fn forward_with_mode(
        &self,
        ids: &[usize],
        shape: [usize; 2],
        last_only: bool,
        mode: BlendMode,
    ) -> CausalLmResult<QueryGeometryRead> {
        let (logits, weights) = self.read_rows(ids, shape, last_only, mode, |pass| {
            Ok(pass.weights()?.to_vec())
        })?;
        Ok(QueryGeometryRead { logits, weights })
    }

    fn read_rows(
        &self,
        ids: &[usize],
        shape: [usize; 2],
        last_only: bool,
        mode: BlendMode,
        summarize: impl FnOnce(&BlendPass<'_>) -> CausalLmResult<Vec<f32>>,
    ) -> CausalLmResult<(Tensor, Vec<f32>)> {
        self.read_with_probe(ids, shape, last_only, mode, None, |pass| summarize(&pass))
    }

    fn read_with_probe<T>(
        &self,
        ids: &[usize],
        shape: [usize; 2],
        last_only: bool,
        mode: BlendMode,
        probe: Option<PairProbe<'_>>,
        summarize: impl FnOnce(BlendPass<'_>) -> CausalLmResult<T>,
    ) -> CausalLmResult<(Tensor, T)> {
        self.input_count(shape, last_only)?;
        let mut pass = BlendPass::new(self, shape, None, false, mode)?;
        pass.probe = probe;
        let first = &self.experts[0];
        let hidden = first.model.routed_hidden(
            shape,
            first.config.layer,
            ids,
            decoder::PairBias::Query(&mut pass),
            None,
        )?;
        let summary = summarize(pass)?;
        Ok((
            first.model.logits_from_hidden(hidden, shape, last_only)?,
            summary,
        ))
    }

    fn check_feature_tape(&self, [batch, steps]: [usize; 2]) -> CausalLmResult<()> {
        let first = &self.experts[0];
        let c = &first.model.config;
        // Replay saves layer inputs plus the last hidden state. Selector
        // features need not span the same width as one decoder state.
        let replay = (c.layers - first.config.layer + 1).checked_mul(c.width);
        let per_token = c
            .heads
            .checked_mul(self.selector.stride() - 1)
            .and_then(|n| replay?.checked_add(n))
            .ok_or("blend checkpoint size overflow")?;
        product(
            &[batch, steps, per_token],
            first.model.limits.max_training_checkpoint_elements,
            "blend training checkpoints",
        )?;
        Ok(())
    }

    pub fn loss_input_count(&self, shape: [usize; 2], labeled: bool) -> CausalLmResult<usize> {
        let n = self.experts[0].loss_input_count(shape, labeled)?;
        self.check_feature_tape([shape[0], shape[1] - 1])?;
        self.spec([shape[0], shape[1] - 1], shape[1] - 1)?;
        Ok(n)
    }

    /// Only the outer softmax receives a gradient, never the experts or QKV.
    pub fn loss_gradients(
        &self,
        ids: &[usize],
        shape: [usize; 2],
        labels: Option<&[i64]>,
    ) -> CausalLmResult<QueryGeometryBlendLoss> {
        self.loss_input_count(shape, labels.is_some())?;
        let prepared =
            self.experts[0]
                .model
                .prepare_objective(ids, shape, labels, Default::default())?;
        self.backward(prepared, BlendTarget::Tokens)
    }

    pub fn paired_loss_input_count(
        &self,
        shape: [usize; 2],
        pair_mix: f64,
    ) -> CausalLmResult<usize> {
        let n = self.experts[0].paired_loss_input_count(shape, pair_mix)?;
        self.check_feature_tape([shape[0], shape[1] - 1])?;
        self.spec([shape[0], shape[1] - 1], shape[1] - 1)?;
        Ok(n)
    }

    pub fn paired_loss_gradients(
        &self,
        ids: &[usize],
        shape: [usize; 2],
        pair_mix: f64,
    ) -> CausalLmResult<QueryGeometryBlendLoss> {
        self.paired_loss_input_count(shape, pair_mix)?;
        self.backward(
            self.experts[0].prepare_pairs(ids, shape, pair_mix)?,
            if pair_mix == 0. {
                BlendTarget::Tokens
            } else {
                BlendTarget::Paired(pair_mix)
            },
        )
    }

    fn backward(
        &self,
        p: PreparedCausalWindow,
        target: BlendTarget<'_>,
    ) -> CausalLmResult<QueryGeometryBlendLoss> {
        let first = &self.experts[0];
        let mut pass = BlendPass::new(self, p.shape, None, false, BlendMode::Soft)?;
        let mut saved = Vec::new();
        let hidden = first.model.routed_hidden(
            p.shape,
            first.config.layer,
            &p.input,
            decoder::PairBias::Query(&mut pass),
            Some(&mut saved),
        )?;
        let route = first.model.router(first.config.layer, pass.tape()?)?;
        let primal = first.model.routed_primal(&p, saved, hidden)?;
        let result = match target {
            BlendTarget::Tokens => route.finish_primal(&p, primal, None)?,
            BlendTarget::Paired(mix) => route
                .finish_primal_with(&p, primal, None, |z| paired::loss_seed(z, &p.labels, mix))?,
            BlendTarget::PairMass(mix, reference) => {
                route.finish_primal_with(&p, primal, None, |z| {
                    reference.loss_seed(z, &p.labels, mix)
                })?
            }
            BlendTarget::Teacher(teacher) => {
                route.finish_primal_with(&p, primal, None, |z| distill::loss_seed(z, teacher))?
            }
        };
        Ok(QueryGeometryBlendLoss {
            loss: result.loss,
            target_tokens: result.target_tokens,
            blend: self.clone(),
            pullback: pass.pullback(result.gradients.projection())?,
            moments: gram::FeatureMoments::collect(
                &pass.features,
                first.model.config.heads,
                self.selector.stride(),
                p.shape[0] * p.shape[1],
                p.selected_rows.as_deref(),
            )?,
            expert_pair_risks: None,
        })
    }
}

impl QueryGeometryBlendLoss {
    /// Costs of the frozen experts in `[pairs, 3]` order, only for direct
    /// expert teaching. Ordinary language losses do not run these probes.
    pub fn expert_pair_risks(&self) -> Option<&[f64]> {
        self.expert_pair_risks.as_deref()
    }

    pub fn gradients(&self) -> &[f32] {
        &self.pullback.gradients
    }

    /// Freezing zero slopes gives the learned, input-independent control.
    pub fn step_at_distance(
        &self,
        distance: f64,
        intercepts_only: bool,
    ) -> CausalLmResult<QueryGeometryBlend> {
        let mut direction = self.pullback.gradient_sums.clone();
        if intercepts_only {
            for row in direction.chunks_exact_mut(self.blend.selector.stride()) {
                row[1..].fill(0.);
            }
        }
        self.along(&direction, distance)
    }

    /// Train only the appended key slopes. The requested distance is shared
    /// across all heads and experts after projection onto those coordinates.
    pub fn step_key_residual_at_distance(
        &self,
        distance: f64,
    ) -> CausalLmResult<QueryGeometryBlend> {
        if !matches!(
            self.blend.selector,
            Selector::RadialTilt | Selector::RadialMagnitude
        ) {
            return Err("key-only training requires a radial blend with a key residual".into());
        }
        self.step_last_column(distance)
    }

    fn step_last_column(&self, distance: f64) -> CausalLmResult<QueryGeometryBlend> {
        let stride = self.blend.selector.stride();
        let g = &self.pullback;
        let mut direction = vec![0.; g.gradient_sums.len()];
        for i in (stride - 1..direction.len()).step_by(stride) {
            // A cancellation residual must not get an entire normalized step.
            if g.gradient_sums[i].abs() > g.sum_errors[i] {
                direction[i] = g.gradient_sums[i];
            }
        }
        self.along(&direction, distance)
    }

    fn along(&self, direction: &[f64], distance: f64) -> CausalLmResult<QueryGeometryBlend> {
        let mut next = self.blend.clone();
        let g = &self.pullback;
        metric::advance(
            &mut next.parameters,
            direction,
            distance,
            &g.gradients,
            &g.gradient_sums,
            &g.sum_errors,
        )?;
        Ok(next)
    }
}

#[derive(Clone, Debug)]
pub(in crate::causal_lm) struct BlendHistory {
    pub experts: [Arc<QueryHistory>; 3],
    pub radii: Arc<[f32]>,
}

/// Inference only. Loss gradients always use the original soft mixture.
#[derive(Clone, Copy, Debug)]
pub enum BlendMode {
    Soft,
    Top1,
    KeyMargin(KeyMargin),
}

impl BlendMode {
    /// Keep a fraction in (0, 1] of the winning expert's top attention
    /// score gap. Tied experts or tied best slots keep the soft mixture.
    pub fn key_margin(retain: f64) -> CausalLmResult<Self> {
        Ok(Self::KeyMargin(KeyMargin::new(retain)?))
    }
}

enum Route {
    Soft(ProjectedRouter),
    Inference(QuerywiseSelection),
}

#[derive(Clone, Copy)]
enum BindingSites {
    Pair([usize; 3]),
    Attention(usize),
}

#[derive(Clone, Copy)]
struct PairProbe<'a> {
    pairs: &'a [usize],
    positions: Option<BindingSites>,
}

pub(in crate::causal_lm) struct BlendPass<'a> {
    blend: &'a QueryGeometryBlend,
    pub(in crate::causal_lm) spec: QuerywiseMixtureSpec,
    previous: Option<&'a BlendHistory>,
    cache: bool,
    pub(in crate::causal_lm) next: Vec<Arc<QueryHistory>>,
    pub(in crate::causal_lm) radii: Vec<f32>,
    pub(in crate::causal_lm) mode: BlendMode,
    route: Option<Route>,
    features: Vec<f32>,
    probe: Option<PairProbe<'a>>,
    binding_features: Vec<f32>,
    contrasts: Vec<f32>,
}

impl<'a> BlendPass<'a> {
    pub(in crate::causal_lm) fn new(
        blend: &'a QueryGeometryBlend,
        shape: [usize; 2],
        previous: Option<&'a BlendHistory>,
        cache: bool,
        mode: BlendMode,
    ) -> CausalLmResult<Self> {
        let start = previous.map_or(0, |h| h.experts[0].steps);
        let steps = start
            .checked_add(shape[1])
            .ok_or("blend positions overflow")?;
        Ok(Self {
            blend,
            spec: blend.spec(shape, steps)?,
            previous,
            cache,
            next: vec![],
            radii: vec![],
            mode,
            route: None,
            features: vec![],
            probe: None,
            binding_features: vec![],
            contrasts: vec![],
        })
    }

    fn route(&self) -> CausalLmResult<&Route> {
        self.route
            .as_ref()
            .ok_or_else(|| "decoder did not reach query blend".into())
    }

    fn tape(&self) -> CausalLmResult<&ProjectedRouter> {
        match self.route()? {
            Route::Soft(tape) => Ok(tape),
            Route::Inference(_) => Err("adjusted routing is inference only".into()),
        }
    }

    pub(in crate::causal_lm) fn weights(&self) -> CausalLmResult<&[f32]> {
        Ok(match self.route()? {
            Route::Soft(tape) => tape.mixture().weights(),
            Route::Inference(read) => &read.weights,
        })
    }

    fn pullback(&self, projection: &[f32]) -> CausalLmResult<GatePullback> {
        let [b, h, q, _, _] = self.spec.shape();
        let stride = self.blend.selector.stride();
        if projection.len() != b * h * q * 3 || self.features.len() != b * h * q * (stride - 1) {
            return Err("incomplete query blend derivative".into());
        }
        let mut sums = vec![0f64; self.blend.parameters.len()];
        let mut errors = vec![0f64; sums.len()];
        for (row, (x, seed)) in self
            .features
            .chunks_exact(stride - 1)
            .zip(projection.chunks_exact(3))
            .enumerate()
        {
            for (k, &v) in seed.iter().enumerate() {
                let i = ((row % h) * 3 + k) * stride;
                for (offset, value) in std::iter::once(1.).chain(x.iter().copied()).enumerate() {
                    let j = i + offset;
                    let term = f64::from(v) * f64::from(value);
                    sums[j] += term;
                    errors[j] += term.abs();
                }
            }
        }
        for e in &mut errors {
            *e *= (b * q + 4) as f64 * f64::EPSILON;
        }
        let gradients: Vec<_> = sums.iter().map(|&v| v as f32).collect();
        if gradients.iter().any(|v| !v.is_finite()) {
            return Err("nonfinite query blend gradient".into());
        }
        Ok(GatePullback {
            gradients,
            gradient_sums: sums,
            sum_errors: errors,
        })
    }
}

impl decoder::QueryRoute for BlendPass<'_> {
    fn scores(&mut self, input: decoder::QueryInput<'_>) -> CausalLmResult<&[f32]> {
        let query = input.query;
        let [b, h, q, _, _] = self.spec.shape();
        let d = self.blend.experts[0].model.config.width / h;
        if self.route.is_some() || query.len() != b * h * q * d {
            return Err("invalid query blend pass".into());
        }
        // All three experts see the same causal Q. Discard each two-channel
        // tape before constructing the next; there is just one attention read.
        let mut components = vec![0.; self.spec.len()];
        let binding = self
            .probe
            .and_then(|p| p.positions.map(|pos| (p.pairs, pos)));
        let expert = binding.map(|_| self.blend.binding_expert()).transpose()?;
        for (k, gate) in self.blend.experts.iter().enumerate() {
            let mut pass = QueryPass::new(
                gate,
                [b, q],
                self.previous.map(|prev| prev.experts[k].clone()),
                false,
            )?;
            pass.retain_sources = self.cache || expert == Some(k);
            let scores = pass.route(query)?;
            for (row, &value) in components.chunks_exact_mut(3).zip(scores) {
                row[k] = value;
            }
            if let Some((pairs, sites)) = binding.filter(|_| expert == Some(k)) {
                self.binding_features = match sites {
                    BindingSites::Pair(pos) => {
                        self.blend
                            .binding_features(b, &pass.next, input.value, pairs, pos)?
                    }
                    BindingSites::Attention(cue) => self.blend.binding_attention_features(
                        b,
                        &pass.next,
                        input.key,
                        input.value,
                        pairs,
                        cue,
                    )?,
                };
            }
            if self.cache {
                self.next.push(Arc::new(pass.next));
            }
        }
        // Raw Q is [B,H,Q,D]; projected logits and their VJP are [B,Q,H,3].
        let (tilt, radii) = if self.blend.uses_key_tilt() {
            let previous = self.previous.map_or(&[][..], |p| &*p.radii);
            key_tilt::read(input, previous, false)?
        } else {
            (Vec::new(), Vec::new())
        };
        let selector = &self.blend.selector;
        let stride = selector.stride();
        let steps = input.spec.keys();
        if let Some(probe) = self
            .probe
            .filter(|p| !matches!(p.positions, Some(BindingSites::Attention(_))))
        {
            self.contrasts = self
                .blend
                .value_contrasts(b, steps, input.value, probe.pairs)?;
        }
        self.features.resize(b * h * q * (stride - 1), 0.);
        let mut store = |r: usize, values: &[f32]| {
            let i = (r / (h * q) * q + r % q) * h + (r / q) % h;
            self.features[i * (stride - 1)..(i + 1) * (stride - 1)].copy_from_slice(values);
        };
        if matches!(selector, Selector::Aligned(..)) {
            selector.visit_alignment(input, false, store)?;
        } else {
            for (r, values) in query.chunks_exact(d).enumerate() {
                if selector.uses_key_tilt() {
                    // The tilt pass includes the cached prefix before the new queries.
                    let radius = radii[(r / q) * steps + (steps - q) + r % q];
                    store(r, &selector.inputs(radius, tilt[r])[..stride - 1]);
                } else {
                    store(r, &[selector.query_input(values, (r / q) % h)]);
                }
            }
        }
        let mut logits = vec![0.; b * h * q * 3];
        for (i, x) in self.features.chunks_exact(stride - 1).enumerate() {
            let head = i % h;
            for k in 0..3 {
                let j = (head * 3 + k) * stride;
                let p = &self.blend.parameters()[j..j + stride];
                logits[i * 3 + k] = x.iter().zip(&p[1..]).fold(f64::from(p[0]), |z, (&v, &w)| {
                    z + f64::from(v) * f64::from(w)
                }) as f32;
            }
        }
        if self.cache {
            self.radii = radii;
        }
        self.route = Some(match self.mode {
            BlendMode::Soft => {
                Route::Soft(ProjectedRouter::new(self.spec, &components, logits, None)?)
            }
            BlendMode::Top1 => Route::Inference(
                QuerywiseMixtureForward::from_projection(self.spec, &components, &logits)?
                    .into_top1(),
            ),
            BlendMode::KeyMargin(margin) => Route::Inference(
                QuerywiseMixtureForward::from_projection(self.spec, &components, &logits)?
                    .into_key_margin(input.spec, input.query, input.key, input.lag, margin)?,
            ),
        });
        Ok(match self.route()? {
            Route::Soft(tape) => tape.mixture().output(),
            Route::Inference(read) => &read.output,
        })
    }
}
