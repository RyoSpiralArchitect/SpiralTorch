// SPDX-License-Identifier: AGPL-3.0-or-later
//! Learn an innovation gate on the decoder's actual Q rows. The optionally
//! trainable projection precedes this layer's attention, so Q never depends on
//! the parameters of this single gate. No second model pass is needed.
use super::QueryScoreBasis as Source;
use super::*;
use crate::query_mixture::{
    bounded_spec, check_read_budget, ProjectedRouter, QuerywiseMixtureSpec, MAX_VALUES,
};
use st_kernel_contracts::sgd::SgdStep;

mod adamw;
pub use adamw::QueryGeometryAdamW;
mod batching;
pub(super) mod blend;
pub use blend::{
    BlendMode as QueryBlendMode, QueryBindingCalibration, QueryBindingReadout,
    QueryBindingTransport, QueryCueLagSupport, QueryCueResponse, QueryCueStatus, QueryCueSupport,
    QueryFieldRule, QueryFrameAlignment, QueryGeometryBlend, QueryGeometryBlendLoss,
    QueryGeometryCalibration, QueryGeometryStability, QueryRecordAlias, QueryRecordBoundary,
    QuerySourceRule, QueryValueAlignment,
};
mod centered;
mod checkpoint;
mod encoded;
mod gain;
mod joint;
mod merge;
mod metric;
mod paired;
mod pivot;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct QueryGeometryConfig {
    pub layer: usize,
    pub curvature: f32,
    /// Fraction of the open ball radius, in (0, 0.99].
    pub radius: f32,
    pub raw_gain: f32,
    /// Retained weight of the previous mean, in [0,1).
    pub decay: f32,
}

impl QueryGeometryConfig {
    /// Reject out-of-domain controls before conversion, including tiny negative
    /// decay values that would otherwise round to an apparently valid -0.
    pub fn from_f64(
        layer: usize,
        curvature: f64,
        radius: f64,
        raw_gain: f64,
        decay: f64,
    ) -> CausalLmResult<Self> {
        if !(0.0..1.0).contains(&decay)
            || !(radius > 0. && radius <= 0.99)
            || (decay != 0. && decay as f32 == 0.)
        {
            return Err("invalid query geometry radius or decay".into());
        }
        let cfg = Self {
            layer,
            curvature: curvature as f32,
            radius: radius as f32,
            raw_gain: raw_gain as f32,
            decay: decay as f32,
        };
        cfg.validate()?;
        Ok(cfg)
    }

    fn validate(&self) -> CausalLmResult<()> {
        if !self.curvature.is_finite()
            || self.curvature >= 0.
            || !(self.radius > 0. && self.radius <= 0.99)
            || !self.raw_gain.is_finite()
            || !(0.0..1.0).contains(&self.decay)
        {
            return Err("invalid query geometry configuration".into());
        }
        Ok(())
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Features {
    Components,
    Energy,
}

impl Features {
    fn width(self, d: usize) -> usize {
        match self {
            Self::Components => d,
            Self::Energy => 1,
        }
    }
}

/// Per-head `[intercept, slopes...]` for channel 0 vs 1. The gate features
/// and the two scores it mixes are independent, immutable choices.
#[derive(Clone, Debug)]
pub struct QueryGeometryRouter {
    pub(super) model: Arc<NativeCausalLm>,
    pub(super) config: QueryGeometryConfig,
    parameters: Arc<Vec<f32>>,
    features: Features,
    source: Source,
    self_bias: f32,
}

#[derive(Debug)]
pub struct QueryGeometryRead {
    pub logits: Tensor,
    /// Binding-attention reads return `[B,T]` position probabilities. For
    /// decoder routes this is `[B,H,T,K]` even on last-only reads: two
    /// channels per gate, or three experts per blend.
    pub weights: Vec<f32>,
}

#[derive(Debug)]
pub struct QueryGeometryLoss {
    pub loss: f32,
    pub target_tokens: usize,
    // Preserve precision across merges and detect edits to the public views.
    reduction: (f64, usize),
    gain: gain::ScalarGradient,
    self_bias: gain::ScalarGradient,
    qkv: Option<Vec<f64>>,
    gradients: Vec<f32>,
    centers: Vec<f32>,
    variances: Vec<f64>,
    precise_centers: Vec<f64>,
    gradient_sums: Vec<f64>,
    sum_errors: Vec<f64>,
    router: QueryGeometryRouter,
}

#[derive(Debug)]
struct GatePullback {
    gradients: Vec<f32>,
    gradient_sums: Vec<f64>,
    sum_errors: Vec<f64>,
}

impl QueryGeometryLoss {
    pub fn gradients(&self) -> &[f32] {
        &self.gradients
    }

    /// A new immutable snapshot; existing branches keep their original gate.
    pub fn sgd(&self, rate: f64) -> CausalLmResult<QueryGeometryRouter> {
        self.update(rate, &self.gradients, false)
    }

    /// Update only each head's log-odds offset. Starting from zero slopes
    /// this learns a static mixture; nonzero slopes are preserved, not reset.
    pub fn sgd_intercepts(&self, rate: f64) -> CausalLmResult<QueryGeometryRouter> {
        self.update(rate, &self.gradients, true)
    }

    fn update(
        &self,
        rate: f64,
        direction: &[f32],
        intercepts_only: bool,
    ) -> CausalLmResult<QueryGeometryRouter> {
        let step = SgdStep::new(rate as f32)?;
        if rate != 0. && step.rate() == 0. {
            return Err("query geometry rate underflows f32".into());
        }
        let slopes = if intercepts_only {
            SgdStep::new(0.)?
        } else {
            step
        };
        self.router.stepped_policy(direction, step, slopes)
    }
}

impl QueryGeometryRouter {
    pub(in crate::causal_lm) fn stepped_policy(
        &self,
        gradients: &[f32],
        intercept: SgdStep,
        slopes: SgdStep,
    ) -> CausalLmResult<Self> {
        if gradients.len() != self.parameters.len() {
            return Err("query policy gradient length mismatch".into());
        }
        let mut result = self.clone();
        if intercept.rate() != 0. || slopes.rate() != 0. {
            let stride = 1 + self.feature_width();
            let next = Arc::make_mut(&mut result.parameters);
            for (row, grad) in next
                .chunks_exact_mut(stride)
                .zip(gradients.chunks_exact(stride))
            {
                if intercept.rate() != 0. {
                    row[0] = intercept.candidate(row[0], grad[0])?;
                }
                if slopes.rate() != 0. {
                    for (p, &g) in row[1..].iter_mut().zip(&grad[1..]) {
                        *p = slopes.candidate(*p, g)?;
                    }
                }
            }
        }
        Ok(result)
    }
}

impl NativeCausalLm {
    /// Validate scalars and size before clients copy `[H,1+D]` parameters.
    pub fn query_geometry_parameter_count(
        &self,
        cfg: QueryGeometryConfig,
    ) -> CausalLmResult<usize> {
        self.gate_count(cfg, Features::Components)
    }

    /// Validate before copying energy gate parameters `[H,2]`.
    pub fn query_energy_parameter_count(&self, cfg: QueryGeometryConfig) -> CausalLmResult<usize> {
        self.gate_count(cfg, Features::Energy)
    }

    fn gate_count(&self, cfg: QueryGeometryConfig, features: Features) -> CausalLmResult<usize> {
        cfg.validate()?;
        if cfg.layer >= self.config.layers {
            return Err("invalid query geometry layer".into());
        }
        product(
            &[
                self.config.heads,
                features.width(self.config.width / self.config.heads) + 1,
            ],
            MAX_VALUES.min(self.limits.max_parameter_elements),
            "query gate parameters",
        )
    }

    pub fn query_geometry(
        &self,
        config: QueryGeometryConfig,
        parameters: Vec<f32>,
    ) -> CausalLmResult<QueryGeometryRouter> {
        self.gate(config, parameters, Features::Components)
    }

    /// Two trainable parameters per head: log odds = b + w * ||u - mean||^2.
    /// The mean is read before updating. The first query has zero innovation.
    /// Unlike a fixed vector of slopes this feature is invariant under a
    /// shared orthogonal change of query coordinates, up to roundoff.
    pub fn query_energy(
        &self,
        config: QueryGeometryConfig,
        parameters: Vec<f32>,
    ) -> CausalLmResult<QueryGeometryRouter> {
        self.gate(config, parameters, Features::Energy)
    }

    fn gate(
        &self,
        config: QueryGeometryConfig,
        parameters: Vec<f32>,
        features: Features,
    ) -> CausalLmResult<QueryGeometryRouter> {
        if parameters.len() != self.gate_count(config, features)?
            || !parameters.iter().all(|x| x.is_finite())
        {
            return Err(match features {
                Features::Components => "expected finite [H,1+D] query gate parameters",
                Features::Energy => "expected finite [H,2] query energy parameters",
            }
            .into());
        }
        Ok(QueryGeometryRouter {
            model: Arc::new(self.clone()),
            config,
            parameters: Arc::new(parameters),
            features,
            source: Source::Metric,
            self_bias: 0.,
        })
    }
}

impl QueryGeometryRouter {
    /// Save this alongside the feature kind, config and trained parameters.
    pub fn score_basis(&self) -> QueryScoreBasis {
        self.source
    }

    /// Return a new snapshot; start a fresh cache when switching scores.
    pub fn with_score_basis(&self, basis: QueryScoreBasis) -> CausalLmResult<Self> {
        if let Source::Axis(axis) = basis {
            return self.with_signed_source_axis(axis);
        }
        Ok(Self {
            source: basis,
            ..self.clone()
        })
    }

    pub fn uses_innovation_energy(&self) -> bool {
        self.features == Features::Energy
    }

    fn feature_width(&self) -> usize {
        self.features
            .width(self.model.config.width / self.model.config.heads)
    }

    /// Replace both distances by `[-g*r, +g*r]` where r = ||u_source||^2.
    /// One scalar per source and head, independent of coordinate orientation.
    pub fn with_signed_source_energy(&self) -> Self {
        Self {
            source: Source::Energy,
            ..self.clone()
        }
    }

    pub fn uses_source_energy(&self) -> bool {
        self.source == Source::Energy
    }

    /// Return a new snapshot with the same innovation gate but no distances.
    /// For every head, score source j with `[-g*u_j[axis], +g*u_j[axis]]`,
    /// where u is its bounded query, not K, and g = softplus(raw_gain).
    /// Radius and curvature remain validated but do not affect these scores.
    /// Start a fresh cache for this gate.
    pub fn with_signed_source_axis(&self, axis: usize) -> CausalLmResult<Self> {
        if axis >= self.model.config.width / self.model.config.heads {
            return Err("source axis must be inside a query head".into());
        }
        Ok(Self {
            source: Source::Axis(axis),
            ..self.clone()
        })
    }

    /// None outside axis mode. Use score_basis() to distinguish other modes.
    pub fn source_axis(&self) -> Option<usize> {
        match self.source {
            Source::Axis(i) => Some(i),
            _ => None,
        }
    }

    pub(super) fn source_width(&self) -> usize {
        match self.source {
            Source::Axis(_) | Source::Energy => 1,
            _ => self.model.config.width / self.model.config.heads,
        }
    }

    pub fn parameters(&self) -> &[f32] {
        &self.parameters
    }
    pub fn config(&self) -> QueryGeometryConfig {
        self.config
    }

    pub(super) fn spec(
        &self,
        [batch, queries]: [usize; 2],
        steps: usize,
    ) -> CausalLmResult<QuerywiseMixtureSpec> {
        let c = &self.model.config;
        let spec = bounded_spec([batch, c.heads, queries, steps, 2])?;
        check_read_budget(spec, c.width / c.heads)?;
        Ok(spec)
    }

    pub fn input_count(&self, shape: [usize; 2], last_only: bool) -> CausalLmResult<usize> {
        self.spec(shape, shape[1])?;
        self.model.input_count(shape, last_only)
    }

    pub fn forward(
        &self,
        ids: &[usize],
        shape: [usize; 2],
        last_only: bool,
    ) -> CausalLmResult<QueryGeometryRead> {
        self.input_count(shape, last_only)?;
        let mut pass = QueryPass::new(self, shape, None, false)?;
        let hidden = self.model.routed_hidden(
            shape,
            self.config.layer,
            ids,
            decoder::PairBias::Query(&mut pass),
            None,
        )?;
        let weights = pass.tape()?.mixture().weights().to_vec();
        drop(pass);
        let logits = self.model.logits_from_hidden(hidden, shape, last_only)?;
        Ok(QueryGeometryRead { logits, weights })
    }

    pub fn loss_input_count(&self, windows: [usize; 2], has_labels: bool) -> CausalLmResult<usize> {
        let count = self.model.loss_objective_input_count(windows, has_labels)?;
        let shape = [windows[0], windows[1] - 1];
        // The quadratic router tape has its own cap in spec(). The
        // checkpoint budget covers replay states plus one innovation.
        self.spec(shape, shape[1])?;
        self.model.router_checkpoints(self.config.layer, shape, 1)?;
        Ok(count)
    }

    /// Mean shifted CE, with optional unshifted labels (-100 ignores a target).
    /// Gate, shared score gain and self bias receive gradients. No optimizer state changes.
    pub fn loss_gradients(
        &self,
        ids: &[usize],
        windows: [usize; 2],
        labels: Option<&[i64]>,
    ) -> CausalLmResult<QueryGeometryLoss> {
        self.training_loss(ids, windows, labels, false)
    }

    fn training_loss(
        &self,
        ids: &[usize],
        windows: [usize; 2],
        labels: Option<&[i64]>,
        joint: bool,
    ) -> CausalLmResult<QueryGeometryLoss> {
        if joint {
            self.qkv_loss_input_count(windows, labels.is_some())?;
        } else {
            self.loss_input_count(windows, labels.is_some())?;
        }
        let prepared = self
            .model
            .prepare_objective(ids, windows, labels, Default::default())?;
        self.backward(prepared, joint, 0.)
    }

    fn backward(
        &self,
        prepared: PreparedCausalWindow,
        joint: bool,
        pair_mix: f64,
    ) -> CausalLmResult<QueryGeometryLoss> {
        let shape = prepared.shape;
        let mut pass = QueryPass::new(self, shape, None, true)?;
        pass.retain_sources = joint;
        let mut saved = Vec::with_capacity(self.model.config.layers - self.config.layer);
        let hidden = self.model.routed_hidden(
            shape,
            self.config.layer,
            &prepared.input,
            decoder::PairBias::Query(&mut pass),
            Some(&mut saved),
        )?;
        let route = self.model.router(self.config.layer, pass.tape()?)?;
        let (precise_centers, variances) = pass.moments(prepared.selected_rows.as_deref())?;
        let mut weight = None;
        let mut controls = [0.; 2];
        let target = Some(if joint {
            QueryTarget::Joint {
                pass: &pass,
                weight: &mut weight,
                controls: &mut controls,
            }
        } else {
            QueryTarget::Gate(&mut controls)
        });
        let result = if pair_mix == 0. {
            route.finish_routed_loss(prepared, saved, hidden, target)?
        } else {
            let primal = self.model.routed_primal(&prepared, saved, hidden)?;
            route.finish_primal_with(&prepared, primal, target, |logits| {
                paired::loss_seed(logits, &prepared.labels, pair_mix)
            })?
        };
        let qkv = if joint {
            let w = self.model.config.width;
            let derivative = weight.ok_or("missing routed QKV derivative")?;
            if derivative.shape() != (3 * w, w) || derivative.data().iter().any(|x| !x.is_finite())
            {
                return Err("invalid routed QKV derivative".into());
            }
            Some(derivative.data().iter().map(|&v| f64::from(v)).collect())
        } else {
            None
        };
        let GatePullback {
            gradients,
            gradient_sums,
            sum_errors,
        } = pass.pullback(result.gradients.projection())?;
        Ok(QueryGeometryLoss {
            loss: result.loss,
            target_tokens: result.target_tokens,
            reduction: (f64::from(result.loss), result.target_tokens),
            gain: gain::ScalarGradient::from_scale(self.config.raw_gain, controls[0])?,
            self_bias: gain::ScalarGradient::new(controls[1])?,
            qkv,
            gradients,
            centers: precise_centers.iter().map(|&m| m as f32).collect(),
            variances,
            precise_centers,
            gradient_sums,
            sum_errors,
            router: self.clone(),
        })
    }
}

// [B,H,S,D] ball coordinates or raw Q, or [B,H,S,1] signed feature. The mean
// always keeps all D features, even for a single-axis score.
#[derive(Clone, Debug, Default)]
pub(super) struct QueryHistory {
    sources: Vec<f32>,
    mean: Vec<f32>,
    steps: usize,
}

impl QueryHistory {
    pub(super) fn values(&self) -> usize {
        self.sources.len() + self.mean.len()
    }
}

pub(super) enum QueryTarget<'a> {
    Gate(&'a mut [f64; 2]),
    Joint {
        pass: &'a QueryPass,
        weight: &'a mut Option<Tensor>,
        controls: &'a mut [f64; 2],
    },
}

enum EncodedScores {
    Metric(crate::query_mixture::MetricHistory),
    Product(Vec<f32>),
}

pub(super) struct QueryPass {
    // When present the query determines the gate only. Never infer a
    // query-source or QKV derivative from these external coordinates.
    encoded: Option<EncodedScores>,
    retain_sources: bool,
    gate: QueryGeometryRouter,
    spec: QuerywiseMixtureSpec,
    previous: Option<Arc<QueryHistory>>,
    pub(super) next: QueryHistory,
    innovations: Option<Vec<f32>>,
    tape: Option<ProjectedRouter>,
}

// Seed with the first bounded Q. Both routing and prompt-only profiling
// must read the previous mean before updating it.
fn visit_innovation(
    row: &[f32],
    mean: &mut [f32],
    first: bool,
    decay: f32,
    mut visit: impl FnMut(usize, f32, f32),
) {
    debug_assert_eq!(row.len(), mean.len());
    let norm = (1. + row.iter().map(|&v| f64::from(v).powi(2)).sum::<f64>()).sqrt();
    for (j, (&value, m)) in row.iter().zip(mean).enumerate() {
        let u = (f64::from(value) / norm) as f32;
        let delta = if first { 0. } else { u - *m };
        *m = u - decay * delta;
        visit(j, u, delta);
    }
}

impl QueryPass {
    pub(super) fn new(
        gate: &QueryGeometryRouter,
        shape: [usize; 2],
        previous: Option<Arc<QueryHistory>>,
        train: bool,
    ) -> CausalLmResult<Self> {
        let start = previous.as_ref().map_or(0, |p| p.steps);
        let steps = start
            .checked_add(shape[1])
            .ok_or("query positions overflow")?;
        Ok(Self {
            encoded: None,
            gate: gate.clone(),
            spec: gate.spec(shape, steps)?,
            previous,
            next: QueryHistory::default(),
            innovations: train.then(Vec::new),
            retain_sources: !train,
            tape: None,
        })
    }

    pub(super) fn tape(&self) -> CausalLmResult<&ProjectedRouter> {
        self.tape
            .as_ref()
            .ok_or_else(|| "decoder did not reach query geometry layer".into())
    }

    pub(super) fn route(&mut self, query: &[f32]) -> CausalLmResult<&[f32]> {
        let [b, h, q, s, _] = self.spec.shape();
        let d = self.gate.model.config.width / h;
        let cfg = self.gate.config;
        if self.tape.is_some()
            || query.len() != b * h * q * d
            || query.iter().any(|v| !v.is_finite())
        {
            return Err("invalid native query input".into());
        }
        let radius = f64::from(cfg.radius) / (-f64::from(cfg.curvature)).sqrt();
        let mut logits = vec![0.; self.spec.router_len()];
        let source_width = if self.encoded.is_some() {
            0
        } else {
            self.gate.source_width()
        };
        let mut sources = Vec::with_capacity(b * h * s * source_width);
        let mut means = vec![0.; b * h * d];
        let start = s - q;
        if let Some(old) = &self.previous {
            means.copy_from_slice(&old.mean);
        }
        let width = self.gate.feature_width();
        if let Some(features) = &mut self.innovations {
            features.reserve_exact(b * h * q * width);
        }
        for (group, rows) in query.chunks_exact(q * d).enumerate() {
            let head = group % h;
            let params = &self.gate.parameters[head * (width + 1)..(head + 1) * (width + 1)];
            let mean = &mut means[group * d..(group + 1) * d];
            if let Some(old) = &self.previous {
                sources.extend_from_slice(
                    &old.sources[group * start * source_width..(group + 1) * start * source_width],
                );
            }
            for (i, row) in rows.chunks_exact(d).enumerate() {
                let mut score = f64::from(params[0]);
                let mut energy = 0_f64;
                let mut source_energy = 0_f64;
                visit_innovation(row, mean, start + i == 0, cfg.decay, |j, u, delta| {
                    if source_width != 0 {
                        match self.gate.source {
                            Source::Metric
                            | Source::SignedTangent
                            | Source::SignedPoincare
                            | Source::OddPoincare
                            | Source::OddPoincarePast => {
                                sources.push((radius * f64::from(u)) as f32)
                            }
                            Source::SignedCosine => sources.push(row[j]),
                            Source::Axis(axis) if axis == j => sources.push(u),
                            Source::Axis(_) => {}
                            Source::Energy => source_energy += f64::from(u).powi(2),
                        }
                    }
                    if self.gate.uses_innovation_energy() {
                        energy += f64::from(delta).powi(2);
                    } else {
                        score += f64::from(delta) * f64::from(params[j + 1]);
                        if let Some(features) = &mut self.innovations {
                            features.push(delta);
                        }
                    }
                });
                if source_width != 0 && self.gate.uses_source_energy() {
                    // Rounded bounded coordinates can overshoot unit norm by a few ulps.
                    sources.push(source_energy.min(1.) as f32);
                }
                if self.gate.uses_innovation_energy() {
                    // Use the exact same narrowed feature for scoring and pullback.
                    let value = energy as f32;
                    score += f64::from(value) * f64::from(params[1]);
                    if let Some(features) = &mut self.innovations {
                        features.push(value);
                    }
                }
                logits[((group / h * q + i) * h + head) * 2] = score as f32;
            }
        }
        self.tape = Some(match self.encoded.take() {
            Some(EncodedScores::Metric(metric)) => Self::encoded_tape(self.spec, metric, logits)?,
            Some(EncodedScores::Product(scores)) => {
                ProjectedRouter::new(self.spec, &scores, logits, None)?
            }
            None => {
                // Treat heads as separate sequences: each uses its own Q coordinates.
                let mut pairs = vec![0.; self.spec.len()];
                self.gate
                    .source
                    .scores([b * h, s, d], q, cfg, &sources, &mut pairs)?;
                ProjectedRouter::with_self_bias(self.spec, &pairs, &logits, self.gate.self_bias)?
            }
        });
        if self.retain_sources {
            self.next = QueryHistory {
                sources,
                mean: means,
                steps: s,
            };
        }
        Ok(self.tape()?.mixture().output())
    }

    fn pullback(&self, projection: &[f32]) -> CausalLmResult<GatePullback> {
        let [_, h, q, _, _] = self.spec.shape();
        let d = self.gate.feature_width();
        let features = self
            .innovations
            .as_ref()
            .ok_or("missing query gate features")?;
        let mut sum = vec![0f64; self.gate.parameters.len()];
        let mut absolute = vec![0f64; sum.len()];
        // Projection gradients are [B,Q,H*2]; features [B,H,Q,D] or [B,H,Q,1].
        for (group, rows) in features.chunks_exact(q * d).enumerate() {
            let head = group % h;
            let grad = &mut sum[head * (d + 1)..(head + 1) * (d + 1)];
            let magnitudes = &mut absolute[head * (d + 1)..(head + 1) * (d + 1)];
            for (i, row) in rows.chunks_exact(d).enumerate() {
                let seed = f64::from(projection[((group / h * q + i) * h + head) * 2]);
                grad[0] += seed;
                magnitudes[0] += seed.abs();
                for ((g, mag), &x) in grad[1..].iter_mut().zip(&mut magnitudes[1..]).zip(row) {
                    let term = seed * f64::from(x);
                    *g += term;
                    *mag += term.abs();
                }
            }
        }
        let result: Vec<f32> = sum.iter().map(|&v| v as f32).collect();
        if result.iter().any(|x| !x.is_finite()) {
            return Err("query gate gradient overflow".into());
        }
        // f32 products are exact in f64. Keep legacy sums unchanged and
        // bound cancellation for normalized projections using all B*Q terms,
        // including unscored queries. Allow for multiply/subtract at p too.
        let terms = features.len() / (h * d);
        for v in &mut absolute {
            *v *= (terms as f64 + 4.) * f64::EPSILON;
        }
        Ok(GatePullback {
            gradients: result,
            gradient_sums: sum,
            sum_errors: absolute,
        })
    }
}
