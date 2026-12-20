// SPDX-License-Identifier: AGPL-3.0-or-later
//! Transferable coordinates from frozen token + absolute position embeddings.
//! Unlike a per-window coordinate update, one map serves every new sequence.
use super::*;
use crate::query_mixture::{
    check_read_budget, checked_step, MetricPairPlan, ProjectedRouter, MAX_VALUES,
};
use st_kernel_contracts::poincare::BallEncoderSpec;

mod distance;
mod input;
mod plane;
mod policy;
mod product;
pub use distance::ProductMetric;
use input::ChartInput;
pub use product::{
    MetricProduct, MetricProductContext, ProductMetricAlignment, ProductMetricBank,
    ProductMetricBudget, ProductMetricChoice, ProductMetricFit, ProductMetricRace,
    ProductMetricRecall, ProductMetricRefinement, ProductMetricTracker, ProjectivePlaneChoice,
    ProjectivePlaneProbe, ProjectiveTangentStep, RankedChartSession, RankedChartStep,
    RankedChartUpdate, RecallSource,
};

#[derive(Clone, Copy, Debug)]
pub struct MetricEncoderConfig {
    pub layer: usize,
    pub dimension: usize,
    pub curvature: f32,
    /// Fraction of the open ball radius, in (0, 0.99].
    pub radius: f32,
}

impl MetricEncoderConfig {
    /// Round-trip the inclusive decimal ceiling through JS and Python numbers.
    pub fn radius_f64(&self) -> f64 {
        f64::from(self.radius).min(0.99)
    }

    pub fn from_f64(
        layer: usize,
        dimension: usize,
        curvature: f64,
        radius: f64,
    ) -> CausalLmResult<Self> {
        if !(radius > 0. && radius <= 0.99) {
            return Err("invalid metric encoder radius".into());
        }
        let config = Self {
            layer,
            dimension,
            curvature: curvature as f32,
            radius: radius as f32,
        };
        config.spec(1)?;
        Ok(config)
    }

    fn spec(self, width: usize) -> CausalLmResult<BallEncoderSpec> {
        Ok(BallEncoderSpec::new(
            width,
            self.dimension,
            self.curvature,
            self.radius,
        )?)
    }

    fn check_work(self, model: &NativeCausalLm, rows: usize) -> CausalLmResult<()> {
        product(
            &[rows, self.dimension],
            MAX_VALUES.min(model.limits.max_activation_elements),
            "metric coordinates",
        )?;
        product(
            &[rows, self.dimension, model.config.width],
            16 * MAX_VALUES,
            "metric encoding",
        )?;
        Ok(())
    }
}

/// Frozen decoder, one shared chart and per-head gains. The Poincare/flat
/// mixture defaults to 50/50; a query policy can replace the fixed weights.
#[derive(Clone, Debug)]
pub struct MetricEncoder {
    input: ChartInput,
    product_metric: ProductMetric,
    policy: Option<QueryGeometryRouter>,
    model: Arc<NativeCausalLm>,
    config: MetricEncoderConfig,
    parameters: Arc<Vec<f32>>,
    raw_gain: Arc<Vec<f32>>,
}

impl NativeCausalLm {
    /// Validate the chart and parameter budget before copying client buffers.
    pub fn metric_encoder_parameter_count(
        &self,
        config: MetricEncoderConfig,
    ) -> CausalLmResult<usize> {
        let n = config.spec(self.config.width)?.parameter_count();
        let limit = MAX_VALUES.min(self.limits.max_parameter_elements);
        if config.layer >= self.config.layers || n >= limit || self.config.heads >= limit - n {
            return Err("invalid metric layer or parameter budget exceeded".into());
        }
        Ok(n)
    }

    /// Parameters are flat `[dimension,1+width]`, intercept first. Raw gains
    /// are `[heads]` and pass through the metric pair's shared softplus.
    pub fn metric_encoder(
        &self,
        config: MetricEncoderConfig,
        parameters: Vec<f32>,
        raw_gain: Vec<f32>,
    ) -> CausalLmResult<MetricEncoder> {
        if parameters.len() != self.metric_encoder_parameter_count(config)?
            || raw_gain.len() != self.config.heads
            || !parameters.iter().chain(&raw_gain).all(|x| x.is_finite())
        {
            return Err("invalid metric encoder parameters or gains".into());
        }
        Ok(MetricEncoder {
            input: ChartInput::default(),
            product_metric: ProductMetric::default(),
            policy: None,
            model: Arc::new(self.clone()),
            config,
            parameters: Arc::new(parameters),
            raw_gain: Arc::new(raw_gain),
        })
    }
}

impl MetricEncoder {
    /// Select only the chart input. The model, Q innovations, metric
    /// parameters and any existing cache branches remain unchanged.
    pub fn with_chart_source(&self, source: CausalEmbeddingSource) -> Self {
        let mut next = self.clone();
        next.input.source = source;
        next
    }

    pub fn chart_source(&self) -> CausalEmbeddingSource {
        self.input.source
    }

    fn features(&self, ids: &[usize], shape: [usize; 2]) -> CausalLmResult<Tensor> {
        self.input.gather_at(&self.model, ids, shape, 0)
    }

    pub fn config(&self) -> MetricEncoderConfig {
        self.config
    }
    pub fn parameters(&self) -> &[f32] {
        &self.parameters
    }
    pub fn raw_gain(&self) -> &[f32] {
        &self.raw_gain
    }

    fn plan(&self, [b, t]: [usize; 2]) -> CausalLmResult<MetricPairPlan> {
        let c = &self.model.config;
        let plan = MetricPairPlan::new(
            [b, c.heads, t, self.config.dimension],
            self.config.curvature,
        )?;
        check_read_budget(plan.spec(), c.width / c.heads)?;
        self.config.check_work(&self.model, b * t)?;
        Ok(plan)
    }

    fn project(&self, shape: [usize; 2], features: &Tensor) -> CausalLmResult<ProjectedRouter> {
        let plan = self.plan(shape)?;
        Ok(plan.project_history(
            self.encoded_metric(features)?,
            vec![0.; plan.spec().router_len()],
        )?)
    }

    pub fn input_count(&self, shape: [usize; 2], last_only: bool) -> CausalLmResult<usize> {
        let n = self.model.input_count(shape, last_only)?;
        self.plan(shape)?;
        Ok(n)
    }

    /// Inspect row-local coordinates without constructing a square score tape.
    pub fn coordinate_input_count(&self, [b, t]: [usize; 2]) -> CausalLmResult<usize> {
        if b == 0 || t == 0 || t > self.model.config.positions {
            return Err("invalid metric encoder context shape".into());
        }
        product(
            &[b, t, self.model.config.width],
            self.model.limits.max_activation_elements,
            "metric features",
        )?;
        self.config.check_work(&self.model, b * t)?;
        Ok(b * t)
    }

    pub fn coordinates(&self, ids: &[usize], shape: [usize; 2]) -> CausalLmResult<Vec<f32>> {
        self.coordinate_input_count(shape)?;
        let features = self.features(ids, shape)?;
        Ok(self
            .config
            .spec(self.model.config.width)?
            .encode(features.data(), &self.parameters)?)
    }

    pub fn logits(
        &self,
        ids: &[usize],
        shape: [usize; 2],
        last_only: bool,
    ) -> CausalLmResult<Tensor> {
        Ok(self.read(ids, shape, last_only)?.0)
    }

    pub fn loss_input_count(&self, windows: [usize; 2], has_labels: bool) -> CausalLmResult<usize> {
        let n = self.model.loss_objective_input_count(windows, has_labels)?;
        let shape = [windows[0], windows[1] - 1];
        self.plan(shape)?;
        // Frozen chart inputs plus, when gated, the per-query innovations.
        self.model.router_checkpoints(
            self.config.layer,
            shape,
            1 + usize::from(self.policy.is_some()),
        )?;
        Ok(n)
    }

    /// Shift each window independently. The final target never enters the
    /// chart; masked tokens remain context. All base parameters stay frozen.
    pub fn loss_gradients(
        &self,
        ids: &[usize],
        windows: [usize; 2],
        labels: Option<&[i64]>,
    ) -> CausalLmResult<MetricEncoderLoss> {
        self.loss_input_count(windows, labels.is_some())?;
        let prepared = self
            .model
            .prepare_objective(ids, windows, labels, Default::default())?;
        let features = self.features(&prepared.input, prepared.shape)?;
        let (result, policy_gradients) = self.routed_loss(prepared, &features)?;
        let metric = result.gradients.metric_gradients()?;
        let chart = self.config.spec(self.model.config.width)?.backward(
            features.data(),
            &self.parameters,
            metric.coordinates(),
        )?;
        // k affects both the distance at fixed coordinates and the chart.
        let curvature = metric.curvature() + chart.curvature;
        if !curvature.is_finite() {
            return Err("nonfinite metric encoder curvature gradient".into());
        }
        Ok(MetricEncoderLoss {
            encoder: self.clone(),
            product_partial: false,
            policy_gradients,
            loss: result.loss,
            target_tokens: result.target_tokens,
            gradients: chart.parameters,
            raw_gain: metric.raw_gain().to_vec(),
            curvature,
        })
    }

    pub fn prefill_count(&self, steps: usize, budget: usize) -> CausalLmResult<usize> {
        let kv = self.model.context_cache_values(steps, budget)?;
        self.input_count([1, steps], true)?;
        // Chart weights + radius, then router coordinates + gains + curvature
        // and the last two probabilities for each head.
        let words = self.encoder_cache_values()
            + steps * self.config.dimension
            + 3 * self.raw_gain.len()
            + 1;
        if words > budget - kv {
            return Err("KV and metric encoder exceed cache budget".into());
        }
        Ok(steps)
    }

    pub fn prefill(&self, ids: Vec<usize>, budget: usize) -> CausalLmResult<MetricEncoderContext> {
        let shape = [1, self.prefill_count(ids.len(), budget)?];
        let features = self.features(&ids, shape)?;
        let available = budget - self.encoder_cache_values();
        let (inner, policy) = if let Some(gate) = &self.policy {
            let (inner, history) = NativeCausalLmRouterContext::prefill_encoded(
                gate,
                ids,
                available,
                self.encoded_metric(&features)?,
            )?;
            (inner, Some((gate.clone(), history)))
        } else {
            let router = self.project(shape, &features)?;
            let inner = NativeCausalLmRouterContext::new(
                &self.model,
                self.config.layer,
                &router,
                ids,
                available,
            )?;
            (inner, None)
        };
        Ok(MetricEncoderContext {
            inner,
            policy,
            input: self.input.clone(),
            parameters: self.parameters.clone(),
            config: self.config,
        })
    }
}

#[derive(Debug)]
pub struct MetricEncoderLoss {
    encoder: MetricEncoder,
    // A configured product distance is dormant in standalone calls.
    product_partial: bool,
    policy_gradients: Option<Vec<f32>>,
    pub loss: f32,
    pub target_tokens: usize,
    gradients: Vec<f32>,
    raw_gain: Vec<f32>,
    curvature: f32,
}

impl MetricEncoderLoss {
    pub fn gradients(&self) -> &[f32] {
        &self.gradients
    }
    pub fn raw_gain_gradients(&self) -> &[f32] {
        &self.raw_gain
    }
    pub fn curvature_gradient(&self) -> f32 {
        self.curvature
    }

    /// Immutable metric-only proposal. A zero rate freezes that group
    /// bit-for-bit. An attached policy is preserved without updating it.
    pub fn sgd(
        &self,
        parameter_rate: f64,
        gain_rate: f64,
        curvature_rate: f64,
    ) -> CausalLmResult<MetricEncoder> {
        let mut next = self.encoder.clone();
        let k = checked_step(curvature_rate)?;
        if curvature_rate != 0. {
            next.config.curvature = k.candidate(next.config.curvature, self.curvature)?;
            next.config.spec(next.model.config.width)?;
        }
        for (parameters, gradients, rate) in [
            (&mut next.parameters, &self.gradients, parameter_rate),
            (&mut next.raw_gain, &self.raw_gain, gain_rate),
        ] {
            let step = checked_step(rate)?;
            if rate != 0. {
                for (p, &g) in Arc::make_mut(parameters).iter_mut().zip(gradients) {
                    *p = step.candidate(*p, g)?;
                }
            }
        }
        Ok(next)
    }
}

/// Immutable KV fork. The prefix fixes the chart as well as both metrics.
#[derive(Clone, Debug)]
pub struct MetricEncoderContext {
    inner: NativeCausalLmRouterContext,
    input: ChartInput,
    policy: Option<(QueryGeometryRouter, Arc<query_geometry::QueryHistory>)>,
    config: MetricEncoderConfig,
    parameters: Arc<Vec<f32>>,
}

impl MetricEncoderContext {
    pub fn logit_values(&self) -> &[f32] {
        self.inner.logit_values()
    }
    pub fn token_ids(&self) -> &[usize] {
        self.inner.token_ids()
    }
    pub fn cache_values(&self) -> usize {
        self.inner.cache_values()
            + self.parameters.len()
            + self.input.mask.len()
            + 1
            + self
                .policy
                .as_ref()
                .map_or(0, |(gate, _)| gate.policy_cache_values())
    }

    /// Most recent mixture weights in head-major Poincare/flat order.
    pub fn last_weights(&self) -> &[f32] {
        self.inner.last_weights()
    }

    pub fn suffix_input_count(&self, added: usize) -> CausalLmResult<usize> {
        self.inner.metric_suffix(added)?;
        self.config.check_work(self.inner.model(), added)?;
        Ok(added)
    }

    pub fn with_suffix(&self, ids: &[usize]) -> CausalLmResult<Self> {
        let plan = self.inner.metric_suffix(ids.len())?;
        let m = self.inner.model();
        self.config.check_work(m, ids.len())?;
        let features = self
            .input
            .gather_at(m, ids, [1, ids.len()], self.token_ids().len())?;
        let coords = self
            .config
            .spec(m.config.width)?
            .encode(features.data(), &self.parameters)?;
        let (inner, policy) = if let Some((gate, history)) = &self.policy {
            let (inner, next) = plan.append_encoded(gate, history, ids, &coords)?;
            (inner, Some((gate.clone(), next)))
        } else {
            let projection = vec![0.; plan.projection_len()];
            (plan.forward(ids, &coords, projection)?, None)
        };
        Ok(Self {
            inner,
            policy,
            input: self.input.clone(),
            config: self.config,
            parameters: self.parameters.clone(),
        })
    }
}
