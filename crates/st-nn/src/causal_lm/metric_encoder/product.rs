// SPDX-License-Identifier: AGPL-3.0-or-later
//! Two independent ball charts with a query-dependent diagonal product weight.
//! A directed attention bias, not a symmetric metric on the token sequence.
use super::distance::FactorTape;
use super::*;
use crate::query_mixture::{bounded_spec, QuerywiseMixtureSpec};
use query_geometry::QueryPass;
use st_kernel_contracts::poincare::MetricPairVjp;

mod bank;
mod bend;
mod budget;
mod choice;
mod fit;
mod primal;
mod race;
mod ray;
mod selection;
mod tracker;
pub use bank::{
    ProductMetricAlignment, ProductMetricBank, ProductMetricRecall, ProductMetricRefinement,
    RankedChartSession, RankedChartStep, RankedChartUpdate, RecallSource,
};
pub use bend::ProjectivePlaneProbe;
pub use budget::ProductMetricBudget;
pub use choice::ProductMetricChoice;
pub use fit::ProductMetricFit;
pub use race::ProductMetricRace;
pub use ray::ProjectiveTangentStep;
pub use selection::ProjectivePlaneChoice;
pub use tracker::ProductMetricTracker;

/// The left encoder owns the decoder and query policy. Channel order is
/// `[left metric, right metric]`, defaulting to two Poincare distances.
#[derive(Clone, Debug)]
pub struct MetricProduct {
    left: MetricEncoder,
    right: MetricEncoder,
}

impl MetricEncoder {
    /// Transfer the right chart (including its feature source) to this
    /// decoder. No right decoder weights, adapters or history are imported.
    pub fn product(&self, right: &Self) -> CausalLmResult<MetricProduct> {
        let c = &self.model.config;
        if self.policy.is_none() || right.policy.is_some() {
            return Err("metric product requires a query policy on the left only".into());
        }
        if self.config.layer != right.config.layer
            || c.width != right.model.config.width
            || c.heads != right.model.config.heads
        {
            return Err("metric product requires matching layer, width and heads".into());
        }
        if right
            .masked_chart_tokens()
            .last()
            .is_some_and(|&id| id >= c.vocabulary)
        {
            return Err("right chart mask exceeds local vocabulary".into());
        }
        self.check_product_parameters(right, 1, 0)?;
        Ok(MetricProduct {
            left: self.clone(),
            right: MetricEncoder {
                model: self.model.clone(),
                ..right.clone()
            },
        })
    }

    fn check_product_parameters(
        &self,
        right: &Self,
        policies: usize,
        extra: usize,
    ) -> CausalLmResult<()> {
        let charts = self.parameters.len()
            + right.parameters.len()
            + self.masked_chart_tokens().len()
            + right.masked_chart_tokens().len()
            + 2 * (self.model.config.heads + 1);
        let params = self
            .policy_parameters()
            .map_or(0, <[f32]>::len)
            .saturating_mul(policies)
            .saturating_add(charts)
            .saturating_add(extra);
        if params > MAX_VALUES.min(self.model.limits.max_parameter_elements) {
            return Err("metric product exceeds parameter budget".into());
        }
        Ok(())
    }

    fn product_vjp(
        &self,
        features: &Tensor,
        metric: MetricPairVjp,
        objective: &CausalLmRouterLoss,
        policy_gradients: Option<Vec<f32>>,
    ) -> CausalLmResult<MetricEncoderLoss> {
        let cfg = self.config;
        let chart = cfg.spec(self.model.config.width)?.backward(
            features.data(),
            &self.parameters,
            &metric.coordinates,
        )?;
        let curvature = metric.curvature + chart.curvature;
        if !curvature.is_finite() {
            return Err("nonfinite metric product curvature gradient".into());
        }
        Ok(MetricEncoderLoss {
            encoder: self.clone(),
            product_partial: true,
            policy_gradients,
            loss: objective.loss,
            target_tokens: objective.target_tokens,
            gradients: chart.parameters,
            raw_gain: metric.raw_gain,
            curvature,
        })
    }
}

impl MetricProduct {
    fn gate(&self) -> &QueryGeometryRouter {
        self.left.policy.as_ref().expect("checked on construction")
    }

    fn width(&self) -> usize {
        self.left.config.dimension + self.right.config.dimension
    }

    fn admit(&self, [b, q]: [usize; 2], steps: usize) -> CausalLmResult<QuerywiseMixtureSpec> {
        let m = &self.left.model;
        let c = &m.config;
        let d = self.width();
        let spec = bounded_spec([b, c.heads, q, steps, 2])?;
        check_read_budget(spec, c.width / c.heads)?;
        product(
            &[b, steps, d],
            MAX_VALUES.min(m.limits.max_activation_elements),
            "product coordinates",
        )?;
        product(&[b, q, d, c.width], 16 * MAX_VALUES, "product encoding")?;
        let pair_work = self.left.pair_work(false)? + self.right.pair_work(false)?;
        product(
            &[b, q, steps, pair_work],
            16 * MAX_VALUES,
            "product pair work",
        )?;
        Ok(spec)
    }

    pub fn input_count(&self, shape: [usize; 2], last_only: bool) -> CausalLmResult<usize> {
        let n = self.left.model.input_count(shape, last_only)?;
        self.admit(shape, shape[1])?;
        Ok(n)
    }

    pub fn loss_input_count(&self, windows: [usize; 2], labels: bool) -> CausalLmResult<usize> {
        let m = &self.left.model;
        let n = m.loss_objective_input_count(windows, labels)?;
        let shape = [windows[0], windows[1] - 1];
        self.admit(shape, shape[1])?;
        let pair_work = self.left.pair_work(true)? + self.right.pair_work(true)?;
        product(
            &[shape[0], shape[1], shape[1], pair_work],
            16 * MAX_VALUES,
            "product pullback",
        )?;
        // Two chart inputs and the policy innovations.
        m.router_checkpoints(self.left.config.layer, shape, 3)?;
        Ok(n)
    }

    fn scores(&self, spec: QuerywiseMixtureSpec, coords: [&[f32]; 2]) -> CausalLmResult<Vec<f32>> {
        let left = self.left.product_scores(spec, coords[0], false)?;
        let right = self.right.product_scores(spec, coords[1], false)?;
        Ok(left.interleave(&right))
    }

    fn read_hidden(&self, ids: &[usize], shape: [usize; 2]) -> CausalLmResult<(Tensor, QueryPass)> {
        let spec = self.admit(shape, shape[1])?;
        let a = self.left.coordinates(ids, shape)?;
        let b = self.right.coordinates(ids, shape)?;
        let scores = self.scores(spec, [&a, &b])?;
        let mut pass = QueryPass::product_scores(self.gate(), shape, None, false, scores)?;
        let m = &self.left.model;
        let hidden = m.routed_hidden(
            shape,
            self.left.config.layer,
            ids,
            decoder::PairBias::Query(&mut pass),
            None,
        )?;
        Ok((hidden, pass))
    }

    pub fn forward(
        &self,
        ids: &[usize],
        shape: [usize; 2],
        last_only: bool,
    ) -> CausalLmResult<QueryGeometryRead> {
        self.input_count(shape, last_only)?;
        let (hidden, pass) = self.read_hidden(ids, shape)?;
        Ok(QueryGeometryRead {
            logits: self
                .left
                .model
                .logits_from_hidden(hidden, shape, last_only)?,
            weights: pass.tape()?.mixture().weights().to_vec(),
        })
    }

    /// The two results are partials of ONE masked objective. Only the left
    /// contains gate gradients. Recompose the two proposals before scoring.
    pub fn loss_gradients(
        &self,
        ids: &[usize],
        windows: [usize; 2],
        labels: Option<&[i64]>,
    ) -> CausalLmResult<(MetricEncoderLoss, MetricEncoderLoss)> {
        self.loss_input_count(windows, labels.is_some())?;
        let m = &self.left.model;
        let prepared = m.prepare_objective(ids, windows, labels, Default::default())?;
        self.training_window(&prepared)?.primal()?.backward()
    }

    fn check_cache(&self, steps: usize, budget: usize) -> CausalLmResult<()> {
        let kv = self.left.model.context_cache_values(steps, budget)?;
        // Each chart: affine parameters, radius, gains and curvature. The
        // left also owns the policy and its mean. Last weights are [H,2].
        let fixed = self.left.encoder_cache_values()
            + self.right.encoder_cache_values()
            + 4 * self.left.model.config.heads
            + 2;
        let coords = product(&[steps, self.width()], MAX_VALUES, "product cache")?;
        if fixed + coords > budget - kv {
            return Err("KV and metric product exceed cache budget".into());
        }
        Ok(())
    }

    pub fn prefill_count(&self, steps: usize, budget: usize) -> CausalLmResult<usize> {
        self.check_cache(steps, budget)?;
        self.input_count([1, steps], true)
    }

    pub fn prefill(&self, ids: Vec<usize>, budget: usize) -> CausalLmResult<MetricProductContext> {
        let shape = [1, self.prefill_count(ids.len(), budget)?];
        let a = self.left.coordinates(&ids, shape)?;
        let b = self.right.coordinates(&ids, shape)?;
        let scores = self.scores(self.admit(shape, shape[1])?, [&a, &b])?;
        let pass = QueryPass::product_scores(self.gate(), shape, None, false, scores)?;
        let (inner, history) =
            NativeCausalLmRouterContext::prefill_gate(self.gate(), ids, budget, pass)?;
        Ok(MetricProductContext {
            inner,
            history,
            budget,
            product: self.clone(),
            coords: Arc::new([a, b]),
        })
    }
}

/// Immutable product prefix. Keep both coordinate histories and one Q mean,
/// not the pair scores, attention matrix or previous gate outputs.
#[derive(Clone, Debug)]
pub struct MetricProductContext {
    inner: NativeCausalLmRouterContext,
    history: Arc<query_geometry::QueryHistory>,
    budget: usize,
    product: MetricProduct,
    coords: Arc<[Vec<f32>; 2]>,
}

impl MetricProductContext {
    pub fn token_ids(&self) -> &[usize] {
        self.inner.token_ids()
    }
    pub fn logit_values(&self) -> &[f32] {
        self.inner.logit_values()
    }
    pub fn last_weights(&self) -> &[f32] {
        self.inner.last_weights()
    }
    pub fn cache_values(&self) -> usize {
        self.inner.cache_values()
            + self.coords[0].len()
            + self.coords[1].len()
            + self.product.left.encoder_cache_values()
            + self.product.right.encoder_cache_values()
            + 2 * (self.product.left.model.config.heads + 1)
    }

    pub fn suffix_input_count(&self, added: usize) -> CausalLmResult<usize> {
        self.inner.score_suffix(added)?;
        let steps = self.token_ids().len() + added;
        self.product.admit([1, added], steps)?;
        self.product.check_cache(steps, self.budget)?;
        Ok(added)
    }

    pub fn with_suffix(&self, ids: &[usize]) -> CausalLmResult<Self> {
        let shape = [1, self.suffix_input_count(ids.len())?];
        let offset = self.token_ids().len();
        let spec = self.product.admit(shape, offset + ids.len())?;
        let mut coords = [Vec::new(), Vec::new()];
        for (i, factor) in [&self.product.left, &self.product.right]
            .into_iter()
            .enumerate()
        {
            let m = &factor.model;
            let f = factor.input.gather_at(m, ids, shape, offset)?;
            let suffix = factor
                .config
                .spec(m.config.width)?
                .encode(f.data(), &factor.parameters)?;
            coords[i].reserve(self.coords[i].len() + suffix.len());
            coords[i].extend_from_slice(&self.coords[i]);
            coords[i].extend_from_slice(&suffix);
        }
        let scores = self.product.scores(spec, [&coords[0], &coords[1]])?;
        let pass = QueryPass::product_scores(
            self.product.gate(),
            shape,
            Some(self.history.clone()),
            false,
            scores,
        )?;
        let (inner, history) = self.inner.score_suffix(ids.len())?.append_gate(ids, pass)?;
        Ok(Self {
            inner,
            history,
            coords: Arc::new(coords),
            budget: self.budget,
            product: self.product.clone(),
        })
    }
}
