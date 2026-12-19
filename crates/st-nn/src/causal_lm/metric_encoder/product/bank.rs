// SPDX-License-Identifier: AGPL-3.0-or-later
//! Causal recall of a product distance, with one optional gate per distance.
use super::*;
use std::collections::BTreeMap;

mod alignment;
mod checkpoint;
mod nearby;
mod refinement;
pub use alignment::ProductMetricAlignment;
pub use nearby::{ProductMetricRecall, RecallSource};
pub use refinement::{
    ProductMetricRefinement, RankedChartSession, RankedChartStep, RankedChartUpdate,
};

const MAX_SUFFIX: usize = 8;
const MAX_CONTEXTS: usize = 256;

/// Immutable, bounded exact suffix memory. Contexts store only a distance;
/// distinct contexts using the same distance share its evolving gate.
/// A new suffix starts at the original distance, not the last batch's winner.
#[derive(Clone)]
pub struct ProductMetricBank {
    base: MetricProduct,
    factor: usize,
    suffix_len: usize,
    separate_gates: bool,
    // The base owns the initial distance's policy, or the only shared one.
    others: Vec<(ProductMetric, QueryGeometryRouter)>,
    // Chart overrides are per distance, never per token or per prompt.
    charts: Vec<(ProductMetric, Arc<Vec<f32>>)>,
    routes: BTreeMap<Vec<usize>, ProductMetric>,
    metrics: Vec<ProductMetric>,
    losses: Vec<f32>,
    selected: usize,
    steps: usize,
    refinements: usize,
    forwards: usize,
}

impl MetricProduct {
    /// Remember the last winner for each exact suffix (0..=8 token IDs).
    /// Zero uses one global route. Separate gates all start from this policy.
    pub fn policy_bank(
        &self,
        factor: usize,
        suffix_len: usize,
        separate_gates: bool,
    ) -> CausalLmResult<ProductMetricBank> {
        if suffix_len > MAX_SUFFIX {
            return Err("metric bank suffix must contain at most eight tokens".into());
        }
        let metrics = self.metric_candidates(factor)?;
        let mut others = Vec::new();
        if separate_gates {
            self.left
                .check_product_parameters(&self.right, metrics.len(), 0)?;
            others.extend(metrics[1..].iter().map(|&m| (m, self.gate().clone())));
        }
        Ok(ProductMetricBank {
            base: self.clone(),
            factor,
            suffix_len,
            separate_gates,
            others,
            charts: Vec::new(),
            routes: BTreeMap::new(),
            metrics,
            losses: Vec::new(),
            selected: 0,
            steps: 0,
            refinements: 0,
            forwards: 0,
        })
    }
}

impl ProductMetricBank {
    fn check_search_chart(&self, chart: &MetricEncoder) -> CausalLmResult<()> {
        if chart.model.config.vocabulary != self.base.left.model.config.vocabulary
            || chart.model.config.positions < self.suffix_len
        {
            return Err("incompatible search vocabulary or suffix length".into());
        }
        Ok(())
    }

    pub fn factor(&self) -> usize {
        self.factor
    }
    pub fn suffix_len(&self) -> usize {
        self.suffix_len
    }
    pub fn separate_gates(&self) -> bool {
        self.separate_gates
    }
    pub fn contexts(&self) -> usize {
        self.routes.len()
    }
    pub fn steps(&self) -> usize {
        self.steps
    }
    /// Attempted chart updates, independent of discrete selection steps.
    pub fn refinements(&self) -> usize {
        self.refinements
    }
    pub fn forward_passes(&self) -> usize {
        self.forwards
    }
    /// Last trial order, starting with the recalled incumbent.
    pub fn metrics(&self) -> &[ProductMetric] {
        &self.metrics
    }
    /// Pre-update mean CE per candidate. Empty before the first step.
    pub fn losses(&self) -> &[f32] {
        &self.losses
    }
    pub fn selected(&self) -> usize {
        self.selected
    }

    fn gate_for(&self, metric: ProductMetric) -> &QueryGeometryRouter {
        self.others
            .iter()
            .find(|(m, _)| *m == metric)
            .map_or_else(|| self.base.gate(), |(_, g)| g)
    }

    fn parameters_for(&self, metric: ProductMetric) -> Arc<Vec<f32>> {
        self.charts
            .iter()
            .find(|(m, _)| *m == metric)
            .map(|(_, p)| p.clone())
            .unwrap_or_else(|| {
                self.base
                    .factor(self.factor)
                    .expect("checked factor")
                    .parameters
                    .clone()
            })
    }

    fn expert(&self, metric: ProductMetric) -> CausalLmResult<MetricProduct> {
        let mut encoder = self.base.factor(self.factor)?.with_product_metric(metric)?;
        encoder.parameters = self.parameters_for(metric);
        let mut pair = self.base.replacing(self.factor, encoder);
        pair.left.policy = Some(self.gate_for(metric).clone());
        Ok(pair)
    }

    fn routed(&self, key: &[usize]) -> CausalLmResult<MetricProduct> {
        match self.routes.get(key) {
            Some(&metric) => self.expert(metric),
            // An unregistered query has no permission to use a specialized chart.
            None => Ok(self.base.clone()),
        }
    }

    pub fn prompt_input_count(&self, n: usize) -> CausalLmResult<usize> {
        if n < self.suffix_len || n == 0 {
            return Err("metric bank requires a nonempty prompt covering the suffix".into());
        }
        self.base.left.model.context_input_count([1, n])
    }

    /// Select a pair for next-token inference from observed IDs only.
    /// No decoder pass, objective or update. A previous cache does not
    /// follow a route change; prefill with the returned pair.
    pub fn recall(&self, prompt: &[usize]) -> CausalLmResult<(MetricEncoder, MetricEncoder)> {
        let pair = self.routed(self.prompt_key(prompt)?)?;
        Ok((pair.left, pair.right))
    }

    /// Before reading a foreign prompt the suffix is unknown. Admit both
    /// fallback and all registered metrics, which may have different pair costs.
    pub fn prefill_count(&self, steps: usize, budget: usize) -> CausalLmResult<usize> {
        let n = self.prompt_input_count(steps)?;
        self.base.prefill_count(n, budget)?;
        for &metric in &self.metrics {
            if self.routes.values().any(|&m| m == metric) {
                self.expert(metric)?.prefill_count(n, budget)?;
            }
        }
        Ok(n)
    }

    /// Recall once on the observed suffix, then cache that exact snapshot.
    /// Appending tokens does not reroute or pick up later bank updates.
    pub fn prefill(&self, ids: Vec<usize>, budget: usize) -> CausalLmResult<MetricProductContext> {
        self.prefill_count(ids.len(), budget)?;
        self.routed(self.prompt_key(&ids)?)?.prefill(ids, budget)
    }

    fn prompt_key<'a>(&self, prompt: &'a [usize]) -> CausalLmResult<&'a [usize]> {
        self.prompt_input_count(prompt.len())?;
        if prompt
            .iter()
            .any(|&v| v >= self.base.left.model.config.vocabulary)
        {
            return Err("invalid metric bank prompt token".into());
        }
        Ok(&prompt[prompt.len() - self.suffix_len..])
    }

    pub fn step_input_count(&self, windows: [usize; 2], rates: [f64; 2]) -> CausalLmResult<usize> {
        if windows[1] <= self.suffix_len {
            return Err("metric bank window must cover the suffix and next token".into());
        }
        self.base.left.model.logit_count(windows[0])?;
        self.base
            .metric_fit_input_count(windows, true, self.factor, 1, rates)
    }

    /// All rows share a prompt suffix. Only the final ID of each row is
    /// scored. Select on the current training batch, update exactly one
    /// policy, then remember its distance for the next occurrence.
    pub fn step(
        &self,
        ids: &[usize],
        windows: [usize; 2],
        rates: [f64; 2],
    ) -> CausalLmResult<Self> {
        if ids.len() != self.step_input_count(windows, rates)? {
            return Err("wrong metric bank window length".into());
        }
        let (key, prepared) = self.training_batch(ids, windows)?;
        if self.routes.len() == MAX_CONTEXTS && !self.routes.contains_key(key) {
            return Err("metric bank is full (256 distinct suffixes)".into());
        }
        // Even a new key competes with the current chart of every expert.
        let initial = self.base.factor(self.factor)?.product_metric();
        let pair = self.expert(self.routes.get(key).copied().unwrap_or(initial))?;
        let (_, metrics, rates) = pair.fit_plan(
            windows,
            true,
            self.factor,
            budget::PolicyLimit::Fixed(1),
            rates,
        )?;
        let branches: Vec<_> = metrics
            .iter()
            .map(|&m| primal::Branch {
                gate: self.gate_for(m).clone(),
                parameters: self.parameters_for(m),
            })
            .collect();
        let (losses, selected, (loss, policy)) =
            pair.product_window(&prepared, false)?.pick_metric(
                self.factor,
                &metrics,
                false,
                Some(&branches),
                choice::choose,
                |pass| pass.policy_step(rates),
            )?;
        if losses[selected] != loss {
            return Err("recalled gate and selected objective disagree".into());
        }
        let mut next = self.clone();
        let metric = metrics[selected];
        if let Some((_, slot)) = next.others.iter_mut().find(|(m, _)| *m == metric) {
            *slot = policy;
        } else {
            next.base.left.policy = Some(policy);
        }
        next.routes.insert(key.to_vec(), metric);
        next.forwards = self
            .forwards
            .checked_add(metrics.len() + usize::from(selected + 1 != metrics.len()))
            .ok_or("metric bank pass count overflow")?;
        next.steps += 1;
        next.metrics = metrics;
        next.selected = selected;
        next.losses = losses;
        Ok(next)
    }

    fn training_batch<'a>(
        &self,
        ids: &'a [usize],
        windows: [usize; 2],
    ) -> CausalLmResult<(&'a [usize], PreparedCausalWindow)> {
        let width = windows[1];
        let range = width - 1 - self.suffix_len..width - 1;
        let key = &ids[range.clone()];
        let mut labels = vec![-100; ids.len()];
        for (row, target) in ids.chunks_exact(width).zip(labels.chunks_exact_mut(width)) {
            if &row[range.clone()] != key {
                return Err("group metric bank rows by observed prompt suffix".into());
            }
            target[width - 1] =
                i64::try_from(row[width - 1]).map_err(|_| "invalid metric bank target")?;
        }
        let prepared = self.base.left.model.prepare_objective(
            ids,
            windows,
            Some(&labels),
            Default::default(),
        )?;
        Ok((key, prepared))
    }
}
