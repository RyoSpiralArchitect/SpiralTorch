// SPDX-License-Identifier: AGPL-3.0-or-later
//! Independent, bounded policy training for each compatible product distance.
use super::*;
use st_kernel_contracts::sgd::SgdStep;

/// Both encoders at the winning endpoint. The left contains the learned
/// gate even when it was the right distance that changed.
#[derive(Clone, Debug)]
pub struct ProductMetricFit {
    pub left: MetricEncoder,
    pub right: MetricEncoder,
    pub metrics: Vec<ProductMetric>,
    /// Masked training CE after all steps, in candidate order.
    pub losses: Vec<f32>,
    /// Candidate-major, steps + 1 values each, including start and endpoint.
    pub trace: Vec<f32>,
    pub steps: usize,
    pub selected: usize,
    pub target_tokens: usize,
}

impl ProductMetricFit {
    /// Routed suffix evaluations, excluding the one shared prefix.
    pub fn forward_passes(&self) -> usize {
        self.trace.len()
    }

    /// Includes updates discarded with the losing policies.
    pub fn backward_passes(&self) -> usize {
        self.trace.len().saturating_sub(self.metrics.len())
    }
}

impl MetricProduct {
    pub(super) fn fit_plan(
        &self,
        windows: [usize; 2],
        labels: bool,
        factor: usize,
        limit: budget::PolicyLimit,
        rates: [f64; 2],
    ) -> CausalLmResult<(usize, Vec<ProductMetric>, [SgdStep; 2])> {
        let rates = [checked_step(rates[0])?, checked_step(rates[1])?];
        let (n, metrics) = self.metric_plan(windows, labels, factor)?;
        limit.check(metrics.len())?;
        Ok((n, metrics, rates))
    }

    /// Check the full candidate set and both rates before importing inputs.
    pub fn metric_fit_input_count(
        &self,
        windows: [usize; 2],
        labels: bool,
        factor: usize,
        steps: usize,
        rates: [f64; 2],
    ) -> CausalLmResult<usize> {
        Ok(self
            .fit_plan(
                windows,
                labels,
                factor,
                budget::PolicyLimit::Fixed(steps),
                rates,
            )?
            .0)
    }

    /// Run 1..=8 independent policy SGD steps per distance on the same
    /// masked batch at `[intercept, slope]` rates. All trials start with the
    /// original gate. No chart gradients or updates. Compare endpoints, not
    /// improvement from baseline or held-out accuracy. No mutation or replay.
    pub fn fit_metric_policy(
        &self,
        ids: &[usize],
        windows: [usize; 2],
        labels: Option<&[i64]>,
        factor: usize,
        steps: usize,
        rates: [f64; 2],
    ) -> CausalLmResult<ProductMetricFit> {
        let (_, metrics, rates) = self.fit_plan(
            windows,
            labels.is_some(),
            factor,
            budget::PolicyLimit::Fixed(steps),
            rates,
        )?;
        let prepared =
            self.left
                .model
                .prepare_objective(ids, windows, labels, Default::default())?;
        let mut window = self.product_window(&prepared, false)?;
        let mut losses = Vec::with_capacity(metrics.len());
        let mut trace = Vec::with_capacity(metrics.len() * (steps + 1));
        let mut selected = 0;
        let mut best = self.gate().clone();
        for (i, &metric) in metrics.iter().enumerate() {
            if i != 0 {
                window = window.replacing_metric(factor, metric, false)?;
            }
            let (policy, branch) = window.fit_policy(self.gate(), steps, rates)?;
            losses.push(branch[steps]);
            trace.extend(branch);
            // Keep at most one winning policy in addition to the live branch.
            if choice::choose(&losses) == i {
                selected = i;
                best = policy;
            }
        }
        let encoder = self
            .factor(factor)?
            .with_product_metric(metrics[selected])?;
        let mut pair = self.replacing(factor, encoder);
        pair.left.policy = Some(best);
        Ok(ProductMetricFit {
            left: pair.left,
            right: pair.right,
            metrics,
            losses,
            trace,
            steps,
            selected,
            target_tokens: prepared.target_tokens,
        })
    }
}
