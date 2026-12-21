// SPDX-License-Identifier: AGPL-3.0-or-later
//! Online policy adaptation with a switching cost in accumulated batch-mean CE.
use super::*;

/// A forkable training state. No past windows, decoder activations or cache
/// entries survive a step. Only the winning query policy is trained.
#[derive(Clone, Debug)]
pub struct ProductMetricTracker {
    pair: MetricProduct,
    factor: usize,
    switch_cost: f64,
    metrics: Vec<ProductMetric>,
    losses: Vec<f32>,
    credit: Vec<f64>,
    selected: usize,
    steps: usize,
    switches: usize,
    forwards: usize,
    target_tokens: usize,
}

// One-sided cumulative advantage since the last reset. Losing by more
// than the saved credit erases it; one bad batch cannot create debt.
fn decide(losses: &[f32], credit: &mut [f64], cost: f64) -> usize {
    if cost == 0. {
        return choice::choose(losses);
    }
    let guard = bend::resolution(losses[0]);
    let mut best = 0;
    for i in 1..losses.len() {
        let gain = f64::from(losses[0]) - f64::from(losses[i]);
        credit[i] = (credit[i] + (gain - guard)).max(0.);
        if credit[i] > cost && credit[i] > credit[best] {
            best = i;
        }
    }
    if best != 0 {
        // The next batch has a different baseline and candidate order.
        credit.fill(0.);
    }
    best
}

impl MetricProduct {
    /// Start tracking one distance. A zero cost reproduces greedy per-batch
    /// selection; a positive cost requires strictly more cumulative evidence.
    pub fn track_metric_policy(
        &self,
        factor: usize,
        switch_cost: f64,
    ) -> CausalLmResult<ProductMetricTracker> {
        if !switch_cost.is_finite() || switch_cost < 0. {
            return Err("metric switch cost must be finite and nonnegative".into());
        }
        let metrics = self.metric_candidates(factor)?;
        Ok(ProductMetricTracker {
            pair: self.clone(),
            factor,
            switch_cost,
            credit: vec![0.; metrics.len()],
            metrics,
            losses: Vec::new(),
            selected: 0,
            steps: 0,
            switches: 0,
            forwards: 0,
            target_tokens: 0,
        })
    }
}

impl ProductMetricTracker {
    pub fn left(&self) -> &MetricEncoder {
        &self.pair.left
    }
    pub fn right(&self) -> &MetricEncoder {
        &self.pair.right
    }
    pub fn factor(&self) -> usize {
        self.factor
    }
    pub fn switch_cost(&self) -> f64 {
        self.switch_cost
    }
    /// Last trial order (previous incumbent first), initially the starting order.
    pub fn metrics(&self) -> &[ProductMetric] {
        &self.metrics
    }
    /// Pre-update mean CE on the last batch, empty before the first step.
    pub fn losses(&self) -> &[f32] {
        &self.losses
    }
    /// Unspent evidence by trial index. All zero after switching.
    pub fn credit(&self) -> &[f64] {
        &self.credit
    }
    /// Index in metrics of the distance now in use.
    pub fn selected(&self) -> usize {
        self.selected
    }
    /// Number of completed steps, each with a single policy backward.
    pub fn steps(&self) -> usize {
        self.steps
    }
    pub fn switches(&self) -> usize {
        self.switches
    }
    /// Cumulative suffix forwards, not counting the shared prefix per batch.
    pub fn forward_passes(&self) -> usize {
        self.forwards
    }
    /// Supervised token count in the last batch.
    pub fn target_tokens(&self) -> usize {
        self.target_tokens
    }

    pub fn step_input_count(
        &self,
        windows: [usize; 2],
        labels: bool,
        rates: [f64; 2],
    ) -> CausalLmResult<usize> {
        self.pair
            .metric_fit_input_count(windows, labels, self.factor, 1, rates)
    }

    /// Score all compatible distances using the same incoming gate. Update
    /// only that gate, on the selected metric, and return a new state.
    pub fn step(
        &self,
        ids: &[usize],
        windows: [usize; 2],
        labels: Option<&[i64]>,
        rates: [f64; 2],
    ) -> CausalLmResult<Self> {
        let (_, metrics, rates) = self.pair.fit_plan(
            windows,
            labels.is_some(),
            self.factor,
            budget::PolicyLimit::Fixed(1),
            rates,
        )?;
        let prepared =
            self.pair
                .left
                .model
                .prepare_objective(ids, windows, labels, Default::default())?;
        let mut credit = self.credit.clone();
        let (losses, selected, (loss, policy)) =
            self.pair.product_window(&prepared, false)?.pick_metric(
                self.factor,
                &metrics,
                false,
                None,
                |ce| decide(ce, &mut credit, self.switch_cost),
                |pass| pass.policy_step(rates),
            )?;
        if loss != losses[selected] {
            return Err("tracked and trained metric losses disagree".into());
        }
        let forwards = self
            .forwards
            .checked_add(metrics.len() + usize::from(selected + 1 != metrics.len()))
            .ok_or("metric tracking pass count overflow")?;
        let encoder = self
            .pair
            .factor(self.factor)?
            .with_product_metric(metrics[selected])?;
        let mut pair = self.pair.replacing(self.factor, encoder);
        pair.left.policy = Some(policy);
        Ok(Self {
            pair,
            metrics,
            losses,
            credit,
            selected,
            forwards,
            factor: self.factor,
            switch_cost: self.switch_cost,
            steps: self.steps + 1,
            switches: self.switches + usize::from(selected != 0),
            target_tokens: prepared.target_tokens,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn costs_are_strict_and_evidence_does_not_transfer_between_incumbents() {
        let mut c = [0.; 3];
        let first = 0.25 - bend::resolution(1.);
        assert_eq!(decide(&[1., 0.75, 0.875], &mut c, first), 0);
        assert_eq!(c[1], first);
        assert_eq!(decide(&[1., 2., 0.875], &mut c, first), 0);
        assert_eq!(c[1], 0.);
        assert_eq!(decide(&[1., 0.875, 0.875], &mut c, first), 2);
        assert_eq!(c, [0.; 3]);
        assert_eq!(decide(&[1., 0.5, 0.5], &mut c, first), 1);
        assert_eq!(c, [0.; 3]);
        assert_eq!(decide(&[1., 1. - 8. * f32::EPSILON, 1.], &mut c, first), 0);
        assert_eq!(c, [0.; 3]);
    }
}
