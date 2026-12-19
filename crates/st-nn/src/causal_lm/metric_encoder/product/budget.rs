// SPDX-License-Identifier: AGPL-3.0-or-later
//! One bounded pool of policy updates for comparison and continuation.
use super::*;

pub(super) const MAX_HORIZON: usize = 8;

#[derive(Clone, Copy)]
pub(super) enum PolicyLimit {
    Fixed(usize),
    Total(usize),
}

impl PolicyLimit {
    pub(super) fn check(self, candidates: usize) -> CausalLmResult<()> {
        match self {
            Self::Fixed(h) if !(1..=MAX_HORIZON).contains(&h) => {
                Err("metric policy fit requires 1..=8 steps per distance".into())
            }
            // Same worst-case update count as the three-way exhaustive fit.
            Self::Total(b) if !(candidates..=3 * MAX_HORIZON).contains(&b) => {
                Err("policy budget requires at least one update per distance and at most 24".into())
            }
            _ => Ok(()),
        }
    }

    /// Never change the comparison horizon in the middle of a round.
    pub(super) fn horizon(self, t: usize, spent: usize, live: usize) -> usize {
        match self {
            Self::Fixed(h) => h,
            Self::Total(b) => (t + (b - spent) / live).min(MAX_HORIZON),
        }
    }
}

/// A complete immutable training proposal. The search snapshot is at the
/// decision boundary; use the outer left and right for the final model.
#[derive(Clone, Debug)]
pub struct ProductMetricBudget {
    pub search: ProductMetricRace,
    pub left: MetricEncoder,
    /// Comparison horizon chosen before each round, including round zero.
    pub horizons: Vec<usize>,
    /// Pre-update CE values for winner-only training, in order.
    pub continuation: Vec<f32>,
    /// The reference branch's last comparison also seeded the first
    /// continuation step. That forward must not be counted twice.
    pub reused_endpoint: bool,
}

impl ProductMetricBudget {
    /// The right encoder does not own the policy, so it remains frozen.
    pub fn right(&self) -> &MetricEncoder {
        &self.search.right
    }

    pub fn forward_passes(&self) -> usize {
        self.search.forward_passes() + self.continuation.len() - usize::from(self.reused_endpoint)
    }

    pub fn backward_passes(&self) -> usize {
        self.search.backward_passes() + self.continuation.len()
    }
}

impl MetricProduct {
    /// Preflight the total update pool, both rates and all candidate metrics.
    pub fn metric_budget_input_count(
        &self,
        windows: [usize; 2],
        labels: bool,
        factor: usize,
        budget: usize,
        rates: [f64; 2],
    ) -> CausalLmResult<usize> {
        Ok(self
            .fit_plan(windows, labels, factor, PolicyLimit::Total(budget), rates)?
            .0)
    }

    /// Split a total budget (candidate count through 24) over live policies.
    /// Redistribute from the next round, cap comparison at eight updates per
    /// policy, then spend any remainder on the selected gate. No mutation.
    pub fn budget_metric_policy(
        &self,
        ids: &[usize],
        windows: [usize; 2],
        labels: Option<&[i64]>,
        factor: usize,
        budget: usize,
        rates: [f64; 2],
    ) -> CausalLmResult<ProductMetricBudget> {
        self.run_policy_race(
            ids,
            windows,
            labels,
            factor,
            PolicyLimit::Total(budget),
            rates,
        )
    }
}
