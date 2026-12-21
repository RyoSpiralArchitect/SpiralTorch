// SPDX-License-Identifier: AGPL-3.0-or-later
//! Stop unpromising distance branches before their next policy pullback.
use super::*;

/// A policy fit with variable-length, candidate-major training trajectories.
/// Only candidates reaching the decision round compete at the endpoint.
#[derive(Clone, Debug)]
pub struct ProductMetricRace {
    pub left: MetricEncoder,
    pub right: MetricEncoder,
    pub metrics: Vec<ProductMetric>,
    /// Number of policy updates per candidate through the decision round.
    pub updates: Vec<usize>,
    /// Each candidate contributes updates`[i]` + 1 CE values, including the
    /// score at elimination or at H. There are no forecast values in here.
    pub trace: Vec<f32>,
    pub selected: usize,
    pub target_tokens: usize,
}

impl ProductMetricRace {
    pub fn forward_passes(&self) -> usize {
        self.trace.len()
    }

    pub fn backward_passes(&self) -> usize {
        self.updates.iter().sum()
    }
}

// This is an optimistic linear extrapolation, not a bound. In particular,
// a branch that starts improving late can lose to exhaustive fitting.
fn competitive(previous: f32, current: f32, reference: f32, remaining: usize) -> bool {
    let gain = (f64::from(previous) - f64::from(current)).max(0.);
    let gap = f64::from(current) - f64::from(reference);
    gap <= gain * remaining as f64 + bend::resolution(reference)
}

struct Branch {
    policy: Option<QueryGeometryRouter>,
    trace: Vec<f32>,
}

fn leader(branches: &[Branch]) -> usize {
    let live: Vec<_> = branches
        .iter()
        .enumerate()
        .filter_map(|(i, b)| b.policy.as_ref().map(|_| i))
        .collect();
    let losses: Vec<_> = live
        .iter()
        .map(|&i| *branches[i].trace.last().unwrap())
        .collect();
    live[choice::choose(&losses)]
}

impl MetricProduct {
    /// Compare policy-only fits at a common horizon (1..=8). After one
    /// update each, a candidate must be able to catch the previous leader's
    /// *current* CE at its most recent nonnegative rate of improvement.
    /// The reference is measured first, never changed mid-round, and always
    /// advances. A challenger is dropped before backward, never replayed.
    /// Uses the same rates, input checks and initial gate as fit_metric_policy.
    pub fn race_metric_policy(
        &self,
        ids: &[usize],
        windows: [usize; 2],
        labels: Option<&[i64]>,
        factor: usize,
        steps: usize,
        rates: [f64; 2],
    ) -> CausalLmResult<ProductMetricRace> {
        Ok(self
            .run_policy_race(
                ids,
                windows,
                labels,
                factor,
                budget::PolicyLimit::Fixed(steps),
                rates,
            )?
            .search)
    }

    pub(super) fn run_policy_race(
        &self,
        ids: &[usize],
        windows: [usize; 2],
        labels: Option<&[i64]>,
        factor: usize,
        limit: budget::PolicyLimit,
        rates: [f64; 2],
    ) -> CausalLmResult<ProductMetricBudget> {
        let (_, metrics, rates) = self.fit_plan(windows, labels.is_some(), factor, limit, rates)?;
        let prepared =
            self.left
                .model
                .prepare_objective(ids, windows, labels, Default::default())?;
        let mut window = self.product_window(&prepared, false)?;
        let mut branches: Vec<_> = metrics
            .iter()
            .map(|_| Branch {
                policy: Some(self.gate().clone()),
                trace: Vec::with_capacity(budget::MAX_HORIZON + 1),
            })
            .collect();

        let mut selected = 0;
        let mut current = 0;
        let mut spent = 0;
        let mut horizons = Vec::new();
        let mut continuation = Vec::new();
        let mut first_step = None;
        for t in 0..=budget::MAX_HORIZON {
            let live = branches.iter().filter(|b| b.policy.is_some()).count();
            let steps = limit.horizon(t, spent, live);
            horizons.push(steps);
            let mut reference_gate = None;
            let mut reference = None;
            let order =
                std::iter::once(selected).chain((0..metrics.len()).filter(|&i| i != selected));
            for i in order {
                let b = &mut branches[i];
                let Some(policy) = &b.policy else { continue };
                if i != current {
                    window = window.replacing_metric(factor, metrics[i], false)?;
                    current = i;
                }
                window.set_policy(policy);
                if t == steps {
                    b.trace.push(window.trial_loss()?);
                    continue;
                }

                let pass = window.primal()?;
                if let Some(target) = reference.filter(|_| t != 0) {
                    let loss = pass.loss()?;
                    if !competitive(b.trace[t - 1], loss, target, steps - t) {
                        b.trace.push(loss);
                        b.policy = None;
                        continue;
                    }
                }
                let (loss, next) = pass.policy_step(rates)?;
                spent += 1;
                reference.get_or_insert(loss);
                b.trace.push(loss);
                let old = b.policy.replace(next);
                if i == selected {
                    reference_gate = old;
                }
            }
            selected = leader(&branches);
            if t == steps {
                break;
            }
            if matches!(limit, budget::PolicyLimit::Total(_))
                && branches.iter().filter(|b| b.policy.is_some()).count() == 1
            {
                // Only the protected reference survives. Its update was
                // already computed, but the decision uses the pre-step gate.
                let winner = &mut branches[selected];
                first_step = std::mem::replace(&mut winner.policy, reference_gate);
                continuation.push(winner.trace[t]);
                break;
            }
        }

        let encoder = self
            .factor(factor)?
            .with_product_metric(metrics[selected])?;
        let mut pair = self.replacing(factor, encoder);
        pair.left.policy = branches[selected].policy.take();
        let mut left = pair.left.clone();
        let reused_endpoint = first_step.is_some();
        if let Some(policy) = first_step {
            left.policy = Some(policy);
        }
        if let budget::PolicyLimit::Total(total) = limit {
            if spent < total && current != selected {
                window = window.replacing_metric(factor, metrics[selected], false)?;
            }
            for _ in spent..total {
                window.set_policy(left.policy.as_ref().expect("surviving policy"));
                let (loss, next) = window.primal()?.policy_step(rates)?;
                continuation.push(loss);
                left.policy = Some(next);
            }
        }
        let search = ProductMetricRace {
            left: pair.left,
            right: pair.right,
            metrics,
            updates: branches.iter().map(|b| b.trace.len() - 1).collect(),
            trace: branches.into_iter().flat_map(|b| b.trace).collect(),
            selected,
            target_tokens: prepared.target_tokens,
        };
        Ok(ProductMetricBudget {
            search,
            left,
            horizons,
            continuation,
            reused_endpoint,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn forecast_is_guarded_and_counts_only_remaining_steps() {
        assert!(competitive(1.25, 1., 0.5, 2));
        assert!(!competitive(1.25, 1., 0.5, 1));
        assert!(competitive(0., 0.5, 0.75, 4));
        assert!(competitive(1., 1. + 8. * f32::EPSILON, 1., 3));
        assert!(!competitive(1., 1. + 9. * f32::EPSILON, 1., 3));
        assert!(!competitive(1., 2., 1., 5));
    }
}
