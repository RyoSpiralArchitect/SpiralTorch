// SPDX-License-Identifier: AGPL-3.0-or-later
//! Discrete distance selection on one product factor, at fixed coordinates.
use super::*;

/// A decision on the current training windows, not a held-out score.
/// The encoder and both returned partials already use the selected distance.
#[derive(Clone, Debug)]
pub struct ProductMetricChoice {
    pub encoder: MetricEncoder,
    /// The incumbent is first, followed by the other compatible metrics.
    pub metrics: Vec<ProductMetric>,
    /// Masked mean CE in the same order as `metrics`.
    pub losses: Vec<f32>,
    pub selected: usize,
    pub target_tokens: usize,
}

impl ProductMetricChoice {
    /// An earlier winner is replayed once. Only the winner gets a backward.
    pub fn forward_passes(&self) -> usize {
        self.metrics.len() + usize::from(self.selected < self.metrics.len().saturating_sub(1))
    }
}

pub(super) fn choose(losses: &[f32]) -> usize {
    let center = losses[0];
    let mut best = 0;
    for (i, &loss) in losses.iter().enumerate().skip(1) {
        if loss < losses[best] && f64::from(center) - f64::from(loss) > bend::resolution(center) {
            best = i;
        }
    }
    best
}

impl MetricProduct {
    pub(super) fn metric_candidates(&self, factor: usize) -> CausalLmResult<Vec<ProductMetric>> {
        use ProductMetric::*;
        let original = self.factor(factor)?;
        let mut metrics = vec![original.product_metric()];
        metrics.extend(
            [Poincare, FisherRao, ComplexProjective]
                .into_iter()
                .filter(|&metric| {
                    metric != original.product_metric()
                        && metric.check_dimension(original.config.dimension).is_ok()
                }),
        );
        Ok(metrics)
    }

    pub(super) fn metric_plan(
        &self,
        windows: [usize; 2],
        labels: bool,
        factor: usize,
    ) -> CausalLmResult<(usize, Vec<ProductMetric>)> {
        let original = self.factor(factor)?;
        let n = self.loss_input_count(windows, labels)?;
        let metrics = self.metric_candidates(factor)?;
        for &metric in &metrics[1..] {
            // Any compatible distance might win. Never silently omit an
            // expensive alternative if its backward would exceed the budget.
            self.replacing(factor, original.with_product_metric(metric)?)
                .loss_input_count(windows, labels)?;
        }
        Ok((n, metrics))
    }

    /// Check all shape-compatible candidates before copying client buffers.
    pub fn metric_selection_input_count(
        &self,
        windows: [usize; 2],
        labels: bool,
        factor: usize,
    ) -> CausalLmResult<usize> {
        Ok(self.metric_plan(windows, labels, factor)?.0)
    }

    /// Compare the incumbent, then Poincare, Fisher-Rao and complex projective
    /// (excluding duplicates and incompatible dimensions). Keep the incumbent
    /// unless the best measured loss clears the f32 guard; exact ties prefer
    /// the first candidate. No optimizer step or derivative through selection.
    pub fn select_metric_gradients(
        &self,
        ids: &[usize],
        windows: [usize; 2],
        labels: Option<&[i64]>,
        factor: usize,
    ) -> CausalLmResult<(MetricEncoderLoss, MetricEncoderLoss, ProductMetricChoice)> {
        let (_, metrics) = self.metric_plan(windows, labels.is_some(), factor)?;
        let prepared =
            self.left
                .model
                .prepare_objective(ids, windows, labels, Default::default())?;
        let (losses, selected, (a, b)) = self.training_window(&prepared)?.pick_metric(
            factor,
            &metrics,
            true,
            None,
            choose,
            |pass| pass.backward(),
        )?;
        if a.loss != losses[selected] || a.target_tokens != prepared.target_tokens {
            return Err("metric selection and training objective disagree".into());
        }
        let encoder = self
            .factor(factor)?
            .with_product_metric(metrics[selected])?;
        Ok((
            a,
            b,
            ProductMetricChoice {
                encoder,
                metrics,
                losses,
                selected,
                target_tokens: prepared.target_tokens,
            },
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn prefer_incumbent_at_resolution_and_keep_first_resolved_tie() {
        assert_eq!(choose(&[1.]), 0);
        assert_eq!(choose(&[1., 1., 1. - 8. * f32::EPSILON]), 0);
        assert_eq!(choose(&[1., 0.75, 0.75]), 1);
        assert_eq!(choose(&[1., 0.75, 0.5]), 2);
    }
}
