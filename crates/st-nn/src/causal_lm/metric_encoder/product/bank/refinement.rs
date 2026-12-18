// SPDX-License-Identifier: AGPL-3.0-or-later
//! Refine a registered attention chart without changing the route or gate.
use super::*;

#[derive(Clone)]
pub struct ProductMetricRefinement {
    pub bank: ProductMetricBank,
    pub metric: ProductMetric,
    pub before: f32,
    pub proposal: f32,
    /// Norm of the usable slope gradient, after any projection.
    pub gradient_norm: f64,
    pub protected_rank: usize,
    /// Maximum absolute coordinate drift of the rounded trial on the anchors.
    pub anchor_drift: f64,
    pub applied: bool,
}

impl ProductMetricBank {
    /// Check the full bank budget before copying a batch from a binding.
    pub fn refinement_input_count(
        &self,
        windows: [usize; 2],
        radius: f64,
    ) -> CausalLmResult<usize> {
        if self.routes.is_empty() || !(radius > 0. && radius <= 1.) {
            return Err("chart refinement requires a registered route and radius in (0,1]".into());
        }
        // Reserve one slope matrix per compatible distance. The original
        // chart remains available for unregistered prompts and abstention.
        let size = self.base.factor(self.factor)?.parameters.len();
        self.base.left.check_product_parameters(
            &self.base.right,
            self.others.len() + 1,
            size.saturating_mul(self.metrics.len()),
        )?;
        if windows[1] <= self.suffix_len {
            return Err("metric bank window must cover the suffix and next token".into());
        }
        // The selected route is not known until IDs are available. Validate
        // the decoder now, and the actual expert before constructing its tape.
        let model = &self.base.left.model;
        model.logit_count(windows[0])?;
        model.loss_objective_input_count(windows, true)
    }

    /// Take one normalized slope step on the registered metric of a single
    /// suffix. Keep the intercept, gains, curvature and policy fixed. Only
    /// the last ID of each window is scored. No search or key insertion.
    pub fn refine_chart(
        &self,
        ids: &[usize],
        windows: [usize; 2],
        radius: f64,
    ) -> CausalLmResult<ProductMetricRefinement> {
        if ids.len() != self.refinement_input_count(windows, radius)? {
            return Err("wrong chart refinement window length".into());
        }
        self.refine(ids, windows, radius, None)
    }

    /// Check both shapes and the projection budget before copying either ID array.
    pub fn protected_refinement_counts(
        &self,
        windows: [usize; 2],
        anchors: [usize; 2],
        radius: f64,
    ) -> CausalLmResult<[usize; 2]> {
        let n = self.refinement_input_count(windows, radius)?;
        let chart = self.base.factor(self.factor)?;
        let k = chart.coordinate_input_count(anchors)?;
        if k > Self::MAX_ALIGNMENT_TOKENS {
            return Err("too many protected chart tokens".into());
        }
        let w = chart.model.config.width;
        let d = chart.config.dimension;
        let scratch = MAX_VALUES.min(chart.model.limits.max_activation_elements);
        product(&[k, w], scratch, "protected features")?;
        product(&[d, w], scratch, "projected slopes")?;
        product(
            &[k.max(d), k.min(w), w],
            16 * MAX_VALUES,
            "protected projection",
        )?;
        Ok([n, k])
    }

    /// Hold the selected expert's coordinates fixed on unlabeled contexts.
    /// Positions start at zero per row, with the current chart source and mask.
    /// This constrains one step, not future changes or the bank's routing.
    pub fn refine_chart_protected(
        &self,
        ids: &[usize],
        windows: [usize; 2],
        anchors: &[usize],
        anchor_shape: [usize; 2],
        radius: f64,
    ) -> CausalLmResult<ProductMetricRefinement> {
        if [ids.len(), anchors.len()]
            != self.protected_refinement_counts(windows, anchor_shape, radius)?
        {
            return Err("wrong training or protected chart length".into());
        }
        let features = self
            .base
            .factor(self.factor)?
            .features(anchors, anchor_shape)?;
        self.refine(ids, windows, radius, Some(features.data()))
    }

    fn refine(
        &self,
        ids: &[usize],
        windows: [usize; 2],
        radius: f64,
        anchors: Option<&[f32]>,
    ) -> CausalLmResult<ProductMetricRefinement> {
        let (key, prepared) = self.training_batch(ids, windows)?;
        let &metric = self
            .routes
            .get(key)
            .ok_or("chart refinement needs an exact registered suffix")?;
        let pair = self.expert(metric)?;
        pair.loss_input_count(windows, true)?;
        let window = pair.training_window(&prepared)?;
        let (left, right) = window.primal()?.backward()?;
        let loss = if self.factor == 0 { left } else { right };
        let before = loss.loss;
        let width = pair.left.model.config.width + 1;
        let basis = anchors
            .map(|rows| alignment::feature_basis(rows, width - 1))
            .unwrap_or_default();
        let slopes = loss
            .gradients()
            .chunks_exact(width)
            .flat_map(|row| &row[1..]);
        let raw_norm = slopes.map(|&x| f64::from(x).powi(2)).sum::<f64>().sqrt();
        if !raw_norm.is_finite() {
            return Err("nonfinite chart refinement gradient".into());
        }
        let mut gradient_norm = raw_norm;
        let mut projected = Vec::new();
        if !basis.is_empty() {
            for row in loss.gradients().chunks_exact(width) {
                let z = row[1..].iter().copied().map(f64::from).collect();
                projected.extend(alignment::complement(z, &basis).0);
            }
            gradient_norm = projected.iter().map(|x| x * x).sum::<f64>().sqrt();
            if !gradient_norm.is_finite() {
                return Err("nonfinite projected gradient".into());
            }
            // Do not turn f32 accumulation noise into a full-radius step.
            if gradient_norm <= 8. * f64::from(f32::EPSILON) * raw_norm {
                gradient_norm = 0.;
            }
        }
        let mut anchor_drift = 0.;
        let mut next = self.clone();
        let mut proposal = before;
        let mut applied = false;
        let mut passes = 1;
        if gradient_norm > 0. {
            let chart = pair.factor(self.factor)?;
            let mut params = chart.parameters().to_vec();
            for (i, (row, grad)) in params
                .chunks_exact_mut(width)
                .zip(loss.gradients().chunks_exact(width))
                .enumerate()
            {
                for (j, (value, &g)) in row[1..].iter_mut().zip(&grad[1..]).enumerate() {
                    let direction = if projected.is_empty() {
                        f64::from(g)
                    } else {
                        projected[i * (width - 1) + j]
                    };
                    *value = (f64::from(*value) - radius * (direction / gradient_norm)) as f32;
                }
            }
            if let Some(features) = anchors {
                let spec = chart.config.spec(width - 1)?;
                let old = spec.encode(features, chart.parameters())?;
                let new = spec.encode(features, &params)?;
                anchor_drift = alignment::anchor_drift(&old, &new)?;
            }
            let params = Arc::new(params);
            proposal = window
                .trial_parameters(self.factor, params.clone())?
                .trial_loss()?;
            passes += 1;
            if f64::from(before) - f64::from(proposal) > bend::resolution(before) {
                if let Some((_, slot)) = next.charts.iter_mut().find(|(m, _)| *m == metric) {
                    *slot = params;
                } else {
                    next.charts.push((metric, params));
                }
                applied = true;
            }
        }
        next.forwards = next
            .forwards
            .checked_add(passes)
            .ok_or("metric bank pass count overflow")?;
        next.refinements += 1;
        Ok(ProductMetricRefinement {
            bank: next,
            metric,
            before,
            proposal,
            gradient_norm,
            protected_rank: basis.len(),
            anchor_drift,
            applied,
        })
    }
}
