// SPDX-License-Identifier: AGPL-3.0-or-later
//! Refine a registered attention chart without changing the route or gate.
use super::*;

mod cone;
mod direction;
mod rank;
mod session;
mod trial;
mod visibility;
pub use rank::{RankedChartStep, RankedChartUpdate};
pub use session::RankedChartSession;

/// The returned bank contains every accepted step. Diagnostics such as
/// `before`, `proposal`, `trials` and `applied` describe the last attempt only.
#[derive(Clone)]
pub struct ProductMetricRefinement {
    pub bank: ProductMetricBank,
    pub metric: ProductMetric,
    /// Training loss before the first attempt.
    pub initial_loss: f32,
    /// Accepted updates in this call, excluding a possible final rejection.
    pub applied_steps: usize,
    /// Worst ratio at the returned bank relative to the original gaps.
    /// One for an unchanged ranked bank; absent for unranked calls.
    pub committed_margin: Option<f64>,
    pub before: f32,
    pub proposal: f32,
    /// Norm of the usable slope gradient, after any projection.
    pub gradient_norm: f64,
    /// Allowed negative-gap slope norm. In per-prompt mode report the
    /// minimum-cosine row, breaking ties (or no cosine) by largest norm.
    pub margin_gradient_norm: Option<f64>,
    /// Pre-correction cosine (minimum defined cosine in per-prompt mode).
    /// Absent without steering or when no comparison is defined.
    pub margin_cosine: Option<f64>,
    /// Rows with negative cosine before correction, only for per-prompt steering.
    pub margin_conflicts: Option<usize>,
    /// Actual selected scope, absent on rejection or when steering was off.
    pub applied_margin_scope: Option<&'static str>,
    pub protected_rank: usize,
    /// Maximum absolute coordinate drift of the rounded trial on the anchors.
    pub anchor_drift: f64,
    /// Number of candidate endpoints scored, excluding the initial point.
    pub trials: usize,
    /// Number of radii tested. Paired mode may score two endpoints at one radius.
    pub radii_tried: usize,
    /// Accepted radius, or zero when no proposal was applied.
    pub applied_radius: f64,
    /// Candidates that failed the decision constraint (regardless of CE).
    pub rank_rejections: usize,
    /// Worst signed gap ratio on the chosen endpoint or final rejected trial.
    pub retained_margin: Option<f64>,
    /// Dimension spanned by the rank prompt features when a limit is enabled.
    pub reference_rank: Option<usize>,
    /// Fraction of chosen (or final rejected) slope norm in the reference span.
    pub visible_fraction: Option<f64>,
    /// Orthogonal slope norm of the chosen endpoint or final rejected trial.
    pub unseen_norm: Option<f64>,
    /// Trials exceeding the unseen norm limit, regardless of CE or rank.
    pub visibility_rejections: usize,
    pub applied: bool,
}

impl ProductMetricRefinement {
    /// Loss of the returned bank, never that of a rejected endpoint.
    pub fn final_loss(&self) -> f32 {
        if self.applied {
            self.proposal
        } else {
            self.before
        }
    }
}

struct Series {
    metric: ProductMetric,
    radius: f64,
    anchors: Option<Tensor>,
    basis: Vec<Vec<f64>>,
    guard: Option<rank::Guard>,
    visibility: Option<visibility::Span>,
    scopes: &'static [rank::Scope],
    steering: f64,
}

impl ProductMetricBank {
    /// Check the full bank budget before copying a batch from a binding.
    pub fn refinement_input_count(
        &self,
        windows: [usize; 2],
        radius: f64,
    ) -> CausalLmResult<usize> {
        self.check_refinement(radius)?;
        if windows[1] <= self.suffix_len {
            return Err("metric bank window must cover the suffix and next token".into());
        }
        // The selected route is not known until IDs are available. Validate
        // the decoder now, and the actual expert before constructing its tape.
        let model = &self.base.left.model;
        model.logit_count(windows[0])?;
        model.loss_objective_input_count(windows, true)
    }

    fn check_refinement(&self, radius: f64) -> CausalLmResult<()> {
        if self.routes.is_empty() || !(radius > 0. && radius <= 1.) {
            return Err("chart refinement requires a registered route and radius in (0,1]".into());
        }
        self.check_chart_budget()
    }

    pub(super) fn check_chart_budget(&self) -> CausalLmResult<()> {
        // Reserve one slope matrix per compatible distance. The original
        // chart remains available for unregistered prompts and abstention.
        let size = self.base.factor(self.factor)?.parameters.len();
        self.base.left.check_product_parameters(
            &self.base.right,
            self.others.len() + 1,
            size.saturating_mul(self.metrics.len()),
        )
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
        self.refine(ids, windows, radius, None, None, 1)
    }

    /// Check both shapes and the projection budget before copying either ID array.
    pub fn protected_refinement_counts(
        &self,
        windows: [usize; 2],
        anchors: [usize; 2],
        radius: f64,
    ) -> CausalLmResult<[usize; 2]> {
        let n = self.refinement_input_count(windows, radius)?;
        Ok([n, self.projection_count(anchors, 1)?])
    }

    fn projection_count(&self, shape: [usize; 2], trials: usize) -> CausalLmResult<usize> {
        let chart = self.base.factor(self.factor)?;
        let k = chart.coordinate_input_count(shape)?;
        if k > Self::MAX_ALIGNMENT_TOKENS {
            return Err("too many protected chart tokens".into());
        }
        let w = chart.model.config.width;
        let d = chart.config.dimension;
        let scratch = MAX_VALUES.min(chart.model.limits.max_activation_elements);
        product(&[k, w], scratch, "protected features")?;
        product(&[d, w], scratch, "projected slopes")?;
        product(
            &[k.max(d.saturating_mul(trials)), k.min(w), w],
            16 * MAX_VALUES,
            "protected projection",
        )?;
        Ok(k)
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
        self.refine(ids, windows, radius, Some(features), None, 1)
    }

    fn refine(
        &self,
        ids: &[usize],
        windows: [usize; 2],
        radius: f64,
        anchors: Option<Tensor>,
        references: Option<rank::References<'_>>,
        max_steps: usize,
    ) -> CausalLmResult<ProductMetricRefinement> {
        let (key, prepared) = self.training_batch(ids, windows)?;
        let &metric = self
            .routes
            .get(key)
            .ok_or("chart refinement needs an exact registered suffix")?;
        self.expert(metric)?.loss_input_count(windows, true)?;
        let (next, series) = self.capture_series(metric, radius, anchors, references)?;
        let mut result = next.attempt(&prepared, &series, series.guard.as_ref().map(|_| 1.))?;
        while result.applied && result.applied_steps < max_steps {
            let mut step = result
                .bank
                .attempt(&prepared, &series, result.committed_margin)?;
            step.initial_loss = result.initial_loss;
            step.applied_steps += result.applied_steps;
            result = step;
        }
        Ok(result)
    }

    fn capture_series(
        &self,
        metric: ProductMetric,
        radius: f64,
        anchors: Option<Tensor>,
        references: Option<rank::References<'_>>,
    ) -> CausalLmResult<(Self, Series)> {
        let pair = self.expert(metric)?;
        let steering = references.as_ref().map_or(0., |r| r.step.margin_steering);
        let scopes = references.as_ref().map_or(&[][..], |r| r.scopes);
        let (guard, visibility) = if let Some(refs) = references {
            for prompt in refs.ids.chunks_exact(refs.shape[1]) {
                if self.routes.get(self.prompt_key(prompt)?) != Some(&metric) {
                    return Err("rank references must recall the updated expert".into());
                }
            }
            let guard = rank::Guard::capture(&pair, refs.ids, refs.shape, refs.step.retain)?;
            let coverage = refs
                .step
                .max_unseen_norm
                .map(|limit| {
                    let chart = pair.factor(self.factor)?;
                    let features = chart.features(refs.ids, refs.shape)?;
                    visibility::Span::new(features.data(), chart.model.config.width, limit)
                })
                .transpose()?;
            (Some(guard), coverage)
        } else {
            (None, None)
        };
        let width = pair.left.model.config.width + 1;
        let basis = anchors
            .as_ref()
            .map(|rows| alignment::feature_basis(rows.data(), width - 1))
            .unwrap_or_default();
        // Only slopes move: the route, feature spans and incumbent gaps
        // remain fixed. Never keep a training tape across an accepted step.
        let series = Series {
            metric,
            radius,
            anchors,
            basis,
            guard,
            visibility,
            scopes,
            steering,
        };
        let mut next = self.clone();
        if series.guard.is_some() {
            next.forwards = next
                .forwards
                .checked_add(1)
                .ok_or("metric bank pass count overflow")?;
        }
        Ok((next, series))
    }

    fn attempt(
        self,
        prepared: &PreparedCausalWindow,
        series: &Series,
        previous_margin: Option<f64>,
    ) -> CausalLmResult<ProductMetricRefinement> {
        let metric = series.metric;
        let pair = self.expert(metric)?;
        let width = pair.left.model.config.width + 1;
        let references = match series.guard.as_ref() {
            Some(g) if !series.scopes.is_empty() => {
                g.margin_gradients(&pair, self.factor, series.scopes, &series.basis)?
            }
            _ => Vec::new(),
        };
        let window = pair.training_window(prepared)?;
        let (left, right) = window.primal()?.backward()?;
        let loss = if self.factor == 0 { left } else { right };
        let before = loss.loss;
        let training = direction::Slopes::allowed(
            loss.gradients(),
            width,
            &series.basis,
            !references.is_empty(),
        )?;
        let paths = direction::Path::build(training, references, series.steering)?;
        let search = trial::Constraints {
            pair: &pair,
            factor: self.factor,
            anchors: series.anchors.as_ref().map(|t| t.data()),
            guard: series.guard.as_ref(),
            visibility: series.visibility.as_ref(),
        }
        .search(window, &loss, &paths, series.radius)?;
        let endpoint = search.endpoint.as_ref();
        let path = &paths[endpoint.map_or(0, |e| e.path)];
        let info = path.steering.as_ref();
        let applied = search.radius > 0.;
        let mut next = self;
        if let Some(e) = endpoint.filter(|e| e.eligible) {
            if let Some((_, slot)) = next.charts.iter_mut().find(|(m, _)| *m == metric) {
                *slot = e.weights.clone();
            } else {
                next.charts.push((metric, e.weights.clone()));
            }
        }
        let passes =
            1 + (1 + usize::from(series.guard.is_some())) * search.trials + series.scopes.len();
        next.forwards = next
            .forwards
            .checked_add(passes)
            .ok_or("metric bank pass count overflow")?;
        next.refinements = next
            .refinements
            .checked_add(1)
            .ok_or("metric bank refinement count overflow")?;
        let retained_margin = endpoint.and_then(|e| e.retained);
        Ok(ProductMetricRefinement {
            bank: next,
            metric,
            initial_loss: before,
            applied_steps: usize::from(applied),
            committed_margin: if applied {
                retained_margin
            } else {
                previous_margin
            },
            before,
            proposal: endpoint.map_or(before, |e| e.proposal),
            gradient_norm: path.slopes.norm,
            margin_gradient_norm: info.map(|(_, r)| r.norm),
            margin_cosine: info.and_then(|(_, r)| r.cosine),
            margin_conflicts: info
                .filter(|(scope, _)| *scope == rank::Scope::PerPrompt)
                .map(|(_, r)| r.conflicts),
            applied_margin_scope: info.filter(|_| applied).map(|(scope, _)| scope.key()),
            protected_rank: series.basis.len(),
            anchor_drift: endpoint.map_or(0., |e| e.anchor_drift),
            trials: search.trials,
            radii_tried: search.radii,
            applied_radius: search.radius,
            rank_rejections: search.rank_rejections,
            retained_margin,
            reference_rank: series.visibility.as_ref().map(visibility::Span::rank),
            visible_fraction: endpoint.and_then(|e| e.visible),
            unseen_norm: endpoint.and_then(|e| e.unseen),
            visibility_rejections: search.visibility_rejections,
            applied,
        })
    }
}
