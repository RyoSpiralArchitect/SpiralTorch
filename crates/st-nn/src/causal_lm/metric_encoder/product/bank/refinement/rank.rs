// SPDX-License-Identifier: AGPL-3.0-or-later
//! Preserve decisions on an unlabeled reference batch, not on training targets.
use super::*;

pub(super) const TRIALS: usize = 5;

/// Controls for one ranked update, shared by native and foreign clients.
#[derive(Debug, Clone, Copy)]
pub struct RankedChartStep {
    /// First radius to try, in (0, 1].
    pub radius: f64,
    /// Minimum retained fraction of each original winning gap, in `[0, 1]`.
    pub retain: f64,
    /// Optional absolute bound on the rounded unseen slope norm.
    pub max_unseen_norm: Option<f64>,
    /// Fraction of conflicting descent to remove before normalization, in `[0, 1]`.
    pub margin_steering: f64,
}

/// How steering treats a batch of reference prompts. Passing a bare
/// `RankedChartStep` keeps the original mean objective.
#[derive(Debug, Clone, Copy)]
pub enum RankedChartUpdate {
    Mean(RankedChartStep),
    PerPrompt(RankedChartStep),
    /// Compare the actual rounded mean and per-prompt endpoints at each
    /// radius. Prefer the larger worst retained gap among admissible steps.
    Paired(RankedChartStep),
}

impl From<RankedChartStep> for RankedChartUpdate {
    fn from(step: RankedChartStep) -> Self {
        Self::Mean(step)
    }
}

impl RankedChartStep {
    /// Common parser for the Python and WASM clients.
    pub fn with_margin_scope(self, scope: &str) -> CausalLmResult<RankedChartUpdate> {
        match scope {
            "mean" => Ok(RankedChartUpdate::Mean(self)),
            "per_prompt" => Ok(RankedChartUpdate::PerPrompt(self)),
            "paired" => Ok(RankedChartUpdate::Paired(self)),
            _ => Err("expected margin scope mean, per_prompt or paired".into()),
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Scope {
    Mean,
    PerPrompt,
}

impl Scope {
    pub(super) fn key(self) -> &'static str {
        match self {
            Self::Mean => "mean",
            Self::PerPrompt => "per_prompt",
        }
    }
}

impl RankedChartUpdate {
    // Admission and execution must agree about exactly which pullbacks run.
    pub(super) fn parts(self, batch: usize) -> (RankedChartStep, &'static [Scope]) {
        let step = match self {
            Self::Mean(s) | Self::PerPrompt(s) | Self::Paired(s) => s,
        };
        let scopes: &[Scope] = match self {
            _ if step.margin_steering == 0. => &[],
            Self::PerPrompt(_) => &[Scope::PerPrompt],
            Self::Paired(_) if batch > 1 => &[Scope::Mean, Scope::PerPrompt],
            _ => &[Scope::Mean],
        };
        (step, scopes)
    }
}

pub(super) struct References<'a> {
    pub ids: &'a [usize],
    pub shape: [usize; 2],
    pub step: RankedChartStep,
    pub scopes: &'static [Scope],
}

pub(super) struct Guard {
    ids: Vec<usize>,
    shape: [usize; 2],
    // Only the original winner and its gap survive the reference forward.
    winners: Vec<(usize, f64)>,
    pub(super) retain: f64,
}

fn margin(row: &[f32], winner: usize) -> CausalLmResult<f64> {
    if row.len() < 2 || row.iter().any(|x| !x.is_finite()) {
        return Err("rank guard needs at least two finite logits".into());
    }
    let rival = row[..winner]
        .iter()
        .chain(&row[winner + 1..])
        .copied()
        .fold(f32::NEG_INFINITY, f32::max);
    Ok(f64::from(row[winner]) - f64::from(rival))
}

fn incumbent(row: &[f32]) -> CausalLmResult<(usize, f64)> {
    let (winner, _) = row
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .ok_or("missing reference logits")?;
    let gap = margin(row, winner)?;
    if gap <= 0. {
        return Err("rank guard requires a unique initial winner on every prompt".into());
    }
    Ok((winner, gap))
}

impl Guard {
    pub(super) fn capture(
        pair: &MetricProduct,
        ids: &[usize],
        shape: [usize; 2],
        retain: f64,
    ) -> CausalLmResult<Self> {
        let read = pair.forward(ids, shape, true)?;
        let winners = read
            .logits
            .data()
            .chunks_exact(pair.left.model.config.vocabulary)
            .map(incumbent)
            .collect::<CausalLmResult<Vec<_>>>()?;
        if winners.len() != shape[0] {
            return Err("wrong number of reference logits".into());
        }
        Ok(Self {
            ids: ids.to_vec(),
            shape,
            winners,
            retain,
        })
    }

    pub(super) fn worst_ratio(&self, pair: &MetricProduct) -> CausalLmResult<f64> {
        let read = pair.forward(&self.ids, self.shape, true)?;
        let rows = read
            .logits
            .data()
            .chunks_exact(pair.left.model.config.vocabulary);
        if rows.len() != self.winners.len() {
            return Err("wrong number of candidate logits".into());
        }
        let mut worst = f64::INFINITY;
        for (row, &(winner, gap)) in rows.zip(&self.winners) {
            // The strongest challenger can change even when the winner doesn't.
            worst = worst.min(margin(row, winner)? / gap);
        }
        Ok(worst)
    }

    pub(super) fn margin_gradients(
        &self,
        pair: &MetricProduct,
        factor: usize,
        scopes: &[Scope],
        basis: &[Vec<f64>],
    ) -> CausalLmResult<Vec<direction::Reference>> {
        let [batch, length] = self.shape;
        let windows = [batch, length + 1];
        let count = pair.loss_input_count(windows, true)?;
        // The extra ID selects the last predictor only. It is the model's
        // own incumbent and is never part of the decoder input.
        let mut ids = Vec::with_capacity(count);
        let mut labels = vec![-100; count];
        for (row, &(winner, _)) in self.ids.chunks_exact(length).zip(&self.winners) {
            ids.extend_from_slice(row);
            labels[ids.len()] = i64::try_from(winner).map_err(|_| "invalid rank winner")?;
            ids.push(winner);
        }
        let prepared =
            pair.left
                .model
                .prepare_objective(&ids, windows, Some(&labels), Default::default())?;
        // Share the prefix and pair scores but preserve each objective's
        // seed scaling and f32 reductions. Averaging rounded VJPs differs.
        let window = pair.training_window(&prepared)?;
        let width = pair.left.model.config.width + 1;
        scopes
            .iter()
            .map(|&scope| {
                let per_prompt = scope == Scope::PerPrompt;
                let gradients =
                    window
                        .primal()?
                        .factor_gradients(factor, per_prompt, |logits| {
                            let (_, seed) =
                                direction::negative_gap(logits, &self.winners, per_prompt)?;
                            // Only the VJP is consumed. Center the objective at
                            // this snapshot instead of narrowing a sum to f32.
                            Ok((0., seed))
                        })?;
                let rows = gradients
                    .into_iter()
                    .map(|grad| direction::Slopes::allowed(&grad, width, basis, true))
                    .collect::<CausalLmResult<_>>()?;
                Ok(direction::Reference { scope, rows })
            })
            .collect()
    }
}

impl ProductMetricBank {
    pub const MAX_RANK_TOKENS: usize = 128;
    pub const MAX_RANK_STEPS: usize = 16;

    /// The reference and projection scratch are reused, never stacked.
    pub fn ranked_series_counts(
        &self,
        windows: [usize; 2],
        prompts: [usize; 2],
        anchors: Option<[usize; 2]>,
        update: impl Into<RankedChartUpdate>,
        max_steps: usize,
    ) -> CausalLmResult<[usize; 3]> {
        if !(1..=Self::MAX_RANK_STEPS).contains(&max_steps) {
            return Err("ranked refinement requires 1 to 16 steps".into());
        }
        self.ranked_step_counts(windows, prompts, anchors, update)
    }

    /// Validate the sizes of training windows, prompts and optional anchors
    /// before extracting token buffers in either binding.
    pub fn ranked_refinement_counts(
        &self,
        windows: [usize; 2],
        prompts: [usize; 2],
        anchors: Option<[usize; 2]>,
        radius: f64,
        retain: f64,
    ) -> CausalLmResult<[usize; 3]> {
        self.ranked_refinement_counts_with_limit(windows, prompts, anchors, radius, retain, None)
    }

    /// Also reserve the reference feature basis and up to five projections
    /// when a limit is supplied. None keeps the original admission budget.
    pub fn ranked_refinement_counts_with_limit(
        &self,
        windows: [usize; 2],
        prompts: [usize; 2],
        anchors: Option<[usize; 2]>,
        radius: f64,
        retain: f64,
        max_unseen_norm: Option<f64>,
    ) -> CausalLmResult<[usize; 3]> {
        self.ranked_step_counts(
            windows,
            prompts,
            anchors,
            RankedChartStep {
                radius,
                retain,
                max_unseen_norm,
                margin_steering: 0.,
            },
        )
    }

    /// Admit the reference pullback on every possible expert before copying IDs.
    pub fn ranked_step_counts(
        &self,
        windows: [usize; 2],
        prompts: [usize; 2],
        anchors: Option<[usize; 2]>,
        update: impl Into<RankedChartUpdate>,
    ) -> CausalLmResult<[usize; 3]> {
        let [count, k] = self.ranked_session_counts(prompts, anchors, update)?;
        Ok([self.step_input_count(windows, [0.; 2])?, count, k])
    }

    /// Admit a fixed set of references before reading foreign token arrays.
    /// Each training batch is admitted separately by the session.
    pub fn ranked_session_counts(
        &self,
        prompts: [usize; 2],
        anchors: Option<[usize; 2]>,
        update: impl Into<RankedChartUpdate>,
    ) -> CausalLmResult<[usize; 2]> {
        let (step, scopes) = update.into().parts(prompts[0]);
        let RankedChartStep {
            radius,
            retain,
            max_unseen_norm,
            margin_steering,
        } = step;
        if !(0. ..=1.).contains(&margin_steering) {
            return Err("margin steering must be in [0,1]".into());
        }
        if max_unseen_norm.is_some_and(|x| !x.is_finite() || x < 0.) {
            return Err("unseen slope norm limit must be finite and nonnegative".into());
        }
        if !(0. ..=1.).contains(&retain) || prompts[1] < self.suffix_len {
            return Err("expected gap retention in [0,1] and full reference suffixes".into());
        }
        self.check_refinement(radius)?;
        // The labels and the registered route are not visible at admission.
        // Check every possible distance before accepting a foreign buffer.
        let count = self.base.input_count(prompts, true)?;
        if count > Self::MAX_RANK_TOKENS {
            return Err("too many rank reference tokens".into());
        }
        let mut gradients = scopes.len();
        if margin_steering > 0. {
            let chart = self.base.factor(self.factor)?;
            product(
                &[chart.config.dimension, chart.model.config.width],
                MAX_VALUES.min(chart.model.limits.max_activation_elements),
                "rank steering slopes",
            )?;
        }
        if scopes.contains(&Scope::PerPrompt) {
            gradients = prompts[0] + (scopes.len() - 1);
            let chart = self.base.factor(self.factor)?;
            let slopes = [chart.config.dimension, chart.model.config.width];
            let scratch = MAX_VALUES.min(chart.model.limits.max_activation_elements);
            cone::admit(prompts[0], slopes, scratch)?;
            if scopes.len() > 1 {
                product(
                    &[gradients, slopes[0], slopes[1] + 1],
                    scratch,
                    "paired chart gradients",
                )?;
            }
        }
        let k = match anchors {
            Some(shape) => self.projection_count(shape, 1 + gradients)?,
            None => 0,
        };
        if max_unseen_norm.is_some() {
            self.projection_count(prompts, TRIALS * scopes.len().max(1))?;
        }
        for &metric in &self.metrics {
            let pair = self.expert(metric)?;
            pair.input_count(prompts, true)?;
            if margin_steering > 0. {
                pair.loss_input_count([prompts[0], prompts[1] + 1], true)?;
            }
        }
        Ok([count, k])
    }

    /// Keep a strict next-token winner and at least `retain` times its logit
    /// gap on every unlabeled prompt. Each prompt must already select the
    /// training expert by exact recall. Optionally constrain its coordinates
    /// on a separate anchor batch. Try at most five dyadic radii.
    pub fn refine_chart_ranked(
        &self,
        ids: &[usize],
        windows: [usize; 2],
        prompts: (&[usize], [usize; 2]),
        anchors: Option<(&[usize], [usize; 2])>,
        radius: f64,
        retain: f64,
    ) -> CausalLmResult<ProductMetricRefinement> {
        self.refine_chart_ranked_with_limit(ids, windows, prompts, anchors, radius, retain, None)
    }

    /// As in `refine_chart_ranked`, optionally cap the Frobenius norm of
    /// the rounded slope step outside the rank prompts' feature span.
    /// This is a parameter constraint, not a bound on unseen token logits.
    #[allow(clippy::too_many_arguments)]
    pub fn refine_chart_ranked_with_limit(
        &self,
        ids: &[usize],
        windows: [usize; 2],
        prompts: (&[usize], [usize; 2]),
        anchors: Option<(&[usize], [usize; 2])>,
        radius: f64,
        retain: f64,
        max_unseen_norm: Option<f64>,
    ) -> CausalLmResult<ProductMetricRefinement> {
        self.refine_chart_ranked_step(
            ids,
            windows,
            prompts,
            anchors,
            RankedChartStep {
                radius,
                retain,
                max_unseen_norm,
                margin_steering: 0.,
            },
        )
    }

    /// Optionally steer away from shrinking the mean or individual gaps. Still
    /// check the actual rounded proposals on every prompt independently.
    pub fn refine_chart_ranked_step(
        &self,
        ids: &[usize],
        windows: [usize; 2],
        prompts: (&[usize], [usize; 2]),
        anchors: Option<(&[usize], [usize; 2])>,
        update: impl Into<RankedChartUpdate>,
    ) -> CausalLmResult<ProductMetricRefinement> {
        self.refine_chart_ranked_steps(ids, windows, prompts, anchors, update, 1)
    }

    /// Refine on a fixed batch with one immutable winner and original gap per
    /// prompt. Recompute gradients and rivals at each new chart. Stop at
    /// the first unsuccessful search; no rejected candidate is committed.
    /// The unseen limit and anchor drift apply to each individual step.
    pub fn refine_chart_ranked_steps(
        &self,
        ids: &[usize],
        windows: [usize; 2],
        prompts: (&[usize], [usize; 2]),
        anchors: Option<(&[usize], [usize; 2])>,
        update: impl Into<RankedChartUpdate>,
        max_steps: usize,
    ) -> CausalLmResult<ProductMetricRefinement> {
        let (refs, shape) = prompts;
        let update = update.into();
        let (step, scopes) = update.parts(shape[0]);
        let counts = self.ranked_series_counts(
            windows,
            shape,
            anchors.map(|(_, dims)| dims),
            update,
            max_steps,
        )?;
        if [ids.len(), refs.len(), anchors.map_or(0, |(a, _)| a.len())] != counts {
            return Err("wrong training, rank reference or anchor length".into());
        }
        let features = anchors
            .map(|(a, dims)| self.base.factor(self.factor)?.features(a, dims))
            .transpose()?;
        self.refine(
            ids,
            windows,
            step.radius,
            features,
            Some(References {
                ids: refs,
                shape,
                step,
                scopes,
            }),
            max_steps,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn track_original_winner_against_every_new_rival() {
        let (w, gap) = incumbent(&[0., 4., 3.]).unwrap();
        assert_eq!((w, gap), (1, 1.));
        assert_eq!(margin(&[3.5, 4., 0.], w).unwrap(), 0.5);
        assert_eq!(margin(&[4., 4., 0.], w).unwrap(), 0.);
        assert_eq!(margin(&[5., 4., 0.], w).unwrap(), -1.);
        assert!(incumbent(&[4., 4., 0.]).is_err());
        assert!(incumbent(&[0., -0.]).is_err());
        assert!(incumbent(&[1.]).is_err());
        assert!(incumbent(&[f32::NAN, 4., 0.]).is_err());
        assert!(margin(&[0., 1., f32::NEG_INFINITY], 1).is_err());
        assert!(incumbent(&[-f32::MAX, f32::MAX]).unwrap().1.is_finite());
    }
}
