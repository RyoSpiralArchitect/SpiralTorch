// SPDX-License-Identifier: AGPL-3.0-or-later
//! Monotone calibration of strict-prefix Q recurrence, independent of item labels.
use super::{CausalLmResult, CueProjections, CueScope, CueWeight, QueryBindingReadout};
mod lag;
pub(super) use lag::LagCurves;
mod support;
use support::CueRows;
pub use support::{QueryCueLagSupport, QueryCueStatus, QueryCueSupport};

const MAX_ROWS: usize = 8192;
const MAX_SLOPE: f64 = 64.;
// |logit| <= log(65535); even at maximum slope these intercepts bracket
// both smoothed class targets for all supported batch sizes.
const BOUND: f64 = 768.;

#[derive(Clone, Copy)]
enum FitScope {
    Pooled,
    Independent,
    SharedSlope,
}

#[derive(Clone, Copy, Debug)]
pub(super) struct CueCurve {
    pub(super) slope: f32,
    pub(super) intercept: f32,
}

fn feature(r: f32) -> f64 {
    let p = f64::from(r).clamp(1. / 65536., 1. - 1. / 65536.);
    libm::log(p / (1. - p))
}

fn sigmoid(z: f64) -> f64 {
    let t = libm::exp(-z.abs());
    if z < 0. {
        t / (1. + t)
    } else {
        1. / (1. + t)
    }
}

impl CueCurve {
    pub(super) fn checked(slope: f32, intercept: f32) -> CausalLmResult<Self> {
        if !(slope > 0. && f64::from(slope) <= MAX_SLOPE && f64::from(intercept).abs() <= BOUND) {
            return Err("invalid cue calibration".into());
        }
        Ok(Self { slope, intercept })
    }

    fn score(self, r: f32) -> f32 {
        // A missing prefix or no positive projection must never authorize a lift.
        if r == 0. {
            return 0.;
        }
        sigmoid(f64::from(self.slope) * feature(r) + f64::from(self.intercept)) as f32
    }

    // Labels and length are checked before decoding. Platt targets keep
    // both fitted parameters finite even on perfectly separated examples.
    fn fit(scores: &[f32], labels: &[usize]) -> CausalLmResult<Self> {
        Self::fit_rows(CueRows::pooled(scores, labels), None)
    }

    fn fit_rows(samples: CueRows, anchor: Option<Self>) -> CausalLmResult<Self> {
        if samples.status != QueryCueStatus::Eligible {
            return Err("cue examples do not support an increasing match curve".into());
        }
        let rows = samples.points;
        let count = samples.counts.map(|n| n as f64);
        let targets = [1. / (count[0] + 2.), (count[1] + 1.) / (count[1] + 2.)];
        let total = count[0] * targets[0] + count[1] * targets[1];
        // Solve for the intercept at fixed slope. In the shared fit add
        // (b - b_pool)^2 / 2 to the summed loss, not the per-row mean.
        let intercept = |a: f64| {
            let (mut lo, mut hi) = (-BOUND, BOUND);
            for _ in 0..48 {
                let b = (lo + hi) * 0.5;
                let mut mass: f64 = rows.iter().map(|&(x, _)| sigmoid(a * x + b)).sum();
                if let Some(pool) = anchor {
                    mass += b - f64::from(pool.intercept);
                }
                if mass < total {
                    lo = b;
                } else {
                    hi = b;
                }
            }
            (lo + hi) * 0.5
        };
        if let Some(pool) = anchor {
            return Self::checked(pool.slope, intercept(f64::from(pool.slope)) as f32);
        }
        // The remaining profiled loss is convex; bisect its slope derivative.
        let (mut lo, mut hi) = (0., MAX_SLOPE);
        for _ in 0..44 {
            let a = (lo + hi) * 0.5;
            let b = intercept(a);
            let grad: f64 = rows
                .iter()
                .map(|&(x, y)| x * (sigmoid(a * x + b) - targets[y]))
                .sum();
            if grad < 0. {
                lo = a;
            } else {
                hi = a;
            }
        }
        let a = ((lo + hi) * 0.5) as f32;
        Self::checked(a, intercept(f64::from(a)) as f32)
    }
}

impl CueWeight {
    pub(super) fn apply(self, scores: &mut [f32]) {
        if self == Self::Excess {
            for r in scores {
                *r = (2. * *r - 1.).max(0.);
            }
        }
    }
}

impl QueryBindingReadout {
    /// True even before the separate item-mass fit activates a lift.
    pub fn has_cue_calibration(&self) -> bool {
        self.cue_curve.is_some()
    }

    /// Strict-prefix lag of each strongest positive Q projection. Zero
    /// denotes no match. The closest site wins ties. With cue swap this
    /// is the nearer of the two winners, or zero if either view abstains.
    pub fn cue_match_lags(
        &self,
        ids: &[usize],
        shape: [usize; 2],
        cue: usize,
    ) -> CausalLmResult<Vec<usize>> {
        Ok(self.cue_projections(ids, shape, cue)?.lags)
    }

    /// Sorted lags with local fits. Unlisted lags use the pooled curve.
    pub fn calibrated_cue_lags(&self) -> Vec<usize> {
        self.lag_curves.lags().collect()
    }

    pub(super) fn map_scores(&self, projections: &mut CueProjections) {
        if let Some(curve) = self.cue_curve {
            for (score, &lag) in projections.scores.iter_mut().zip(&projections.lags) {
                *score = self.lag_curves.get(lag, curve).score(*score);
            }
        }
    }

    pub(super) fn map_matches(
        &self,
        matches: Option<CueProjections>,
        weight: CueWeight,
    ) -> CausalLmResult<Option<Vec<f32>>> {
        if weight == CueWeight::Off {
            return Ok(None);
        }
        let mut projections = matches.ok_or("missing cue projections")?;
        self.map_scores(&mut projections);
        weight.apply(&mut projections.scores);
        Ok(Some(projections.scores))
    }

    /// One score per prompt. Uncalibrated readers return the raw projection.
    pub fn cue_match_scores(
        &self,
        ids: &[usize],
        shape: [usize; 2],
        cue: usize,
    ) -> CausalLmResult<Vec<f32>> {
        let mut projections = self.cue_projections(ids, shape, cue)?;
        self.map_scores(&mut projections);
        Ok(projections.scores)
    }

    /// The actual cue factor before item margin and gain, for active
    /// cue-conditioned readers only. Does not change the reported match.
    pub fn cue_lift_weights(
        &self,
        ids: &[usize],
        shape: [usize; 2],
        cue: usize,
    ) -> CausalLmResult<Vec<f32>> {
        if !self.uses_cue_match() {
            return Err("cue lift weights require an active cue-conditioned lift".into());
        }
        let mut scores = self.cue_match_scores(ids, shape, cue)?;
        self.cue_weight.apply(&mut scores);
        for score in &mut scores {
            *score = self.effective_cue_weight(*score);
        }
        Ok(scores)
    }

    pub(super) fn effective_cue_weight(&self, score: f32) -> f32 {
        if let Some((kind, mix)) = self.cue_response {
            let c = f64::from(score);
            (c + f64::from(mix) * (kind.transform(c) - c)) as f32
        } else {
            score
        }
    }

    /// Validate the in-batch comparison budget before copying client tokens.
    pub fn cue_contrast_input_count(&self, shape: [usize; 2], cue: usize) -> CausalLmResult<usize> {
        if self.cue_swap.is_some() {
            return Err("cue swap requires explicit cue labels, not mined donors".into());
        }
        if !(2..=MAX_ROWS / 2).contains(&shape[0]) || cue == 0 {
            return Err("cue contrast needs 2..4096 prompts and a nonempty prefix".into());
        }
        self.blend.check_cue_contrast(shape, &self.pairs, cue)
    }

    fn contrast_rows(
        &self,
        ids: &[usize],
        shape: [usize; 2],
        cue: usize,
    ) -> CausalLmResult<(CueProjections, Vec<usize>)> {
        if ids.len() != self.cue_contrast_input_count(shape, cue)?
            || ids
                .chunks_exact(shape[1])
                .any(|row| !row[..cue].contains(&row[cue]))
        {
            return Err("expected one literal cue repeated in each strict prefix".into());
        }
        let batch = self
            .blend
            .cue_batch(ids, shape, &self.pairs, cue, CueScope::Prefix)?;
        let tokens = batch.negatives(ids, shape[1], cue)?;
        Ok((batch.projections, tokens))
    }

    /// One replacement cue ID per prompt, not row indices. Distinct tokens
    /// must denote distinct entities; use explicit labels for aliases.
    pub fn mine_cue_negatives(
        &self,
        ids: &[usize],
        shape: [usize; 2],
        cue: usize,
    ) -> CausalLmResult<Vec<usize>> {
        self.contrast_rows(ids, shape, cue)
            .map(|(_, tokens)| tokens)
    }

    /// Learn the same monotone curve from positive canonical-token rows and
    /// their mined, contextually re-encoded counterexamples. No item labels.
    pub fn calibrate_cue_contrast(
        &self,
        ids: &[usize],
        shape: [usize; 2],
        cue: usize,
    ) -> CausalLmResult<Self> {
        self.fit_cue_contrast(ids, shape, cue, FitScope::Pooled)
    }

    /// Fit a pooled curve and supported per-lag overrides from the same
    /// in-batch contrasts. Infer both positive and negative lags from Q.
    pub fn calibrate_lagged_cue_contrast(
        &self,
        ids: &[usize],
        shape: [usize; 2],
        cue: usize,
    ) -> CausalLmResult<Self> {
        self.fit_cue_contrast(ids, shape, cue, FitScope::Independent)
    }

    /// Mine in-batch contrasts, share the pooled slope and shrink each
    /// supported lag's intercept toward the pooled intercept.
    pub fn calibrate_shared_cue_contrast(
        &self,
        ids: &[usize],
        shape: [usize; 2],
        cue: usize,
    ) -> CausalLmResult<Self> {
        self.fit_cue_contrast(ids, shape, cue, FitScope::SharedSlope)
    }

    fn fit_cue_contrast(
        &self,
        ids: &[usize],
        shape: [usize; 2],
        cue: usize,
        scope: FitScope,
    ) -> CausalLmResult<Self> {
        let (projections, labels) = self.contrast_projections(ids, shape, cue)?;
        self.with_cue_curve(&projections, &labels, scope)
    }

    /// Inspect local support for the same re-encoded in-batch negatives as
    /// calibration. Does not fit a curve, change the reader or read item targets.
    pub fn cue_contrast_support(
        &self,
        ids: &[usize],
        shape: [usize; 2],
        cue: usize,
    ) -> CausalLmResult<QueryCueSupport> {
        let (projections, labels) = self.contrast_projections(ids, shape, cue)?;
        Ok(QueryCueSupport::analyze(&projections, &labels))
    }

    fn contrast_projections(
        &self,
        ids: &[usize],
        shape: [usize; 2],
        cue: usize,
    ) -> CausalLmResult<(CueProjections, Vec<usize>)> {
        if self.has_cue_calibration() || self.item_mass_gain != 0. {
            return Err("cue contrast requires an uncalibrated, unlifted readout".into());
        }
        let (mut projections, tokens) = self.contrast_rows(ids, shape, cue)?;
        let mut counter = ids.to_vec();
        for (row, token) in counter.chunks_exact_mut(shape[1]).zip(tokens) {
            row[cue] = token;
        }
        // A donor's original Q depends on its own context, not this one.
        let negative = self
            .blend
            .cue_batch(&counter, shape, &self.pairs, cue, CueScope::Prefix)?
            .projections;
        projections.scores.extend(negative.scores);
        projections.lags.extend(negative.lags);
        let mut labels = vec![0; 2 * shape[0]];
        labels[..shape[0]].fill(1);
        Ok((projections, labels))
    }

    /// Learn only from binary cue-presence labels. Fit the guarded lift on
    /// separate token targets afterwards, with match_cue set to true.
    pub fn calibrate_cue_match(
        &self,
        ids: &[usize],
        shape: [usize; 2],
        labels: &[usize],
        cue: usize,
    ) -> CausalLmResult<Self> {
        self.fit_cue_match(ids, shape, labels, cue, FitScope::Pooled)
    }

    /// Use binary presence labels, never gold positions or target items.
    /// Local curves need at least four examples of each class at a lag.
    pub fn calibrate_lagged_cue_match(
        &self,
        ids: &[usize],
        shape: [usize; 2],
        labels: &[usize],
        cue: usize,
    ) -> CausalLmResult<Self> {
        self.fit_cue_match(ids, shape, labels, cue, FitScope::Independent)
    }

    /// Learn lag intercepts from binary presence labels with the pooled
    /// slope fixed. Sparse, inverted and constant groups stay pooled.
    pub fn calibrate_shared_cue_match(
        &self,
        ids: &[usize],
        shape: [usize; 2],
        labels: &[usize],
        cue: usize,
    ) -> CausalLmResult<Self> {
        self.fit_cue_match(ids, shape, labels, cue, FitScope::SharedSlope)
    }

    fn fit_cue_match(
        &self,
        ids: &[usize],
        shape: [usize; 2],
        labels: &[usize],
        cue: usize,
        scope: FitScope,
    ) -> CausalLmResult<Self> {
        let projections = self.labeled_projections(ids, shape, labels, cue)?;
        self.with_cue_curve(&projections, labels, scope)
    }

    /// Fit a prompt-dependent field selector and pooled cue curve from
    /// binary presence labels, without answer IDs or gold field offsets.
    /// Requires an unrestricted two-block swap. Fit item mass separately.
    pub fn calibrate_cue_route(
        &self,
        ids: &[usize],
        shape: [usize; 2],
        labels: &[usize],
        cue: usize,
    ) -> CausalLmResult<Self> {
        self.calibrate_route(ids, shape, labels, cue, None)
    }

    /// Learn the route and pooled curve using only the supplied eligible fields.
    /// Offsets are strictly increasing, zero-based within each swapped record.
    /// This constrains evidence selection, not attention or the vocabulary head.
    pub fn calibrate_cue_route_fields(
        &self,
        ids: &[usize],
        shape: [usize; 2],
        labels: &[usize],
        cue: usize,
        fields: &[usize],
    ) -> CausalLmResult<Self> {
        self.calibrate_route(ids, shape, labels, cue, Some(fields))
    }

    fn calibrate_route(
        &self,
        ids: &[usize],
        shape: [usize; 2],
        labels: &[usize],
        cue: usize,
        fields: Option<&[usize]>,
    ) -> CausalLmResult<Self> {
        self.check_cue_labels(shape, labels, cue)?;
        let positives = labels.iter().filter(|&&y| y == 1).count();
        if positives.min(labels.len() - positives) < support::MIN_PER_CLASS {
            return Err("cue routing needs at least four examples of each class".into());
        }
        let (reader, projections) = self.fit_route(ids, shape, labels, cue, fields)?;
        reader.with_cue_curve(&projections, labels, FitScope::Pooled)
    }

    /// Inspect the local and pooled eligibility of binary cue-presence data.
    /// A valid but flat or reversed pool is reported, not fitted.
    pub fn cue_match_support(
        &self,
        ids: &[usize],
        shape: [usize; 2],
        labels: &[usize],
        cue: usize,
    ) -> CausalLmResult<QueryCueSupport> {
        let projections = self.labeled_projections(ids, shape, labels, cue)?;
        Ok(QueryCueSupport::analyze(&projections, labels))
    }

    fn labeled_projections(
        &self,
        ids: &[usize],
        shape: [usize; 2],
        labels: &[usize],
        cue: usize,
    ) -> CausalLmResult<CueProjections> {
        self.check_cue_labels(shape, labels, cue)?;
        self.cue_projections(ids, shape, cue)
    }

    fn check_cue_labels(
        &self,
        shape: [usize; 2],
        labels: &[usize],
        cue: usize,
    ) -> CausalLmResult<()> {
        if self.has_cue_calibration()
            || self.item_mass_gain != 0.
            || cue == 0
            || !(2..=MAX_ROWS).contains(&shape[0])
            || labels.len() != shape[0]
            || !labels.contains(&1)
            || !labels.contains(&0)
            || labels.iter().any(|&v| v > 1)
        {
            return Err("expected an uncalibrated reader, a prefix and 2..8192 binary labels including both classes".into());
        }
        Ok(())
    }

    fn with_cue_curve(
        &self,
        projections: &CueProjections,
        labels: &[usize],
        scope: FitScope,
    ) -> CausalLmResult<Self> {
        let pool = CueCurve::fit(&projections.scores, labels)?;
        let mut fitted = self.clone();
        fitted.cue_curve = Some(pool);
        fitted.lag_curves = match scope {
            FitScope::Pooled => LagCurves::default(),
            FitScope::Independent => LagCurves::fit(projections, labels, None)?,
            FitScope::SharedSlope => LagCurves::fit(projections, labels, Some(pool))?,
        };
        Ok(fitted)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn excess_is_zero_through_neutral_and_never_raises_the_score() {
        let mut values = [0., 0.25, 0.5, 0.5f32.next_up(), 0.75, 1.];
        let original = values;
        CueWeight::Match.apply(&mut values);
        assert_eq!(values, original);
        CueWeight::Excess.apply(&mut values);
        assert_eq!(values, [0., 0., 0., f32::EPSILON, 0.5, 1.]);
        assert!(values.iter().zip(original).all(|(&x, r)| x <= r));
    }

    #[test]
    fn smoothed_targets_are_finite_monotone_and_order_independent() -> CausalLmResult<()> {
        let curve = CueCurve::fit(&[1., 0.4, 1., 0.4, 0.4], &[1, 0, 1, 0, 0])?;
        let shuffled = CueCurve::fit(&[0.4, 0.4, 1., 1., 0.4], &[0, 0, 1, 1, 0])?;
        assert_eq!(curve.slope, shuffled.slope);
        assert_eq!(curve.intercept, shuffled.intercept);
        assert!((curve.score(1.) - 0.75).abs() < 1e-6);
        assert!((curve.score(0.4) - 0.2).abs() < 1e-6);
        assert_eq!(curve.score(0.), 0.);
        let scores: Vec<_> = (0..=1000).map(|i| curve.score(i as f32 / 1000.)).collect();
        assert!(scores.windows(2).all(|p| p[0] <= p[1]));
        Ok(())
    }

    #[test]
    fn reject_constant_and_inverted_matches_and_bound_the_slope() -> CausalLmResult<()> {
        assert!(CueCurve::fit(&[0.5, 0.5], &[0, 1]).is_err());
        assert!(CueCurve::fit(&[1., 0.], &[0, 1]).is_err());
        let curve = CueCurve::fit(&[0.5, 0.50001], &[0, 1])?;
        assert_eq!(curve.slope, MAX_SLOPE as f32);
        assert!(curve.score(0.5) < curve.score(0.50001));
        Ok(())
    }
}
