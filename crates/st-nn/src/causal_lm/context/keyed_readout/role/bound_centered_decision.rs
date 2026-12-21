//! Reciprocal training separates a shared next-token shift from contextual retrieval.
use super::super::super::margin::{nll_sum_gain, norm, rounded_step};
use super::super::common_bank::role_step_distance;
use super::super::paired_step::validate_role_step_radius;
use super::continuation::raw_score;
use super::*;

#[path = "bound_centered_loss.rs"]
mod centered_loss;

#[derive(Debug, Serialize)]
pub struct CausalLmCenteredPairScore {
    pub preparation_ids: [String; 2],
    pub artifact_id: String,
    pub decision: usize,
    pub targets: [usize; 2],
    pub role_scale: f64,
    pub coordinates: [Vec<f64>; 2],
    pub nll: [f64; 2],
    pub mean_nll: f64,
    pub margins: [f64; 2],
    pub reciprocal_margin: f64,
    pub reciprocal_nll: f64,
    pub mix: f64,
    pub objective: f64,
}
#[derive(Debug, Serialize)]
pub struct CausalLmCenteredPairReport {
    pub schema: &'static str,
    pub status: CausalLmPairedRoleCommonStatus,
    pub centered: bool,
    pub max_distance: f64,
    pub trial_distance: f64,
    pub gradient_l2: f64,
    pub before: CausalLmCenteredPairScore,
    pub trial: Option<CausalLmCenteredPairScore>,
}
pub struct CausalLmCenteredPairUpdate {
    pub report: CausalLmCenteredPairReport,
    pub artifact: Option<NativeCausalLmBoundRoleArtifact>,
}

impl NativeCausalLmBoundRoleArtifact {
    /// Seal the existing identical uniform rows. New contrast coefficients start at zero.
    pub fn with_centered_decision_residual(&self) -> CausalLmResult<Self> {
        let mut p = self.payload.clone();
        p.decision_landmarks
            .as_mut()
            .ok_or("need a uniform decision artifact")?
            .install_centered()?;
        p.schema = p.schema().to_owned();
        Self::admit(p)
    }
    pub fn with_centered_decision_policy(
        &self,
        policy: CausalLmCenteredDecisionPolicy,
    ) -> CausalLmResult<Self> {
        let mut p = self.payload.clone();
        p.decision_landmarks
            .as_mut()
            .and_then(|l| l.centered.as_mut())
            .ok_or("missing centered decision residual")?
            .policy = policy;
        Self::admit(p)
    }
    pub fn without_centered_decision_residual(&self) -> CausalLmResult<Self> {
        let mut p = self.payload.clone();
        p.decision_landmarks
            .as_mut()
            .and_then(|l| l.centered.take())
            .ok_or("missing centered decision residual")?;
        p.schema = p.schema().to_owned();
        Self::admit(p)
    }
}

impl NativeCausalLmPreparedBoundRoleContinuation {
    fn centered_pair_pass(
        &self,
        other: &Self,
        a: &NativeCausalLmBoundRoleArtifact,
        decision: usize,
        release: Option<CausalLmBoundRoleRelease>,
        mix: f64,
        gradient: bool,
    ) -> CausalLmResult<(CausalLmCenteredPairScore, Vec<f64>)> {
        if !(0.0..=1.).contains(&mix) {
            return Err("reciprocal mix must be finite in [0,1]".into());
        }
        let bank = a.landmarks.as_ref().ok_or("missing decision dictionary")?;
        let [(o0, v0, t0), (o1, v1, t1)] = [self.point(decision)?, other.point(decision)?];
        let width = v0.width();
        if decision != bank.decision
            || bank.scope != CausalLmDecisionScope::Selected
            || bank.basis != CausalLmDecisionBasis::Uniform
            || !bank
                .row_bits
                .chunks_exact(width)
                .all(|row| row == &bank.row_bits[..width])
        {
            return Err("need the fitted decision of a selected tied uniform bank".into());
        }
        if o0.token_count() != o1.token_count()
            || o0.bound_token_ids() != o1.bound_token_ids()
            || t0.token_id == t1.token_id
            || t0.foil_id != Some(t1.token_id)
            || t1.foil_id != Some(t0.token_id)
        {
            return Err(
                "need equal-length origins, the same bound IDs and reciprocal target/foil labels"
                    .into(),
            );
        }
        // Both calls validate the artifact against the actual runtime and original cue.
        let rows = [
            self.decision_logits(a, decision, release)?,
            other.decision_logits(a, decision, release)?,
        ];
        let ids = [t0.token_id, t1.token_id];
        let sites = [v0.layout().0, v1.layout().0];
        let scale = f64::from(release.map_or(1., |r| r.scale(decision - 1)));
        let coords = |i: usize| {
            if bank.centered.is_some() {
                bank.contrast_features(sites[i].last.data())
            } else {
                bank.weights(sites[i].last.data())
            }
        };
        let features = [coords(0)?, coords(1)?];
        let k = features[0].len();
        let scores = [raw_score(&rows[0], ids[0]), raw_score(&rows[1], ids[1])];
        let nll = [scores[0].nll, scores[1].nll];
        let mean_nll = (nll[0] + nll[1]) * 0.5;
        let pair = centered_loss::reciprocal_loss([&rows[0], &rows[1]], ids);
        let objective = (1. - mix) * mean_nll + mix * pair.nll;
        let mut grad = Vec::new();
        if gradient
            && scale != 0.
            && !bank
                .centered
                .as_ref()
                .is_some_and(|c| c.policy == CausalLmCenteredDecisionPolicy::Muted)
        {
            grad.resize(k * width, 0.);
            if mix < 1. {
                for i in 0..2 {
                    let h = sites[i].head_pullback(&scores[i].logp_seed(&rows[i], ids[i])?)?;
                    for (dest, &w) in grad.chunks_exact_mut(width).zip(&features[i]) {
                        let s = 0.5 * scale * (1. - mix) * f64::from(w);
                        for (v, &x) in dest.iter_mut().zip(h.data()) {
                            *v += s * f64::from(x);
                        }
                    }
                }
            }
            if mix > 0. {
                // Factor BEFORE accumulation. Any shared shift cancels exactly; it
                // cannot acquire a spurious reciprocal gradient from rounding.
                let [wa, wb] = sites[0].output_weight_rows(ids)?;
                for (j, dest) in grad.chunks_exact_mut(width).enumerate() {
                    let s = 0.5
                        * scale
                        * mix
                        * pair.negative_slope
                        * (f64::from(features[0][j]) - f64::from(features[1][j]));
                    for ((v, &x), &y) in dest.iter_mut().zip(wa).zip(wb) {
                        *v += s * (f64::from(x) - f64::from(y));
                    }
                }
            }
        }
        let score = CausalLmCenteredPairScore {
            preparation_ids: [
                self.preparation_id().to_owned(),
                other.preparation_id().to_owned(),
            ],
            artifact_id: a.id.clone(),
            decision,
            targets: ids,
            role_scale: scale,
            coordinates: features.map(|f| f.into_iter().map(f64::from).collect()),
            nll,
            mean_nll,
            margins: pair.margins,
            reciprocal_margin: pair.margin,
            reciprocal_nll: pair.nll,
            mix,
            objective,
        };
        Ok((score, grad))
    }
    pub fn score_centered_decision_pair(
        &self,
        other: &Self,
        a: &NativeCausalLmBoundRoleArtifact,
        decision: usize,
        release: Option<CausalLmBoundRoleRelease>,
        mix: f64,
    ) -> CausalLmResult<CausalLmCenteredPairScore> {
        Ok(self
            .centered_pair_pass(other, a, decision, release, mix, false)?
            .0)
    }
    #[cfg(test)]
    pub(in crate::causal_lm) fn test_centered_pair_direction(
        &self,
        other: &Self,
        a: &NativeCausalLmBoundRoleArtifact,
        decision: usize,
        release: Option<CausalLmBoundRoleRelease>,
        mix: f64,
    ) -> Vec<f64> {
        self.centered_pair_pass(other, a, decision, release, mix, true)
            .unwrap()
            .1
    }
    /// V8 updates tied uniform rows; v9 updates only its K-1 Helmert rows.
    /// A rounded candidate must improve the mixed objective without increasing mean CE.
    pub fn propose_centered_decision_pair(
        &self,
        other: &Self,
        a: &NativeCausalLmBoundRoleArtifact,
        decision: usize,
        release: Option<CausalLmBoundRoleRelease>,
        mix: f64,
        max_distance: f64,
    ) -> CausalLmResult<CausalLmCenteredPairUpdate> {
        use CausalLmPairedRoleCommonStatus::*;
        validate_role_step_radius(max_distance)?;
        let (before, grad) = self.centered_pair_pass(other, a, decision, release, mix, true)?;
        if grad.iter().any(|x| !x.is_finite()) {
            return Err("nonfinite reciprocal gradient".into());
        }
        let length = norm(grad.iter().copied());
        let bank = a.landmarks.as_ref().ok_or("missing decision dictionary")?;
        let mut report = CausalLmCenteredPairReport {
            schema: "spiraltorch.centered_decision_pair.v1",
            status: NoActiveGradient,
            centered: bank.centered.is_some(),
            max_distance,
            trial_distance: 0.,
            gradient_l2: length,
            before,
            trial: None,
        };
        let mut artifact = None;
        if length > 0. {
            let raw = bank
                .centered
                .as_ref()
                .map_or(&bank.row_bits, |c| &c.coefficient_bits);
            let base = raw.iter().copied().map(f32::from_bits).collect::<Vec<_>>();
            let step = rounded_step(&base, &grad, length, max_distance, max_distance);
            report.trial_distance = role_step_distance(&base, &step);
            if step == base {
                report.status = RoundedToOrigin;
            } else {
                let mut p = a.payload.clone();
                let bank = p
                    .decision_landmarks
                    .as_mut()
                    .ok_or("missing decision dictionary")?;
                let dst = if let Some(c) = bank.centered.as_mut() {
                    &mut c.coefficient_bits
                } else {
                    &mut bank.row_bits
                };
                *dst = step.into_iter().map(f32::to_bits).collect();
                let candidate = NativeCausalLmBoundRoleArtifact::admit(p)?;
                let trial =
                    self.score_centered_decision_pair(other, &candidate, decision, release, mix)?;
                report.status = if trial.mean_nll > report.before.mean_nll
                    || nll_sum_gain(report.before.nll.into_iter().zip(trial.nll)) < 0.
                    || trial.objective > report.before.objective
                {
                    WouldRegress
                } else if trial.objective < report.before.objective {
                    centered_loss::confirm_gain(
                        report.before.nll,
                        trial.nll,
                        [report.before.reciprocal_nll, trial.reciprocal_nll],
                        mix,
                    )
                } else {
                    NoMeasuredGain
                };
                report.trial = Some(trial);
                if report.status == Accepted {
                    artifact = Some(candidate);
                }
            }
        }
        Ok(CausalLmCenteredPairUpdate { report, artifact })
    }
}
