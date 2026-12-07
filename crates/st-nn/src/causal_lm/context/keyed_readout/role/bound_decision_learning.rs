//! Train only the landmark rows at one chosen next-token decision.
use super::super::super::margin::{norm, rounded_step};
use super::super::common_bank::role_step_distance;
use super::super::paired_step::validate_role_step_radius;
use super::continuation::raw_score;
use super::*;

#[derive(Debug, Serialize)]
pub struct CausalLmDecisionLandmarkScore {
    pub preparation_id: String,
    pub artifact_id: String,
    pub decision: usize,
    pub evaluated_tokens: usize,
    pub target: usize,
    pub greedy: usize,
    pub rank: usize,
    pub nll: f64,
    pub target_logit: f64,
    pub foil_logit: Option<f64>,
    pub role_scale: f64,
    pub active: bool,
    pub weights: Vec<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub centered_coordinates: Option<Vec<f64>>,
}

#[derive(Debug, Serialize)]
pub struct CausalLmDecisionLandmarkReport {
    pub schema: &'static str,
    pub status: CausalLmPairedRoleCommonStatus,
    pub max_distance: f64,
    pub trial_distance: f64,
    pub gradient_l2: f64,
    pub before: CausalLmDecisionLandmarkScore,
    pub trial: Option<CausalLmDecisionLandmarkScore>,
}
pub struct CausalLmDecisionLandmarkUpdate {
    pub report: CausalLmDecisionLandmarkReport,
    pub artifact: Option<NativeCausalLmBoundRoleArtifact>,
}

impl NativeCausalLmBoundRoleArtifact {
    /// Fit directions to prefix states immediately *before* the nominated prediction.
    /// No target ID, future state, or vocabulary row is part of the dictionary.
    pub fn with_decision_landmarks(
        &self,
        cases: &[&NativeCausalLmPreparedBoundRoleContinuation],
        plan: CausalLmDecisionLandmarkPlan,
    ) -> CausalLmResult<Self> {
        if self.landmarks.is_some() || self.payload.site != CausalLmRoleSite::Normalized {
            return Err("need a normalized artifact without decision landmarks".into());
        }
        if !(2..=CausalLmDecisionLandmarkPlan::MAX_LANDMARKS).contains(&cases.len()) {
            return Err("need 2..=8 landmark continuations".into());
        }
        let mut rows = Vec::with_capacity(cases.len());
        for case in cases {
            let (origin, site, _) = case.point(plan.decision)?;
            self.validate_origin(origin)?;
            self.validate_readout(site)?;
            rows.push(site.layout().0.last.data());
        }
        let mut p = self.payload.clone();
        p.decision_landmarks = Some(StoredLandmarks::fit(&rows, plan)?);
        p.schema = p.schema().to_owned();
        Self::admit(p)
    }

    /// Change application only; all stored weights, centering and landmark axes survive.
    pub fn with_decision_landmark_policy(
        &self,
        basis: CausalLmDecisionBasis,
        scope: CausalLmDecisionScope,
    ) -> CausalLmResult<Self> {
        let mut p = self.payload.clone();
        let l = p
            .decision_landmarks
            .as_mut()
            .ok_or("missing decision landmarks")?;
        l.basis = basis;
        l.scope = scope;
        Self::admit(p)
    }
    pub fn without_decision_landmarks(&self) -> CausalLmResult<Self> {
        let mut p = self.payload.clone();
        p.decision_landmarks
            .take()
            .ok_or("missing decision landmarks")?;
        p.schema = p.schema().to_owned();
        Self::admit(p)
    }
}

impl CausalLmDecisionBasis {
    pub fn from_name(s: &str) -> CausalLmResult<Self> {
        match s {
            "angular" => Ok(Self::Angular),
            "uniform" => Ok(Self::Uniform),
            _ => Err("landmark basis must be angular or uniform".into()),
        }
    }
}
impl CausalLmDecisionScope {
    pub fn from_name(s: &str) -> CausalLmResult<Self> {
        match s {
            "selected" => Ok(Self::Selected),
            "all" => Ok(Self::All),
            "muted" => Ok(Self::Muted),
            _ => Err("landmark scope must be selected, all or muted".into()),
        }
    }
}

impl NativeCausalLmPreparedBoundRoleContinuation {
    /// Raw whole vocabulary, including the same release and companion application as generation.
    /// Later teacher targets do not participate in this prediction.
    pub fn decision_logits(
        &self,
        a: &NativeCausalLmBoundRoleArtifact,
        decision: usize,
        release: Option<CausalLmBoundRoleRelease>,
    ) -> CausalLmResult<Vec<f32>> {
        Ok(self
            .decision_logit_tensor(a, decision, release)?
            .data()
            .to_vec())
    }

    pub(super) fn decision_logit_tensor(
        &self,
        a: &NativeCausalLmBoundRoleArtifact,
        decision: usize,
        release: Option<CausalLmBoundRoleRelease>,
    ) -> CausalLmResult<Tensor> {
        let (origin, v, _) = self.point(decision)?;
        if let Some(r) = release {
            r.validate(NativeCausalLmBoundRoleGenerator::MAX_NEW_TOKENS)?;
        }
        let cue = a.generation_cue(origin)?;
        let (_, z) = cue.mixed.at_decision(decision - 1).project_at(
            v,
            &cue.shared,
            cue.gain,
            cue.site,
            release.map(|r| r.scale(decision - 1)),
            &mut BoundRoleProjectionScratch::default(),
        )?;
        if z.data().iter().any(|x| !x.is_finite()) {
            return Err("nonfinite decision logits".into());
        }
        Ok(z)
    }

    fn landmark_pass(
        &self,
        a: &NativeCausalLmBoundRoleArtifact,
        decision: usize,
        release: Option<CausalLmBoundRoleRelease>,
        gradient: bool,
    ) -> CausalLmResult<(CausalLmDecisionLandmarkScore, Vec<f64>)> {
        let (_, v, t) = self.point(decision)?;
        let row = self.decision_logits(a, decision, release)?;
        let score = raw_score(&row, t.token_id);
        let keyed = v.layout().0;
        let scale = release.map_or(1., |r| r.scale(decision - 1));
        let weights = a
            .landmarks
            .as_ref()
            .map(|l| l.weights(keyed.last.data()))
            .transpose()?
            .unwrap_or_default();
        let active = scale != 0. && a.landmarks.as_ref().is_some_and(|l| l.active(decision - 1));
        let grad = if gradient && active {
            let h = keyed.head_pullback(&score.logp_seed(&row, t.token_id)?)?;
            weights
                .iter()
                .flat_map(|&w| {
                    h.data()
                        .iter()
                        .map(move |&x| f64::from(scale) * f64::from(w) * f64::from(x))
                })
                .collect()
        } else {
            Vec::new()
        };
        Ok((
            CausalLmDecisionLandmarkScore {
                preparation_id: self.preparation_id().to_owned(),
                artifact_id: a.id.clone(),
                decision,
                evaluated_tokens: v.token_count(),
                target: t.token_id,
                greedy: score.top,
                rank: score.rank,
                nll: score.nll,
                target_logit: f64::from(row[t.token_id]),
                foil_logit: t.foil_id.map(|i| f64::from(row[i])),
                role_scale: f64::from(scale),
                active,
                weights: weights.into_iter().map(f64::from).collect(),
                centered_coordinates: a
                    .landmarks
                    .as_ref()
                    .filter(|b| b.centered.is_some())
                    .map(|b| {
                        b.contrast_features(keyed.last.data())
                            .map(|v| v.into_iter().map(f64::from).collect())
                    })
                    .transpose()?,
            },
            grad,
        ))
    }
    pub fn score_decision(
        &self,
        a: &NativeCausalLmBoundRoleArtifact,
        decision: usize,
        release: Option<CausalLmBoundRoleRelease>,
    ) -> CausalLmResult<CausalLmDecisionLandmarkScore> {
        Ok(self.landmark_pass(a, decision, release, false)?.0)
    }
    #[cfg(test)]
    pub(in crate::causal_lm) fn test_landmark_direction(
        &self,
        a: &NativeCausalLmBoundRoleArtifact,
        decision: usize,
        release: Option<CausalLmBoundRoleRelease>,
    ) -> Vec<f64> {
        self.landmark_pass(a, decision, release, true).unwrap().1
    }
    /// One clipped full-vocabulary CE step on the dictionary values, never on
    /// earlier role matrices, the anchors, or GPT-2. Test the rounded candidate once.
    pub fn propose_decision_landmark_step(
        &self,
        a: &NativeCausalLmBoundRoleArtifact,
        decision: usize,
        release: Option<CausalLmBoundRoleRelease>,
        max_distance: f64,
    ) -> CausalLmResult<CausalLmDecisionLandmarkUpdate> {
        use CausalLmPairedRoleCommonStatus::*;
        validate_role_step_radius(max_distance)?;
        let bank = a.landmarks.as_ref().ok_or("missing decision landmarks")?;
        if bank.centered.is_some() {
            return Err("the common landmark rows are frozen; use a centered pair step".into());
        }
        if decision != bank.decision {
            return Err("landmark training must use its fitted decision".into());
        }
        let (before, grad) = self.landmark_pass(a, decision, release, true)?;
        if grad.iter().any(|x| !x.is_finite()) {
            return Err("nonfinite landmark gradient".into());
        }
        let length = norm(grad.iter().copied());
        let mut report = CausalLmDecisionLandmarkReport {
            schema: "spiraltorch.decision_landmark_step.v1",
            before,
            trial: None,
            status: NoActiveGradient,
            max_distance,
            trial_distance: 0.,
            gradient_l2: length,
        };
        let mut artifact = None;
        if length > 0. {
            let base = bank
                .row_bits
                .iter()
                .copied()
                .map(f32::from_bits)
                .collect::<Vec<_>>();
            let step = rounded_step(&base, &grad, length, max_distance, max_distance);
            report.trial_distance = role_step_distance(&base, &step);
            if step == base {
                report.status = RoundedToOrigin;
            } else {
                let mut p = a.payload.clone();
                p.decision_landmarks
                    .as_mut()
                    .ok_or("missing decision landmarks")?
                    .row_bits = step.iter().map(|x| x.to_bits()).collect();
                let candidate = NativeCausalLmBoundRoleArtifact::admit(p)?;
                let trial = self.score_decision(&candidate, decision, release)?;
                report.status = if trial.nll < report.before.nll {
                    Accepted
                } else if trial.nll > report.before.nll {
                    WouldRegress
                } else {
                    NoMeasuredGain
                };
                report.trial = Some(trial);
                if report.status == Accepted {
                    artifact = Some(candidate);
                }
            }
        }
        Ok(CausalLmDecisionLandmarkUpdate { report, artifact })
    }
}
