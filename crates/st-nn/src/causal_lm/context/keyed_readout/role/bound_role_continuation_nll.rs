//! Propose bounded role updates using the evaluation path's full-vocabulary NLL.
use super::super::super::margin::rounded_step;
use super::super::{
    common_bank::{direction_refusal, role_step_distance},
    common_direction::{search, MAX_SEARCH_STEPS},
    paired_step::{margin_change, validate_role_step_radius},
};
use super::*;
use crate::causal_lm::CausalLmBoundRoleObjective;
use st_tensor::classification::RivalCrossEntropy;

#[derive(Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct CausalLmBoundRoleNllCase {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub role_release: Option<CausalLmBoundRoleRelease>,
    #[serde(default)]
    pub guard_only: bool,
    /// Protect every declared target/foil margin in this case in addition to its mean NLL.
    #[serde(default)]
    pub protect_foils: bool,
}

#[derive(Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct CausalLmBoundRoleNllPlan {
    pub cases: Vec<CausalLmBoundRoleNllCase>,
    pub max_distance: f64,
}

impl CausalLmBoundRoleNllPlan {
    pub const MAX_CASES: usize = 8;
    pub const MAX_DECISIONS: usize = 64;
    pub const MAX_JSON_BYTES: usize = 4096;
    pub const MAX_COMPETITION_BYTES: usize = 256;

    pub fn competition_from_json(json: &[u8]) -> CausalLmResult<RivalCrossEntropy> {
        if json.len() > Self::MAX_COMPETITION_BYTES {
            return Err("bound role rival recipe exceeds byte budget".into());
        }
        let recipe: RivalCrossEntropy = serde_json::from_slice(json)?;
        recipe.validate(usize::MAX)?;
        Ok(recipe)
    }

    pub fn from_json(json: &[u8]) -> CausalLmResult<Self> {
        if json.len() > Self::MAX_JSON_BYTES {
            return Err("bound role NLL plan exceeds byte budget".into());
        }
        Ok(serde_json::from_slice(json)?)
    }

    pub fn admit_case_count(&self, n: usize) -> CausalLmResult<()> {
        if !(1..=Self::MAX_CASES).contains(&n) || n != self.cases.len() {
            return Err("bound role NLL needs 1..=8 continuations matching its plan".into());
        }
        if self.cases.iter().all(|c| c.guard_only) {
            return Err("bound role NLL needs at least one training case".into());
        }
        validate_role_step_radius(self.max_distance)
    }
}

#[derive(Debug, Serialize)]
pub struct CausalLmBoundRoleNllCheck {
    pub guard_only: bool,
    pub protect_foils: bool,
    pub before: CausalLmBoundRoleContinuationReport,
    pub trial: Option<CausalLmBoundRoleContinuationReport>,
    /// Before minus trial mean NLL, positive for a measured improvement.
    pub nll_gain: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub objective_gain: Option<f64>,
    /// Worst trial-minus-before change across all declared foil margins, if any.
    pub min_foil_gain: Option<f64>,
}

#[derive(Debug, Serialize)]
pub struct CausalLmBoundRoleNllReport {
    pub schema: &'static str,
    pub site: CausalLmRoleSite,
    pub origin_artifact_id: String,
    pub candidate_artifact_id: Option<String>,
    pub max_distance: f64,
    pub trial_distance: f64,
    pub status: CausalLmPairedRoleCommonStatus,
    pub active_training_cases: usize,
    pub search_steps: usize,
    pub min_direction_cosine: Option<f64>,
    pub checks: Vec<CausalLmBoundRoleNllCheck>,
}

pub struct CausalLmBoundRoleNllUpdate {
    pub report: CausalLmBoundRoleNllReport,
    pub artifact: Option<NativeCausalLmBoundRoleArtifact>,
}

fn minimum_foil_gain(
    before: &CausalLmBoundRoleContinuationReport,
    after: &CausalLmBoundRoleContinuationReport,
) -> Option<f64> {
    before
        .steps
        .iter()
        .zip(&after.steps)
        .filter_map(|(a, b)| {
            Some(margin_change(
                [a.target_logit, a.foil.as_ref()?.logit],
                [b.target_logit, b.foil.as_ref()?.logit],
            ))
        })
        .reduce(f64::min)
}

impl NativeCausalLmBoundRoleArtifact {
    /// Propose one role-only common ascent step for mean log-probability.
    /// Each training continuation supplies one direction. Guard-only cases
    /// never differentiate. No case's rounded mean NLL may rise, all opted-in
    /// foil margins must be nondecreasing, and a training case must improve.
    pub fn propose_continuation_nll_step(
        &self,
        continuations: &[&NativeCausalLmPreparedBoundRoleContinuation],
        plan: &CausalLmBoundRoleNllPlan,
    ) -> CausalLmResult<CausalLmBoundRoleNllUpdate> {
        self.propose_continuation_nll_with_competition(continuations, plan, None)
    }

    /// Keep every ordinary NLL and opted-in foil guard. For a rival recipe,
    /// also require nonregression of each training objective and a strict
    /// objective improvement on at least one training case. Guard-only cases
    /// never contribute a direction. No rivals are stored in the artifact.
    pub fn propose_continuation_nll_with_competition(
        &self,
        continuations: &[&NativeCausalLmPreparedBoundRoleContinuation],
        plan: &CausalLmBoundRoleNllPlan,
        competition: Option<RivalCrossEntropy>,
    ) -> CausalLmResult<CausalLmBoundRoleNllUpdate> {
        self.propose_continuation_nll_with_objective(
            continuations,
            plan,
            competition.map(CausalLmBoundRoleObjective::Rival),
        )
    }

    /// A component changes the direction, never the full-NLL or foil admission guards.
    pub fn propose_continuation_nll_with_objective(
        &self,
        continuations: &[&NativeCausalLmPreparedBoundRoleContinuation],
        plan: &CausalLmBoundRoleNllPlan,
        recipe: Option<CausalLmBoundRoleObjective>,
    ) -> CausalLmResult<CausalLmBoundRoleNllUpdate> {
        use CausalLmPairedRoleCommonStatus::*;
        plan.admit_case_count(continuations.len())?;
        if let Some(value) = recipe {
            value.validate(self.payload.runtime.vocabulary)?;
        }
        let mut count = 0usize;
        for (&sample, options) in continuations.iter().zip(&plan.cases) {
            count = count
                .checked_add(sample.target_count())
                .filter(|&n| n <= CausalLmBoundRoleNllPlan::MAX_DECISIONS)
                .ok_or("bound role NLL exceeds its total decision budget")?;
            sample.admit_score(self, options.role_release, options.protect_foils)?;
        }
        let mut checks = Vec::with_capacity(continuations.len());
        let mut gradients = Vec::with_capacity(continuations.len());
        for (&sample, options) in continuations.iter().zip(&plan.cases) {
            let pass =
                sample.score_pass(self, options.role_release, !options.guard_only, recipe)?;
            if let Some(g) = pass.mean_logp_gradient {
                gradients.push(g);
            }
            checks.push(CausalLmBoundRoleNllCheck {
                guard_only: options.guard_only,
                protect_foils: options.protect_foils,
                before: pass.report,
                trial: None,
                nll_gain: None,
                objective_gain: None,
                min_foil_gain: None,
            });
        }
        let direction = search(gradients, MAX_SEARCH_STEPS)?;
        let mut update = CausalLmBoundRoleNllUpdate {
            report: CausalLmBoundRoleNllReport {
                schema: if matches!(recipe, Some(CausalLmBoundRoleObjective::BoundPair { .. })) {
                    "spiraltorch.bound_role_continuation_pair_step.v1"
                } else if recipe.is_some() {
                    "spiraltorch.bound_role_continuation_rival_step.v1"
                } else {
                    "spiraltorch.bound_role_continuation_nll_step.v1"
                },
                site: self.payload.site,
                origin_artifact_id: self.artifact_id().to_owned(),
                candidate_artifact_id: None,
                max_distance: plan.max_distance,
                trial_distance: 0.,
                status: DirectionUnresolved,
                active_training_cases: direction.active_lanes,
                search_steps: direction.steps,
                min_direction_cosine: direction.ray.as_ref().ok().map(|r| r.min_cosine),
                checks,
            },
            artifact: None,
        };
        let ray = match direction.ray {
            Ok(ray) => ray,
            Err(refusal) => {
                update.report.status = direction_refusal(refusal);
                return Ok(update);
            }
        };
        let role = rounded_step(
            &self.role,
            &ray.vector,
            ray.length,
            plan.max_distance,
            plan.max_distance,
        );
        if role == self.role {
            update.report.status = RoundedToOrigin;
            return Ok(update);
        }
        let candidate = self.replace_role(&role)?;
        let report = &mut update.report;
        report.trial_distance = role_step_distance(&self.role, &role);
        let (mut regressed, mut improved) = (false, false);
        let mut objective_improved = recipe.is_none();
        for ((&sample, options), check) in continuations
            .iter()
            .zip(&plan.cases)
            .zip(&mut report.checks)
        {
            let trial = sample.score_with_objective(&candidate, options.role_release, recipe)?;
            let gain = check.before.mean_nll - trial.mean_nll;
            if let Some((before, after)) = check
                .before
                .mean_objective_nll
                .zip(trial.mean_objective_nll)
            {
                let delta = before - after;
                regressed |= !options.guard_only && delta < 0.;
                objective_improved |= !options.guard_only && delta > 0.;
                check.objective_gain = Some(delta);
            }
            let foil_gain = minimum_foil_gain(&check.before, &trial);
            regressed |= gain < 0. || (options.protect_foils && foil_gain.is_some_and(|x| x < 0.));
            improved |= !options.guard_only && gain > 0.;
            check.nll_gain = Some(gain);
            check.min_foil_gain = foil_gain;
            check.trial = Some(trial);
        }
        report.status = if regressed {
            WouldRegress
        } else if improved && objective_improved {
            Accepted
        } else {
            NoMeasuredGain
        };
        if report.status == Accepted {
            report.candidate_artifact_id = Some(candidate.artifact_id().to_owned());
            update.artifact = Some(candidate);
        }
        Ok(update)
    }
}
