//! Reusable teacher-forced supports for one rounded update across cases.
use super::release_learning::{
    propose_prepared, PreparedReleaseCase, PreparedReleaseUpdate, ReleaseMode, ReleaseTrace,
};
use super::*;

#[derive(Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct CausalLmBoundRoleReleaseBankCase {
    pub target_pairs: Vec<[usize; 2]>,
    pub role_release: CausalLmBoundRoleRelease,
    /// Observe and protect these margins without differentiating them.
    #[serde(default)]
    pub guard_only: bool,
    /// Allow this case to influence a turn, but not to supply the required training gain.
    #[serde(default, skip_serializing_if = "is_false")]
    pub calibrate: bool,
}

#[derive(Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct CausalLmBoundRoleReleaseBankPlan {
    pub cases: Vec<CausalLmBoundRoleReleaseBankCase>,
    /// Required only with at least one calibration case, and strictly in (0, 1).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub calibration_min_cosine: Option<f64>,
}

fn is_false(value: &bool) -> bool {
    !*value
}

impl CausalLmBoundRoleReleaseBankPlan {
    pub const MAX_CASES: usize = 8;
    pub const MAX_DECISIONS: usize = 64;
    pub const MAX_JSON_BYTES: usize = 8192;

    pub fn from_json(json: &[u8]) -> CausalLmResult<Self> {
        if json.len() > Self::MAX_JSON_BYTES {
            return Err("bound role release bank plan exceeds byte budget".into());
        }
        Ok(serde_json::from_slice(json)?)
    }

    pub fn admit_case_count(&self, n: usize) -> CausalLmResult<()> {
        if !(1..=Self::MAX_CASES).contains(&n) || self.cases.len() != n {
            return Err(
                "bound role release bank needs 1..=8 readout pairs matching its plan".into(),
            );
        }
        if self.cases.iter().any(|c| c.guard_only && c.calibrate) {
            return Err("release calibration and guard_only are mutually exclusive".into());
        }
        if self.cases.iter().all(|c| c.guard_only || c.calibrate) {
            return Err("bound role release bank needs a training case".into());
        }
        let calibrate = self.cases.iter().any(|c| c.calibrate);
        match (calibrate, self.calibration_min_cosine) {
            (true, Some(floor)) if 0. < floor && floor < 1. => {}
            (false, None) => {}
            (true, _) => {
                return Err(
                    "release calibration needs a cosine floor strictly between zero and one".into(),
                )
            }
            (false, Some(_)) => {
                return Err("release calibration floor needs a calibration case".into())
            }
        }
        self.cases.iter().try_fold(0usize, |total, c| {
            total
                .checked_add(c.target_pairs.len())
                .filter(|&n| n <= Self::MAX_DECISIONS)
                .ok_or("bound role release bank exceeds planned decision budget")
        })?;
        Ok(())
    }
}

#[derive(Debug, Serialize)]
pub struct CausalLmBoundRoleReleaseBankCaseReport {
    pub guard_only: bool,
    #[serde(skip_serializing_if = "is_false")]
    pub calibrate: bool,
    pub planned_decisions: usize,
    pub role_release: CausalLmBoundRoleRelease,
}

#[derive(Debug, Serialize)]
pub struct CausalLmBoundRoleReleaseBankObservation {
    pub case_index: usize,
    #[serde(flatten)]
    pub observation: CausalLmBoundRoleReleaseObservation,
}

#[derive(Debug, Serialize)]
pub struct CausalLmBoundRoleReleaseBankReport {
    pub schema: &'static str,
    pub origin_artifact_id: String,
    pub candidate_artifact_id: Option<String>,
    pub retained_snapshot_bound_values: usize,
    pub cases: Vec<CausalLmBoundRoleReleaseBankCaseReport>,
    /// One entry per check, ordered by case then by one-based decision.
    pub observations: Vec<CausalLmBoundRoleReleaseBankObservation>,
    pub step: CausalLmPairedRoleCommonStep,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub calibration: Option<CausalLmBoundRoleReleaseCalibrationReport>,
}

pub struct CausalLmBoundRoleReleaseBankUpdate {
    pub report: CausalLmBoundRoleReleaseBankReport,
    pub artifact: Option<NativeCausalLmBoundRoleArtifact>,
}

/// The readout snapshots and schedules only. No role parameters or gradients
/// are baked in, so a new proposal need not append the teacher-forced IDs again.
pub struct NativeCausalLmPreparedBoundRoleReleaseBank {
    cases: Vec<PreparedReleaseCase>,
    retained_snapshot_bound_values: usize,
    calibration_min_cosine: Option<f64>,
}

impl NativeCausalLmBoundRoleArtifact {
    /// Admit all cases and the total retained prefix budget before any cache append.
    /// Pairs may have different selectors from the artifact's allowed routes,
    /// but the two branches within each pair must agree on their selector.
    pub fn prepare_release_bank(
        &self,
        views: &[[&NativeCausalLmBoundRoleReadout; 2]],
        plan: &CausalLmBoundRoleReleaseBankPlan,
    ) -> CausalLmResult<NativeCausalLmPreparedBoundRoleReleaseBank> {
        plan.admit_case_count(views.len())?;
        let mut snapshot_values = 0usize;
        let mut admitted = Vec::with_capacity(views.len());
        for (&views, cfg) in views.iter().zip(&plan.cases) {
            let trace = ReleaseTrace {
                targets: &cfg.target_pairs,
                role_release: cfg.role_release,
                mode: if cfg.calibrate {
                    ReleaseMode::Calibrate
                } else if cfg.guard_only {
                    ReleaseMode::Guard
                } else {
                    ReleaseMode::Train
                },
            };
            let cap = trace.admit(self, views)?;
            snapshot_values = snapshot_values
                .checked_add(cap.snapshot_values)
                .filter(|&n| n <= CausalLmBoundRoleReleasePlan::MAX_SNAPSHOT_VALUES)
                .ok_or("bound role release bank exceeds retained prefix budget")?;
            admitted.push((trace, views, cap));
        }
        Ok(NativeCausalLmPreparedBoundRoleReleaseBank {
            cases: admitted
                .into_iter()
                .map(|(trace, views, cap)| trace.prepare(views, cap))
                .collect::<CausalLmResult<Vec<_>>>()?,
            retained_snapshot_bound_values: snapshot_values,
            calibration_min_cosine: plan.calibration_min_cosine,
        })
    }
}

impl NativeCausalLmPreparedBoundRoleReleaseBank {
    pub fn case_count(&self) -> usize {
        self.cases.len()
    }

    /// Score the actual rounded matrix on all cases. Training provides the
    /// direction and required strict gain. Explicit calibration can turn it;
    /// guard-only cases do not influence direction search, even after a veto.
    pub fn propose(
        &self,
        artifact: &NativeCausalLmBoundRoleArtifact,
        max_distance: f64,
    ) -> CausalLmResult<CausalLmBoundRoleReleaseBankUpdate> {
        let PreparedReleaseUpdate {
            step,
            artifact: candidate,
            calibration,
        } = propose_prepared(
            artifact,
            &self.cases,
            max_distance,
            self.calibration_min_cosine,
        )?;
        Ok(CausalLmBoundRoleReleaseBankUpdate {
            report: CausalLmBoundRoleReleaseBankReport {
                schema: if calibration.is_some() {
                    "spiraltorch.bound_role_release_bank.v2"
                } else {
                    "spiraltorch.bound_role_release_bank.v1"
                },
                origin_artifact_id: artifact.artifact_id().to_owned(),
                candidate_artifact_id: candidate.as_ref().map(|a| a.artifact_id().to_owned()),
                retained_snapshot_bound_values: self.retained_snapshot_bound_values,
                cases: self
                    .cases
                    .iter()
                    .map(|c| CausalLmBoundRoleReleaseBankCaseReport {
                        guard_only: matches!(c.mode, ReleaseMode::Guard),
                        calibrate: matches!(c.mode, ReleaseMode::Calibrate),
                        planned_decisions: c.planned_decisions,
                        role_release: c.role_release,
                    })
                    .collect(),
                observations: self
                    .cases
                    .iter()
                    .enumerate()
                    .flat_map(|(case_index, c)| {
                        c.observed
                            .iter()
                            .map(move |obs| CausalLmBoundRoleReleaseBankObservation {
                                case_index,
                                observation: obs.summary(),
                            })
                    })
                    .collect(),
                step,
                calibration,
            },
            artifact: candidate,
        })
    }
}
