//! Train a role at the same release scales used during cached generation.
use super::super::{
    common_bank::{guarded_common_direction, CommonStepOptions},
    common_direction::{search, MAX_SEARCH_STEPS},
    paired_step::validate_role_step_radius,
};
use super::release_calibration::calibrated_direction;
use super::*;

/// Each row supplies the teacher-forced next token on the first and second
/// branches. Equal tokens are context, not contrast targets. Scoring always
/// precedes appending that row's IDs.
#[derive(Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct CausalLmBoundRoleReleasePlan {
    pub target_pairs: Vec<[usize; 2]>,
    pub role_release: CausalLmBoundRoleRelease,
    pub max_distance: f64,
}

impl CausalLmBoundRoleReleasePlan {
    pub const MAX_STEPS: usize = 32;
    pub const MAX_JSON_BYTES: usize = 4096;
    /// Upper bound on retained prefix snapshots, not frozen weights or scratch.
    pub const MAX_SNAPSHOT_VALUES: usize = 16 << 20;

    pub fn from_json(json: &[u8]) -> CausalLmResult<Self> {
        if json.len() > Self::MAX_JSON_BYTES {
            return Err("bound role release training plan exceeds byte budget".into());
        }
        Ok(serde_json::from_slice(json)?)
    }
}

#[derive(Debug, Serialize)]
pub struct CausalLmBoundRoleReleaseObservation {
    /// One-based generation decision, including skipped identical-token rows.
    pub decision: usize,
    pub role_scale: f64,
    pub evaluated_tokens: [usize; 2],
}

#[derive(Debug, Serialize)]
pub struct CausalLmBoundRoleReleaseReport {
    pub schema: &'static str,
    pub origin_artifact_id: String,
    pub candidate_artifact_id: Option<String>,
    pub planned_decisions: usize,
    pub role_release: CausalLmBoundRoleRelease,
    /// In the same order as `step.checks`.
    pub observations: Vec<CausalLmBoundRoleReleaseObservation>,
    pub step: CausalLmPairedRoleCommonStep,
}

pub struct CausalLmBoundRoleReleaseUpdate {
    pub report: CausalLmBoundRoleReleaseReport,
    /// Present only if the actual rounded parameters passed every guard.
    pub artifact: Option<NativeCausalLmBoundRoleArtifact>,
}

#[derive(Clone, Copy)]
pub(super) enum ReleaseMode {
    Train,
    Calibrate,
    Guard,
}

#[derive(Clone, Copy)]
pub(super) struct ReleaseTrace<'a> {
    pub(super) targets: &'a [[usize; 2]],
    pub(super) role_release: CausalLmBoundRoleRelease,
    pub(super) mode: ReleaseMode,
}

pub(super) struct ReleaseCapacity {
    count: usize,
    last: usize,
    pub(super) snapshot_values: usize,
}

pub(super) struct PreparedReleaseCase {
    pub(super) mode: ReleaseMode,
    pub(super) planned_decisions: usize,
    pub(super) role_release: CausalLmBoundRoleRelease,
    pub(super) observed: Vec<Observation>,
}

pub(super) struct Observation {
    views: [NativeCausalLmBoundRoleReadout; 2],
    targets: [usize; 2],
    scale: f32,
    completed: usize,
}

impl Observation {
    pub(super) fn summary(&self) -> CausalLmBoundRoleReleaseObservation {
        CausalLmBoundRoleReleaseObservation {
            decision: self.completed + 1,
            role_scale: f64::from(self.scale),
            evaluated_tokens: self.views.each_ref().map(|v| v.token_count()),
        }
    }

    fn logits(
        &self,
        shared: &[f32],
        mixed: &[BoundRoleMix; 2],
        gain: f32,
        site: CausalLmRoleSite,
        scratch: &mut BoundRoleProjectionScratch,
    ) -> CausalLmResult<[[f64; 2]; 2]> {
        let mut logits = [[0.; 2]; 2];
        for lane in 0..2 {
            let (_, scores) = mixed[lane].at_decision(self.completed).project_at(
                &self.views[lane],
                shared,
                gain,
                site,
                Some(self.scale),
                scratch,
            )?;
            logits[lane] =
                [self.targets[lane], self.targets[1 - lane]].map(|id| f64::from(scores.data()[id]));
        }
        Ok(logits)
    }

    fn training_observation(
        &self,
        shared: &[f32],
        mixed: &[BoundRoleMix; 2],
        gain: f32,
        site: CausalLmRoleSite,
        scratch: &mut BoundRoleProjectionScratch,
        gradients: &mut Vec<Vec<f64>>,
    ) -> CausalLmResult<[[f64; 2]; 2]> {
        let mut logits = [[0.; 2]; 2];
        let scale = f64::from(self.scale);
        for lane in 0..2 {
            let readout = self.views[lane].layout().0;
            let projected = mixed[lane].at_decision(self.completed).project_at(
                &self.views[lane],
                shared,
                gain,
                site,
                Some(self.scale),
                scratch,
            )?;
            let (scores, grad) = readout.paired_projected_margin_lane(
                projected,
                [self.targets[lane], self.targets[1 - lane]],
                gain,
                site,
            )?;
            logits[lane] = scores;
            gradients.push(
                scratch
                    .features_for(&self.views[lane])
                    .iter()
                    .flat_map(|&f| grad.iter().map(move |&g| f64::from(f) * g * scale))
                    .collect(),
            );
        }
        Ok(logits)
    }
}

pub(super) fn snapshot_bound(
    view: &NativeCausalLmBoundRoleReadout,
    last: usize,
) -> CausalLmResult<usize> {
    let (r, binding) = view.layout();
    let end = r
        .token_count()
        .checked_add(last)
        .ok_or("role release prefix length overflow")?;
    if last != 0 {
        r.model.cached_query_count(end, 1, r.kv_limit)?;
    }
    Ok(r.model.context_cache_values(end, r.kv_limit)? + r.width() + binding.axes.len() + 1)
}

impl ReleaseTrace<'_> {
    pub(super) fn admit(
        self,
        artifact: &NativeCausalLmBoundRoleArtifact,
        views: [&NativeCausalLmBoundRoleReadout; 2],
    ) -> CausalLmResult<ReleaseCapacity> {
        let n = self.targets.len();
        if !(1..=CausalLmBoundRoleReleasePlan::MAX_STEPS).contains(&n) {
            return Err("bound role release training needs 1..=32 planned decisions".into());
        }
        self.role_release.validate(n)?;
        if self
            .targets
            .iter()
            .flatten()
            .any(|&id| id >= artifact.payload.runtime.vocabulary)
        {
            return Err("bound role release training target outside the vocabulary".into());
        }
        let count = self.targets.iter().filter(|ids| ids[0] != ids[1]).count();
        let last = self
            .targets
            .iter()
            .rposition(|ids| ids[0] != ids[1])
            .ok_or("bound role release training needs at least one contrast")?;
        for view in views {
            artifact.validate_origin(view)?;
        }
        views[0]
            .layout()
            .0
            .matched_role_scales(views[1].layout().0)?;
        let snapshot_values = snapshot_bound(views[0], last)?
            .checked_add(snapshot_bound(views[1], last)?)
            .and_then(|n| n.checked_mul(count))
            .filter(|&n| n <= CausalLmBoundRoleReleasePlan::MAX_SNAPSHOT_VALUES)
            .ok_or("bound role release training exceeds retained prefix budget")?;
        Ok(ReleaseCapacity {
            count,
            last,
            snapshot_values,
        })
    }

    pub(super) fn prepare(
        self,
        views: [&NativeCausalLmBoundRoleReadout; 2],
        cap: ReleaseCapacity,
    ) -> CausalLmResult<PreparedReleaseCase> {
        let mut views = views.map(Clone::clone);
        let mut observed = Vec::with_capacity(cap.count);
        for (i, &targets) in self.targets[..=cap.last].iter().enumerate() {
            if targets[0] != targets[1] {
                observed.push(Observation {
                    views: views.clone(),
                    targets,
                    scale: self.role_release.scale(i),
                    completed: i,
                });
            }
            if i < cap.last {
                views = [
                    views[0].with_suffix(&targets[..1])?,
                    views[1].with_suffix(&targets[1..])?,
                ];
            }
        }
        Ok(PreparedReleaseCase {
            mode: self.mode,
            planned_decisions: self.targets.len(),
            role_release: self.role_release,
            observed,
        })
    }
}

impl PreparedReleaseCase {
    fn mix(
        &self,
        artifact: &NativeCausalLmBoundRoleArtifact,
        matrix: &[f32],
    ) -> CausalLmResult<[BoundRoleMix; 2]> {
        let [a, b] = &self.observed[0].views;
        Ok([
            artifact.mixed_role(a, matrix)?,
            artifact.mixed_role(b, matrix)?,
        ])
    }
}

struct Witness<'a> {
    case: usize,
    obs: &'a Observation,
    before: [[f64; 2]; 2],
}

pub(super) struct PreparedReleaseUpdate {
    pub(super) step: CausalLmPairedRoleCommonStep,
    pub(super) artifact: Option<NativeCausalLmBoundRoleArtifact>,
    pub(super) calibration: Option<CausalLmBoundRoleReleaseCalibrationReport>,
}

pub(super) fn propose_prepared(
    artifact: &NativeCausalLmBoundRoleArtifact,
    cases: &[PreparedReleaseCase],
    max_distance: f64,
    calibration_min_cosine: Option<f64>,
) -> CausalLmResult<PreparedReleaseUpdate> {
    validate_role_step_radius(max_distance)?;
    for case in cases {
        // Every snapshot of a branch retains the original runtime and binding.
        for view in &case.observed[0].views {
            artifact.validate_readout(view)?;
        }
    }
    let gain = f32::from_bits(artifact.payload.gain_bits);
    let site = artifact.payload.site;
    let shared = &artifact.shared;
    let total = cases.iter().map(|c| c.observed.len()).sum();
    let mut witnesses = Vec::with_capacity(total);
    let mut checks = Vec::with_capacity(total);
    let mut gradients = Vec::with_capacity(2 * total);
    let mut calibration_gradients = Vec::new();
    let mut scratch = BoundRoleProjectionScratch::default();
    for (i, case) in cases.iter().enumerate() {
        let mixed = case.mix(artifact, &artifact.role)?;
        for obs in &case.observed {
            let before = match (obs.scale == 0., case.mode) {
                (true, _) | (_, ReleaseMode::Guard) => {
                    obs.logits(shared, &mixed, gain, site, &mut scratch)?
                }
                (_, ReleaseMode::Train) => obs.training_observation(
                    shared,
                    &mixed,
                    gain,
                    site,
                    &mut scratch,
                    &mut gradients,
                )?,
                (_, ReleaseMode::Calibrate) => obs.training_observation(
                    shared,
                    &mixed,
                    gain,
                    site,
                    &mut scratch,
                    &mut calibration_gradients,
                )?,
            };
            checks.push(CausalLmPairedRoleBankCheck {
                pair_index: checks.len(),
                tokens: obs.targets,
                before_logits: before,
                trial_logits: None,
                margin_gains: None,
            });
            witnesses.push(Witness {
                case: i,
                obs,
                before,
            });
        }
    }
    let (direction, calibration) = if let Some(floor) = calibration_min_cosine {
        let (direction, report) = calibrated_direction(gradients, calibration_gradients, floor)?;
        (direction, Some(report))
    } else {
        (search(gradients, MAX_SEARCH_STEPS)?, None)
    };
    let mut mixed_trials = vec![None; cases.len()];
    let mut step = guarded_common_direction(
        &artifact.role,
        CommonStepOptions {
            schema: "spiraltorch.paired_bound_role_common_step.v1",
            gain,
            site,
            max_distance,
        },
        direction,
        checks,
        |i, matrix| {
            let Witness { case, obs, before } = witnesses[i];
            if obs.scale == 0. {
                return Ok(before);
            }
            let mixed = match &mut mixed_trials[case] {
                Some(mixed) => mixed,
                empty => empty.insert(cases[case].mix(artifact, matrix)?),
            };
            obs.logits(shared, mixed, gain, site, &mut scratch)
        },
    )?;
    let artifact = finish_candidate(artifact, cases, &witnesses, &mut step)?;
    Ok(PreparedReleaseUpdate {
        step,
        artifact,
        calibration,
    })
}

fn finish_candidate(
    artifact: &NativeCausalLmBoundRoleArtifact,
    cases: &[PreparedReleaseCase],
    witnesses: &[Witness<'_>],
    step: &mut CausalLmPairedRoleCommonStep,
) -> CausalLmResult<Option<NativeCausalLmBoundRoleArtifact>> {
    use CausalLmPairedRoleCommonStatus::*;
    if step.status != Accepted {
        return Ok(None);
    }
    if !witnesses.iter().zip(&step.checks).any(|(w, c)| {
        matches!(cases[w.case].mode, ReleaseMode::Train)
            && c.margin_gains.is_some_and(|gs| gs.iter().any(|&g| g > 0.))
    }) {
        step.status = NoMeasuredGain;
        step.next_role.clone_from(&artifact.role);
        return Ok(None);
    }
    Ok(Some(artifact.replace_role(&step.next_role)?))
}

impl NativeCausalLmBoundRoleArtifact {
    /// Propose a role-only move guarded on two teacher-forced branches.
    /// Targets are scored before appending and do not change the frozen observations.
    pub fn propose_release_step(
        &self,
        first: &NativeCausalLmBoundRoleReadout,
        second: &NativeCausalLmBoundRoleReadout,
        plan: &CausalLmBoundRoleReleasePlan,
    ) -> CausalLmResult<CausalLmBoundRoleReleaseUpdate> {
        validate_role_step_radius(plan.max_distance)?;
        let trace = ReleaseTrace {
            targets: &plan.target_pairs,
            role_release: plan.role_release,
            mode: ReleaseMode::Train,
        };
        let views = [first, second];
        let cases = [trace.prepare(views, trace.admit(self, views)?)?];
        let PreparedReleaseUpdate { step, artifact, .. } =
            propose_prepared(self, &cases, plan.max_distance, None)?;
        Ok(CausalLmBoundRoleReleaseUpdate {
            report: CausalLmBoundRoleReleaseReport {
                schema: "spiraltorch.bound_role_release_training.v1",
                origin_artifact_id: self.artifact_id().to_owned(),
                candidate_artifact_id: artifact.as_ref().map(|a| a.artifact_id().to_owned()),
                planned_decisions: plan.target_pairs.len(),
                role_release: plan.role_release,
                observations: cases[0].observed.iter().map(Observation::summary).collect(),
                step,
            },
            artifact,
        })
    }
}
