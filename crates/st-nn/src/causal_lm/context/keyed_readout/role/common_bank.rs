//! Propose from every active margin, then score the actual stored displacement.
use super::super::margin::{norm, rounded_step};
use super::common_direction::{search, DirectionRefusal, Search, MAX_SEARCH_STEPS};
use super::paired_bank::validate_role_bank;
use super::paired_step::validate_role_step_radius;
use super::*;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum CausalLmPairedRoleCommonStatus {
    Accepted,
    NoActiveGradient,
    HullNearOrigin,
    DirectionUnresolved,
    RoundedToOrigin,
    WouldRegress,
    NoMeasuredGain,
}

#[derive(Debug, Serialize)]
pub struct CausalLmPairedRoleCommonStep {
    pub schema: &'static str,
    pub site: CausalLmRoleSite,
    pub gain: f64,
    pub max_distance: f64,
    pub status: CausalLmPairedRoleCommonStatus,
    pub active_lanes: usize,
    pub search_steps: usize,
    /// Worst cosine of the certified continuous ray with the nonzero margin gradients.
    pub min_direction_cosine: Option<f64>,
    pub trial_distance: f64,
    /// Each pair is always listed, even on refusal before a trial.
    pub checks: Vec<CausalLmPairedRoleBankCheck>,
    /// On refusal, the original role, unchanged.
    pub next_role: Vec<f32>,
}

pub(super) struct CommonStepOptions {
    pub schema: &'static str,
    pub gain: f32,
    pub site: CausalLmRoleSite,
    pub max_distance: f64,
}

pub(super) fn direction_refusal(refusal: DirectionRefusal) -> CausalLmPairedRoleCommonStatus {
    use CausalLmPairedRoleCommonStatus::*;
    match refusal {
        DirectionRefusal::NoActiveGradient => NoActiveGradient,
        DirectionRefusal::HullNearOrigin => HullNearOrigin,
        DirectionRefusal::DirectionUnresolved => DirectionUnresolved,
    }
}

pub(super) fn measure_common_trial(
    candidate: &[f32],
    checks: &mut [CausalLmPairedRoleBankCheck],
    trial: &mut impl FnMut(usize, &[f32]) -> CausalLmResult<[[f64; 2]; 2]>,
) -> CausalLmResult<CausalLmPairedRoleCommonStatus> {
    use CausalLmPairedRoleCommonStatus::*;
    let (mut regressed, mut improved) = (false, false);
    for (i, check) in checks.iter_mut().enumerate() {
        let gains = check.observe_trial(trial(i, candidate)?);
        regressed |= gains.iter().any(|&g| g < 0.);
        improved |= gains.iter().any(|&g| g > 0.);
    }
    Ok(match (regressed, improved) {
        (true, _) => WouldRegress,
        (false, false) => NoMeasuredGain,
        (false, true) => Accepted,
    })
}

pub(super) fn role_step_distance(origin: &[f32], candidate: &[f32]) -> f64 {
    norm(
        candidate
            .iter()
            .zip(origin)
            .map(|(&a, &b)| f64::from(a) - f64::from(b)),
    )
}

/// Use all nonzero lane gradients, rather than a primary pair, to propose one
/// radius-bounded role-only update. Neither model nor prepared prefix changes.
/// A finite trial is accepted only if no supplied margin falls and at least one
/// improves. A refused or unresolved ray does not rule out better nonlinear steps.
pub fn propose_paired_role_common_step(
    pairs: &[CausalLmRoleBankPair<'_>],
    shared: &[f32],
    role: &[f32],
    gain: f32,
    site: CausalLmRoleSite,
    max_distance: f64,
) -> CausalLmResult<CausalLmPairedRoleCommonStep> {
    validate_role_step_radius(max_distance)?;
    validate_role_bank(pairs, 0)?;
    let mut checks = Vec::with_capacity(pairs.len());
    let mut gradients = Vec::with_capacity(2 * pairs.len());
    for (pair_index, pair) in pairs.iter().enumerate() {
        let [(a, first), (b, second)] = pair.lanes();
        let (x, g) = a.paired_margin_lane(shared, role, first, gain, site)?;
        let (y, h) = b.paired_margin_lane(shared, role, second, gain, site)?;
        gradients.extend([g, h]);
        checks.push(CausalLmPairedRoleBankCheck {
            pair_index,
            tokens: pair.tokens,
            before_logits: [x, y],
            trial_logits: None,
            margin_gains: None,
        });
    }
    guarded_common_step(
        role,
        CommonStepOptions {
            schema: "spiraltorch.paired_role_common_step.v1",
            gain,
            site,
            max_distance,
        },
        gradients,
        checks,
        |i, candidate| pairs[i].logits(shared, candidate, gain, site),
    )
}

pub(super) fn guarded_common_step(
    role: &[f32],
    options: CommonStepOptions,
    gradients: Vec<Vec<f64>>,
    checks: Vec<CausalLmPairedRoleBankCheck>,
    trial: impl FnMut(usize, &[f32]) -> CausalLmResult<[[f64; 2]; 2]>,
) -> CausalLmResult<CausalLmPairedRoleCommonStep> {
    let direction = search(gradients, MAX_SEARCH_STEPS)?;
    guarded_common_direction(role, options, direction, checks, trial)
}

pub(super) fn guarded_common_direction(
    role: &[f32],
    options: CommonStepOptions,
    direction: Search,
    checks: Vec<CausalLmPairedRoleBankCheck>,
    mut trial: impl FnMut(usize, &[f32]) -> CausalLmResult<[[f64; 2]; 2]>,
) -> CausalLmResult<CausalLmPairedRoleCommonStep> {
    use CausalLmPairedRoleCommonStatus::*;
    let CommonStepOptions {
        schema,
        gain,
        site,
        max_distance,
    } = options;
    let mut report = CausalLmPairedRoleCommonStep {
        schema,
        site,
        gain: f64::from(gain),
        max_distance,
        status: DirectionUnresolved,
        active_lanes: direction.active_lanes,
        search_steps: direction.steps,
        min_direction_cosine: direction.ray.as_ref().ok().map(|ray| ray.min_cosine),
        trial_distance: 0.,
        checks,
        next_role: role.to_vec(),
    };
    let ray = match direction.ray {
        Ok(ray) => ray,
        Err(refusal) => {
            report.status = direction_refusal(refusal);
            return Ok(report);
        }
    };
    let candidate = rounded_step(role, &ray.vector, ray.length, max_distance, max_distance);
    if candidate == role {
        report.status = RoundedToOrigin;
        return Ok(report);
    }
    report.status = measure_common_trial(&candidate, &mut report.checks, &mut trial)?;
    report.trial_distance = role_step_distance(role, &candidate);
    if report.status == Accepted {
        report.next_role = candidate;
    }
    Ok(report)
}
