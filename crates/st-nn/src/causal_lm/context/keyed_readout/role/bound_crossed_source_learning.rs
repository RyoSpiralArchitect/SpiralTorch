//! Train the two observed-source gains across an actual ordered quartet.
use super::*;
use crate::causal_lm::sum::Sum;

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum CausalLmCrossedPlaneFit {
    Full,
    Factorized,
}
impl CausalLmCrossedPlaneFit {
    pub fn from_name(s: &str) -> CausalLmResult<Self> {
        match s {
            "full" => Ok(Self::Full),
            "factorized" => Ok(Self::Factorized),
            _ => Err("crossed plane fit must be full or factorized".into()),
        }
    }
}
#[derive(Debug, Serialize)]
pub struct CausalLmCrossedPlaneScore {
    pub artifact_id: String,
    pub gains: [f64; 2],
    pub full_nll: f64,
    pub membership_nll: f64,
    pub conditional_nll: f64,
    pub lanes: [CausalLmSourcePlaneScore; 4],
}
#[derive(Debug, Serialize)]
pub struct CausalLmCrossedPlaneReport {
    pub schema: &'static str,
    pub fit: CausalLmCrossedPlaneFit,
    pub max_distance: f64,
    pub trial_distance: f64,
    /// Stored f32 plane offsets, before adding them to the normalized row.
    pub lane_shift_distances: [f64; 4],
    /// Mean ascent of full, membership, and conditional logp in (common,routed).
    pub credit: [[f64; 2]; 3],
    pub direction: [f64; 2],
    pub status: CausalLmPairedRoleCommonStatus,
    pub before: CausalLmCrossedPlaneScore,
    pub trial: Option<CausalLmCrossedPlaneScore>,
}
pub struct CausalLmCrossedPlaneUpdate {
    pub report: CausalLmCrossedPlaneReport,
    pub artifact: Option<NativeCausalLmBoundRoleArtifact>,
}

fn pass(
    a: &NativeCausalLmBoundRoleArtifact,
    cases: [&NativeCausalLmPreparedBoundRoleContinuation; 4],
    ids: [usize; 2],
    differentiate: bool,
) -> CausalLmResult<(CausalLmCrossedPlaneScore, [[f64; 2]; 3])> {
    let mut sums = [Sum::default(); 3];
    let mut grad = [[Sum::default(); 2]; 3];
    let mut lanes = Vec::with_capacity(4);
    for c in cases {
        let o = c.source_plane_pass(
            a,
            &ids,
            None,
            if differentiate {
                Gradients::All
            } else {
                Gradients::None
            },
        )?;
        for (s, v) in sums.iter_mut().zip([
            o.score.full_nll,
            o.score.membership_nll,
            o.score.conditional_nll,
        ]) {
            s.add(v);
        }
        for (row, g) in grad.iter_mut().zip(o.gradients) {
            for (g0, x) in row.iter_mut().zip(g) {
                g0.add(x);
            }
        }
        lanes.push(o.score);
    }
    let [full_nll, membership_nll, conditional_nll] = sums.map(|x| x.mean(4));
    let lanes: [_; 4] = lanes
        .try_into()
        .map_err(|_| "missing source-plane quartet lane")?;
    Ok((
        CausalLmCrossedPlaneScore {
            artifact_id: a.artifact_id().into(),
            gains: lanes[0].gains,
            full_nll,
            membership_nll,
            conditional_nll,
            lanes,
        },
        grad.map(|row| row.map(|g| g.mean(4))),
    ))
}
fn shift_distance(
    a: StoredSourcePlane,
    b: StoredSourcePlane,
    v: &NativeCausalLmBoundRoleReadout,
) -> CausalLmResult<f64> {
    Ok(match (a.displacement(v)?, b.displacement(v)?) {
        (Some(x), Some(y)) => role_step_distance(&x, &y),
        (Some(x), None) | (None, Some(x)) => norm(x.into_iter().map(f64::from)),
        (None, None) => 0.,
    })
}
impl NativeCausalLmBoundRoleArtifact {
    /// Fit only the two gains; neither the residual role matrix nor the base is changed.
    /// Both fits are checked against *actual full CE*. Factorized credit is not
    /// presented as steepest descent on a new scalar loss.
    pub fn propose_crossed_source_plane_step(
        &self,
        cases: [&NativeCausalLmPreparedBoundRoleContinuation; 4],
        ab_positive: &[usize],
        fit: CausalLmCrossedPlaneFit,
        max_distance: f64,
    ) -> CausalLmResult<CausalLmCrossedPlaneUpdate> {
        use CausalLmPairedRoleCommonStatus::*;
        validate_role_step_radius(max_distance)?;
        let plane = self.payload.source_plane.ok_or("missing source plane")?;
        if plane.policy != CausalLmSourcePlanePolicy::Joint {
            return Err("crossed source-plane fitting requires the joint inference policy".into());
        }
        let ids = self.crossed_source_ids(cases, ab_positive)?;
        let (before, credit) = pass(self, cases, ids, true)?;
        let direction = match fit {
            CausalLmCrossedPlaneFit::Full => credit[0],
            CausalLmCrossedPlaneFit::Factorized => [credit[1][0], credit[2][1]],
        };
        let len = norm(direction.into_iter());
        let mut report = CausalLmCrossedPlaneReport {
            schema: "spiraltorch.crossed_source_plane_step.v1",
            fit,
            max_distance,
            trial_distance: 0.,
            lane_shift_distances: [0.; 4],
            credit,
            direction,
            status: NoActiveGradient,
            before,
            trial: None,
        };
        let mut artifact = None;
        if len > 0. {
            let start = plane.gain_bits.map(f32::from_bits);
            let end = bounded_plane_step(&start, &direction, len, max_distance);
            report.trial_distance = role_step_distance(&start, &end);
            report.status = RoundedToOrigin;
            if start != end {
                let candidate = self.with_plane_gains(end)?;
                let next = candidate
                    .payload
                    .source_plane
                    .ok_or("missing trial plane")?;
                for (d, c) in report.lane_shift_distances.iter_mut().zip(cases) {
                    *d = shift_distance(plane, next, c.point(1)?.0)?;
                }
                let (after, _) = pass(&candidate, cases, ids, false)?;
                report.status = if after.full_nll < report.before.full_nll {
                    Accepted
                } else if after.full_nll > report.before.full_nll {
                    WouldRegress
                } else {
                    NoMeasuredGain
                };
                report.trial = Some(after);
                if report.status == Accepted {
                    artifact = Some(candidate);
                }
            }
        }
        Ok(CausalLmCrossedPlaneUpdate { report, artifact })
    }
}
