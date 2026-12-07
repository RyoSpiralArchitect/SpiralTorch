//! One scalar shared across heterogeneous stored rays. The unit of weighting
//! is a parent, not a logit, a vocabulary or the number of labels it submits.
use super::*;

#[derive(Debug, Serialize)]
pub struct CausalLmSourceRadiusMember {
    pub parent_id: String,
    pub trial_id: String,
    pub deployed_id: String,
    pub preparation_ids: Vec<String>,
    pub before_nll: f64,
    pub trial_nll: f64,
    pub derivative_at_one: f64,
    pub derivative_at_proposal: f64,
}

#[derive(Debug, Serialize)]
pub struct CausalLmSourceRadiusCohortReport {
    pub schema: &'static str,
    pub max_scale: f64,
    pub l2: f64,
    pub proposed_scale: f64,
    pub deployed_scale: f64,
    pub before_nll: f64,
    pub trial_nll: f64,
    pub mean_nll_gain: f64,
    pub trial_penalty: f64,
    /// Includes the penalty derivative. Per-member derivatives exclude it.
    pub derivative_at_one: f64,
    pub derivative_at_proposal: f64,
    pub status: CausalLmPairedRoleCommonStatus,
    pub members: Vec<CausalLmSourceRadiusMember>,
}

pub struct CausalLmSourceRadiusCohortUpdate {
    pub report: CausalLmSourceRadiusCohortReport,
    /// All members in input order or none. Never mix old and new radii.
    pub artifacts: Option<Vec<NativeCausalLmBoundRoleArtifact>>,
}

fn decision(
    changed: bool,
    slope: f64,
    veto: bool,
    gain: f64,
    penalty: f64,
) -> CausalLmPairedRoleCommonStatus {
    use CausalLmPairedRoleCommonStatus::*;
    if !changed {
        if slope == 0. {
            NoActiveGradient
        } else {
            RoundedToOrigin
        }
    } else if veto || gain < penalty {
        WouldRegress
    } else if gain > penalty {
        Accepted
    } else {
        NoMeasuredGain
    }
}
impl NativeCausalLmBoundRoleArtifact {
    pub const MAX_SOURCE_RADIUS_GROUPS: usize = 32;
    /// Fit one nonnegative multiplier across distinct joint parent artifacts.
    /// The same preparation can supervise different parents; repeated IDs in
    /// a single parent are rejected. No votes are weighted by vocabulary size.
    /// A regression on *any* reprojected parent vetoes the whole transaction.
    pub fn fit_source_radius_cohort(
        groups: &[(&Self, &[&NativeCausalLmPreparedBoundRoleContinuation])],
        max_scale: f64,
        l2: f64,
    ) -> CausalLmResult<CausalLmSourceRadiusCohortUpdate> {
        if !(1..=Self::MAX_SOURCE_RADIUS_GROUPS).contains(&groups.len())
            || !(1. ..=64.).contains(&max_scale)
            || !l2.is_finite()
            || l2 < 0.
            || !(l2 * max_scale * max_scale).is_finite()
        {
            return Err("invalid radius cohort size, maximum scale [1,64] or L2 penalty".into());
        }
        let mut parents = HashSet::new();
        let mut cells = 0usize;
        for &(a, cases) in groups {
            if !parents.insert(a.artifact_id())
                || !(1..=Self::MAX_SOURCE_RADIUS_CASES).contains(&cases.len())
            {
                return Err("radius cohort needs distinct parents with 1..=128 cases each".into());
            }
            let g = a.source_plane_gains().ok_or("missing source ray")?;
            if g == [0.; 2] {
                return Err("cannot fit a radius without a nonzero source direction".into());
            }
            a.with_source_plane_scale(max_scale)?;
            let mut seen = HashSet::new();
            for c in cases {
                let (v, _, t) = c.point(1)?;
                if c.target_count() != 1 || t.foil_id.is_some() || !seen.insert(c.preparation_id())
                {
                    return Err(
                        "source radius fitting requires distinct single targets without foils"
                            .into(),
                    );
                }
                cells = cells
                    .checked_add(v.layout().0.model.config.vocabulary)
                    .filter(|&n| n <= Self::MAX_SOURCE_RADIUS_LOGITS)
                    .ok_or("source radius logit budget exceeded")?;
            }
        }
        let mut curves = Vec::with_capacity(groups.len());
        let mut before_group = Vec::with_capacity(groups.len());
        for &(a, cases) in groups {
            let zero = a.with_source_plane_scale(0.)?;
            let mut rows = Vec::with_capacity(cases.len());
            let mut loss = Sum::default();
            for c in cases {
                let t = c.point(1)?.2.token_id;
                let z0 = c.decision_logit_tensor(&zero, 1, None)?;
                let z1 = c.decision_logit_tensor(a, 1, None)?;
                loss.add(raw_score(z1.data(), t).nll);
                rows.push(Chord::new(z0.data(), z1.data(), t));
            }
            before_group.push(loss.mean(cases.len() as u64));
            curves.push(rows);
        }
        let n = groups.len() as u64;
        let (r, d1, dr) = solve_by(max_scale, l2, |r| {
            let mut g = Sum::default();
            for rows in &curves {
                g.add(mean_slope(rows, r));
            }
            g.mean(n)
        });
        let mut trials = Vec::with_capacity(groups.len());
        let mut members = Vec::with_capacity(groups.len());
        let (mut base, mut after, mut gain) = (Sum::default(), Sum::default(), Sum::default());
        let (mut any_changed, mut veto) = (false, false);
        for ((&(a, cases), rows), before) in groups.iter().zip(&curves).zip(before_group) {
            let trial = a.with_source_plane_scale(r)?;
            let changed = trial.artifact_id() != a.artifact_id();
            let actual = if changed {
                let mut loss = Sum::default();
                for c in cases {
                    let z = c.decision_logit_tensor(&trial, 1, None)?;
                    loss.add(raw_score(z.data(), c.point(1)?.2.token_id).nll);
                }
                loss.mean(cases.len() as u64)
            } else {
                before
            };
            any_changed |= changed;
            veto |= actual > before;
            base.add(before);
            after.add(actual);
            gain.add(before - actual);
            members.push(CausalLmSourceRadiusMember {
                parent_id: a.artifact_id().into(),
                trial_id: trial.artifact_id().into(),
                deployed_id: a.artifact_id().into(),
                preparation_ids: cases
                    .iter()
                    .map(|c| c.preparation_id().to_owned())
                    .collect(),
                before_nll: before,
                trial_nll: actual,
                derivative_at_one: mean_slope(rows, 1.),
                derivative_at_proposal: mean_slope(rows, r),
            });
            trials.push(trial);
        }
        let penalty = (r - 1.) * (r - 1.) * 0.5 * l2;
        let status = decision(any_changed, d1, veto, gain.mean(n), penalty);
        let accepted = status == CausalLmPairedRoleCommonStatus::Accepted;
        if accepted {
            for m in &mut members {
                m.deployed_id.clone_from(&m.trial_id);
            }
        }
        Ok(CausalLmSourceRadiusCohortUpdate {
            report: CausalLmSourceRadiusCohortReport {
                schema: "spiraltorch.source_radius_cohort.v1",
                max_scale,
                l2,
                proposed_scale: r,
                deployed_scale: if accepted { r } else { 1. },
                before_nll: base.mean(n),
                trial_nll: after.mean(n),
                mean_nll_gain: gain.mean(n),
                trial_penalty: penalty,
                derivative_at_one: d1,
                derivative_at_proposal: dr,
                status,
                members,
            },
            artifacts: accepted.then_some(trials),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn each_parent_has_one_vote_and_any_regression_vetoes() {
        let up = [Chord::new(&[0., 0.], &[0., 1.], 1)];
        let down = (0..7)
            .map(|i| Chord::new(&[0., 0.], &[0., 1.], usize::from(i < 2)))
            .collect::<Vec<_>>();
        let (r, _, _) = solve_by(4., 0., |r| {
            (mean_slope(&up, r) + mean_slope(&down, r)) * 0.5
        });
        assert!((r - libm::log(9. / 5.)).abs() < 1e-12);
        let (r, _, _) = solve_by(4., 0., |r| {
            (mean_slope(&up, r) + 7. * mean_slope(&down, r)) / 8.
        });
        assert_eq!(r, 0.);
        assert_eq!(
            decision(true, -1., true, 0.3, 0.1),
            CausalLmPairedRoleCommonStatus::WouldRegress
        );
        assert_eq!(
            decision(true, -1., false, 0.3, 0.1),
            CausalLmPairedRoleCommonStatus::Accepted
        );
    }
}
