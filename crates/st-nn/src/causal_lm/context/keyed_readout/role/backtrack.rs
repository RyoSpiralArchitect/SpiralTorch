//! Bounded dyadic trials along one continuous ray from one stored origin.
use super::super::margin::rounded_step;
use super::common_bank::{
    direction_refusal, measure_common_trial, role_step_distance, CommonStepOptions,
};
use super::common_direction::{search, CertifiedRay, Search, MAX_SEARCH_STEPS};
use super::paired_step::validate_role_step_radius;
use super::*;

pub const MAX_ROLE_RADIUS_TRIALS: usize = 8;

#[derive(Clone, Copy, Debug)]
pub struct CausalLmRoleBacktrackOptions {
    pub max_distance: f64,
    /// Includes the first radius and counts radii that round to a repeated candidate.
    pub max_trials: usize,
}

impl CausalLmRoleBacktrackOptions {
    pub fn validate(self) -> CausalLmResult<()> {
        validate_role_step_radius(self.max_distance)?;
        if !(1..=MAX_ROLE_RADIUS_TRIALS).contains(&self.max_trials) {
            return Err(format!(
                "bound role backtracking needs 1..={MAX_ROLE_RADIUS_TRIALS} trials"
            )
            .into());
        }
        Ok(())
    }
}

#[derive(Debug, Serialize)]
pub struct CausalLmRoleRadiusTrial {
    pub radius: f64,
    pub trial_distance: f64,
    pub status: CausalLmPairedRoleCommonStatus,
    /// Zero-based index of an earlier bit-identical candidate, if not rescored.
    pub reused_trial: Option<usize>,
    /// Empty if the candidate was reused or rounded to the origin.
    pub checks: Vec<CausalLmPairedRoleBankCheck>,
}

#[derive(Debug, Serialize)]
pub struct CausalLmPairedRoleBacktrackedStep {
    pub schema: &'static str,
    pub site: CausalLmRoleSite,
    pub gain: f64,
    pub max_distance: f64,
    pub max_trials: usize,
    pub status: CausalLmPairedRoleCommonStatus,
    pub active_lanes: usize,
    pub search_steps: usize,
    pub min_direction_cosine: Option<f64>,
    pub origin_checks: Vec<CausalLmPairedRoleBankCheck>,
    pub trials: Vec<CausalLmRoleRadiusTrial>,
    pub accepted_trial: Option<usize>,
    /// Only an accepted stored matrix is exposed as an update.
    #[serde(serialize_with = "super::paired_step::serialize_role")]
    pub next_role: Vec<f32>,
}

pub(super) fn backtracked_common_step(
    role: &[f32],
    options: CommonStepOptions,
    max_trials: usize,
    gradients: Vec<Vec<f64>>,
    checks: Vec<CausalLmPairedRoleBankCheck>,
    score: impl FnMut(usize, &[f32]) -> CausalLmResult<[[f64; 2]; 2]>,
) -> CausalLmResult<CausalLmPairedRoleBacktrackedStep> {
    let direction = search(gradients, MAX_SEARCH_STEPS)?;
    backtrack_with_direction(role, options, max_trials, &direction, checks, score)
}

pub(super) fn backtrack_with_direction(
    role: &[f32],
    options: CommonStepOptions,
    max_trials: usize,
    direction: &Search,
    checks: Vec<CausalLmPairedRoleBankCheck>,
    score: impl FnMut(usize, &[f32]) -> CausalLmResult<[[f64; 2]; 2]>,
) -> CausalLmResult<CausalLmPairedRoleBacktrackedStep> {
    use CausalLmPairedRoleCommonStatus::*;
    let mut report = CausalLmPairedRoleBacktrackedStep {
        schema: options.schema,
        site: options.site,
        gain: f64::from(options.gain),
        max_distance: options.max_distance,
        max_trials,
        status: DirectionUnresolved,
        active_lanes: direction.active_lanes,
        search_steps: direction.steps,
        min_direction_cosine: direction.ray.as_ref().ok().map(|v| v.min_cosine),
        origin_checks: checks,
        trials: Vec::with_capacity(max_trials),
        accepted_trial: None,
        next_role: role.to_vec(),
    };
    let ray = match &direction.ray {
        Ok(ray) => ray,
        Err(refusal) => {
            report.status = direction_refusal(*refusal);
            return Ok(report);
        }
    };

    let radii =
        std::iter::successors(Some(options.max_distance), |r| Some(r * 0.5)).take(max_trials);
    let chosen = walk_radii(
        role,
        ray,
        radii,
        &report.origin_checks,
        &mut report.trials,
        score,
        |_, _, trial| trial.status == Accepted,
    )?;
    if let Some(candidate) = chosen {
        report.next_role = candidate;
        report.accepted_trial = Some(report.trials.len() - 1);
    }
    if let Some(trial) = report.trials.last() {
        report.status = trial.status;
    }
    Ok(report)
}

/// Visit actual rounded candidates in descending radius order. The visitor
/// can return true to keep one candidate and stop. Reused reports have no
/// new checks, and a radius rounded to the origin ends the rail.
pub(super) fn walk_radii(
    role: &[f32],
    ray: &CertifiedRay,
    radii: impl Iterator<Item = f64>,
    origin_checks: &[CausalLmPairedRoleBankCheck],
    trials: &mut Vec<CausalLmRoleRadiusTrial>,
    mut score: impl FnMut(usize, &[f32]) -> CausalLmResult<[[f64; 2]; 2]>,
    mut visit: impl FnMut(usize, &[f32], &CausalLmRoleRadiusTrial) -> bool,
) -> CausalLmResult<Option<Vec<f32>>> {
    use CausalLmPairedRoleCommonStatus::RoundedToOrigin;
    let mut last: Option<(usize, Vec<f32>)> = None;
    for radius in radii {
        let i = trials.len();
        let candidate = rounded_step(role, &ray.vector, ray.length, radius, radius);
        if candidate == role {
            trials.push(CausalLmRoleRadiusTrial {
                radius,
                trial_distance: 0.,
                status: RoundedToOrigin,
                reused_trial: None,
                checks: Vec::new(),
            });
            break;
        }
        // The rounded coordinates are monotone on this ray as the radius falls.
        // Equal stored candidates therefore form runs of consecutive radii.
        let reused_trial = last.as_ref().and_then(|(j, prev)| {
            candidate
                .iter()
                .zip(prev)
                .all(|(&a, &b)| a.to_bits() == b.to_bits())
                .then_some(*j)
        });
        let (trial_distance, status, checks) = if let Some(j) = reused_trial {
            let prev = &trials[j];
            (prev.trial_distance, prev.status, Vec::new())
        } else {
            let mut checks = origin_checks.to_vec();
            let status = measure_common_trial(&candidate, &mut checks, &mut score)?;
            (role_step_distance(role, &candidate), status, checks)
        };
        let trial = CausalLmRoleRadiusTrial {
            radius,
            trial_distance,
            status,
            reused_trial,
            checks,
        };
        let stop = visit(i, &candidate, &trial);
        trials.push(trial);
        if stop {
            return Ok(Some(candidate));
        }
        if reused_trial.is_none() {
            last = Some((i, candidate));
        }
    }
    Ok(None)
}

#[cfg(test)]
mod tests {
    use super::*;
    use CausalLmPairedRoleCommonStatus::*;

    fn setup(
        origin: &[f32],
        radius: f64,
        max_trials: usize,
        score: impl FnMut(usize, &[f32]) -> CausalLmResult<[[f64; 2]; 2]>,
    ) -> CausalLmResult<CausalLmPairedRoleBacktrackedStep> {
        backtracked_common_step(
            origin,
            CommonStepOptions {
                schema: "test",
                gain: 16.,
                site: CausalLmRoleSite::Residual,
                max_distance: radius,
            },
            max_trials,
            vec![vec![1.], vec![1.]],
            vec![CausalLmPairedRoleBankCheck {
                pair_index: 0,
                tokens: [3, 4],
                before_logits: [[0.5, 0.], [0.5, 0.]],
                trial_logits: None,
                margin_gains: None,
            }],
            score,
        )
    }

    #[test]
    fn report_measures_the_stored_vector_and_preserves_a_refused_origin_in_json() {
        let gradient = vec![vec![21., 220.], vec![21., 220.]];
        let check = CausalLmPairedRoleBankCheck {
            pair_index: 0,
            tokens: [0, 1],
            before_logits: [[0., 0.]; 2],
            trial_logits: None,
            margin_gains: None,
        };
        let step = backtracked_common_step(
            &[0., 0.],
            CommonStepOptions {
                schema: "test",
                gain: 1.,
                site: CausalLmRoleSite::Residual,
                max_distance: 221.,
            },
            1,
            gradient,
            vec![check],
            |_, v| {
                assert_eq!(v, [21., 220.]);
                Ok([[1., 0.]; 2])
            },
        )
        .unwrap();
        assert_eq!(step.trials[0].trial_distance, 221.);
        let origin = [0.1f32];
        let refused = setup(&origin, 0., 1, |_, _| panic!("unexpected trial")).unwrap();
        let text = serde_json::to_string(&refused).unwrap();
        let wire: serde_json::Value = serde_json::from_str(&text).unwrap();
        assert_eq!(
            wire["next_role"][0].as_f64().unwrap().to_bits(),
            f64::from(origin[0]).to_bits()
        );
    }

    #[test]
    fn smaller_candidate_is_measured_from_the_original_state() {
        let mut seen = Vec::new();
        let step = setup(&[0.], 1., 8, |index, v| {
            assert_eq!(index, 0);
            seen.push(v[0]);
            let x = f64::from(v[0]);
            Ok([[0.5 + x, 0.], [0.5 + x * (0.75 - x), 0.]])
        })
        .unwrap();
        assert_eq!(seen, [1., 0.5]);
        assert_eq!(step.status, Accepted);
        assert_eq!(step.accepted_trial, Some(1));
        assert_eq!(step.next_role, [0.5]);
        assert_eq!(step.trials[0].status, WouldRegress);
        assert_eq!(step.trials[0].checks[0].margin_gains, Some([1., -0.25]));
        assert_eq!(step.trials[1].status, Accepted);
        assert_eq!(step.trials[1].checks[0].margin_gains, Some([0.5, 0.125]));
        assert_eq!(step.origin_checks[0].trial_logits, None);
    }

    #[test]
    fn reusing_a_direction_rescores_each_radius_without_committing() {
        let direction = search(vec![vec![1.], vec![1.]], MAX_SEARCH_STEPS).unwrap();
        let mut seen = Vec::new();
        let mut measure = |max_distance| {
            backtrack_with_direction(
                &[0.],
                CommonStepOptions {
                    schema: "test",
                    gain: 16.,
                    site: CausalLmRoleSite::Residual,
                    max_distance,
                },
                1,
                &direction,
                vec![CausalLmPairedRoleBankCheck {
                    pair_index: 0,
                    tokens: [3, 4],
                    before_logits: [[0., 0.], [0., 0.]],
                    trial_logits: None,
                    margin_gains: None,
                }],
                |_, v| {
                    seen.push(v[0]);
                    let x = f64::from(v[0]);
                    Ok([[x, 0.], [x * (0.75 - x), 0.]])
                },
            )
            .unwrap()
        };
        let rejected = measure(1.);
        let accepted = measure(0.5);
        let rejected_again = measure(1.);
        assert_eq!(seen, [1., 0.5, 1.]);
        assert_eq!(rejected.status, WouldRegress);
        assert_eq!(accepted.status, Accepted);
        assert_eq!(accepted.next_role, [0.5]);
        assert_eq!(rejected_again.status, WouldRegress);
        assert_eq!(rejected_again.next_role, [0.]);
    }

    #[test]
    fn identical_clamped_matrices_are_not_rescored() {
        let origin = [f32::from_bits(f32::MAX.to_bits() - 1)];
        let mut count = 0;
        let step = setup(&origin, f64::from(f32::MAX), 4, |_, v| {
            assert_eq!(v, &[f32::MAX]);
            count += 1;
            Ok([[0.25, 0.], [1., 0.]])
        })
        .unwrap();
        assert_eq!(count, 1);
        assert_eq!(step.trials.len(), 4);
        for (i, t) in step.trials.iter().enumerate() {
            assert_eq!(t.radius, f64::from(f32::MAX) / f64::from(1u32 << i));
            assert_eq!(t.status, WouldRegress);
            assert_eq!(t.reused_trial, (i > 0).then_some(0));
            assert_eq!(t.checks.is_empty(), i > 0);
            assert!(t.trial_distance <= t.radius);
        }
        assert_eq!(step.next_role, origin);
        assert_eq!(step.accepted_trial, None);
    }

    #[test]
    fn no_gain_can_shrink_but_rounding_to_origin_and_errors_are_terminal() {
        let mut count = 0;
        let step = setup(&[0.], 1., 2, |_, v| {
            count += 1;
            let y = if v[0] == 1. { 0.5 } else { 0.75 };
            Ok([[y, 0.], [y, 0.]])
        })
        .unwrap();
        assert_eq!(count, 2);
        assert_eq!(step.trials[0].status, NoMeasuredGain);
        assert_eq!(step.accepted_trial, Some(1));

        let tiny = f64::from(f32::from_bits(1)) * 0.5;
        let step = setup(&[-0.], tiny, 8, |_, _| panic!("origin was rescored")).unwrap();
        assert_eq!(step.status, RoundedToOrigin);
        assert_eq!(step.trials.len(), 1);
        assert_eq!(step.next_role[0].to_bits(), (-0f32).to_bits());

        let mut count = 0;
        assert!(setup(&[0.], 1., 8, |_, _| {
            count += 1;
            Err("fixture scoring error".into())
        })
        .is_err());
        assert_eq!(count, 1);
    }
}
