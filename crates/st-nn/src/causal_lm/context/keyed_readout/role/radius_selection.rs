//! Rank measured, guard-passing updates along one frozen role direction.
use super::backtrack::{walk_radii, MAX_ROLE_RADIUS_TRIALS};
use super::common_bank::direction_refusal;
use super::direction_control::ControlledDirection;
use super::paired_step::validate_role_step_radius;
use super::*;
use crate::causal_lm::sum::Sum;

#[derive(Clone, Copy, Debug, Serialize)]
pub struct CausalLmRoleRadiusObjective {
    pub minimum_margin_gain: f64,
    pub total_margin_gain: f64,
}

#[derive(Debug, Serialize)]
pub struct CausalLmRoleRadiusSelection {
    pub schema: &'static str,
    pub site: CausalLmRoleSite,
    pub gain: f64,
    pub fallback: CausalLmRoleDirectionFallback,
    pub first_search: CausalLmRoleFirstSearch,
    pub extension_steps: usize,
    pub refinement: Option<CausalLmRoleHullRefinement>,
    pub min_direction_cosine: Option<f64>,
    pub requested_radii: Vec<f64>,
    /// Accepted if a radius was selected, otherwise the direction refusal
    /// or the last attempted guard status.
    pub status: CausalLmPairedRoleCommonStatus,
    pub origin_checks: Vec<CausalLmPairedRoleBankCheck>,
    pub trials: Vec<CausalLmRoleRadiusTrial>,
    pub selected_trial: Option<usize>,
    pub objective: Option<CausalLmRoleRadiusObjective>,
    #[serde(serialize_with = "super::paired_step::serialize_role")]
    pub next_role: Vec<f32>,
}

fn objective(trial: &CausalLmRoleRadiusTrial) -> CausalLmRoleRadiusObjective {
    let mut minimum = f64::INFINITY;
    let mut total = Sum::default();
    for gain in trial
        .checks
        .iter()
        .flat_map(|check| check.margin_gains.unwrap())
    {
        minimum = minimum.min(gain);
        total.add(gain);
    }
    CausalLmRoleRadiusObjective {
        minimum_margin_gain: minimum,
        total_margin_gain: total.value(),
    }
}

fn better(
    a: CausalLmRoleRadiusObjective,
    a_distance: f64,
    b: CausalLmRoleRadiusObjective,
    b_distance: f64,
) -> bool {
    a.minimum_margin_gain > b.minimum_margin_gain
        || (a.minimum_margin_gain == b.minimum_margin_gain
            && (a.total_margin_gain > b.total_margin_gain
                || (a.total_margin_gain == b.total_margin_gain && a_distance < b_distance)))
}

pub(super) fn select_radius(
    role: &[f32],
    site: CausalLmRoleSite,
    gain: f32,
    direction: &ControlledDirection,
    radii: &[f64],
    checks: &[CausalLmPairedRoleBankCheck],
    score: impl FnMut(usize, &[f32]) -> CausalLmResult<[[f64; 2]; 2]>,
) -> CausalLmResult<CausalLmRoleRadiusSelection> {
    use CausalLmPairedRoleCommonStatus::*;
    if !(1..=MAX_ROLE_RADIUS_TRIALS).contains(&radii.len()) {
        return Err(
            format!("role radius selection needs 1..={MAX_ROLE_RADIUS_TRIALS} radii").into(),
        );
    }
    for &r in radii {
        validate_role_step_radius(r)?;
    }
    if radii.windows(2).any(|p| p[0] <= p[1]) {
        return Err("role radius selection needs strictly decreasing radii".into());
    }
    let mut report = CausalLmRoleRadiusSelection {
        schema: "spiraltorch.bound_role_radius_selection.v1",
        site,
        gain: f64::from(gain),
        fallback: direction.fallback,
        first_search: direction.first_search,
        extension_steps: direction.extension_steps,
        refinement: direction.refinement.clone(),
        min_direction_cosine: direction.outcome.ray.as_ref().ok().map(|r| r.min_cosine),
        requested_radii: radii.to_vec(),
        status: DirectionUnresolved,
        origin_checks: checks.to_vec(),
        trials: Vec::with_capacity(radii.len()),
        selected_trial: None,
        objective: None,
        next_role: role.to_vec(),
    };
    let ray = match &direction.outcome.ray {
        Ok(ray) => ray,
        Err(refusal) => {
            report.status = direction_refusal(*refusal);
            return Ok(report);
        }
    };
    let mut best = None;
    let _ = walk_radii(
        role,
        ray,
        radii.iter().copied(),
        checks,
        &mut report.trials,
        score,
        |index, candidate, trial| {
            if trial.status == Accepted && trial.reused_trial.is_none() {
                let value = objective(trial);
                let distance = trial.trial_distance;
                if best.is_none_or(|(rank, d)| better(value, distance, rank, d)) {
                    best = Some((value, distance));
                    report.selected_trial = Some(index);
                    report.objective = Some(value);
                    report.next_role.copy_from_slice(candidate);
                }
            }
            false
        },
    )?;
    report.status = if best.is_some() {
        Accepted
    } else {
        report
            .trials
            .last()
            .map_or(DirectionUnresolved, |t| t.status)
    };
    Ok(report)
}

#[cfg(test)]
mod tests {
    use super::super::common_direction::PreparedSearch;
    use super::super::direction_control::control;
    use super::*;
    use CausalLmPairedRoleCommonStatus::*;

    fn select(
        origin: f32,
        radii: &[f64],
        score: impl FnMut(usize, &[f32]) -> CausalLmResult<[[f64; 2]; 2]>,
    ) -> CausalLmResult<CausalLmRoleRadiusSelection> {
        let search = PreparedSearch::new(vec![vec![1.], vec![1.]]).unwrap();
        select_radius(
            &[origin],
            CausalLmRoleSite::Residual,
            16.,
            &control(&search, CausalLmRoleDirectionFallback::None),
            radii,
            &[CausalLmPairedRoleBankCheck {
                pair_index: 0,
                tokens: [3, 4],
                before_logits: [[0.; 2]; 2],
                trial_logits: None,
                margin_gains: None,
            }],
            score,
        )
    }

    #[test]
    fn ranks_every_measured_radius_instead_of_taking_first_accepted() {
        let step = select(0., &[1., 0.5, 0.25], |_, v| {
            let x = f64::from(v[0]);
            Ok([[x, 0.], [x * (1.125 - x), 0.]])
        })
        .unwrap();
        assert_eq!(step.status, Accepted);
        assert_eq!(step.trials.len(), 3);
        assert!(step.trials.iter().all(|t| t.status == Accepted));
        assert_eq!(step.selected_trial, Some(1));
        assert_eq!(step.next_role, [0.5]);
        assert_eq!(step.objective.unwrap().minimum_margin_gain, 0.3125);
    }

    #[test]
    fn never_ranks_a_regression_and_uses_the_smaller_move_on_a_tie() {
        let step = select(0., &[1., 0.5, 0.25], |_, v| {
            Ok([[100., 0.], [if v[0] == 1. { -1. } else { 1. }, 0.]])
        })
        .unwrap();
        assert_eq!(step.trials[0].status, WouldRegress);
        assert_eq!(step.selected_trial, Some(2));
        assert_eq!(step.next_role, [0.25]);
    }

    #[test]
    fn duplicate_accepted_matrices_are_scored_once_and_keep_first_index() {
        let cap = f64::from(f32::MAX);
        let mut calls = 0;
        let step = select(
            f32::from_bits(f32::MAX.to_bits() - 1),
            &[cap, cap / 2., cap / 4.],
            |_, v| {
                assert_eq!(v, [f32::MAX]);
                calls += 1;
                Ok([[1., 0.]; 2])
            },
        )
        .unwrap();
        assert_eq!(calls, 1);
        assert_eq!(step.selected_trial, Some(0));
        assert_eq!(step.trials[1].reused_trial, Some(0));
        assert_eq!(step.trials[2].reused_trial, Some(0));
    }

    #[test]
    fn invalid_ladders_do_not_score_any_candidate() {
        for radii in [&[][..], &[0.5, 1.], &[0.5, 0.5], &[1., f64::NAN], &[-1.]] {
            assert!(select(0., radii, |_, _| panic!("invalid radii reached scorer")).is_err());
        }
    }
}
