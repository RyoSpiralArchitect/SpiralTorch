//! Opt-in continuations of an unresolved common direction, before any scoring.
use super::common_bank::{direction_refusal, CausalLmPairedRoleCommonStatus};
use super::common_direction::{DirectionRefusal, PreparedSearch, Search};
use super::direction_refinement::{
    refine, CausalLmRoleHullRefinement, CausalLmRoleRefinementStatus, MAX_CORRECTIONS,
};
use crate::causal_lm::CausalLmResult;
use serde::Serialize;

const MAX_EXTENSION_STEPS: usize = 384;

/// Recovery policy after the standard direction search fails to certify a ray.
/// Iterations and affine solves are separate work units.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum CausalLmRoleDirectionFallback {
    None,
    /// Continue from the same point only on exhaustion of the original cap.
    ExtendSearch {
        max_extra_steps: usize,
    },
    /// Build a small corrective face. Its certificate is checked separately.
    RefineFace {
        max_corrections: usize,
        capture_vectors: bool,
    },
}

impl CausalLmRoleDirectionFallback {
    pub fn validate(self) -> CausalLmResult<()> {
        match self {
            Self::ExtendSearch { max_extra_steps }
                if !(1..=MAX_EXTENSION_STEPS).contains(&max_extra_steps) =>
            {
                Err(format!("role search extension needs 1..={MAX_EXTENSION_STEPS} updates").into())
            }
            Self::RefineFace {
                max_corrections, ..
            } if !(1..=MAX_CORRECTIONS).contains(&max_corrections) => {
                Err(format!("role face refinement needs 1..={MAX_CORRECTIONS} corrections").into())
            }
            _ => Ok(()),
        }
    }

    pub(super) fn admit_capture(
        self,
        gradient_values: usize,
        ray_values: usize,
    ) -> CausalLmResult<()> {
        if matches!(
            self,
            Self::RefineFace {
                capture_vectors: true,
                ..
            }
        ) && gradient_values
            .checked_add(ray_values)
            .is_none_or(|n| n > 16_384)
        {
            return Err("refinement vector capture exceeds 16384 values".into());
        }
        Ok(())
    }
}

#[derive(Clone, Copy, Debug, Serialize)]
pub struct CausalLmRoleFirstSearch {
    pub refusal: Option<CausalLmPairedRoleCommonStatus>,
    pub active_lanes: usize,
    pub search_steps: usize,
    pub min_direction_cosine: Option<f64>,
}

impl CausalLmRoleFirstSearch {
    pub(super) fn describe(search: &Search) -> Self {
        Self {
            refusal: search.ray.as_ref().err().copied().map(direction_refusal),
            active_lanes: search.active_lanes,
            search_steps: search.steps,
            min_direction_cosine: search.ray.as_ref().ok().map(|r| r.min_cosine),
        }
    }
}

pub(super) struct ControlledDirection {
    pub fallback: CausalLmRoleDirectionFallback,
    pub first_search: CausalLmRoleFirstSearch,
    pub extension_steps: usize,
    pub refinement: Option<CausalLmRoleHullRefinement>,
    pub outcome: Search,
}

pub(super) fn control(
    search: &PreparedSearch,
    fallback: CausalLmRoleDirectionFallback,
) -> ControlledDirection {
    let first_search = CausalLmRoleFirstSearch::describe(search.first());
    let mut outcome = match fallback {
        CausalLmRoleDirectionFallback::ExtendSearch { max_extra_steps } => {
            search.extend(max_extra_steps)
        }
        _ => search.first().clone(),
    };
    let extension_steps = outcome.steps - first_search.search_steps;
    let refinement = match fallback {
        CausalLmRoleDirectionFallback::RefineFace {
            max_corrections,
            capture_vectors,
        } if outcome.ray.is_err() && outcome.active_lanes > 0 => {
            let (ray, record) = refine(search.normalized(), capture_vectors, max_corrections);
            outcome.ray = ray.ok_or(
                if record.status == CausalLmRoleRefinementStatus::BelowCosineFloor {
                    DirectionRefusal::HullNearOrigin
                } else {
                    DirectionRefusal::DirectionUnresolved
                },
            );
            Some(record)
        }
        _ => None,
    };
    ControlledDirection {
        fallback,
        first_search,
        extension_steps,
        refinement,
        outcome,
    }
}

#[cfg(test)]
mod tests {
    use super::super::common_direction::{search_normalized, MAX_SEARCH_STEPS};
    use super::*;

    #[test]
    fn capture_budget_includes_the_possible_full_width_ray() {
        let f = CausalLmRoleDirectionFallback::RefineFace {
            max_corrections: 1,
            capture_vectors: true,
        };
        assert!(f.admit_capture(4 * 4096, 4096).is_err());
        assert!(f.admit_capture(3 * 4096, 4096).is_ok());
        assert!(f.admit_capture(usize::MAX, 1).is_err());
        assert!(CausalLmRoleDirectionFallback::None
            .admit_capture(usize::MAX, 1)
            .is_ok());
    }

    #[test]
    fn continuation_matches_the_same_uninterrupted_path_after_a_refusal() {
        let unit = vec![vec![1., 0.], vec![-1., 0.04], vec![-1., 0.04], vec![0., 1.]];
        let search = PreparedSearch::new(unit).unwrap();
        let one_update = control(
            &search,
            CausalLmRoleDirectionFallback::ExtendSearch { max_extra_steps: 1 },
        );
        assert_eq!(one_update.extension_steps, 1);
        assert_eq!(
            one_update.outcome.ray.unwrap_err(),
            DirectionRefusal::DirectionUnresolved
        );

        let extended = control(
            &search,
            CausalLmRoleDirectionFallback::ExtendSearch {
                max_extra_steps: MAX_EXTENSION_STEPS,
            },
        );
        let uninterrupted =
            search_normalized(search.normalized(), MAX_SEARCH_STEPS + MAX_EXTENSION_STEPS);
        assert_eq!(
            extended.first_search.refusal,
            Some(CausalLmPairedRoleCommonStatus::DirectionUnresolved)
        );
        assert_eq!(extended.first_search.search_steps, MAX_SEARCH_STEPS);
        assert_eq!(extended.first_search.min_direction_cosine, None);
        assert_eq!(extended.outcome.steps, uninterrupted.steps);
        assert_eq!(
            extended.extension_steps,
            uninterrupted.steps - MAX_SEARCH_STEPS
        );
        assert!(extended.refinement.is_none());
        let actual = extended.outcome.ray.unwrap();
        let expected = uninterrupted.ray.unwrap();
        assert_eq!(actual.vector, expected.vector);
        assert_eq!(actual.min_cosine, expected.min_cosine);
        assert_eq!(search.first().steps, MAX_SEARCH_STEPS);
        assert!(search.first().ray.is_err());
    }

    #[test]
    fn extension_preserves_certified_and_terminal_hull_results() {
        let unit = vec![vec![1., 0.], vec![-1., 0.04], vec![0., 1.]];
        let search = PreparedSearch::new(unit).unwrap();
        let ordinary = control(&search, CausalLmRoleDirectionFallback::None);
        let fallback = CausalLmRoleDirectionFallback::ExtendSearch {
            max_extra_steps: MAX_EXTENSION_STEPS,
        };
        let extended = control(&search, fallback);
        assert_eq!(extended.extension_steps, 0);
        assert_eq!(ordinary.outcome.steps, extended.outcome.steps);
        assert_eq!(
            ordinary.outcome.ray.unwrap().vector,
            extended.outcome.ray.unwrap().vector
        );
        let opposed = control(
            &PreparedSearch::new(vec![vec![1., 0.], vec![-1., 0.]]).unwrap(),
            fallback,
        );
        assert_eq!(opposed.extension_steps, 0);
        assert_eq!(
            opposed.outcome.ray.unwrap_err(),
            DirectionRefusal::HullNearOrigin
        );
        let zero = control(&PreparedSearch::new(vec![vec![0., 0.]]).unwrap(), fallback);
        assert_eq!(zero.extension_steps, 0);
        assert_eq!(
            zero.outcome.ray.unwrap_err(),
            DirectionRefusal::NoActiveGradient
        );
    }

    #[test]
    fn correction_budget_is_a_hard_cap_and_never_leaks_an_uncertified_ray() {
        let unit = vec![vec![0., 1.], vec![1., 0.], vec![-1., 1e-6]];
        let search = PreparedSearch::new(unit).unwrap();
        let fallback = |max_corrections| CausalLmRoleDirectionFallback::RefineFace {
            max_corrections,
            capture_vectors: false,
        };
        let limited = control(&search, fallback(1));
        let report = limited.refinement.unwrap();
        assert_eq!(report.corrections, 1);
        assert_eq!(report.stop, "correction_budget");
        assert!(limited.outcome.ray.is_err());
        let enough = control(&search, fallback(MAX_CORRECTIONS));
        assert!(enough.outcome.ray.is_ok());
        assert!(enough.refinement.unwrap().corrections > 1);
        assert!(fallback(0).validate().is_err());
        assert!(fallback(MAX_CORRECTIONS + 1).validate().is_err());
    }
}
