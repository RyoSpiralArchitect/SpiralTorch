//! Finite, not optimizer-admitted, interventions along crossed token-gradient rays.
use super::super::super::margin::{norm, rounded_step};
use super::super::{
    common_direction::{search, MAX_SEARCH_STEPS},
    paired_step::validate_role_step_radius,
};
use super::*;
use crate::causal_lm::sum::Sum;
use st_tensor::classification::RivalCrossEntropy;

/// Four independent trials starting at the same role, in the same parameter ball.
pub struct CausalLmBoundRoleGradientTrials {
    pub baseline: NativeCausalLmBoundRoleArtifact,
    pub norm_only: NativeCausalLmBoundRoleArtifact,
    pub direction_only: NativeCausalLmBoundRoleArtifact,
    pub both: NativeCausalLmBoundRoleArtifact,
}

impl CausalLmBoundRoleGradientTrials {
    pub fn into_named(self) -> [(&'static str, NativeCausalLmBoundRoleArtifact); 4] {
        [
            ("baseline", self.baseline),
            ("norm_only", self.norm_only),
            ("direction_only", self.direction_only),
            ("both", self.both),
        ]
    }
}

// Source and donor lengths can be equal at mix=0; in that case preserve all bits.
pub(super) fn transfer_length(x: f64, src: f64, donor: f64) -> f64 {
    if src == donor {
        x
    } else {
        (x / src) * donor
    }
}

pub(super) fn trial_from_mean(
    artifact: &NativeCausalLmBoundRoleArtifact,
    mean: Vec<f64>,
    max_distance: f64,
) -> CausalLmResult<Option<NativeCausalLmBoundRoleArtifact>> {
    let Ok(ray) = search(vec![mean], MAX_SEARCH_STEPS)?.ray else {
        return Ok(None);
    };
    let values = rounded_step(
        artifact.role_parameters(),
        &ray.vector,
        ray.length,
        max_distance,
        max_distance,
    );
    artifact.replace_role(&values).map(Some)
}

impl NativeCausalLmPreparedBoundRoleContinuation {
    /// Replace the selected decision's full-CE gradient norm, direction, or both with
    /// its mixed-rival counterpart. All other teacher decisions use their mixed
    /// gradients, keeping the prepared history and role release unchanged. Round the
    /// four resulting joint rays as in single-case training. No acceptance test,
    /// model mutation or optimizer step is implied by returning a trial.
    ///
    /// Returns None for an undefined factorial (zero selected norm or unresolved
    /// joint ray). A defined but unrepresentable finite step can equal the origin.
    pub fn decision_gradient_trials(
        &self,
        artifact: &NativeCausalLmBoundRoleArtifact,
        decision: usize,
        competition: RivalCrossEntropy,
        release: Option<CausalLmBoundRoleRelease>,
        max_distance: f64,
    ) -> CausalLmResult<Option<CausalLmBoundRoleGradientTrials>> {
        validate_role_step_radius(max_distance)?;
        let n = self.target_count();
        if n < 2 || !(1..=n).contains(&decision) {
            return Err(
                "gradient trials need at least two targets and a valid one-based decision".into(),
            );
        }
        let g = self.decision_gradient_components(artifact, competition, release)?;
        let selected = &g.decisions[decision - 1];
        let nf = norm(selected.full.iter().copied());
        let nr = norm(selected.mixed.iter().copied());
        if !nf.is_finite() || !nr.is_finite() {
            return Err("non-finite decision gradient norm".into());
        }
        if nf == 0. || nr == 0. {
            return Ok(None);
        }
        let mut sums: [Vec<Sum>; 4] =
            std::array::from_fn(|_| vec![Sum::default(); g.role_parameters]);
        for row in &g.decisions {
            for (j, (&f, &r)) in row.full.iter().zip(&row.mixed).enumerate() {
                let vals = if row.decision == decision {
                    [f, transfer_length(f, nf, nr), transfer_length(r, nr, nf), r]
                } else {
                    [r; 4]
                };
                for (acc, x) in sums.iter_mut().zip(vals) {
                    acc[j].add(x);
                }
            }
        }
        let build = |sum: Vec<Sum>| -> CausalLmResult<Option<NativeCausalLmBoundRoleArtifact>> {
            let mean = sum.into_iter().map(|v| v.mean(n as u64)).collect();
            trial_from_mean(artifact, mean, max_distance)
        };
        let [base, m, d, b] = sums;
        let (Some(baseline), Some(norm_only), Some(direction_only), Some(both)) =
            (build(base)?, build(m)?, build(d)?, build(b)?)
        else {
            return Ok(None);
        };
        Ok(Some(CausalLmBoundRoleGradientTrials {
            baseline,
            norm_only,
            direction_only,
            both,
        }))
    }
}
