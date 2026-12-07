//! Distinguish improving against yesterday's rival from improving against today's winner.
use super::super::paired_step::margin_change;
use super::*;
use st_tensor::classification::TargetRivalRank;

#[derive(Debug, Serialize)]
pub struct CausalLmDecisionRivalTransition {
    pub schema: &'static str,
    pub preparation_id: String,
    pub origin_artifact_id: String,
    pub trial_artifact_id: String,
    pub decision: usize,
    pub evaluated_tokens: usize,
    pub role_scale: f64,
    pub bound_ids: [usize; 2],
    pub before: TargetRivalRank,
    pub after: TargetRivalRank,
    pub origin_rival_logit_after: f64,
    pub trial_rival_logit_before: f64,
    /// Change in target margin if the rival ID were held fixed.
    pub fixed_rival_gain: f64,
    /// Nonnegative advantage in the trial row of its new rival over the origin rival.
    pub takeover_cost: f64,
    /// Actual gain, evaluated from four widened logits rather than two rounded margins.
    pub realized_gain: f64,
}

fn gains(a: TargetRivalRank, b: TargetRivalRank, old_rival_after: f64) -> (f64, f64, f64) {
    let base = [a.target_logit, a.strongest_rival_logit];
    (
        margin_change(base, [b.target_logit, old_rival_after]),
        b.strongest_rival_logit - old_rival_after,
        margin_change(base, [b.target_logit, b.strongest_rival_logit]),
    )
}

impl NativeCausalLmPreparedBoundRoleContinuation {
    /// Compare two compatible artifacts on one fixed teacher-forced decision.
    /// The strongest rival excludes the target even when the target itself wins.
    /// A different rival ID can cost zero at a tie. No selection, update or sampling.
    pub fn compare_decision_rivals(
        &self,
        origin: &NativeCausalLmBoundRoleArtifact,
        trial: &NativeCausalLmBoundRoleArtifact,
        decision: usize,
        release: Option<CausalLmBoundRoleRelease>,
    ) -> CausalLmResult<CausalLmDecisionRivalTransition> {
        let (first, view, target) = self.point(decision)?;
        if let Some(r) = release {
            r.validate(self.target_count())?;
        }
        origin.validate_origin(first)?;
        trial.validate_origin(first)?;
        let z0 = self.decision_logit_tensor(origin, decision, release)?;
        let before = TargetRivalRank::from_logits(z0.data(), target.token_id)?;
        let (after, origin_rival_logit_after) = if origin.artifact_id() == trial.artifact_id() {
            (before, before.strongest_rival_logit)
        } else {
            let z1 = self.decision_logit_tensor(trial, decision, release)?;
            (
                TargetRivalRank::from_logits(z1.data(), target.token_id)?,
                f64::from(z1.data()[before.strongest_rival_id]),
            )
        };
        let (fixed_rival_gain, takeover_cost, realized_gain) =
            gains(before, after, origin_rival_logit_after);
        Ok(CausalLmDecisionRivalTransition {
            schema: "spiraltorch.bound_role_decision_rival_transition.v1",
            preparation_id: self.preparation_id().into(),
            origin_artifact_id: origin.artifact_id().into(),
            trial_artifact_id: trial.artifact_id().into(),
            decision,
            evaluated_tokens: view.token_count(),
            role_scale: release.map_or(1., |r| f64::from(r.scale(decision - 1))),
            bound_ids: view.bound_token_ids(),
            trial_rival_logit_before: f64::from(z0.data()[after.strongest_rival_id]),
            fixed_rival_gain,
            takeover_cost,
            realized_gain,
            origin_rival_logit_after,
            before,
            after,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fixed_gain_can_be_overturned_and_a_tied_switch_can_be_free() {
        let compare = |from: &[f32], to: &[f32]| {
            let a = TargetRivalRank::from_logits(from, 0).unwrap();
            let b = TargetRivalRank::from_logits(to, 0).unwrap();
            assert_ne!(a.strongest_rival_id, b.strongest_rival_id);
            gains(a, b, f64::from(to[a.strongest_rival_id]))
        };
        assert_eq!(compare(&[0., 2., 1.], &[1., 1., 4.]), (2., 3., -1.));
        assert_eq!(compare(&[0., 1., 2.], &[1., 2., 2.]), (1., 0., 1.));
        // Both displayed margins round to the same f64. The improvement is still real.
        assert_eq!(compare(&[1e30, 1., 0.], &[1e30, 0., 0.5]), (1., 0.5, 0.5));
    }
}
