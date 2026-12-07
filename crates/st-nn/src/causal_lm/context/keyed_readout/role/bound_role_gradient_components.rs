//! Observe the two ascent seeds at the same prepared decisions, before averaging.
use super::*;

#[derive(Debug, Serialize)]
pub struct CausalLmBoundRoleDecisionGradient {
    /// One-based teacher-forced decision in the original prepared continuation.
    pub decision: usize,
    pub target_id: usize,
    pub role_scale: f64,
    pub full: Vec<f64>,
    pub mixed: Vec<f64>,
}

#[derive(Debug, Serialize)]
pub struct CausalLmBoundRoleGradientComponents {
    pub schema: &'static str,
    pub artifact_id: String,
    pub preparation_id: String,
    pub competition: RivalCrossEntropy,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub role_release: Option<CausalLmBoundRoleRelease>,
    pub role_parameters: usize,
    pub decisions: Vec<CausalLmBoundRoleDecisionGradient>,
    /// The production compensated means, not normalized optimizer directions.
    pub mean_full: Vec<f64>,
    pub mean_mixed: Vec<f64>,
}

impl CausalLmBoundRoleGradientComponents {
    pub const MAX_GRADIENT_VALUES: usize = 65_536;

    fn admit(decisions: usize, width: usize) -> CausalLmResult<()> {
        decisions
            .checked_add(1)
            .and_then(|n| n.checked_mul(width))
            .and_then(|n| n.checked_mul(2))
            .filter(|&n| n <= Self::MAX_GRADIENT_VALUES)
            .ok_or("bound role decision gradients exceed export budget")?;
        Ok(())
    }
}

impl NativeCausalLmPreparedBoundRoleContinuation {
    /// Return unnormalized role-parameter ascent gradients for full log probability
    /// and negative mixed rival loss. Each row is for one decision (no 1/N factor),
    /// in the artifact's role-parameter order. Release and feature routing are those
    /// of the original continuation. This does not propose, admit or apply an update.
    pub fn decision_gradient_components(
        &self,
        artifact: &NativeCausalLmBoundRoleArtifact,
        competition: RivalCrossEntropy,
        release: Option<CausalLmBoundRoleRelease>,
    ) -> CausalLmResult<CausalLmBoundRoleGradientComponents> {
        let n = self.target_count();
        let width = artifact.role_parameters().len();
        CausalLmBoundRoleGradientComponents::admit(n, width)?;
        let mut rows: [Vec<Vec<f64>>; 2] = std::array::from_fn(|_| vec![vec![0.; width]; n]);
        let [full, mixed] = self.visit_score_passes(
            artifact,
            release,
            true,
            [None, Some(CausalLmBoundRoleObjective::Rival(competition))],
            |lane, decision, coordinate, v| rows[lane][decision][coordinate] = v,
        )?;
        let mean_full = full.mean_logp_gradient.ok_or("missing full gradient")?;
        let mean_mixed = mixed.mean_logp_gradient.ok_or("missing mixed gradient")?;
        if !rows
            .iter()
            .flatten()
            .flatten()
            .chain(&mean_full)
            .chain(&mean_mixed)
            .all(|x| x.is_finite())
        {
            return Err("non-finite bound role decision gradient".into());
        }
        let [f, m] = rows;
        let decisions = full
            .report
            .steps
            .into_iter()
            .zip(f)
            .zip(m)
            .map(|((s, full), mixed)| CausalLmBoundRoleDecisionGradient {
                decision: s.decision,
                target_id: s.target_id,
                role_scale: s.role_scale,
                full,
                mixed,
            })
            .collect();
        Ok(CausalLmBoundRoleGradientComponents {
            schema: "spiraltorch.bound_role_decision_gradients.v1",
            artifact_id: full.report.artifact_id,
            preparation_id: full.report.preparation_id,
            role_parameters: width,
            competition,
            role_release: release,
            mean_full,
            mean_mixed,
            decisions,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::CausalLmBoundRoleGradientComponents as Report;

    #[test]
    fn export_budget_counts_both_means_and_rejects_overflow() {
        assert!(Report::admit(1, 16_384).is_ok());
        assert!(Report::admit(1, 16_385).is_err());
        assert!(Report::admit(32, usize::MAX).is_err());
        assert!(Report::admit(usize::MAX, 1).is_err());
    }
}
