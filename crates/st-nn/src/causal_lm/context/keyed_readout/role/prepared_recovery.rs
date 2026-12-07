//! Bind a resolved direction (or its refusal) to one immutable score origin.
use super::direction_control::ControlledDirection;
use super::prepared_origin::OriginScorer;
use super::{
    CausalLmBoundRoleRoutePolicy, CausalLmPairedRoleControlledStep, CausalLmRoleBacktrackOptions,
    CausalLmRoleRadiusSelection, NativeCausalLmBoundRoleArtifact,
};
use crate::causal_lm::CausalLmResult;
use std::sync::Arc;

/// A frozen direction policy and its result on a particular bound-role origin.
/// Changing a radius only reruns the rounded, measured candidate guard.
pub struct NativeCausalLmBoundRoleRecovery {
    scorer: Arc<OriginScorer>,
    direction: ControlledDirection,
}

impl NativeCausalLmBoundRoleRecovery {
    pub(super) fn new(scorer: Arc<OriginScorer>, direction: ControlledDirection) -> Self {
        Self { scorer, direction }
    }

    pub fn route_policy(&self) -> CausalLmBoundRoleRoutePolicy {
        self.scorer.route_policy
    }

    pub fn role_values(&self) -> usize {
        self.scorer.role_values()
    }

    /// Freeze parameters with this recovery's application contract, without
    /// running inference or certifying the caller-supplied matrix.
    pub fn freeze_role(&self, role: &[f32]) -> CausalLmResult<NativeCausalLmBoundRoleArtifact> {
        self.scorer.freeze_role(role)
    }

    /// Because the direction is already resolved, direction-work fields are
    /// historical. Each call still verifies the supplied trial's real logits.
    pub fn propose(
        &self,
        options: CausalLmRoleBacktrackOptions,
    ) -> CausalLmResult<CausalLmPairedRoleControlledStep> {
        options.validate()?;
        self.scorer.measure(options, &self.direction)
    }

    /// Among guard-passing candidates, maximize the smallest measured gain.
    /// Break ties by total gain, then shorter realized distance, then order.
    pub fn select_radius(&self, radii: &[f64]) -> CausalLmResult<CausalLmRoleRadiusSelection> {
        self.scorer.select(radii, &self.direction)
    }
}
