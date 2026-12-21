//! Label-free deployment controls on the stored external role matrix, not on model weights.
use super::super::super::margin::capped_segment;
use super::super::common_bank::role_step_distance;
use super::super::paired_step::validate_role_step_radius;
use super::*;

impl Payload {
    fn deployment_contract(&self) -> impl PartialEq + '_ {
        // Exhaustive so adding a checkpoint field cannot silently loosen compatibility.
        let Self {
            schema,
            runtime,
            binding,
            routes,
            site,
            gain_bits,
            shared_bits,
            role_bits: _,
            content_contrast,
            observed_content_only,
            observed_content_prefix_steps,
            companion_link,
            prefix_rotation,
            decision_landmarks,
            source_plane,
            suffix_readout,
        } = self;
        (
            schema,
            runtime,
            binding,
            routes,
            site,
            gain_bits,
            shared_bits,
            content_contrast,
            observed_content_only,
            observed_content_prefix_steps,
            companion_link,
            (
                prefix_rotation,
                decision_landmarks,
                source_plane,
                suffix_readout,
            ),
        )
    }
}

impl NativeCausalLmBoundRoleArtifact {
    fn admit_endpoint(&self, endpoint: &Self) -> CausalLmResult<()> {
        if self.payload.deployment_contract() != endpoint.payload.deployment_contract() {
            return Err("bound role endpoints must match in every field except role_bits".into());
        }
        Ok(())
    }

    /// Euclidean distance between stored role matrices. This is neither a distance
    /// between token distributions nor a claim about the path taken during training.
    pub fn role_distance_to(&self, endpoint: &Self) -> CausalLmResult<f64> {
        self.admit_endpoint(endpoint)?;
        Ok(role_step_distance(&self.role, &endpoint.role))
    }

    /// Move from this origin toward an admitted endpoint, capped in stored f32
    /// parameter space. A zero cap returns the origin; no extrapolation or fitting.
    pub fn role_toward(&self, endpoint: &Self, max_distance: f64) -> CausalLmResult<Self> {
        validate_role_step_radius(max_distance)?;
        self.admit_endpoint(endpoint)?;
        self.replace_role(&capped_segment(&self.role, &endpoint.role, max_distance))
    }
}
