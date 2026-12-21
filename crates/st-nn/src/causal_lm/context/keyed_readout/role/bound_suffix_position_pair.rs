//! A supervised position intervention is one physical wire, not two distinct examples.
use super::super::release_learning::snapshot_bound;
use super::*;

pub struct NativeCausalLmSuffixPositionPair {
    prompt: String,
    pub(super) cases: [NativeCausalLmPreparedBoundRoleContinuation; 2],
}

impl NativeCausalLmSuffixPositionPair {
    pub const MAX_PAIRS: usize = NativeCausalLmBoundRoleArtifact::MAX_SOURCE_RADIUS_CASES / 2;

    pub(crate) fn admit_views(v: &NativeCausalLmBoundRoleReadout) -> CausalLmResult<()> {
        snapshot_bound(v, 0)?
            .checked_mul(2)
            .filter(|&n| n <= CausalLmBoundRoleReleasePlan::MAX_SNAPSHOT_VALUES)
            .ok_or("suffix position pair exceeds retained snapshot limit")?;
        Ok(())
    }

    pub(crate) fn from_matching_views(
        left: NativeCausalLmBoundRoleReadout,
        right: NativeCausalLmBoundRoleReadout,
        target: usize,
    ) -> CausalLmResult<Self> {
        use sha2::{Digest, Sha256};
        let physical = left.preparation_digests().0;
        if physical != right.preparation_digests().0 {
            return Err("position pair physical prompts differ".into());
        }
        let mut hash = Sha256::new();
        hash.update(b"spiraltorch.suffix_position_pair.physical_prompt.v1\0");
        hash.update(physical);
        let plan = CausalLmBoundRoleContinuationPlan {
            targets: vec![CausalLmBoundRoleContinuationTarget {
                token_id: target,
                foil_id: None,
            }],
        };
        Ok(Self {
            prompt: format!("sha256:{:x}", hash.finalize()),
            cases: [
                left.prepare_continuation(&plan)?,
                right.prepare_continuation(&plan)?,
            ],
        })
    }

    pub fn prompt_id(&self) -> &str {
        &self.prompt
    }

    pub fn role_logits(
        &self,
        a: &NativeCausalLmBoundRoleArtifact,
    ) -> CausalLmResult<[Vec<f32>; 2]> {
        let project =
            |c: &NativeCausalLmPreparedBoundRoleContinuation| a.role_logits(c.point(1)?.0);
        Ok([project(&self.cases[0])?, project(&self.cases[1])?])
    }
}
