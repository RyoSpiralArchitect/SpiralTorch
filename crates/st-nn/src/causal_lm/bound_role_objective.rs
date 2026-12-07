//! Training-time objectives on the actual bound readout. No label or group is passed to decoding.
use super::{CausalLmBoundRoleContinuationPlan, CausalLmResult};
use st_tensor::classification::{BoundPairComponent, RivalCrossEntropy};

#[derive(Clone, Copy, Debug, serde::Deserialize)]
#[serde(untagged, deny_unknown_fields)]
pub enum CausalLmBoundRoleObjective {
    Rival(RivalCrossEntropy),
    /// Replace full CE with the rival mixture on exactly one one-based decision.
    RivalAt {
        at_decision: usize,
        competition: RivalCrossEntropy,
    },
    BoundPair {
        bound_pair: BoundPairComponent,
    },
}

impl CausalLmBoundRoleObjective {
    pub const MAX_JSON_BYTES: usize = 256;

    pub fn from_json(bytes: &[u8]) -> CausalLmResult<Self> {
        if bytes.len() > Self::MAX_JSON_BYTES {
            return Err("bound role objective exceeds byte budget".into());
        }
        let value: Self = serde_json::from_slice(bytes)?;
        value.validate(usize::MAX)?;
        Ok(value)
    }

    pub(super) fn validate(self, vocabulary: usize) -> CausalLmResult<()> {
        match self {
            Self::Rival(r) => r.validate(vocabulary)?,
            Self::RivalAt {
                at_decision,
                competition,
            } => {
                if !(1..=CausalLmBoundRoleContinuationPlan::MAX_STEPS).contains(&at_decision) {
                    return Err("bound role objective decision outside 1..=32".into());
                }
                competition.validate(vocabulary)?;
            }
            Self::BoundPair { .. } => {}
        }
        Ok(())
    }

    pub(super) fn admit_target_count(self, count: usize) -> CausalLmResult<()> {
        if matches!(self, Self::RivalAt { at_decision, .. } if at_decision > count) {
            return Err("bound role objective decision missing from continuation".into());
        }
        Ok(())
    }

    pub(super) fn rival_for(self, decision: usize) -> Option<RivalCrossEntropy> {
        match self {
            Self::Rival(r) => Some(r),
            Self::RivalAt {
                at_decision,
                competition,
            } if at_decision == decision => Some(competition),
            _ => None,
        }
    }
}
