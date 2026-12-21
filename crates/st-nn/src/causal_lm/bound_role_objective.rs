//! Training-time objectives on the actual bound readout. No label or group is passed to decoding.
use super::{CausalLmBoundRoleContinuationPlan, CausalLmResult};
use st_tensor::classification::{BoundOutsideRival, BoundPairComponent, RivalCrossEntropy};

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
    /// Use the observed-pair partition only at this one-based decision.
    /// All other targets contribute ordinary full-vocabulary CE and gradients.
    BoundPairAt {
        at_decision: usize,
        bound_pair: BoundPairComponent,
    },
    /// Conditional on the bound pair plus an outside rival if gold is in the pair;
    /// conditional on the unchanged complement otherwise. No inference mask.
    OutsideRivalAt {
        at_decision: usize,
        outside_rival: BoundOutsideRival,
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
        if self
            .selected_decision()
            .is_some_and(|i| !(1..=CausalLmBoundRoleContinuationPlan::MAX_STEPS).contains(&i))
        {
            return Err("bound role objective decision outside 1..=32".into());
        }
        match self {
            Self::Rival(r) => r.validate(vocabulary)?,
            Self::RivalAt { competition, .. } => competition.validate(vocabulary)?,
            Self::OutsideRivalAt { outside_rival, .. } => outside_rival.validate(vocabulary)?,
            Self::BoundPair { .. } | Self::BoundPairAt { .. } => {}
        }
        Ok(())
    }

    pub(super) fn admit_target_count(self, count: usize) -> CausalLmResult<()> {
        if self.selected_decision().is_some_and(|i| i > count) {
            return Err("bound role objective decision missing from continuation".into());
        }
        Ok(())
    }

    fn selected_decision(self) -> Option<usize> {
        match self {
            Self::RivalAt { at_decision, .. }
            | Self::BoundPairAt { at_decision, .. }
            | Self::OutsideRivalAt { at_decision, .. } => Some(at_decision),
            _ => None,
        }
    }

    pub(super) fn bound_pair_for(self, decision: usize) -> Option<BoundPairComponent> {
        match self {
            Self::BoundPair { bound_pair } => Some(bound_pair),
            Self::BoundPairAt {
                at_decision,
                bound_pair,
            } if at_decision == decision => Some(bound_pair),
            Self::OutsideRivalAt { at_decision, .. } if at_decision == decision => {
                Some(BoundPairComponent::Conditional)
            }
            _ => None,
        }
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
