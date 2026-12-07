//! Training-time objectives on the actual bound readout. No label or group is passed to decoding.
use super::CausalLmResult;
use st_tensor::classification::{BoundPairComponent, RivalCrossEntropy};

#[derive(Clone, Copy, Debug, serde::Deserialize)]
#[serde(untagged, deny_unknown_fields)]
pub enum CausalLmBoundRoleObjective {
    Rival(RivalCrossEntropy),
    BoundPair { bound_pair: BoundPairComponent },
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
        if let Self::Rival(r) = self {
            r.validate(vocabulary)?;
        }
        Ok(())
    }
}
