//! A two-example, role-only transaction. Intermediate evidence is opt-in.
use super::{
    CausalLmBoundRoleNllCase, CausalLmBoundRoleNllPlan, CausalLmBoundRoleNllReport,
    CausalLmBoundRoleObjective, CausalLmResult, NativeCausalLmBoundRoleArtifact,
};
use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Debug, Eq, PartialEq, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum CausalLmDoubletAssignment {
    Ordered,
    MaxTotalMargin,
}

#[derive(Clone, Copy, Debug, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum CausalLmDoubletPolicy {
    Shared {
        objective: Option<CausalLmBoundRoleObjective>,
    },
    MatchedOutside {
        at_decision: usize,
        rivals: [u32; 2],
        assignment: CausalLmDoubletAssignment,
    },
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CausalLmRoleDoubletPlan {
    /// Per-step budget. The final artifact may be up to twice this distance from its origin.
    pub max_distance: f64,
    pub policy: CausalLmDoubletPolicy,
    #[serde(default)]
    pub observe_intermediate: bool,
}

impl CausalLmRoleDoubletPlan {
    pub const MAX_JSON_BYTES: usize = 512;
    pub fn from_json(bytes: &[u8]) -> CausalLmResult<Self> {
        if bytes.len() > Self::MAX_JSON_BYTES {
            return Err("doublet plan exceeds byte budget".into());
        }
        Ok(serde_json::from_slice(bytes)?)
    }
    pub(super) fn single(&self) -> CausalLmResult<CausalLmBoundRoleNllPlan> {
        let p = CausalLmBoundRoleNllPlan {
            cases: vec![CausalLmBoundRoleNllCase {
                role_release: None,
                guard_only: false,
                protect_foils: false,
            }],
            max_distance: self.max_distance,
        };
        p.admit_case_count(1)?;
        Ok(p)
    }
}

#[derive(Debug, Serialize)]
pub struct CausalLmMatchedOutsideAssignment {
    pub at_decision: usize,
    pub assignment: CausalLmDoubletAssignment,
    pub bound_ids: [usize; 2],
    pub targets: [usize; 2],
    pub rivals: [u32; 2],
    pub target_logits: [f64; 2],
    /// Rows correspond to examples; columns follow the declared rival order.
    pub rival_logits: [[f64; 2]; 2],
    /// Sum of rival-minus-gold margins, swapped minus ordered, at one common artifact.
    pub swap_gain: f64,
    pub assigned: [u32; 2],
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum CausalLmRoleDoubletStatus {
    FirstRefused,
    SecondRefused,
    ReturnedToOrigin,
    Accepted,
}

#[derive(Debug, Serialize)]
pub struct CausalLmRoleDoubletReport {
    pub schema: &'static str,
    pub origin_artifact_id: String,
    pub candidate_artifact_id: Option<String>,
    pub preparations: [String; 2],
    pub max_distance: f64,
    pub status: CausalLmRoleDoubletStatus,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub assignment: Option<CausalLmMatchedOutsideAssignment>,
    pub first: CausalLmBoundRoleNllReport,
    pub second: Option<CausalLmBoundRoleNllReport>,
    /// Serialized first candidate for audits only. Never returned as the final artifact.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub intermediate_json: Option<String>,
}

pub struct CausalLmRoleDoubletUpdate {
    pub report: CausalLmRoleDoubletReport,
    pub artifact: Option<NativeCausalLmBoundRoleArtifact>,
}
