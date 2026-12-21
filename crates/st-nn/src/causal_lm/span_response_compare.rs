//! Same-policy counterfactuals. The only intervention is the delegate readout.
use super::super::span_command::SpanCommandDecision;
use serde::Serialize;

/// Persistent f32-sized cache words for two frontiers, conservatively counting shared
/// state twice. Excludes weights, allocator overhead and temporary vocabulary/decoder rows.
#[derive(Debug, Serialize)]
pub struct CausalLmResponseCompareBudget {
    pub branch_cache_values: usize,
    pub pair_cache_values: usize,
    pub potential_hash_values: usize,
    pub max_hash_values: usize,
}
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct CausalLmResponseTrajectory {
    pub token_ids: Vec<usize>,
    pub finish_reason: &'static str,
    /// SHA-256 of all f32 little-endian score bytes at each *own* free history.
    pub logit_sha256: Option<Vec<String>>,
}
#[derive(Debug, Serialize)]
pub struct CausalLmResponseComparison {
    pub schema: &'static str,
    pub route_id: String,
    pub response_id: String,
    pub raw_policy_id: String,
    pub deployed_policy_id: String,
    /// Decision of the fixed gate before optionally attaching the response.
    pub command: SpanCommandDecision,
    pub response_applied: bool,
    /// Count includes the first position at which token selections differ.
    pub shared_history_steps: usize,
    /// One-based token decision, not the first changed logit row.
    pub first_different_token: Option<usize>,
    pub budget: CausalLmResponseCompareBudget,
    pub raw: CausalLmResponseTrajectory,
    pub deployed: CausalLmResponseTrajectory,
}
