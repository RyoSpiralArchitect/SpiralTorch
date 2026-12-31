// SPDX-License-Identifier: AGPL-3.0-or-later

//! Scope the auxiliary repetition penalty, never the positive training targets.
//!
//! The original planner owns admission, history, proposal ranking and matching.
//! Only whole active positions may be removed, *after* candidate selection.

use super::zspace_repetition_unlikelihood::{
    select_repetition_unlikelihood_candidates, ZSpaceRepetitionUnlikelihoodAggregate,
    ZSpaceRepetitionUnlikelihoodError, ZSpaceRepetitionUnlikelihoodPosition,
    ZSpaceRepetitionUnlikelihoodRequest, ZSPACE_REPETITION_UNLIKELIHOOD_MAX_SAFE_INTEGER,
};
use serde::{Deserialize, Serialize};
use thiserror::Error;

pub const CONTRACT_VERSION: &str = "spiraltorch.zspace_repetition_scope.v1";

/// Divisor of the sum of retained per-position candidate means.
#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum RepetitionNormalization {
    /// Keep each retained position's original weight, even across microbatches.
    OriginalActive,
    /// Redistribute the auxiliary weight over the remaining positions.
    RetainedActive,
}

#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum RepetitionFilter {
    /// Skip a negative loss when this is the *gold target*, not a candidate.
    ExemptTarget { token_id: u64 },
    /// One boolean per input token, indexed by target (not prediction).
    /// True entries must be supervised and cannot be the first token.
    TargetMask { penalty_mask: Vec<Vec<bool>> },
}

#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct ZSpaceRepetitionScopeRequest {
    pub request: ZSpaceRepetitionUnlikelihoodRequest,
    pub filter: RepetitionFilter,
    pub normalization: RepetitionNormalization,
}

#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct ZSpaceRepetitionScope {
    pub contract_version: &'static str,
    pub normalization: RepetitionNormalization,
    /// Counts from the full, unfiltered v3 request.
    pub original: ZSpaceRepetitionUnlikelihoodAggregate,
    pub excluded_position_count: usize,
    pub active_position_count: usize,
    /// May be positive even when all positions in this microbatch are exempt.
    pub denominator: usize,
    /// Multiply a retained active-position mean by this before applying strength.
    pub mean_scale: f64,
    pub positions: Vec<ZSpaceRepetitionUnlikelihoodPosition>,
}

#[derive(Debug, Error, PartialEq)]
pub enum RepetitionScopeError {
    #[error(transparent)]
    Request(#[from] ZSpaceRepetitionUnlikelihoodError),
    #[error("exempt target token ID exceeds the portable integer limit")]
    TokenLimit,
    #[error("penalty_mask requires exactly one row per sequence")]
    RowCount,
    #[error("penalty_mask row {row} requires exactly one value per input token")]
    Width { row: usize },
    #[error("penalty_mask row {row} target {target} must be a supervised non-initial token")]
    InvalidTarget { row: usize, target: usize },
}

impl RepetitionFilter {
    fn validate(
        &self,
        request: &ZSpaceRepetitionUnlikelihoodRequest,
    ) -> Result<(), RepetitionScopeError> {
        match self {
            Self::ExemptTarget { token_id } => {
                if *token_id > ZSPACE_REPETITION_UNLIKELIHOOD_MAX_SAFE_INTEGER {
                    return Err(RepetitionScopeError::TokenLimit);
                }
            }
            Self::TargetMask { penalty_mask } => {
                if penalty_mask.len() != request.sequences.len() {
                    return Err(RepetitionScopeError::RowCount);
                }
                for (row, (mask, sequence)) in
                    penalty_mask.iter().zip(&request.sequences).enumerate()
                {
                    if mask.len() != sequence.token_ids.len() {
                        return Err(RepetitionScopeError::Width { row });
                    }
                    for (target, &keep) in mask.iter().enumerate() {
                        if keep && (target == 0 || !sequence.label_mask[target]) {
                            return Err(RepetitionScopeError::InvalidTarget { row, target });
                        }
                    }
                }
            }
        }
        Ok(())
    }

    fn retains(&self, position: &ZSpaceRepetitionUnlikelihoodPosition) -> bool {
        match self {
            Self::ExemptTarget { token_id } => position.target_token_id != *token_id,
            Self::TargetMask { penalty_mask } => {
                penalty_mask[position.sequence_index][position.target_index]
            }
        }
    }
}

/// Preserve v3 work/materialization limits and proposal validation, including
/// positions later dropped from the negative loss. Never rewrite label_mask.
pub fn select_scoped_repetition_candidates(
    request: &ZSpaceRepetitionUnlikelihoodRequest,
    filter: &RepetitionFilter,
    normalization: RepetitionNormalization,
) -> Result<ZSpaceRepetitionScope, RepetitionScopeError> {
    let (mut positions, original) = select_repetition_unlikelihood_candidates(request)?;
    filter.validate(request)?;
    positions.retain(|p| filter.retains(p));
    let active_position_count = positions.len();
    let denominator = match normalization {
        RepetitionNormalization::OriginalActive => original.active_position_count,
        RepetitionNormalization::RetainedActive => active_position_count,
    };
    Ok(ZSpaceRepetitionScope {
        contract_version: CONTRACT_VERSION,
        normalization,
        excluded_position_count: original.active_position_count - active_position_count,
        original,
        active_position_count,
        denominator,
        mean_scale: if denominator == 0 {
            0.0
        } else {
            active_position_count as f64 / denominator as f64
        },
        positions,
    })
}

impl ZSpaceRepetitionScopeRequest {
    /// Binding input is a bounded JSON value. Reject positional arrays where
    /// serde would otherwise accept structs without their field names.
    pub fn from_value(value: serde_json::Value) -> Result<Self, String> {
        let request = &value["request"];
        if !request.is_object()
            || !request["config"].is_object()
            || !request["sequences"]
                .as_array()
                .is_some_and(|rows| rows.iter().all(serde_json::Value::is_object))
            || !value["filter"].is_object()
            || !value["normalization"].is_string()
        {
            return Err(
                "expected named request, config, sequences and filter fields and a normalization string"
                    .into(),
            );
        }
        serde_json::from_value(value).map_err(|error| error.to_string())
    }

    pub fn select(&self) -> Result<ZSpaceRepetitionScope, RepetitionScopeError> {
        select_scoped_repetition_candidates(&self.request, &self.filter, self.normalization)
    }
}

#[cfg(test)]
mod tests;
