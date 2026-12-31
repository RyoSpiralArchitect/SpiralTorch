// SPDX-License-Identifier: AGPL-3.0-or-later
//! Pure Golden Retriever consensus, without a worker pool or a global runtime.

use crate::PureResult;
use st_core::backend::unison_heuristics::RankKind;
use st_core::ops::rank_entry::RankPlan;
use st_tensor::{Tensor, TensorError};

pub(crate) fn golden_barycenter_invalid(message: &str) -> TensorError {
    TensorError::IoError {
        message: format!("golden_z_barycenter: {message}"),
    }
}

pub(crate) fn golden_barycenter_shape(partials: &[Tensor]) -> PureResult<(usize, usize)> {
    if partials.is_empty() {
        return Err(TensorError::EmptyInput("golden_z_barycenter"));
    }
    let shape = partials[0].shape();
    for tensor in partials.iter().skip(1) {
        if tensor.shape() != shape {
            return Err(TensorError::ShapeMismatch {
                left: shape,
                right: tensor.shape(),
            });
        }
    }
    Ok(shape)
}

pub(crate) fn golden_barycenter_plan_parameters(
    rows: usize,
    cols: usize,
    rank: u32,
    plan: &RankPlan,
) -> PureResult<(u32, f32)> {
    let invalid = golden_barycenter_invalid;
    if rows == 0 || cols == 0 {
        return Err(invalid("a rank plan cannot describe an empty tensor"));
    }
    let rows_u32 = u32::try_from(rows).map_err(|_| invalid("rows exceed u32"))?;
    let cols_u32 = u32::try_from(cols).map_err(|_| invalid("columns exceed u32"))?;
    let effective_rank = rank.max(1).min(cols_u32);
    plan.validate()
        .map_err(|error| invalid(&error.to_string()))?;
    if plan.kind != RankKind::TopK {
        return Err(invalid("plan rank kind must be topk"));
    }
    if (plan.rows, plan.cols, plan.k) != (rows_u32, cols_u32, effective_rank) {
        return Err(invalid(&format!(
            "plan shape/rank ({}, {}, {}) does not match ({rows_u32}, {cols_u32}, {effective_rank})",
            plan.rows, plan.cols, plan.k
        )));
    }
    let tile_cols = plan
        .fft_plan()
        .map_err(|error| invalid(&error.to_string()))?
        .tile_cols();
    let guard = ((tile_cols as f32).log2() / rank.max(1) as f32).tanh();
    Ok((effective_rank, guard))
}

// A rank plan supplies the guard; the reduction itself is a host mean.
pub(crate) fn guarded_mean(
    partials: &[Tensor],
    rank: u32,
    plan: &RankPlan,
) -> PureResult<(Tensor, u32, f32)> {
    let (rows, cols) = golden_barycenter_shape(partials)?;
    let invalid = golden_barycenter_invalid;
    if rows == 0 || cols == 0 {
        return Err(invalid("a rank plan cannot describe an empty tensor"));
    }

    let (effective_rank, guard) = golden_barycenter_plan_parameters(rows, cols, rank, plan)?;

    let tensor =
        st_tensor::mean_tensors_scaled(partials, 1.0 + guard).map_err(|error| match error {
            TensorError::InvalidValue {
                label: "mean_tensors_partials_must_be_finite",
            } => invalid("partials must be finite"),
            TensorError::NonFiniteValue { .. } => invalid("result exceeds finite float32 range"),
            other => other,
        })?;
    Ok((tensor, effective_rank, guard))
}
