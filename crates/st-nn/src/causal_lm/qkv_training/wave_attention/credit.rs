// SPDX-License-Identifier: AGPL-3.0-or-later
//! Credit assignment by the position of a query, not by its attended key,
//! its supervised label or the position of a lagged projection.
use super::*;
use std::ops::Range;

pub(super) enum QueryCredit<'a> {
    All,
    Span(Range<usize>),
    Partition(&'a [usize], &'a mut Vec<f32>),
}

/// One full objective pullback, with additional independently reduced
/// geometry derivatives for a partition of the edit's query rows.
#[derive(Debug)]
pub struct CausalLmWavePartitionGradient {
    pub full: CausalLmWaveGradient,
    /// Strictly increasing exclusive end positions. The first span starts at 0.
    pub row_ends: Vec<usize>,
    /// Row-major [spans, heads, 3]. The whole gradient is not computed
    /// by summing these already rounded f32 values.
    pub span_geometry: Vec<f32>,
}

#[derive(Clone, Debug, Serialize)]
pub struct CausalLmWaveRowDecision {
    /// Half-open range of query positions in the edit prompt.
    pub row_start: usize,
    pub row_end: usize,
    /// Raw [heads, 3] credit before head selection and projection.
    pub geometry_gradient: Vec<f32>,
    #[serde(flatten)]
    pub decision: CausalLmWaveDecision,
}

impl NativeCausalLmWaveAttention {
    /// Query spans must be complete and nonempty. Omission selects the
    /// original full-gradient interface, never a partial or clipped span.
    pub fn checked_credit_rows(
        tokens: usize,
        start: Option<usize>,
        end: Option<usize>,
    ) -> CausalLmResult<Option<Range<usize>>> {
        match (start, end) {
            (None, None) => Ok(None),
            (Some(i), Some(j)) if i < j && j <= tokens => Ok(Some(i..j)),
            _ => Err("expected 0 <= row_start < row_end <= prompt length".into()),
        }
    }

    /// The geometry derivative of using a second copy of the coefficients
    /// on just these queries, evaluated at equality. Loss, contrast and the
    /// QKV derivative still use every row with the original deployed scores.
    pub fn indexed_row_gradients(
        &self,
        ids: &[usize],
        target: usize,
        alternative: usize,
        rows: Range<usize>,
    ) -> CausalLmResult<CausalLmWaveGradient> {
        Self::checked_credit_rows(ids.len(), Some(rows.start), Some(rows.end))?;
        self.indexed_pullback(ids, target, alternative, QueryCredit::Span(rows))
    }

    /// Attribute all queries to consecutive intervals in a single decoder
    /// forward and backward pass. For three tokens, `[2, 3]` separates history
    /// from the final query. This measures credit; it performs no update.
    pub fn indexed_partition_gradients(
        &self,
        ids: &[usize],
        target: usize,
        alternative: usize,
        row_ends: &[usize],
    ) -> CausalLmResult<CausalLmWavePartitionGradient> {
        let count = st_kernel_contracts::attention::linear_pair_span_count::<3>(
            self.head_count(),
            ids.len(),
            row_ends,
        )
        .map_err(|_| {
            "expected increasing row ends covering the prompt and at most 65536 span coefficients"
        })?;
        let mut spans = Vec::new();
        let full = self.indexed_pullback(
            ids,
            target,
            alternative,
            QueryCredit::Partition(row_ends, &mut spans),
        )?;
        if spans.len() != count {
            return Err("unreached wave query partition derivative".into());
        }
        Ok(CausalLmWavePartitionGradient {
            full,
            row_ends: row_ends.to_vec(),
            span_geometry: spans,
        })
    }

    /// Propose a shared AmegaHypergrad step using only the selected query
    /// credit. The candidate must pass both ordinary *whole-prompt* checks.
    /// This does not create per-position parameters or mask inference.
    pub fn step_guarded_indexed_rows(
        &mut self,
        edit: CausalLmWavePair<'_>,
        control: CausalLmWavePair<'_>,
        policy: CausalLmWaveGuard<'_>,
        rows: Range<usize>,
    ) -> CausalLmResult<CausalLmWaveRowDecision> {
        self.admit_guard(edit, control, policy)?;
        let g =
            self.indexed_row_gradients(edit.ids, edit.target, edit.alternative, rows.clone())?;
        let geometry_gradient = g.geometry.data().to_vec();
        let decision = self.apply_guarded_gradient(edit, control, policy, g)?;
        Ok(CausalLmWaveRowDecision {
            row_start: rows.start,
            row_end: rows.end,
            geometry_gradient,
            decision,
        })
    }
}
