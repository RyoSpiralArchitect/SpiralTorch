// SPDX-License-Identifier: AGPL-3.0-or-later
//! Reduce one pair-bias VJP into a global gradient and a partition of the
//! queries. Never subtract or add already rounded f32 span gradients.
use super::{
    finite, zeros, AttentionError, AttentionGradients, AttentionSpec, Ratios, ScoreDerivative,
    ScorePullback, Sum,
};
use crate::attention::product;

/// Coefficient credit for the full input and each consecutive query span.
/// Rows at a common position in different batch items contribute to the
/// same span. Both buffers are row-major, without per-slot adjoints.
#[derive(Clone, Debug)]
pub struct LinearPairCredit {
    /// [heads, features], reduced before rounding.
    pub total: Vec<f32>,
    /// [spans, heads, features], each reduced independently.
    pub by_span: Vec<f32>,
}

/// Validate query-relative exclusive end positions and count additional
/// reduction lanes before a caller allocates the attention field. The first
/// span starts at zero and the last must end at the local query length.
pub fn linear_pair_span_count<const N: usize>(
    heads: usize,
    queries: usize,
    ends: &[usize],
) -> Result<usize, AttentionError> {
    if heads == 0
        || queries == 0
        || !(1..=64).contains(&N)
        || ends.is_empty()
        || ends.len() > queries
        || ends.len() > 1 << 16
        || ends[0] == 0
        || ends.last() != Some(&queries)
        || ends.windows(2).any(|w| w[0] >= w[1])
    {
        return Err(AttentionError::Shape);
    }
    let count = product(&[heads, N, ends.len()])?;
    if count > 1 << 16 {
        return Err(AttentionError::Length);
    }
    Ok(count)
}

/// Same forward and QKV derivative as [`super::linear_pair_attention_vjp_reference`].
/// Also report the credit of each query interval at the same weights.
/// `ends` partitions the query axis, *not* the attended keys or the absolute
/// positions of a causal mask. At most 2^16 extra scalar lanes are allowed.
/// Ambiguous lanes share the existing exact replay traversal and limits.
#[allow(clippy::too_many_arguments)]
pub fn linear_pair_attention_partition_vjp_reference<const N: usize>(
    spec: AttentionSpec,
    query: &[f32],
    key: &[f32],
    value: &[f32],
    pair_bias: &[f32],
    features: &[f32],
    upstream: &[f32],
    lag: usize,
    ends: &[usize],
) -> Result<(AttentionGradients, LinearPairCredit), AttentionError> {
    pullback::<N>(
        spec,
        query,
        key,
        value,
        pair_bias,
        features,
        upstream,
        lag,
        Some(ends),
    )
}

#[allow(clippy::too_many_arguments)]
pub(super) fn pullback<const N: usize>(
    spec: AttentionSpec,
    query: &[f32],
    key: &[f32],
    value: &[f32],
    pair_bias: &[f32],
    features: &[f32],
    upstream: &[f32],
    lag: usize,
    ends: Option<&[usize]>,
) -> Result<(AttentionGradients, LinearPairCredit), AttentionError> {
    let [batch, heads, queries, _] = spec.query_shape();
    if batch == 0 || heads == 0 || queries == 0 || !(1..=64).contains(&N) {
        return Err(AttentionError::Shape);
    }
    let keys = spec.keys();
    let parameters = product(&[heads, N])?;
    if parameters > 1 << 20 || features.len() != product(&[batch, queries, keys, N])? {
        return Err(AttentionError::Length);
    }
    let extra = match ends {
        Some(ends) => linear_pair_span_count::<N>(heads, queries, ends)?,
        None => 0,
    };
    let scores = ScorePullback::new(
        spec,
        query,
        key,
        value,
        None,
        Some(pair_bias),
        upstream,
        lag,
    )?;
    if !features.iter().all(|v| v.is_finite()) {
        return Err(AttentionError::NonFinite);
    }
    let mut lanes = zeros::<Ratios>(parameters + extra)?;
    let mut budget = super::rounding::ReplayBudget::default();
    let mut retained = zeros::<bool>(if ends.is_some() { heads } else { 0 })?;
    let mut row = vec![Sum::default(); N];
    let mut span = None;
    let mut contract = |s: ScoreDerivative<'_>, totals: &mut [Ratios], replay: bool| {
        let context = s.row / queries;
        let head = context % heads;
        let q = s.row % queries;
        let offset = ((context / heads) * queries + q) * keys * N;
        if s.slot == 0 {
            span = ends.map(|ends| (1 + ends.partition_point(|&e| e <= q)) * parameters);
            // An isolated pull masks features, not softmax masses. Propagate
            // the first retained row to this head's spans only, including
            // earlier ones, so exact zero keeps the reference sign.
            if span.is_some() && !replay && s.raw.is_some() && !retained[head] {
                retained[head] = true;
                for block in totals[parameters..].chunks_exact_mut(parameters) {
                    for lane in &mut block[head * N..(head + 1) * N] {
                        lane.note_masked_raw();
                    }
                }
            }
        }
        for (j, acc) in row.iter_mut().enumerate() {
            let lane = head * N + j;
            let global = !replay || totals[lane].replaying();
            let part = span
                .map(|base| base + lane)
                .filter(|&i| !replay || totals[i].replaying());
            if !global && part.is_none() {
                continue;
            }
            let origin = features[offset + j];
            let x = features[offset + s.slot * N + j];
            if x != origin {
                acc.add_scaled(s.numerator, f64::from(x));
                acc.add_scaled(s.numerator, -f64::from(origin));
            }
            if s.last_visible {
                // Both reductions see the same undivided expansion. Only
                // lanes flagged by prepare() participate in a replay.
                let mut add = |i: usize| {
                    totals[i].add(&mut budget, acc, s.square, s.raw, |raw| {
                        raw.contract(|k| features[offset + k * N + j])
                    })
                };
                if global {
                    add(lane)?;
                }
                if let Some(i) = part {
                    add(i)?;
                }
                acc.clear();
            }
        }
        Ok(())
    };
    let direct = scores.visit_with_qkv(|s| contract(s, &mut lanes, false))?;
    let mut replay = false;
    for sum in &mut lanes {
        replay |= sum.prepare();
    }
    if replay {
        scores.visit::<true>(|s| contract(s, &mut lanes, true))?;
    }
    let mut values = lanes.into_iter().map(|s| finite(s.finish()?));
    let total = values.by_ref().take(parameters).collect::<Result<_, _>>()?;
    let by_span = values.collect::<Result<_, _>>()?;
    Ok((direct, LinearPairCredit { total, by_span }))
}
