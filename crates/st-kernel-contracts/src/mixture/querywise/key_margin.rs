// SPDX-License-Identifier: AGPL-3.0-or-later
//! Protect the selected expert's leading attention slot without discarding the mixture.
use super::{
    unique_peak, AttentionError, AttentionSpec, QuerywiseMixtureForward, QuerywiseSelection,
};
use crate::attention::{score, AttentionMask};
use crate::mixture::MAX_COMPONENTS;

#[cfg(test)]
mod tests;

/// Fraction of the selected expert's first-to-second attention score gap to retain.
#[derive(Clone, Copy, Debug)]
pub struct KeyMargin(f64);

impl KeyMargin {
    pub fn new(retain: f64) -> Result<Self, &'static str> {
        if !(retain > 0. && retain <= 1.) {
            return Err("expected key margin fraction in (0, 1]");
        }
        Ok(Self(retain))
    }
}

impl QuerywiseMixtureForward {
    /// Inference only. Interpolate the soft router toward its unique winner
    /// just enough to protect the winner's top visible slot. No extra Z bias.
    /// A tied router, tied winning scores or single visible slot stays soft.
    /// Scores use the same f32 scale, mask, key lag and addition as attention.
    pub fn into_key_margin(
        self,
        spec: AttentionSpec,
        query: &[f32],
        key: &[f32],
        lag: usize,
        margin: KeyMargin,
    ) -> Result<QuerywiseSelection, AttentionError> {
        let [b, h, q, s, k] = self.spec.shape();
        if spec.pair_bias_shape() != [b, h, q, s] {
            return Err(AttentionError::BiasShape);
        }
        if query.len() != spec.query_shape().iter().product::<usize>()
            || key.len() != spec.key_shape().iter().product::<usize>()
        {
            return Err(AttentionError::Length);
        }
        if lag != 0 && spec.mask() == AttentionMask::None {
            return Err(AttentionError::KeyLagMask);
        }
        if !query.iter().chain(key).all(|x| x.is_finite()) {
            return Err(AttentionError::NonFinite);
        }
        let inner = self.selection_inner();
        let mut weights = inner.weights;
        let mut output = inner.output;
        let mut base = Vec::with_capacity(s);
        for (row, w) in weights.chunks_exact_mut(k).enumerate() {
            let Some(expert) = unique_peak(w) else {
                continue;
            };
            let visible = match spec.mask() {
                AttentionMask::None => s,
                AttentionMask::Causal { query_offset } => query_offset + row % q + 1,
            };
            if visible < 2 {
                continue;
            }
            let start = row * s;
            let components = &inner.input[start * k..(start + s) * k];
            let out = &mut output[start..start + s];
            base.clear();
            for j in 0..visible {
                base.push(score(
                    spec,
                    query,
                    key,
                    (None, None),
                    row,
                    (row / q * s + j, j),
                    lag,
                )?);
            }
            preserve(w, expert, components, &base, out, margin)?;
        }
        Ok(QuerywiseSelection { weights, output })
    }
}

fn preserve(
    weights: &mut [f32],
    expert: usize,
    components: &[f32],
    base: &[f32],
    out: &mut [f32],
    margin: KeyMargin,
) -> Result<(), AttentionError> {
    let k = weights.len();
    let hard = |j: usize| base[j] + components[j * k + expert];
    let mut best = 0;
    let mut second = f32::NEG_INFINITY;
    for (j, &qk) in base.iter().enumerate() {
        let h = hard(j);
        if !h.is_finite() || !(qk + out[j]).is_finite() {
            return Err(AttentionError::NonFinite);
        }
        if j != 0 {
            if h > hard(best) {
                second = hard(best);
                best = j;
            } else {
                second = second.max(h);
            }
        }
    }
    if hard(best) == second {
        return Ok(());
    }
    let top = f64::from(hard(best));
    let target = (margin.0 * (top - f64::from(second))).max(f64::from(f32::from_bits(1)));
    let soft = |j: usize| f64::from(base[j] + out[j]);
    // Each competitor gives one lower bound on the same mixing coefficient.
    let mut pull = 0f64;
    for j in 0..base.len() {
        let gap = soft(best) - soft(j);
        if j != best && gap < target {
            pull = pull.max((target - gap) / (top - f64::from(hard(j)) - gap));
        }
    }
    if pull == 0. {
        return Ok(());
    }
    let mut original = [0.; MAX_COMPONENTS];
    original[..k].copy_from_slice(weights);
    // Recompute from the returned f32 weights. Check the actual narrowed score
    // gap, not just its affine prediction. Use the exact endpoint as a bound.
    for alpha in [pull, (pull + 8. * f64::from(f32::EPSILON)).min(1.)] {
        if alpha >= 1. {
            break;
        }
        for (i, w) in weights.iter_mut().enumerate() {
            *w = ((1. - alpha) * f64::from(original[i]) + if i == expert { alpha } else { 0. })
                as f32;
        }
        for (dst, values) in out.iter_mut().zip(components.chunks_exact(k)) {
            *dst = values
                .iter()
                .zip(weights.iter())
                .fold(0., |s, (v, w)| s + v * w);
        }
        let score_at = |j: usize| f64::from(base[j] + out[j]);
        if out.iter().all(|v| v.is_finite())
            && (0..base.len()).all(|j| {
                score_at(j).is_finite() && (j == best || score_at(best) - score_at(j) >= target)
            })
        {
            return Ok(());
        }
    }
    weights.fill(0.);
    weights[expert] = 1.;
    for (dst, values) in out.iter_mut().zip(components.chunks_exact(k)) {
        *dst = values[expert];
    }
    Ok(())
}
