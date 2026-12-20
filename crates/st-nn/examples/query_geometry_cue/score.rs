// SPDX-License-Identifier: AGPL-3.0-or-later
use crate::fixture::{INNER, VOCAB};
use serde::Serialize;
use st_nn::causal_lm::{CausalLmResult, NativeCausalLm, QueryGeometryRouter};

#[derive(Serialize)]
pub(super) struct Prediction {
    target: usize,
    top: usize,
    tied: bool,
    pub(super) margin: f64,
    pub(super) nll: f64,
    poincare: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    negative_source: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    channel_zero: Option<f64>,
    pub(super) logits: Vec<f64>,
}

impl Prediction {
    pub(super) fn first(&self) -> Option<f64> {
        self.poincare.or(self.negative_source).or(self.channel_zero)
    }
}

pub(super) fn predict<const V: usize>(
    raw: &[f32],
    target: usize,
    channel_zero: Option<f64>,
    signed: bool,
) -> CausalLmResult<Prediction> {
    if raw.len() != V
        || target >= V
        || !raw.iter().all(|x| x.is_finite())
        || channel_zero.is_some_and(|p| !(0.0..=1.0).contains(&p))
    {
        return Err("invalid decoder output".into());
    }
    let logits: Vec<_> = raw.iter().copied().map(f64::from).collect();
    let mut top = 0;
    let mut other = f64::NEG_INFINITY;
    for (id, &x) in logits.iter().enumerate() {
        if x > logits[top] {
            top = id;
        }
        if id != target {
            other = other.max(x);
        }
    }
    let max = logits[top];
    let tied = logits.iter().filter(|&&x| x == max).count() > 1;
    let margin = logits[target] - other;
    let nll = (max - logits[target]) + logits.iter().map(|x| (x - max).exp()).sum::<f64>().ln();
    Ok(Prediction {
        target,
        top,
        tied,
        margin,
        nll,
        poincare: channel_zero.filter(|_| V == VOCAB && !signed),
        negative_source: channel_zero.filter(|_| V == VOCAB && signed),
        channel_zero: channel_zero.filter(|_| V != VOCAB),
        logits,
    })
}

#[derive(Serialize)]
pub struct Evaluation {
    pub mean_nll: f64,
    top1: usize,
    ties: usize,
    pub unique: usize,
    pub complete_pairs: usize,
    pub max_cue_logit_delta: f64,
    min_inner_poincare_advantage: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    min_inner_negative_source_advantage: Option<f64>,
    // Ordered as in Fixture.test, two cues per otherwise identical prompt.
    predictions: Vec<Prediction>,
}

impl Evaluation {
    pub fn min_margin(&self) -> f64 {
        self.predictions
            .iter()
            .map(|p| p.margin)
            .fold(f64::INFINITY, f64::min)
    }

    pub fn min_inner_advantage(&self) -> Option<f64> {
        self.min_inner_poincare_advantage
            .or(self.min_inner_negative_source_advantage)
    }
}

pub(super) fn predictions<const N: usize>(
    model: &NativeCausalLm,
    gate: Option<&QueryGeometryRouter>,
    test: &[[usize; N]],
) -> CausalLmResult<Vec<Prediction>> {
    predictions_for::<VOCAB, N>(model, gate, test)
}

pub(super) fn predictions_for<const V: usize, const N: usize>(
    model: &NativeCausalLm,
    gate: Option<&QueryGeometryRouter>,
    test: &[[usize; N]],
) -> CausalLmResult<Vec<Prediction>> {
    let signed = gate.is_some_and(|g| g.source_axis().is_some() || g.uses_source_energy());
    let mut predictions = Vec::with_capacity(test.len());
    for row in test {
        let (&target, prompt) = row.split_last().unwrap();
        let prediction = if let Some(gate) = gate {
            let read = gate.forward(prompt, [1, prompt.len()], true)?;
            // [batch=1, heads=1, time, components=2], read token only.
            let p = f64::from(read.weights[2 * (prompt.len() - 1)]);
            predict::<V>(read.logits.data(), target, Some(p), signed)?
        } else {
            predict::<V>(model.next_token_logits(prompt)?.data(), target, None, false)?
        };
        predictions.push(prediction);
    }
    Ok(predictions)
}

pub fn evaluate<const N: usize>(
    model: &NativeCausalLm,
    gate: Option<&QueryGeometryRouter>,
    test: &[[usize; N]],
) -> CausalLmResult<Evaluation> {
    let signed = gate.is_some_and(|g| g.source_axis().is_some() || g.uses_source_energy());
    let predictions = predictions(model, gate, test)?;
    let count = predictions.len();
    assert_eq!(count, 24);
    let mut complete_pairs = 0;
    let mut max_cue_logit_delta = 0.0_f64;
    let mut min_delta: Option<f64> = None;
    for (i, pair) in predictions.chunks_exact(2).enumerate() {
        assert_eq!(test[2 * i][0], INNER);
        assert_eq!(&test[2 * i][1..N - 1], &test[2 * i + 1][1..N - 1]);
        complete_pairs += usize::from(pair.iter().all(|p| p.margin > 0.));
        for (a, b) in pair[0].logits.iter().zip(&pair[1].logits) {
            max_cue_logit_delta = max_cue_logit_delta.max((a - b).abs());
        }
        if let (Some(a), Some(b)) = (pair[0].first(), pair[1].first()) {
            let delta = a - b;
            min_delta = Some(min_delta.map_or(delta, |v| v.min(delta)));
        }
    }
    Ok(Evaluation {
        mean_nll: predictions.iter().map(|p| p.nll).sum::<f64>() / count as f64,
        top1: predictions.iter().filter(|p| p.top == p.target).count(),
        ties: predictions.iter().filter(|p| p.tied).count(),
        unique: predictions.iter().filter(|p| p.margin > 0.).count(),
        complete_pairs,
        max_cue_logit_delta,
        min_inner_poincare_advantage: min_delta.filter(|_| !signed),
        min_inner_negative_source_advantage: min_delta.filter(|_| signed),
        predictions,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ties_are_not_strict_success_and_nll_uses_all_tokens() {
        let p = predict::<VOCAB>(&[1e6; VOCAB], 0, None, false).unwrap();
        assert_eq!((p.top, p.tied, p.margin), (0, true, 0.));
        assert_eq!(p.nll, (VOCAB as f64).ln());
        let mut raw = [0.; VOCAB];
        raw[VOCAB - 1] = 1000.;
        let p = predict::<VOCAB>(&raw, 1, None, false).unwrap();
        assert_eq!(
            (p.top, p.tied, p.margin, p.nll),
            (VOCAB - 1, false, -1000., 1000.)
        );
    }
}
