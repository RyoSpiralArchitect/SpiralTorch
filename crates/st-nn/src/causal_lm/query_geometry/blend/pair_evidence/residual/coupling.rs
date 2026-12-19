// SPDX-License-Identifier: AGPL-3.0-or-later
//! Supervised coupling of two causal selector reads with frozen pair evidence.
use super::*;

const LIMIT: f64 = 8.;

fn features(last: f32, anchor: f32, interaction: bool) -> [f64; 4] {
    // Smooth saturation keeps the sign but does not amplify arbitrarily small cues.
    let lift = |s: f64| s / (s * s + 0.25 * 0.25).sqrt();
    let x = lift(f64::from(last));
    let y = lift(f64::from(anchor));
    let last = if interaction {
        x * y
    } else {
        (x * x + y * y) / 2.
    };
    [1., x, y, last]
}

fn dot(x: [f64; 4], w: [f64; 4]) -> f64 {
    x.into_iter().zip(w).map(|(a, b)| a * b).sum()
}

fn project(w: [f64; 4]) -> [f64; 4] {
    // Euclidean projection onto the l1 ball by a shared soft threshold.
    let mut sorted = w.map(f64::abs);
    if sorted.iter().sum::<f64>() <= LIMIT {
        return w;
    }
    sorted.sort_unstable_by(|a, b| b.total_cmp(a));
    let mut excess = -LIMIT;
    let mut threshold = 0_f64;
    for (i, v) in sorted.into_iter().enumerate() {
        excess += v;
        threshold = threshold.max(excess / (i + 1) as f64);
    }
    w.map(|v| v.signum() * (v.abs() - threshold).max(0.))
}

fn validate_anchors(rows: usize, anchors: &[f32]) -> CausalLmResult<()> {
    if anchors.len() != rows || !anchors.iter().all(|x| x.abs() <= 1.000001) {
        return Err("expected one bounded prefix signal per row".into());
    }
    Ok(())
}

impl QueryGeometryBlend {
    /// Learn `[intercept, last, anchor, interaction or radial energy]` from
    /// next-token labels. Each label must belong to one supplied pair.
    #[allow(clippy::too_many_arguments)]
    pub fn fit_pair_coupling(
        &self,
        rows: usize,
        logits: &[f32],
        targets: &[usize],
        pairs: &[usize],
        signals: &[f32],
        anchors: &[f32],
        contrasts: &[f32],
        interaction: bool,
    ) -> CausalLmResult<[f64; 4]> {
        let data = self.evidence(rows, logits, pairs, signals, contrasts)?;
        validate_anchors(rows, anchors)?;
        if targets.len() != rows {
            return Err("expected one paired target per logit row".into());
        }
        let mut indices = Vec::with_capacity(rows);
        for id in targets {
            indices.push(
                pairs
                    .iter()
                    .position(|v| v == id)
                    .ok_or("target not in answer pairs")?,
            );
        }

        // The target pair's total mass is fixed. Full-vocabulary CE therefore
        // has exactly the derivative of the conditional two-token logistic loss.
        // ||feature * contrast||^2 <= 4, so unit steps are 1/L or smaller.
        let mut weights = [0.; 4];
        for _ in 0..128 {
            let mut grad = [0.; 4];
            for (r, &index) in indices.iter().enumerate() {
                let x = features(signals[r], anchors[r], interaction);
                let [i, j] = data.pairs[index / 2];
                let z = &logits[r * data.cols..];
                let v = f64::from(contrasts[r * data.pairs.len() + index / 2]);
                let d = f64::from(z[i]) - f64::from(z[j]) + v * dot(x, weights);
                let sign = if index % 2 == 0 { 1. } else { -1. };
                let margin = sign * d;
                let small = (-margin.abs()).exp();
                let error = if margin >= 0. { small } else { 1. };
                let slope = -sign * v * error / (1. + small);
                for (g, a) in grad.iter_mut().zip(x) {
                    *g += slope * a;
                }
            }
            weights = project(std::array::from_fn(|i| weights[i] - grad[i] / rows as f64));
        }
        data.coupled(anchors, weights, interaction)?;
        Ok(weights)
    }

    /// Apply a saved four-coefficient head without labels or decoder replay.
    #[allow(clippy::too_many_arguments)]
    pub fn coupled_pair_logits(
        &self,
        rows: usize,
        logits: &[f32],
        pairs: &[usize],
        signals: &[f32],
        anchors: &[f32],
        contrasts: &[f32],
        weights: [f64; 4],
        interaction: bool,
    ) -> CausalLmResult<Vec<f32>> {
        let data = self.evidence(rows, logits, pairs, signals, contrasts)?;
        validate_anchors(rows, anchors)?;
        data.coupled(anchors, weights, interaction)
    }
}

impl Evidence<'_> {
    fn coupled(
        &self,
        anchors: &[f32],
        weights: [f64; 4],
        interaction: bool,
    ) -> CausalLmResult<Vec<f32>> {
        if !weights.iter().all(|v| v.is_finite())
            || weights.map(f64::abs).iter().sum::<f64>() > LIMIT + 1e-12
        {
            return Err("expected finite coupling coefficients with l1 norm <= 8".into());
        }
        self.apply_by(|r| {
            (
                dot(features(self.signals[r], anchors[r], interaction), weights),
                1.,
            )
        })
    }
}

#[test]
fn coupling_projection_uses_a_common_threshold() {
    assert_eq!(project([1., -2., 3., 0.]), [1., -2., 3., 0.]);
    assert_eq!(project([7., -5., 1., 0.]), [5., -3., 0., 0.]);
}
