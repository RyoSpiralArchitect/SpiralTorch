// SPDX-License-Identifier: AGPL-3.0-or-later
//! Calibrate a selective handoff between two frozen vocabulary reads.
use super::*;

// Use the full vocabulary, not just the tokens modified by the geometry.
fn winner(row: &[f32]) -> Option<(usize, f64)> {
    let (mut id, mut first, mut second) = (0, f32::NEG_INFINITY, f32::NEG_INFINITY);
    for (i, &v) in row.iter().enumerate() {
        if v > first {
            second = first;
            first = v;
            id = i;
        } else {
            second = second.max(v);
        }
    }
    (first > second).then_some((id, f64::from(first) - f64::from(second)))
}

fn proposal(base: &[f32], candidate: &[f32]) -> Option<(f64, usize, usize)> {
    let (i, a) = winner(base)?;
    let (j, b) = winner(candidate)?;
    if i == j {
        return None;
    }
    Some((b / (a + b), i, j))
}

fn log_tail(row: &[f32], top: usize) -> f64 {
    let mut tail = sum::Sum::default();
    for (i, &z) in row.iter().enumerate() {
        if i != top {
            tail.add((f64::from(z) - f64::from(row[top])).exp());
        }
    }
    tail.value().ln_1p()
}

// CE(base) - CE(candidate). Keep log tails separate from large row offsets.
fn saving(a: &[f32], b: &[f32], i: usize, j: usize, y: usize, alt: usize, p: f64) -> f64 {
    let change = |k: usize| {
        let mut delta = sum::Sum::default();
        for value in [a[i], -a[k], -b[j], b[k]] {
            delta.add(f64::from(value));
        }
        delta.value()
    };
    let mut gain = sum::Sum::default();
    gain.add((1. - p) * change(y));
    gain.add(p * change(alt));
    gain.add(log_tail(a, i));
    gain.add(-log_tail(b, j));
    gain.value()
}

impl QueryGeometryBlend {
    fn switch_columns(
        &self,
        rows: usize,
        base: &[f32],
        candidate: &[f32],
    ) -> CausalLmResult<usize> {
        let n = self.pair_mass_logit_count(rows)?;
        if base.len() != n
            || candidate.len() != n
            || !base.iter().chain(candidate).all(|v| v.is_finite())
        {
            return Err("expected two finite [batch, vocabulary] logit matrices".into());
        }
        Ok(n / rows)
    }

    /// Keep a candidate row only for distinct, unique winners and a
    /// candidate share of the two top-two margins strictly above threshold.
    /// Zero accepts every such switch; one always keeps the baseline.
    /// Raw logits must use the same token IDs and comparable temperatures.
    pub fn switch_gate_logits(
        &self,
        rows: usize,
        baseline: &[f32],
        candidate: &[f32],
        threshold: f64,
    ) -> CausalLmResult<Vec<f32>> {
        if !(0.0..=1.0).contains(&threshold) {
            return Err("expected a finite switch threshold in [0, 1]".into());
        }
        let cols = self.switch_columns(rows, baseline, candidate)?;
        let mut output = Vec::with_capacity(baseline.len());
        for (a, b) in baseline
            .chunks_exact(cols)
            .zip(candidate.chunks_exact(cols))
        {
            let take = proposal(a, b).is_some_and(|(score, _, _)| score > threshold);
            output.extend_from_slice(if take { b } else { a });
        }
        Ok(output)
    }

    /// Fit a threshold on separate calibration rows. Each alternative
    /// receives probability p and each primary target 1-p. Returns
    /// `[threshold, mean CE saved in nats over all rows]`, or `[1, 0]` if
    /// there is no measurable gain. Does not fit or update either read.
    pub fn fit_soft_switch_gate(
        &self,
        rows: usize,
        baseline: &[f32],
        candidate: &[f32],
        targets: &[usize],
        alternatives: &[usize],
        probabilities: &[f64],
    ) -> CausalLmResult<[f64; 2]> {
        let cols = self.switch_columns(rows, baseline, candidate)?;
        if targets.len() != rows
            || alternatives.len() != rows
            || probabilities.len() != rows
            || targets.iter().chain(alternatives).any(|&v| v >= cols)
            || probabilities.iter().any(|v| !(0.0..=1.0).contains(v))
        {
            return Err("expected two vocabulary IDs and a probability in [0, 1] per row".into());
        }
        let mut changes = Vec::new();
        for (r, (a, b)) in baseline
            .chunks_exact(cols)
            .zip(candidate.chunks_exact(cols))
            .enumerate()
        {
            if let Some((score, i, j)) = proposal(a, b) {
                changes.push((
                    score,
                    saving(a, b, i, j, targets[r], alternatives[r], probabilities[r]),
                ));
            }
        }
        // A threshold can only select a prefix of descending score groups.
        // Order gains within ties deterministically, even after row shuffles.
        changes.sort_unstable_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.total_cmp(&b.1)));
        let mut prefix = sum::Sum::default();
        let mut best = [1., 0.];
        for (i, &(score, gain)) in changes.iter().enumerate() {
            prefix.add(gain);
            let next = changes.get(i + 1).map(|v| v.0);
            if next == Some(score) {
                continue;
            }
            let mean = prefix.value() / rows as f64;
            if mean > 1e-12 && mean > best[1] {
                // Use the midpoint for unseen rows. If rounding closes the
                // gap, strict comparison still excludes the next group.
                let cutoff = next.map_or(0., |low| {
                    let mid = low + 0.5 * (score - low);
                    if mid < score {
                        mid
                    } else {
                        low
                    }
                });
                best = [cutoff, mean];
            }
        }
        Ok(best)
    }
}
