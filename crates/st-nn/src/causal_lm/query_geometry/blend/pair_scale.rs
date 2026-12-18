// SPDX-License-Identifier: AGPL-3.0-or-later
//! Two independent inverse temperatures on one detached logit row.
use super::*;
mod fit;
mod routed;

impl QueryGeometryBlend {
    /// Rescale odds between disjoint pairs, then within each pair. The union
    /// keeps its total mass. Other logits stay untouched. Input: `[rows, vocab]`.
    pub fn pair_scale_logits(
        &self,
        rows: usize,
        logits: &[f32],
        pairs: &[usize],
        scales: [f64; 2],
    ) -> CausalLmResult<Vec<f32>> {
        let cols = self.pair_mass_logit_count(1)?;
        if logits.len() != self.pair_mass_logit_count(rows)? {
            return Err("expected one logit row per prompt".into());
        }
        pair_mass::validate_pairs(cols, pairs)?;
        rescale(logits, cols, pairs.as_chunks::<2>().0, scales)
    }

    /// `[mean KL(teacher || readout), d/d between, d/d within]`. Both input
    /// matrices are detached. This does not train the underlying selector.
    pub fn pair_scale_gradients(
        &self,
        rows: usize,
        logits: &[f32],
        teacher: &[f32],
        pairs: &[usize],
        scales: [f64; 2],
    ) -> CausalLmResult<[f64; 3]> {
        if teacher.len() != logits.len() || !teacher.iter().all(|v| v.is_finite()) {
            return Err("expected matching finite teacher logits".into());
        }
        let scaled = self.pair_scale_logits(rows, logits, pairs, scales)?;
        let cols = self.pair_mass_logit_count(1)?;
        gradients(
            logits,
            teacher,
            pairs.as_chunks::<2>().0,
            scales,
            Tensor::from_vec(rows, cols, scaled)?,
        )
    }
}

// Store centered log masses, retaining log(2) even for a tied large peak.
pub(super) fn masses(row: &[f32], pairs: &[[usize; 2]], m: &mut [f64]) -> f64 {
    let peak = pairs
        .iter()
        .flatten()
        .map(|&i| f64::from(row[i]))
        .fold(f64::NEG_INFINITY, f64::max);
    for (&[i, j], l) in pairs.iter().zip(m) {
        let [a, b] = [i, j].map(|k| f64::from(row[k]));
        *l = (a.max(b) - peak) + (-(a - b).abs()).exp().ln_1p();
    }
    peak
}

fn rescale(
    logits: &[f32],
    cols: usize,
    pairs: &[[usize; 2]],
    scales: [f64; 2],
) -> CausalLmResult<Vec<f32>> {
    rescale_by(logits, cols, pairs, |_| scales)
}

fn rescale_by(
    logits: &[f32],
    cols: usize,
    pairs: &[[usize; 2]],
    scales: impl Fn(usize) -> [f64; 2],
) -> CausalLmResult<Vec<f32>> {
    if !logits.iter().all(|x| x.is_finite()) {
        return Err("expected finite logits and finite nonnegative pair scales".into());
    }
    let mut out = logits.to_vec();
    let mut m = Vec::new();
    for (r, row) in out.chunks_exact_mut(cols).enumerate() {
        let [between, within] = scales(r);
        if ![between, within].iter().all(|&s| s.is_finite() && s >= 0.) {
            return Err("expected finite logits and finite nonnegative pair scales".into());
        }
        if between == 1. && within == 1. {
            continue;
        }
        m.resize(pairs.len(), 0.);
        let peak = masses(row, pairs, &mut m);
        let top = m.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let log_sum = |s: f64| m.iter().map(|&x| (s * (x - top)).exp()).sum::<f64>().ln();
        let total = log_sum(1.);
        let offset = total - log_sum(between);
        let mut rounding = 0.;
        for (&[i, j], &l) in pairs.iter().zip(&m) {
            let [a, b] = [i, j].map(|k| f64::from(row[k]));
            let tail = (-within * (a - b).abs()).exp().ln_1p();
            let local = (-(a - b).abs()).exp().ln_1p();
            for (k, x) in [(i, a), (j, b)] {
                let mut z = sum::Sum::default();
                // Preserve small values when only one axis changes and
                // another pair has a much larger absolute logit.
                let terms = if between == 1. {
                    [a.max(b), local, within * (x - a.max(b)), -tail, 0., 0.]
                } else if within == 1. {
                    [x, (between - 1.) * (l - top), offset, 0., 0., 0.]
                } else {
                    [
                        peak,
                        top,
                        offset,
                        between * (l - top),
                        within * (x - a.max(b)),
                        -tail,
                    ]
                };
                for term in terms {
                    z.add(term);
                }
                row[k] = z.value() as f32;
                if !row[k].is_finite() {
                    return Err("pair scale logit overflow".into());
                }
                // Large common offsets can erase log(2) on conversion to f32,
                // silently moving probability to or from unpaired tokens.
                let expected =
                    between * (l - top) + offset - total + within * (x - a.max(b)) - tail;
                let actual = (f64::from(row[k]) - peak) - top - total;
                rounding += (actual.exp() - expected.exp()).abs();
            }
        }
        if !rounding.is_finite() || rounding > 1e-5 {
            return Err("pair scales cannot preserve the requested mass in f32".into());
        }
    }
    Ok(out)
}

fn gradients(
    logits: &[f32],
    teacher: &[f32],
    pairs: &[[usize; 2]],
    [between, within]: [f64; 2],
    scaled: Tensor,
) -> CausalLmResult<[f64; 3]> {
    let cols = scaled.shape().1;
    let (loss, seed) = distill::loss_seed(&scaled, teacher)?;
    let mut coarse = sum::Sum::default();
    let mut fine = sum::Sum::default();
    let mut m = vec![0.; pairs.len()];
    for (row, g) in logits
        .chunks_exact(cols)
        .zip(seed.data().chunks_exact(cols))
    {
        masses(row, pairs, &mut m);
        let top = m.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let (mut norm, mut avg) = (0., 0.);
        for &l in &m {
            let w = (between * (l - top)).exp();
            norm += w;
            avg += w * (l - top);
        }
        for (&[i, j], &l) in pairs.iter().zip(&m) {
            // Derivative of log softmax = score minus its expectation.
            let (gi, gj) = (f64::from(g[i]), f64::from(g[j]));
            coarse.add((gi + gj) * ((l - top) - avg / norm));
            let gap = f64::from(row[i]) - f64::from(row[j]);
            let small = (-within * gap.abs()).exp();
            let (a, b) = if gap >= 0. { (1., small) } else { (small, 1.) };
            fine.add(gap * (gi * b - gj * a) / (1. + small));
        }
    }
    Ok([f64::from(loss), coarse.value(), fine.value()])
}
