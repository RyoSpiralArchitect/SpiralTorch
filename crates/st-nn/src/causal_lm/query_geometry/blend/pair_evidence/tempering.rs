// SPDX-License-Identifier: AGPL-3.0-or-later
//! Attenuate within-pair overconfidence before a signed residual or coupling.
use super::*;

struct Tempering<'a> {
    cols: usize,
    logits: &'a [f32],
    pairs: &'a [[usize; 2]],
    contrasts: &'a [f32],
}

impl QueryGeometryBlend {
    fn tempering<'a>(
        &self,
        rows: usize,
        logits: &'a [f32],
        pairs: &'a [usize],
        contrasts: &'a [f32],
    ) -> CausalLmResult<Tempering<'a>> {
        let n = self.pair_contrast_count(rows, pairs)?;
        if contrasts.len() != n
            || !contrasts.iter().all(|v| v.abs() <= 1.)
            || logits.len() != self.pair_mass_logit_count(rows)?
            || !logits.iter().all(|x| x.is_finite())
        {
            return Err("expected finite logits and one bounded contrast per row and pair".into());
        }
        Ok(Tempering {
            cols: self.pair_mass_logit_count(1)?,
            logits,
            pairs: pairs.as_chunks::<2>().0,
            contrasts,
        })
    }

    /// Keep each pair's mass, multiplying its log odds by 1 - strength * contrast^2.
    /// Use the same frozen strength and contrast rule for fitting and applying a downstream head.
    pub fn tempered_pair_logits(
        &self,
        rows: usize,
        logits: &[f32],
        pairs: &[usize],
        contrasts: &[f32],
        strength: f64,
    ) -> CausalLmResult<Vec<f32>> {
        self.tempering(rows, logits, pairs, contrasts)?
            .apply(strength)
    }

    /// Minimize token CE over a single shared attenuation in `[0,1]` before
    /// fitting any subsequent correction. All-one contrasts fit a uniform control.
    pub fn fit_pair_tempering(
        &self,
        rows: usize,
        logits: &[f32],
        targets: &[usize],
        pairs: &[usize],
        contrasts: &[f32],
    ) -> CausalLmResult<f64> {
        let data = self.tempering(rows, logits, pairs, contrasts)?;
        if targets.len() != rows {
            return Err("expected one paired target per logit row".into());
        }
        let mut terms = Vec::with_capacity(rows);
        for (r, &id) in targets.iter().enumerate() {
            let k = pairs
                .iter()
                .position(|&x| x == id)
                .ok_or("target not in answer pairs")?;
            let z = &logits[r * data.cols..];
            let margin = f64::from(z[id]) - f64::from(z[pairs[k ^ 1]]);
            let v = f64::from(contrasts[r * data.pairs.len() + k / 2]);
            terms.push((margin, v * v));
        }
        let strength = solve(&terms);
        data.apply(strength)?;
        Ok(strength)
    }
}

// Conditional logistic loss is the only term that varies with attenuation.
// Its derivative increases monotonically. Preserve the identity on flat data.
fn solve(terms: &[(f64, f64)]) -> f64 {
    let gradient = |alpha: f64| {
        let mut grad = sum::Sum::default();
        for &(margin, energy) in terms {
            let m = margin * (1. - alpha * energy);
            let small = (-m.abs()).exp();
            let wrong = if m >= 0. { small } else { 1. };
            grad.add((energy * margin) * wrong / (1. + small));
        }
        grad.value()
    };
    if gradient(0.) >= 0. {
        return 0.;
    }
    if gradient(1.) <= 0. {
        return 1.;
    }
    let (mut lo, mut hi) = (0., 1.);
    for _ in 0..48 {
        let mid = 0.5 * (lo + hi);
        if gradient(mid) < 0. {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    (lo + hi) * 0.5
}

impl Tempering<'_> {
    fn apply(&self, strength: f64) -> CausalLmResult<Vec<f32>> {
        if !(0.0..=1.0).contains(&strength) {
            return Err("expected pair tempering strength in [0,1]".into());
        }
        let mut out = self.logits.to_vec();
        for (row, contrasts) in out
            .chunks_exact_mut(self.cols)
            .zip(self.contrasts.chunks_exact(self.pairs.len()))
        {
            for (&[i, j], &v) in self.pairs.iter().zip(contrasts) {
                let v = f64::from(v);
                let scale = 1. - strength * (v * v);
                if scale == 1. || row[i] == row[j] {
                    continue;
                }
                let [a, b] = [i, j].map(|id| f64::from(row[id]));
                let peak = a.max(b);
                let gap = (a - b).abs();
                let old = (-gap).exp().ln_1p();
                let new = (-scale * gap).exp().ln_1p();
                let mut error = 0.;
                for (id, z) in [(i, a), (j, b)] {
                    let offset = scale * (z - peak);
                    row[id] = ((peak + offset) + (old - new)) as f32;
                    let want = (offset - new).exp();
                    let got = (f64::from(row[id]) - peak - old).exp();
                    error += (got - want).abs();
                }
                // Compare against this pair's original mass, not the mass
                // of the union, so even a rare pair cannot drift silently.
                if !error.is_finite() || error > 1e-5 {
                    return Err("cannot preserve tempered pair probabilities in f32".into());
                }
            }
        }
        Ok(out)
    }
}
