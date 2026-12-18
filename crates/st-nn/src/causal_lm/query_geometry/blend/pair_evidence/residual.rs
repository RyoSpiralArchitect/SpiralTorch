// SPDX-License-Identifier: AGPL-3.0-or-later
//! Calibrate an additive log-odds correction. Pair mass and unpaired IDs stay fixed.
use super::*;
mod coupling;

struct Evidence<'a> {
    cols: usize,
    logits: &'a [f32],
    pairs: &'a [[usize; 2]],
    signals: &'a [f32],
    contrasts: &'a [f32],
}

impl QueryGeometryBlend {
    fn evidence<'a>(
        &self,
        rows: usize,
        logits: &'a [f32],
        pairs: &'a [usize],
        signals: &'a [f32],
        contrasts: &'a [f32],
    ) -> CausalLmResult<Evidence<'a>> {
        let n = self.pair_contrast_count(rows, pairs)?;
        if logits.len() != self.pair_mass_logit_count(rows)?
            || !logits.iter().all(|v| v.is_finite())
            || signals.len() != rows
            || !signals.iter().all(|v| v.abs() <= 1.000001)
            || contrasts.len() != n
            || !contrasts.iter().all(|v| v.abs() <= 1.)
        {
            return Err("invalid logit, selector or pair evidence rows".into());
        }
        Ok(Evidence {
            cols: self.pair_mass_logit_count(1)?,
            logits,
            pairs: pairs.as_chunks::<2>().0,
            signals,
            contrasts,
        })
    }

    /// Add gain * signal * contrast to each ordered pair's raw log odds.
    /// Unlike inverse temperature, this can change the winning source.
    pub fn pair_residual_logits(
        &self,
        rows: usize,
        logits: &[f32],
        pairs: &[usize],
        signals: &[f32],
        contrasts: &[f32],
        gain: f64,
    ) -> CausalLmResult<Vec<f32>> {
        self.evidence(rows, logits, pairs, signals, contrasts)?
            .apply(gain)
    }

    /// Fit one shared gain in `[-8,8]` to detached full-vocabulary teacher
    /// probabilities. No mutation of model weights or KV histories.
    pub fn fit_pair_residual(
        &self,
        rows: usize,
        logits: &[f32],
        teacher: &[f32],
        pairs: &[usize],
        signals: &[f32],
        contrasts: &[f32],
    ) -> CausalLmResult<f64> {
        let data = self.evidence(rows, logits, pairs, signals, contrasts)?;
        if teacher.len() != logits.len() || !teacher.iter().all(|v| v.is_finite()) {
            return Err("expected matching finite teacher rows".into());
        }
        if teacher == logits {
            return Ok(0.);
        }
        let gain = data.fit(teacher);
        data.apply(gain)?;
        Ok(gain)
    }
}

impl Evidence<'_> {
    fn features(&self, r: usize) -> impl Iterator<Item = ([usize; 2], f64)> + '_ {
        let start = r * self.pairs.len();
        let x = f64::from(self.signals[r]);
        self.pairs
            .iter()
            .zip(&self.contrasts[start..])
            .map(move |(&pair, &v)| (pair, x * f64::from(v)))
    }

    fn fit(&self, teacher: &[f32]) -> f64 {
        let norms: Vec<_> = teacher
            .chunks_exact(self.cols)
            .map(|row| {
                let peak = f64::from(row.iter().copied().fold(f32::NEG_INFINITY, f32::max));
                let denom = row
                    .iter()
                    .map(|&v| (f64::from(v) - peak).exp())
                    .sum::<f64>();
                (peak, denom)
            })
            .collect();
        let derivative = |gain: f64| {
            let mut grad = sum::Sum::default();
            for (r, (z, t)) in self
                .logits
                .chunks_exact(self.cols)
                .zip(teacher.chunks_exact(self.cols))
                .enumerate()
            {
                let (peak, denom) = norms[r];
                for ([i, j], x) in self.features(r) {
                    let a = (f64::from(t[i]) - peak).exp();
                    let b = (f64::from(t[j]) - peak).exp();
                    let d = f64::from(z[i]) - f64::from(z[j]) + gain * x;
                    let small = (-d.abs()).exp();
                    let diff = if d >= 0. {
                        b - a * small
                    } else {
                        b * small - a
                    };
                    grad.add(x * diff / ((1. + small) * denom));
                }
            }
            grad.value()
        };
        // The second derivative is a sum of nonnegative weighted variances.
        // Start at zero to leave uninformative evidence strictly neutral.
        let (mut lo, mut hi) = (-8., 8.);
        for _ in 0..36 {
            let mid = (lo + hi) * 0.5;
            let d = derivative(mid);
            if d == 0. {
                return mid;
            }
            if d < 0. {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        if lo == -8. {
            lo
        } else if hi == 8. {
            hi
        } else {
            (lo + hi) * 0.5
        }
    }

    fn apply(&self, gain: f64) -> CausalLmResult<Vec<f32>> {
        if !(-8.0..=8.0).contains(&gain) {
            return Err("expected a finite residual gain in [-8,8]".into());
        }
        self.apply_by(|r| (gain, f64::from(self.signals[r])))
    }

    fn apply_by(&self, factors: impl Fn(usize) -> (f64, f64)) -> CausalLmResult<Vec<f32>> {
        let mut out = self.logits.to_vec();
        for (r, row) in out.chunks_exact_mut(self.cols).enumerate() {
            let (gain, signal) = factors(r);
            for (k, &[i, j]) in self.pairs.iter().enumerate() {
                let x = signal * f64::from(self.contrasts[r * self.pairs.len() + k]);
                let step = 0.5 * gain * x;
                if step == 0. {
                    continue;
                }
                let [a, b] = [i, j].map(|k| f64::from(row[k]));
                let peak = a.max(b);
                let old = (-(a - b).abs()).exp().ln_1p();
                let new = ((a - peak + step).exp() + (b - peak - step).exp()).ln();
                let mut error = 0.;
                for (id, z, delta) in [(i, a, step), (j, b, -step)] {
                    row[id] = (z + (delta + (old - new))) as f32;
                    let want = (z - peak + delta - new).exp();
                    let got = (f64::from(row[id]) - peak - old).exp();
                    error += (got - want).abs();
                }
                if !error.is_finite() || error > 1e-5 {
                    return Err(
                        "pair residual cannot preserve requested probabilities in f32".into(),
                    );
                }
            }
        }
        Ok(out)
    }
}
