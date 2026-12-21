// SPDX-License-Identifier: AGPL-3.0-or-later
//! Box-constrained, full-batch calibration of a frozen pair readout.
use super::*;

impl QueryGeometryBlend {
    /// Minimize mean KL(teacher || readout) over `[0,4]` inverse temperatures.
    /// The two output scales are `[between, within]`. With tied=true solve for
    /// one shared scale. An unidentifiable factor retains its neutral value.
    /// Neither matrix is differentiated or stored in the returned readout.
    pub fn fit_pair_scales(
        &self,
        rows: usize,
        logits: &[f32],
        teacher: &[f32],
        pairs: &[usize],
        tied: bool,
    ) -> CausalLmResult<[f64; 2]> {
        let cols = self.validate_fit(rows, logits, teacher, pairs)?;
        let pairs = pairs.as_chunks::<2>().0;
        let scales = fit_rows(cols, logits, teacher, pairs, tied, |_| true);
        // Never hand the caller scales the f32 readout cannot realize.
        rescale(logits, cols, pairs, scales)?;
        Ok(scales)
    }

    pub(super) fn validate_fit(
        &self,
        rows: usize,
        logits: &[f32],
        teacher: &[f32],
        pairs: &[usize],
    ) -> CausalLmResult<usize> {
        let cols = self.pair_mass_logit_count(1)?;
        if logits.len() != self.pair_mass_logit_count(rows)?
            || teacher.len() != logits.len()
            || !logits.iter().chain(teacher).all(|x| x.is_finite())
        {
            return Err("expected matching finite logit rows for pair calibration".into());
        }
        pair_mass::validate_pairs(cols, pairs)?;
        Ok(cols)
    }
}

pub(super) fn fit_rows(
    cols: usize,
    logits: &[f32],
    teacher: &[f32],
    pairs: &[[usize; 2]],
    tied: bool,
    include: impl Fn(usize) -> bool,
) -> [f64; 2] {
    let rows = logits
        .chunks_exact(cols)
        .zip(teacher.chunks_exact(cols))
        .enumerate()
        .filter(|(i, _)| include(*i))
        .map(|(_, row)| row);
    if rows.clone().all(|(z, t)| z == t) {
        return [1.; 2];
    }

    // Normalize over the whole vocabulary, not just the pairs. The
    // teacher's selected mass weights the two conditional KLs per row.
    let normalizers = rows
        .clone()
        .map(|(_, row)| {
            let peak = f64::from(row.iter().copied().fold(f32::NEG_INFINITY, f32::max));
            let norm = row
                .iter()
                .map(|&v| (f64::from(v) - peak).exp())
                .sum::<f64>();
            (peak, norm.recip())
        })
        .collect::<Vec<_>>();
    let mut scratch = vec![0.; pairs.len()];
    solve(tied, |s| {
        let mut grad = [sum::Sum::default(), sum::Sum::default()];
        for ((z, t), &(peak, inv)) in rows.clone().zip(&normalizers) {
            let p = |i: usize| (f64::from(t[i]) - peak).exp() * inv;
            let [between, within] = s;
            masses(z, pairs, &mut scratch);
            let top = scratch.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let mut denom = 0.;
            let mut mean = 0.;
            for &m in &scratch {
                let w = (between * (m - top)).exp();
                denom += w;
                mean += w * (m - top);
            }
            let mean = mean / denom;
            for (&[i, j], &m) in pairs.iter().zip(&scratch) {
                let (a, b) = (p(i), p(j));
                grad[0].add((a + b) * (mean - (m - top)));
                // Avoid forming 1 - sigmoid for a nearly certain source.
                let d = f64::from(z[i]) - f64::from(z[j]);
                let tail = (-within * d.abs()).exp();
                let residual = if d >= 0. { b - tail * a } else { tail * b - a };
                grad[1].add(d * residual / (1. + tail));
            }
        }
        grad.map(|g| g.value())
    })
}

// Both derivatives are monotone: their slopes are weighted variances
// of log masses or log odds. The tied derivative is their sum.
fn solve(tied: bool, mut derivative: impl FnMut([f64; 2]) -> [f64; 2]) -> [f64; 2] {
    let mut grad = |x| {
        let g = derivative(x);
        if tied {
            [g[0] + g[1]; 2]
        } else {
            g
        }
    };
    let mut lo = [0.; 2];
    let mut hi = [4.; 2];
    let mut x = [1.; 2];
    let lower = grad(lo);
    let upper = grad(hi);
    for i in 0..2 {
        if lower[i] >= 0. || upper[i] <= 0. {
            x[i] = if lower[i] == 0. && upper[i] == 0. {
                1.
            } else if lower[i] >= 0. {
                0.
            } else {
                4.
            };
            lo[i] = x[i];
            hi[i] = x[i];
        }
    }
    // A small positive inverse temperature can still span many nats.
    // Relative bracketing scales with the logit difference, including
    // subnormal f32 scales; never infer an endpoint from iteration count.
    for _ in 0..192 {
        if lo == hi {
            break;
        }
        let g = grad(x);
        for i in 0..2 {
            if lo[i] == hi[i] {
                continue;
            }
            if g[i] < 0. {
                lo[i] = x[i];
            } else if g[i] > 0. {
                hi[i] = x[i];
            } else {
                lo[i] = x[i];
                hi[i] = x[i];
            }
            x[i] = (lo[i] + hi[i]) * 0.5;
            if hi[i] - lo[i] <= 1e-10 * hi[i] {
                lo[i] = x[i];
                hi[i] = x[i];
            }
        }
    }
    x
}
