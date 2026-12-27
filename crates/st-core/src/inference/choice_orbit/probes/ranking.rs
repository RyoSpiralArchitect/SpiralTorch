// SPDX-License-Identifier: AGPL-3.0-or-later
//! Resolve competitive D-optimal scores before the centering and
//! Cholesky rounding steps. Compare minors of an integer Gram matrix
//! without dividing by the product of successive Schur pivots.
use super::{ChoiceDesignGain, ChoiceProbeGeometry};
use num_bigint::BigInt;

// Nonnegative finite input = mantissa * 2^exponent.
fn parts(x: f64) -> (u64, i32) {
    let bits = x.to_bits();
    let field = ((bits >> 52) & 2047) as i32;
    let m = (bits & ((1 << 52) - 1)) | (u64::from(field > 0) << 52);
    if m == 0 {
        return (0, 0);
    }
    let zeros = m.trailing_zeros();
    (m >> zeros, field.max(1) - 1075 + zeros as i32)
}

fn encode((m, e): (u64, i32), bits: i32) -> BigInt {
    BigInt::from(m) << (bits + e) as usize
}

pub(super) struct Ranking {
    gram: Vec<Vec<BigInt>>,
    cross: Vec<(Vec<BigInt>, usize)>,
    diagonal: BigInt,
    resolution: BigInt,
    target_den: BigInt,
    remaining: BigInt,
    hypotheses: usize,
    bits: usize,
    previous: BigInt,
    consumed: usize,
}

impl Ranking {
    #[cfg(test)]
    pub(super) fn dimensions(&self) -> (usize, usize) {
        (self.gram.len(), self.cross.len())
    }

    pub(super) fn new(
        likelihoods: &[Vec<f64>],
        geometry: ChoiceProbeGeometry,
        ridge: f64,
        targets: &[Vec<f64>],
    ) -> Self {
        let k = likelihoods[0].len();
        let likelihoods = if likelihoods.windows(2).all(|p| p[0] == p[1]) {
            &likelihoods[..1]
        } else {
            likelihoods
        };
        let raw: Vec<Vec<_>> = likelihoods
            .iter()
            .map(|p| {
                if p.iter().all(|&x| x == p[0]) {
                    return Vec::new();
                }
                p.iter().copied().map(parts).collect()
            })
            .collect();
        let ridge = parts(ridge);
        let precision = targets
            .iter()
            .flatten()
            .map(|&x| -parts(x).1)
            .max()
            .unwrap_or(0)
            .max(0);
        let depth = raw
            .iter()
            .flatten()
            .map(|&(_, e)| -e)
            .max()
            .unwrap_or(0)
            .max(-ridge.1)
            .max(0);
        // Probability coordinates are dyadic and represented exactly.
        // For Root, round sqrt(p/2) and sqrt((1-p)/2) on the same
        // grid so complements are exact sign reversals. A tied leading
        // sqrt(p) contrast can be resolved by a p^(3/2) term in its
        // squared norm, not just another term of order sqrt(p).
        let bits = match geometry {
            ChoiceProbeGeometry::Probability => depth,
            ChoiceProbeGeometry::Root => ((3 * depth + 1) / 2).max(2 * precision).max(128) + 192,
        };
        let row = |x| match geometry {
            ChoiceProbeGeometry::Probability => encode(x, bits),
            ChoiceProbeGeometry::Root => {
                let u = encode(x, 2 * bits - 1);
                let one = BigInt::from(1u8) << (2 * bits - 1) as usize;
                u.sqrt() - (one - u).sqrt()
            }
        };
        let rows: Vec<Vec<_>> = raw
            .into_iter()
            .map(|r| r.into_iter().map(row).collect())
            .collect();
        let sums: Vec<BigInt> = rows.iter().map(|r| r.iter().sum()).collect();
        let diagonal = encode(ridge, 2 * bits) * k;
        let mut gram = vec![vec![BigInt::default(); rows.len()]; rows.len()];
        for (i, x) in rows.iter().enumerate() {
            if x.is_empty() {
                continue;
            }
            for (j, y) in rows[..=i].iter().enumerate() {
                if y.is_empty() {
                    continue;
                }
                let dot: BigInt = x.iter().zip(y).map(|(a, b)| a * b).sum();
                let g = dot * k - &sums[i] * &sums[j];
                gram[j][i] = g.clone();
                gram[i][j] = g;
            }
            gram[i][i] += &diagonal;
        }
        for (i, r) in rows.iter().enumerate() {
            if r.is_empty() {
                gram[i].clear();
            }
        }
        // Targets are centered probabilities in either geometry. Keep
        // their exact dyadic scale independent of the question grid.
        let target_den = (&diagonal * targets.len()) << (2 * precision) as usize;
        let mut target_norm = BigInt::default();
        let mut unique: Vec<(&[f64], usize)> = Vec::new();
        for t in targets {
            if let Some((_, n)) = unique.iter_mut().find(|(row, _)| *row == t.as_slice()) {
                *n += 1;
            } else {
                unique.push((t, 1));
            }
        }
        let cross = unique
            .into_iter()
            .map(|(t, n)| {
                let t: Vec<_> = t.iter().map(|&x| encode(parts(x), precision)).collect();
                let total: BigInt = t.iter().sum();
                target_norm += (t.iter().map(|x| x * x).sum::<BigInt>() * k - &total * &total) * n;
                let inner = rows
                    .iter()
                    .zip(&sums)
                    .map(|(r, s)| {
                        t.iter().zip(r).map(|(a, b)| a * b).sum::<BigInt>() * k - &total * s
                    })
                    .collect();
                (inner, n)
            })
            .collect();
        let bits = bits as usize;
        // S = 2^bits. Centering is a contraction, so each Root row
        // has norm <= 8 and rounding error <= 8/S. With <=64 updates
        // and ||M^-1|| < 2^20, the inverse perturbation is < 2^54/S.
        // Thus a difference of two x'M^-1x has error < 2^64/S.
        // For (t'M^-1x)^2/(1+x'M^-1x), use |t'M^-1x| <= 2^23 ||t||
        // and denominator >= 1. Include ridge <= 100 and Gram scales.
        let resolution = if geometry == ChoiceProbeGeometry::Probability {
            BigInt::default()
        } else if targets.is_empty() {
            BigInt::from(k) << (2 * bits + 72)
        } else {
            &target_norm << 128usize
        };
        Self {
            gram,
            cross,
            diagonal,
            resolution,
            target_den,
            remaining: target_norm,
            hypotheses: k,
            bits,
            previous: BigInt::from(1u8),
            consumed: 0,
        }
    }

    fn take(&mut self, p: usize) {
        // Fraction-free elimination. Positive ridge makes the pivot
        // strictly positive. Each entry is a minor, so the division by
        // the preceding minor is exact. The next diagonal is proportional
        // to 1 + gain, with the same factor for every remaining question.
        let x = std::mem::take(&mut self.gram[p]);
        // The target trace is a sum of diagonal Schur entries. It
        // follows the same fraction-free recurrence as the cross terms.
        let mut trace = &self.remaining * &x[p];
        for (t, n) in &mut self.cross {
            let tp = std::mem::take(&mut t[p]);
            trace -= &tp * &tp * *n;
            for (j, v) in t.iter_mut().enumerate() {
                if !self.gram[j].is_empty() {
                    *v = (&*v * &x[p] - &tp * &x[j]) / &self.previous;
                }
            }
        }
        for i in 0..x.len() {
            if self.gram[i].is_empty() {
                continue;
            }
            for j in 0..=i {
                if self.gram[j].is_empty() {
                    continue;
                }
                let numerator = &self.gram[i][j] * &x[p] - &x[i] * &x[j];
                let next = numerator / &self.previous;
                self.gram[j][i] = next.clone();
                self.gram[i][j] = next;
            }
        }
        self.remaining = trace / &self.previous;
        self.previous = x[p].clone();
    }

    // For one repeated question use the rank-one inverse directly. At n
    // observations its denominator is D+nG, not a growing n-row minor.
    // The target trace and the next gain have this factor in common.
    fn repeated(
        &self,
        n: usize,
        choices: &mut [ChoiceDesignGain],
        lifted: bool,
    ) -> Option<ChoiceDesignGain> {
        let g = &self.gram[0][0] - &self.diagonal;
        let before = &self.diagonal + &g * n;
        let after = &before + &g;
        let dot_sq: BigInt = self.cross.iter().map(|(t, m)| &t[0] * &t[0] * *m).sum();
        let trace = &self.remaining * &before - &dot_sq * n;
        let numerator = &dot_sq * &self.diagonal;
        if (&numerator << 52usize) <= trace * self.hypotheses * &after {
            return None;
        }
        let shift = 1076 + 2 * self.bits + if lifted { 1280 } else { 0 };
        let gain = super::super::precision::decode(
            numerator << shift,
            &(before * after * &self.target_den),
            1076,
        );
        for c in choices.iter_mut() {
            c.gain = gain;
        }
        choices.first().copied()
    }

    pub(super) fn resolve(
        &mut self,
        prefix: &[usize],
        choices: &mut Vec<ChoiceDesignGain>,
        lifted: bool,
    ) -> Option<ChoiceDesignGain> {
        if self.gram.len() == 1 && !self.cross.is_empty() {
            return self.repeated(prefix.len(), choices, lifted);
        }
        for &p in &prefix[self.consumed..] {
            self.take(p);
        }
        self.consumed = prefix.len();
        // All residual products share the same preceding minor. For
        // target risk the selected score is sum_t cross(t,i)^2 / diag(i).
        let mut scores = Vec::with_capacity(choices.len());
        let cutoff = &self.remaining * self.hypotheses;
        choices.retain(|c| {
            let i = c.id;
            if self.cross.is_empty() {
                scores.push((self.gram[i][i].clone(), BigInt::from(1u8)));
            } else {
                let num: BigInt = self.cross.iter().map(|(t, m)| &t[i] * &t[i] * *m).sum();
                let den = &self.gram[i][i];
                // gain > risk * k * EPSILON, in identical units,
                // before rounding or undoing the common target lift.
                if (&num << 52usize) <= &cutoff * den {
                    return false;
                }
                scores.push((num, den.clone()));
            }
            true
        });
        if choices.is_empty() {
            return None;
        }
        if !self.cross.is_empty() {
            // cross^2 / diagonal has one remaining Schur scale. Remove
            // it and convert from the target grid to reporting units
            // only once, including any common 2^640 target lift.
            let shift = 1076 + 2 * self.bits + if lifted { 1280 } else { 0 };
            let denominator = &self.previous * &self.target_den;
            for (choice, (num, den)) in choices.iter_mut().zip(&scores) {
                choice.gain =
                    super::super::precision::decode(num << shift, &(den * &denominator), 1076);
            }
        }
        let mut best = 0;
        for (i, (a, b)) in scores.iter().enumerate().skip(1) {
            let (x, y) = &scores[best];
            if a * y > x * b {
                best = i;
            }
        }
        if self.resolution != BigInt::default() {
            let (x, y) = &scores[best];
            let radius = &self.previous * &self.resolution;
            for (i, (a, b)) in scores.iter().enumerate().take(best) {
                if ((x * b - a * y) << self.bits) <= &radius * b * y {
                    return Some(choices[i]);
                }
            }
        }
        Some(choices[best])
    }
}
