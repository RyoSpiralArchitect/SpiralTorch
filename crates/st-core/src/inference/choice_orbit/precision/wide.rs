// SPDX-License-Identifier: AGPL-3.0-or-later
//! Cancellation fallback for small, bounded orbits. A rounded pair of
//! distant roots cannot recover a logit perturbation smaller than a ULP.
//! Accumulate columns at one common precision, without re-pairing views.

use num_bigint::{BigInt, Sign};

// 1074 places for the smallest f64, 128 for the largest f32 weight,
// plus guard bits for up to 64 rows and range reduction. Storage does
// not depend on the exponents in an input.
const BITS: usize = 1344;

fn encode(x: f64) -> BigInt {
    let b = x.abs().to_bits();
    let e = (b >> 52) as usize;
    let m = (b & ((1 << 52) - 1)) | (u64::from(e != 0) << 52);
    let n = BigInt::from(m) << (BITS + e.max(1) - 1075);
    if x < 0. {
        -n
    } else {
        n
    }
}

fn decode(n: BigInt, bits: usize) -> f64 {
    let top = n.bits() as usize;
    if top + 1075 <= bits {
        return 0.;
    }
    let shift = top.saturating_sub(62);
    let digits = (n.magnitude() >> shift).to_u64_digits();
    let hi = digits[0] as f64;
    let e = shift as i32 - bits as i32;
    let value = (hi * 2f64.powi(e / 2)) * 2f64.powi(e - e / 2);
    if n.sign() == Sign::Minus {
        -value
    } else {
        value
    }
}

fn root_weight(x: f64, peak: f64, unit: &BigInt) -> BigInt {
    if x == peak {
        return unit.clone();
    }
    if peak - x > 2000. {
        return BigInt::default();
    }
    // exp((peak-x)/2) in 13 halvings. The Taylor terms are positive,
    // strictly decreasing and truncated to the fixed grid each step.
    let h = (encode(peak) - encode(x)) >> 14usize;
    let mut term = unit.clone();
    let mut denominator = unit.clone();
    for k in 1u32.. {
        term = ((term * &h) >> BITS) / k;
        if term.sign() == Sign::NoSign {
            break;
        }
        denominator += &term;
    }
    let mut weight = (unit << BITS) / denominator;
    for _ in 0..13 {
        weight = (&weight * &weight) >> BITS;
    }
    weight
}

pub(super) struct Columns {
    rows: Vec<Vec<BigInt>>,
    totals: Vec<BigInt>,
}

impl Columns {
    pub(super) fn new(logits: &[Vec<f64>]) -> Self {
        let unit = BigInt::from(1u8) << BITS;
        let mut totals = vec![BigInt::default(); logits[0].len()];
        let rows = logits
            .iter()
            .map(|z| {
                let peak = z.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                let mut x: Vec<_> = z.iter().map(|&v| root_weight(v, peak, &unit)).collect();
                let norm = x.iter().map(|w| w * w).sum::<BigInt>().sqrt();
                for (w, total) in x.iter_mut().zip(&mut totals) {
                    *w = (&*w << BITS) / &norm;
                    *total += &*w;
                }
                x
            })
            .collect();
        Self { rows, totals }
    }

    pub(super) fn tangent(&self, view: usize, p: usize, i: usize, scale: f64) -> f64 {
        let x = &self.rows[view];
        let difference = &x[i] * &self.totals[p] - &x[p] * &self.totals[i];
        let scaled = difference * encode(scale) / (&x[p] * self.rows.len());
        decode(scaled, 2 * BITS)
    }
}
