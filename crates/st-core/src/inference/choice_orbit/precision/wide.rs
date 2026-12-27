// SPDX-License-Identifier: AGPL-3.0-or-later
//! Cancellation fallback for small, bounded orbits. A rounded pair of
//! distant roots cannot recover a logit perturbation smaller than a ULP.
//! Accumulate columns at one common precision, without re-pairing views.

use num_bigint::{BigInt, Sign};

// 1074 places for the smallest f64, 128 for the largest f32 weight,
// plus guard bits for up to 64 rows and range reduction. Storage does
// not depend on the exponents in an input.
const BITS: usize = 1344;
// In a uniform row with m^2 live slots the normalized root is 1/m.
// The width is at most 64. Carry the lcm of 1..=8 through all five
// factors, so even a third or a sixth survives a final half-way tie.
const DEN: u32 = 840;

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

pub(in super::super) fn decode(numerator: BigInt, divisor: &BigInt, bits: usize) -> f64 {
    let n = &numerator / divisor;
    let top = n.bits() as usize;
    if top + 1075 <= bits {
        return 0.;
    }
    // Round exactly once from the grid to the destination significand.
    // The subnormal spacing is 2^-1074 irrespective of the leading bit.
    let shift = top.saturating_sub(53).max(bits.saturating_sub(1074));
    let mag = n.magnitude();
    let mut leading = (mag >> shift).to_u64_digits().first().copied().unwrap_or(0);
    if shift != 0 {
        let half = (shift - 1) as u64;
        if mag.bit(half)
            && (leading & 1 != 0
                || mag.trailing_zeros().is_some_and(|z| z < half)
                || numerator % divisor != BigInt::default())
        {
            leading += 1;
        }
    }
    let hi = leading as f64;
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
                    *w = ((&*w * DEN) << BITS) / &norm;
                    *total += &*w;
                }
                x
            })
            .collect();
        Self { rows, totals }
    }

    // Both neighbors contribute to a frame. Accumulate their weighted
    // root deltas by *canonical* ID before removing the radial part. Two
    // first-order edge terms can cancel down to a second-order gradient.
    pub(super) fn project_path(
        &self,
        orders: &[Vec<usize>],
        move_weight: f64,
        keep_weight: f64,
    ) -> super::PathProjection {
        use super::super::transport::ChoiceTransportEdge;
        let moved = encode(move_weight) * DEN;
        let kept = encode(keep_weight) * DEN;
        let divisor = BigInt::from(DEN).pow(5) * (4 * (orders.len() - 1));
        let mut fields = vec![vec![BigInt::default(); orders[0].len()]; orders.len()];
        let edge_scale = BigInt::from(DEN).pow(2) * 4;
        let mut weighted = BigInt::default();
        let mut edges = Vec::with_capacity(orders.len() - 1);
        for (t, pair) in orders.windows(2).enumerate() {
            let mut fixed = BigInt::default();
            let mut motion = BigInt::default();
            let mut moved_ids = 0;
            for (&i, &j) in pair[0].iter().zip(&pair[1]) {
                let weight = if i == j { &kept } else { &moved };
                let delta = &self.rows[t][i] - &self.rows[t + 1][i];
                let term = weight * &delta;
                if i == j {
                    fixed += &delta * &delta;
                } else {
                    moved_ids += 1;
                    motion += &delta * &delta;
                }
                fields[t][i] += &term;
                fields[t + 1][i] -= term;
            }
            weighted += &kept * &fixed + &moved * &motion;
            edges.push(ChoiceTransportEdge {
                moved_ids,
                fixed_dispersion: decode(fixed, &edge_scale, 2 * BITS),
                moved_dispersion: decode(motion, &edge_scale, 2 * BITS),
            });
        }
        let penalty = decode(weighted, &(edge_scale * DEN * edges.len()), 3 * BITS);
        let gradient = self
            .rows
            .iter()
            .zip(fields)
            .zip(orders)
            .map(|((x, h), order)| {
                let dot = x.iter().zip(&h).map(|(a, b)| a * b).sum::<BigInt>();
                let norm = x.iter().map(|a| a * a).sum::<BigInt>();
                order
                    .iter()
                    .map(|&i| {
                        let residual = &h[i] * &norm - &x[i] * &dot;
                        decode(&x[i] * residual, &divisor, 5 * BITS)
                    })
                    .collect()
            })
            .collect();
        super::PathProjection {
            penalty,
            edges,
            gradient,
        }
    }

    pub(super) fn project(
        &self,
        orders: &[Vec<usize>],
        scale: f64,
        target: usize,
        alignment: f64,
    ) -> Vec<Vec<f64>> {
        let count = self.rows.len().pow(2);
        // The negative cotangent, scaled by V^2. The label contributes
        // V^2 a/(2 |T|) (e_target - T T_target/|T|^2). Build both terms
        // on the same squared grid BEFORE projecting through each row.
        let weight = encode(scale) * DEN;
        let mut field: Vec<_> = self.totals.iter().map(|t| t * &weight).collect();
        let mut divisor = BigInt::from(DEN).pow(5) * count;
        if alignment != 0. {
            let squared = self.totals.iter().map(|v| v * v).sum::<BigInt>();
            // Divide by |T|^3 only once after projection. Dividing the
            // columns separately discards unequal remainders that can
            // break a midpoint even for exactly representable roots.
            let common = squared.sqrt() * &squared;
            let impulse = (encode(alignment) * DEN.pow(3) * count) << (2 * BITS - 1);
            let radial = &impulse * &self.totals[target];
            for (dst, t) in field.iter_mut().zip(&self.totals) {
                *dst *= &common;
                *dst -= t * &radial;
            }
            field[target] += impulse * squared;
            divisor *= common;
        }
        self.rows
            .iter()
            .zip(orders)
            .map(|(x, order)| {
                // With field F, the gradient is proportional to
                // x_i (x_i <x,F> - F_i <x,x>). Keep all five factors on
                // the grid until after the radial cancellation, including
                // the row norm so an exactly parallel F gives exact zero.
                let dot = x.iter().zip(&field).map(|(a, b)| a * b).sum::<BigInt>();
                let norm = x.iter().map(|a| a * a).sum::<BigInt>();
                order
                    .iter()
                    .map(|&i| {
                        let residual = &x[i] * &dot - &field[i] * &norm;
                        decode(&x[i] * residual, &divisor, 5 * BITS)
                    })
                    .collect()
            })
            .collect()
    }
}
