// SPDX-License-Identifier: AGPL-3.0-or-later
//! Sign-sensitive BlackCat rewards when opposite logit shifts nearly cancel.
use super::Result;
use num_bigint::{BigInt, Sign};
use num_rational::BigRational;
use num_traits::{ToPrimitive, Zero};
use std::collections::BTreeMap;

// Each finite f32 is an integer multiple of 2^-149. Subtract the peak and
// target *in those units*, before any rounding of a large common offset.
const INPUT: usize = 149;
const PRECISION: usize = 1216;
const SQUARINGS: usize = 12;

fn units(x: f32) -> BigInt {
    let bits = x.to_bits();
    let exponent = (bits >> 23) & 255;
    let mantissa = (bits & 0x7f_ffff) | (u32::from(exponent != 0) << 23);
    let scaled = BigInt::from(mantissa) << exponent.saturating_sub(1);
    if x.is_sign_negative() {
        -scaled
    } else {
        scaled
    }
}

fn exp_fixed(x: BigInt) -> Result<BigInt> {
    // At most 512 summands. Even 512 exp(-900) is below our fixed-point
    // resolution. A council residual is bounded; never expand an unbounded
    // positive argument into a huge allocation.
    if x < (BigInt::from(-900) << INPUT) {
        return Ok(BigInt::zero());
    }
    if x > (BigInt::from(32) << INPUT) {
        return Err("unbounded byte council shift".into());
    }
    let reduced = x << (PRECISION - INPUT - SQUARINGS);
    let mut term = BigInt::from(1) << PRECISION;
    let mut sum = term.clone();
    // |reduced| <= 900/4096. Stop only when a term is below one unit.
    for n in 1..=PRECISION {
        term = ((term * &reduced) >> PRECISION) / n;
        if term.is_zero() {
            for _ in 0..SQUARINGS {
                sum = (&sum * &sum) >> PRECISION;
            }
            return Ok(sum);
        }
        sum += &term;
    }
    Err("byte council exponential did not converge".into())
}

// Every vote sharing one gate has the same sensitivity. In units of
// 2^-149, the proposed gate at class i is (16*g - d*c_i)/16, where c_i
// is the class multiplicity in eighths minus the target multiplicity.
// Retain the old gate in this reduction too: an update close to g can
// expose a tiny residual even when the gradient itself is well conditioned.
pub(super) fn gate_after_step(
    logits: &[f32],
    peak: f32,
    gate: f32,
    sensitivity: f32,
    coefficients: &[i32],
) -> Result<f64> {
    let anchor = units(peak);
    let old = units(gate) << 4usize;
    let slope = units(sensitivity);
    let mut groups = BTreeMap::<BigInt, (i32, i32)>::new();
    for (&x, &c) in logits.iter().zip(coefficients) {
        let entry = groups.entry(units(x) - &anchor).or_default();
        entry.0 += 1;
        entry.1 += c;
    }
    let mut mass = BigInt::zero();
    let mut numerator = BigInt::zero();
    for (argument, (count, weight)) in groups {
        let factor = exp_fixed(argument)?;
        mass += &factor * count;
        numerator += factor * (&old * count - &slope * weight);
    }
    if mass.sign() != Sign::Plus {
        return Err("empty byte council gate mass".into());
    }
    BigRational::new_raw(numerator, mass << (INPUT + 4))
        .to_f64()
        .ok_or_else(|| "invalid byte council gate reduction".into())
}

pub(super) fn relative_mass_change(
    raw: &[f32],
    adjusted: &[f32],
    target: usize,
    peak: f32,
) -> Result<f64> {
    let anchor = units(peak);
    let origin = units(raw[target]) - units(adjusted[target]) - &anchor;
    // Group identical exponents, so exchanges and common offsets cancel
    // exactly. Keep the two partitions in shared fixed-point units until
    // after subtraction, with guard bits below the f64 subnormal range.
    let mut counts = BTreeMap::<BigInt, (u16, u16)>::new();
    for (&a, &b) in raw.iter().zip(adjusted) {
        counts.entry(units(a) - &anchor).or_default().0 += 1;
        counts.entry(units(b) + &origin).or_default().1 += 1;
    }
    let mut old = BigInt::zero();
    let mut change = BigInt::zero();
    for (argument, (before, after)) in counts {
        let factor = exp_fixed(argument)?;
        old += &factor * before;
        change += factor * (i32::from(after) - i32::from(before));
    }
    if old.sign() != Sign::Plus {
        return Err("empty byte council mass".into());
    }
    BigRational::new_raw(change, old)
        .to_f64()
        .ok_or_else(|| "invalid byte council correction".into())
}
