// SPDX-License-Identifier: AGPL-3.0-or-later

//! Cold cancellation and range checks for a series and its two derivatives.
//! Do not decide overflow from a rounded P or P' multiplied by a large factor.

mod dyadic;
mod physical;
pub(super) use physical::physical;
pub(crate) use physical::{
    dc_residual, difference_row, lag_interval, radial_loss_overflows, sample_differences,
    shifted_power, shifted_stencil, sparse_column, training, training_loss, training_mean,
    unit_training, wide_half_tick, DifferenceRow, Projection, SampleDifferences,
};

use crate::mellin::reserved;
use crate::mellin_types::{ComplexScalar, MellinResult, Scalar};

pub(super) fn origin_product(value: ComplexScalar, weight: Scalar, step: Scalar) -> ComplexScalar {
    let product = |v: Scalar| {
        // The usual trapezoid needs just two significands. Arbitrary
        // windows can require all 72 bits before the single f32 rounding.
        if weight == 1. || weight == 0.5 || weight == 0. {
            (f64::from(v) * f64::from(weight) * f64::from(step)) as Scalar
        } else {
            dyadic::narrow(
                dyadic::units(v) * dyadic::units(weight) * dyadic::units(step),
                -3 * 149,
            )
        }
    };
    ComplexScalar::new(product(value.re), product(value.im))
}

// Match only exact conjugates, counting multiplicities. An unpaired
// observation must retain the full complex gradient even when two
// other observations of the same frequency cancel.
pub(crate) fn conjugate_pairs(points: &[ComplexScalar]) -> MellinResult<Vec<bool>> {
    let mut matched = reserved(points.len())?;
    matched.extend(points.iter().map(|s| s.im == 0.));
    if !points.iter().any(|s| s.im < 0.) || !points.iter().any(|s| s.im > 0.) {
        return Ok(matched);
    }
    let mut indices = reserved(points.len())?;
    indices.extend((0..points.len()).filter(|&i| !matched[i]));
    let key = |i: usize| {
        let s = points[i];
        (
            if s.re == 0. { 0 } else { s.re.to_bits() },
            s.im.abs().to_bits(),
        )
    };
    indices.sort_unstable_by_key(|&i| (key(i), points[i].im < 0., i));
    for group in indices.chunk_by(|&a, &b| key(a) == key(b)) {
        let n = group.partition_point(|&i| points[i].im > 0.);
        for (&a, &b) in group[..n].iter().zip(&group[n..]) {
            matched[a] = true;
            matched[b] = true;
        }
    }
    Ok(matched)
}

#[derive(Clone, Copy)]
pub(crate) enum Terms {
    Value,
    Dz,
    Ds { start: Scalar, step: Scalar },
}

// Non-overlapping residuals, smallest first. Unlike a single correction term,
// these retain the side of a tie even when several additions round in sequence.
#[derive(Default)]
struct Sum {
    parts: Vec<f64>,
    may_have_underflowed: bool,
}

impl Sum {
    fn clear(&mut self) {
        self.parts.clear();
        self.may_have_underflowed = false;
    }

    fn lost_precision(&self, z: ComplexScalar, degree: usize) -> bool {
        if !self.may_have_underflowed {
            return false;
        }
        // An underflowed FMA residual is below 2^-1074. Even after 2^64
        // coefficients, a final binary32 factor and 512 bits of growth,
        // its only possible binary32 effect is the side of a rounding tie.
        // Use the rotation radius, not the sum of its component magnitudes.
        let radius = f64::from(z.re).hypot(f64::from(z.im));
        let growth = degree as f64 * (radius * (1. + 4. * f64::EPSILON)).max(1.).log2();
        growth > 512. || near_midpoint(self.parts.iter().copied().sum(), 0.)
    }

    fn add(&mut self, mut x: f64) -> Option<()> {
        if x == 0.0 {
            return Some(());
        }
        let mut written = 0;
        for i in 0..self.parts.len() {
            let mut y = self.parts[i];
            if y.abs() > x.abs() {
                std::mem::swap(&mut x, &mut y);
            }
            // FastTwoSum, with |x| >= |y|.
            let high = x + y;
            if !high.is_finite() {
                return None;
            }
            let low = y - (high - x);
            if low != 0.0 {
                self.parts[written] = low;
                written += 1;
            }
            x = high;
        }
        self.parts.truncate(written);
        if x != 0.0 {
            self.parts.push(x);
        }
        Some(())
    }

    fn product(&mut self, x: f64, y: f64) -> Option<()> {
        let high = x * y;
        if !high.is_finite() {
            return None;
        }
        // The FMA residual itself can underflow. Leave room for the low
        // half of a 106-bit product, including products rounded to zero.
        const SAFE: f64 = f64::MIN_POSITIVE * ((1u64 << 54) as f64);
        self.may_have_underflowed |= high.abs() < SAFE && x != 0. && y != 0.;
        self.add(x.mul_add(y, -high))?;
        self.add(high)
    }

    fn accumulate(&mut self, source: &Self, factor: f64) -> Option<()> {
        if factor != 0.0 {
            self.may_have_underflowed |= source.may_have_underflowed;
            for &x in &source.parts {
                self.product(x, factor)?;
            }
        }
        Some(())
    }

    fn term(&mut self, terms: Terms, k: usize, x: Scalar) -> Option<()> {
        let x = f64::from(x);
        match terms {
            Terms::Value => self.add(x),
            Terms::Dz => self.product(x, k as f64),
            Terms::Ds { start, step } => {
                // Both f32*f32 products fit exactly in f64. Apply k separately
                // so a small start is not lost in the lattice coordinate.
                self.add(x * f64::from(start))?;
                self.product(x * f64::from(step), k as f64)
            }
        }
    }

    fn rounded(mut self) -> Option<Scalar> {
        if self.parts.is_empty() {
            return Some(0.);
        }
        let x = self.parts.iter().copied().sum::<f64>();
        let (lo, hi, mid) = bracket(x.abs());
        // Compare the entire expansion, including at the first subnormal
        // and the overflow threshold. Only an exact tie uses even parity.
        self.add(-mid.copysign(x))?;
        let magnitude = match self.parts.last() {
            Some(r) if r.is_sign_negative() == x.is_sign_negative() => hi,
            Some(_) => lo,
            None if lo.to_bits() & 1 == 0 => lo,
            None => hi,
        };
        Some(magnitude.copysign(x as Scalar))
    }
}

fn bracket(x: f64) -> (Scalar, Scalar, f64) {
    let nearest = (x as Scalar).min(Scalar::MAX);
    let lo = if f64::from(nearest) > x {
        Scalar::from_bits(nearest.to_bits() - 1)
    } else {
        nearest
    };
    let hi = Scalar::from_bits(lo.to_bits() + 1);
    let mid = if hi.is_infinite() {
        f64::from(Scalar::MAX) + ((1u128 << 103) as f64)
    } else {
        (f64::from(lo) + f64::from(hi)) * 0.5
    };
    (lo, hi, mid)
}

pub(crate) fn near_midpoint(x: f64, uncertainty: f64) -> bool {
    x != 0. && (x.abs() - bracket(x.abs()).2).abs() <= uncertainty
}

// Reuse two buffers for each component across the whole Horner pass. The
// expansion is the usual tie-breaker. A dropped tail near a midpoint or
// amplified by later powers needs an exact significand and binary exponent.
#[derive(Default)]
struct Pair {
    re: Sum,
    im: Sum,
}

impl Pair {
    fn assign_product(&mut self, from: &Self, z: ComplexScalar) -> Option<()> {
        self.assign_wide(from, f64::from(z.re), f64::from(z.im))
    }

    fn assign_wide(&mut self, from: &Self, re: f64, im: f64) -> Option<()> {
        self.re.clear();
        self.im.clear();
        self.re.accumulate(&from.re, re)?;
        self.re.accumulate(&from.im, -im)?;
        self.im.accumulate(&from.re, im)?;
        self.im.accumulate(&from.im, re)
    }
}

#[cold]
pub(super) fn recompute(
    weighted: &[ComplexScalar],
    z: ComplexScalar,
    factor: ComplexScalar,
    terms: Terms,
) -> Option<ComplexScalar> {
    let coefficients = super::effective_series(weighted);
    // An overflow inside the expansion may be the amplification of
    // an *earlier lost tail*, not overflow of the exact polynomial.
    Some(
        expansion(coefficients, z, factor, terms)
            .unwrap_or_else(|| dyadic::evaluate(coefficients, z, factor, terms)),
    )
}

fn expansion(
    weighted: &[ComplexScalar],
    z: ComplexScalar,
    factor: ComplexScalar,
    terms: Terms,
) -> Option<ComplexScalar> {
    let (mut value, mut next) = (Pair::default(), Pair::default());
    let skip = usize::from(matches!(terms, Terms::Dz));
    for (k, c) in weighted.iter().enumerate().skip(skip).rev() {
        next.assign_product(&value, z)?;
        next.re.term(terms, k, c.re)?;
        next.im.term(terms, k, c.im)?;
        std::mem::swap(&mut value, &mut next);
    }
    next.assign_product(&value, factor)?;
    let degree = weighted.len().saturating_sub(1);
    if next.re.lost_precision(z, degree) || next.im.lost_precision(z, degree) {
        return None;
    }
    Some(ComplexScalar::new(next.re.rounded()?, next.im.rounded()?))
}

#[inline]
pub(crate) fn near_limit(x: ComplexScalar) -> bool {
    const MARGIN: Scalar = Scalar::MAX * 0.99;
    !(x.re.abs() < MARGIN && x.im.abs() < MARGIN)
}

#[cfg(any(feature = "wgpu", test))]
#[inline]
pub(crate) fn resolve(
    estimate: ComplexScalar,
    weighted: &[ComplexScalar],
    z: ComplexScalar,
    factor: ComplexScalar,
    terms: Terms,
) -> ComplexScalar {
    if near_limit(estimate) {
        recompute(weighted, z, factor, terms).unwrap_or(estimate)
    } else {
        estimate
    }
}

#[cfg(any(feature = "wgpu", test))]
#[inline]
pub(crate) fn mellin_value(
    value: ComplexScalar,
    factor: ComplexScalar,
    z: ComplexScalar,
    weighted: &[ComplexScalar],
) -> ComplexScalar {
    resolve(value * factor, weighted, z, factor, Terms::Value)
}
