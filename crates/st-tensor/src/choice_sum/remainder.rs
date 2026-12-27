// SPDX-License-Identifier: AGPL-3.0-or-later
//! Bounded quotient residues. Store one exact value until independent
//! partitions would require a very large common denominator. Then enclose
//! it between two strict bounds and require unambiguous output rounding.

use super::Sum;
use num_rational::BigRational;
use num_traits::ToPrimitive;
use std::cmp::Ordering;

mod dyadic;

fn zero() -> BigRational {
    BigRational::from_integer(0.into())
}

#[test]
fn clipping_a_positive_residue_must_not_turn_an_overflow_tie_into_max() {
    // Two branches with a common positive correction and arbitrarily
    // small opposite fractions. Their exact sum is the overflow midpoint.
    let one = BigRational::from_integer(1.into());
    let tiny = &one / (BigRational::from_integer(2.into()).pow(16400) + &one);
    let common = BigRational::from_float(2f64.powi(-460)).unwrap();
    let mut x = Sum::from(f64::from(f32::MAX));
    x.add(2f64.powi(103));
    x.add(-2f64.powi(-459));
    x.keep(Fraction::wide(&common + &tiny));
    x.keep(Fraction::wide(&common - &tiny));
    assert!(!x.rounded_f32().is_finite());
}

#[test]
fn unrelated_denominators_do_not_accumulate_without_limit() {
    let mut sum = Sum::default();
    // A small prefix suffices to expose a per-row multiplication of
    // denominator sizes. Test the retained representation, not a timer.
    for log in [-5600., -5600.125, -5600.25, -5600.375] {
        let mut z = Sum::from(1.);
        z.add_scaled(&Sum::from(log).exp_nonpositive(), 1.);
        sum.add_scaled(&Sum::from(1.).divided_by(&z), 1.);
        let (exact, upper) = sum.enclosure().unwrap().ends();
        assert!(upper.denom().bits() <= 16384);
        assert!(
            exact.denom().bits() <= 16384,
            "{} denominator bits",
            exact.denom().bits()
        );
    }
    assert_eq!(sum.rounded_f32(), 4.);
}

#[derive(Clone)]
pub(super) enum Fraction {
    // Both expansions contain only finite f64 limbs. The denominator
    // is positive; defer conversion until another fraction meets it.
    Compact { rest: Sum, divisor: Sum },
    Point(BigRational),
    Open(BigRational, BigRational),
}

fn binary_unit(bits: usize) -> BigRational {
    BigRational::from_integer(2.into()).pow(bits as i32)
}

impl Fraction {
    fn ratio(rest: &Sum, divisor: &Sum) -> Self {
        let value = |x: &Sum| x.head_value().expect("finite compact quotient");
        Self::Point(value(rest) / value(divisor))
    }

    fn wide(x: BigRational) -> Self {
        if x.denom().bits() <= 16384 {
            return Self::Point(x);
        }
        let unit = binary_unit(10240);
        let y = x * &unit;
        Self::Open(y.floor() / &unit, y.ceil() / &unit)
    }

    fn bounds(lo: BigRational, hi: BigRational) -> Self {
        if lo == hi {
            return Self::wide(lo);
        }
        if lo.denom().bits() <= 16384 && hi.denom().bits() <= 16384 {
            return Self::Open(lo, hi);
        }
        let unit = binary_unit(10240);
        Self::Open((lo * &unit).floor() / &unit, (hi * &unit).ceil() / &unit)
    }

    #[cfg(test)]
    fn ends(self) -> (BigRational, BigRational) {
        match self {
            Self::Compact { rest, divisor } => Self::ratio(&rest, &divisor).ends(),
            Self::Point(v) => (v.clone(), v),
            Self::Open(lo, hi) => (lo, hi),
        }
    }

    fn plus(&self, other: &Self) -> Self {
        match (self, other) {
            (Self::Compact { rest, divisor }, x) | (x, Self::Compact { rest, divisor }) => {
                Self::ratio(rest, divisor).plus(x)
            }
            (Self::Point(a), Self::Point(b)) => Self::wide(dyadic::plus(a, b)),
            (Self::Point(x), Self::Open(a, b)) | (Self::Open(a, b), Self::Point(x)) => {
                Self::bounds(a + x, b + x)
            }
            (Self::Open(a, b), Self::Open(c, d)) => Self::bounds(a + c, b + d),
        }
    }

    pub(super) fn product(&self, other: &Self) -> Self {
        match (self, other) {
            (Self::Compact { rest, divisor }, x) | (x, Self::Compact { rest, divisor }) => {
                Self::ratio(rest, divisor).product(x)
            }
            (Self::Point(a), Self::Point(b)) => Self::wide(dyadic::product(a, b)),
            (Self::Point(x), Self::Open(a, b)) | (Self::Open(a, b), Self::Point(x)) => {
                if x < &zero() {
                    Self::bounds(b * x, a * x)
                } else {
                    Self::bounds(a * x, b * x)
                }
            }
            (Self::Open(a, b), Self::Open(c, d)) => {
                let mut ends = [a * c, a * d, b * c, b * d];
                ends.sort_unstable();
                let [lo, _, _, hi] = ends;
                Self::bounds(lo, hi)
            }
        }
    }

    pub(super) fn times(&self, x: &Sum) -> Option<Self> {
        if x.0.as_slice() == [1.] && !x.has_remainder() {
            return Some(self.clone());
        }
        Some(self.product(&x.enclosure()?))
    }

    fn reciprocal(self) -> Option<Self> {
        match self {
            Self::Point(x) if x > zero() => Some(Self::wide(x.recip())),
            Self::Open(lo, hi) if lo > zero() => Some(Self::bounds(hi.recip(), lo.recip())),
            _ => None,
        }
    }

    fn oversized(&self) -> bool {
        match self {
            Self::Compact { .. } => false,
            Self::Point(v) => v.numer().bits() > 32768,
            Self::Open(a, b) => a.numer().bits().max(b.numer().bits()) > 32768,
        }
    }

    fn near_limit(&self) -> bool {
        let large = |x: &BigRational| x.numer().bits() > x.denom().bits() + 800;
        match self {
            Self::Compact { .. } => false,
            Self::Point(v) => large(v),
            Self::Open(lo, hi) => large(lo) || large(hi),
        }
    }
}

// One integer unit is half an f32 subnormal. Compare to the actual
// midpoint without first rounding to f64. For an open endpoint the
// interior, not the parity of the endpoint, determines the direction.
fn rounded(value: &BigRational, interior: Ordering) -> f32 {
    let sign = value < &zero() || (value == &zero() && interior == Ordering::Less);
    let n = value.numer().magnitude() << 150usize;
    let d = value.denom().magnitude();
    let q = &n / d;
    let shift = (q.bits() as usize).saturating_sub(24).max(1);
    let direction = if sign { interior.reverse() } else { interior };
    let bits = if shift > 254 {
        f32::INFINITY.to_bits()
    } else {
        let high = (&q >> shift)
            .to_u32_digits()
            .first()
            .copied()
            .unwrap_or_default();
        let mid = (d * (2 * high + 1)) << (shift - 1);
        let up = match n.cmp(&mid).then(direction) {
            Ordering::Less => 0,
            Ordering::Greater => 1,
            Ordering::Equal => high & 1,
        };
        (((shift - 1) as u32) << 23) + high + up
    };
    f32::from_bits(bits | (u32::from(sign) << 31))
}

impl Sum {
    // A fan-in can cancel the entire ordinary head without cancelling
    // its residue. Rebase a growing residue before a later row map can
    // discard an out-of-range value at an absorbing derivative.
    pub(super) fn check_hidden_range(&mut self) {
        if self.1.as_deref().is_some_and(Fraction::near_limit) {
            self.add_at_limit(&Self::default(), &Self::default());
        }
    }

    pub(super) fn retain_product_tail(&mut self, a: f64, b: f64, hi: f64, lo: f64) {
        let bottom = |x: f64| {
            let bits = x.abs().to_bits();
            let e = (bits >> 52) as i32;
            let m = (bits & ((1 << 52) - 1)) | (u64::from(e != 0) << 52);
            e.max(1) - 1075 + m.trailing_zeros() as i32
        };
        if bottom(a) + bottom(b) < -1074 {
            self.keep(Fraction::Point(dyadic::tail(a, b, hi, lo)));
        }
    }

    // An amplified expansion and its quotient residue may separately
    // overflow even when their sum is zero. Combine before range checks.
    pub(super) fn add_at_limit(&mut self, a: &Self, b: &Self) {
        let combined = self.combined_at_limit(a, b);
        self.clear();
        if let Some((hi, tail)) = combined {
            self.add(hi);
            self.keep(tail);
        } else {
            self.invalidate();
        }
    }

    // At a graph join, dense and sparse contributions arrive separately.
    // A provisional subtotal outside binary64 may still cancel. Retain
    // just that subtotal in the rational tail until finish_join, never
    // accepting it as a valid adjoint before all incoming edges are seen.
    pub(crate) fn join_pending(&mut self, other: &Self, scale: f64) {
        let large = |s: &Self| {
            s.0.last().is_some_and(|x| x.abs() >= 2f64.powi(1000))
                || s.1.as_deref().is_some_and(Fraction::near_limit)
        };
        if !large(self) && !large(other) {
            self.add_scaled(other, scale);
            return;
        }
        let combined = self.enclosure().and_then(|current| {
            let factor = Fraction::Point(BigRational::from_float(scale)?);
            Some(current.plus(&other.enclosure()?.product(&factor)))
        });
        self.clear();
        if let Some(sum) = combined {
            if let Some((hi, tail)) = Self::at_limit_limbs(&sum) {
                self.add(hi);
                self.keep(tail);
            } else {
                self.keep(sum);
            }
        } else {
            self.invalidate();
        }
    }

    pub(crate) fn finish_join(&mut self) {
        if self.0.last().is_some_and(|x| x.abs() >= 2f64.powi(1022)) {
            self.add_at_limit(&Self::default(), &Self::default());
        } else {
            self.check_hidden_range();
        }
    }

    fn combined_at_limit(&self, a: &Self, b: &Self) -> Option<(f64, Fraction)> {
        let sum = self
            .enclosure()?
            .plus(&a.enclosure()?.product(&b.enclosure()?));
        Self::at_limit_limbs(&sum)
    }

    fn at_limit_limbs(sum: &Fraction) -> Option<(f64, Fraction)> {
        let max = BigRational::from_float(f64::MAX)?;
        let fits = |x: &BigRational| x <= &max && x >= &(-&max);
        let hi = match sum {
            Fraction::Point(v) if fits(v) => v.to_f64()?,
            Fraction::Open(a, b) if fits(a) && fits(b) => ((a + b) / binary_unit(1)).to_f64()?,
            _ => return None,
        };
        // The leading limb still drives normalization and row overflow
        // checks. Do not leave a large finite value entirely in the tail.
        Some((
            hi,
            sum.plus(&Fraction::Point(BigRational::from_float(-hi)?)),
        ))
    }

    pub(crate) fn has_remainder(&self) -> bool {
        self.1.is_some()
    }

    pub(super) fn head(&self) -> Self {
        Self(self.0.clone(), None)
    }

    pub(super) fn invalidate(&mut self) {
        self.clear();
        self.0.push(f64::NAN);
    }

    fn head_value(&self) -> Option<BigRational> {
        dyadic::head(&self.0)
    }

    fn enclosure(&self) -> Option<Fraction> {
        let head = Fraction::Point(self.head_value()?);
        Some(if let Some(tail) = &self.1 {
            head.plus(tail)
        } else {
            head
        })
    }

    pub(super) fn quotient_residue(&self, d: &Self, q: &Self) -> Option<Fraction> {
        let ratio = self.enclosure()?.product(&d.enclosure()?.reciprocal()?);
        Some(ratio.plus(&Fraction::Point(-q.head_value()?)))
    }

    pub(super) fn tiny_exponential(&self) -> Self {
        let mut part = Self::default();
        part.add_scaled(self, 1. / 16.);
        let Some(base) = part.exp_nonpositive().head_value() else {
            return Self::from(f64::NAN);
        };
        Self(Vec::new(), Some(Box::new(Fraction::wide(base.pow(16)))))
    }

    pub(super) fn positive_tail() -> Self {
        Self(
            Vec::new(),
            Some(Box::new(Fraction::Open(zero(), binary_unit(9000).recip()))),
        )
    }

    pub(crate) fn enclose_tiny_correction(&mut self, sign: i8) {
        if sign != 0 {
            let limit = binary_unit(600).recip();
            self.keep(if sign > 0 {
                Fraction::Open(zero(), limit)
            } else {
                Fraction::Open(-limit, zero())
            });
        }
    }

    pub(super) fn keep_checked(&mut self, part: Option<Fraction>) {
        if let Some(part) = part {
            self.keep(part);
        } else {
            self.invalidate();
        }
    }

    pub(super) fn keep(&mut self, part: Fraction) {
        let merged = if let Some(tail) = self.1.take() {
            tail.plus(&part)
        } else {
            part
        };
        if merged.oversized() {
            self.invalidate();
        } else if !matches!(&merged, Fraction::Point(x) if x==&zero()) {
            self.1 = Some(Box::new(merged));
        }
    }

    // At a midpoint the exponential approximation itself can leave
    // a false residue, even when its stored quotient is exact. Check
    // the original expression before trusting any retained limb.
    pub(crate) fn round_with(&self, compare: impl FnOnce(f64) -> Option<Ordering>) -> f32 {
        if let Some((lower, upper, middle)) = self.neighbors() {
            let midpoint = middle.copysign(self.total());
            let Some(sign) = compare(midpoint) else {
                return f32::NAN;
            };
            if sign == Ordering::Equal {
                return midpoint as f32;
            }
            let bigger = (sign == Ordering::Greater) == midpoint.is_sign_positive();
            return (if bigger { upper } else { lower }).copysign(midpoint as f32);
        }
        if !matches!(self.1.as_deref(), Some(Fraction::Open(..))) {
            return self.rounded_f32();
        }
        let Some(Fraction::Open(lo, hi)) = self.enclosure() else {
            return f32::NAN;
        };
        let a = rounded(&lo, Ordering::Greater);
        let b = rounded(&hi, Ordering::Less);
        if a.to_bits() == b.to_bits() {
            return a;
        }
        let bound = |v: f32| {
            if v.is_finite() {
                f64::from(v)
            } else {
                2f64.powi(128).copysign(f64::from(v))
            }
        };
        let midpoint = if a == 0. && b == 0. {
            0.
        } else if a.is_sign_negative() == b.is_sign_negative()
            && a.to_bits().abs_diff(b.to_bits()) == 1
        {
            (bound(a) + bound(b)) * 0.5
        } else {
            return f32::NAN;
        };
        match compare(midpoint) {
            Some(Ordering::Less) => a,
            Some(Ordering::Equal) => midpoint as f32,
            Some(Ordering::Greater) => b,
            None => f32::NAN,
        }
    }

    pub(super) fn round_interval(&self) -> f32 {
        if matches!(self.1.as_deref(), Some(Fraction::Compact { .. }))
            && self.total().abs() >= 2f64.powi(-250)
            && !self.needs_tiebreak()
        {
            // The retained ratio is below 2^-350. Here it is smaller
            // than an f64 ULP and the nearest f32 boundary is >4 ULPs away.
            return self.total() as f32;
        }
        match self.enclosure() {
            Some(Fraction::Point(x)) => rounded(&x, Ordering::Equal),
            Some(Fraction::Open(lo, hi)) => {
                let a = rounded(&lo, Ordering::Greater);
                let b = rounded(&hi, Ordering::Less);
                if a.to_bits() == b.to_bits() {
                    a
                } else if a == 0. && b == 0. {
                    0.
                } else {
                    f32::NAN
                }
            }
            _ => f32::NAN,
        }
    }
}

#[test]
fn subnormal_products_retain_exact_bits_beyond_the_fused_residual() {
    let q = |x| BigRational::from_float(x).unwrap();
    let tiny = f64::from_bits(1);
    for (a, b) in [
        (tiny, tiny),
        (tiny, -0.5),
        (-tiny, 1.5),
        (f64::MIN_POSITIVE, f64::from_bits(1.0f64.to_bits() + 1)),
        (
            f64::from_bits(2f64.powi(-519).to_bits() + 1),
            f64::from_bits(2f64.powi(-452).to_bits() + 1),
        ),
    ] {
        let mut sum = Sum::default();
        sum.add_product(a, b);
        let exact = q(a) * q(b);
        assert_eq!(sum.enclosure().unwrap().ends(), (exact.clone(), exact));
    }
}

#[test]
fn ordinary_thirds_keep_a_compact_remainder_until_needed() {
    for (x, y) in [(2., 3.), (-1., 3.), (1., 6.)] {
        let q = Sum::from(x).divided_by(&Sum::from(y));
        let mut copied = Sum::default();
        copied.add_scaled(&q, 1.);
        assert!(matches!(
            copied.1.as_deref(),
            Some(Fraction::Compact { .. })
        ));
        assert_eq!(copied.rounded_f32(), (x / y) as f32);
        let mut cancel = Sum::from(-x);
        cancel.add_scaled(&copied, y);
        assert_eq!(cancel.rounded_f32().to_bits(), 0);
    }
}
