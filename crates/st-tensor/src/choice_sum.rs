// SPDX-License-Identifier: AGPL-3.0-or-later

//! Short floating-point expansions for sparse routing boundaries. Keep
//! cancellation residues until *after* taking the difference of products.
//! Inputs are finite f32 values. Divide in a separate gauge before
//! applying further Jacobians to an already large quotient numerator.

#[derive(Default, Clone)]
pub(crate) struct Sum(Vec<f64>, Option<Box<remainder::Fraction>>);

mod exponential;
mod remainder;

impl Sum {
    pub fn from(x: f64) -> Self {
        let mut s = Self::default();
        s.add(x);
        s
    }

    pub fn clear(&mut self) {
        self.0.clear();
        self.1 = None;
    }

    pub fn components(&self) -> impl Iterator<Item = f64> + '_ {
        self.0.iter().copied()
    }

    // Grow a nonoverlapping expansion. The larger operand is first in
    // FastTwoSum. The residue is exact, not an estimate of relative error.
    pub fn add(&mut self, mut x: f64) {
        if x == 0. {
            return;
        }
        if !x.is_finite() || self.0.last().is_some_and(|v| !v.is_finite()) {
            self.invalidate();
            return;
        }
        let mut used = 0;
        for i in 0..self.0.len() {
            let mut y = self.0[i];
            if x.abs() < y.abs() {
                std::mem::swap(&mut x, &mut y);
            }
            let high = x + y;
            if !high.is_finite() {
                self.invalidate();
                return;
            }
            let low = y - (high - x);
            if low != 0. {
                self.0[used] = low;
                used += 1;
            }
            x = high;
        }
        self.0.truncate(used);
        if x != 0. {
            self.0.push(x);
        }
    }

    pub fn add_product(&mut self, a: f64, b: f64) {
        let hi = a * b;
        let lo = a.mul_add(b, -hi);
        // Even a fused multiply-add can lose bits below 2^-1074.
        // A product of two 53-bit significands can straddle that edge
        // before the leading limb itself becomes subnormal.
        if hi.abs() < 2f64.powi(-968) && a != 0. && b != 0. {
            self.retain_product_tail(a, b, hi, lo);
        }
        self.add(lo);
        self.add(hi);
    }

    fn invalid(&self) -> bool {
        self.0.last().is_some_and(|x| !x.is_finite())
    }

    pub fn add_scaled(&mut self, other: &Self, scale: f64) {
        if self.invalid() || other.invalid() || !scale.is_finite() {
            self.invalidate();
            return;
        }
        if scale != 0. {
            if (self.has_remainder() || other.has_remainder())
                && (self.0.last().is_some_and(|v| v.abs() >= 2f64.powi(1022))
                    || other
                        .0
                        .last()
                        .is_some_and(|v| (v * scale).abs() >= 2f64.powi(1022)))
            {
                self.add_at_limit(other, &Self::from(scale));
                return;
            }
            for &x in &other.0 {
                self.add_product(x, scale);
            }
            if let Some(tail) = &other.1 {
                self.keep_checked(tail.times(&Self::from(scale)));
            }
            self.check_hidden_range();
        }
    }

    pub fn add_product_sum(&mut self, a: &Self, b: &Self) {
        if self.invalid() || a.invalid() || b.invalid() {
            self.invalidate();
            return;
        }
        if (a.0.is_empty() && !a.has_remainder()) || (b.0.is_empty() && !b.has_remainder()) {
            return;
        }
        if (self.has_remainder() || a.has_remainder() || b.has_remainder())
            && (self.0.last().is_some_and(|x| x.abs() >= 2f64.powi(1022))
                || a.0
                    .last()
                    .zip(b.0.last())
                    .is_some_and(|(x, y)| (x * y).abs() >= 2f64.powi(1022)))
        {
            self.add_at_limit(a, b);
            return;
        }
        for &v in &b.0 {
            for &u in &a.0 {
                self.add_product(u, v);
            }
        }
        if !self.total().is_finite() || !a.total().is_finite() || !b.total().is_finite() {
            self.0 = vec![f64::NAN];
            self.1 = None;
            return;
        }
        if let Some(left) = &a.1 {
            self.keep_checked(left.times(&b.head()));
            if let Some(right) = &b.1 {
                self.keep(left.product(right));
            }
        }
        if let Some(right) = &b.1 {
            self.keep_checked(right.times(&a.head()));
        }
        self.check_hidden_range();
    }

    pub fn product(&self, other: &Self) -> Self {
        let mut out = Self::default();
        out.add_product_sum(self, other);
        out
    }

    pub fn difference(&self, rhs: &Self) -> Self {
        let mut d = self.clone();
        d.add_scaled(rhs, -1.);
        d
    }

    /// Retain the low part of a ratio until terms sharing the same
    /// normalization have met. A single f64 quotient can make e.g.
    /// 6 * (1/6) - 1 visible after applying a large f32 seed.
    pub fn divided_by(&self, denominator: &Self) -> Self {
        self.quotient::<true>(denominator)
    }

    pub(crate) fn quotient<const RETAIN: bool>(&self, denominator: &Self) -> Self {
        let d = denominator.total();
        if d <= 0. || !d.is_finite() || !self.total().is_finite() {
            return Self::from(f64::NAN);
        }
        let mut rest = self.clone();
        let mut divisor = denominator.head();
        // Bring small relay partitions out of the subnormal range before
        // subtracting products; a power of two does not round the significand.
        if d < 2f64.powi(-512) {
            let lift = 2f64.powi(512);
            rest.clear();
            rest.add_scaled(self, lift);
            divisor.clear();
            divisor.add_scaled(&denominator.head(), lift);
        }
        let d = divisor.total();
        let mut quotient = Self::default();
        // Ten residual corrections cover the f32 exponent spread even
        // for an inverse key weight followed by a large adjoint.
        for _ in 0..10 {
            let next = rest.total() / d;
            if next == 0. {
                break;
            }
            quotient.add(next);
            rest.add_scaled(&divisor, -next);
        }
        if !RETAIN || !quotient.total().is_finite() || !rest.total().is_finite() {
            return quotient;
        }
        // Do not mistake the error in e.g. (1/3)*3 for a deciding
        // residue at an f32 midpoint. Keep the undivided remainder.
        if !denominator.has_remainder()
            && !rest.has_remainder()
            && !rest.0.is_empty()
            && (rest.total() / d).abs() < 2f64.powi(-350)
        {
            quotient.keep(remainder::Fraction::Compact { rest, divisor });
        } else if denominator.has_remainder() || rest.has_remainder() || !rest.0.is_empty() {
            let remainder = self.quotient_residue(denominator, &quotient);
            quotient.keep_checked(remainder);
            quotient.check_hidden_range();
        }
        quotient
    }

    /// Validate finite f32 probabilities before rounding their sum to a scalar.
    /// Even one subnormal term beyond an inclusive endpoint must be rejected.
    pub fn probability_mass(row: &[f32]) -> Option<Self> {
        let mut mass = Self::default();
        for &p in row {
            if !(0.0..=1.0).contains(&p) {
                return None;
            }
            mass.add(f64::from(p));
        }
        let tolerance = 8. * f64::from(f32::EPSILON);
        let mut residual = mass.clone();
        residual.add(-(1. + tolerance));
        if residual.total() > 0. {
            return None;
        }
        residual.add(2. * tolerance);
        (residual.total() >= 0.).then_some(mass)
    }

    pub fn total(&self) -> f64 {
        // An empty expansion is exact cancellation. Emit +0 also in JS,
        // where Object.is distinguishes the two signs of zero.
        self.0.iter().fold(0., |s, x| s + x)
    }

    fn neighbors(&self) -> Option<(f32, f32, f64)> {
        let value = self.total();
        let approx = value as f32;
        if !value.is_finite() {
            return None;
        }
        let abs = value.abs();
        let nearest = approx.abs();
        if abs == f64::from(nearest) {
            return None;
        }
        let lower = if abs < f64::from(nearest) {
            f32::from_bits(nearest.to_bits() - 1)
        } else {
            nearest
        };
        let upper = f32::from_bits(lower.to_bits() + 1);
        let bound = if upper.is_infinite() {
            2f64.powi(128)
        } else {
            f64::from(upper)
        };
        let middle = (f64::from(lower) + bound) * 0.5;
        (abs.to_bits().abs_diff(middle.to_bits()) <= 4).then_some((lower, upper, middle))
    }

    pub(crate) fn needs_tiebreak(&self) -> bool {
        self.neighbors().is_some()
    }

    pub(crate) fn nearby_midpoint(&self) -> Option<f64> {
        self.neighbors().map(|(_, _, m)| m.copysign(self.total()))
    }

    /// Round an observable gradient once. A leading f64 at the midpoint
    /// of two f32s can hide the deciding limb, even at the overflow edge.
    pub fn rounded_f32(&self) -> f32 {
        let value = self.total();
        let approx = value as f32;
        if self.has_remainder() {
            return self.round_interval();
        }
        let Some((lower, upper, middle)) = self.neighbors() else {
            return approx;
        };
        let mut rest = self.clone();
        rest.add(-middle.copysign(value));
        let side = rest.total() * value.signum();
        let rounded = if side < 0. || (side == 0. && lower.to_bits() & 1 == 0) {
            lower
        } else {
            upper
        };
        rounded.copysign(approx)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn uniform_row_mass_multiplies_the_actual_corrected_quantity() {
        let mut x = Sum::default();
        x.add_scaled(&Sum::from(1.).divided_by(&Sum::from(3.)), 3.);
        x.add(-1.);
        for _ in 0..13 {
            let prev = std::mem::take(&mut x);
            x.add_scaled(&prev, 2f64.powi(120));
        }
        let mut g = Sum::default();
        g.add_scaled(&x, 3.);
        assert_eq!(Sum::from(6.).product(&g).rounded_f32(), 0.);
    }

    #[test]
    fn arithmetic_errors_cannot_disappear_in_a_zero_scale() {
        let invalid = Sum::from(f64::NAN);
        let mut scaled = Sum::default();
        scaled.add_scaled(&invalid, 0.);
        assert!(scaled.rounded_f32().is_nan());
        assert!(invalid.product(&Sum::default()).rounded_f32().is_nan());
    }

    #[test]
    fn late_rounding_separates_exact_ties_from_sub_quotient_residuals() {
        let p = Sum::from(2f64.powi(103)).divided_by(&Sum::from(3.));
        let mut sum = Sum::from(f64::from(f32::MAX));
        sum.add_scaled(&p, 3.);
        assert_eq!(sum.rounded_f32(), f32::INFINITY);
        sum.add(-2f64.powi(-750));
        assert_eq!(sum.rounded_f32(), f32::MAX);
        sum.add(2f64.powi(-749));
        assert_eq!(sum.rounded_f32(), f32::INFINITY);
    }

    #[test]
    fn rounding_resolves_midpoints_including_zero_and_overflow() {
        for lower in [
            0.,
            f32::from_bits(1),
            1.,
            f32::from_bits(1f32.to_bits() + 1),
            f32::MAX,
        ] {
            let upper = f32::from_bits(lower.to_bits() + 1);
            let high = if upper.is_finite() {
                f64::from(upper)
            } else {
                2f64.powi(128)
            };
            let midpoint = (f64::from(lower) + high) / 2.;
            for sign in [1., -1.] {
                for (offset, expected) in [(-1., lower), (0., midpoint as f32), (1., upper)] {
                    let mut s = Sum::from(sign * midpoint);
                    s.add(sign * offset * 2f64.powi(-250));
                    assert_eq!(
                        s.rounded_f32().to_bits(),
                        (sign as f32 * expected).to_bits()
                    );
                }
            }
        }
    }

    #[test]
    fn inclusive_unit_interval_is_checked_before_rounding() {
        let tol = 8. * f32::EPSILON;
        for row in [vec![1., tol], vec![1. - tol], vec![1., tol, 0.]] {
            assert!(Sum::probability_mass(&row).is_some());
        }
        for row in [
            vec![1., tol, f32::from_bits(1)],
            vec![tol, 2.0_f32.powi(-54), 1.],
            vec![1. - tol - f32::EPSILON],
            vec![f32::NAN],
            vec![1., -tol],
        ] {
            assert!(Sum::probability_mass(&row).is_none());
        }
    }

    #[test]
    fn cancellation_keeps_mixed_scales() {
        let mut x = Sum::from(1.);
        let y = 2.0_f64.powi(-90);
        x.add(y);
        let mut z = x.product(&x);
        z.add(-1.);
        z.add(-2. * y);
        assert_eq!(z.total(), y * y);
        let mut x = Sum::from(f64::from(f32::MAX));
        let tiny = f64::from(f32::from_bits(1));
        x.add(tiny);
        x.add(-f64::from(f32::MAX));
        assert_eq!(x.total(), tiny);
        x.add(-tiny);
        assert_eq!(x.total().to_bits(), 0);
    }
}
