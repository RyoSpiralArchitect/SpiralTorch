// SPDX-License-Identifier: AGPL-3.0-or-later
//! Exponential weights for cancellation-sensitive choice pullbacks.
//! Inputs are sums of f32 logits and possibly half-logits, so their
//! smallest possible increment is exactly 2^-150 on every backend.

use super::Sum;
use std::sync::OnceLock;

// Four extra bits cover the split used for the wide exponential.
const BOTTOM: i32 = -154;

fn powers() -> &'static [Sum] {
    static TABLE: OnceLock<Vec<Sum>> = OnceLock::new();
    TABLE.get_or_init(|| {
        // exp(-t) through t^4. The first omitted term is below 2^-750.
        // Keep extra limbs while squaring: errors can double at each step.
        let t = 2f64.powi(BOTTOM);
        let mut first = Sum::from(1.);
        first.add(-t);
        first.add(t * t * 0.5);
        first.add_scaled(&Sum::from(-t.powi(3)).divided_by(&Sum::from(6.)), 1.);
        first.add_scaled(&Sum::from(t.powi(4)).divided_by(&Sum::from(24.)), 1.);
        let mut table = vec![first.head()];
        for i in 0..(9 - BOTTOM) as usize {
            let prev = &table[i];
            table.push(prev.product(prev).leading(11));
        }
        table
    })
}

impl Sum {
    fn leading(mut self, count: usize) -> Self {
        // These are already approximations to transcendental weights,
        // not exact rational coefficients in the pullback.
        self.1 = None;
        if self.0.len() <= count {
            return self;
        }
        let mut result = Self::default();
        for _ in 0..count {
            let high = self.total();
            if high == 0. {
                break;
            }
            result.add(high);
            self.add(-high);
        }
        result
    }

    /// exp(a+b) must agree with exp(a)*exp(b) even when terms of
    /// order a*b become visible only after a large cotangent. Do not
    /// discard them by first rounding exp_m1 to a single f64.
    pub(crate) fn exp_nonpositive(mut self) -> Self {
        let gap = self.total();
        debug_assert!(gap <= 0.);
        if gap == 0. {
            return Self::from(1.);
        }
        if gap < -6300. {
            // Strictly positive, but smaller than 2^-9000. Keep that
            // distinction from an exact zero when resolving a midpoint.
            return Self::positive_tail();
        }
        if gap < -600. {
            return self.tiny_exponential();
        }
        self.add(-gap);
        let table = powers();
        let mut weight = Self::from(1.);
        let mut divisor = Self::from(1.);
        for x in std::iter::once(gap).chain(self.components()) {
            let part = if x < 0. { &mut weight } else { &mut divisor };
            let bits = x.abs().to_bits();
            let exponent = (bits >> 52) as i32 - 1023 - 52;
            let mut digits = (bits & ((1 << 52) - 1)) | (1 << 52);
            while digits != 0 {
                let i = exponent + digits.trailing_zeros() as i32 - BOTTOM;
                *part = part.product(&table[i as usize]).leading(8);
                digits &= digits - 1;
            }
        }
        if divisor.0.as_slice() == [1.] {
            weight
        } else {
            weight.quotient::<false>(&divisor).leading(8)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn preserves_multiplicativity_beyond_the_f32_dynamic_range() {
        for d in [2f64.powi(BOTTOM), 2f64.powi(-60), 0.03125, 1., 9.8125, 65.] {
            let a = Sum::from(-d).exp_nonpositive();
            let b = Sum::from(-2. * d).exp_nonpositive();
            assert!((a.total() / (-d).exp() - 1.).abs() < 1e-14);
            assert!(a.product(&a).difference(&b).total().abs() < 2f64.powi(-300));
        }
    }
}
