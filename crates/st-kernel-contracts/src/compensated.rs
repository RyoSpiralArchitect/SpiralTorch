// SPDX-License-Identifier: AGPL-3.0-or-later
//! Private finite reductions that retain small terms across cancellation.

#[derive(Clone, Default)]
pub(crate) struct Sum {
    partials: Vec<f64>,
}

impl Sum {
    pub(crate) fn clear(&mut self) {
        self.partials.clear();
    }

    pub(crate) fn add_product(&mut self, a: &Self, b: &Self) {
        for &term in &b.partials {
            self.add_scaled(a, term);
        }
    }

    /// Accumulate a scaled expansion without dropping its low parts.
    pub(crate) fn add_scaled(&mut self, other: &Self, scale: f64) {
        if scale != 0. {
            for &term in &other.partials {
                self.product(term, scale);
            }
        }
    }

    pub(crate) fn add(&mut self, mut x: f64) {
        // A non-overlapping expansion, not one uncompensated correction.
        // Keep every lost term until later cancellation has participated.
        let mut count = 0;
        for i in 0..self.partials.len() {
            let mut y = self.partials[i];
            if x.abs() < y.abs() {
                std::mem::swap(&mut x, &mut y);
            }
            let high = x + y;
            let low = y - (high - x);
            if low != 0. {
                self.partials[count] = low;
                count += 1;
            }
            x = high;
        }
        self.partials.truncate(count);
        if x != 0. {
            self.partials.push(x);
        }
    }

    pub(crate) fn product(&mut self, a: f64, b: f64) {
        let product = a * b;
        self.add(product);
        self.add(a.mul_add(b, -product));
    }

    pub(crate) fn terms(&self) -> impl Iterator<Item = f64> + '_ {
        self.partials.iter().copied()
    }

    pub(crate) fn sign(&self) -> std::cmp::Ordering {
        self.partials
            .last()
            .copied()
            .unwrap_or_default()
            .partial_cmp(&0.)
            .unwrap_or(std::cmp::Ordering::Equal)
    }

    pub(crate) fn total(&self) -> f64 {
        self.partials.iter().sum()
    }

    /// Add a row numerator divided by a positive softmax normalizer (or
    /// its square). Feeding only the rounded quotient to a compensated
    /// sum loses the division remainder *before* later rows can cancel.
    /// Returns true if there may be an unrepresented division residual.
    pub(crate) fn add_quotient(&mut self, numerator: &Self, denominator: &Self) -> bool {
        if numerator.partials.is_empty() {
            return false;
        }
        let divisor = denominator.total();
        debug_assert!(divisor >= 1. && divisor.is_finite());
        // A product with leading exponent e can have bits down to e - 105.
        // Below 2^-969 even the FMA residual may underflow (last bit -1074).
        // Mark such divisions for replay if the final row sum is ambiguous.
        const SAFE_PRODUCT: f64 = f64::from_bits((1023 - 969) << 52);
        if denominator.partials.len() > 1 {
            // Different rows can have exactly proportional Z values whose
            // rounded f64 approximations are not proportional. Subtract the
            // *expanded* product so division corrects that error as well.
            let mut residual = numerator.clone();
            let mut truncated = false;
            for _ in 0..26 {
                let part = residual.total() / divisor;
                self.add(part);
                // The expansion stores the smallest nonzero term first.
                truncated |= (part * denominator.partials[0]).abs() <= SAFE_PRODUCT;
                residual.add_scaled(denominator, -part);
                if part.abs() < 1e-80 || residual.partials.is_empty() {
                    break;
                }
            }
            return truncated || !residual.partials.is_empty();
        }
        if divisor == 1. {
            self.add_scaled(numerator, 1.);
            return false;
        }
        let mut truncated = false;
        for &term in &numerator.partials {
            let mut residual = term;
            // Each FMA leaves at most half an ulp of the preceding quotient
            // after scaling. Stop far below the f32 subnormal range even
            // after summation over a usize-sized number of contributions.
            for _ in 0..26 {
                let part = residual / divisor;
                self.add(part);
                truncated |= part.abs() <= SAFE_PRODUCT;
                residual = (-part).mul_add(divisor, residual);
                if part.abs() < 1e-80 || residual == 0. {
                    break;
                }
            }
            truncated |= residual != 0.;
        }
        truncated
    }

    /// Round the finite expansion directly, including subnormal/overflow ties.
    /// Rounding through f64 first can discard the sign of a tiny midpoint tail.
    pub(crate) fn into_f32(mut self) -> f32 {
        let leading = self.total();
        let candidate = (leading as f32).clamp(-f32::MAX, f32::MAX);
        self.add(-f64::from(candidate));
        let residual = self.partials.last().copied().unwrap_or(0.);
        if residual == 0. {
            return candidate;
        }
        let positive = residual > 0.;
        let bits = candidate.to_bits();
        let next_bits = if bits & 0x7fff_ffff == 0 {
            if positive {
                1
            } else {
                0x8000_0001
            }
        } else if positive == (bits >> 31 == 0) {
            bits + 1
        } else {
            bits - 1
        };
        let next = f32::from_bits(next_bits);
        let half_gap = if next.is_infinite() {
            if positive {
                2f64.powi(103)
            } else {
                -2f64.powi(103)
            }
        } else {
            0.5 * (f64::from(next) - f64::from(candidate))
        };
        self.add(-half_gap);
        let comparison = self.partials.last().copied().unwrap_or(0.);
        if (comparison != 0. && (comparison > 0.) == positive)
            || (comparison == 0. && bits & 1 != 0)
        {
            next
        } else if candidate == 0. && !positive {
            -0.
        } else {
            candidate
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn direct_f32_rounding_retains_midpoint_tails() {
        for sign in [1., -1.] {
            let sign_bit = if sign < 0. { 0x8000_0000 } else { 0 };
            for tail in [-1., 0., 1.] {
                for (base, half, bits) in [
                    (1., 2f64.powi(-24), 1f32.to_bits()),
                    (0., 2f64.powi(-150), 0),
                    (2f64.powi(-148), 2f64.powi(-150), 2),
                ] {
                    let mut sum = Sum::default();
                    for value in [base, half, tail * 2f64.powi(-500)] {
                        sum.add(sign * value);
                    }
                    assert_eq!(
                        sum.into_f32().to_bits(),
                        (bits + u32::from(tail > 0.)) | sign_bit
                    );
                }
                let mut sum = Sum::default();
                for value in [f64::from(f32::MAX), 2f64.powi(103), tail] {
                    sum.add(sign * value);
                }
                let bits = if tail < 0. {
                    f32::MAX.to_bits()
                } else {
                    f32::INFINITY.to_bits()
                };
                assert_eq!(sum.into_f32().to_bits(), bits | sign_bit);
            }
        }
    }

    #[test]
    fn nested_cancellation_and_overlapping_retained_parts_round_correctly() {
        for small in [1., f64::from(0.2475f32), 2f64.powi(-149)] {
            let mut sum = Sum::default();
            for value in [
                2f64.powi(300),
                2f64.powi(150),
                small,
                -2f64.powi(150),
                -2f64.powi(300),
            ] {
                sum.add(value);
            }
            assert_eq!(sum.into_f32(), small as f32);
        }
        let mut sum = Sum::default();
        for value in [2f64.powi(46), f64::from(0.2475f32), -2f64.powi(46)] {
            sum.add(value);
        }
        assert_eq!(sum.into_f32(), 0.2475f32);
    }
}
