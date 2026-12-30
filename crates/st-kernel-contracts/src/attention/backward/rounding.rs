// SPDX-License-Identifier: AGPL-3.0-or-later
//! Two distinct reduction problems: round one exact row numerator by
//! comparison, and disambiguate unresolved ties across unrelated divisors.
use super::{
    retained::{ratio, RawRow},
    AttentionError, Sum,
};
use num_rational::BigRational;
use std::cmp::Ordering;

#[derive(Clone, Copy)]
struct Midpoint {
    lower: f32,
    upper: f32,
    value: f64,
}

impl Midpoint {
    fn near(estimate: f64, tolerance: f64) -> Option<Self> {
        let abs = estimate.abs();
        let nearest = abs as f32;
        // An f32 midpoint is itself exactly representable in f64. Use
        // magnitudes to keep both signed zeros and the overflow edge simple.
        let bits = if abs < f64::from(nearest) {
            nearest.to_bits() - 1
        } else {
            nearest.to_bits()
        };
        let a = f32::from_bits(bits);
        let b = f32::from_bits(bits + 1);
        let midpoint = if b.is_infinite() {
            f64::from(f32::MAX) + 2f64.powi(103)
        } else {
            (f64::from(a) + f64::from(b)) * 0.5
        };
        if (abs - midpoint).abs() > tolerance {
            return None;
        }
        let (lower, upper, value) = if estimate.is_sign_negative() {
            (-b, -a, -midpoint)
        } else {
            (a, b, midpoint)
        };
        Some(Self {
            lower,
            upper,
            value,
        })
    }

    fn choose(self, order: Ordering) -> f32 {
        if self.value == 0. {
            return if order.is_lt() { -0. } else { 0. };
        }
        if order.is_lt() || (order.is_eq() && self.lower.to_bits() & 1 == 0) {
            self.lower
        } else {
            self.upper
        }
    }
}

pub(super) fn near_boundary(value: f64, guard: f64) -> bool {
    Midpoint::near(value, guard).is_some()
}

/// One division: compare the scaled numerator to midpoint * Z^2 rather
/// than asking a previously rounded quotient which side it lies on.
pub(super) fn single(
    n: &Sum,
    scale: f64,
    d: &Sum,
    estimate: f64,
    raw: Option<&RawRow<'_>>,
    reconstruct: impl FnOnce(&RawRow<'_>) -> BigRational,
) -> f32 {
    // Underflow in a retained product can erase or even reverse the
    // residual before contraction. Zero is also a sign boundary.
    if let Some(row) = raw.filter(|_| estimate.abs() < 1e-57) {
        return if reconstruct(row) * ratio(scale) < ratio(0.) {
            -0.
        } else {
            0.
        };
    }
    if estimate == 0. {
        // The empty expansion sums to -0 in f64. Only an actually negative
        // numerator after scaling should produce a negative zero.
        let sign = n.sign();
        return if scale != 0. && sign.is_ne() && sign.is_lt() != scale.is_sign_negative() {
            -0.
        } else {
            0.
        };
    }
    let Some(mid) = Midpoint::near(estimate, estimate.abs() * (16. * f64::EPSILON)) else {
        return estimate as f32;
    };
    if let Some(raw) = raw {
        return mid.choose((reconstruct(raw) * ratio(scale)).cmp(&ratio(mid.value)));
    }
    let mut difference = Sum::default();
    difference.add_scaled(n, scale);
    difference.add_scaled(d, -mid.value);
    mid.choose(difference.sign())
}

fn exact(x: &Sum) -> BigRational {
    x.terms()
        .map(|term| BigRational::from_float(term).expect("finite attention expansion"))
        .sum()
}

// Per-lane limits alone allow the Cartesian product of keys, dimensions
// and distinct denominators to consume the entire host. Count each retained
// key once for the lifetime of the pass, even after its numerator cancels.
#[derive(Default)]
pub(super) struct ReplayBudget {
    keys: usize,
    bits: u64,
}

impl ReplayBudget {
    const KEYS: usize = 1 << 18;
    const BITS: u64 = 1 << 25;

    fn charge(&mut self, bits: u64) -> Result<(), AttentionError> {
        if self.keys >= Self::KEYS || bits > Self::BITS - self.bits {
            return Err(AttentionError::Overflow);
        }
        self.keys += 1;
        self.bits += bits;
        Ok(())
    }
}

// A large collection of equal and opposite rows can have an enormous
// intermediate common denominator even when the answer is exactly zero.
// Group before reducing, only on the rare ambiguous-boundary replay.
struct Replay {
    midpoint: Midpoint,
    buckets: Vec<BigRational>,
    denominator_bits: u64,
}

impl Replay {
    const LIMIT: u64 = 65_536;
    const MAX_BUCKETS: usize = 1024;
    const STORAGE_BITS: u64 = 4 * Self::LIMIT;

    fn new(midpoint: Midpoint) -> Box<Self> {
        Box::new(Self {
            midpoint,
            buckets: Vec::new(),
            denominator_bits: 0,
        })
    }

    fn add(&mut self, budget: &mut ReplayBudget, term: BigRational) -> Result<(), AttentionError> {
        if term.numer().bits() == 0 {
            return Ok(());
        }
        let bits = term.denom().bits();
        if bits > Self::LIMIT {
            return Err(AttentionError::Overflow);
        }
        match self
            .buckets
            .binary_search_by(|v| v.denom().cmp(term.denom()))
        {
            Ok(i) => {
                // Keep the denominator key even when the subtotal is zero.
                // Reducing here would change both bucket ordering and budget.
                let (n, d) = term.into_raw();
                self.buckets[i] = BigRational::new_raw(self.buckets[i].numer() + n, d);
            }
            Err(i) => {
                if self.buckets.len() == Self::MAX_BUCKETS
                    || self.denominator_bits + bits > Self::STORAGE_BITS
                {
                    return Err(AttentionError::Overflow);
                }
                budget.charge(bits)?;
                self.buckets
                    .try_reserve(1)
                    .map_err(|_| AttentionError::Overflow)?;
                self.denominator_bits += bits;
                self.buckets.insert(i, term);
            }
        }
        Ok(())
    }

    fn finish(self) -> Result<f32, AttentionError> {
        let mut residual = ratio(-self.midpoint.value);
        for subtotal in self.buckets {
            let (n, d) = subtotal.into_raw();
            if n.bits() != 0 {
                residual += BigRational::new(n, d);
                if residual.denom().bits() > Self::LIMIT {
                    return Err(AttentionError::Overflow);
                }
            }
        }
        Ok(self.midpoint.choose(residual.numer().cmp(&0.into())))
    }
}

#[derive(Default)]
pub(super) struct Ratios {
    sum: Sum,
    truncated: bool,
    replay: Option<Box<Replay>>,
}

impl Ratios {
    pub(super) fn add(
        &mut self,
        budget: &mut ReplayBudget,
        n: &Sum,
        d: &Sum,
        raw: Option<&RawRow<'_>>,
        reconstruct: impl FnOnce(&RawRow<'_>) -> BigRational,
    ) -> Result<(), AttentionError> {
        if let Some(state) = self.replay.as_mut() {
            if raw.is_some() || n.terms().next().is_some() {
                state.add(
                    budget,
                    if let Some(raw) = raw {
                        reconstruct(raw)
                    } else {
                        exact(n) / exact(d)
                    },
                )?;
            }
        } else {
            self.truncated |= self.sum.add_quotient(n, d) | raw.is_some();
        }
        Ok(())
    }

    /// The omitted quotient tails (<1e-80 per partial, before the final
    /// residual factor) cannot reach 1e-57 even over a usize of rows.
    /// Only ambiguous f32 midpoints or the sign of a rounded zero need replay.
    pub(super) fn prepare(&mut self) -> bool {
        if !self.truncated {
            return false;
        }
        let value = self.sum.total();
        if value.abs() < 1e-57 {
            let zero = Midpoint {
                lower: -0.,
                upper: 0.,
                value: 0.,
            };
            self.replay = Some(Replay::new(zero));
        } else if let Some(mid) = Midpoint::near(value, value.abs() * (16. * f64::EPSILON)) {
            let mut remainder = self.sum.clone();
            remainder.add(-mid.value);
            if remainder.total().abs() < 1e-57 {
                self.replay = Some(Replay::new(mid));
            }
        }
        self.replay.is_some()
    }

    pub(super) fn replaying(&self) -> bool {
        self.replay.is_some()
    }

    pub(super) fn finish(self) -> Result<f32, AttentionError> {
        if let Some(state) = self.replay {
            state.finish()
        } else if self.sum.terms().next().is_none() {
            // An empty expansion is exact cancellation, not a negative
            // residual rounded to zero. Iterator::sum starts at -0.0.
            Ok(0.)
        } else {
            Ok(self.sum.into_f32())
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn scalar(x: f64) -> Sum {
        let mut s = Sum::default();
        s.add(x);
        s
    }

    #[test]
    fn replay_budget_is_shared_across_output_lanes() {
        let mid = Midpoint {
            lower: -0.,
            upper: 0.,
            value: 0.,
        };
        let half = BigRational::new(1.into(), 2.into());
        for mut budget in [
            ReplayBudget {
                keys: ReplayBudget::KEYS - 1,
                bits: 0,
            },
            ReplayBudget {
                keys: 0,
                bits: ReplayBudget::BITS - 2,
            },
        ] {
            let mut first = Replay::new(mid);
            first.add(&mut budget, half.clone()).unwrap();
            first.add(&mut budget, -half.clone()).unwrap();
            let mut second = Replay::new(mid);
            assert_eq!(
                second.add(&mut budget, half.clone()),
                Err(AttentionError::Overflow)
            );
            assert!(second.buckets.is_empty());
            assert_eq!(first.finish().unwrap().to_bits(), 0);
        }
    }

    #[test]
    fn replay_budget_counts_distinct_keys_not_occurrences() {
        let mut budget = ReplayBudget::default();
        let mut state = Replay::new(Midpoint {
            lower: -0.,
            upper: 0.,
            value: 0.,
        });
        for d in 1..=Replay::MAX_BUCKETS {
            let x = BigRational::new(1.into(), d.into());
            state.add(&mut budget, x.clone()).unwrap();
            state.add(&mut budget, -x).unwrap();
        }
        assert_eq!(
            state.add(
                &mut budget,
                BigRational::new(1.into(), (Replay::MAX_BUCKETS + 1).into())
            ),
            Err(AttentionError::Overflow)
        );
        assert_eq!(state.finish().unwrap().to_bits(), 0);
    }

    #[test]
    fn unrelated_divisors_at_normal_subnormal_and_overflow_midpoints() {
        for (lower, upper, mid) in [
            (0., f32::from_bits(1), 2f64.powi(-150)),
            (1., f32::from_bits(1f32.to_bits() + 1), 1. + 2f64.powi(-24)),
            (
                f32::MAX,
                f32::INFINITY,
                f64::from(f32::MAX) + 2f64.powi(103),
            ),
        ] {
            for sign in [1., -1.] {
                for tail in [-1., 0., 1.] {
                    // 1/3 + 1/5 + 7/15 = 1. Retain tails far below the
                    // truncation bound on both sides of the true midpoint.
                    let terms = [
                        (mid, 3.),
                        (mid, 5.),
                        (7. * mid, 15.),
                        (tail * 2f64.powi(-450), 1.),
                    ];
                    let mut budget = ReplayBudget::default();
                    let mut accumulate = |s: &mut Ratios| {
                        for (n, d) in terms {
                            s.add(
                                &mut budget,
                                &scalar(n * sign),
                                &scalar(d),
                                None,
                                |_| unreachable!(),
                            )
                            .unwrap();
                        }
                    };
                    let mut sum = Ratios::default();
                    accumulate(&mut sum);
                    assert!(sum.prepare());
                    accumulate(&mut sum);
                    let expected = if tail < 0. || (tail == 0. && lower.to_bits() & 1 == 0) {
                        lower
                    } else {
                        upper
                    };
                    assert_eq!(
                        sum.finish().unwrap().to_bits(),
                        (sign as f32 * expected).to_bits()
                    );
                }
            }
        }
    }
}
