// SPDX-License-Identifier: AGPL-3.0-or-later
//! Resolve a *single* ambiguous rounding boundary. The interval pass
//! cannot know that two occurrences of a tiny tail are the same number.
//! Cancel those occurrences symbolically, without evaluating exp(-6500).

use super::{ChoicePatch, ChoicePatchGeometry};
use num_bigint::{BigInt, Sign};
use num_traits::FromPrimitive;
use std::{cmp::Ordering, collections::BTreeMap};

#[derive(Clone, Copy)]
pub(super) enum Slot {
    State(usize),
    Route(usize),
}

// Half an f32 subnormal covers both beta*x and every f32 midpoint.
fn units(x: f64) -> Option<BigInt> {
    BigInt::from_f64(x * 2f64.powi(150))
}

// Sum of coefficient * exp(exponent). Denominators are positive.
type Poly = BTreeMap<BigInt, BigInt>;
const GRID: usize = 896;
const MAX_TERMS: usize = 4096;

fn add(p: &mut Poly, exponent: BigInt, coefficient: BigInt) -> Option<()> {
    let c = p.entry(exponent).or_default();
    *c += coefficient;
    (c.bits() <= 4096 && p.len() <= MAX_TERMS).then_some(())
}

fn product(a: &Poly, b: &Poly, budget: &mut usize) -> Option<Poly> {
    *budget = budget.checked_sub(a.len().checked_mul(b.len())?)?;
    let mut out = Poly::new();
    for (x, u) in a {
        for (y, v) in b {
            add(&mut out, x + y, u * v)?;
        }
    }
    Some(out)
}

fn accumulate(out: &mut Poly, terms: Poly, scale: &BigInt) -> Option<()> {
    for (x, c) in terms {
        add(out, x, c * scale)?;
    }
    Some(())
}

pub(super) struct Comparison {
    slot: Slot,
    midpoint: BigInt,
    ratios: BTreeMap<Poly, Poly>,
    budget: usize,
}

impl Comparison {
    pub(super) fn new(slot: Slot, midpoint: f64) -> Option<Self> {
        Some(Self {
            slot,
            midpoint: units(midpoint)?,
            ratios: BTreeMap::new(),
            budget: 262_144,
        })
    }

    fn ratio(&mut self, n: Poly, d: Poly, scale: &BigInt) -> Option<()> {
        if n.is_empty() || scale.sign() == Sign::NoSign {
            return Some(());
        }
        self.budget = self.budget.checked_sub(n.len() + d.len())?;
        accumulate(self.ratios.entry(d).or_default(), n, scale)
    }

    pub(super) fn row(
        &mut self,
        plan: &ChoicePatch,
        x: &[f32],
        scores: &[f32],
        g: &[f32],
    ) -> Option<()> {
        self.budget = self.budget.checked_sub(x.len() * scores.len())?;
        let route = matches!(self.slot, Slot::Route(_));
        let roots = matches!(plan.geometry, ChoicePatchGeometry::Root);
        for group in plan.components() {
            if matches!(self.slot, Slot::State(i) if !group.contains(&i)) {
                continue;
            }
            let uniform = group.iter().all(|&i| x[i] == x[group[0]]);
            if route && (uniform || plan.deterministic(group)) {
                continue;
            }
            // Write z_j = sum_a exp(score_a + beta*x_src(j,a)).
            // p_j is the part of z_j read from the differentiated slot.
            let mut total = BigInt::default();
            for &j in group {
                total += units(f64::from(g[j]))?;
            }
            let normal = !uniform && total.sign() != Sign::NoSign;
            let mut after = Poly::new();
            let mut part = Poly::new();
            for &j in group {
                let mut z = Poly::new();
                let mut p = Poly::new();
                for (a, src) in plan.sources.iter().enumerate() {
                    let t =
                        units(f64::from(scores[a]))? + units(plan.beta() * f64::from(x[src[j]]))?;
                    add(&mut z, t.clone(), 1.into())?;
                    let take = match self.slot {
                        Slot::State(i) => src[j] == i,
                        Slot::Route(b) => a == b,
                    };
                    if take {
                        add(&mut p, t, 1.into())?;
                    }
                }
                if roots && normal {
                    accumulate(&mut after, product(&z, &z, &mut self.budget)?, &1.into())?;
                    accumulate(&mut part, product(&p, &z, &mut self.budget)?, &1.into())?;
                }
                self.ratio(
                    p,
                    z,
                    &units(f64::from(g[j]) * if route && roots { 2. } else { 1. })?,
                )?;
            }
            if !normal {
                continue;
            }
            // The component normalizer contributes -sum(g) d log(A/B).
            // Root: A=sum(z^2), B=sum(exp(x)); probability: A/B=sum(exp(score)).
            if roots {
                if let Slot::State(i) = self.slot {
                    let mut before = Poly::new();
                    for &j in group {
                        add(&mut before, units(f64::from(x[j]))?, 1.into())?;
                    }
                    self.ratio(
                        Poly::from([(units(f64::from(x[i]))?, 1.into())]),
                        before,
                        &total,
                    )?;
                } else {
                    total *= 2;
                }
                self.ratio(part, after, &-total)?;
            } else if let Slot::Route(a) = self.slot {
                let mut weights = Poly::new();
                for &s in scores {
                    add(&mut weights, units(f64::from(s))?, 1.into())?;
                }
                self.ratio(
                    Poly::from([(units(f64::from(scores[a]))?, 1.into())]),
                    weights,
                    &-total,
                )?;
            }
        }
        Some(())
    }

    // Avoid expanding a product of distinct row denominators when the
    // sum of outward-rounded ratios already has a definite sign.
    fn ratio_sign(&self) -> Option<Ordering> {
        let unit = BigInt::from(1u8) << GRID;
        let mut budget = 256;
        let mut lo = -(&self.midpoint << GRID);
        let mut hi = lo.clone();
        for (d, n) in &self.ratios {
            let (peak, _) = d.last_key_value()?;
            let (dl, dh) = bounds(d, peak, &unit, &mut budget)?;
            if dl.sign() != Sign::Plus {
                return None;
            }
            let (nl, nh) = bounds(n, peak, &unit, &mut budget)?;
            let denom_lo = if nl.sign() == Sign::Minus { &dl } else { &dh };
            let denom_hi = if nh.sign() == Sign::Minus { &dh } else { &dl };
            // Signed integer division truncates toward zero.
            lo += (nl << GRID) / denom_lo - 1u8;
            hi += (nh << GRID) / denom_hi + 1u8;
        }
        interval_sign(lo, hi)
    }

    pub(super) fn finish(mut self) -> Option<Ordering> {
        let size = self
            .ratios
            .keys()
            .fold(1usize, |p, d| p.saturating_mul(d.len()));
        if size > MAX_TERMS {
            if let Some(sign) = self.ratio_sign() {
                return Some(sign);
            }
        }
        let mut diff = Poly::from([(BigInt::default(), -self.midpoint)]);
        let mut den = Poly::from([(BigInt::default(), 1.into())]);
        for (d, mut n) in self.ratios {
            n.retain(|_, c| c.sign() != Sign::NoSign);
            if n.is_empty() {
                continue;
            }
            diff = product(&diff, &d, &mut self.budget)?;
            accumulate(&mut diff, product(&n, &den, &mut self.budget)?, &1.into())?;
            den = product(&den, &d, &mut self.budget)?;
        }
        diff.retain(|_, c| c.sign() != Sign::NoSign);
        // Summation by parts: descending exponentials are strictly
        // decreasing and positive. Consistent prefix signs suffice.
        // We may also stop when the next gap dominates every tail term.
        let gap = BigInt::from(diff.values().map(BigInt::bits).max().unwrap_or(0) + 13) << 150usize;
        let mut terms = diff.iter().rev().peekable();
        let mut prefix = BigInt::default();
        let mut sign = Ordering::Equal;
        while let Some((x, c)) = terms.next() {
            prefix += c;
            let current = prefix.cmp(&BigInt::default());
            if current != Ordering::Equal {
                if sign != Ordering::Equal && current != sign {
                    return bounded_sign(&diff);
                }
                sign = current;
                if terms.peek().is_some_and(|(y, _)| x - *y >= gap) {
                    break;
                }
            }
        }
        Some(sign)
    }
}

// Rigorous fallback for opposing prefixes. Divide by the largest
// exponential, so a gap of one remains a gap of one even at -6500.
// For 0 <= t < 1, 1-t <= exp(-t) <= 1/(1+t). Square both bounds
// outwards to undo the halving. Never accept a sign across zero.
fn bounded_sign(diff: &Poly) -> Option<Ordering> {
    let (peak, _) = diff.last_key_value()?;
    let unit = BigInt::from(1u8) << GRID;
    let (lo, hi) = bounds(diff, peak, &unit, &mut 256)?;
    interval_sign(lo, hi)
}

fn bounds(
    diff: &Poly,
    peak: &BigInt,
    unit: &BigInt,
    budget: &mut usize,
) -> Option<(BigInt, BigInt)> {
    const STEPS: usize = 384;
    *budget = budget.checked_sub(diff.len())?;
    let limit = BigInt::from(GRID) << 150usize;
    let mut lower = BigInt::default();
    let mut upper = BigInt::default();
    for (x, c) in diff {
        let gap = peak - x;
        let (lo, hi) = if gap.sign() == Sign::Minus {
            return None;
        } else if gap.sign() == Sign::NoSign {
            (unit.clone(), unit.clone())
        } else if gap >= limit {
            (BigInt::default(), 1.into())
        } else {
            let t = gap << (GRID - STEPS - 150);
            let mut l = unit - &t;
            let den = unit + t;
            let mut h = ((unit << GRID) + &den - 1u8) / den;
            for _ in 0..STEPS {
                l = (&l * &l) >> GRID;
                h = (&h * &h + unit - 1u8) >> GRID;
            }
            (l, h)
        };
        if c.sign() == Sign::Minus {
            lower += hi * c;
            upper += lo * c;
        } else {
            lower += lo * c;
            upper += hi * c;
        }
    }
    Some((lower, upper))
}

fn interval_sign(lower: BigInt, upper: BigInt) -> Option<Ordering> {
    if lower.sign() == Sign::Plus {
        Some(Ordering::Greater)
    } else if upper.sign() == Sign::Minus {
        Some(Ordering::Less)
    } else {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn root_normalization_and_signed_contributions_are_distinct() {
        let plan =
            ChoicePatch::new(vec![vec![0, 1], vec![1, 0]], ChoicePatchGeometry::Root).unwrap();
        // The two outputs are equal. For seed [1,0] the state
        // derivatives are softmax([2,0]); the route derivatives are
        // +/- (e-1)/(e+1). Both normalizers enter these comparisons.
        for (slot, midpoint, expected) in [
            (Slot::State(0), 0.5, Ordering::Greater),
            (Slot::State(1), 0.5, Ordering::Less),
            (Slot::Route(0), 0., Ordering::Greater),
            (Slot::Route(1), 0., Ordering::Less),
        ] {
            let mut check = Comparison::new(slot, midpoint).unwrap();
            check.row(&plan, &[2., 0.], &[0., 0.], &[1., 0.]).unwrap();
            assert_eq!(check.finish(), Some(expected));
        }
    }

    #[test]
    fn comparison_never_guesses_an_order() {
        let mut budget = 0;
        let term = Poly::from([(0.into(), 1.into())]);
        assert!(product(&term, &term, &mut budget).is_none());
        let mut check = Comparison::new(Slot::Route(0), 0.).unwrap();
        check
            .ratio(
                Poly::from([(0.into(), (-2).into()), (1.into(), 1.into())]),
                term,
                &1.into(),
            )
            .unwrap();
        assert_eq!(check.finish(), Some(Ordering::Less));
        // (exp(2^-150) - 1)^3 is about 2^-450, large enough to
        // separate from zero here; its fourth power is not.
        let p = Poly::from([
            (0.into(), (-1).into()),
            (1.into(), 3.into()),
            (2.into(), (-3).into()),
            (3.into(), 1.into()),
        ]);
        assert_eq!(bounded_sign(&p), Some(Ordering::Greater));
        let fourth = product(
            &p,
            &Poly::from([(0.into(), (-1).into()), (1.into(), 1.into())]),
            &mut 8,
        )
        .unwrap();
        assert_eq!(bounded_sign(&fourth), None);
    }
}
