// SPDX-License-Identifier: AGPL-3.0-or-later
//! Resolve a *single* ambiguous rounding boundary. The interval pass
//! cannot know that two occurrences of a tiny tail are the same number.
//! Cancel those occurrences symbolically, without evaluating exp(-6500).

use super::{ChoicePatch, ChoicePatchGeometry};
use crate::choice_sum::Sum;
use num_bigint::{BigInt, Sign};
use num_traits::FromPrimitive;
use std::{cmp::Ordering, collections::BTreeMap};

#[derive(Clone, Copy)]
pub(super) enum Slot {
    State(usize),
    Route(usize),
}

// For two candidates, a conditional share is a sigmoid. Its difference
// from the prior has the sign of the source contrast. In Root the same
// comparison works when the component seed sums to zero, since both
// normalizer terms then vanish. Track agreement across all active rows.
#[derive(Clone, Copy, Default)]
pub(super) enum PairTail {
    #[default]
    Inactive,
    Known(Ordering),
    Mixed,
}

impl PairTail {
    pub(super) fn observe(&mut self, plan: &ChoicePatch, x: &[f32], scores: &[f32], g: &[f32]) {
        // A conditional gap can exceed the cutoff even when the prior
        // does not. No additional comparison is needed for nonzero VJPs.
        if scores.len() != 2 || matches!(self, Self::Mixed) {
            return;
        }
        let mut sign = match *self {
            Self::Known(direction) => direction,
            _ => Ordering::Equal,
        };
        for group in plan.components() {
            if plan.same_image(group, x) {
                continue;
            }
            if plan.geometry == ChoicePatchGeometry::Root {
                let mut total = Sum::default();
                for &j in group {
                    total.add(f64::from(g[j]));
                }
                if total.total() != 0. {
                    *self = Self::Mixed;
                    return;
                }
            }
            for &j in group {
                let d = f64::from(x[plan.sources[0][j]]) - f64::from(x[plan.sources[1][j]]);
                let term = d * f64::from(g[j]);
                if term == 0. {
                    continue;
                }
                let next = if term < 0. {
                    Ordering::Less
                } else {
                    Ordering::Greater
                };
                if sign != Ordering::Equal && next != sign {
                    *self = Self::Mixed;
                    return;
                }
                sign = next;
            }
        }
        *self = Self::Known(sign);
    }

    pub(super) fn round(
        self,
        index: usize,
        g: &Sum,
        first_sign: &mut Option<Ordering>,
        resolve: impl Fn(f64) -> Option<Ordering>,
    ) -> f32 {
        let value = g.round_with(&resolve);
        if value != 0. {
            return value;
        }
        let sign = match self {
            Self::Inactive => return value,
            Self::Known(sign) => Some(if index == 0 { sign } else { sign.reverse() }),
            // A common shift of both scores changes nothing, so the two
            // derivatives are negatives of each other, even across a batch.
            Self::Mixed if index == 0 => {
                *first_sign = resolve(0.);
                *first_sign
            }
            Self::Mixed => first_sign.map(Ordering::reverse).or_else(|| resolve(0.)),
        };
        match sign {
            Some(Ordering::Less) => -0.,
            Some(_) => 0.,
            // Exhausting the optional sign comparison must not invalidate
            // a previously representable magnitude.
            None => value,
        }
    }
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
        // Divide both polynomials by the same positive exponential.
        // Identical conditional contrasts at different absolute logits
        // now share a denominator and can cancel before any expansion.
        let peak = d.last_key_value()?.0.clone();
        let shift = |p: Poly| {
            if peak.sign() == Sign::NoSign {
                p
            } else {
                p.into_iter().map(|(x, c)| (x - &peak, c)).collect()
            }
        };
        accumulate(self.ratios.entry(shift(d)).or_default(), shift(n), scale)
    }

    pub(super) fn row(
        &mut self,
        plan: &ChoicePatch,
        x: &[f32],
        scores: &[f32],
        g: &[f32],
    ) -> Option<()> {
        let route = matches!(self.slot, Slot::Route(_));
        let roots = matches!(plan.geometry, ChoicePatchGeometry::Root);
        for group in plan.components() {
            if matches!(self.slot, Slot::State(i) if !group.contains(&i)) {
                continue;
            }
            let same = plan.same_image(group, x);
            if group.iter().all(|&i| g[i] == 0.) || (route && same) {
                continue;
            }
            // Charge the terms actually expanded. In particular, adding
            // a constant component cannot exhaust another row's proof.
            self.budget = self
                .budget
                .checked_sub(group.len().checked_mul(scores.len())?)?;
            // Write z_j = sum_a exp(score_a + beta*x_src(j,a)).
            // p_j is the part of z_j read from the differentiated slot.
            let mut total = BigInt::default();
            for &j in group {
                total += units(f64::from(g[j]))?;
            }
            let normal = !same && total.sign() != Sign::NoSign;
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
        Self::scaled_ratio_sign(&self.ratios, &BigInt::default(), &self.midpoint).or_else(|| {
            // Subtract the leading constant from each ratio exactly.
            // Once those constants cancel, divide all residuals by
            // exp(shift) before bounding them, even for gaps above 6000.
            let mut constant = -&self.midpoint;
            let mut residues = BTreeMap::new();
            let mut shift: Option<BigInt> = None;
            let mut available = MAX_TERMS;
            for (d, n) in &self.ratios {
                available = available.checked_sub(d.len() + n.len())?;
                let (peak, lead) = d.last_key_value()?;
                let mut tail = n.clone();
                if let Some(top) = n.get(peak) {
                    if (top % lead).sign() != Sign::NoSign {
                        return None;
                    }
                    let k = top / lead;
                    constant += &k;
                    for (x, v) in d {
                        *tail.entry(x.clone()).or_default() -= &k * v;
                    }
                }
                tail.retain(|_, c| c.sign() != Sign::NoSign);
                if let Some((x, _)) = tail.last_key_value() {
                    let relative = x - peak;
                    shift = Some(match shift {
                        Some(prev) => prev.max(relative),
                        None => relative,
                    });
                    residues.insert(d.clone(), tail);
                }
            }
            if constant.sign() != Sign::NoSign {
                return None;
            }
            // The leading terms have already cancelled the midpoint.
            // Scaling the remaining difference preserves its sign.
            match shift {
                None => Some(Ordering::Equal),
                Some(shift) => Self::scaled_ratio_sign(&residues, &shift, &BigInt::default()),
            }
        })
    }

    fn scaled_ratio_sign(
        ratios: &BTreeMap<Poly, Poly>,
        shift: &BigInt,
        midpoint: &BigInt,
    ) -> Option<Ordering> {
        let unit = BigInt::from(1u8) << GRID;
        let mut budget = 256;
        let mut lo = -(midpoint << GRID);
        let mut hi = lo.clone();
        for (d, n) in ratios {
            let (peak, _) = d.last_key_value()?;
            let (dl, dh) = bounds(d, peak, &unit, &mut budget)?;
            if dl.sign() != Sign::Plus {
                return None;
            }
            let (nl, nh) = bounds(n, &(peak + shift), &unit, &mut budget)?;
            let denom_lo = if nl.sign() == Sign::Minus { &dl } else { &dh };
            let denom_hi = if nh.sign() == Sign::Minus { &dh } else { &dl };
            // Signed integer division truncates toward zero.
            lo += (nl << GRID) / denom_lo - 1u8;
            hi += (nh << GRID) / denom_hi + 1u8;
        }
        interval_sign(lo, hi)
    }

    pub(super) fn finish(mut self) -> Option<Ordering> {
        // A whole ratio can be a constant even when no individual
        // candidate is. Remove exact integer multiples before forming
        // the product, in particular across independent swapped pairs.
        self.ratios.retain(|d, n| {
            n.retain(|_, c| c.sign() != Sign::NoSign);
            if n.is_empty() {
                return false;
            }
            if d.len() != n.len() {
                return true;
            }
            let Some((x, lead)) = d.last_key_value() else {
                return true;
            };
            let Some(top) = n.get(x) else {
                return true;
            };
            let k = top / lead;
            if d.iter().any(|(x, v)| n.get(x) != Some(&(&k * v))) {
                return true;
            }
            self.midpoint -= k;
            false
        });
        let size = self
            .ratios
            .keys()
            .fold(1usize, |p, d| p.saturating_mul(d.len()));
        // A smaller product can still overflow the bounded-sign work
        // budget. Try the individual intervals before reaching it.
        if size > 256 {
            if let Some(sign) = self.ratio_sign() {
                return Some(sign);
            }
        }
        let mut diff = Poly::from([(BigInt::default(), -self.midpoint)]);
        let mut den = Poly::from([(BigInt::default(), 1.into())]);
        for (d, n) in self.ratios {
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
            // Exact peaks and negligible tails require no squaring.
            *budget = budget.checked_sub(1)?;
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
    fn shifted_conditional_ratios_share_a_denominator() {
        let identity: Vec<usize> = (0..64).collect();
        let swap = identity.iter().map(|i| i ^ 1).collect();
        let plan =
            ChoicePatch::new(vec![identity, swap], ChoicePatchGeometry::Probability).unwrap();
        let mut x = [0.; 64];
        let mut g = [0.; 64];
        for i in 0..32 {
            x[2 * i] = i as f32 + 1.;
            x[2 * i + 1] = i as f32;
            g[2 * i] = if i % 2 == 0 { 1. } else { -1. };
        }
        for i in 0..2 {
            let mut proof = Comparison::new(Slot::Route(i), 0.).unwrap();
            proof.row(&plan, &x, &[0., 0.], &g).unwrap();
            assert!(
                proof.ratios.len() <= 2,
                "distinct ratios: {}",
                proof.ratios.len()
            );
            assert_eq!(proof.finish(), Some(Ordering::Equal));
        }
    }

    #[test]
    fn proportional_ratios_cancel_before_the_product_budget() {
        let identity: Vec<usize> = (0..24).collect();
        let swap = identity.iter().map(|i| i ^ 1).collect();
        let plan =
            ChoicePatch::new(vec![identity, swap], ChoicePatchGeometry::Probability).unwrap();
        let mut x = [0.; 24];
        for i in 0..12 {
            x[2 * i] = -128. - 2f32.powi(-(i as i32));
        }
        for i in 0..2 {
            let mut proof = Comparison::new(Slot::Route(i), 0.).unwrap();
            proof.row(&plan, &x, &[0., 0.], &[1.; 24]).unwrap();
            // Each pair contributes exactly a constant. No product of
            // 12 distinct denominators should be necessary to certify zero.
            proof.budget = 0;
            assert_eq!(proof.finish(), Some(Ordering::Equal));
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
