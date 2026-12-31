// SPDX-License-Identifier: AGPL-3.0-or-later
//! Refine only reductions where opposite-signed pairs nearly cancel.
//! The fixed-point mass, angle and projection remain unrounded to f64
//! until all participating pairs have reached the same fixed-point sum.
use super::{
    close_chart::{fixed, masses, moments, unlift, BITS, CANCELLATION},
    Acc, FisherRaoBiasForward, FisherRaoError,
};
use num_bigint::{BigInt, Sign};
use num_traits::{ToPrimitive, Zero};

fn suspect(value: &Acc, unlift: f64) -> bool {
    if value.magnitude == 0. {
        return false;
    }
    let v = value.total().abs();
    if v <= value.magnitude * CANCELLATION {
        // Even when every contribution rounds to zero, cancellation can
        // hide the sign of a nonzero residual in the second accumulator.
        return true;
    }
    // Test cancellation in accumulator units. Only midpoint distances
    // need the physical scale; a well-conditioned tail can round to zero.
    let magnitude = value.magnitude * unlift;
    if magnitude < f64::from(f32::from_bits(1)) * 0.25 {
        return false;
    }
    // An individually well-conditioned rounding can still land on the
    // wrong side of an f32 midpoint after accumulation (including overflow).
    let v = v * unlift;
    let (_, _, midpoint) = crate::compensated::magnitude_midpoint(v);
    (v - midpoint).abs() <= magnitude * (64. * f64::EPSILON)
}

#[test]
fn absolute_mass_screen_keeps_both_sides_of_the_first_midpoint() {
    let suspect = |v: &Acc| suspect(v, 1.);
    let edge = f64::from(f32::from_bits(1)) * 0.5;
    let mut tiny = Acc::default();
    for _ in 0..16384 {
        tiny.add(1e-54);
        tiny.add(-1e-54);
    }
    assert!(suspect(&tiny));
    let mut same_sign = Acc::default();
    same_sign.add(-1e-54);
    assert!(!suspect(&same_sign));
    assert!(!suspect(&Acc::default()));
    for bits in [edge.to_bits() - 1, edge.to_bits(), edge.to_bits() + 1] {
        let mut uncertain = Acc::default();
        uncertain.add(f64::from_bits(bits));
        assert!(suspect(&uncertain));
    }
}

// Limit live expansions independently of the number of samples, heads, and
// categories. Revisit only pairs touching the active coordinate window.
const WINDOW: usize = 4096;

fn mark(values: &[Acc], unit: impl Fn(usize) -> f64) -> Vec<Option<BigInt>> {
    debug_assert!(values.len() <= WINDOW);
    values
        .iter()
        .enumerate()
        .map(|(i, v)| suspect(v, unit(i)).then(BigInt::zero))
        .collect()
}

// The coordinate determinant has four root factors and can be
// smaller than the two-root mass lattice. Preserve all those places
// plus the angular factor through the division by the row mass, then
// multiply by the two-factor head scale. Gain replay uses its own unit.
const COORD_BITS: usize = 7 * BITS;

fn coordinate_term(n: BigInt, row: &BigInt, scale: &BigInt) -> BigInt {
    #[cfg(test)]
    TERM_DIVISIONS.with(|calls| calls.set(calls.get() + 1));
    scale * ((n << (2 * BITS)) / row)
}

fn merge(
    out: &mut [Acc],
    corrections: Vec<Option<BigInt>>,
    unit: impl Fn(usize) -> f64,
    fraction_bits: usize,
) {
    for (i, (v, c)) in out.iter_mut().zip(corrections).enumerate() {
        if let Some(value) = c {
            v.sum = f64::from(rounded(&value, fraction_bits)) / unit(i);
            v.tail = 0.;
        }
    }
}

#[cfg(test)]
thread_local! {
    pub(super) static PAIR_REPLAYS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    pub(super) static TERM_DIVISIONS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    pub(super) static FORWARD_REFINEMENTS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

pub(super) fn score(
    distance: super::PairMetric,
    refined: &mut Option<BigInt>,
    gain: f64,
    raw: f32,
    x: &[f32],
    y: &[f32],
) -> Result<f32, super::FisherRaoError> {
    let estimate = gain * distance.squared;
    if estimate > 0. {
        let (_, _, midpoint) = crate::compensated::magnitude_midpoint(estimate);
        let uncertainty = gain * distance.magnitude.max(distance.squared);
        if (estimate - midpoint).abs() <= uncertainty * (64. * f64::EPSILON) {
            // The product can fall just either side of a tie even when
            // both factors round to their leading terms in f64.
            // The loss belongs to this pair, not to an individual head.
            let loss = refined.get_or_insert_with(|| {
                #[cfg(test)]
                FORWARD_REFINEMENTS.with(|n| n.set(n.get() + 1));
                let [aa, ab, bb] = moments(x, y);
                angular(&aa, &ab, &bb).0
            });
            return super::narrow(-f64::from(rounded(&(softplus(raw) * &*loss), 3 * BITS)));
        }
    }
    super::narrow(-estimate)
}

// A, B and C are unnormalized sums of squared roots and root products.
// Writing S=sqrt(AB-C^2), theta=atan2(S,C), we want 4 theta^2 and
// 4 theta/S. Evaluate the ratio without dividing by the tiny sine.
fn angular(a: &BigInt, c: &BigInt, b: &BigInt) -> (BigInt, BigInt) {
    let unit = BigInt::from(1u32) << BITS;
    let product = a * b;
    let sin = (&product - c * c).max(BigInt::zero()).sqrt();
    let den = product.sqrt() + c;
    // The root products (hence S and den) have 2 * BITS fraction
    // bits. The dimensionless ratio and z use only BITS.
    let mut ratio = (&unit << (2 * BITS + 1)) / &den;
    let mut z = (&sin << BITS) / den;
    // tan(theta/2) <= 1. Ten more halvings give z <= 2^-10.
    for _ in 0..10 {
        let d = &unit + ((&unit << BITS) + &z * &z).sqrt();
        z = (z << BITS) / &d;
        ratio = (ratio << (BITS + 1)) / d;
    }
    let z2 = (&z * &z) >> BITS;
    let mut power = unit.clone();
    let mut series = unit;
    for n in 1u32..=BITS.div_ceil(20) as u32 {
        power = (power * &z2) >> BITS;
        if power.is_zero() {
            break;
        }
        let t = &power / (2 * n + 1);
        if n % 2 == 1 {
            series -= t;
        } else {
            series += t;
        }
    }
    let theta_over_s = (series * ratio) >> BITS;
    let theta = (&theta_over_s * sin) >> BITS;
    ((&theta * &theta) >> (2 * BITS - 2), theta_over_s << 2usize)
}

/// Round a signed integer times 2^-bits directly to binary32. Preserve
/// negative underflow, canonicalize exact cancellation and break ties to even.
fn rounded(value: &BigInt, bits: usize) -> f32 {
    let v = value.magnitude();
    let n = v.bits() as usize;
    let sign = if value.sign() == Sign::Minus { -1. } else { 1. };
    if n > bits + 128 {
        return sign * f32::INFINITY;
    }
    let drop = n.saturating_sub(24).max(bits - 149);
    let mut high = (v >> drop).to_u32().expect("at most 24 bits");
    let guard = (drop - 1) as u64;
    if v.bit(guard) && (high & 1 != 0 || v.trailing_zeros().is_some_and(|t| t < guard)) {
        high += 1;
    }
    sign * (f64::from(high) * 2f64.powi(drop as i32 - bits as i32)) as f32
}

#[test]
fn signed_rounding_uses_all_limbs_at_underflow_unit_and_overflow() {
    const F: usize = 4 * BITS;
    for bits in [
        0u32,
        1,
        (1 << 23) - 1,
        1 << 23,
        1f32.to_bits(),
        f32::MAX.to_bits(),
    ] {
        let lower = f32::from_bits(bits);
        let upper = f32::from_bits(bits + 1);
        let top = if upper.is_infinite() {
            BigInt::from(1u8) << (BITS + 128)
        } else {
            fixed(upper)
        };
        let midpoint = (fixed(lower) + top) << (F - BITS - 1);
        let even = if bits & 1 == 0 { lower } else { upper };
        for (x, want) in [
            (&midpoint - 1u8, lower),
            (midpoint.clone(), even),
            (&midpoint + 1u8, upper),
        ] {
            assert_eq!(rounded(&x, F).to_bits(), want.to_bits());
            assert_eq!(rounded(&-x, F).to_bits(), (-want).to_bits());
        }
    }
    assert_eq!(rounded(&BigInt::zero(), F).to_bits(), 0);
}

// A head can cover all the residual of another head. For example,
// softplus(x) - softplus(-x) is x, not x minus the rounded-off log
// tail. Cache the unrounded gain only for difficult rows.
#[derive(Default)]
pub(super) struct PreciseGains {
    values: std::collections::BTreeMap<u32, BigInt>,
}

impl PreciseGains {
    pub(super) fn scale(&mut self, gains: &[super::Gain], seed: impl Fn(usize) -> f64) -> BigInt {
        let mut scale = BigInt::zero();
        for (h, gain) in gains.iter().enumerate() {
            let g = seed(h);
            if g != 0. {
                if self.values.len() == WINDOW && !self.values.contains_key(&gain.raw.to_bits()) {
                    self.values.clear();
                }
                let value = self
                    .values
                    .entry(gain.raw.to_bits())
                    .or_insert_with(|| softplus(gain.raw));
                scale -= &*value * fixed(g as f32);
            }
        }
        scale
    }
}

// The sigmoid is constant across all pairs for one head. Apply it
// once, after cancellation, without rounding it to f64 at a midpoint.
fn multiply_derivative(value: &mut BigInt, raw: f32) {
    if value.is_zero() {
        return;
    }
    let one = BigInt::from(1u32) << BITS;
    let positive = (&one << BITS) / (&one + exp_neg_abs(raw));
    let scaled = if raw < 0. { one - positive } else { positive };
    *value *= scaled;
}

fn exp_neg_abs(raw: f32) -> BigInt {
    super::close_chart::root(-raw.abs(), &super::close_chart::fixed(raw.abs()))
}

fn softplus(raw: f32) -> BigInt {
    let one = BigInt::from(1u32) << BITS;
    let e = exp_neg_abs(raw);
    // For z = (1 + exp(-|raw|))^(1/1024), log(z) = 2 atanh((z-1)/(z+1)).
    // The series argument is below 2^-11, even for raw = 0.
    let mut z = &one + e;
    for _ in 0..10 {
        z = (z << BITS).sqrt();
    }
    let mut power = ((&z - &one) << BITS) / (&z + &one);
    let square = (&power * &power) >> BITS;
    let mut series = power.clone();
    for i in 1u32..=BITS.div_ceil(20) as u32 {
        power = (&power * &square) >> BITS;
        if power.is_zero() {
            break;
        }
        series += &power / (2 * i + 1);
    }
    (series << 11usize) + fixed(raw.max(0.))
}

impl FisherRaoBiasForward {
    // A page inside a wide row must not rescan all its sibling columns.
    // Keep a cursor and moments per incident pair for *one* row. Each
    // endpoint then consumes at most two passes over the columns. The
    // portable time^2 score limit bounds the cursor count below 65536.
    fn refine_wide(
        &self,
        b: usize,
        seed: &[f32],
        dx: &mut [Acc],
        precise: &mut PreciseGains,
    ) -> Result<(), FisherRaoError> {
        let s = self.spec;
        let [_, time, cols] = s.shape;
        let logits = |i: usize| {
            let start = (b * time + i) * cols;
            &self.logits[start..start + cols]
        };
        let mut pairs = Vec::new();
        for (i, row) in dx.chunks_exact_mut(cols).enumerate() {
            let row_unit = |j| unlift(self.roots[(b * time + i) * cols + j]);
            if !row.iter().enumerate().any(|(j, v)| suspect(v, row_unit(j))) {
                continue;
            }
            pairs.clear();
            pairs
                .try_reserve_exact(time - 1)
                .map_err(|_| FisherRaoError::Overflow)?;
            let x = logits(i);
            for j in 0..time {
                if i == j {
                    continue;
                }
                let (q, k) = (i.max(j), i.min(j));
                let scale = precise.scale(&self.gains, |h| {
                    f64::from(seed[((b * s.heads + h) * time + q) * time + k])
                });
                if scale.is_zero() {
                    continue;
                }
                let y = logits(j);
                if super::distance::same_retained_chart(x, y) || super::distance::disjoint(x, y) {
                    continue;
                }
                let [aa, ab, bb] = moments(x, y);
                let (_, weight) = angular(&aa, &ab, &bb);
                #[cfg(test)]
                PAIR_REPLAYS.with(|calls| calls.set(calls.get() + 1));
                pairs.push((masses(x, y), aa, ab, weight, scale));
            }
            for (page, out) in row.chunks_mut(WINDOW).enumerate() {
                let unit = |j| row_unit(page * WINDOW + j);
                let mut fix = mark(out, unit);
                for (cursor, aa, ab, weight, scale) in &mut pairs {
                    // Within this pair, the moments, scale and angular
                    // weight are fixed. Runs of identical masses (e.g.
                    // the background of a sparse edit) need just one
                    // exact division, even across unmarked positions.
                    let mut last = None;
                    let mut term = BigInt::zero();
                    for ([p, c, _], slot) in cursor.take(out.len()).zip(&mut fix) {
                        if let Some(target) = slot {
                            if last.as_ref().is_none_or(|(a, b)| a != &p || b != &c) {
                                let n = (&p * &*ab - &c * &*aa) * &*weight;
                                term = coordinate_term(n, aa, scale);
                                last = Some((p, c));
                            }
                            *target += &term;
                        }
                    }
                }
                merge(out, fix, unit, COORD_BITS);
            }
        }
        Ok(())
    }

    pub(super) fn refine_batch(
        &self,
        b: usize,
        seed: &[f32],
        dx: &mut [Acc],
        precise: &mut PreciseGains,
    ) -> Result<(), FisherRaoError> {
        let s = self.spec;
        let [_, time, cols] = s.shape;
        if cols > WINDOW {
            return self.refine_wide(b, seed, dx, precise);
        }
        for (page, out) in dx.chunks_mut(WINDOW).enumerate() {
            let unit = |j| unlift(self.roots[b * time * cols + page * WINDOW + j]);
            if !out.iter().enumerate().any(|(j, v)| suspect(v, unit(j))) {
                continue;
            }
            let mut fix = mark(out, unit);
            let start = page * WINDOW;
            let end = start + out.len();
            let first = start / cols;
            let last = (end - 1) / cols;
            let rows: Vec<_> = (first..=last)
                .map(|r| {
                    let a = (r * cols).saturating_sub(start);
                    let z = ((r + 1) * cols).min(end) - start;
                    fix[a..z].iter().any(Option::is_some)
                })
                .collect();
            let active = |i: usize| (first..=last).contains(&i) && rows[i - first];
            for q in first..time {
                let keys = if active(q) {
                    0..q
                } else {
                    first..q.min(last + 1)
                };
                for k in keys {
                    if !active(q) && !active(k) {
                        continue;
                    }
                    let seed_at =
                        |h: usize| f64::from(seed[((b * s.heads + h) * time + q) * time + k]);
                    let scale = precise.scale(&self.gains, seed_at);
                    if scale.is_zero() {
                        continue;
                    }
                    let qi = (b * time + q) * cols;
                    let ki = (b * time + k) * cols;
                    let x = &self.logits[qi..qi + cols];
                    let y = &self.logits[ki..ki + cols];
                    if super::distance::same_retained_chart(x, y) || super::distance::disjoint(x, y)
                    {
                        continue;
                    }
                    let [aa, ab, bb] = moments(x, y);
                    #[cfg(test)]
                    PAIR_REPLAYS.with(|calls| calls.set(calls.get() + 1));
                    let (_, weight) = angular(&aa, &ab, &bb);
                    for (i, [p, c, r]) in masses(x, y).enumerate() {
                        for (j, m, t) in [(q * cols + i, &p, &aa), (k * cols + i, &r, &bb)] {
                            if !(start..end).contains(&j) {
                                continue;
                            }
                            if let Some(target) = &mut fix[j - start] {
                                // d(4 theta^2)/dx_i = (4 theta / S)
                                // times (mass_i C - overlap_i A)/A.
                                let n = (m * &ab - &c * t) * &weight;
                                *target += coordinate_term(n, t, &scale);
                            }
                        }
                    }
                }
            }
            merge(out, fix, unit, COORD_BITS);
        }
        Ok(())
    }

    pub(super) fn refine_gains(&self, seed: &[f32], dg: &mut [Acc]) {
        let s = self.spec;
        let [batch, time, cols] = s.shape;
        for (page, out) in dg.chunks_mut(WINDOW).enumerate() {
            if !out.iter().any(|v| suspect(v, 1.)) {
                continue;
            }
            let mut fix = mark(out, |_| 1.);
            let offset = page * WINDOW;
            for b in 0..batch {
                for q in 0..time {
                    for k in 0..q {
                        let seed_at = |h: usize| {
                            f64::from(seed[((b * s.heads + offset + h) * time + q) * time + k])
                        };
                        if !fix
                            .iter()
                            .enumerate()
                            .any(|(i, f)| f.is_some() && seed_at(i) != 0.)
                        {
                            continue;
                        }
                        let qi = (b * time + q) * cols;
                        let ki = (b * time + k) * cols;
                        let x = &self.logits[qi..qi + cols];
                        let y = &self.logits[ki..ki + cols];
                        if super::distance::same_retained_chart(x, y) {
                            continue;
                        }
                        let [aa, ab, bb] = moments(x, y);
                        let (loss, _) = angular(&aa, &ab, &bb);
                        for (h, slot) in fix.iter_mut().enumerate() {
                            if let Some(target) = slot {
                                if seed_at(h) == 0. {
                                    continue;
                                }
                                *target -= fixed(seed_at(h) as f32) * &loss;
                            }
                        }
                    }
                }
            }
            for (slot, gain) in fix.iter_mut().zip(&self.gains[offset..]) {
                if let Some(value) = slot {
                    multiply_derivative(value, gain.raw);
                }
            }
            merge(out, fix, |_| 1., 4 * BITS);
        }
    }
}
