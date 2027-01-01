// SPDX-License-Identifier: AGPL-3.0-or-later
//! Cold evaluation of the physical lattice. A polynomial at a rounded
//! binary32 point may be exactly zero where the transform is not.

use super::{
    dyadic::{narrow, units},
    ComplexScalar, Scalar,
};
use crate::mellin::{reserved, workspace};
use crate::mellin_types::{MellinError, MellinResult};
use num_bigint::{BigInt as Int, Sign};
use num_complex::Complex;

// Every coordinate and coefficient is an integer times 2^-149. Retain
// phase and radius as exact multiples of 2^-298 until exponentiation.
const UNIT: usize = 149;
const PRODUCT: usize = UNIT * 2;
type Wide = Complex<Int>;

fn down(x: Int, shift: usize) -> Int {
    if shift == 0 {
        return x;
    }
    (x + (Int::from(1) << (shift - 1))) >> shift
}
fn rescale(x: Wide, shift: usize) -> Wide {
    Wide::new(down(x.re, shift), down(x.im, shift))
}
fn mul(a: &Wide, b: &Wide, bits: usize) -> Wide {
    rescale(a * b, bits)
}

// exp(x+i*y) by reduction to |z| < 1/8, Taylor, and repeated
// squaring. Do not reduce a large angle using a rounded value of pi.
// Keep one extra bit per squaring plus guard bits for the series.
fn exponential(t: &Int, s: ComplexScalar, bits: usize) -> Wide {
    exponential_parts(units(s.re) * t, units(s.im) * t, bits)
}

fn exponential_parts(x: Int, y: Int, bits: usize) -> Wide {
    if x < -(Int::from(bits) << PRODUCT) {
        return Wide::default();
    }
    scaled_exponential(x, y, bits).fixed(false)
}

fn scaled_exponential(x: Int, y: Int, bits: usize) -> Block {
    #[cfg(test)]
    EXP_BUDGET.with(|limit| assert!(bits <= limit.get(), "unexpected precision: {bits}"));
    let halvings = (x.bits().max(y.bits()) as usize).saturating_sub(PRODUCT) + 4;
    let guard = halvings + 48;
    let q = bits + guard;
    let shift = q - PRODUCT - halvings;
    let z = Wide::new(x << shift, y << shift);
    let mut term = Wide::new(Int::from(1) << q, Int::default());
    let mut sum = term.clone();
    for k in 1..=q {
        let v = mul(&term, &z, q);
        term = Wide::new(v.re / k, v.im / k);
        if term.re.sign() == Sign::NoSign && term.im.sign() == Sign::NoSign {
            break;
        }
        sum += &term;
    }
    let mut result = Block {
        value: sum,
        power: Int::default(),
    };
    for _ in 0..halvings {
        result.value = mul(&result.value, &result.value, q);
        result.power <<= 1_usize;
        result.normalize(q);
    }
    result.value = rescale(result.value, guard);
    result
}

// Called only for |omega*step| > 1. In units of 2^-298 this
// product is even, so halving it does not round. Split each component
// relative to its own scale, including near multiples of pi/2.
pub(crate) fn wide_half_tick(omega: Scalar, step: Scalar) -> Option<[(f64, f64); 2]> {
    let y = units(omega) * units(step);
    debug_assert!(!y.bit(0));
    let v = exponential_parts(Int::default(), y >> 1usize, PRODUCT);
    Some([limbs(v.re, PRODUCT)?, limbs(v.im, PRODUCT)?])
}

// Floating binary scale for the cold adjoint. A remote abscissa may
// decide a tie in the mean even if its own derivative rounds to zero.
// Keep its true exponent *through* accumulation, rather than assigning
// the same magnitude to every vanished point.
#[derive(Clone, Default)]
struct Block {
    value: Wide,
    power: Int,
}

fn shift_bounded(n: &Int, cap: usize) -> usize {
    if n.bits() > usize::BITS.into() {
        return cap;
    }
    (n.iter_u64_digits().next().unwrap_or(0) as usize).min(cap)
}

fn sticky(n: Int, shift: usize) -> Int {
    let sign = n.sign();
    let value = down(n, shift);
    if value.sign() != Sign::NoSign {
        value
    } else {
        match sign {
            Sign::NoSign => value,
            Sign::Plus => Int::from(1),
            Sign::Minus => Int::from(-1),
        }
    }
}

impl Block {
    fn normalize(&mut self, bits: usize) {
        let n = self.value.re.bits().max(self.value.im.bits()) as usize;
        if n == 0 {
            return;
        }
        if n < bits {
            self.value.re <<= bits - n;
            self.value.im <<= bits - n;
            self.power -= bits - n;
        } else if n > bits + 1 {
            self.value = rescale(std::mem::take(&mut self.value), n - bits);
            self.power += n - bits;
        }
    }

    fn fixed(self, keep: bool) -> Wide {
        let Wide { re, im } = self.value;
        if self.power.sign() == Sign::Plus {
            // Callers budget the positive growth in precision().
            let shift = shift_bounded(&self.power, usize::MAX);
            return Wide::new(re << shift, im << shift);
        }
        let size = re.bits().max(im.bits()) as usize;
        let shift = shift_bounded(&self.power, size + 1);
        if keep {
            Wide::new(sticky(re, shift), sticky(im, shift))
        } else {
            Wide::new(down(re, shift), down(im, shift))
        }
    }

    // Only the contracting Horner pass can discard the exponential
    // scale. Keep enough phase bits for even a product of two subnormals.
    fn tick(&self, bits: usize) -> Wide {
        debug_assert!(self.power.sign() != Sign::Plus);
        rescale(self.value.clone(), shift_bounded(&self.power, bits - 512))
    }

    fn advance(&mut self, tick: &Self, bits: usize) {
        self.value = mul(&self.value, &tick.value, bits);
        self.power += &tick.power;
        self.normalize(bits);
    }

    fn accumulate(&mut self, value: Wide, power: &Int) {
        if value == Wide::default() {
            return;
        }
        if self.value == Wide::default() {
            self.value = value;
            self.power = power.clone();
            return;
        }
        self.add_scaled(
            Self {
                value,
                power: power.clone(),
            },
            true,
        );
    }

    fn add_scaled(&mut self, mut term: Self, keep: bool) {
        if self.power < term.power {
            std::mem::swap(self, &mut term);
        }
        term.power -= &self.power;
        self.value += term.fixed(keep);
    }
}

fn advance(value: &Wide, tick: &Wide, bits: usize) -> Wide {
    let product = value * tick;
    let size = product.re.bits().max(product.im.bits()) as usize;
    let shift = bits.min(size.saturating_sub(512));
    Wide::new(sticky(product.re, shift), sticky(product.im, shift))
}

fn insert(acc: &mut Wide, coefficient: &Wide, shift: usize) {
    acc.re += &coefficient.re << shift;
    acc.im += &coefficient.im << shift;
}

// A zero of order r near z=1 can cancel r powers of a tick as
// small as 2^-298. Budget for its degree, not just for the origin.
// Reject unbounded exponents before allocating proportional to them.
fn precision(peak: &Int, span: usize, degree: usize, factors: usize) -> Option<usize> {
    let budget = degree
        .saturating_mul(PRODUCT + 1)
        .saturating_add(1024)
        .max(8192)
        .saturating_mul(factors);
    if peak > &(Int::from(budget) << PRODUCT) {
        return None;
    }
    let growth = if peak.sign() == Sign::Plus {
        shift_bounded(&(peak >> PRODUCT), budget)
    } else {
        0
    };
    // 512 phase bits and at least 1280 guard bits after scaling.
    growth.max(span).checked_mul(2)?.checked_add(1792)
}

// A nonzero binary32 product (or difference of products) is at
// least 2^-298. Even after multiplying by the smallest possible
// step and losing another factor of two, exp(640) cannot fit.
// Avoid allocating precision proportional to a provably lost cause.
fn certain_overflow(
    peak: &Int,
    s: ComplexScalar,
    step: Scalar,
    first: usize,
    last: usize,
    coefficient: impl Fn(usize) -> Complex<f64>,
) -> bool {
    if peak < &(Int::from(640) << PRODUCT) {
        return false;
    }
    let edge = if s.re > 0. { last } else { first };
    let a = coefficient(edge);
    let largest = |v: Complex<f64>| v.re.abs().max(v.im.abs());
    let mut same = s.im == 0.;
    let mut tail = 0f64;
    for k in first..=last {
        if k != edge {
            let v = coefficient(k);
            same &= v.re * a.re >= 0. && v.im * a.im >= 0.;
            tail = tail.max(largest(v));
        }
    }
    // With decay >= 1, the absolute tail is at most
    // sqrt(2) * tail * exp(-decay) / (1 - exp(-decay)).
    let decay = f64::from(s.re.abs()) * f64::from(step);
    same || tail == 0. || (decay >= 1. && largest(a) > 4. * tail * (-decay).exp())
}

// A contracting Horner pass bounds the *whole* sum even when neither
// endpoint dominates. Do not allocate millions of bits merely to find
// out that the result cannot fit. Coefficients here are exact in units
// of 2^-298. With at most 2^64 terms below 2^258 each, the accumulated
// tick and product errors at p >= 1024 bits stay below 2^(512-p)
// even allowing quadratic growth in the term count. A resolved
// residual multiplied by exp(p) cannot fit after a 2^-149 step.
// Refine inconclusive probes geometrically before budgeting a deep zero.
// On the real axis the sign of a resolved slice is also the sign
// of the physical result. NoSign means no direction was certified.
fn resolved_overflow(
    peak: &Int,
    s: ComplexScalar,
    h: &Int,
    first: usize,
    last: usize,
    coefficient: impl Fn(usize) -> Wide,
) -> Option<Sign> {
    let limited = precision(peak, 1, last - first, 1).is_none();
    let forward = s.re > 0.;
    let delta = if forward { -h } else { h.clone() };
    let mut bits = 1024_usize;
    while peak >= &(Int::from(bits) << PRODUCT) {
        let tick = exponential(&delta, s, bits);
        let mut value = Wide::default();
        for j in 0..=last - first {
            let k = if forward { first + j } else { last - j };
            value = mul(&value, &tick, bits);
            insert(&mut value, &coefficient(k), bits - PRODUCT);
        }
        if value.re.bits().max(value.im.bits()) > 512 {
            return Some(value.re.sign());
        }
        if limited && (s.im != 0. || bits >= 8192) {
            // Only a real slice reports a signed overflow. Let its
            // contracting pass resolve a deep zero before giving up,
            // without allocating precision proportional to the peak.
            return Some(Sign::NoSign);
        }
        bits = bits.checked_mul(2)?;
    }
    None
}

// A high-order zero can first perturb 2^128 - 2^103 far below
// the guard bits of a fixed-precision rotor. Watch the *unrounded*
// values, including the per-point overflow index, and refine the
// complete reduction, not just its last multiplication. Ordinary
// points and exact unit ticks need no extra precision.
struct OverflowCheck {
    extra: usize,
    close: std::cell::Cell<bool>,
}

impl OverflowCheck {
    fn refine<T, E>(
        step: Scalar,
        points: &[ComplexScalar],
        evaluate: impl Fn(&Self) -> Result<T, E>,
    ) -> Result<T, E> {
        // Bound exceptional work, even for an exact tie. 16K extra
        // bits allow over 50 powers of the smallest nonzero tick
        // (2^-298), without scaling normal work with the grid size.
        const LIMIT: usize = 16_384;
        let mut check = Self {
            extra: 0,
            close: std::cell::Cell::new(false),
        };
        loop {
            let value = evaluate(&check)?;
            if !check.close.get()
                || check.extra == LIMIT
                || !points.iter().any(|s| {
                    let tick = f64::from(step) * f64::from(s.re.abs().max(s.im.abs()));
                    tick > 0. && tick < 1.
                })
            {
                return Ok(value);
            }
            drop(value);
            check.extra = (2 * check.extra + 2048).min(LIMIT);
            check.close.set(false);
        }
    }

    fn round(&self, n: Int, exp: i64) -> Scalar {
        if n.bits() as i64 + exp == 128 && !self.close.get() {
            let midpoint = Int::from((1_u32 << 25) - 1) << (103 - exp);
            let gap = if n.sign() == Sign::Minus {
                &n + midpoint
            } else {
                &n - midpoint
            };
            // Leave a broad uncertainty band for the active coefficients,
            // phase reduction and accumulated products. Shrink the band
            // with each extra bit of working precision.
            if gap.bits() as i64 + exp <= -384 - self.extra as i64 {
                self.close.set(true);
            }
        }
        narrow(n, exp)
    }
}

pub(in crate::zspace) fn physical<const SLOPE: bool>(
    coefficients: &[ComplexScalar],
    weights: Option<&[Scalar]>,
    s: ComplexScalar,
    start: Scalar,
    step: Scalar,
) -> Option<(ComplexScalar, ComplexScalar)> {
    // On a real slice the channels are independent scalar polynomials.
    // In particular a trailing imaginary sample must not move the real
    // anchor and introduce an exp(x)*exp(-x) rounding at a finite tie.
    let evaluate = |select: fn(ComplexScalar) -> ComplexScalar| {
        OverflowCheck::refine(step, &[s], |check| {
            physical_slice::<SLOPE>(
                coefficients.len(),
                |k| select(coefficients[k]),
                weights,
                s,
                start,
                step,
                check,
            )
            .ok_or(())
        })
        .ok()
    };
    if s.im == 0. {
        let unknown = (
            ComplexScalar::new(Scalar::NAN, 0.),
            ComplexScalar::default(),
        );
        let (r, dr) = evaluate(|c| ComplexScalar::new(c.re, 0.)).unwrap_or(unknown);
        let (i, di) = evaluate(|c| ComplexScalar::new(c.im, 0.)).unwrap_or(unknown);
        Some((
            ComplexScalar::new(r.re, i.re),
            ComplexScalar::new(dr.re, di.re),
        ))
    } else {
        evaluate(|c| c)
    }
}

// A time-zero factor is *exactly* one. Find that knot using the
// integer lattice rather than a rounded floating-point quotient.
fn knot_index(distance: Int, step: &Int) -> Option<usize> {
    let k = usize::try_from(&distance / step).ok()?;
    (step * k == distance).then_some(k)
}

fn physical_slice<const SLOPE: bool>(
    len: usize,
    sample: impl Fn(usize) -> ComplexScalar,
    weights: Option<&[Scalar]>,
    s: ComplexScalar,
    start: Scalar,
    step: Scalar,
    check: &OverflowCheck,
) -> Option<(ComplexScalar, ComplexScalar)> {
    let zero = ComplexScalar::default();
    let active = |&k: &usize| sample(k) != zero && weights.is_none_or(|w| w[k] != 0.);
    let Some(first) = (0..len).find(active) else {
        return Some((zero, zero));
    };
    let last = (first..len).rev().find(active)?;
    let forward = s.re > 0.;
    let anchor = if forward { last } else { first };
    let h = units(step);
    let at = |k: usize| units(start) + &h * k;
    let origin = at(anchor);
    let peak = units(s.re) * &origin;
    let coefficient = |k: usize| {
        let c = sample(k);
        let w = units(weights.map_or(1., |w| w[k]));
        Wide::new(units(c.re) * &w, units(c.im) * w)
    };
    if certain_overflow(&peak, s, step, first, last, |k| {
        let c = sample(k);
        Complex::new(f64::from(c.re), f64::from(c.im)) * weights.map_or(1., |w| f64::from(w[k]))
    }) {
        // Real slices are evaluated a channel at a time. Here the edge
        // has the sign of the sum: no opposite terms or a dominated tail.
        if s.im == 0. {
            let sign = sample(anchor).re.signum() * weights.map_or(1., |w| w[anchor].signum());
            return Some((
                ComplexScalar::new(Scalar::INFINITY.copysign(sign), 0.),
                zero,
            ));
        }
        return None;
    }
    if let Some(sign) = resolved_overflow(&peak, s, &h, first, last, coefficient) {
        if s.im == 0. && sign != Sign::NoSign {
            let inf = if sign == Sign::Plus {
                Scalar::INFINITY
            } else {
                Scalar::NEG_INFINITY
            };
            return Some((ComplexScalar::new(inf, 0.), zero));
        }
        return None;
    }
    // A very small remote coefficient can decide which side of a
    // midpoint an otherwise exactly representable sum falls on.
    let extent = units(s.re.abs()) * &h * (last - first);
    let span = (extent >> PRODUCT)
        .min(Int::from(8192))
        .iter_u32_digits()
        .next()
        .unwrap_or(0);
    let bits = precision(&peak, span as usize, last - first, 1)?.checked_add(check.extra)?;
    let center = if s.re == 0. && s.im != 0. {
        knot_index(-units(start), &h)
    } else {
        None
    };
    if let Some(mid) = center.filter(|k| (first..=last).contains(k)) {
        // Walk out from t=0. Opposite times share the same cosine
        // and opposite sines; their products are added without a
        // second rounding. In particular the origin never makes a
        // round trip through two approximately inverse rotations.
        let tick = exponential_parts(Int::default(), units(s.im.abs()) * &h, bits);
        let mut rotor = Wide::new(Int::from(1) << bits, Int::default());
        let mut sum = Wide::default();
        let mut moment = Wide::default();
        for j in 0..=(mid - first).max(last - mid) {
            if j != 0 {
                rotor = mul(&rotor, &tick, bits);
            }
            let left = mid.checked_sub(j).filter(|k| *k >= first);
            let right = (j != 0 && j <= last - mid).then(|| mid + j);
            for k in [left, right].into_iter().flatten().filter(active) {
                let mut phase = rotor.clone();
                if (k < mid) != (s.im < 0.) {
                    phase.im = -phase.im;
                }
                let term = coefficient(k) * phase;
                if SLOPE {
                    let time = at(k);
                    moment.re += &term.re * &time;
                    moment.im += &term.im * &time;
                }
                sum += term;
            }
        }
        let cast = |z: Wide, places: usize| {
            let exp = -((bits + PRODUCT + UNIT + places) as i64);
            ComplexScalar::new(check.round(z.re * &h, exp), check.round(z.im * &h, exp))
        };
        return Some((cast(sum, 0), if SLOPE { cast(moment, UNIT) } else { zero }));
    }
    let base = exponential(&origin, s, bits);
    let delta = if forward { -&h } else { h.clone() };
    let tick = scaled_exponential(units(s.re) * &delta, units(s.im) * &delta, bits).tick(bits);
    let mut m = Wide::default();
    let mut d = Wide::default();
    for j in 0..=last - first {
        let k = if forward { first + j } else { last - j };
        m = advance(&m, &tick, bits);
        if SLOPE {
            d = advance(&d, &tick, bits);
        }
        if !active(&k) {
            continue;
        }
        let v = coefficient(k);
        insert(&mut m, &v, bits - PRODUCT);
        if SLOPE {
            let time = at(k);
            let moment = Wide::new(v.re * &time, v.im * &time);
            insert(&mut d, &moment, bits - PRODUCT - UNIT);
        }
    }
    let finish = |v: &Wide| {
        let p = v * &base;
        let exp = -((bits * 2 + UNIT) as i64);
        ComplexScalar::new(check.round(p.re * &h, exp), check.round(p.im * &h, exp))
    };
    Some((finish(&m), if SLOPE { finish(&d) } else { zero }))
}

// The gradient contains exp(s*t_i + conj(s)*t_j). Factor the
// residual at its own active edge, then combine the two exponents
// before evaluating either. The separate factors may be outside
// the range of any native float even when their product equals one.
struct Residual {
    anchor: Int,
    value: Wide,
    tail: Option<[Block; 2]>,
    tick: Block,
    fourier: Option<Fourier>,
}

// In the undamped case the diagonal of F*F is exactly one. A tiny
// norm defect from two independent rotations can otherwise outweigh
// a distant damped point at an f32 tie. Use the same fixed rotors in
// both passes, with exact integer dot products and a diagonal correction.
// The cursor survives tile boundaries; no table of phases is needed.
struct Fourier {
    cursor: Wide,
    step: Wide,
    negative: bool,
    correction: Int,
    centers: [Option<(usize, usize)>; 2],
    centered: Wide,
}

fn norm2(x: &Wide) -> Int {
    &x.re * &x.re + &x.im * &x.im
}

// For two conjugate probes the sine terms cancel. The coefficient of
// cos(d * theta) that remains is twice the sum of dot(c_j, c_{j+d}).
// A rounded rotor can leave a spurious cross term even after repairing
// its length. Remove those terms only when *every* lag vanishes exactly.
fn zero_cosine_lags(terms: &[(usize, Wide)], energy: &Int) -> MellinResult<bool> {
    let dot = |v: &Wide, w: &Wide| &v.re * &w.re + &v.im * &w.im;
    let Some((degree, last)) = terms.last() else {
        return Ok(true);
    };
    if terms.len() == 1 {
        return Ok(true);
    }
    debug_assert_eq!(terms[0].0, 0);
    if dot(&terms[0].1, last).sign() != Sign::NoSign {
        return Ok(false);
    }

    // Dense support: evaluate each integer polynomial and its reverse
    // at a power of two greater than the energy. Cauchy-Schwarz bounds
    // every lag by that energy, so the first nonzero coefficient cannot
    // disappear modulo this base. No floating-point identity test.
    let common = terms
        .iter()
        .flat_map(|(_, v)| [v.re.trailing_zeros(), v.im.trailing_zeros()])
        .flatten()
        .min()
        .unwrap_or(0) as usize;
    let width = energy.bits() as usize - 2 * common;
    if terms.len() > 64 && *degree < (1 << 25) / width {
        fn pack(a: &[(usize, Wide)], width: usize, shift: usize) -> (Wide, Wide) {
            if let [(_, c)] = a {
                let v = Wide::new(&c.re >> shift, &c.im >> shift);
                return (v.clone(), v);
            }
            let mid = a.len() / 2;
            let (left, right) = a.split_at(mid);
            let (lo, rlo) = pack(left, width, shift);
            let (hi, rhi) = pack(right, width, shift);
            let forward = width * (right[0].0 - a[0].0);
            let reverse = width * (a[a.len() - 1].0 - left[mid - 1].0);
            let join =
                |x: Wide, y: Wide, n: usize| Wide::new(x.re + (y.re << n), x.im + (y.im << n));
            (join(lo, hi, forward), join(rhi, rlo, reverse))
        }
        let (p, r) = pack(terms, width, common);
        return Ok(dot(&p, &r) == ((energy >> (2 * common)) << (degree * width)));
    }

    // Sparse or very wide support: merge the rows by lag, using just
    // one live product per row regardless of the padding between knots.
    use std::{cmp::Reverse, collections::BinaryHeap};
    let mut rows = BinaryHeap::new();
    rows.try_reserve_exact(terms.len() - 1)
        .map_err(|_| MellinError::InvalidRange)?;
    for (i, pair) in terms.windows(2).enumerate() {
        rows.push(Reverse((pair[1].0 - pair[0].0, i, i + 1)));
    }
    let mut value = Int::default();
    while let Some(Reverse((d, i, j))) = rows.pop() {
        value += dot(&terms[i].1, &terms[j].1);
        if let Some((next, _)) = terms.get(j + 1) {
            rows.push(Reverse((next - terms[i].0, i, j + 1)));
        }
        if value.sign() != Sign::NoSign && rows.peek().is_none_or(|Reverse((k, ..))| *k != d) {
            return Ok(false);
        }
    }
    Ok(true)
}

impl Fourier {
    fn next(&mut self, bits: usize) -> Wide {
        let next = mul(&self.cursor, &self.step, bits);
        let mut v = std::mem::replace(&mut self.cursor, next);
        // Generate the negative frequency by reflection, including
        // halfway cases in the fixed-point recurrence.
        if self.negative {
            v.im = -v.im;
        }
        v
    }

    // Each entry is (midpoint, maximum lag). In a balanced
    // conjugate pair the sine terms vanish and the two channels
    // can have different symmetry axes. For an unpaired frequency
    // the whole complex signal must share the same reflection.
    fn reflect(&mut self, lag: usize, v: &Wide, coefficient: impl Fn(usize) -> Wide) {
        if self.centers[0] == self.centers[1] {
            if let Some((mid, radius)) = self.centers[0] {
                if lag <= radius {
                    if lag != 0 {
                        let mut reflected = v.clone();
                        reflected.im = -reflected.im;
                        self.centered += coefficient(mid - lag) * reflected;
                    }
                    self.centered += coefficient(mid + lag) * v;
                }
            }
        } else {
            for (lane, axis) in self.centers.iter().copied().enumerate() {
                if let Some((mid, radius)) = axis {
                    if lag <= radius {
                        let mut c = coefficient(mid + lag);
                        if lag != 0 {
                            c += coefficient(mid - lag);
                        }
                        if lane == 0 {
                            self.centered.re += c.re * &v.re;
                        } else {
                            self.centered.im += c.im * &v.re;
                        }
                    }
                }
            }
        }
    }

    fn defect(rotor: &Wide, bits: usize) -> Int {
        (Int::from(1) << (2 * (bits - UNIT))) - norm2(rotor)
    }
}

// A remote real correction can decide a rounding tie even if a much
// larger imaginary correction is present (and vice versa). Rescale
// each lane independently, including after a complex rotation.
fn split_add(lanes: &mut [Block; 2], value: Wide, power: &Int) {
    lanes[0].accumulate(Wide::new(value.re, Int::default()), power);
    lanes[1].accumulate(Wide::new(Int::default(), value.im), power);
}

fn advance_tail(lanes: &mut [Block; 2], tick: &Block, bits: usize) {
    for lane in std::mem::take(lanes) {
        if lane.value != Wide::default() {
            split_add(
                lanes,
                mul(&lane.value, &tick.value, bits),
                &(lane.power + &tick.power),
            );
        }
    }
    for lane in lanes {
        lane.normalize(bits);
    }
}

// In the average of a conjugate pair, the linear correction to the
// anchored norm is 2 sum_j dot(c_0,c_j) Re(z^j). Project the *exact*
// coefficients before rotation: if c_1 is orthogonal to c_0, rounding
// the two channels first can discard c_2 before c_1 cancels. Its sign
// may still decide a tie against the positive squares of the two tails.
fn pair_projection(
    degree: usize,
    coefficient: impl Fn(usize) -> Wide,
    tick: &Block,
    bits: usize,
) -> Block {
    let edge = coefficient(0);
    let mut sum = Block::default();
    for j in (1..=degree).rev() {
        let c = coefficient(j);
        let dot = &edge.re * c.re + &edge.im * c.im;
        sum.accumulate(Wide::new(dot << bits, Int::default()), &Int::default());
        sum.advance(tick, bits);
    }
    sum
}

// Cache the shorter axis: either a residual per point plus a tile of
// sample derivatives, or one derivative per sample and a single point.
// Each active channel is prepared once per point, including high frequencies.
const TILE: usize = 512;

#[cfg(test)]
thread_local! {
    static EXP_BUDGET: std::cell::Cell<usize> = const { std::cell::Cell::new(usize::MAX) };
    static PREPARATIONS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

fn weighted_difference(a: ComplexScalar, b: ComplexScalar, w: Scalar, v: Scalar) -> Wide {
    let w = units(w);
    let v = units(v);
    let diff = |x, y| units(x) * &w - units(y) * &v;
    Wide::new(diff(a.re, b.re), diff(a.im, b.im))
}

fn limbs(n: Int, bits: usize) -> Option<(f64, f64)> {
    let shift = (n.bits() as usize).saturating_sub(52);
    let hi = down(n.clone(), shift);
    let low = shift.saturating_sub(52);
    let lo = down(n - (&hi << shift), low);
    let scale =
        |v: Int, p: usize| Some(i64::try_from(v).ok()? as f64 * 2f64.powi(p as i32 - bits as i32));
    Some((scale(hi, shift)?, scale(lo, low)?))
}

// For long rows, translating the whole polynomial to powers of z-1
// would require quadratic work. Instead use bounded synthetic division:
// P(z) = r[0] + (z-1)(r[1] + ... + (z-1)Q(z)). Both the remainders
// and quotient are formed from the exact dyadic weighted difference.
pub(crate) struct DifferenceRow {
    pub(crate) remainder: Vec<(f64, f64)>,
    pub(crate) quotient: Vec<(f64, f64)>,
}

#[derive(Clone, Copy)]
pub(crate) enum Projection {
    Whole,
    Even,
    Odd,
}

pub(crate) fn difference_row(
    (a, w): (&[ComplexScalar], &[Scalar]),
    (b, v): (&[ComplexScalar], &[Scalar]),
    imag: bool,
    projection: Projection,
    alternating: bool,
) -> Option<DifferenceRow> {
    let n = a.len();
    if !(2..=1 << 18).contains(&n) {
        return None;
    }
    let lane = |x: ComplexScalar| units(if imag { x.im } else { x.re });
    let at = |j: usize| lane(a[j]) * units(w[j]) - lane(b[j]) * units(v[j]);
    let result = projected_row(n, n - 1, projection, alternating, at)?;
    (!result.remainder.is_empty()).then_some(result)
}

fn projected_row(
    n: usize,
    axis: usize,
    projection: Projection,
    alternating: bool,
    at: impl Fn(usize) -> Int,
) -> Option<DifferenceRow> {
    let mut q = reserved(n).ok()?;
    // Take the half-sum or half-difference over the exact weighted
    // integers. A centre sample pairs with itself, even on a padded grid.
    let bits = match projection {
        Projection::Whole => PRODUCT,
        Projection::Even | Projection::Odd => PRODUCT + 1,
    };
    for j in 0..n {
        // A validated series can retain padding on the left even when
        // all trailing zero samples have already been trimmed.
        let mirror = || {
            axis.checked_sub(j)
                .filter(|&k| k < n)
                .map(&at)
                .unwrap_or_default()
        };
        q.push(match projection {
            Projection::Whole => at(j),
            Projection::Even => at(j) + mirror(),
            Projection::Odd => at(j) - mirror(),
        });
    }
    split_row(q, bits, alternating)
}

type SampleRows = [DifferenceRow; 2];

#[derive(Default)]
pub(crate) struct SampleDifferences {
    pub(crate) direct: [std::sync::OnceLock<Option<SampleRows>>; 2],
    pub(crate) folded: [std::sync::OnceLock<Option<[SampleRows; 2]>>; 2],
}

// Unlike a residual, the forward series can contain a plain component
// beside a factored one. Both contribute to the value and derivative.
pub(crate) fn sample_differences(
    samples: &[ComplexScalar],
    weights: Option<&[Scalar]>,
    projection: Projection,
    axis: usize,
    alternating: bool,
) -> Option<SampleRows> {
    if !(2..=1 << 18).contains(&samples.len()) {
        return None;
    }
    let lane = |imag: bool| {
        projected_row(samples.len(), axis, projection, alternating, |i| {
            let w = weights.map_or(1., |ws| ws[i]);
            let x = samples[i];
            units(if imag { x.im } else { x.re }) * units(w)
        })
    };
    let rows = [lane(false)?, lane(true)?];
    (!matches!(projection, Projection::Whole) || rows.iter().any(|r| !r.remainder.is_empty()))
        .then_some(rows)
}

fn split_row(mut q: Vec<Int>, bits: usize, alternating: bool) -> Option<DifferenceRow> {
    // At Nyquist translate P(-z), *after* projecting the original row.
    // Undo the modulation on Q only: the existing rotor then evaluates
    // Q(-z), and Horner steps use -z-1 with the unchanged remainders.
    let modulate = |row: &mut [Int]| {
        if alternating {
            for c in row.iter_mut().skip(1).step_by(2) {
                *c = -std::mem::take(c);
            }
        }
    };
    modulate(&mut q);
    let passes = 16.min(q.len() - 1);
    let mut remainder = reserved(passes).ok()?;
    for _ in 0..passes {
        let (mut positive, mut negative) = (Int::default(), Int::default());
        for value in &q {
            if value.sign() == Sign::Minus {
                negative -= value;
            } else {
                positive += value;
            }
        }
        let dc = &positive - &negative;
        // A work heuristic only. No moment (however small) is rounded
        // to zero here; the caller checks the resulting absolute bound.
        if (dc.magnitude() << 1usize) >= (positive + negative).into_parts().1 {
            break;
        }
        let mut carry = q.pop()?;
        for c in q.iter_mut().rev() {
            let next = &*c + &carry;
            *c = carry;
            carry = next;
        }
        debug_assert_eq!(dc, carry);
        remainder.push(limbs(carry, bits)?);
    }
    if q.iter().all(|c| c.sign() == Sign::NoSign) {
        q.clear();
    }
    modulate(&mut q);
    let mut quotient = reserved(q.len()).ok()?;
    for c in q {
        quotient.push(limbs(c, bits)?);
    }
    Some(DifferenceRow {
        remainder,
        quotient,
    })
}

// A radius other than one prevents cosine folding. Translate P(z)
// into P(1 + u) once over exact weighted integers. Near z=1 this
// exposes the common zeros without first summing alternating terms.
pub(crate) fn shifted_power(
    (a, w): (&[ComplexScalar], &[Scalar]),
    (b, v): (&[ComplexScalar], &[Scalar]),
) -> Option<Vec<[(f64, f64); 2]>> {
    let n = a.len();
    if !(2..=129).contains(&n) {
        return None;
    }
    let mut coefficients = workspace::<Wide>(n).ok()?;
    for j in (0..n).rev() {
        for k in (1..n - j).rev() {
            let (left, right) = coefficients.split_at_mut(k);
            right[0].re += &left[k - 1].re;
            right[0].im += &left[k - 1].im;
        }
        let value = weighted_difference(a[j], b[j], w[j], v[j]);
        coefficients[0].re += value.re;
        coefficients[0].im += value.im;
    }
    let mut out = reserved(n).ok()?;
    for value in coefficients {
        out.push([limbs(value.re, PRODUCT)?, limbs(value.im, PRODUCT)?]);
    }
    Some(out)
}

// Write each folded series as a polynomial in x = 2 cos(t) - 2.
// For example, a sixth difference becomes x^3 with no large constant
// to cancel. Clenshaw's recurrence works over the integers: its only
// multiplier is 2 + x. Limit the quadratic change of basis to compact
// supports; neither padding nor the number of frequencies enters it.
pub(crate) fn shifted_stencil(
    (a, w): (&[ComplexScalar], &[Scalar]),
    (b, v): (&[ComplexScalar], &[Scalar]),
) -> Option<Vec<[(f64, f64); 4]>> {
    if !(3..=129).contains(&a.len()) {
        return None;
    }
    let mid = a.len() / 2;
    let half = a.len().is_multiple_of(2);
    let len = a.len() - mid;
    let mut next = workspace::<[Int; 4]>(len).ok()?;
    let mut later = workspace::<[Int; 4]>(len).ok()?;
    let at = |j: usize| weighted_difference(a[j], b[j], w[j], v[j]);
    for k in (0..len).rev() {
        for p in 0..len - k {
            for axis in 0..4 {
                let mut x = (&next[p][axis] << 1usize) - &later[p][axis];
                if p > 0 {
                    x += &next[p - 1][axis];
                }
                later[p][axis] = x;
            }
        }
        let j = mid + k;
        let l = a.len() - 1 - j;
        let hi = at(j);
        let lo = if j == l { Wide::default() } else { at(l) };
        later[0][0] += &hi.re + &lo.re;
        later[0][1] += &hi.im + &lo.im;
        later[0][2] += hi.re - lo.re;
        later[0][3] += hi.im - lo.im;
        std::mem::swap(&mut next, &mut later);
    }
    // b0 * basis(0) - b1 * basis(-1), leaving the common sin(t),
    // or the half-step cos(t/2) and sin(t/2), to the caller. Double
    // the numerator so even the x/2 in cos(t) stays integral.
    let mut out = reserved(len).ok()?;
    for (p, row) in next.into_iter().enumerate() {
        let mut lanes = [(0., 0.); 4];
        for (i, c) in row.into_iter().enumerate() {
            let mut x = if i < 2 {
                c - &later[p][i]
            } else if half {
                c + &later[p][i]
            } else {
                later[p][i].clone()
            };
            x <<= 1usize;
            if !half && i < 2 && p > 0 {
                x -= &later[p - 1][i];
            }
            lanes[i] = limbs(x, PRODUCT + 1)?;
        }
        out.push(lanes);
    }
    Some(out)
}

// Resolve a single lane after folding Fourier lags. The diagonal is
// exact, even when it lies on a binary32 midpoint. Do not mix it into
// the error estimate for the much smaller off-diagonal and tilted terms.
pub(crate) fn lag_interval(
    diagonal: [f64; 2],
    lags: [f64; 2],
    tilt: [f64; 2],
    error: f64,
    (step, weight): (Scalar, Scalar),
    (fourier, divisor): (usize, usize),
) -> Option<Scalar> {
    // All limbs are integers times 2^-1074. Only ambiguous lanes come
    // here; the integer size is bounded independently of the grid size.
    let binary = |v: f64| {
        if !v.is_finite() {
            return None;
        }
        let bits = v.to_bits();
        let e = ((bits >> 52) & 0x7ff) as usize;
        let hidden = 1u64 << 52;
        let m = (bits & (hidden - 1)) | if e == 0 { 0 } else { hidden };
        let q = Int::from(m) << e.saturating_sub(1);
        Some(if v.is_sign_negative() { -q } else { q })
    };
    let pair = |[hi, lo]: [f64; 2]| Some(binary(hi)? + binary(lo)?);
    let scale = (units(step) * units(step) * units(weight)) << 1usize;
    let centre = (pair(diagonal)? * fourier + pair(lags)? + pair(tilt)?) * &scale;
    let radius = binary(error)? * Int::from(scale.magnitude().clone());
    // Divide outwards, including for a negative numerator. The endpoints
    // enclose the exact scaled mean, not two rounded partial derivatives.
    let floor = |v: Int| {
        if v.sign() == Sign::Minus {
            (v - (divisor - 1)) / divisor
        } else {
            v / divisor
        }
    };
    let exponent = -1074 - 3 * UNIT as i64;
    let lo = narrow(floor(&centre - &radius), exponent);
    let hi = narrow(-floor(-centre - radius), exponent);
    (lo.is_finite() && lo.to_bits() == hi.to_bits()).then_some(lo)
}

// Recompute an ambiguous column of A* A directly. For a sparse
// residual this needs only active knots times points, not a second
// arbitrary-precision walk through both axes of the entire grid.
pub(crate) fn sparse_column(
    terms: impl Iterator<Item = (usize, ComplexScalar, ComplexScalar, Scalar, Scalar)> + Clone,
    points: &[ComplexScalar],
    start: Scalar,
    step: Scalar,
    column: usize,
    weight: Scalar,
) -> Option<ComplexScalar> {
    let h = units(step);
    let at = |i: usize| units(start) + &h * i;
    let t = at(column);
    let limit = Int::from(64) << PRODUCT;
    let q = (&h * &h * units(weight)) << 1usize;
    for bits in [384usize, 768, 1536] {
        // Keep the dyadic part separate: a distant, underflowing
        // exponential can still choose the side of an exact midpoint.
        let mut exact = Wide::default();
        let mut tail: Option<Block> = None;
        let mut mass = Int::default();
        for (i, a, b, w, v) in terms.clone() {
            let c = weighted_difference(a, b, w, v);
            let sum = at(i) + &t;
            let delta = at(i) - &t;
            let mut ones = 0usize;
            for &s in points {
                let x = units(s.re) * &sum;
                if x > limit {
                    return None;
                }
                let y = units(s.im) * &delta;
                if x.sign() == Sign::NoSign && y.sign() == Sign::NoSign {
                    ones += 1;
                    continue;
                }
                let mut part = scaled_exponential(x, y, bits);
                part.value = &c * part.value;
                // Keep the largest power even when two contributions
                // cancel. The error bound is in units of that power.
                if let Some(total) = tail.as_mut() {
                    total.add_scaled(part, false);
                } else {
                    tail = Some(part);
                }
            }
            if ones != points.len() {
                mass += Int::from(c.re.magnitude() + c.im.magnitude());
            }
            exact.re += c.re * ones;
            exact.im += c.im * ones;
        }
        let Block { value, power } = tail.unwrap_or_default();
        let fraction = Int::from(bits) - power;
        debug_assert!(fraction.sign() != Sign::Minus);
        // Allow 120 bits for exponential and alignment errors, then
        // enclose the final integer division. Unit kernels divide exactly.
        let radius = if mass.sign() == Sign::NoSign {
            Int::default()
        } else {
            ((mass * Int::from(q.magnitude().clone())) << 120usize) + Int::from(1)
        };
        let cast = |base: Int, extra: Int| {
            let extra = extra * &q;
            // In numerator units (2^-745 before division), every f32
            // midpoint is integral. Below one unit, only the sign of
            // each endpoint matters. Bound the shift even for exp(-1e70).
            let cap = extra.bits().max(radius.bits() + u64::from(usize::BITS)) + 2;
            let shift = shift_bounded(&fraction, cap as usize);
            let mean = (((base * &q) << shift) + extra) / points.len();
            let exp = -((shift + 5 * UNIT) as i64);
            let lo = narrow(&mean - &radius, exp);
            let hi = narrow(&mean + &radius, exp);
            (lo == hi && lo.is_finite()).then(|| narrow(mean, exp))
        };
        if let (Some(re), Some(im)) = (cast(exact.re, value.re), cast(exact.im, value.im)) {
            return Some(ComplexScalar::new(re, im));
        }
    }
    None
}

fn weighted_sum(
    (a, w): (&[ComplexScalar], &[Scalar]),
    (b, v): (&[ComplexScalar], &[Scalar]),
) -> Wide {
    (0..a.len()).fold(Wide::default(), |sum, i| {
        sum + weighted_difference(a[i], b[i], w[i], v[i])
    })
}

pub(crate) fn dc_residual(
    source: (&[ComplexScalar], &[Scalar]),
    target: (&[ComplexScalar], &[Scalar]),
) -> Option<[(f64, f64); 2]> {
    let r = weighted_sum(source, target);
    Some([limbs(r.re, PRODUCT)?, limbs(r.im, PRODUCT)?])
}

// With a unit basis every term is dyadic, independent of the number of
// repeated points. The loss has six factors of 2^-149; the derivative five.
pub(crate) fn unit_training(
    samples: &[ComplexScalar],
    target: &[ComplexScalar],
    weights: &[Scalar],
    target_weights: &[Scalar],
    step: Scalar,
) -> (Scalar, impl Fn(Scalar) -> ComplexScalar) {
    let r = weighted_sum((samples, weights), (target, target_weights));
    let h = units(step);
    let h2 = &h * &h;
    let loss = narrow((&r.re * &r.re + &r.im * &r.im) * &h2, -(6 * UNIT as i64));
    let adjoint = move |weight: Scalar| {
        let q = (&h2 * units(weight)) << 1usize;
        let d = |x: &Int| narrow(x * &q, -(5 * UNIT as i64));
        ComplexScalar::new(d(&r.re), d(&r.im))
    };
    (loss, adjoint)
}

// Find the first nonconstant coefficient of |sum c_j q^j|^2
// BEFORE rounding either channel: a linear term in one lane can
// cancel a square in the other, even across a large gap in support.
//
// Merge ordered rows of the sparse product. There is only one entry
// per row, regardless of the polynomial degree or the exponent gap.
fn square_tail(
    degree: usize,
    active: impl Fn(usize) -> bool,
    coefficient: impl Fn(usize) -> Wide,
) -> MellinResult<(usize, Int)> {
    use std::{cmp::Reverse, collections::BinaryHeap};
    let mut support = reserved(degree + 1)?;
    support.extend((0..=degree).filter(|&j| active(j)));
    let mut rows = BinaryHeap::new();
    rows.try_reserve_exact(support.len())
        .map_err(|_| MellinError::InvalidRange)?;
    for (i, &x) in support.iter().enumerate() {
        let j = i.max(1);
        rows.push(Reverse((x + support[j], i, j)));
    }
    let mut total = Int::default();
    while let Some(Reverse((d, i, j))) = rows.pop() {
        let a = coefficient(support[i]);
        let b = coefficient(support[j]);
        total += (a.re * b.re + a.im * b.im) << usize::from(i != j);
        if let Some(&next) = support.get(j + 1) {
            rows.push(Reverse((support[i] + next, i, j + 1)));
        }
        if total.sign() != Sign::NoSign && rows.peek().is_none_or(|Reverse((k, ..))| *k != d) {
            return Ok((d, total));
        }
    }
    // Both endpoints are nonzero: the last coefficient is a square.
    Err(MellinError::InvalidRange)
}

// Evaluate sum_{i+j>d} dot(c_i,c_j) q^(i+j-d) without ever
// forming q^d. For each i, the suffix begins at max(d+1-i, 0).
// The boundary moves one place per row: two linear sweeps and O(1)
// scratch beyond the coefficients. Keep the leading term exact.
fn square_remainder(
    degree: usize,
    d: usize,
    tick: &Block,
    bits: usize,
    coefficient: impl Fn(usize) -> Wide,
) -> Int {
    let q = tick.clone().fixed(false).re;
    if q.sign() == Sign::NoSign || d == degree * 2 {
        return Int::default();
    }
    let scale = |v: Wide| Wide::new(down(v.re * &q, bits), down(v.im * &q, bits));
    let dot = |a: Wide, b: &Wide| a.re * &b.re + a.im * &b.im;
    let mut suffix = Wide::default();
    let mut sum = Int::default();
    for j in (0..=degree).rev() {
        // Before inserting c_j, q times this suffix starts at j+1.
        suffix = scale(suffix);
        if let Some(i) = d.checked_sub(j).filter(|&i| i <= degree) {
            sum += dot(coefficient(i), &suffix);
        }
        insert(&mut suffix, &coefficient(j), bits);
    }
    for i in d + 1..=degree {
        suffix = scale(suffix);
        sum += dot(coefficient(i), &suffix);
    }
    sum
}

pub(crate) fn training(
    samples: &[ComplexScalar],
    target: &[ComplexScalar],
    weights: &[Scalar],
    target_weights: &[Scalar],
    points: &[ComplexScalar],
    start: Scalar,
    step: Scalar,
) -> MellinResult<(Scalar, Vec<ComplexScalar>, usize)> {
    training_mean(
        samples,
        target,
        weights,
        target_weights,
        points,
        (start, step),
        points.len(),
    )
}

// A single real probe can already force the *mean* out of range.
// Check it before building the adjoint, without trusting a rounded
// exponential or assuming that a large term survives cancellation.
pub(crate) fn radial_loss_overflows(
    (samples, weights): (&[ComplexScalar], &[Scalar]),
    (target, target_weights): (&[ComplexScalar], &[Scalar]),
    s: ComplexScalar,
    (start, step): (Scalar, Scalar),
    divisor: usize,
) -> bool {
    if s.im != 0. || s.re == 0. {
        return false;
    }
    // Binary32 products are exact in binary64, and subtraction retains
    // the sign even when the exact difference needs more than 53 bits.
    let difference = |i: usize| {
        let w = f64::from(weights[i]);
        let v = f64::from(target_weights[i]);
        let diff = |a: Scalar, b: Scalar| f64::from(a) * w - f64::from(b) * v;
        Complex::new(
            diff(samples[i].re, target[i].re),
            diff(samples[i].im, target[i].im),
        )
    };
    let active = |&i: &usize| difference(i) != Complex::default();
    let mut support = 0..samples.len();
    let edge = if s.re > 0. {
        support.rfind(active)
    } else {
        support.find(active)
    };
    let Some(k) = edge else { return false };
    let h = units(step);
    let p = units(s.re) * (units(start) + &h * k);
    if p.sign() == Sign::Minus {
        return false;
    }
    // exp(p) >= 2^floor(36p/25) for p >= 0. Capping the shift only
    // weakens the lower bound. The weighted sample times the step is
    // in units of 2^-447, so compare squares in units of 2^-894.
    let bits = shift_bounded(&((p * 36u8) >> PRODUCT), 640 * 36) / 25;
    let c = weighted_difference(samples[k], target[k], weights[k], target_weights[k]);
    let lower = (norm2(&c) * &h * &h) << (2 * bits);
    if lower < Int::from(divisor) << (6 * UNIT + 128) {
        return false;
    }
    let a = difference(k);
    (0..samples.len()).all(|i| {
        let v = difference(i);
        v.re * a.re >= 0. && v.im * a.im >= 0.
    })
}

// A quadrature replay may contain just the unmatched frequencies;
// round only after division by the original plan length.
pub(crate) fn training_mean(
    samples: &[ComplexScalar],
    target: &[ComplexScalar],
    weights: &[Scalar],
    target_weights: &[Scalar],
    points: &[ComplexScalar],
    (start, step): (Scalar, Scalar),
    divisor: usize,
) -> MellinResult<(Scalar, Vec<ComplexScalar>, usize)> {
    OverflowCheck::refine(step, points, |check| {
        training_at_precision::<true>(
            (samples, weights),
            (target, target_weights),
            points,
            (start, step),
            divisor,
            check,
        )
    })
}

// Binary32 products are exact in binary64, even for subnormals.
fn differs(a: ComplexScalar, b: ComplexScalar, w: Scalar, v: Scalar) -> bool {
    let (w, v) = (f64::from(w), f64::from(v));
    f64::from(a.re) * w != f64::from(b.re) * v || f64::from(a.im) * w != f64::from(b.im) * v
}

// With conjugate Fourier probes, sine terms cancel in the mean. If
// every cosine lag is also zero, the mean is exactly the diagonal
// energy. In particular two distant, orthogonal impulses need no
// physical rotations across the gap between them.
fn paired_energy(
    (a, w): (&[ComplexScalar], &[Scalar]),
    (b, v): (&[ComplexScalar], &[Scalar]),
    step: Scalar,
) -> MellinResult<Option<Scalar>> {
    let active = || (0..a.len()).filter(|&j| differs(a[j], b[j], w[j], v[j]));
    let Some(first) = active().next() else {
        return Ok(Some(0.));
    };
    let mut terms = reserved(active().count())?;
    terms.extend(active().map(|j| (j - first, weighted_difference(a[j], b[j], w[j], v[j]))));
    let energy: Int = terms.iter().map(|(_, z)| norm2(z)).sum();
    let h = units(step);
    let loss = narrow(&energy * &h * &h, -(6 * UNIT as i64));
    // An overflowing mean still needs the first offending probe in
    // input order. Do not short-circuit the diagnostic replay.
    Ok((loss.is_finite() && zero_cosine_lags(&terms, &energy)?).then_some(loss))
}

pub(crate) fn training_loss(
    source: (&[ComplexScalar], &[Scalar]),
    target: (&[ComplexScalar], &[Scalar]),
    points: &[ComplexScalar],
    lattice: (Scalar, Scalar),
) -> MellinResult<(Scalar, usize)> {
    if !points.is_empty()
        && points.iter().all(|s| s.re == 0.)
        && super::conjugate_pairs(points)?.iter().all(|&paired| paired)
    {
        if let Some(loss) = paired_energy(source, target, lattice.1)? {
            return Ok((loss, 0));
        }
    }
    OverflowCheck::refine(lattice.1, points, |check| {
        let (value, _, index) =
            training_at_precision::<false>(source, target, points, lattice, points.len(), check)?;
        Ok((value, index))
    })
}

fn training_at_precision<const ADJOINT: bool>(
    (samples, weights): (&[ComplexScalar], &[Scalar]),
    (target, target_weights): (&[ComplexScalar], &[Scalar]),
    points: &[ComplexScalar],
    (start, step): (Scalar, Scalar),
    divisor: usize,
    check: &OverflowCheck,
) -> MellinResult<(Scalar, Vec<ComplexScalar>, usize)> {
    debug_assert!(divisor >= points.len() && divisor != 0);
    let len = samples.len();
    let output_len = if ADJOINT { len } else { 0 };
    let zeros = || Ok((0., workspace(output_len)?, 0));
    let residual = |&i: &usize| differs(samples[i], target[i], weights[i], target_weights[i]);
    let Some(first) = (0..len).find(residual) else {
        return zeros();
    };
    let last = (first..len).rfind(residual).unwrap_or(first);
    // Loss-only replay needs no gradient tiles or rotation across
    // zero padding. Use the same weights and absolute sample indices.
    let (left, right) = if ADJOINT {
        let left = weights
            .iter()
            .position(|&w| w != 0.)
            .unwrap_or(first)
            .min(first);
        let right = weights
            .iter()
            .rposition(|&w| w != 0.)
            .unwrap_or(last)
            .max(last);
        (left, right)
    } else {
        (first, last)
    };
    let h = units(step);
    let base = units(start);
    let at = |k: usize| &base + &h * k;
    let edge = |s: ComplexScalar| if s.re > 0. { last } else { first };
    let peak = points
        .iter()
        .map(|&s| {
            let j = if s.re > 0. { right } else { left };
            units(s.re) * (at(edge(s)) + at(j))
        })
        .max()
        .ok_or(MellinError::InvalidRange)?;
    // Even 2^64 binary32 coefficients, steps and weights cannot make
    // this combined exponential visible in a binary32 mean.
    if peak < -(Int::from(1024) << PRODUCT) {
        return zeros();
    }
    let coefficient =
        |k: usize| weighted_difference(samples[k], target[k], weights[k], target_weights[k]);
    let mut loss_peak = None;
    let mut rejected = None;
    for (i, &s) in points.iter().enumerate() {
        let p = units(s.re) * at(edge(s));
        if radial_loss_overflows(
            (samples, weights),
            (target, target_weights),
            s,
            (start, step),
            divisor,
        ) || certain_overflow(&p, s, step, first, last, |k| {
            let diff = |a: Scalar, b: Scalar| {
                f64::from(a) * f64::from(weights[k]) - f64::from(b) * f64::from(target_weights[k])
            };
            Complex::new(
                diff(samples[k].re, target[k].re),
                diff(samples[k].im, target[k].im),
            )
        }) || resolved_overflow(&p, s, &h, first, last, coefficient).is_some()
        {
            rejected = Some(i);
            break;
        }
        loss_peak = Some(loss_peak.map_or_else(|| p.clone(), |prev: Int| prev.max(p.clone())));
    }
    // A later point can be rejected without evaluating it, but a less
    // extreme earlier point may already overflow when squared. Check
    // that prefix before reporting the original input index.
    let points = &points[..rejected.unwrap_or(points.len())];
    if points.is_empty() {
        return Ok((Scalar::INFINITY, Vec::new(), 0));
    }
    let loss_peak = loss_peak.ok_or(MellinError::InvalidRange)?;
    let growth = if let Some(index) = rejected {
        // Only the first overflowing loss matters. Neither the rejected
        // point nor the adjoint should set precision for this prefix.
        // On the imaginary axis |exp(s*t)| = 1; more generally e^32 < 2^47.
        // Bound each norm by its component sum, leaving four bits of
        // amplitude headroom for rounding before the binary32 square.
        if loss_peak <= Int::from(32) << PRODUCT {
            let bound = |v: ComplexScalar, w: Scalar| {
                (f64::from(v.re).abs() + f64::from(v.im).abs()) * f64::from(w).abs()
            };
            let mass = (first..=last)
                .map(|k| bound(samples[k], weights[k]) + bound(target[k], target_weights[k]))
                .fold(0., f64::max);
            let scale = if loss_peak.sign() == Sign::Plus {
                2_f64.powi(47)
            } else {
                1.
            };
            if mass * (last - first + 1) as f64 * f64::from(step) * scale < 2_f64.powi(60) {
                return Ok((Scalar::INFINITY, Vec::new(), index));
            }
        }
        loss_peak << 1usize
    } else {
        // A weight beyond the nonzero residual support may have a huge
        // gradient even for unit loss. Retain its own floating exponent
        // until the final sum instead of rejecting the loss itself.
        peak.min((loss_peak << 1usize).max(Int::from(8192) << PRODUCT))
    };
    // Each admitted residual already passed the single-factor bound.
    // Products can have twice its peak without overflowing: the zero of
    // the residual is also squared. A budget is not an output diagnosis.
    let Some(bits) = precision(&growth, 1, last - first, 2) else {
        return Ok((Scalar::INFINITY, Vec::new(), 0));
    };
    let bits = bits
        .checked_add(check.extra)
        .ok_or(MellinError::InvalidRange)?;
    let exponent = -(2 * ((bits + PRODUCT) as i64));
    let paired = super::conjugate_pairs(points)?;
    // A real kernel does not rotate between channels. If they start at
    // different edges, sharing an anchor can round away a distant sign
    // before the nearer coefficient reaches its own midpoint.
    #[derive(Copy, Clone)]
    enum Channel {
        Both,
        Real,
        Imaginary,
    }
    let support = |part: fn(ComplexScalar) -> Scalar| {
        let active = |&k: &usize| {
            f64::from(part(samples[k])) * f64::from(weights[k])
                != f64::from(part(target[k])) * f64::from(target_weights[k])
        };
        let a = (first..=last).find(active)?;
        Some((a, (a..=last).rfind(active)?))
    };
    let separate = if points
        .iter()
        .zip(&paired)
        .any(|(s, &pair)| pair && (s.im == 0.) != (s.re == 0.))
    {
        support(|x| x.re).zip(support(|x| x.im))
    } else {
        None
    };
    let prepare = |s: ComplexScalar, paired: bool, channel: Channel, range| {
        let (first, last): (usize, usize) = range;
        #[cfg(test)]
        PREPARATIONS.with(|x| x.set(x.get() + 1));
        let backward = s.re > 0.;
        let source = if backward { last } else { first };
        let anchor = at(source);
        let coefficient = |k| {
            let mut c = coefficient(k);
            match channel {
                Channel::Real => c.im = Int::default(),
                Channel::Imaginary => c.re = Int::default(),
                Channel::Both => (),
            }
            c
        };
        let delta = if backward { -&h } else { h.clone() };
        if s.re == 0. && s.im != 0. {
            // Reserve UNIT bits for h, so multiplying by h below
            // requires no rounding before removing the diagonal error.
            let initial = Wide::new(Int::from(1) << (bits - UNIT), Int::default());
            let mirror = |(a, b): (usize, usize)| {
                let half = (b - a) / 2;
                (b - a).is_multiple_of(2).then_some((a + half, half))
            };
            let (re, im) = separate.filter(|_| paired).unwrap_or((range, range));
            let mut phase = Fourier {
                cursor: initial.clone(),
                step: exponential_parts(Int::default(), units(s.im.abs()) * &h, bits),
                negative: s.im < 0.,
                correction: Int::default(),
                centers: [mirror(re), mirror(im)],
                centered: Wide::default(),
            };
            let mut value = Wide::default();
            for k in left..=last {
                let v = phase.next(bits);
                // At the support midpoint, use one rotor for equal and
                // opposite lags. A dot product of separately rounded
                // rotors need not preserve this symmetry, even after the
                // diagonal norm repair. Reuse the forward sweep, not a
                // second phase table or a quadratic convolution.
                phase.reflect(k - left, &v, |i| {
                    if residual(&i) {
                        coefficient(i)
                    } else {
                        Wide::default()
                    }
                });
                if residual(&k) {
                    let c = coefficient(k);
                    phase.correction += Fourier::defect(&v, bits) * norm2(&c);
                    value += c * v;
                }
            }
            phase.cursor = initial;
            phase.correction *= &h * &h;
            value.re *= &h;
            value.im *= &h;
            return Residual {
                anchor,
                value,
                tail: None,
                tick: Block::default(),
                fourier: Some(phase),
            };
        }
        let mut factor = scaled_exponential(units(s.re) * &delta, units(s.im) * &delta, bits);
        // Keep a remote residual tail in its own scale. Collapsing
        // differently decaying ticks to the same sticky exponent before
        // summing points can reverse the direction of a rounding tie.
        let decay = units(s.re.abs()) * &h * (last - first);
        let guard = if paired && s.im != 0. { 8 } else { 3 };
        let split = decay > (Int::from(bits / guard) << PRODUCT);
        let tick = (!split).then(|| factor.tick(bits));
        let mut tail = [Block::default(), Block::default()];
        let mut value = Wide::default();
        for j in 0..=last - first {
            let k = if backward { first + j } else { last - j };
            if let Some(tick) = &tick {
                value = advance(&value, tick, bits);
            } else if paired {
                // In a conjugate pair, rotations of the *source* real
                // and imaginary components contribute independently.
                // Keep their scales separate until the odd terms cancel.
                for lane in &mut tail {
                    lane.advance(&factor, bits);
                }
            } else {
                advance_tail(&mut tail, &factor, bits);
            }
            if residual(&k) {
                let coefficient = coefficient(k);
                if split && k != source {
                    let mut term = Wide::default();
                    insert(&mut term, &coefficient, bits - UNIT);
                    split_add(&mut tail, term, &Int::default());
                } else {
                    insert(&mut value, &coefficient, bits - UNIT);
                }
            }
        }
        value.re *= &h;
        value.im *= &h;
        let tail = split.then(|| {
            for lane in &mut tail {
                lane.value.re *= &h;
                lane.value.im *= &h;
            }
            tail
        });
        factor.value.im = -factor.value.im;
        Residual {
            anchor,
            value,
            tail,
            tick: factor,
            fourier: None,
        }
    };
    let mean = |n: Int| {
        // Preserve the direction of the remainder at a rounding tie.
        let mut v = &n / divisor;
        if &v * divisor != n {
            if n.sign() == Sign::Minus {
                v = -((-v) | Int::from(1));
            } else {
                v |= Int::from(1);
            }
        }
        check.round(v, exponent)
    };
    let mut loss = Int::default();
    let mut loss_tail = Block::default();
    let mut conjugate_loss = Int::default();
    let mut conjugate_count = 0usize;
    let mut overflow = None;
    // Use individual full squares, not the partial pair reduction in
    // loss_tail. Leave the entire gap from the binary32 overflow midpoint
    // to 2^128 as headroom. The prefix never determines final rounding.
    let mut prefix = Int::default();
    let limit = Int::from(divisor) << (128 - exponent);
    let span = right - left + 1;
    let width = if points.len() <= span { TILE } else { span };
    // For any one column only one sign of s.re can give a negative
    // combined exponent: its edge is at the corresponding end of the
    // active support. Sum the most remote contributions first so they
    // can cancel each other before rounding against the leading term.
    let mut order = reserved(points.len())?;
    order.extend(0..points.len());
    if points.len() > 1 {
        order.sort_unstable_by_key(|&i| (std::cmp::Reverse(points[i].re.abs().to_bits()), i));
    }
    let channels = |&i: &usize| {
        let s = points[i];
        if let Some((re, im)) = separate {
            let distinct = if s.re > 0. {
                re.1 != im.1
            } else {
                re.0 != im.0
            };
            if distinct && s.im == 0. && s.re != 0. {
                return [
                    Some((i, Channel::Real, re)),
                    Some((i, Channel::Imaginary, im)),
                ];
            }
        }
        [Some((i, Channel::Both, (first, last))), None]
    };
    // Route by the whole support, not by a single step. Once its
    // span uses a quarter of the precision budget (counting both
    // factors), retain a separate scale for the deflated norm. Its
    // first surviving order depends on direction, not on decay rate.
    let detached = |s: ComplexScalar| {
        s.im == 0.
            && s.re != 0.
            && first != last
            && units(s.re.abs()) * &h * (last - first) > (Int::from(bits / 8) << PRODUCT)
    };
    let mut squares = [None, None];
    for &s in points.iter().filter(|&&s| detached(s)) {
        let rising = s.re > 0.;
        let slot = &mut squares[usize::from(rising)];
        if slot.is_none() {
            let at_offset = |j| if rising { last - j } else { first + j };
            let (order, tail) = square_tail(
                last - first,
                |j| residual(&at_offset(j)),
                |j| coefficient(at_offset(j)),
            )?;
            let to_loss = |n: Int| (n * &h * &h) << (2 * (bits - UNIT));
            *slot = Some((
                at(edge(s)),
                to_loss(norm2(&coefficient(edge(s)))),
                order,
                to_loss(tail),
            ));
        }
    }
    let mut held = Vec::new();
    let mut derivative = workspace(output_len)?;
    for lo in (left..=right).step_by(width) {
        let hi = right.min(lo.saturating_add(width - 1));
        // Keep each physical exponent until the conjugate reduction
        // is complete. A larger imaginary tail must not collapse a
        // real midpoint correction into one sticky bit (or vice versa).
        let mut grad = workspace::<[Block; 2]>(if ADJOINT { hi - lo + 1 } else { 0 })?;
        let mut tails = Vec::new();
        let mut pending = None;
        for (rank, (i, channel, range)) in order.iter().flat_map(channels).flatten().enumerate() {
            // The order here is radial, not the caller's order. After the
            // mean is known to overflow, finish only earlier candidates.
            if rejected.is_some() && overflow.is_some_and(|first| i >= first) {
                continue;
            }
            let s = points[i];
            if ADJOINT && rejected.is_none() && width < span && rank >= held.len() {
                held.try_reserve(1).map_err(|_| MellinError::InvalidRange)?;
                held.push(prepare(s, paired[i], channel, range));
            }
            let mut temporary;
            let r = if let Some(item) = held.get_mut(rank) {
                item
            } else {
                temporary = prepare(s, paired[i], channel, range);
                &mut temporary
            };
            let e = &r.value;
            // The loss uses the joint polynomial even if the adjoint
            // needs distinct real and imaginary anchors. Count it once.
            let square = squares[usize::from(s.re > 0.)]
                .as_ref()
                .filter(|_| detached(s));
            if lo == left && !(square.is_some() && matches!(channel, Channel::Real)) {
                let anchor = square.map_or(&r.anchor, |(t, ..)| t);
                let real = (units(s.re) * anchor) << 1usize;
                let scale = scaled_exponential(real.clone(), Int::default(), bits);
                let mut correction = Block::default();
                if let Some((_, _, order, tail)) = square {
                    let x = real - units(s.re.abs()) * &h * *order;
                    let amplitude = scaled_exponential(x, Int::default(), bits);
                    let rest = square_remainder(last - first, *order, &r.tick, bits, |j| {
                        coefficient(if s.re > 0. { last - j } else { first + j })
                    });
                    let signed = tail + ((rest * &h * &h) << (bits - PRODUCT));
                    let value = Wide::new(signed * amplitude.value.re, Int::default());
                    loss_tail.accumulate(value.clone(), &amplitude.power);
                    correction.accumulate(value, &amplitude.power);
                } else if let Some(tail) = &r.tail {
                    let dot = |x: &Wide, y: &Wide| &x.re * &y.re + &x.im * &y.im;
                    // Each individual point needs its full norm for the
                    // diagnostic index. Only the even part contributes
                    // to the sum over a matched pair.
                    let mut add = |v: Int, even: Int, power: Int| {
                        correction
                            .accumulate(Wide::new(v * &scale.value.re, Int::default()), &power);
                        if paired[i] {
                            loss_tail.accumulate(
                                Wide::new(even * &scale.value.re, Int::default()),
                                &power,
                            );
                        }
                    };
                    for delta in tail {
                        let square = norm2(&delta.value);
                        add(
                            square.clone(),
                            square,
                            &scale.power + (&delta.power << 1usize),
                        );
                        add(
                            dot(e, &delta.value) << 1usize,
                            Int::default(),
                            &scale.power + &delta.power,
                        );
                    }
                    if paired[i] {
                        // The stored tick is conjugated for the adjoint;
                        // its real powers are the same in either direction.
                        let linear = pair_projection(
                            last - first,
                            |j| coefficient(if s.re > 0. { last - j } else { first + j }),
                            &r.tick,
                            bits,
                        );
                        let signed = (linear.value.re * &h * &h) << (bits - PRODUCT + 1);
                        add(Int::default(), signed, &scale.power + &linear.power);
                        add(
                            dot(&tail[0].value, &tail[1].value) << 1usize,
                            Int::default(),
                            &scale.power + &tail[0].power + &tail[1].power,
                        );
                    }
                }
                let term = if let Some(f) = &r.fourier {
                    (norm2(e) + &f.correction).max(Int::default())
                } else {
                    // Do not turn a remote squared channel into a sticky
                    // bit before multiplying by its large coefficient.
                    // Keep the true scale through the signed linear terms
                    // of the other channel and the across-point sum.
                    let squared = square.map_or_else(|| norm2(e), |(_, v, ..)| v.clone());
                    let main = squared * &scale.value.re;
                    let power = &scale.power - bits;
                    if &power + main.bits() + exponent < Int::from(-256) {
                        let remote = Wide::new(main, Int::default());
                        if paired[i] {
                            loss_tail.accumulate(remote.clone(), &scale.power);
                        }
                        correction.accumulate(remote, &scale.power);
                        Int::default()
                    } else {
                        Block {
                            value: Wide::new(main, Int::default()),
                            power,
                        }
                        .fixed(false)
                        .re
                    }
                };
                // Locate overflow on the full residual, not just its edge.
                // Keep the correction unrounded for the across-point sum.
                if !paired[i] {
                    loss_tail.accumulate(correction.value.clone(), &correction.power);
                }
                loss += &term;
                if paired[i] && r.fourier.is_some() {
                    conjugate_loss += &term;
                    conjugate_count += 1;
                }
                // The overflow index is per complex point, not per
                // channel. Fold both squares *before* rounding.
                if matches!(channel, Channel::Real) {
                    pending = Some((term, correction));
                } else {
                    let mut full = term;
                    if let Some((real, tail)) = pending.take() {
                        full += real;
                        correction.accumulate(tail.value, &tail.power);
                    }
                    correction.power -= bits;
                    let point = full + correction.fixed(true).re;
                    prefix += &point;
                    if overflow.is_none_or(|first| i < first)
                        && !check.round(point, exponent).is_finite()
                    {
                        overflow = Some(i);
                    }
                    if prefix >= limit && overflow.is_some() {
                        rejected = overflow;
                    }
                }
            }
            if !ADJOINT || rejected.is_some() {
                continue;
            }
            if r.fourier.is_none() && e.re.sign() == Sign::NoSign && e.im.sign() == Sign::NoSign {
                continue;
            }
            let backward = s.re > 0.;
            let t = at(if backward { hi } else { lo });
            let x = units(s.re) * (&r.anchor + &t);
            let y = units(s.im) * (&r.anchor - &t);
            let combined = points.len() > 1 || x.sign() == Sign::Plus;
            let mut basis = if r.fourier.is_some() {
                Block::default()
            } else if combined {
                scaled_exponential(x, y, bits)
            } else {
                // In the single-point case a vanished basis stays
                // invisible across the rest of this contracting tile.
                Block {
                    value: exponential_parts(x, y, bits),
                    power: Int::default(),
                }
            };
            // The product at t = -anchor has unit radius. If its
            // phase also vanishes, reset the recurrence exactly there:
            // rounded exp(x) * exp(-x) can land below an overflow tie.
            let unit = if s.re != 0. && (s.im == 0. || r.anchor.sign() == Sign::NoSign) {
                knot_index(-&base - &r.anchor, &h)
            } else {
                None
            };
            let tick = (!combined && r.fourier.is_none()).then(|| r.tick.tick(bits));
            for j in 0..=hi - lo {
                let phase = r.fourier.as_mut().map(|f| f.next(bits));
                if phase.is_none() && basis.value == Wide::default() {
                    break;
                }
                let k = if backward { hi - j } else { lo + j };
                if unit == Some(k) {
                    basis.value = Wide::new(Int::from(1) << bits, Int::default());
                    basis.power = Int::default();
                }
                if weights[k] != 0. {
                    let d = if let Some(v) = phase {
                        let mut v_star = v;
                        v_star.im = -v_star.im;
                        let mut d = e * &v_star;
                        if residual(&k) {
                            let delta = Fourier::defect(&v_star, bits) * &h;
                            let c = coefficient(k);
                            d.re += c.re * &delta;
                            d.im += c.im * delta;
                        }
                        let mut out = Wide::new(d.re << UNIT, d.im << UNIT);
                        if let Some(f) = &r.fourier {
                            if f.centers[0].is_some_and(|(mid, _)| mid == k) {
                                out.re = (&f.centered.re * &h) << bits;
                            }
                            if f.centers[1].is_some_and(|(mid, _)| mid == k) {
                                out.im = (&f.centered.im * &h) << bits;
                            }
                        }
                        out
                    } else if paired[i] && r.tail.is_some() {
                        // Only the cosine survives the conjugate sum.
                        Wide::new(&e.re * &basis.value.re, &e.im * &basis.value.re)
                    } else {
                        e * &basis.value
                    };
                    let scale = (&h * units(weights[k])) << 1usize;
                    // Order by physical size, not by whether the term
                    // came from a leading coefficient or a distant tail.
                    // Even 2^64 summands below 2^-256 cannot make a
                    // binary32 by themselves, but their sign can break
                    // a tie. Fold that group only once.
                    let mut add = |d: Wide, power: &Int| -> MellinResult<()> {
                        for (lane, v) in [d.re, d.im].into_iter().enumerate() {
                            if v.sign() == Sign::NoSign {
                                continue;
                            }
                            let v = v * &scale;
                            let remote = power + v.bits() + exponent < Int::from(-256);
                            let group = if remote {
                                if tails.is_empty() {
                                    tails = workspace(grad.len())?;
                                }
                                &mut tails
                            } else {
                                &mut grad
                            };
                            group[k - lo][lane].accumulate(Wide::new(v, Int::default()), power);
                        }
                        Ok(())
                    };
                    for (lane, delta) in r.tail.iter().flatten().enumerate() {
                        let mut term = &delta.value * &basis.value;
                        if paired[i] {
                            if lane == 0 {
                                term.im = Int::default();
                            } else {
                                term.re = Int::default();
                            }
                        }
                        add(term, &(&delta.power + &basis.power))?;
                    }
                    add(d, &basis.power)?;
                }
                if r.fourier.is_some() {
                    continue;
                }
                if let Some(tick) = &tick {
                    basis.value = mul(&basis.value, tick, bits);
                } else {
                    basis.advance(&r.tick, bits);
                };
            }
        }
        if let Some(index) = rejected {
            return Ok((Scalar::INFINITY, Vec::new(), overflow.unwrap_or(index)));
        }
        if !ADJOINT {
            break;
        }
        for (pair, ends) in grad.iter_mut().zip(tails) {
            for (sum, tail) in pair.iter_mut().zip(ends) {
                sum.accumulate(tail.value, &tail.power);
            }
        }
        for (out, lanes) in derivative[lo..=hi].iter_mut().zip(grad) {
            let [re, im] = lanes.map(|mut x| {
                // A single bit beyond this point exceeds f32 even
                // after averaging by any representable point count.
                x.power = x.power.min(Int::from(exponent.unsigned_abs() + 256));
                mean(x.fixed(true).re)
            });
            *out = ComplexScalar::new(re, im);
        }
    }
    loss_tail.power -= bits;
    loss += loss_tail.fixed(true).re;
    // Correct only the matched Fourier subtotal. Individual terms
    // above are still needed to report the first overflowing point;
    // unpaired probes and arbitrarily remote tails keep their sign.
    if conjugate_count != 0 && first != last {
        let active = || (first..=last).filter(residual);
        let energy: Int = active().map(|j| norm2(&coefficient(j))).sum();
        let diagonal = (&energy * &h * &h * conjugate_count) << (2 * (bits - UNIT));
        let delta = diagonal - conjugate_loss;
        // The size test only avoids unnecessary work; a small difference
        // alone is never permission to discard a nonzero lag.
        if delta.sign() != Sign::NoSign && delta.bits() as i64 + exponent < -256 {
            let adjusted = &loss + delta;
            if mean(adjusted.clone()) != mean(loss.clone()) {
                let mut terms = reserved(active().count())?;
                terms.extend(active().map(|j| (j - first, coefficient(j))));
                if zero_cosine_lags(&terms, &energy)? {
                    loss = adjusted;
                }
            }
        }
    }
    Ok((mean(loss), derivative, overflow.unwrap_or(0)))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn replay_review_lag_intervals_do_not_round_each_tail_separately() {
        // Use an odd divisor to check directed division, including
        // signs and endpoints smaller than a binary32 subnormal.
        let min = f64::from_bits(1);
        for sign in [1.0, -1.0] {
            for lower in [0_f32, 1., 1f32.next_up(), f32::MIN_POSITIVE] {
                let upper = lower.next_up();
                let mid = 0.5 * (f64::from(lower) + f64::from(upper));
                let round = |small: f64, uncertainty| {
                    lag_interval(
                        [7. * sign * mid, 0.],
                        [1., sign * small],
                        [-1., 0.],
                        uncertainty,
                        (1., 0.5),
                        (1, 7),
                    )
                };
                assert_eq!(round(-min, 0.), Some((sign as Scalar) * lower));
                assert_eq!(round(min, 0.), Some((sign as Scalar) * upper));
                assert_eq!(round(0., 0.), Some((sign * mid) as Scalar));
                assert_eq!(round(0., min), None);
                assert_eq!(round(min, 2. * min), None);
                assert_eq!(round(f64::NAN, 0.), None);
            }
        }
    }

    #[test]
    fn replay_review_sparse_column_tracks_the_scale_through_cancellation() {
        let c = ComplexScalar::new;
        let h = 1. / 256.;
        let hi = ((1. - f64::from(0.4f32)) / 131072.) as f32;
        let lo = f32::from_bits(hi.to_bits() - 1);
        let tiny = f32::from_bits(1);
        for sign in [-1., 1.] {
            for axis in [c(1., 0.), c(0., 1.)] {
                let base = (0, axis, axis * 0.4, 0.5, 0.5);
                let plus = (1, axis * sign, c(0., 0.), 1., 1.);
                let minus = (2, axis * -sign, c(0., 0.), 1., 1.);
                let want = Some(axis * if sign < 0. { lo } else { hi });
                // cos(d) - cos(2d) is positive but smaller than
                // 2^-300. Test both orders and an odd divisor.
                let probes = [c(0., tiny), c(0., 2. * tiny), c(0., 3. * tiny)];
                for terms in [[base, plus, minus], [minus, plus, base]] {
                    assert_eq!(
                        sparse_column(terms.into_iter(), &probes, 0., h, 0, 0.5),
                        want
                    );
                }
                // Vary the dominant power and the order in which
                // it is found. Never size a shift from the log radius.
                for re in [-262144., -f32::MAX] {
                    let head = c(re, 1.);
                    let tail = c(re, -1.);
                    let weak = c(re, 2.);
                    for p in [[head, weak, tail], [tail, weak, head]] {
                        for terms in [[base, plus, minus], [minus, plus, base]] {
                            assert_eq!(sparse_column(terms.into_iter(), &p, 0., h, 0, 0.5), want);
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn replay_review_sparse_loss_tie_at_opposite_endpoints() {
        use crate::mellin::MellinLogGrid;
        let c = ComplexScalar::new;
        let h = 1. / 256.;
        let mut a = vec![c(0., 0.); 4097];
        a[0] = c(2., 0.);
        a[4096] = c(0., 2f32.powi(-11));
        let g = MellinLogGrid::new(-8., h, a).unwrap();
        let target = MellinLogGrid::new(-8., h, vec![c(0., 0.); 4097]).unwrap();
        let freq = (1..=2048)
            .flat_map(|i| [i as f32 / 16., -(i as f32) / 16.])
            .collect::<Vec<_>>();
        let p = g.plan_vertical_line(0., &freq).unwrap();
        PREPARATIONS.with(|x| x.set(0));
        EXP_BUDGET.with(|v| v.set(768));
        let (loss, grad) = g.l2_loss_grad_plan_match_grid(&p, &target).unwrap();
        EXP_BUDGET.with(|v| v.set(usize::MAX));
        assert_eq!(PREPARATIONS.with(|x| x.get()), 0);
        // Orthogonal endpoints and paired probes cancel the sine
        // terms. The exact mean is h^2 * (1 + 2^-24).
        assert_eq!(loss, h * h);
        assert_eq!(grad.len(), 4097);
        assert_eq!(grad[0].re, h * h);
        assert_eq!(grad[4096].im, h * h * 2f32.powi(-12));
    }

    #[test]
    fn replay_review_certain_first_gradient_does_not_replay_the_adjoint() {
        use crate::mellin::{MellinEvalPlan, MellinLogGrid};
        let c = ComplexScalar::new;
        let h = 1. / 256.;
        let mut a = vec![c(0., 0.); 4097];
        a[2048] = c(1., 0.);
        let mut g = MellinLogGrid::new(-8., h, a.clone()).unwrap();
        let target = MellinLogGrid::new(-8., h, vec![c(0., 0.); 4097]).unwrap();
        let mut points = vec![c(-16., 0.)];
        points.extend((1..4096).map(|k| c(0., k as f32 / 16.)));
        let p = MellinEvalPlan::many(-8., h, &points).unwrap();
        PREPARATIONS.with(|x| x.set(0));
        EXP_BUDGET.with(|v| v.set(768));
        let result = g.train_step_l2_plan_match_grid(&p, &target, 1.);
        EXP_BUDGET.with(|v| v.set(usize::MAX));
        assert_eq!(PREPARATIONS.with(|x| x.get()), 0);
        // The loss is h^2 but the first real component exceeds
        // (exp(128) - 4095) / 2^28, beyond binary32.
        assert!(matches!(result, Err(MellinError::NonFiniteOutput {
            quantity: "Mellin training gradient",
            index: 0,
            re,
            ..
        }) if re == Scalar::INFINITY));
        assert_eq!(g.samples(), a);
    }

    #[test]
    fn replay_review_sparse_loss_needs_both_symmetries() {
        let c = ComplexScalar::new;
        let z = [c(0., 0.); 9];
        let mut a = z;
        a[0] = c(2., 0.);
        let w = [0.5; 9];
        let d = 2f64.powi(-12);
        let plus = c(0., 1.);
        let minus = c(0., -1.);
        let diag = 1. + d * d;
        for (u, points, extra) in [
            (c(0., 1.), [plus, minus, plus], -2. * d * 2f64.sin() / 3.),
            (
                c(1., 0.),
                [plus, minus, c(0., 0.)],
                2. * d * (2. * 2f64.cos() + 1.) / 3.,
            ),
        ] {
            a[8] = u * (2. * d) as f32;
            let (loss, _) = training_loss((&a, &w), (&z, &w), &points, (0., 0.25)).unwrap();
            assert_eq!(loss, ((diag + extra) / 16.) as f32);
            assert_ne!(loss, (diag / 16.) as f32);
        }
    }

    #[test]
    fn replay_review_sparse_loss_precedes_the_first_invalid_column() {
        use crate::mellin::{MellinEvalPlan, MellinLogGrid};
        let c = ComplexScalar::new;
        let h = 1. / 16.;
        let target = MellinLogGrid::new(-8., h, vec![c(0., 0.); 257]).unwrap();
        let p = MellinEvalPlan::many(-8., h, &[c(0., 0.5), c(16., 0.)]).unwrap();
        // The growing imaginary column crosses f32::MAX between
        // exp(94)/256 and exp(95)/256. A larger impulse invalidates
        // the mean loss first, irrespective of gradient overflow.
        for v in [1., 2f32.powi(68)] {
            let mut a = vec![c(0., 0.); 257];
            a[128] = c(0., v);
            let mut g = MellinLogGrid::new(-8., h, a.clone()).unwrap();
            let error = g
                .train_step_l2_plan_match_grid(&p, &target, 1.)
                .unwrap_err();
            if v == 1. {
                assert!(
                    matches!(
                        error,
                        MellinError::NonFiniteOutput {
                            quantity: "Mellin training gradient",
                            index: 223,
                            ..
                        }
                    ),
                    "{error:?}"
                );
            } else {
                assert!(
                    matches!(
                        error,
                        MellinError::NonFiniteScalarOutput {
                            quantity: "Mellin training squared error",
                            index: 0,
                            ..
                        }
                    ),
                    "{error:?}"
                );
            }
            assert_eq!(g.samples(), a);
        }
    }

    #[test]
    fn replay_review_fourier_lags_detect_dense_and_sparse_complements() {
        let (mut x, mut y) = (vec![1_i32], vec![1_i32]);
        for level in 1..=8 {
            let mut next = x.clone();
            next.extend_from_slice(&y);
            x.extend(y.into_iter().map(|b| -b));
            y = std::mem::replace(&mut x, next);
            // The two polynomials have a constant combined energy.
            // Scaling and inserting zeroes leave that identity intact.
            let scale = Int::from(3) << 304usize;
            for step in [1, 3] {
                let mut terms: Vec<_> = x
                    .iter()
                    .zip(&y)
                    .enumerate()
                    .map(|(i, (&a, &b))| (i * step, Wide::new(&scale * a, &scale * b)))
                    .collect();
                let flat = |v: &[(usize, Wide)]| {
                    zero_cosine_lags(v, &v.iter().map(|(_, z)| norm2(z)).sum()).unwrap()
                };
                assert!(flat(&terms), "level={level} step={step}");
                terms[x.len() / 2].1.re += 1;
                assert!(!flat(&terms), "level={level} step={step}");
            }
        }
    }

    #[test]
    fn deflated_norm_matches_the_direct_square_above_every_cut() {
        let c = [(1, 7), (0, 0), (-3, 5), (11, 0), (0, -2), (6, -7)];
        let bits = 64;
        let degree = c.len() - 1;
        for shift in [1, 2, 4] {
            let tick = Block {
                value: Wide::new(Int::from(1) << bits, Int::default()),
                power: Int::from(-shift),
            };
            for d in 1..=2 * degree {
                let mut expected = Int::default();
                for (i, &(a, b)) in c.iter().enumerate() {
                    for (j, &(x, y)) in c.iter().enumerate() {
                        if i + j > d {
                            expected +=
                                Int::from(a * x + b * y) << (bits - shift as usize * (i + j - d));
                        }
                    }
                }
                let actual = square_remainder(degree, d, &tick, bits, |i| {
                    Wide::new(Int::from(c[i].0), Int::from(c[i].1))
                });
                assert_eq!(actual, expected);
            }
        }
    }

    fn alternating() -> (Vec<ComplexScalar>, ComplexScalar, Scalar, Scalar) {
        let c = |x| ComplexScalar::new(x, 0.);
        let start = 65536.;
        let step = 1. / start;
        // At the active edge the sum is (1 + q^65537)/(1 + q),
        // q=exp(-128*step). No individual term dominates, but the
        // result before exponentiation is greater than 1/2.
        (
            (0..65537)
                .map(|k| c(if k % 2 == 0 { 1. } else { -1. }))
                .collect(),
            c(128.),
            start,
            step,
        )
    }

    #[test]
    fn replay_cold_alternating_series_avoids_origin_size_workspace() {
        let (a, s, start, step) = alternating();
        EXP_BUDGET.with(|v| v.set(65536));
        let result = physical::<false>(&a, None, s, start, step);
        EXP_BUDGET.with(|v| v.set(usize::MAX));
        assert!(result.is_none_or(|(v, _)| !v.re.is_finite()));
    }

    #[test]
    fn replay_cold_alternating_loss_avoids_origin_size_workspace() {
        let (a, s, start, step) = alternating();
        let zero = vec![ComplexScalar::default(); a.len()];
        let w = vec![1.; a.len()];
        EXP_BUDGET.with(|v| v.set(65536));
        let result = training(&a, &zero, &w, &w, &[s], start, step);
        EXP_BUDGET.with(|v| v.set(usize::MAX));
        assert!(result.is_ok_and(|(v, _, i)| v == Scalar::INFINITY && i == 0));
    }

    #[test]
    fn replay_cold_long_series_with_a_third_order_zero() {
        let mut a = vec![ComplexScalar::default(); 65537];
        for i in [0, 65533] {
            for (j, v) in [1., -3., 3., -1.].into_iter().enumerate() {
                a[i + j].re = v;
            }
        }
        // (1-z)^3 (1+z^65533), with |1-z| approximately 2^-177.
        EXP_BUDGET.with(|v| v.set(65536));
        let result = physical::<false>(
            &a,
            None,
            ComplexScalar::new(2f32.powi(-77), 0.),
            2f32.powi(100),
            2f32.powi(-100),
        );
        EXP_BUDGET.with(|v| v.set(usize::MAX));
        assert!(result.is_none_or(|(v, _)| !v.re.is_finite()));
    }

    #[test]
    fn replay_review_prefix_mean_order_and_budget() {
        let n = 65;
        let a = vec![ComplexScalar::new(1., 0.); n];
        let b = vec![ComplexScalar::default(); n];
        let w = vec![1.; n];
        let probe = |x| ComplexScalar::new(x, 1. / 16.);
        for (radii, bad, budget) in [
            ([7., 6., 5., 4., 3., 2.], 0, 1),
            ([6., 7., 5., 4., 3., 2.], 0, 2),
            ([1., 6., 7., 5., 4., 3.], 1, 3),
        ] {
            PREPARATIONS.with(|x| x.set(0));
            let (loss, grad, index) =
                training(&a, &b, &w, &w, &radii.map(probe), -8., 0.25).unwrap();
            assert!(loss == Scalar::INFINITY && grad.is_empty());
            assert_eq!(index, bad);
            assert!(PREPARATIONS.with(|x| x.get()) <= budget);
        }
    }

    #[test]
    fn replay_review_prefix_mean_accumulates_before_rejecting() {
        let z = ComplexScalar::default();
        let a = [z, ComplexScalar::new(1.1 * 2f32.powi(64), 0.)];
        let w = [0.5; 2];
        let hi = ComplexScalar::new(1., 0.5);
        let lo = ComplexScalar::new(0., 0.5);
        let run = |p: &[ComplexScalar]| training(&a, &[z; 2], &w, &w, p, 0., 1.).unwrap();
        // One term is too large to narrow, but averaging saves it.
        let (loss, g, _) = run(&[hi, lo, lo, lo]);
        assert!(loss.is_finite() && g.len() == 2);
        // Two terms alone exceed 4 * 2^128.
        PREPARATIONS.with(|x| x.set(0));
        let (loss, g, index) = run(&[hi, hi, lo, lo]);
        assert_eq!((loss, g.len(), index), (Scalar::INFINITY, 0, 0));
        assert_eq!(PREPARATIONS.with(|x| x.get()), 2);
    }

    #[test]
    fn replay_review_normalization_one_term_rejects_the_mean() {
        let n = 4097;
        let a = vec![ComplexScalar::new(1., 0.); n];
        let zero = vec![ComplexScalar::default(); n];
        let mut w = vec![1.; n];
        w[0] = 0.5;
        w[n - 1] = 0.5;
        let mut points = vec![ComplexScalar::new(7., 0.)];
        points.extend((1..4096).map(|k| ComplexScalar::new(0., k as Scalar / 16.)));
        // At the first point alone the positive endpoint gives
        // mean loss >= exp(112) / 2^30 > 2^128.
        EXP_BUDGET.with(|v| v.set(0));
        PREPARATIONS.with(|x| x.set(0));
        let result = training(&a, &zero, &w, &w, &points, -8., 1. / 256.);
        EXP_BUDGET.with(|v| v.set(usize::MAX));
        assert!(result.is_ok_and(|(v, _, i)| v == Scalar::INFINITY && i == 0));
        assert_eq!(PREPARATIONS.with(|x| x.get()), 0);
    }

    #[test]
    fn replay_review_rejected_prefix_fourier_cost() {
        let n = 4097;
        let a = vec![ComplexScalar::new(1., 0.); n];
        let zero = vec![ComplexScalar::default(); n];
        let w = vec![1.; n];
        let mut points: Vec<_> = (1..4096)
            .map(|k| ComplexScalar::new(0., k as Scalar / 16.))
            .collect();
        points.push(ComplexScalar::new(-512., 0.));
        EXP_BUDGET.with(|v| v.set(2048));
        PREPARATIONS.with(|x| x.set(0));
        let result = training(&a, &zero, &w, &w, &points, -8., 1. / 256.);
        EXP_BUDGET.with(|v| v.set(usize::MAX));
        assert!(result.is_ok_and(|(v, _, i)| v == Scalar::INFINITY && i == 4095));
        assert_eq!(PREPARATIONS.with(|x| x.get()), 0);
    }

    #[test]
    fn replay_review_rejected_prefix_prior_loss_overflows() {
        let n = 4097;
        let mut a = vec![ComplexScalar::new(1., 0.); n];
        a[0].re = 2_f32.powi(80);
        let zero = vec![ComplexScalar::default(); n];
        let w = vec![1.; n];
        let points = [ComplexScalar::new(0., 0.125), ComplexScalar::new(-512., 0.)];
        EXP_BUDGET.with(|v| v.set(2048));
        let result = training(&a, &zero, &w, &w, &points, -8., 1. / 256.);
        EXP_BUDGET.with(|v| v.set(usize::MAX));
        assert!(result.is_ok_and(|(v, _, i)| v == Scalar::INFINITY && i == 0));
    }

    #[test]
    fn replay_cold_complex_tick_does_not_scale_precision_with_length() {
        let mut sample = vec![ComplexScalar::new(1., 0.); 65537];
        sample[0].re = 0.5;
        sample[65536].re = 0.5;
        EXP_BUDGET.with(|v| v.set(65536));
        let result = physical::<true>(&sample, None, ComplexScalar::new(2., 1.), 0., 1.);
        EXP_BUDGET.with(|v| v.set(usize::MAX));
        // At the last tick the modulus is at least 0.5 - 1/(exp(2)-1).
        assert!(result.is_none_or(|(v, _)| !v.re.is_finite() || !v.im.is_finite()));
    }

    #[test]
    fn replay_cold_large_positive_sum_short_circuits() {
        let sample = vec![ComplexScalar::new(1., 0.); 65537];
        let s = ComplexScalar::new(256., 0.);
        // Catch regressions before trying a 33-million-bit exponential.
        EXP_BUDGET.with(|v| v.set(65536));
        let result = physical::<true>(&sample, None, s, 0., 1.);
        EXP_BUDGET.with(|v| v.set(usize::MAX));
        assert!(result.is_none_or(|(v, _)| !v.re.is_finite()));
    }

    #[test]
    fn replay_mellin_only_one_residual_per_point() {
        let z = ComplexScalar::default();
        for (n, p) in [(TILE + 1, 257), (TILE + 1, TILE + 2)] {
            let mut a = vec![z; n];
            a[n - 1] = ComplexScalar::new(1., 0.);
            PREPARATIONS.with(|x| x.set(0));
            let (loss, grad, _) = training(
                &a,
                &vec![z; n],
                &vec![1.; n],
                &vec![1.; n],
                &vec![z; p],
                0.,
                1.,
            )
            .unwrap();
            assert_eq!(loss, 1.);
            assert!(grad.iter().all(|&x| x == ComplexScalar::new(2., 0.)));
            assert_eq!(PREPARATIONS.with(|x| x.get()), p);
        }
    }

    #[test]
    fn replay_cold_unit_phase_crosses_tile_and_zero_weights() {
        let n = 2 * TILE + 7;
        let z = ComplexScalar::default();
        let k = TILE + 2;
        let mut a = vec![z; n];
        let mut w = vec![1.; n];
        for i in [3, TILE - 1, k + 1] {
            w[i] = 0.;
        }
        a[k] = ComplexScalar::new(1., -2.);
        let phases = [-1., 1.].map(|x| ComplexScalar::new(0., x));
        let (loss, g, _) = training(&a, &vec![z; n], &w, &w, &phases, -9., 1.).unwrap();
        assert_eq!(loss, 5.);
        for (i, &v) in g.iter().enumerate() {
            let t = 2. * (i.abs_diff(k) as f64).cos() as Scalar * w[i];
            assert_eq!(v, ComplexScalar::new(t, -2. * t));
        }
    }

    #[test]
    fn centered_training_streams_both_axes() {
        let zero = ComplexScalar::default();
        let n = 2 * TILE + 3;
        let mut a = vec![zero; n];
        let b = vec![zero; n];
        a[TILE] = ComplexScalar::new(-1., 2.);
        let w = vec![1.; n];
        let points = vec![zero; 257];
        let (loss, grad, _) = training(&a, &b, &w, &w, &points, -1., 0.5).unwrap();
        assert_eq!(loss, 1.25);
        assert_eq!(grad.len(), n);
        assert!(grad.iter().all(|&x| x == ComplexScalar::new(-0.5, 1.)));
    }

    #[test]
    fn centered_training_large_negative_exponents_do_not_build_a_wide_basis() {
        let zero = ComplexScalar::default();
        let n = (1 << 22) + 1;
        let mut a = vec![zero; n];
        a[0] = ComplexScalar::new(1., 0.);
        let b = vec![zero; n];
        let w = vec![1.; n];
        let (loss, grad, _) = training(
            &a,
            &b,
            &w,
            &w,
            &[ComplexScalar::new(1., 0.)],
            -4096.,
            1. / 512.,
        )
        .unwrap();
        assert_eq!(loss, 0.);
        assert_eq!(grad.len(), n);
        // exp(-4096) underflows, but at the opposite edge the
        // adjoint restores it exactly. Check every tile independently.
        assert_eq!(grad[n - 1], ComplexScalar::new(2f32.powi(-17), 0.));
        for (k, x) in grad.into_iter().enumerate() {
            let exponent = -((n - 1 - k) as f64) / 512.;
            let expected = (exponent.exp() * 2f64.powi(-17)) as f32;
            assert_eq!(x, ComplexScalar::new(expected, 0.), "column {k}");
        }
    }
}
