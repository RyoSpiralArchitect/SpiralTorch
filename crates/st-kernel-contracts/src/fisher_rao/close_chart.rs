// SPDX-License-Identifier: AGPL-3.0-or-later
//! Pull back the root chord through both softmax maps in linear time.
use super::Sum;
use num_bigint::BigInt;
use num_traits::{FromPrimitive, ToPrimitive, Zero};

// Use the same absolute-mass scale in the pair and row reductions.
pub(super) const CANCELLATION: f64 = 1e-5;

// The subsequent pair reduction must see cancellation inside the
// projection, not just the magnitude of the rounded projection itself.
pub(super) struct Projection {
    pub value: f64,
    pub magnitude: f64,
}

impl Projection {
    fn scaled(self, factor: f64) -> Self {
        Self {
            value: self.value * factor,
            magnitude: self.magnitude * factor,
        }
    }

    fn resolved(value: f64, nonzero: bool) -> Self {
        Self {
            value,
            magnitude: if nonzero {
                value.abs().max(f64::MIN_POSITIVE)
            } else {
                0.
            },
        }
    }
}

// Lift before multiplying tiny roots or overlap and undo after reducing
// all endpoint cotangents. The score budget bounds the number of terms
// in this reduction even when time and the head count are both large.
const LIFT: f64 = f64::from_bits((1023 + 512) << 52);
pub(super) const UNLIFT: f64 = 1. / LIFT;

// Each output coordinate has the same outer root for all incident pairs.
// Lift that factor separately for small roots. Its product stays <= 1,
// so neither maximal head scales nor long causal reductions gain range.
fn outer(root: f64) -> f64 {
    const EXTRA: f64 = f64::from_bits((1023 + 384) << 52);
    if root < 1. / EXTRA {
        EXTRA
    } else {
        1.
    }
}

pub(super) fn unlift(root: f64) -> f64 {
    UNLIFT / outer(root)
}

#[cfg(test)]
pub(super) fn visit(
    x: &[f32],
    y: &[f32],
    a: &[f64],
    b: &[f64],
    mut emit: impl FnMut(usize, Projection, Projection),
) -> bool {
    visit_lifted(x, y, a, b, |i, p, q| {
        emit(i, p.scaled(unlift(a[i])), q.scaled(unlift(b[i])))
    })
}

// A remote but visible column need not force every pair through the
// fixed-point fallback. Use ONE extra exponent for both endpoints and
// every incident pair, never a pair-dependent proxy. This keeps signs
// and cancellation comparable all the way through the row reduction.
const SMALL_ROOT: f64 = f64::from_bits((1023 - 944) << 52);
const EXTRA_BITS: usize = 550;

pub(super) fn projection_roots<'a>(
    logits: &[f32],
    roots: &'a [f64],
    cols: usize,
    seed: &[f32],
) -> Result<(std::borrow::Cow<'a, [f64]>, Vec<bool>), super::FisherRaoError> {
    let ordinary = (std::borrow::Cow::Borrowed(roots), Vec::new());
    if !roots.iter().any(|&v| v < SMALL_ROOT) {
        return Ok(ordinary);
    }
    // Only endpoints of seeded causal pairs participate. Otherwise
    // adding an unused, ordinary row could disable a lift across a
    // whole remote column and force *all* pairs through fixed point.
    let time = roots.len() / cols;
    let mut active = Vec::new();
    active
        .try_reserve_exact(time)
        .map_err(|_| super::FisherRaoError::Overflow)?;
    active.resize(time, false);
    for (index, row) in seed.chunks_exact(time).enumerate() {
        let q = index % time;
        for (k, &s) in row[..q].iter().enumerate() {
            if s != 0. {
                active[q] = true;
                active[k] = true;
            }
        }
    }
    if !active.iter().any(|&v| v) {
        return Ok(ordinary);
    }
    let mut raised = Vec::new();
    raised
        .try_reserve_exact(cols)
        .map_err(|_| super::FisherRaoError::Overflow)?;
    raised.resize(cols, true);
    for (row, &used) in roots.chunks_exact(cols).zip(&active) {
        if !used {
            continue;
        }
        for (flag, &v) in raised.iter_mut().zip(row) {
            *flag &= v < SMALL_ROOT;
        }
    }
    if !raised.iter().any(|&v| v) {
        return Ok(ordinary);
    }
    let mut scaled = Vec::new();
    for (t, (row, r)) in logits
        .chunks_exact(cols)
        .zip(roots.chunks_exact(cols))
        .enumerate()
    {
        if !active[t] {
            continue;
        }
        let peak = f64::from(row.iter().copied().fold(f32::NEG_INFINITY, f32::max));
        // The peak root is 1/norm. Form the square from two halves:
        // exp(-1024)/sqrt(u32::MAX) * 2^550 is above 2^-944, while
        // even the largest raised root stays below 2^-394.
        let inv_norm = r.iter().copied().fold(0., f64::max);
        for (i, &flag) in raised.iter().enumerate() {
            if !flag || super::distance::masked(peak, row[i]) {
                continue;
            }
            if scaled.is_empty() {
                // In particular, ordinary padding masks never copy the batch.
                scaled
                    .try_reserve_exact(roots.len())
                    .map_err(|_| super::FisherRaoError::Overflow)?;
                scaled.extend_from_slice(roots);
            }
            let half = ((f64::from(row[i]) - peak) * 0.25).exp()
                * f64::from_bits((1023 + (EXTRA_BITS / 2) as u64) << 52);
            scaled[t * cols + i] = half * half * inv_norm;
        }
    }
    if scaled.is_empty() {
        return Ok(ordinary);
    }
    // Even *without* undoing 2^(2*550), the two-root product is
    // < 2^-788. Gains and seeds contribute < 2^256, and the number
    // of terms is bounded by u32. Only a signed zero can reach f32.
    // Keep the usual outer scale (including in retained replay).
    Ok((std::borrow::Cow::Owned(scaled), raised))
}

#[cfg(test)]
pub(super) fn visit_lifted(
    x: &[f32],
    y: &[f32],
    a: &[f64],
    b: &[f64],
    emit: impl FnMut(usize, Projection, Projection),
) -> bool {
    visit_scaled(x, y, a, b, &[], emit)
}

/// Return dt/dx_i = p_i * sum(sqrt(p q)) - sqrt(p_i q_i) in lifted
/// coordinate units, and likewise for y. Use unlift(root) at output.
/// Do not subtract roots before projecting: near disjoint support that
/// subtraction can discard the *entire* signal. Recompute ill-conditioned
/// differences with fixed precision, not by recentering at every class.
pub(super) fn visit_scaled(
    x: &[f32],
    y: &[f32],
    a: &[f64],
    b: &[f64],
    raised: &[bool],
    mut emit: impl FnMut(usize, Projection, Projection),
) -> bool {
    let refine = |send: &mut dyn FnMut(usize, Projection, Projection)| {
        // A zero dot product alone is not proof: visible shared tails may
        // underflow. Only the exact support mask can annihilate both
        // projections. The distance (and hence the gain gradient) remains.
        if super::distance::disjoint(x, y) {
            for i in 0..x.len() {
                send(
                    i,
                    Projection::resolved(0., false),
                    Projection::resolved(0., false),
                );
            }
            return false;
        }
        precise_lifted(x, y, raised, |i, p, q| {
            send(i, p.scaled(outer(a[i])), q.scaled(outer(b[i])))
        });
        true
    };
    // Reserve headroom for the product of two small lifted roots.
    // Gaps beyond the fixed root cutoff are intentional masks.
    let skip = |i| raised.get(i) == Some(&true);
    let lost = |logits: &[f32], roots: &[f64]| {
        if roots.iter().all(|&u| u >= SMALL_ROOT) {
            return false;
        }
        let peak = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        logits
            .iter()
            .zip(roots)
            .any(|(&l, &u)| u < SMALL_ROOT && !super::distance::masked(f64::from(peak), l))
    };
    if lost(x, a) || lost(y, b) {
        return refine(&mut emit);
    }
    // A common dominant class nearly cancels its own contribution.
    // Center directly instead of doing both projection passes.
    let dominant = (0..x.len()).find(|&i| a[i] > 0.9 && b[i] > 0.9);
    if dominant.is_some_and(|p| centered((x, y), a, b, p, raised, None, &mut emit)) {
        return false;
    }
    let (mut aa, mut ab, mut bb) = (Sum::default(), Sum::default(), Sum::default());
    for (i, (&u, &v)) in a.iter().zip(b).enumerate() {
        // Use the physical overlap, not the temporary projection scale.
        // Two unscaled roots below SMALL_ROOT have zero f64 product.
        if skip(i) {
            continue;
        }
        aa.product(u, u);
        ab.product(u, v);
        bb.product(v, v);
    }
    // At separated peaks a shared tail can be the entire overlap.
    // Once its square underflows, lifting the final determinant is too late.
    if ab.total() < f64::MIN_POSITIVE {
        return refine(&mut emit);
    }
    let z = (aa.total() * bb.total()).sqrt();
    // Center before the reduction can request a full fixed-point replay.
    // Leave a margin for the rounded products used only in this screen.
    let origin = Direct { aa, ab, bb, z };
    // Maximize the smaller normalized root, not its ratio to a moving
    // peak. Centering divides by the pivot; keep any reciprocal within
    // the headroom of the lifted products and retain the conditioning test.
    let common = |i: usize| a[i].min(b[i]);
    let best = dominant.or_else(|| {
        (0..a.len())
            .filter(|&i| {
                !origin.stable(a[i], b[i], &origin.aa) || !origin.stable(b[i], a[i], &origin.bb)
            })
            .max_by(|&i, &j| common(i).total_cmp(&common(j)))
    });
    if let Some(i) = best {
        let pivot = (common(i) >= f64::EPSILON)
            .then_some(i)
            .or_else(|| super::distance::common_pivot(x, y))
            // With nested supports a common class can have vanishing
            // probability at just one endpoint. Only center the strong
            // side there; the other must pass the direct screen below.
            .or_else(|| (common(i) > 0. && a[i].max(b[i]) >= f64::EPSILON).then_some(i));
        if pivot.is_some_and(|p| centered((x, y), a, b, p, raised, Some(&origin), &mut emit)) {
            return false;
        }
        return refine(&mut emit);
    }
    let mut tmp = Sum::default();
    for (i, (&u, &v)) in a.iter().zip(b).enumerate() {
        emit(
            i,
            origin.project(u, v, &origin.aa, &mut tmp),
            origin.project(v, u, &origin.bb, &mut tmp),
        );
    }
    false
}

struct Direct {
    aa: Sum,
    ab: Sum,
    bb: Sum,
    z: f64,
}

impl Direct {
    fn stable(&self, u: f64, v: f64, norm: &Sum) -> bool {
        if u == 0. {
            return true;
        }
        let left = (LIFT * u) * (self.ab.total() / norm.total());
        let right = LIFT * v;
        (left - right).abs() > 2. * CANCELLATION * (left + right)
    }

    fn project(&self, u: f64, v: f64, norm: &Sum, tmp: &mut Sum) -> Projection {
        let (lu, lv) = (LIFT * u, LIFT * v);
        let dx = det(tmp, lu, &self.ab, lv, norm);
        let u = u * outer(u);
        // With separated peaks even a lifted, well-conditioned product
        // can vanish. An active endpoint still carries uncertainty:
        // a rounded zero is not proof of zero mass.
        let magnitude = u * (lu * (self.ab.total() / norm.total()) + lv) / self.z;
        Projection {
            value: u * dx / (norm.total() * self.z),
            magnitude: if u > 0. {
                magnitude.max(f64::MIN_POSITIVE)
            } else {
                0.
            },
        }
    }
}

fn det(tmp: &mut Sum, x: f64, u: &Sum, y: f64, v: &Sum) -> f64 {
    tmp.clear();
    tmp.add_scaled(u, x);
    tmp.add_scaled(v, -y);
    tmp.rounded_total()
}

// Eliminate the shared background analytically. With p a common pivot,
// d_i = a_p b_i - b_p a_i, so that
// a_i <a,d> - d_i <a,a> = a_p (a_i <a,b> - b_i <a,a>).
// The analogous second expression has factor -b_p. A single dominant
// category can make the original expression ill-conditioned even though
// the centered one only sums contributions from the changing tail.
fn centered(
    (x, y): (&[f32], &[f32]),
    a: &[f64],
    b: &[f64],
    p: usize,
    raised: &[bool],
    origin: Option<&Direct>,
    emit: &mut impl FnMut(usize, Projection, Projection),
) -> bool {
    if raised.get(p) == Some(&true) {
        return false;
    }
    let (mut da, mut db, mut abs_a, mut abs_b) = (Sum::default(), Sum::default(), 0., 0.);
    let mut tmp = Sum::default();
    let mut deltas = Vec::with_capacity(x.len());
    let direct_a = a[p] < f64::EPSILON;
    let direct_b = b[p] < f64::EPSILON;
    for (i, (&u, &v)) in a.iter().zip(b).enumerate() {
        // Equal logits can straddle the support cutoff when the peaks
        // differ. Only discard the determinant on the same support.
        let d = if x[p] == y[p] && x[i] == y[i] && (u == 0.) == (v == 0.) {
            0.
        } else {
            let l = (LIFT * a[p]) * v;
            let r = (LIFT * b[p]) * u;
            if l.max(r) < f64::MIN_POSITIVE && (u > 0. || v > 0.) {
                return false;
            }
            if (l - r).abs() >= 0.125 * l.max(r) {
                l - r
            } else {
                let t = super::distance::relative_logit_into(x, y, p, i, &mut tmp);
                if t >= 0. {
                    r * (-0.5 * t).exp_m1()
                } else {
                    -l * (0.5 * t).exp_m1()
                }
            }
        };
        if d != 0. {
            // A varying remote tail might be the only moving mass.
            // Never mix its lifted products into a physical moment.
            if raised.get(i) == Some(&true) {
                return false;
            }
            if (!direct_a && u > 0. && (u * d).abs() < f64::MIN_POSITIVE)
                || (!direct_b && v > 0. && (v * d).abs() < f64::MIN_POSITIVE)
            {
                return false;
            }
            if !direct_a {
                da.product(u, d);
                abs_a += (u * d).abs();
            }
            if !direct_b {
                db.product(v, d);
                abs_b += (v * d).abs();
            }
        }
        deltas.push(d);
    }
    // Both rows are already normalized using expanded sums. Screen for
    // amplification of the final f64 normalization and product roundoff
    // before emitting anything; a failed screen needs the raw logits.
    let (da, db) = (da.rounded_total(), db.rounded_total());
    let ill = |v: f64, scale: f64| scale > 0. && v.abs() <= CANCELLATION * scale;
    // A weak overlap can make centering useful for one endpoint but
    // harmful for the other. Screen each independently, before emitting
    // either, so that replay never adds a partial result twice.
    let use_a = |i: usize, d: f64| direct_a || ill(a[i] * da - d, a[i] * abs_a + d.abs());
    let use_b = |i: usize, d: f64| direct_b || ill(b[i] * db - d, b[i] * abs_b + d.abs());
    for (i, &d) in deltas.iter().enumerate() {
        if (use_a(i, d) && !origin.is_some_and(|o| o.stable(a[i], b[i], &o.aa)))
            || (use_b(i, d) && !origin.is_some_and(|o| o.stable(b[i], a[i], &o.bb)))
        {
            return false;
        }
    }
    let sx = if direct_a { 0. } else { a[p].recip() };
    let sy = if direct_b { 0. } else { b[p].recip() };
    for (i, &d) in deltas.iter().enumerate() {
        let (u, v) = (a[i] * outer(a[i]), b[i] * outer(b[i]));
        // An unchanged column (d == 0) may still carry a tiny change
        // through the normalizer. Preserve its uncertainty for replay.
        let mass = |u: f64, root: f64, total: f64| {
            let value = u * (root * total + d.abs());
            // Even two *nonzero* subnormals can coincide before
            // different seeds amplify them. Keep the uncertainty at
            // least normal until the endpoint reduction, as in Direct.
            if u > 0. && (total > 0. || d != 0.) {
                value.max(f64::MIN_POSITIVE)
            } else {
                value
            }
        };
        emit(
            i,
            if let Some(o) = origin.filter(|_| use_a(i, d)) {
                o.project(a[i], b[i], &o.aa, &mut tmp)
            } else {
                Projection {
                    value: u * (a[i] * da - d) * sx,
                    magnitude: mass(u, a[i], abs_a) * sx,
                }
            },
            if let Some(o) = origin.filter(|_| use_b(i, d)) {
                o.project(b[i], a[i], &o.bb, &mut tmp)
            } else {
                Projection {
                    value: v * (d - b[i] * db) * sy,
                    magnitude: mass(v, b[i], abs_b) * sy,
                }
            },
        );
    }
    true
}

// The last admitted root exp(-1024) needs 1478 fractional bits
// before its first one. Keep room for changes of one f32 subnormal
// in the peak and their products, including cancellation across pairs.
// Still bounded: not an exact oracle for arbitrary transcendental ties.
pub(super) const BITS: usize = 2048;
pub(super) const ROOT_GAP: u32 = 2048;

pub(super) fn fixed(x: f32) -> BigInt {
    BigInt::from_f64(f64::from(x) * 2f64.powi(149)).expect("all finite f32 values scale exactly")
        << (BITS - 149)
}

pub(super) fn real(x: &BigInt, fraction_bits: usize) -> f64 {
    // Keep the exponent separate from the leading bits. The unscaled
    // numerator may exceed f64::MAX even when its value is below one.
    let shift = (x.bits() as usize).saturating_sub(160);
    let leading = (x.magnitude() >> shift).to_f64().expect("at most 160 bits");
    let exponent = shift as i32 - fraction_bits as i32;
    let sign = if x.sign() == num_bigint::Sign::Minus {
        -1.
    } else {
        1.
    };
    if exponent < -1280 {
        return sign * 0.;
    }
    sign * leading * 2f64.powi(exponent / 2) * 2f64.powi(exponent - exponent / 2)
}

pub(super) fn root(x: f32, peak: &BigInt) -> BigInt {
    let one = BigInt::from(1u32) << BITS;
    let gap: BigInt = (peak - fixed(x)) >> 1usize;
    if gap.is_zero() {
        return one;
    }
    if gap > (&one * (ROOT_GAP / 2)) {
        return BigInt::zero();
    }
    // exp(-gap / 2^20), where gap / 2^20 <= 2^-10. Each series
    // term shrinks by at least 2^10, so this loop has a fixed bound.
    let small = gap >> 20usize;
    let mut term = one.clone();
    let mut result = one;
    for n in 1u32..=BITS.div_ceil(10) as u32 {
        term = ((term * &small) >> BITS) / n;
        if term.is_zero() {
            break;
        }
        if n % 2 == 1 {
            result -= &term;
        } else {
            result += &term;
        }
    }
    for _ in 0..20 {
        result = (&result * &result) >> BITS;
    }
    result
}

// Return products with 2 * BITS fractional bits. Recompute rather
// than keep three arbitrary-precision arrays. Reuse
// adjacent equal pairs (e.g. the shared background of a sparse edit).
#[cfg(test)]
thread_local! {
    pub(super) static MASS_VISITS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}
pub(super) fn masses<'a>(x: &'a [f32], y: &'a [f32]) -> impl Iterator<Item = [BigInt; 3]> + 'a {
    let peak = |z: &[f32]| fixed(z.iter().copied().fold(f32::NEG_INFINITY, f32::max));
    let (a, b) = (peak(x), peak(y));
    let mut last = None;
    let mut row = [BigInt::zero(), BigInt::zero(), BigInt::zero()];
    x.iter().copied().zip(y.iter().copied()).map(move |(u, v)| {
        #[cfg(test)]
        MASS_VISITS.with(|calls| calls.set(calls.get() + 1));
        if last != Some((u, v)) {
            let (r, s) = (root(u, &a), root(v, &b));
            row = [&r * &r, &r * &s, &s * &s];
            last = Some((u, v));
        }
        row.clone()
    })
}

fn totals(rows: impl Iterator<Item = [BigInt; 3]>) -> [BigInt; 3] {
    let (mut aa, mut ab, mut bb) = (BigInt::zero(), BigInt::zero(), BigInt::zero());
    for [p, c, q] in rows {
        aa += p;
        ab += c;
        bb += q;
    }
    [aa, ab, bb]
}

pub(super) fn moments(x: &[f32], y: &[f32]) -> [BigInt; 3] {
    totals(masses(x, y))
}

#[cfg(test)]
pub(super) fn precise(x: &[f32], y: &[f32], mut emit: impl FnMut(usize, Projection, Projection)) {
    precise_lifted(x, y, &[], |i, u, v| {
        emit(i, u.scaled(UNLIFT), v.scaled(UNLIFT))
    })
}

fn precise_lifted(
    x: &[f32],
    y: &[f32],
    raised: &[bool],
    mut emit: impl FnMut(usize, Projection, Projection),
) {
    // A close pair can force this path for an unrelated distant class.
    // Keep both roots' bits through the determinant, then lift exactly
    // like the ordinary path, before applying the upstream cotangent.
    let [aa, ab, bb] = moments(x, y);
    let (a, b) = (real(&aa, 2 * BITS), real(&bb, 2 * BITS));
    let norm = (a * b).sqrt();
    let (cx, cy) = (1. / (a * norm), 1. / (b * norm));
    let cov = |p: &BigInt, c: &BigInt, s: &BigInt, factor: f64, shift: usize| {
        let n = p * &ab - c * s;
        Projection::resolved(real(&n, 4 * BITS - 512 - shift) * factor, !n.is_zero())
    };
    for (i, [p, c, q]) in masses(x, y).enumerate() {
        // A row can receive both ordinary and refined projections.
        let shift = if raised.get(i) == Some(&true) {
            2 * EXTRA_BITS
        } else {
            0
        };
        emit(i, cov(&p, &c, &aa, cx, shift), cov(&q, &c, &bb, cy, shift));
    }
}
