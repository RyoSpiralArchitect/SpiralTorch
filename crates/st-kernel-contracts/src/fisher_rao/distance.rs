// SPDX-License-Identifier: AGPL-3.0-or-later
use super::{chart_squared_distance, FisherRaoError, Sum};

// Equal softmax rows differ by one constant. A rounded difference
// cheaply rejects mismatches but cannot prove equality: a larger pivot
// can absorb a small signal. Use the original four f32 terms to decide.
pub(super) fn same_chart(x: &[f32], y: &[f32]) -> bool {
    debug_assert!(!x.is_empty() && x.len() == y.len());
    if x[0] == y[0] {
        return x == y;
    }
    let shift = f64::from(x[0]) - f64::from(y[0]);
    let mut scratch = Sum::default();
    (1..x.len()).all(|i| {
        f64::from(x[i]) - f64::from(y[i]) == shift
            && relative_logit_into(x, y, 0, i, &mut scratch) == 0.
    })
}

pub(super) fn masked(peak: f64, logit: f32) -> bool {
    let cutoff = f64::from(super::close_chart::ROOT_GAP);
    let value = f64::from(logit);
    let gap = peak - value;
    if gap != cutoff {
        return gap > cutoff;
    }
    // At the cutoff retain the low part of the subtraction (FastTwoSum).
    if peak.abs() >= value.abs() {
        -value > gap - peak
    } else {
        peak > gap + value
    }
}

// Only coordinate projections vanish on disjoint support. The distance,
// and hence the sensitivity to an upstream gain, can still be maximal.
pub(super) fn disjoint(x: &[f32], y: &[f32]) -> bool {
    let peak = |row: &[f32]| f64::from(row.iter().copied().fold(f32::NEG_INFINITY, f32::max));
    let (a, b) = (peak(x), peak(y));
    x.iter().zip(y).all(|(&u, &v)| masked(a, u) || masked(b, v))
}

// The replay kernel assigns exactly zero mass beyond its fixed support.
// A common logit shift need only hold on the surviving columns.
pub(super) fn same_retained_chart(x: &[f32], y: &[f32]) -> bool {
    if same_chart(x, y) {
        return true;
    }
    let pivot = (0..x.len()).fold(0, |p, i| if x[i] > x[p] { i } else { p });
    let a = f64::from(x[pivot]);
    let b = f64::from(y.iter().copied().fold(f32::NEG_INFINITY, f32::max));
    if f64::from(y[pivot]) != b {
        return false;
    }
    let mut scratch = Sum::default();
    (0..x.len()).all(|i| {
        let (u, v) = (a - f64::from(x[i]), b - f64::from(y[i]));
        (masked(a, x[i]) && masked(b, y[i]))
            || (u == v && relative_logit_into(x, y, pivot, i, &mut scratch) == 0.)
    })
}

pub(super) fn relative_logit_into(
    x: &[f32],
    y: &[f32],
    pivot: usize,
    i: usize,
    delta: &mut Sum,
) -> f64 {
    delta.clear();
    // Do not round (x_i-x_p) and (y_i-y_p) separately: either can erase a
    // subnormal perturbation next to an otherwise identical large pivot.
    for value in [x[i], -x[pivot], -y[i], y[pivot]] {
        delta.add(f64::from(value));
    }
    delta.rounded_total()
}

/// Unsquared Fisher-Rao distance between softmax rows. In particular this
/// can remain representable when the squared distance used for training is
/// zero in f64. Zero is not evidence that the underlying logits are equal.
pub fn chart_distance(x: &[f32], y: &[f32]) -> Result<f64, FisherRaoError> {
    if x.len() != y.len() || x.len() < 2 {
        return Err(FisherRaoError::Shape);
    }
    if x.iter().chain(y).any(|v| !v.is_finite()) {
        return Err(FisherRaoError::NonFinite);
    }
    if same_chart(x, y) {
        return Ok(0.);
    }
    if let Some(distance) = common_distance(x, y) {
        return Ok(distance);
    }
    Ok(chart_squared_distance(x, y)?
        .sqrt()
        .min(std::f64::consts::PI))
}

pub(super) fn common_pivot(x: &[f32], y: &[f32]) -> Option<usize> {
    // A common reference keeps both sets of unnormalized masses bounded
    // by e. If none exists, the two modes disagree by at least one logit;
    // a vanishing chord is not possible for addressable slices.
    let max = |z: &[f32]| f64::from(z.iter().copied().fold(f32::NEG_INFINITY, f32::max));
    let (a, b) = (max(x), max(y));
    // Prefer a shared mode even when a perturbed class appears first.
    // The resulting pivot stays fixed when a wide background is reordered.
    (0..x.len())
        .find(|&i| f64::from(x[i]) == a && f64::from(y[i]) == b)
        .or_else(|| (0..x.len()).find(|&i| a - f64::from(x[i]) <= 1. && b - f64::from(y[i]) <= 1.))
}

// Rescale by powers of two before squaring. A direct sum of the
// already-scaled squares could overflow; a running hypot can round
// away every individual contribution in a long, light tail.
#[derive(Default)]
struct ScaledNorm {
    unit: f64,
    squares: super::Acc,
}

impl ScaledNorm {
    fn add(&mut self, value: f64) {
        let v = value.abs();
        if v == 0. {
            return;
        }
        let unit = f64::from_bits(v.to_bits() & (0x7ff_u64 << 52)).max(f64::MIN_POSITIVE);
        if unit > self.unit {
            let ratio = self.unit / unit;
            // Keep the correction in the same units as the running sum.
            self.squares.sum = (self.squares.sum * ratio) * ratio;
            self.squares.tail = (self.squares.tail * ratio) * ratio;
            self.squares.magnitude = (self.squares.magnitude * ratio) * ratio;
            self.unit = unit;
        }
        let part = v / self.unit;
        self.squares.add(part * part);
    }

    fn norm(&self) -> f64 {
        self.unit * self.squares.total().sqrt()
    }
}

pub(super) fn common_distance(x: &[f32], y: &[f32]) -> Option<f64> {
    let p = common_pivot(x, y)?;
    // Reuse the expansion storage across the vocabulary.
    let mut scratch = Sum::default();
    let mut relative = |i| relative_logit_into(x, y, p, i, &mut scratch);
    let coordinate = |z: &[f32], i: usize| f64::from(z[i]) - f64::from(z[p]);
    let (mut sx, mut sy, mut change) = (Sum::default(), Sum::default(), Sum::default());
    for i in 0..x.len() {
        let u = coordinate(x, i).exp();
        let v = coordinate(y, i).exp();
        sx.add(u);
        sy.add(v);
        // Accumulate Zx-Zy directly, never by subtracting rounded sums.
        // expm1 sees only nonpositive arguments, even for an outlying ID.
        let d = relative(i);
        change.product(if d >= 0. { -u } else { v }, (-d.abs()).exp_m1());
    }
    let (sx, sy, change) = (sx.total(), sy.total(), change.total());
    let log_ratio = if change >= 0. {
        (change / sy).ln_1p()
    } else {
        -(-change / sx).ln_1p()
    };
    let (lx, ly) = (sx.ln(), sy.ln());
    let scale = 2f64.powi(512);
    let mut norm = ScaledNorm::default();
    for i in 0..x.len() {
        let delta = relative(i) - log_ratio;
        // |sqrt(P)-sqrt(Q)| = sqrt(max(P,Q)) * (1-exp(-|log(P/Q)|/2)).
        // Split the exponent to scale BEFORE rounding the root to zero.
        let peak = (coordinate(x, i) - lx).max(coordinate(y, i) - ly);
        let half = (0.25 * peak).exp();
        let scaled_root = (scale * half) * half;
        norm.add(scaled_root * (-0.5 * delta.abs()).exp_m1());
    }
    let norm = norm.norm();
    let chord = norm / scale;
    // At this scale the cubic correction is below an ulp. Unscale
    // only once, after doubling, to preserve a subnormal distance.
    Some(if chord < 1e-8 {
        (2. * norm) / scale
    } else {
        (4. * (0.5 * chord.min(std::f64::consts::SQRT_2)).asin()).min(std::f64::consts::PI)
    })
}
