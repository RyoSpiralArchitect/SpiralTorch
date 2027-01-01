// SPDX-License-Identifier: AGPL-3.0-or-later
// © 2025 Ryo ∴ SpiralArchitect (kishkavsesvit@icloud.com)
// Part of SpiralTorch — Licensed under AGPL-3.0-or-later.
// Unauthorized derivative works or closed redistribution prohibited under AGPL §13.

//! Finite-sample rotation numbers shared by the PSI monolith and the
//! threaded synchroniser. Only the phase used by the map is periodic.
//!
//! Keep the sampler, regression predictor and finite orbit on the pinned
//! libm functions. A one-bit change in a host sine can change the winning
//! ratio even when the fitted coupling is held fixed.

use std::f64::consts::TAU;

/// One observation of the sine circle map, before grouping heatmap peaks.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CircleRotation {
    /// Mean signed displacement in turns per iteration, including whole turns.
    pub mean_turns: f64,
    /// Mean modulo one. Reduce before rounding the full turn count, so
    /// a large integer offset cannot erase a fractional rotation.
    pub rotation: f64,
    pub ratio_p: i32,
    pub ratio_q: i32,
    /// Absolute distance of the reduced mean to the nearest fraction.
    pub error: f64,
    /// Rational fit score, not a confidence level or proof of locking.
    pub strength: f64,
}

// Choose the nearest zero in turns before multiplying by tau.
// The two subtractions are exact by Sterbenz's lemma. Near an
// integer a direct evaluation of sin(tau * (1-d)) can reverse the
// displacement even when d is larger than sqrt(epsilon).
fn sin_turns(phase: f64, tail: f64) -> f64 {
    sin_reduced(reduce_turns(phase, tail))
}

fn reduce_turns(phase: f64, tail: f64) -> f64 {
    let centered = phase - phase.round();
    // Reduce the high part first. Adding the residual at a wrapped
    // value close to one would lose it a second time.
    if centered.abs() > 0.25 {
        (0.5f64.copysign(centered) - centered) - tail
    } else {
        centered + tail
    }
}

fn sin_reduced(reduced: f64) -> f64 {
    if reduced.abs() == 0.25 {
        reduced.signum()
    } else {
        libm::sin(TAU * reduced)
    }
}

fn two_sum(a: f64, b: f64) -> (f64, f64) {
    let hi = a + b;
    let offset = hi - a;
    (hi, (a - (hi - offset)) + (b - offset))
}

// Sum the exact binary64 displacements, not rounded differences of
// two nearly opposite turns. Eight adjacent exponents fit in one bin:
// 53 significand bits + 7 shifts + 64 count bits + 1 for subtraction.
// No heap allocation is needed in the orbit loop.
#[derive(Debug)]
struct LiftSum([i128; 256]);

impl LiftSum {
    fn add(&mut self, value: f64, count: i128) {
        let (mantissa, exponent, sign) = num_traits::Float::integer_decode(value);
        let offset = (exponent + 1075) as usize;
        self.0[offset / 8] += (i128::from(mantissa) * count * i128::from(sign)) << (offset % 8);
    }

    fn mean(self, samples: usize) -> Option<(f64, f64)> {
        use num_bigint::{BigInt, Sign};
        use num_rational::BigRational;
        use num_traits::ToPrimitive;

        // The divisor represents one full turn per sample. Keep the
        // Euclidean remainder exact until it lies in [0, 1); rounding a
        // negative fraction first can lose the bit that breaks a tie.
        let mut total = BigInt::default();
        for (i, bin) in self.0.into_iter().enumerate() {
            if bin != 0 {
                total += BigInt::from(bin) << (8 * i);
            }
        }
        let divisor = BigInt::from(samples) << 1075usize;
        let mut rem = &total % &divisor;
        if rem.sign() == Sign::Minus {
            rem += &divisor;
        }
        let mean = BigRational::new_raw(total, divisor.clone()).to_f64()?;
        let fraction = BigRational::new_raw(rem, divisor).to_f64()?;
        Some((mean, if fraction == 1. { 0. } else { fraction }))
    }
}

/// Start at phase zero. Take `burn_in` unmeasured steps and then `samples`
/// steps of F(x) = x + omega - kappa sin(2 pi x)/(2 pi). A negative step
/// is negative on the lift, even if its phase representative is positive.
///
/// The nearest fraction is chosen on [0, 1], including both endpoints.
/// As in the original sweep, a zero denominator budget requests integers
/// and ties between denominators prefer the smaller denominator. No
/// measurement is returned for empty samples, non-finite arithmetic or
/// a denominator budget outside the range of the monolith's i32 ratios.
pub fn measure_rotation(
    omega: f64,
    kappa: f64,
    burn_in: usize,
    samples: usize,
    qmax: usize,
) -> Option<CircleRotation> {
    let qmax = i32::try_from(qmax.max(1)).ok()?;
    if samples == 0 || !omega.is_finite() || !kappa.is_finite() {
        return None;
    }
    let wrap = |value: f64| {
        let phase = value.rem_euclid(1.0);
        // A very small negative input can round to the upper endpoint.
        if phase == 1.0 || phase == 0.0 {
            0.0
        } else {
            phase
        }
    };
    // Choose the same signed representative in (-1/2, 1/2] for every
    // integer translate. trunc() leaves -0.75 and 0.25 a turn apart:
    // subtracting 0.25 + 2^-53 then loses the retreat on the first lift
    // before even a compensated sum could see it. Subtracting the nearest
    // integer is exact here and keeps small negative carriers intact.
    let fraction = omega.fract();
    let drift = if fraction <= -0.5 {
        fraction + 1.
    } else if fraction > 0.5 {
        fraction - 1.
    } else {
        fraction
    };
    let (mean_turns, rotation) = if kappa == 0.0 {
        (omega, wrap(drift))
    } else {
        let scale = kappa / TAU;
        let step = |(phase, tail): (f64, f64)| {
            let seam = f64::EPSILON.sqrt();
            let centered = phase - phase.round();
            let abs = centered.abs();
            // The input and the arrival can be far apart. An error in
            // direct sin(tau * phase) just before landing on a cut can
            // flip the next coupling, even for an ordinary displacement.
            let from_reduced = || {
                let x = reduce_turns(phase, tail);
                // Near zero sin(tau*x)/tau = x up to a relative O(x^2).
                // Avoid quantising a subnormal angle before a large
                // coupling lifts it back into the normal range.
                if x.abs() < f64::MIN_POSITIVE.sqrt() {
                    kappa * x
                } else {
                    scale * sin_reduced(x)
                }
            };
            let coupling = if abs < seam || 0.5 - abs < seam || abs == 0.25 {
                from_reduced()
            } else {
                let direct = scale * libm::sin(TAU * phase);
                let delta = drift - direct;
                let landing = (phase + drift) - direct.fract();
                let distance = (landing - landing.round()).abs();
                let margin = seam * (1. + scale.abs());
                if (delta - delta.round()).abs() <= margin
                    || distance <= margin
                    || 0.5 - distance <= margin
                {
                    from_reduced()
                } else {
                    direct
                }
            };
            // Keep the original addition order away from the cuts: a
            // single ulp can change the finite orbit in a chaotic regime.
            let (advanced, first) = two_sum(phase, drift);
            let (lifted, second) = two_sum(advanced, -coupling.fract());
            let centered = lifted - lifted.round();
            let residual = (first + second) + tail;
            let next = if centered.abs() < seam || (0.5 - centered.abs()).abs() < seam {
                // Reduce the high part *before* rounding away a crossing,
                // e.g. 3/4 - 1/4 + (1/2 + eps).
                two_sum(centered, residual)
            } else {
                let representative = if scale.abs() >= 1.0 {
                    lifted.fract()
                } else if phase < 0. {
                    centered
                } else {
                    wrap(lifted)
                };
                // Preserve the usual high part for sin_turns but keep
                // bits lost wrapping -1/4 + eps to 3/4. The next step
                // can land on a cut where these bits decide the sign.
                let (turns, rounding) = two_sum(lifted, -representative);
                (
                    representative,
                    residual + ((turns - turns.round()) + rounding),
                )
            };
            (next, coupling)
        };
        let mut phase = (0., 0.);
        for _ in 0..burn_in {
            phase = step(phase).0;
        }
        let mut sum = LiftSum([0; 256]);
        sum.add(omega, samples as i128);
        for _ in 0..samples {
            let (next, coupling) = step(phase);
            sum.add(coupling, -1);
            phase = next;
        }
        sum.mean(samples)?
    };
    if !mean_turns.is_finite() {
        return None;
    }
    let (mut ratio_p, mut ratio_q, mut error) = (0, 1, f64::INFINITY);
    for q in 1..=qmax {
        let p = (rotation * q as f64).round() as i32;
        let distance = (rotation - p as f64 / q as f64).abs();
        if distance < error {
            (ratio_p, ratio_q, error) = (p, q, distance);
            if distance == 0.0 {
                break;
            }
        }
    }
    Some(CircleRotation {
        mean_turns,
        rotation,
        ratio_p,
        ratio_q,
        error,
        strength: 1.0 / (error + 1e-6),
    })
}

/// Signed shortest displacement, with exact antipodes mapped to -1/2.
/// A rounded subtraction can land exactly on the cut. In that case the
/// two-sum residual tells us which direction the observations actually took.
pub(crate) fn phase_increment(from: f64, to: f64) -> f64 {
    let a = to.fract();
    let b = -from.fract();
    let (hi, lo) = two_sum(a, b);
    let whole = hi.floor();
    let midpoint = whole + 0.5;
    let advance = hi > midpoint || (hi == midpoint && lo >= 0.0);
    let signed = (hi - if advance { whole + 1.0 } else { whole }) + lo;
    if signed == 0.5 {
        // The exact result is positive but just below the excluded endpoint.
        0.5_f64.next_down()
    } else {
        signed
    }
}

/// Validate both axes, the row headers and a contiguous f64 grid.
/// This checks addressability, not the available working memory.
pub fn checked_grid_size(lam_bins: usize, wd_bins: usize) -> Option<usize> {
    use std::alloc::Layout;
    Layout::array::<f64>(wd_bins).ok()?;
    Layout::array::<f64>(lam_bins).ok()?;
    Layout::array::<Vec<f64>>(lam_bins).ok()?;
    let cells = lam_bins.checked_mul(wd_bins)?;
    Layout::array::<f64>(cells).ok()?;
    Some(cells)
}

/// Sample a closed interval with the exact endpoints requested by the
/// caller. Each finite interior coordinate is the affine combination of
/// those binary64 endpoints rounded once. One bin selects the first
/// endpoint; zero bins give no samples.
pub fn grid_axis(min: f64, max: f64, bins: usize) -> Option<Vec<f64>> {
    if bins <= 1 {
        return Some(vec![min; bins]);
    }
    let mut values = Vec::new();
    values.try_reserve_exact(bins).ok()?;
    values.push(min);
    let count = bins - 1;
    let last = count as f64;
    let (span, low) = two_sum(max, -min);
    let step = span / last;
    if !min.is_finite() || !max.is_finite() {
        values.extend((1..count).map(|i| min + i as f64 * step));
    } else if count > 1 {
        // An integer times a binary64 step is a multiple of the
        // smallest subnormal. A nonzero residual cannot round to zero.
        let exact_step = span.is_finite()
            && count as u64 <= 1u64 << f64::MANTISSA_DIGITS
            && low == 0.
            && step.mul_add(last, -span) == 0.;
        if exact_step {
            values.extend((1..count).map(|i| step.mul_add(i as f64, min)));
        } else {
            use num_bigint::BigInt;
            use num_rational::BigRational;
            use num_traits::ToPrimitive;
            // Do not round i/count first: even an FMA can then turn
            // an exact zero into a positive, apparently locked drive.
            // Endpoints are dyadic, so the larger denominator is shared.
            let a = BigRational::from_float(min)?;
            let b = BigRational::from_float(max)?;
            let scale = a.denom().max(b.denom());
            let left = a.numer() * (scale / a.denom());
            let right = b.numer() * (scale / b.denom());
            let mut numerator = &left * count;
            let delta = right - left;
            let denominator = scale * BigInt::from(count);
            for _ in 1..count {
                numerator += &delta;
                values.push(BigRational::new_raw(numerator.clone(), denominator.clone()).to_f64()?);
            }
        }
    }
    values.push(max);
    Some(values)
}

/// A finite drive defines the sweep coordinate, not just the quotient.
/// In particular, division by infinity can otherwise claim a perfect lock.
pub fn drive_detuning(omega0: f64, wd: f64) -> Option<f64> {
    if !wd.is_finite() || wd <= 0.0 {
        return None;
    }
    let detuning = omega0 / wd - 1.0;
    detuning.is_finite().then_some(detuning)
}

/// Test a section on the branch clock. Both arguments are elapsed times
/// from the same origin: at startup there is no tolerance for a future
/// section, even if the global clock is already large. Preserve the
/// historical tolerance at ordinary scales but never skip a full tick.
pub fn section_reached(tau: f64, deadline: f64, step: f64) -> bool {
    tau.is_finite() && deadline.is_finite() && tau + section_tolerance(tau, step) >= deadline
}

fn section_tolerance(elapsed: f64, step: f64) -> f64 {
    (1e-12 * elapsed.abs().min(1.0)).min(step.abs() * f64::EPSILON.sqrt())
}

fn section_with_tail(elapsed: f64, tail: f64, deadline: f64, step: f64) -> bool {
    if elapsed > deadline {
        return true;
    }
    // A close deadline makes this subtraction exact (Sterbenz); a
    // distant one cannot be reached by the tolerance or the low limb.
    // In particular elapsed == deadline can still be an early tick.
    let gap = deadline - elapsed;
    let tolerance = section_tolerance(elapsed, step);
    let (credit, low) = two_sum(tolerance, tail);
    credit > gap || (credit == gap && low >= 0.)
}

/// Compare finite clock readings without requiring their difference to
/// fit in a float. A positive overflowing elapsed time has already crossed
/// every finite deadline; an infinite deadline still disables sampling.
///
/// Preserve the rounded grace addition for representable spans. Between
/// two adjacent spans, a section already due at the lower one stays due;
/// otherwise require the actual span (including its low limb) to reach
/// the deadline within tolerance. Never borrow time from the upper one.
pub fn section_reached_at(origin: f64, tau: f64, deadline: f64, step: f64) -> bool {
    if !origin.is_finite()
        || !tau.is_finite()
        || tau < origin
        || !deadline.is_finite()
        || deadline < 0.
        || !step.is_finite()
        || step <= 0.
    {
        return false;
    }
    let (elapsed, tail) = two_sum(tau, -origin);
    if elapsed > deadline {
        return true;
    }
    let lower = if tail < 0. {
        elapsed.next_down()
    } else {
        elapsed
    };
    section_reached(lower, deadline, step)
        || (tail != 0. && section_with_tail(elapsed, tail, deadline, step))
}

/// Elapsed time of the next Poincare section. Two finite timestamps
/// can span almost twice the range of a single binary64. Keep the
/// ordinary addition order until the elapsed deadline itself overflows.
#[derive(Clone, Copy, Debug, Default)]
pub struct SectionDeadline {
    elapsed: f64,
    halved: bool,
}

impl SectionDeadline {
    /// Advance by one positive period. A stalled or unrepresentable
    /// sequence stays disabled until the branch is restarted.
    pub fn advance(&mut self, period: f64) {
        let mut delta = period;
        if !self.halved && (self.elapsed + period).is_infinite() && period.is_finite() {
            self.halved = true;
            self.elapsed *= 0.5;
        }
        if self.halved {
            delta *= 0.5;
        }
        let next = self.elapsed + delta;
        self.elapsed = if next > self.elapsed {
            next
        } else {
            f64::INFINITY
        };
    }

    /// Deadline on a clock starting at zero. Infinity also covers a
    /// section reachable only from a negative origin.
    pub fn elapsed_from_zero(self) -> f64 {
        if self.halved {
            f64::INFINITY
        } else {
            self.elapsed
        }
    }

    /// Compare in the same units as the stored deadline. In the extended
    /// range one ulp far exceeds the ordinary tolerance.
    pub fn reached(self, origin: f64, tau: f64, step: f64) -> bool {
        if !self.halved {
            return section_reached_at(origin, tau, self.elapsed, step);
        }
        if !origin.is_finite()
            || !tau.is_finite()
            || !step.is_finite()
            || step <= 0.
            || !self.elapsed.is_finite()
        {
            return false;
        }
        // Avoid rounding a barely early tick *up* to the deadline.
        // Each endpoint is below the scaled deadline. If the larger
        // covers at least half the span, the subtraction is exact by
        // Sterbenz's lemma; otherwise neither can reach the section.
        let (a, b) = (tau * 0.5, -origin * 0.5);
        let larger = a.max(b);
        larger >= self.elapsed * 0.5 && a.min(b) >= self.elapsed - larger
    }

    /// First finite tick reaching this section, preserving the original
    /// step even when the comparison needs an extra exponent bit.
    pub fn first_tick(self, origin: f64, tau: f64, step: f64) -> Option<f64> {
        if !origin.is_finite()
            || !tau.is_finite()
            || tau < origin
            || !self.elapsed.is_finite()
            || self.elapsed < 0.
            || !step.is_finite()
            || step <= 0.
        {
            return None;
        }
        find_tick(tau, step, |t| !self.reached(origin, t, step))
    }
}

/// First finite tick, at or after `tau`, reaching an elapsed section
/// deadline measured from `origin`. Reproduce repeated binary64 addition:
/// multiplying an integer tick index by `step` can shift a crossing.
pub fn first_section_tick(origin: f64, tau: f64, deadline: f64, step: f64) -> Option<f64> {
    SectionDeadline {
        elapsed: deadline,
        halved: false,
    }
    .first_tick(origin, tau, step)
}

fn find_tick(mut tau: f64, step: f64, before: impl Fn(f64) -> bool) -> Option<f64> {
    while before(tau) {
        let next = tau + step;
        if !next.is_finite() || next <= tau {
            return None;
        }
        tau = next;
        if !before(tau) {
            break;
        }

        // Strictly inside one signed exponent bin the quantum is fixed.
        // On a half-ulp tie the first add lands on an even mantissa.
        // Verify two strides and leave the boundary to a normal add.
        const MANTISSA: u64 = (1_u64 << 52) - 1;
        let bits = tau.to_bits();
        let second = tau + step;
        let third = (second + step).to_bits();
        if third >> 52 != bits >> 52 {
            continue;
        }
        let stride = bits.abs_diff(second.to_bits());
        if stride == 0 || second.to_bits().abs_diff(third) != stride {
            continue;
        }
        let reverse = tau.is_sign_negative();
        let mantissa = bits & MANTISSA;
        let room = if reverse {
            mantissa
        } else {
            MANTISSA - mantissa
        };
        let mut hi = room.saturating_sub(1) / stride;
        if hi == 0 {
            continue;
        }
        let at = |i: u64| {
            f64::from_bits(if reverse {
                bits - i * stride
            } else {
                bits + i * stride
            })
        };
        if before(at(hi)) {
            tau = at(hi);
            continue;
        }

        // A rounded subtraction from a nonzero origin can also move
        // the crossing. Test the same elapsed-time predicate throughout.
        let mut lo = 0;
        while hi - lo > 1 {
            let mid = lo + (hi - lo) / 2;
            if before(at(mid)) {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        tau = at(hi);
        break;
    }
    Some(tau)
}

/// Shared MetaMEMB phase offset. Inactive channels contribute exactly zero,
/// even when their unused time-frequency product is outside the f64 range.
pub fn phase_modulation(
    time: f64,
    gain: f64,
    delta: &[f64; 3],
    omega: &[f64; 3],
    theta: &[f64; 3],
) -> f64 {
    if gain == 0.0 {
        return 0.0;
    }
    let mut envelope = 0.0;
    for i in 0..3 {
        if delta[i] != 0.0 {
            envelope += delta[i] * libm::sin(omega[i] * time + theta[i]);
        }
    }
    gain * libm::tanh(5.0 * envelope)
}

/// Relative phase in turns, with angular frequencies and offsets in radians.
/// Keep both parts of each carrier product until after reduction modulo
/// one period. Rounding either the carriers or the beat first can erase a
/// weak signal when the other terms cancel.
pub fn relative_phase(t: f64, omega0: f64, wd: f64, phase0: f64, modulation: f64) -> f64 {
    let product = |frequency: f64| {
        let high = frequency * t;
        if high.is_finite() {
            return (high % TAU, frequency.mul_add(t, -high) % TAU);
        }
        // A finite product too large for f64 has both factors above one.
        // Divide each by an exact power of two, then lift each remainder
        // separately so no intermediate exceeds TAU * 2^512.
        let scale = 2.0_f64.powi(512);
        let (f, time) = (frequency / scale, t / scale);
        let part = f * time;
        let lift = |x: f64| ((x % TAU) * scale % TAU) * scale % TAU;
        (lift(part), lift(f.mul_add(time, -part)))
    };
    let (a, b, c, d) = if omega0 == wd && omega0.is_finite() && t.is_finite() {
        (0.0, 0.0, 0.0, 0.0)
    } else {
        let (a, b) = product(omega0);
        let (c, d) = product(wd);
        (a, b, c, d)
    };
    let mut angle: f64 = 0.0;
    let mut tail = 0.0;
    for term in [a, -c, b, -d, -(phase0 % TAU), modulation % TAU] {
        let sum = angle + term;
        tail += if angle.abs() >= term.abs() {
            (angle - sum) + term
        } else {
            (term - sum) + angle
        };
        angle = sum;
    }
    let reduced = angle - (angle / TAU).round() * TAU;
    let turns = ((reduced + tail) / TAU).rem_euclid(1.0);
    if turns == 1.0 {
        0.0
    } else {
        turns
    }
}

/// Least-squares fit of the signed phase increments. `k_hat` is the
/// coefficient before normalizing by the branch coupling scale.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PhaseFit {
    pub omega_hat: f64,
    pub k_hat: f64,
    pub kappa_hat: f64,
    pub rmse: f64,
}

/// A phase measured by the sampler. Keep the angular inputs, not just
/// their rounded position on the circle, until the direction is known.
#[derive(Clone, Copy, Debug)]
pub struct PhaseObservation {
    turns: f64,
    carrier: Option<Carrier>,
}

#[derive(Clone, Copy, Debug)]
struct Carrier {
    t: f64,
    frequency: f64,
    drive: f64,
    offset: f64,
    modulation: f64,
}

#[cfg(test)]
impl Carrier {
    fn angle(self) -> Option<num_rational::BigRational> {
        let q = num_rational::BigRational::from_float;
        Some(
            (q(self.frequency)? - q(self.drive)?) * q(self.t)? - q(self.offset)?
                + q(self.modulation)?,
        )
    }
}

impl PhaseObservation {
    /// An external observation is already fully specified in turns.
    pub fn from_turns(turns: f64) -> Self {
        Self {
            turns,
            carrier: None,
        }
    }

    /// The public sample remains the same binary64 value as relative_phase.
    pub fn sampled(t: f64, frequency: f64, drive: f64, offset: f64, modulation: f64) -> Self {
        Self {
            turns: relative_phase(t, frequency, drive, offset, modulation),
            carrier: Some(Carrier {
                t,
                frequency,
                drive,
                offset,
                modulation,
            }),
        }
    }

    pub fn turns(self) -> f64 {
        self.turns
    }

    fn increment(self, to: Self) -> f64 {
        // Two external readings are already expressed in turns. A
        // sampled reading also retains its original carrier. Subtract
        // *before* wrapping even far from an antipode: a negative offset
        // below half an ulp at one can display as zero and introduce a
        // spurious slope when the other readings are close to zero.
        if self.carrier.is_none() && to.carrier.is_none() {
            return phase_increment(self.turns, to.turns);
        }
        if !self.turns.is_finite() || !to.turns.is_finite() {
            return f64::NAN;
        }

        use num_bigint::BigInt;
        use num_rational::BigRational;
        use num_traits::ToPrimitive;
        // A product has at most 106 significand bits. Align the eight
        // signed products and the period once, avoiding intermediate
        // floating-point overflow and a rational reduction per term.
        let product = |(a, b): (f64, f64)| {
            let (x, e, sx) = num_traits::Float::integer_decode(a);
            let (y, f, sy) = num_traits::Float::integer_decode(b);
            let mantissa = i128::from(x) * i128::from(y) * i128::from(sx * sy);
            (mantissa, e + f)
        };
        let parts = |p: Self| match p.carrier {
            Some(c) => [
                (c.frequency, c.t),
                (-c.drive, c.t),
                (-c.offset, 1.),
                (c.modulation, 1.),
            ],
            None => [(p.turns, TAU), (0., 0.), (0., 0.), (0., 0.)],
        };
        let a = parts(self).map(product);
        let b = parts(to).map(product);
        let period = product((TAU, 1.));
        let scale = a
            .iter()
            .chain(&b)
            .filter(|(m, _)| *m != 0)
            .fold(period.1, |s, &(_, e)| s.min(e));
        let units = |(m, e): (i128, i16)| {
            if m == 0 {
                BigInt::default()
            } else {
                BigInt::from(m) << (e - scale) as usize
            }
        };
        let period = units(period);
        let mut delta = BigInt::default();
        for (u, v) in a.into_iter().zip(b) {
            delta += units(v);
            delta -= units(u);
        }
        delta %= &period;
        let twice = &delta << 1usize;
        if twice >= period {
            delta -= &period;
        } else if twice < -&period {
            delta += &period;
        }
        BigRational::new_raw(delta, period)
            .to_f64()
            .map_or(f64::NAN, |x| x.min(0.5_f64.next_down()))
    }
}

/// Fit the observed arc directions before rounding generated samples.
/// External phases retain the literal convention of fit_phase_increments.
pub fn fit_observations(samples: &[PhaseObservation], lambda: f64) -> Option<PhaseFit> {
    fit_samples(samples, lambda, |&p| p)
}

/// Estimate delta = omega - k sin(2 pi phase)/(2 pi), with increments
/// represented in [-1/2, 1/2). Three or more finite samples and a varying
/// predictor are required. The branch scale retains PSI's 1e-9 floor.
pub fn fit_phase_increments(phases: &[f64], lambda: f64) -> Option<PhaseFit> {
    fit_samples(phases, lambda, |&x| PhaseObservation::from_turns(x))
}

fn fit_samples<T>(
    phases: &[T],
    lambda: f64,
    read: impl Fn(&T) -> PhaseObservation,
) -> Option<PhaseFit> {
    if phases.len() < 3 || !lambda.is_finite() {
        return None;
    }
    let observations = || {
        phases.windows(2).map(|p| {
            let from = read(&p[0]);
            (sin_turns(from.turns(), 0.), from.increment(read(&p[1])))
        })
    };

    // Track offsets from the first observation. Adjacent increments
    // can have a midpoint that rounds to either one: (y - new_mean_y)
    // can then be zero although the two-point slope is nonzero.
    let mut rows = observations();
    let (x0, y0) = rows.next()?;
    let centered = |v, origin: f64, mean| {
        let (hi, lo) = two_sum(v, -origin);
        (hi - mean) + lo
    };
    let (mut mean_x, mut mean_y) = (0.0, 0.0);
    let (mut xx, mut xy) = (0.0, 0.0);
    for (index, (x, y)) in rows.enumerate() {
        let n = (index + 2) as f64;
        let dx = centered(x, x0, mean_x);
        let dy = centered(y, y0, mean_y);
        // Merge a singleton with the previous n-1 observations. Both
        // moments use the same pre-update deviations.
        let factor = dx * ((n - 1.) / n);
        xx += factor * dx;
        xy += factor * dy;
        mean_x += dx / n;
        mean_y += dy / n;
    }
    let n = (phases.len() - 1) as f64;
    if n * xx <= f64::EPSILON || !xx.is_finite() || !xy.is_finite() {
        return None;
    }
    let slope = xy / xx;
    let (mx, rx) = two_sum(x0, mean_x);
    let (my, ry) = two_sum(y0, mean_y);
    let omega_hat = (-slope).mul_add(mx, my) + (-slope).mul_add(rx, ry);
    let k_hat = -TAU * slope;
    let kappa_hat = k_hat / lambda.max(1.0e-9);
    let squared_residual = observations()
        .map(|(x, y)| {
            let dx = centered(x, x0, mean_x);
            let dy = centered(y, y0, mean_y);
            (-slope).mul_add(dx, dy).powi(2)
        })
        .sum::<f64>();
    let rmse = (squared_residual / n).sqrt();
    Some(PhaseFit {
        omega_hat,
        k_hat,
        kappa_hat,
        rmse,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn replay_psi_portable_modulation_and_fit() {
        // This is a replay vector, not an accuracy tolerance. Native sin and
        // tanh previously produced different fits on macOS and Linux.
        let mut t = 0.0;
        let mut rows = Vec::new();
        for index in 0..96 {
            let deadline = f64::from(index) * (TAU / 0.7);
            while t + 1e-12 < deadline {
                t += 0.2;
            }
            if index < 32 {
                continue;
            }
            let shift = phase_modulation(
                t,
                f64::from_bits(0x3ff1_0c36_c7ca_8ff7),
                &[0.03, 0.05, 0.02],
                &[1.2, 0.9, 1.6],
                &[0., 1., 2.5],
            );
            rows.push(PhaseObservation::sampled(t, 0.72, 0.7, 0., shift));
        }
        let fit = fit_observations(&rows, 1.).unwrap();
        assert_eq!(fit.kappa_hat.to_bits(), 0xbf6d_b6ac_8625_e1fa);
    }

    #[test]
    fn replay_psi_portable_orbit_with_fixed_gain() {
        // Isolate map evaluation from coefficient estimation. Rounding the
        // ordinary sine differently here could even change the nearest ratio.
        let cell = measure_rotation(
            0.3 / 0.896 - 1.,
            f64::from_bits(0xbff7_1b23_8eea_24b5) * 1.15,
            200,
            420,
            8,
        )
        .unwrap();
        assert_eq!(cell.mean_turns.to_bits(), 0xbfe6_e98d_e0e0_4125);
        assert_eq!(cell.rotation.to_bits(), 0x3fd2_2ce4_3e3f_7db7);
        assert_eq!((cell.ratio_p, cell.ratio_q), (2, 7));
    }

    #[test]
    fn replay_psi_carrier_differences_match_rational_angles() {
        use num_rational::BigRational;
        use num_traits::{One, ToPrimitive};
        let period = BigRational::from_float(TAU).unwrap();
        let angle = |p: PhaseObservation| match p.carrier {
            Some(c) => c.angle().unwrap(),
            None => BigRational::from_float(p.turns()).unwrap() * &period,
        };
        let d = 2f64.powi(-55);
        let sample = PhaseObservation::sampled;
        let points = [
            sample(0., TAU, TAU, TAU * d, 0.),
            sample(1., TAU, TAU, TAU * d, TAU * d),
            sample(1., TAU, TAU, TAU * d, -TAU * d),
            sample(-1., TAU * 0.5, TAU, 0., 0.),
            sample(0.5, f64::from_bits(3), f64::from_bits(1), 0., 0.),
            sample(f64::MAX, f64::MAX, f64::MIN_POSITIVE, -f64::MAX, 0.),
            sample(11.25, 0.72, 0.9, 0.1, -0.024),
            PhaseObservation::from_turns(-0.5),
            PhaseObservation::from_turns(1.0),
        ];
        for a in points {
            for b in points {
                let mut turns = ((angle(b) - angle(a)) / &period).fract();
                let half = BigRational::new(1.into(), 2.into());
                if turns >= half {
                    turns -= BigRational::one();
                } else if turns < -half {
                    turns += BigRational::one();
                }
                let expected = turns.to_f64().unwrap().min(0.5_f64.next_down());
                assert_eq!(a.increment(b), expected, "{a:?} to {b:?}");
            }
        }
        // The first three displayed phases are indistinguishable, but
        // their positive and negative modulations must not be discarded.
        assert_eq!(points[0].increment(points[1]), d);
        assert_eq!(points[0].increment(points[2]), -d);
    }

    #[test]
    fn replay_psi_no_seam_coupling_in_observations() {
        let d = 2f64.powi(-28);
        let offset = TAU * 2f64.powi(-55);
        let s = [0., 1., 2.].map(|t| PhaseObservation::sampled(t, TAU * d, TAU, offset, 0.));
        assert_eq!(s[0].turns(), 0.);
        let from_display = fit_phase_increments(&s.map(PhaseObservation::turns), 1e-9).unwrap();
        assert!(from_display.kappa_hat < -7.4);
        let fit = fit_observations(&s, 1e-9).unwrap();
        assert_eq!(fit.kappa_hat, 0.);
        assert_eq!(fit.omega_hat, d);
        assert_eq!(fit.rmse, 0.);
    }

    #[test]
    fn replay_psi_adjacent_increments_keep_their_coupling() {
        let d = 5. * 2f64.powi(-30);
        let unit = 2f64.powi(-54);
        for sign in [1., -1., 0.] {
            let e = unit * sign;
            let phases = [0.5 - d + e, 0., 0.5 + d];
            // Two observations define a line. The second predictor
            // vanishes, and the two increments differ by one ulp.
            let expected = TAU * e / (TAU * (d - e)).sin() / 1e-9;
            let fitted = fit_phase_increments(&phases, 1e-9).unwrap();
            let live = phases.map(PhaseObservation::from_turns);
            assert_eq!(fit_observations(&live, 1e-9), Some(fitted));
            assert!(
                (fitted.kappa_hat - expected).abs() < 1e-13,
                "{fitted:?} vs {expected}"
            );
            assert_eq!(fitted.omega_hat, -0.5 + d);
            assert!(fitted.rmse < 1e-30, "{fitted:?}");
        }
    }

    #[test]
    fn replay_psi_grace_endpoint_still_belongs_to_the_tick() {
        let deadline = 1. + 1e-12;
        assert!(section_reached(1., deadline, 1.));
        assert_eq!(first_section_tick(0., 0., deadline, 1.), Some(1.));
        assert!(!section_reached(1., deadline.next_up(), 1.));
        // A nonzero origin must not change an exact one-second span.
        assert_eq!(first_section_tick(-1., -1., deadline, 1.), Some(0.));
        assert!(section_reached_at(-1., 2f64.powi(-54), deadline, 1.));
        assert!(section_reached_at(-1., 1.5 * 2f64.powi(-53), deadline, 1.));
    }

    #[test]
    fn replay_psi_rounded_span_keeps_small_early_ticks() {
        let a = 2f64.powi(30);
        let step = (a * 0.5).next_down();
        let early = (-a + step) + step;
        assert_eq!(early, -2f64.powi(-24));
        assert_eq!(early - (-a), a);
        assert_eq!(first_section_tick(-a, -a, a, step), Some(early + step));
        assert!(!section_reached_at(-a, early, a, step));
        assert!(!section_reached_at(-early, a, a, step));
        for offset in [-1e-12_f64, 0., 1e-12] {
            assert!(section_reached_at(-a, offset, a, step));
        }
        assert!(!section_reached_at(-a, (-1e-12_f64).next_down(), a, step));
    }

    #[test]
    fn replay_psi_late_clock_extended_boundaries_are_not_rounded_early() {
        let a = 2f64.powi(1023);
        let mut d = SectionDeadline::default();
        for _ in 0..3 {
            d.advance(a);
        }
        assert!(!d.reached(-a, f64::MAX, a));
        assert!(!d.reached(-f64::MAX, a, a));
        assert!(d.reached(-1.5 * a, 1.5 * a, a));
        assert!(!d.reached(-1.5 * a, (1.5 * a).next_down(), a));
        assert!(d.reached(-1.5 * a, (1.5 * a).next_up(), a));
        d.advance(a);
        assert!(!d.reached(-f64::MAX, f64::MAX, a));
        assert_eq!(d.first_tick(-f64::MAX, 0., a), None);
    }

    #[test]
    fn replay_psi_late_clock_deadline_still_needs_a_reachable_tick() {
        let a = 2f64.powi(1023);
        let mut d = SectionDeadline::default();
        for n in 0..=4 {
            let time = (n as f64 - 2.) * (a * 0.5);
            assert_eq!(d.first_tick(-a, -a, 0.5 * a), Some(time));
            d.advance(0.5 * a);
        }
        // A fifth half-period is still reachable at 1.5*a. The sixth
        // would require a timestamp beyond the largest finite f64.
        assert!(!d.reached(-a, 1.25 * a, 0.5 * a));
        assert_eq!(d.first_tick(-a, a, 0.5 * a), Some(1.5 * a));
        d.advance(0.5 * a);
        assert_eq!(d.first_tick(-a, 1.5 * a, 0.5 * a), None);
        assert_eq!(d.first_tick(0., 0., 0.5 * a), None);
        assert!(!d.reached(-a, f64::INFINITY, 0.5 * a));
    }

    #[test]
    fn replay_psi_shared_clock_allows_a_finite_tick_after_overflowing_elapsed_time() {
        let a = 2f64.powi(1023);
        let origin = -1.5 * a;
        let wait = 2. * (TAU / (10. / a));
        assert!(wait.is_finite());
        assert_eq!(first_section_tick(origin, origin, wait, a), Some(0.5 * a));
        assert_eq!(
            first_section_tick(origin, 0.5 * a, f64::MAX, a),
            Some(0.5 * a)
        );
        assert_eq!(first_section_tick(origin, 0.5 * a, f64::INFINITY, a), None);
        assert_eq!(first_section_tick(0., a, f64::MAX, a), None);
        assert!(!section_reached(f64::INFINITY, wait, a));
    }

    #[test]
    fn replay_psi_shared_clock_matches_addition_across_signed_bins() {
        for origin in [-9.0, -0.75, -0.0, 0.125, 3.75] {
            for step in [
                0.01,
                0.125,
                1. / 7.,
                0.25 + f64::EPSILON,
                0.5 + 2. * f64::EPSILON,
            ] {
                let mut reference = origin;
                let mut actual = origin;
                for i in 1..=192 {
                    let wait = i as f64 * 0.125;
                    while !section_reached(reference - origin, wait, step) {
                        reference += step;
                    }
                    actual = first_section_tick(origin, actual, wait, step).unwrap();
                    assert_eq!(
                        actual.to_bits(),
                        reference.to_bits(),
                        "origin={origin}, step={step}, deadline={wait}"
                    );
                }
            }
        }
        assert_eq!(
            first_section_tick(-0.5, -0.5, 1., 2f64.powi(-42)),
            Some(0.5)
        );
        assert_eq!(first_section_tick(0., 0., 1., 1e-30), None);
        assert_eq!(first_section_tick(0., 0., 1., f64::NAN), None);
        assert_eq!(first_section_tick(-f64::MAX, 0., f64::MAX, 1.), Some(0.));
    }

    #[test]
    fn replay_psi_mixed_sources_preserve_exact_antipodes() {
        let d = 2f64.powi(-55);
        let a = PhaseObservation::from_turns(0.125 + d);
        let sampled = |m| PhaseObservation::sampled(1., 1., 1., 3. * TAU / 8., TAU * m);
        let b = sampled(d);
        assert_eq!(b.turns(), 0.625);
        assert_eq!(a.increment(b), -0.5);
        assert_eq!(b.increment(a), -0.5);
        assert!(a.increment(sampled(0.)) > 0.);
        assert!(a.increment(sampled(2. * d)) < 0.);
        let estimate = fit_observations(&[a, b, b], 1.).unwrap();
        assert!((estimate.kappa_hat - TAU / (2. * 2f64.sqrt())).abs() < 1e-14);
    }

    #[test]
    fn replay_psi_next_phase_can_reach_a_cut_from_outside_the_cut() {
        let k = 2. - 2f64.powi(-31);
        for n in 19..=25 {
            let d = 2f64.powi(-n);
            let measure = |x| measure_rotation(x, k, 1, 2, 8).unwrap();
            let forward = measure(d);
            let reverse = measure(-d);
            // After burn-in the positive orbit reaches a small positive
            // y = 2d - k sin(tau*d)/tau. The next two-step lift is
            // y - k sin(tau*y)/tau < 0; reflecting d reverses its sign.
            assert!(forward.mean_turns < 0., "{forward:?}");
            assert_eq!(reverse.mean_turns, -forward.mean_turns, "2^-{n}");
            for x in [-d, 1. - d] {
                let r = measure(x);
                assert_eq!((r.ratio_p, r.ratio_q), (0, 1), "{r:?}");
            }
        }
    }

    #[test]
    fn replay_orbit_quarter_turn_neighbours_retain_both_directions() {
        let a = 0.25 - 2.0_f64.powi(-55);
        let sample = |d| measure_rotation(d, TAU * 2.0_f64.powi(47), 2, 1, 8).unwrap();
        let pos = sample(a);
        let neg = sample(-a);
        assert_eq!(pos.mean_turns, -neg.mean_turns, "{pos:?} vs {neg:?}");
        assert_eq!((neg.ratio_p, neg.ratio_q), (4, 5));
        assert!(neg.error > 0.0);
    }

    #[test]
    fn replay_psi_wrap_residual_controls_first_reverse_step() {
        let d = 2f64.powi(-25) - 2f64.powi(-54);
        for k in [1., 1. - 3. * 2f64.powi(-30)] {
            let f = measure_rotation(d, k, 1, 1, 8).unwrap();
            let r = measure_rotation(-d, k, 1, 1, 8).unwrap();
            // The coupling is smaller than d, even at k = 1.
            assert!(r.mean_turns < 0., "{r:?}");
            assert_eq!(r.mean_turns, -f.mean_turns);
            if k < 1. {
                assert_eq!(r.rotation, 1f64.next_down());
                assert_eq!((r.ratio_p, r.ratio_q), (1, 1));
            }
        }
    }

    #[test]
    fn replay_psi_signed_step_on_both_sides_of_the_old_reduction_cut() {
        let k = 1. - 2f64.powi(-28);
        for d in [2f64.powi(-26), 2f64.powi(-26) + 2f64.powi(-53)] {
            // sin(tau*d) < tau*d; the retreat exceeds half the
            // spacing just below one. It cannot wrap back to zero.
            let (f, r) = (
                measure_rotation(d, k, 1, 1, 8).unwrap(),
                measure_rotation(-d, k, 1, 1, 8).unwrap(),
            );
            assert!(r.mean_turns < -2f64.powi(-54), "{r:?}");
            assert_eq!(f.mean_turns, -r.mean_turns);
            assert_eq!((r.ratio_p, r.ratio_q), (1, 1));
            assert_eq!(r.rotation, 1f64.next_down());
        }
    }

    #[test]
    fn replay_psi_subnormal_drift_reaches_the_quarter_turn() {
        // With m = 2^-1074 and |k| = 2^536, k^2*m = 1/4. The
        // linearisation error and terms of order k*m are below half
        // an ulp of the third displacement for either sign of k.
        for sign in [1., -1.] {
            for k in [2f64.powi(536), -2f64.powi(536)] {
                let r = measure_rotation(sign * f64::from_bits(1), k, 2, 1, 32).unwrap();
                assert_eq!(
                    (r.ratio_p, r.ratio_q),
                    (if sign > 0. { 1 } else { 3 }, 4),
                    "{r:?}"
                );
                assert_eq!(r.mean_turns, sign * 0.25);
            }
        }
    }

    #[test]
    fn replay_psi_zero_axis_is_exact_in_both_directions() {
        let h = f64::MIN_POSITIVE / 2.;
        let forward = grid_axis(-8. * h, 2. * h, 11).unwrap();
        let reverse = grid_axis(2. * h, -8. * h, 11).unwrap();
        assert_eq!(forward[8], 0.);
        assert_eq!(reverse[2], 0.);
        for i in 0..=10 {
            let expected = (i as f64 - 8.) * h;
            assert_eq!(forward[i], expected);
            assert_eq!(reverse[10 - i], expected);
        }
    }

    #[test]
    fn replay_psi_grid_subnormal_bins_are_monotone_and_in_range() {
        let m = f64::from_bits(1);
        for s in [1., -1.] {
            let expected = [1., 2., 2., 3., 3., 4.].map(|x| s * x * m);
            assert_eq!(grid_axis(s * m, s * 4. * m, 6).unwrap(), expected);
        }
    }

    #[test]
    fn replay_psi_wrap_carries_the_quarter_turn_offset() {
        let eps = 2f64.powi(-55);
        let omega = -0.25 + eps;
        let expected = eps - 0.25 * (TAU * (eps + eps)).sin();
        for sign in [1., -1.] {
            let cell = measure_rotation(sign * omega, TAU * 0.5, 1, 2, 8).unwrap();
            assert_eq!(cell.mean_turns, sign * expected, "{cell:?}");
            assert_eq!((cell.ratio_p, cell.ratio_q), (i32::from(sign > 0.), 1));
        }
    }

    #[test]
    fn replay_psi_integer_crossing_preserves_the_next_coupling() {
        let eps = 2f64.powi(-53);
        let k = TAU * (0.5 + eps);
        let expected = (eps - (k / TAU) * (TAU * eps).sin()) * 0.5;
        for sign in [-1., 1.] {
            for turns in [-1., 0., 1.] {
                let cell = measure_rotation(turns - sign * 0.25, k, 1, 2, 8).unwrap();
                assert_eq!(cell.mean_turns, turns + sign * expected, "{cell:?}");
                assert_eq!(cell.rotation, (sign * expected).rem_euclid(1.));
                assert_eq!((cell.ratio_p, cell.ratio_q), (i32::from(sign > 0.), 1));
            }
        }
    }

    #[test]
    fn winding_keeps_both_extreme_and_small_mean_components() {
        let large = 2.0_f64.powi(940);
        // At quarter turns the two opposing integer couplings cancel.
        let cell = measure_rotation(0.25, TAU * large, 0, 4, 8).unwrap();
        assert_eq!((cell.mean_turns, cell.rotation), (0.25, 0.25));
        let cell = measure_rotation(f64::MAX, 1.0, 0, 4, 8).unwrap();
        assert_eq!((cell.mean_turns, cell.rotation), (f64::MAX, 0.0));
    }

    #[test]
    fn replay_psi_mean_combines_windings_before_division() {
        let turns = 2.0_f64.powi(52);
        for sign in [1.0, -1.0] {
            let cell = measure_rotation(sign * turns / 3.0, TAU * turns, 0, 3, 12).unwrap();
            // The input is rounded to N + 1/4. The three couplings are
            // zero, a full 2^52 turns, and zero, leaving -1/4 in total.
            assert_eq!(cell.mean_turns, -sign / 12.0, "{cell:?}");
            assert_eq!(cell.ratio_q, 12);
            assert_eq!(cell.ratio_p, if sign > 0.0 { 11 } else { 1 });
        }
    }

    #[test]
    fn replay_psi_negative_approach_to_half_turn_keeps_its_offset() {
        let t = 0.5 - 2.0_f64.powi(-54);
        for sign in [-1.0, 1.0] {
            let cell = measure_rotation(sign * t, 2.0_f64.powi(52), 1, 1, 8).unwrap();
            assert!((cell.mean_turns - sign * 0.25).abs() < 1e-14, "{cell:?}");
            assert_eq!(cell.ratio_q, 4);
            assert_eq!(cell.ratio_p, if sign > 0.0 { 1 } else { 3 });
        }
    }

    #[test]
    fn replay_psi_nearest_half_turn_preserves_orientation() {
        let start = 0.25 + 2.0_f64.powi(-54);
        let fit = fit_phase_increments(&[start, 0.75, 0.75], 1.0).unwrap();
        assert!((fit.kappa_hat + TAU / 4.0).abs() < 1e-14, "{fit:?}");
        let tie = fit_phase_increments(&[0.25, 0.75, 0.75], 1.0).unwrap();
        assert_eq!(tie.kappa_hat, TAU / 4.0);
    }

    #[test]
    fn matched_carriers_do_not_generate_predictor_variation_at_late_ticks() {
        let shift = 2.0_f64.powi(-37);
        for offset in [shift, -shift] {
            let expected = relative_phase(0.0, 1.0, 1.0, offset, 0.0);
            assert_ne!(expected, 0.0);
            for t in [1.0, 65536.0, 65536.0 + 2.0_f64.powi(-36), 100000.0] {
                assert_eq!(relative_phase(t, 1.0, 1.0, offset, 0.0), expected);
            }
        }
    }

    #[test]
    fn a_zero_slope_is_not_the_same_as_no_predictor_variation() {
        assert!(fit_phase_increments(&[0.125; 4], 1.0).is_none());
        assert!(fit_phase_increments(&[0.125; 1024], 1.0).is_none());
        assert!(fit_phase_increments(&[0.0, 0.25, f64::NAN], 1.0).is_none());
        let fit = fit_phase_increments(&[0.0, 0.25, 0.5, 0.75, 0.0], 1.0).unwrap();
        assert_eq!(fit.omega_hat, 0.25);
        assert_eq!(fit.kappa_hat, 0.0);
        assert_eq!(fit.rmse, 0.0);
    }

    #[test]
    fn signed_increments_match_the_direct_lift_across_phase_crossings() {
        for omega in [-1.4, -0.371, -0.091, 0.091, 0.371, 1.4] {
            for kappa in [0.2, 0.9, 1.13, 2.0] {
                let mut phase = 0.0;
                let mut sum = 0.0;
                for step in 0..110 {
                    let next = phase + omega - (kappa / TAU) * (TAU * phase).sin();
                    if step >= 13 {
                        sum += next - phase;
                    }
                    phase = next.rem_euclid(1.0);
                }
                let cell = measure_rotation(omega, kappa, 13, 97, 8).unwrap();
                assert!((cell.mean_turns - sum / 97.0).abs() < 1e-14);
                assert!((0.0..1.0).contains(&cell.rotation));
            }
        }
    }

    #[test]
    fn replay_psi_coupling_retains_the_sign_after_a_whole_turn() {
        let eps = 2f64.powi(-53);
        for sign in [-1., 1.] {
            let c = measure_rotation(sign * 0.75, -TAU * (0.75 + eps), 1, 1, 8).unwrap();
            assert_eq!(c.mean_turns, -sign * eps, "{c:?}");
            assert_eq!(c.rotation, (-sign * eps).rem_euclid(1.));
            assert_eq!(c.ratio_p, i32::from(sign > 0.));
        }
    }

    #[test]
    fn replay_psi_reduce_negative_mean_before_rounding_the_remainder() {
        let eps = 2f64.powi(-53);
        for turns in [0., -2f64.powi(51), 2f64.powi(50)] {
            let c = measure_rotation(turns + 0.25, -TAU * eps, 0, 2, 2).unwrap();
            assert_eq!(c.rotation, 0.25 + eps / 2., "{c:?}");
            assert_eq!((c.ratio_p, c.ratio_q), (1, 2));
        }
    }

    #[test]
    fn replay_psi_translation_keeps_near_integer_increments_on_the_same_side() {
        let eps = 2f64.powi(-53);
        for sign in [1., -1.] {
            for turns in [0., -1., 1., -2f64.powi(50), 2f64.powi(50)] {
                let cell =
                    measure_rotation(turns + sign * 0.25, TAU * (0.25 + eps), 1, 1, 8).unwrap();
                assert_eq!(cell.rotation, (-sign * eps).rem_euclid(1.), "{cell:?}");
                assert_eq!(cell.mean_turns, turns - sign * eps);
                assert_eq!(cell.ratio_p, i32::from(sign > 0.));
                assert_eq!(cell.ratio_q, 1);
            }
        }
    }

    #[test]
    fn integer_translations_preserve_the_fractional_map() {
        for orient in [-1.0, 1.0] {
            for turns in [1.0, 1024.0, 2.0_f64.powi(50)] {
                let point = measure_rotation(orient * (turns - 0.25), TAU / 8.0, 1, 1, 8).unwrap();
                assert_eq!(point.mean_turns, orient * (turns - 0.125));
                assert_eq!(point.rotation, (-orient * 0.125).rem_euclid(1.0));
                assert_eq!(point.ratio_q, 8);
            }
        }
    }

    #[test]
    fn a_repelling_fixed_point_keeps_both_directions() {
        for drift in [-2.0_f64.powi(-55), 2.0_f64.powi(-55)] {
            let mut reference = 0.0;
            let delta = |x: f64| drift + (TAU * x).sin() / TAU;
            for _ in 0..52 {
                reference += delta(reference);
            }
            let point = measure_rotation(drift, -1.0, 52, 1, 8).unwrap();
            assert!((point.mean_turns - delta(reference)).abs() < 1e-14);
            assert_eq!(point.ratio_q, 8);
            assert_eq!(point.ratio_p, if drift < 0.0 { 7 } else { 1 });
        }
    }

    #[test]
    fn integer_coupling_is_divided_by_the_sample_count_before_reduction() {
        // Two steps advance by 1/4 and -1 turns.
        let point = measure_rotation(0.25, 1.25 * TAU, 0, 2, 8).unwrap();
        assert_eq!(point.mean_turns, -0.375);
        assert_eq!(point.rotation, 0.625);
        assert_eq!((point.ratio_p, point.ratio_q), (5, 8));
        assert_eq!(point.strength, 1e6);
    }

    #[test]
    fn integer_coupling_keeps_a_sub_ulp_fraction_of_a_turn() {
        let point = measure_rotation(0.25, TAU * 2.0_f64.powi(53), 1, 1, 8).unwrap();
        assert_eq!(point.rotation, 0.25);
        assert_eq!((point.ratio_p, point.ratio_q), (1, 4));
    }

    #[test]
    fn a_tiny_retreat_is_preserved_even_if_its_phase_rounds_to_zero() {
        let cell = measure_rotation(-1e-20, 1.0, 0, 1, 8).unwrap();
        assert_eq!(cell.mean_turns, -1e-20);
        assert_eq!(cell.rotation, 0.0);
    }

    #[test]
    fn replay_review_integer_coupling_keeps_the_half_turn_exact() {
        let k = TAU * 2.0_f64.powi(53);
        for (omega, p) in [(0.25, 1), (-0.25, 3)] {
            let cell = measure_rotation(omega, k, 2, 1, 8).unwrap();
            assert_eq!(cell.mean_turns, omega, "{cell:?}");
            assert_eq!(cell.rotation, omega.rem_euclid(1.0));
            assert_eq!((cell.ratio_p, cell.ratio_q), (p, 4));
        }
    }

    #[test]
    fn replay_review_weak_carrier_survives_phase_cancellation() {
        let t = TAU * 2.0_f64.powi(53);
        let phases = [0.0, t, t].map(|time| relative_phase(time, 2.0_f64.powi(-55), 1.0, -t, 0.0));
        assert_eq!(phases, [0.0, 0.25, 0.25]);
        assert!(fit_phase_increments(&phases, 1.0).is_some());
    }

    #[test]
    fn full_turns_can_exceed_the_float_range_before_reduction() {
        let t = TAU * 2.0_f64.powi(1020);
        for omega in [256.0, -256.0] {
            assert!((omega * t).is_infinite());
            assert_eq!(relative_phase(t, omega, 1.0, 0.0, TAU / 4.0), 0.25);
        }
        assert!(relative_phase(t, f64::INFINITY, 1.0, 0.0, 0.0).is_nan());
    }

    #[test]
    fn cardinal_phases_alone_cannot_identify_a_sine_coupling() {
        assert!(fit_phase_increments(&[0.0, 0.5, 0.0, -0.5], 1.0).is_none());
        assert!(fit_phase_increments(&[0.25, -0.75, 1.25], 1.0).is_none());
        assert!(fit_phase_increments(&[0.25, -0.25, 0.25], 1.0).is_some());
    }

    #[test]
    fn invalid_or_empty_measurements_do_not_claim_locking() {
        assert!(measure_rotation(0.1, 0.2, 3, 0, 8).is_none());
        assert!(measure_rotation(f64::INFINITY, 0.0, 3, 4, 8).is_none());
        assert!(measure_rotation(0.0, f64::NAN, 3, 4, 8).is_none());
        assert!(measure_rotation(0.1, 0.2, 3, 4, usize::MAX).is_none());
    }
}
