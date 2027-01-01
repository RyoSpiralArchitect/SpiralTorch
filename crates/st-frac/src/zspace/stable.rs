// SPDX-License-Identifier: AGPL-3.0-or-later

//! Stable host evaluation. Combine the polynomial, its physical derivative
//! and the final factor in f64; only the observable results are narrowed.

use super::{boundary, finite_output, inverse_scale_is_safe, validate_z, Terms, ValidatedSeries};
use crate::mellin::centered::StructuralZeros;
use crate::mellin_types::{ComplexScalar, MellinResult, Scalar};
use num_complex::Complex64;

fn widen(x: ComplexScalar) -> Complex64 {
    Complex64::new(f64::from(x.re), f64::from(x.im))
}

#[derive(Default)]
struct Horner {
    sum: Complex64,
    bound: Complex64,
    real: bool,
    imag: bool,
}

impl Horner {
    fn push(&mut self, step: Complex64, radius: f64, term: Complex64) {
        self.sum = self.sum * step + term;
        // A real multiplier cannot mix the lanes. In particular a tiny
        // imaginary tail need not compete with a large real constant.
        self.bound = if step.im == 0. {
            self.bound * radius + Complex64::new(term.re.abs(), term.im.abs())
        } else {
            let both = self.bound.re.max(self.bound.im) * radius + term.re.abs() + term.im.abs();
            Complex64::new(both, both)
        };
        // Track structural zero lanes so a real series on the real axis
        // does not always pay for the cancellation fallback.
        let (re, im) = self.support(step);
        self.real = re || term.re != 0.0;
        self.imag = im || term.im != 0.0;
    }

    fn support(&self, rotation: Complex64) -> (bool, bool) {
        let re = rotation.re != 0.0;
        let im = rotation.im != 0.0;
        (
            (self.real && re) || (self.imag && im),
            (self.imag && re) || (self.real && im),
        )
    }

    fn finish(self, len: usize, gain: Complex64) -> Option<ComplexScalar> {
        let result = gain * self.sum;
        let narrowed = ComplexScalar::new(result.re as Scalar, result.im as Scalar);
        // A final complex rotation can cancel one component of an otherwise
        // well-conditioned reverse polynomial. Check the output, not Q(1/z).
        let tolerance = 8.0 * (len as f64 + 1.0) * f64::EPSILON / f64::from(Scalar::EPSILON);
        let floor = if gain.im == 0. {
            self.bound * (tolerance * gain.re.abs())
        } else {
            let both =
                tolerance * self.bound.re.max(self.bound.im) * (gain.re.abs() + gain.im.abs());
            Complex64::new(both, both)
        };
        let (real, imag) = self.support(gain);
        let uncertainty = floor * f64::from(Scalar::EPSILON);
        if boundary::near_limit(narrowed)
            || boundary::near_midpoint(result.re, uncertainty.re)
            || boundary::near_midpoint(result.im, uncertainty.im)
            || (real && result.re.abs() <= floor.re)
            || (imag && result.im.abs() <= floor.im)
        {
            return None;
        }
        Some(narrowed)
    }
}

impl ValidatedSeries<'_> {
    pub(super) fn stable_pair<const SLOPE: bool>(
        &self,
        z: ComplexScalar,
    ) -> (ComplexScalar, ComplexScalar) {
        self.unscaled_pair::<SLOPE, true>(z)
    }

    pub(super) fn unscaled_pair<const SLOPE: bool, const STABLE: bool>(
        &self,
        z: ComplexScalar,
    ) -> (ComplexScalar, ComplexScalar) {
        let factor = ComplexScalar::new(1.0, 0.0);
        let (v, d) = self.scaled_pair::<SLOPE, STABLE>(z, widen(z), widen(factor), Terms::Dz);
        let exact = |terms| {
            boundary::recompute(self.coefficients, z, factor, terms)
                .unwrap_or(ComplexScalar::new(Scalar::NAN, Scalar::NAN))
        };
        (
            v.unwrap_or_else(|| exact(Terms::Value)),
            d.unwrap_or_else(|| exact(Terms::Dz)),
        )
    }

    pub(crate) fn stable_mellin<const SLOPE: bool>(
        &self,
        s: ComplexScalar,
        z: ComplexScalar,
        factor: ComplexScalar,
        start: Scalar,
        step: Scalar,
        index: usize,
    ) -> MellinResult<(ComplexScalar, ComplexScalar)> {
        self.mapped_mellin::<SLOPE, true>(s, z, factor, start, step, index)
    }

    pub(super) fn mapped_mellin<const SLOPE: bool, const STABLE: bool>(
        &self,
        s: ComplexScalar,
        z: ComplexScalar,
        factor: ComplexScalar,
        start: Scalar,
        step: Scalar,
        index: usize,
    ) -> MellinResult<(ComplexScalar, ComplexScalar)> {
        validate_z(z)?;
        // An impulse at t=0 has exp(s*t) = 1 and zero slope for the
        // entire mesh. Its support was checked once, not once per point.
        let k = self.coefficients.len() - 1;
        if self.last_only
            && k as u64 <= (1u64 << f64::MANTISSA_DIGITS)
            && crate::mellin::log_coordinate(start, step, k) == 0.
        {
            let w = self.weights.map_or(1., |weights| weights[k]);
            let v = boundary::origin_product(self.coefficients[k], w, step);
            return Ok((
                finite_output(v, "Mellin value", index)?,
                ComplexScalar::default(),
            ));
        }
        let physical = || {
            #[cfg(test)]
            super::COLD.with(|n| n.set(n.get() + 1));
            boundary::physical::<SLOPE>(self.coefficients, self.weights, s, start, step).ok_or(
                super::MellinError::NonFiniteOutput {
                    quantity: "Mellin value",
                    index,
                    // The norm overflowed before the phase was resolved.
                    re: Scalar::NAN,
                    im: Scalar::NAN,
                },
            )
        };
        // For a Mellin grid the primary input is s, not the rounded
        // shader point. Retain the physical tick until the final rounding.
        // A tiny rounded tick can be unusable on the shader while the
        // physical binary64 recurrence is well conditioned. Certify the
        // latter by its range and rounding error, not by series length.
        let radial = f64::from(s.re).abs();
        let origin = radial * f64::from(start);
        let drift = radial * f64::from(step) * self.coefficients.len().saturating_sub(1) as f64;
        // A grid crossing zero can cover more than 128 log units
        // while both endpoints are small. Test the observable range,
        // not just the unanchored span. Preserve the short-drift case.
        let bounded = origin.abs() <= 128. && (drift <= 128. || (origin + drift).abs() <= 128.);
        let (m, d) = if !bounded && super::needs_physical(factor, z, s, start, step) {
            (None, None)
        } else {
            let at = |x: Scalar| (widen(s) * f64::from(x)).exp();
            let origin = at(start) * f64::from(step);
            self.scaled_pair::<SLOPE, STABLE>(z, at(step), origin, Terms::Ds { start, step })
        };
        // A rounded-away prefactor does not imply a small final value.
        // On wide spans sum terms at their physical exponents, without
        // ever materializing a growing power of the shader tick.
        let (m, d, zeros) = if (s.re != 0. || s.im != 0.) && (m.is_none() || d.is_none()) {
            let (v, slope, zeros) = self.compensated::<SLOPE>(s, start, step, !bounded);
            (m.or(v), d.or(slope), zeros)
        } else {
            (m, d, StructuralZeros::default())
        };
        let (value, slope) = match (m, d) {
            (Some(v), Some(derivative)) => (v, derivative),
            _ => {
                let refined = crate::mellin::centered::refine::<SLOPE>(
                    self.coefficients,
                    self.weights,
                    s,
                    start,
                    step,
                    zeros,
                    &self.differences,
                );
                let actual = match refined {
                    Some(pair) => pair,
                    None => physical()?,
                };
                (m.unwrap_or(actual.0), d.unwrap_or(actual.1))
            }
        };
        Ok((
            finite_output(value, "Mellin value", index)?,
            finite_output(slope, "Mellin derivative", index)?,
        ))
    }

    // A long slice can have a large Horner bound even though individual
    // phases are well-conditioned. Sum independent, compensated terms.
    fn compensated<const SLOPE: bool>(
        &self,
        s: ComplexScalar,
        start: Scalar,
        step: Scalar,
        physical_radius: bool,
    ) -> (
        Option<ComplexScalar>,
        Option<ComplexScalar>,
        StructuralZeros,
    ) {
        let cis = |t: f64| {
            let (sin, cos) = t.sin_cos();
            Complex64::new(cos, sin)
        };
        let w = f64::from(s.im);
        let h = f64::from(step);
        let t0 = f64::from(start);
        let tick = w * h;
        let radial = f64::from(s.re);
        let origin = radial * t0;
        let angle = w * t0;
        let anchor = cis(angle);
        let gain = Complex64::new(if physical_radius { h } else { h * origin.exp() }, 0.);
        let mut v = Horner::default();
        let mut d = Horner::default();
        let mut rv = Complex64::default();
        let mut rd = Complex64::default();
        let add = |state: &mut Horner, rest: &mut Complex64, term: Complex64, norm: Complex64| {
            let sum = state.sum + term;
            let part = sum - state.sum;
            *rest += (state.sum - (sum - part)) + (term - part);
            state.sum = sum;
            state.bound += norm;
            state.real |= norm.re != 0.;
            state.imag |= norm.im != 0.;
        };
        // On an exactly centered lattice, Hermitian or anti-Hermitian
        // samples force one Fourier lane (and the opposite slope lane)
        // to vanish. Prove this on the unrounded weighted samples.
        let coefficient =
            |i: usize| widen(self.coefficients[i]) * self.weights.map_or(1., |ws| f64::from(ws[i]));
        // A quadrature grid can retain leading padding after trailing
        // zeroes have been dropped. Reflect the active support, not storage.
        let active = |&i: &usize| coefficient(i) != Complex64::default();
        let indices = 0..self.coefficients.len();
        let Some(first) = indices.clone().find(active) else {
            return (
                Some(ComplexScalar::default()),
                Some(ComplexScalar::default()),
                StructuralZeros::default(),
            );
        };
        let last = indices.rev().find(active).unwrap_or(first);
        let centered = radial == 0. && (first as f64 + last as f64).mul_add(h, 2. * t0) == 0.;
        let mut real = w == 0.;
        let mut imaginary = w == 0.;
        let mut hermitian = centered;
        let mut anti = centered;
        for i in first..=last {
            let c = coefficient(i);
            real &= c.im == 0.;
            imaginary &= c.re == 0.;
            if i - first <= (last - first) / 2 && (hermitian || anti) {
                let other = coefficient(last - (i - first)).conj();
                hermitian &= c == other;
                anti &= c == -other;
            }
            if c == Complex64::default() {
                continue;
            }
            let k = i as f64;
            // Keep the final rotation inside each term. At t=0 it is
            // exactly one, even when the origin and the tick are large.
            // Near zero the absolute phase has small *relative* error
            // (both binary32 products are exact before the FMA).
            let angle_k = k.mul_add(tick, angle);
            let rotor = if angle_k.abs() <= 1. {
                cis(angle_k)
            } else {
                // For large angles keep the low bits before reduction.
                let phase = k * tick;
                let tail = k.mul_add(tick, -phase);
                let mut z = cis(phase);
                if tail != 0. {
                    z *= cis(tail);
                }
                z * anchor
            };

            let radius = if radial == 0. {
                1.
            } else if physical_radius {
                // Both products of binary32 inputs are exact in f64.
                // FMA rounds just the combined exponent, even if its
                // two terms are huge and of opposite signs.
                let log_r = k.mul_add(radial * h, origin);
                if log_r > 256. {
                    return (None, None, StructuralZeros::default());
                }
                if log_r < -700. {
                    0.
                } else {
                    log_r.exp()
                }
            } else {
                // Like the angle, k times the radial step need not fit
                // exactly. Keep the low limb before taking the exponential.
                let delta = radial * h;
                let drift = k * delta;
                let low = k.mul_add(delta, -drift);
                if low == 0. {
                    drift.exp()
                } else {
                    drift.exp() * low.exp()
                }
            };
            // The product of two f32s has magnitude below 2^256.
            // Charge a conservative bound for an omitted decaying term:
            // even after multiplication by f64 epsilon this dominates
            // 2^257 * exp(-700). Keep its lane live at rounding ties.
            let norm = if radius == 0. {
                Complex64::new(1e-190, 1e-190)
            } else {
                // |sin(t)| <= min(1, |t|). Charge only the part that
                // can cross lanes; a large real DC term cannot obscure
                // a small imaginary coefficient or decaying tail.
                let cross = angle_k.abs().min(1.);
                let (r, i) = (c.re.abs(), c.im.abs());
                Complex64::new(r + cross * i, i + cross * r) * radius
            };
            let term = c * rotor * radius;
            add(&mut v, &mut rv, term, norm);
            if SLOPE {
                let t = k.mul_add(h, t0);
                add(&mut d, &mut rd, term * t, norm * t.abs());
            }
        }
        v.sum += rv;
        d.sum += rd;
        // In the physical branch allow for rounding an exponent
        // of magnitude up to 700 before exp, in addition to the
        // compensated sum's fixed number of operations per term.
        let allowance = if physical_radius { 96 } else { 4 };
        let finish = |mut x: Horner, real_zero: bool, imag_zero: bool| {
            // Below a quarter of the smallest subnormal the *entire*
            // lane rounds to zero, regardless of relative cancellation.
            // Larger sums still need the usual midpoint and range guards.
            let tiny = 0.25 * f64::from(Scalar::from_bits(1));
            x.real &= x.bound.re * gain.re >= tiny;
            x.imag &= x.bound.im * gain.re >= tiny;
            if !real_zero && !imag_zero {
                return x.finish(allowance, gain);
            }
            x.sum *= gain;
            x.bound *= gain.re.abs() + gain.im.abs();
            if real_zero {
                x.sum.re = 0.;
                x.real = false;
            }
            if imag_zero {
                x.sum.im = 0.;
                x.imag = false;
            }
            x.finish(allowance, Complex64::new(1., 0.))
        };
        let zeros = StructuralZeros {
            value: [anti || imaginary, hermitian || real],
            slope: [hermitian || imaginary, anti || real],
            reflection: centered.then_some(first + last),
        };
        (
            finish(v, zeros.value[0], zeros.value[1]),
            if SLOPE {
                finish(d, zeros.slope[0], zeros.slope[1])
            } else {
                Some(ComplexScalar::default())
            },
            zeros,
        )
    }

    fn scaled_pair<const SLOPE: bool, const STABLE: bool>(
        &self,
        point: ComplexScalar,
        z: Complex64,
        factor: Complex64,
        slope_terms: Terms,
    ) -> (Option<ComplexScalar>, Option<ComplexScalar>) {
        let degree = self.coefficients.len() - 1;
        let inverse =
            STABLE && degree > 1 && point.norm_sqr() > 1.0 && inverse_scale_is_safe(point, degree);
        let one = Complex64::new(1.0, 0.0);
        let step = if inverse { one / z } else { z };
        let radius = step.norm();
        let mut value = Horner::default();
        let mut slope = Horner::default();
        let mut push = |(k, &c): (usize, &ComplexScalar)| {
            let term = widen(c) * self.weights.map_or(1., |w| f64::from(w[k]));
            value.push(step, radius, term);
            if SLOPE {
                // P' starts at k=1. The Mellin slope instead has the same
                // powers as P, weighted by the sample coordinate t_k.
                let weight = match slope_terms {
                    Terms::Dz if k == 0 => return,
                    Terms::Dz => k as f64,
                    Terms::Ds { start, step } => {
                        (k as f64).mul_add(f64::from(step), f64::from(start))
                    }
                    Terms::Value => 1.0,
                };
                slope.push(step, radius, term * weight);
            }
        };
        let coefficients = self.coefficients.iter().enumerate();
        let mut power = one;
        let mut slope_power = one;
        if inverse {
            coefficients.for_each(&mut push);
            for _ in 1..degree {
                power *= z;
            }
            slope_power = power;
            power *= z;
            if matches!(slope_terms, Terms::Ds { .. }) {
                slope_power = power;
            }
        } else {
            coefficients.rev().for_each(&mut push);
        }
        let v = value.finish(self.coefficients.len(), power * factor);
        let d = if SLOPE {
            slope.finish(self.coefficients.len(), slope_power * factor)
        } else {
            Some(ComplexScalar::default())
        };
        (v, d)
    }
}
