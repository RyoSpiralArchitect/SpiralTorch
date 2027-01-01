// SPDX-License-Identifier: AGPL-3.0-or-later
// © 2025 Ryo ∴ SpiralArchitect (kishkavsesvit@icloud.com)
// Part of SpiralTorch — Licensed under AGPL-3.0-or-later.
// Unauthorized derivative works or closed redistribution prohibited under AGPL §13.

#![cfg_attr(
    not(test),
    deny(clippy::expect_used, clippy::panic, clippy::unwrap_used)
)]

use crate::mellin_types::{ComplexScalar, MellinError, MellinResult, Scalar, ZSpaceError};
use std::f32::consts::PI;

pub(crate) mod boundary;
mod stable;
use boundary::Terms;

pub type ZSpaceResult<T> = Result<T, ZSpaceError>;

/// Work with the polynomial degree, not the sampled lattice length. Trim only
/// after quadrature/windowing, and keep a constant for the zero polynomial.
pub(crate) fn effective_series(weighted: &[ComplexScalar]) -> &[ComplexScalar] {
    let len = weighted
        .iter()
        .rposition(|&c| c != ComplexScalar::new(0.0, 0.0))
        .map_or(weighted.len().min(1), |i| i + 1);
    &weighted[..len]
}

/// Both 1/z and the relative scaling of the first and last terms must fit
/// in normal f32 range. Test the exponent without first computing z^degree.
pub(crate) fn inverse_scale_is_safe(z: ComplexScalar, degree: usize) -> bool {
    let square = z.norm_sqr();
    square.is_normal()
        && (degree as f64) * f64::from(square).log2().abs() < 2.0 * f64::from(1 - Scalar::MIN_EXP)
}

pub(crate) struct ValidatedSeries<'a> {
    coefficients: &'a [ComplexScalar],
    weights: Option<&'a [Scalar]>,
    last_only: bool,
    // Lazily prepared from exactly these samples and weights, shared by every probe.
    differences: boundary::SampleDifferences,
}

impl<'a> ValidatedSeries<'a> {
    fn new(weighted: &'a [ComplexScalar]) -> MellinResult<Self> {
        if weighted.is_empty() {
            return Err(ZSpaceError::EmptySeries.into());
        }
        for (index, coefficient) in weighted.iter().enumerate() {
            if !complex_is_finite(*coefficient) {
                return Err(MellinError::NonFiniteSample { index });
            }
        }
        Ok(Self {
            coefficients: weighted,
            weights: None,
            differences: Default::default(),
            last_only: weighted[..weighted.len() - 1]
                .iter()
                .all(|&x| x == ComplexScalar::default()),
        })
    }

    pub(crate) fn for_inverse(weighted: &'a [ComplexScalar]) -> MellinResult<Self> {
        Self::new(effective_series(weighted))
    }

    // Only for a validated grid or validated raw samples. Keep the
    // weights separate until after widening, including in the cold path.
    pub(crate) fn quadrature(samples: &'a [ComplexScalar], weights: &'a [Scalar]) -> Self {
        debug_assert_eq!(samples.len(), weights.len());
        let n = samples
            .iter()
            .zip(weights)
            .rposition(|(&x, &w)| w != 0. && x != ComplexScalar::default())
            .map_or(1, |i| i + 1);
        Self {
            coefficients: &samples[..n],
            weights: Some(&weights[..n]),
            differences: Default::default(),
            last_only: samples[..n - 1]
                .iter()
                .zip(weights)
                .all(|(&x, &w)| w == 0. || x == ComplexScalar::default()),
        }
    }

    fn direct(&self, z: ComplexScalar) -> ComplexScalar {
        self.unscaled_pair::<false, false>(z).0
    }

    fn direct_with_derivative(&self, z: ComplexScalar) -> (ComplexScalar, ComplexScalar) {
        self.unscaled_pair::<true, false>(z)
    }

    /// The Mellin observable includes the origin and quadrature step. In
    /// particular, P and dP/dz need not fit in f32 on their own.
    pub(crate) fn direct_mellin<const SLOPE: bool>(
        &self,
        s: ComplexScalar,
        z: ComplexScalar,
        factor: ComplexScalar,
        start: Scalar,
        step: Scalar,
        index: usize,
    ) -> MellinResult<(ComplexScalar, ComplexScalar)> {
        self.mapped_mellin::<SLOPE, false>(s, z, factor, start, step, index)
    }
}

#[cfg(test)]
thread_local! {
    pub(crate) static COLD:std::cell::Cell<usize>=const {std::cell::Cell::new(0)};
    pub(crate) static DIFFERENCE_PREPARATIONS: std::cell::Cell<usize>=const {std::cell::Cell::new(0)};
}

// Compose dM/ds before narrowing. A finite result can have a start * P
// term outside the f32 range, even when the final prefactor is small.
#[cfg(any(feature = "wgpu", test))]
pub(crate) fn mellin_slope(
    start: Scalar,
    step: Scalar,
    prefactor: ComplexScalar,
    z: ComplexScalar,
    p: ComplexScalar,
    dpdz: ComplexScalar,
    weighted: &[ComplexScalar],
) -> ComplexScalar {
    let wide = |c: ComplexScalar| num_complex::Complex64::new(f64::from(c.re), f64::from(c.im));
    let (a, b) = (
        wide(p) * f64::from(start),
        wide(z) * f64::from(step) * wide(dpdz),
    );
    let cancels = |x: f64, y: f64| {
        let size = x.abs() + y.abs();
        size > 0.0 && (x + y).abs() <= 32.0 * f64::from(Scalar::EPSILON) * size
    };
    // P and P' have each been rounded to f32. Near cancellation, use the
    // actual lattice coordinate per sample instead of amplifying their error.
    // This final host-side correction also covers GPU-produced series.
    let (t, d) = (wide(z), wide(dpdz));
    if cancels(a.re, b.re)
        || cancels(a.im, b.im)
        || cancels(t.re * d.re, -t.im * d.im)
        || cancels(t.re * d.im, t.im * d.re)
    {
        if let Some(resolved) =
            boundary::recompute(weighted, z, prefactor, Terms::Ds { start, step })
        {
            return resolved;
        }
    }
    let slope = wide(prefactor) * (a + b);
    boundary::resolve(
        ComplexScalar::new(slope.re as Scalar, slope.im as Scalar),
        weighted,
        z,
        prefactor,
        Terms::Ds { start, step },
    )
}

#[inline]
fn complex_is_finite(value: ComplexScalar) -> bool {
    value.re.is_finite() && value.im.is_finite()
}

#[inline]
fn validate_z(z: ComplexScalar) -> MellinResult<()> {
    if complex_is_finite(z) {
        Ok(())
    } else {
        Err(MellinError::NonFiniteZ { re: z.re, im: z.im })
    }
}

#[inline]
pub(crate) fn finite_output(
    value: ComplexScalar,
    quantity: &'static str,
    index: usize,
) -> MellinResult<ComplexScalar> {
    if complex_is_finite(value) {
        Ok(value)
    } else {
        Err(MellinError::NonFiniteOutput {
            quantity,
            index,
            re: value.re,
            im: value.im,
        })
    }
}

#[inline]
pub(crate) fn finite_scalar_output(
    value: Scalar,
    quantity: &'static str,
    index: usize,
) -> MellinResult<Scalar> {
    if value.is_finite() {
        Ok(value)
    } else {
        Err(MellinError::NonFiniteScalarOutput {
            quantity,
            index,
            value,
        })
    }
}

#[inline]
fn finite_outputs(
    value: ComplexScalar,
    derivative: ComplexScalar,
    index: usize,
) -> MellinResult<(ComplexScalar, ComplexScalar)> {
    Ok((
        finite_output(value, "series value", index)?,
        finite_output(derivative, "series derivative", index)?,
    ))
}

/// Window functions applied to trapezoidal weights on a log lattice.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum LogLatticeWindow {
    /// No tapering (rectangular window).
    #[default]
    Rectangular,
    /// Hann taper for endpoint leakage suppression.
    Hann,
    /// Tukey (tapered cosine) window with a fixed alpha=0.5.
    Tukey,
    /// Blackman window.
    Blackman,
}

impl LogLatticeWindow {
    #[inline]
    pub fn apply(self, weights: &mut [Scalar]) {
        match self {
            LogLatticeWindow::Rectangular => {}
            LogLatticeWindow::Hann => {
                if weights.len() <= 2 {
                    return;
                }
                let denom = (weights.len() - 1) as Scalar;
                for (idx, w) in weights.iter_mut().enumerate() {
                    let phase = 2.0 * PI * idx as Scalar / denom;
                    let hann = 0.5 * (1.0 - phase.cos());
                    *w *= hann;
                }
            }
            LogLatticeWindow::Tukey => {
                if weights.len() <= 2 {
                    return;
                }
                let alpha: Scalar = 0.5;
                if alpha <= 0.0 {
                    return;
                }
                if alpha >= 1.0 {
                    LogLatticeWindow::Hann.apply(weights);
                    return;
                }
                let denom = (weights.len() - 1) as Scalar;
                let edge = alpha / 2.0;
                for (idx, w) in weights.iter_mut().enumerate() {
                    let x = idx as Scalar / denom;
                    let tukey = if x < edge {
                        0.5 * (1.0 + (PI * (2.0 * x / alpha - 1.0)).cos())
                    } else if x <= 1.0 - edge {
                        1.0
                    } else {
                        0.5 * (1.0 + (PI * (2.0 * x / alpha - 2.0 / alpha + 1.0)).cos())
                    };
                    *w *= tukey;
                }
            }
            LogLatticeWindow::Blackman => {
                if weights.len() <= 2 {
                    return;
                }
                let denom = (weights.len() - 1) as Scalar;
                for (idx, w) in weights.iter_mut().enumerate() {
                    let phase = 2.0 * PI * idx as Scalar / denom;
                    let blackman = 0.42 - 0.5 * phase.cos() + 0.08 * (2.0 * phase).cos();
                    *w *= blackman;
                }
            }
        }
    }
}

/// Compute trapezoidal-rule weights for a log-uniform lattice.
#[inline]
pub fn trapezoidal_weights(len: usize) -> ZSpaceResult<Vec<Scalar>> {
    trapezoidal_weights_in(len, LogLatticeWindow::Rectangular, false, Vec::new())
}

/// Compute trapezoidal-rule weights and optionally apply a window + sum-preserving renormalisation.
///
/// If `preserve_sum=true`, the windowed weights are scaled so that their sum matches the
/// original trapezoidal sum (preserving the constant-function integral in the log domain).
#[inline]
pub fn trapezoidal_weights_windowed(
    len: usize,
    window: LogLatticeWindow,
    preserve_sum: bool,
) -> ZSpaceResult<Vec<Scalar>> {
    trapezoidal_weights_in(len, window, preserve_sum, Vec::new())
}

pub(crate) fn trapezoidal_weights_in(
    len: usize,
    window: LogLatticeWindow,
    preserve_sum: bool,
    mut weights: Vec<Scalar>,
) -> ZSpaceResult<Vec<Scalar>> {
    if len == 0 {
        return Err(ZSpaceError::EmptySamples);
    }
    debug_assert!(weights.is_empty());
    weights.resize(len, 1.);
    if len > 1 {
        weights[0] = 0.5;
        weights[len - 1] = 0.5;
    }
    if window == LogLatticeWindow::Rectangular {
        return Ok(weights);
    }

    window.apply(&mut weights);
    if preserve_sum {
        // Summing unit weights in binary32 stalls at 2^24.
        let base_sum = (len - 1).max(1) as f64;
        let sum: f64 = weights.iter().map(|&w| f64::from(w)).sum();
        if sum > f64::from(Scalar::EPSILON) {
            let scale = base_sum / sum;
            for w in &mut weights {
                *w = (f64::from(*w) * scale) as Scalar;
            }
        }
    }
    Ok(weights)
}

/// Map Mellin abscissa data to the Z-plane representation.
#[inline]
pub fn mellin_log_lattice_prefactor(
    log_start: Scalar,
    log_step: Scalar,
    s: ComplexScalar,
) -> MellinResult<(ComplexScalar, ComplexScalar)> {
    if !(log_step.is_finite() && log_step > 0.0) {
        return Err(MellinError::InvalidLogStep);
    }
    if !log_start.is_finite() {
        return Err(MellinError::InvalidLogStart);
    }
    if !complex_is_finite(s) {
        return Err(MellinError::NonFiniteAbscissa { re: s.re, im: s.im });
    }

    // Form the two products in binary64 before reducing the phase. Two
    // finite binary32 factors can overflow or lose whole radians in f32.
    let map = |t: Scalar, scale: Scalar| {
        let t = f64::from(t);
        let phase = f64::from(s.im) * t;
        let amplitude = (f64::from(s.re) * t).exp() * f64::from(scale);
        let (sin, cos) = phase.sin_cos();
        ComplexScalar::new((amplitude * cos) as Scalar, (amplitude * sin) as Scalar)
    };
    let prefactor = finite_output(map(log_start, log_step), "Mellin prefactor", 0)?;
    let z = finite_output(map(log_step, 1.), "Z-plane mapping", 0)?;
    Ok((prefactor, z))
}

// Only callers evaluating the full observable can recover an overflowing
// lattice factor. Mark it like an underflow so needs_physical uses the
// input coordinates. The public mapping API still rejects either overflow.
pub(crate) fn observable_lattice(
    start: Scalar,
    step: Scalar,
    s: ComplexScalar,
) -> MellinResult<(ComplexScalar, ComplexScalar)> {
    match mellin_log_lattice_prefactor(start, step, s) {
        Err(MellinError::NonFiniteOutput {
            quantity: "Mellin prefactor" | "Z-plane mapping",
            ..
        }) => Ok((ComplexScalar::default(), ComplexScalar::default())),
        pair => pair,
    }
}

pub(crate) fn needs_physical(
    prefactor: ComplexScalar,
    z: ComplexScalar,
    s: ComplexScalar,
    _start: Scalar,
    step: Scalar,
) -> bool {
    // A large angle alone does not lose bits: both coordinates are
    // products of two binary32 inputs formed in binary64.
    // The true radial tick can survive cancellation even when exp(x)
    // rounded to one. Compute its increment directly on tight grids.
    let radial = f64::from(s.re).abs() * f64::from(step);
    let tiny_tick = (radial > 0. && radial < f64::from(Scalar::EPSILON))
        || (s.im != 0. && f64::from(s.im).abs() * f64::from(step) < f64::from(Scalar::EPSILON));
    tiny_tick
        || [prefactor, z]
            .iter()
            .any(|v| v.re.abs().max(v.im.abs()) < Scalar::MIN_POSITIVE)
}

// Re-evaluate the *observable* when a later factor can magnify a lost
// binary32 lane. A zero component alone is not evidence that it vanished:
// real-valued evaluation commonly has an identically zero imaginary lane.
#[cfg(any(feature = "wgpu", test))]
pub(crate) fn needs_wide_intermediate(
    p: ComplexScalar,
    dp: ComplexScalar,
    z: ComplexScalar,
    factor: ComplexScalar,
    start: Scalar,
    step: Scalar,
    slope: bool,
) -> bool {
    let gain = f64::from(factor.re).abs() + f64::from(factor.im).abs();
    let z_abs = f64::from(z.re).abs() + f64::from(z.im).abs();
    let small = |x: ComplexScalar| {
        x.re.is_subnormal() || x.im.is_subnormal() || x == ComplexScalar::default()
    };
    let rotates = factor.im != 0. || z.im != 0.;
    let vulnerable = |x: ComplexScalar| small(x) || (rotates && (x.re == 0. || x.im == 0.));
    (gain > 1. && vulnerable(p))
        || (slope
            && ((gain * f64::from(start.abs()) > 1. && vulnerable(p))
                || (gain * f64::from(step) * z_abs > 1. && vulnerable(dp))))
}

/// Evaluate a weighted Z-transform at the point `z`.
pub fn weighted_z_transform(
    samples: &[ComplexScalar],
    weights: &[Scalar],
    z: ComplexScalar,
) -> MellinResult<ComplexScalar> {
    let weighted = prepare_weighted_series(samples, weights)?;
    evaluate_weighted_series(&weighted, z)
}

/// Evaluate a weighted Z-transform and its derivative with respect to `z`.
///
/// Returns `(value, d_value_dz)`.
pub fn weighted_z_transform_with_derivative(
    samples: &[ComplexScalar],
    weights: &[Scalar],
    z: ComplexScalar,
) -> MellinResult<(ComplexScalar, ComplexScalar)> {
    let weighted = prepare_weighted_series(samples, weights)?;
    evaluate_weighted_series_with_derivative(&weighted, z)
}

/// Evaluate the weighted Z-transform at multiple `z` points.
pub fn weighted_z_transform_many(
    samples: &[ComplexScalar],
    weights: &[Scalar],
    z_values: &[ComplexScalar],
) -> MellinResult<Vec<ComplexScalar>> {
    let weighted = prepare_weighted_series(samples, weights)?;
    evaluate_weighted_series_many(&weighted, z_values)
}

/// Evaluate the weighted Z-transform and `d/dz` derivative at multiple `z` points.
///
/// Returns `(values, d_values_dz)`.
pub fn weighted_z_transform_many_with_derivative(
    samples: &[ComplexScalar],
    weights: &[Scalar],
    z_values: &[ComplexScalar],
) -> MellinResult<(Vec<ComplexScalar>, Vec<ComplexScalar>)> {
    let weighted = prepare_weighted_series(samples, weights)?;
    evaluate_weighted_series_many_with_derivative(&weighted, z_values)
}

/// Precompute the weighted power-series coefficients for Z-plane evaluations.
#[inline]
pub fn prepare_weighted_series(
    samples: &[ComplexScalar],
    weights: &[Scalar],
) -> ZSpaceResult<Vec<ComplexScalar>> {
    prepare_weighted_in(samples, weights, Vec::new())
}

pub(crate) fn prepare_weighted_in(
    samples: &[ComplexScalar],
    weights: &[Scalar],
    mut weighted: Vec<ComplexScalar>,
) -> ZSpaceResult<Vec<ComplexScalar>> {
    validate_inputs(samples, weights)?;
    debug_assert!(weighted.is_empty());
    weighted.reserve_exact(samples.len());
    for (index, (sample, &weight)) in samples.iter().zip(weights.iter()).enumerate() {
        let coefficient = *sample * ComplexScalar::new(weight, 0.0);
        if !complex_is_finite(coefficient) {
            return Err(ZSpaceError::NonFiniteWeightedCoeff {
                index,
                re: coefficient.re,
                im: coefficient.im,
            });
        }
        weighted.push(coefficient);
    }
    Ok(weighted)
}

fn validate_inputs(samples: &[ComplexScalar], weights: &[Scalar]) -> ZSpaceResult<()> {
    if samples.is_empty() {
        return Err(ZSpaceError::EmptySamples);
    }
    if samples.len() != weights.len() {
        return Err(ZSpaceError::WeightLengthMismatch {
            samples: samples.len(),
            weights: weights.len(),
        });
    }

    for (index, (sample, &weight)) in samples.iter().zip(weights.iter()).enumerate() {
        if !weight.is_finite() {
            return Err(ZSpaceError::NonFiniteWeight {
                index,
                value: weight,
            });
        }
        if !complex_is_finite(*sample) {
            return Err(ZSpaceError::NonFiniteSampleCoeff { index });
        }
    }
    Ok(())
}

/// Evaluate a weighted power series using the precomputed coefficients.
pub fn evaluate_weighted_series(
    weighted: &[ComplexScalar],
    z: ComplexScalar,
) -> MellinResult<ComplexScalar> {
    let series = ValidatedSeries::new(weighted)?;
    validate_z(z)?;
    finite_output(series.direct(z), "series value", 0)
}

/// Evaluate a weighted power series and its derivative with respect to `z`.
///
/// Returns `(value, d_value_dz)`.
pub fn evaluate_weighted_series_with_derivative(
    weighted: &[ComplexScalar],
    z: ComplexScalar,
) -> MellinResult<(ComplexScalar, ComplexScalar)> {
    let series = ValidatedSeries::new(weighted)?;
    validate_z(z)?;
    let (value, derivative) = series.direct_with_derivative(z);
    finite_outputs(value, derivative, 0)
}

/// Evaluate the weighted power series at multiple `z` values.
pub fn evaluate_weighted_series_many(
    weighted: &[ComplexScalar],
    z_values: &[ComplexScalar],
) -> MellinResult<Vec<ComplexScalar>> {
    if weighted.is_empty() {
        return Err(ZSpaceError::EmptySeries.into());
    }
    if z_values.is_empty() {
        return Err(ZSpaceError::EmptyZValues.into());
    }
    let series = ValidatedSeries::new(weighted)?;

    let mut out = Vec::with_capacity(z_values.len());
    for (index, &z) in z_values.iter().enumerate() {
        validate_z(z)?;
        out.push(finite_output(series.direct(z), "series value", index)?);
    }
    Ok(out)
}

/// Evaluate the weighted power series and `d/dz` derivative at multiple `z` values.
///
/// Returns `(values, d_values_dz)`.
pub fn evaluate_weighted_series_many_with_derivative(
    weighted: &[ComplexScalar],
    z_values: &[ComplexScalar],
) -> MellinResult<(Vec<ComplexScalar>, Vec<ComplexScalar>)> {
    if weighted.is_empty() {
        return Err(ZSpaceError::EmptySeries.into());
    }
    if z_values.is_empty() {
        return Err(ZSpaceError::EmptyZValues.into());
    }
    let series = ValidatedSeries::new(weighted)?;

    let mut values = Vec::with_capacity(z_values.len());
    let mut derivatives = Vec::with_capacity(z_values.len());
    for (index, &z) in z_values.iter().enumerate() {
        validate_z(z)?;
        let (value, derivative) = series.direct_with_derivative(z);
        let (value, derivative) = finite_outputs(value, derivative, index)?;
        values.push(value);
        derivatives.push(derivative);
    }
    Ok((values, derivatives))
}

/// Evaluate a weighted power series using the inverse-polynomial representation.
///
/// Evaluates the reversed polynomial at `1/z` and rescales it by the
/// effective degree. Uses widened direct Horner inside the unit disk, for
/// linear series, and where inverse rescaling risks a range error.
pub fn evaluate_weighted_series_inverse(
    weighted: &[ComplexScalar],
    z: ComplexScalar,
) -> MellinResult<ComplexScalar> {
    let series = ValidatedSeries::for_inverse(weighted)?;
    validate_z(z)?;
    finite_output(series.stable_pair::<false>(z).0, "series value", 0)
}

/// Evaluate a weighted power series and its `d/dz` derivative using the inverse-polynomial representation.
///
/// Returns `(value, d_value_dz)`.
pub fn evaluate_weighted_series_with_derivative_inverse(
    weighted: &[ComplexScalar],
    z: ComplexScalar,
) -> MellinResult<(ComplexScalar, ComplexScalar)> {
    let series = ValidatedSeries::for_inverse(weighted)?;
    validate_z(z)?;
    let (value, derivative) = series.stable_pair::<true>(z);
    finite_outputs(value, derivative, 0)
}

/// Evaluate a weighted power series using a stable strategy:
/// direct Horner for `|z| <= 1`, guarded inverse evaluation for `|z| > 1`.
pub fn evaluate_weighted_series_stable(
    weighted: &[ComplexScalar],
    z: ComplexScalar,
) -> MellinResult<ComplexScalar> {
    evaluate_weighted_series_inverse(weighted, z)
}

/// Evaluate a weighted power series and its derivative using the stable strategy.
///
/// Returns `(value, d_value_dz)`.
pub fn evaluate_weighted_series_with_derivative_stable(
    weighted: &[ComplexScalar],
    z: ComplexScalar,
) -> MellinResult<(ComplexScalar, ComplexScalar)> {
    evaluate_weighted_series_with_derivative_inverse(weighted, z)
}

/// Evaluate the weighted power series at multiple `z` values using the stable strategy.
pub fn evaluate_weighted_series_many_stable(
    weighted: &[ComplexScalar],
    z_values: &[ComplexScalar],
) -> MellinResult<Vec<ComplexScalar>> {
    if weighted.is_empty() {
        return Err(ZSpaceError::EmptySeries.into());
    }
    if z_values.is_empty() {
        return Err(ZSpaceError::EmptyZValues.into());
    }
    let series = ValidatedSeries::for_inverse(weighted)?;

    let mut out = Vec::with_capacity(z_values.len());
    for (index, &z) in z_values.iter().enumerate() {
        validate_z(z)?;
        let value = series.stable_pair::<false>(z).0;
        out.push(finite_output(value, "series value", index)?);
    }
    Ok(out)
}

/// Evaluate the weighted power series and `d/dz` derivative at multiple `z` values using the stable strategy.
///
/// Returns `(values, d_values_dz)`.
pub fn evaluate_weighted_series_many_with_derivative_stable(
    weighted: &[ComplexScalar],
    z_values: &[ComplexScalar],
) -> MellinResult<(Vec<ComplexScalar>, Vec<ComplexScalar>)> {
    if weighted.is_empty() {
        return Err(ZSpaceError::EmptySeries.into());
    }
    if z_values.is_empty() {
        return Err(ZSpaceError::EmptyZValues.into());
    }
    let series = ValidatedSeries::for_inverse(weighted)?;

    let mut values = Vec::with_capacity(z_values.len());
    let mut derivatives = Vec::with_capacity(z_values.len());
    for (index, &z) in z_values.iter().enumerate() {
        validate_z(z)?;
        let (value, derivative) = series.stable_pair::<true>(z);
        let (value, derivative) = finite_outputs(value, derivative, index)?;
        values.push(value);
        derivatives.push(derivative);
    }

    Ok((values, derivatives))
}

/// Evaluate the Mellin transform on a log-uniform grid via Z-plane series.
pub fn mellin_transform_via_z(
    log_start: Scalar,
    log_step: Scalar,
    samples: &[ComplexScalar],
    s: ComplexScalar,
) -> MellinResult<ComplexScalar> {
    let weights = trapezoidal_weights(samples.len())?;
    let (prefactor, z) = observable_lattice(log_start, log_step, s)?;
    validate_inputs(samples, &weights)?;
    ValidatedSeries::quadrature(samples, &weights)
        .direct_mellin::<false>(s, z, prefactor, log_start, log_step, 0)
        .map(|pair| pair.0)
}

/// Evaluate the Mellin transform via Z-plane series and return `d/ds`.
///
/// Returns `(M(s), dM/ds)`.
pub fn mellin_transform_via_z_with_derivative(
    log_start: Scalar,
    log_step: Scalar,
    samples: &[ComplexScalar],
    s: ComplexScalar,
) -> MellinResult<(ComplexScalar, ComplexScalar)> {
    let weights = trapezoidal_weights(samples.len())?;
    let (prefactor, z) = observable_lattice(log_start, log_step, s)?;

    validate_inputs(samples, &weights)?;
    ValidatedSeries::quadrature(samples, &weights)
        .direct_mellin::<true>(s, z, prefactor, log_start, log_step, 0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fmt::Debug;

    #[test]
    fn replay_review_dense_dc_separates_lanes_only_on_the_physical_axis() {
        use crate::mellin::MellinLogGrid;
        let c = ComplexScalar::new;
        let h = 1. / 256.;
        for (len, pad, reverse, shift) in [
            (131, 0, false, false),
            (132, 2, true, false),
            (133, 3, true, true),
            (134, 0, false, true),
        ] {
            let axis = (2 * pad + len - 1) as f32;
            let center = -axis * h * 0.5;
            let start = if shift { center.next_up() } else { center };
            let mut a = vec![c(0., 0.); len + 2 * pad];
            // Hermitian background. Swap the two value and slope lanes
            // by rotating the whole series by i on the reverse runs.
            for j in 0..len {
                a[pad + j] = c(1., (2. * j as f32 - (len - 1) as f32) / 256.);
            }
            for (v, d) in a[pad + 1..=pad + 7]
                .iter_mut()
                .zip([1., -6., 15., -20., 15., -6., 1.])
            {
                v.re += d / 32.;
            }
            if reverse {
                a.reverse();
                for z in &mut a {
                    *z = c(-z.im, z.re);
                }
            }
            let b = vec![c(0., 0.); a.len()];
            let g = MellinLogGrid::new(start, h, a.clone()).unwrap();
            let t = MellinLogGrid::new(start, h, b.clone()).unwrap();
            let points = [c(0., 1. / 65536.), c(0., -0.0625), c(0.03125, 0.125)];
            let p = g.plan_many(&points).unwrap();
            let (values, slopes) = g.evaluate_plan_with_derivative_stable(&p).unwrap();
            for (i, &s) in points.iter().enumerate() {
                let exact = boundary::physical::<true>(&a, Some(g.weights()), s, start, h).unwrap();
                assert_eq!((values[i], slopes[i]), exact, "len={len} s={s:?}");
            }
            let (loss, grad, _) =
                boundary::training(&a, &b, g.weights(), t.weights(), &points[..2], start, h)
                    .unwrap();
            let p = g.plan_many(&points[..2]).unwrap();
            assert_eq!(
                g.l2_loss_grad_plan_match_grid(&p, &t).unwrap(),
                (loss, grad),
                "len={len}"
            );
        }
    }

    #[test]
    fn replay_review_conjugate_high_tick_does_not_alias_dc() {
        use crate::mellin::MellinLogGrid;
        let c = ComplexScalar::new;
        let h = 1. / 256.;
        let start = -0.375;
        let points = [
            c(0., 804.25),
            c(0., 0.125),
            c(0., -804.25),
            c(0.03125, 1608.5),
            c(-0.03125, -804.),
            c(0.03125, 0.125),
        ];
        for n in [20, 21, 132, 133] {
            // Two shifted copies of (1-z^2)^8, plus a nonzero remainder.
            // Alternate between the two poles on the same prepared series.
            let mut a = vec![c(0., 0.); n];
            for (j, b) in [1., -8., 28., -56., 70., -56., 28., -8., 1.]
                .into_iter()
                .enumerate()
            {
                a[1 + 2 * j].re = b;
                a[n - 2 - 2 * j].im = b * 0.25;
            }
            a[0] = c(2f32.powi(-92), -2f32.powi(-95));
            let g = MellinLogGrid::new(start, h, a.clone()).unwrap();
            let y = vec![c(0., 0.); n];
            let p = g.plan_many(&points).unwrap();
            let w = g.weights();
            let (values, slopes) = g.evaluate_plan_with_derivative_stable(&p).unwrap();
            for ((v, d), s) in values.iter().zip(&slopes).zip(points) {
                let exact = boundary::physical::<true>(&a, Some(w), s, start, h).unwrap();
                assert_eq!((*v, *d), exact, "n={n} s={s:?}");
            }
            let (loss, grad, _) = boundary::training(&a, &y, w, w, &points, start, h).unwrap();
            let t = MellinLogGrid::new(start, h, y).unwrap();
            assert_eq!(
                g.l2_loss_grad_plan_match_grid(&p, &t).unwrap(),
                (loss, grad),
                "n={n}"
            );
        }
    }

    // A nonzero remainder must survive, even when it is below the
    // resolution of a binary64 sum over the unfactored row.
    #[test]
    fn replay_review_distributed_value_and_slope_keep_remainders() {
        let c = ComplexScalar::new;
        let h = 1. / 256.;
        let small = 2f32.powi(-73);
        for mixed in [false, true] {
            let mut a = vec![c(small, -small * 0.25)];
            for _ in 0..20 {
                a.extend(
                    [1., -6., 15., -20., 15., -6., 1.]
                        .map(|x| c(x, if mixed { -0.75 * x } else { 0. })),
                );
            }
            a.push(c(-small * 0.125, small));
            let w = trapezoidal_weights(a.len()).unwrap();
            let series = ValidatedSeries::quadrature(&a, &w);
            for s in [c(0., 0.), c(0.03125, 0.0625), c(-0.25, -0.5), c(0., 0.125)] {
                let exact = boundary::physical::<true>(&a, Some(&w), s, -0.375, h).unwrap();
                let got = crate::mellin::centered::refine::<true>(
                    &a,
                    Some(&w),
                    s,
                    -0.375,
                    h,
                    Default::default(),
                    &series.differences,
                )
                .unwrap();
                assert_eq!(got, exact, "mixed={mixed} s={s:?}");
                let value = crate::mellin::centered::refine::<false>(
                    &a,
                    Some(&w),
                    s,
                    -0.375,
                    h,
                    Default::default(),
                    &series.differences,
                )
                .unwrap();
                assert_eq!(value.0, exact.0);
            }
            assert!(series.differences.direct[0].get().unwrap().is_some());
        }
    }

    fn assert_non_finite_output<T: Debug>(
        result: MellinResult<T>,
        expected_quantity: &'static str,
        expected_index: usize,
    ) {
        match result {
            Err(MellinError::NonFiniteOutput {
                quantity, index, ..
            }) => {
                assert_eq!(quantity, expected_quantity);
                assert_eq!(index, expected_index);
            }
            other => panic!("expected NonFiniteOutput, got {other:?}"),
        }
    }

    #[test]
    fn trapezoidal_weights_match_manual() {
        let single = trapezoidal_weights(1).unwrap();
        assert_eq!(single, vec![1.0]);

        let weights = trapezoidal_weights(4).unwrap();
        assert_eq!(weights, vec![0.5, 1.0, 1.0, 0.5]);
    }

    #[test]
    fn weighted_z_transform_reduces_to_polynomial() {
        let samples = [
            ComplexScalar::new(1.0, 0.0),
            ComplexScalar::new(2.0, 0.0),
            ComplexScalar::new(-1.0, 0.0),
        ];
        let weights = vec![1.0, 1.0, 1.0];
        let z = ComplexScalar::new(0.5, 0.5);
        let value = weighted_z_transform(&samples, &weights, z).unwrap();
        let expected = samples[0] + samples[1] * z + samples[2] * z * z;
        let diff = (value - expected).norm();
        assert!(diff < 1e-6, "diff={}", diff);
    }

    #[test]
    fn weighted_series_derivative_matches_manual_polynomial() {
        let weighted = [
            ComplexScalar::new(1.0, -0.5),
            ComplexScalar::new(2.0, 0.25),
            ComplexScalar::new(-1.0, 0.75),
        ];
        let z = ComplexScalar::new(0.3, -0.4);

        let (value, deriv) = evaluate_weighted_series_with_derivative(&weighted, z).unwrap();
        let expected_value = weighted[0] + weighted[1] * z + weighted[2] * z * z;
        let expected_deriv = weighted[1] + ComplexScalar::new(2.0, 0.0) * weighted[2] * z;

        assert!(
            (value - expected_value).norm() < 1e-6,
            "value diff={}",
            (value - expected_value).norm()
        );
        assert!(
            (deriv - expected_deriv).norm() < 1e-6,
            "deriv diff={}",
            (deriv - expected_deriv).norm()
        );
    }

    #[test]
    fn weighted_series_derivative_len1_is_zero() {
        let weighted = [ComplexScalar::new(1.0, 2.0)];
        let z = ComplexScalar::new(0.7, -0.1);
        let (value, deriv) = evaluate_weighted_series_with_derivative(&weighted, z).unwrap();
        assert!((value - weighted[0]).norm() < 1e-6);
        assert!(deriv.norm() < 1e-6);
    }

    #[test]
    fn inverse_derivative_at_zero_uses_first_two_coefficients() {
        let weighted = [
            ComplexScalar::new(1.0, 2.0),
            ComplexScalar::new(3.0, 4.0),
            ComplexScalar::new(5.0, 6.0),
        ];
        let (value, derivative) = evaluate_weighted_series_with_derivative_inverse(
            &weighted,
            ComplexScalar::new(0.0, 0.0),
        )
        .unwrap();
        assert_eq!(value, weighted[0]);
        assert_eq!(derivative, weighted[1]);
    }

    #[test]
    fn replay_review_normalization_tukey_mass() {
        let intervals = 1 << 25;
        let w = trapezoidal_weights_windowed(intervals + 1, LogLatticeWindow::Tukey, true).unwrap();
        let constant = w.iter().map(|&x| f64::from(x)).sum::<f64>() / intervals as f64;
        assert!(
            (constant - 1.).abs() <= f64::from(Scalar::EPSILON),
            "{constant}"
        );
    }

    #[test]
    fn trapezoidal_weights_windowed_preserve_sum_matches_expected() {
        fn assert_weights_close(actual: &[Scalar], expected: &[Scalar], tol: Scalar) {
            assert_eq!(actual.len(), expected.len());
            for (idx, (&lhs, &rhs)) in actual.iter().zip(expected.iter()).enumerate() {
                let diff = (lhs - rhs).abs();
                assert!(
                    diff < tol,
                    "idx={} lhs={} rhs={} diff={} tol={}",
                    idx,
                    lhs,
                    rhs,
                    diff,
                    tol
                );
            }
        }

        let base = trapezoidal_weights(4).unwrap();
        assert_eq!(base, vec![0.5, 1.0, 1.0, 0.5]);

        let rect = trapezoidal_weights_windowed(4, LogLatticeWindow::Rectangular, true).unwrap();
        assert_eq!(rect, base);

        let hann_no_preserve =
            trapezoidal_weights_windowed(4, LogLatticeWindow::Hann, false).unwrap();
        assert_weights_close(&hann_no_preserve, &[0.0, 0.75, 0.75, 0.0], 1e-6);

        let hann_preserve = trapezoidal_weights_windowed(4, LogLatticeWindow::Hann, true).unwrap();
        assert_weights_close(&hann_preserve, &[0.0, 1.5, 1.5, 0.0], 1e-6);

        let tukey_no_preserve =
            trapezoidal_weights_windowed(5, LogLatticeWindow::Tukey, false).unwrap();
        assert_weights_close(&tukey_no_preserve, &[0.0, 1.0, 1.0, 1.0, 0.0], 1e-6);

        let tukey_preserve =
            trapezoidal_weights_windowed(5, LogLatticeWindow::Tukey, true).unwrap();
        assert_weights_close(
            &tukey_preserve,
            &[0.0, 4.0 / 3.0, 4.0 / 3.0, 4.0 / 3.0, 0.0],
            1e-5,
        );

        let blackman_no_preserve =
            trapezoidal_weights_windowed(5, LogLatticeWindow::Blackman, false).unwrap();
        assert_weights_close(&blackman_no_preserve, &[0.0, 0.34, 1.0, 0.34, 0.0], 1e-5);

        let blackman_preserve =
            trapezoidal_weights_windowed(5, LogLatticeWindow::Blackman, true).unwrap();
        assert_weights_close(
            &blackman_preserve,
            &[0.0, 0.8095238, 2.3809524, 0.8095238, 0.0],
            1e-5,
        );
    }

    #[test]
    fn mellin_via_z_matches_direct_series() {
        let samples = vec![
            ComplexScalar::new(1.0, 0.0),
            ComplexScalar::new(0.5, 0.0),
            ComplexScalar::new(0.25, 0.0),
        ];
        let log_start = -2.0f32;
        let log_step = 0.5f32;
        let s = ComplexScalar::new(1.2, 0.7);

        let direct = {
            let mut acc = ComplexScalar::new(0.0, 0.0);
            for (idx, &sample) in samples.iter().enumerate() {
                let weight = if idx == 0 || idx + 1 == samples.len() {
                    0.5
                } else {
                    1.0
                };
                let t = log_start + log_step * idx as f32;
                let kernel = (s * ComplexScalar::new(t, 0.0)).exp();
                acc += sample * ComplexScalar::new(weight, 0.0) * kernel;
            }
            acc * ComplexScalar::new(log_step, 0.0)
        };

        let via_z = mellin_transform_via_z(log_start, log_step, &samples, s).unwrap();
        let diff = (direct - via_z).norm();
        assert!(diff < 1e-6, "diff={}", diff);
    }

    #[test]
    fn mellin_via_z_derivative_matches_direct_series() {
        let samples = vec![
            ComplexScalar::new(1.0, 0.0),
            ComplexScalar::new(0.5, 0.0),
            ComplexScalar::new(0.25, 0.0),
        ];
        let log_start = -2.0f32;
        let log_step = 0.5f32;
        let s = ComplexScalar::new(1.2, 0.7);

        let (direct, direct_deriv) = {
            let mut value_acc = ComplexScalar::new(0.0, 0.0);
            let mut deriv_acc = ComplexScalar::new(0.0, 0.0);
            for (idx, &sample) in samples.iter().enumerate() {
                let weight = if idx == 0 || idx + 1 == samples.len() {
                    0.5
                } else {
                    1.0
                };
                let t = log_start + log_step * idx as f32;
                let t_c = ComplexScalar::new(t, 0.0);
                let kernel = (s * t_c).exp();
                let term = sample * ComplexScalar::new(weight, 0.0) * kernel;
                value_acc += term;
                deriv_acc += term * t_c;
            }
            let step = ComplexScalar::new(log_step, 0.0);
            (value_acc * step, deriv_acc * step)
        };

        let (via_z, via_z_deriv) =
            mellin_transform_via_z_with_derivative(log_start, log_step, &samples, s).unwrap();

        assert!(
            (direct - via_z).norm() < 1e-6,
            "value diff={}",
            (direct - via_z).norm()
        );
        assert!(
            (direct_deriv - via_z_deriv).norm() < 1e-6,
            "deriv diff={}",
            (direct_deriv - via_z_deriv).norm()
        );
    }

    #[test]
    fn inverse_and_stable_keep_a_representable_decaying_tail() {
        let z = ComplexScalar::new(2.0, 0.0);
        // Every term contributes one at z = 2, including the subnormal tail.
        let coefficients: Vec<_> = (0..=136)
            .map(|k| ComplexScalar::new(2f64.powi(-k) as Scalar, 0.0))
            .collect();
        let expected = ComplexScalar::new(137.0, 0.0);
        let slope = ComplexScalar::new(136.0 * 137.0 / 4.0, 0.0);
        assert_eq!(
            evaluate_weighted_series_inverse(&coefficients, z).unwrap(),
            expected
        );
        assert_eq!(
            evaluate_weighted_series_with_derivative_inverse(&coefficients, z).unwrap(),
            (expected, slope)
        );
        assert_eq!(
            evaluate_weighted_series_with_derivative_stable(&coefficients, z).unwrap(),
            (expected, slope)
        );
        assert_eq!(
            evaluate_weighted_series_many_with_derivative_stable(&coefficients, &[z]).unwrap(),
            (vec![expected], vec![slope])
        );
    }

    #[test]
    fn inverse_rescaling_preserves_small_terms_next_to_a_subnormal_tail() {
        let mut coefficients = [ComplexScalar::default(); 51];
        coefficients[0].re = 2f32.powi(-100);
        coefficients[50].re = Scalar::from_bits(1);
        let z = ComplexScalar::new(2.0, 0.0);
        let (value, slope) =
            evaluate_weighted_series_with_derivative_stable(&coefficients, z).unwrap();
        assert_eq!(value.re, 3.0 * 2f32.powi(-100));
        assert_eq!(slope.re, 50.0 * 2f32.powi(-100));
    }

    #[test]
    fn inverse_recovers_a_finite_linear_result_after_cancellation() {
        let a = 2f32.powi(126);
        let coefficients = [-a, 2.0 * a, 0.0].map(|x| ComplexScalar::new(x, 0.0));
        let z = ComplexScalar::new(2.0, 0.0);
        let expected = (ComplexScalar::new(3.0 * a, 0.0), coefficients[1]);
        assert_eq!(
            evaluate_weighted_series_stable(&coefficients, z).unwrap(),
            expected.0
        );
        assert_eq!(
            evaluate_weighted_series_with_derivative_inverse(&coefficients, z).unwrap(),
            expected
        );
    }

    #[test]
    fn inverse_does_not_round_a_derivative_overflow_back_to_max() {
        let a = 2f32.powi(124);
        let coefficients = [-3.0, -8.0, 4.0].map(|x| ComplexScalar::new(x * a, 0.0));
        let zs = [1.0, 3.0].map(|x| ComplexScalar::new(x, 0.0));
        // P(3) = 9a, P'(3) = 16a = 2^128.
        assert!(evaluate_weighted_series_many_stable(&coefficients, &zs).is_ok());
        assert_non_finite_output(
            evaluate_weighted_series_many_with_derivative_stable(&coefficients, &zs),
            "series derivative",
            1,
        );
    }

    #[test]
    fn stable_bound_rotation_cannot_invent_a_large_imaginary_slope() {
        let a = 2f32.powi(100);
        for b in [-1.0, 1.0] {
            let z = ComplexScalar::new(3.0, b);
            let c = [
                ComplexScalar::default(),
                ComplexScalar::new(a, 0.0),
                z.conj(),
            ];
            let (value, slope) = evaluate_weighted_series_with_derivative_stable(&c, z).unwrap();
            assert_eq!(slope, ComplexScalar::new(a, 0.0));
            assert_eq!(value, z * a);
        }
    }

    #[test]
    fn stable_bound_cancellation_preserves_a_small_tail() {
        let c = [2f32.powi(60), -2f32.powi(59), 1.0].map(|x| ComplexScalar::new(x, 0.0));
        let z = ComplexScalar::new(2.0, 0.0);
        assert_eq!(evaluate_weighted_series_stable(&c, z).unwrap().re, 4.0);
    }

    #[test]
    fn stable_bound_accumulated_roundoff_straddles_midpoint() {
        let v = 2f32.powi(72);
        let top = 2f32.powi(103) - 2f32.powi(79);
        let one = ComplexScalar::new(1.0, 0.0);
        for (lower, representable) in [(5.0, true), (6.0, false), (7.0, false)] {
            let c = [lower * v, 5.0 * v, 117.0 * v, top, Scalar::MAX].map(|x| one * x);
            let d = [
                0.0,
                lower * v,
                2.5 * v,
                39.0 * v,
                top / 4.0,
                Scalar::MAX / 5.0,
            ]
            .map(|x| one * x);
            let val = evaluate_weighted_series_stable(&c, one);
            let slope = evaluate_weighted_series_with_derivative_stable(&d, one);
            if representable {
                assert_eq!(val.unwrap().re, Scalar::MAX);
                assert_eq!(slope.unwrap().1.re, Scalar::MAX);
            } else {
                assert_non_finite_output(val, "series value", 0);
                assert_non_finite_output(slope, "series derivative", 0);
            }
        }
    }

    #[test]
    fn overflow_midpoint_survives_phase_rotation_and_tiny_signed_tails() {
        let one = ComplexScalar::new(1.0, 0.0);
        let i = ComplexScalar::new(0.0, 1.0);
        for axis in [one, -one, i, -i] {
            for power in [-1, 0, 1] {
                let z = i * 2f32.powi(power);
                for sign in [-1.0, 0.0, 1.0] {
                    // Exactly axis * (MAX + 2^103 + sign * 2^-140).
                    let c = [
                        axis * Scalar::MAX,
                        -i * axis * 2f32.powi(103 - power),
                        -axis * (sign * Scalar::from_bits(1 << (9 - 2 * power))),
                    ];
                    for value in [
                        evaluate_weighted_series(&c, z),
                        evaluate_weighted_series_stable(&c, z),
                    ] {
                        if sign < 0.0 {
                            assert_eq!(value.unwrap(), axis * Scalar::MAX);
                        } else {
                            assert_non_finite_output(value, "series value", 0);
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn slope_midpoint_keeps_a_subnormal_coefficient() {
        for delta in [-Scalar::from_bits(1), 0.0, Scalar::from_bits(1)] {
            // P'(1/2) = MAX + 2^103 + 3 delta/4; P(1/2) stays finite.
            let c = [0.0, Scalar::MAX, 2f32.powi(103), delta].map(|x| ComplexScalar::new(x, 0.0));
            let z = ComplexScalar::new(0.5, 0.0);
            let result = evaluate_weighted_series_with_derivative_stable(&c, z);
            if delta < 0.0 {
                assert_eq!(result.unwrap().1.re, Scalar::MAX);
            } else {
                assert_non_finite_output(result, "series derivative", 0);
            }
        }
    }

    #[test]
    fn stable_bound_does_not_double_round_below_overflow() {
        let coefficients = [
            0.0,
            2f32.powi(79) - 2f32.powi(55),
            Scalar::MAX / 2.0,
            5_592_405.0 * 2f32.powi(79),
            0.0,
        ]
        .map(|x| ComplexScalar::new(x, 0.0));
        let one = ComplexScalar::new(1.0, 0.0);
        // P'(1) is 2^55 below the halfway point from MAX to infinity.
        let (_, d) = evaluate_weighted_series_with_derivative_stable(&coefficients, one).unwrap();
        assert_eq!(d.re, Scalar::MAX);
        let neg = coefficients.map(|x| -x);
        let (_, d) = evaluate_weighted_series_with_derivative_stable(&neg, one).unwrap();
        assert_eq!(d.re, -Scalar::MAX);
    }

    #[test]
    fn stable_bound_detects_cancellation_in_either_component() {
        let a = 2f32.powi(53);
        let coefficients = [
            ComplexScalar::default(),
            ComplexScalar::new(-49.0 * a, 0.0),
            ComplexScalar::new(a, a),
        ];
        let z = ComplexScalar::new(49.0, 0.0);
        let v = evaluate_weighted_series_stable(&coefficients, z).unwrap();
        assert_eq!(v, ComplexScalar::new(0.0, 2401.0 * a));
        let swapped = coefficients.map(|c| ComplexScalar::new(c.im, c.re));
        let (v, _) = evaluate_weighted_series_with_derivative_inverse(&swapped, z).unwrap();
        assert_eq!(v, ComplexScalar::new(2401.0 * a, 0.0));
    }

    #[test]
    fn stable_bound_double_root_does_not_inherit_reciprocal_noise() {
        // P(z) = 2^52 (z - 49)^2. Both the value and slope vanish.
        let coefficients = [2401.0, -98.0, 1.0].map(|x| ComplexScalar::new(x * 2f32.powi(52), 0.0));
        let z = ComplexScalar::new(49.0, 0.0);
        let zero = ComplexScalar::default();
        assert_eq!(
            evaluate_weighted_series_with_derivative_stable(&coefficients, z).unwrap(),
            (zero, zero)
        );
        assert_eq!(
            evaluate_weighted_series_inverse(&coefficients, z).unwrap(),
            zero
        );
    }

    #[test]
    fn stable_bound_rejects_inverse_reciprocal_rounding_below_overflow() {
        let coefficients = [
            -5.0 * 2f32.powi(125),
            2f32.powi(127),
            5_592_405.0 * 2f32.powi(103),
        ]
        .map(|x| ComplexScalar::new(x, 0.0));
        let zs = [0.0, 1.5].map(|x| ComplexScalar::new(x, 0.0));
        // P'(1.5) = 2^128 - 2^103, exactly halfway to overflow.
        assert!(evaluate_weighted_series_many_stable(&coefficients, &zs).is_ok());
        assert_non_finite_output(
            evaluate_weighted_series_many_with_derivative_stable(&coefficients, &zs),
            "series derivative",
            1,
        );
        assert_non_finite_output(
            evaluate_weighted_series_with_derivative_inverse(&coefficients, zs[1]),
            "series derivative",
            0,
        );
    }

    #[test]
    fn inverse_slope_does_not_subtract_the_constant_term() {
        // The quadratic term rounds away in P(2), but P'(2) is not zero.
        let coefficients = [
            ComplexScalar::new(1.0, 0.0),
            ComplexScalar::new(0.0, 0.0),
            ComplexScalar::new(2f32.powi(-30), 0.0),
        ];
        let z = ComplexScalar::new(2.0, 0.0);
        let expected = (coefficients[0], ComplexScalar::new(2f32.powi(-28), 0.0));
        assert_eq!(
            evaluate_weighted_series_with_derivative_stable(&coefficients, z).unwrap(),
            expected
        );
    }

    #[test]
    fn inverse_and_stable_are_invariant_to_exact_zero_padding() {
        let zero = ComplexScalar::new(0.0, 0.0);
        let one = ComplexScalar::new(1.0, 0.0);
        let zs = [
            zero,
            ComplexScalar::new(1.5, -2.0),
            ComplexScalar::new(1.0e20, 0.0),
        ];
        for scalar in [zero, one] {
            let mut padded = [zero; 128];
            padded[1] = scalar;
            let values = zs.map(|z| z * scalar);
            for (&z, value) in zs.iter().zip(values) {
                assert_eq!(evaluate_weighted_series_inverse(&padded, z).unwrap(), value);
                assert_eq!(
                    evaluate_weighted_series_with_derivative_inverse(&padded, z).unwrap(),
                    (value, scalar)
                );
            }
            assert_eq!(
                evaluate_weighted_series_many_stable(&padded, &zs).unwrap(),
                values
            );
            assert_eq!(
                evaluate_weighted_series_many_with_derivative_stable(&padded, &zs).unwrap(),
                (values.to_vec(), vec![scalar; zs.len()])
            );
        }
    }

    #[test]
    fn stable_rescaling_still_reports_overflow_by_quantity_and_index() {
        let mut weighted = [ComplexScalar::new(0.0, 0.0); 129];
        let zs = [ComplexScalar::new(1.0, 0.0), ComplexScalar::new(2.0, 0.0)];
        weighted[128].re = 0.5;
        assert_eq!(
            evaluate_weighted_series_many_stable(&weighted, &zs).unwrap()[1].re,
            2f32.powi(127)
        );
        assert_non_finite_output(
            evaluate_weighted_series_many_with_derivative_stable(&weighted, &zs),
            "series derivative",
            1,
        );
        weighted[128].re = 1.0;
        assert_non_finite_output(
            evaluate_weighted_series_many_stable(&weighted, &zs),
            "series value",
            1,
        );
    }

    #[test]
    fn inverse_and_stable_series_match_direct_for_large_z() {
        let weighted = vec![
            ComplexScalar::new(1.0, -0.5),
            ComplexScalar::new(2.0, 0.25),
            ComplexScalar::new(-1.0, 0.75),
            ComplexScalar::new(0.25, 0.1),
        ];
        let z = ComplexScalar::new(1.2, 0.8); // |z| > 1

        let direct = evaluate_weighted_series(&weighted, z).unwrap();
        let inverse = evaluate_weighted_series_inverse(&weighted, z).unwrap();
        let stable = evaluate_weighted_series_stable(&weighted, z).unwrap();

        assert!(
            (direct - inverse).norm() < 1e-5,
            "diff={}",
            (direct - inverse).norm()
        );
        assert!(
            (direct - stable).norm() < 1e-5,
            "diff={}",
            (direct - stable).norm()
        );

        let (direct_v, direct_d) = evaluate_weighted_series_with_derivative(&weighted, z).unwrap();
        let (inv_v, inv_d) =
            evaluate_weighted_series_with_derivative_inverse(&weighted, z).unwrap();
        let (stable_v, stable_d) =
            evaluate_weighted_series_with_derivative_stable(&weighted, z).unwrap();
        assert!((direct_v - inv_v).norm() < 1e-5);
        assert!((direct_v - stable_v).norm() < 1e-5);
        assert!((direct_d - inv_d).norm() < 1e-5);
        assert!((direct_d - stable_d).norm() < 1e-5);
    }

    #[test]
    fn weighted_z_transform_many_matches_single_path() {
        let samples = vec![
            ComplexScalar::new(0.2, 0.1),
            ComplexScalar::new(-0.4, 0.3),
            ComplexScalar::new(0.1, -0.2),
        ];
        let weights = trapezoidal_weights(samples.len()).unwrap();
        let zs = vec![
            ComplexScalar::new(0.7, 0.0),
            ComplexScalar::new(0.4, -0.3),
            ComplexScalar::new(-0.2, 0.5),
        ];

        let batch = weighted_z_transform_many(&samples, &weights, &zs).unwrap();
        for (idx, &z) in zs.iter().enumerate() {
            let single = weighted_z_transform(&samples, &weights, z).unwrap();
            let diff = (batch[idx] - single).norm();
            assert!(diff < 1e-6, "idx={} diff={}", idx, diff);
        }
    }

    #[test]
    fn evaluate_rejects_nonfinite_coeff() {
        let weighted = vec![
            ComplexScalar::new(1.0, 0.0),
            ComplexScalar::new(f32::NAN, 0.0),
        ];
        let z = ComplexScalar::new(0.5, 0.1);
        assert!(evaluate_weighted_series(&weighted, z).is_err());
    }

    #[test]
    fn evaluate_rejects_nonfinite_z() {
        let weighted = vec![ComplexScalar::new(1.0, 0.0)];
        let z = ComplexScalar::new(f32::INFINITY, 0.0);
        assert!(evaluate_weighted_series(&weighted, z).is_err());
    }

    #[test]
    fn every_series_evaluator_rejects_empty_coefficients() {
        let z = ComplexScalar::new(1.0, 0.0);
        assert!(evaluate_weighted_series(&[], z).is_err());
        assert!(evaluate_weighted_series_with_derivative(&[], z).is_err());
        assert!(evaluate_weighted_series_inverse(&[], z).is_err());
        assert!(evaluate_weighted_series_with_derivative_inverse(&[], z).is_err());
        assert!(evaluate_weighted_series_stable(&[], z).is_err());
        assert!(evaluate_weighted_series_with_derivative_stable(&[], z).is_err());
        assert!(evaluate_weighted_series_many(&[], &[z]).is_err());
        assert!(evaluate_weighted_series_many_with_derivative(&[], &[z]).is_err());
        assert!(evaluate_weighted_series_many_stable(&[], &[z]).is_err());
        assert!(evaluate_weighted_series_many_with_derivative_stable(&[], &[z]).is_err());

        let invalid = [ComplexScalar::new(Scalar::NAN, 0.0)];
        assert!(matches!(
            evaluate_weighted_series_many(&invalid, &[]),
            Err(MellinError::ZSpace(ZSpaceError::EmptyZValues))
        ));
        assert!(matches!(
            evaluate_weighted_series_many(&[], &[]),
            Err(MellinError::ZSpace(ZSpaceError::EmptySeries))
        ));
    }

    #[test]
    fn prepare_rejects_nonfinite_inputs() {
        // Non-finite weight
        let samples = vec![ComplexScalar::new(1.0, 0.0), ComplexScalar::new(2.0, 0.0)];
        let bad_weights = vec![1.0, f32::NAN];
        assert!(prepare_weighted_series(&samples, &bad_weights).is_err());

        // Non-finite sample
        let bad_samples = vec![
            ComplexScalar::new(1.0, 0.0),
            ComplexScalar::new(f32::NAN, 0.0),
        ];
        let weights = vec![0.5, 0.5];
        assert!(prepare_weighted_series(&bad_samples, &weights).is_err());
    }

    #[test]
    fn prepare_rejects_finite_inputs_that_overflow_weighted_coefficient() {
        let error =
            prepare_weighted_series(&[ComplexScalar::new(Scalar::MAX, 0.0)], &[2.0]).unwrap_err();
        assert!(matches!(
            error,
            ZSpaceError::NonFiniteWeightedCoeff { index: 0, .. }
        ));

        let input_error = prepare_weighted_series(
            &[
                ComplexScalar::new(Scalar::MAX, 0.0),
                ComplexScalar::new(Scalar::NAN, 0.0),
            ],
            &[2.0, 1.0],
        )
        .unwrap_err();
        assert!(matches!(
            input_error,
            ZSpaceError::NonFiniteSampleCoeff { index: 1 }
        ));
    }

    #[test]
    fn evaluators_reject_finite_inputs_that_overflow_value() {
        let weighted = [
            ComplexScalar::new(Scalar::MAX, 0.0),
            ComplexScalar::new(Scalar::MAX, 0.0),
        ];
        let z = ComplexScalar::new(2.0, 0.0);

        assert_non_finite_output(evaluate_weighted_series(&weighted, z), "series value", 0);
        assert_non_finite_output(
            evaluate_weighted_series_inverse(&weighted, z),
            "series value",
            0,
        );
        assert_non_finite_output(
            evaluate_weighted_series_stable(&weighted, z),
            "series value",
            0,
        );
        assert_non_finite_output(
            evaluate_weighted_series_with_derivative(&weighted, z),
            "series value",
            0,
        );
        assert_non_finite_output(
            evaluate_weighted_series_with_derivative_inverse(&weighted, z),
            "series value",
            0,
        );
        assert_non_finite_output(
            evaluate_weighted_series_with_derivative_stable(&weighted, z),
            "series value",
            0,
        );
    }

    #[test]
    fn derivative_evaluator_rejects_overflow_when_value_cancels() {
        let weighted = [
            ComplexScalar::new(0.0, 0.0),
            ComplexScalar::new(Scalar::MAX, 0.0),
            ComplexScalar::new(0.0, 0.0),
            ComplexScalar::new(-Scalar::MAX, 0.0),
        ];

        assert_non_finite_output(
            evaluate_weighted_series_with_derivative(&weighted, ComplexScalar::new(1.0, 0.0)),
            "series derivative",
            0,
        );
    }

    #[test]
    fn batch_evaluators_report_the_overflowing_z_index() {
        let weighted = [
            ComplexScalar::new(1.0, 0.0),
            ComplexScalar::new(Scalar::MAX, 0.0),
        ];
        let z_values = [ComplexScalar::new(0.0, 0.0), ComplexScalar::new(2.0, 0.0)];

        assert_non_finite_output(
            evaluate_weighted_series_many(&weighted, &z_values),
            "series value",
            1,
        );
        assert_non_finite_output(
            evaluate_weighted_series_many_stable(&weighted, &z_values),
            "series value",
            1,
        );
        assert_non_finite_output(
            evaluate_weighted_series_many_with_derivative(&weighted, &z_values),
            "series value",
            1,
        );
        assert_non_finite_output(
            evaluate_weighted_series_many_with_derivative_stable(&weighted, &z_values),
            "series value",
            1,
        );
    }

    #[test]
    fn mellin_mapping_rejects_non_finite_abscissa_and_overflow() {
        assert!(matches!(
            mellin_log_lattice_prefactor(0.0, 1.0, ComplexScalar::new(Scalar::NAN, 0.0)),
            Err(MellinError::NonFiniteAbscissa { .. })
        ));
        assert_non_finite_output(
            mellin_log_lattice_prefactor(100.0, 1.0, ComplexScalar::new(1.0, 0.0)),
            "Mellin prefactor",
            0,
        );
        assert_non_finite_output(
            mellin_log_lattice_prefactor(0.0, 100.0, ComplexScalar::new(1.0, 0.0)),
            "Z-plane mapping",
            0,
        );
    }

    #[test]
    fn mellin_transform_rejects_finite_final_product_overflow() {
        assert_non_finite_output(
            mellin_transform_via_z(
                1.0,
                1.0,
                &[ComplexScalar::new(Scalar::MAX, 0.0)],
                ComplexScalar::new(1.0, 0.0),
            ),
            "Mellin value",
            0,
        );
    }
}
