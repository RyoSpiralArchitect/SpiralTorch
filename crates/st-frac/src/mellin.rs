// SPDX-License-Identifier: AGPL-3.0-or-later
// © 2025 Ryo ∴ SpiralArchitect (kishkavsesvit@icloud.com)
// Part of SpiralTorch — Licensed under AGPL-3.0-or-later.
// Unauthorized derivative works or closed redistribution prohibited under AGPL §13.

#![cfg_attr(
    not(test),
    deny(clippy::expect_used, clippy::panic, clippy::unwrap_used)
)]

use crate::mellin_types::{ComplexScalar, MellinError, MellinResult, Scalar, ZSpaceError};
#[cfg(any(feature = "wgpu", test))]
use crate::zspace::effective_series;
#[cfg(any(feature = "wgpu", test))]
use crate::zspace::{boundary::mellin_value, mellin_slope};
use crate::zspace::{
    finite_output, finite_scalar_output, observable_lattice, prepare_weighted_in,
    trapezoidal_weights_in, LogLatticeWindow, ValidatedSeries,
};

#[cfg(test)]
use crate::zspace::evaluate_weighted_series_with_derivative_stable;

/// Change-of-variable helper for Mellin integrals.
///
/// Given a positive interval `(a, b)` we operate in the logarithmic domain by
/// setting `x = exp(t)`. The integral bounds in the log domain then become
/// `(ln a, ln b)`, and the Mellin kernel simplifies to `exp(s * t)`.
#[inline]
fn map_range_to_log(range: (Scalar, Scalar)) -> MellinResult<(Scalar, Scalar)> {
    let (a, b) = range;
    if !(a.is_finite() && b.is_finite() && a > 0.0 && b > 0.0 && a < b) {
        return Err(MellinError::InvalidRange);
    }
    Ok((a.ln(), b.ln()))
}

fn float_bits(value: Scalar) -> u128 {
    value.to_bits() as u128
}

/// Sample a function on a log-uniform lattice.
///
/// The returned samples correspond to `x_k = exp(log_start + k * log_step)` for
/// `k = 0..len-1`.
pub fn sample_log_uniform<F>(
    log_start: Scalar,
    log_step: Scalar,
    len: usize,
    f: F,
) -> MellinResult<Vec<ComplexScalar>>
where
    F: Fn(Scalar) -> ComplexScalar,
{
    sample_radii(log_start, log_step, len, |radius| f(radius as Scalar))
}

// Round the knot only after cancellation between the offset and index term.
pub(crate) fn log_coordinate(start: Scalar, step: Scalar, index: usize) -> f64 {
    (index as f64).mul_add(f64::from(step), f64::from(start))
}

pub(crate) fn reserved<T>(len: usize) -> MellinResult<Vec<T>> {
    let mut buffer = Vec::new();
    buffer
        .try_reserve_exact(len)
        .map_err(|_| MellinError::InvalidRange)?;
    Ok(buffer)
}

pub(crate) fn workspace<T: Default>(len: usize) -> MellinResult<Vec<T>> {
    let mut buffer = reserved(len)?;
    buffer.resize_with(len, T::default);
    Ok(buffer)
}

fn sample_radii(
    log_start: Scalar,
    log_step: Scalar,
    len: usize,
    f: impl Fn(f64) -> ComplexScalar,
) -> MellinResult<Vec<ComplexScalar>> {
    if len == 0 {
        return Err(MellinError::EmptySamples);
    }
    if !(log_step.is_finite() && log_step > 0.0) {
        return Err(MellinError::InvalidLogStep);
    }
    if !log_start.is_finite() {
        return Err(MellinError::InvalidLogStart);
    }

    // A caller can request a long lattice using only a scalar length,
    // including lengths exceeding the wasm32 allocation/address space.
    let mut samples = reserved(len)?;
    for idx in 0..len {
        let val = f(log_coordinate(log_start, log_step, idx).exp());
        if !(val.re.is_finite() && val.im.is_finite()) {
            return Err(MellinError::NonFiniteSample { index: idx });
        }
        samples.push(val);
    }
    Ok(samples)
}

/// Convenience sampler for the reference function `f(x) = exp(-x)`.
///
/// This is used by demos and tests because the Mellin transform reduces to the
/// Gamma function on the real axis.
pub fn sample_log_uniform_exp_decay(
    log_start: Scalar,
    log_step: Scalar,
    len: usize,
) -> MellinResult<Vec<ComplexScalar>> {
    sample_log_uniform_exp_decay_scaled(log_start, log_step, len, 1.)
}

/// Convenience sampler for `f(x) = exp(-rate * x)`.
///
/// When `rate=1` this matches [`sample_log_uniform_exp_decay`]. The continuous Mellin transform
/// obeys `M{exp(-rate x)}(s) = rate^{-s} Γ(s)` for Re(s) > 0.
pub fn sample_log_uniform_exp_decay_scaled(
    log_start: Scalar,
    log_step: Scalar,
    len: usize,
    rate: Scalar,
) -> MellinResult<Vec<ComplexScalar>> {
    if !(rate.is_finite() && rate > 0.0) {
        return Err(MellinError::InvalidRate);
    }
    // The radius can overflow f32 before multiplication by a tiny
    // rate. Only narrow the observable, not its argument or the log grid.
    sample_radii(log_start, log_step, len, |radius| {
        ComplexScalar::new((-f64::from(rate) * radius).exp() as Scalar, 0.)
    })
}

#[inline]
fn complex_magnitude(value: ComplexScalar) -> Scalar {
    value.norm()
}

fn magnitudes(
    values: Vec<ComplexScalar>,
    log_epsilon: Option<Scalar>,
) -> MellinResult<Vec<Scalar>> {
    values
        .into_iter()
        .enumerate()
        .map(|(index, value)| {
            let m = finite_scalar_output(complex_magnitude(value), "Mellin magnitude", index)?;
            let Some(epsilon) = log_epsilon else {
                return Ok(m);
            };
            let y = if epsilon.is_finite() && epsilon > 0. {
                (f64::from(m) + f64::from(epsilon)).ln() as Scalar
            } else {
                m.ln_1p()
            };
            finite_scalar_output(y, "Mellin log magnitude", index)
        })
        .collect()
}

#[cfg(any(feature = "wgpu", test))]
struct GpuRange {
    degree: usize,
    smallest: f64,
    sum: f64,
    sum_abs: f64,
    has_imaginary: bool,
    sign_change: bool,
    exact_unit_sums: bool,
}

#[cfg(any(feature = "wgpu", test))]
impl GpuRange {
    fn new(weighted: &[ComplexScalar]) -> Self {
        let c = effective_series(weighted);
        let mut smallest = f64::INFINITY;
        let mut sum = 0.;
        let mut sum_abs = 0.;
        let mut quantum = 128;
        let (mut positive, mut negative) = (false, false);
        for (k, term) in c.iter().enumerate() {
            for lane in [term.re, term.im] {
                positive |= lane > 0.;
                negative |= lane < 0.;
                let v = f64::from(lane).abs();
                if v != 0. {
                    smallest = smallest.min(v);
                    // The common binary unit of every coefficient also
                    // divides every integer-weighted derivative coefficient.
                    let word = v.to_bits();
                    let trailing = (word | (1 << 52)).trailing_zeros() as i32;
                    quantum = quantum.min((word >> 52) as i32 - 1023 - 52 + trailing);
                }
                sum_abs += v;
                sum += k.max(1) as f64 * v;
            }
        }
        Self {
            degree: c.len().saturating_sub(1),
            smallest,
            sum,
            sum_abs,
            has_imaginary: c.iter().any(|v| v.im != 0.),
            sign_change: positive && negative,
            // At z=1 the shader adds only. If all partial sums and
            // integer moments fit in 24 bits, the chain is exact.
            exact_unit_sums: c.len() <= 1 << 24 && sum <= 2f64.powi(quantum + 24),
        }
    }

    fn exact_at(&self, z: ComplexScalar) -> bool {
        self.exact_unit_sums && z == ComplexScalar::new(1., 0.)
    }

    fn allows(&self, z: ComplexScalar, gain: f64) -> bool {
        // A left-half-plane rotation can flip signs even when all
        // coefficients are positive: e.g. A(1+z)^2+z^3 near z=-1.
        if self.degree != 0 && z.re < 0. {
            return false;
        }
        !self.sign_change && self.representable(z, gain)
    }

    fn representable(&self, z: ComplexScalar, gain: f64) -> bool {
        let square = z.norm_sqr();
        let step = if square > 1.0 {
            if !crate::zspace::inverse_scale_is_safe(z, self.degree) {
                return false;
            }
            ComplexScalar::new(1.0, 0.0) / z
        } else {
            z
        };
        if !square.is_finite()
            || step.re.is_subnormal()
            || step.im.is_subnormal()
            || (z.re != 0.0 && step.re == 0.0)
            || (z.im != 0.0 && step.im == 0.0)
        {
            return false;
        }
        let mut smallest_component = 1.0_f64;
        for component in [step.re, step.im] {
            if component != 0.0 {
                smallest_component = smallest_component.min(f64::from(component).abs());
            }
        }
        let half_degree = self.degree as f64 / 2.0;
        let scale = f64::from(square).max(1.).powf(half_degree);
        let contraction = if z == ComplexScalar::default() {
            1.
        } else {
            scale.max(f64::from(square).powf(-half_degree))
        };
        let margin = gain
            .max(smallest_component.recip())
            .max(2. / f64::from(Scalar::EPSILON));
        let floor = f64::from(Scalar::MIN_POSITIVE) * contraction * margin;
        // Per-step rounding accumulates even when every coefficient
        // individually exceeds one ulp of the final result.
        self.smallest > floor
            && (self.exact_at(z)
                || self.degree == 0
                || (z != ComplexScalar::new(1., 0.)
                    && self.degree as f64 * f64::from(Scalar::EPSILON) < 1. / 65536.))
            && self.sum * scale * gain < f64::from(Scalar::MAX) / 2.0
    }
}

#[cfg(test)]
fn stable_gpu_range(weighted: &[ComplexScalar], points: &[ComplexScalar], gain: f64) -> bool {
    let range = GpuRange::new(weighted);
    points.iter().all(|&z| range.allows(z, gain))
}

#[cfg(any(feature = "wgpu", test))]
fn direct_on_gpu(z: ComplexScalar, degree: usize) -> bool {
    // Keep even linear terms on the inverse route when safe. Moving their
    // final product into the shader can introduce overflow or flush to zero.
    degree == 0 || z.norm_sqr() <= 1.0 || !crate::zspace::inverse_scale_is_safe(z, degree)
}

#[cfg(feature = "wgpu")]
fn stable_gpu_coefficients(weighted: &[ComplexScalar]) -> MellinResult<&[ComplexScalar]> {
    let coefficients = effective_series(weighted);
    if coefficients.is_empty() {
        return Err(ZSpaceError::EmptySeries.into());
    }
    // Validate before reversing so errors name the original lattice index.
    crate::mellin_wgpu::validate_finite_input(coefficients, "weighted coefficient")?;
    Ok(coefficients)
}

#[cfg(feature = "wgpu")]
fn evaluate_gpu_subset(
    coefficients: &[ComplexScalar],
    points: &[ComplexScalar],
    indices: &[usize],
) -> MellinResult<Vec<ComplexScalar>> {
    crate::mellin_wgpu::evaluate_weighted_series_many_gpu(coefficients, points)
        .map_err(|error| map_subset_error(error, indices))
}

#[cfg(feature = "wgpu")]
fn map_subset_error(
    mut error: crate::mellin_wgpu::MellinGpuError,
    indices: &[usize],
) -> MellinError {
    use crate::mellin_wgpu::MellinGpuError;
    if let MellinGpuError::NonFiniteOutput { index, .. }
    | MellinGpuError::NonFiniteInput {
        kind: "z value",
        index,
        ..
    } = &mut error
    {
        if let Some(&original) = indices.get(*index) {
            *index = original;
        }
    }
    error.into()
}

#[cfg(any(feature = "wgpu", test))]
#[inline]
fn complex_pow_usize(mut base: ComplexScalar, mut exp: usize) -> ComplexScalar {
    let mut out = ComplexScalar::new(1.0, 0.0);
    while exp > 0 {
        if exp & 1 == 1 {
            out *= base;
        }
        exp >>= 1;
        base *= base;
    }
    out
}

#[cfg(feature = "wgpu")]
#[inline]
fn weighted_series_derivative_coeffs(
    weighted: &[ComplexScalar],
) -> MellinResult<Vec<ComplexScalar>> {
    let mut out = reserved(weighted.len().saturating_sub(1))?;
    for (idx, coeff) in weighted.iter().enumerate().skip(1) {
        let value = *coeff * idx as Scalar;
        // Report the original grid index, before shifting or reversing P'.
        if !(value.re.is_finite() && value.im.is_finite()) {
            return Err(crate::mellin_wgpu::MellinGpuError::NonFiniteInput {
                kind: "weighted derivative coefficient",
                index: idx,
                re: value.re,
                im: value.im,
            }
            .into());
        }
        out.push(value);
    }
    Ok(out)
}

/// Precomputed Z-plane evaluation points (prefactor + z) for Mellin lattices.
///
/// This is meant to be re-used across many sample series (e.g. in training loops):
/// precompute the evaluation mesh once, then feed different weighted series.
#[derive(Clone, Debug)]
pub struct MellinEvalPlan {
    log_start: Scalar,
    log_step: Scalar,
    abscissae: Vec<ComplexScalar>,
    prefactors: Vec<ComplexScalar>,
    z_points: Vec<ComplexScalar>,
    shape: (usize, usize),
}

impl MellinEvalPlan {
    fn plan_len(shape: (usize, usize), budget: usize) -> MellinResult<usize> {
        let n = shape
            .0
            .checked_mul(shape.1)
            .ok_or(MellinError::InvalidRange)?;
        // A standalone plan must at least fit with a one-sample grid.
        Self::check_evaluation_size(n, 1, budget)?;
        Ok(n)
    }

    /// Check the address-space budget for a standalone plan before
    /// converting its input. Use [`MellinLogGrid::check_plan_size`] if
    /// the size of the grid is already known.
    pub fn check_plan_size(point_count: usize) -> MellinResult<()> {
        Self::check_evaluation_size(point_count, 1, usize::MAX)
    }

    fn check_evaluation_size(points: usize, samples: usize, budget: usize) -> MellinResult<()> {
        // Three plan buffers, two outputs and room for one complex input
        // or conversion buffer. This is an address-space bound, not a
        // guarantee about the free heap; reserve the actual buffers fallibly.
        let remaining = points
            .checked_mul(6 * std::mem::size_of::<ComplexScalar>())
            .and_then(|bytes| budget.checked_sub(bytes))
            .ok_or(MellinError::InvalidRange)?;
        MellinLogGrid::check_grid_len(samples, remaining)
    }

    // The automatic GPU route can keep a second plan while the
    // original outputs and scatter indices are live. Budget the worst
    // split before selecting any points. Count host-side staging, not
    // a promise of free heap or device memory.
    #[cfg(any(feature = "wgpu", test))]
    fn check_gpu_size(points: usize, samples: usize, budget: usize) -> MellinResult<()> {
        let c = std::mem::size_of::<ComplexScalar>();
        // In addition to the host plan: subset plan (3), subset outputs
        // (2), routed z values (1), upload, staging and readback (3),
        // and two index sets. Derivatives, reversal and upload use up to
        // four additional coefficient buffers.
        let per_point = 9 * c + 2 * std::mem::size_of::<usize>();
        let remaining = points
            .checked_mul(per_point)
            .and_then(|bytes| budget.checked_sub(bytes))
            .and_then(|left| left.checked_sub(samples.checked_mul(4 * c)?))
            .ok_or(MellinError::InvalidRange)?;
        Self::check_evaluation_size(points, samples, remaining)
    }

    // All three complex buffers must coexist. In particular two small
    // input axes can describe more than an entire wasm32 address space.
    fn from_points(
        log_start: Scalar,
        log_step: Scalar,
        shape: (usize, usize),
        points: impl Iterator<Item = ComplexScalar>,
    ) -> MellinResult<Self> {
        let n = Self::plan_len(shape, usize::MAX)?;
        let mut abscissae = reserved(n)?;
        let mut prefactors = reserved(n)?;
        let mut z_points = reserved(n)?;
        for s in points {
            let (prefactor, z) = observable_lattice(log_start, log_step, s)?;
            abscissae.push(s);
            prefactors.push(prefactor);
            z_points.push(z);
        }
        debug_assert_eq!(abscissae.len(), n);
        Ok(Self {
            log_start,
            log_step,
            abscissae,
            prefactors,
            z_points,
            shape: if n == 0 { (0, 0) } else { shape },
        })
    }

    /// Build a plan for arbitrary Mellin evaluation points.
    pub fn many(
        log_start: Scalar,
        log_step: Scalar,
        s_values: &[ComplexScalar],
    ) -> MellinResult<Self> {
        Self::from_points(
            log_start,
            log_step,
            (1, s_values.len()),
            s_values.iter().copied(),
        )
    }

    /// Build a plan for `s = real + i * t` along a vertical line.
    pub fn vertical_line(
        log_start: Scalar,
        log_step: Scalar,
        real: Scalar,
        imag_values: &[Scalar],
    ) -> MellinResult<Self> {
        Self::from_points(
            log_start,
            log_step,
            (1, imag_values.len()),
            imag_values.iter().map(|&im| ComplexScalar::new(real, im)),
        )
    }

    /// Build a plan for a 2D mesh `s = real + i * imag`.
    ///
    /// The layout matches [`MellinLogGrid::evaluate_mesh`]:
    /// `out[real_index * imag_len + imag_index]`.
    pub fn mesh(
        log_start: Scalar,
        log_step: Scalar,
        real_values: &[Scalar],
        imag_values: &[Scalar],
    ) -> MellinResult<Self> {
        let points = real_values.iter().flat_map(|&re| {
            imag_values
                .iter()
                .map(move |&im| ComplexScalar::new(re, im))
        });
        Self::from_points(
            log_start,
            log_step,
            (real_values.len(), imag_values.len()),
            points,
        )
    }

    pub fn log_start(&self) -> Scalar {
        self.log_start
    }

    pub fn log_step(&self) -> Scalar {
        self.log_step
    }

    pub fn len(&self) -> usize {
        self.z_points.len()
    }

    pub fn is_empty(&self) -> bool {
        self.z_points.is_empty()
    }

    pub fn shape(&self) -> (usize, usize) {
        self.shape
    }

    #[cfg(test)]
    fn allows_stable_gpu(&self, weighted: &[ComplexScalar]) -> bool {
        self.stable_routes(weighted).all(|gpu| gpu)
    }

    #[cfg(any(feature = "wgpu", test))]
    fn stable_routes(&self, weighted: &[ComplexScalar]) -> impl Iterator<Item = bool> + '_ {
        let range = GpuRange::new(weighted);
        let scale = (f64::from(self.log_start).abs() + f64::from(self.log_step)).max(1.0);
        self.prefactors
            .iter()
            .zip(&self.z_points)
            .zip(&self.abscissae)
            .map(move |((&p, &z), &s)| {
                let gain = (f64::from(p.re).abs() + f64::from(p.im).abs()).max(1.) * scale;
                !crate::zspace::needs_physical(p, z, s, self.log_start, self.log_step)
                    && range.allows(z, gain)
            })
    }

    // Keep dispatch pointwise: another abscissa in a reused mesh must not
    // change the polynomial order or precision for an existing point.
    #[cfg(any(feature = "wgpu", test))]
    fn route_stable<const SLOPE: bool>(
        &self,
        weighted: &[ComplexScalar],
        dispatch: impl FnOnce(&Self) -> MellinResult<(Vec<ComplexScalar>, Vec<ComplexScalar>)>,
    ) -> MellinResult<(Vec<ComplexScalar>, Vec<ComplexScalar>)> {
        if self.is_empty() {
            return Ok((Vec::new(), Vec::new()));
        }
        let series = ValidatedSeries::for_inverse(weighted)?;
        if Self::check_gpu_size(self.len(), weighted.len(), usize::MAX).is_err() {
            return self.host_series::<true, SLOPE>(series);
        }
        let mut slots = reserved(self.len())?;
        slots.extend(
            self.stable_routes(weighted)
                .enumerate()
                .filter_map(|(i, gpu)| gpu.then_some(i)),
        );
        if slots.len() == self.len() {
            return dispatch(self);
        }
        let mut values = workspace(self.len())?;
        let mut slopes = workspace(if SLOPE { self.len() } else { 0 })?;
        let mut selected = slots.iter().copied().peekable();
        for (i, dst) in values.iter_mut().enumerate() {
            if selected.peek() == Some(&i) {
                selected.next();
                continue;
            }
            let (value, slope) = series.stable_mellin::<SLOPE>(
                self.abscissae[i],
                self.z_points[i],
                self.prefactors[i],
                self.log_start,
                self.log_step,
                i,
            )?;
            *dst = value;
            if SLOPE {
                slopes[i] = slope;
            }
        }
        if !slots.is_empty() {
            let subset = Self::from_points(
                self.log_start,
                self.log_step,
                (1, slots.len()),
                slots.iter().map(|&i| self.abscissae[i]),
            )?;
            let (v, d) = dispatch(&subset).map_err(|mut err| {
                if let MellinError::NonFiniteOutput { index, .. } = &mut err {
                    if let Some(&original) = slots.get(*index) {
                        *index = original;
                    }
                }
                err
            })?;
            for got in [v.len(), if SLOPE { d.len() } else { v.len() }] {
                if got != slots.len() {
                    return Err(MellinError::SampleLengthMismatch {
                        expected: slots.len(),
                        got,
                    });
                }
            }
            for (j, i) in slots.into_iter().enumerate() {
                values[i] = v[j];
                if SLOPE {
                    slopes[i] = d[j];
                }
            }
        }
        Ok((values, slopes))
    }

    // A successful shader only certifies the mapped series. A zero or
    // nearly cancelled intermediate may not survive the physical scaling.
    #[cfg(any(feature = "wgpu", test))]
    fn finish_device<const SLOPE: bool>(
        &self,
        index: usize,
        p: ComplexScalar,
        dp: ComplexScalar,
        weighted: &[ComplexScalar],
        range: &GpuRange,
    ) -> MellinResult<(ComplexScalar, ComplexScalar)> {
        let factor = self.prefactors[index];
        let z = self.z_points[index];
        let s = self.abscissae[index];
        let start = self.log_start;
        let step = self.log_step;
        let host = || {
            ValidatedSeries::for_inverse(weighted)?
                .stable_mellin::<SLOPE>(s, z, factor, start, step, index)
        };
        let gain = (f64::from(factor.re).abs() + f64::from(factor.im).abs()).max(1.)
            * (f64::from(start.abs()) + f64::from(step)).max(1.);
        if !range.allows(z, gain)
            || crate::zspace::needs_physical(factor, z, s, start, step)
            || crate::zspace::needs_wide_intermediate(p, dp, z, factor, start, step, false)
        {
            return host();
        }
        let value = mellin_value(p, factor, z, weighted);
        let slope = if SLOPE {
            mellin_slope(start, step, factor, z, p, dp, weighted)
        } else {
            ComplexScalar::default()
        };
        // Include accumulated Horner error *and* cancellation between
        // origin and moment. The orthogonal component may still be large.
        let magnitude = |x: ComplexScalar| f64::from(x.re).hypot(f64::from(x.im));
        let scale = magnitude(z).max(1.).powf(range.degree as f64) * magnitude(factor);
        let eps = f64::from(Scalar::EPSILON);
        // Require roughly half a mantissa even after accumulated
        // rounding. At an exactly summable unit tick only the final
        // physical prefactor and moment can lose precision.
        let depth = if range.exact_at(z) {
            1.
        } else {
            range.degree as f64 + 1.
        };
        let roundoff = depth * eps.sqrt() * scale;
        // A rounded shader prefactor may have lost the entire phase
        // before a large, otherwise benign coefficient amplifies it.
        let complex = range.has_imaginary || s.im != 0. || z.im != 0. || factor.im != 0.;
        let uncertain = |x: ComplexScalar, norm: f64| {
            let floor = roundoff * norm;
            // A rounded series can straddle the midpoint of two
            // subnormals after the final quadrature scale.
            x.re.is_subnormal()
                || x.im.is_subnormal()
                || crate::zspace::boundary::near_limit(x)
                || !floor.is_finite()
                || (norm > 0.
                    && (f64::from(x.re).abs() <= floor
                        || (complex && f64::from(x.im).abs() <= floor)))
        };
        if uncertain(value, range.sum_abs) {
            return host();
        }
        // A slope-only correction must not change the returned value.
        if SLOPE
            && (crate::zspace::needs_wide_intermediate(p, dp, z, factor, start, step, true)
                || uncertain(
                    slope,
                    f64::from(start.abs()) * range.sum_abs + f64::from(step) * range.sum,
                ))
        {
            return Ok((value, host()?.1));
        }
        Ok((value, slope))
    }

    #[cfg(any(feature = "wgpu", test))]
    #[inline]
    fn apply_prefactors(
        &self,
        mut series: Vec<ComplexScalar>,
        weighted: &[ComplexScalar],
    ) -> MellinResult<Vec<ComplexScalar>> {
        if series.len() != self.prefactors.len() {
            return Err(MellinError::SampleLengthMismatch {
                expected: self.prefactors.len(),
                got: series.len(),
            });
        }
        let range = GpuRange::new(weighted);
        for (index, p) in series.iter_mut().enumerate() {
            *p = self
                .finish_device::<false>(index, *p, ComplexScalar::default(), weighted, &range)?
                .0;
        }
        Ok(series)
    }

    #[cfg(any(feature = "wgpu", test))]
    #[inline]
    fn apply_prefactors_with_derivative(
        &self,
        mut series: Vec<ComplexScalar>,
        mut d_series_dz: Vec<ComplexScalar>,
        weighted: &[ComplexScalar],
    ) -> MellinResult<(Vec<ComplexScalar>, Vec<ComplexScalar>)> {
        if series.len() != self.z_points.len() {
            return Err(MellinError::SampleLengthMismatch {
                expected: self.z_points.len(),
                got: series.len(),
            });
        }
        if d_series_dz.len() != self.z_points.len() {
            return Err(MellinError::SampleLengthMismatch {
                expected: self.z_points.len(),
                got: d_series_dz.len(),
            });
        }
        let range = GpuRange::new(weighted);
        for (idx, (p, dpdz)) in series.iter_mut().zip(&mut d_series_dz).enumerate() {
            (*p, *dpdz) = self.finish_device::<true>(idx, *p, *dpdz, weighted, &range)?;
        }
        Ok((series, d_series_dz))
    }

    // The automatic route must not depend on whether the caller asks
    // for derivatives, or supplies the same coefficients preweighted.
    fn auto_direct<const SLOPE: bool>(
        &self,
        weighted: &[ComplexScalar],
    ) -> MellinResult<(Vec<ComplexScalar>, Vec<ComplexScalar>)> {
        #[cfg(feature = "wgpu")]
        match self.route_stable::<SLOPE>(weighted, |p| {
            if SLOPE {
                p.evaluate_with_derivative_gpu(weighted)
            } else {
                p.evaluate_gpu(weighted).map(|v| (v, Vec::new()))
            }
        }) {
            Ok(values) => return Ok(values),
            Err(MellinError::Gpu(_)) => {}
            Err(other) => return Err(other),
        }
        self.host::<false, SLOPE>(weighted)
    }

    fn host<const STABLE: bool, const SLOPE: bool>(
        &self,
        weighted: &[ComplexScalar],
    ) -> MellinResult<(Vec<ComplexScalar>, Vec<ComplexScalar>)> {
        if self.z_points.is_empty() {
            return Ok((Vec::new(), Vec::new()));
        }
        self.host_series::<STABLE, SLOPE>(ValidatedSeries::for_inverse(weighted)?)
    }

    fn host_series<const STABLE: bool, const SLOPE: bool>(
        &self,
        series: ValidatedSeries<'_>,
    ) -> MellinResult<(Vec<ComplexScalar>, Vec<ComplexScalar>)> {
        let evaluate = if STABLE {
            ValidatedSeries::stable_mellin::<SLOPE>
        } else {
            ValidatedSeries::direct_mellin::<SLOPE>
        };
        let mut values = reserved(self.z_points.len())?;
        let mut slopes = reserved(if SLOPE { self.z_points.len() } else { 0 })?;
        for (index, &z) in self.z_points.iter().enumerate() {
            let (value, slope) = evaluate(
                &series,
                self.abscissae[index],
                z,
                self.prefactors[index],
                self.log_start,
                self.log_step,
                index,
            )?;
            values.push(value);
            if SLOPE {
                slopes.push(slope);
            }
        }
        Ok((values, slopes))
    }

    pub fn evaluate(&self, weighted: &[ComplexScalar]) -> MellinResult<Vec<ComplexScalar>> {
        self.host::<false, false>(weighted).map(|p| p.0)
    }

    pub fn evaluate_stable(&self, weighted: &[ComplexScalar]) -> MellinResult<Vec<ComplexScalar>> {
        self.host::<true, false>(weighted).map(|p| p.0)
    }

    pub fn evaluate_with_derivative(
        &self,
        weighted: &[ComplexScalar],
    ) -> MellinResult<(Vec<ComplexScalar>, Vec<ComplexScalar>)> {
        self.host::<false, true>(weighted)
    }

    pub fn evaluate_with_derivative_stable(
        &self,
        weighted: &[ComplexScalar],
    ) -> MellinResult<(Vec<ComplexScalar>, Vec<ComplexScalar>)> {
        self.host::<true, true>(weighted)
    }

    pub fn evaluate_magnitude(&self, weighted: &[ComplexScalar]) -> MellinResult<Vec<Scalar>> {
        magnitudes(self.evaluate(weighted)?, None)
    }

    pub fn evaluate_log_magnitude(
        &self,
        weighted: &[ComplexScalar],
        epsilon: Scalar,
    ) -> MellinResult<Vec<Scalar>> {
        magnitudes(self.evaluate(weighted)?, Some(epsilon))
    }

    /// Dispatch the series to the GPU. This is not a raw shader readback:
    /// host-side checks can recompute unsafe values (including cancellation
    /// in mixed-sign sums) before applying the physical prefactors.
    #[cfg(feature = "wgpu")]
    pub fn evaluate_gpu(&self, weighted: &[ComplexScalar]) -> MellinResult<Vec<ComplexScalar>> {
        if self.z_points.is_empty() {
            return Ok(Vec::new());
        }
        Self::check_gpu_size(self.len(), weighted.len(), usize::MAX)?;
        let series =
            crate::mellin_wgpu::evaluate_weighted_series_many_gpu(weighted, &self.z_points)?;
        self.apply_prefactors(series, weighted)
    }

    // Evaluate each side separately. Only one set of indices, one
    // buffer of z (or 1/z) and one reversed polynomial need to coexist.
    #[cfg(any(feature = "wgpu", test))]
    fn dispatch_stable<const SLOPE: bool>(
        &self,
        weighted: &[ComplexScalar],
        derivative: &[ComplexScalar],
        mut evaluate: impl FnMut(
            &[ComplexScalar],
            &[ComplexScalar],
            &[usize],
        ) -> MellinResult<Vec<ComplexScalar>>,
    ) -> MellinResult<(Vec<ComplexScalar>, Vec<ComplexScalar>)> {
        let degree = weighted
            .len()
            .checked_sub(1)
            .ok_or(ZSpaceError::EmptySeries)?;
        let mut values = workspace(self.len())?;
        let mut slopes = workspace(if SLOPE { self.len() } else { 0 })?;
        let mut indices = reserved(self.len())?;
        let mut points = reserved(self.len())?;
        for inverse in [false, true] {
            indices.clear();
            points.clear();
            for (idx, &z) in self.z_points.iter().enumerate() {
                if direct_on_gpu(z, degree) != inverse {
                    indices.push(idx);
                    points.push(if inverse {
                        ComplexScalar::new(1., 0.) / z
                    } else {
                        z
                    });
                }
            }
            if indices.is_empty() {
                continue;
            }
            let mut scatter =
                |polynomial: &[ComplexScalar], out: &mut [ComplexScalar]| -> MellinResult<()> {
                    let Some(power) = polynomial.len().checked_sub(1) else {
                        return Ok(());
                    };
                    let mut reversed;
                    let coeffs = if inverse {
                        reversed = reserved(polynomial.len())?;
                        reversed.extend(polynomial.iter().rev().copied());
                        &reversed
                    } else {
                        polynomial
                    };
                    let result = evaluate(coeffs, &points, &indices)?;
                    if result.len() != indices.len() {
                        return Err(MellinError::SampleLengthMismatch {
                            expected: indices.len(),
                            got: result.len(),
                        });
                    }
                    for (&idx, value) in indices.iter().zip(result) {
                        out[idx] = if inverse {
                            complex_pow_usize(self.z_points[idx], power) * value
                        } else {
                            value
                        };
                    }
                    Ok(())
                };
            scatter(weighted, &mut values)?;
            if SLOPE {
                scatter(derivative, &mut slopes)?;
            }
        }
        Ok((values, slopes))
    }

    #[cfg(feature = "wgpu")]
    fn evaluate_stable_series_gpu<const SLOPE: bool>(
        &self,
        weighted: &[ComplexScalar],
    ) -> MellinResult<(Vec<ComplexScalar>, Vec<ComplexScalar>)> {
        Self::check_gpu_size(self.len(), weighted.len(), usize::MAX)?;
        let weighted = stable_gpu_coefficients(weighted)?;
        let derivative = if SLOPE {
            weighted_series_derivative_coeffs(weighted)?
        } else {
            Vec::new()
        };
        self.dispatch_stable::<SLOPE>(weighted, &derivative, evaluate_gpu_subset)
    }

    #[cfg(feature = "wgpu")]
    /// Require f32 GPU dispatch with the same host checks as `evaluate_gpu`.
    /// Prefer the grid's automatic stable route near range limits: a shader
    /// may flush subnormal inputs or products.
    pub fn evaluate_stable_gpu(
        &self,
        weighted: &[ComplexScalar],
    ) -> MellinResult<Vec<ComplexScalar>> {
        if self.z_points.is_empty() {
            return Ok(Vec::new());
        }
        let (series, _) = self.evaluate_stable_series_gpu::<false>(weighted)?;
        self.apply_prefactors(series, weighted)
    }

    /// Dispatch the series and derivative to the GPU. The host can
    /// recompute an unsafe pair, as for `evaluate_gpu`.
    #[cfg(feature = "wgpu")]
    pub fn evaluate_with_derivative_gpu(
        &self,
        weighted: &[ComplexScalar],
    ) -> MellinResult<(Vec<ComplexScalar>, Vec<ComplexScalar>)> {
        if self.z_points.is_empty() {
            return Ok((Vec::new(), Vec::new()));
        }
        Self::check_gpu_size(self.len(), weighted.len(), usize::MAX)?;
        let series =
            crate::mellin_wgpu::evaluate_weighted_series_many_gpu(weighted, &self.z_points)?;
        let d_series_dz = if weighted.len() <= 1 {
            workspace(self.z_points.len())?
        } else {
            let deriv_coeffs = weighted_series_derivative_coeffs(weighted)?;
            crate::mellin_wgpu::evaluate_weighted_series_many_gpu(&deriv_coeffs, &self.z_points)?
        };

        self.apply_prefactors_with_derivative(series, d_series_dz, weighted)
    }

    #[cfg(feature = "wgpu")]
    /// Require f32 GPU dispatch with the host checks of `evaluate_with_derivative_gpu`.
    pub fn evaluate_with_derivative_stable_gpu(
        &self,
        weighted: &[ComplexScalar],
    ) -> MellinResult<(Vec<ComplexScalar>, Vec<ComplexScalar>)> {
        if self.z_points.is_empty() {
            return Ok((Vec::new(), Vec::new()));
        }
        let (series, d_series_dz) = self.evaluate_stable_series_gpu::<true>(weighted)?;
        self.apply_prefactors_with_derivative(series, d_series_dz, weighted)
    }

    #[cfg(feature = "wgpu")]
    pub fn evaluate_magnitude_gpu(&self, weighted: &[ComplexScalar]) -> MellinResult<Vec<Scalar>> {
        magnitudes(self.evaluate_gpu(weighted)?, None)
    }

    #[cfg(feature = "wgpu")]
    pub fn evaluate_log_magnitude_gpu(
        &self,
        weighted: &[ComplexScalar],
        epsilon: Scalar,
    ) -> MellinResult<Vec<Scalar>> {
        magnitudes(self.evaluate_gpu(weighted)?, Some(epsilon))
    }
}

// A translation of a pure Fourier grid is a common unit phase:
// it cancels in both the loss and the adjoint. Center the active
// support and accumulate the even and odd channels independently.
pub(crate) mod centered {
    use super::{ComplexScalar, MellinEvalPlan, Scalar};
    use std::ops::{Add, Mul, Neg};

    // Keep an extra limb for the phase recurrence and both reductions.
    // A one-ulp tick error otherwise accumulates across the whole row.
    #[derive(Copy, Clone, Default)]
    struct D(f64, f64);

    impl D {
        fn sum(a: f64, b: f64) -> Self {
            let s = a + b;
            let v = s - a;
            Self(s, (a - (s - v)) + (b - v))
        }

        // Folding happens before we measure the norm of the coefficients.
        // Cancellation of the high limbs must not discard the low-limb
        // difference, even when the new coefficient is much smaller.
        fn fold(self, b: Self) -> Option<Self> {
            let hi = Self::sum(self.0, b.0);
            let lo = Self::sum(self.1, b.1);
            let middle = Self::sum(hi.1, lo.0);
            let top = Self::sum(hi.0, middle.0);
            let tail = Self::sum(middle.1, lo.1);
            let low = Self::sum(top.1, tail.0);
            let out = Self::sum(top.0, low.0);
            // Certify the discarded part against the *folded* bound.
            (tail.1.abs() + low.1.abs() <= f64::EPSILON.powi(2) * out.0.abs()).then_some(out)
        }

        // |x| <= 512. The Taylor remainder at |x/8192| <= 1/16
        // is smaller than the error of the two-limb products.
        fn radial(self) -> Self {
            let z = self.over(8192.);
            let mut term = D(1., 0.);
            let mut out = term;
            for k in 1..=24 {
                term = (term * z).over(f64::from(k));
                out = out + term;
            }
            for _ in 0..13 {
                out = out * out;
            }
            out
        }

        fn over(self, n: f64) -> Self {
            let high = self.0 / n;
            Self::sum(high, ((-high).mul_add(n, self.0) + self.1) / n)
        }
    }

    impl Add for D {
        type Output = Self;
        fn add(self, b: Self) -> Self {
            let s = Self::sum(self.0, b.0);
            Self::sum(s.0, s.1 + (self.1 + b.1))
        }
    }

    impl Neg for D {
        type Output = Self;
        fn neg(self) -> Self {
            Self(-self.0, -self.1)
        }
    }

    impl Mul for D {
        type Output = Self;
        fn mul(self, b: Self) -> Self {
            let high = self.0 * b.0;
            let low = self.0.mul_add(b.0, -high);
            Self::sum(high, low + (self.0 * b.1 + self.1 * b.0))
        }
    }

    #[derive(Copy, Clone, Default)]
    struct Pair(D, D);

    impl Pair {
        const ONE: Self = Self(D(1., 0.), D(0., 0.));

        fn rotate(self, Self(c, s): Self) -> Self {
            Self(self.0 * c + -(self.1 * s), self.0 * s + self.1 * c)
        }

        fn scale(self, d: D) -> Self {
            Self(self.0 * d, self.1 * d)
        }

        fn plus(self, b: Self) -> Self {
            Self(self.0 + b.0, self.1 + b.1)
        }

        fn norm(self) -> f64 {
            self.0 .0.abs() + self.1 .0.abs()
        }

        fn half_tick(omega: Scalar, step: Scalar) -> Option<Self> {
            let angle = f64::from(omega) * f64::from(step) * 0.5;
            if angle.abs() <= 16. {
                let v = Self::phase(angle);
                if angle.abs() <= 0.5 || v.0 .0.abs().min(v.1 .0.abs()) >= 1. / 256. {
                    return Some(v);
                }
            }
            // Only the initial rotor needs a wider argument reduction.
            // Keep the entire sample loop in the compensated recurrence.
            let [(a, b), (c, d)] = crate::zspace::boundary::wide_half_tick(omega.abs(), step)?;
            let sin = D::sum(c, d);
            Some(Self(D::sum(a, b), if omega < 0. { -sin } else { sin }))
        }

        // Pick the nearby pole from the rotor itself, not the unreduced
        // frequency. Rotating the half tick by i negates the full tick
        // without subtracting an approximate odd multiple of pi.
        fn difference_phase(self) -> Option<(bool, Self)> {
            if self.1 .0.abs() <= 0.5 {
                Some((false, self))
            } else if self.0 .0.abs() <= 0.5 {
                Some((true, Self(-self.1, self.0)))
            } else {
                None
            }
        }

        fn phase(angle: f64) -> Self {
            // |angle| <= 16. The omitted terms beyond degree 25 at
            // |x| <= 1/16 are much smaller than a two-limb ulp.
            let x = D(angle / 256., 0.);
            let mut out = Self(Self::ONE.0, x);
            let mut term = out;
            let q = -(x * x);
            for k in 1..=12 {
                let j = f64::from(2 * k);
                term.0 = (term.0 * q).over(j * (j - 1.));
                term.1 = (term.1 * q).over(j * (j + 1.));
                out.0 = out.0 + term.0;
                out.1 = out.1 + term.1;
            }
            for _ in 0..8 {
                out = out.rotate(out);
            }
            out
        }
    }

    fn drift(n: usize, points: usize) -> f64 {
        (n + points) as f64 * 65536. * f64::EPSILON.powi(2)
    }

    // If each component has error <= drift * norm, squaring costs
    // O(drift * norm * |err| + drift^2 * norm^2), not O(drift * norm^2)
    // for a nearly cancelling stencil. The caller applies drift once.
    fn squared_scale(Pair(D(x, _), D(y, _)): Pair, norm: f64, uncertainty: f64) -> f64 {
        4. * norm * (x.abs() + y.abs() + uncertainty * norm)
    }

    fn narrow(n: usize, points: usize) -> impl Fn(f64, f64) -> Option<Scalar> {
        // Allow for phase doubling and both reductions, then the final
        // binary64 scaling. Replay borderline cases on the physical lattice.
        let drift = drift(n, points);
        move |x: f64, scale: f64| {
            let error = drift * scale + 16. * f64::EPSILON * x.abs();
            if x.abs() + error < 0.5 * f64::from(Scalar::from_bits(1)) {
                return Some(0f32.copysign(x as Scalar));
            }
            (x.is_finite()
                && scale.is_finite()
                && x.abs() < f64::from(Scalar::MAX) * 0.99
                && (error == 0. || x.abs() * f64::from(Scalar::EPSILON) > error)
                && !crate::zspace::boundary::near_midpoint(x, error))
            .then_some(x as Scalar)
        }
    }

    // A bit is set only by exact identities on the physical lattice,
    // never from a small numerical value. Preserve the proof across
    // both levels of refinement.
    #[derive(Default)]
    pub(crate) struct StructuralZeros {
        pub(crate) value: [bool; 2],
        pub(crate) slope: [bool; 2],
        pub(crate) reflection: Option<usize>,
    }

    // Reflect around t=0, not the midpoint of the non-zero support.
    // Quadrature trims trailing zeroes; for a skewed support the partner
    // of a knot can lie outside either end of the stored series.
    fn fourier_fold<const SLOPE: bool>(
        samples: &[ComplexScalar],
        weights: Option<&[Scalar]>,
        s: ComplexScalar,
        start: Scalar,
        step: Scalar,
    ) -> Option<[(Pair, [f64; 2]); 2]> {
        if s.re != 0. || samples.is_empty() {
            return None;
        }
        let h = f64::from(step);
        let x = 2. * f64::from(start);
        let index = (-x / h).round();
        // Division only proposes the axis. The exact binary32 lattice
        // must have a knot or half-knot at zero. A near miss is not a symmetry.
        if !(0.0..=2. * (samples.len() - 1) as f64).contains(&index) || index.mul_add(h, x) != 0. {
            return None;
        }
        let axis = index as usize;
        let half = Pair::half_tick(s.im, step)?;
        let tick = half.rotate(half);
        let mut phase = if axis.is_multiple_of(2) {
            Pair::ONE
        } else {
            half
        };
        let term = |i: usize| {
            let Some(v) = samples.get(i) else {
                return (0., 0.);
            };
            let w = weights.map_or(1., |ws| f64::from(ws[i]));
            (w * f64::from(v.re), w * f64::from(v.im))
        };
        let (mut value, mut slope) = (Pair::default(), Pair::default());
        let (mut bounds, mut slopes) = ([0.; 2], [0.; 2]);
        for i in axis.div_ceil(2)..samples.len().max(axis + 1) {
            let (a, b) = term(i);
            let (u, v) = axis
                .checked_sub(i)
                .filter(|&j| j != i)
                .map(term)
                .unwrap_or_default();
            let t = (2 * i - axis) as f64 * (0.5 * h);
            let Pair(c, q) = phase;
            let (ar, ai) = (D::sum(a, u), D::sum(b, v));
            let (dr, di) = (D::sum(a, -u), D::sum(b, -v));
            // Sine and the coordinate are odd, cosine is even.
            value.0 = value.0 + c * ar + -(q * di);
            value.1 = value.1 + c * ai + q * dr;
            let norm = |d: D| d.0.abs() + d.1.abs();
            let sine = (2. * f64::from(s.im.abs()) * t).min(1.);
            bounds[0] += norm(ar) + sine * norm(di);
            bounds[1] += norm(ai) + sine * norm(dr);
            if SLOPE && t != 0. {
                slope.0 = slope.0 + (c * dr + -(q * ai)) * D(t, 0.);
                slope.1 = slope.1 + (c * di + q * ar) * D(t, 0.);
                slopes[0] += t * (norm(dr) + sine * norm(ai));
                slopes[1] += t * (norm(di) + sine * norm(ar));
            }
            phase = phase.rotate(tick);
        }
        Some([(value, bounds), (slope, slopes)])
    }

    #[test]
    fn replay_review_fourier_fold_requires_exact_coordinates() {
        let c = ComplexScalar::new;
        let s = c(0., -7.);
        let samples = [c(-1., 0.125); 10];
        for origin in [-0.5f32, -0.5625] {
            let at = |s, start| fourier_fold::<true>(&samples, None, s, start, 0.125);
            assert!(at(s, origin).is_some());
            for missed in [origin.next_up(), origin.next_down()] {
                assert!(at(s, missed).is_none());
            }
            assert!(at(c(f32::from_bits(1), s.im), origin).is_none());
        }
    }

    // A long, oscillatory row can be close to a rounding midpoint
    // even after compensated summation. Reuse the two-limb rotor from
    // training before paying for the fixed-point lattice.
    pub(crate) fn refine<const SLOPE: bool>(
        samples: &[ComplexScalar],
        weights: Option<&[Scalar]>,
        s: ComplexScalar,
        start: Scalar,
        step: Scalar,
        zeros: StructuralZeros,
        differences: &crate::zspace::boundary::SampleDifferences,
    ) -> Option<(ComplexScalar, ComplexScalar)> {
        let h = f64::from(step);
        // The rotor walks the physical amplitudes, not the unscaled
        // Horner powers. Use the same two-limb range check as training:
        // the cheap path's drift budget is not a limit on refinement.
        let rate = f64::from(s.re);
        if needs_clipping(rate * f64::from(start), rate * h, samples.len()) {
            return None;
        }
        let cast = narrow(samples.len(), 1);
        let finish = |Pair(D(x, _), D(y, _)),
                      [real_bound, imag_bound]: [f64; 2],
                      [real, imag]: [bool; 2]| {
            Some(ComplexScalar::new(
                if real {
                    0.
                } else {
                    cast(h * x, h * real_bound)?
                },
                if imag {
                    0.
                } else {
                    cast(h * y, h * imag_bound)?
                },
            ))
        };
        // Folding and the direct recurrence take constant extra space,
        // even one knot past the difference-row budget. Try the paired
        // terms first: an endpoint imbalance can be far smaller than
        // the accumulated unpaired norm. Only sample_differences needs
        // a length cap.
        if let Some([(v, vn), (d, dn)]) = fourier_fold::<SLOPE>(samples, weights, s, start, step) {
            if let Some(pair) = finish(v, vn, zeros.value).zip(finish(d, dn, zeros.slope)) {
                return Some(pair);
            }
        }
        let basis = |t: Scalar| {
            let half = Pair::half_tick(s.im, t)?;
            let Pair(c, u) = half.rotate(half);
            let r = D(f64::from(s.re) * f64::from(t), 0.).radial();
            Some(Pair(c * r, u * r))
        };
        let anchor = basis(start)?;
        let mut v = anchor;
        let tick = basis(step)?;
        let mut sum = Pair::default();
        let mut slope = Pair::default();
        let mut norm = 0.;
        let mut slope_norm = 0.;
        for (i, &a) in samples.iter().enumerate() {
            let w = weights.map_or(1., |ws| f64::from(ws[i]));
            let re = w * f64::from(a.re);
            let im = w * f64::from(a.im);
            let term = v.rotate(Pair(D(re, 0.), D(im, 0.)));
            let Pair(D(c, _), D(u, _)) = v;
            let bound = (re.abs() + im.abs()) * (c.abs() + u.abs());
            sum.0 = sum.0 + term.0;
            sum.1 = sum.1 + term.1;
            norm += bound;
            if SLOPE {
                let t = D(f64::from(start), 0.) + D(i as f64, 0.) * D(h, 0.);
                slope.0 = slope.0 + term.0 * t;
                slope.1 = slope.1 + term.1 * t;
                slope_norm += bound * t.0.abs();
            }
            v = v.rotate(tick);
        }
        let close = |value, norm, slope, slope_norm| {
            Some((
                finish(value, [norm; 2], zeros.value)?,
                finish(slope, [slope_norm; 2], zeros.slope)?,
            ))
        };
        if let Some(pair) = close(sum, norm, slope, slope_norm) {
            return Some(pair);
        }
        let radial = f64::from(s.re) * h;
        if radial.abs() > 0.5 {
            return None;
        }
        let (alternating, half) = Pair::half_tick(s.im, step)?.difference_phase()?;
        let (u, x, y) = power_tick(radial, half);
        let du = tick.scale(D(if alternating { -h } else { h }, 0.));
        let origin = D(f64::from(start), 0.);
        let evaluate = |a: &crate::zspace::boundary::DifferenceRow,
                        b: &crate::zspace::boundary::DifferenceRow| {
            let (mut value, mut slope) = (Pair::default(), Pair::default());
            let (mut norm, mut slope_norm) = (0., 0.);
            for (i, row) in [a, b].into_iter().enumerate() {
                let first = if i == 0 {
                    anchor
                } else {
                    Pair(-anchor.1, anchor.0)
                };
                let mut rotor = first;
                let (mut q, mut dq) = (Pair::default(), Pair::default());
                let (mut size, mut dsize) = (0., 0.);
                for (j, &(hi, lo)) in row.quotient.iter().enumerate() {
                    let contribution = rotor.scale(D::sum(hi, lo));
                    let weight = (hi.abs() + lo.abs()) * rotor.norm();
                    q = q.plus(contribution);
                    size += weight;
                    if SLOPE {
                        let t = origin + D(j as f64, 0.) * D(h, 0.);
                        dq = dq.plus(contribution.scale(t));
                        dsize += weight * t.0.abs();
                    }
                    rotor = rotor.rotate(tick);
                }
                // q already includes the common exp(s*start). Differentiate
                // u*q + exp(s*start)*r before replacing the current q.
                for &(hi, lo) in row.remainder.iter().rev() {
                    let add = first.scale(D::sum(hi, lo));
                    let weight = (hi.abs() + lo.abs()) * first.norm();
                    if SLOPE {
                        dq = dq.rotate(u).plus(q.rotate(du)).plus(add.scale(origin));
                        dsize = (x + y) * dsize + size * du.norm() + weight * origin.0.abs();
                    }
                    q = q.rotate(u).plus(add);
                    size = (x + y) * size + weight;
                }
                value = value.plus(q);
                slope = slope.plus(dq);
                norm += size;
                slope_norm += dsize;
            }
            (value, norm, slope, slope_norm)
        };
        use crate::zspace::boundary::{sample_differences, Projection};
        if let Some(rows) = differences.direct[usize::from(alternating)].get_or_init(|| {
            #[cfg(test)]
            crate::zspace::DIFFERENCE_PREPARATIONS.with(|c| c.set(c.get() + 1));
            sample_differences(
                samples,
                weights,
                Projection::Whole,
                samples.len() - 1,
                alternating,
            )
        }) {
            let (q, n, dq, dn) = evaluate(&rows[0], &rows[1]);
            if let Some(pair) = close(q, n, dq, dn) {
                return Some(pair);
            }
        }
        // Only a *proven* centred Fourier lattice decouples the two
        // channels. The derivative interchanges their roles because its
        // extra factor t changes sign across the axis.
        let axis = zeros.reflection?;
        let [even, odd] = differences.folded[usize::from(alternating)]
            .get_or_init(|| {
                Some([
                    sample_differences(samples, weights, Projection::Even, axis, alternating)?,
                    sample_differences(samples, weights, Projection::Odd, axis, alternating)?,
                ])
            })
            .as_ref()?;
        let (r, rn, dr, drn) = evaluate(&even[0], &odd[1]);
        let (i, inorm, di, din) = evaluate(&odd[0], &even[1]);
        Some((
            finish(Pair(r.0, i.1), [rn, inorm], zeros.value)?,
            finish(Pair(di.0, dr.1), [din, drn], zeros.slope)?,
        ))
    }

    // Horner near DC uses -4 sin^2(t/2), never the rounded
    // subtraction 2*cos(t)-2. Choose independently per lane, and
    // keep the common sinusoid outside the coefficient bound.
    fn apply_stencil(
        rows: &[[(f64, f64); 4]],
        half: Pair,
        tick: Pair,
        offset: bool,
        cos: &mut Pair,
        sin: &mut Pair,
        bounds: &mut [f64; 4],
    ) {
        let x = D(-4., 0.) * half.1 * half.1;
        let mut lanes = [cos.0, cos.1, sin.1, -sin.0];
        let even = if offset { half.0 } else { Pair::ONE.0 };
        let odd = if offset { half.1 } else { tick.1 };
        for (i, (lane, bound)) in lanes.iter_mut().zip(bounds).enumerate() {
            if *bound == 0. {
                continue;
            }
            let mut u = D::default();
            let mut norm = 0.;
            for row in rows.iter().rev() {
                let (hi, lo) = row[i];
                u = u * x + D::sum(hi, lo);
                norm = norm * x.0.abs() + hi.abs() + lo.abs();
            }
            if norm < *bound * 0.5 {
                *lane = u * if i < 2 { even } else { odd };
                *bound = norm;
            }
        }
        *cos = Pair(lanes[0], lanes[1]);
        *sin = Pair(-lanes[3], lanes[2]);
    }

    struct Residual<'a> {
        a: &'a [ComplexScalar],
        b: &'a [ComplexScalar],
        weights: &'a [Scalar],
        target_weights: &'a [Scalar],
    }

    // Each Fourier lane has its own cancellation scale. A large
    // symmetric background must not hide a small antisymmetric signal
    // (or vice versa). Off the unit circle use the original polynomial.
    type Channels = [Option<crate::zspace::boundary::DifferenceRow>; 2];
    struct Differences {
        cosine: Channels,
        sine: Option<Channels>,
    }

    impl Residual<'_> {
        // Products of two f32s fit exactly; the low limb keeps even
        // a small difference between the two weighted inputs.
        fn at(&self, k: usize) -> Pair {
            let w = f64::from(self.weights[k]);
            let v = f64::from(self.target_weights[k]);
            Pair(
                D::sum(f64::from(self.a[k].re) * w, -f64::from(self.b[k].re) * v),
                D::sum(f64::from(self.a[k].im) * w, -f64::from(self.b[k].im) * v),
            )
        }

        fn differences(
            &self,
            first: usize,
            last: usize,
            fold: bool,
            alternating: bool,
        ) -> Differences {
            use crate::zspace::boundary::{difference_row, Projection};
            let rows = |projection| {
                std::array::from_fn(|i| {
                    difference_row(
                        (&self.a[first..=last], &self.weights[first..=last]),
                        (&self.b[first..=last], &self.target_weights[first..=last]),
                        i == 1,
                        projection,
                        alternating,
                    )
                })
            };
            Differences {
                cosine: rows(if fold {
                    Projection::Even
                } else {
                    Projection::Whole
                }),
                sine: fold.then(|| rows(Projection::Odd)),
            }
        }
    }

    // u = exp(step + i theta) - 1. Keep both small contributions
    // to Re(u) even when they almost cancel. Propagate separate
    // absolute envelopes for the real and imaginary channels.
    fn power_tick(step: f64, half: Pair) -> (Pair, f64, f64) {
        let q = D(step, 0.);
        let mut term = q;
        let mut delta = q;
        for k in 2..=30 {
            term = (term * q).over(f64::from(k));
            delta = delta + term;
        }
        let radius = Pair::ONE.0 + delta;
        let real = D(-2., 0.) * radius * half.1 * half.1;
        let u = Pair(delta + real, radius * half.rotate(half).1);
        let x = delta.0.abs() + real.0.abs();
        let y = u.1 .0.abs();
        (u, x, y)
    }

    // The existing basis already includes the common phase (and, on
    // tilted grids, the radius). Evaluate Q with that same origin. Add
    // each exact remainder at the origin before the next power of z-1.
    fn apply_differences(
        rows: &Differences,
        step: f64,
        half: Pair,
        basis: impl Fn(usize) -> Pair,
        cos: &mut Pair,
        sin: &mut Pair,
        bounds: &mut [f64; 4],
    ) {
        let (u, x, y) = power_tick(step, half);
        let mut lanes = [cos.0, cos.1, sin.1, -sin.0];
        let Pair(c, t) = basis(0);
        let evaluate = |row: &crate::zspace::boundary::DifferenceRow| {
            let mut q = Pair::default();
            let mut norm = 0.;
            for (j, &(hi, lo)) in row.quotient.iter().enumerate() {
                if hi == 0. && lo == 0. {
                    continue;
                }
                let d = D::sum(hi, lo);
                let Pair(a, b) = basis(j);
                q.0 = q.0 + a * d;
                q.1 = q.1 + b * d;
                norm += (hi.abs() + lo.abs()) * (a.0.abs() + b.0.abs());
            }
            for &(hi, lo) in row.remainder.iter().rev() {
                let r = D::sum(hi, lo);
                q = q.rotate(u);
                q.0 = q.0 + c * r;
                q.1 = q.1 + t * r;
                norm = (x + y) * norm + (hi.abs() + lo.abs()) * (c.0.abs() + t.0.abs());
            }
            (q, norm)
        };
        for i in 0..2 {
            let main = rows.cosine[i].as_ref().map(evaluate);
            let sine = match &rows.sine {
                Some(odd) => odd[i].as_ref().map(evaluate),
                None => main,
            };
            for (j, term) in [
                (i, main.map(|(q, n)| (q.0, n))),
                (i + 2, sine.map(|(q, n)| (q.1, n))),
            ] {
                let Some((z, norm)) = term else { continue };
                if norm < bounds[j] * 0.5 && z.0.is_finite() && z.1.is_finite() {
                    lanes[j] = z;
                    bounds[j] = norm;
                }
            }
        }
        *cos = Pair(lanes[0], lanes[1]);
        *sin = Pair(-lanes[3], lanes[2]);
    }

    fn apply_power(
        rows: &[[(f64, f64); 2]],
        step: f64,
        half: Pair,
        (anchor, sine): (Pair, f64),
        cos: &mut Pair,
        sin: &mut Pair,
        bounds: &mut [f64; 4],
    ) {
        let (u, x, y) = power_tick(step, half);
        let mut lanes = [cos.0, cos.1, sin.1, -sin.0];
        for i in 0..2 {
            if bounds[i] == 0. && bounds[i + 2] == 0. {
                continue;
            }
            let mut value = Pair::default();
            let (mut a, mut b) = (0., 0.);
            for row in rows.iter().rev() {
                let (hi, lo) = row[i];
                value = value.rotate(u);
                value.0 = value.0 + D::sum(hi, lo);
                (a, b) = (a * x + b * y + hi.abs() + lo.abs(), a * y + b * x);
            }
            // The polynomial is indexed from the first source, which
            // need not be the phase origin of this probe anymore.
            let value = value.rotate(anchor);
            let Pair(c, t) = anchor;
            let radius = c.0.abs() + t.0.abs();
            for (j, z, norm) in [(i, value.0, a + b * sine), (i + 2, value.1, b + a * sine)] {
                let scale = norm * radius;
                if scale < bounds[j] * 0.5 {
                    lanes[j] = z;
                    bounds[j] = scale;
                }
            }
        }
        *cos = Pair(lanes[0], lanes[1]);
        *sin = Pair(-lanes[3], lanes[2]);
    }

    // On the unit circle A* A depends only on the distance between two
    // knots. If the support midpoint is misleading (e.g. one tiny tail),
    // build the lag kernel once, then fold around each ambiguous column.
    // Matched probes cancel only in the odd part of the kernel.
    struct FourierLags {
        kernel: Vec<Pair>,
        sine_bound: f64,
        probes: usize,
        radial_floor: f64,
    }

    impl FourierLags {
        fn new(plan: &MellinEvalPlan, matched: &[bool], n: usize) -> Option<Self> {
            let mut kernel = super::workspace::<Pair>(n).ok()?;
            let mut sine_bound = 0.;
            let mut probes = 0;
            let mut radial_floor = 0.;
            for (&s, &paired) in plan.abscissae.iter().zip(matched) {
                if s.re != 0. {
                    // Keep the clipping allowance of decaying_basis before
                    // normalization: two factors bounded by 2^448 and a
                    // cutoff at 2^-970. Unclipped radii are below 2^617;
                    // retain room for subnormal products in both passes.
                    let x = f64::from(s.re) * f64::from(plan.log_start);
                    let step = f64::from(s.re) * f64::from(plan.log_step);
                    radial_floor += if needs_clipping(x, step, n) {
                        2f64.powi(-68)
                    } else {
                        2f64.powi(-384)
                    };
                    continue;
                }
                probes += 1;
                let half = Pair::half_tick(s.im, plan.log_step)?;
                let tick = half.rotate(half);
                if !paired {
                    sine_bound += sine_span(s.im, f64::from(plan.log_step), n);
                }
                let mut z = Pair::ONE;
                for k in &mut kernel {
                    k.0 = k.0 + z.0;
                    if !paired {
                        k.1 = k.1 + z.1;
                    }
                    z = z.rotate(tick);
                }
            }
            (probes != 0).then_some(Self {
                kernel,
                sine_bound,
                probes,
                radial_floor,
            })
        }

        fn column(
            &self,
            input: &Residual<'_>,
            plan: &MellinEvalPlan,
            p: usize,
            (tilt, bound): Column,
            (x, y): (Option<Scalar>, Option<Scalar>),
        ) -> Option<ComplexScalar> {
            let n = input.a.len();
            let count = self.probes as f64;
            let Pair(real, imag) = input.at(p);
            let norm = |d: D| d.0.abs() + d.1.abs();
            let (mut re, mut im) = (D::default(), D::default());
            let (mut er, mut ei) = (0., 0.);
            for (lag, &Pair(c, s)) in self.kernel.iter().enumerate().skip(1) {
                let Pair(a, b) = if lag < n - p {
                    input.at(p + lag)
                } else {
                    Pair::default()
                };
                let Pair(u, v) = p.checked_sub(lag).map(|k| input.at(k)).unwrap_or_default();
                if x.is_none() {
                    let even = a.fold(u)?;
                    let odd = b.fold(-v)?;
                    re = re + c * even + -(s * odd);
                    er += count * norm(even) + self.sine_bound * norm(odd);
                }
                if y.is_none() {
                    let even = b.fold(v)?;
                    let odd = a.fold(-u)?;
                    im = im + c * even + s * odd;
                    ei += count * norm(even) + self.sine_bound * norm(odd);
                }
            }
            // The centre contributes once for every Fourier probe. Its
            // two exact limbs stay separate until both tails are known.
            let lane = |d: D, lag: D, radial: D, mass: f64| {
                let error = 2. * drift(n, plan.len()) * mass + self.radial_floor;
                crate::zspace::boundary::lag_interval(
                    [d.0, d.1],
                    [lag.0, lag.1],
                    [radial.0, radial.1],
                    error,
                    (plan.log_step, input.weights[p]),
                    (self.probes, plan.len()),
                )
            };
            Some(ComplexScalar::new(
                x.or_else(|| lane(real, re, tilt.0, er + bound[0]))?,
                y.or_else(|| lane(imag, im, tilt.1, ei + bound[1]))?,
            ))
        }
    }

    #[test]
    fn replay_review_fourier_lags_agree_at_every_weighted_column() {
        use crate::zspace::boundary::{conjugate_pairs, training as physical};
        let c = ComplexScalar::new;
        for n in [12, 13] {
            let a: Vec<_> = (0..n)
                .map(|k| c((k % 5) as f32 - 2., k as f32 / 8.))
                .collect();
            let b: Vec<_> = (0..n)
                .map(|k| c(k as f32 / 16., (k % 4) as f32 - 2.))
                .collect();
            let w: Vec<_> = (0..n).map(|k| (k + 1) as f32 / 8.).collect();
            let v: Vec<_> = w.iter().rev().copied().collect();
            let input = Residual {
                a: &a,
                b: &b,
                weights: &w,
                target_weights: &v,
            };
            for frequencies in [
                [0., 0.125, -0.125, 3., -3.],
                [0., 0.125, -0.125, 3., 0.125],
                [-0.5, 1., -1.5, 2., -2.5],
            ] {
                let pts = frequencies.map(|omega| c(0., omega));
                let plan = MellinEvalPlan::many(-5., 0.25, &pts).unwrap();
                let matched = conjugate_pairs(&pts).unwrap();
                let lags = FourierLags::new(&plan, &matched, n).unwrap();
                let (_, expected, _) = physical(&a, &b, &w, &v, &pts, -5., 0.25).unwrap();
                for (j, z) in expected.iter().enumerate() {
                    for known in [(None, None), (Some(z.re), None), (None, Some(z.im))] {
                        assert_eq!(
                            lags.column(&input, &plan, j, Column::default(), known),
                            Some(*z),
                            "column {j}, n={n}"
                        );
                    }
                }
            }
        }
        let mixed = MellinEvalPlan::many(-5., 0.25, &[c(0., 1.), c(0.125, 1.)]).unwrap();
        let fourier = MellinEvalPlan::many(-5., 0.25, &[c(0., 1.)]).unwrap();
        let tilted = MellinEvalPlan::many(-5., 0.25, &[c(0.125, 1.)]).unwrap();
        let subset = FourierLags::new(&mixed, &[false, false], 4).unwrap();
        let pure = FourierLags::new(&fourier, &[false], 4).unwrap();
        assert_eq!(subset.probes, 1);
        assert!(FourierLags::new(&tilted, &[false], 4).is_none());
        for (u, v) in subset.kernel.iter().zip(pure.kernel) {
            assert_eq!(
                (u.0 .0, u.0 .1, u.1 .0, u.1 .1),
                (v.0 .0, v.0 .1, v.1 .0, v.1 .1)
            );
        }
    }

    // A loss tie does not invalidate gradient components whose
    // rounding has already been certified. Refine the scalar only
    // after every column is known to be usable.
    fn finish_loss(
        input: &Residual<'_>,
        plan: &MellinEvalPlan,
        loss: Option<Scalar>,
        out: Vec<ComplexScalar>,
    ) -> Option<(Scalar, Vec<ComplexScalar>, usize)> {
        if let Some(value) = loss {
            return Some((value, out, 0));
        }
        let (value, index) = crate::zspace::boundary::training_loss(
            (input.a, input.weights),
            (input.b, input.target_weights),
            &plan.abscissae,
            (plan.log_start, plan.log_step),
        )
        .ok()?;
        Some((value, out, index))
    }

    pub(super) fn training(
        a: &[ComplexScalar],
        b: &[ComplexScalar],
        weights: &[Scalar],
        target_weights: &[Scalar],
        plan: &MellinEvalPlan,
    ) -> Option<(Scalar, Vec<ComplexScalar>, usize)> {
        let n = a.len();
        let h = f64::from(plan.log_step);
        // Both directions use exactly represented integer offsets.
        // Only a clipped radial basis needs the additional span bound.
        let tilted_grid = plan.abscissae.iter().any(|s| s.re != 0.);
        if n == 0 || plan.is_empty() || (n as u64) > (1u64 << f64::MANTISSA_DIGITS) {
            return None;
        }
        let input = Residual {
            a,
            b,
            weights,
            target_weights,
        };
        let residual = |k| input.at(k);
        // A zero pad must not move the symmetry axis. In particular the
        // adjoint at a single impulse has no quadrature component.
        let active = |&k: &usize| {
            let Pair(x, y) = residual(k);
            x.0 != 0. || y.0 != 0.
        };
        let Some(first) = (0..n).find(active) else {
            return Some((0., super::workspace(n).ok()?, 0));
        };
        let last = (first..n).rev().find(active)?;
        let unit = || {
            crate::zspace::boundary::unit_training(
                &a[first..=last],
                &b[first..=last],
                &weights[first..=last],
                &target_weights[first..=last],
                plan.log_step,
            )
        };
        // At DC there is only one weighted sum, even for repeated points.
        if !tilted_grid && plan.abscissae.iter().all(|s| s.im == 0.) {
            let (loss, adjoint) = unit();
            let mut out = super::reserved(n).ok()?;
            out.extend(weights.iter().copied().map(adjoint));
            return Some((loss, out, 0));
        }
        // The common phase of a single impulse disappears from its loss
        // and diagonal derivative. Keep exact ties local to that knot.
        let diagonal = (first == last
            && (!tilted_grid || super::log_coordinate(plan.log_start, plan.log_step, first) == 0.))
            .then(|| {
                let (loss, adjoint) = unit();
                (loss, adjoint(weights[first]))
            });
        // Keep the expensive path lazy. If many columns or knots are
        // ambiguous the tiled fallback can share work across them.
        let mut budget = n.clamp(32, 256);
        let mut refine = |j: usize| {
            let mut knots = super::reserved(33).ok()?;
            knots.extend((first..=last).filter(active).take(33));
            if knots.len() > 32 {
                return None;
            }
            budget = budget.checked_sub(knots.len())?;
            crate::zspace::boundary::sparse_column(
                knots
                    .into_iter()
                    .map(|k| (k, a[k], b[k], weights[k], target_weights[k])),
                &plan.abscissae,
                plan.log_start,
                plan.log_step,
                j,
                weights[j],
            )
        };
        let matches = crate::zspace::boundary::conjugate_pairs(&plan.abscissae).ok()?;
        let paired = matches.iter().all(|&ok| ok);
        // Cosine is even in frequency; sine cross terms vanish on
        // conjugate pairs. Only unmatched probes constrain the latter.
        let cosines = reflection(plan, None)?;
        let sines = reflection(plan, Some(&matches))?;
        let inverted = !paired && cosines.allows(true) && even_sine_at_origin(plan, &matches)?;
        // On the real axis, a symmetric probe multiset makes the
        // adjoint kernel even in t_k + t_j, not in t_k - t_j.
        let radial = tilted_grid
            && paired
            && cosines.allows(true)
            && plan.abscissae.iter().all(|s| s.im == 0.);
        let local = |part: fn(Pair) -> D,
                     other: fn(Pair) -> D,
                     lane: fn(ComplexScalar) -> Scalar| {
            let (l, r) = if paired {
                let nonzero = |&j: &usize| part(residual(j)).0 != 0.;
                let l = (first..=last).find(nonzero)?;
                (l, (l..=last).rfind(nonzero)?)
            } else {
                (first, last)
            };
            let between = !(r - l).is_multiple_of(2);
            let center = l + (r - l) / 2;
            let column = if radial {
                reflected_knot(plan, l, r, n)?
            } else if between {
                return None;
            } else {
                center
            };
            let balanced =
                radial || super::log_coordinate(plan.log_start, plan.log_step, center) == 0.;
            let present = |d: D| d.0 != 0. || d.1 != 0.;
            if tilted_grid && !balanced && present(part(residual(center))) {
                return None;
            }
            for k in l..center + usize::from(between) {
                let left = residual(k);
                let right = residual(r - (k - l));
                let (x, y) = (part(left), part(right));
                if x.0 != -y.0 || x.1 != -y.1 || (present(x) && !cosines.allows(balanced)) {
                    return None;
                }
                if !paired {
                    let (u, v) = (other(left), other(right));
                    if inverted && balanced {
                        if u.0 != -v.0 || u.1 != -v.1 {
                            return None;
                        }
                    } else if u.0 != v.0 || u.1 != v.1 || (present(u) && !sines.allows(balanced)) {
                        return None;
                    }
                }
            }
            if between {
                return Some((column, 0.));
            }
            // Only the center sample survives. Its exponential is
            // one, but the outgoing weight belongs to the column.
            let (_, adjoint) = crate::zspace::boundary::unit_training(
                &a[center..=center],
                &b[center..=center],
                &weights[center..=center],
                &target_weights[center..=center],
                plan.log_step,
            );
            Some((column, lane(adjoint(weights[column]))))
        };
        let row_real = local(|p| p.0, |p| p.1, |p| p.re);
        let row_imag = local(|p| p.1, |p| p.0, |p| p.im);
        let unmatched = matches.iter().filter(|&&m| !m).count();
        // With a real-only (or imaginary-only) residual the orthogonal
        // derivative comes entirely from the unpaired points. Refine it
        // once, lazily, without redoing the full radial or Fourier sweeps. Never
        // add two independently rounded partial derivatives.
        let mut correction = None;
        let mut quadrature = |p: usize, imaginary: bool| {
            if unmatched == 0 || unmatched > plan.len() / 2 {
                return None;
            }
            if correction.is_none() {
                // Check the weighted difference, not the raw lanes: both
                // grids may contain the same nonzero background.
                if (first..=last).any(|k| {
                    let Pair(x, y) = residual(k);
                    let d = if imaginary { y } else { x };
                    d.0 != 0. || d.1 != 0.
                }) {
                    return None;
                }
                let mut tail = super::reserved(unmatched).ok()?;
                tail.extend(
                    plan.abscissae
                        .iter()
                        .zip(&matches)
                        .filter_map(|(&s, &m)| (!m).then_some(s)),
                );
                let (_, gradient, _) = crate::zspace::boundary::training_mean(
                    a,
                    b,
                    weights,
                    target_weights,
                    &tail,
                    (plan.log_start, plan.log_step),
                    plan.len(),
                )
                .ok()?;
                correction = Some((imaginary, gradient));
            }
            let (lane, grad) = correction.as_ref()?;
            if *lane != imaginary {
                return None;
            }
            grad.get(p).map(|v| if imaginary { v.im } else { v.re })
        };
        // Limit extra work to O(knots * points), even if every
        // narrowed column is uncertain.
        let lags = std::cell::OnceCell::new();
        let mut columns = plan.len();
        let mut refold = |p, tilt, xy| {
            columns = columns.checked_sub(1)?;
            lags.get_or_init(|| FourierLags::new(plan, &matches, n))
                .as_ref()?
                .column(&input, plan, p, tilt, xy)
        };
        let cast = narrow(n, plan.len());
        let factor = h * h / plan.len() as f64;
        let finish = |p: usize, (wave, wb): Column, tilt: Column| {
            let Pair(x, y) = wave.plus(tilt.0);
            let scale = 2. * f64::from(weights[p]) * factor;
            let re = x.0 * scale;
            let im = y.0 * scale;
            let bounds = [
                (wb[0] + tilt.1[0]) * scale.abs(),
                (wb[1] + tilt.1[1]) * scale.abs(),
            ];
            if let Some((_, value)) = diagonal.filter(|_| p == first) {
                return Some(value);
            }
            let entry = |row: Option<(usize, Scalar)>, x: f64, bound: f64| {
                if let Some((_, value)) = row.filter(|(index, _)| *index == p) {
                    return Some(value);
                }
                // A proven overflow is not a rounding ambiguity. Keep
                // the entire gap from the f32 overflow midpoint to 2^128.
                let error = drift(n, plan.len()) * bound + 16. * f64::EPSILON * x.abs();
                if x.is_finite() && x.abs() - error >= 2f64.powi(128) {
                    Some(x as Scalar)
                } else {
                    cast(x, bound)
                }
            };
            let x = entry(row_real, re, bounds[0]);
            let y = entry(row_imag, im, bounds[1]);
            x.zip(y)
                .map(|(r, i)| ComplexScalar::new(r, i))
                .or_else(|| refine(p))
                .or_else(|| refold(p, tilt, (x, y)))
                .or_else(|| match (x, y) {
                    (Some(r), None) => Some(ComplexScalar::new(r, quadrature(p, true)?)),
                    (None, Some(i)) => Some(ComplexScalar::new(quadrature(p, false)?, i)),
                    _ => None,
                })
        };
        assemble(&input, plan, (first, last), diagonal, &matches, finish)
    }

    type Column = (Pair, [f64; 2]);
    type Stencil = Vec<[(f64, f64); 4]>;

    // A unit-radius probe retains its even/odd decomposition even
    // inside a mixed grid. Keep its adjoint in two limbs until the
    // non-unit radii have been added to the same output knot.
    struct FourierBatch {
        first: usize,
        last: usize,
        coeff: Vec<(Pair, Pair)>,
        bounds: [f64; 4],
        stencil: std::cell::OnceCell<Option<Stencil>>,
        differences: [std::cell::OnceCell<Differences>; 2],
        adjoint: [f64; 4],
        grad: Vec<[Pair; 2]>,
        basis: Vec<Pair>,
    }

    impl FourierBatch {
        fn new(input: &Residual<'_>, first: usize, last: usize) -> Option<Self> {
            let n = input.a.len();
            let residual = |k| input.at(k);
            let axis = first + last;
            let mid = axis.div_ceil(2);
            // Emit derivatives on *both* padded sides, even if a reflected
            // index is outside the grid. Only its source is then zero.
            let end = n.max(axis + 1);
            let mut coeff = super::reserved(end - mid).ok()?;
            let mut bounds = [0.; 4];
            for k in mid..end {
                let j = axis.checked_sub(k);
                let Pair(x, y) = if k < n { residual(k) } else { Pair::default() };
                let (even, odd) = if j == Some(k) {
                    (Pair(x, y), Pair::default())
                } else {
                    let Pair(u, v) = j.map(residual).unwrap_or_default();
                    (Pair(x.fold(u)?, y.fold(v)?), Pair(x.fold(-u)?, y.fold(-v)?))
                };
                for (bound, d) in bounds.iter_mut().zip([even.0, even.1, odd.0, odd.1]) {
                    *bound += d.0.abs() + d.1.abs();
                }
                coeff.push((even, odd));
            }

            let stencil = std::cell::OnceCell::new();
            let differences = Default::default();
            let adjoint = [0.; 4];
            let grad = super::workspace::<[Pair; 2]>(coeff.len()).ok()?;
            let basis = super::workspace::<Pair>(coeff.len()).ok()?;
            Some(Self {
                first,
                last,
                coeff,
                bounds,
                stencil,
                differences,
                adjoint,
                grad,
                basis,
            })
        }

        fn push(
            &mut self,
            input: &Residual<'_>,
            s: ComplexScalar,
            step: Scalar,
            matched: bool,
        ) -> Option<(Pair, f64)> {
            let first = self.first;
            let last = self.last;
            let axis = first + last;
            let mid = axis.div_ceil(2);
            let n = input.a.len();
            let h = f64::from(step);
            let (a, b) = (input.a, input.b);
            let (weights, target_weights) = (input.weights, input.target_weights);
            let bounds = self.bounds;
            let (coeff, basis, grad) = (&self.coeff, &mut self.basis, &mut self.grad);
            let (stencil, differences, adjoint) =
                (&self.stencil, &self.differences, &mut self.adjoint);
            let half = Pair::half_tick(s.im, step)?;
            let tick = half.rotate(half);
            let mut phase = if axis.is_multiple_of(2) {
                Pair::ONE
            } else {
                half
            };
            let mut cos = Pair::default();
            let mut sin = Pair::default();
            for (slot, &(Pair(x, y), Pair(u, v))) in basis.iter_mut().zip(coeff) {
                *slot = phase;
                let Pair(c, t) = phase;
                cos.0 = cos.0 + c * x;
                cos.1 = cos.1 + c * y;
                sin.0 = sin.0 + -(t * v);
                sin.1 = sin.1 + t * u;
                phase = phase.rotate(tick);
            }
            let mut local = bounds;
            if let Some((alternating, half)) = half.difference_phase().filter(|_| {
                [cos.0, cos.1, sin.1, sin.0]
                    .iter()
                    .zip(bounds)
                    .any(|(x, b)| x.0.abs() < b * 1e-4)
            }) {
                let compact = stencil.get_or_init(|| {
                    crate::zspace::boundary::shifted_stencil(
                        (&a[first..=last], &weights[first..=last]),
                        (&b[first..=last], &target_weights[first..=last]),
                    )
                });
                if let Some(rows) = compact.as_ref().filter(|_| !alternating) {
                    apply_stencil(
                        rows,
                        half,
                        tick,
                        !axis.is_multiple_of(2),
                        &mut cos,
                        &mut sin,
                        &mut local,
                    );
                } else if alternating || last - first >= 129 {
                    let rows = differences[usize::from(alternating)]
                        .get_or_init(|| input.differences(first, last, true, alternating));
                    apply_differences(
                        rows,
                        0.,
                        half,
                        |j| {
                            if first + j >= mid {
                                basis[first + j - mid]
                            } else {
                                let Pair(c, u) = basis[last - j - mid];
                                Pair(c, -u)
                            }
                        },
                        &mut cos,
                        &mut sin,
                        &mut local,
                    );
                }
            }
            // One near-zero frequency can have a much smaller residual
            // envelope than the others. Carry its own bound into A*.
            let [er, ei, ur, ui] = local;
            let f = if matched { 0. } else { sine_span(s.im, h, n) };
            adjoint[0] += er + f * ui;
            adjoint[1] += ei + f * ur;
            adjoint[2] += ur + f * ei;
            adjoint[3] += ui + f * er;
            let norm = er + ei + ur + ui;
            let err = Pair(cos.0 + sin.0, cos.1 + sin.1);
            // The cross terms cancel within each exact conjugate pair.
            // Keep only the excess copies at an unmatched frequency.
            let (a, b) = if matched { (cos, sin) } else { (err, err) };
            for ([even, odd], &Pair(c, t)) in grad.iter_mut().zip(basis.iter()) {
                even.0 = even.0 + a.0 * c;
                even.1 = even.1 + a.1 * c;
                odd.0 = odd.0 + b.1 * t;
                odd.1 = odd.1 + -(b.0 * t);
            }
            Some((err, norm))
        }

        fn column(&self, p: usize) -> Column {
            let axis = self.first + self.last;
            let mid = axis.div_ceil(2);
            let left = p < mid;
            let k = if left { axis - p } else { p };
            let [Pair(cr, ci), Pair(sr, si)] = self.grad[k - mid];
            let [mut nr, mut ni, odd_re, odd_im] = self.adjoint;
            if axis.checked_sub(k) != Some(k) {
                nr += odd_re;
                ni += odd_im;
            }
            let re = cr + if left { -sr } else { sr };
            let im = ci + if left { -si } else { si };
            (Pair(re, im), [nr, ni])
        }
    }

    // t_j = -(t_l + t_r)/2 iff 4*start + (l+r+2*j)*step = 0.
    // The quotient only proposes an index. Certify the integer relation
    // with an exact-zero FMA on binary32 inputs before using symmetry.
    fn reflected_knot(plan: &MellinEvalPlan, l: usize, r: usize, n: usize) -> Option<usize> {
        let target = -4. * f64::from(plan.log_start);
        let step = f64::from(plan.log_step);
        let axis = target / step;
        if !(0.0..=(1u64 << f64::MANTISSA_DIGITS) as f64).contains(&axis)
            || axis.fract() != 0.
            || axis.mul_add(step, -target) != 0.
        {
            return None;
        }
        let twice = (axis as u64).checked_sub(l as u64 + r as u64)?;
        if !twice.is_multiple_of(2) || twice / 2 >= n as u64 {
            return None;
        }
        Some((twice / 2) as usize)
    }

    enum Reflection {
        AnyCenter,
        ZeroOnly,
        None,
    }

    impl Reflection {
        fn allows(&self, at_zero: bool) -> bool {
            matches!(self, Self::AnyCenter) || (at_zero && matches!(self, Self::ZeroOnly))
        }
    }

    // Away from t=0 opposite radii have different weights. At t=0
    // reflection is exact when multiplicities match at each frequency.
    // For sine, first discard the pairs that cancel independently of
    // radius. For cosine, either sign of the frequency is equivalent.
    fn reflection(plan: &MellinEvalPlan, paired: Option<&[bool]>) -> Option<Reflection> {
        let probes = plan
            .abscissae
            .iter()
            .enumerate()
            .filter(|(i, s)| s.re != 0. && paired.is_none_or(|matched| !matched[*i]));
        let count = probes.clone().count();
        if count == 0 {
            return Some(Reflection::AnyCenter);
        }
        if plan.log_start > 0. {
            return Some(Reflection::None);
        }
        let mut swapped = super::reserved(count).ok()?;
        swapped.extend(probes.map(|(_, s)| {
            let key = if paired.is_some() { s.im } else { s.im.abs() };
            ComplexScalar::new(key, s.re)
        }));
        let matched = crate::zspace::boundary::conjugate_pairs(&swapped).ok()?;
        Some(if matched.iter().all(|&ok| ok) {
            Reflection::ZeroOnly
        } else {
            Reflection::None
        })
    }

    // At the output knot t=0, each s and -s contributes an even
    // kernel exp(s*t) + exp(-s*t), including its imaginary part.
    // Conjugate pairs already cancel from the sine kernel. For what
    // remains, conjugating (sign(re)*im, re) matches exactly -s,
    // counting repetitions. A leftover pure frequency has no partner.
    fn even_sine_at_origin(plan: &MellinEvalPlan, matched: &[bool]) -> Option<bool> {
        let mut rotated = super::reserved(matched.iter().filter(|&&m| !m).count()).ok()?;
        for (s, &paired) in plan.abscissae.iter().zip(matched) {
            if paired {
                continue;
            }
            if s.re == 0. {
                return Some(false);
            }
            let key = if s.re < 0. { -s.im } else { s.im };
            rotated.push(ComplexScalar::new(key, s.re));
        }
        let pairs = crate::zspace::boundary::conjugate_pairs(&rotated).ok()?;
        Some(pairs.iter().all(|&ok| ok))
    }

    fn needs_clipping(x: f64, step: f64, n: usize) -> bool {
        // Keep two full limbs for even a product of f32 subnormals.
        // A small radius is not by itself evidence of cancellation.
        let limit = f64::from(f64::MANTISSA_DIGITS as i32 * -2 - f64::MIN_EXP - 2 * 149)
            * std::f64::consts::LN_2;
        step.abs() > 512. || x.abs() > limit || (x + step * (n - 1) as f64).abs() > limit
    }

    fn clipped_exp(u: D) -> D {
        if u.0 < -680. {
            D::default()
        } else if u.0 < -512. {
            let half = u.over(2.).radial();
            half * half
        } else {
            u.radial()
        }
    }

    // Pick a common phase for A and A*. Leave the largest weighted
    // residual on the real axis of the rotor, so its diagonal term
    // cannot swamp a distant quadrature contribution. Log magnitudes
    // only choose a basis: no sample is rounded away or skipped.
    fn phase_origin(samples: &[Pair], step: f64) -> usize {
        let mut best = f64::NEG_INFINITY;
        let mut origin = 0;
        for (j, &Pair(x, y)) in samples.iter().enumerate() {
            let norm = x.0.abs() + y.0.abs();
            if norm > 0. {
                let score = norm.ln() + step * j as f64;
                if score > best {
                    best = score;
                    origin = j;
                }
            }
        }
        origin
    }

    // Do not grow a rotor back from an underflowed endpoint. Walk
    // amplitudes downhill independently of the phase origin.
    fn decaying_basis(
        basis: &mut [Pair],
        origin: usize,
        peak: D,
        step: f64,
        tick: Pair,
        envelope: f64,
    ) -> Option<()> {
        let n = basis.len();
        let rising = step > 0.;
        // Bound both the weighted L1 residual and the largest adjoint
        // coefficient, including the step and the maximum radial gain.
        // Clipping a tail or a tick at 2^-970 then perturbs either mean
        // by < 2^(2*368 - 970 + 6), below the first cast guard (2^-202).
        // The step floor bounds unscaled factors by 2^448 too, leaving
        // room to accumulate their products before normalization.
        if peak.0 > 320. || envelope * peak.0.max(0.).exp() > 2f64.powi(368) {
            return None;
        }
        let mut r = clipped_exp(peak);
        let decay = clipped_exp(D(-step.abs(), 0.));
        let cutoff = 2f64.powi(-970);
        for j in 0..n {
            if r.0 < cutoff {
                r = D::default();
            }
            basis[if rising { n - 1 - j } else { j }] = Pair(r, D::default());
            r = r * decay;
        }
        let Pair(c, t) = tick;
        let (left, right) = basis.split_at_mut(origin);
        let apply = |p: &mut Pair, phase: Pair| {
            *p = Pair(p.0 * phase.0, p.0 * phase.1);
        };
        let mut phase = Pair::ONE;
        for v in right {
            apply(v, phase);
            phase = phase.rotate(tick);
        }
        phase = Pair::ONE;
        for v in left.iter_mut().rev() {
            phase = phase.rotate(Pair(c, -t));
            apply(v, phase);
        }
        Some(())
    }

    // Near DC every sine term in the rotor carries a factor of the
    // phase step. Across n samples |sin(j * step)| <= n * |step|.
    // Keep headroom for both halves of a product, and never infer
    // small error from a phase that only wraps back near zero.
    fn sine_span(omega: Scalar, h: f64, n: usize) -> f64 {
        (2. * f64::from(omega.abs()) * h * n as f64).min(1.)
    }

    // Walk probes in the requested order for loss diagnostics. The
    // Fourier and tilted adjoints have separate phase and error budgets
    // but share one normalization across the full plan.
    fn assemble(
        input: &Residual<'_>,
        plan: &MellinEvalPlan,
        (first, last): (usize, usize),
        diagonal: Option<(Scalar, ComplexScalar)>,
        paired: &[bool],
        mut finish: impl FnMut(usize, Column, Column) -> Option<ComplexScalar>,
    ) -> Option<(Scalar, Vec<ComplexScalar>, usize)> {
        let weights = input.weights;
        let power = std::cell::OnceCell::new();
        let differences: [std::cell::OnceCell<Differences>; 2] = Default::default();
        let n = weights.len();
        let h = f64::from(plan.log_step);
        let start = f64::from(plan.log_start);
        // In a mixed plan the DC row has no phase uncertainty. Sum
        // weighted residuals exactly once, not as the limit of a rotor.
        let mut dc = None;
        let mut constant = Pair::default();
        let mut fourier = if plan.abscissae.iter().any(|s| s.re == 0. && s.im != 0.) {
            Some(FourierBatch::new(input, first, last)?)
        } else {
            None
        };
        let tilted = plan.abscissae.iter().any(|s| s.re != 0.);
        let width = if tilted { n } else { 0 };
        let mut samples = Vec::new();
        if tilted {
            samples = super::reserved(last - first + 1).ok()?;
            samples.extend((first..=last).map(|j| input.at(j)));
        }
        let mut forward = Vec::new();
        // One conservative bound for the plan, not one full scan per probe.
        let mass = samples
            .iter()
            .map(|Pair(x, y)| x.0.abs() + x.1.abs() + y.0.abs() + y.1.abs())
            .fold(0., f64::max)
            * n as f64;
        let weight = weights
            .iter()
            .map(|&w| f64::from(w).abs())
            .fold(1., f64::max);
        let envelope = 2. * mass.max(weight) * h.max(2f64.powi(-80));
        let mut basis = super::workspace::<Pair>(width).ok()?;
        let mut grad = super::workspace::<Column>(width).ok()?;
        let mut total = D::default();
        let uncertainty = drift(n, plan.len());
        let mut scale = 0.;
        // Consecutive frequencies on a vertical line share the pivot.
        let mut previous_step = 0.;
        let mut origin = first;
        let mut prefix = super::LossPrefix::new(plan.len());
        for (i, (&s, &matched)) in plan.abscissae.iter().zip(paired).enumerate() {
            if s.re == 0. {
                let (err, norm) = if s.im == 0. {
                    let r = if let Some(value) = dc {
                        value
                    } else {
                        let range = first..=last;
                        let [(x, u), (y, v)] = crate::zspace::boundary::dc_residual(
                            (&input.a[range.clone()], &weights[range.clone()]),
                            (&input.b[range.clone()], &input.target_weights[range]),
                        )?;
                        let value = Pair(D::sum(x, u), D::sum(y, v));
                        dc = Some(value);
                        value
                    };
                    constant = constant.plus(r);
                    (r, r.norm())
                } else {
                    fourier.as_mut()?.push(input, s, plan.log_step, matched)?
                };
                total = total + err.0 * err.0 + err.1 * err.1;
                let bound = squared_scale(err, norm, uncertainty);
                scale += bound;
                let Pair(D(x, _), D(y, _)) = err;
                if prefix.exceeds(i, (x * x + y * y) * h * h, uncertainty * bound * h * h) {
                    return prefix.rejection();
                }
                continue;
            }
            let sine = sine_span(s.im, h, n);
            let x = f64::from(s.re) * start;
            let step = f64::from(s.re) * h;
            if step != previous_step {
                origin = first + phase_origin(&samples, step);
                previous_step = step;
            }
            let half = Pair::half_tick(s.im, plan.log_step)?;
            let tick = half.rotate(half);
            let mut correction = None;
            let clipped = needs_clipping(x, step, n);
            if clipped {
                // A zero pad contributes to the adjoint but not the residual.
                // Balance their log peaks a <= b at (a + b)/2: the two
                // shifts cancel in A* A. Undo the doubled forward shift
                // in the loss. Neither exp(b) nor exp(-a) has to fit.
                let (src, dst) = if step > 0. { (last, n - 1) } else { (first, 0) };
                let midpoint = D::sum(src as f64, dst as f64).over(2.);
                let peak = D(x, 0.) + D(step, 0.) * midpoint;
                decaying_basis(&mut basis, origin, peak, step, tick, envelope)?;
                if src != dst {
                    if forward.is_empty() {
                        forward = super::workspace(samples.len()).ok()?;
                    }
                    decaying_basis(&mut forward, origin - first, peak, step, tick, envelope)?;
                    let gap = D(src.abs_diff(dst) as f64, 0.) * D(-step.abs(), 0.);
                    correction = Some(clipped_exp(gap));
                }
            } else {
                let Pair(c, t) = tick;
                // The common phase at 'origin' cancels exactly, including for
                // large log_start. Its radius remains in both passes.
                let r = (D(x, 0.) + D(step, 0.) * D(origin as f64, 0.)).radial();
                basis[origin] = Pair(r, D::default());
                for backwards in [false, true] {
                    let dr = D(if backwards { -step } else { step }, 0.).radial();
                    let tick = Pair(c * dr, if backwards { -(t * dr) } else { t * dr });
                    let mut v = basis[origin];
                    let count = if backwards { origin } else { n - origin - 1 };
                    for j in 1..=count {
                        v = v.rotate(tick);
                        basis[if backwards { origin - j } else { origin + j }] = v;
                    }
                }
            }
            let mut cos = Pair::default();
            let mut sin = Pair::default();
            let (mut cr, mut ci, mut sr, mut si) = (0., 0., 0., 0.);
            let source = if correction.is_some() {
                &forward[..]
            } else {
                &basis[first..=last]
            };
            for (j, (&Pair(a, b), &Pair(c, t))) in samples.iter().zip(source).enumerate() {
                cos.0 = cos.0 + a * c;
                cos.1 = cos.1 + b * c;
                sin.0 = sin.0 + -(b * t);
                sin.1 = sin.1 + a * t;
                let bound = c.0.abs() + t.0.abs();
                cr += a.0.abs() * bound;
                ci += b.0.abs() * bound;
                if first + j != origin && s.im != 0. {
                    sr += a.0.abs() * bound * sine;
                    si += b.0.abs() * bound * sine;
                }
            }
            let mut bounds = [cr, ci, sr, si];
            if let Some((alternating, half)) = half.difference_phase().filter(|_| {
                !clipped
                    && step.abs() <= 0.5
                    && [cos.0, cos.1, sin.1, sin.0]
                        .iter()
                        .zip(bounds)
                        .any(|(x, b)| x.0.abs() < b * 1e-4)
            }) {
                let compact = power.get_or_init(|| {
                    crate::zspace::boundary::shifted_power(
                        (&input.a[first..=last], &weights[first..=last]),
                        (&input.b[first..=last], &input.target_weights[first..=last]),
                    )
                });
                if let Some(rows) = compact.as_ref().filter(|_| !alternating) {
                    apply_power(
                        rows,
                        step,
                        half,
                        (source[0], if origin == first { 0. } else { sine }),
                        &mut cos,
                        &mut sin,
                        &mut bounds,
                    );
                } else if alternating || last - first >= 129 {
                    let rows = differences[usize::from(alternating)]
                        .get_or_init(|| input.differences(first, last, false, alternating));
                    apply_differences(
                        rows,
                        step,
                        half,
                        |j| source[j],
                        &mut cos,
                        &mut sin,
                        &mut bounds,
                    );
                }
            }
            let [cr, ci, sr, si] = bounds;
            let err = Pair(cos.0 + sin.0, cos.1 + sin.1);
            let bound = squared_scale(err, cr + ci + sr + si, uncertainty);
            let Pair(D(x, _), D(y, _)) = err;
            let physical = correction.map_or(1., |q| q.0) * h * h;
            if prefix.exceeds(
                i,
                (x * x + y * y) * physical,
                uncertainty * bound * physical,
            ) {
                return prefix.rejection();
            }
            if let Some(q) = correction {
                total = total + (err.0 * err.0 + err.1 * err.1) * q;
                scale += bound * q.0;
            } else {
                total = total + err.0 * err.0 + err.1 * err.1;
                scale += bound;
            }
            let (even, odd) = if matched { (cos, sin) } else { (err, err) };
            let (er, ei, ur, ui) = if matched {
                (cr, ci, sr, si)
            } else {
                (cr + si, ci + sr, ci + sr, cr + si)
            };
            for (j, ((g, b), &Pair(c, t))) in grad.iter_mut().zip(&basis).enumerate() {
                g.0 = g.0 + (c * even.0 + t * odd.1);
                g.1 = g.1 + (c * even.1 + -(t * odd.0));
                let radius = c.0.abs() + t.0.abs();
                let odd = if j == origin { 0. } else { sine };
                b[0] += radius * (er + odd * ur);
                b[1] += radius * (ei + odd * ui);
            }
        }
        let cast = narrow(n, plan.len());
        let factor = h * h / plan.len() as f64;
        let loss = diagonal
            .map(|d| d.0)
            .or_else(|| cast(total.0 * factor, scale * factor));
        let mut out = super::reserved(n).ok()?;
        for i in 0..n {
            let (mut wave, mut bounds) = fourier
                .as_ref()
                .map(|batch| batch.column(i))
                .unwrap_or_default();
            if dc.is_some() {
                wave = wave.plus(constant);
                bounds[0] += constant.0 .0.abs();
                bounds[1] += constant.1 .0.abs();
            }
            let wave = (wave, bounds);
            let tilt = grad.get(i).copied().unwrap_or_default();
            let g = finish(i, wave, tilt)?;
            out.push(g);
            if !g.re.is_finite() || !g.im.is_finite() {
                // Earlier columns are certified. The caller validates
                // the loss first, then reports this first invalid knot.
                break;
            }
        }
        finish_loss(input, plan, loss, out)
    }
}

// A single large sample need not overflow the mean. Certify the
// sum against the *whole* divisor before abandoning an adjoint.
// Keep the first possibly overflowing point in input order. If its
// range straddles the boundary, defer the diagnostic to a finer pass.
struct LossPrefix {
    limit: f64,
    lower: f64,
    first: Option<(usize, bool)>,
}

impl LossPrefix {
    fn new(count: usize) -> Self {
        Self {
            limit: (count as f64).next_up() * 2f64.powi(128),
            lower: 0.,
            first: None,
        }
    }

    fn exceeds(&mut self, i: usize, term: f64, uncertainty: f64) -> bool {
        if !term.is_finite() || !uncertainty.is_finite() {
            self.first = None;
            return true;
        }
        let error = uncertainty + 16. * f64::EPSILON * term.abs();
        let lower = (term - error).max(0.);
        if self.first.is_none() && term + error >= f64::from(Scalar::MAX) {
            self.first = Some((i, lower >= 2f64.powi(128)));
        }
        self.lower = (self.lower + lower).next_down().max(0.);
        self.lower >= self.limit
    }

    fn rejection(&self) -> Option<(Scalar, Vec<ComplexScalar>, usize)> {
        let (i, certain) = self.first?;
        certain.then(|| (Scalar::INFINITY, Vec::new(), i))
    }
}

// The forward and the adjoint share the same basis. Track an absolute
// scale per component so a large imaginary channel cannot mask a zero
// real residual. Ambiguous points or updates replay the plan in fixed
// point before conversion to the public f32 format.
fn training_fast(
    a: &[ComplexScalar],
    b: &[ComplexScalar],
    weights: &[Scalar],
    target_weights: &[Scalar],
    plan: &MellinEvalPlan,
) -> Option<(Scalar, Vec<ComplexScalar>, usize)> {
    if plan.abscissae.first().is_some_and(|&first| {
        crate::zspace::boundary::radial_loss_overflows(
            (a, weights),
            (b, target_weights),
            first,
            (plan.log_start, plan.log_step),
            plan.len(),
        )
    }) {
        return Some((Scalar::INFINITY, Vec::new(), 0));
    }
    // Even a short grid can carry thousands of conjugate probes. Try the
    // compensated adjoint once before escalating the whole plan. Preserve
    // the centered-first order on long Fourier series.
    let centered_first = a.len() >= 128 && plan.abscissae.iter().all(|s| s.re == 0.);
    let extended = || centered::training(a, b, weights, target_weights, plan);
    let fast = || training_binary64(a, b, weights, target_weights, plan);
    if centered_first {
        extended().or_else(fast)
    } else {
        fast().or_else(extended)
    }
}

fn training_binary64(
    a: &[ComplexScalar],
    b: &[ComplexScalar],
    weights: &[Scalar],
    target_weights: &[Scalar],
    plan: &MellinEvalPlan,
) -> Option<(Scalar, Vec<ComplexScalar>, usize)> {
    use num_complex::Complex64 as C;
    let wide = |v: ComplexScalar| C::new(f64::from(v.re), f64::from(v.im));
    let magnitude = |x: C| C::new(x.re.abs(), x.im.abs());
    let bound = |x: C, y: C| {
        C::new(
            x.re.abs() * y.re.abs() + x.im.abs() * y.im.abs(),
            x.im.abs() * y.re.abs() + x.re.abs() * y.im.abs(),
        )
    };
    let steps = a.len() as f64 + plan.len() as f64;
    let relative = 16. * steps * f64::EPSILON / f64::from(Scalar::EPSILON);
    let ambiguous = |v: C, n: C| {
        [(v.re, n.re), (v.im, n.im)]
            .iter()
            .any(|&(x, t)| !x.is_finite() || !t.is_finite() || (t > 0. && x.abs() <= relative * t))
    };
    let mut basis = workspace::<C>(a.len()).ok()?;
    let mut gradient = workspace::<(C, C)>(a.len()).ok()?;
    let mut loss = 0.;
    let mut loss_scale = 0.;
    let mut overflow = None;
    let mut prefix = LossPrefix::new(plan.len());
    let h = f64::from(plan.log_step);
    for (i, &s) in plan.abscissae.iter().enumerate() {
        if crate::zspace::needs_physical(
            plan.prefactors[i],
            plan.z_points[i],
            s,
            plan.log_start,
            plan.log_step,
        ) {
            return None;
        }
        let tick = (wide(s) * h).exp();
        // The global phase cancels exactly in |err|^2 and conj(v)*err.
        // Start on the real axis. After rotation, either lane can be the
        // small difference of two large products: its uncertainty depends
        // on the whole radius, not just its rounded component.
        let mut v = C::new((f64::from(s.re) * f64::from(plan.log_start)).exp() * h, 0.);
        let envelope = |k: usize, z: C| {
            if k == 0 || s.im == 0. {
                z
            } else {
                let radius = z.re.abs() + z.im.abs();
                C::new(radius, radius)
            }
        };
        let mut err = C::default();
        let mut size = C::default();
        for (k, slot) in basis.iter_mut().enumerate() {
            *slot = v;
            let x = wide(a[k]) * f64::from(weights[k]);
            let y = wide(b[k]) * f64::from(target_weights[k]);
            // The products are exact in binary64; a close subtraction
            // is exact too. Accumulation error scales with the residual,
            // not the magnitude of two nearly identical input signals.
            let delta = x - y;
            err += v * delta;
            size += bound(envelope(k, v), magnitude(delta));
            v *= tick;
        }
        if ambiguous(err, size) {
            return None;
        }
        let term = err.norm_sqr();
        if !(term as Scalar).is_finite() {
            overflow.get_or_insert(i);
        }
        loss += term;
        // The error in |e|^2 includes the error of the residual
        // before cancellation, not just the final multiplication.
        let scale = 3. * size.norm_sqr();
        loss_scale += scale;
        if prefix.exceeds(i, term, (relative * f64::from(Scalar::EPSILON)) * scale) {
            return prefix.rejection();
        }
        for (k, (g, t)) in gradient.iter_mut().enumerate() {
            let z = basis[k].conj() * f64::from(weights[k]);
            *g += z * err;
            *t += bound(envelope(k, z), size);
        }
    }
    let count = plan.len() as f64;
    let at_boundary = |x: f64, bound: f64| {
        let uncertainty = (relative * f64::from(Scalar::EPSILON)) * bound;
        x.abs() >= f64::from(Scalar::MAX) * 0.99
            || crate::zspace::boundary::near_midpoint(x, uncertainty)
    };
    let mean_loss = loss / count;
    if !loss_scale.is_finite() || at_boundary(mean_loss, loss_scale / count) {
        return None;
    }
    drop(basis);
    let mut grad = reserved(a.len()).ok()?;
    for (v, t) in gradient {
        if ambiguous(v, t) {
            return None;
        }
        let d = v * (2. / count);
        let b = t * (2. / count);
        if at_boundary(d.re, b.re) || at_boundary(d.im, b.im) {
            return None;
        }
        grad.push(ComplexScalar::new(d.re as Scalar, d.im as Scalar));
    }
    Some((mean_loss as Scalar, grad, overflow.unwrap_or(0)))
}

/// Pre-sampled log lattice with helpers for Mellin/Hilbert evaluations.
#[derive(Clone, Debug)]
pub struct MellinLogGrid {
    log_start: Scalar,
    log_step: Scalar,
    samples: Vec<ComplexScalar>,
    weights: Vec<Scalar>,
    weighted: Vec<ComplexScalar>,
    rounded: bool,
}

// The product of two finite binary32 numbers is exact in binary64.
// A preweighted series cannot represent every such product, notably
// a half-weighted subnormal at either end of the trapezoid.
fn rounded_products(
    samples: &[ComplexScalar],
    weights: &[Scalar],
    series: &[ComplexScalar],
) -> bool {
    samples
        .iter()
        .zip(weights)
        .zip(series)
        .any(|((&v, &w), &c)| {
            f64::from(v.re) * f64::from(w) != f64::from(c.re)
                || f64::from(v.im) * f64::from(w) != f64::from(c.im)
        })
}

impl MellinLogGrid {
    /// Construct a grid from existing log-uniform samples.
    pub fn new(
        log_start: Scalar,
        log_step: Scalar,
        samples: Vec<ComplexScalar>,
    ) -> MellinResult<Self> {
        Self::new_with_window(
            log_start,
            log_step,
            samples,
            LogLatticeWindow::Rectangular,
            false,
        )
    }

    /// Construct a grid and optionally apply a window + sum-preserving renormalisation to the trapezoidal weights.
    pub fn new_with_window(
        log_start: Scalar,
        log_step: Scalar,
        samples: Vec<ComplexScalar>,
        window: LogLatticeWindow,
        preserve_sum: bool,
    ) -> MellinResult<Self> {
        if samples.is_empty() {
            return Err(MellinError::EmptySamples);
        }
        if !(log_step.is_finite() && log_step > 0.0) {
            return Err(MellinError::InvalidLogStep);
        }
        if !log_start.is_finite() {
            return Err(MellinError::InvalidLogStart);
        }
        let n = samples.len();
        Self::check_grid_len(n, usize::MAX)?;
        let weights = trapezoidal_weights_in(n, window, preserve_sum, reserved(n)?)?;
        let weighted = prepare_weighted_in(&samples, &weights, reserved(n)?)?;
        Ok(Self {
            rounded: rounded_products(&samples, &weights, &weighted),
            log_start,
            log_step,
            samples,
            weights,
            weighted,
        })
    }

    // The binary64 pass holds one basis and two gradient lanes per
    // sample, in addition to two grids and three complex plan buffers.
    // A native-sized length alone is not a wasm32 address-space check.
    fn check_training_size(n: usize, points: usize, budget: usize) -> MellinResult<()> {
        let grid = 2 * std::mem::size_of::<ComplexScalar>() + std::mem::size_of::<Scalar>();
        let sample = 2 * grid + 3 * std::mem::size_of::<num_complex::Complex64>();
        let plan = points.checked_mul(3 * std::mem::size_of::<ComplexScalar>());
        let bytes = n.checked_mul(sample).and_then(|b| b.checked_add(plan?));
        match bytes {
            Some(size) if size <= budget => Ok(()),
            _ => Err(MellinError::InvalidRange),
        }
    }

    /// Check the grid's address-space budget before converting samples.
    /// No buffers are reserved by this check.
    pub fn check_sample_count(len: usize) -> MellinResult<()> {
        Self::check_grid_len(len, usize::MAX)
    }

    // Samples, quadrature weights and the weighted polynomial coexist.
    // Reject impossible grids before sampling. The actual allocations
    // are still fallible: the process may have much less free memory.
    pub(crate) fn check_grid_len(len: usize, budget: usize) -> MellinResult<()> {
        let bytes = 2 * std::mem::size_of::<ComplexScalar>() + std::mem::size_of::<Scalar>();
        if len > budget / bytes {
            return Err(MellinError::InvalidRange);
        }
        Ok(())
    }

    /// Build a windowed exp(-rate * x) grid without narrowing x before scaling.
    pub fn exp_decay_scaled(
        log_start: Scalar,
        log_step: Scalar,
        len: usize,
        rate: Scalar,
        window: LogLatticeWindow,
        preserve_sum: bool,
    ) -> MellinResult<Self> {
        Self::check_grid_len(len, usize::MAX)?;
        let samples = sample_log_uniform_exp_decay_scaled(log_start, log_step, len, rate)?;
        Self::new_with_window(log_start, log_step, samples, window, preserve_sum)
    }

    /// Sample a function over a log-uniform lattice and build the grid.
    pub fn from_function<F>(
        log_start: Scalar,
        log_step: Scalar,
        len: usize,
        f: F,
    ) -> MellinResult<Self>
    where
        F: Fn(Scalar) -> ComplexScalar,
    {
        Self::check_grid_len(len, usize::MAX)?;
        let samples = sample_log_uniform(log_start, log_step, len, f)?;
        Self::new(log_start, log_step, samples)
    }

    /// Sample a function over a log-uniform lattice and build the grid with a windowed weight scheme.
    pub fn from_function_with_window<F>(
        log_start: Scalar,
        log_step: Scalar,
        len: usize,
        window: LogLatticeWindow,
        preserve_sum: bool,
        f: F,
    ) -> MellinResult<Self>
    where
        F: Fn(Scalar) -> ComplexScalar,
    {
        Self::check_grid_len(len, usize::MAX)?;
        let samples = sample_log_uniform(log_start, log_step, len, f)?;
        Self::new_with_window(log_start, log_step, samples, window, preserve_sum)
    }

    /// Evaluate the Mellin transform using the pre-sampled lattice.
    pub fn evaluate(&self, s: ComplexScalar) -> MellinResult<ComplexScalar> {
        self.at::<false, false>(s).map(|p| p.0)
    }

    fn at<const STABLE: bool, const SLOPE: bool>(
        &self,
        s: ComplexScalar,
    ) -> MellinResult<(ComplexScalar, ComplexScalar)> {
        let (factor, z) = observable_lattice(self.log_start, self.log_step, s)?;
        let series = ValidatedSeries::quadrature(&self.samples, &self.weights);
        if STABLE {
            series.stable_mellin::<SLOPE>(s, z, factor, self.log_start, self.log_step, 0)
        } else {
            series.direct_mellin::<SLOPE>(s, z, factor, self.log_start, self.log_step, 0)
        }
    }

    /// Evaluate the Mellin transform using stable Z-series evaluation for `|z|>1`.
    pub fn evaluate_stable(&self, s: ComplexScalar) -> MellinResult<ComplexScalar> {
        self.at::<true, false>(s).map(|p| p.0)
    }

    /// Evaluate the Mellin transform and return `d/ds`.
    ///
    /// Returns `(M(s), dM/ds)`.
    pub fn evaluate_with_derivative(
        &self,
        s: ComplexScalar,
    ) -> MellinResult<(ComplexScalar, ComplexScalar)> {
        self.at::<false, true>(s)
    }

    /// Evaluate the Mellin transform and return `d/ds` using stable Z-series evaluation for `|z|>1`.
    ///
    /// Returns `(M(s), dM/ds)`.
    pub fn evaluate_with_derivative_stable(
        &self,
        s: ComplexScalar,
    ) -> MellinResult<(ComplexScalar, ComplexScalar)> {
        self.at::<true, true>(s)
    }

    /// Evaluate the Mellin transform at multiple points sharing the same samples.
    pub fn evaluate_many(&self, s_values: &[ComplexScalar]) -> MellinResult<Vec<ComplexScalar>> {
        if s_values.is_empty() {
            return Ok(Vec::new());
        }
        let plan = self.plan_many(s_values)?;
        self.evaluate_plan(&plan)
    }

    /// Evaluate the Mellin transform at multiple points using stable Z-series evaluation for `|z|>1`.
    pub fn evaluate_many_stable(
        &self,
        s_values: &[ComplexScalar],
    ) -> MellinResult<Vec<ComplexScalar>> {
        if s_values.is_empty() {
            return Ok(Vec::new());
        }
        let plan = self.plan_many(s_values)?;
        self.evaluate_plan_stable(&plan)
    }

    /// Evaluate the Mellin transform and `d/ds` at multiple points sharing the same samples.
    ///
    /// Returns `(values, derivatives)` where derivatives correspond to `dM/ds`.
    pub fn evaluate_many_with_derivative(
        &self,
        s_values: &[ComplexScalar],
    ) -> MellinResult<(Vec<ComplexScalar>, Vec<ComplexScalar>)> {
        if s_values.is_empty() {
            return Ok((Vec::new(), Vec::new()));
        }
        let plan = self.plan_many(s_values)?;
        self.evaluate_plan_with_derivative(&plan)
    }

    /// Evaluate the Mellin transform and `d/ds` at multiple points using stable Z-series evaluation for `|z|>1`.
    ///
    /// Returns `(values, derivatives)` where derivatives correspond to `dM/ds`.
    pub fn evaluate_many_with_derivative_stable(
        &self,
        s_values: &[ComplexScalar],
    ) -> MellinResult<(Vec<ComplexScalar>, Vec<ComplexScalar>)> {
        if s_values.is_empty() {
            return Ok((Vec::new(), Vec::new()));
        }
        let plan = self.plan_many(s_values)?;
        self.evaluate_plan_with_derivative_stable(&plan)
    }

    /// Check address-space accounting before converting a point buffer.
    /// This does not reserve memory or guarantee that allocation will succeed.
    pub fn check_plan_size(&self, point_count: usize) -> MellinResult<()> {
        MellinEvalPlan::check_evaluation_size(point_count, self.len(), usize::MAX)
    }

    /// Precompute a plan for arbitrary points, accounting for this live grid.
    pub fn plan_many(&self, points: &[ComplexScalar]) -> MellinResult<MellinEvalPlan> {
        self.check_plan_size(points.len())?;
        MellinEvalPlan::many(self.log_start, self.log_step, points)
    }

    fn assert_plan_compatible(&self, plan: &MellinEvalPlan) -> MellinResult<()> {
        if float_bits(self.log_start) != float_bits(plan.log_start())
            || float_bits(self.log_step) != float_bits(plan.log_step())
        {
            return Err(MellinError::LatticeMismatch);
        }
        Ok(())
    }

    fn check_evaluation(&self, plan: &MellinEvalPlan) -> MellinResult<()> {
        self.assert_plan_compatible(plan)?;
        self.check_plan_size(plan.len())
    }

    /// Precompute Z-plane evaluation points for a mesh.
    pub fn plan_mesh(
        &self,
        real_values: &[Scalar],
        imag_values: &[Scalar],
    ) -> MellinResult<MellinEvalPlan> {
        let points = real_values
            .len()
            .checked_mul(imag_values.len())
            .ok_or(MellinError::InvalidRange)?;
        self.check_plan_size(points)?;
        MellinEvalPlan::mesh(self.log_start, self.log_step, real_values, imag_values)
    }

    /// Precompute Z-plane evaluation points for a vertical line.
    pub fn plan_vertical_line(
        &self,
        real: Scalar,
        imag_values: &[Scalar],
    ) -> MellinResult<MellinEvalPlan> {
        self.check_plan_size(imag_values.len())?;
        MellinEvalPlan::vertical_line(self.log_start, self.log_step, real, imag_values)
    }

    /// Evaluate the Mellin transform using a precomputed plan.
    pub fn evaluate_plan(&self, plan: &MellinEvalPlan) -> MellinResult<Vec<ComplexScalar>> {
        self.check_evaluation(plan)?;
        if self.rounded {
            return plan
                .host_series::<false, false>(ValidatedSeries::quadrature(
                    &self.samples,
                    &self.weights,
                ))
                .map(|p| p.0);
        }
        plan.auto_direct::<false>(&self.weighted).map(|pair| pair.0)
    }

    /// Evaluate the Mellin transform using a precomputed plan with stable Z-series evaluation for `|z|>1`.
    pub fn evaluate_plan_stable(&self, plan: &MellinEvalPlan) -> MellinResult<Vec<ComplexScalar>> {
        self.check_evaluation(plan)?;
        if self.rounded {
            return plan
                .host_series::<true, false>(ValidatedSeries::quadrature(
                    &self.samples,
                    &self.weights,
                ))
                .map(|p| p.0);
        }
        #[cfg(feature = "wgpu")]
        match plan.route_stable::<false>(&self.weighted, |p| {
            p.evaluate_stable_gpu(&self.weighted)
                .map(|v| (v, Vec::new()))
        }) {
            Ok((values, _)) => return Ok(values),
            Err(MellinError::Gpu(_)) => {}
            Err(other) => return Err(other),
        }
        plan.evaluate_stable(&self.weighted)
    }

    /// Evaluate the Mellin transform and `d/ds` using a precomputed plan.
    ///
    /// Returns `(values, derivatives)` where derivatives correspond to `dM/ds`.
    pub fn evaluate_plan_with_derivative(
        &self,
        plan: &MellinEvalPlan,
    ) -> MellinResult<(Vec<ComplexScalar>, Vec<ComplexScalar>)> {
        self.check_evaluation(plan)?;
        if self.rounded {
            return plan.host_series::<false, true>(ValidatedSeries::quadrature(
                &self.samples,
                &self.weights,
            ));
        }
        plan.auto_direct::<true>(&self.weighted)
    }

    /// Evaluate the Mellin transform and `d/ds` using a precomputed plan with stable Z-series evaluation for `|z|>1`.
    ///
    /// Returns `(values, derivatives)` where derivatives correspond to `dM/ds`.
    pub fn evaluate_plan_with_derivative_stable(
        &self,
        plan: &MellinEvalPlan,
    ) -> MellinResult<(Vec<ComplexScalar>, Vec<ComplexScalar>)> {
        self.check_evaluation(plan)?;
        if self.rounded {
            return plan.host_series::<true, true>(ValidatedSeries::quadrature(
                &self.samples,
                &self.weights,
            ));
        }
        #[cfg(feature = "wgpu")]
        match plan.route_stable::<true>(&self.weighted, |p| {
            p.evaluate_with_derivative_stable_gpu(&self.weighted)
        }) {
            Ok(values) => return Ok(values),
            Err(MellinError::Gpu(_)) => {}
            Err(other) => return Err(other),
        }
        plan.evaluate_with_derivative_stable(&self.weighted)
    }

    /// Evaluate magnitudes using a precomputed plan.
    pub fn evaluate_plan_magnitude(&self, plan: &MellinEvalPlan) -> MellinResult<Vec<Scalar>> {
        magnitudes(self.evaluate_plan(plan)?, None)
    }

    /// Evaluate log-magnitudes using a precomputed plan.
    pub fn evaluate_plan_log_magnitude(
        &self,
        plan: &MellinEvalPlan,
        epsilon: Scalar,
    ) -> MellinResult<Vec<Scalar>> {
        magnitudes(self.evaluate_plan(plan)?, Some(epsilon))
    }

    fn assert_grid_compatible(&self, other: &MellinLogGrid) -> MellinResult<()> {
        if float_bits(self.log_start) != float_bits(other.log_start)
            || float_bits(self.log_step) != float_bits(other.log_step)
        {
            return Err(MellinError::LatticeMismatch);
        }
        if self.samples.len() != other.samples.len() {
            return Err(MellinError::SampleLengthMismatch {
                expected: self.samples.len(),
                got: other.samples.len(),
            });
        }
        Ok(())
    }

    /// Compute an L2 loss + gradient that matches the Mellin transform of `target`.
    ///
    /// This is intended for training loops: reuse the same `plan` for both grids
    /// and update `self.samples` using the returned gradient.
    ///
    /// The returned loss is the mean squared magnitude of the complex error
    /// `M_self(s) - M_target(s)` over all plan points.
    pub fn l2_loss_grad_plan_match_grid(
        &self,
        plan: &MellinEvalPlan,
        target: &MellinLogGrid,
    ) -> MellinResult<(Scalar, Vec<ComplexScalar>)> {
        self.assert_plan_compatible(plan)?;
        self.assert_grid_compatible(target)?;

        let points = plan.z_points.len();
        let len = self.samples.len();
        if points == 0
            || len == 0
            || (self.samples == target.samples && self.weights == target.weights)
        {
            return Ok((0., workspace(len)?));
        }
        Self::check_training_size(len, points, usize::MAX)?;
        let (loss, grad, error_index) = if let Some(output) = training_fast(
            &self.samples,
            &target.samples,
            &self.weights,
            &target.weights,
            plan,
        ) {
            output
        } else {
            crate::zspace::boundary::training(
                &self.samples,
                &target.samples,
                &self.weights,
                &target.weights,
                &plan.abscissae,
                plan.log_start,
                plan.log_step,
            )?
        };
        finite_scalar_output(loss, "Mellin training squared error", error_index)?;
        for (i, &g) in grad.iter().enumerate() {
            finite_output(g, "Mellin training gradient", i)?;
        }
        Ok((loss, grad))
    }

    fn validate_learning_rate(lr: Scalar) -> MellinResult<()> {
        if lr.is_finite() && lr > 0. {
            Ok(())
        } else {
            Err(MellinError::InvalidLearningRate)
        }
    }

    /// The zero-loss step when a shared handle is also its own target.
    /// Check inputs in normal order without cloning the grid or forming
    /// a zero gradient. Even signed zero samples retain their bits.
    pub fn train_step_l2_plan_match_self(
        &self,
        plan: &MellinEvalPlan,
        lr: Scalar,
    ) -> MellinResult<Scalar> {
        Self::validate_learning_rate(lr)?;
        self.assert_plan_compatible(plan)?;
        Ok(0.)
    }

    /// Single gradient-descent step that matches the Mellin transform of `target`.
    pub fn train_step_l2_plan_match_grid(
        &mut self,
        plan: &MellinEvalPlan,
        target: &MellinLogGrid,
        lr: Scalar,
    ) -> MellinResult<Scalar> {
        Self::validate_learning_rate(lr)?;

        let (loss, grad) = self.l2_loss_grad_plan_match_grid(plan, target)?;
        let mut next_samples = reserved(self.samples.len())?;
        for (index, (sample, grad)) in self.samples.iter().zip(grad.iter()).enumerate() {
            next_samples.push(finite_output(
                ComplexScalar::new(
                    (-lr).mul_add(grad.re, sample.re),
                    (-lr).mul_add(grad.im, sample.im),
                ),
                "Mellin training sample",
                index,
            )?);
        }
        let next_weighted =
            prepare_weighted_in(&next_samples, &self.weights, reserved(next_samples.len())?)?;
        self.rounded = rounded_products(&next_samples, &self.weights, &next_weighted);
        self.samples = next_samples;
        self.weighted = next_weighted;
        Ok(loss)
    }

    /// Evaluate the magnitude `|M(s)|`.
    pub fn evaluate_magnitude(&self, s: ComplexScalar) -> MellinResult<Scalar> {
        finite_scalar_output(complex_magnitude(self.evaluate(s)?), "Mellin magnitude", 0)
    }

    /// Evaluate the magnitude `|M(s)|` at multiple points.
    pub fn evaluate_many_magnitude(&self, s_values: &[ComplexScalar]) -> MellinResult<Vec<Scalar>> {
        let values = self.evaluate_many(s_values)?;
        values
            .into_iter()
            .enumerate()
            .map(|(index, value)| {
                finite_scalar_output(complex_magnitude(value), "Mellin magnitude", index)
            })
            .collect()
    }

    /// Evaluate the Mellin transform over a 2D mesh of `s = real + i * imag`.
    ///
    /// The returned values are laid out in row-major order with `real_values`
    /// as the outer dimension:
    /// `out[real_index * imag_values.len() + imag_index]`.
    pub fn evaluate_mesh(
        &self,
        real_values: &[Scalar],
        imag_values: &[Scalar],
    ) -> MellinResult<Vec<ComplexScalar>> {
        if real_values.is_empty() || imag_values.is_empty() {
            return Ok(Vec::new());
        }
        self.evaluate_plan(&self.plan_mesh(real_values, imag_values)?)
    }

    /// Evaluate a mesh and return magnitudes laid out row-major.
    pub fn evaluate_mesh_magnitude(
        &self,
        real_values: &[Scalar],
        imag_values: &[Scalar],
    ) -> MellinResult<Vec<Scalar>> {
        let plan = self.plan_mesh(real_values, imag_values)?;
        self.evaluate_plan_magnitude(&plan)
    }

    /// Evaluate a mesh and return log-magnitudes (default uses `ln(1+|M|)`).
    pub fn evaluate_mesh_log_magnitude(
        &self,
        real_values: &[Scalar],
        imag_values: &[Scalar],
        epsilon: Scalar,
    ) -> MellinResult<Vec<Scalar>> {
        let plan = self.plan_mesh(real_values, imag_values)?;
        self.evaluate_plan_log_magnitude(&plan, epsilon)
    }

    /// Evaluate the Mellin transform over a 2D mesh using pre-weighted series coefficients.
    pub fn evaluate_mesh_with_series(
        &self,
        real_values: &[Scalar],
        imag_values: &[Scalar],
        weighted: &[ComplexScalar],
    ) -> MellinResult<Vec<ComplexScalar>> {
        if real_values.is_empty() || imag_values.is_empty() {
            return Ok(Vec::new());
        }
        if weighted.len() != self.samples.len() {
            return Err(ZSpaceError::WeightLengthMismatch {
                samples: self.samples.len(),
                weights: weighted.len(),
            }
            .into());
        }
        self.plan_mesh(real_values, imag_values)?
            .auto_direct::<false>(weighted)
            .map(|pair| pair.0)
    }

    /// Precompute the binary32 weighted series. Explicit series APIs use
    /// these rounded inputs; raw grid evaluation retains the products
    /// until after the Mellin scaling and may recover additional bits.
    pub fn weighted_series(&self) -> MellinResult<Vec<ComplexScalar>> {
        let mut out = reserved(self.weighted.len())?;
        out.extend_from_slice(&self.weighted);
        Ok(out)
    }

    /// Evaluate the Mellin transform using pre-weighted Z-series coefficients.
    pub fn evaluate_with_series(
        &self,
        s: ComplexScalar,
        weighted: &[ComplexScalar],
    ) -> MellinResult<ComplexScalar> {
        if weighted.len() != self.samples.len() {
            return Err(ZSpaceError::WeightLengthMismatch {
                samples: self.samples.len(),
                weights: weighted.len(),
            }
            .into());
        }
        let (prefactor, z) = observable_lattice(self.log_start, self.log_step, s)?;
        ValidatedSeries::for_inverse(weighted)?
            .direct_mellin::<false>(s, z, prefactor, self.log_start, self.log_step, 0)
            .map(|pair| pair.0)
    }

    /// Evaluate the Mellin transform using pre-weighted Z-series coefficients and return `d/ds`.
    ///
    /// Returns `(M(s), dM/ds)`.
    pub fn evaluate_with_series_with_derivative(
        &self,
        s: ComplexScalar,
        weighted: &[ComplexScalar],
    ) -> MellinResult<(ComplexScalar, ComplexScalar)> {
        if weighted.len() != self.samples.len() {
            return Err(ZSpaceError::WeightLengthMismatch {
                samples: self.samples.len(),
                weights: weighted.len(),
            }
            .into());
        }
        let (prefactor, z) = observable_lattice(self.log_start, self.log_step, s)?;
        ValidatedSeries::for_inverse(weighted)?.direct_mellin::<true>(
            s,
            z,
            prefactor,
            self.log_start,
            self.log_step,
            0,
        )
    }

    /// Evaluate the Mellin transform at multiple points using pre-weighted coefficients.
    pub fn evaluate_many_with_series(
        &self,
        s_values: &[ComplexScalar],
        weighted: &[ComplexScalar],
    ) -> MellinResult<Vec<ComplexScalar>> {
        if weighted.len() != self.samples.len() {
            return Err(ZSpaceError::WeightLengthMismatch {
                samples: self.samples.len(),
                weights: weighted.len(),
            }
            .into());
        }
        if s_values.is_empty() {
            return Ok(Vec::new());
        }
        self.plan_many(s_values)?
            .auto_direct::<false>(weighted)
            .map(|pair| pair.0)
    }

    /// Evaluate the Mellin transform and `d/ds` at multiple points using pre-weighted coefficients.
    ///
    /// Returns `(values, derivatives)` where derivatives correspond to `dM/ds`.
    pub fn evaluate_many_with_series_with_derivative(
        &self,
        s_values: &[ComplexScalar],
        weighted: &[ComplexScalar],
    ) -> MellinResult<(Vec<ComplexScalar>, Vec<ComplexScalar>)> {
        if weighted.len() != self.samples.len() {
            return Err(ZSpaceError::WeightLengthMismatch {
                samples: self.samples.len(),
                weights: weighted.len(),
            }
            .into());
        }
        if s_values.is_empty() {
            return Ok((Vec::new(), Vec::new()));
        }

        let plan = self.plan_many(s_values)?;
        self.assert_plan_compatible(&plan)?;
        plan.auto_direct::<true>(weighted)
    }

    /// Sweep the Mellin transform along a vertical line `s = real + i * t`.
    pub fn evaluate_vertical_line(
        &self,
        real: Scalar,
        imag_values: &[Scalar],
    ) -> MellinResult<Vec<ComplexScalar>> {
        if imag_values.is_empty() {
            return Ok(Vec::new());
        }
        let plan = self.plan_vertical_line(real, imag_values)?;
        self.evaluate_plan(&plan)
    }

    /// Evaluate `|M(real + i·t)|` along a vertical line.
    pub fn evaluate_vertical_line_magnitude(
        &self,
        real: Scalar,
        imag_values: &[Scalar],
    ) -> MellinResult<Vec<Scalar>> {
        let plan = self.plan_vertical_line(real, imag_values)?;
        self.evaluate_plan_magnitude(&plan)
    }

    /// Evaluate `ln(1 + |M(real + i·t)|)` (or `ln(|M| + epsilon)` when `epsilon>0`).
    pub fn evaluate_vertical_line_log_magnitude(
        &self,
        real: Scalar,
        imag_values: &[Scalar],
        epsilon: Scalar,
    ) -> MellinResult<Vec<Scalar>> {
        let plan = self.plan_vertical_line(real, imag_values)?;
        self.evaluate_plan_log_magnitude(&plan, epsilon)
    }

    /// Return the number of log-uniform samples stored in the grid.
    pub fn len(&self) -> usize {
        self.samples.len()
    }

    /// Check whether the grid has no samples.
    pub fn is_empty(&self) -> bool {
        self.samples.is_empty()
    }

    /// Expose the logarithmic start coordinate.
    pub fn log_start(&self) -> Scalar {
        self.log_start
    }

    /// Expose the logarithmic step between samples.
    pub fn log_step(&self) -> Scalar {
        self.log_step
    }

    /// Access the raw log-uniform samples.
    pub fn samples(&self) -> &[ComplexScalar] {
        &self.samples
    }

    /// Access the trapezoidal weights associated with the grid.
    pub fn weights(&self) -> &[Scalar] {
        &self.weights
    }

    /// Report the truncated support in the original domain.
    pub fn support(&self) -> (Scalar, Scalar) {
        let radius = |i| log_coordinate(self.log_start, self.log_step, i).exp() as Scalar;
        (radius(0), radius(self.samples.len() - 1))
    }

    fn assert_same_lattice(&self, other: &Self) -> MellinResult<()> {
        if self.len() != other.len()
            || float_bits(self.log_start) != float_bits(other.log_start)
            || float_bits(self.log_step) != float_bits(other.log_step)
        {
            return Err(MellinError::LatticeMismatch);
        }
        Ok(())
    }

    /// Hilbert-space inner product approximated on the log-uniform lattice.
    pub fn hilbert_inner_product(&self, other: &Self) -> MellinResult<ComplexScalar> {
        self.assert_same_lattice(other)?;

        let mut acc = ComplexScalar::new(0.0, 0.0);
        for ((lhs, rhs), &w) in self
            .samples
            .iter()
            .zip(other.samples.iter())
            .zip(self.weights.iter())
        {
            acc += lhs.conj() * *rhs * ComplexScalar::new(w, 0.0);
        }
        finite_output(
            acc * ComplexScalar::new(self.log_step, 0.0),
            "Hilbert inner product",
            0,
        )
    }

    /// Hilbert-space norm induced by the Mellin lattice.
    pub fn hilbert_norm(&self) -> MellinResult<Scalar> {
        let ip = self.hilbert_inner_product(self)?;
        if ip.re < -1e-6 {
            return Err(MellinError::NegativeInnerProduct { value: ip });
        }
        Ok(ip.re.max(0.0).sqrt())
    }
}

/// Numerically integrate a locally integrable function over `(0, ∞)` to obtain
/// its Mellin transform at `s`.
///
/// The caller supplies a truncation range `(a, b)` that captures the support of
/// the function (or the region where it is numerically relevant) together with
/// the number of steps to use for the composite trapezoidal rule in the log
/// domain.  The integral is approximated as
///
/// ```text
/// \int_a^b x^{s-1} f(x) dx = \int_{\ln a}^{\ln b} e^{s t} f(e^{t}) dt
/// ```
///
/// Using the logarithmic domain provides stable behaviour for rapidly decaying
/// functions and mirrors the Hilbert space setting for `L^2((0, \infty), dx/x)`.
pub fn mellin_transform<F>(
    f: F,
    s: ComplexScalar,
    range: (Scalar, Scalar),
    steps: usize,
) -> MellinResult<ComplexScalar>
where
    F: Fn(Scalar) -> ComplexScalar,
{
    if steps < 2 {
        return Err(MellinError::InsufficientSamples);
    }
    let (log_a, log_b) = map_range_to_log(range)?;
    if !(s.re.is_finite() && s.im.is_finite()) {
        return Err(MellinError::NonFiniteAbscissa { re: s.re, im: s.im });
    }
    let h = (log_b - log_a) / steps as Scalar;

    let mut acc = ComplexScalar::new(0.0, 0.0);
    for i in 0..=steps {
        let weight = if i == 0 || i == steps { 0.5 } else { 1.0 };
        let t = log_a + h * i as Scalar;
        let x = t.exp();
        let kernel = (s * ComplexScalar::new(t, 0.0)).exp();
        let val = f(x);
        if !(val.re.is_finite() && val.im.is_finite()) {
            return Err(MellinError::NonFiniteFunctionValue { x });
        }
        let term = finite_output(kernel * val * weight, "Mellin integrand", i)?;
        acc = finite_output(acc + term, "Mellin accumulator", i)?;
    }

    finite_output(acc * ComplexScalar::new(h, 0.0), "Mellin value", 0)
}

/// Evaluate the Mellin transform from log-spaced samples.
///
/// The samples must correspond to the points `x_k = exp(log_start + k * log_step)`
/// for `k = 0..n-1`.  This layout makes the Mellin integral a standard
/// trapezoidal rule in the logarithmic domain, which aligns with the
/// Parseval identity on the Hilbert space `L^2((0, \infty), dx/x)`.
pub fn mellin_transform_log_samples(
    log_start: Scalar,
    log_step: Scalar,
    samples: &[ComplexScalar],
    s: ComplexScalar,
) -> MellinResult<ComplexScalar> {
    if !(log_step.is_finite() && log_step > 0.0) {
        return Err(MellinError::InvalidLogStep);
    }
    if samples.is_empty() {
        return Err(MellinError::EmptySamples);
    }
    if samples.len() < 2 {
        return Err(MellinError::InsufficientSamples);
    }

    // The standalone and Z-plane APIs agree on the offending index
    // but historically expose distinct error variants.
    crate::zspace::mellin_transform_via_z(log_start, log_step, samples, s).map_err(|error| {
        match error {
            MellinError::ZSpace(ZSpaceError::NonFiniteSampleCoeff { index }) => {
                MellinError::NonFiniteSample { index }
            }
            other => other,
        }
    })
}

/// Inner product associated with the Hilbert space `L^2((0, \infty), dx/x)`.
///
/// This is the natural domain for the Mellin transform where it acts as a
/// unitary operator (Plancherel theorem).  Numerically we again employ the log
/// domain so that the weight `dx/x` becomes the standard Lebesgue measure in the
/// `t` variable.
pub fn mellin_l2_inner_product<F, G>(
    f: F,
    g: G,
    range: (Scalar, Scalar),
    steps: usize,
) -> MellinResult<ComplexScalar>
where
    F: Fn(Scalar) -> ComplexScalar,
    G: Fn(Scalar) -> ComplexScalar,
{
    if steps < 2 {
        return Err(MellinError::InsufficientSamples);
    }
    let (log_a, log_b) = map_range_to_log(range)?;
    let h = (log_b - log_a) / steps as Scalar;

    let mut acc = ComplexScalar::new(0.0, 0.0);
    for i in 0..=steps {
        let weight = if i == 0 || i == steps { 0.5 } else { 1.0 };
        let t = log_a + h * i as Scalar;
        let x = t.exp();
        let val = f(x).conj() * g(x);
        if !(val.re.is_finite() && val.im.is_finite()) {
            return Err(MellinError::NonFiniteFunctionValue { x });
        }
        acc += val * weight;
    }

    finite_output(
        acc * ComplexScalar::new(h, 0.0),
        "Mellin L2 inner product",
        0,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::zspace::mellin_transform_via_z;
    use libm::tgammaf;
    use std::fmt::Debug;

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

    fn assert_non_finite_scalar_output<T: Debug>(
        result: MellinResult<T>,
        expected_quantity: &'static str,
        expected_index: usize,
    ) {
        match result {
            Err(MellinError::NonFiniteScalarOutput {
                quantity, index, ..
            }) => {
                assert_eq!(quantity, expected_quantity);
                assert_eq!(index, expected_index);
            }
            other => panic!("expected NonFiniteScalarOutput, got {other:?}"),
        }
    }

    fn exp_decay(x: Scalar) -> ComplexScalar {
        ComplexScalar::new((-x).exp(), 0.0)
    }

    #[test]
    fn replay_review_prefix_mean_rounding_and_divisor() {
        let large = 2f64.powi(128);
        let mut p = LossPrefix::new(4);
        assert!(!p.exceeds(0, 0., 0.));
        assert!(!p.exceeds(1, 2.25 * large, 0.));
        assert!(p.exceeds(2, 2.25 * large, 0.));
        assert_eq!(p.rejection(), Some((Scalar::INFINITY, Vec::new(), 1)));
        for near in [f64::from(Scalar::MAX), large] {
            let mut p = LossPrefix::new(2);
            assert!(!p.exceeds(0, near, large * 1e-6));
            assert!(p.exceeds(1, 3. * large, 0.));
            assert!(p.rejection().is_none());
        }
        let mut p = LossPrefix::new(2);
        assert!(!p.exceeds(0, 1.25 * large, 0.5 * large));
        assert!(!p.exceeds(1, 1.25 * large, 0.5 * large));
    }

    #[test]
    fn replay_review_steep_norm_square_keeps_the_first_surviving_order() {
        let c = ComplexScalar::new;
        let u = 2f32.powi(52);
        // F(q) = 70 + 140 i q - 140 q^2 - d q^4 + (8261+d-99i) q^5.
        // In |F|^2, q^2 cancels. Its q^4 coefficient is 19600-140d;
        // at d=140 the next coefficient, 140(8261+d), is positive.
        for (start, sign) in [(0., -1.), (-5., 1.)] {
            for d in [0., 70., 139., 140., 141., 210., 280.] {
                let mut values = vec![
                    c(140., 0.),
                    c(0., 140.),
                    c(-140., 0.),
                    c(0., 0.),
                    c(-d, 0.),
                    c(2. * (8261. + d), -198.),
                ];
                if sign > 0. {
                    values.reverse();
                }
                let g = MellinLogGrid::new(start, 1., values.into_iter().map(|x| x * u).collect())
                    .unwrap();
                let target = MellinLogGrid::new(start, 1., vec![c(0., 0.); 6]).unwrap();
                for decay in [1024., 2048., 65536.] {
                    let s = sign * decay;
                    let p = g.plan_mesh(&[s, s, s, 0.], &[0.]).unwrap();
                    let res = g.l2_loss_grad_plan_match_grid(&p, &target);
                    if d > 140. {
                        assert_eq!(res.unwrap().0, f32::MAX);
                    } else {
                        assert_non_finite_scalar_output(res, "Mellin training squared error", 3);
                    }
                }
            }
        }
    }

    #[test]
    fn replay_review_signed_square_survives_intermediate_decay_and_sparse_support() {
        let c = ComplexScalar::new;
        let u = 2f32.powi(52);
        for stride in [1, 4, 17] {
            for d in [139., 140., 141.] {
                let mut a = vec![c(0., 0.); 5 * stride + 1];
                a[0] = c(140., 0.);
                a[stride] = c(0., 140.);
                a[2 * stride] = c(-140., 0.);
                a[4 * stride] = c(-d, 0.);
                a[5 * stride] = c(2. * (8261. + d), -198.);
                let target = MellinLogGrid::new(0., 1., vec![c(0., 0.); a.len()]).unwrap();
                let g = MellinLogGrid::new(0., 1., a.into_iter().map(|x| x * u).collect()).unwrap();
                for decay in [1000., 640., 512., 320., 128., 64.] {
                    let s = -decay / stride as f32;
                    let p = g.plan_mesh(&[s, s, s, 0.], &[0.]).unwrap();
                    let res = g.l2_loss_grad_plan_match_grid(&p, &target);
                    if d > 140. {
                        assert_eq!(res.unwrap().0, f32::MAX);
                    } else {
                        assert_non_finite_scalar_output(res, "Mellin training squared error", 3);
                    }
                }
            }
        }
    }

    #[test]
    fn replay_review_complex_pair_keeps_the_first_surviving_square() {
        let c = ComplexScalar::new;
        let zero = ComplexScalar::default();
        let a = c(42., 56.);
        let b = c(56., -42.);
        let dc = c(8191., 41.);
        let u = 2f32.powi(52);
        // The anchors alone give exactly the overflow midpoint:
        // (3*70^2 + 8191^2 + 41^2) * 2^102 = 2^128 - 2^103.
        // The pair cancels the sine terms and dot(a,b) is zero.
        // Its leading correction has sign 1 - 2*d*cos(2*omega).
        for decay in [65536., 8192., 1024., 256.] {
            for omega in [0.0625, f32::from_bits(1)] {
                for rising in [false, true] {
                    let start = if rising { -3. } else { 0. };
                    let r = if rising { decay } else { -decay };
                    let p = MellinEvalPlan::many(
                        start,
                        1.,
                        &[c(r, omega), c(r, -omega), c(4. * r, omega), zero],
                    )
                    .unwrap();
                    let target = MellinLogGrid::new(start, 1., vec![zero; 4]).unwrap();
                    let observed = [0.25, 0.5, 1.].map(|d| {
                        let mut samples = [a * 2., b, -a * d, (dc - a - b + a * d) * 2.];
                        if rising {
                            samples.reverse();
                        }
                        let samples = samples.into_iter().map(|v| v * u).collect();
                        let g = MellinLogGrid::new(start, 1., samples).unwrap();
                        match g.l2_loss_grad_plan_match_grid(&p, &target) {
                            Ok((loss, _)) => {
                                assert_eq!(loss, f32::MAX);
                                true
                            }
                            err => {
                                assert_non_finite_scalar_output(
                                    err,
                                    "Mellin training squared error",
                                    3,
                                );
                                false
                            }
                        }
                    });
                    assert_eq!(observed, [false, false, true], "{decay} {omega} {rising}");
                }
            }
        }
    }

    #[test]
    fn replay_review_steep_one_tilt_does_not_demote_the_fourier_plan() {
        let c = ComplexScalar::new;
        let h = 1. / 128.;
        let mut a = vec![c(0., 0.); 4097];
        let b = a.clone();
        a[3584] = c(1., 0.);
        let g = MellinLogGrid::new(-28., h, a).unwrap();
        let mut points: Vec<_> = (1..4096).map(|i| c(0., i as f32 / 16.)).collect();
        points.push(c(16., 0.));
        let p = MellinEvalPlan::many(-28., h, &points).unwrap();
        let (loss, gradient, _) = training_fast(&g.samples, &b, &g.weights, &g.weights, &p)
            .expect("one finite tilted probe must not demote thousands of Fourier columns");
        assert_eq!(loss, h * h);
        assert_eq!(gradient.len(), g.len());
        // The impulse is at log-coordinate zero, so every residual is h.
        for j in [0, 1, 237, 3543, 3584, 3585, 4000, 4095, 4096] {
            let t = -28. + j as f64 / 128.;
            let mut s = num_complex::Complex64::new((16. * t).exp(), 0.);
            for k in 1..4096 {
                let (sin, cos) = (-t * k as f64 / 16.).sin_cos();
                s += num_complex::Complex64::new(cos, sin);
            }
            s *= 2. * f64::from(h * h * g.weights[j]) / 4096.;
            assert_eq!(gradient[j], c(s.re as f32, s.im as f32), "knot {j}");
        }
    }

    #[test]
    fn replay_review_long_tilted_grid_keeps_the_compensated_pass() {
        let n = (1 << 18) + 1;
        let h = 2f32.powi(-18);
        let g = MellinLogGrid::new(0., h, vec![ComplexScalar::new(1., 0.); n]).unwrap();
        let target = vec![ComplexScalar::default(); n];
        for re in [-1. / 64., 1. / 64.] {
            let p = g.plan_mesh(&[re], &[0., 1. / 512.]).unwrap();
            let (loss, grad, _) = training_fast(&g.samples, &target, &g.weights, &g.weights, &p)
                .expect("a bounded radial span must not force high precision for every point");
            assert!(loss > 0.9 && loss < 1.1);
            assert_eq!(grad.len(), n);
            assert!(grad[0].im > 0. && grad[n - 1].im < 0.);
            assert!(grad.iter().all(|v| v.re.is_finite() && v.im.is_finite()));
        }
    }

    #[test]
    fn replay_review_mix_tilt_does_not_destroy_fourier_symmetry() {
        let c = ComplexScalar::new;
        let mut points: Vec<_> = (1..=255).map(|i| c(0., i as f32 / 16.)).collect();
        points.push(c(1., 0.));
        points.extend([c(0.5, 0.25), c(0.5, -0.25)]);
        for imaginary in [false, true] {
            for origin in [-8., -7.] {
                let x = if imaginary { c(0., 1.) } else { c(1., 0.) };
                let g = MellinLogGrid::new(origin, 1. / 256., vec![x; 4097]).unwrap();
                let p = MellinEvalPlan::many(origin, 1. / 256., &points).unwrap();
                let b = vec![c(0., 0.); 4097];
                let (_, grad, _) = training_fast(&g.samples, &b, &g.weights, &g.weights, &p)
                    .expect("one vanishing cross term should not restart the entire mixed plan");
                let mid = grad[2048];
                assert_eq!(if imaginary { mid.re } else { mid.im }, 0.);
                // Remove one conjugate: the lone tilted frequency must
                // now contribute, even though the residual is still even.
                let q =
                    MellinEvalPlan::many(origin, 1. / 256., &points[..points.len() - 1]).unwrap();
                let (_, other, _) =
                    training_fast(&g.samples, &b, &g.weights, &g.weights, &q).unwrap();
                let v = other[2048];
                assert_ne!(if imaginary { v.re } else { v.im }, 0.);
            }
        }
    }

    #[test]
    fn replay_review_mix_lattice_capacity_precedes_materialization() {
        let budget = u32::MAX as usize;
        let n = MellinEvalPlan::plan_len((8192, 10922), budget).unwrap();
        assert!(MellinEvalPlan::check_evaluation_size(n, 16384, budget).is_err());

        // Check the same boundary on the native target without allocating
        // the point buffer. A standalone plan still fits the address space.
        let grid = MellinLogGrid::new(0., 1., vec![ComplexScalar::default(); 16384]).unwrap();
        let stride = 6 * std::mem::size_of::<ComplexScalar>();
        let large = usize::MAX / stride - 1;
        assert!(MellinEvalPlan::plan_len((1, large), usize::MAX).is_ok());
        let standalone = (usize::MAX - 20) / stride;
        assert!(MellinEvalPlan::check_plan_size(standalone).is_ok());
        assert!(MellinEvalPlan::check_plan_size(standalone + 1).is_err());
        assert!(MellinLogGrid::check_sample_count(usize::MAX / 20).is_ok());
        assert!(MellinLogGrid::check_sample_count(usize::MAX / 20 + 1).is_err());
        assert!(matches!(
            grid.check_plan_size(large),
            Err(MellinError::InvalidRange)
        ));
        let room = (usize::MAX - grid.len() * 20) / stride;
        assert!(grid.check_plan_size(room).is_ok());
        assert!(grid.check_plan_size(room + 1).is_err());
    }

    #[test]
    fn replay_review_mesh_budget_includes_the_live_grid() {
        let cap = u32::MAX as usize;
        // Six arrays leave only 15 bytes. Even one grid sample requires 20.
        assert!(matches!(
            MellinEvalPlan::plan_len((5461, 16385), cap),
            Err(MellinError::InvalidRange)
        ));
        let check = MellinEvalPlan::check_evaluation_size;
        assert!(check(3, 5, 244).is_ok());
        assert!(check(3, 5, 243).is_err());
        assert!(check(usize::MAX, 1, usize::MAX).is_err());
        assert!(check(1, usize::MAX, usize::MAX).is_err());
    }

    // P(z) = (1+z)^8 * (1+z+...+z^4088). In the Nyquist
    // band the small factor is 1+z; the coefficients are all positive.
    fn nyquist_grid() -> MellinLogGrid {
        let c = ComplexScalar::new;
        let mut a = vec![c(0., 0.); 4097];
        for i in 0..=4088 {
            for (j, b) in [1., 8., 28., 56., 70., 56., 28., 8., 1.]
                .into_iter()
                .enumerate()
            {
                a[i + j].re += b;
            }
        }
        a[0].re *= 2.;
        a[4096].re *= 2.;
        MellinLogGrid::new(0., 1. / 256., a).unwrap()
    }

    fn nyquist_response(w: f32) -> f64 {
        let t = f64::from(w) / 512.;
        (2. * t.cos()).powi(8) * (4089. * t).sin() / t.sin()
    }

    #[test]
    fn replay_review_nyquist_values_and_slopes() {
        let g = nyquist_grid();
        let freq = [800., -800., 801., 804., 805., 807.5];
        let p = g.plan_vertical_line(0., &freq).unwrap();
        crate::zspace::COLD.with(|v| v.set(0));
        let (values, slopes) = g.evaluate_plan_with_derivative_stable(&p).unwrap();
        for (i, &w) in freq.iter().enumerate() {
            let t = f64::from(w) / 512.;
            let a = nyquist_response(w) / 256.;
            let b = a * (-8. * t.tan() + 4089. / (4089. * t).tan() - 1. / t.tan()) / 512.;
            let (s, c) = (4096. * t).sin_cos();
            assert_eq!(
                values[i],
                ComplexScalar::new((a * c) as f32, (a * s) as f32)
            );
            assert_eq!(
                slopes[i],
                ComplexScalar::new((8. * a * c + b * s) as f32, (8. * a * s - b * c) as f32,)
            );
        }
        assert_eq!(crate::zspace::COLD.with(|v| v.get()), 0);
    }

    #[test]
    fn replay_review_damped_nyquist_stays_on_certified_path() {
        let g = nyquist_grid();
        let freq: Vec<_> = (0..4096).map(|k| 800. + k as f32 / 512.).collect();
        let p = g.plan_vertical_line(-9., &freq).unwrap();
        crate::zspace::COLD.with(|v| v.set(0));
        let values = g.evaluate_plan_stable(&p).unwrap();
        assert_eq!(values.len(), freq.len());
        assert_eq!(crate::zspace::COLD.with(|v| v.get()), 0);
    }

    #[test]
    fn replay_review_damped_nyquist_values_and_slopes() {
        use num_complex::Complex64;
        let g = nyquist_grid();
        let reflected = MellinLogGrid::new(-16., 1. / 256., g.samples.clone()).unwrap();
        let freq = [800., -800., 801., 804., 807.5];
        let narrow = |v: Complex64| ComplexScalar::new(v.re as f32, v.im as f32);
        crate::zspace::COLD.with(|v| v.set(0));
        for (rate, grid) in [(-9., &g), (9., &reflected)] {
            let p = grid.plan_vertical_line(rate, &freq).unwrap();
            let (v, d) = grid.evaluate_plan_with_derivative_stable(&p).unwrap();
            for (i, &w) in freq.iter().enumerate() {
                // Closed form and logarithmic derivative of the damped
                // polynomial. Reflection negates the log-time factor.
                let z = (Complex64::new(-9., f64::from(w)) / 256.).exp();
                let tail = z.powu(4089);
                let value = (z + 1.).powu(8) * (1. - tail) / (1. - z) / 256.;
                let slope =
                    value * (8. * z / (1. + z) + z / (1. - z) - 4089. * tail / (1. - tail)) / 256.;
                let (value, slope) = if rate < 0. {
                    (value, slope)
                } else {
                    (value.conj(), -slope.conj())
                };
                assert_eq!(v[i], narrow(value));
                assert_eq!(d[i], narrow(slope));
            }
        }
        assert_eq!(crate::zspace::COLD.with(|v| v.get()), 0);
    }

    #[test]
    fn replay_review_nyquist_gradient_and_loss() {
        let g = nyquist_grid();
        let f: Vec<_> = (0..4096).map(|k| 800. + k as f32 / 512.).collect();
        let p = g.plan_vertical_line(0., &f).unwrap();
        let y = vec![ComplexScalar::default(); 4097];
        let (loss, grad, _) = training_fast(&g.samples, &y, &g.weights, &g.weights, &p)
            .expect("a Nyquist-band null should not replay the full dense lattice");
        let scale = 1. / (256. * 256. * 4096.);
        let y = f.into_iter().map(nyquist_response).collect::<Vec<_>>();
        let norm = y.iter().map(|a| a * a).sum::<f64>() * scale;
        assert!(loss > 0.);
        assert_eq!(loss, norm as f32);
        assert_eq!(
            grad[2048],
            ComplexScalar::new((2. * y.iter().sum::<f64>() * scale) as f32, 0.)
        );
    }

    #[test]
    fn replay_review_distributed_forward_slope_and_values() {
        let c = ComplexScalar::new;
        let mut a = vec![c(0., 0.)];
        for _ in 0..585 {
            a.extend([1., -6., 15., -20., 15., -6., 1.].map(|x| c(x, 0.)));
        }
        a.push(c(0., 0.));
        let g = MellinLogGrid::new(-8., 1. / 256., a).unwrap();
        let p = g.plan_mesh(&[0., 0.03125], &[0., 0.125, 0.5]).unwrap();
        crate::zspace::COLD.with(|v| v.set(0));
        crate::zspace::DIFFERENCE_PREPARATIONS.with(|v| v.set(0));
        let (values, slopes) = g.evaluate_plan_with_derivative_stable(&p).unwrap();
        assert_eq!(values[0], c(0., 0.));
        assert_eq!(slopes[0], c(0., 0.));
        assert_eq!(values[1].im, 0.);
        assert_ne!(values[1].re, 0.);
        assert_ne!(slopes[1].im, 0.);
        assert_eq!(slopes[1].re, 0.);
        assert_eq!(crate::zspace::COLD.with(|v| v.get()), 0);
        assert_eq!(crate::zspace::DIFFERENCE_PREPARATIONS.with(|v| v.get()), 1);
    }

    #[test]
    fn replay_review_dense_dc_and_one_ambiguous_value_lane() {
        let c = ComplexScalar::new;
        let mut a = vec![c(1., 0.); 4097];
        for (z, d) in a[1..=7].iter_mut().zip([1., -6., 15., -20., 15., -6., 1.]) {
            z.re += d / 32.;
        }
        let g = MellinLogGrid::new(-8., 1. / 256., a).unwrap();
        let freq = [1., 9., 4096.].map(|i| i / 65536.);
        let p = g.plan_vertical_line(0., &freq).unwrap();
        crate::zspace::COLD.with(|v| v.set(0));
        let (values, slopes) = g.evaluate_plan_with_derivative_stable(&p).unwrap();
        assert_ne!(values[2].im, 0.);
        assert_ne!(slopes[2].re, 0.);
        assert_eq!(crate::zspace::COLD.with(|v| v.get()), 0);
    }

    fn check_mixed_band(n: usize, m: usize, front: bool) {
        let c = ComplexScalar::new;
        let h = 1. / 256.;
        let mid = n / 2;
        let sample = |x| if front { c(0., x) } else { c(x, 0.) };
        let mut a = vec![sample(1.); n];
        for (z, d) in a[1..=7].iter_mut().zip([1., -6., 15., -20., 15., -6., 1.]) {
            *z = sample(1. + d / 32.);
        }
        let b = vec![c(0., 0.); n];
        let start = -(mid as f32) * h;
        let g = MellinLogGrid::new(start, h, a).unwrap();
        let mut pts: Vec<_> = (1..=m).map(|k| c(0., k as f32 / 65536.)).collect();
        // One real probe changes the denominator but not the quadrature.
        pts.insert(if front { 0 } else { m }, c(1., 0.));
        let p = MellinEvalPlan::many(start, h, &pts).unwrap();
        let (loss, grad, _) = training_fast(&g.samples, &b, &g.weights, &g.weights, &p)
            .expect("one radial probe must not disable the Fourier correction");
        let sum: f64 = pts
            .iter()
            .map(|s| {
                let t = f64::from(h) * f64::from(s.im);
                -(2. * (0.5 * t).sin()).powi(6) * ((4. - mid as f64) * t).sin() / 32.
            })
            .sum();
        let expected = (2. * f64::from(h).powi(2) * sum / (m + 1) as f64) as f32;
        assert!(loss > 0. && loss.is_finite());
        assert_ne!(expected, 0.);
        assert_eq!(if front { -grad[mid].re } else { grad[mid].im }, expected);
    }

    #[test]
    fn replay_review_mixed_band_weak_quadrature_before_tilt() {
        check_mixed_band(4097, 4096, false);
    }

    #[test]
    fn replay_review_mixed_band_weak_quadrature_after_tilt() {
        check_mixed_band(257, 128, true);
    }

    #[test]
    fn replay_review_mixed_band_adds_tilt_once_after_refolding() {
        let c = ComplexScalar::new;
        let n = 129;
        let start = -32.;
        let h = 1. / 256.;
        let mut a = vec![c(1., 0.); n];
        a[0].re = 2f32.powi(-80);
        a[n - 1].re = 0.;
        let b = vec![c(0., 0.); n];
        let g = MellinLogGrid::new(start, h, a).unwrap();
        let w = &g.weights;
        let mut pts = [0.5, 1., -1., 2.].map(|f| c(0., f)).to_vec();
        let wave = MellinEvalPlan::many(start, h, &pts).unwrap();
        let (_, only, _) = centered::training(&g.samples, &b, w, w, &wave).unwrap();
        // Damping makes the extra probe small enough to expose the
        // endpoint in the same lane, but too large to drop.
        pts.push(c(0.9375, 2.));
        let exact =
            crate::zspace::boundary::training(&g.samples, &b, w, w, &pts, start, h).unwrap();
        let omitted = only[n / 2].im * (4. / 5.);
        assert!((exact.1[n / 2].im - omitted).abs() > 0.01 * omitted.abs());
        for shift in [0, 1, 2] {
            pts.rotate_right(shift);
            let plan = MellinEvalPlan::many(start, h, &pts).unwrap();
            let fast = centered::training(&g.samples, &b, w, w, &plan).unwrap();
            assert_eq!(fast, exact);
        }
    }

    #[test]
    fn replay_review_dense_dc_and_one_ambiguous_adjoint_lane() {
        let c = ComplexScalar::new;
        let mut a = vec![c(1., 0.); 4097];
        for (z, d) in a[1..=7].iter_mut().zip([1., -6., 15., -20., 15., -6., 1.]) {
            z.re += d / 32.;
        }
        let b = vec![c(0., 0.); a.len()];
        let g = MellinLogGrid::new(-8., 1. / 256., a).unwrap();
        let freq = (1..=4096).map(|k| k as f32 / 65536.).collect::<Vec<_>>();
        let p = g.plan_vertical_line(0., &freq).unwrap();
        let (loss, grad, _) = training_fast(&g.samples, &b, &g.weights, &g.weights, &p)
            .expect("one cancelling lane must not replay all columns");
        assert!(loss > 0. && loss.is_finite());
        assert_eq!(grad.len(), b.len());
        assert_ne!(grad[2048].im, 0.);
    }

    #[test]
    fn replay_review_distributed_adjoint_keeps_small_target() {
        let c = ComplexScalar::new;
        let h = 1. / 256.;
        let mut a = vec![c(0., 0.)];
        for _ in 0..20 {
            a.extend([1., -6., 15., -20., 15., -6., 1.].map(|x| c(x, -0.25 * x)));
        }
        a.push(c(0., 0.));
        let mut b = vec![c(0., 0.); a.len()];
        b[4] = c(2f32.powi(-62), -2f32.powi(-65));
        let mut v = vec![1.; a.len()];
        v[4] = f32::from_bits(1f32.to_bits() - 1);
        let mut w = vec![1.; a.len()];
        w[0] = 0.5;
        let points = [c(0., 0.), c(-0.125, -0.25), c(0., 0.5), c(0.03125, 0.125)];
        let p = MellinEvalPlan::many(-0.25, h, &points).unwrap();
        let exact = crate::zspace::boundary::training(&a, &b, &w, &v, &points, -0.25, h).unwrap();
        let fast = training_fast(&a, &b, &w, &v, &p).unwrap();
        assert_eq!(fast, exact);
        assert!(fast.0 > 0.);
    }

    fn distributed_difference(m: usize, tilt: Scalar, probes: usize, rate: Scalar) {
        let c = ComplexScalar::new;
        let mut a = vec![c(0., 0.)];
        for _ in 0..m {
            a.extend([1., -6., 15., -20., 15., -6., 1.].map(|x| c(x, 0.)));
        }
        a.push(c(0., 0.));
        let b = vec![c(0., 0.); a.len()];
        let g = MellinLogGrid::new(-8., 1. / 256., a).unwrap();
        let freq = (0..probes).map(|k| k as f32 * rate).collect::<Vec<_>>();
        let p = g.plan_mesh(&[tilt], &freq).unwrap();
        let (loss, grad, _) = training_fast(&g.samples, &b, &g.weights, &g.weights, &p)
            .expect("distributed differences must not force a full precision restart");
        assert!(loss.is_finite() && loss > 0.);
        assert_ne!(grad[b.len() / 2].re, 0.);
        assert_eq!(grad.len(), b.len());
    }

    #[test]
    fn replay_review_distributed_full_sweep() {
        distributed_difference(585, 0., 4096, 1. / 4096.);
    }

    #[test]
    fn replay_review_distributed_half_offset() {
        distributed_difference(64, 0., 256, 1. / 1024.);
    }

    #[test]
    fn replay_review_distributed_nonunit_sweep() {
        distributed_difference(63, 0.03125, 256, 1. / 1024.);
    }

    #[test]
    fn replay_review_isolate_high_band_keeps_a_weak_asymmetric_sample() {
        let c = ComplexScalar::new;
        let h = 1. / 512.;
        let n = 8192_usize;
        let mut a: Vec<_> = (0..=n)
            .map(|k| c(0., (k * (n - k)) as f32 / 16777216.))
            .collect();
        let s = c(0., 1280.);
        let g = MellinLogGrid::new(-8., h, a.clone()).unwrap();
        let (m, d) = g.evaluate_with_derivative_stable(s).unwrap();
        assert_eq!((m.re, d.im), (0., 0.));
        a[1].re = 2f32.powi(-20);
        let t = -8. + f64::from(h);
        let (sin, cos) = (t * f64::from(s.im)).sin_cos();
        let weight = f64::from(h) * f64::from(a[1].re);
        let g = MellinLogGrid::new(-8., h, a).unwrap();
        let (m, d) = g.evaluate_with_derivative_stable(s).unwrap();
        assert_eq!(m.re, (cos * weight) as f32);
        assert_eq!(d.im, (sin * weight * t) as f32);
        assert_ne!((m.re, d.im), (0., 0.));
    }

    #[test]
    fn replay_review_isolate_complex_low_limbs_and_weak_tilts() {
        let c = ComplexScalar::new;
        let h = 0.125;
        for flip in [false, true] {
            let rotate = |x: f32, y: f32| if flip { c(-y, x) } else { c(x, y) };
            let mut a = vec![c(0., 0.); 69];
            for j in -32i32..=32 {
                a[(j + 34) as usize] = rotate((33 - j.abs()) as f32 / 32., j as f32 / 16.);
            }
            let g = MellinLogGrid::new(-12., h, a).unwrap();
            for (r, tiny) in [(16., 0.), (0.125, 0.), (16., 2f32.powi(-89))] {
                let mut b = vec![c(0., 0.); 69];
                // Invisible if the two weighted samples are subtracted in f64.
                b[7] = rotate(tiny, 0.);
                let y = MellinLogGrid::new(-12., h, b).unwrap();
                let points = [c(0., 0.5), c(r, 1.), c(0., -0.5), c(0., 1.25)];
                let p = MellinEvalPlan::many(-12., h, &points).unwrap();
                let actual = g.l2_loss_grad_plan_match_grid(&p, &y).unwrap();
                let exact = crate::zspace::boundary::training(
                    &g.samples, &y.samples, &g.weights, &y.weights, &points, -12., h,
                )
                .unwrap();
                let mid = actual.1[34];
                let lane = if flip { mid.re } else { mid.im };
                assert_eq!(lane == 0., r == 16. && tiny == 0.);
                assert_eq!(actual, (exact.0, exact.1));
            }
        }
    }

    #[test]
    fn replay_review_isolate_symmetric_high_band() {
        let c = ComplexScalar::new;
        let n = 8192_usize;
        let a = (0..=n)
            .map(|k| c((k * (n - k)) as f32 / 16777216., 0.))
            .collect();
        let g = MellinLogGrid::new(-8., 1. / 512., a).unwrap();
        for j in [0, 789, 4095] {
            let s = c(0., 1280. + j as f32 / 16.);
            crate::zspace::COLD.with(|v| v.set(0));
            let (m, d) = g.evaluate_with_derivative_stable(s).unwrap();
            assert!(m.re != 0. && d.im != 0.);
            assert_eq!(m.im, 0.);
            assert_eq!(d.re, 0.);
            assert_eq!(crate::zspace::COLD.with(|v| v.get()), 0, "j={j}");
        }
    }

    #[test]
    fn replay_review_isolate_damped_singleton_on_dense_sweep() {
        let c = ComplexScalar::new;
        let h = 1. / 256.;
        let g = MellinLogGrid::new(-24., h, vec![c(1., 0.); 4097]).unwrap();
        let b = vec![c(0., 0.); 4097];
        let mut points = (1..=4095)
            .map(|k| c(0., k as f32 / 16.))
            .collect::<Vec<_>>();
        points.push(c(8., 1.));
        let p = MellinEvalPlan::many(-24., h, &points).unwrap();
        let (loss, grad, _) = training_fast(&g.samples, &b, &g.weights, &g.weights, &p)
            .expect("one damped point must not send a dense Fourier sweep to the lattice");
        assert!(loss > 0. && loss.is_finite());
        assert_eq!(grad[2048].im, 0.);
        assert_ne!(grad[2047].im, 0.);
        assert_eq!(grad[2047].im, -grad[2049].im);
    }

    #[test]
    fn replay_review_damped_block_and_isolated_final_knot() {
        let c = ComplexScalar::new;
        let h = 1. / 256.;
        let mut a = vec![c(0., 0.); 4097];
        a[..=512].fill(c(1., 0.));
        a[4096] = c(1., 0.);
        let g = MellinLogGrid::new(-16., h, a).unwrap();
        let zero = vec![c(0., 0.); 4097];
        let points = (0..4096)
            .map(|k| c(4., 1. / 32. + k as f32 / 131072.))
            .collect::<Vec<_>>();
        let p = MellinEvalPlan::many(-16., h, &points).unwrap();
        let (loss, grad, _) = training_fast(&g.samples, &zero, &g.weights, &g.weights, &p)
            .expect("one endpoint must not send the entire tilted sweep to the physical lattice");
        assert_eq!(loss, 0.25 * h * h);
        assert_eq!(grad[4096].re, 0.5 * h * h);
        // Sum the arithmetic progression of sine phases at each contributing lag.
        let reference: f64 = (0..=512)
            .map(|k| {
                let t = -16. + k as f64 / 256.;
                let angle = t / 262144.;
                let mean =
                    (4096. * angle).sin() * (t / 32. + 4095. * angle).sin() / (4096. * angle.sin());
                (4. * t).exp() * mean * if k == 0 { 0.5 } else { 1. }
            })
            .sum();
        assert_eq!(grad[4096].im, (reference / 65536.) as f32);
        assert!(grad[4096].im < -2.88e-28);
    }

    #[test]
    fn replay_review_pivoted_tilt_preserves_powers_and_padded_columns() {
        let c = ComplexScalar::new;
        let h = 0.125;
        let check = |a: &[ComplexScalar], start, points: &[ComplexScalar]| {
            let b = vec![c(0., 0.); a.len()];
            let w = vec![1.; a.len()];
            let plan = MellinEvalPlan::many(start, h, points).unwrap();
            let fast = centered::training(a, &b, &w, &w, &plan).expect("compensated tilted pass");
            let exact = crate::zspace::boundary::training(a, &b, &w, &w, points, start, h).unwrap();
            assert_eq!(fast, exact);
            fast.1
        };
        // A fourth difference is centred on its strongest knot, but
        // powers of z-1 still start at the first nonzero coefficient.
        let mut a = vec![c(0., 0.); 11];
        for (i, u) in [1., -4., 6., -4., 1.].into_iter().enumerate() {
            a[2 + i] = c(u, -0.5 * u);
        }
        let eps = 1. / 1024.;
        let g = check(
            &a,
            -0.625,
            &[c(eps, 2. * eps), c(-eps, -3. * eps), c(eps, -2. * eps)],
        );
        assert!(g[0].re != 0. && g[10].im != 0.);
        // At this slope the basis spans beyond binary64. The forward
        // support ends at 7 while the adjoint still needs column 10.
        a[7] = c(-2., 1.);
        let g = check(&a, -1.0625, &[c(832., 2.), c(832., -3.)]);
        assert!(g[10].re != 0. && g[10].im != 0.);
        a.reverse();
        let r = check(&a, -0.1875, &[c(-832., -2.), c(-832., 3.)]);
        assert!(r.iter().rev().eq(g.iter()));
    }

    #[test]
    fn replay_review_damped_zero_origin_and_distant_tail() {
        let c = ComplexScalar::new;
        let h = 1. / 256.;
        for sign in [-1., 1.] {
            for z in [c(2., 0.), c(0., 2.)] {
                let mut a = vec![c(0., 0.); 4097];
                a[0] = z;
                a[4096] = z;
                let start = if sign < 0. { 0. } else { -16. };
                let g = MellinLogGrid::new(start, h, a).unwrap();
                for i in [1, 361, 4096] {
                    let s = c(sign * 9., i as f32 / 16.);
                    let y = z * (0.5 * h);
                    crate::zspace::COLD.with(|v| v.set(0));
                    assert_eq!(g.evaluate_stable(s).unwrap(), y);
                    assert_eq!(
                        g.evaluate_with_derivative_stable(s).unwrap(),
                        (y, c(0., 0.))
                    );
                    assert_eq!(crate::zspace::COLD.with(|v| v.get()), 0, "s={s}, z={z}");
                }
            }
        }
    }

    #[test]
    fn replay_review_damped_zero_broken_symmetry_at_the_middle() {
        let c = ComplexScalar::new;
        let h = 1. / 256.;
        let g = MellinLogGrid::new(-24., h, vec![c(1., 0.); 4097]).unwrap();
        let mut b = vec![c(0., 0.); 4097];
        b[1].re = 2f32.powi(-80);
        let mut points = (1..=4095)
            .map(|k| c(0., k as f32 / 16.))
            .collect::<Vec<_>>();
        points.push(c(8., 1.));
        let p = MellinEvalPlan::many(-24., h, &points).unwrap();
        let (_, grad, _) = training_fast(&g.samples, &b, &g.weights, &g.weights, &p)
            .expect("one asymmetric target must not force a full lattice replay");
        // At the midpoint the even background has no imaginary gradient.
        // The damped contribution is below f32 range, so only b[1] survives.
        let theta = 2047. * f64::from(h) / 16.;
        let sine_sum = (1..=4095).map(|k| (k as f64 * theta).sin()).sum::<f64>();
        let expected = 2. * f64::from(h).powi(2) * f64::from(b[1].re) * sine_sum / 4096.;
        assert_ne!(expected as f32, 0.);
        assert_eq!(grad[2048].im, expected as f32);
    }

    #[test]
    fn replay_review_binary_range_decays_from_the_last_sample() {
        let c = ComplexScalar::new;
        let h = 1. / 256.;
        let a = vec![c(1., 0.); 4097];
        let backward = MellinLogGrid::new(0., h, a.clone()).unwrap();
        let forward = MellinLogGrid::new(-16., h, a).unwrap();
        let mut wide = 0;
        for i in [1, 361, 4096] {
            let s = c(9., i as f32 / 16.);
            let (y, d) = backward.evaluate_with_derivative(-s).unwrap();
            crate::zspace::COLD.with(|v| v.set(0));
            assert_eq!(forward.evaluate(s).unwrap(), y);
            assert_eq!(forward.evaluate_with_derivative_stable(s).unwrap(), (y, -d));
            wide += crate::zspace::COLD.with(|v| v.get());
        }
        assert_eq!(wide, 0, "all terms lie in the physical range exp(-144)..1");
    }

    #[test]
    fn replay_review_binary_range_loss_tie_keeps_all_gradient_columns() {
        let c = ComplexScalar::new;
        let h = 1. / 256.;
        let mut a = vec![c(0., 0.); 4097];
        a[0] = c(2., 0.);
        a[1] = c(0., 2f32.powi(-12));
        let y = vec![c(0., 0.); a.len()];
        let g = MellinLogGrid::new(-8., h, a).unwrap();
        let freq = (1..=2048)
            .flat_map(|i| [i as f32 / 16., -(i as f32) / 16.])
            .collect::<Vec<_>>();
        let p = g.plan_mesh(&[0.], &freq).unwrap();
        let (loss, grad, _) = training_fast(&g.samples, &y, &g.weights, &g.weights, &p)
            .expect("one loss midpoint must not replay a dense adjoint");
        assert_eq!(loss, h * h);
        assert_eq!(grad.len(), 4097);
        assert_eq!(grad[0].re, h * h);
        assert_eq!(grad[1].im, 2. * h * h * 2f32.powi(-12));
        assert_ne!(grad[4096], c(0., 0.));
    }

    #[test]
    fn replay_review_binary_range_loss_replay_preserves_the_original_lattice() {
        let c = ComplexScalar::new;
        for i in [0, 5, 14] {
            let mut a = [c(0., 0.); 17];
            let mut b = a;
            a[i] = c(1., -0.25);
            b[i + 1] = c(0.125, 2.);
            a[i + 2] = c(1., 0.5);
            let mut w = [1.; 17];
            let v = [0.5; 17];
            w[i + 2] = 0.25;
            for points in [
                [c(0., 1.25), c(0., -1.25), c(0., 2.)],
                [c(-1., 1.), c(-1., -1.), c(1., 2.)],
                [c(0., 0.), c(256., 0.), c(-256., 0.)],
            ] {
                let full =
                    crate::zspace::boundary::training(&a, &b, &w, &v, &points, -1., 0.125).unwrap();
                let loss = crate::zspace::boundary::training_loss(
                    (&a, &w),
                    (&b, &v),
                    &points,
                    (-1., 0.125),
                )
                .unwrap();
                assert_eq!(loss, (full.0, full.2));
            }
        }
    }

    #[test]
    fn replay_review_binary_range_loss_rounds_either_side_of_the_midpoint() {
        let c = ComplexScalar::new;
        let h = 1f32 / 256.;
        let small = 2f32.powi(-12);
        for x in [small.next_down(), small, small.next_up()] {
            let mut a = vec![c(0., 0.); 67];
            a[0] = c(2., 0.);
            a[1] = c(0., x);
            let y = vec![c(0., 0.); a.len()];
            let g = MellinLogGrid::new(-8., h, a).unwrap();
            let p = g.plan_mesh(&[0.], &[-1., 1., -0.25, 0.25]).unwrap();
            let (loss, grad, _) =
                training_fast(&g.samples, &y, &g.weights, &g.weights, &p).unwrap();
            assert_eq!(loss, if x > small { (h * h).next_up() } else { h * h });
            assert_eq!(grad[1].im, 2. * h * h * x);
        }
    }

    #[test]
    fn replay_review_binary_range_handles_remote_decay_at_both_ends() {
        let c = ComplexScalar::new;
        let a = vec![c(1., 0.5); 129];
        let g = MellinLogGrid::new(-128., 1., a.clone()).unwrap();
        let other = MellinLogGrid::new(0., 1., a).unwrap();
        for s in [c(8., 1.), c(16., -0.25)] {
            let (y, d) = other.evaluate_with_derivative(-s).unwrap();
            let actual = g.evaluate_with_derivative(s).unwrap();
            assert_eq!(actual, (y, -d));
            assert_ne!(d, c(0., 0.));
        }
    }

    #[test]
    fn replay_review_inversion_full_grid_and_unpaired_probe() {
        let c = ComplexScalar::new;
        let h = 1. / 256.;
        let mut a = vec![c(1., 0.); 4097];
        a[..2048].fill(c(-1., 0.));
        a[2048] = c(0., 0.);
        let y = vec![c(0., 0.); a.len()];
        let g = MellinLogGrid::new(-8., h, a).unwrap();
        let mut points = Vec::new();
        for k in 1..=2048 {
            let s = c(1., k as f32 / 16.);
            points.extend([s, -s]);
        }
        let derivative = |pts: &[ComplexScalar]| {
            let p = MellinEvalPlan::many(-8., h, pts).unwrap();
            let (_, grad, _) = training_fast(&g.samples, &y, &g.weights, &g.weights, &p)
                .expect("opposite probes and an odd grid must not require a wide replay");
            grad[2048]
        };
        assert_eq!(derivative(&points), c(0., 0.));
        points.pop();
        let signal = derivative(&points);
        let last = *points.last().unwrap();
        let single = derivative(&[last]);
        assert_ne!(signal.re, 0.);
        assert_ne!(signal.im, 0.);
        assert!((signal * points.len() as f32 - single).norm() <= 2e-6 * single.norm());
    }

    #[test]
    fn replay_review_inversion_multiplicities_and_mixed_radii() {
        let c = ComplexScalar::new;
        let h = 1. / 8.;
        let mut a = vec![c(1., -0.75); 65];
        a[..32].fill(c(-1., 0.75));
        a[32] = c(0.125, -0.5);
        let y = vec![c(0., 0.); a.len()];
        let s = c(0.5, 0.625);
        let u = c(0., 0.75);
        let v = c(0.125, 0.);
        let full = [s, u, -s, s, -u, -s, v, -v];
        let g = MellinLogGrid::new(-4., h, a).unwrap();
        for drop in 0..=full.len() {
            let mut pts = full.to_vec();
            if drop < pts.len() {
                pts.remove(drop);
            }
            let p = MellinEvalPlan::many(-4., h, &pts).unwrap();
            let (loss, grad, _) =
                training_fast(&g.samples, &y, &g.weights, &g.weights, &p).unwrap();
            let exact = crate::zspace::boundary::training(
                &g.samples, &y, &g.weights, &g.weights, &pts, -4., h,
            )
            .unwrap();
            assert_eq!((loss, &grad), (exact.0, &exact.1), "drop={drop}");
            assert_eq!(
                grad[32] == c(0.125, -0.5) * (2. * h * h),
                drop == full.len()
            );
        }
    }

    #[test]
    fn replay_review_mirror_radial_gradient_off_center() {
        let c = ComplexScalar::new;
        let mut a = vec![c(1., 0.); 4097];
        a[..2048].fill(c(-1., 0.));
        a[2048] = c(0., 0.);
        let y = vec![c(0., 0.); a.len()];
        let g = MellinLogGrid::new(-7., 1. / 256., a).unwrap();
        let mut radii = vec![0., 0.];
        for i in 1..2048 {
            let r = i as f32 / 2048.;
            radii.extend([-r, r]);
        }
        let p = g.plan_mesh(&radii, &[0.]).unwrap();
        let (loss, grad, _) = training_fast(&g.samples, &y, &g.weights, &g.weights, &p)
            .expect("an exact zero at -1 must not replay all 16 million pairs");
        assert!(loss > 0. && loss.is_finite());
        assert_eq!(grad[1536], c(0., 0.));
        assert!(grad[1535].re < 0. && grad[1537].re > 0.);
        assert_ne!(grad[2048].re, 0.);
    }

    #[test]
    fn replay_review_mirror_radial_half_knot() {
        let c = ComplexScalar::new;
        let mut a = vec![c(0., 1.); 128];
        a[..64].fill(c(0., -1.));
        let y = vec![c(0., 0.); a.len()];
        // The odd signal is centered between two knots. Its reflected
        // time still falls exactly on the grid, at column 32.
        let g = MellinLogGrid::new(-191. / 64., 1. / 16., a).unwrap();
        let p = g.plan_mesh(&[-0.5, 0.5], &[0.]).unwrap();
        let (_, grad, _) = training_fast(&g.samples, &y, &g.weights, &g.weights, &p)
            .expect("the signal center need not be a knot");
        assert_eq!(grad[32], c(0., 0.));
        assert!(grad[31].im < 0. && grad[33].im > 0.);
    }

    #[test]
    fn replay_review_mirror_radial_near_misses_keep_their_signal() {
        let c = ComplexScalar::new;
        let mut a = vec![c(1., 0.); 65];
        a[..32].fill(c(-1., 0.));
        a[32] = c(0., 0.);
        let y = vec![c(0., 0.); 65];
        for (start, radii, omega) in [
            ((-3f32).next_up(), &[-0.5, 0.5][..], 0.),
            (-3., &[-0.5, 0.5, 0.5][..], 0.),
            (-3., &[-0.5, 0.5][..], 0.25),
        ] {
            let g = MellinLogGrid::new(start, 1. / 8., a.clone()).unwrap();
            let p = g.plan_mesh(radii, &[omega]).unwrap();
            let (loss, grad, _) =
                training_fast(&g.samples, &y, &g.weights, &g.weights, &p).unwrap();
            let exact = crate::zspace::boundary::training(
                &g.samples,
                &y,
                &g.weights,
                &g.weights,
                &p.abscissae,
                start,
                1. / 8.,
            )
            .unwrap();
            assert_ne!(grad[16].re, 0.);
            assert_eq!((loss, grad), (exact.0, exact.1));
        }
    }

    #[test]
    fn replay_review_mirror_radial_weighted_center_uses_output_weight() {
        let c = ComplexScalar::new;
        let mut a = vec![c(1., -0.75); 65];
        a[..32].fill(c(-1., 0.75));
        a[32] = c(0.125, -0.5);
        let y = vec![c(0., 0.); a.len()];
        let g = MellinLogGrid::new(-3., 1. / 8., a).unwrap();
        let p = g.plan_mesh(&[-0.5, 0.5], &[0.]).unwrap();
        let mut w = vec![1.; 65];
        w[16] = 0.25;
        w[48] = 0.25;
        w[32] = 2.;
        let got = training_fast(&g.samples, &y, &w, &g.weights, &p).unwrap();
        let exact = crate::zspace::boundary::training(
            &g.samples,
            &y,
            &w,
            &g.weights,
            &p.abscissae,
            -3.,
            1. / 8.,
        )
        .unwrap();
        assert_eq!(got, exact);
        assert_eq!(got.1[16], g.samples[32] * (2. * w[16] * w[32] / 64.));
    }

    #[test]
    fn replay_review_mixed_mesh_keeps_a_sub_ulp_tilt_at_a_fourier_tie() {
        let h = 1. / 256.;
        let mut a = vec![ComplexScalar::new(1., 0.); 4097];
        a[..2048].fill(ComplexScalar::new(-1., 0.));
        let mut b = vec![ComplexScalar::default(); a.len()];
        b[2048].re = 0.4;
        let g = MellinLogGrid::new(-18., h, a).unwrap();
        let freq = (1..=1024)
            .flat_map(|k| [k as f32 / 16., -(k as f32) / 16.])
            .collect::<Vec<_>>();
        let p = g.plan_mesh(&[0., 4.], &freq).unwrap();
        let (_, grad, _) = training_fast(&g.samples, &b, &g.weights, &g.weights, &p)
            .expect("one mixed column must not replay all 16 million pairs");
        // The odd Fourier terms cancel. The nonzero tilt is negative
        // (sum the 1024 cosines at each lag as a geometric series).
        let upper = h * h * 0.6;
        let lower = upper.next_down();
        let exact = f64::from(h).powi(2) * (1. - f64::from(b[2048].re));
        assert_eq!(f64::from(upper) + f64::from(lower), 2. * exact);
        assert_eq!(grad[2048], ComplexScalar::new(lower, 0.));
    }

    #[test]
    fn replay_review_small_mixed_mesh_keeps_both_sides_of_the_midpoint() {
        let c = ComplexScalar::new;
        let h = 1. / 256.;
        // The Fourier part is exactly at a tie. Every cosine in the
        // tilted part is positive; flipping the odd background lets
        // either the centre or the outer samples determine the sign.
        for sign in [-1., 1.] {
            let mut a = vec![c(sign, -sign); 129];
            a[..64].fill(c(-sign, sign));
            a[64] = c(1., -1.);
            let mut b = vec![c(0., 0.); 129];
            b[64] = c(0.4, -0.4);
            let g = MellinLogGrid::new(-8., h, a).unwrap();
            let p = g.plan_mesh(&[4., 0.], &[-1., 1., -2., 2.]).unwrap();
            let fast = training_fast(&g.samples, &b, &g.weights, &g.weights, &p).unwrap();
            let wide = crate::zspace::boundary::training(
                &g.samples,
                &b,
                &g.weights,
                &g.weights,
                &p.abscissae,
                -8.,
                h,
            )
            .unwrap();
            assert_eq!(fast, wide);
            let top = h * h * 0.6;
            let value = if sign < 0. { top.next_down() } else { top };
            assert_eq!(fast.1[64], c(value, -value));
        }
    }

    fn check_center_tie(radii: &[Scalar], count: usize) {
        let h = 1. / 256.;
        let mut a = vec![ComplexScalar::new(1., 0.); 4097];
        a[..2048].fill(ComplexScalar::new(-1., 0.));
        let mut b = vec![ComplexScalar::default(); a.len()];
        b[2048].re = 0.4;
        let g = MellinLogGrid::new(-8., h, a).unwrap();
        let freq = (0..count).map(|k| k as f32 / 16.).collect::<Vec<_>>();
        let p = g.plan_mesh(radii, &freq).unwrap();
        let (_, grad, _) = training_fast(&g.samples, &b, &g.weights, &g.weights, &p)
            .expect("one rounding tie must not replay all 16 million pairs");
        let exact = 2. * f64::from(h).powi(2) * (1. - f64::from(b[2048].re));
        assert_eq!(grad[2048].re, exact as f32);
        assert_ne!(grad[2048].im, 0.);
    }

    #[test]
    fn replay_review_radial_padding_matches_physical_both_ends() {
        for flip in [false, true] {
            for re in [64., 256.] {
                let mut a = vec![ComplexScalar::default(); 17];
                a[0] = ComplexScalar::new(1.25, -0.75);
                // At the steeper radius, keep the residual exactly at
                // the edge so the opposite adjoint has unit amplitude.
                if re == 64. {
                    a[1] = ComplexScalar::new(-0.25, 0.75);
                }
                if flip {
                    a.reverse();
                }
                let s = ComplexScalar::new(if flip { -re } else { re }, 0.125);
                let g = MellinLogGrid::new(-8., 1., a).unwrap();
                let y = vec![ComplexScalar::default(); 17];
                let points = [s, ComplexScalar::new(0., 0.5)];
                let p = MellinEvalPlan::many(-8., 1., &points).unwrap();
                let fast = training_fast(&g.samples, &y, &g.weights, &g.weights, &p).unwrap();
                let direct = crate::zspace::boundary::training(
                    &g.samples, &y, &g.weights, &g.weights, &points, -8., 1.,
                )
                .unwrap();
                assert_eq!(fast, direct);
            }
        }
    }

    #[test]
    fn replay_review_prefix_mean_nonzero_frequency() {
        let n = 4097;
        let h = 1. / 256.;
        let mut g = MellinLogGrid::new(-8., h, vec![ComplexScalar::new(1., 0.); n]).unwrap();
        let zero = MellinLogGrid::new(-8., h, vec![ComplexScalar::default(); n]).unwrap();
        let probe: Vec<_> = (1..=4096).map(|k| k as f32 / 16.).collect();
        let p = g.plan_vertical_line(7., &probe).unwrap();
        let out = training_fast(&g.samples, &zero.samples, &g.weights, &zero.weights, &p);
        assert!(out.is_some_and(|(x, grad, i)| x == f32::INFINITY && grad.is_empty() && i == 0));
        let before = g.samples.clone();
        assert_non_finite_scalar_output(
            g.train_step_l2_plan_match_grid(&p, &zero, 1.),
            "Mellin training squared error",
            0,
        );
        assert_eq!(before, g.samples);
    }

    #[test]
    fn replay_review_normalization_fast_loss_and_dilution() {
        let c = |x| ComplexScalar::new(x, 0.);
        let h = 1. / 256.;
        let n = 4097;
        let mut points = vec![c(7.)];
        points.extend((1..4096).map(|k| ComplexScalar::new(0., k as Scalar / 16.)));
        let p = MellinEvalPlan::many(-8., h, &points).unwrap();
        let mut grid = MellinLogGrid::new(-8., h, vec![c(1.); n]).unwrap();
        let zero = MellinLogGrid::new(-8., h, vec![c(0.); n]).unwrap();
        let out = training_fast(
            &grid.samples,
            &zero.samples,
            &grid.weights,
            &zero.weights,
            &p,
        )
        .expect("a single positive term proves the mean overflow");
        assert!(out.0 == Scalar::INFINITY && out.1.is_empty() && out.2 == 0);
        assert_non_finite_scalar_output(
            grid.train_step_l2_plan_match_grid(&p, &zero, 1.),
            "Mellin training squared error",
            0,
        );
        assert_eq!(grid.samples, vec![c(1.); n]);

        // The first squared response is just above 2^130. The other
        // fifteen are small enough that the mean rounds to 2^126.
        let a = MellinLogGrid::new(0., 1., vec![c(0.), c(2f32.powi(66))]).unwrap();
        let z = MellinLogGrid::new(0., 1., vec![c(0.); 2]).unwrap();
        let mut points = [c(-32.); 16];
        points[0] = c(f32::MIN_POSITIVE);
        let p = MellinEvalPlan::many(0., 1., &points).unwrap();
        let (loss, g) = a.l2_loss_grad_plan_match_grid(&p, &z).unwrap();
        assert_eq!(loss, 2f32.powi(126));
        assert!(g.iter().all(|v| v.re.is_finite() && v.im == 0.));

        // Two individually enormous terms can cancel on the real axis.
        let a = MellinLogGrid::new(0., 1., vec![c(-2f32.powi(66)), c(2f32.powi(66))]).unwrap();
        let p = MellinEvalPlan::many(0., 1., &points[..1]).unwrap();
        let (loss, _) = a.l2_loss_grad_plan_match_grid(&p, &z).unwrap();
        assert_eq!(loss, 2f32.powi(-122));
    }

    #[test]
    fn replay_review_radial_padding_does_not_demote_fourier_columns() {
        let n = 4097;
        let h = 1. / 256.;
        let mut a = vec![ComplexScalar::default(); n];
        a[0].re = 2.;
        let g = MellinLogGrid::new(-8., h, a).unwrap();
        let zero = vec![ComplexScalar::default(); n];
        let mut points = vec![ComplexScalar::new(64., 0.)];
        points.extend((1..4096).map(|k| ComplexScalar::new(0., k as f32 / 16.)));
        let p = MellinEvalPlan::many(-8., h, &points).unwrap();
        let (loss, grad, _) = training_fast(&g.samples, &zero, &g.weights, &g.weights, &p)
            .expect("one padded radius must not replay all 16 million pairs");
        let q = f64::from(h).powi(2) / 4096.;
        assert_eq!(loss, (4095. * q) as Scalar);
        for j in [0, 1, 2061, 4095, 4096] {
            let theta = j as f64 / 4096.;
            let magnitude = if j == 0 {
                4095.
            } else {
                (4095. * theta / 2.).sin() / (theta / 2.).sin()
            };
            let (sin, cos) = (2048. * theta).sin_cos();
            let radial = ((j as f64 - 4096.) / 4.).exp();
            let w = 2. * f64::from(g.weights[j]) * q;
            assert_eq!(grad[j].re, (w * (magnitude * cos + radial)) as Scalar);
            assert_eq!(grad[j].im, (-w * magnitude * sin) as Scalar);
        }
    }

    #[test]
    fn replay_review_one_sided_fourier_corrects_only_the_center_tie() {
        check_center_tie(&[0.], 4096);
    }

    #[test]
    fn replay_review_one_sided_radii_correct_only_the_center_tie() {
        let r = 2f32.powi(-16);
        check_center_tie(&[-r, r], 2048);
    }

    #[test]
    fn replay_review_one_sided_fourier_keeps_asymmetric_cross_terms() {
        let h = 0.25;
        let mut a = vec![ComplexScalar::default(); 129];
        a[63].re = -1.;
        a[64].re = 0.75;
        a[65].re = 1.;
        let mut b = vec![ComplexScalar::default(); a.len()];
        // The odd real lane alone is insufficient: preserve a distant
        // imaginary fringe and also a difference only in the low limb.
        for (height, offset) in [(0., 4), (2f32.powi(64), 1)] {
            a[64 - offset].im = height;
            a[64 + offset].im = height;
            b[64 + offset].im = 0.25;
            let grid = MellinLogGrid::new(-16., h, a.clone()).unwrap();
            let plan = grid.plan_mesh(&[0.], &[1.]).unwrap();
            let (_, grad) = grid
                .l2_loss_grad_plan_match_grid(
                    &plan,
                    &MellinLogGrid::new(-16., h, b.clone()).unwrap(),
                )
                .unwrap();
            let expected = 0.125 * (0.75 + 0.25 * (offset as f64 / 4.).sin());
            assert_eq!(grad[64].re, expected as f32);
            b[64 + offset].im = 0.;
        }
    }

    #[test]
    fn replay_review_paired_fourier_channels_use_independent_centers() {
        let h = 1. / 256.;
        let mut a = vec![ComplexScalar::new(1., 0.); 4097];
        a[1023].im = 1.;
        a[1025].im = -1.;
        let b = vec![ComplexScalar::default(); a.len()];
        let g = MellinLogGrid::new(-8., h, a).unwrap();
        let p = g.plan_mesh(&[0.], &[-1., 1., -2., 2.]).unwrap();
        let (_, grad, _) = training_fast(&g.samples, &b, &g.weights, &g.weights, &p)
            .expect("an exact zero in one channel must not depend on support of the other");
        let sum = |j: usize| {
            let t = ((j as f64) - 1024.) / 256.;
            (1. / 256f64).powi(2)
                * 2.
                * ((1. / 256f64).sin() * t.sin() + (2. / 256f64).sin() * (2. * t).sin())
        };
        assert_eq!(grad[1024].im, 0.);
        for j in [1023, 1025, 2048] {
            assert_eq!(grad[j].im, -sum(j) as f32);
        }
    }

    #[test]
    fn replay_review_fourier_mirror_contribution_cancels_at_a_tie() {
        let c = |x| ComplexScalar::new(x, 0.);
        let h = 2f32.powi(64);
        let grid = |a| MellinLogGrid::new(0., h, a).unwrap();
        let p = MellinEvalPlan::many(0., h, &[ComplexScalar::new(0., 1. / h)]).unwrap();
        // Re(c[-1] e^-i + c[1] e^i) is zero in both configurations.
        // The middle gradient is exactly 2^128 - 2^103, not f32::MAX.
        for a in [-0.125, 0.125] {
            let z = ComplexScalar::new(0., a);
            for (u, v) in [(c(a), c(-a)), (z, z)] {
                let mut g = grid(vec![u, c(0.5), v]);
                let before = g.samples.clone();
                for offset in [1., -1., 0.] {
                    let target = grid(vec![
                        c(0.),
                        c(2f32.powi(-26) + offset * 2f32.powi(-49)),
                        c(0.),
                    ]);
                    let out = g.l2_loss_grad_plan_match_grid(&p, &target);
                    if offset > 0. {
                        assert_eq!(out.unwrap().1[1].re, f32::MAX);
                        continue;
                    }
                    assert_non_finite_output(out, "Mellin training gradient", 1);
                    assert_non_finite_output(
                        g.train_step_l2_plan_match_grid(&p, &target, f32::MIN_POSITIVE),
                        "Mellin training gradient",
                        1,
                    );
                    assert_eq!(g.samples, before);
                }
            }
        }
    }

    fn tilt_quadrature_case(
        n: usize,
        pairs: usize,
        count: usize,
        radius: f32,
        w: f32,
        imaginary: bool,
    ) {
        let h = 1. / (n - 1) as f32;
        let z = ComplexScalar::default();
        let value = if imaginary {
            ComplexScalar::new(0., 1.)
        } else {
            ComplexScalar::new(1., 0.)
        };
        let g = MellinLogGrid::new(0., h, vec![value; n]).unwrap();
        let mut probes = Vec::new();
        for k in 1..=pairs {
            let v = k as f32 / 16.;
            probes.extend([v, -v]);
        }
        probes.push(0.);
        probes.extend(std::iter::repeat_n(w, count));
        let p = g.plan_vertical_line(radius, &probes).unwrap();
        let (loss, grad, _) = training_fast(&g.samples, &vec![z; n], &g.weights, &g.weights, &p)
            .expect("one weak channel must not replay the full tilted grid");
        assert!(loss.is_finite() && loss > 0.);
        // At the middle knot the opposite offsets subtract. Use sinh
        // rather than subtracting two almost identical exponentials.
        let (h, r, omega) = (f64::from(h), f64::from(radius), f64::from(w));
        let mid = n / 2;
        for j in [0, 1, mid, n - 2, n - 1] {
            let sum: f64 = if j == mid {
                (1..=mid)
                    .map(|d| {
                        let x = d as f64 * h;
                        f64::from(g.weights[mid + d])
                            * 2.
                            * r.exp()
                            * (r * x).sinh()
                            * (omega * x).sin()
                    })
                    .sum()
            } else {
                (0..n)
                    .map(|k| {
                        let radius = (r * (k + j) as f64 * h).exp();
                        let angle = omega * (k as f64 - j as f64) * h;
                        f64::from(g.weights[k]) * radius * angle.sin()
                    })
                    .sum()
            };
            let expected =
                2. * f64::from(g.weights[j]) * h * h * sum * count as f64 / p.len() as f64;
            let got = if imaginary { -grad[j].re } else { grad[j].im };
            assert_eq!(got, expected as f32, "k={j}");
        }
    }

    #[test]
    fn replay_review_tilt_quadrature_one_unpaired_frequency() {
        tilt_quadrature_case(4097, 2047, 1, 1., 2f32.powi(-53), false);
    }

    #[test]
    fn replay_review_tilt_quadrature_many_tiny_phases() {
        tilt_quadrature_case(129, 1, 125, -1., -2f32.powi(-70), true);
    }

    #[test]
    fn replay_review_tilt_quadrature_nearly_symmetric_radius() {
        for imaginary in [false, true] {
            tilt_quadrature_case(65, 31, 2, 2f32.powi(-70), 1. / 16., imaginary);
        }
    }

    #[test]
    fn replay_review_fourier_unmatched_stencil_does_not_demote_the_plan() {
        let h = 1. / 256.;
        // The symmetric stencil has response 16 sin(theta/2)^4.
        // On the quadrature lane only the last, unpaired probes survive.
        for (blocks, pairs, extra, imaginary) in [(819, 2047, 1, false), (51, 19, 2, true)] {
            let n = 5 * blocks + 2;
            let z = ComplexScalar::default();
            let mut a = vec![z; n];
            for (k, v) in a[1..n - 1].iter_mut().enumerate() {
                let x = [1., -4., 6., -4., 1.][k % 5];
                if imaginary {
                    v.im = x;
                } else {
                    v.re = x;
                }
            }
            let g = MellinLogGrid::new(-8., h, a).unwrap();
            let mut omega = vec![0.];
            for k in 2..pairs + 2 {
                let x = k as Scalar / 16.;
                omega.extend([x, -x]);
            }
            omega.extend(std::iter::repeat_n(1. / 16., extra));
            let plan = g.plan_mesh(&[0.], &omega).unwrap();
            let (loss, grad, _) =
                training_fast(&g.samples, &vec![z; n], &g.weights, &g.weights, &plan)
                    .expect("only the unpaired frequencies can require physical replay");
            assert!(loss.is_finite() && loss > 0.);
            let theta = f64::from(h) / 16.;
            let gain = 16. * (theta / 2.).sin().powi(4) * (2.5 * blocks as f64 * theta).sin()
                / (2.5 * theta).sin();
            let scale = 2. * f64::from(h).powi(2) * extra as f64 / plan.len() as f64;
            for (j, v) in grad.iter().enumerate() {
                let phase = (n / 2) as f64 - j as f64;
                let expected = scale * f64::from(g.weights[j]) * gain * (phase * theta).sin();
                assert_eq!(
                    if imaginary { -v.re } else { v.im },
                    expected as f32,
                    "k={j}"
                );
            }
        }
    }

    #[test]
    fn replay_review_long_fourier_ulp_does_not_force_physical_replay() {
        let c = ComplexScalar::new;
        let h = 2f32.powi(-17);
        for extra in [1, 2] {
            let n = (1 << 18) + extra;
            let b = f64::from(h) * (n - 1) as f64 / 2.;
            let mut a = vec![c(1., 0.); n];
            a[0].re += f32::EPSILON;
            let g = MellinLogGrid::new(-b as f32, h, a).unwrap();
            let p = g.plan_vertical_line(0., &[0.5]).unwrap();
            crate::zspace::COLD.with(|v| v.set(0));
            let values = g.evaluate_plan_stable(&p).unwrap();
            assert_eq!(crate::zspace::COLD.with(|v| v.get()), 0);
            let freq = [0.5, -0.5, 1. - 1. / 512.];
            let p = g.plan_vertical_line(0., &freq).unwrap();
            let (z, ds) = g.evaluate_plan_with_derivative_stable(&p).unwrap();
            assert_eq!(crate::zspace::COLD.with(|v| v.get()), 0);
            assert_eq!(values[0], z[0]);
            // Trapezoidal series: h sin(bw) cot(hw/2) plus the
            // half-weight endpoint. The slope is -i times d/dw.
            let h = f64::from(h);
            let d = h * 0.5 * f64::from(f32::EPSILON);
            for (i, w) in freq.map(f64::from).into_iter().enumerate() {
                let (s, r) = (b * w).sin_cos();
                let cot = (h * w / 2.).tan().recip();
                let deriv = h * (0.5 * h * (1. + cot * cot) * s - b * r * cot);
                assert_eq!(z[i], c((h * s * cot + d * r) as f32, (-d * s) as f32));
                assert_eq!(ds[i], c((-b * d * r) as f32, (deriv + b * d * s) as f32));
            }
        }
    }

    #[test]
    fn replay_review_long_paired_fourier_grid_uses_a_bounded_pass() {
        let n = (1 << 18) + 1;
        let h = 2f32.powi(-18);
        let g = MellinLogGrid::new(0., h, vec![ComplexScalar::new(1., 0.); n]).unwrap();
        let p = g.plan_mesh(&[0.], &[-1., 1.]).unwrap();
        let target = vec![ComplexScalar::default(); n];
        let (loss, grad, _) = training_fast(&g.samples, &target, &g.weights, &g.weights, &p)
            .expect("an exact conjugate zero should not require physical replay");
        let sum = f64::from(h) * 0.5f64.sin() / (0.5 * f64::from(h)).tan();
        assert_eq!(loss, (sum * sum) as f32);
        assert!(grad.iter().all(|v| v.im == 0.));
        assert_eq!(grad[n / 2].re, (2. * f64::from(h) * sum) as f32);
    }

    #[test]
    fn replay_review_opposite_radii_cancel_before_exponentiation() {
        let c = |x| ComplexScalar::new(x, 0.);
        let h = 2f32.powi(64);
        let mut points = [c(f32::from_bits(60)); 17];
        points[16] = c(2. / h);
        let p = MellinEvalPlan::many(-h / 2., h, &points).unwrap();
        let grid = |x| MellinLogGrid::new(-h / 2., h, vec![c(x), c(0.), c(0.)]).unwrap();
        let mut g = grid(1.);
        let target = grid(2f32.powi(-25));
        // The middle adjoint is h^2 * (1 - 2^-25) at EVERY point,
        // exactly the overflow tie. A rounded reciprocal must not lower it.
        assert_non_finite_output(
            g.l2_loss_grad_plan_match_grid(&p, &target),
            "Mellin training gradient",
            1,
        );
        let before = g.samples.clone();
        assert_non_finite_output(
            g.train_step_l2_plan_match_grid(&p, &target, f32::MIN_POSITIVE),
            "Mellin training gradient",
            1,
        );
        assert_eq!(g.samples, before);
    }

    #[test]
    fn replay_review_zero_time_sample_is_not_rotated() {
        // 31 * 1082401 = 2^25 - 1. Imaginary endpoints at opposite
        // times contribute nothing to the real part, even at a tie.
        let z = ComplexScalar::new(0., 1.);
        let middle = 1_082_401. * 2f32.powi(103);
        let g = MellinLogGrid::new(-31., 31., vec![z, ComplexScalar::new(middle, 0.), z]).unwrap();
        let s = ComplexScalar::new(0., f32::from_bits(210));
        for w in [s, -s] {
            assert_non_finite_output(g.evaluate_stable(w), "Mellin value", 0);
            assert_non_finite_output(g.evaluate_with_derivative_stable(w), "Mellin value", 0);
        }
    }

    #[test]
    fn replay_review_point_count_is_not_the_basis_size() {
        let h = 1. / 64.;
        let y = vec![ComplexScalar::default(); 65];
        let mut a = y.clone();
        a[31].re = 1.;
        a[33].re = -1.;
        let g = MellinLogGrid::new(-0.5, h, a).unwrap();
        let axis: Vec<_> = (0..=512).map(|i| i as f32 / 1024.).collect();
        let p = g.plan_mesh(&axis, &axis[..512]).unwrap();
        let (loss, grad, _) = training_fast(&g.samples, &y, &g.weights, &g.weights, &p)
            .expect("a single DC cancellation should not demote a 513 by 512 mesh");
        let mean = |n: usize, f: fn(f64) -> f64| {
            axis[..n].iter().map(|&x| f(f64::from(x * h))).sum::<f64>() / n as f64
        };
        let q = 4. * f64::from(h * h);
        let expected = q * (mean(513, |x| x.sinh().powi(2)) + mean(512, |x| x.sin().powi(2)));
        assert_eq!(loss, expected as f32);
        let re = -q * mean(513, f64::sinh) * mean(512, f64::cos);
        let im = -q * mean(513, f64::cosh) * mean(512, f64::sin);
        assert_eq!(grad[32], ComplexScalar::new(re as f32, im as f32));
    }

    #[test]
    fn replay_review_guard_paired_channel_overflow_is_transactional() {
        let h = 2f32.powi(63);
        let w = 2f32.powi(-123);
        for swap in [false, true] {
            let at = |r, i| {
                if swap {
                    ComplexScalar::new(i, r)
                } else {
                    ComplexScalar::new(r, i)
                }
            };
            let samples = vec![
                at(-0.25, 0.),
                at(2., 0.),
                at(0.125, 0.),
                at(0., 2f32.powi(-15)),
            ];
            let mut target = vec![at(0., 0.); 4];
            target[1] = at(2f32.powi(-24), 0.);
            let target = MellinLogGrid::new(0., h, target).unwrap();
            let p = MellinEvalPlan::many(
                0.,
                h,
                &[ComplexScalar::new(0., w), ComplexScalar::new(0., -w)],
            )
            .unwrap();
            let mut grid = MellinLogGrid::new(0., h, samples.clone()).unwrap();
            // The opposite lags cancel exactly in the conjugate mean.
            // 2 h^2 (2 - 2^-24) = 2^128 - 2^103, the overflow tie.
            let step = grid.train_step_l2_plan_match_grid(&p, &target, f32::MIN_POSITIVE);
            assert!(
                matches!(step, Err(MellinError::NonFiniteOutput { index: 1, .. })),
                "{step:?}"
            );
            assert_eq!(grid.samples, samples);
        }
    }

    #[test]
    fn replay_review_guard_stable_scatter_reuses_the_output_layout() {
        let c = |x| ComplexScalar::new(x, 0.);
        let mut p = MellinEvalPlan::many(0., 1., &[c(0.); 4]).unwrap();
        p.z_points = vec![c(2.), c(0.5), c(-2.), c(1.)];
        let mut calls = Vec::new();
        let mut evaluate = |a: &[ComplexScalar], z: &[ComplexScalar], ids: &[usize]| {
            calls.push(ids.to_vec());
            Ok(z.iter()
                .map(|&x| a.iter().rev().fold(c(0.), |v, &k| v * x + k))
                .collect())
        };
        let a = [c(-1.), c(2.), c(3.)];
        let (v, d) = p
            .dispatch_stable::<true>(&a, &[c(2.), c(6.)], &mut evaluate)
            .unwrap();
        let (plain, empty) = p.dispatch_stable::<false>(&a, &[], &mut evaluate).unwrap();
        assert_eq!(v, plain);
        assert!(empty.is_empty());
        assert_eq!(v, [c(15.), c(0.75), c(7.), c(4.)]);
        assert_eq!(d, [c(14.), c(5.), c(-10.), c(8.)]);
        assert_eq!(calls, [[1, 3], [1, 3], [0, 2], [0, 2], [1, 3], [0, 2]]);
        assert!(matches!(
            p.dispatch_stable::<false>(&a, &[], |_, _, _| Ok(vec![])),
            Err(MellinError::SampleLengthMismatch {
                expected: 2,
                got: 0
            })
        ));
    }

    #[test]
    fn replay_review_guard_mixed_gpu_workspace_fits_the_address_space() {
        let budget = u32::MAX as usize;
        assert!(MellinEvalPlan::check_gpu_size(1_000, 2, budget).is_ok());
        let peak = 244 + 3 * (9 * 8 + 2 * std::mem::size_of::<usize>()) + 5 * 4 * 8;
        assert!(MellinEvalPlan::check_gpu_size(3, 5, peak).is_ok());
        assert!(MellinEvalPlan::check_gpu_size(3, 5, peak - 1).is_err());
        // A 7000 by 8000 mesh can be almost entirely routed to a
        // second plan while both original derivative buffers are live.
        for (m, n) in [
            (7_000 * 8_000, 2),
            (1, 150_000_000),
            (usize::MAX, 1),
            (1, usize::MAX),
        ] {
            assert!(
                matches!(
                    MellinEvalPlan::check_gpu_size(m, n, budget),
                    Err(MellinError::InvalidRange)
                ),
                "{m} points, {n} samples"
            );
        }
    }

    #[test]
    fn replay_review_guard_opposite_endpoint_keeps_the_sparse_route() {
        let h = 1. / 256.;
        let c = |x| ComplexScalar::new(x, 0.);
        let points: Vec<_> = (0..256)
            .map(|k| {
                c(if k == 0 {
                    2f32.powi(-16)
                } else {
                    k as f32 / 256.
                })
            })
            .collect();
        let p = MellinEvalPlan::many(-8., h, &points).unwrap();
        let mut a = vec![c(0.); 4097];
        let mut b = a.clone();
        a[0] = c(1.);
        b[0] = c(0.4);
        let g = MellinLogGrid::new(-8., h, a).unwrap();
        let (_, grad, _) = training_fast(&g.samples, &b, &g.weights, &g.weights, &p)
            .expect("one exact unit kernel should not restart all columns");
        let end = (1. - f64::from(0.4f32)) * f64::from(h).powi(2) / 2.;
        assert_eq!(grad[4096], c(end as f32));
    }

    // Coefficients of (1 - z)^n in ascending powers, exact through n=26.
    fn difference_terms(n: usize, scale: Scalar) -> Vec<ComplexScalar> {
        let mut choose = 1_i64;
        (0..=n)
            .map(|j| {
                let v = choose as Scalar * scale;
                choose = -choose * (n - j) as i64 / (j + 1) as i64;
                ComplexScalar::new(v, 0.)
            })
            .collect()
    }

    #[test]
    fn replay_review_overflow_tail_loss_rejects_update() {
        let h = 2f32.powi(-42);
        let scale = 2f32.powi(96);
        let zero = ComplexScalar::default();
        let mut a = vec![zero, ComplexScalar::new(720. * scale, 751. * scale)];
        a.extend(difference_terms(12, scale));
        a.push(zero);
        let target = MellinLogGrid::new(0., h, vec![zero; a.len()]).unwrap();
        let mut g = MellinLogGrid::new(0., h, a.clone()).unwrap();
        let mut points = [ComplexScalar::new(0., 105. * 2f32.powi(-120)); 32];
        points[31] = ComplexScalar::new(-2f32.powi(53), 0.);
        let p = MellinEvalPlan::many(0., h, &points).unwrap();
        // 31 * (720^2 + 751^2) = 2^25 - 1. The mean is at the
        // overflow midpoint plus a positive twelfth-order cross term
        // and the (much smaller) nonnegative last squared norm.
        let result = g.train_step_l2_plan_match_grid(&p, &target, 1.);
        assert_non_finite_scalar_output(result, "Mellin training squared error", 0);
        assert_eq!(g.samples, a);
    }

    #[test]
    fn replay_review_overflow_tail_value_below_midpoint() {
        let mut a = vec![ComplexScalar::new(1082401. * 2f32.powi(104), 0.)];
        a.extend(difference_terms(14, 1.));
        a.last_mut().unwrap().re *= 2.;
        let g = MellinLogGrid::new(0., 31., a).unwrap();
        let s = ComplexScalar::new(0., f32::from_bits(2310));
        // At theta = 31 * s.im the real tail is strictly negative:
        // -31 * (2 sin(theta/2))^14 * cos(8 theta).
        for result in [g.evaluate(s), g.evaluate_stable(s)] {
            assert_eq!(result.unwrap().re, Scalar::MAX);
        }
    }

    #[test]
    fn replay_review_remote_gradient_breaks_the_overflow_tie() {
        let h = 2f32.powi(64);
        let start = -32.5 * h;
        let point = ComplexScalar::new(64. / h, 0.);
        let p = MellinEvalPlan::many(start, h, &[point]).unwrap();
        for flip in [false, true] {
            let at = |x, y| {
                if flip {
                    ComplexScalar::new(y, x)
                } else {
                    ComplexScalar::new(x, y)
                }
            };
            for other in [0., 2f32.powi(-100)] {
                let mut b = vec![at(0., 0.); 34];
                b[32] = at(-2f32.powi(-25), 0.);
                let target = MellinLogGrid::new(start, h, b).unwrap();
                for delta in [0., 1., -1.] {
                    let mut a = vec![at(0., 0.); 34];
                    a[0] = at(2. * delta, 2.);
                    a[32] = at(-1., 0.);
                    a[33] = at(0., other);
                    let g = MellinLogGrid::new(start, h, a).unwrap();
                    // The last real gradient is 2^128 * (-1 + 2^-25 +
                    // delta * exp(-2048)). Only a positive tail fits.
                    let result = g.l2_loss_grad_plan_match_grid(&p, &target);
                    if delta > 0. {
                        let grad = result.unwrap().1[33];
                        assert_eq!(if flip { grad.im } else { grad.re }, -f32::MAX);
                    } else {
                        assert!(
                            matches!(result, Err(MellinError::NonFiniteOutput { .. })),
                            "other={other}, delta={delta}, flip={flip}: {result:?}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn replay_review_conjugate_high_tick_does_not_demote_the_plan() {
        let n = 257;
        let h = 1. / 256.;
        let c = ComplexScalar::new;
        let mut a = vec![c(0., 0.); n];
        let b = a.clone();
        a[0] = c(2., 0.);
        let g = MellinLogGrid::new(0., h, a).unwrap();
        for high in [8193., 2f32.powi(96), Scalar::MAX] {
            let points: Vec<_> = (1..=15)
                .map(|k| k as f32 / 16.)
                .chain([high])
                .flat_map(|x| [c(0., x), c(0., -x)])
                .collect();
            let p = MellinEvalPlan::many(0., h, &points).unwrap();
            let (loss, grad, _) = training_fast(&g.samples, &b, &g.weights, &g.weights, &p)
                .expect("one high pair must not escalate every point and sample");
            assert_eq!(loss, h * h);
            for (i, &v) in grad.iter().enumerate() {
                let t = f64::from(h) * i as f64;
                let re = points
                    .iter()
                    .map(|z| (f64::from(z.im) * t).cos())
                    .sum::<f64>();
                let expected = 2. * f64::from(h * h * g.weights[i]) * re / points.len() as f64;
                assert_eq!(v, c(expected as f32, 0.), "i={i}, high={high}");
            }
        }
    }

    #[test]
    fn replay_review_overflow_tie_is_independent_of_the_other_lane() {
        // 31*a/2 = 2^128 - 2^103, exactly the overflow midpoint.
        let a = 1082401. * 2f32.powi(104);
        let s = ComplexScalar::new(Scalar::from_bits(105), 0.);
        for turn in [false, true] {
            let channel = |x, y| {
                if turn {
                    ComplexScalar::new(y, x)
                } else {
                    ComplexScalar::new(x, y)
                }
            };
            for tail in [0., 2., -2.] {
                let grid =
                    MellinLogGrid::new(0., 31., vec![channel(a, 0.), channel(0., tail)]).unwrap();
                assert!(
                    matches!(
                        grid.evaluate_stable(s),
                        Err(MellinError::NonFiniteOutput { .. })
                    ),
                    "turn={turn}, tail={tail}"
                );
                assert!(matches!(
                    grid.evaluate_with_derivative(s),
                    Err(MellinError::NonFiniteOutput { .. })
                ));
                let grid =
                    MellinLogGrid::new(0., 31., vec![channel(a, 0.), channel(-1., tail)]).unwrap();
                assert_eq!(
                    grid.evaluate_stable(s).unwrap(),
                    channel(Scalar::MAX, 15.5 * tail)
                );
            }
        }
    }

    #[test]
    fn replay_review_short_mesh_certifies_small_ticks_before_wide_replay() {
        let c = ComplexScalar::new;
        let h = 1. / 64.;
        let real = [1., 2., 17., 80., 256., 512.].map(|u| u / 2f32.powi(27));
        let imag = [1., 2., 3., 64., 128., 383., 512.].map(|u| u / 512.);
        for n in [2, 7, 64, 127, 128] {
            let g = MellinLogGrid::new(0., h, vec![c(1., 0.); n]).unwrap();
            let p = g.plan_mesh(&real, &imag).unwrap();
            crate::zspace::COLD.with(|value| value.set(0));
            let x = g.evaluate_mesh(&real, &imag).unwrap();
            let (y, d) = g.evaluate_plan_with_derivative_stable(&p).unwrap();
            assert_eq!(x, y);
            for (i, s) in p.abscissae.iter().enumerate() {
                let mut v = [0.; 4];
                for (j, &weight) in g.weights.iter().enumerate() {
                    let t = f64::from(h) * j as f64;
                    let amp = (t * f64::from(s.re)).exp() * f64::from(h) * f64::from(weight);
                    let (sin, cos) = (t * f64::from(s.im)).sin_cos();
                    for (dst, term) in v.iter_mut().zip([cos, sin, t * cos, t * sin]) {
                        *dst += amp * term;
                    }
                }
                assert_eq!(x[i], c(v[0] as f32, v[1] as f32));
                assert_eq!(d[i], c(v[2] as f32, v[3] as f32));
            }
            assert_eq!(crate::zspace::COLD.with(|value| value.get()), 0, "n={n}");
        }
    }

    #[test]
    fn replay_review_short_mesh_native_sample_error_contract() {
        let c = ComplexScalar::new;
        let a = [c(1., 0.), c(0., f32::NAN)];
        assert!(matches!(
            mellin_transform_log_samples(0., 1., &a, c(0., 0.)),
            Err(MellinError::NonFiniteSample { index: 1 })
        ));
        assert!(matches!(
            mellin_transform_via_z(0., 1., &a, c(0., 0.)),
            Err(MellinError::ZSpace(ZSpaceError::NonFiniteSampleCoeff {
                index: 1
            }))
        ));
    }

    #[test]
    fn replay_review_short_mesh_resolves_overflow_direction_after_cancellation() {
        let c = ComplexScalar::new;
        for sign in [-1., 1.] {
            let a = [2., -5., 10., -10., 5., -2.].map(|x| c(x * sign, 0.));
            // Trapezoidal endpoints give (1-exp(h))^5, strictly negative.
            let error =
                mellin_transform_log_samples(16384., 2f32.powi(-120), &a, c(1., 0.)).unwrap_err();
            assert!(
                matches!(error, MellinError::NonFiniteOutput {re,..} if re == -sign*f32::INFINITY),
                "{error:?}"
            );
        }
    }

    #[test]
    fn replay_review_mixed_stencil_nonfinite_error_matches_z() {
        let c = ComplexScalar::new;
        let a = [c(1., 0.), c(f32::NAN, 1.)];
        let index = |result| match result {
            Err(MellinError::NonFiniteSample { index })
            | Err(MellinError::ZSpace(ZSpaceError::NonFiniteSampleCoeff { index })) => index,
            _ => panic!("missing non-finite sample error"),
        };
        let direct = index(mellin_transform_log_samples(0., 1., &a, c(0., 0.)));
        assert_eq!(direct, 1);
        assert_eq!(direct, index(mellin_transform_via_z(0., 1., &a, c(0., 0.))));
    }

    fn check_shifted_band(mixed: bool) {
        let n = 4097;
        let h = 1. / 256.;
        let mut a = vec![ComplexScalar::default(); n];
        a[2045..=2051].copy_from_slice(&difference_terms(6, 1.));
        let g = MellinLogGrid::new(-8., h, a).unwrap();
        let zero = vec![ComplexScalar::default(); n];
        let re = if mixed { 0. } else { 1. };
        let mut points: Vec<_> = (0..4095)
            .map(|k| ComplexScalar::new(re, k as f32 / 4096.))
            .collect();
        points.push(ComplexScalar::new(1., 0.));
        let p = MellinEvalPlan::many(-8., h, &points).unwrap();
        let (loss, grad, _) = training_fast(&g.samples, &zero, &g.weights, &g.weights, &p)
            .expect("compact differences should stay fast off the imaginary axis");
        // P(s) = (2 sinh(s h/2))^6 for the centered sixth difference.
        let half = 0.5 * f64::from(h);
        let norm = |s: &ComplexScalar| {
            let r = (half * f64::from(s.re)).sinh();
            let i = (half * f64::from(s.im)).sin();
            (4. * (r * r + i * i)).powi(6)
        };
        let factor = f64::from(h).powi(2) / 4096.;
        assert_eq!(loss, (points.iter().map(norm).sum::<f64>() * factor) as f32);
        assert!(loss > 0.);
        if mixed {
            let dc = (2. * half.sinh()).powi(6);
            let band: f64 = points[..4095]
                .iter()
                .map(|s| (2. * (half * f64::from(s.im)).sin()).powi(6))
                .sum();
            assert_eq!(
                grad[2048],
                ComplexScalar::new((2. * factor * (dc - band)) as f32, 0.)
            );
        }
    }

    #[test]
    fn replay_review_mixed_stencil_one_real_point() {
        check_shifted_band(true);
    }

    #[test]
    fn replay_review_mixed_stencil_off_axis() {
        check_shifted_band(false);
    }

    #[test]
    fn replay_review_stencil_compares_independent_complex_channels_and_padding() {
        let c = ComplexScalar::new;
        let h = 1. / 32.;
        for order in [4, 5, 6, 7, 10, 11] {
            for axis_offset in [0, 1] {
                let mut a = vec![c(1., -2.); order + 7];
                let b = vec![c(2., -4.); a.len()];
                let w = vec![0.5; a.len()];
                let v = vec![0.25; a.len()];
                // A complex filter, with either a knot or half a step
                // at the reflection center. The background cancels
                // only after applying both sets of weights.
                for (j, t) in difference_terms(order, 2.).into_iter().enumerate() {
                    a[j + 2] += c(t.re, -t.re);
                    a[j + 2 + axis_offset] += c(t.re * 0.25, t.re * 0.5);
                }
                for points in [
                    [0., 0.5, -0.5, 1.25, 2., -1.].map(|u| c(0., u)),
                    [
                        c(0., 0.),
                        c(1., 0.5),
                        c(1., -0.5),
                        c(-0.5, 1.25),
                        c(0., 2.),
                        c(-1., 0.),
                    ],
                    [
                        c(0.5, 0.),
                        c(0., 0.25),
                        c(0., -0.25),
                        c(1.5, 0.5),
                        c(1.5, -0.5),
                        c(-1., 0.),
                    ],
                ] {
                    let plan = MellinEvalPlan::many(-5., h, &points).unwrap();
                    let fast = centered::training(&a, &b, &w, &v, &plan).unwrap();
                    let physical =
                        crate::zspace::boundary::training(&a, &b, &w, &v, &points, -5., h).unwrap();
                    assert_eq!(fast, physical, "order {order}, offset {axis_offset}");
                }
            }
        }
    }

    #[test]
    fn replay_review_stencil_small_nonzero_time_is_not_an_origin() {
        let c = ComplexScalar::new;
        let step = 1.;
        let start = (-1f32).next_up();
        let g = MellinLogGrid::new(start, step, vec![c(0., 0.), c(2., 0.)]).unwrap();
        let t = f64::from(start) + 1.;
        let (v, d) = g.evaluate_with_derivative_stable(c(0., 1.)).unwrap();
        assert_eq!(v, c(t.cos() as f32, t.sin() as f32));
        assert_eq!(d, c((t * t.cos()) as f32, (t * t.sin()) as f32));
        assert_ne!(d, ComplexScalar::default());
    }

    fn check_endpoint_projection(imaginary: bool) {
        let c = ComplexScalar::new;
        let sample = |x| if imaginary { c(0., x) } else { c(x, 0.) };
        for n in [128, 129, 131] {
            let eps = 2f32.powi(-80);
            let mut a = vec![sample(1.); n];
            a[0] = sample(eps);
            a[n - 1] = sample(0.);
            let h = 1. / 256.;
            let start = -((n - 1) as f32 * h) * 0.5;
            let grid = MellinLogGrid::new(start, h, a).unwrap();
            let scale = f64::from(h) * f64::from(grid.weights[0]) * f64::from(eps);
            crate::zspace::COLD.with(|v| v.set(0));
            for omega in [0.0625, 256., -672., 8193.] {
                let (v, d) = grid.evaluate_with_derivative_stable(c(0., omega)).unwrap();
                let t = f64::from(start);
                let angle = f64::from(omega) * t;
                let small = (scale * angle.sin()) as f32;
                let slope = (scale * t * angle.cos()) as f32;
                assert_ne!(small, 0.);
                assert_ne!(slope, 0.);
                if imaginary {
                    assert_eq!((v.re, d.im), (-small, slope));
                } else {
                    assert_eq!((v.im, d.re), (small, slope));
                }
            }
            assert_eq!(crate::zspace::COLD.with(|v| v.get()), 0, "n={n}");
        }
    }

    #[test]
    fn replay_review_fourier_endpoint_values_omit_trailing_zero() {
        check_endpoint_projection(false);
    }

    #[test]
    fn replay_review_fourier_endpoint_values_complex_quadrature() {
        check_endpoint_projection(true);
    }

    fn check_unbalanced_endpoint(imaginary: bool) {
        let c = ComplexScalar::new;
        let sample = |x| if imaginary { c(0., x) } else { c(x, 0.) };
        let n = 129;
        let h = 1. / 256.;
        let eps = 2f32.powi(-80);
        let mut a = vec![sample(1.); n];
        a[0] = sample(eps);
        a[n - 1] = sample(0.);
        let g = MellinLogGrid::new(-0.25, h, a).unwrap();
        let zero = vec![ComplexScalar::default(); n];
        let f: Vec<_> = (1..=64).map(|k| k as f32 / 16.).collect();
        let p = g.plan_vertical_line(0., &f).unwrap();
        let (_, grad, _) = training_fast(&g.samples, &zero, &g.weights, &g.weights, &p)
            .expect("one endpoint must not send a dense Fourier plan to the tiled fallback");
        // Every interior knot cancels with its mirror in this lane.
        let s: f64 = f.iter().map(|&v| (0.25 * f64::from(v)).sin()).sum();
        let y = 2.
            * f64::from(eps)
            * f64::from(h).powi(2)
            * f64::from(g.weights[0])
            * f64::from(g.weights[n / 2])
            * s
            / f.len() as f64;
        assert!(y as f32 > 0.);
        let mid = grad[n / 2];
        if imaginary {
            assert_eq!(mid.re, y as f32);
        } else {
            assert_eq!(mid.im, -y as f32);
        }
    }

    #[test]
    fn replay_review_fourier_endpoint_real() {
        check_unbalanced_endpoint(false);
    }

    #[test]
    fn replay_review_fourier_endpoint_imaginary() {
        check_unbalanced_endpoint(true);
    }

    #[test]
    fn replay_review_stencil_high_order_training_does_not_demote_the_grid() {
        let n = 4097;
        let h = 1. / 256.;
        let mut a = vec![ComplexScalar::default(); n];
        a[2045..=2051].copy_from_slice(&difference_terms(6, 1.));
        let g = MellinLogGrid::new(-8., h, a).unwrap();
        let zero = vec![ComplexScalar::default(); n];
        let f: Vec<_> = (0..4096).map(|k| k as f32 / 4096.).collect();
        let p = g.plan_vertical_line(0., &f).unwrap();
        let (loss, grad, _) = training_fast(&g.samples, &zero, &g.weights, &g.weights, &p)
            .expect("cancellation in seven coefficients should not demote the whole adjoint");
        let norm = |&v: &f32| (2. * (f64::from(v) * f64::from(h) * 0.5).sin()).powi(6);
        let factor = f64::from(h).powi(2) / 4096.;
        assert_eq!(
            loss,
            (f.iter().map(|x| norm(x).powi(2)).sum::<f64>() * factor) as f32
        );
        assert!(loss > 0.);
        assert_eq!(
            grad[2048],
            ComplexScalar::new((-2. * factor * f.iter().map(norm).sum::<f64>()) as f32, 0.)
        );
    }

    #[test]
    fn replay_review_stencil_origin_impulse_needs_no_rotations() {
        let c = ComplexScalar::new;
        let g = MellinLogGrid::new(-1., 1., vec![c(0., 0.), c(2., 0.)]).unwrap();
        let grid: Vec<_> = (1..=8).map(|k| k as f32 / 512.).collect();
        let p = g.plan_mesh(&grid, &grid).unwrap();
        crate::zspace::COLD.with(|n| n.set(0));
        let (v, d) = g.evaluate_plan_with_derivative_stable(&p).unwrap();
        assert_eq!(v, vec![c(1., 0.); 64]);
        assert_eq!(d, vec![c(0., 0.); 64]);
        assert_eq!(crate::zspace::COLD.with(|n| n.get()), 0);
    }

    #[test]
    fn replay_review_short_fourier_symmetry_skips_the_wide_lattice() {
        let c = ComplexScalar::new;
        let g = MellinLogGrid::new(-1., 1., vec![c(1., 0.); 3]).unwrap();
        crate::zspace::COLD.with(|n| n.set(0));
        let pair = g.evaluate_with_derivative_stable(c(0., 1.)).unwrap();
        assert_eq!(
            pair,
            (c((1. + 1f64.cos()) as f32, 0.), c(0., 1f64.sin() as f32))
        );
        assert_eq!(crate::zspace::COLD.with(|n| n.get()), 0);
    }

    #[test]
    fn replay_review_short_damped_mesh_uses_the_conjugate_adjoint() {
        let n = 64;
        let h = 1. / 64.;
        let c = |x| ComplexScalar::new(x, 0.);
        let g = MellinLogGrid::new(0., h, vec![c(1.); n]).unwrap();
        let zero = vec![c(0.); n];
        let points: Vec<_> = (1..=64)
            .flat_map(|k| {
                (1..=32).flat_map(move |j| {
                    let s = ComplexScalar::new(-(k as f32) * h, j as f32 * h);
                    [s, s.conj()]
                })
            })
            .collect();
        let p = MellinEvalPlan::many(0., h, &points).unwrap();
        let (loss, grad, _) = training_fast(&g.samples, &zero, &g.weights, &g.weights, &p)
            .expect("a short grid need not expand a large plan to fixed point");
        assert!(grad.iter().all(|v| v.im == 0.));
        let mut action = 0.;
        let mut end = 0.;
        for s in &points {
            let at = |i: usize| {
                let arg = num_complex::Complex64::new(f64::from(s.re), f64::from(s.im));
                (arg * (i as f64 * f64::from(h))).exp() * f64::from(h * g.weights[i])
            };
            let z: num_complex::Complex64 = (0..n).map(at).sum();
            action += z.norm_sqr();
            end += 2. * (at(n - 1).conj() * z).re;
        }
        assert_eq!(loss, (action / points.len() as f64) as f32);
        assert_eq!(grad[n - 1], c((end / points.len() as f64) as f32));
    }

    #[test]
    fn replay_review_real_axis_keeps_damped_channels_independent() {
        let h = 1. / 256.;
        let n = 4096;
        let mut v = vec![ComplexScalar::default(); n + 1];
        v[0].re = 2.;
        v[n].im = 2.;
        let g = MellinLogGrid::new(0., h, v).unwrap();
        let points =
            [0, 1, 257, 2048, 4095].map(|k| ComplexScalar::new(-1. - k as f32 / 4096., 0.));
        crate::zspace::COLD.with(|c| c.set(0));
        let y = g.evaluate_many_stable(&points).unwrap();
        let cold = crate::zspace::COLD.with(|c| c.get());
        for (s, z) in points.into_iter().zip(y) {
            assert_eq!(
                z,
                ComplexScalar::new(h, ((16. * f64::from(s.re)).exp() * f64::from(h)) as f32)
            );
        }
        assert_eq!(cold, 0);
    }

    #[test]
    fn replay_cold_pairing_keeps_unmatched_points_and_duplicate_counts() {
        let s = ComplexScalar::new(-1., 3.);
        let t = ComplexScalar::new(1., -3.);
        let points = [s, t, s.conj(), s, ComplexScalar::default()];
        assert_eq!(
            crate::zspace::boundary::conjugate_pairs(&points).unwrap(),
            [true, false, true, false, true]
        );
        let h = 0.25;
        let a = [ComplexScalar::new(1., 0.), ComplexScalar::new(1., 0.)];
        let b = [ComplexScalar::default(); 2];
        let w = [0.5; 2];
        for frequencies in [[1., -1., 1.], [-1., 1., 1.], [1., 1., -1.]] {
            let at = frequencies.map(|f| ComplexScalar::new(0., f));
            let p = MellinEvalPlan::many(-0.125, h, &at).unwrap();
            let cold = crate::zspace::boundary::training(&a, &b, &w, &w, &at, -0.125, h).unwrap();
            assert_ne!(cold.1[0].im, 0.);
            assert_eq!(centered::training(&a, &b, &w, &w, &p).unwrap(), cold);
        }
    }

    #[test]
    fn replay_cold_phase_recombination_is_exact_on_the_diagonal() {
        let c = |x| ComplexScalar::new(x, 0.);
        let h = 2f32.powi(65);
        let y = MellinLogGrid::new(h, h, vec![c(0.), c(2f32.powi(-25))]).unwrap();
        let p = ComplexScalar::new(0., 1. / h);
        for sign in [1., -1.] {
            let r = ComplexScalar::new(-65536. / h, sign / h);
            let plan = MellinEvalPlan::many(h, h, &[p, p.conj(), r, r]).unwrap();
            let calc = |b| {
                MellinLogGrid::new(h, h, vec![ComplexScalar::new(0., b), c(1.)])
                    .unwrap()
                    .l2_loss_grad_plan_match_grid(&plan, &y)
            };
            // The conjugate pair contributes exactly the midpoint.
            // Only b*sign*sin(1)*exp(-196608) decides its rounding.
            let (loss, grad) = calc(-0.25 * sign).unwrap();
            assert!(loss.is_finite());
            assert_eq!(grad[1].re, Scalar::MAX);
            assert_non_finite_output(calc(0.25 * sign), "Mellin training gradient", 1);
        }
    }

    #[test]
    fn replay_cold_squared_error_reports_the_first_physical_overflow() {
        // With x=4200*step/start, exp(4200)*step*expm1(x)^24
        // is tiny, despite the large exponent in its squared norm.
        let start = 2f32.powi(127);
        let h = f32::from_bits(1);
        let c = |x| ComplexScalar::new(x, 0.);
        let mut a = vec![c(0.); 25];
        let mut choose = 1u64;
        for (k, v) in a.iter_mut().enumerate() {
            let sign = if k % 2 == 0 { 1. } else { -1. };
            let edge = if k == 0 || k == 24 { 2. } else { 1. };
            *v = c(choose as Scalar * sign * edge);
            choose = choose * (24 - k) as u64 / (k + 1) as u64;
        }
        let g = MellinLogGrid::new(start, h, a).unwrap();
        let y = MellinLogGrid::new(start, h, vec![c(0.); 25]).unwrap();
        let calc = |points: &[ComplexScalar]| {
            let p = MellinEvalPlan::many(start, h, points).unwrap();
            g.l2_loss_grad_plan_match_grid(&p, &y)
        };
        let s = c(4200. / start);
        assert_non_finite_scalar_output(
            calc(&[c(0.), s, c(1.)]),
            "Mellin training squared error",
            2,
        );
        assert_non_finite_output(calc(&[s]), "Mellin training gradient", 0);
    }

    #[test]
    fn replay_cold_off_center_support_still_emits_both_padded_wings() {
        let h = 0.125;
        let n = 12;
        let points = [0.25, -0.75, 4.].map(|f| ComplexScalar::new(0., f));
        let p = MellinEvalPlan::many(-5., h, &points).unwrap();
        let b = vec![ComplexScalar::default(); n];
        let w = vec![1.; n];
        for (i, j) in [(0, 0), (1, 3), (1, 4), (8, 11), (9, 11), (11, 11)] {
            let mut a = b.clone();
            a[i] = ComplexScalar::new(0.25, -0.5);
            a[j] = ComplexScalar::new(-1., 0.75);
            let expected =
                crate::zspace::boundary::training(&a, &b, &w, &w, &points, -5., h).unwrap();
            assert_eq!(centered::training(&a, &b, &w, &w, &p).unwrap(), expected);
        }
    }

    #[test]
    fn replay_review_centered_pairs_keep_the_difference_of_low_limbs() {
        let c = |x| ComplexScalar::new(x, 0.);
        let big = 2f32.powi(114);
        let small = 2f32.powi(54);
        let mut a = vec![c(0.); 129];
        let mut b = a.clone();
        a[1].im = small;
        a[2] = c(big);
        a[64] = c(-small);
        a[126] = c(-big);
        a[127] = c(-0.5);
        b[2] = c(-small);
        b[64] = c(-1.);
        b[126] = c(1.);
        let grid = |samples| MellinLogGrid::new(0., 1., samples).unwrap();
        let p = MellinEvalPlan::many(0., 1., &[c(0.)]).unwrap();
        let (_, grad) = grid(a).l2_loss_grad_plan_match_grid(&p, &grid(b)).unwrap();
        // Sum of weighted residuals is -1/2 + i*small, not +1/2 + i*small.
        assert_eq!(grad[3], ComplexScalar::new(-1., 2. * small));
    }

    #[test]
    fn replay_review_damped_impulse_does_not_require_a_wide_training_basis() {
        let n = 4096;
        let h = 1. / 256.;
        let c = |x| ComplexScalar::new(x, 0.);
        let y = vec![c(0.); n + 1];
        let mut a = y.clone();
        a[0] = c(2.);
        let g = MellinLogGrid::new(0., h, a).unwrap();
        let points: Vec<_> = (1..=n / 2)
            .flat_map(|k| {
                let z = ComplexScalar::new(-65. / 16., k as f32 / 16.);
                [z, z.conj()]
            })
            .collect();
        let plan = MellinEvalPlan::many(0., h, &points).unwrap();
        let (loss, grad, _) = training_fast(&g.samples, &y, &g.weights, &g.weights, &plan)
            .expect("damped conjugates should not materialize a fixed-point basis");
        assert_eq!(loss, h * h);
        assert!(grad.iter().all(|z| z.im == 0.));
        for j in [0, 1, 123, n] {
            let t = j as f64 * f64::from(h);
            let sum: f64 = points.iter().map(|z| (f64::from(z.im) * t).cos()).sum();
            let want =
                (2. * f64::from(h * h * g.weights[j])) * (-65. / 16. * t).exp() * sum / n as f64;
            assert_eq!(grad[j], c(want as f32), "j={j}");
        }
    }

    #[test]
    fn replay_review_signed_real_overflow_keeps_the_other_component() {
        for sign in [1., -1.] {
            let g = MellinLogGrid::new(
                0.,
                1.,
                vec![
                    ComplexScalar::new(0., 2.),
                    ComplexScalar::new(2. * sign, 0.),
                ],
            )
            .unwrap();
            let y = g.evaluate_stable(ComplexScalar::new(640., 0.));
            match y {
                Err(MellinError::NonFiniteOutput {
                    quantity: "Mellin value",
                    index: 0,
                    re,
                    im,
                }) => {
                    assert_eq!(re, sign * f32::INFINITY);
                    assert_eq!(im, 1.);
                }
                _ => panic!("unexpected result: {y:?}"),
            }
        }
    }

    #[test]
    fn replay_review_fourier_lags_preserve_mean_overflow_and_atomicity() {
        use num_complex::Complex;
        let c = ComplexScalar::new;
        let zero = MellinLogGrid::new(1., 1., vec![c(0., 0.); 7]).unwrap();
        let mut points = [c(-65536., 0.); 64];
        for pair in points[..62].as_chunks_mut::<2>().0 {
            *pair = [c(0., 3.), c(0., -3.)];
        }
        let plan = zero.plan_many(&points).unwrap();
        let mut failures = Vec::new();
        // P(z) = A + Bz^d + iz^r(A - Bz^d). On the unit circle the
        // conjugate average is 2(A^2+B^2) for *all* r,d and both signs.
        // 62 of 64 terms put the mean exactly at the overflow midpoint;
        // the two other squares are strictly positive.
        let unit = 2f32.powi(53);
        for r in 1..6 {
            for d in 1..=6 - r {
                for b in [-31., 31.] {
                    let mut a = vec![c(0., 0.); 7];
                    a[0].re = 2. * 1471. * unit;
                    a[d].re += b * unit;
                    a[r].im += 1471. * unit;
                    a[r + d].im -= b * unit;
                    a[6] *= 2.;
                    let mut g = MellinLogGrid::new(1., 1., a.clone()).unwrap();
                    let before = g.weighted.clone();
                    // Which of the first pair overflows on its own?
                    let z = Complex::from_polar(1_f64, 3.);
                    let x = z.powu(r as u32) * Complex::new(0., 1.);
                    let y = z.powu(d as u32) * f64::from(b);
                    let first = ((x + 1.) * 1471. + (1. - x) * y).norm_sqr();
                    let index = usize::from(first < 4194303.875);
                    let result = g.train_step_l2_plan_match_grid(&plan, &zero, 0.125);
                    if !matches!(
                        result, Err(MellinError::NonFiniteScalarOutput {
                            quantity: "Mellin training squared error",
                            index: i,
                            ..
                        }) if i == index
                    ) || g.samples != a
                        || g.weighted != before
                    {
                        failures.push((r, d, b, result, g.samples != a, g.weighted != before));
                    }
                }
            }
        }
        assert!(failures.is_empty(), "{failures:?}");
    }

    #[test]
    fn replay_review_fourier_lags_do_not_hide_imbalance_or_finite_steps() {
        use num_complex::Complex64 as Z;
        let c = ComplexScalar::new;
        let u = 2f32.powi(53);
        let zero = MellinLogGrid::new(1., 1., vec![c(0., 0.); 7]).unwrap();
        for (pairs, extra, a) in [(31, 0, 1471_f32.next_down()), (30, 1, 1471.)] {
            let mut v = vec![c(0., 0.); 7];
            v[0].re = 2. * a * u;
            v[1] = c(31. * u, a * u);
            v[2].im = -31. * u;
            let mut g = MellinLogGrid::new(1., 1., v.clone()).unwrap();
            let mut pts = [c(-65536., 0.); 64];
            for pair in pts[..2 * pairs].as_chunks_mut::<2>().0 {
                *pair = [c(0., 3.), c(0., -3.)];
            }
            if extra != 0 {
                pts[2 * pairs] = c(0., 3.);
            }
            let z = Z::from_polar(1., 3.);
            let x = f64::from(a);
            let one_sided = (x + 31. * z + Z::i() * z * (x - 31. * z)).norm_sqr();
            let expected = (4. * pairs as f64 * (x * x + 31. * 31.) + f64::from(extra) * one_sided)
                * 2f64.powi(100);
            let p = g.plan_many(&pts).unwrap();
            let loss = g.train_step_l2_plan_match_grid(&p, &zero, 0.125).unwrap();
            assert!(loss.is_finite());
            assert_eq!(loss, expected as f32);
            assert_ne!(g.samples, v);
        }
    }

    #[test]
    fn replay_review_remote_imaginary_square_cannot_reverse_a_loss_tie() {
        let u = 2f32.powi(53);
        let zero = ComplexScalar::default();
        let target = MellinLogGrid::new(0., 1., vec![zero; 2]).unwrap();
        for tilt in [-2048., -8192.] {
            for i in [0, 3] {
                let mut points = [ComplexScalar::new(tilt, 0.); 4];
                points[i] = zero;
                let plan = MellinEvalPlan::many(0., 1., &points).unwrap();
                // (8191^2 + 41^2 + 3*70^2)*2^102 = 2^128 - 2^103.
                // A correction linear in exp(tilt) decides the rounding,
                // even if a different channel adds a positive square.
                for (tail, finite) in [(-8261., true), (8121., false)] {
                    for rotate in [false, true] {
                        let c = |x, y| {
                            if rotate {
                                ComplexScalar::new(y * u, x * u)
                            } else {
                                ComplexScalar::new(x * u, y * u)
                            }
                        };
                        let g = MellinLogGrid::new(0., 1., vec![c(70., 0.), c(tail, 41.)]).unwrap();
                        let result = g.l2_loss_grad_plan_match_grid(&plan, &target);
                        if finite {
                            let (loss, grad) = result.unwrap();
                            assert_eq!(loss, f32::MAX);
                            assert_eq!(grad[0], c((-8191. + 210.) / 8., 41. / 8.));
                            assert_eq!(grad[1], c(-8191. / 8., 41. / 8.));
                        } else {
                            assert_non_finite_scalar_output(
                                result,
                                "Mellin training squared error",
                                i,
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn replay_review_cancelling_stencil_keeps_a_fast_loss_bound() {
        let h = 1. / 4096.;
        let n = 512;
        let y = vec![ComplexScalar::default(); n + 1];
        let mut a = y.clone();
        for (j, v) in [1., -2., 1.].into_iter().enumerate() {
            a[n / 2 - 1 + j].re = v;
        }
        let g = MellinLogGrid::new(-1. / 16., h, a).unwrap();
        let omega: Vec<_> = (0..n).map(|k| k as f32 / n as f32).collect();
        let p = g.plan_vertical_line(0., &omega).unwrap();
        let (loss, grad, _) = training_fast(&g.samples, &y, &g.weights, &g.weights, &p)
            .expect("a short second difference should not replay every zero");
        let delta = |w: &f32| -4. * (f64::from(*w * h) * 0.5).sin().powi(2);
        let scale = f64::from(h * h) / n as f64;
        let expected = scale * omega.iter().map(|w| delta(w).powi(2)).sum::<f64>();
        assert_eq!(loss, expected as f32);
        let center = 2. * scale * omega.iter().map(delta).sum::<f64>();
        assert_eq!(grad[n / 2], ComplexScalar::new(center as f32, 0.));
    }

    #[test]
    fn replay_review_rotated_lanes_are_invariant_to_a_shared_phase() {
        let h = 823537. / 1048576.;
        let w = 8388737. / 8388608.;
        let zero = vec![ComplexScalar::default(); 3];
        let mut a = zero.clone();
        a[0] = ComplexScalar::new(2f32.powi(51), -15943809. / 16.);
        for shift in [0., -1., 7., -27., 22.] {
            let g = MellinLogGrid::new(h * shift, h, a.clone()).unwrap();
            let t = MellinLogGrid::new(h * shift, h, zero.clone()).unwrap();
            let p = g.plan_vertical_line(0., &[w]).unwrap();
            let (_, grad) = g.l2_loss_grad_plan_match_grid(&p, &t).unwrap();
            // h^2/2 (a.re cos(2hw) + a.im sin(2hw)), evaluated at
            // 88 decimal digits before casting to binary32.
            assert_eq!(grad[2].re, 1.256_911_9, "shift {shift}");
        }
    }

    #[test]
    fn replay_review_dc_repeats_keep_complex_residuals_and_weights() {
        let c = ComplexScalar::new;
        let a = [c(-1., 0.5), c(2., 1.), c(3., -2.), c(0., 1.)];
        let b = [c(0., -1.), c(0.5, 0.), c(-2., 3.), c(-1., 0.25)];
        let w = [0.5, 0.75, 1., 0.5];
        let v = [0.5, 1., 0.25, 0.5];
        let mut probes = [c(0., -0.), c(-0.25, 0.), c(-0., 0.), c(0., 1.), c(0., 0.)];
        for _ in 0..probes.len() {
            let p = MellinEvalPlan::many(-0.75, 0.125, &probes).unwrap();
            let fast = training_fast(&a, &b, &w, &v, &p).unwrap();
            let reference =
                crate::zspace::boundary::training(&a, &b, &w, &v, &probes, -0.75, 0.125).unwrap();
            assert_eq!(fast, reference);
            probes.rotate_left(1);
        }
    }

    #[test]
    fn replay_review_zero_dc_does_not_mask_a_decaying_adjoint() {
        let c = |x| ComplexScalar::new(x, 0.);
        let h = 1. / 256.;
        let mut a = vec![c(0.); 4097];
        a[1..33].fill(c(1.));
        a[33..65].fill(c(-1.));
        let g = MellinLogGrid::new(0., h, a).unwrap();
        let target = vec![c(0.); 4097];
        let mut rates = vec![0.];
        rates.extend((0..4095).map(|k| -4. - k as f32 / 1024.));
        let p = g.plan_mesh(&rates, &[0.]).unwrap();
        let (loss, grad, _) = training_fast(&g.samples, &target, &g.weights, &g.weights, &p)
            .expect("exactly cancelling DC must not force a full replay");
        // P(r) = r (1 - r^32)^2 / (1 - r); DC vanishes but still
        // counts in the denominator of both means.
        let mut energy = 0.;
        let mut last = 0.;
        for &s in &rates[1..] {
            let r = (f64::from(s) / 256.).exp();
            let v = r * (1. - r.powi(32)).powi(2) / (1. - r);
            energy += v * v;
            last += v * (16. * f64::from(s)).exp();
        }
        let q = f64::from(h * h) / rates.len() as f64;
        assert_eq!(loss, (q * energy) as f32);
        assert!(grad[4096].re > 0.);
        assert_eq!(grad[4096], c((q * last) as f32));
    }

    #[test]
    fn replay_review_sparse_column_resolves_a_distant_decay_at_a_tie() {
        let n = 4096;
        let h = 1. / 256.;
        let c = |x| ComplexScalar::new(x, 0.);
        let omega: Vec<_> = (1..=n).map(|k| k as f32 / 65536.).collect();
        let mut b = vec![c(0.); n + 1];
        b[0] = c(0.4);
        for sign in [-1., 1.] {
            let mut a = vec![c(0.); n + 1];
            a[0] = c(1.);
            a[n] = c(sign);
            let g = MellinLogGrid::new(0., h, a).unwrap();
            let p = g.plan_vertical_line(-16., &omega).unwrap();
            let (loss, grad, _) = training_fast(&g.samples, &b, &g.weights, &g.weights, &p)
                .expect("one distant tail should not replay every knot");
            // At column zero the endpoint factors give h^2/2. Every
            // phase at the other endpoint is in (0, 1], so cos is
            // positive. Even e^-256 chooses the side of this midpoint.
            let d = 1. - f64::from(0.4f32);
            let midpoint = d / 131072.;
            let hi = midpoint as f32;
            let lo = f32::from_bits(hi.to_bits() - 1);
            assert_eq!(f64::from(lo) + f64::from(hi), 2. * midpoint);
            assert_eq!(grad[0].re, if sign < 0. { lo } else { hi });
            assert_eq!(grad[0].im, 0.);
            assert_eq!(loss, (d * d / 262144.) as f32);
        }
    }

    #[test]
    fn replay_review_sparse_adjoint_rounds_only_the_ambiguous_knot() {
        let h = 1. / 16.;
        let n = 256;
        let c = |x| ComplexScalar::new(x, 0.);
        let points: Vec<_> = (1..=n)
            .map(|k| ComplexScalar::new(-4., k as f32 / 16.))
            .collect();
        let p = MellinEvalPlan::many(0., h, &points).unwrap();
        let mut b = vec![c(0.); n + 1];
        b[0] = c(0.4);
        for sign in [1., -1.] {
            let mut a = vec![c(0.); n + 1];
            a[0] = c(1.);
            a[n] = c(sign);
            let g = MellinLogGrid::new(0., h, a).unwrap();
            let (_, grad, _) = training_fast(&g.samples, &b, &g.weights, &g.weights, &p)
                .expect("one rounding boundary should not replay every knot");
            // (1 - 0.4f32) h^2 / 2 is an exact halfway case. The real
            // correction has the sign of sign * sum(cos(k)), negative
            // for sign=1. Its magnitude is below a binary64 ulp.
            let (r, i): (f64, f64) = (1..=n)
                .map(|k| k as f64)
                .fold((0., 0.), |(r, i), k| (r + k.cos(), i + k.sin()));
            assert!(r < -1.);
            let upper = ((1. - f64::from(0.4f32)) / 512.) as f32;
            assert_eq!(grad[0].re.to_bits(), upper.to_bits() - u32::from(sign > 0.));
            assert_eq!(
                grad[0].im,
                (f64::from(sign) * i * (-64f64).exp() / (512. * n as f64)) as f32
            );
        }
    }

    #[test]
    fn replay_review_mesh_capacity_is_checked_before_reading_points() {
        assert!(matches!(
            sample_log_uniform(0., 1., usize::MAX, |_| panic!("must not sample")),
            Err(MellinError::InvalidRange)
        ));
        // Check the 32-bit address-space bound without allocating GiBs.
        let limit = u32::MAX as usize;
        let max_samples = (limit - 24) / 88;
        assert!(MellinLogGrid::check_training_size(max_samples, 1, limit).is_ok());
        for (n, points) in [
            (max_samples + 1, 1),
            (50_331_648, 1),
            (usize::MAX, 1),
            (1, usize::MAX),
        ] {
            assert!(matches!(
                MellinLogGrid::check_training_size(n, points, limit),
                Err(MellinError::InvalidRange)
            ));
        }
        assert!(matches!(
            workspace::<ComplexScalar>(usize::MAX),
            Err(MellinError::InvalidRange)
        ));
        assert!(MellinLogGrid::check_grid_len(limit / 20, limit).is_ok());
        assert!(matches!(
            MellinLogGrid::check_grid_len(limit / 20 + 1, limit),
            Err(MellinError::InvalidRange)
        ));
        assert!(matches!(
            MellinLogGrid::from_function(0., 1., usize::MAX / 20 + 1, |_| panic!(
                "must not sample"
            )),
            Err(MellinError::InvalidRange)
        ));
        assert!(MellinEvalPlan::plan_len((1, 1000), limit).is_ok());
        for side in [10000, 11000, 16384] {
            assert!(matches!(
                MellinEvalPlan::plan_len((side, side), limit),
                Err(MellinError::InvalidRange)
            ));
        }
        for dims in [(usize::MAX, 2), (usize::MAX / 16, 1)] {
            let points = std::iter::from_fn(|| panic!("must not read any point"));
            assert!(matches!(
                MellinEvalPlan::from_points(0., 1., dims, points),
                Err(MellinError::InvalidRange)
            ));
        }
        assert_eq!(
            MellinEvalPlan::mesh(0., 1., &[0.], &[]).unwrap().shape(),
            (0, 0)
        );
    }

    #[test]
    fn replay_review_signed_cancellation_at_remote_real_origin() {
        for (start, tilt) in [(1024., 1.), (-1024., -1.), (1e20, 1.)] {
            for sign in [1_f32, -1.] {
                for tail in [1., 4.] {
                    // Neither the edge sign nor a uniform sign settles both.
                    let a = ComplexScalar::new(-sign * tail * 2., sign * 2.);
                    let b = ComplexScalar::new(sign * 2., -sign * tail * 2.);
                    let values = if tilt > 0. { vec![a, b] } else { vec![b, a] };
                    let grid = MellinLogGrid::new(start, 1., values).unwrap();
                    let got = grid.evaluate_stable(ComplexScalar::new(tilt, 0.));
                    let Err(MellinError::NonFiniteOutput { re, im, index, .. }) = got else {
                        panic!("expected overflow: {got:?}");
                    };
                    let direction = if tail == 1. { sign } else { -sign };
                    assert_eq!(
                        (index, re, im),
                        // Real part: sign * (e - tail). Imaginary:
                        // sign * (1 - e * tail), negative for either tail.
                        (0, direction * f32::INFINITY, -sign * f32::INFINITY)
                    );
                }
            }
        }
    }

    #[test]
    fn replay_review_strong_decay_does_not_demote_the_entire_adjoint() {
        let n = 4097;
        let h = 1. / 256.;
        for (start, slope, k) in [(0., -32., 0), (-16., 32., n - 1), (0., -4096., 0)] {
            let z = vec![ComplexScalar::default(); n];
            let mut a = z.clone();
            a[k].re = 2.;
            let grid = MellinLogGrid::new(start, h, a).unwrap();
            let points: Vec<_> = (1..=16)
                .flat_map(|i| {
                    let s = ComplexScalar::new(slope, i as f32 / 16.);
                    [s, s.conj()]
                })
                .collect();
            let plan = MellinEvalPlan::many(start, h, &points).unwrap();
            let (loss, grad, _) =
                training_fast(&grid.samples, &z, &grid.weights, &grid.weights, &plan)
                    .expect("an invisible tail must not force a full precision replay");
            assert_eq!(loss, h * h);
            for (j, value) in grad.into_iter().enumerate() {
                let t = (j as f64 - k as f64) * f64::from(h);
                let angle: f64 = points.iter().map(|p| (f64::from(p.im) * t).cos()).sum();
                let want = (2. * f64::from(h * h * grid.weights[j]))
                    * (f64::from(slope) * t).exp()
                    * angle
                    / points.len() as f64;
                assert_eq!(
                    value,
                    ComplexScalar::new(want as f32, 0.),
                    "slope={slope} j={j}"
                );
            }
        }
    }

    #[test]
    fn replay_review_scaled_decay_keeps_the_finite_sample() {
        for rate in [f32::MIN_POSITIVE, f32::MIN_POSITIVE / 4.] {
            let basis = sample_log_uniform_exp_decay_scaled(89., 1., 2, rate).unwrap();
            for (i, v) in basis.iter().enumerate() {
                let t = 89. + i as f64;
                assert_eq!(v.re, (-f64::from(rate) * t.exp()).exp() as f32);
                assert_eq!(v.im, 0.);
            }
            let g = MellinLogGrid::new(89., 1., basis).unwrap();
            let want: f64 = [89_f64, 90.]
                .map(|t| (t - f64::from(rate) * t.exp()).exp() / 2.)
                .into_iter()
                .sum();
            let actual = g.evaluate(ComplexScalar::new(1., 0.)).unwrap();
            assert!((f64::from(actual.re) / want - 1.).abs() < 2e-7);
        }
    }

    #[test]
    fn replay_review_nonunit_high_frequency_uses_a_bounded_reduction() {
        let h = 1. / 256.;
        let grid = MellinLogGrid::new(0., h, vec![ComplexScalar::new(1., 0.); 4097]).unwrap();
        let points = [0, 1, 7, 103, 128, 512, 650, 2000, 3000, 4095]
            .map(|k| ComplexScalar::new(-1., 800. + k as f32 / 1024.));
        crate::zspace::COLD.with(|c| c.set(0));
        let y = grid.evaluate_many_stable(&points).unwrap();
        for (z, v) in points.into_iter().zip(y) {
            // Sum the trapezoidal geometric series independently of Horner.
            let s = num_complex::Complex64::new(f64::from(z.re), f64::from(z.im));
            let q = (s / 256.).exp();
            let r = ((1. + q) / (1. - q)) * (1. - (s * 16.).exp()) / 512.;
            assert_eq!(v, ComplexScalar::new(r.re as f32, r.im as f32));
        }
        assert!(crate::zspace::COLD.with(|c| c.get()) <= 1);
    }

    #[test]
    fn replay_review_one_sided_frequencies_keep_reflected_radii_fast() {
        let n = 129;
        let h = 1. / 8.;
        let y = vec![ComplexScalar::default(); n];
        let omega: Vec<_> = (1..=64).map(|i| i as f32 / 8.).collect();
        for channel in [ComplexScalar::new(1., 0.), ComplexScalar::new(0., 1.)] {
            let g = MellinLogGrid::new(-8., h, vec![channel; n]).unwrap();
            let p = g.plan_mesh(&[-1., 1.], &omega).unwrap();
            let (loss, grad, _) = training_fast(&g.samples, &y, &g.weights, &g.weights, &p)
                .expect("opposite radii leave the center in the original channel");
            assert!(loss > 0.);
            let center = grad[n / 2] * channel.conj();
            assert_eq!(center.im, 0.);
            assert_ne!(center.re, 0.);
            // Duplicating only a positive tilt breaks the symmetry.
            let p = g.plan_mesh(&[-1., 1., 1.], &omega).unwrap();
            let (_, grad, _) = training_fast(&g.samples, &y, &g.weights, &g.weights, &p).unwrap();
            assert_ne!((grad[n / 2] * channel.conj()).im, 0.);
        }
    }

    #[test]
    fn replay_review_odd_residual_on_a_paired_radial_mesh() {
        let n = 257;
        let h = 1. / 16.;
        for phase in [ComplexScalar::new(1., 0.), ComplexScalar::new(0., 1.)] {
            let mut a = vec![ComplexScalar::default(); n];
            a[0] = phase * -2.;
            a[n - 1] = -a[0];
            let g = MellinLogGrid::new(-8., h, a).unwrap();
            let p = g
                .plan_mesh(&[-1., 0., 1.], &[-1., -0.5, 0., 0.5, 1.])
                .unwrap();
            let zero = vec![ComplexScalar::default(); n];
            let (loss, grad, _) = training_fast(&g.samples, &zero, &g.weights, &g.weights, &p)
                .expect("an exact central zero should not demote the whole mesh");
            assert!(loss > 0.);
            assert_eq!(grad[n / 2], ComplexScalar::default());
            assert!(grad[0] != ComplexScalar::default());
            for i in 0..n {
                assert_eq!(grad[i], -grad[n - 1 - i]);
            }
        }
    }

    #[test]
    fn replay_review_grid_and_sampler_share_the_physical_coordinate() {
        let start = -50_331_640.;
        let step = 16_777_214.;
        // In f32, start + round(3 * step) would be zero instead of two.
        let grid =
            MellinLogGrid::from_function(start, step, 4, |x| ComplexScalar::new(x, 0.)).unwrap();
        assert_eq!(grid.support(), (0., 2_f64.exp() as f32));
        assert_eq!(grid.samples[3].re, grid.support().1);
        let decay = sample_log_uniform_exp_decay(start, step, 4).unwrap();
        assert_eq!(decay[3].re, (-2_f64.exp()).exp() as f32);
    }

    #[test]
    fn replay_review_descent_rounds_only_the_completed_update() {
        let h = 2f32.powi(-64);
        let x = 3. * 2f32.powi(126);
        let p = MellinEvalPlan::many(0., h, &[ComplexScalar::default()]).unwrap();
        let zero = MellinLogGrid::new(0., h, vec![ComplexScalar::default()]).unwrap();
        for v in [ComplexScalar::new(x, 0.), ComplexScalar::new(0., -x)] {
            let mut grid = MellinLogGrid::new(0., h, vec![v]).unwrap();
            let loss = grid.train_step_l2_plan_match_grid(&p, &zero, x).unwrap();
            assert!(loss.is_finite());
            assert_eq!(grid.samples, [v * -0.5]);
            assert_eq!(grid.samples, grid.weighted);
        }
    }

    #[test]
    fn replay_review_impulse_midpoint_is_local_to_its_diagonal() {
        let n = 257;
        let h = 1. / 256.;
        let points: Vec<_> = (1..=64)
            .map(|k| ComplexScalar::new(0., k as f32 / 16.))
            .collect();
        let p = MellinEvalPlan::many(0., h, &points).unwrap();
        for i in [0, n - 1] {
            let mut source = vec![ComplexScalar::default(); n];
            let mut target = source.clone();
            source[i].re = 1.;
            target[i].re = 0.4;
            let grid = MellinLogGrid::new(0., h, source).unwrap();
            let (loss, grad, _) =
                training_fast(&grid.samples, &target, &grid.weights, &grid.weights, &p)
                    .expect("one exact tie must not replay all sample-point pairs");
            let r = 0.5 * (1. - f64::from(target[i].re));
            let exact = r * f64::from(h * h);
            assert_eq!(loss, (exact * r) as f32);
            assert_eq!(grad[i], ComplexScalar::new(exact as f32, 0.));
            // The neighboring coefficient is not diagonal; its phase matters.
            let j = if i == 0 { 1 } else { i - 1 };
            let neighbor = points
                .iter()
                .map(|z| {
                    let t = (i as f64 - j as f64) * f64::from(h) * f64::from(z.im);
                    num_complex::Complex64::new(t.cos(), t.sin())
                })
                .sum::<num_complex::Complex64>()
                * (2. * exact / points.len() as f64);
            assert_eq!(
                grad[j],
                ComplexScalar::new(neighbor.re as f32, neighbor.im as f32)
            );
        }
    }

    #[test]
    fn replay_review_unit_adjoint_separates_phase_radius_and_dc() {
        let c = |x| ComplexScalar::new(x, -x);
        let n = 129;
        let h = 1. / 256.;
        let mut a = vec![c(0.); n];
        let mut b = a.clone();
        let k = 64;
        a[k] = c(1.);
        b[k] = c(0.2);
        let mut w = vec![1.; n];
        let v = vec![1.; n];
        w[k] = 0.5;
        let point = ComplexScalar::new(0.5, 1.);
        let y = 0.5 - f64::from(b[k].re);
        let check = |start, points: &[ComplexScalar], a: &[ComplexScalar]| {
            let plan = MellinEvalPlan::many(start, h, points).unwrap();
            let (loss, grad, _) = centered::training(a, &b, &w, &v, &plan)
                .expect("exact terms must not demote the other samples");
            let r = ((f64::from(start) + 0.25) * 2. * f64::from(points[0].re)).exp();
            let d = y * r * f64::from(h * h);
            assert_eq!(loss, (2. * y * d) as f32);
            assert_eq!(grad[k], c(d as f32));
            grad
        };
        // At t = 0 the impulse diagonal is independent of every probe.
        check(-0.25, &[point, ComplexScalar::new(-1., 0.)], &a);
        // Shifting a tilted impulse must keep the exponential factor.
        check(0., &[point], &a);
        // At s = 0 all coefficients share the same exact sum. Equal and
        // opposite large terms must not destroy the bit that decides the tie.
        a[0] = c(f32::MAX);
        a[n - 1] = -a[0];
        let grad = check(0., &[c(0.); 65], &a);
        for (i, &weight) in w.iter().enumerate() {
            assert_eq!(grad[i], c((2. * y * f64::from(h * h * weight)) as f32));
        }
    }

    #[test]
    fn replay_review_central_cancellation_requires_exact_reflection() {
        let c = |x| ComplexScalar::new(x, 0.);
        let center = |offset: f32, radii: &[f32], tail: f32| {
            let g = MellinLogGrid::new(offset - 2., 1., vec![c(-2.), c(0.), c(0.), c(0.), c(2.)])
                .unwrap();
            let p = g.plan_mesh(radii, &[0.]).unwrap();
            let mut target = vec![c(0.); 5];
            target[0] = c(-2. * tail);
            let (_, grad, _) =
                centered::training(&g.samples, &target, &g.weights, &g.weights, &p).unwrap();
            grad[2]
        };
        let r = [-0.5, 0., 0.5];
        let sh = 1_f64.sinh();
        assert_eq!(center(0., &r, 0.), c(0.));
        assert_eq!(center(0., &[-0.5, 0., 0.5, 0.5], 0.), c(sh as f32));
        assert_eq!(
            center(0.125, &r, 0.),
            c((8. * 0.125_f64.sinh() * sh / 3.) as f32)
        );
        // The asymmetry lives only in the low limb of the left sample.
        let tail = 2f32.powi(-55);
        let want = 2. * f64::from(tail) * (1. + 2. * 1_f64.cosh()) / 3.;
        assert_eq!(center(0., &r, tail), c(want as f32));
    }

    #[test]
    fn replay_review_centered_radial_sweep_checks_the_actual_endpoints() {
        let c = ComplexScalar::new;
        let h = 1. / 256.;
        let g = MellinLogGrid::new(-8., h, vec![c(1., 0.); 4097]).unwrap();
        let narrow = |z: num_complex::Complex64| c(z.re as f32, z.im as f32);
        crate::zspace::COLD.with(|n| n.set(0));
        for r in [-10.25, 10.25] {
            for k in [1, 257, 2048, 4096] {
                let s = c(r, k as f32 / 4096.);
                let z = num_complex::Complex64::new(f64::from(s.re), f64::from(s.im));
                let x = z * 8.;
                let step = f64::from(h);
                let b = z * (step / 2.);
                // The exact trapezoidal sum is h sinh(8s) coth(hs/2).
                let value = x.sinh() / b.tanh() * step;
                let slope = (x.cosh() * 8. / b.tanh()
                    - x.sinh() * (step / 2.) / (b.sinh() * b.sinh()))
                    * step;
                assert_eq!(
                    g.evaluate_with_derivative_stable(s).unwrap(),
                    (narrow(value), narrow(slope)),
                );
            }
        }
        let cold = crate::zspace::COLD.with(|n| n.get());
        assert!(cold < 2, "{cold}/8 unnecessary wide evaluations");
    }

    #[test]
    fn replay_review_tiny_radial_tick_keeps_a_well_conditioned_grid_fast() {
        let h = 1. / 256.;
        let n = 4096;
        let grid = MellinLogGrid::new(0., h, vec![ComplexScalar::new(1., 0.); n + 1]).unwrap();
        let points = [0, 1, 7, 128, 4095]
            .map(|k| ComplexScalar::new(2f32.powi(-16), k as f32 * 2f32.powi(-20)));
        crate::zspace::COLD.with(|c| c.set(0));
        let y = grid.evaluate_many_stable(&points).unwrap();
        let cold = crate::zspace::COLD.with(|c| c.get());
        for (z, v) in points.into_iter().zip(y) {
            let mut r = num_complex::Complex64::default();
            let s = num_complex::Complex64::new(f64::from(z.re), f64::from(z.im));
            for (j, weight) in grid.weights.iter().enumerate() {
                let t = j as f64 * f64::from(h);
                r += (s * t).exp() * f64::from(weight * h);
            }
            assert_eq!(v, ComplexScalar::new(r.re as f32, r.im as f32));
        }
        assert_eq!(cold, 0);
    }

    #[test]
    fn replay_damped_close_training_stays_on_native_precision() {
        let c = |x| ComplexScalar::new(x, 0.);
        let h = 1. / 256.;
        let n = 4096;
        let points: Vec<_> = (0..n).map(|k| c(1. + k as f32 / n as f32)).collect();
        let delta = 2f32.powi(-14);
        let b = vec![c(1. - delta); n + 1];
        let g = MellinLogGrid::new(-8., h, vec![c(1.); n + 1]).unwrap();
        let p = MellinEvalPlan::many(-8., h, &points).unwrap();
        let (loss, grad, _) = training_fast(&g.samples, &b, &g.weights, &g.weights, &p)
            .expect("exact positive residuals need no arbitrary precision");
        // Closed form of the positive, trapezoid-weighted geometric series.
        let mut reference = 0.;
        let mut ends = [0.; 3];
        for s in &points {
            let r = f64::from(s.re);
            let d = r * f64::from(h);
            let y = 2. * (8. * r).sinh() * (1. / d.exp_m1() + 0.5) * f64::from(h * delta);
            reference += y * y;
            for (out, k) in ends.iter_mut().zip([0, n / 2, n]) {
                *out += 2.
                    * y
                    * (r * (k as f64 * f64::from(h) - 8.)).exp()
                    * f64::from(g.weights[k] * h);
            }
        }
        assert_eq!(loss, (reference / n as f64) as f32);
        for (total, k) in ends.into_iter().zip([0, n / 2, n]) {
            assert_eq!(grad[k], c((total / n as f64) as f32));
        }
    }

    #[test]
    fn replay_damped_conjugates_keep_structural_zeros_and_multiplicity() {
        let h = 1. / 256.;
        let n = 513;
        let z = ComplexScalar::default();
        let mut a = vec![z; n];
        let y = a.clone();
        let c = ComplexScalar::new(1.5, 1.25);
        let w = vec![1.; n];
        for v in [ComplexScalar::new(1., 0.), ComplexScalar::new(0., 1.)] {
            a[13] = v;
            for points in [&[c, c.conj()][..], &[c, c.conj(), c]] {
                let p = MellinEvalPlan::many(-1., h, points).unwrap();
                let (loss, grad, _) = training_fast(&a, &y, &w, &w, &p).unwrap();
                let time = 13. * f64::from(h) - 1.;
                let expected = (3. * time).exp() * f64::from(h * h);
                assert_eq!(loss, expected as f32);
                for (j, &d) in grad.iter().enumerate() {
                    let dt = (13. - j as f64) * f64::from(h);
                    let mag = 2. * expected * (-1.5 * dt).exp();
                    let im = if points.len() == 2 {
                        0.
                    } else {
                        mag * (1.25 * dt).sin() / 3.
                    };
                    let value = ComplexScalar::new((mag * (1.25 * dt).cos()) as f32, im as f32);
                    assert_eq!(d, value * v);
                }
            }
        }
    }

    #[test]
    fn replay_cold_sparse_signal_has_an_exact_self_projection() {
        let h = 1. / 256.;
        let mut a = vec![ComplexScalar::default(); 4097];
        let b = a.clone();
        a[1].re = 1.;
        let g = MellinLogGrid::new(-8., h, a).unwrap();
        let s: Vec<_> = (0..4096)
            .map(|k| ComplexScalar::new(0., 513. + k as f32 / 16.))
            .collect();
        let plan = MellinEvalPlan::many(-8., h, &s).unwrap();
        let (loss, gradient, _) =
            training_fast(&g.samples, &b, &g.weights, &g.weights, &plan).unwrap();
        assert_eq!(loss, h * h);
        assert_eq!(gradient[1], ComplexScalar::new(2. * h * h, 0.));
    }

    #[test]
    fn replay_cold_conjugate_reduction_preserves_independent_exponents() {
        let c = |x| ComplexScalar::new(x, 0.);
        let h = 2f32.powi(64);
        let other = MellinLogGrid::new(0., h, vec![c(2f32.powi(-24)), c(0.), c(0.)]).unwrap();
        let s = ComplexScalar::new(-65536. / h, 1. / h);
        let dc = ComplexScalar::new(s.re, 0.);
        // 1 + 2*cos(2) is positive, not the sum of three signs.
        for points in [[dc, s, s.conj()], [s, dc, s.conj()], [s.conj(), s, dc]] {
            let plan = MellinEvalPlan::many(0., h, &points).unwrap();
            let calc = |last| {
                let g = MellinLogGrid::new(0., h, vec![c(2.), ComplexScalar::new(0., 1.), c(last)])
                    .unwrap();
                g.l2_loss_grad_plan_match_grid(&plan, &other)
            };
            // The first remote tick is imaginary after summing the pair;
            // the sign at the real overflow midpoint is set by the second.
            let (loss, grad) = calc(-2.).unwrap();
            assert_eq!(loss, Scalar::MAX);
            assert_eq!(grad[0], c(Scalar::MAX));
            assert_non_finite_output(calc(2.), "Mellin training gradient", 0);
        }
    }

    #[test]
    fn replay_cold_conjugate_ticks_preserve_the_second_real_correction() {
        let c = |x| ComplexScalar::new(x, 0.);
        let h = 2f32.powi(64);
        let other = MellinLogGrid::new(0., h, vec![c(2f32.powi(-24)), c(0.), c(0.)]).unwrap();
        let s = ComplexScalar::new(-65536. / h, 1. / (256. * h));
        for points in [[s, s.conj()], [s.conj(), s]] {
            let plan = MellinEvalPlan::many(0., h, &points).unwrap();
            let calc = |last| {
                let g = MellinLogGrid::new(0., h, vec![c(2.), ComplexScalar::new(0., 1.), c(last)])
                    .unwrap();
                g.l2_loss_grad_plan_match_grid(&plan, &other)
            };
            // The first remote tick is imaginary after summing the pair;
            // the sign at the real overflow midpoint is set by the second.
            let (loss, grad) = calc(-2.).unwrap();
            assert_eq!(loss, Scalar::MAX);
            assert_eq!(grad[0], c(Scalar::MAX));
            assert_non_finite_output(calc(2.), "Mellin training gradient", 0);
        }
    }

    #[test]
    fn replay_cold_prefactor_phase_can_survive_a_rounded_zero() {
        let s = ComplexScalar::new(-87., 3. * std::f32::consts::PI);
        let plan = MellinEvalPlan::many(1., 1., &[s]).unwrap();
        let a = [ComplexScalar::new(2f32.powi(125), 0.)];
        let reference = plan.evaluate(&a).unwrap();
        assert!(reference[0].im.abs() > 1e-8);
        let v = plan.apply_prefactors(a.to_vec(), &a).unwrap();
        assert_eq!(v, reference);
        let (both, slope) = plan
            .apply_prefactors_with_derivative(a.to_vec(), vec![ComplexScalar::default()], &a)
            .unwrap();
        assert_eq!(both, reference);
        assert_eq!(slope, reference);
    }

    #[test]
    fn replay_cold_centered_fourier_training_preserves_conjugate_pairs() {
        let h = 1. / 256.;
        let c = |x| ComplexScalar::new(x, 0.);
        let n = 4096;
        let g = MellinLogGrid::new(-8., h, vec![c(1.); n + 1]).unwrap();
        let a = vec![c(0.); n + 1];
        let s: Vec<_> = (0..n / 2)
            .flat_map(|j| {
                let u = ComplexScalar::new(0., 513. + j as f32 / 16.);
                [u, u.conj()]
            })
            .collect();
        let p = MellinEvalPlan::many(-8., h, &s).unwrap();
        // Exercise the real workload without allowing 16 million cold pairs.
        let (loss, grad, _) = training_fast(&g.samples, &a, &g.weights, &g.weights, &p).unwrap();
        let e: Vec<_> = s
            .iter()
            .map(|z| {
                let x = f64::from(z.im) / 512.;
                (4096. * x).sin() / x.tan() / 256.
            })
            .collect();
        assert_eq!(
            loss,
            (e.iter().map(|x| x * x).sum::<f64>() / n as f64) as f32
        );
        for k in [0, 1, n / 4, n / 2, n - 1, n] {
            let time = (k as f64 - 2048.) / 256.;
            let mut z = num_complex::Complex64::default();
            for (&err, point) in e.iter().zip(&s) {
                let (sin, cos) = (-f64::from(point.im) * time).sin_cos();
                z += num_complex::Complex64::new(cos, sin) * err;
            }
            z *= 2. * f64::from(g.weights[k]) / (n as f64 * 256.);
            assert_eq!(grad[k], ComplexScalar::new(z.re as f32, z.im as f32));
        }
    }

    #[test]
    fn centered_adjoint_matches_fixed_point_on_both_axes() {
        for n in [7, 8] {
            let start = -((n - 1) as f32) / 8.;
            let h = 0.25;
            for sign in [1., -1.] {
                let mut a = vec![ComplexScalar::default(); n];
                let mut b = a.clone();
                let mut weights = vec![1.; n];
                let other = weights.clone();
                for k in n / 2..n {
                    let j = n - k - 1;
                    let x = k as f32 + 0.25;
                    let v = ComplexScalar::new(
                        if k == j && sign < 0. { 0. } else { x },
                        if k == j && sign > 0. { 0. } else { -0.5 * x },
                    );
                    a[k] = v;
                    b[k] = v * 0.125;
                    if j != k {
                        weights[j] = 0.5;
                        a[j] = v.conj() * (sign * 2.);
                        b[j] = b[k].conj() * sign;
                    }
                }
                let s = [-127., 0.25, 2.].map(|f| ComplexScalar::new(0., f));
                let p = MellinEvalPlan::many(start, h, &s).unwrap();
                let expected =
                    crate::zspace::boundary::training(&a, &b, &weights, &other, &s, start, h)
                        .unwrap();
                assert_eq!(
                    centered::training(&a, &b, &weights, &other, &p).unwrap(),
                    expected
                );
                a[0].re += 0.125;
                for points in [s, [-2., 0., 2.].map(|f| ComplexScalar::new(0., f))] {
                    let p = MellinEvalPlan::many(start + 3., h, &points).unwrap();
                    let expected = crate::zspace::boundary::training(
                        &a,
                        &b,
                        &weights,
                        &other,
                        &points,
                        start + 3.,
                        h,
                    )
                    .unwrap();
                    assert_eq!(
                        centered::training(&a, &b, &weights, &other, &p).unwrap(),
                        expected
                    );
                }
            }
        }
    }

    #[test]
    fn replay_observable_raw_endpoints_do_not_round_before_scaling() {
        let c = |x| ComplexScalar::new(x, 0.);
        for (start, s, index) in [(-64., -2., 0), (63., 2., 1)] {
            let mut raw = vec![c(0.); 2];
            raw[index] = ComplexScalar::new(Scalar::from_bits(1), -Scalar::from_bits(3));
            let g = MellinLogGrid::new(start, 1., raw.clone()).unwrap();
            let x = 2f64.powi(-150) * 128f64.exp();
            let value = |a: f64| ComplexScalar::new(a as Scalar, (-3. * a) as Scalar);
            let want = (value(x), value(x * f64::from(start + index as Scalar)));
            assert_eq!(g.evaluate(c(s)).unwrap(), want.0);
            assert_eq!(g.evaluate_stable(c(s)).unwrap(), want.0);
            assert_eq!(g.evaluate_with_derivative(c(s)).unwrap(), want);
            assert_eq!(g.evaluate_with_derivative_stable(c(s)).unwrap(), want);
            assert_eq!(g.evaluate_many(&[c(s)]).unwrap(), [want.0]);
            assert_eq!(
                g.evaluate_many_with_derivative_stable(&[c(s)]).unwrap(),
                (vec![want.0], vec![want.1])
            );
            assert_eq!(
                mellin_transform_log_samples(start, 1., &raw, c(s)).unwrap(),
                want.0
            );
            assert_eq!(
                crate::zspace::mellin_transform_via_z(start, 1., &raw, c(s)).unwrap(),
                want.0
            );
            assert_eq!(
                crate::zspace::mellin_transform_via_z_with_derivative(start, 1., &raw, c(s))
                    .unwrap(),
                want
            );
            // An explicitly rounded series is a different input.
            assert_eq!(g.evaluate_with_series(c(s), &g.weighted).unwrap().re, 0.);
        }
    }

    #[test]
    fn replay_cold_independent_gradient_lanes_at_a_rounding_tie() {
        let c = |x| ComplexScalar::new(x, 0.);
        let h = 2f32.powi(64);
        let other = MellinLogGrid::new(0., h, vec![c(2f32.powi(-24)), c(0.), c(0.)]).unwrap();
        let plan = MellinEvalPlan::many(0., h, &[c(-2048. / h)]).unwrap();
        for sign in [-1., 1.] {
            let g = MellinLogGrid::new(0., h, vec![c(2.), ComplexScalar::new(0., sign), c(-2.)])
                .unwrap();
            let (loss, grad) = g.l2_loss_grad_plan_match_grid(&plan, &other).unwrap();
            // The real correction -exp(-4096) is smaller than the imaginary
            // one but decides on which side of the midpoint the gradient lies.
            assert_eq!(loss, Scalar::MAX);
            assert_eq!(grad[0], c(Scalar::MAX));
        }
    }

    #[test]
    fn replay_cold_error_index_includes_both_parts_of_the_residual() {
        let c = |x| ComplexScalar::new(x, 0.);
        let mut a = vec![c(0.); 16];
        a[0] = c(2.);
        a[14] = c(2f32.powi(124));
        a[15] = c(2.);
        let g = MellinLogGrid::new(-15., 1., a).unwrap();
        let t = MellinLogGrid::new(-15., 1., vec![c(0.); 16]).unwrap();
        for (points, i) in [([80., 40.], 1), ([40., 80.], 0)] {
            let plan = MellinEvalPlan::many(-15., 1., &points.map(c)).unwrap();
            assert_non_finite_scalar_output(
                g.l2_loss_grad_plan_match_grid(&plan, &t),
                "Mellin training squared error",
                i,
            );
        }
    }

    #[test]
    fn replay_cold_fourier_complex_signal_stays_on_the_fast_path() {
        let h = 1. / 256.;
        let c = |x| ComplexScalar::new(x, 0.);
        let n = 4096;
        let g = MellinLogGrid::new(-8., h, vec![ComplexScalar::new(1., 1.); n + 1]).unwrap();
        let a = vec![c(0.); n + 1];
        let s: Vec<_> = (0..n)
            .map(|j| ComplexScalar::new(0., 513. + j as f32 / 16.))
            .collect();
        let p = MellinEvalPlan::many(-8., h, &s).unwrap();
        // Exercise the real workload without allowing 16 million cold pairs.
        let (loss, grad, _) = training_fast(&g.samples, &a, &g.weights, &g.weights, &p).unwrap();
        let e: Vec<_> = s
            .iter()
            .map(|z| {
                let x = f64::from(z.im) / 512.;
                (4096. * x).sin() / x.tan() / 256.
            })
            .collect();
        assert_eq!(
            loss,
            (e.iter().map(|x| 2. * x * x).sum::<f64>() / n as f64) as f32
        );
        for k in [0, 1, n / 4, n / 2, n - 1, n] {
            let time = (k as f64 - 2048.) / 256.;
            let mut z = num_complex::Complex64::default();
            for (&err, point) in e.iter().zip(&s) {
                let (sin, cos) = (-f64::from(point.im) * time).sin_cos();
                z += num_complex::Complex64::new(cos - sin, cos + sin) * err;
            }
            z *= 2. * f64::from(g.weights[k]) / (n as f64 * 256.);
            assert_eq!(grad[k], ComplexScalar::new(z.re as f32, z.im as f32));
        }
    }

    #[test]
    fn replay_cold_centered_fourier_training_stays_on_the_fast_path() {
        let h = 1. / 256.;
        let c = |x| ComplexScalar::new(x, 0.);
        let n = 4096;
        let g = MellinLogGrid::new(-8., h, vec![c(1.); n + 1]).unwrap();
        let a = vec![c(0.); n + 1];
        let s: Vec<_> = (0..n)
            .map(|j| ComplexScalar::new(0., 513. + j as f32 / 16.))
            .collect();
        let p = MellinEvalPlan::many(-8., h, &s).unwrap();
        // Exercise the real workload without allowing 16 million cold pairs.
        let (loss, grad, _) = training_fast(&g.samples, &a, &g.weights, &g.weights, &p).unwrap();
        let e: Vec<_> = s
            .iter()
            .map(|z| {
                let x = f64::from(z.im) / 512.;
                (4096. * x).sin() / x.tan() / 256.
            })
            .collect();
        assert_eq!(
            loss,
            (e.iter().map(|x| x * x).sum::<f64>() / n as f64) as f32
        );
        for k in [0, 1, n / 4, n / 2, n - 1, n] {
            let time = (k as f64 - 2048.) / 256.;
            let mut z = num_complex::Complex64::default();
            for (&err, point) in e.iter().zip(&s) {
                let (sin, cos) = (-f64::from(point.im) * time).sin_cos();
                z += num_complex::Complex64::new(cos, sin) * err;
            }
            z *= 2. * f64::from(g.weights[k]) / (n as f64 * 256.);
            assert_eq!(grad[k], ComplexScalar::new(z.re as f32, z.im as f32));
        }
    }

    #[test]
    fn replay_cold_gradient_tracks_two_ticks_of_decay() {
        let c = |x| ComplexScalar::new(x, 0.);
        let h = 2f32.powi(64);
        let g = MellinLogGrid::new(0., h, vec![c(2.), c(0.), ComplexScalar::new(0., 2.)]).unwrap();
        let other = MellinLogGrid::new(0., h, vec![c(2f32.powi(-24)), c(0.), c(0.)]).unwrap();
        let x = ComplexScalar::new(-520. / h, 1. / (64. * h));
        let y = ComplexScalar::new(-600. / h, -0.5 / h);
        for s in [[x, y], [y, x]] {
            let plan = MellinEvalPlan::many(0., h, &s).unwrap();
            // The correction at the midpoint has sign
            // -exp(-1040)*sin(1/32) + exp(-1200)*sin(1) < 0.
            let (loss, grad) = g.l2_loss_grad_plan_match_grid(&plan, &other).unwrap();
            assert_eq!(loss, Scalar::MAX);
            assert_eq!(grad[0], c(Scalar::MAX));
        }
    }

    #[test]
    fn replay_review_independent_edges_still_share_a_loss_index() {
        let c = ComplexScalar::new;
        let a = 1.5 * 2f32.powi(64);
        let g = MellinLogGrid::new(0., 1., vec![c(a, 0.), c(0., a)]).unwrap();
        let zero = MellinLogGrid::new(0., 1., vec![c(0., 0.); 2]).unwrap();
        // Both components at 1/16 fit when squared separately. Together
        // they overflow, earlier than the unambiguous rejection at 1024.
        for (points, index) in [([-4., 0.0625, 1024.], 1), ([0.0625, -4., 1024.], 0)] {
            let plan = MellinEvalPlan::many(0., 1., &points.map(|s| c(s, 0.))).unwrap();
            assert_non_finite_scalar_output(
                g.l2_loss_grad_plan_match_grid(&plan, &zero),
                "Mellin training squared error",
                index,
            );
        }
    }

    #[test]
    fn replay_cold_overflow_points_keep_the_input_index() {
        let c = |x| ComplexScalar::new(x, 0.);
        let g = MellinLogGrid::new(10000., 1., vec![c(2.), c(-2.)]).unwrap();
        let t = MellinLogGrid::new(10000., 1., vec![c(0.); 2]).unwrap();
        for (points, i) in [([0., 1.], 1), ([0.006, 1.], 0), ([1., 0.], 0)] {
            let plan = MellinEvalPlan::many(10000., 1., &points.map(c)).unwrap();
            assert_non_finite_scalar_output(
                g.l2_loss_grad_plan_match_grid(&plan, &t),
                "Mellin training squared error",
                i,
            );
        }
    }

    #[test]
    fn replay_cold_fourier_zero_padding_preserves_the_fast_path() {
        let h = 1. / 256.;
        for c in [ComplexScalar::new(1., 0.), ComplexScalar::new(0., 1.)] {
            let g = MellinLogGrid::new(-8., h, vec![c; 4097]).unwrap();
            let mut a = vec![c; 4099];
            a[0] = ComplexScalar::default();
            a[1] *= 0.5;
            a[4097] *= 0.5;
            a[4098] = ComplexScalar::default();
            let padded = MellinLogGrid::new(-2049. * h, h, a).unwrap();
            let s = ComplexScalar::new(0., 513.);
            let expected = g.evaluate_with_derivative_stable(s).unwrap();
            crate::zspace::COLD.with(|v| v.set(0));
            assert_eq!(padded.evaluate_with_derivative_stable(s).unwrap(), expected);
            assert_eq!(crate::zspace::COLD.with(|v| v.get()), 0);
        }
    }

    #[test]
    fn replay_cold_gradient_retains_relative_tick_order() {
        let c = |x| ComplexScalar::new(x, 0.);
        let h = 2f32.powi(64);
        let g = MellinLogGrid::new(0., h, vec![c(2.), ComplexScalar::new(0., 2.)]).unwrap();
        let other = MellinLogGrid::new(0., h, vec![c(2f32.powi(-24)), c(0.)]).unwrap();
        for a in [2048., 65536.] {
            let x = ComplexScalar::new(-a / h, 1. / (64. * h));
            let y = ComplexScalar::new(-2. * a / h, -1. / h);
            for s in [[x, y], [y, x]] {
                let plan = MellinEvalPlan::many(0., h, &s).unwrap();
                // Both reals are at the overflow midpoint before the
                // correction -e^-a sin(1/64) + e^(-2a) sin(1).
                let (loss, grad) = g.l2_loss_grad_plan_match_grid(&plan, &other).unwrap();
                assert_eq!(loss, Scalar::MAX);
                assert_eq!(grad[0], c(Scalar::MAX));
            }
        }
    }

    #[test]
    fn replay_cold_loss_uses_the_pre_cancellation_bound() {
        let c = |x| ComplexScalar::new(x, 0.);
        let (a, b, u) = (2f32.powi(-60), 2f32.powi(-75), 2f32.powi(-112));
        let sample = [2. * a, b, -0.75 * u, -a, 1.75 * u].map(c);
        let g = MellinLogGrid::new(0., 1., sample.to_vec()).unwrap();
        let t = MellinLogGrid::new(0., 1., vec![c(0.); 5]).unwrap();
        let p = MellinEvalPlan::many(0., 1., &[c(0.)]).unwrap();
        let (loss, _) = g.l2_loss_grad_plan_match_grid(&p, &t).unwrap();
        // Residual b+u/8. Its square is just above half a subnormal.
        assert_eq!(loss.to_bits(), 1);
    }

    #[test]
    fn replay_cold_unit_tick_partial_sums_must_fit_the_shader() {
        let c = |x| ComplexScalar::new(x, 0.);
        let p = MellinEvalPlan::many(0., 1., &[c(0.)]).unwrap();
        let mut a = vec![c(1.); 128];
        a[127] = c(2f32.powi(24));
        let (v, d) = device_pair(&p, &a);
        assert_eq!(v, c(16777216.));
        let direct = p.evaluate(&a).unwrap();
        assert_eq!(direct, [c(16777344.)]);
        let both = p
            .apply_prefactors_with_derivative(vec![v], vec![d], &a)
            .unwrap();
        assert_eq!(both.0, direct);
    }

    #[test]
    fn replay_cold_centered_fourier_has_structural_zero_lanes() {
        let c = |x| ComplexScalar::new(x, 0.);
        let g = MellinLogGrid::new(-8., 1. / 256., vec![c(1.); 4097]).unwrap();
        crate::zspace::COLD.with(|v| v.set(0));
        for j in [0, 127, 4095] {
            let s = ComplexScalar::new(0., 513. + j as Scalar / 16.);
            let (v, d) = g.evaluate_with_derivative_stable(s).unwrap();
            let x = f64::from(s.im) / 512.;
            let a = (4096. * x).sin() / x.tan() / 256.;
            let b = ((4096. * x).sin() / x.sin().powi(2) - 4096. * (4096. * x).cos() / x.tan())
                / (256. * 512.);
            assert_eq!(v, c(a as Scalar));
            assert_eq!(d, ComplexScalar::new(0., b as Scalar));
        }
        assert_eq!(crate::zspace::COLD.with(|v| v.get()), 0);
    }

    #[test]
    fn replay_cold_loss_is_finite_when_only_the_gradient_overflows() {
        let c = |x| ComplexScalar::new(x, 0.);
        let g = MellinLogGrid::new(0., 1., vec![c(2.), c(0.)]).unwrap();
        let t = MellinLogGrid::new(0., 1., vec![c(0.); 2]).unwrap();
        let p = MellinEvalPlan::many(0., 1., &[c(10000.)]).unwrap();
        assert_non_finite_output(
            g.l2_loss_grad_plan_match_grid(&p, &t),
            "Mellin training gradient",
            1,
        );
    }

    #[test]
    fn replay_observable_raw_endpoint_overflow_has_the_plan_index() {
        let c = |x| ComplexScalar::new(x, 0.);
        let g = MellinLogGrid::new(-64., 1., vec![c(Scalar::from_bits(1)), c(0.)]).unwrap();
        assert_non_finite_output(g.evaluate_many_stable(&[c(-2.), c(-4.)]), "Mellin value", 1);
    }

    #[test]
    fn replay_observable_training_reuses_raw_endpoints() {
        let c = |x| ComplexScalar::new(x, 0.);
        let g = MellinLogGrid::new(-64., 1., vec![c(Scalar::from_bits(1)), c(0.)]).unwrap();
        let other = MellinLogGrid::new(-64., 1., vec![c(0.); 2]).unwrap();
        let p = MellinEvalPlan::many(-64., 1., &[c(-1.)]).unwrap();
        let e = 2f64.powi(-150) * 64f64.exp();
        let (loss, grad) = g.l2_loss_grad_plan_match_grid(&p, &other).unwrap();
        assert_eq!(loss, (e * e) as Scalar);
        assert_eq!(
            grad,
            [
                c((e * 64f64.exp()) as Scalar),
                c((e * 63f64.exp()) as Scalar)
            ]
        );
        let (same, reverse) = other.l2_loss_grad_plan_match_grid(&p, &g).unwrap();
        assert_eq!(same, loss);
        assert_eq!(reverse, grad.iter().map(|&x| -x).collect::<Vec<_>>());
    }

    #[test]
    fn replay_observable_remote_rotation_retains_small_lane() {
        let c = |x| ComplexScalar::new(x, 0.);
        let raw = vec![c(1082401. * 2f32.powi(104)), ComplexScalar::new(0., 2.)];
        let g = MellinLogGrid::new(0., 31., raw).unwrap();
        for phase in [2f32.powi(-80), Scalar::from_bits(1)] {
            let s = ComplexScalar::new(-1024., phase);
            assert_eq!(g.evaluate_stable(s).unwrap(), c(Scalar::MAX));
            assert_non_finite_output(g.evaluate_stable(s.conj()), "Mellin value", 0);
        }
    }

    #[test]
    fn replay_observable_gradient_orders_vanished_exponentials() {
        let c = |x| ComplexScalar::new(x, 0.);
        let h = 2f32.powi(65);
        let grid = MellinLogGrid::new(h, h, vec![c(-2f32.powi(-25)), c(1.)]).unwrap();
        let target = MellinLogGrid::new(h, h, vec![c(0.); 2]).unwrap();
        for a in [1024., 65536.] {
            let x = ComplexScalar::new(-a / h, 1. / h);
            let y = ComplexScalar::new(-2. * a / h, 3. / h);
            for points in [[c(0.), c(0.), x, y], [y, x, c(0.), c(0.)]] {
                let plan = MellinEvalPlan::many(h, h, &points).unwrap();
                let (loss, grad) = grid.l2_loss_grad_plan_match_grid(&plan, &target).unwrap();
                assert!(loss.is_finite());
                assert_eq!(grad, [c(Scalar::MAX); 2]);
            }
        }
    }

    #[test]
    fn replay_observable_high_order_zero_absorbs_a_large_exponent() {
        let c = |x| ComplexScalar::new(x, 0.);
        // Product of (1 - z^j)^5. All coefficients are exact binary32 integers.
        let mut a = vec![1i64];
        for j in 1..=10 {
            for _ in 0..5 {
                let n = a.len();
                a.resize(n + j, 0);
                for i in (0..n).rev() {
                    a[i + j] -= a[i];
                }
            }
        }
        let coeffs: Vec<_> = a
            .into_iter()
            .map(|n| {
                assert!(n.abs() < (1 << 24));
                c(n as Scalar)
            })
            .collect();
        let start = 2f32.powi(127);
        let step = 2f32.powi(-123);
        let s = 8193. / start;
        let p = MellinEvalPlan::many(start, step, &[c(s)]).unwrap();
        // expm1(j*s*step) = j*s*step to better than 220 relative bits.
        let x = f64::from(s) * f64::from(step);
        let log_m = f64::from(step).ln() + 8193. + 50. * x.ln() + 5. * 3628800f64.ln();
        let v = log_m.exp();
        let d = v * (f64::from(start) + 50. / f64::from(s));
        assert!(v > 0. && (d as Scalar).is_finite());
        assert_eq!(
            p.evaluate_with_derivative_stable(&coeffs).unwrap(),
            (vec![c(v as Scalar)], vec![c(d as Scalar)])
        );
    }

    #[test]
    fn replay_observable_subnormal_device_outputs_avoid_double_rounding() {
        let c = |x| ComplexScalar::new(x, 0.);
        let g = MellinLogGrid::new(
            1.,
            Scalar::MIN_POSITIVE,
            vec![c(2f32.powi(-22)), c(2f32.powi(-23) - 2f32.powi(-47))],
        )
        .unwrap();
        let p = MellinEvalPlan::many(1., Scalar::MIN_POSITIVE, &[c(0.)]).unwrap();
        let (v, d) = device_pair(&p, &g.weighted);
        let u = c(Scalar::from_bits(1));
        assert_eq!(
            p.evaluate_with_derivative_stable(&g.weighted).unwrap(),
            (vec![u], vec![u])
        );
        assert_eq!(
            p.apply_prefactors_with_derivative(vec![v], vec![d], &g.weighted)
                .unwrap(),
            (vec![u], vec![u])
        );
        assert_eq!(p.apply_prefactors(vec![v], &g.weighted).unwrap(), [u]);
    }

    #[test]
    fn replay_observable_high_frequency_alone_does_not_force_bigints() {
        let points: Vec<_> = (0..4096)
            .map(|i| ComplexScalar::new(0., 513. + i as Scalar / 16.))
            .collect();
        let p = MellinEvalPlan::many(-8., 1. / 256., &points).unwrap();
        for (i, &s) in points.iter().enumerate() {
            assert!(!crate::zspace::needs_physical(
                p.prefactors[i],
                p.z_points[i],
                s,
                p.log_start,
                p.log_step
            ));
        }
        let g = MellinLogGrid::new(-8., 1. / 256., vec![ComplexScalar::new(1., 0.); 4096]).unwrap();
        let mut count = 0;
        crate::zspace::COLD.with(|v| v.set(0));
        for &s in points.iter().step_by(127) {
            let x = f64::from(s.im) / 512.;
            let a = (4095. * x).sin() * x.cos() / x.sin() / 256.;
            let want = ComplexScalar::new((a * x.cos()) as Scalar, (-a * x.sin()) as Scalar);
            assert_eq!(g.evaluate_stable(s).unwrap(), want);
            count += 1;
        }
        let cold = crate::zspace::COLD.with(|v| v.get());
        assert!(cold < count / 4, "{cold}/{count} went to the wide lattice");
    }

    #[test]
    fn replay_mellin_real_tail_survives_an_imaginary_neighbor() {
        let c = |x| ComplexScalar::new(x, 0.);
        let large = 1082401. * 2f32.powi(104);
        for sign in [-1., 1.] {
            let a = vec![c(sign * large), ComplexScalar::new(0., 1.), c(-2. * sign)];
            let grid = MellinLogGrid::new(0., 31., a).unwrap();
            assert_eq!(
                grid.evaluate_stable(c(-1024.)).unwrap(),
                c(sign * Scalar::MAX)
            );
        }
    }

    #[test]
    fn replay_mellin_accumulated_moment_cancellation() {
        let c = |x| ComplexScalar::new(x, 0.);
        let mut a = vec![c(1.); 65];
        a[0] = c(24576.);
        a[64] = c(33554432.);
        let grid = MellinLogGrid::new(-64., 1., a).unwrap();
        let p = MellinEvalPlan::many(-64., 1., &[c(0.)]).unwrap();
        let (v, d) = device_pair(&p, &grid.weighted);
        assert_eq!((v, d), (c(16789504.), c(1073741824.)));
        let (values, slopes) = p
            .apply_prefactors_with_derivative(vec![v], vec![d], &grid.weighted)
            .unwrap();
        assert_eq!(slopes, [c(-788448.)]);
        assert_eq!(values, p.apply_prefactors(vec![v], &grid.weighted).unwrap());
    }

    #[test]
    fn replay_mellin_remote_gradient_point_breaks_a_tie() {
        let c = |x| ComplexScalar::new(x, 0.);
        let h = 2f32.powi(65);
        let grid = MellinLogGrid::new(h, h, vec![c(-2f32.powi(-25)), c(1.)]).unwrap();
        let target = MellinLogGrid::new(h, h, vec![c(0.); 2]).unwrap();
        for points in [[0., -1024. / h], [-1024. / h, 0.]] {
            let plan = MellinEvalPlan::many(h, h, &points.map(c)).unwrap();
            let (loss, grad) = grid.l2_loss_grad_plan_match_grid(&plan, &target).unwrap();
            assert!(loss.is_finite());
            assert_eq!(grad, [c(Scalar::MAX); 2]);
        }
    }

    #[test]
    fn replay_mellin_anchor_cancels_the_mapping_overflow() {
        let c = |x| ComplexScalar::new(x, 0.);
        for (start, raw) in [(-1., vec![c(0.), c(2.)]), (0., vec![c(2.), c(0.)])] {
            let grid = MellinLogGrid::new(start, 1., raw).unwrap();
            let s = c(100.);
            let expected = (c(1.), c(0.));
            assert_eq!(grid.evaluate_with_derivative_stable(s).unwrap(), expected);
            assert_eq!(grid.evaluate_with_derivative(s).unwrap(), expected);
            let plan = MellinEvalPlan::many(start, 1., &[s]).unwrap();
            assert_eq!(
                grid.evaluate_plan_with_derivative_stable(&plan).unwrap(),
                (vec![c(1.)], vec![c(0.)])
            );
            assert!(!plan.allows_stable_gpu(&grid.weighted));
        }
    }

    #[test]
    fn replay_mellin_unit_powers_do_not_force_a_long_series_onto_the_host() {
        let c = |x| ComplexScalar::new(x, 0.);
        let p = MellinEvalPlan::many(0., 1., &[c(0.)]).unwrap();
        let a = vec![c(1.); 129];
        let (v, d) = device_pair(&p, &a);
        assert_eq!((v, d), (c(129.), c(8256.)));
        assert!(p.allows_stable_gpu(&a));
        // Perturb the simulated results by one ulp to make a host
        // replacement observable, even for an exactly summable grid.
        let v = c(Scalar::from_bits(v.re.to_bits() + 1));
        let d = c(Scalar::from_bits(d.re.to_bits() - 1));
        assert_eq!(
            p.apply_prefactors_with_derivative(vec![v], vec![d], &a)
                .unwrap(),
            (vec![v], vec![d])
        );
    }

    #[test]
    fn mellin_transform_matches_gamma_on_real_axis() {
        // For f(x) = exp(-x), the Mellin transform on the real axis is Gamma(s).
        let s = ComplexScalar::new(2.5, 0.0);
        let approx = mellin_transform(exp_decay, s, (1e-4, 40.0), 16_384).unwrap();
        let expected = tgammaf(2.5);
        assert!(
            (approx.re - expected).abs() < 1e-3,
            "approx={} expected={}",
            approx,
            expected
        );
        assert!(approx.im.abs() < 1e-3);
    }

    #[test]
    fn log_samples_agree_with_function_integration() {
        let s = ComplexScalar::new(1.3, 0.5);
        let log_start = -5.0f32;
        // sample from x in [exp(log_start), exp(log_start + log_step*(n-1))]
        let log_step = 0.005;
        let n = 2200;
        let mut samples = Vec::with_capacity(n);
        for i in 0..n {
            let t = log_start + log_step * i as f32;
            let x = t.exp();
            samples.push(exp_decay(x));
        }
        let discrete = mellin_transform_log_samples(log_start, log_step, &samples, s).unwrap();
        let continuous = mellin_transform(
            exp_decay,
            s,
            (
                (log_start).exp(),
                (log_start + log_step * (n - 1) as f32).exp(),
            ),
            n - 1,
        )
        .unwrap();
        let diff = (discrete - continuous).norm();
        assert!(
            diff < 5e-3,
            "diff={} discrete={} continuous={}",
            diff,
            discrete,
            continuous
        );
    }

    #[test]
    fn log_samples_match_z_bridge() {
        let s = ComplexScalar::new(0.8, -0.3);
        let log_start = -2.5f32;
        let log_step = 0.1f32;
        let n = 64;
        let mut samples = Vec::with_capacity(n);
        for i in 0..n {
            let t = log_start + log_step * i as f32;
            let x = t.exp();
            samples.push(exp_decay(x));
        }

        // Both public entry points share the Z implementation. Use a
        // direct complex exponential at each physical knot as the oracle.
        let mut sum = num_complex::Complex64::default();
        for (i, z) in samples.iter().enumerate() {
            let t = f64::from(log_start) + i as f64 * f64::from(log_step);
            let weight = if i == 0 || i + 1 == samples.len() {
                0.5
            } else {
                1.
            };
            let radius = (t * f64::from(s.re)).exp();
            let angle = t * f64::from(s.im);
            sum += num_complex::Complex64::from_polar(radius, angle)
                * num_complex::Complex64::new(f64::from(z.re), f64::from(z.im))
                * weight;
        }
        let integral = sum * f64::from(log_step);
        let reference = ComplexScalar::new(integral.re as Scalar, integral.im as Scalar);
        let sampled = mellin_transform_log_samples(log_start, log_step, &samples, s).unwrap();
        let via_z = mellin_transform_via_z(log_start, log_step, &samples, s).unwrap();
        for observed in [sampled, via_z] {
            assert!(
                (observed - reference).norm() < 1e-6,
                "reference={reference}, observed={observed}"
            );
        }
    }

    #[test]
    fn sample_log_uniform_matches_manual_sampling() {
        let log_start = -3.0f32;
        let log_step = 0.2f32;
        let len = 8usize;
        let samples = sample_log_uniform(log_start, log_step, len, exp_decay).unwrap();
        for (idx, sample) in samples.iter().enumerate() {
            let t = log_start + log_step * idx as f32;
            let x = t.exp();
            let expected = exp_decay(x);
            let diff = (*sample - expected).norm();
            assert!(diff < 1e-6, "idx={} diff={}", idx, diff);
        }
    }

    #[test]
    fn mellin_log_grid_matches_free_function_path() {
        let log_start = -4.0f32;
        let log_step = 0.05f32;
        let len = 256usize;
        let grid = MellinLogGrid::from_function(log_start, log_step, len, exp_decay).unwrap();
        let s = ComplexScalar::new(1.1, 0.2);
        let via_grid = grid.evaluate(s).unwrap();
        let via_function =
            mellin_transform_log_samples(log_start, log_step, grid.samples(), s).unwrap();
        let diff = (via_grid - via_function).norm();
        assert!(diff < 1e-6, "diff={}", diff);
    }

    #[test]
    fn mellin_log_grid_many_reuses_samples() {
        let log_start = -3.5f32;
        let log_step = 0.07f32;
        let len = 128usize;
        let grid = MellinLogGrid::from_function(log_start, log_step, len, exp_decay).unwrap();
        let s_values = vec![
            ComplexScalar::new(0.8, 0.3),
            ComplexScalar::new(1.2, -0.1),
            ComplexScalar::new(1.6, 0.4),
        ];
        let batch = grid.evaluate_many(&s_values).unwrap();
        assert_eq!(batch.len(), s_values.len());
        for (idx, &s) in s_values.iter().enumerate() {
            let single = grid.evaluate(s).unwrap();
            let diff = (batch[idx] - single).norm();
            assert!(diff < 1e-6, "idx={} diff={}", idx, diff);
        }
    }

    #[test]
    fn mellin_log_grid_mesh_matches_pointwise() {
        let log_start = -3.0f32;
        let log_step = 0.05f32;
        let len = 256usize;
        let samples = sample_log_uniform_exp_decay(log_start, log_step, len).unwrap();
        let grid = MellinLogGrid::new(log_start, log_step, samples).unwrap();

        let real_values = vec![0.8f32, 1.3];
        let imag_values = vec![-0.5f32, 0.0, 0.4];
        let mesh = grid.evaluate_mesh(&real_values, &imag_values).unwrap();

        assert_eq!(mesh.len(), real_values.len() * imag_values.len());

        for (ri, &real) in real_values.iter().enumerate() {
            for (ii, &imag) in imag_values.iter().enumerate() {
                let idx = ri * imag_values.len() + ii;
                let s = ComplexScalar::new(real, imag);
                let single = grid.evaluate(s).unwrap();
                let diff = (mesh[idx] - single).norm();
                assert!(diff < 1e-5, "idx={} diff={}", idx, diff);
            }
        }
    }

    #[test]
    fn hilbert_inner_product_positive_definite() {
        let range = (1e-4, 60.0);
        let ip = mellin_l2_inner_product(exp_decay, exp_decay, range, 8_192).unwrap();
        assert!(ip.im.abs() < 1e-4);
        assert!(ip.re > 0.0);

        // Symmetry check: <f,g> = conj(<g,f>)
        let g = |x: Scalar| ComplexScalar::new(x.powf(0.5) * (-x).exp(), 0.0);
        let fg = mellin_l2_inner_product(exp_decay, g, range, 8_192).unwrap();
        let gf = mellin_l2_inner_product(g, exp_decay, range, 8_192).unwrap();
        let diff = (fg - gf.conj()).norm();
        assert!(diff < 1e-4, "diff={} fg={} gf={} ", diff, fg, gf);
    }

    #[test]
    fn mellin_log_grid_vertical_line_matches_batch() {
        let log_start = -4.0f32;
        let log_step = 0.05f32;
        let len = 160usize;
        let grid = MellinLogGrid::from_function(log_start, log_step, len, exp_decay).unwrap();

        let real = 1.1f32;
        let imag_values = [-1.0f32, -0.25, 0.0, 0.75, 1.3];
        let vertical = grid.evaluate_vertical_line(real, &imag_values).unwrap();
        let s_values: Vec<ComplexScalar> = imag_values
            .iter()
            .map(|&im| ComplexScalar::new(real, im))
            .collect();
        let batch = grid.evaluate_many(&s_values).unwrap();

        assert_eq!(vertical.len(), batch.len());
        for (idx, (lhs, rhs)) in vertical.iter().zip(batch.iter()).enumerate() {
            let diff = (*lhs - *rhs).norm();
            assert!(diff < 1e-6, "idx={} diff={}", idx, diff);
        }
    }

    #[test]
    fn mellin_log_grid_weighted_series_matches_api() {
        let log_start = -3.0f32;
        let log_step = 0.08f32;
        let len = 120usize;
        let grid = MellinLogGrid::from_function(log_start, log_step, len, exp_decay).unwrap();
        let weighted = grid.weighted_series().unwrap();

        let s = ComplexScalar::new(0.9, 0.4);
        let single_weighted = grid.evaluate_with_series(s, &weighted).unwrap();
        let single_api = grid.evaluate(s).unwrap();
        assert!((single_weighted - single_api).norm() < 1e-6);

        let s_values = vec![
            ComplexScalar::new(0.7, -0.3),
            ComplexScalar::new(1.0, 0.1),
            ComplexScalar::new(1.2, 0.6),
        ];
        let many_weighted = grid
            .evaluate_many_with_series(&s_values, &weighted)
            .unwrap();
        let many_api = grid.evaluate_many(&s_values).unwrap();
        for (idx, (lhs, rhs)) in many_weighted.iter().zip(many_api.iter()).enumerate() {
            let diff = (*lhs - *rhs).norm();
            assert!(diff < 1e-6, "idx={} diff={}", idx, diff);
        }
    }

    #[test]
    fn mellin_log_grid_window_preserves_constant_integral() {
        let log_start = -2.0f32;
        let log_step = 0.5f32;
        let len = 4usize;
        let samples = vec![ComplexScalar::new(1.0, 0.0); len];

        let rect = MellinLogGrid::new(log_start, log_step, samples.clone()).unwrap();
        let hann = MellinLogGrid::new_with_window(
            log_start,
            log_step,
            samples,
            LogLatticeWindow::Hann,
            true,
        )
        .unwrap();

        let expected_weights = [0.0, 1.5, 1.5, 0.0];
        assert_eq!(hann.weights().len(), expected_weights.len());
        for (idx, (&lhs, &rhs)) in hann
            .weights()
            .iter()
            .zip(expected_weights.iter())
            .enumerate()
        {
            let diff = (lhs - rhs).abs();
            assert!(
                diff < 1e-6,
                "idx={} lhs={} rhs={} diff={}",
                idx,
                lhs,
                rhs,
                diff
            );
        }

        let s0 = ComplexScalar::new(0.0, 0.0);
        let rect_val = rect.evaluate(s0).unwrap();
        let hann_val = hann.evaluate(s0).unwrap();
        assert!((rect_val - hann_val).norm() < 1e-6);

        let expected = log_step * (len as Scalar - 1.0);
        assert!((rect_val - ComplexScalar::new(expected, 0.0)).norm() < 1e-6);
    }

    #[test]
    fn replay_lattice_separate_rounding_is_not_physical_overflow() {
        let c = |x| ComplexScalar::new(x, 0.);
        let mut raw = vec![c(0.); 9];
        raw[8] = c(8. * (Scalar::MAX / 13.));
        let g = MellinLogGrid::new(-26., 3.25, raw).unwrap();
        let s = c(-14312714. * 2f32.powi(-26));
        let expected = (c(Scalar::MAX), c(0.));
        assert_eq!(g.evaluate_with_derivative_stable(s).unwrap(), expected);
        assert_eq!(g.evaluate_with_derivative(s).unwrap(), expected);
    }

    // Emulate the direct WGSL multiply/add order on the host. This exercises
    // postprocessing, not the precision or availability of a physical GPU.
    fn device_pair(plan: &MellinEvalPlan, c: &[ComplexScalar]) -> (ComplexScalar, ComplexScalar) {
        let z = plan.z_points[0];
        let f = |terms: &[ComplexScalar]| {
            terms
                .iter()
                .rev()
                .copied()
                .reduce(|a, b| b + z * a)
                .unwrap()
        };
        let dc: Vec<_> = c
            .iter()
            .enumerate()
            .skip(1)
            .map(|(i, x)| *x * i as f32)
            .collect();
        (f(c), f(&dc))
    }

    #[test]
    fn replay_mellin_accumulation_rounds_every_addition() {
        let c = |x| ComplexScalar::new(x, 0.);
        let mut a = vec![c(3. * 2f32.powi(-24)); 32768];
        a.push(c(1.));
        let p = MellinEvalPlan::many(0., 1., &[c(0.)]).unwrap();
        let (v, _) = device_pair(&p, &a);
        assert_eq!(v, c(1.0078125));
        assert_eq!(p.apply_prefactors(vec![v], &a).unwrap(), [c(1.005_859_4)]);
        assert!(!p.allows_stable_gpu(&a));
    }

    #[test]
    fn replay_mellin_direct_value_is_independent_of_requested_lanes() {
        let c = |x| ComplexScalar::new(x, 0.);
        let a = [c(Scalar::MAX), c(-Scalar::MAX), c(1.)];
        let p = crate::zspace::evaluate_weighted_series(&a, c(1.)).unwrap();
        let (v, d) = crate::zspace::evaluate_weighted_series_with_derivative(&a, c(1.)).unwrap();
        assert_eq!(v, c(1.));
        assert_eq!(d, c(-Scalar::MAX));
        assert_eq!(p, v);
    }

    #[test]
    fn replay_mellin_remote_negative_tail_breaks_a_tie() {
        let c = |x| ComplexScalar::new(x, 0.);
        for zeros in [0, 2] {
            let mut raw = vec![c(0.); 2 + zeros];
            raw[0] = c(1082401. * 2f32.powi(104));
            raw[1 + zeros] = c(-2.);
            let g = MellinLogGrid::new(0., 31., raw).unwrap();
            let s = c(-1024.);
            assert_eq!(g.evaluate_stable(s).unwrap(), c(Scalar::MAX));
            assert_eq!(
                g.evaluate_with_derivative_stable(s).unwrap(),
                (c(Scalar::MAX), c(0.))
            );
        }
    }

    #[test]
    fn replay_mellin_tiny_residual_decides_gradient_midpoint() {
        let c = |x| ComplexScalar::new(x, 0.);
        let h = 2f32.powi(64);
        let grid = MellinLogGrid::new(0., h, vec![c(2.), c(-2.)]).unwrap();
        let target = MellinLogGrid::new(0., h, vec![c(2f32.powi(-24)), c(0.)]).unwrap();
        let p = MellinEvalPlan::many(0., h, &[c(-2f32.powi(-53))]).unwrap();
        let (loss, grad) = grid.l2_loss_grad_plan_match_grid(&p, &target).unwrap();
        assert!(loss.is_finite());
        assert_eq!(grad[0], c(Scalar::MAX));
        assert_eq!(grad[1], c(0.));
    }

    #[test]
    fn replay_mellin_direct_recovery_preserves_derivative() {
        let c = |x| ComplexScalar::new(x, 0.);
        let raw = [
            c(-2f32.powi(127)),
            c(3. * 2f32.powi(126)),
            c(1.),
            c(-2f32.powi(124)),
        ];
        let got = crate::zspace::evaluate_weighted_series_with_derivative(&raw, c(2.)).unwrap();
        assert_eq!(got, (c(2f32.powi(127)), c(4.)));
    }

    #[test]
    fn replay_mellin_short_mixed_sign_postprocessing() {
        let c = |x| ComplexScalar::new(x, 0.);
        let g = MellinLogGrid::new(0., 1., vec![c(-33553408.), c(1.), c(33554432.)]).unwrap();
        let p = MellinEvalPlan::many(g.log_start, g.log_step, &[c(0.)]).unwrap();
        let (v, _) = device_pair(&p, &g.weighted);
        assert_eq!(v, c(512.));
        assert_eq!(p.apply_prefactors(vec![v], &g.weighted).unwrap(), [c(513.)]);
        assert!(!p.allows_stable_gpu(&g.weighted));
    }

    #[test]
    fn replay_mellin_short_positive_moment_postprocessing() {
        let c = |x| ComplexScalar::new(x, 0.);
        let g = MellinLogGrid::new(-2., 1., vec![c(1024.), c(1.), c(33554432.)]).unwrap();
        let p = MellinEvalPlan::many(g.log_start, g.log_step, &[c(0.)]).unwrap();
        let (v, d) = device_pair(&p, &g.weighted);
        let got = p
            .apply_prefactors_with_derivative(vec![v], vec![d], &g.weighted)
            .unwrap();
        assert_eq!(got.1, [c(-1025.)]);
        assert_eq!(got.0, p.apply_prefactors(vec![v], &g.weighted).unwrap());
    }

    #[test]
    fn replay_mellin_far_tail_breaks_overflow_midpoint() {
        let c = |x| ComplexScalar::new(x, 0.);
        let mut raw = vec![c(0.); 11];
        raw[0] = c(-2.);
        raw[10] = c(1082401. * 2f32.powi(104));
        let g = MellinLogGrid::new(-310., 31., raw).unwrap();
        for phase in [0., 32. * std::f32::consts::TAU] {
            let s = ComplexScalar::new(2., phase);
            assert_eq!(g.evaluate_stable(s).unwrap(), c(Scalar::MAX));
            assert_eq!(
                g.evaluate_with_derivative_stable(s).unwrap(),
                (c(Scalar::MAX), c(0.))
            );
        }
    }

    #[test]
    fn replay_mellin_loss_fast_gradient_overflow_midpoint() {
        let c = |x| ComplexScalar::new(x, 0.);
        let raw = vec![
            c(1. - 2f32.powi(-24)),
            c(2f32.powi(-27)),
            c(2f32.powi(-27)),
            c(-2f32.powi(-79)),
        ];
        let h = 2f32.powi(64);
        let g = MellinLogGrid::new(0., h, raw).unwrap();
        let target = MellinLogGrid::new(0., h, vec![c(0.); 4]).unwrap();
        let p = MellinEvalPlan::many(0., h, &[c(0.)]).unwrap();
        let (loss, grad) = g.l2_loss_grad_plan_match_grid(&p, &target).unwrap();
        assert!(loss.is_finite());
        assert_eq!(grad[1], c(Scalar::MAX));
        assert_eq!(grad[1], grad[2]);
    }

    #[test]
    fn replay_mellin_lattice_overflow_only_in_the_prefactor() {
        let c = |x| ComplexScalar::new(x, 0.);
        let mut samples = vec![c(0.); 129];
        samples[128] = c(2.);
        let s = c(-1.);
        assert!(crate::zspace::mellin_log_lattice_prefactor(-128., 1., s).is_err());
        let g = MellinLogGrid::new(-128., 1., samples.clone()).unwrap();
        assert_eq!(g.evaluate_with_derivative(s).unwrap(), (c(1.), c(0.)));
        assert_eq!(g.evaluate_stable(s).unwrap(), c(1.));
        assert_eq!(
            crate::zspace::mellin_transform_via_z(-128., 1., &samples, s).unwrap(),
            c(1.)
        );
        assert_eq!(g.evaluate_vertical_line(-1., &[0.]).unwrap(), vec![c(1.)]);
    }

    #[test]
    fn replay_mellin_training_far_endpoints_only_combined_exponent_matters() {
        let c = |x| ComplexScalar::new(x, 0.);
        for sign in [1., -1.] {
            let mut raw = vec![c(0.); 8195];
            let j = if sign > 0. { 0 } else { 8194 };
            raw[j] = c(2.);
            let g = MellinLogGrid::new(-4097., 1., raw).unwrap();
            let target = MellinLogGrid::new(-4097., 1., vec![c(0.); 8195]).unwrap();
            let p = MellinEvalPlan::many(-4097., 1., &[c(sign)]).unwrap();
            let (loss, grad) = g.l2_loss_grad_plan_match_grid(&p, &target).unwrap();
            assert_eq!(loss, 0.);
            assert_eq!(grad[8194 - j], c(1.));
            assert_eq!(
                grad[if j == 0 { 8193 } else { 1 }],
                c((2. / std::f64::consts::E) as f32)
            );
            assert_eq!(grad[j], c(0.));
        }
    }

    #[test]
    fn replay_lattice_long_moment_cancellation() {
        let c = |x| ComplexScalar::new(x, 0.);
        let mut raw = vec![c(0.75); 1024];
        raw[0] = c(1.5);
        raw[1023] = c(2f32.powi(25));
        let g = MellinLogGrid::new(-1023. / 32., 1. / 32., raw).unwrap();
        let p = MellinEvalPlan::many(g.log_start, g.log_step, &[c(0.)]).unwrap();
        let (v, d) = device_pair(&p, &g.weighted);
        assert_eq!(v.re, 2f32.powi(24));
        let expected = p.evaluate_with_derivative_stable(&g.weighted).unwrap();
        assert_eq!(expected.1[0].re, -383.625);
        let got = p
            .apply_prefactors_with_derivative(vec![v], vec![d], &g.weighted)
            .unwrap();
        assert_eq!(got.1, expected.1);
        assert_eq!(got.0, expected.0);
        assert_eq!(
            g.evaluate_with_derivative(c(0.)).unwrap(),
            (expected.0[0], expected.1[0])
        );
    }

    #[test]
    fn replay_lattice_tiny_phase_difference_at_large_origin() {
        let v = ComplexScalar::new(2f32.powi(126), 0.);
        let h = 2f32.powi(-66);
        let g = MellinLogGrid::new(64., h, vec![v, -v]).unwrap();
        let s = ComplexScalar::new(0., 128.);
        let (m, slope) = g.evaluate_with_derivative_stable(s).unwrap();
        assert!((m.norm() - 1.).abs() < 1e-6, "{m:?}");
        assert!((slope.norm() - 64.).abs() < 1e-4, "{slope:?}");
    }

    #[test]
    fn replay_lattice_exponential_increment_below_start_ulp() {
        let a = ComplexScalar::new(2f32.powi(127), 0.);
        let g = MellinLogGrid::new(2f32.powi(80), 2f32.powi(24), vec![a, -a]).unwrap();
        let s = ComplexScalar::new(-121. * 2f32.powi(-80), 0.);
        let (m, slope) = g.evaluate_with_derivative_stable(s).unwrap();
        let scale = 2f64.powi(174) * (-121f64).exp();
        assert!(
            (f64::from(slope.re) / scale - 120.).abs() < 1e-5,
            "{slope:?}"
        );
        assert!((f64::from(m.re) * 2f64.powi(80) / scale - 121.).abs() < 1e-5);
    }

    #[test]
    fn replay_lattice_one_lane_can_cancel_without_the_other() {
        let c = ComplexScalar::new;
        let g = MellinLogGrid::new(
            0.,
            1.,
            vec![
                c(0., 0.),
                c(2f32.powi(26), 2f32.powi(42)),
                c(0., 2f32.powi(16)),
            ],
        )
        .unwrap();
        let p = MellinEvalPlan::many(0., 1., &[c(0., 2f32.powi(-16))]).unwrap();
        let (v, d) = device_pair(&p, &g.weighted);
        let expected = p.evaluate_with_derivative_stable(&g.weighted).unwrap();
        // At the rounded shader point the real residuals are -1 and
        // -2. On the physical grid cos(y)-sin(y)/y contributes another
        // -2^26*y^2/3 = -1/192 at binary32 precision, y=2^-16.
        let z = p.z_points[0];
        let (poly, dp) =
            crate::zspace::evaluate_weighted_series_with_derivative_stable(&g.weighted, z).unwrap();
        assert_eq!(
            (
                poly.re,
                crate::zspace::mellin_slope(0., 1., c(1., 0.), z, poly, dp, &g.weighted).re
            ),
            (-1., -2.)
        );
        assert_eq!(
            (expected.0[0].re, expected.1[0].re),
            (-1. - 1. / 192., -2. - 1. / 192.)
        );
        assert_eq!(
            g.evaluate_with_derivative(c(0., 2f32.powi(-16))).unwrap(),
            (expected.0[0], expected.1[0])
        );
        assert_eq!(
            p.apply_prefactors_with_derivative(vec![v], vec![d], &g.weighted)
                .unwrap(),
            expected
        );
        assert_eq!(
            p.apply_prefactors(vec![v], &g.weighted).unwrap(),
            expected.0
        );
    }

    #[test]
    fn replay_residual_physical_grid_is_independent_of_zero_padding() {
        let c = |x| ComplexScalar::new(x, 0.);
        let s = c(std::f32::consts::LN_2);
        // True tick is slightly above 2; 2^160 amplifies that error
        // above the largest binary32 even though P(2) is exactly zero.
        let z = f64::from(s.re).exp();
        assert!(z.powi(160) * (z - 2.) > f64::from(f32::MAX));
        for n in [160, 0] {
            let mut raw = vec![c(0.); 160 + n];
            raw.extend([c(-2.), c(2.)]);
            let g = MellinLogGrid::new(-(n as f32), 1., raw).unwrap();
            assert_non_finite_output(g.evaluate_stable(s), "Mellin value", 0);
            assert_non_finite_output(g.evaluate(s), "Mellin value", 0);
        }
    }

    #[test]
    fn replay_residual_recompute_failure_is_not_a_certified_zero() {
        // x^400 * (x-64)^20 at x=64+i*2^-120 equals (1+i*2^-126)^400.
        let mut c = [ComplexScalar::default(); 421];
        let mut binomial = 1u32;
        for i in 0..=20 {
            let sign = if i % 2 == 0 { 1. } else { -1. };
            c[400 + i].re = sign * binomial as f32 * 2f32.powi(120 - 6 * i as i32);
            binomial = binomial * (20 - i as u32) / (i as u32 + 1);
        }
        let z = ComplexScalar::new(64., 2f32.powi(-120));
        let v = crate::zspace::evaluate_weighted_series_stable(&c, z).unwrap();
        assert_eq!(v, ComplexScalar::new(1., 400. * 2f32.powi(-126)));
    }

    #[test]
    fn replay_residual_a_zero_coordinate_does_not_rotate() {
        let c = ComplexScalar::new;
        let g = MellinLogGrid::new(-1., 1., vec![c(0., 0.), c(2f32.powi(127), 0.)]).unwrap();
        let s = c(0., 2f32.powi(-30));
        assert_eq!(
            g.evaluate_with_derivative_stable(s).unwrap(),
            (c(2f32.powi(126), 0.), c(0., 0.))
        );
    }

    #[test]
    fn replay_residual_nearly_periodic_second_difference() {
        let c = ComplexScalar::new;
        let h = 823537. * 2f32.powi(-40);
        let a = 2f32.powi(80);
        let mut raw = vec![c(0., 0.); 1023];
        raw.extend([c(a, 0.), c(-2. * a, 0.), c(2. * a, 0.)]);
        let g = MellinLogGrid::new(-1024. * h, h, raw).unwrap();
        let s = c(0., 8388737.);
        let expected = (-4.
            * f64::from(h)
            * f64::from(a)
            * (0.5 * f64::from(h) * f64::from(s.im)).sin().powi(2)) as f32;
        assert_eq!(g.evaluate_stable(s).unwrap(), c(expected, 0.));
    }

    #[test]
    fn replay_residual_training_agrees_with_a_tiny_tick() {
        let c = |x| ComplexScalar::new(x, 0.);
        let a = 2f32.powi(31);
        let s = c(2f32.powi(-30));
        let g = MellinLogGrid::new(0., 1., vec![c(-a), c(a)]).unwrap();
        let target = MellinLogGrid::new(0., 1., vec![c(0.); 2]).unwrap();
        let plan = MellinEvalPlan::many(0., 1., &[s]).unwrap();
        assert_eq!(g.evaluate(s).unwrap(), c(1.));
        let (loss, grad) = g.l2_loss_grad_plan_match_grid(&plan, &target).unwrap();
        assert_eq!((loss, grad), (1., vec![c(1.), c(1.)]));
    }

    #[test]
    fn replay_residual_long_value_does_not_depend_on_derivative_request() {
        let c = |x| ComplexScalar::new(x, 0.);
        let n = 1 << 17;
        let h = 1. / n as f32;
        let mut raw = vec![c(1.); n + 1];
        raw[0] = c(2.);
        raw[n] = c(2f32.powi(25));
        let g = MellinLogGrid::new(-1., h, raw).unwrap();
        let p = MellinEvalPlan::many(-1., h, &[c(0.)]).unwrap();
        let (v, d) = device_pair(&p, &g.weighted);
        assert_eq!(v, c(2f32.powi(24)));
        let a = p.apply_prefactors(vec![v], &g.weighted).unwrap();
        let b = p
            .apply_prefactors_with_derivative(vec![v], vec![d], &g.weighted)
            .unwrap();
        assert_eq!(a, b.0);
        assert_eq!(a, [c(129.)]);
    }

    #[test]
    fn replay_residual_flushed_intermediate_can_leave_a_normal_sum() {
        let c = |x| ComplexScalar::new(x, 0.);
        let u = f32::MIN_POSITIVE;
        let h = 2f32.powi(125);
        let s = c(-std::f32::consts::LN_2 / h);
        let g = MellinLogGrid::new(0., h, vec![c(4. * u), c(2. * u)]).unwrap();
        let p = MellinEvalPlan::many(0., h, &[s]).unwrap();
        let expected = g.evaluate(s).unwrap();
        assert!((expected.re - 1.25).abs() < 2e-6);
        // Model a shader flushing u/2 to zero before adding the first term.
        assert_eq!(
            p.apply_prefactors(vec![c(2. * u)], &g.weighted).unwrap(),
            [expected]
        );
    }

    #[test]
    fn replay_mellin_lost_products_can_be_amplified_again() {
        // P(x) = x^125 (x-1024)^10. At z=1024+i*2^-125, (z-1024)^10
        // is smaller than the first f64 subnormal but P(z) rounds to -1.
        let mut c = [ComplexScalar::default(); 136];
        for (i, b) in [
            1., -10., 45., -120., 210., -252., 210., -120., 45., -10., 1.,
        ]
        .into_iter()
        .enumerate()
        {
            c[125 + i].re = b * 2f32.powi(100 - 10 * i as i32);
        }
        let z = ComplexScalar::new(1024., 2f32.powi(-125));
        let v = crate::zspace::evaluate_weighted_series_stable(&c, z).unwrap();
        assert_eq!(v.re, -1.);
        assert_non_finite_output(
            crate::zspace::evaluate_weighted_series_with_derivative_stable(&c, z),
            "series derivative",
            0,
        );
    }

    #[test]
    fn replay_mellin_physical_moment_keeps_grid_spacing() {
        let c = |x| ComplexScalar::new(x, 0.);
        let h = f32::MIN_POSITIVE * 0.5;
        let a = 2f32.powi(127);
        let grid = MellinLogGrid::new(1., h, [a, 0., 0., 0., -a].map(c).to_vec()).unwrap();
        let expected = (c(0.), c(-f32::MIN_POSITIVE));
        assert_eq!(
            grid.evaluate_with_derivative_stable(c(0.)).unwrap(),
            expected
        );
        assert_eq!(grid.evaluate_with_derivative(c(0.)).unwrap(), expected);
    }

    #[test]
    fn replay_mellin_direct_does_not_round_before_applying_step() {
        let c = |x| ComplexScalar::new(x, 0.);
        let h = 2f32.powi(100);
        let s = c(-std::f32::consts::LN_2 / h);
        let grid =
            MellinLogGrid::new(0., h, [0., 0., Scalar::from_bits(1), 0.].map(c).to_vec()).unwrap();
        let expected = (c(2f32.powi(-51)), c(2f32.powi(50)));
        assert_eq!(grid.evaluate_with_derivative_stable(s).unwrap(), expected);
        assert_eq!(grid.evaluate_with_derivative(s).unwrap(), expected);
        let plan = MellinEvalPlan::many(0., h, &[s]).unwrap();
        assert_eq!(plan.evaluate(&grid.weighted).unwrap(), [expected.0]);
        assert_eq!(
            plan.evaluate_with_derivative(&grid.weighted).unwrap().1,
            [expected.1]
        );
    }

    #[test]
    fn replay_mellin_nonnegative_coefficients_can_cancel_after_rotation() {
        let a = 2f32.powi(30);
        let c = [a, 2. * a, a, 1.].map(|x| ComplexScalar::new(x, 0.));
        let s = ComplexScalar::new(0., std::f32::consts::PI);
        let plan = MellinEvalPlan::many(0., 1., &[s]).unwrap();
        let value = plan.evaluate_stable(&c).unwrap()[0];
        assert!((value.re + 1.).abs() < 1e-5);
        assert!(!plan.allows_stable_gpu(&c));
    }

    #[test]
    fn replay_mellin_device_zero_is_not_the_physical_limit() {
        let c = |x| ComplexScalar::new(x, 0.);
        let h = 2f32.powi(100);
        let s = c(-110. / h);
        let grid = MellinLogGrid::new(0., h, vec![c(0.), c(2f32.powi(81))]).unwrap();
        let plan = MellinEvalPlan::many(0., h, &[s]).unwrap();
        let (v, d) = plan.evaluate_with_derivative(&grid.weighted).unwrap();
        assert!(v[0].re > 0. && d[0].re > 0.);
        // At the mapped point z=0 a successful f32 shader returns zero.
        let zeros = vec![c(0.)];
        assert_eq!(
            plan.apply_prefactors(zeros.clone(), &grid.weighted)
                .unwrap(),
            v
        );
        assert_eq!(
            plan.apply_prefactors_with_derivative(zeros, vec![c(2f32.powi(80))], &grid.weighted)
                .unwrap(),
            (v, d)
        );
    }

    #[test]
    fn replay_mellin_zero_time_is_independent_of_large_frequency() {
        let grid = MellinLogGrid::new(
            -3.,
            1.,
            [0., 0., 0., 2.].map(|x| ComplexScalar::new(x, 0.)).to_vec(),
        )
        .unwrap();
        let s = ComplexScalar::new(0., 16777218.);
        let expected = (ComplexScalar::new(1., 0.), ComplexScalar::default());
        assert_eq!(grid.evaluate_with_derivative_stable(s).unwrap(), expected);
        assert_eq!(grid.evaluate_with_derivative(s).unwrap(), expected);
    }

    #[test]
    fn replay_mellin_fine_step_retains_phase_even_if_time_rounds() {
        let step = 2f32.powi(-55);
        let c = |x| ComplexScalar::new(x, 0.);
        let a = 2f32.powi(127);
        let g = MellinLogGrid::new(1., step, vec![c(a), c(-a)]).unwrap();
        let s = ComplexScalar::new(-51., step.recip());
        let expected = 2f64.powi(72) * (-51f64).exp() * 0.5f64.sin();
        let (value, slope) = g.evaluate_with_derivative_stable(s).unwrap();
        assert!((f64::from(value.norm()) - expected).abs() < 1e-6);
        assert_eq!(g.evaluate_stable(s).unwrap(), value);
        assert_eq!(g.evaluate_with_derivative(s).unwrap(), (value, slope));
        assert!((value - slope).norm() < 1e-6);
    }

    #[test]
    fn replay_mellin_apply_step_before_rejecting_the_series() {
        let c = |x| ComplexScalar::new(x, 0.);
        let a = 2f32.powi(103);
        let g = MellinLogGrid::new(0., 0.5, vec![c(a), c(f32::MAX), c(a)]).unwrap();
        let s = c(0.);
        let expected = c(2f32.powi(127));
        assert_eq!(g.evaluate_stable(s).unwrap(), expected);
        assert_eq!(g.evaluate(s).unwrap(), expected);
        assert_eq!(g.evaluate_with_derivative(s).unwrap().0, expected);
        assert_eq!(
            g.evaluate_many_with_series(&[s], &g.weighted).unwrap(),
            [expected]
        );
        assert_eq!(
            crate::zspace::mellin_transform_via_z(0., 0.5, g.samples(), s).unwrap(),
            expected
        );
        assert_eq!(
            crate::zspace::mellin_transform_via_z_with_derivative(0., 0.5, g.samples(), s)
                .unwrap()
                .0,
            expected
        );
        assert!(crate::zspace::evaluate_weighted_series(&g.weighted, c(1.)).is_err());
        let plan = MellinEvalPlan::many(0., 0.5, &[s]).unwrap();
        assert_eq!(plan.evaluate(&g.weighted).unwrap(), [expected]);
        assert_eq!(
            plan.evaluate_with_derivative(&g.weighted).unwrap().0,
            [expected]
        );
    }

    #[test]
    fn replay_mellin_double_root_in_similar_size_coefficients() {
        let a = 2f32.powi(23);
        let c = |x| ComplexScalar::new(x, 0.);
        let raw = [2. * a, a + 1., -a, -2. * a - 2., -a, a + 1., 2. * a].map(c);
        let g = MellinLogGrid::new(0., 1., raw.to_vec()).unwrap();
        let plan = MellinEvalPlan::many(0., 1., &[c(0.)]).unwrap();
        assert_eq!(
            g.evaluate_with_derivative_stable(c(0.)).unwrap(),
            (c(0.), c(0.))
        );
        assert!(!plan.allows_stable_gpu(&g.weighted));
    }

    #[test]
    fn replay_mellin_tiny_remainder_below_overflow_midpoint() {
        let c = |x| ComplexScalar::new(x, 0.);
        let mut coefficients = vec![c(0.); 46];
        coefficients[0] = c(f32::MAX);
        coefficients[1] = c(2f32.powi(127));
        coefficients[45] = c(-1.);
        let z = c(2f32.powi(-24));
        assert_eq!(
            crate::zspace::evaluate_weighted_series_stable(&coefficients, z).unwrap(),
            c(f32::MAX)
        );
        assert_eq!(
            crate::zspace::evaluate_weighted_series(&coefficients, z).unwrap(),
            c(f32::MAX)
        );
        coefficients[45] = c(1.);
        assert!(crate::zspace::evaluate_weighted_series_stable(&coefficients, z).is_err());
    }

    #[test]
    fn replay_mellin_underflowing_origin_is_not_a_zero_transform() {
        let s = ComplexScalar::new(55., 0.);
        let c = |x| ComplexScalar::new(x, 0.);
        let g = MellinLogGrid::new(-2., 1., [0., 0., 2.].map(c).to_vec()).unwrap();
        let expected = (c(1.), c(0.));
        assert_eq!(g.evaluate_stable(s).unwrap(), expected.0);
        assert_eq!(g.evaluate_with_derivative_stable(s).unwrap(), expected);
        for plan in [
            MellinEvalPlan::many(-2., 1., &[s]).unwrap(),
            MellinEvalPlan::vertical_line(-2., 1., 55., &[0.]).unwrap(),
            MellinEvalPlan::mesh(-2., 1., &[55.], &[0.]).unwrap(),
        ] {
            assert!(!plan.allows_stable_gpu(&g.weighted));
            assert_eq!(plan.evaluate_stable(&g.weighted).unwrap(), [expected.0]);
            assert_eq!(
                plan.evaluate_with_derivative_stable(&g.weighted).unwrap(),
                (vec![expected.0], vec![expected.1])
            );
        }
    }

    #[test]
    fn replay_mellin_underflowing_origin_must_not_hide_overflow() {
        let s = ComplexScalar::new(55., 0.);
        let raw = [0., 0., 0., 0., 2.].map(|x| ComplexScalar::new(x, 0.));
        let g = MellinLogGrid::new(-2., 1., raw.to_vec()).unwrap();
        assert!(g.evaluate_stable(s).is_err());
        assert!(g.evaluate_with_derivative_stable(s).is_err());
        let plan = MellinEvalPlan::many(-2., 1., &[s]).unwrap();
        assert!(plan.evaluate_stable(&g.weighted).is_err());
        assert!(plan.evaluate_with_derivative_stable(&g.weighted).is_err());
    }

    #[test]
    fn replay_mellin_symmetric_derivative_is_exact_zero() {
        let a = 2f32.powi(60);
        let raw = [2., a, 0., a, 2.].map(|x| ComplexScalar::new(x, 0.));
        let g = MellinLogGrid::new(-2., 1., raw.to_vec()).unwrap();
        let zero = ComplexScalar::default();
        assert_eq!(g.evaluate_with_derivative(zero).unwrap().1, zero);
        assert_eq!(g.evaluate_with_derivative_stable(zero).unwrap().1, zero);
    }

    #[test]
    fn replay_mellin_first_midpoint_retains_its_low_bits() {
        let t = Scalar::from_bits(1);
        for sign in [1., -1.] {
            let coeffs =
                [t, -2f32.powi(-90), 2f32.powi(-90)].map(|x| ComplexScalar::new(sign * x, 0.));
            let z = ComplexScalar::new(2f32.powi(-60), 0.);
            let v = crate::zspace::evaluate_weighted_series_stable(&coeffs, z).unwrap();
            assert_eq!(v.re, sign * t);
        }
    }

    #[test]
    fn replay_mellin_double_root_does_not_depend_on_its_batch() {
        let a = 2f32.powi(26);
        let raw = [2., a, -2. * a, a, -2., 0., 0., 0., 2.].map(|x| ComplexScalar::new(x, 0.));
        let g = MellinLogGrid::new(0., 1., raw.to_vec()).unwrap();
        let z = ComplexScalar::default();
        for points in [vec![z], vec![z, ComplexScalar::new(-10., 0.)]] {
            let plan = MellinEvalPlan::many(0., 1., &points).unwrap();
            assert!(!plan.allows_stable_gpu(&g.weighted));
            assert_eq!(plan.evaluate_stable(&g.weighted).unwrap()[0], z);
        }
    }

    #[test]
    fn replay_mellin_routes_mixed_points_and_restores_indices() {
        let c = |x| ComplexScalar::new(x, 0.);
        let g = MellinLogGrid::new(-2., 1., [0., 0., 2.].map(c).to_vec()).unwrap();
        let plan = MellinEvalPlan::many(-2., 1., &[c(55.), c(0.), c(55.), c(1.)]).unwrap();
        let (values, slopes) = plan
            .route_stable::<true>(&g.weighted, |subset| {
                assert_eq!(subset.abscissae, [c(0.), c(1.)]);
                Ok((vec![c(10.), c(11.)], vec![c(20.), c(21.)]))
            })
            .unwrap();
        assert_eq!(values, [c(1.), c(10.), c(1.), c(11.)]);
        assert_eq!(slopes, [c(0.), c(20.), c(0.), c(21.)]);
        let error = plan.route_stable::<false>(&g.weighted, |_| {
            Err(MellinError::NonFiniteOutput {
                quantity: "Mellin value",
                index: 1,
                re: Scalar::INFINITY,
                im: 0.,
            })
        });
        assert_non_finite_output(error, "Mellin value", 3);
    }

    #[test]
    fn stable_plan_avoids_unsafe_inverse_scaling_on_gpu() {
        let z = ComplexScalar::new(2.0, 0.0);
        assert!(direct_on_gpu(z, 0));
        assert!(!direct_on_gpu(z, 1));
        assert!(!direct_on_gpu(z, 10));
        assert!(direct_on_gpu(z, 128));
        assert!(direct_on_gpu(ComplexScalar::new(1.0e20, 1.0), 2));
        let small = ComplexScalar::new(0.25, 0.25).exp();
        let normal = ComplexScalar::new(2.0 * Scalar::MIN_POSITIVE, 0.0);
        assert!((small * normal).im.is_subnormal());
        assert!(!direct_on_gpu(small, 1));
    }

    #[test]
    fn stable_bound_origin_does_not_inherit_subnormal_slope() {
        let h = 2f32.powi(62);
        let s = ComplexScalar::new(-18.0 / h, 0.0);
        let x = 1.5 * 2f32.powi(-125);
        let raw = [0.0, 0.0, x, 0.0].map(|v| ComplexScalar::new(v, 0.0));
        let grid = MellinLogGrid::new(-2.0 * h, h, raw.to_vec()).unwrap();
        let plan = MellinEvalPlan::many(-2.0 * h, h, &[s]).unwrap();
        let (value, slope) = grid.evaluate_with_derivative_stable(s).unwrap();
        assert_eq!(slope, ComplexScalar::default());
        assert!((value.re / (h * x) - 1.0).abs() < 1e-6);
        assert_eq!(grid.evaluate_stable(s).unwrap(), value);
        assert_eq!(
            plan.evaluate_with_derivative_stable(&grid.weighted)
                .unwrap(),
            (vec![value], vec![slope])
        );
        assert_eq!(plan.evaluate_stable(&grid.weighted).unwrap(), vec![value]);
    }

    #[test]
    fn stable_bound_guards_a_rotated_one_bit_difference() {
        let x = (1.0 + Scalar::EPSILON) * 2f32.powi(-103);
        let point = ComplexScalar::new(11_863_284.0, 11_863_283.0) * 2f32.powi(-24);
        let c = ComplexScalar::new(x, x);
        assert!((c * point).re.is_subnormal());
        assert!(!stable_gpu_range(
            &[ComplexScalar::default(), c],
            &[point],
            2f64.powi(22)
        ));
    }

    #[test]
    fn stable_bound_scale_before_rounding_mellin_slope() {
        let u = 2f32.powi(98);
        let zero = ComplexScalar::default();
        let plan = MellinEvalPlan::many(11.0, 1.0, &[zero]).unwrap();
        for (a, b, ok) in [(97_612_880.0, 5.0, true), (97_612_864.0, 20.0, false)] {
            let weighted = [a, 0.0, 0.0, 0.0, 0.0, b].map(|x| ComplexScalar::new(x * u, 0.0));
            let mut raw = weighted;
            raw[0] *= 2.0;
            raw[5] *= 2.0;
            let grid = MellinLogGrid::new(11.0, 1.0, raw.to_vec()).unwrap();
            for result in [
                plan.evaluate_with_derivative_stable(&weighted)
                    .map(|p| p.1[0]),
                plan.evaluate_with_derivative(&weighted).map(|p| p.1[0]),
                grid.evaluate_with_derivative_stable(zero).map(|p| p.1),
                grid.evaluate_with_derivative(zero).map(|p| p.1),
                grid.evaluate_with_series_with_derivative(zero, &weighted)
                    .map(|p| p.1),
                crate::zspace::mellin_transform_via_z_with_derivative(11.0, 1.0, &raw, zero)
                    .map(|p| p.1),
            ] {
                if ok {
                    assert_eq!(result.unwrap().re, Scalar::MAX)
                } else {
                    assert_non_finite_output(result, "Mellin derivative", 0)
                }
            }
        }
    }

    #[test]
    fn stable_bound_scale_before_rounding_mellin_value() {
        let u = 2f32.powi(98);
        let zero = ComplexScalar::default();
        let grid = MellinLogGrid::new(
            0.0,
            25.0,
            [2.0, 1.0, 85_899_336.0]
                .map(|x| ComplexScalar::new(x * u, 0.0))
                .to_vec(),
        )
        .unwrap();
        let plan = MellinEvalPlan::many(0.0, 25.0, &[zero]).unwrap();
        for result in [
            grid.evaluate_stable(zero),
            grid.evaluate(zero),
            plan.evaluate_stable(&grid.weighted).map(|v| v[0]),
            plan.evaluate(&grid.weighted).map(|v| v[0]),
            grid.evaluate_with_series(zero, &grid.weighted),
            grid.evaluate_many_with_series(&[zero], &grid.weighted)
                .map(|v| v[0]),
            mellin_transform_log_samples(0.0, 25.0, grid.samples(), zero),
            crate::zspace::mellin_transform_via_z(0.0, 25.0, grid.samples(), zero),
        ] {
            assert_eq!(result.unwrap().re, Scalar::MAX);
        }
    }

    #[test]
    fn stable_bound_single_origin_sample_has_zero_mellin_slope() {
        let samples = [0.0, 0.0, 0.0, 2f32.powi(23) + 1.0, 0.0].map(|x| ComplexScalar::new(x, 0.0));
        let zero = ComplexScalar::default();
        for step in [2f32.powi(64), 1.0] {
            let grid = MellinLogGrid::new(-3.0 * step, step, samples.to_vec()).unwrap();
            let plan = MellinEvalPlan::many(-3.0 * step, step, &[zero]).unwrap();
            let expected = (samples[3] * step, zero);
            assert_eq!(
                grid.evaluate_with_derivative_stable(zero).unwrap(),
                expected
            );
            assert_eq!(grid.evaluate_with_derivative(zero).unwrap(), expected);
            assert_eq!(
                grid.evaluate_with_series_with_derivative(zero, &samples)
                    .unwrap(),
                expected
            );
            assert_eq!(
                plan.evaluate_with_derivative_stable(&grid.weighted)
                    .unwrap()
                    .1,
                [zero]
            );
            assert_eq!(
                plan.evaluate_with_derivative(&grid.weighted).unwrap().1,
                [zero]
            );
        }
    }

    #[test]
    fn stable_bound_rejects_reciprocal_components_rounded_to_zero() {
        let coefficients = [2f32.powi(92), 1.0].map(|x| ComplexScalar::new(x, 0.0));
        let z = ComplexScalar::new(2f32.powi(32), 2f32.powi(-92));
        for point in [z, ComplexScalar::new(z.im, z.re)] {
            let inverse = ComplexScalar::new(1.0, 0.0) / point;
            assert!(inverse.re == 0.0 || inverse.im == 0.0);
            assert!(!stable_gpu_range(&coefficients, &[point], 1.0));
        }
    }

    #[test]
    fn stable_bound_mellin_slope_does_not_overflow_before_scaling() {
        let start = 2f32.powi(127);
        let samples = [4.0, 0.0].map(|x| ComplexScalar::new(x, 0.0));
        let grid = MellinLogGrid::new(start, 0.25, samples.to_vec()).unwrap();
        let s = ComplexScalar::default();
        let plan = MellinEvalPlan::many(start, 0.25, &[s]).unwrap();
        let value = ComplexScalar::new(0.5, 0.0);
        let slope = ComplexScalar::new(2f32.powi(126), 0.0);
        assert_eq!(
            plan.evaluate_with_derivative_stable(&grid.weighted)
                .unwrap(),
            (vec![value], vec![slope])
        );
        assert_eq!(
            grid.evaluate_with_derivative_stable(s).unwrap(),
            (value, slope)
        );
        assert_eq!(grid.evaluate_with_derivative(s).unwrap(), (value, slope));
        assert_eq!(
            grid.evaluate_with_series_with_derivative(s, &grid.weighted)
                .unwrap(),
            (value, slope)
        );
    }

    #[test]
    fn stable_bound_includes_exact_maximum_slope_at_unit_radius() {
        let coefficients = [0.0, 2f32.powi(127), 2f32.powi(126) - 2f32.powi(103), 0.0]
            .map(|x| ComplexScalar::new(x, 0.0));
        let plan = MellinEvalPlan::vertical_line(0.0, 1.0, 0.0, &[0.0]).unwrap();
        assert!(!plan.allows_stable_gpu(&coefficients));
        let (_, d) = plan.evaluate_with_derivative_stable(&coefficients).unwrap();
        assert_eq!(d[0].re, Scalar::MAX);
        assert_eq!(
            evaluate_weighted_series_with_derivative_stable(&coefficients, plan.z_points[0])
                .unwrap()
                .1
                .re,
            Scalar::MAX
        );
    }

    #[test]
    fn stable_bound_includes_mellin_slope_rescaling() {
        let coefficients = [
            0.0,
            2_097_153.0 * 2f32.powi(99),
            0.25 * 2f32.powi(97),
            4_194_303.5 * 2f32.powi(97),
            8_388_609.0 * 2f32.powi(92),
            0.0,
        ]
        .map(|x| ComplexScalar::new(x, 0.0));
        let plan = MellinEvalPlan::vertical_line(0.0, 4.0, 2f32.ln() / 4.0, &[0.0]).unwrap();
        // P and P' fit, but the two factors of log_step make dM/ds = 2^128.
        assert_eq!(plan.z_points[0].re, 2.0);
        assert!(plan.evaluate_stable(&coefficients).is_ok());
        assert_non_finite_output(
            plan.evaluate_with_derivative_stable(&coefficients),
            "Mellin derivative",
            0,
        );
        assert!(!plan.allows_stable_gpu(&coefficients));
    }

    #[test]
    fn stable_bound_checks_a_small_rotation_before_mellin_rescaling() {
        let coefficients = [0.0, 0.0, 2f32.powi(-100), 0.0].map(|x| ComplexScalar::new(x, 0.0));
        let plan =
            MellinEvalPlan::vertical_line(0.0, 2f32.powi(64), 0.0, &[2f32.powi(-94)]).unwrap();
        assert!((plan.z_points[0] * coefficients[2] * 2.0).im.is_subnormal());
        let (_, d) = plan.evaluate_with_derivative_stable(&coefficients).unwrap();
        assert_eq!(d[0].im, 1.0);
        assert!(!plan.allows_stable_gpu(&coefficients));
    }

    #[test]
    fn stable_routing_checks_contraction_before_prefactor_amplification() {
        let u = Scalar::MIN_POSITIVE;
        let samples = [0.0, 1.5 * u, 0.0].map(|x| ComplexScalar::new(x, 0.0));
        let grid = MellinLogGrid::new(-126.0, 1.0, samples.to_vec()).unwrap();
        let plan = MellinEvalPlan::vertical_line(-126.0, 1.0, -2f32.ln(), &[0.0]).unwrap();
        assert!((plan.z_points[0] * samples[1]).re.is_subnormal());
        let (values, slopes) = plan
            .evaluate_with_derivative_stable(&grid.weighted)
            .unwrap();
        assert!((values[0].re - 0.75).abs() < 1e-5);
        assert!((slopes[0].re + 93.75).abs() < 1e-3);
        assert!(!plan.allows_stable_gpu(&grid.weighted));
        // Even a normal coefficient can cross the threshold after several steps.
        let mut sparse = [ComplexScalar::default(); 128];
        sparse[127].re = 1.0;
        assert!(!plan.allows_stable_gpu(&sparse));
    }

    #[test]
    fn stable_routing_checks_rotated_inverse_components() {
        let c = ComplexScalar::new(2.5 * Scalar::MIN_POSITIVE, 0.0);
        let z = ComplexScalar::from_polar(2.0, std::f32::consts::FRAC_PI_4);
        assert!((c / z).im.is_subnormal());
        assert!(!stable_gpu_range(&[c, c], &[z], 1.0));
        assert!(stable_gpu_range(&[c * 1.0e8, c * 1.0e8], &[z], 1.0));
    }

    #[test]
    fn stable_routing_avoids_flush_to_zero_and_derivative_overflow() {
        let u = Scalar::MIN_POSITIVE;
        let mut coefficients = [ComplexScalar::default(); 129];
        coefficients[127].re = -1.5 * u;
        coefficients[128].re = u;
        let z = ComplexScalar::new(2.0, 0.0);
        assert!(!stable_gpu_range(&coefficients, &[z], 1.0));
        let (value, slope) =
            evaluate_weighted_series_with_derivative_stable(&coefficients, z).unwrap();
        assert_eq!((value.re, slope.re), (1.0, 65.5));
        // A shorter polynomial may have safe powers but unsafe scaled terms.
        assert!(!stable_gpu_range(&coefficients[120..], &[z], 1.0));

        let large = [-3.0, -8.0, 4.0].map(|x| ComplexScalar::new(x * 2f32.powi(124), 0.0));
        assert!(!stable_gpu_range(
            &large,
            &[ComplexScalar::new(3.0, 0.0)],
            1.0
        ));
        let mut padded = [ComplexScalar::default(); 129];
        padded[1].re = Scalar::from_bits(1);
        assert!(!stable_gpu_range(&padded, &[z], 1.0));
        padded[1].re = 1.0;
        assert!(stable_gpu_range(&padded, &[z], 1.0));
    }

    #[cfg(feature = "wgpu")]
    #[test]
    fn stable_gpu_subset_reports_the_original_point() {
        use crate::mellin_wgpu::MellinGpuError;
        let overflow = MellinGpuError::NonFiniteOutput {
            index: 0,
            re: Scalar::INFINITY,
            im: 0.0,
        };
        assert!(matches!(
            map_subset_error(overflow, &[1]),
            MellinError::Gpu(MellinGpuError::NonFiniteOutput { index: 1, .. })
        ));
        let bad = [1.0, 1.0, Scalar::NAN, 1.0, 0.0].map(|x| ComplexScalar::new(x, 0.0));
        assert!(matches!(
            stable_gpu_coefficients(&bad),
            Err(MellinError::Gpu(MellinGpuError::NonFiniteInput {
                index: 2,
                ..
            }))
        ));
        let large = [0.0, 0.0, 2f32.powi(127), 0.0].map(|x| ComplexScalar::new(x, 0.0));
        let plan = MellinEvalPlan::vertical_line(0.0, 1.0, -4f32.ln(), &[0.0]).unwrap();
        assert!(!plan.allows_stable_gpu(&large));
        let (values, slopes) = plan.evaluate_with_derivative_stable(&large).unwrap();
        assert_eq!(values[0].re, 2f32.powi(123));
        assert_eq!(slopes[0].re, 2f32.powi(124));
        assert!(matches!(
            weighted_series_derivative_coeffs(&large),
            Err(MellinError::Gpu(MellinGpuError::NonFiniteInput {
                index: 2,
                kind: "weighted derivative coefficient",
                ..
            }))
        ));
    }

    #[test]
    fn stable_mellin_interior_sample_survives_zero_padding() {
        let s = ComplexScalar::new(1.0, 0.0);
        let expected = ComplexScalar::new(1f32.exp(), 0.0);
        let plan = MellinEvalPlan::vertical_line(0.0, 1.0, 1.0, &[0.0]).unwrap();
        for len in [3, 100] {
            let mut samples = vec![ComplexScalar::new(0.0, 0.0); len];
            samples[1] = ComplexScalar::new(1.0, 0.0);
            let grid = MellinLogGrid::new(0.0, 1.0, samples).unwrap();
            let weighted = grid.weighted_series().unwrap();
            assert_eq!(weighted.len(), len);
            assert_eq!(grid.evaluate(s).unwrap(), expected);
            assert_eq!(grid.evaluate_stable(s).unwrap(), expected);
            assert_eq!(
                grid.evaluate_with_derivative_stable(s).unwrap(),
                (expected, expected)
            );
            assert_eq!(plan.evaluate_stable(&weighted).unwrap(), vec![expected]);
            assert_eq!(
                plan.evaluate_with_derivative_stable(&weighted).unwrap(),
                (vec![expected], vec![expected])
            );
        }
    }

    #[test]
    fn mellin_eval_plan_stable_matches_direct() {
        let log_start = -3.0f32;
        let log_step = 0.25f32;
        let len = 64usize;
        let grid = MellinLogGrid::from_function(log_start, log_step, len, exp_decay).unwrap();
        let weighted = grid.weighted_series().unwrap();

        let s_values = vec![
            ComplexScalar::new(2.0, 0.0),
            ComplexScalar::new(1.5, 0.2),
            ComplexScalar::new(0.8, -0.7),
        ];
        let plan = MellinEvalPlan::many(log_start, log_step, &s_values).unwrap();

        let direct = plan.evaluate(&weighted).unwrap();
        let stable = plan.evaluate_stable(&weighted).unwrap();
        for idx in 0..direct.len() {
            let diff = (direct[idx] - stable[idx]).norm();
            assert!(diff < 1e-5, "idx={} diff={}", idx, diff);
        }

        let (direct_v, direct_d) = plan.evaluate_with_derivative(&weighted).unwrap();
        let (stable_v, stable_d) = plan.evaluate_with_derivative_stable(&weighted).unwrap();
        for idx in 0..direct_v.len() {
            let diff_v = (direct_v[idx] - stable_v[idx]).norm();
            let diff_d = (direct_d[idx] - stable_d[idx]).norm();
            assert!(diff_v < 1e-5, "idx={} diff={}", idx, diff_v);
            assert!(diff_d < 1e-5, "idx={} diff={}", idx, diff_d);
        }
    }

    #[test]
    fn mellin_log_grid_stable_plan_gpu_fallback_matches_cpu() {
        let log_start = -3.0f32;
        let log_step = 0.25f32;

        let s_values = vec![
            ComplexScalar::new(2.0, 0.0),
            ComplexScalar::new(1.5, 0.2),
            ComplexScalar::new(0.8, -0.7),
        ];
        let plan = MellinEvalPlan::many(log_start, log_step, &s_values).unwrap();

        // The long tail intentionally forces CPU fallback. The shorter
        // lattice still exercises inverse dispatch on a working adapter.
        for (len, gpu_eligible) in [(64usize, false), (26, true)] {
            let grid = MellinLogGrid::from_function(log_start, log_step, len, exp_decay).unwrap();
            let weighted = grid.weighted_series().unwrap();
            assert_eq!(plan.allows_stable_gpu(&weighted), gpu_eligible);
            let cpu_values = plan.evaluate_stable(&weighted).unwrap();
            let routed_values = grid.evaluate_plan_stable(&plan).unwrap();
            for idx in 0..cpu_values.len() {
                let diff = (cpu_values[idx] - routed_values[idx]).norm();
                assert!(diff < 1e-4, "idx={} diff={}", idx, diff);
            }

            let (cpu_v, cpu_d) = plan.evaluate_with_derivative_stable(&weighted).unwrap();
            let (routed_v, routed_d) = grid.evaluate_plan_with_derivative_stable(&plan).unwrap();
            for idx in 0..cpu_v.len() {
                let diff_v = (cpu_v[idx] - routed_v[idx]).norm();
                let diff_d = (cpu_d[idx] - routed_d[idx]).norm();
                assert!(diff_v < 1e-4, "idx={} value diff={}", idx, diff_v);
                assert!(diff_d < 1e-4, "idx={} deriv diff={}", idx, diff_d);
            }
        }
    }

    #[test]
    fn mellin_log_grid_derivative_matches_direct_series() {
        let log_start = -3.0f32;
        let log_step = 0.08f32;
        let len = 120usize;
        let grid = MellinLogGrid::from_function(log_start, log_step, len, exp_decay).unwrap();

        let s = ComplexScalar::new(0.9, 0.4);
        let (value, deriv) = grid.evaluate_with_derivative(s).unwrap();

        let (direct, direct_deriv) = {
            let mut value_acc = ComplexScalar::new(0.0, 0.0);
            let mut deriv_acc = ComplexScalar::new(0.0, 0.0);
            for (idx, (&sample, &w)) in grid.samples().iter().zip(grid.weights().iter()).enumerate()
            {
                let t = log_start + log_step * idx as Scalar;
                let t_c = ComplexScalar::new(t, 0.0);
                let kernel = (s * t_c).exp();
                let term = sample * w * kernel;
                value_acc += term;
                deriv_acc += term * t_c;
            }
            let step = ComplexScalar::new(log_step, 0.0);
            (value_acc * step, deriv_acc * step)
        };

        assert!((value - direct).norm() < 1e-6);
        assert!((deriv - direct_deriv).norm() < 1e-6);
    }

    #[test]
    fn mellin_eval_plan_derivative_matches_grid_plan_api() {
        let log_start = -3.0f32;
        let log_step = 0.08f32;
        let len = 120usize;
        let grid = MellinLogGrid::from_function(log_start, log_step, len, exp_decay).unwrap();
        let weighted = grid.weighted_series().unwrap();

        let s_values = vec![
            ComplexScalar::new(0.7, -0.3),
            ComplexScalar::new(1.0, 0.1),
            ComplexScalar::new(1.2, 0.6),
        ];
        let plan = MellinEvalPlan::many(log_start, log_step, &s_values).unwrap();
        let (plan_values, plan_derivs) = plan.evaluate_with_derivative(&weighted).unwrap();
        let (grid_values, grid_derivs) = grid.evaluate_plan_with_derivative(&plan).unwrap();
        let deriv_tol = if cfg!(feature = "wgpu") { 2.5e-6 } else { 1e-6 };

        assert_eq!(plan_values.len(), grid_values.len());
        assert_eq!(plan_derivs.len(), grid_derivs.len());
        for idx in 0..plan_values.len() {
            let value_diff = (plan_values[idx] - grid_values[idx]).norm();
            let deriv_diff = (plan_derivs[idx] - grid_derivs[idx]).norm();
            assert!(value_diff < 1e-6, "idx={} value diff={}", idx, value_diff);
            assert!(
                deriv_diff < deriv_tol,
                "idx={} deriv diff={}",
                idx,
                deriv_diff
            );
        }
    }

    #[test]
    fn mellin_log_grid_hilbert_inner_product_matches_closed_form() {
        let log_start = -1.0f32;
        let log_step = 0.01f32;
        let len = 201usize; // covers [-1, 1] in the log domain
        let p = 0.3f32;
        let q = -0.1f32;

        let f_grid = MellinLogGrid::from_function(log_start, log_step, len, |x| {
            ComplexScalar::new(x.powf(p), 0.0)
        })
        .unwrap();
        let g_grid = MellinLogGrid::from_function(log_start, log_step, len, |x| {
            ComplexScalar::new(x.powf(q), 0.0)
        })
        .unwrap();

        let ip = f_grid.hilbert_inner_product(&g_grid).unwrap();
        let (a, b) = f_grid.support();
        let exponent = p + q;
        let expected = (b.powf(exponent) - a.powf(exponent)) / exponent;
        let diff = (ip - ComplexScalar::new(expected, 0.0)).norm();
        assert!(diff < 5e-3, "diff={} ip={} expected={}", diff, ip, expected);

        let norm = f_grid.hilbert_norm().unwrap();
        let norm_sq = (b.powf(2.0 * p) - a.powf(2.0 * p)) / (2.0 * p);
        let expected_norm = norm_sq.sqrt();
        assert!(
            (norm - expected_norm).abs() < 5e-3,
            "norm={} expected={}",
            norm,
            expected_norm
        );
    }

    #[test]
    fn sample_log_uniform_exp_decay_scaled_matches_rate_one() {
        let log_start = -3.0f32;
        let log_step = 0.1f32;
        let len = 32usize;
        let base = sample_log_uniform_exp_decay(log_start, log_step, len).unwrap();
        let scaled = sample_log_uniform_exp_decay_scaled(log_start, log_step, len, 1.0).unwrap();
        assert_eq!(base.len(), scaled.len());
        for (idx, (lhs, rhs)) in base.iter().zip(scaled.iter()).enumerate() {
            let diff = (*lhs - *rhs).norm();
            assert!(diff < 1e-6, "idx={} diff={}", idx, diff);
        }
    }

    #[test]
    fn mellin_eval_plan_mesh_matches_grid_evaluate_mesh() {
        let log_start = -3.0f32;
        let log_step = 0.05f32;
        let len = 256usize;
        let grid = MellinLogGrid::from_function(log_start, log_step, len, exp_decay).unwrap();
        let weighted = grid.weighted_series().unwrap();

        let real_values = vec![0.8f32, 1.3];
        let imag_values = vec![-0.5f32, 0.0, 0.4];
        let plan = MellinEvalPlan::mesh(log_start, log_step, &real_values, &imag_values).unwrap();
        assert_eq!(plan.shape(), (real_values.len(), imag_values.len()));

        let via_plan = plan.evaluate(&weighted).unwrap();
        let via_grid = grid.evaluate_mesh(&real_values, &imag_values).unwrap();
        assert_eq!(via_plan.len(), via_grid.len());
        for (idx, (lhs, rhs)) in via_plan.iter().zip(via_grid.iter()).enumerate() {
            let diff = (*lhs - *rhs).norm();
            assert!(diff < 1e-6, "idx={} diff={}", idx, diff);
        }
    }

    #[test]
    fn mellin_log_grid_mesh_magnitude_matches_complex_norm() {
        let log_start = -3.0f32;
        let log_step = 0.05f32;
        let len = 256usize;
        let grid = MellinLogGrid::from_function(log_start, log_step, len, exp_decay).unwrap();

        let real_values = vec![0.8f32, 1.3];
        let imag_values = vec![-0.5f32, 0.0, 0.4];
        let mags = grid
            .evaluate_mesh_magnitude(&real_values, &imag_values)
            .unwrap();
        let complex = grid.evaluate_mesh(&real_values, &imag_values).unwrap();
        assert_eq!(mags.len(), complex.len());
        for (idx, (mag, value)) in mags.iter().zip(complex.iter()).enumerate() {
            let diff = (*mag - value.norm()).abs();
            assert!(diff < 1e-6, "idx={} diff={}", idx, diff);
        }
    }

    #[test]
    fn mellin_eval_plan_reports_prefactor_overflow_index() {
        let plan = MellinEvalPlan::many(
            1.0,
            1.0,
            &[ComplexScalar::new(0.0, 0.0), ComplexScalar::new(1.0, 0.0)],
        )
        .unwrap();
        let weighted = [ComplexScalar::new(Scalar::MAX, 0.0)];

        assert_non_finite_output(plan.evaluate(&weighted), "Mellin value", 1);
        assert_non_finite_output(plan.evaluate_stable(&weighted), "Mellin value", 1);
    }

    #[test]
    fn mellin_eval_plan_rejects_internal_length_mismatch() {
        let plan = MellinEvalPlan::many(0.0, 1.0, &[ComplexScalar::new(0.0, 0.0)]).unwrap();
        assert!(matches!(
            plan.apply_prefactors(Vec::new(), &[]),
            Err(MellinError::SampleLengthMismatch {
                expected: 1,
                got: 0
            })
        ));
        assert!(matches!(
            plan.apply_prefactors_with_derivative(
                vec![ComplexScalar::new(1.0, 0.0)],
                Vec::new(),
                &[]
            ),
            Err(MellinError::SampleLengthMismatch {
                expected: 1,
                got: 0
            })
        ));
    }

    #[test]
    fn mellin_grid_rejects_derivative_overflow_after_finite_series() {
        let grid =
            MellinLogGrid::new(Scalar::MAX, 1.0, vec![ComplexScalar::new(2.0, 0.0)]).unwrap();
        let s = ComplexScalar::new(0.0, 0.0);

        assert_eq!(grid.evaluate(s).unwrap(), ComplexScalar::new(2.0, 0.0));
        assert_non_finite_output(grid.evaluate_with_derivative(s), "Mellin derivative", 0);
        assert_non_finite_output(
            grid.evaluate_with_derivative_stable(s),
            "Mellin derivative",
            0,
        );
    }

    #[test]
    fn mellin_grid_rejects_unrepresentable_magnitude() {
        let grid = MellinLogGrid::new(0.0, 1.0, vec![ComplexScalar::new(3.0e38, 3.0e38)]).unwrap();
        let s = ComplexScalar::new(0.0, 0.0);

        assert!(grid.evaluate(s).is_ok());
        assert_non_finite_scalar_output(grid.evaluate_magnitude(s), "Mellin magnitude", 0);
        let plan = MellinEvalPlan::many(0.0, 1.0, &[s]).unwrap();
        assert_non_finite_scalar_output(
            plan.evaluate_log_magnitude(&grid.weighted, 1.0e-6),
            "Mellin magnitude",
            0,
        );
    }

    #[test]
    fn mellin_hilbert_product_rejects_overflow() {
        let grid =
            MellinLogGrid::new(0.0, 1.0, vec![ComplexScalar::new(Scalar::MAX, 0.0)]).unwrap();
        assert_non_finite_output(
            grid.hilbert_inner_product(&grid),
            "Hilbert inner product",
            0,
        );
    }

    #[test]
    fn mellin_training_loss_matches_grids_with_different_windows() {
        let samples = vec![ComplexScalar::new(1.0, 0.0); 4];
        let grid = MellinLogGrid::new(0.0, 0.25, samples.clone()).unwrap();
        let target =
            MellinLogGrid::new_with_window(0.0, 0.25, samples, LogLatticeWindow::Hann, false)
                .unwrap();
        let plan = MellinEvalPlan::many(0.0, 0.25, &[ComplexScalar::new(0.0, 0.0)]).unwrap();

        let actual_error =
            grid.evaluate_plan(&plan).unwrap()[0] - target.evaluate_plan(&plan).unwrap()[0];
        let (loss, grad) = grid.l2_loss_grad_plan_match_grid(&plan, &target).unwrap();

        assert!((loss - actual_error.norm_sqr()).abs() < 1.0e-6);
        assert!(grad.iter().any(|value| value.norm() > 0.0));
    }

    #[test]
    fn mellin_training_complex_gradient_matches_finite_difference() {
        let log_start = -0.2;
        let log_step = 0.15;
        let samples = vec![
            ComplexScalar::new(0.3, -0.2),
            ComplexScalar::new(-0.1, 0.4),
            ComplexScalar::new(0.2, 0.1),
        ];
        let target = MellinLogGrid::new_with_window(
            log_start,
            log_step,
            vec![
                ComplexScalar::new(-0.2, 0.1),
                ComplexScalar::new(0.5, -0.3),
                ComplexScalar::new(0.1, 0.2),
            ],
            LogLatticeWindow::Hann,
            false,
        )
        .unwrap();
        let plan = MellinEvalPlan::many(
            log_start,
            log_step,
            &[ComplexScalar::new(0.3, 0.2), ComplexScalar::new(0.7, -0.4)],
        )
        .unwrap();
        let grid = MellinLogGrid::new(log_start, log_step, samples.clone()).unwrap();
        let (_, grad) = grid.l2_loss_grad_plan_match_grid(&plan, &target).unwrap();
        let loss_for = |candidate: Vec<ComplexScalar>| {
            MellinLogGrid::new(log_start, log_step, candidate)
                .unwrap()
                .l2_loss_grad_plan_match_grid(&plan, &target)
                .unwrap()
                .0
        };
        let epsilon = 1.0e-3;

        for index in 0..samples.len() {
            let mut plus = samples.clone();
            let mut minus = samples.clone();
            plus[index].re += epsilon;
            minus[index].re -= epsilon;
            let numeric_re = (loss_for(plus) - loss_for(minus)) / (2.0 * epsilon);

            let mut plus = samples.clone();
            let mut minus = samples.clone();
            plus[index].im += epsilon;
            minus[index].im -= epsilon;
            let numeric_im = (loss_for(plus) - loss_for(minus)) / (2.0 * epsilon);

            assert!((grad[index].re - numeric_re).abs() < 2.0e-4);
            assert!((grad[index].im - numeric_im).abs() < 2.0e-4);
        }
    }

    #[test]
    fn mellin_training_rejects_non_finite_loss() {
        let grid =
            MellinLogGrid::new(0.0, 1.0, vec![ComplexScalar::new(Scalar::MAX, 0.0)]).unwrap();
        let target = MellinLogGrid::new(0.0, 1.0, vec![ComplexScalar::new(0.0, 0.0)]).unwrap();
        let plan = MellinEvalPlan::many(0.0, 1.0, &[ComplexScalar::new(0.0, 0.0)]).unwrap();

        assert_non_finite_scalar_output(
            grid.l2_loss_grad_plan_match_grid(&plan, &target),
            "Mellin training squared error",
            0,
        );
    }

    #[test]
    fn mellin_training_step_is_transactional_on_overflow() {
        let mut grid = MellinLogGrid::new(0.0, 1.0, vec![ComplexScalar::new(1.0, 0.0)]).unwrap();
        let target = MellinLogGrid::new(0.0, 1.0, vec![ComplexScalar::new(0.0, 0.0)]).unwrap();
        let plan = MellinEvalPlan::many(0.0, 1.0, &[ComplexScalar::new(0.0, 0.0)]).unwrap();
        let samples_before = grid.samples.clone();
        let weighted_before = grid.weighted.clone();

        assert_non_finite_output(
            grid.train_step_l2_plan_match_grid(&plan, &target, Scalar::MAX),
            "Mellin training sample",
            0,
        );
        assert_eq!(grid.samples, samples_before);
        assert_eq!(grid.weighted, weighted_before);
    }

    #[test]
    fn mellin_training_step_is_transactional_on_weighted_overflow() {
        let samples = vec![ComplexScalar::new(0.0, 0.0); 4];
        let mut grid =
            MellinLogGrid::new_with_window(0.0, 1.0, samples, LogLatticeWindow::Hann, true)
                .unwrap();
        let target = MellinLogGrid::new_with_window(
            0.0,
            1.0,
            vec![ComplexScalar::new(1.0, 0.0); 4],
            LogLatticeWindow::Hann,
            true,
        )
        .unwrap();
        let plan = MellinEvalPlan::many(0.0, 1.0, &[ComplexScalar::new(0.0, 0.0)]).unwrap();
        let samples_before = grid.samples.clone();
        let weighted_before = grid.weighted.clone();

        assert!(matches!(
            grid.train_step_l2_plan_match_grid(&plan, &target, Scalar::MAX / 10.0),
            Err(MellinError::ZSpace(ZSpaceError::NonFiniteWeightedCoeff {
                index: 1,
                ..
            }))
        ));
        assert_eq!(grid.samples, samples_before);
        assert_eq!(grid.weighted, weighted_before);
    }

    #[test]
    fn mellin_training_step_commits_samples_and_weights_together() {
        let mut grid = MellinLogGrid::new(0.0, 1.0, vec![ComplexScalar::new(1.0, 0.0)]).unwrap();
        let target = MellinLogGrid::new(0.0, 1.0, vec![ComplexScalar::new(0.0, 0.0)]).unwrap();
        let plan = MellinEvalPlan::many(0.0, 1.0, &[ComplexScalar::new(0.0, 0.0)]).unwrap();

        let loss = grid
            .train_step_l2_plan_match_grid(&plan, &target, 0.25)
            .unwrap();

        assert!((loss - 1.0).abs() < 1.0e-6);
        assert!((grid.samples[0].re - 0.5).abs() < 1.0e-6);
        assert_eq!(grid.samples, grid.weighted);
    }

    #[test]
    fn direct_mellin_transform_rejects_non_finite_abscissa() {
        assert!(matches!(
            mellin_transform(
                exp_decay,
                ComplexScalar::new(Scalar::NAN, 0.0),
                (0.1, 1.0),
                8,
            ),
            Err(MellinError::NonFiniteAbscissa { .. })
        ));
    }
}
