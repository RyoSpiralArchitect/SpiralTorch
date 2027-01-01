use js_sys::{Array, Float32Array, Number, Uint32Array};
use st_frac::mellin::{
    sample_log_uniform_exp_decay, sample_log_uniform_exp_decay_scaled, MellinEvalPlan,
    MellinLogGrid,
};
use st_frac::mellin_types::{ComplexScalar, MellinError, MellinResult, Scalar};
use st_frac::zspace::LogLatticeWindow;
use std::sync::{RwLock, RwLockReadGuard};
use wasm_bindgen::prelude::*;

use crate::utils::{js_error, js_u32};

fn host_buffer<T>(len: usize) -> Result<Vec<T>, JsValue> {
    let mut buffer = Vec::new();
    buffer
        .try_reserve_exact(len)
        .map_err(|_| js_error("Mellin array does not fit in memory"))?;
    Ok(buffer)
}

// Do not call subarray on a user's subclass: Symbol.species may run
// arbitrary constructor code and overwrite samples in the shared buffer.
fn input_view(buffer: &Float32Array) -> Result<Float32Array, JsValue> {
    let v = crate::utils::typed_view(buffer.as_ref(), "Float32Array", "Mellin input")?;
    if v.count == 0 {
        // Length alone cannot distinguish a valid empty view from an
        // invalid one. Use the built-in validator without consulting
        // subclass methods, iterating the values, or invoking species.
        let empty = Float32Array::new_with_length(0);
        let values = js_sys::Reflect::get(empty.as_ref(), &JsValue::from_str("values"))?
            .dyn_into::<js_sys::Function>()?;
        values
            .call0(buffer.as_ref())
            .map_err(|_| js_error("Mellin input is detached or out of bounds"))?;
        return Ok(empty);
    }
    Ok(Float32Array::new_with_byte_offset_and_length(
        &v.buffer, v.offset, v.count,
    ))
}

fn check_plan(grid: Option<&WasmMellinLogGrid>, len: usize) -> MellinResult<()> {
    match grid {
        Some(grid) => grid.read_grid().check_plan_size(len),
        None => MellinEvalPlan::check_plan_size(len),
    }
}

fn line_input(
    buffer: &Float32Array,
    grid: Option<&WasmMellinLogGrid>,
) -> Result<Vec<f32>, JsValue> {
    let view = input_view(buffer)?;
    check_plan(grid, view.length() as usize).map_err(js_error)?;
    copy_axis(&view)
}

fn mesh_input(
    re: &Float32Array,
    im: &Float32Array,
    grid: Option<&WasmMellinLogGrid>,
) -> Result<(Vec<f32>, Vec<f32>), JsValue> {
    let re = input_view(re)?;
    let im = input_view(im)?;
    let n = (re.length() as usize)
        .checked_mul(im.length() as usize)
        .ok_or_else(|| js_error(MellinError::InvalidRange))?;
    check_plan(grid, n).map_err(js_error)?;
    Ok((copy_axis(&re)?, copy_axis(&im)?))
}

fn copy_axis(buffer: &Float32Array) -> Result<Vec<f32>, JsValue> {
    let len = buffer.length() as usize;
    let mut host = host_buffer(len)?;
    host.resize(len, 0.);
    buffer.copy_to(&mut host);
    Ok(host)
}

// Bound staging in both directions. The plan, grid and two derivative
// outputs may still occupy linear memory when the JS copies are made.
const COMPLEX_BLOCK: usize = 512;

fn interleaved_to_complex(
    buffer: &Float32Array,
    check: impl FnOnce(usize) -> MellinResult<()>,
) -> Result<Vec<ComplexScalar>, JsValue> {
    let buffer = input_view(buffer)?;
    let len = buffer.length() as usize;
    if !len.is_multiple_of(2) {
        return Err(js_error(
            "expected interleaved complex Float32Array (re, im, ...)",
        ));
    }
    check(len / 2).map_err(js_error)?;
    let mut values = host_buffer(len / 2)?;
    let mut scratch = [0f32; 2 * COMPLEX_BLOCK];
    for start in (0..len).step_by(scratch.len()) {
        let count = scratch.len().min(len - start);
        buffer
            .subarray(start as u32, (start + count) as u32)
            .copy_to(&mut scratch[..count]);
        let (pairs, rest) = scratch[..count].as_chunks::<2>();
        debug_assert!(rest.is_empty());
        values.extend(pairs.iter().map(|&[re, im]| ComplexScalar::new(re, im)));
    }
    Ok(values)
}

fn scalar_array(values: &[Scalar]) -> Float32Array {
    Float32Array::from(values)
}

fn complex_array(values: &[ComplexScalar]) -> Float32Array {
    // Two floats per element fit in u32 for every valid wasm32 slice.
    let out = Float32Array::new_with_length((values.len() * 2) as u32);
    let mut scratch = [0f32; 2 * COMPLEX_BLOCK];
    let mut start = 0;
    for block in values.chunks(COMPLEX_BLOCK) {
        let span = &mut scratch[..2 * block.len()];
        let (pairs, rest) = span.as_chunks_mut::<2>();
        debug_assert!(rest.is_empty());
        for (pair, z) in pairs.iter_mut().zip(block) {
            *pair = [z.re, z.im];
        }
        let end = start + span.len() as u32;
        out.subarray(start, end).copy_from(span);
        start = end;
    }
    out
}

fn complex_point(buffer: &Float32Array) -> Result<ComplexScalar, JsValue> {
    let buffer = input_view(buffer)?;
    if buffer.length() != 2 {
        return Err(js_error("expected complex point [re, im]"));
    }
    let mut point = [0.; 2];
    buffer.copy_to(&mut point);
    Ok(ComplexScalar::new(point[0], point[1]))
}

fn complex_pair_arrays(values: &[ComplexScalar], derivatives: &[ComplexScalar]) -> Array {
    let out = Array::new();
    out.push(&complex_array(values));
    out.push(&complex_array(derivatives));
    out
}

fn parse_log_lattice_window(window: &str) -> Result<LogLatticeWindow, JsValue> {
    match window.to_ascii_lowercase().as_str() {
        "rect" | "rectangular" | "none" => Ok(LogLatticeWindow::Rectangular),
        "hann" => Ok(LogLatticeWindow::Hann),
        "tukey" => Ok(LogLatticeWindow::Tukey),
        "blackman" => Ok(LogLatticeWindow::Blackman),
        other => Err(js_error(&format!(
            "unknown window '{other}', expected 'rectangular', 'hann', 'tukey', or 'blackman'"
        ))),
    }
}

#[wasm_bindgen]
pub struct WasmMellinEvalPlan {
    plan: MellinEvalPlan,
}

#[wasm_bindgen]
impl WasmMellinEvalPlan {
    #[wasm_bindgen(js_name = many)]
    pub fn many(
        log_start: Scalar,
        log_step: Scalar,
        s_values: &Float32Array,
    ) -> Result<Self, JsValue> {
        let s_values = interleaved_to_complex(s_values, MellinEvalPlan::check_plan_size)?;
        let plan = MellinEvalPlan::many(log_start, log_step, &s_values).map_err(js_error)?;
        Ok(Self { plan })
    }

    #[wasm_bindgen(js_name = verticalLine)]
    pub fn vertical_line(
        log_start: Scalar,
        log_step: Scalar,
        real: Scalar,
        imag_values: &Float32Array,
    ) -> Result<Self, JsValue> {
        let imag_values = line_input(imag_values, None)?;
        let plan = MellinEvalPlan::vertical_line(log_start, log_step, real, &imag_values)
            .map_err(js_error)?;
        Ok(Self { plan })
    }

    #[wasm_bindgen(js_name = mesh)]
    pub fn mesh(
        log_start: Scalar,
        log_step: Scalar,
        real_values: &Float32Array,
        imag_values: &Float32Array,
    ) -> Result<Self, JsValue> {
        let (real_values, imag_values) = mesh_input(real_values, imag_values, None)?;
        let plan = MellinEvalPlan::mesh(log_start, log_step, &real_values, &imag_values)
            .map_err(js_error)?;
        Ok(Self { plan })
    }

    #[wasm_bindgen(getter, js_name = logStart)]
    pub fn log_start(&self) -> Scalar {
        self.plan.log_start()
    }

    #[wasm_bindgen(getter, js_name = logStep)]
    pub fn log_step(&self) -> Scalar {
        self.plan.log_step()
    }

    pub fn len(&self) -> usize {
        self.plan.len()
    }

    pub fn shape(&self) -> Uint32Array {
        let (rows, cols) = self.plan.shape();
        Uint32Array::from(&[rows as u32, cols as u32][..])
    }
}

#[wasm_bindgen]
pub struct WasmMellinLogGrid {
    grid: RwLock<MellinLogGrid>,
}

// Keep Rust callers on the original usize signatures. Only the JS
// boundary needs to inspect a number before wasm-bindgen narrows it.
impl WasmMellinLogGrid {
    fn read_grid(&self) -> RwLockReadGuard<'_, MellinLogGrid> {
        self.grid
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    /// Keep the native receiver and function item type stable while
    /// permitting JavaScript to pass a single handle as both arguments.
    pub fn train_step_match_grid_plan(
        &mut self,
        plan: &WasmMellinEvalPlan,
        target: &WasmMellinLogGrid,
        lr: Scalar,
    ) -> Result<Scalar, JsValue> {
        self.js_train_step_match_grid_plan(plan, target, lr)
    }

    pub fn exp_decay(
        log_start: Scalar,
        log_step: Scalar,
        len: usize,
        window: &str,
        preserve_sum: bool,
    ) -> Result<Self, JsValue> {
        Self::exp_decay_scaled(log_start, log_step, len, 1., window, preserve_sum)
    }

    pub fn exp_decay_scaled(
        log_start: Scalar,
        log_step: Scalar,
        len: usize,
        rate: Scalar,
        window: &str,
        preserve_sum: bool,
    ) -> Result<Self, JsValue> {
        let window = parse_log_lattice_window(window)?;
        let grid =
            MellinLogGrid::exp_decay_scaled(log_start, log_step, len, rate, window, preserve_sum)
                .map_err(js_error)?;
        Ok(Self {
            grid: RwLock::new(grid),
        })
    }
}

#[wasm_bindgen]
impl WasmMellinLogGrid {
    #[wasm_bindgen(constructor)]
    pub fn new(
        log_start: Scalar,
        log_step: Scalar,
        samples: &Float32Array,
    ) -> Result<Self, JsValue> {
        let samples = interleaved_to_complex(samples, MellinLogGrid::check_sample_count)?;
        let grid = MellinLogGrid::new(log_start, log_step, samples).map_err(js_error)?;
        Ok(Self {
            grid: RwLock::new(grid),
        })
    }

    #[wasm_bindgen(js_name = newWithWindow)]
    pub fn new_with_window(
        log_start: Scalar,
        log_step: Scalar,
        samples: &Float32Array,
        window: &str,
        preserve_sum: bool,
    ) -> Result<Self, JsValue> {
        let samples = interleaved_to_complex(samples, MellinLogGrid::check_sample_count)?;
        let window = parse_log_lattice_window(window)?;
        let grid =
            MellinLogGrid::new_with_window(log_start, log_step, samples, window, preserve_sum)
                .map_err(js_error)?;
        Ok(Self {
            grid: RwLock::new(grid),
        })
    }

    #[wasm_bindgen(js_name = expDecay)]
    pub fn exp_decay_js(
        log_start: Scalar,
        log_step: Scalar,
        len: Number,
        window: &str,
        preserve_sum: bool,
    ) -> Result<Self, JsValue> {
        let len = js_u32(len.as_ref(), "Mellin length")? as usize;
        Self::exp_decay(log_start, log_step, len, window, preserve_sum)
    }

    #[wasm_bindgen(js_name = expDecayScaled)]
    pub fn exp_decay_scaled_js(
        log_start: Scalar,
        log_step: Scalar,
        len: Number,
        rate: Scalar,
        window: &str,
        preserve_sum: bool,
    ) -> Result<Self, JsValue> {
        let len = js_u32(len.as_ref(), "Mellin length")? as usize;
        Self::exp_decay_scaled(log_start, log_step, len, rate, window, preserve_sum)
    }

    pub fn len(&self) -> usize {
        self.read_grid().len()
    }

    #[wasm_bindgen(js_name = isEmpty)]
    pub fn is_empty(&self) -> bool {
        self.read_grid().is_empty()
    }

    #[wasm_bindgen(getter, js_name = logStart)]
    pub fn log_start(&self) -> Scalar {
        self.read_grid().log_start()
    }

    #[wasm_bindgen(getter, js_name = logStep)]
    pub fn log_step(&self) -> Scalar {
        self.read_grid().log_step()
    }

    pub fn samples(&self) -> Float32Array {
        complex_array(self.read_grid().samples())
    }

    pub fn weights(&self) -> Float32Array {
        scalar_array(self.read_grid().weights())
    }

    pub fn support(&self) -> Float32Array {
        let (start, end) = self.read_grid().support();
        scalar_array(&[start, end])
    }

    #[wasm_bindgen(js_name = weightedSeries)]
    pub fn weighted_series(&self) -> Result<Float32Array, JsValue> {
        let series = self.read_grid().weighted_series().map_err(js_error)?;
        Ok(complex_array(&series))
    }

    #[wasm_bindgen(js_name = planMany)]
    pub fn plan_many(&self, s_values: &Float32Array) -> Result<WasmMellinEvalPlan, JsValue> {
        let s_values = interleaved_to_complex(s_values, |n| self.read_grid().check_plan_size(n))?;
        let plan = self.read_grid().plan_many(&s_values).map_err(js_error)?;
        Ok(WasmMellinEvalPlan { plan })
    }

    #[wasm_bindgen(js_name = planVerticalLine)]
    pub fn plan_vertical_line(
        &self,
        real: Scalar,
        imag_values: &Float32Array,
    ) -> Result<WasmMellinEvalPlan, JsValue> {
        let imag_values = line_input(imag_values, Some(self))?;
        let plan = self
            .read_grid()
            .plan_vertical_line(real, &imag_values)
            .map_err(js_error)?;
        Ok(WasmMellinEvalPlan { plan })
    }

    #[wasm_bindgen(js_name = planMesh)]
    pub fn plan_mesh(
        &self,
        real_values: &Float32Array,
        imag_values: &Float32Array,
    ) -> Result<WasmMellinEvalPlan, JsValue> {
        let (real_values, imag_values) = mesh_input(real_values, imag_values, Some(self))?;
        let plan = self
            .read_grid()
            .plan_mesh(&real_values, &imag_values)
            .map_err(js_error)?;
        Ok(WasmMellinEvalPlan { plan })
    }

    #[wasm_bindgen(js_name = evaluatePlan)]
    pub fn evaluate_plan(&self, plan: &WasmMellinEvalPlan) -> Result<Float32Array, JsValue> {
        let values = self
            .read_grid()
            .evaluate_plan(&plan.plan)
            .map_err(js_error)?;
        Ok(complex_array(&values))
    }

    #[wasm_bindgen(js_name = evaluatePlanStable)]
    pub fn evaluate_plan_stable(&self, plan: &WasmMellinEvalPlan) -> Result<Float32Array, JsValue> {
        let values = self
            .read_grid()
            .evaluate_plan_stable(&plan.plan)
            .map_err(js_error)?;
        Ok(complex_array(&values))
    }

    #[wasm_bindgen(js_name = evaluatePlanWithDerivative)]
    pub fn evaluate_plan_with_derivative(
        &self,
        plan: &WasmMellinEvalPlan,
    ) -> Result<Array, JsValue> {
        let (values, derivatives) = self
            .read_grid()
            .evaluate_plan_with_derivative(&plan.plan)
            .map_err(js_error)?;
        Ok(complex_pair_arrays(&values, &derivatives))
    }

    #[wasm_bindgen(js_name = evaluatePlanWithDerivativeStable)]
    pub fn evaluate_plan_with_derivative_stable(
        &self,
        plan: &WasmMellinEvalPlan,
    ) -> Result<Array, JsValue> {
        let (values, derivatives) = self
            .read_grid()
            .evaluate_plan_with_derivative_stable(&plan.plan)
            .map_err(js_error)?;
        Ok(complex_pair_arrays(&values, &derivatives))
    }

    #[wasm_bindgen(js_name = evaluatePlanMagnitude)]
    pub fn evaluate_plan_magnitude(
        &self,
        plan: &WasmMellinEvalPlan,
    ) -> Result<Float32Array, JsValue> {
        let values = self
            .read_grid()
            .evaluate_plan_magnitude(&plan.plan)
            .map_err(js_error)?;
        Ok(scalar_array(&values))
    }

    #[wasm_bindgen(js_name = evaluatePlanLogMagnitude)]
    pub fn evaluate_plan_log_magnitude(
        &self,
        plan: &WasmMellinEvalPlan,
        epsilon: Scalar,
    ) -> Result<Float32Array, JsValue> {
        let values = self
            .read_grid()
            .evaluate_plan_log_magnitude(&plan.plan, epsilon)
            .map_err(js_error)?;
        Ok(scalar_array(&values))
    }

    /// With the same grid as target the loss is zero; plan and learning
    /// rate validation still run as for two independent objects.
    #[wasm_bindgen(js_name = trainStepMatchGridPlan)]
    pub fn js_train_step_match_grid_plan(
        &self,
        plan: &WasmMellinEvalPlan,
        target: &WasmMellinLogGrid,
        lr: Scalar,
    ) -> Result<Scalar, JsValue> {
        // Expose shared handles to wasm-bindgen: it rejects aliased &mut
        // and & arguments before Rust can handle a self-target safely.
        let result = {
            let mut grid = self.grid.try_write().map_err(js_error)?;
            if std::ptr::eq(self, target) {
                grid.train_step_l2_plan_match_self(&plan.plan, lr)
            } else {
                let other = target.grid.try_read().map_err(js_error)?;
                grid.train_step_l2_plan_match_grid(&plan.plan, &other, lr)
            }
        };
        result.map_err(js_error)
    }

    pub fn evaluate(&self, s: &Float32Array) -> Result<Float32Array, JsValue> {
        let s = complex_point(s)?;
        let value = self.read_grid().evaluate(s).map_err(js_error)?;
        Ok(complex_array(&[value]))
    }

    #[wasm_bindgen(js_name = evaluateStable)]
    pub fn evaluate_stable(&self, s: &Float32Array) -> Result<Float32Array, JsValue> {
        let s = complex_point(s)?;
        let value = self.read_grid().evaluate_stable(s).map_err(js_error)?;
        Ok(complex_array(&[value]))
    }

    #[wasm_bindgen(js_name = evaluateWithDerivative)]
    pub fn evaluate_with_derivative(&self, s: &Float32Array) -> Result<Array, JsValue> {
        let s = complex_point(s)?;
        let (value, derivative) = self
            .read_grid()
            .evaluate_with_derivative(s)
            .map_err(js_error)?;
        Ok(complex_pair_arrays(&[value], &[derivative]))
    }

    #[wasm_bindgen(js_name = evaluateWithDerivativeStable)]
    pub fn evaluate_with_derivative_stable(&self, s: &Float32Array) -> Result<Array, JsValue> {
        let s = complex_point(s)?;
        let (value, derivative) = self
            .read_grid()
            .evaluate_with_derivative_stable(s)
            .map_err(js_error)?;
        Ok(complex_pair_arrays(&[value], &[derivative]))
    }

    #[wasm_bindgen(js_name = evaluateMany)]
    pub fn evaluate_many(&self, s_values: &Float32Array) -> Result<Float32Array, JsValue> {
        let s_values = interleaved_to_complex(s_values, |n| self.read_grid().check_plan_size(n))?;
        let values = self
            .read_grid()
            .evaluate_many(&s_values)
            .map_err(js_error)?;
        Ok(complex_array(&values))
    }

    #[wasm_bindgen(js_name = evaluateManyStable)]
    pub fn evaluate_many_stable(&self, s_values: &Float32Array) -> Result<Float32Array, JsValue> {
        let s_values = interleaved_to_complex(s_values, |n| self.read_grid().check_plan_size(n))?;
        let values = self
            .read_grid()
            .evaluate_many_stable(&s_values)
            .map_err(js_error)?;
        Ok(complex_array(&values))
    }

    #[wasm_bindgen(js_name = evaluateManyWithDerivative)]
    pub fn evaluate_many_with_derivative(&self, s_values: &Float32Array) -> Result<Array, JsValue> {
        let s_values = interleaved_to_complex(s_values, |n| self.read_grid().check_plan_size(n))?;
        let (values, derivatives) = self
            .read_grid()
            .evaluate_many_with_derivative(&s_values)
            .map_err(js_error)?;
        Ok(complex_pair_arrays(&values, &derivatives))
    }

    #[wasm_bindgen(js_name = evaluateManyWithDerivativeStable)]
    pub fn evaluate_many_with_derivative_stable(
        &self,
        s_values: &Float32Array,
    ) -> Result<Array, JsValue> {
        let s_values = interleaved_to_complex(s_values, |n| self.read_grid().check_plan_size(n))?;
        let (values, derivatives) = self
            .read_grid()
            .evaluate_many_with_derivative_stable(&s_values)
            .map_err(js_error)?;
        Ok(complex_pair_arrays(&values, &derivatives))
    }

    #[wasm_bindgen(js_name = evaluateVerticalLine)]
    pub fn evaluate_vertical_line(
        &self,
        real: Scalar,
        imag_values: &Float32Array,
    ) -> Result<Float32Array, JsValue> {
        let imag_values = line_input(imag_values, Some(self))?;
        let values = self
            .read_grid()
            .evaluate_vertical_line(real, &imag_values)
            .map_err(js_error)?;
        Ok(complex_array(&values))
    }

    #[wasm_bindgen(js_name = evaluateMesh)]
    pub fn evaluate_mesh(
        &self,
        real_values: &Float32Array,
        imag_values: &Float32Array,
    ) -> Result<Float32Array, JsValue> {
        let (real_values, imag_values) = mesh_input(real_values, imag_values, Some(self))?;
        let values = self
            .read_grid()
            .evaluate_mesh(&real_values, &imag_values)
            .map_err(js_error)?;
        Ok(complex_array(&values))
    }

    #[wasm_bindgen(js_name = evaluateMeshMagnitude)]
    pub fn evaluate_mesh_magnitude(
        &self,
        real_values: &Float32Array,
        imag_values: &Float32Array,
    ) -> Result<Float32Array, JsValue> {
        let (real_values, imag_values) = mesh_input(real_values, imag_values, Some(self))?;
        let values = self
            .read_grid()
            .evaluate_mesh_magnitude(&real_values, &imag_values)
            .map_err(js_error)?;
        Ok(scalar_array(&values))
    }

    #[wasm_bindgen(js_name = evaluateMeshLogMagnitude)]
    pub fn evaluate_mesh_log_magnitude(
        &self,
        real_values: &Float32Array,
        imag_values: &Float32Array,
        epsilon: Scalar,
    ) -> Result<Float32Array, JsValue> {
        let (real_values, imag_values) = mesh_input(real_values, imag_values, Some(self))?;
        let values = self
            .read_grid()
            .evaluate_mesh_log_magnitude(&real_values, &imag_values, epsilon)
            .map_err(js_error)?;
        Ok(scalar_array(&values))
    }

    #[wasm_bindgen(js_name = hilbertInnerProduct)]
    pub fn hilbert_inner_product(
        &self,
        other: &WasmMellinLogGrid,
    ) -> Result<Float32Array, JsValue> {
        let ip = self
            .read_grid()
            .hilbert_inner_product(&other.read_grid())
            .map_err(js_error)?;
        Ok(scalar_array(&[ip.re, ip.im]))
    }

    #[wasm_bindgen(js_name = hilbertNorm)]
    pub fn hilbert_norm(&self) -> Result<Scalar, JsValue> {
        self.read_grid().hilbert_norm().map_err(js_error)
    }
}

pub fn mellin_exp_decay_samples(
    log_start: Scalar,
    log_step: Scalar,
    len: usize,
) -> Result<Float32Array, JsValue> {
    let samples = sample_log_uniform_exp_decay(log_start, log_step, len).map_err(js_error)?;
    Ok(complex_array(&samples))
}

pub fn mellin_exp_decay_samples_scaled(
    log_start: Scalar,
    log_step: Scalar,
    len: usize,
    rate: Scalar,
) -> Result<Float32Array, JsValue> {
    let samples =
        sample_log_uniform_exp_decay_scaled(log_start, log_step, len, rate).map_err(js_error)?;
    Ok(complex_array(&samples))
}

#[wasm_bindgen(js_name = mellin_exp_decay_samples)]
pub fn mellin_exp_decay_samples_js(
    log_start: Scalar,
    log_step: Scalar,
    len: Number,
) -> Result<Float32Array, JsValue> {
    let len = js_u32(len.as_ref(), "Mellin length")? as usize;
    mellin_exp_decay_samples(log_start, log_step, len)
}

#[wasm_bindgen(js_name = mellin_exp_decay_samples_scaled)]
pub fn mellin_exp_decay_samples_scaled_js(
    log_start: Scalar,
    log_step: Scalar,
    len: Number,
    rate: Scalar,
) -> Result<Float32Array, JsValue> {
    let len = js_u32(len.as_ref(), "Mellin length")? as usize;
    mellin_exp_decay_samples_scaled(log_start, log_step, len, rate)
}
