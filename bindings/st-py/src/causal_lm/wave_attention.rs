// SPDX-License-Identifier: AGPL-3.0-or-later
//! Transport for one native QKV + wave attention learner.
use super::*;
use crate::tensor::f32le_bytes;
use pyo3::types::{PyDict, PyFloat, PyInt};
use st_nn::causal_lm::{
    CausalLmWaveConfig, CausalLmWaveGuard, CausalLmWavePair, NativeCausalLmWaveAttention as Wave,
    NativeCausalLmWaveContext as WaveContext,
};

#[pyclass(name = "NativeCausalLmWaveAttention", module = "spiraltorch")]
struct PyWaveAttention {
    inner: Wave,
}

#[pyclass(name = "NativeCausalLmWaveContext", module = "spiraltorch")]
struct PyWaveContext(WaveContext);

#[pymethods]
impl PyWaveContext {
    #[getter]
    fn serving_id(&self) -> &str {
        self.0.serving_id()
    }

    #[getter]
    fn geometry_steps(&self) -> u32 {
        self.0.geometry_steps()
    }

    #[getter]
    fn qkv_steps(&self) -> u32 {
        self.0.qkv_steps()
    }

    #[getter]
    fn token_ids(&self) -> Vec<usize> {
        self.0.token_ids().to_vec()
    }

    #[getter]
    fn cache_values(&self) -> usize {
        self.0.cache_values()
    }

    #[getter]
    fn max_cache_values(&self) -> usize {
        self.0.max_cache_values()
    }

    fn logits_f32le<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyBytes>> {
        f32le_bytes(py, self.0.logit_values())
    }

    fn with_suffix(&self, py: Python<'_>, ids: &Bound<'_, PyAny>) -> PyResult<Self> {
        let count = self.0.suffix_input_count(ids.len()?).map_err(error)?;
        let ids = tokens(ids, count)?;
        py.detach(|| self.0.with_suffix(&ids))
            .map(Self)
            .map_err(error)
    }

    /// Probe the suffix alone, holding this context's entire prefix fixed.
    fn probe_suffix_atlas(
        &self,
        py: Python<'_>,
        ids: &Bound<'_, PyAny>,
        target: &Bound<'_, PyAny>,
        alternative: &Bound<'_, PyAny>,
    ) -> PyResult<PyWaveAtlas> {
        let n = sequence_len(ids)?;
        let target = dimension(target)?;
        let alternative = dimension(alternative)?;
        let count = self
            .0
            .suffix_atlas_input_count(n, target, alternative)
            .map_err(error)?;
        let ids = tokens(ids, count)?;
        py.detach(|| self.0.probe_suffix_atlas(&ids, target, alternative))
            .map(PyWaveAtlas)
            .map_err(error)
    }

    fn append(&mut self, py: Python<'_>, token_id: &Bound<'_, PyAny>) -> PyResult<()> {
        let id = dimension(token_id)?;
        py.detach(|| self.0.append(id).map(|_| ())).map_err(error)
    }
}

fn check_scalar(x: &Bound<'_, PyAny>) -> PyResult<()> {
    // Decimal-like objects can underflow inside __float__, before Rust
    // can tell a tiny nonzero rate from an intentional freeze.
    if !x.is_exact_instance_of::<PyFloat>() && !x.is_exact_instance_of::<PyInt>() {
        return Err(pyo3::exceptions::PyTypeError::new_err(
            "wave controls and coefficients require a built-in int or float",
        ));
    }
    Ok(())
}

fn scalar(x: &Bound<'_, PyAny>) -> PyResult<f64> {
    check_scalar(x)?;
    x.extract()
}

fn guard_bound(x: &Bound<'_, PyAny>) -> PyResult<f64> {
    let value = scalar(x)?;
    // Python compares a built-in int to a float without first rounding
    // the integer. In particular 2**53 + 1 must not relax a lower bound.
    if x.is_exact_instance_of::<PyInt>() && !x.eq(value)? {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "integer wave guard bounds must be exactly representable as f64",
        ));
    }
    Ok(value)
}

fn controls(
    geometry_rate: &Bound<'_, PyAny>,
    qkv_rate: &Bound<'_, PyAny>,
    weight_decay: Option<&Bound<'_, PyAny>>,
) -> PyResult<(f32, st_nn::geometry_runtime::AdamWStep)> {
    Wave::checked_controls(
        scalar(geometry_rate)?,
        scalar(qkv_rate)?,
        weight_decay.map(scalar).transpose()?.unwrap_or(0.),
    )
    .map_err(error)
}

fn gradient(py: Python<'_>, g: st_nn::causal_lm::CausalLmWaveGradient) -> PyResult<Py<PyAny>> {
    Ok(gradient_dict(py, g)?.into_any().unbind())
}

fn gradient_dict(
    py: Python<'_>,
    g: st_nn::causal_lm::CausalLmWaveGradient,
) -> PyResult<Bound<'_, PyDict>> {
    let out = PyDict::new(py);
    out.set_item("objective_loss", g.objective_loss)?;
    out.set_item("target_tokens", g.target_tokens)?;
    out.set_item("atlas_volume", g.atlas_volume)?;
    out.set_item("geometry_gradient", g.geometry.data().to_vec())?;
    out.set_item("qkv_shape", g.qkv.shape())?;
    out.set_item("qkv_gradient_f32le", f32le_bytes(py, g.qkv.data())?)?;
    if let Some(contrast) = g.contrast {
        out.set_item(
            "contrast",
            crate::json::json_to_py(py, &serde_json::to_value(contrast).map_err(error)?)?,
        )?;
    }
    Ok(out)
}

#[pyclass(name = "CausalLmWaveAtlas", module = "spiraltorch", frozen)]
struct PyWaveAtlas(st_nn::causal_lm::CausalLmWaveAtlas);

#[pymethods]
impl PyWaveAtlas {
    fn report_json(&self) -> PyResult<String> {
        serde_json::to_string(&self.0).map_err(error)
    }

    fn to_frame(&self, timestamp: &Bound<'_, PyAny>) -> PyResult<crate::telemetry::PyAtlasFrame> {
        self.0
            .to_frame(scalar(timestamp)?)
            .map(crate::telemetry::PyAtlasFrame::from_frame)
            .map_err(error)
    }

    fn frame_json(&self, timestamp: &Bound<'_, PyAny>) -> PyResult<String> {
        self.0.frame_json(scalar(timestamp)?).map_err(error)
    }
}

struct Window {
    ids: Vec<usize>,
    shape: [usize; 2],
    labels: Option<Vec<i64>>,
    smoothing: f64,
}

impl PyWaveAttention {
    fn pair(
        &self,
        ids: &Bound<'_, PyAny>,
        target: &Bound<'_, PyAny>,
        alternative: &Bound<'_, PyAny>,
        atlas: bool,
    ) -> PyResult<(Vec<usize>, usize, usize)> {
        let n = sequence_len(ids)?;
        let target = dimension(target)?;
        let alternative = dimension(alternative)?;
        let count = if atlas {
            self.inner.atlas_input_count(n, target, alternative)
        } else {
            self.inner.indexed_input_count(n, target, alternative)
        }
        .map_err(error)?;
        Ok((tokens(ids, count)?, target, alternative))
    }

    fn window(
        &self,
        ids: &Bound<'_, PyAny>,
        dims: &Bound<'_, PyAny>,
        labels: Option<&Bound<'_, PyAny>>,
        smoothing: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Window> {
        smoothing.map(check_scalar).transpose()?;
        let smoothing = loss_objective(smoothing, None)?.label_smoothing;
        let shape = shape(dims)?;
        let n = self
            .inner
            .loss_input_count(shape, labels.is_some())
            .map_err(error)?;
        Ok(Window {
            ids: tokens(ids, n)?,
            shape,
            labels: loss_labels(labels, n)?,
            smoothing,
        })
    }
}

#[pymethods]
impl PyWaveAttention {
    #[classattr]
    const MAX_CHECKPOINT_BYTES: usize = Wave::MAX_CHECKPOINT_BYTES;

    /// Fork this optimizer, including its moments. The source is not mutated.
    #[new]
    #[pyo3(signature=(qkv, config_json, *, coefficients=None))]
    fn new(
        py: Python<'_>,
        qkv: &qkv::PyQkv,
        config_json: &Bound<'_, PyString>,
        coefficients: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        let raw = session_input::text_bytes(config_json, CausalLmWaveConfig::MAX_JSON_BYTES)?;
        let json = std::str::from_utf8(raw.as_bytes()).map_err(error)?;
        let values = coefficients
            .map(|v| -> PyResult<Vec<f32>> {
                let n = sequence_len(v)?;
                if n > Wave::MAX_COEFFICIENTS {
                    return Err(error("too many wave coefficients"));
                }
                (0..n)
                    .map(|i| {
                        let x = v.get_item(i)?;
                        let input = scalar(&x)?;
                        let weight = input as f32;
                        if !weight.is_finite() || (input != 0. && weight == 0.) {
                            return Err(error("wave coefficient out of float32 range"));
                        }
                        Ok(weight)
                    })
                    .collect()
            })
            .transpose()?;
        py.detach(|| {
            let config = CausalLmWaveConfig::from_json(json)?;
            Wave::new(qkv.inner.clone(), config, values)
        })
        .map(|inner| Self { inner })
        .map_err(error)
    }

    #[getter]
    fn coefficients(&self) -> Vec<f32> {
        self.inner.coefficients().to_vec()
    }

    #[getter]
    fn geometry_steps(&self) -> u32 {
        self.inner.geometry_steps()
    }

    #[getter]
    fn qkv_steps(&self) -> u32 {
        self.inner.qkv().steps()
    }

    #[getter]
    fn serving_id(&self, py: Python<'_>) -> String {
        py.detach(|| self.inner.serving_id())
    }

    #[pyo3(signature=(prompt, *, max_cache_values=None))]
    fn prefill(
        &self,
        py: Python<'_>,
        prompt: &Bound<'_, PyAny>,
        max_cache_values: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<PyWaveContext> {
        let budget = limit(
            max_cache_values,
            st_nn::causal_lm::NativeCausalLmContext::DEFAULT_MAX_CACHE_VALUES,
        )?;
        let count = self
            .inner
            .prefill_input_count(prompt.len()?, budget)
            .map_err(error)?;
        let ids = tokens(prompt, count)?;
        py.detach(|| self.inner.prefill(ids, budget))
            .map(PyWaveContext)
            .map_err(error)
    }

    fn config_json(&self) -> PyResult<String> {
        serde_json::to_string(self.inner.config()).map_err(error)
    }

    #[pyo3(signature=(token_ids, input_shape, *, last_only=true))]
    fn logits_f32le<'py>(
        &self,
        py: Python<'py>,
        token_ids: &Bound<'_, PyAny>,
        input_shape: &Bound<'_, PyAny>,
        last_only: bool,
    ) -> PyResult<Bound<'py, PyBytes>> {
        let shape = shape(input_shape)?;
        let n = self.inner.input_count(shape, last_only).map_err(error)?;
        let ids = tokens(token_ids, n)?;
        let logits = py
            .detach(|| self.inner.logits(&ids, shape, last_only))
            .map_err(error)?;
        f32le_bytes(py, logits.data())
    }

    #[pyo3(signature=(windows, window_shape, *, labels=None, label_smoothing=None))]
    fn gradients(
        &self,
        py: Python<'_>,
        windows: &Bound<'_, PyAny>,
        window_shape: &Bound<'_, PyAny>,
        labels: Option<&Bound<'_, PyAny>>,
        label_smoothing: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Py<PyAny>> {
        let w = self.window(windows, window_shape, labels, label_smoothing)?;
        let g = py
            .detach(|| {
                self.inner
                    .gradients(&w.ids, w.shape, w.labels.as_deref(), w.smoothing)
            })
            .map_err(error)?;
        gradient(py, g)
    }

    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature=(windows, window_shape, *, geometry_rate, qkv_rate, labels=None, label_smoothing=None, weight_decay=None))]
    fn step_windows(
        &mut self,
        py: Python<'_>,
        windows: &Bound<'_, PyAny>,
        window_shape: &Bound<'_, PyAny>,
        geometry_rate: &Bound<'_, PyAny>,
        qkv_rate: &Bound<'_, PyAny>,
        labels: Option<&Bound<'_, PyAny>>,
        label_smoothing: Option<&Bound<'_, PyAny>>,
        weight_decay: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Py<PyAny>> {
        let (rate, step) = controls(geometry_rate, qkv_rate, weight_decay)?;
        let w = self.window(windows, window_shape, labels, label_smoothing)?;
        let report = py
            .detach(|| {
                self.inner.step_windows(
                    &w.ids,
                    w.shape,
                    w.labels.as_deref(),
                    w.smoothing,
                    rate,
                    step,
                )
            })
            .map_err(error)?;
        crate::json::json_to_py(py, &serde_json::to_value(report).map_err(error)?)
    }

    /// Evaluate every enabled column subset at fixed current QKV.
    fn probe_atlas(
        &self,
        py: Python<'_>,
        ids: &Bound<'_, PyAny>,
        target: &Bound<'_, PyAny>,
        alternative: &Bound<'_, PyAny>,
    ) -> PyResult<PyWaveAtlas> {
        let (ids, target, alternative) = self.pair(ids, target, alternative, true)?;
        py.detach(|| self.inner.probe_atlas(&ids, target, alternative))
            .map(PyWaveAtlas)
            .map_err(error)
    }

    /// Binary next-token CE. Neither candidate enters the prompt.
    fn indexed_gradients(
        &self,
        py: Python<'_>,
        ids: &Bound<'_, PyAny>,
        target: &Bound<'_, PyAny>,
        alternative: &Bound<'_, PyAny>,
    ) -> PyResult<Py<PyAny>> {
        let (ids, target, alternative) = self.pair(ids, target, alternative, false)?;
        let g = py
            .detach(|| self.inner.indexed_gradients(&ids, target, alternative))
            .map_err(error)?;
        gradient(py, g)
    }

    /// Full gradient and consecutive query spans in a single decoder backward pass.
    fn indexed_partition_gradients(
        &self,
        py: Python<'_>,
        ids: &Bound<'_, PyAny>,
        target: &Bound<'_, PyAny>,
        alternative: &Bound<'_, PyAny>,
        row_ends: &Bound<'_, PyAny>,
    ) -> PyResult<Py<PyAny>> {
        let (ids, target, alternative) = self.pair(ids, target, alternative, false)?;
        let n = sequence_len(row_ends)?;
        if n == 0 || n > ids.len() {
            return Err(error("expected a nonempty partition of the query rows"));
        }
        let ends = tokens(row_ends, n)?;
        let g = py
            .detach(|| {
                self.inner
                    .indexed_partition_gradients(&ids, target, alternative, &ends)
            })
            .map_err(error)?;
        let out = gradient_dict(py, g.full)?;
        out.set_item("row_ends", g.row_ends)?;
        out.set_item("span_geometry_gradients", g.span_geometry)?;
        Ok(out.into_any().unbind())
    }

    /// Restrict only geometry credit. QKV, contrast and loss remain whole-prompt.
    fn indexed_row_gradients(
        &self,
        py: Python<'_>,
        ids: &Bound<'_, PyAny>,
        target: &Bound<'_, PyAny>,
        alternative: &Bound<'_, PyAny>,
        row_start: &Bound<'_, PyAny>,
        row_end: &Bound<'_, PyAny>,
    ) -> PyResult<Py<PyAny>> {
        let rows = dimension(row_start)?..dimension(row_end)?;
        let (ids, target, alternative) = self.pair(ids, target, alternative, false)?;
        let g = py
            .detach(|| {
                self.inner
                    .indexed_row_gradients(&ids, target, alternative, rows)
            })
            .map_err(error)?;
        gradient(py, g)
    }

    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature=(ids, target, alternative, *, geometry_rate, qkv_rate, weight_decay=None))]
    fn step_indexed(
        &mut self,
        py: Python<'_>,
        ids: &Bound<'_, PyAny>,
        target: &Bound<'_, PyAny>,
        alternative: &Bound<'_, PyAny>,
        geometry_rate: &Bound<'_, PyAny>,
        qkv_rate: &Bound<'_, PyAny>,
        weight_decay: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Py<PyAny>> {
        let (rate, step) = controls(geometry_rate, qkv_rate, weight_decay)?;
        let (ids, target, alternative) = self.pair(ids, target, alternative, false)?;
        let report = py
            .detach(|| {
                self.inner
                    .step_indexed(&ids, target, alternative, rate, step)
            })
            .map_err(error)?;
        crate::json::json_to_py(py, &serde_json::to_value(report).map_err(error)?)
    }

    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature=(ids, target, alternative, control_ids, control_target, control_alternative, *,
                     heads, geometry_rate, min_gain=None, max_margin_drop=None, max_fisher_rao=None,
                     row_start=None, row_end=None))]
    fn step_guarded_indexed(
        &mut self,
        py: Python<'_>,
        ids: &Bound<'_, PyAny>,
        target: &Bound<'_, PyAny>,
        alternative: &Bound<'_, PyAny>,
        control_ids: &Bound<'_, PyAny>,
        control_target: &Bound<'_, PyAny>,
        control_alternative: &Bound<'_, PyAny>,
        heads: &Bound<'_, PyAny>,
        geometry_rate: &Bound<'_, PyAny>,
        min_gain: Option<&Bound<'_, PyAny>>,
        max_margin_drop: Option<&Bound<'_, PyAny>>,
        max_fisher_rao: Option<&Bound<'_, PyAny>>,
        row_start: Option<&Bound<'_, PyAny>>,
        row_end: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Py<PyAny>> {
        let n = sequence_len(heads)?;
        if !(1..=self.inner.head_count()).contains(&n) {
            return Err(error("expected a nonempty selection of attention heads"));
        }
        let heads = tokens(heads, n)?;
        let policy = CausalLmWaveGuard::checked(
            &heads,
            scalar(geometry_rate)?,
            min_gain.map(guard_bound).transpose()?.unwrap_or(0.),
            max_margin_drop.map(guard_bound).transpose()?.unwrap_or(0.),
            max_fisher_rao.map(guard_bound).transpose()?.unwrap_or(0.),
        )
        .map_err(error)?;
        let (ids, target, alternative) = self.pair(ids, target, alternative, false)?;
        let count = self
            .inner
            .input_count([1, sequence_len(control_ids)?], true)
            .map_err(error)?;
        let other = tokens(control_ids, count)?;
        let edit = CausalLmWavePair {
            ids: &ids,
            target,
            alternative,
        };
        let control = CausalLmWavePair {
            ids: &other,
            target: dimension(control_target)?,
            alternative: dimension(control_alternative)?,
        };
        let rows = Wave::checked_credit_rows(
            ids.len(),
            row_start.map(dimension).transpose()?,
            row_end.map(dimension).transpose()?,
        )
        .map_err(error)?;
        let value = if let Some(rows) = rows {
            let report = py
                .detach(|| {
                    self.inner
                        .step_guarded_indexed_rows(edit, control, policy, rows)
                })
                .map_err(error)?;
            serde_json::to_value(report)
        } else {
            let report = py
                .detach(|| self.inner.step_guarded_indexed(edit, control, policy))
                .map_err(error)?;
            serde_json::to_value(report)
        };
        crate::json::json_to_py(py, &value.map_err(error)?)
    }

    fn checkpoint_with_id<'py>(&self, py: Python<'py>) -> PyResult<(Bound<'py, PyBytes>, String)> {
        let (raw, pin) = py.detach(|| self.inner.checkpoint()).map_err(error)?;
        Ok((PyBytes::new(py, &raw), pin))
    }

    #[staticmethod]
    fn from_bytes(
        py: Python<'_>,
        model: &PyNativeCausalLm,
        payload: &Bound<'_, PyBytes>,
        expected_id: &Bound<'_, PyAny>,
    ) -> PyResult<Self> {
        let pin = session_input::pin(expected_id)?;
        let raw = payload.as_bytes();
        py.detach(|| Wave::restore(&model.inner, raw, &pin))
            .map(|inner| Self { inner })
            .map_err(error)
    }
}

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PyWaveAtlas>()?;
    module.add_class::<PyWaveContext>()?;
    module.add_class::<PyWaveAttention>()
}
