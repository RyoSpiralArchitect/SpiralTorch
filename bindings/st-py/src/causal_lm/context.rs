//! Thin owner transport; no key/value mutation or geometry semantics in Python.
use super::{dimension, error, limit, reject_bool, tokens, PyNativeCausalLm, PyNdTensor};
use pyo3::prelude::*;
use st_nn::causal_lm::NativeCausalLmContext;

pub(super) mod bound_role;
mod paired_bank;

fn role_label(value: &Bound<'_, pyo3::types::PyString>) -> PyResult<String> {
    let bytes = super::session_input::text_bytes(value, 32)?;
    Ok(std::str::from_utf8(bytes.as_bytes())
        .map_err(error)?
        .to_owned())
}

fn extract_role_label(value: &Bound<'_, PyAny>) -> PyResult<String> {
    role_label(value.cast::<pyo3::types::PyString>()?)
}

fn step_radius(radius: &Bound<'_, PyAny>) -> PyResult<f64> {
    reject_bool(radius)?;
    let max_distance = radius.extract()?;
    st_nn::causal_lm::CausalLmRoleBacktrackOptions {
        max_distance,
        max_trials: 1,
    }
    .validate()
    .map_err(error)?;
    Ok(max_distance)
}

#[pyclass(name = "NativeCausalLmContext", module = "spiraltorch")]
pub struct PyNativeCausalLmContext {
    inner: NativeCausalLmContext,
}

fn hidden_row(value: &Bound<'_, PyAny>, width: usize, role: &str) -> PyResult<Vec<f32>> {
    if value.len()? != width {
        return Err(error(format!(
            "keyed prefix {role} must have exactly the placement width"
        )));
    }
    let mut raw = Vec::new();
    raw.try_reserve_exact(width).map_err(error)?;
    for i in 0..width {
        let v = value.get_item(i)?;
        reject_bool(&v)?;
        raw.push(v.extract::<f32>()?);
    }
    Ok(raw)
}

#[pymethods]
impl PyNativeCausalLmContext {
    #[getter]
    fn readout_accumulator(&self) -> &'static str {
        self.inner.readout_accumulator().as_str()
    }

    #[new]
    #[pyo3(signature = (model, prompt_ids, *, max_cache_values=None))]
    fn new(
        py: Python<'_>,
        model: &PyNativeCausalLm,
        prompt_ids: &Bound<'_, PyAny>,
        max_cache_values: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        let budget = limit(
            max_cache_values,
            NativeCausalLmContext::DEFAULT_MAX_CACHE_VALUES,
        )?;
        let count = prompt_ids.len()?;
        model
            .inner
            .context_prefill_count(count, budget)
            .map_err(error)?;
        let ids = tokens(prompt_ids, count)?;
        py.detach(|| NativeCausalLmContext::new(model.inner.clone(), ids, budget))
            .map(|inner| Self { inner })
            .map_err(error)
    }
    fn append(&mut self, py: Python<'_>, token_id: &Bound<'_, PyAny>) -> PyResult<PyNdTensor> {
        let id = dimension(token_id)?;
        py.detach(|| self.inner.append(id))
            .map(|inner| PyNdTensor { inner })
            .map_err(error)
    }
    /// Fork the cache for a known suffix, projecting only its final position.
    fn with_suffix(&self, py: Python<'_>, suffix_ids: &Bound<'_, PyAny>) -> PyResult<Self> {
        let count = self
            .inner
            .suffix_input_count(suffix_ids.len()?)
            .map_err(error)?;
        let ids = tokens(suffix_ids, count)?;
        py.detach(|| self.inner.with_suffix(&ids))
            .map(|inner| Self { inner })
            .map_err(error)
    }
    /// Full-vocabulary scores for lexicographically sorted content lines plus one stop each.
    #[pyo3(signature=(candidates, *, stop_id, max_tile_values=None))]
    fn score_lines(
        &self,
        py: Python<'_>,
        candidates: &Bound<'_, PyAny>,
        stop_id: &Bound<'_, PyAny>,
        max_tile_values: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Py<PyAny>> {
        let stop = dimension(stop_id)?;
        let cap = max_tile_values.map(dimension).transpose()?;
        self.inner.line_readout_tile_rows(cap).map_err(error)?;
        let items = super::line_menu::LineItems::new(candidates, 1)?;
        self.inner
            .admit_line_lengths(&items.lengths, stop)
            .map_err(error)?;
        let lines = items.into_ids()?;
        let report = py
            .detach(|| self.inner.score_lines_with_tile_limit(&lines, stop, cap))
            .map_err(error)?;
        crate::json::json_to_py(py, &serde_json::to_value(report).map_err(error)?)
    }
    fn logits(&self, py: Python<'_>) -> PyResult<PyNdTensor> {
        py.detach(|| self.inner.logits())
            .map(|inner| PyNdTensor { inner })
            .map_err(error)
    }
    fn keyed_prefix_width(&self, path: &str) -> PyResult<usize> {
        self.inner.keyed_prefix_width(path).map_err(error)
    }
    /// Read the cached pre-gate geometry with a hidden-width cue without appending a token.
    fn read_keyed_prefix(
        &self,
        py: Python<'_>,
        path: &str,
        cue: &Bound<'_, PyAny>,
    ) -> PyResult<Vec<f32>> {
        let width = self.inner.keyed_prefix_width(path).map_err(error)?;
        let raw = hidden_row(cue, width, "cue")?;
        py.detach(|| self.inner.read_keyed_prefix(path, &raw))
            .map_err(error)
    }
    /// Differentiate a cached read with respect to its cue, holding the history fixed.
    fn read_keyed_prefix_cue_vjp(
        &self,
        py: Python<'_>,
        path: &str,
        cue: &Bound<'_, PyAny>,
        upstream: &Bound<'_, PyAny>,
    ) -> PyResult<Vec<f32>> {
        let width = self.inner.keyed_prefix_width(path).map_err(error)?;
        let q = hidden_row(cue, width, "cue")?;
        let dy = hidden_row(upstream, width, "upstream")?;
        py.detach(|| self.inner.read_keyed_prefix_cue_vjp(path, &q, &dy))
            .map_err(error)
    }
    #[getter]
    fn token_ids(&self) -> Vec<usize> {
        self.inner.token_ids().to_vec()
    }
    #[getter]
    fn cache_values(&self) -> usize {
        self.inner.cache_values()
    }
    #[getter]
    fn max_cache_values(&self) -> usize {
        self.inner.max_cache_values()
    }
    #[getter]
    fn base_model_identity(&self) -> &str {
        self.inner.base_model_identity()
    }
    #[getter]
    fn geometry_artifact_id(&self) -> Option<&str> {
        self.inner.geometry_artifact_id()
    }
    #[getter]
    fn lora_artifact_id(&self) -> Option<&str> {
        self.inner.lora_artifact_id()
    }
    #[getter]
    fn execution_backend(&self) -> &'static str {
        "rust_f32_cpu_prepacked_kv"
    }
}

pub fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PyNativeCausalLmContext>()?;
    module.add_class::<PyKeyedReadout>()?;
    module.add_function(wrap_pyfunction!(
        paired_bank::propose_paired_role_bank_step,
        module
    )?)?;
    module.add_function(wrap_pyfunction!(
        paired_bank::propose_paired_role_common_step,
        module
    )?)?;
    bound_role::register(module)?;
    Ok(())
}

#[pyclass(name = "NativeCausalLmKeyedReadout", module = "spiraltorch", frozen)]
pub(super) struct PyKeyedReadout(pub(super) st_nn::causal_lm::NativeCausalLmKeyedReadout);

fn gain_value(v: &Bound<'_, PyAny>) -> PyResult<f32> {
    reject_bool(v)?;
    let n = v.extract::<f32>()?;
    if !n.is_finite() {
        return Err(error("gain must be finite f32"));
    }
    Ok(n)
}

#[pymethods]
impl PyKeyedReadout {
    #[getter]
    fn cue_route(&self, py: Python<'_>) -> PyResult<Option<Py<PyAny>>> {
        self.0
            .cue_route()
            .map(|r| crate::json::json_to_py(py, &serde_json::to_value(r).map_err(error)?))
            .transpose()
    }
    #[getter]
    fn width(&self) -> usize {
        self.0.width()
    }
    #[getter]
    fn token_count(&self) -> usize {
        self.0.token_count()
    }
    #[getter]
    fn cache_values(&self) -> usize {
        self.0.cache_values()
    }
    fn with_suffix(&self, py: Python<'_>, suffix_ids: &Bound<'_, PyAny>) -> PyResult<Self> {
        let n = self
            .0
            .suffix_input_count(suffix_ids.len()?)
            .map_err(error)?;
        let ids = tokens(suffix_ids, n)?;
        py.detach(|| self.0.with_suffix(&ids))
            .map(Self)
            .map_err(error)
    }
    #[pyo3(signature=(cue, gain, *, polarity_radius=None))]
    fn logits(
        &self,
        py: Python<'_>,
        cue: &Bound<'_, PyAny>,
        gain: &Bound<'_, PyAny>,
        polarity_radius: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Vec<f32>> {
        let g = gain_value(gain)?;
        let response = cue_response(polarity_radius)?;
        self.0.cue_multiplier(response).map_err(error)?;
        let q = hidden_row(cue, self.width(), "cue")?;
        py.detach(|| self.0.logits_with_response(&q, g, response))
            .map_err(error)
    }
    #[pyo3(signature=(cue, target_id, gain, *, polarity_radius=None))]
    fn token_nll_gradient(
        &self,
        py: Python<'_>,
        cue: &Bound<'_, PyAny>,
        target_id: &Bound<'_, PyAny>,
        gain: &Bound<'_, PyAny>,
        polarity_radius: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Py<PyAny>> {
        let g = gain_value(gain)?;
        let id = dimension(target_id)?;
        let response = cue_response(polarity_radius)?;
        self.0.cue_multiplier(response).map_err(error)?;
        let q = hidden_row(cue, self.width(), "cue")?;
        let report = py
            .detach(|| self.0.token_nll_gradient_with_response(&q, id, g, response))
            .map_err(error)?;
        crate::json::json_to_py(py, &serde_json::to_value(report).map_err(error)?)
    }

    fn role_cue_logits(
        &self,
        py: Python<'_>,
        shared: &Bound<'_, PyAny>,
        role: &Bound<'_, PyAny>,
        gain: &Bound<'_, PyAny>,
    ) -> PyResult<Vec<f32>> {
        let (b, d) = self.role_vectors(shared, role)?;
        let g = gain_value(gain)?;
        py.detach(|| self.0.role_cue_logits(&b, &d, g))
            .map_err(error)
    }

    #[pyo3(signature=(shared, role, gain, *, site))]
    fn role_cue_logits_at(
        &self,
        py: Python<'_>,
        shared: &Bound<'_, PyAny>,
        role: &Bound<'_, PyAny>,
        gain: &Bound<'_, PyAny>,
        site: &str,
    ) -> PyResult<Vec<f32>> {
        let site = st_nn::causal_lm::CausalLmRoleSite::from_name(site).map_err(error)?;
        let (b, d) = self.role_vectors(shared, role)?;
        let g = gain_value(gain)?;
        py.detach(|| self.0.role_cue_logits_at(&b, &d, g, site))
            .map_err(error)
    }

    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature=(shared, role, preferred_id, alternative_id, gain, *, site))]
    fn role_cue_margin_gradient_at(
        &self,
        py: Python<'_>,
        shared: &Bound<'_, PyAny>,
        role: &Bound<'_, PyAny>,
        preferred_id: &Bound<'_, PyAny>,
        alternative_id: &Bound<'_, PyAny>,
        gain: &Bound<'_, PyAny>,
        site: &str,
    ) -> PyResult<Py<PyAny>> {
        let site = st_nn::causal_lm::CausalLmRoleSite::from_name(site).map_err(error)?;
        let ids = [dimension(preferred_id)?, dimension(alternative_id)?];
        let (b, d) = self.role_vectors(shared, role)?;
        let g = gain_value(gain)?;
        let r = py
            .detach(|| self.0.role_cue_margin_gradient_at(&b, &d, ids, g, site))
            .map_err(error)?;
        crate::json::json_to_py(py, &serde_json::to_value(r).map_err(error)?)
    }

    /// Predict the post-normalization effect of a role displacement on two logits.
    fn normalized_role_contrast(
        &self,
        py: Python<'_>,
        displacement: &Bound<'_, PyAny>,
        preferred_id: &Bound<'_, PyAny>,
        alternative_id: &Bound<'_, PyAny>,
    ) -> PyResult<Py<PyAny>> {
        let ids = [dimension(preferred_id)?, dimension(alternative_id)?];
        let d = hidden_row(displacement, self.width(), "role displacement")?;
        let r = py
            .detach(|| self.0.normalized_role_contrast(&d, ids))
            .map_err(error)?;
        crate::json::json_to_py(py, &serde_json::to_value(r).map_err(error)?)
    }

    fn role_cue_nll_gradient(
        &self,
        py: Python<'_>,
        shared: &Bound<'_, PyAny>,
        role: &Bound<'_, PyAny>,
        target_id: &Bound<'_, PyAny>,
        gain: &Bound<'_, PyAny>,
    ) -> PyResult<Py<PyAny>> {
        let (b, d) = self.role_vectors(shared, role)?;
        let (id, g) = (dimension(target_id)?, gain_value(gain)?);
        let r = py
            .detach(|| self.0.role_cue_nll_gradient(&b, &d, id, g))
            .map_err(error)?;
        crate::json::json_to_py(py, &serde_json::to_value(r).map_err(error)?)
    }

    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature=(shared, role, preferred_id, alternative_id, gain, *, target_margin, max_distance))]
    fn propose_role_cue_margin(
        &self,
        py: Python<'_>,
        shared: &Bound<'_, PyAny>,
        role: &Bound<'_, PyAny>,
        preferred_id: &Bound<'_, PyAny>,
        alternative_id: &Bound<'_, PyAny>,
        gain: &Bound<'_, PyAny>,
        target_margin: &Bound<'_, PyAny>,
        max_distance: &Bound<'_, PyAny>,
    ) -> PyResult<Py<PyAny>> {
        let ids = [dimension(preferred_id)?, dimension(alternative_id)?];
        let g = gain_value(gain)?;
        reject_bool(target_margin)?;
        reject_bool(max_distance)?;
        let (target, cap) = (
            target_margin.extract::<f64>()?,
            max_distance.extract::<f64>()?,
        );
        let (b, d) = self.role_vectors(shared, role)?;
        let report = py
            .detach(|| self.0.propose_role_cue_margin(&b, &d, ids, g, target, cap))
            .map_err(error)?;
        crate::json::json_to_py(py, &serde_json::to_value(report).map_err(error)?)
    }

    /// Test one role-only step and keep the old role if either margin falls.
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature=(other, shared, role, first_id, second_id, gain, *, site, max_distance, direction="common"))]
    fn propose_paired_role_step(
        &self,
        py: Python<'_>,
        other: &Self,
        shared: &Bound<'_, PyAny>,
        role: &Bound<'_, PyAny>,
        first_id: &Bound<'_, PyAny>,
        second_id: &Bound<'_, PyAny>,
        gain: &Bound<'_, PyAny>,
        site: &str,
        max_distance: &Bound<'_, PyAny>,
        direction: &str,
    ) -> PyResult<Py<PyAny>> {
        use st_nn::causal_lm::{
            CausalLmPairedRoleDirection, CausalLmPairedRoleStepOptions, CausalLmRoleSite,
        };
        reject_bool(max_distance)?;
        let options = CausalLmPairedRoleStepOptions {
            gain: gain_value(gain)?,
            site: CausalLmRoleSite::from_name(site).map_err(error)?,
            max_distance: max_distance.extract::<f64>()?,
            direction: CausalLmPairedRoleDirection::from_name(direction).map_err(error)?,
        };
        let ids = [dimension(first_id)?, dimension(second_id)?];
        let (b, d) = self.role_vectors(shared, role)?;
        let report = py
            .detach(|| {
                self.0
                    .propose_paired_role_step(&other.0, &b, &d, ids, options)
            })
            .map_err(error)?;
        crate::json::json_to_py(py, &serde_json::to_value(report).map_err(error)?)
    }

    /// Use the chosen role placement for both prefixes in the paired objective.
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature=(other, shared, role, first_id, second_id, gain, objective, *, reference_center=None, stiffness=None, site="history"))]
    fn paired_role_cue_gradient(
        &self,
        py: Python<'_>,
        other: &Self,
        shared: &Bound<'_, PyAny>,
        role: &Bound<'_, PyAny>,
        first_id: &Bound<'_, PyAny>,
        second_id: &Bound<'_, PyAny>,
        gain: &Bound<'_, PyAny>,
        objective: &str,
        reference_center: Option<&Bound<'_, PyAny>>,
        stiffness: Option<&Bound<'_, PyAny>>,
        site: &str,
    ) -> PyResult<Py<PyAny>> {
        let obj = super::paired_gap::objective(objective, reference_center, stiffness)?;
        let site = st_nn::causal_lm::CausalLmRoleSite::from_name(site).map_err(error)?;
        let (b, d) = self.role_vectors(shared, role)?;
        let ids = [dimension(first_id)?, dimension(second_id)?];
        let g = gain_value(gain)?;
        let r = py
            .detach(|| {
                self.0
                    .paired_role_cue_gradient_at(&other.0, &b, &d, ids, g, obj, site)
            })
            .map_err(error)?;
        crate::json::json_to_py(py, &serde_json::to_value(r).map_err(error)?)
    }
}

impl PyKeyedReadout {
    fn role_vectors(
        &self,
        shared: &Bound<'_, PyAny>,
        role: &Bound<'_, PyAny>,
    ) -> PyResult<(Vec<f32>, Vec<f32>)> {
        Ok((
            hidden_row(shared, self.width(), "shared cue")?,
            hidden_row(role, self.width(), "role cue")?,
        ))
    }
}

fn cue_response(
    radius: Option<&Bound<'_, PyAny>>,
) -> PyResult<st_nn::causal_lm::CausalLmCueResponse> {
    use st_nn::causal_lm::CausalLmCueResponse;
    match radius {
        None => Ok(CausalLmCueResponse::Coordinate),
        Some(r) => {
            reject_bool(r)?;
            Ok(CausalLmCueResponse::Polarity {
                radius: r.extract::<f64>()?,
            })
        }
    }
}
