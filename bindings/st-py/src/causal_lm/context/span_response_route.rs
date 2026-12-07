use super::*;
use st_nn::causal_lm::span_response_route::{
    NativeCausalLmSpanResponseRoute as Route, NativeCausalLmSpanResponseRouteFit as Fit,
};

#[pyclass(name = "NativeCausalLmInstructionPairFit", module = "spiraltorch")]
pub(crate) struct PyInstructionPairFit(
    pub(super) st_nn::causal_lm::span_response_route::NativeCausalLmInstructionPairFit,
);
#[pymethods]
impl PyInstructionPairFit {
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature=(prefix,tail,answer_a,answer_b,*,first_choice,second_choice))]
    fn add_choice_pair(
        &mut self,
        py: Python<'_>,
        prefix: &PyBoundRolePrefix,
        tail: &Bound<'_, PyAny>,
        answer_a: &Bound<'_, PyAny>,
        answer_b: &Bound<'_, PyAny>,
        first_choice: &Bound<'_, PyAny>,
        second_choice: &Bound<'_, PyAny>,
    ) -> PyResult<Py<PyAny>> {
        let choice = [dimension(first_choice)?, dimension(second_choice)?];
        let (n, a, b) = (tail.len()?, answer_a.len()?, answer_b.len()?);
        self.0
            .choice_input_counts(&prefix.0, n, a, b, choice)
            .map_err(error)?;
        let (tail, a, b) = (tokens(tail, n)?, tokens(answer_a, a)?, tokens(answer_b, b)?);
        let result = py
            .detach(|| self.0.add_choice_pair(&prefix.0, &tail, &a, &b, choice))
            .map_err(error)?;
        crate::json::json_to_py(py, &serde_json::to_value(result).map_err(error)?)
    }
    fn add_pair(
        &mut self,
        py: Python<'_>,
        prefix: &PyBoundRolePrefix,
        tail: &Bound<'_, PyAny>,
        first_targets: &Bound<'_, PyAny>,
        second_targets: &Bound<'_, PyAny>,
    ) -> PyResult<Py<PyAny>> {
        let (n, a, b) = (tail.len()?, first_targets.len()?, second_targets.len()?);
        self.0.input_counts(&prefix.0, n, a, b).map_err(error)?;
        let (tail, first, second) = (
            tokens(tail, n)?,
            tokens(first_targets, a)?,
            tokens(second_targets, b)?,
        );
        let r = py
            .detach(|| self.0.add_pair(&prefix.0, &tail, &first, &second))
            .map_err(error)?;
        crate::json::json_to_py(py, &serde_json::to_value(r).map_err(error)?)
    }
    fn propose_step(
        &self,
        py: Python<'_>,
        objective: &str,
    ) -> PyResult<(Py<PyAny>, PySpanResponseRoute)> {
        let kind = st_nn::causal_lm::span_response_route::InstructionObjective::parse(objective)
            .map_err(error)?;
        let r = py.detach(|| self.0.propose_step(kind)).map_err(error)?;
        Ok((
            crate::json::json_to_py(py, &serde_json::to_value(r.report).map_err(error)?)?,
            PySpanResponseRoute(r.route),
        ))
    }
}
#[pyclass(name = "NativeCausalLmSpanResponseRouteFit", module = "spiraltorch")]
pub(crate) struct PySpanResponseRouteFit(pub(super) Fit);
#[pymethods]
impl PySpanResponseRouteFit {
    fn enable_value_contrast(&mut self) -> PyResult<()> {
        self.0.enable_value_contrast().map_err(error)
    }
    #[pyo3(signature=(model,*,max_norm))]
    fn propose_value_step(
        &self,
        py: Python<'_>,
        model: &PyNativeCausalLm,
        max_norm: &Bound<'_, PyAny>,
    ) -> PyResult<(Py<PyAny>, PySpanResponseRoute)> {
        reject_bool(max_norm)?;
        let limit = max_norm.extract()?;
        let u = py
            .detach(|| self.0.propose_value_step(&model.inner, limit))
            .map_err(error)?;
        Ok((
            crate::json::json_to_py(py, &serde_json::to_value(u.report).map_err(error)?)?,
            PySpanResponseRoute(u.route),
        ))
    }
    #[pyo3(signature=(model,*,max_norm,command_error_ticks,evidence_error_ticks))]
    fn propose_value_reliability_step(
        &self,
        py: Python<'_>,
        model: &PyNativeCausalLm,
        max_norm: &Bound<'_, PyAny>,
        command_error_ticks: &Bound<'_, PyAny>,
        evidence_error_ticks: &Bound<'_, PyAny>,
    ) -> PyResult<(Py<PyAny>, PySpanResponseRoute)> {
        reject_bool(max_norm)?;
        let limit = max_norm.extract()?;
        let bounds = reliability(command_error_ticks, evidence_error_ticks)?;
        let u = py
            .detach(|| {
                self.0
                    .propose_value_reliability_step(&model.inner, limit, bounds)
            })
            .map_err(error)?;
        Ok((
            crate::json::json_to_py(py, &serde_json::to_value(u.report).map_err(error)?)?,
            PySpanResponseRoute(u.route),
        ))
    }
    fn add_answer(
        &mut self,
        py: Python<'_>,
        prefix: &PyBoundRolePrefix,
        suffix_ids: &Bound<'_, PyAny>,
        target_ids: &Bound<'_, PyAny>,
    ) -> PyResult<Py<PyAny>> {
        let (s, t) = teacher_ids(suffix_ids, target_ids, |n, k| {
            self.0.input_counts(&prefix.0, n, k).map_err(error)
        })?;
        let a = py
            .detach(|| self.0.add_answer(&prefix.0, &s, &t))
            .map_err(error)?;
        crate::json::json_to_py(py, &serde_json::to_value(a).map_err(error)?)
    }
    fn propose_step(&self, py: Python<'_>) -> PyResult<(Py<PyAny>, PySpanResponseRoute)> {
        let u = py.detach(|| self.0.propose_step()).map_err(error)?;
        Ok((
            crate::json::json_to_py(py, &serde_json::to_value(u.report).map_err(error)?)?,
            PySpanResponseRoute(u.route),
        ))
    }
}
#[pyclass(
    name = "NativeCausalLmSpanResponseRoute",
    module = "spiraltorch",
    frozen
)]
pub(crate) struct PySpanResponseRoute(Route);
#[pymethods]
impl PySpanResponseRoute {
    #[staticmethod]
    #[pyo3(signature=(head,gate,response,payload,*,expected_id))]
    fn from_json(
        py: Python<'_>,
        head: &PyBoundRoleArtifact,
        gate: &PySpanCommandGate,
        response: &PySpanDelegateResponse,
        payload: &Bound<'_, PyString>,
        expected_id: &Bound<'_, PyString>,
    ) -> PyResult<Self> {
        let raw = session_input::text_bytes(payload, Route::MAX_JSON_BYTES)?;
        let pin = session_input::text_bytes(expected_id, 71)?;
        let id = std::str::from_utf8(pin.as_bytes()).map_err(error)?;
        let bytes = raw.as_bytes();
        py.detach(|| Route::from_json(&head.0, &gate.0, &response.0, bytes, id))
            .map(Self)
            .map_err(error)
    }
    #[staticmethod]
    #[pyo3(signature=(model,head,gate,response,payload,*,expected_id))]
    fn from_model_json(
        py: Python<'_>,
        model: &PyNativeCausalLm,
        head: &PyBoundRoleArtifact,
        gate: &PySpanCommandGate,
        response: &PySpanDelegateResponse,
        payload: &Bound<'_, PyString>,
        expected_id: &Bound<'_, PyString>,
    ) -> PyResult<Self> {
        let raw = session_input::text_bytes(payload, Route::MAX_JSON_BYTES)?;
        let pin = session_input::text_bytes(expected_id, 71)?;
        let bytes = raw.as_bytes();
        let id = std::str::from_utf8(pin.as_bytes()).map_err(error)?;
        py.detach(|| Route::from_model_json(&model.inner, &head.0, &gate.0, &response.0, bytes, id))
            .map(Self)
            .map_err(error)
    }
    #[getter]
    fn artifact_id(&self) -> &str {
        self.0.artifact_id()
    }
    fn to_json(&self) -> PyResult<String> {
        self.0.to_json().map_err(error)
    }
    #[pyo3(signature=(prefix,suffix_tokens,*,max_new_tokens))]
    fn comparison_cache_budget(
        &self,
        py: Python<'_>,
        prefix: &PyBoundRolePrefix,
        suffix_tokens: &Bound<'_, PyAny>,
        max_new_tokens: &Bound<'_, PyAny>,
    ) -> PyResult<Py<PyAny>> {
        let b = self
            .0
            .comparison_cache_budget(
                &prefix.0,
                dimension(suffix_tokens)?,
                dimension(max_new_tokens)?,
            )
            .map_err(error)?;
        crate::json::json_to_py(py, &serde_json::to_value(b).map_err(error)?)
    }
    #[pyo3(signature=(prefix,suffix_ids,*,max_new_tokens,max_pair_cache_values,hash_logits=false))]
    fn compare_response(
        &self,
        py: Python<'_>,
        prefix: &PyBoundRolePrefix,
        suffix_ids: &Bound<'_, PyAny>,
        max_new_tokens: &Bound<'_, PyAny>,
        max_pair_cache_values: &Bound<'_, PyAny>,
        hash_logits: bool,
    ) -> PyResult<Py<PyAny>> {
        let h = dimension(max_new_tokens)?;
        let cap = dimension(max_pair_cache_values)?;
        let n = suffix_ids.len()?;
        self.0
            .admit_comparison(&prefix.0, n, h, cap, hash_logits)
            .map_err(error)?;
        let ids = tokens(suffix_ids, n)?;
        let r = py
            .detach(|| {
                self.0
                    .compare_response(&prefix.0, &ids, h, cap, hash_logits)
            })
            .map_err(error)?;
        crate::json::json_to_py(py, &serde_json::to_value(r).map_err(error)?)
    }
    #[pyo3(signature=(prefix,suffix_ids,*,max_new_tokens))]
    fn query_without_response(
        &self,
        py: Python<'_>,
        prefix: &PyBoundRolePrefix,
        suffix_ids: &Bound<'_, PyAny>,
        max_new_tokens: &Bound<'_, PyAny>,
    ) -> PyResult<PySpanQueryGenerator> {
        let h = dimension(max_new_tokens)?;
        let n = self
            .0
            .input_count(&prefix.0, suffix_ids.len()?, h)
            .map_err(error)?;
        let ids = tokens(suffix_ids, n)?;
        py.detach(|| self.0.query_without_response(&prefix.0, &ids, h))
            .map(PySpanQueryGenerator)
            .map_err(error)
    }
    #[pyo3(signature=(prefix,suffix_ids,*,max_new_tokens))]
    fn query_generator(
        &self,
        py: Python<'_>,
        prefix: &PyBoundRolePrefix,
        suffix_ids: &Bound<'_, PyAny>,
        max_new_tokens: &Bound<'_, PyAny>,
    ) -> PyResult<PySpanQueryGenerator> {
        let horizon = dimension(max_new_tokens)?;
        let n = self
            .0
            .input_count(&prefix.0, suffix_ids.len()?, horizon)
            .map_err(error)?;
        let ids = tokens(suffix_ids, n)?;
        py.detach(|| self.0.query_generator(&prefix.0, &ids, horizon))
            .map(PySpanQueryGenerator)
            .map_err(error)
    }
}
