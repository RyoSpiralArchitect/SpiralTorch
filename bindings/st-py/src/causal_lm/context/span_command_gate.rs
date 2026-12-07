use super::*;
use st_nn::causal_lm::span_command::{NativeCausalLmSpanCommandGate as Gate, SpanCommandMode};
#[path = "span_delegate_response.rs"]
mod delegate;
pub(super) use delegate::{
    PyInstructionCandidateScan, PyInstructionPairFit, PyProjectedContinuationFit,
    PyProjectedOnsetFit, PyProjectedStopFit, PySpanDelegateFit, PySpanDelegateResponse,
    PySpanFieldReader, PySpanResponseRoute, PySpanResponseRouteFit,
};

#[pyclass(name = "NativeCausalLmSpanCommandGate", module = "spiraltorch", frozen)]
pub(super) struct PySpanCommandGate(Gate);

#[pymethods]
impl PySpanCommandGate {
    #[staticmethod]
    fn fit(
        py: Python<'_>,
        model: &PyNativeCausalLm,
        copy_commands: &Bound<'_, PyAny>,
        delegate_commands: &Bound<'_, PyAny>,
    ) -> PyResult<Self> {
        let a = copy_commands.len()?;
        let b = delegate_commands.len()?;
        if [a, b]
            .iter()
            .any(|v| !(1..=Gate::MAX_PER_CLASS).contains(v))
        {
            return Err(error("expected 1..=32 commands per class"));
        }
        let copy = tokens(copy_commands, a)?;
        let delegate = tokens(delegate_commands, b)?;
        py.detach(|| Gate::fit(&model.inner, &copy, &delegate))
            .map(Self)
            .map_err(error)
    }
    #[staticmethod]
    #[pyo3(signature=(model, payload, *, expected_id))]
    fn from_json(
        py: Python<'_>,
        model: &PyNativeCausalLm,
        payload: &Bound<'_, PyString>,
        expected_id: &Bound<'_, PyString>,
    ) -> PyResult<Self> {
        let raw = session_input::text_bytes(payload, Gate::MAX_JSON_BYTES)?;
        let pin = session_input::text_bytes(expected_id, 71)?;
        let id = std::str::from_utf8(pin.as_bytes()).map_err(error)?;
        let bytes = raw.as_bytes();
        py.detach(|| Gate::from_json(&model.inner, bytes, id))
            .map(Self)
            .map_err(error)
    }
    fn to_json(&self) -> PyResult<String> {
        self.0.to_json().map_err(error)
    }
    #[getter]
    fn gate_id(&self) -> &str {
        self.0.gate_id()
    }
    #[pyo3(signature=(head, *, boundary_id, max_query_tokens))]
    fn delegate_response_fit(
        &self,
        head: &PyBoundRoleArtifact,
        boundary_id: &Bound<'_, PyAny>,
        max_query_tokens: &Bound<'_, PyAny>,
    ) -> PyResult<PySpanDelegateFit> {
        let p = st_nn::causal_lm::CausalLmSpanQueryPolicy {
            boundary_id: dimension(boundary_id)?,
            max_query_tokens: dimension(max_query_tokens)?,
        };
        head.0
            .delegate_response_fit(&self.0, p)
            .map(PySpanDelegateFit)
            .map_err(error)
    }
    #[pyo3(signature=(head, *, boundary_id, max_query_tokens, max_ticks))]
    fn risk_fit(
        &self,
        head: &PyBoundRoleArtifact,
        boundary_id: &Bound<'_, PyAny>,
        max_query_tokens: &Bound<'_, PyAny>,
        max_ticks: &Bound<'_, PyAny>,
    ) -> PyResult<PySpanCommandRiskFit> {
        let p = st_nn::causal_lm::CausalLmSpanQueryPolicy {
            boundary_id: dimension(boundary_id)?,
            max_query_tokens: dimension(max_query_tokens)?,
        };
        head.0
            .command_risk_fit(&self.0, p, dimension(max_ticks)?)
            .map(PySpanCommandRiskFit)
            .map_err(error)
    }
    #[pyo3(signature=(head, *, boundary_id, max_query_tokens, max_distance, mode="geometry"))]
    fn successor_fit(
        &self,
        head: &PyBoundRoleArtifact,
        boundary_id: &Bound<'_, PyAny>,
        max_query_tokens: &Bound<'_, PyAny>,
        max_distance: &Bound<'_, PyAny>,
        mode: &str,
    ) -> PyResult<PySpanCommandFit> {
        let policy = st_nn::causal_lm::CausalLmSpanQueryPolicy {
            boundary_id: dimension(boundary_id)?,
            max_query_tokens: dimension(max_query_tokens)?,
        };
        reject_bool(max_distance)?;
        let distance = max_distance.extract()?;
        let mode = SpanCommandMode::parse(mode).map_err(error)?;
        head.0
            .command_successor_fit(&self.0, policy, mode, distance)
            .map(PySpanCommandFit)
            .map_err(error)
    }
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature=(head, prefix, suffix_ids, *, boundary_id, max_query_tokens, max_new_tokens, mode="geometry"))]
    fn query_generator(
        &self,
        py: Python<'_>,
        head: &PyBoundRoleArtifact,
        prefix: &PyBoundRolePrefix,
        suffix_ids: &Bound<'_, PyAny>,
        boundary_id: &Bound<'_, PyAny>,
        max_query_tokens: &Bound<'_, PyAny>,
        max_new_tokens: &Bound<'_, PyAny>,
        mode: &str,
    ) -> PyResult<PySpanQueryGenerator> {
        let mode = SpanCommandMode::parse(mode).map_err(error)?;
        let p = st_nn::causal_lm::CausalLmSpanQueryPolicy {
            boundary_id: dimension(boundary_id)?,
            max_query_tokens: dimension(max_query_tokens)?,
        };
        let h = dimension(max_new_tokens)?;
        let n = head
            .0
            .span_query_input_count(&prefix.0, suffix_ids.len()?, p, h)
            .map_err(error)?;
        let ids = tokens(suffix_ids, n)?;
        py.detach(|| {
            head.0
                .command_query_generator(&self.0, mode, &prefix.0, &ids, p, h)
        })
        .map(PySpanQueryGenerator)
        .map_err(error)
    }
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature=(head, prefix, suffix_ids, *, boundary_id, max_query_tokens, max_new_tokens, command_error_ticks, evidence_error_ticks))]
    fn value_consensus_generator(
        &self,
        py: Python<'_>,
        head: &PyBoundRoleArtifact,
        prefix: &PyBoundRolePrefix,
        suffix_ids: &Bound<'_, PyAny>,
        boundary_id: &Bound<'_, PyAny>,
        max_query_tokens: &Bound<'_, PyAny>,
        max_new_tokens: &Bound<'_, PyAny>,
        command_error_ticks: &Bound<'_, PyAny>,
        evidence_error_ticks: &Bound<'_, PyAny>,
    ) -> PyResult<PySpanQueryGenerator> {
        let bounds = reliability(command_error_ticks, evidence_error_ticks)?;
        let p = st_nn::causal_lm::CausalLmSpanQueryPolicy {
            boundary_id: dimension(boundary_id)?,
            max_query_tokens: dimension(max_query_tokens)?,
        };
        let h = dimension(max_new_tokens)?;
        let n = head
            .0
            .span_query_input_count(&prefix.0, suffix_ids.len()?, p, h)
            .map_err(error)?;
        let ids = tokens(suffix_ids, n)?;
        py.detach(|| {
            head.0
                .value_consensus_query_generator(&self.0, bounds, &prefix.0, &ids, p, h)
        })
        .map(PySpanQueryGenerator)
        .map_err(error)
    }
}

fn reliability(
    a: &Bound<'_, PyAny>,
    b: &Bound<'_, PyAny>,
) -> PyResult<st_nn::causal_lm::span_command::SpanValueReliability> {
    reject_bool(a)?;
    reject_bool(b)?;
    st_nn::causal_lm::span_command::SpanValueReliability::new(dimension(a)?, dimension(b)?)
        .map_err(error)
}

fn teacher_ids(
    s: &Bound<'_, PyAny>,
    t: &Bound<'_, PyAny>,
    check: impl FnOnce(usize, usize) -> PyResult<()>,
) -> PyResult<(Vec<usize>, Vec<usize>)> {
    let (n, k) = (s.len()?, t.len()?);
    check(n, k)?;
    Ok((tokens(s, n)?, tokens(t, k)?))
}

#[pyclass(name = "NativeCausalLmSpanCommandRiskFit", module = "spiraltorch")]
pub(super) struct PySpanCommandRiskFit(st_nn::causal_lm::NativeCausalLmSpanCommandRiskFit);

#[pymethods]
impl PySpanCommandRiskFit {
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
    /// Reuse the paired answer losses to learn an embedding direction at zero intercept.
    #[pyo3(signature=(model, *, max_norm))]
    fn propose_direction_step(
        &self,
        py: Python<'_>,
        model: &PyNativeCausalLm,
        max_norm: &Bound<'_, PyAny>,
    ) -> PyResult<(Py<PyAny>, Option<PySpanCommandGate>)> {
        reject_bool(max_norm)?;
        let limit = max_norm.extract()?;
        let u = py
            .detach(|| self.0.propose_direction_step(&model.inner, limit))
            .map_err(error)?;
        Ok((
            crate::json::json_to_py(py, &serde_json::to_value(u.report).map_err(error)?)?,
            u.gate.map(PySpanCommandGate),
        ))
    }
    /// Condition the residual direction on which source the observed question addresses.
    #[pyo3(signature=(model, *, max_norm))]
    fn propose_declaration_step(
        &self,
        py: Python<'_>,
        model: &PyNativeCausalLm,
        max_norm: &Bound<'_, PyAny>,
    ) -> PyResult<(Py<PyAny>, Option<PySpanCommandGate>)> {
        reject_bool(max_norm)?;
        let limit = max_norm.extract()?;
        let u = py
            .detach(|| self.0.propose_declaration_step(&model.inner, limit))
            .map_err(error)?;
        Ok((
            crate::json::json_to_py(py, &serde_json::to_value(u.report).map_err(error)?)?,
            u.gate.map(PySpanCommandGate),
        ))
    }
    fn enable_value_contrast(&mut self) -> PyResult<()> {
        self.0.enable_value_contrast().map_err(error)
    }
    /// Learn a semantic axis from the bounded difference of the two observed values.
    #[pyo3(signature=(model, *, max_norm))]
    fn propose_value_step(
        &self,
        py: Python<'_>,
        model: &PyNativeCausalLm,
        max_norm: &Bound<'_, PyAny>,
    ) -> PyResult<(Py<PyAny>, Option<PySpanCommandGate>)> {
        reject_bool(max_norm)?;
        let limit = max_norm.extract()?;
        let u = py
            .detach(|| self.0.propose_value_step(&model.inner, limit))
            .map_err(error)?;
        Ok((
            crate::json::json_to_py(py, &serde_json::to_value(u.report).map_err(error)?)?,
            u.gate.map(PySpanCommandGate),
        ))
    }
    /// Learn the same value axis using a bounded command-score error during step selection.
    #[pyo3(signature=(model, *, max_norm, margin_ticks))]
    fn propose_value_margin_step(
        &self,
        py: Python<'_>,
        model: &PyNativeCausalLm,
        max_norm: &Bound<'_, PyAny>,
        margin_ticks: &Bound<'_, PyAny>,
    ) -> PyResult<(Py<PyAny>, Option<PySpanCommandGate>)> {
        reject_bool(max_norm)?;
        let limit = max_norm.extract()?;
        reject_bool(margin_ticks)?;
        let ticks = dimension(margin_ticks)?;
        let u = py
            .detach(|| self.0.propose_value_margin_step(&model.inner, limit, ticks))
            .map_err(error)?;
        Ok((
            crate::json::json_to_py(py, &serde_json::to_value(u.report).map_err(error)?)?,
            u.gate.map(PySpanCommandGate),
        ))
    }
    /// Fit the value-axis step against independent relative command and evidence errors.
    #[pyo3(signature=(model, *, max_norm, command_error_ticks, evidence_error_ticks))]
    fn propose_value_reliability_step(
        &self,
        py: Python<'_>,
        model: &PyNativeCausalLm,
        max_norm: &Bound<'_, PyAny>,
        command_error_ticks: &Bound<'_, PyAny>,
        evidence_error_ticks: &Bound<'_, PyAny>,
    ) -> PyResult<(Py<PyAny>, Option<PySpanCommandGate>)> {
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
            u.gate.map(PySpanCommandGate),
        ))
    }
    fn propose_step(&self, py: Python<'_>) -> PyResult<(Py<PyAny>, Option<PySpanCommandGate>)> {
        let u = py.detach(|| self.0.propose_step()).map_err(error)?;
        Ok((
            crate::json::json_to_py(py, &serde_json::to_value(u.report).map_err(error)?)?,
            u.gate.map(PySpanCommandGate),
        ))
    }
}
#[pyclass(name = "NativeCausalLmSpanCommandFit", module = "spiraltorch")]
pub(super) struct PySpanCommandFit(st_nn::causal_lm::NativeCausalLmSpanCommandFit);

#[pymethods]
impl PySpanCommandFit {
    fn add_answer(
        &mut self,
        py: Python<'_>,
        prefix: &PyBoundRolePrefix,
        suffix_ids: &Bound<'_, PyAny>,
        target_ids: &Bound<'_, PyAny>,
    ) -> PyResult<Py<PyAny>> {
        let (suffix, targets) = teacher_ids(suffix_ids, target_ids, |n, k| {
            self.0.input_counts(&prefix.0, n, k).map_err(error)
        })?;
        let answer = py
            .detach(|| self.0.add_answer(&prefix.0, &suffix, &targets))
            .map_err(error)?;
        crate::json::json_to_py(py, &serde_json::to_value(answer).map_err(error)?)
    }
    fn propose_step(&self, py: Python<'_>) -> PyResult<(Py<PyAny>, Option<PyBoundRoleArtifact>)> {
        let u = py.detach(|| self.0.propose_step()).map_err(error)?;
        Ok((
            crate::json::json_to_py(py, &serde_json::to_value(u.report).map_err(error)?)?,
            u.artifact.map(PyBoundRoleArtifact),
        ))
    }
}
