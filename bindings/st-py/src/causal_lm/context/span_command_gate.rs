use super::*;
use st_nn::causal_lm::span_command::{NativeCausalLmSpanCommandGate as Gate, SpanCommandMode};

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
}
