use super::*;
#[path = "span_field_reader.rs"]
mod field;
pub(crate) use field::PySpanFieldReader;
#[path = "span_response_route.rs"]
mod route;
pub(crate) use route::{
    PyInstructionCandidateScan, PyInstructionPairFit, PyProjectedContinuationFit,
    PyProjectedOnsetFit, PyProjectedStopFit, PySpanResponseRoute, PySpanResponseRouteFit,
};
use st_nn::causal_lm::span_delegate_response::{
    DelegateFeatures, NativeCausalLmSpanDelegateFit, NativeCausalLmSpanDelegateResponse as Response,
};

#[pyclass(
    name = "NativeCausalLmSpanDelegateResponse",
    module = "spiraltorch",
    frozen
)]
pub(crate) struct PySpanDelegateResponse(Response);
#[pymethods]
impl PySpanDelegateResponse {
    #[pyo3(signature=(head,gate,marker,*,skip_tokens,boundary_id,max_query_tokens))]
    fn field_reader(
        &self,
        head: &PyBoundRoleArtifact,
        gate: &PySpanCommandGate,
        marker: &Bound<'_, PyAny>,
        skip_tokens: &Bound<'_, PyAny>,
        boundary_id: &Bound<'_, PyAny>,
        max_query_tokens: &Bound<'_, PyAny>,
    ) -> PyResult<PySpanFieldReader> {
        use st_nn::causal_lm::NativeCausalLmSpanFieldReader as Reader;
        let n = marker.len()?;
        if !(1..=Reader::MAX_MARKER_TOKENS).contains(&n) {
            return Err(error("expected 1..=8 prefix marker tokens"));
        }
        let policy = st_nn::causal_lm::CausalLmSpanQueryPolicy {
            boundary_id: dimension(boundary_id)?,
            max_query_tokens: dimension(max_query_tokens)?,
        };
        Reader::bind(
            &head.0,
            &gate.0,
            &self.0,
            policy,
            &tokens(marker, n)?,
            dimension(skip_tokens)?,
        )
        .map(PySpanFieldReader)
        .map_err(error)
    }

    #[pyo3(signature=(model,head,gate,*,boundary_id,max_query_tokens,first_command,second_command,max_ticks))]
    fn instruction_pair_fit(
        &self,
        py: Python<'_>,
        model: &PyNativeCausalLm,
        head: &PyBoundRoleArtifact,
        gate: &PySpanCommandGate,
        boundary_id: &Bound<'_, PyAny>,
        max_query_tokens: &Bound<'_, PyAny>,
        first_command: &Bound<'_, PyAny>,
        second_command: &Bound<'_, PyAny>,
        max_ticks: &Bound<'_, PyAny>,
    ) -> PyResult<PyInstructionPairFit> {
        let p = st_nn::causal_lm::CausalLmSpanQueryPolicy {
            boundary_id: dimension(boundary_id)?,
            max_query_tokens: dimension(max_query_tokens)?,
        };
        let ends = [dimension(first_command)?, dimension(second_command)?];
        let lim = dimension(max_ticks)?;
        py.detach(|| {
            self.0
                .instruction_pair_fit(&model.inner, &head.0, &gate.0, p, ends, lim)
        })
        .map(PyInstructionPairFit)
        .map_err(error)
    }
    #[pyo3(signature=(head,gate,*,boundary_id,max_query_tokens,max_ticks))]
    fn route_fit(
        &self,
        head: &PyBoundRoleArtifact,
        gate: &PySpanCommandGate,
        boundary_id: &Bound<'_, PyAny>,
        max_query_tokens: &Bound<'_, PyAny>,
        max_ticks: &Bound<'_, PyAny>,
    ) -> PyResult<PySpanResponseRouteFit> {
        let p = st_nn::causal_lm::CausalLmSpanQueryPolicy {
            boundary_id: dimension(boundary_id)?,
            max_query_tokens: dimension(max_query_tokens)?,
        };
        self.0
            .route_fit(&head.0, &gate.0, p, dimension(max_ticks)?)
            .map(PySpanResponseRouteFit)
            .map_err(error)
    }
    #[staticmethod]
    #[pyo3(signature=(payload,*,expected_id))]
    fn from_json(
        py: Python<'_>,
        payload: &Bound<'_, PyString>,
        expected_id: &Bound<'_, PyString>,
    ) -> PyResult<Self> {
        let raw = session_input::text_bytes(payload, Response::MAX_JSON_BYTES)?;
        let pin = session_input::text_bytes(expected_id, 71)?;
        let id = std::str::from_utf8(pin.as_bytes()).map_err(error)?;
        let bytes = raw.as_bytes();
        py.detach(|| Response::from_json(bytes, id))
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
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature=(head,gate,prefix,suffix_ids,*,boundary_id,max_query_tokens,max_new_tokens))]
    fn query_generator(
        &self,
        py: Python<'_>,
        head: &PyBoundRoleArtifact,
        gate: &PySpanCommandGate,
        prefix: &PyBoundRolePrefix,
        suffix_ids: &Bound<'_, PyAny>,
        boundary_id: &Bound<'_, PyAny>,
        max_query_tokens: &Bound<'_, PyAny>,
        max_new_tokens: &Bound<'_, PyAny>,
    ) -> PyResult<PySpanQueryGenerator> {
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
                .delegate_response_query_generator(&gate.0, &self.0, &prefix.0, &ids, p, h)
        })
        .map(PySpanQueryGenerator)
        .map_err(error)
    }
}

#[pyclass(name = "NativeCausalLmSpanDelegateFit", module = "spiraltorch")]
pub(crate) struct PySpanDelegateFit(pub(super) NativeCausalLmSpanDelegateFit);
#[pymethods]
impl PySpanDelegateFit {
    #[pyo3(signature=(ids, *, max_vocab_scores=None))]
    fn declare_output_support(
        &mut self,
        ids: &Bound<'_, PyAny>,
        max_vocab_scores: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<()> {
        let n = ids.len()?;
        if !(1..=NativeCausalLmSpanDelegateFit::MAX_DECLARED_OUTPUTS).contains(&n) {
            return Err(error("expected a bounded, nonempty output declaration"));
        }
        self.0
            .declare_output_support(
                &tokens(ids, n)?,
                max_vocab_scores.map(dimension).transpose()?,
            )
            .map_err(error)
    }
    fn storage_report(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        crate::json::json_to_py(
            py,
            &serde_json::to_value(self.0.storage_report()).map_err(error)?,
        )
    }
    fn add_answer(
        &mut self,
        py: Python<'_>,
        prefix: &PyBoundRolePrefix,
        suffix_ids: &Bound<'_, PyAny>,
        target_ids: &Bound<'_, PyAny>,
    ) -> PyResult<usize> {
        let (s, t) = teacher_ids(suffix_ids, target_ids, |n, k| {
            self.0.input_counts(&prefix.0, n, k).map_err(error)
        })?;
        py.detach(|| self.0.add_answer(&prefix.0, &s, &t))
            .map_err(error)
    }
    #[pyo3(signature=(*, max_gain, features="hidden_affine"))]
    fn propose_step(
        &self,
        py: Python<'_>,
        max_gain: &Bound<'_, PyAny>,
        features: &str,
    ) -> PyResult<(Py<PyAny>, Option<PySpanDelegateResponse>)> {
        reject_bool(max_gain)?;
        let g = max_gain.extract()?;
        let mode = DelegateFeatures::parse(features).map_err(error)?;
        let u = py.detach(|| self.0.propose_step(mode, g)).map_err(error)?;
        Ok((
            crate::json::json_to_py(py, &serde_json::to_value(u.report).map_err(error)?)?,
            u.response.map(PySpanDelegateResponse),
        ))
    }
}
