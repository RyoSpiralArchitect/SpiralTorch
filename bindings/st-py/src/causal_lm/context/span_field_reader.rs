use super::*;
use st_nn::causal_lm::NativeCausalLmSpanFieldReader as Reader;

#[pyclass(name = "NativeCausalLmSpanFieldReader", module = "spiraltorch", frozen)]
pub(crate) struct PySpanFieldReader(pub(super) Reader);
#[pymethods]
impl PySpanFieldReader {
    #[pyo3(signature=(model, *, first_command, second_command, max_ticks, grade_schema_json))]
    fn tied_instruction_pair_fit(
        &self,
        py: Python<'_>,
        model: &PyNativeCausalLm,
        first_command: &Bound<'_, PyAny>,
        second_command: &Bound<'_, PyAny>,
        max_ticks: &Bound<'_, PyAny>,
        grade_schema_json: &Bound<'_, PyString>,
    ) -> PyResult<PyInstructionPairFit> {
        let ends = [dimension(first_command)?, dimension(second_command)?];
        let ticks = dimension(max_ticks)?;
        let bytes = session_input::text_bytes(grade_schema_json, Reader::MAX_GRADE_JSON_BYTES)?
            .as_bytes()
            .to_vec();
        py.detach(|| {
            self.0
                .tied_instruction_pair_fit(&model.inner, ends, ticks, &bytes)
        })
        .map(PyInstructionPairFit)
        .map_err(error)
    }
    #[staticmethod]
    #[pyo3(signature=(head,gate,response,payload,*,expected_id))]
    fn from_json(
        head: &PyBoundRoleArtifact,
        gate: &PySpanCommandGate,
        response: &PySpanDelegateResponse,
        payload: &Bound<'_, PyString>,
        expected_id: &Bound<'_, PyString>,
    ) -> PyResult<Self> {
        let raw = session_input::text_bytes(payload, Reader::MAX_JSON_BYTES)?;
        let pin = session_input::text_bytes(expected_id, 71)?;
        Reader::from_json(
            &head.0,
            &gate.0,
            &response.0,
            raw.as_bytes(),
            std::str::from_utf8(pin.as_bytes()).map_err(error)?,
        )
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
    fn field_start(&self, prefix: &PyBoundRolePrefix) -> usize {
        self.0.field_start(&prefix.0)
    }

    fn shared_teacher_answer(
        &self,
        py: Python<'_>,
        other: &PySpanResponseRoute,
        prefix: &PyBoundRolePrefix,
        suffix_ids: &Bound<'_, PyAny>,
        target_ids: &Bound<'_, PyAny>,
    ) -> PyResult<Py<PyAny>> {
        let (s, t) = teacher_ids(suffix_ids, target_ids, |n, k| {
            self.0
                .shared_teacher_counts(&other.0, &prefix.0, n, k)
                .map_err(error)
        })?;
        let a = py
            .detach(|| self.0.shared_teacher_answer(&other.0, &prefix.0, &s, &t))
            .map_err(error)?;
        crate::json::json_to_py(py, &serde_json::to_value(a).map_err(error)?)
    }
    fn teacher_answer(
        &self,
        py: Python<'_>,
        prefix: &PyBoundRolePrefix,
        suffix_ids: &Bound<'_, PyAny>,
        target_ids: &Bound<'_, PyAny>,
    ) -> PyResult<Py<PyAny>> {
        let (s, t) = teacher_ids(suffix_ids, target_ids, |n, k| {
            self.0.teacher_counts(&prefix.0, n, k).map_err(error)
        })?;
        let a = py
            .detach(|| self.0.teacher_answer(&prefix.0, &s, &t))
            .map_err(error)?;
        crate::json::json_to_py(py, &serde_json::to_value(a).map_err(error)?)
    }
    #[pyo3(signature=(prefix,suffix_ids,*,max_new_tokens))]
    fn query_generator(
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
        py.detach(|| self.0.query_generator(&prefix.0, &ids, h))
            .map(PySpanQueryGenerator)
            .map_err(error)
    }
}
