// SPDX-License-Identifier: AGPL-3.0-or-later
use super::{tensor_err_to_py, PyAutogradTensor};
use crate::runtime::{orbit_request, payload_to_py};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use st_core::inference::choice_orbit::{ChoiceTrace, ChoiceTraceError, ChoiceTraceSpec};

fn invalid(error: ChoiceTraceError) -> PyErr {
    PyValueError::new_err(format!("invalid choice trace: {error}"))
}

#[pyclass(module = "spiraltorch", name = "_ChoiceTrace", frozen)]
pub(super) struct PyChoiceTrace(ChoiceTrace);

#[pymethods]
impl PyChoiceTrace {
    #[new]
    fn new(spec: &Bound<'_, PyAny>) -> PyResult<Self> {
        orbit_request::<ChoiceTraceSpec>(spec)?
            .build()
            .map(Self)
            .map_err(invalid)
    }

    fn advance(&self, edit: &Bound<'_, PyAny>) -> PyResult<Self> {
        self.0
            .advance(orbit_request(edit)?)
            .map(Self)
            .map_err(invalid)
    }

    fn frame(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        payload_to_py(py, &self.0, "cannot encode choice trace")
    }

    fn gather_orders(&self) -> PyResult<Vec<Vec<usize>>> {
        self.0.gather_orders().map_err(invalid)
    }

    fn outcomes(&self, py: Python<'_>, query: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        let table = self.0.outcomes(orbit_request(query)?).map_err(invalid)?;
        payload_to_py(py, table, "cannot encode choice trace outcomes")
    }

    fn weighted(
        &self,
        py: Python<'_>,
        laws: &PyAutogradTensor,
        query: &Bound<'_, PyAny>,
    ) -> PyResult<Py<PyAny>> {
        let table = self.0.outcomes(orbit_request(query)?).map_err(invalid)?;
        let columns = py
            .detach(|| table.weighted(&laws.inner))
            .map_err(tensor_err_to_py)?;
        payload_to_py(py, columns, "cannot encode weighted choice outcomes")
    }

    fn readout(
        &self,
        py: Python<'_>,
        laws: &PyAutogradTensor,
        query: &Bound<'_, PyAny>,
    ) -> PyResult<PyAutogradTensor> {
        let table = self.0.outcomes(orbit_request(query)?).map_err(invalid)?;
        py.detach(|| table.readout(&laws.inner))
            .map(PyAutogradTensor::from_inner)
            .map_err(tensor_err_to_py)
    }
}
