// SPDX-License-Identifier: AGPL-3.0-or-later
use super::{tensor_err_to_py, PyAutogradTensor};
use crate::runtime::{orbit_request, payload_to_py};
use pyo3::prelude::*;
use st_tensor::{ChoiceLedger, ChoiceLedgerEvent, ChoiceLedgerSpec};

#[pyclass(module = "spiraltorch", name = "_ChoiceLedger", frozen)]
pub(super) struct PyChoiceLedger(ChoiceLedger);

#[pymethods]
impl PyChoiceLedger {
    #[new]
    fn new(state: &PyAutogradTensor, spec: &Bound<'_, PyAny>) -> PyResult<Self> {
        let config = orbit_request::<ChoiceLedgerSpec>(spec)?;
        ChoiceLedger::new(&state.inner, config.write_mask)
            .map(Self)
            .map_err(tensor_err_to_py)
    }

    fn advance(
        &self,
        py: Python<'_>,
        routes: &PyAutogradTensor,
        spec: &Bound<'_, PyAny>,
    ) -> PyResult<Self> {
        let event = orbit_request::<ChoiceLedgerEvent>(spec)?;
        py.detach(|| self.0.advance_event(&routes.inner, event))
            .map(Self)
            .map_err(tensor_err_to_py)
    }

    fn state(&self) -> PyAutogradTensor {
        PyAutogradTensor::from_inner(self.0.state().clone())
    }

    fn write_mask(&self) -> Vec<bool> {
        self.0.write_mask().to_vec()
    }

    fn route_history(&self) -> Vec<bool> {
        self.0.route_history().to_vec()
    }

    fn detach(&self) -> PyResult<Self> {
        self.0.detach().map(Self).map_err(tensor_err_to_py)
    }

    fn restrict(&self, spec: &Bound<'_, PyAny>) -> PyResult<Self> {
        let config = orbit_request::<ChoiceLedgerSpec>(spec)?;
        self.0
            .restrict(config.write_mask)
            .map(Self)
            .map_err(tensor_err_to_py)
    }

    fn snapshot(&self, py: Python<'_>, axes: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        let data = self
            .0
            .snapshot(orbit_request(axes)?)
            .map_err(tensor_err_to_py)?;
        payload_to_py(py, data, "choice ledger snapshot")
    }

    #[staticmethod]
    fn from_snapshot(
        data: &Bound<'_, PyAny>,
        axes: &Bound<'_, PyAny>,
        spec: &Bound<'_, PyAny>,
    ) -> PyResult<Self> {
        let config = orbit_request::<ChoiceLedgerSpec>(spec)?;
        ChoiceLedger::from_snapshot(
            orbit_request(data)?,
            &orbit_request(axes)?,
            &config.write_mask,
        )
        .map(Self)
        .map_err(tensor_err_to_py)
    }
}
