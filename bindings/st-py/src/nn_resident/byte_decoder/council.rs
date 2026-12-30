//! Borrow bounded Python values; scoring, credit and state all live in st-nn.
use super::*;
use pyo3::types::PyList;
use st_nn::resident::{ByteCouncil, ByteCouncilConfig};

#[pyclass(name = "ByteCouncil", module = "spiraltorch.nn")]
pub(super) struct PyByteCouncil {
    pub(super) inner: ByteCouncil,
}

pub(super) fn bounded_len(items: &Bound<'_, PyAny>) -> PyResult<usize> {
    if let Ok(values) = items.cast::<PyList>() {
        Ok(values.len())
    } else if let Ok(values) = items.cast::<PyTuple>() {
        Ok(values.len())
    } else {
        Err(PyTypeError::new_err("expected a list or tuple"))
    }
}

#[cfg(feature = "wgpu")]
pub(super) fn prompts(
    owner: &st_nn::resident::ResidentByteInference,
    items: &Bound<'_, PyAny>,
    count: usize,
) -> PyResult<Vec<Vec<u8>>> {
    let len = bounded_len(items)?;
    if !(1..=32).contains(&len) {
        return Err(PyValueError::new_err("expected 1..32 prompts"));
    }
    let mut rows = Vec::with_capacity(len);
    for i in 0..len {
        rows.push(items.get_item(i)?.cast_into::<PyBytes>()?);
    }
    owner
        .validate_generation(rows.iter().map(|p| p.as_bytes().len()), count)
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    Ok(rows.iter().map(|p| p.as_bytes().to_vec()).collect())
}

fn row(items: &Bound<'_, PyAny>) -> PyResult<Vec<f32>> {
    if bounded_len(items)? != 256 {
        return Err(PyValueError::new_err("expected 256 next-byte logits"));
    }
    (0..256)
        .map(|index| {
            let item = items.get_item(index)?;
            if item.is_instance_of::<PyBool>() {
                return Err(PyTypeError::new_err("a logit must not be a bool"));
            }
            item.extract()
        })
        .collect()
}

#[pymethods]
impl PyByteCouncil {
    #[new]
    #[pyo3(signature = (*, roundtable=true, golden=true, desire=true, topos=true, blackcat=true))]
    fn new(
        roundtable: bool,
        golden: bool,
        desire: bool,
        topos: bool,
        blackcat: bool,
    ) -> PyResult<Self> {
        let config = ByteCouncilConfig {
            roundtable,
            golden,
            desire,
            topos,
            blackcat,
        };
        let inner = ByteCouncil::new(config).map_err(|e| PyValueError::new_err(e.to_string()))?;
        Ok(Self { inner })
    }

    #[getter]
    fn observations(&self) -> u64 {
        self.inner.observations()
    }

    /// Serialize only the correction state. The decoder is a separate artifact.
    fn to_bytes<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyBytes>> {
        let encoded = self
            .inner
            .to_bytes()
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        Ok(PyBytes::new(py, &encoded))
    }

    #[staticmethod]
    fn from_bytes(data: &Bound<'_, PyBytes>) -> PyResult<Self> {
        let inner = ByteCouncil::from_bytes(data.as_bytes())
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        Ok(Self { inner })
    }

    /// Re-score one raw row. This never updates the adapter.
    fn predict<'py>(
        &self,
        py: Python<'py>,
        window: &Bound<'_, PyBytes>,
        logits: &Bound<'_, PyAny>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let decision = self
            .inner
            .predict(window.as_bytes(), &row(logits)?)
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        let result = PyDict::new(py);
        result.set_item("raw_byte", decision.raw_byte)?;
        result.set_item("selected_byte", decision.selected_byte)?;
        result.set_item("matched_bytes", decision.matched_bytes)?;
        result.set_item("matches", decision.matches)?;
        result.set_item("gain", decision.gain)?;
        result.set_item("logits", decision.logits)?;
        Ok(result)
    }

    /// One labelled update. Metrics refer to the decision before the update.
    fn observe<'py>(
        &mut self,
        py: Python<'py>,
        window: &Bound<'_, PyBytes>,
        logits: &Bound<'_, PyAny>,
        target: &Bound<'_, PyAny>,
    ) -> PyResult<Bound<'py, PyDict>> {
        if target.is_instance_of::<PyBool>() {
            return Err(PyTypeError::new_err("target must be a byte ID, not bool"));
        }
        let mut next = self.inner.clone();
        let update = next
            .observe(window.as_bytes(), &row(logits)?, target.extract()?)
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        let result = PyDict::new(py);
        result.set_item("observations", update.observations)?;
        result.set_item("raw_byte", update.raw_byte)?;
        result.set_item("selected_byte", update.selected_byte)?;
        result.set_item("gain", update.gain)?;
        result.set_item("raw_nll", update.raw_nll)?;
        result.set_item("selected_nll", update.selected_nll)?;
        result.set_item("gate_step_l2", update.gate_step_l2)?;
        self.inner = next;
        Ok(result)
    }
}
