use crate::json::json_to_py;
use crate::tensor::{parse_cross_entropy_config, parse_row_indices, tensor_err_to_py, PyTensor};
use pyo3::prelude::*;
use pyo3::types::PyModule;
use st_tensor::{
    AutogradBackwardReport, AutogradGraphSummary, AutogradPackedRhs, AutogradSgd, AutogradTensor,
    AUTOGRAD_CONTRACT_VERSION, AUTOGRAD_SEMANTIC_OWNER,
};

fn graph_summary_to_py(py: Python<'_>, summary: AutogradGraphSummary) -> PyResult<Py<PyAny>> {
    json_to_py(py, &summary.contract_payload())
}

fn backward_report_to_py(py: Python<'_>, report: AutogradBackwardReport) -> PyResult<Py<PyAny>> {
    json_to_py(py, &report.contract_payload())
}

/// Immutable Rust-owned packed RHS; obtain it from AutogradTensor.prepack_rhs().
#[pyclass(module = "spiraltorch", name = "AutogradPackedRhs", from_py_object)]
#[derive(Clone)]
pub(crate) struct PyAutogradPackedRhs {
    inner: AutogradPackedRhs,
}

#[pymethods]
impl PyAutogradPackedRhs {
    fn source_id(&self) -> u64 {
        self.inner.source_id()
    }

    fn shape(&self) -> (usize, usize) {
        self.inner.shape()
    }

    fn requires_grad(&self) -> bool {
        self.inner.requires_grad()
    }
}

/// Thin Python handle over the Rust-owned reverse-mode graph.
#[pyclass(module = "spiraltorch", name = "AutogradTensor", from_py_object)]
#[derive(Clone)]
pub(crate) struct PyAutogradTensor {
    inner: AutogradTensor,
}

impl PyAutogradTensor {
    fn from_inner(inner: AutogradTensor) -> Self {
        Self { inner }
    }
}

#[pymethods]
impl PyAutogradTensor {
    #[new]
    #[pyo3(signature = (value, requires_grad=true))]
    fn new(value: &PyTensor, requires_grad: bool) -> PyResult<Self> {
        AutogradTensor::from_tensor(value.inner.clone(), requires_grad)
            .map(Self::from_inner)
            .map_err(tensor_err_to_py)
    }

    #[staticmethod]
    fn variable(value: &PyTensor) -> PyResult<Self> {
        AutogradTensor::variable(value.inner.clone())
            .map(Self::from_inner)
            .map_err(tensor_err_to_py)
    }

    #[staticmethod]
    fn constant(value: &PyTensor) -> PyResult<Self> {
        AutogradTensor::constant(value.inner.clone())
            .map(Self::from_inner)
            .map_err(tensor_err_to_py)
    }

    fn id(&self) -> u64 {
        self.inner.id()
    }

    fn shape(&self) -> (usize, usize) {
        self.inner.shape()
    }

    fn requires_grad(&self) -> bool {
        self.inner.requires_grad()
    }

    fn operation_name(&self) -> &'static str {
        self.inner.operation_name()
    }

    fn value(&self) -> PyTensor {
        PyTensor::from_tensor(self.inner.value().clone())
    }

    fn grad(&self) -> Option<PyTensor> {
        self.inner.grad().map(PyTensor::from_tensor)
    }

    fn detach(&self) -> PyResult<Self> {
        self.inner
            .detach()
            .map(Self::from_inner)
            .map_err(tensor_err_to_py)
    }

    fn zero_grad(&self) {
        self.inner.zero_grad();
    }

    fn zero_grad_graph(&self) {
        self.inner.zero_grad_graph();
    }

    fn add(&self, rhs: &Self) -> PyResult<Self> {
        self.inner
            .add(&rhs.inner)
            .map(Self::from_inner)
            .map_err(tensor_err_to_py)
    }

    fn sub(&self, rhs: &Self) -> PyResult<Self> {
        self.inner
            .sub(&rhs.inner)
            .map(Self::from_inner)
            .map_err(tensor_err_to_py)
    }

    fn add_row(&self, bias: &Self) -> PyResult<Self> {
        self.inner
            .add_row(&bias.inner)
            .map(Self::from_inner)
            .map_err(tensor_err_to_py)
    }

    fn gather_rows(&self, indices: &Bound<'_, PyAny>, py: Python<'_>) -> PyResult<Self> {
        let indices = parse_row_indices(indices)?;
        py.detach(|| self.inner.gather_rows(&indices))
            .map(Self::from_inner)
            .map_err(tensor_err_to_py)
    }

    fn scatter_add_rows(
        &self,
        indices: &Bound<'_, PyAny>,
        output_rows: usize,
        py: Python<'_>,
    ) -> PyResult<Self> {
        let indices = parse_row_indices(indices)?;
        py.detach(|| self.inner.scatter_add_rows(&indices, output_rows))
            .map(Self::from_inner)
            .map_err(tensor_err_to_py)
    }

    fn relu(&self) -> PyResult<Self> {
        self.inner
            .relu()
            .map(Self::from_inner)
            .map_err(tensor_err_to_py)
    }

    fn gelu(&self) -> PyResult<Self> {
        self.inner
            .gelu()
            .map(Self::from_inner)
            .map_err(tensor_err_to_py)
    }

    fn row_softmax(&self) -> PyResult<Self> {
        self.inner
            .row_softmax()
            .map(Self::from_inner)
            .map_err(tensor_err_to_py)
    }

    #[pyo3(signature = (gamma, beta, *, epsilon=1e-5))]
    fn layer_norm_affine(
        &self,
        gamma: &Self,
        beta: &Self,
        epsilon: f32,
        py: Python<'_>,
    ) -> PyResult<Self> {
        py.detach(|| {
            self.inner
                .layer_norm_affine(&gamma.inner, &beta.inner, epsilon)
        })
        .map(Self::from_inner)
        .map_err(tensor_err_to_py)
    }

    fn row_log_softmax(&self, py: Python<'_>) -> PyResult<Self> {
        py.detach(|| self.inner.row_log_softmax())
            .map(Self::from_inner)
            .map_err(tensor_err_to_py)
    }

    fn crossed_role_contrast(
        &self,
        first_id: &Bound<'_, PyAny>,
        second_id: &Bound<'_, PyAny>,
        py: Python<'_>,
    ) -> PyResult<Py<PyAny>> {
        crate::tensor::crossed_role_report(
            py,
            self.inner.value(),
            crate::tensor::crossed_token_ids(first_id, second_id)?,
        )
    }

    fn crossed_role_loss(
        &self,
        first_id: &Bound<'_, PyAny>,
        second_id: &Bound<'_, PyAny>,
        py: Python<'_>,
    ) -> PyResult<Self> {
        let ids = crate::tensor::crossed_token_ids(first_id, second_id)?;
        py.detach(|| self.inner.crossed_role_loss(ids))
            .map(Self::from_inner)
            .map_err(tensor_err_to_py)
    }

    #[pyo3(signature = (labels, *, reduction="mean", ignore_index=-100, label_smoothing=0.0))]
    fn cross_entropy_with_logits(
        &self,
        labels: Vec<i64>,
        reduction: &str,
        ignore_index: i64,
        label_smoothing: f64,
        py: Python<'_>,
    ) -> PyResult<Self> {
        let config = parse_cross_entropy_config(reduction, ignore_index, label_smoothing)?;
        py.detach(|| self.inner.cross_entropy_with_logits(&labels, config))
            .map(Self::from_inner)
            .map_err(tensor_err_to_py)
    }

    fn hadamard(&self, rhs: &Self) -> PyResult<Self> {
        self.inner
            .hadamard(&rhs.inner)
            .map(Self::from_inner)
            .map_err(tensor_err_to_py)
    }

    fn matmul(&self, rhs: &Self) -> PyResult<Self> {
        self.inner
            .matmul(&rhs.inner)
            .map(Self::from_inner)
            .map_err(tensor_err_to_py)
    }

    fn prepack_rhs(&self, py: Python<'_>) -> PyResult<PyAutogradPackedRhs> {
        py.detach(|| self.inner.prepack_rhs())
            .map(|inner| PyAutogradPackedRhs { inner })
            .map_err(tensor_err_to_py)
    }

    fn matmul_prepacked(&self, py: Python<'_>, rhs: &PyAutogradPackedRhs) -> PyResult<Self> {
        py.detach(|| self.inner.matmul_prepacked(&rhs.inner))
            .map(Self::from_inner)
            .map_err(tensor_err_to_py)
    }

    fn scale(&self, factor: f32) -> PyResult<Self> {
        self.inner
            .scale(factor)
            .map(Self::from_inner)
            .map_err(tensor_err_to_py)
    }

    fn transpose(&self) -> PyResult<Self> {
        self.inner
            .transpose()
            .map(Self::from_inner)
            .map_err(tensor_err_to_py)
    }

    fn sum(&self) -> PyResult<Self> {
        self.inner
            .sum()
            .map(Self::from_inner)
            .map_err(tensor_err_to_py)
    }

    fn mean(&self) -> PyResult<Self> {
        self.inner
            .mean()
            .map(Self::from_inner)
            .map_err(tensor_err_to_py)
    }

    fn dot(&self, rhs: &Self) -> PyResult<Self> {
        self.inner
            .dot(&rhs.inner)
            .map(Self::from_inner)
            .map_err(tensor_err_to_py)
    }

    fn vector_jacobian_product(&self, input: &Self, seed: &PyTensor) -> PyResult<PyTensor> {
        self.inner
            .vector_jacobian_product(&input.inner, &seed.inner)
            .map(PyTensor::from_tensor)
            .map_err(tensor_err_to_py)
    }

    fn mean_squared_error(&self, target: &Self) -> PyResult<Self> {
        self.inner
            .mean_squared_error(&target.inner)
            .map(Self::from_inner)
            .map_err(tensor_err_to_py)
    }

    fn item(&self) -> PyResult<f32> {
        self.inner.item_f32().map_err(tensor_err_to_py)
    }

    #[pyo3(signature = (seed=None))]
    fn backward(&self, py: Python<'_>, seed: Option<&PyTensor>) -> PyResult<Py<PyAny>> {
        let report = match seed {
            Some(seed) => self.inner.backward_with_grad(&seed.inner),
            None => self.inner.backward(),
        }
        .map_err(tensor_err_to_py)?;
        backward_report_to_py(py, report)
    }

    fn graph_summary(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        graph_summary_to_py(py, self.inner.graph_summary())
    }

    fn __add__(&self, rhs: &Self) -> PyResult<Self> {
        self.add(rhs)
    }

    fn __sub__(&self, rhs: &Self) -> PyResult<Self> {
        self.sub(rhs)
    }

    fn __matmul__(&self, rhs: &Self) -> PyResult<Self> {
        self.matmul(rhs)
    }

    fn __repr__(&self) -> String {
        format!(
            "AutogradTensor(id={}, shape={:?}, requires_grad={}, operation='{}')",
            self.inner.id(),
            self.inner.shape(),
            self.inner.requires_grad(),
            self.inner.operation_name()
        )
    }
}

/// Rust-owned plain SGD. Fetch parameters again for every forward pass.
#[pyclass(module = "spiraltorch", name = "AutogradSgd")]
pub(crate) struct PyAutogradSgd {
    inner: AutogradSgd,
}

#[pymethods]
impl PyAutogradSgd {
    #[new]
    fn new(parameters: Vec<PyAutogradTensor>, learning_rate: f32) -> PyResult<Self> {
        AutogradSgd::new(
            parameters
                .into_iter()
                .map(|parameter| parameter.inner)
                .collect(),
            learning_rate,
        )
        .map(|inner| Self { inner })
        .map_err(tensor_err_to_py)
    }

    fn add_parameter(&mut self, parameter: &PyAutogradTensor) -> PyResult<usize> {
        self.inner
            .add_parameter(&parameter.inner)
            .map_err(tensor_err_to_py)
    }

    fn parameters(&self) -> Vec<PyAutogradTensor> {
        self.inner
            .parameters()
            .iter()
            .cloned()
            .map(PyAutogradTensor::from_inner)
            .collect()
    }

    fn parameter(&self, index: usize) -> PyResult<PyAutogradTensor> {
        self.inner
            .parameter(index)
            .map(PyAutogradTensor::from_inner)
            .map_err(tensor_err_to_py)
    }

    fn learning_rate(&self) -> f32 {
        self.inner.learning_rate()
    }

    fn set_learning_rate(&mut self, learning_rate: f32) -> PyResult<()> {
        self.inner
            .set_learning_rate(learning_rate)
            .map_err(tensor_err_to_py)
    }

    fn zero_grad(&self) {
        self.inner.zero_grad();
    }

    fn step(&mut self, py: Python<'_>) -> PyResult<()> {
        py.detach(|| self.inner.step()).map_err(tensor_err_to_py)
    }
}

pub(crate) fn register(_py: Python<'_>, module: &Bound<PyModule>) -> PyResult<()> {
    module.add_class::<PyAutogradTensor>()?;
    module.add_class::<PyAutogradPackedRhs>()?;
    module.add_class::<PyAutogradSgd>()?;
    module.add("AUTOGRAD_CONTRACT_VERSION", AUTOGRAD_CONTRACT_VERSION)?;
    module.add("AUTOGRAD_SEMANTIC_OWNER", AUTOGRAD_SEMANTIC_OWNER)?;
    Ok(())
}
