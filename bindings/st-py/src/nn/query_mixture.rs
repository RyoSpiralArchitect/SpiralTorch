// SPDX-License-Identifier: AGPL-3.0-or-later
use crate::channel_affine::{dimension, reject_bool, sequence, sequence_len};
use pyo3::{exceptions::PyValueError, prelude::*};
use st_nn::query_mixture::{
    bounded_spec, CausalRead, MetricPairGradients, MetricPairPlan, ProjectedRouter,
    RouterGradients, MAX_VALUES,
};

/// Mix flat [B,H,Q,S,K] scores with [B,Q,H*K] logits plus an optional [H,K] table.
/// Does not normalize over keys or apply an attention mask.
#[pyclass(name = "ProjectedQueryMixture", module = "spiraltorch.nn", frozen)]
pub(crate) struct PyMixture {
    pub(crate) inner: ProjectedRouter,
}

#[pyclass(name = "ProjectedQueryGradients", module = "spiraltorch.nn", frozen)]
pub(crate) struct PyGradients {
    pub(crate) inner: RouterGradients,
}

#[pyclass(name = "MetricPairParameters", module = "spiraltorch.nn", frozen)]
struct PyMetricParameters {
    #[pyo3(get)]
    coordinates: Vec<f32>,
    #[pyo3(get)]
    raw_gain: Vec<f32>,
    #[pyo3(get)]
    curvature: f32,
}

#[pyclass(name = "MetricPairGradients", module = "spiraltorch.nn", frozen)]
struct PyMetricGradients {
    inner: MetricPairGradients,
}

#[pymethods]
impl PyMetricGradients {
    #[getter]
    fn coordinates(&self) -> Vec<f32> {
        self.inner.coordinates().to_vec()
    }

    #[getter]
    fn raw_gain(&self) -> Vec<f32> {
        self.inner.raw_gain().to_vec()
    }

    #[getter]
    fn curvature(&self) -> f32 {
        self.inner.curvature()
    }

    /// Validate a new metric without modifying the saved inputs or KV history.
    fn sgd(
        &self,
        py: Python<'_>,
        coordinate_rate: &Bound<'_, PyAny>,
        gain_rate: &Bound<'_, PyAny>,
        curvature_rate: &Bound<'_, PyAny>,
    ) -> PyResult<PyMetricParameters> {
        let rate = |value: &Bound<'_, PyAny>| {
            reject_bool(value)?;
            value.extract::<f64>()
        };
        let (x, g, k) = (
            rate(coordinate_rate)?,
            rate(gain_rate)?,
            rate(curvature_rate)?,
        );
        let next = py
            .detach(|| self.inner.sgd(x, g, k))
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        Ok(PyMetricParameters {
            coordinates: next.coordinates,
            raw_gain: next.raw_gain,
            curvature: next.curvature,
        })
    }
}

#[pyclass(name = "ProjectedQueryAttention", module = "spiraltorch.nn", frozen)]
struct PyRead {
    inner: CausalRead,
}

#[pyclass(
    name = "ProjectedQueryAttentionGradients",
    module = "spiraltorch.nn",
    frozen
)]
struct PyReadGradients {
    #[pyo3(get)]
    query: Vec<f32>,
    #[pyo3(get)]
    key: Vec<f32>,
    #[pyo3(get)]
    value: Vec<f32>,
    #[pyo3(get)]
    router: Py<PyGradients>,
}

#[pymethods]
impl PyMixture {
    #[new]
    #[pyo3(signature = (shape, components, projection, shared_logits=None))]
    fn new(
        py: Python<'_>,
        shape: &Bound<'_, PyAny>,
        components: &Bound<'_, PyAny>,
        projection: &Bound<'_, PyAny>,
        shared_logits: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        let mut axes = [0; 5];
        if sequence_len(shape)? != axes.len() {
            return Err(PyValueError::new_err("expected [B,H,Q,S,K]"));
        }
        for (i, axis) in axes.iter_mut().enumerate() {
            *axis = dimension(&shape.get_item(i)?)?;
        }
        let spec = bounded_spec(axes).map_err(PyValueError::new_err)?;
        let components = sequence(components, MAX_VALUES, spec.len())?;
        let projection = sequence(projection, MAX_VALUES, spec.router_len())?;
        let table = shared_logits
            .map(|values| sequence(values, MAX_VALUES, spec.projection_shape()[2]))
            .transpose()?;
        py.detach(|| ProjectedRouter::new(spec, &components, projection, table))
            .map(|inner| Self { inner })
            .map_err(|e| PyValueError::new_err(e.to_string()))
    }

    /// [B,H,T,D] dimensions; share each [B,T,D] coordinate between both metrics.
    #[staticmethod]
    #[pyo3(signature = (shape, coordinates, raw_gain, curvature, projection, shared_logits=None))]
    fn from_metric_pair(
        py: Python<'_>,
        shape: &Bound<'_, PyAny>,
        coordinates: &Bound<'_, PyAny>,
        raw_gain: &Bound<'_, PyAny>,
        curvature: &Bound<'_, PyAny>,
        projection: &Bound<'_, PyAny>,
        shared_logits: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        let mut axes = [0; 4];
        if sequence_len(shape)? != axes.len() {
            return Err(PyValueError::new_err("expected [B,H,T,D]"));
        }
        for (i, axis) in axes.iter_mut().enumerate() {
            *axis = dimension(&shape.get_item(i)?)?;
        }
        reject_bool(curvature)?;
        let plan = MetricPairPlan::new(axes, curvature.extract()?)
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        let coords = sequence(coordinates, MAX_VALUES, plan.coordinates_len())?;
        let gain = sequence(raw_gain, MAX_VALUES, axes[1])?;
        let spec = plan.spec();
        let projection = sequence(projection, MAX_VALUES, spec.router_len())?;
        let table = shared_logits
            .map(|x| sequence(x, MAX_VALUES, spec.projection_shape()[2]))
            .transpose()?;
        py.detach(|| plan.project(&coords, &gain, projection, table))
            .map(|inner| Self { inner })
            .map_err(|e| PyValueError::new_err(e.to_string()))
    }

    #[getter]
    fn execution_backend(&self) -> &'static str {
        "rust_f32_cpu"
    }

    #[getter]
    fn shape(&self) -> Vec<usize> {
        self.inner.mixture().spec().shape().to_vec()
    }

    #[getter]
    fn projection_shape(&self) -> Vec<usize> {
        self.inner.mixture().spec().projection_shape().to_vec()
    }

    #[getter]
    fn output(&self) -> Vec<f32> {
        self.inner.mixture().output().to_vec()
    }

    #[getter]
    fn weights(&self) -> Vec<f32> {
        self.inner.mixture().weights().to_vec()
    }

    /// Pull back a flat [B,H,Q,S] cotangent. No parameter updates.
    fn backward(&self, py: Python<'_>, seed: &Bound<'_, PyAny>) -> PyResult<PyGradients> {
        let seed = sequence(seed, MAX_VALUES, self.inner.mixture().spec().output_len())?;
        py.detach(|| self.inner.backward(&seed))
            .map(|inner| PyGradients { inner })
            .map_err(|e| PyValueError::new_err(e.to_string()))
    }

    /// Read Q/K/V with mixed scores as the causal attention pair bias.
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (query, key, value, head_dim, query_offset=None, key_lag=None))]
    fn causal_attention(
        &self,
        py: Python<'_>,
        query: &Bound<'_, PyAny>,
        key: &Bound<'_, PyAny>,
        value: &Bound<'_, PyAny>,
        head_dim: &Bound<'_, PyAny>,
        query_offset: Option<&Bound<'_, PyAny>>,
        key_lag: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<PyRead> {
        let plan = self
            .inner
            .causal_plan(
                dimension(head_dim)?,
                query_offset.map(dimension).transpose()?.unwrap_or(0),
                key_lag.map(dimension).transpose()?.unwrap_or(0),
            )
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        let query = sequence(query, MAX_VALUES, plan.query_len())?;
        let key = sequence(key, MAX_VALUES, plan.key_value_len())?;
        let value = sequence(value, MAX_VALUES, plan.key_value_len())?;
        py.detach(|| plan.forward(query, key, value))
            .map(|inner| PyRead { inner })
            .map_err(|e| PyValueError::new_err(e.to_string()))
    }
}

#[pymethods]
impl PyRead {
    #[getter]
    fn output(&self) -> Vec<f32> {
        self.inner.output().to_vec()
    }

    /// Direct Q/K/V and router derivatives treating routing features as independent.
    fn backward(&self, py: Python<'_>, seed: &Bound<'_, PyAny>) -> PyResult<PyReadGradients> {
        let seed = sequence(seed, MAX_VALUES, self.inner.output().len())?;
        let grad = py
            .detach(|| self.inner.backward(&seed))
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        Ok(PyReadGradients {
            query: grad.query,
            key: grad.key,
            value: grad.value,
            router: Py::new(py, PyGradients { inner: grad.router })?,
        })
    }

    /// Seed the read output [B,H,Q,D]; no gradients for the frozen Q/K/V.
    fn backward_router(&self, py: Python<'_>, seed: &Bound<'_, PyAny>) -> PyResult<PyGradients> {
        let seed = sequence(seed, MAX_VALUES, self.inner.output().len())?;
        py.detach(|| self.inner.backward_router(&seed))
            .map(|inner| PyGradients { inner })
            .map_err(|e| PyValueError::new_err(e.to_string()))
    }
}

#[pymethods]
impl PyGradients {
    /// Differentiate the inputs of from_metric_pair; reject raw score tapes.
    fn metric_gradients(&self, py: Python<'_>) -> PyResult<PyMetricGradients> {
        py.detach(|| self.inner.metric_gradients())
            .map(|inner| PyMetricGradients { inner })
            .map_err(|e| PyValueError::new_err(e.to_string()))
    }

    #[getter]
    fn components(&self) -> Vec<f32> {
        self.inner.components().to_vec()
    }

    #[getter]
    fn projection(&self) -> Vec<f32> {
        self.inner.projection().to_vec()
    }

    /// Reduce over batches and queries for a shared [H,K] offset (zero if omitted).
    fn sum_for_shared_logits(&self, py: Python<'_>) -> PyResult<Vec<f32>> {
        py.detach(|| self.inner.sum_for_shared_logits())
            .map_err(|e| PyValueError::new_err(e.to_string()))
    }

    /// Propose an SGD table from the saved logits without changing the tape.
    fn sgd_shared_logits(
        &self,
        py: Python<'_>,
        learning_rate: &Bound<'_, PyAny>,
    ) -> PyResult<Vec<f32>> {
        reject_bool(learning_rate)?;
        let rate = learning_rate.extract::<f64>()?;
        py.detach(|| self.inner.sgd_shared_logits(rate))
            .map_err(|e| PyValueError::new_err(e.to_string()))
    }
}

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PyMixture>()?;
    module.add_class::<PyRead>()?;
    module.add_class::<PyReadGradients>()?;
    module.add_class::<PyMetricParameters>()?;
    module.add_class::<PyMetricGradients>()?;
    module.add_class::<crate::causal_lm::PyRouterContext>()?;
    crate::causal_lm::metric_encoder::register(module)?;
    crate::causal_lm::query_geometry::register(module)?;
    module.add_class::<PyGradients>()
}
