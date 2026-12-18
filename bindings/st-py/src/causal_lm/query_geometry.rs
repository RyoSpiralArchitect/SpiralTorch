// SPDX-License-Identifier: AGPL-3.0-or-later
use super::*;
use crate::channel_affine::sequence;
use st_nn::causal_lm::{
    NativeCausalLmContext, QueryGeometryConfig, QueryGeometryContext, QueryGeometryLoss,
    QueryGeometryRouter,
};

#[pyclass(name = "QueryGeometryRouter", module = "spiraltorch.nn", frozen)]
pub(crate) struct PyGate(QueryGeometryRouter);
#[pyclass(name = "QueryGeometryLoss", module = "spiraltorch.nn", frozen)]
struct PyLoss(QueryGeometryLoss);
#[pyclass(name = "QueryGeometryContext", module = "spiraltorch.nn", frozen)]
struct PyContext(QueryGeometryContext);

pub(crate) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PyGate>()?;
    module.add_class::<PyLoss>()?;
    module.add_class::<PyContext>()
}

pub(super) fn bind(
    model: &NativeCausalLm,
    layer: &Bound<'_, PyAny>,
    parameters: &Bound<'_, PyAny>,
    curvature: &Bound<'_, PyAny>,
    radius: &Bound<'_, PyAny>,
    raw_gain: &Bound<'_, PyAny>,
    decay: &Bound<'_, PyAny>,
) -> PyResult<PyGate> {
    for v in [curvature, radius, raw_gain, decay] {
        reject_bool(v)?;
    }
    let config = QueryGeometryConfig::from_f64(
        dimension(layer)?,
        curvature.extract()?,
        radius.extract()?,
        raw_gain.extract()?,
        decay.extract()?,
    )
    .map_err(error)?;
    let n = model
        .query_geometry_parameter_count(config)
        .map_err(error)?;
    model
        .query_geometry(config, sequence(parameters, n, n)?)
        .map(PyGate)
        .map_err(error)
}

#[pymethods]
impl PyGate {
    #[getter]
    fn parameters(&self) -> Vec<f32> {
        self.0.parameters().to_vec()
    }

    /// Return (flat logits, [B,H,T,2] mixture probabilities) from one native pass.
    #[pyo3(signature=(ids,shape,*,last_only=true))]
    fn forward(
        &self,
        py: Python<'_>,
        ids: &Bound<'_, PyAny>,
        shape: &Bound<'_, PyAny>,
        last_only: bool,
    ) -> PyResult<(Vec<f32>, Vec<f32>)> {
        let shape = super::shape(shape)?;
        let ids = tokens(ids, self.0.input_count(shape, last_only).map_err(error)?)?;
        py.detach(|| {
            self.0
                .forward(&ids, shape, last_only)
                .map(|read| (read.logits.data().to_vec(), read.weights))
        })
        .map_err(error)
    }

    /// Compute the gate gradient on [B,T+1] windows. -100 ignores a label, not an input.
    #[pyo3(signature=(windows,shape,*,labels=None))]
    fn loss_gradients(
        &self,
        py: Python<'_>,
        windows: &Bound<'_, PyAny>,
        shape: &Bound<'_, PyAny>,
        labels: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<PyLoss> {
        let shape = super::shape(shape)?;
        let n = self
            .0
            .loss_input_count(shape, labels.is_some())
            .map_err(error)?;
        let ids = tokens(windows, n)?;
        let labels = loss_labels(labels, n)?;
        py.detach(|| self.0.loss_gradients(&ids, shape, labels.as_deref()))
            .map(PyLoss)
            .map_err(error)
    }

    #[pyo3(signature=(prompt_ids,*,max_cache_values=None))]
    fn prefill(
        &self,
        py: Python<'_>,
        prompt_ids: &Bound<'_, PyAny>,
        max_cache_values: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<PyContext> {
        let budget = limit(
            max_cache_values,
            NativeCausalLmContext::DEFAULT_MAX_CACHE_VALUES,
        )?;
        let prompt = tokens(
            prompt_ids,
            self.0
                .prefill_count(prompt_ids.len()?, budget)
                .map_err(error)?,
        )?;
        py.detach(|| self.0.prefill(prompt, budget))
            .map(PyContext)
            .map_err(error)
    }
}

#[pymethods]
impl PyLoss {
    #[getter]
    fn loss(&self) -> f32 {
        self.0.loss
    }
    #[getter]
    fn target_tokens(&self) -> usize {
        self.0.target_tokens
    }
    #[getter]
    fn gradients(&self) -> Vec<f32> {
        self.0.gradients().to_vec()
    }
    fn sgd(&self, rate: &Bound<'_, PyAny>) -> PyResult<PyGate> {
        reject_bool(rate)?;
        self.0.sgd(rate.extract()?).map(PyGate).map_err(error)
    }
}

#[pymethods]
impl PyContext {
    #[getter]
    fn token_count(&self) -> usize {
        self.0.token_ids().len()
    }
    #[getter]
    fn cache_values(&self) -> usize {
        self.0.cache_values()
    }
    #[getter]
    fn last_weights(&self) -> Vec<f32> {
        self.0.last_weights().to_vec()
    }
    fn next_logits(&self) -> Vec<f32> {
        self.0.logit_values().to_vec()
    }
    fn with_suffix(&self, py: Python<'_>, suffix_ids: &Bound<'_, PyAny>) -> PyResult<Self> {
        let ids = tokens(
            suffix_ids,
            self.0
                .suffix_input_count(suffix_ids.len()?)
                .map_err(error)?,
        )?;
        py.detach(|| self.0.with_suffix(&ids))
            .map(Self)
            .map_err(error)
    }
}
