// SPDX-License-Identifier: AGPL-3.0-or-later
use super::*;
use crate::channel_affine::{sequence, sequence_len};
use st_nn::causal_lm::{
    MetricEncoder, MetricEncoderConfig, MetricEncoderContext, MetricEncoderLoss,
    NativeCausalLmContext,
};

mod product;

#[pyclass(name = "MetricEncoder", module = "spiraltorch.nn", frozen)]
pub(crate) struct PyEncoder(MetricEncoder);
#[pyclass(name = "MetricEncoderLoss", module = "spiraltorch.nn", frozen)]
struct PyLoss(MetricEncoderLoss);
#[pyclass(name = "MetricEncoderContext", module = "spiraltorch.nn", frozen)]
struct PyContext(MetricEncoderContext);

pub(crate) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PyEncoder>()?;
    module.add_class::<PyLoss>()?;
    module.add_class::<product::PyProduct>()?;
    module.add_class::<product::PyProductContext>()?;
    module.add_class::<product::PyMetricChoice>()?;
    module.add_class::<product::PyMetricFit>()?;
    module.add_class::<product::PyMetricRace>()?;
    module.add_class::<product::PyMetricBudget>()?;
    module.add_class::<product::PyMetricTracker>()?;
    module.add_class::<product::PyMetricBank>()?;
    module.add_class::<product::PyMetricRecall>()?;
    module.add_class::<product::PyMetricAlignment>()?;
    module.add_class::<product::PyMetricRefinement>()?;
    module.add_class::<product::PyRankedSession>()?;
    module.add_class::<product::PyPlaneProbe>()?;
    module.add_class::<product::PyPlaneChoice>()?;
    module.add_class::<product::PyTangentStep>()?;
    module.add_class::<PyContext>()
}

fn number(v: &Bound<'_, PyAny>) -> PyResult<f64> {
    reject_bool(v)?;
    v.extract()
}

pub(super) fn bind(
    model: &NativeCausalLm,
    layer: &Bound<'_, PyAny>,
    dim: &Bound<'_, PyAny>,
    parameters: &Bound<'_, PyAny>,
    raw_gain: &Bound<'_, PyAny>,
    curvature: &Bound<'_, PyAny>,
    radius: &Bound<'_, PyAny>,
) -> PyResult<PyEncoder> {
    let cfg = MetricEncoderConfig::from_f64(
        dimension(layer)?,
        dimension(dim)?,
        number(curvature)?,
        number(radius)?,
    )
    .map_err(error)?;
    let n = model.metric_encoder_parameter_count(cfg).map_err(error)?;
    let h = model.config().heads;
    model
        .metric_encoder(cfg, sequence(parameters, n, n)?, sequence(raw_gain, h, h)?)
        .map(PyEncoder)
        .map_err(error)
}

#[pymethods]
impl PyEncoder {
    /// Select only this factor's product distance. Standalone reads are unchanged.
    fn with_product_metric(&self, metric: &str) -> PyResult<Self> {
        self.0
            .with_product_metric(metric.parse().map_err(error)?)
            .map(Self)
            .map_err(error)
    }

    #[getter]
    fn product_metric(&self) -> &'static str {
        self.0.product_metric().key()
    }

    /// Rotate real axes from two complex components, in radians.
    fn rotated_projective_plane(
        &self,
        py: Python<'_>,
        a: &Bound<'_, PyAny>,
        b: &Bound<'_, PyAny>,
        angle: &Bound<'_, PyAny>,
    ) -> PyResult<Self> {
        let (a, b, angle) = (dimension(a)?, dimension(b)?, number(angle)?);
        py.detach(|| self.0.rotated_projective_plane(a, b, angle))
            .map(Self)
            .map_err(error)
    }

    /// Two curved scores, mixed by this encoder's policy on its local decoder.
    fn product(&self, right: &PyEncoder) -> PyResult<product::PyProduct> {
        self.0
            .product(&right.0)
            .map(product::PyProduct)
            .map_err(error)
    }

    /// Only change the coordinate inputs, not the decoder or its query policy.
    fn with_chart_source(&self, source: &str) -> PyResult<Self> {
        Ok(Self(
            self.0.with_chart_source(source.parse().map_err(error)?),
        ))
    }

    #[getter]
    fn chart_source(&self) -> &'static str {
        self.0.chart_source().key()
    }

    /// Hide these IDs from this chart's token term, not from Q or the decoder.
    fn with_masked_chart_tokens(&self, ids: &Bound<'_, PyAny>) -> PyResult<Self> {
        let n = sequence_len(ids)?;
        if n > self.0.chart_token_mask_limit() {
            return Err(error("metric chart token mask too large"));
        }
        self.0
            .with_masked_chart_tokens(tokens(ids, n)?)
            .map(Self)
            .map_err(error)
    }

    #[getter]
    fn masked_chart_tokens(&self) -> Vec<usize> {
        self.0.masked_chart_tokens().to_vec()
    }

    /// Copy the affine Q gate, feature mode and decay, not the donor's model or scores.
    fn with_query_policy(&self, router: &query_geometry::PyGate) -> PyResult<Self> {
        self.0.with_query_policy(&router.0).map(Self).map_err(error)
    }

    fn without_query_policy(&self) -> Self {
        Self(self.0.without_query_policy())
    }

    #[getter]
    fn policy_parameters(&self) -> Option<Vec<f32>> {
        self.0.policy_parameters().map(<[f32]>::to_vec)
    }

    #[getter]
    fn policy_decay(&self) -> Option<f32> {
        self.0.policy_decay()
    }

    #[getter]
    fn policy_uses_energy(&self) -> Option<bool> {
        self.0.policy_uses_energy()
    }

    /// Return flat logits and [B,H,T,2] policy probabilities in a single pass.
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
                .map(|r| (r.logits.data().to_vec(), r.weights))
        })
        .map_err(error)
    }

    #[getter]
    fn parameters(&self) -> Vec<f32> {
        self.0.parameters().to_vec()
    }
    #[getter]
    fn raw_gain(&self) -> Vec<f32> {
        self.0.raw_gain().to_vec()
    }
    #[getter]
    fn curvature(&self) -> f32 {
        self.0.config().curvature
    }
    #[getter]
    fn radius(&self) -> f64 {
        self.0.config().radius_f64()
    }
    #[getter]
    fn dimension(&self) -> usize {
        self.0.config().dimension
    }
    #[getter]
    fn layer(&self) -> usize {
        self.0.config().layer
    }

    fn coordinates(
        &self,
        py: Python<'_>,
        ids: &Bound<'_, PyAny>,
        shape: &Bound<'_, PyAny>,
    ) -> PyResult<Vec<f32>> {
        let shape = super::shape(shape)?;
        let ids = tokens(ids, self.0.coordinate_input_count(shape).map_err(error)?)?;
        py.detach(|| self.0.coordinates(&ids, shape)).map_err(error)
    }

    #[pyo3(signature=(ids,shape,*,last_only=true))]
    fn logits(
        &self,
        py: Python<'_>,
        ids: &Bound<'_, PyAny>,
        shape: &Bound<'_, PyAny>,
        last_only: bool,
    ) -> PyResult<Vec<f32>> {
        let shape = super::shape(shape)?;
        let ids = tokens(ids, self.0.input_count(shape, last_only).map_err(error)?)?;
        py.detach(|| {
            self.0
                .logits(&ids, shape, last_only)
                .map(|t| t.data().to_vec())
        })
        .map_err(error)
    }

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
        let ids = tokens(
            prompt_ids,
            self.0
                .prefill_count(prompt_ids.len()?, budget)
                .map_err(error)?,
        )?;
        py.detach(|| self.0.prefill(ids, budget))
            .map(PyContext)
            .map_err(error)
    }
}

#[pymethods]
impl PyLoss {
    /// Horizontal derivatives in canonical axis order, not SGD increments.
    fn projective_tangent_gradients(&self, py: Python<'_>) -> PyResult<Vec<f32>> {
        py.detach(|| self.0.projective_tangent_gradients())
            .map_err(error)
    }

    /// One simultaneous chart rotation with a shared angular norm limit.
    fn sgd_projective_tangent(
        &self,
        py: Python<'_>,
        rate: &Bound<'_, PyAny>,
        max_norm: &Bound<'_, PyAny>,
    ) -> PyResult<PyEncoder> {
        let (rate, max_norm) = (number(rate)?, number(max_norm)?);
        py.detach(|| self.0.sgd_projective_tangent(rate, max_norm))
            .map(PyEncoder)
            .map_err(error)
    }

    fn projective_plane_gradient(
        &self,
        py: Python<'_>,
        a: &Bound<'_, PyAny>,
        b: &Bound<'_, PyAny>,
    ) -> PyResult<f32> {
        let (a, b) = (dimension(a)?, dimension(b)?);
        py.detach(|| self.0.projective_plane_gradient(a, b))
            .map_err(error)
    }

    /// Immutable angular step; other parameter groups stay frozen.
    fn sgd_projective_plane(
        &self,
        py: Python<'_>,
        a: &Bound<'_, PyAny>,
        b: &Bound<'_, PyAny>,
        rate: &Bound<'_, PyAny>,
    ) -> PyResult<PyEncoder> {
        let (a, b, rate) = (dimension(a)?, dimension(b)?, number(rate)?);
        py.detach(|| self.0.sgd_projective_plane(a, b, rate))
            .map(PyEncoder)
            .map_err(error)
    }

    #[getter]
    fn policy_gradients(&self) -> Option<Vec<f32>> {
        self.0.policy_gradients().map(<[f32]>::to_vec)
    }

    /// Train only the gate. Zero rates freeze parameters without resetting them.
    fn sgd_policy(
        &self,
        py: Python<'_>,
        intercept_rate: &Bound<'_, PyAny>,
        slope_rate: &Bound<'_, PyAny>,
    ) -> PyResult<PyEncoder> {
        let intercept = number(intercept_rate)?;
        let slopes = number(slope_rate)?;
        py.detach(|| self.0.sgd_policy(intercept, slopes))
            .map(PyEncoder)
            .map_err(error)
    }

    fn sgd_joint(
        &self,
        py: Python<'_>,
        parameter_rate: &Bound<'_, PyAny>,
        gain_rate: &Bound<'_, PyAny>,
        curvature_rate: &Bound<'_, PyAny>,
        policy_rate: &Bound<'_, PyAny>,
    ) -> PyResult<PyEncoder> {
        let rates = [
            number(parameter_rate)?,
            number(gain_rate)?,
            number(curvature_rate)?,
            number(policy_rate)?,
        ];
        py.detach(|| self.0.sgd_joint(rates[0], rates[1], rates[2], rates[3]))
            .map(PyEncoder)
            .map_err(error)
    }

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
    #[getter]
    fn raw_gain_gradients(&self) -> Vec<f32> {
        self.0.raw_gain_gradients().to_vec()
    }
    #[getter]
    fn curvature_gradient(&self) -> f32 {
        self.0.curvature_gradient()
    }

    fn sgd(
        &self,
        py: Python<'_>,
        parameter_rate: &Bound<'_, PyAny>,
        gain_rate: &Bound<'_, PyAny>,
        curvature_rate: &Bound<'_, PyAny>,
    ) -> PyResult<PyEncoder> {
        let rates = (
            number(parameter_rate)?,
            number(gain_rate)?,
            number(curvature_rate)?,
        );
        py.detach(|| self.0.sgd(rates.0, rates.1, rates.2))
            .map(PyEncoder)
            .map_err(error)
    }
}

#[pymethods]
impl PyContext {
    #[getter]
    fn last_weights(&self) -> Vec<f32> {
        self.0.last_weights().to_vec()
    }

    #[getter]
    fn token_count(&self) -> usize {
        self.0.token_ids().len()
    }
    #[getter]
    fn cache_values(&self) -> usize {
        self.0.cache_values()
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
