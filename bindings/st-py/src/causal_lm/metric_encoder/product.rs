// SPDX-License-Identifier: AGPL-3.0-or-later
use super::*;
use st_nn::causal_lm::{MetricProduct, MetricProductContext};

#[pyclass(name = "MetricProduct", module = "spiraltorch.nn", frozen)]
pub(super) struct PyProduct(pub(super) MetricProduct);
#[pyclass(name = "MetricProductContext", module = "spiraltorch.nn", frozen)]
pub(super) struct PyProductContext(MetricProductContext);
#[pyclass(name = "ProjectivePlaneProbe", module = "spiraltorch.nn", frozen)]
pub(super) struct PyPlaneProbe(st_nn::causal_lm::ProjectivePlaneProbe);
#[pyclass(name = "ProjectivePlaneChoice", module = "spiraltorch.nn", frozen)]
pub(super) struct PyPlaneChoice(st_nn::causal_lm::ProjectivePlaneChoice);
#[pyclass(name = "ProjectiveTangentStep", module = "spiraltorch.nn", frozen)]
pub(super) struct PyTangentStep(st_nn::causal_lm::ProjectiveTangentStep);

#[pymethods]
impl PyTangentStep {
    #[getter]
    fn encoder(&self) -> PyEncoder {
        PyEncoder(self.0.encoder.clone())
    }
    #[getter]
    fn target_tokens(&self) -> usize {
        self.0.target_tokens
    }
    #[getter]
    fn gradient_norm(&self) -> f64 {
        self.0.gradient_norm
    }
    #[getter]
    fn forward_passes(&self) -> usize {
        self.0.forward_passes()
    }
    #[getter]
    fn backward_passes(&self) -> usize {
        self.0.backward_passes()
    }
    #[getter]
    fn lengths(&self) -> Vec<f64> {
        self.0.lengths.clone()
    }
    #[getter]
    fn losses(&self) -> Vec<f32> {
        self.0.losses.clone()
    }
    #[getter]
    fn selected(&self) -> usize {
        self.0.selected
    }
}

#[pymethods]
impl PyPlaneChoice {
    #[getter]
    fn axes(&self) -> (usize, usize) {
        self.0.axes.into()
    }
    #[getter]
    fn initial_gradient(&self) -> f32 {
        self.0.initial_gradient
    }
    #[getter]
    fn candidates(&self) -> usize {
        self.0.candidates
    }
    #[getter]
    fn probe(&self) -> Option<PyPlaneProbe> {
        self.0.probe.clone().map(PyPlaneProbe)
    }
}

#[pymethods]
impl PyPlaneProbe {
    #[getter]
    fn encoder(&self) -> PyEncoder {
        PyEncoder(self.0.encoder.clone())
    }
    #[getter]
    fn losses(&self) -> Vec<f32> {
        self.0.losses.to_vec()
    }
    #[getter]
    fn target_tokens(&self) -> usize {
        self.0.target_tokens
    }
    #[getter]
    fn angular_curvature(&self) -> f64 {
        self.0.angular_curvature
    }
    #[getter]
    fn angle(&self) -> f64 {
        self.0.angle
    }
}

#[pymethods]
impl PyProduct {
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
    /// Return left and right partials of one CE. Only the left owns the policy.
    #[pyo3(signature=(windows,shape,*,labels=None))]
    fn loss_gradients(
        &self,
        py: Python<'_>,
        windows: &Bound<'_, PyAny>,
        shape: &Bound<'_, PyAny>,
        labels: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<(PyLoss, PyLoss)> {
        let shape = super::shape(shape)?;
        let n = self
            .0
            .loss_input_count(shape, labels.is_some())
            .map_err(error)?;
        let ids = tokens(windows, n)?;
        let labels = loss_labels(labels, n)?;
        py.detach(|| self.0.loss_gradients(&ids, shape, labels.as_deref()))
            .map(|(a, b)| (PyLoss(a), PyLoss(b)))
            .map_err(error)
    }

    /// Three forward scores, no gradients. Factor 0 is left, 1 is right.
    #[pyo3(signature=(windows,shape,factor,a,b,radius,*,labels=None))]
    #[allow(clippy::too_many_arguments)]
    fn probe_projective_plane(
        &self,
        py: Python<'_>,
        windows: &Bound<'_, PyAny>,
        shape: &Bound<'_, PyAny>,
        factor: &Bound<'_, PyAny>,
        a: &Bound<'_, PyAny>,
        b: &Bound<'_, PyAny>,
        radius: &Bound<'_, PyAny>,
        labels: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<PyPlaneProbe> {
        let shape = super::shape(shape)?;
        let factor = dimension(factor)?;
        let axes = [dimension(a)?, dimension(b)?];
        let radius = number(radius)?;
        let n = self
            .0
            .plane_probe_input_count(shape, labels.is_some(), factor, axes, radius)
            .map_err(error)?;
        let ids = tokens(windows, n)?;
        let labels = loss_labels(labels, n)?;
        py.detach(|| {
            self.0
                .probe_projective_plane(&ids, shape, labels.as_deref(), factor, axes, radius)
        })
        .map(PyPlaneProbe)
        .map_err(error)
    }

    /// Return both partials and an optional trial. A turn is already
    /// reflected in both partials; do not apply it a second time.
    #[pyo3(signature=(windows,shape,factor,a,b,radius,*,labels=None))]
    #[allow(clippy::too_many_arguments)]
    fn adaptive_projective_gradients(
        &self,
        py: Python<'_>,
        windows: &Bound<'_, PyAny>,
        shape: &Bound<'_, PyAny>,
        factor: &Bound<'_, PyAny>,
        a: &Bound<'_, PyAny>,
        b: &Bound<'_, PyAny>,
        radius: &Bound<'_, PyAny>,
        labels: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<(PyLoss, PyLoss, Option<PyPlaneProbe>)> {
        let shape = super::shape(shape)?;
        let factor = dimension(factor)?;
        let axes = [dimension(a)?, dimension(b)?];
        let radius = number(radius)?;
        let n = self
            .0
            .plane_probe_input_count(shape, labels.is_some(), factor, axes, radius)
            .map_err(error)?;
        self.0
            .loss_input_count(shape, labels.is_some())
            .map_err(error)?;
        let ids = tokens(windows, n)?;
        let labels = loss_labels(labels, n)?;
        py.detach(|| {
            self.0.adaptive_projective_gradients(
                &ids,
                shape,
                labels.as_deref(),
                factor,
                axes,
                radius,
            )
        })
        .map(|(a, b, p)| (PyLoss(a), PyLoss(b), p.map(PyPlaneProbe)))
        .map_err(error)
    }

    /// Choose a canonical plane using only the training objective. Returns
    /// both fresh partials and a choice with the axes to use for angular SGD.
    #[pyo3(signature=(windows,shape,factor,radius,max_planes,*,labels=None))]
    #[allow(clippy::too_many_arguments)]
    fn select_projective_gradients(
        &self,
        py: Python<'_>,
        windows: &Bound<'_, PyAny>,
        shape: &Bound<'_, PyAny>,
        factor: &Bound<'_, PyAny>,
        radius: &Bound<'_, PyAny>,
        max_planes: &Bound<'_, PyAny>,
        labels: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<(PyLoss, PyLoss, PyPlaneChoice)> {
        let shape = super::shape(shape)?;
        let factor = dimension(factor)?;
        let radius = number(radius)?;
        let budget = dimension(max_planes)?;
        let n = self
            .0
            .plane_selection_input_count(shape, labels.is_some(), factor, radius, budget)
            .map_err(error)?;
        let ids = tokens(windows, n)?;
        let labels = loss_labels(labels, n)?;
        py.detach(|| {
            self.0.select_projective_gradients(
                &ids,
                shape,
                labels.as_deref(),
                factor,
                radius,
                budget,
            )
        })
        .map(|(a, b, choice)| (PyLoss(a), PyLoss(b), PyPlaneChoice(choice)))
        .map_err(error)
    }

    /// Search one horizontal ray on the training batch. Both returned
    /// partials already include the selected step. No policy update.
    #[pyo3(signature=(windows,shape,factor,radius,*,labels=None))]
    fn search_projective_tangent(
        &self,
        py: Python<'_>,
        windows: &Bound<'_, PyAny>,
        shape: &Bound<'_, PyAny>,
        factor: &Bound<'_, PyAny>,
        radius: &Bound<'_, PyAny>,
        labels: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<(PyLoss, PyLoss, PyTangentStep)> {
        let shape = super::shape(shape)?;
        let factor = dimension(factor)?;
        let radius = number(radius)?;
        let n = self
            .0
            .tangent_search_input_count(shape, labels.is_some(), factor, radius)
            .map_err(error)?;
        let ids = tokens(windows, n)?;
        let labels = loss_labels(labels, n)?;
        py.detach(|| {
            self.0
                .search_projective_tangent(&ids, shape, labels.as_deref(), factor, radius)
        })
        .map(|(a, b, step)| (PyLoss(a), PyLoss(b), PyTangentStep(step)))
        .map_err(error)
    }

    #[pyo3(signature=(prompt_ids,*,max_cache_values=None))]
    fn prefill(
        &self,
        py: Python<'_>,
        prompt_ids: &Bound<'_, PyAny>,
        max_cache_values: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<PyProductContext> {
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
            .map(PyProductContext)
            .map_err(error)
    }
}

#[pymethods]
impl PyProductContext {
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
