// SPDX-License-Identifier: AGPL-3.0-or-later
use super::*;
use crate::channel_affine::sequence;
mod blend;
pub(super) use blend::PyBlend;
use st_nn::causal_lm::{
    NativeCausalLmContext, QueryGeometryAdamW, QueryGeometryConfig, QueryGeometryContext,
    QueryGeometryLoss, QueryGeometryRouter,
};

#[pyclass(name = "QueryGeometryRouter", module = "spiraltorch.nn", frozen)]
pub(crate) struct PyGate(pub(super) QueryGeometryRouter);
#[pyclass(name = "QueryGeometryLoss", module = "spiraltorch.nn", frozen)]
struct PyLoss(QueryGeometryLoss);
#[pyclass(name = "QueryGeometryContext", module = "spiraltorch.nn", frozen)]
struct PyContext(QueryGeometryContext);
#[pyclass(name = "QueryGeometryAdamW", module = "spiraltorch.nn", frozen)]
pub(super) struct PyQueryAdamW(pub(super) QueryGeometryAdamW);

pub(crate) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    blend::register(module)?;
    module.add_class::<PyGate>()?;
    module.add_class::<PyQueryAdamW>()?;
    module.add_class::<PyLoss>()?;
    module.add_class::<PyContext>()
}

pub(super) fn bind(
    model: &NativeCausalLm,
    layer: &Bound<'_, PyAny>,
    parameters: &Bound<'_, PyAny>,
    [curvature, radius, raw_gain, decay]: [&Bound<'_, PyAny>; 4],
    energy: bool,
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
    let n = if energy {
        model.query_energy_parameter_count(config)
    } else {
        model.query_geometry_parameter_count(config)
    }
    .map_err(error)?;
    let values = sequence(parameters, n, n)?;
    if energy {
        model.query_energy(config, values)
    } else {
        model.query_geometry(config, values)
    }
    .map(PyGate)
    .map_err(error)
}

fn pivot_values(pivot: &Bound<'_, PyAny>, expected: usize) -> PyResult<Vec<f64>> {
    if sequence_len(pivot)? != expected {
        return Err(error("pivot length differs from gate feature count"));
    }
    let mut values = Vec::new();
    values.try_reserve_exact(expected).map_err(error)?;
    for i in 0..expected {
        let item = pivot.get_item(i)?;
        reject_bool(&item)?;
        values.push(item.extract()?);
    }
    Ok(values)
}

fn profiles(energies: &Bound<'_, PyAny>) -> PyResult<Vec<f32>> {
    crate::channel_affine::sequence_with(
        energies,
        QueryGeometryRouter::MAX_BATCH_PROFILES,
        energies.len()?,
        |item| {
            let energy: f64 = item.extract()?;
            if energy < 0. {
                return Err(error("expected nonnegative energy before f32 conversion"));
            }
            Ok(energy as f32)
        },
    )
}

impl PyGate {
    fn training_loss(
        &self,
        py: Python<'_>,
        windows: &Bound<'_, PyAny>,
        shape: &Bound<'_, PyAny>,
        labels: Option<&Bound<'_, PyAny>>,
        joint: bool,
    ) -> PyResult<PyLoss> {
        let shape = super::shape(shape)?;
        let n = if joint {
            self.0.qkv_loss_input_count(shape, labels.is_some())
        } else {
            self.0.loss_input_count(shape, labels.is_some())
        }
        .map_err(error)?;
        let ids = tokens(windows, n)?;
        let labels = loss_labels(labels, n)?;
        py.detach(|| {
            if joint {
                self.0.qkv_loss_gradients(&ids, shape, labels.as_deref())
            } else {
                self.0.loss_gradients(&ids, shape, labels.as_deref())
            }
        })
        .map(PyLoss)
        .map_err(error)
    }
}

fn control(v: &Bound<'_, PyAny>) -> PyResult<f64> {
    reject_bool(v)?;
    v.extract()
}

#[pymethods]
impl PyQueryAdamW {
    fn router(&self) -> PyGate {
        PyGate(self.0.router().clone())
    }

    #[getter]
    fn steps(&self) -> (u32, u32) {
        self.0.steps().into()
    }

    #[getter]
    fn revision(&self) -> u64 {
        self.0.revision()
    }

    #[getter]
    fn config(&self) -> (f32, f32, f32) {
        let c = self.0.config();
        (c.beta1(), c.beta2(), c.epsilon())
    }

    /// Return a new optimizer. Zero rate preserves that block including moments.
    #[pyo3(signature = (loss, gate_rate, qkv_rate, gate_decay, qkv_decay))]
    fn step(
        &self,
        py: Python<'_>,
        loss: &PyLoss,
        gate_rate: &Bound<'_, PyAny>,
        qkv_rate: &Bound<'_, PyAny>,
        gate_decay: &Bound<'_, PyAny>,
        qkv_decay: &Bound<'_, PyAny>,
    ) -> PyResult<Self> {
        let rates = [control(gate_rate)?, control(qkv_rate)?];
        let decay = [control(gate_decay)?, control(qkv_decay)?];
        py.detach(|| {
            self.0
                .step_from_f64(&loss.0, rates[0], rates[1], decay[0], decay[1])
        })
        .map(Self)
        .map_err(error)
    }

    fn checkpoint_with_id<'py>(&self, py: Python<'py>) -> PyResult<(Bound<'py, PyBytes>, String)> {
        let (raw, pin) = py.detach(|| self.0.checkpoint()).map_err(error)?;
        Ok((PyBytes::new(py, &raw), pin))
    }
}

#[pymethods]
impl PyGate {
    /// Ordered experts, with [head, expert, (intercept, slope)] selector rows.
    fn blend(
        &self,
        py: Python<'_>,
        second: &PyGate,
        third: &PyGate,
        parameters: &Bound<'_, PyAny>,
    ) -> PyResult<PyBlend> {
        let n = self.0.blend_parameter_count().map_err(error)?;
        let params = sequence(parameters, n, n)?;
        py.detach(|| self.0.blend(&second.0, &third.0, params))
            .map(PyBlend)
            .map_err(error)
    }

    fn adamw(
        &self,
        py: Python<'_>,
        beta1: &Bound<'_, PyAny>,
        beta2: &Bound<'_, PyAny>,
        epsilon: &Bound<'_, PyAny>,
    ) -> PyResult<PyQueryAdamW> {
        let (a, b, e) = (control(beta1)?, control(beta2)?, control(epsilon)?);
        py.detach(|| self.0.adamw_from_f64(a, b, e))
            .map(PyQueryAdamW)
            .map_err(error)
    }

    /// Return portable model state and its sha256 ID, without the KV cache.
    fn checkpoint_with_id<'py>(&self, py: Python<'py>) -> PyResult<(Bound<'py, PyBytes>, String)> {
        let (raw, pin) = py.detach(|| self.0.checkpoint()).map_err(error)?;
        Ok((PyBytes::new(py, &raw), pin))
    }

    #[getter]
    fn qkv_weights(&self) -> PyResult<Vec<f32>> {
        self.0.qkv_weights().map(<[f32]>::to_vec).map_err(error)
    }

    #[pyo3(signature=(windows,shape,*,labels=None))]
    fn qkv_loss_gradients(
        &self,
        py: Python<'_>,
        windows: &Bound<'_, PyAny>,
        shape: &Bound<'_, PyAny>,
        labels: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<PyLoss> {
        self.training_loss(py, windows, shape, labels, true)
    }
    /// Stable score key. Save separately from the innovation feature kind.
    #[getter]
    fn score_basis(&self) -> String {
        self.0.score_basis().key()
    }

    /// Select metric, axis:<index>, energy, signed_cosine, signed_tangent, signed_poincare,
    /// odd_poincare or odd_past. The latter leaves the self QK score unbiased.
    fn with_score_basis(&self, basis: &str) -> PyResult<Self> {
        self.0
            .with_score_basis(basis.parse().map_err(error)?)
            .map(Self)
            .map_err(error)
    }

    #[getter]
    fn uses_innovation_energy(&self) -> bool {
        self.0.uses_innovation_energy()
    }

    #[getter]
    fn uses_source_energy(&self) -> bool {
        self.0.uses_source_energy()
    }

    /// Replace distances by a signed pair of source squared norms.
    fn with_signed_source_energy(&self) -> Self {
        Self(self.0.with_signed_source_energy())
    }

    /// Head-local axis, or None outside axis mode.
    #[getter]
    fn source_axis(&self) -> Option<usize> {
        self.0.source_axis()
    }

    /// Replace distances by [-gain*u, +gain*u] on one bounded source Q component.
    fn with_signed_source_axis(&self, axis: &Bound<'_, PyAny>) -> PyResult<Self> {
        self.0
            .with_signed_source_axis(dimension(axis)?)
            .map(Self)
            .map_err(error)
    }

    #[getter]
    fn parameters(&self) -> Vec<f32> {
        self.0.parameters().to_vec()
    }

    #[getter]
    fn raw_gain(&self) -> f32 {
        self.0.config().raw_gain
    }

    #[getter]
    fn self_bias(&self) -> f32 {
        self.0.self_bias()
    }

    /// Offset the current attention slot after mixing, leaving prefix gaps unchanged.
    fn with_self_bias(&self, bias: &Bound<'_, PyAny>) -> PyResult<Self> {
        reject_bool(bias)?;
        self.0
            .with_self_bias(bias.extract()?)
            .map(Self)
            .map_err(error)
    }

    fn with_raw_gain(&self, raw_gain: &Bound<'_, PyAny>) -> PyResult<Self> {
        reject_bool(raw_gain)?;
        self.0
            .with_raw_gain(raw_gain.extract()?)
            .map(Self)
            .map_err(error)
    }

    /// Last-query innovation energy per unpadded prompt. Exclude answer tokens.
    fn prefix_energy(
        &self,
        py: Python<'_>,
        ids: &Bound<'_, PyAny>,
        shape: &Bound<'_, PyAny>,
    ) -> PyResult<Vec<f32>> {
        let shape = super::shape(shape)?;
        let ids = tokens(ids, self.0.prefix_energy_count(shape).map_err(error)?)?;
        py.detach(|| self.0.prefix_energy(&ids, shape))
            .map_err(error)
    }

    /// Flat [batch, heads, features] at the last position, before pooling.
    fn prefix_features(
        &self,
        py: Python<'_>,
        ids: &Bound<'_, PyAny>,
        shape: &Bound<'_, PyAny>,
    ) -> PyResult<Vec<f32>> {
        let shape = super::shape(shape)?;
        let ids = tokens(
            ids,
            self.0.prefix_features_input_count(shape).map_err(error)?,
        )?;
        py.detach(|| self.0.prefix_features(&ids, shape))
            .map_err(error)
    }

    /// Mean final-query features by head. Use unpadded training prompts only.
    fn prefix_pivot(
        &self,
        py: Python<'_>,
        ids: &Bound<'_, PyAny>,
        shape: &Bound<'_, PyAny>,
    ) -> PyResult<Vec<f64>> {
        let shape = super::shape(shape)?;
        let ids = tokens(ids, self.0.prefix_energy_count(shape).map_err(error)?)?;
        py.detach(|| self.0.prefix_pivot(&ids, shape))
            .map_err(error)
    }

    /// One pre-softmax log-odds value per head at a fixed feature point.
    fn pivot_logits(&self, pivot: &Bound<'_, PyAny>) -> PyResult<Vec<f64>> {
        let p = pivot_values(pivot, self.0.pivot_len())?;
        self.0.pivot_logits(&p).map_err(error)
    }

    /// Return input-relative indices. Shuffle profiles before calling for randomized epochs.
    #[staticmethod]
    fn energy_batch_order(
        py: Python<'_>,
        energies: &Bound<'_, PyAny>,
        batch_size: &Bound<'_, PyAny>,
    ) -> PyResult<Vec<usize>> {
        let size = dimension(batch_size)?;
        let scores = profiles(energies)?;
        py.detach(|| QueryGeometryRouter::energy_batch_order(&scores, size))
            .map_err(error)
    }

    /// Per-row rank bins excluding the tail; empty when no stratification applies.
    #[staticmethod]
    fn energy_strata(
        py: Python<'_>,
        energies: &Bound<'_, PyAny>,
        batch_size: &Bound<'_, PyAny>,
    ) -> PyResult<Vec<usize>> {
        let size = dimension(batch_size)?;
        let scores = profiles(energies)?;
        py.detach(|| QueryGeometryRouter::energy_strata(&scores, size))
            .map_err(error)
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
        self.training_loss(py, windows, shape, labels, false)
    }

    /// Train on adjacent pairs. Only the distinct final IDs are answers;
    /// pair_mix ranges from ordinary CE (0) to weakest-lane binary CE (1).
    #[pyo3(signature=(windows,shape,*,pair_mix))]
    fn paired_loss_gradients(
        &self,
        py: Python<'_>,
        windows: &Bound<'_, PyAny>,
        shape: &Bound<'_, PyAny>,
        pair_mix: &Bound<'_, PyAny>,
    ) -> PyResult<PyLoss> {
        let shape = super::shape(shape)?;
        let mix = control(pair_mix)?;
        let count = self.0.paired_loss_input_count(shape, mix).map_err(error)?;
        let ids = tokens(windows, count)?;
        py.detach(|| self.0.paired_loss_gradients(&ids, shape, mix))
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
    fn qkv_gradients(&self) -> Option<Vec<f32>> {
        self.0.qkv_gradients()
    }

    fn sgd_joint(
        &self,
        py: Python<'_>,
        gate_rate: &Bound<'_, PyAny>,
        qkv_rate: &Bound<'_, PyAny>,
    ) -> PyResult<PyGate> {
        reject_bool(gate_rate)?;
        reject_bool(qkv_rate)?;
        let (a, b) = (gate_rate.extract()?, qkv_rate.extract()?);
        py.detach(|| self.0.sgd_joint(a, b))
            .map(PyGate)
            .map_err(error)
    }

    /// Return the token-weighted loss of two batches from the same gate snapshot.
    fn merge(&self, other: &PyLoss) -> PyResult<Self> {
        self.0.merge(&other.0).map(Self).map_err(error)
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

    /// Per-head feature means on rows with a non-ignored shifted target.
    #[getter]
    fn feature_centers(&self) -> Vec<f32> {
        self.0.feature_centers().to_vec()
    }

    /// Population covariance trace per head on the active shifted queries.
    #[getter]
    fn feature_variances(&self) -> Vec<f64> {
        self.0.feature_variances().to_vec()
    }

    #[getter]
    fn raw_gain_gradient(&self) -> f64 {
        self.0.raw_gain_gradient()
    }

    #[getter]
    fn self_bias_gradient(&self) -> f64 {
        self.0.self_bias_gradient()
    }

    /// One normalized step over the gate, raw gain and self bias. QKV stays frozen.
    fn step_with_gain_and_self_at_distance(&self, distance: &Bound<'_, PyAny>) -> PyResult<PyGate> {
        reject_bool(distance)?;
        self.0
            .step_with_gain_and_self_at_distance(distance.extract()?)
            .map(PyGate)
            .map_err(error)
    }

    fn step_with_gain_at_distance(&self, distance: &Bound<'_, PyAny>) -> PyResult<PyGate> {
        reject_bool(distance)?;
        self.0
            .step_with_gain_at_distance(distance.extract()?)
            .map(PyGate)
            .map_err(error)
    }

    /// Reserve gain_share of squared distance for the raw gain. QKV stays frozen.
    fn step_split_gain_at_distance(
        &self,
        distance: &Bound<'_, PyAny>,
        gain_share: &Bound<'_, PyAny>,
    ) -> PyResult<PyGate> {
        reject_bool(distance)?;
        reject_bool(gain_share)?;
        self.0
            .step_split_gain_at_distance(distance.extract()?, gain_share.extract()?)
            .map(PyGate)
            .map_err(error)
    }

    fn step_at_distance(&self, distance: &Bound<'_, PyAny>) -> PyResult<PyGate> {
        reject_bool(distance)?;
        self.0
            .step_at_distance(distance.extract()?)
            .map(PyGate)
            .map_err(error)
    }

    fn step_centered_at_distance(&self, distance: &Bound<'_, PyAny>) -> PyResult<PyGate> {
        reject_bool(distance)?;
        self.0
            .step_centered_at_distance(distance.extract()?)
            .map(PyGate)
            .map_err(error)
    }

    /// Scale motion of the log odds at the pivot before global normalization.
    fn step_pivot_at_distance(
        &self,
        distance: &Bound<'_, PyAny>,
        pivot: &Bound<'_, PyAny>,
        mobility: &Bound<'_, PyAny>,
    ) -> PyResult<PyGate> {
        reject_bool(distance)?;
        reject_bool(mobility)?;
        let p = pivot_values(pivot, self.0.feature_centers().len())?;
        self.0
            .step_pivot_at_distance(distance.extract()?, &p, mobility.extract()?)
            .map(PyGate)
            .map_err(error)
    }

    /// Normalize after scaling centered slopes by inverse damped variance.
    #[pyo3(signature = (distance, damping, reference_variance=None))]
    fn step_variance_at_distance(
        &self,
        distance: &Bound<'_, PyAny>,
        damping: &Bound<'_, PyAny>,
        reference_variance: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<PyGate> {
        reject_bool(distance)?;
        reject_bool(damping)?;
        if let Some(v) = reference_variance {
            reject_bool(v)?;
        }
        self.0
            .step_variance_at_distance(
                distance.extract()?,
                damping.extract()?,
                reference_variance.map(|v| v.extract()).transpose()?,
            )
            .map(PyGate)
            .map_err(error)
    }

    /// Update in centered coordinates, returning ordinary gate parameters.
    fn sgd_centered(&self, rate: &Bound<'_, PyAny>) -> PyResult<PyGate> {
        reject_bool(rate)?;
        self.0
            .sgd_centered(rate.extract()?)
            .map(PyGate)
            .map_err(error)
    }

    fn sgd(&self, rate: &Bound<'_, PyAny>) -> PyResult<PyGate> {
        reject_bool(rate)?;
        self.0.sgd(rate.extract()?).map(PyGate).map_err(error)
    }
    /// Keep all slopes frozen. Zero slopes give a learned static mixture.
    fn sgd_intercepts(&self, rate: &Bound<'_, PyAny>) -> PyResult<PyGate> {
        reject_bool(rate)?;
        self.0
            .sgd_intercepts(rate.extract()?)
            .map(PyGate)
            .map_err(error)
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
