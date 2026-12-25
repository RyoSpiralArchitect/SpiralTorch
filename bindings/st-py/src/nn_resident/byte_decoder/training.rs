//! Owning resident handles. Transfers and acceptance reads are explicit.
#[cfg(feature = "wgpu")]
use super::super::parameters::PyResidentParameterUpdate;
use super::*;
#[cfg(feature = "wgpu")]
use crate::wgpu_tensor::{PyWgpuTensor, PyWgpuTensorDevice};
#[cfg(feature = "wgpu")]
use st_nn::resident::{AdamWConfig, AdamWStep, GlobalNormClip};
#[cfg(feature = "wgpu")]
use st_nn::resident::{
    ByteDecoderBackwardOptions, ByteDecoderBias, ByteDecoderCheckpointReadback,
    ByteDecoderQueryPullback, ResidentByteBatch, ResidentByteDecoder, ResidentByteDecoderForward,
    ResidentByteDecoderVjp,
};

#[cfg(feature = "wgpu")]
fn adamw_control(value: f64) -> PyResult<f32> {
    let narrowed = value as f32;
    if !value.is_finite() || !narrowed.is_finite() || (value != 0.0 && !narrowed.is_normal()) {
        return Err(PyValueError::new_err(
            "AdamW controls must be zero or representable normal float32 values",
        ));
    }
    Ok(narrowed)
}

#[cfg(feature = "wgpu")]
fn adamw_steps(
    count: usize,
    rates: Vec<f64>,
    weight_decays: Option<Vec<f64>>,
) -> PyResult<Vec<AdamWStep>> {
    let decays = weight_decays.unwrap_or_else(|| vec![0.0; count]);
    if rates.len() != count || decays.len() != count {
        return Err(PyValueError::new_err(
            "AdamW rates and decays must cover every parameter tensor",
        ));
    }
    rates
        .into_iter()
        .zip(decays)
        .map(|(r, d)| {
            AdamWStep::new(adamw_control(r)?, adamw_control(d)?)
                .map_err(|e| PyValueError::new_err(e.to_string()))
        })
        .collect()
}

#[pyclass(name = "ResidentByteBatch", module = "spiraltorch.nn", frozen)]
pub(super) struct PyResidentByteBatch {
    #[cfg(feature = "wgpu")]
    inner: ResidentByteBatch,
}

#[cfg(feature = "wgpu")]
impl PyResidentByteBatch {
    pub(super) fn as_inner(&self) -> &ResidentByteBatch {
        &self.inner
    }
}

#[cfg(feature = "wgpu")]
impl From<ResidentByteBatch> for PyResidentByteBatch {
    fn from(inner: ResidentByteBatch) -> Self {
        Self { inner }
    }
}

#[cfg(feature = "wgpu")]
#[pymethods]
impl PyResidentByteBatch {
    #[getter]
    fn shape<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        PyTuple::new(py, self.inner.shape().iter().copied())
    }
    fn targets_tensor(&self) -> PyWgpuTensor {
        PyWgpuTensor {
            inner: self.inner.targets().clone(),
        }
    }
}

#[pyclass(name = "ResidentByteDecoder", module = "spiraltorch.nn")]
pub(super) struct PyResidentByteDecoder {
    #[cfg(feature = "wgpu")]
    pub(super) inner: ResidentByteDecoder,
}

#[cfg(feature = "wgpu")]
#[pymethods]
impl PyResidentByteDecoder {
    #[getter]
    fn input_shape<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        PyTuple::new(py, self.inner.input_layout().shape().iter().copied())
    }
    #[getter]
    fn output_shape<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        PyTuple::new(py, self.inner.output_layout().shape().iter().copied())
    }
    #[getter]
    fn attempted_updates(&self) -> u64 {
        self.inner.parameter_snapshot().revision()
    }
    #[getter]
    fn adamw_config(&self) -> Option<(f32, f32, f32)> {
        self.inner
            .adamw_config()
            .map(|c| (c.beta1(), c.beta2(), c.epsilon()))
    }
    #[pyo3(signature = (*, beta1=0.9, beta2=0.999, epsilon=1e-8))]
    fn enable_adamw(
        &mut self,
        py: Python<'_>,
        beta1: f64,
        beta2: f64,
        epsilon: f64,
    ) -> PyResult<()> {
        let config = AdamWConfig::new(
            adamw_control(beta1)?,
            adamw_control(beta2)?,
            adamw_control(epsilon)?,
        )
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
        py.detach(|| self.inner.enable_adamw(config))
            .map_err(plan_error)
    }
    #[pyo3(signature = (gradients, rate, *, weight_decay=0.0))]
    fn adamw(
        &mut self,
        py: Python<'_>,
        gradients: &PyByteDecoderGradients,
        rate: f64,
        weight_decay: f64,
    ) -> PyResult<PyResidentParameterUpdate> {
        let step = AdamWStep::new(adamw_control(rate)?, adamw_control(weight_decay)?)
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        Ok(PyResidentParameterUpdate {
            inner: py
                .detach(|| self.inner.adamw(&gradients.inner, step))
                .map_err(plan_error)?,
        })
    }
    /// Zero freezes weights, both moments and the accepted clock, not the VJP.
    #[pyo3(signature = (gradients, rates, *, weight_decays=None))]
    fn adamw_with_rates(
        &mut self,
        py: Python<'_>,
        gradients: &PyByteDecoderGradients,
        rates: Vec<f64>,
        weight_decays: Option<Vec<f64>>,
    ) -> PyResult<PyResidentParameterUpdate> {
        let steps = adamw_steps(self.inner.parameter_layout().len(), rates, weight_decays)?;
        Ok(PyResidentParameterUpdate {
            inner: py
                .detach(|| self.inner.adamw_with_steps(&gradients.inner, &steps))
                .map_err(plan_error)?,
        })
    }
    /// Clip active gradients on GPU before moments, then atomically update.
    /// Zero-rate tensors remain validated but do not contribute to the norm.
    #[pyo3(signature = (gradients, rates, *, max_norm, weight_decays=None))]
    fn adamw_with_rates_clipped(
        &mut self,
        py: Python<'_>,
        gradients: &PyByteDecoderGradients,
        rates: Vec<f64>,
        max_norm: f32,
        weight_decays: Option<Vec<f64>>,
    ) -> PyResult<PyResidentParameterUpdate> {
        let clip =
            GlobalNormClip::new(max_norm).map_err(|e| PyValueError::new_err(e.to_string()))?;
        let steps = adamw_steps(self.inner.parameter_layout().len(), rates, weight_decays)?;
        Ok(PyResidentParameterUpdate {
            inner: py
                .detach(|| {
                    self.inner
                        .adamw_with_steps_clipped(&gradients.inner, &steps, clip)
                })
                .map_err(plan_error)?,
        })
    }
    fn parameter_layout(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        parameter_layout(py, self.inner.parameter_layout())
    }
    /// Build rates for one mixture router; use with SGD or AdamW with rates.
    #[pyo3(signature = (block, *, logit_rate=None, query_weight_rate=None))]
    fn router_only_rates(
        &self,
        block: &Bound<'_, PyAny>,
        logit_rate: Option<&Bound<'_, PyAny>>,
        query_weight_rate: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Vec<f32>> {
        router_rates(
            self.inner.parameter_layout(),
            block,
            logit_rate,
            query_weight_rate,
        )
    }
    fn parameter_tensors(&self) -> Vec<PyWgpuTensor> {
        self.inner
            .parameter_snapshot()
            .values()
            .iter()
            .cloned()
            .map(|inner| PyWgpuTensor { inner })
            .collect()
    }
    fn tensor_device(&self) -> PyWgpuTensorDevice {
        PyWgpuTensorDevice {
            inner: self.inner.tensor_device().clone(),
        }
    }
    /// Explicit byte-index and target upload; reuse this batch across steps.
    fn prepare_batch(
        &self,
        py: Python<'_>,
        batch: &PyByteLmBatch,
    ) -> PyResult<PyResidentByteBatch> {
        Ok(PyResidentByteBatch {
            inner: py
                .detach(|| self.inner.prepare_batch(&batch.inner))
                .map_err(plan_error)?,
        })
    }
    /// Caller-owned external biases must themselves be causal.
    #[pyo3(signature = (batch, *, z_biases=None, pair_biases=None))]
    fn forward(
        &mut self,
        py: Python<'_>,
        batch: &PyResidentByteBatch,
        z_biases: Option<Vec<Option<PyRef<'_, PyWgpuTensor>>>>,
        pair_biases: Option<Vec<Option<PyRef<'_, PyWgpuTensor>>>>,
    ) -> PyResult<PyByteDecoderForward> {
        let count = self.inner.parameter_layout().blocks().len();
        let z = z_biases
            .map(|v| {
                v.into_iter()
                    .map(|t| t.map(|t| t.inner.clone()))
                    .collect::<Vec<_>>()
            })
            .unwrap_or_else(|| vec![None; count]);
        let pairs = pair_biases
            .map(|v| {
                v.into_iter()
                    .map(|t| t.map(|t| t.inner.clone()))
                    .collect::<Vec<_>>()
            })
            .unwrap_or_else(|| vec![None; count]);
        if z.len() != count || pairs.len() != count {
            return Err(PyValueError::new_err(
                "external bias lists must cover every block",
            ));
        }
        let biases = z
            .iter()
            .zip(&pairs)
            .map(|(z, p)| ByteDecoderBias {
                z_bias: z.as_ref(),
                pair_bias: p.as_ref(),
            })
            .collect::<Vec<_>>();
        py.detach(|| {
            self.inner
                .forward_with_external_biases(&batch.inner, &biases)
        })
        .map(PyByteDecoderForward::from)
        .map_err(plan_error)
    }
    /// StopCoordinates is an explicit ablation, not a freeze of router parameters.
    /// Set retain_geometry_split=True on a geometry model to keep both input
    /// gradient paths and the wave drive gradient on device before clipping.
    /// retain_geometry_pair_block=i independently keeps the internal pair
    /// score gradient for block i (one [batch, heads, time, time] tensor).
    /// retain_geometry_router_block=i keeps the pre-softmax mixture logit
    /// gradient in the same logical shape as the forward's router weights.
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (forward, cotangent, *, query_pullback="full", retain_geometry_split=false, retain_geometry_pair_block=None, retain_geometry_router_block=None))]
    fn backward(
        &mut self,
        py: Python<'_>,
        forward: &PyByteDecoderForward,
        cotangent: &PyWgpuTensor,
        query_pullback: &str,
        retain_geometry_split: bool,
        retain_geometry_pair_block: Option<&Bound<'_, PyAny>>,
        retain_geometry_router_block: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<PyByteDecoderGradients> {
        let policy = match query_pullback {
            "full" => ByteDecoderQueryPullback::Full,
            "stop_coordinates" => ByteDecoderQueryPullback::StopCoordinates,
            _ => {
                return Err(PyValueError::new_err(
                    "query_pullback must be full or stop_coordinates",
                ))
            }
        };
        let options = ByteDecoderBackwardOptions {
            query_pullback: policy,
            retain_geometry_split,
            retain_geometry_pair_block: retain_geometry_pair_block
                .map(geometry_block)
                .transpose()?,
            retain_geometry_router_block: retain_geometry_router_block
                .map(geometry_block)
                .transpose()?,
        };
        Ok(PyByteDecoderGradients {
            inner: py
                .detach(|| {
                    self.inner
                        .backward_with_options(&forward.inner, &cotangent.inner, options)
                })
                .map_err(plan_error)?,
        })
    }
    fn sgd(
        &mut self,
        py: Python<'_>,
        gradients: &PyByteDecoderGradients,
        rate: f32,
    ) -> PyResult<PyResidentParameterUpdate> {
        Ok(PyResidentParameterUpdate {
            inner: py
                .detach(|| self.inner.sgd(&gradients.inner, rate))
                .map_err(plan_error)?,
        })
    }
    /// One rate per tensor in parameter_layout order. Zero freezes values, not VJPs.
    fn sgd_with_rates(
        &mut self,
        py: Python<'_>,
        gradients: &PyByteDecoderGradients,
        rates: Vec<f32>,
    ) -> PyResult<PyResidentParameterUpdate> {
        Ok(PyResidentParameterUpdate {
            inner: py
                .detach(|| self.inner.sgd_with_rates(&gradients.inner, &rates))
                .map_err(plan_error)?,
        })
    }
    /// One global active-gradient norm before rates; no host readback or scaling.
    /// Clipping and rates are caller state and must be reapplied after restore.
    #[pyo3(signature = (gradients, rates, *, max_norm))]
    fn sgd_with_rates_clipped(
        &mut self,
        py: Python<'_>,
        gradients: &PyByteDecoderGradients,
        rates: Vec<f32>,
        max_norm: f32,
    ) -> PyResult<PyResidentParameterUpdate> {
        let clip =
            GlobalNormClip::new(max_norm).map_err(|e| PyValueError::new_err(e.to_string()))?;
        Ok(PyResidentParameterUpdate {
            inner: py
                .detach(|| {
                    self.inner
                        .sgd_with_rates_clipped(&gradients.inner, &rates, clip)
                })
                .map_err(plan_error)?,
        })
    }
    fn checkpoint_snapshot(&self, py: Python<'_>) -> PyResult<PyByteDecoderCheckpointSnapshot> {
        Ok(PyByteDecoderCheckpointSnapshot {
            inner: Some(
                py.detach(|| self.inner.checkpoint_snapshot())
                    .map_err(plan_error)?,
            ),
        })
    }
}

#[pyclass(name = "ByteDecoderForward", module = "spiraltorch.nn", frozen)]
pub(super) struct PyByteDecoderForward {
    #[cfg(feature = "wgpu")]
    artifact_id: Option<String>,
    #[cfg(feature = "wgpu")]
    inner: ResidentByteDecoderForward,
}

#[cfg(feature = "wgpu")]
impl From<ResidentByteDecoderForward> for PyByteDecoderForward {
    fn from(inner: ResidentByteDecoderForward) -> Self {
        Self {
            inner,
            artifact_id: None,
        }
    }
}

#[cfg(feature = "wgpu")]
impl From<st_nn::resident::ResidentByteInferenceForward> for PyByteDecoderForward {
    fn from(value: st_nn::resident::ResidentByteInferenceForward) -> Self {
        let (artifact_id, inner) = value.into_parts();
        Self {
            inner,
            artifact_id: Some(artifact_id),
        }
    }
}

#[cfg(feature = "wgpu")]
#[pymethods]
impl PyByteDecoderForward {
    #[getter]
    fn artifact_id(&self) -> Option<&str> {
        self.artifact_id.as_deref()
    }
    #[getter]
    fn parameter_revision(&self) -> u64 {
        self.inner.parameter_revision()
    }
    fn prediction_tensor(&self) -> PyWgpuTensor {
        PyWgpuTensor {
            inner: self.inner.prediction().clone(),
        }
    }
    fn geometry_pair_bias_tensor(&self, block: usize) -> Option<PyWgpuTensor> {
        self.inner
            .geometry_pair_bias(block)
            .cloned()
            .map(|inner| PyWgpuTensor { inner })
    }
    fn geometry_mixture_weights_tensor(&self, block: usize) -> Option<PyWgpuTensor> {
        self.inner
            .geometry_mixture_weights(block)
            .cloned()
            .map(|inner| PyWgpuTensor { inner })
    }
    #[pyo3(signature = (*, reduction="mean", label_smoothing=0.0))]
    fn next_byte_loss(
        &self,
        py: Python<'_>,
        reduction: &str,
        label_smoothing: f64,
    ) -> PyResult<PyResidentLoss> {
        let spec = crate::tensor::parse_cross_entropy_config(reduction, -100, label_smoothing)?
            .kernel_spec()
            .map_err(crate::tensor::tensor_err_to_py)?;
        Ok(PyResidentLoss {
            inner: py
                .detach(|| self.inner.next_byte_loss(spec))
                .map_err(plan_error)?,
        })
    }
}

#[pyclass(name = "ByteDecoderGradients", module = "spiraltorch.nn", frozen)]
pub(super) struct PyByteDecoderGradients {
    #[cfg(feature = "wgpu")]
    inner: ResidentByteDecoderVjp,
}
#[cfg(feature = "wgpu")]
#[pymethods]
impl PyByteDecoderGradients {
    #[getter]
    fn query_pullback(&self) -> &'static str {
        match self.inner.query_pullback() {
            ByteDecoderQueryPullback::Full => "full",
            ByteDecoderQueryPullback::StopCoordinates => "stop_coordinates",
        }
    }
    fn parameter_gradient_tensors(&self) -> Vec<PyWgpuTensor> {
        self.inner
            .parameter_gradients()
            .iter()
            .cloned()
            .map(|inner| PyWgpuTensor { inner })
            .collect()
    }
    fn embedding_output_gradient_tensor(&self) -> PyWgpuTensor {
        PyWgpuTensor {
            inner: self.inner.embedding_output_gradient().clone(),
        }
    }
    /// Block path of the embedding gradient sum, not a geometry-free forward.
    fn block_stack_input_gradient_tensor(&self) -> Option<PyWgpuTensor> {
        self.inner
            .block_stack_input_gradient()
            .cloned()
            .map(|inner| PyWgpuTensor { inner })
    }
    /// Direct return from the geometry projection to the summed embeddings.
    fn geometry_input_gradient_tensor(&self) -> Option<PyWgpuTensor> {
        self.inner
            .geometry_input_gradient()
            .cloned()
            .map(|inner| PyWgpuTensor { inner })
    }
    /// Cotangent at the wave drive, before projection backward.
    fn geometry_drive_gradient_tensor(&self) -> Option<PyWgpuTensor> {
        self.inner
            .geometry_drive_gradient()
            .cloned()
            .map(|inner| PyWgpuTensor { inner })
    }
    /// Internal pair score VJP, or None for a valid but unselected block.
    /// An additive external pair bias receives the same derivative.
    fn geometry_pair_bias_gradient_tensor(
        &self,
        block: &Bound<'_, PyAny>,
    ) -> PyResult<Option<PyWgpuTensor>> {
        let block = geometry_block(block)?;
        let bias =
            self.inner.bias_gradients().get(block).ok_or_else(|| {
                pyo3::exceptions::PyIndexError::new_err("block index out of range")
            })?;
        Ok(bias
            .geometry_pair_bias()
            .cloned()
            .map(|inner| PyWgpuTensor { inner }))
    }
    /// Selected mixture logit VJP, before the contextual bias reduction.
    fn geometry_router_logits_gradient_tensor(
        &self,
        block: &Bound<'_, PyAny>,
    ) -> PyResult<Option<PyWgpuTensor>> {
        let block = geometry_block(block)?;
        if block >= self.inner.bias_gradients().len() {
            return Err(pyo3::exceptions::PyIndexError::new_err(
                "block index out of range",
            ));
        }
        Ok(self
            .inner
            .geometry_router_logits_gradient(block)
            .cloned()
            .map(|inner| PyWgpuTensor { inner }))
    }
    fn z_bias_gradient_tensor(&self, block: usize) -> PyResult<Option<PyWgpuTensor>> {
        let bias =
            self.inner.bias_gradients().get(block).ok_or_else(|| {
                pyo3::exceptions::PyIndexError::new_err("block index out of range")
            })?;
        Ok(bias.z_bias().cloned().map(|inner| PyWgpuTensor { inner }))
    }
    fn pair_bias_gradient_tensor(&self, block: usize) -> PyResult<Option<PyWgpuTensor>> {
        let bias =
            self.inner.bias_gradients().get(block).ok_or_else(|| {
                pyo3::exceptions::PyIndexError::new_err("block index out of range")
            })?;
        Ok(bias
            .pair_bias()
            .cloned()
            .map(|inner| PyWgpuTensor { inner }))
    }
}

#[pyclass(name = "ByteDecoderCheckpointSnapshot", module = "spiraltorch.nn")]
pub(super) struct PyByteDecoderCheckpointSnapshot {
    #[cfg(feature = "wgpu")]
    inner: Option<ByteDecoderCheckpointReadback>,
}
#[cfg(feature = "wgpu")]
#[pymethods]
impl PyByteDecoderCheckpointSnapshot {
    /// Consume one immutable capture, including device validation, explicitly.
    fn read(&mut self, py: Python<'_>) -> PyResult<PyByteDecoderCheckpoint> {
        let capture = self
            .inner
            .take()
            .ok_or_else(|| PyRuntimeError::new_err("snapshot has already been consumed"))?;
        Ok(PyByteDecoderCheckpoint {
            inner: py.detach(|| capture.read()).map_err(plan_error)?,
        })
    }
}

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PyResidentByteBatch>()?;
    module.add_class::<PyResidentByteDecoder>()?;
    module.add_class::<PyByteDecoderForward>()?;
    module.add_class::<PyByteDecoderGradients>()?;
    module.add_class::<PyByteDecoderCheckpointSnapshot>()?;
    Ok(())
}
