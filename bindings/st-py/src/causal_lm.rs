//! Token transport only; model loading, execution, loss and geometry stay in Rust.
use crate::channel_affine::{dimension, reject_bool, sequence_len};
use crate::geometry_artifact::PyGeometryAdapterArtifact;
use crate::geometry_runtime::{adamw_step, PyNativeGeometryAdamW};
use crate::nn::query_mixture::{PyGradients, PyMixture};
use crate::weights::{PyNdTensor, PySafeTensorArchive};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyBytesMethods, PyString};
use st_nn::causal_lm::{
    CausalLmForwardStorage, CausalLmObjective, CausalLmReadoutAccumulator, NativeCausalLm,
    NativeCausalLmGradients, NativeCausalLmLoraGradients, TargetClassScore,
};
use std::collections::BTreeMap;

mod accumulation;
mod conditional_projection;
mod context;
mod declared;
mod decoding;
mod documents;
mod evaluation;
mod generation;
mod gpt2_import;
mod groups;
mod line_menu;
mod line_session;
pub(crate) mod metric_encoder;
mod mixture_probe;
mod output_margin;
mod paired_gap;
mod prefix_cache;
mod prefix_metric;
mod projection_probe;
mod qkv;
mod qkv_session;
pub(crate) mod query_geometry;
mod router_cache;
pub(crate) use router_cache::PyRouterContext;
mod scalar_output;
mod session;
mod session_input;
mod supervision;
mod training;
mod wave_attention;
use accumulation::PyNativeCausalLmAccumulator;
use session::PyNativeCausalLmAdaptationGradients;

fn error(value: impl std::fmt::Display) -> PyErr {
    PyValueError::new_err(value.to_string())
}

fn competition_recipe(
    rivals: &Bound<'_, PyAny>,
    mix: &Bound<'_, PyAny>,
) -> PyResult<st_nn::causal_lm::RivalCrossEntropy> {
    reject_bool(mix)?;
    Ok(st_nn::causal_lm::RivalCrossEntropy {
        rivals: dimension(rivals)?,
        mix: mix.extract()?,
    })
}

fn target_score_dict(py: Python<'_>, score: TargetClassScore) -> PyResult<Py<PyAny>> {
    crate::json::json_to_py(py, &serde_json::to_value(score).map_err(error)?)
}

/// Score one saved little-endian f32 vocabulary row; does not load or execute a model.
#[pyfunction]
fn score_token_logits_f32le(
    py: Python<'_>,
    logits: &Bound<'_, PyBytes>,
    target_id: &Bound<'_, PyAny>,
) -> PyResult<Py<PyAny>> {
    let target = dimension(target_id)?;
    let (words, tail) = logits.as_bytes().as_chunks::<4>();
    if !tail.is_empty() || words.len() > st_core::inference::token_decoding::MAX_VOCABULARY {
        return Err(error(
            "expected one bounded row of little-endian f32 logits",
        ));
    }
    TargetClassScore::validate_domain(words.len(), target).map_err(error)?;
    let score = py.detach(|| {
        let mut row = Vec::new();
        row.try_reserve_exact(words.len()).map_err(|_| {
            pyo3::exceptions::PyMemoryError::new_err("cannot allocate token score row")
        })?;
        row.extend(words.iter().copied().map(f32::from_le_bytes));
        TargetClassScore::from_logits(&row, target).map_err(error)
    })?;
    target_score_dict(py, score)
}

fn checkpoint_error(e: Box<dyn std::error::Error + Send + Sync>) -> PyErr {
    match e.downcast::<std::io::Error>() {
        Ok(io) => match io.raw_os_error() {
            // Preserve errno; on Windows the fourth argument carries the Win32 error.
            #[cfg(windows)]
            Some(code) => {
                pyo3::exceptions::PyOSError::new_err((0, io.to_string(), None::<String>, code))
            }
            #[cfg(not(windows))]
            Some(code) => pyo3::exceptions::PyOSError::new_err((code, io.to_string())),
            None => PyErr::from(*io),
        },
        Err(other) => error(other),
    }
}

fn shape(value: &Bound<'_, PyAny>) -> PyResult<[usize; 2]> {
    if sequence_len(value)? != 2 {
        return Err(error("native causal LM shape must be [batch, sequence]"));
    }
    Ok([
        dimension(&value.get_item(0)?)?,
        dimension(&value.get_item(1)?)?,
    ])
}

fn tokens(value: &Bound<'_, PyAny>, count: usize) -> PyResult<Vec<usize>> {
    if sequence_len(value)? != count {
        return Err(error("token ID count differs from shape"));
    }
    let mut result = Vec::new();
    result.try_reserve_exact(count).map_err(error)?;
    for i in 0..count {
        result.push(dimension(&value.get_item(i)?)?);
    }
    Ok(result)
}

fn context_preference_inputs(
    model: &NativeCausalLm,
    preferred: &Bound<'_, PyAny>,
    other: &Bound<'_, PyAny>,
    target: &Bound<'_, PyAny>,
    margin: Option<&Bound<'_, PyAny>>,
    training: bool,
) -> PyResult<(Vec<usize>, Vec<usize>, usize, f64)> {
    let target = dimension(target)?;
    let margin = match margin {
        Some(m) => {
            reject_bool(m)?;
            m.extract::<f64>()?
        }
        None => 0.,
    };
    let (a, b) = (preferred.len()?, other.len()?);
    model
        .context_token_preference_shape(a, b, target, margin, training)
        .map_err(error)?;
    Ok((tokens(preferred, a)?, tokens(other, b)?, target, margin))
}

fn loss_objective(
    value: Option<&Bound<'_, PyAny>>,
    repetition: Option<&Bound<'_, PyAny>>,
) -> PyResult<CausalLmObjective> {
    let label_smoothing = match value {
        Some(value) => {
            reject_bool(value)?;
            value.extract::<f64>()?
        }
        None => 0.,
    };
    let repetition = repetition
        .map(|value| {
            let value = crate::json::py_to_json_bounded(
                value,
                65_536,
                1024,
                8,
                "native repetition objective",
            )?;
            serde_json::from_value(value).map_err(error)
        })
        .transpose()?;
    let objective = CausalLmObjective {
        label_smoothing,
        repetition,
    };
    objective.validate().map_err(error)?;
    Ok(objective)
}

fn loss_labels(value: Option<&Bound<'_, PyAny>>, count: usize) -> PyResult<Option<Vec<i64>>> {
    let Some(value) = value else { return Ok(None) };
    if sequence_len(value)? != count {
        return Err(error("label count differs from window shape"));
    }
    let mut result = Vec::new();
    result.try_reserve_exact(count).map_err(error)?;
    for i in 0..count {
        let item = value.get_item(i)?;
        reject_bool(&item)?;
        result.push(item.extract::<i64>()?);
    }
    Ok(Some(result))
}

fn limit(value: Option<&Bound<'_, PyAny>>, default: usize) -> PyResult<usize> {
    match value {
        Some(value) => {
            reject_bool(value)?;
            value.extract()
        }
        None => Ok(default),
    }
}

#[pyclass(name = "NativeCausalLm", module = "spiraltorch", frozen)]
pub struct PyNativeCausalLm {
    inner: NativeCausalLm,
}

#[pyclass(name = "NativeCausalLmGradients", module = "spiraltorch", frozen)]
pub struct PyNativeCausalLmGradients {
    inner: NativeCausalLmGradients,
}

#[pymethods]
impl PyNativeCausalLmGradients {
    #[getter]
    fn readout_accumulator(&self) -> &'static str {
        self.inner.readout_accumulator().as_str()
    }
    #[getter]
    fn loss(&self) -> f32 {
        self.inner.loss()
    }
    #[getter]
    fn causal_loss(&self) -> f32 {
        self.inner.causal_loss()
    }
    #[getter]
    fn repetition_loss(&self) -> f32 {
        self.inner.repetition_loss()
    }
    #[getter]
    fn repetition_positions(&self) -> usize {
        self.inner.repetition_positions()
    }
    #[getter]
    fn repetition_denominator(&self) -> usize {
        self.inner.repetition_denominator()
    }
    fn repetition_json(&self) -> PyResult<String> {
        serde_json::to_string(&self.inner.objective().repetition).map_err(error)
    }
    #[getter]
    fn base_model_identity(&self) -> &str {
        self.inner.base_model_identity()
    }
    #[getter]
    fn geometry_artifact_id(&self) -> &str {
        self.inner.geometry_artifact_id()
    }
    #[getter]
    fn window_shape(&self) -> Vec<usize> {
        self.inner.window_shape().to_vec()
    }
    #[getter]
    fn target_tokens(&self) -> usize {
        self.inner.target_tokens()
    }
    #[getter]
    fn label_smoothing(&self) -> f64 {
        self.inner.objective().label_smoothing
    }
    fn parameter_gradients(&self) -> BTreeMap<String, BTreeMap<String, Vec<f32>>> {
        self.inner.parameters().clone()
    }
}

#[pyclass(name = "NativeCausalLmLoraGradients", module = "spiraltorch", frozen)]
pub struct PyNativeCausalLmLoraGradients {
    inner: NativeCausalLmLoraGradients,
}

#[pymethods]
impl PyNativeCausalLmLoraGradients {
    #[getter]
    fn loss(&self) -> f32 {
        self.inner.loss()
    }
    #[getter]
    fn target_tokens(&self) -> usize {
        self.inner.target_tokens()
    }
    #[getter]
    fn window_shape(&self) -> Vec<usize> {
        self.inner.window_shape().to_vec()
    }
    #[getter]
    fn base_model_identity(&self) -> &str {
        self.inner.base_model_identity()
    }
    #[getter]
    fn lora_artifact_id(&self) -> &str {
        self.inner.lora_artifact_id()
    }
    fn parameter_gradients(&self) -> BTreeMap<String, Vec<f32>> {
        BTreeMap::from([
            ("a".into(), self.inner.a().to_vec()),
            ("b".into(), self.inner.b().to_vec()),
        ])
    }
}

impl PyNativeCausalLm {
    fn attach_damped(
        &self,
        py: Python<'_>,
        path: &Bound<'_, PyString>,
        options: Option<&Bound<'_, PyString>>,
        keyed: bool,
    ) -> PyResult<Self> {
        let path = session_input::text_bytes(path, NativeCausalLm::MAX_GEOMETRY_SITE_BYTES)?;
        let path = std::str::from_utf8(path.as_bytes()).map_err(error)?;
        let options = options
            .map(|s| session_input::text_bytes(s, NativeCausalLm::MAX_DAMPED_OPTIONS_BYTES))
            .transpose()?;
        let json = options.as_ref().map_or(b"{}".as_slice(), |s| s.as_bytes());
        py.detach(|| {
            if keyed {
                self.inner
                    .with_keyed_damped_prefix_transport_json(path, json)
            } else {
                self.inner.with_damped_prefix_transport_json(path, json)
            }
        })
        .map(|inner| Self { inner })
        .map_err(error)
    }
}

impl PyNativeCausalLm {
    fn prepare_cue_readout(
        &self,
        py: Python<'_>,
        path: &Bound<'_, PyString>,
        prompt_ids: &Bound<'_, PyAny>,
        max_cache_values: Option<&Bound<'_, PyAny>>,
        route: Option<st_nn::causal_lm::CausalLmTokenCueRoute>,
    ) -> PyResult<context::PyKeyedReadout> {
        let path = session_input::text_bytes(path, NativeCausalLm::MAX_GEOMETRY_SITE_BYTES)?;
        let path = std::str::from_utf8(path.as_bytes()).map_err(error)?;
        let cap = limit(
            max_cache_values,
            st_nn::causal_lm::NativeCausalLmContext::DEFAULT_MAX_CACHE_VALUES,
        )?;
        let n = prompt_ids.len()?;
        let count = match route {
            Some(r) => self.inner.token_routed_readout_input_count(path, n, cap, r),
            None => self.inner.keyed_readout_input_count(path, n, cap),
        }
        .map_err(error)?;
        let ids = tokens(prompt_ids, count)?;
        py.detach(|| match route {
            Some(r) => self.inner.prepare_token_routed_readout(path, &ids, cap, r),
            None => self.inner.prepare_keyed_readout(path, &ids, cap),
        })
        .map(context::PyKeyedReadout)
        .map_err(error)
    }
}

#[pymethods]
impl PyNativeCausalLm {
    /// Select two observed training IDs by their next-token cue gradients at zero cue.
    #[pyo3(signature=(path, flat_prompt_ids, lengths, targets, *, position, gain, max_cache_values=None))]
    #[allow(clippy::too_many_arguments)]
    fn fit_token_cue_axis(
        &self,
        py: Python<'_>,
        path: &Bound<'_, PyString>,
        flat_prompt_ids: &Bound<'_, PyAny>,
        lengths: &Bound<'_, PyAny>,
        targets: &Bound<'_, PyAny>,
        position: &Bound<'_, PyAny>,
        gain: &Bound<'_, PyAny>,
        max_cache_values: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Py<PyAny>> {
        use st_nn::causal_lm::{CausalLmCueAxisOptions, NativeCausalLmContext};
        let path = session_input::text_bytes(path, NativeCausalLm::MAX_GEOMETRY_SITE_BYTES)?;
        let path = std::str::from_utf8(path.as_bytes()).map_err(error)?;
        reject_bool(gain)?;
        let options = CausalLmCueAxisOptions {
            position: dimension(position)?,
            gain: gain.extract()?,
            max_cache_values: limit(
                max_cache_values,
                NativeCausalLmContext::DEFAULT_MAX_CACHE_VALUES,
            )?,
        };
        let n = lengths.len()?;
        if !(2..=NativeCausalLm::MAX_CUE_AXIS_ROWS).contains(&n) || n != targets.len()? {
            return Err(error(
                "cue axis needs one target per training prefix and 2..256 rows",
            ));
        }
        let lengths = tokens(lengths, n)?;
        let count = self
            .inner
            .cue_axis_input_count(path, &lengths, options)
            .map_err(error)?;
        let flat = tokens(flat_prompt_ids, count)?;
        let targets = tokens(targets, n)?;
        let fit = py
            .detach(|| {
                self.inner
                    .fit_token_cue_axis(path, &flat, &lengths, &targets, options)
            })
            .map_err(error)?;
        crate::json::json_to_py(py, &serde_json::to_value(fit).map_err(error)?)
    }

    /// Prepare one cached prefix for cue-conditioned prediction and cue-only token learning.
    #[pyo3(signature=(path,prompt_ids,*,max_cache_values=None))]
    fn prepare_keyed_readout(
        &self,
        py: Python<'_>,
        path: &Bound<'_, PyString>,
        prompt_ids: &Bound<'_, PyAny>,
        max_cache_values: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<context::PyKeyedReadout> {
        self.prepare_cue_readout(py, path, prompt_ids, max_cache_values, None)
    }

    /// Route one learned cue by a known input token's position between two frozen embeddings.
    #[pyo3(signature=(path,prompt_ids,*,position,positive_id,negative_id,max_cache_values=None))]
    #[allow(clippy::too_many_arguments)]
    fn prepare_token_routed_readout(
        &self,
        py: Python<'_>,
        path: &Bound<'_, PyString>,
        prompt_ids: &Bound<'_, PyAny>,
        position: &Bound<'_, PyAny>,
        positive_id: &Bound<'_, PyAny>,
        negative_id: &Bound<'_, PyAny>,
        max_cache_values: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<context::PyKeyedReadout> {
        let route = st_nn::causal_lm::CausalLmTokenCueRoute {
            position: dimension(position)?,
            positive_id: dimension(positive_id)?,
            negative_id: dimension(negative_id)?,
        };
        self.prepare_cue_readout(py, path, prompt_ids, max_cache_values, Some(route))
    }

    /// Quote one training continuation without consuming token IDs or evaluating the model.
    #[pyo3(signature=(path, prefix_tokens, suffix_tokens, decisions, *, position, bind_positions, axes))]
    #[allow(clippy::too_many_arguments)]
    fn bound_role_continuation_budget(
        &self,
        py: Python<'_>,
        path: &Bound<'_, PyString>,
        prefix_tokens: &Bound<'_, PyAny>,
        suffix_tokens: &Bound<'_, PyAny>,
        decisions: &Bound<'_, PyAny>,
        position: &Bound<'_, PyAny>,
        bind_positions: &Bound<'_, PyAny>,
        axes: &Bound<'_, PyAny>,
    ) -> PyResult<Py<PyAny>> {
        let site = session_input::text_bytes(path, NativeCausalLm::MAX_GEOMETRY_SITE_BYTES)?;
        let binding = context::bound_role::role_binding(bind_positions, axes)?;
        let budget = self
            .inner
            .bound_role_continuation_budget(
                std::str::from_utf8(site.as_bytes()).map_err(error)?,
                dimension(prefix_tokens)?,
                dimension(suffix_tokens)?,
                dimension(position)?,
                dimension(decisions)?,
                &binding,
            )
            .map_err(error)?;
        crate::json::json_to_py(py, &serde_json::to_value(budget).map_err(error)?)
    }

    /// Keep one bound content prefix for independently routed query suffixes.
    #[pyo3(signature=(path, prompt_ids, *, bind_positions, axes, max_cache_values=None))]
    fn prepare_bound_role_prefix(
        &self,
        py: Python<'_>,
        path: &Bound<'_, PyString>,
        prompt_ids: &Bound<'_, PyAny>,
        bind_positions: &Bound<'_, PyAny>,
        axes: &Bound<'_, PyAny>,
        max_cache_values: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<context::bound_role::PyBoundRolePrefix> {
        context::bound_role::prepare_prefix(
            self,
            py,
            path,
            prompt_ids,
            bind_positions,
            axes,
            max_cache_values,
        )
    }

    /// Prepare role features from two observed positions before accepting any targets.
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature=(path, prompt_ids, *, position, positive_id, negative_id, bind_positions, axes, max_cache_values=None))]
    fn prepare_bound_role_readout(
        &self,
        py: Python<'_>,
        path: &Bound<'_, PyString>,
        prompt_ids: &Bound<'_, PyAny>,
        position: &Bound<'_, PyAny>,
        positive_id: &Bound<'_, PyAny>,
        negative_id: &Bound<'_, PyAny>,
        bind_positions: &Bound<'_, PyAny>,
        axes: &Bound<'_, PyAny>,
        max_cache_values: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<context::bound_role::PyBoundRoleReadout> {
        context::bound_role::prepare(
            self,
            py,
            path,
            prompt_ids,
            position,
            positive_id,
            negative_id,
            bind_positions,
            axes,
            max_cache_values,
        )
    }

    /// Train a fixed-left rank-one update in a native attention projection.
    #[pyo3(signature=(site, *, layer, left_f64le, right_f64le=None))]
    fn rank_one_projection(
        &self,
        py: Python<'_>,
        site: &str,
        layer: &Bound<'_, PyAny>,
        left_f64le: &Bound<'_, PyBytes>,
        right_f64le: Option<&Bound<'_, PyBytes>>,
    ) -> PyResult<conditional_projection::PyRankOne> {
        conditional_projection::build(
            py,
            &self.inner,
            dimension(layer)?,
            site,
            left_f64le,
            right_f64le,
        )
    }

    /// Rebuild both current projection weights and the original finite guard.
    fn restore_rank_one_with_retention(
        &self,
        py: Python<'_>,
        payload: &Bound<'_, PyAny>,
        expected_id: &Bound<'_, PyAny>,
        rows: &Bound<'_, PyAny>,
        answer_pairs: &Bound<'_, PyAny>,
    ) -> PyResult<(
        conditional_projection::PyRankOne,
        conditional_projection::PyConditionalRetention,
    )> {
        conditional_projection::restore(py, &self.inner, payload, expected_id, rows, answer_pairs)
    }

    /// Capture each unique prompt once; indexed pair and group changes need no further decoder calls.
    #[pyo3(signature=(prompts,target_id,alternative_id,*,layer,left_f64le=None))]
    fn output_contrast_bank(
        &self,
        py: Python<'_>,
        prompts: &Bound<'_, PyAny>,
        target_id: &Bound<'_, PyAny>,
        alternative_id: &Bound<'_, PyAny>,
        layer: &Bound<'_, PyAny>,
        left_f64le: Option<&Bound<'_, PyBytes>>,
    ) -> PyResult<output_margin::PyOutputContrastBank> {
        output_margin::build(
            py,
            &self.inner,
            prompts,
            dimension(target_id)?,
            dimension(alternative_id)?,
            dimension(layer)?,
            left_f64le,
        )
    }
    /// Fix two unit factors. A new handle owns the only trainable coefficient.
    fn scalar_output_adapter(
        &self,
        py: Python<'_>,
        layer: &Bound<'_, PyAny>,
        left_f64le: &Bound<'_, PyBytes>,
        right_f64le: &Bound<'_, PyBytes>,
    ) -> PyResult<scalar_output::PyScalarOutput> {
        let layer = dimension(layer)?;
        let w = self.inner.config().width;
        let decode = |b: &[u8]| -> PyResult<Vec<f64>> {
            if b.len() != 8 * w {
                return Err(error(
                    "scalar factors must be width f64 little-endian values",
                ));
            }
            Ok(b.chunks_exact(8)
                .map(|c| f64::from_le_bytes(c.try_into().unwrap()))
                .collect())
        };
        let left = decode(left_f64le.as_bytes())?;
        let right = decode(right_f64le.as_bytes())?;
        py.detach(|| {
            st_nn::causal_lm::NativeCausalLmScalarOutput::new(&self.inner, layer, &left, &right, 0.)
        })
        .map(scalar_output::PyScalarOutput)
        .map_err(error)
    }

    fn restore_scalar_output_adapter(
        &self,
        py: Python<'_>,
        payload: &str,
        expected_sha256: &str,
    ) -> PyResult<scalar_output::PyScalarOutput> {
        py.detach(|| {
            st_nn::causal_lm::NativeCausalLmScalarOutput::restore(
                &self.inner,
                payload,
                expected_sha256,
            )
        })
        .map(scalar_output::PyScalarOutput)
        .map_err(error)
    }
    #[staticmethod]
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature=(base, payload, expected_id, *, update, recorded_data_id, post_lora_id, post_geometry_id))]
    fn from_session_checkpoint_at(
        py: Python<'_>,
        base: &Self,
        payload: &Bound<'_, PyAny>,
        expected_id: &Bound<'_, PyAny>,
        update: &Bound<'_, PyAny>,
        recorded_data_id: &Bound<'_, PyAny>,
        post_lora_id: Option<&Bound<'_, PyAny>>,
        post_geometry_id: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        reject_bool(update)?;
        let update = update.extract::<u64>()?;
        let expected_id = session_input::pin(expected_id)?;
        let data = session_input::pin(recorded_data_id)?;
        let lora = post_lora_id.map(session_input::pin).transpose()?;
        let geometry = post_geometry_id.map(session_input::pin).transpose()?;
        let payload = session_input::payload(payload)?;
        let bytes = payload.as_bytes();
        py.detach(|| {
            NativeCausalLm::from_session_checkpoint_at(
                base.inner.clone(),
                bytes,
                &expected_id,
                update,
                &data,
                lora.as_deref(),
                geometry.as_deref(),
            )
        })
        .map(|inner| Self { inner })
        .map_err(error)
    }
    /// With no mode, expose all attached gradients. Otherwise retain the full
    /// forward function but return only the Rust-selected parameter groups.
    #[pyo3(signature=(windows, shape, *, mode=None, labels=None, observe_geometry=false))]
    fn adaptation_loss_gradients(
        &self,
        py: Python<'_>,
        windows: &Bound<'_, PyAny>,
        shape: &Bound<'_, PyAny>,
        mode: Option<&str>,
        labels: Option<&Bound<'_, PyAny>>,
        observe_geometry: bool,
    ) -> PyResult<PyNativeCausalLmAdaptationGradients> {
        let mode = mode.map(session::mode).transpose()?;
        if let Some(mode) = mode {
            self.inner.validate_adaptation_mode(mode).map_err(error)?;
        }
        let shape = self::shape(shape)?;
        let count = self
            .inner
            .adaptation_labeled_input_count(shape, labels.is_some())
            .map_err(error)?;
        let windows = tokens(windows, count)?;
        let labels = loss_labels(labels, count)?;
        py.detach(|| {
            self.inner.adaptation_window_gradients(
                &windows,
                shape,
                labels.as_deref(),
                mode,
                observe_geometry,
            )
        })
        .map(|inner| PyNativeCausalLmAdaptationGradients { inner })
        .map_err(error)
    }

    /// Train geometry with a convex blend of full CE and target-versus-top-rivals CE.
    #[pyo3(signature=(windows, shape, *, rivals, mix, labels=None))]
    fn geometry_competition_gradients(
        &self,
        py: Python<'_>,
        windows: &Bound<'_, PyAny>,
        shape: &Bound<'_, PyAny>,
        rivals: &Bound<'_, PyAny>,
        mix: &Bound<'_, PyAny>,
        labels: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<PyNativeCausalLmAdaptationGradients> {
        let recipe = competition_recipe(rivals, mix)?;
        let shape = self::shape(shape)?;
        let count = self
            .inner
            .geometry_competition_input_count(shape, labels.is_some(), recipe)
            .map_err(error)?;
        let ids = tokens(windows, count)?;
        let labels = loss_labels(labels, count)?;
        py.detach(|| {
            self.inner
                .geometry_competition_gradients(&ids, shape, labels.as_deref(), recipe)
        })
        .map(|inner| PyNativeCausalLmAdaptationGradients { inner })
        .map_err(error)
    }

    /// Factor a single gold NLL into menu choice and coverage, with no gradient or vocabulary export.
    #[pyo3(signature=(prompt_ids, choices, *, gold_index))]
    fn score_token_menu(
        &self,
        py: Python<'_>,
        prompt_ids: &Bound<'_, PyAny>,
        choices: &Bound<'_, PyAny>,
        gold_index: &Bound<'_, PyAny>,
    ) -> PyResult<Py<PyAny>> {
        let gold = dimension(gold_index)?;
        let k = choices.len()?;
        let n = self
            .inner
            .token_menu_score_input_count(prompt_ids.len()?, k, gold)
            .map_err(error)?;
        let choices = tokens(choices, k)?;
        let prompt = tokens(prompt_ids, n)?;
        let report = py
            .detach(|| self.inner.score_token_menu(&prompt, &choices, gold))
            .map_err(error)?;
        crate::json::json_to_py(py, &serde_json::to_value(report).map_err(error)?)
    }

    /// Supervise one next-token decision. No prompt or stop token contributes a loss.
    #[pyo3(signature=(prompt_ids, choices, *, gold_index, mix))]
    fn geometry_token_menu_gradients(
        &self,
        py: Python<'_>,
        prompt_ids: &Bound<'_, PyAny>,
        choices: &Bound<'_, PyAny>,
        gold_index: &Bound<'_, PyAny>,
        mix: &Bound<'_, PyAny>,
    ) -> PyResult<PyNativeCausalLmAdaptationGradients> {
        let gold = dimension(gold_index)?;
        reject_bool(mix)?;
        let mix = mix.extract::<f64>()?;
        let n = prompt_ids.len()?;
        let k = choices.len()?;
        self.inner
            .geometry_token_menu_shape(n, k, gold, mix)
            .map_err(error)?;
        let choices = tokens(choices, k)?;
        let prompt = tokens(prompt_ids, n)?;
        py.detach(|| {
            self.inner
                .geometry_token_menu_gradients(&prompt, &choices, gold, mix)
        })
        .map(|inner| PyNativeCausalLmAdaptationGradients { inner })
        .map_err(error)
    }

    /// Forward-only conditional loss over complete, sorted content alternatives plus one stop.
    #[pyo3(signature=(prompt_ids, candidates, *, gold_index, stop_id, mix))]
    #[allow(clippy::too_many_arguments)]
    fn line_menu_loss(
        &self,
        py: Python<'_>,
        prompt_ids: &Bound<'_, PyAny>,
        candidates: &Bound<'_, PyAny>,
        gold_index: &Bound<'_, PyAny>,
        stop_id: &Bound<'_, PyAny>,
        mix: &Bound<'_, PyAny>,
    ) -> PyResult<Py<PyAny>> {
        let (b, gold, mix) = line_menu::extract(
            &self.inner,
            prompt_ids,
            candidates,
            gold_index,
            stop_id,
            mix,
            false,
        )?;
        let r = py
            .detach(|| {
                self.inner
                    .line_menu_loss(&b.prompt, &b.lines, gold, b.stop, mix)
            })
            .map_err(error)?;
        crate::json::json_to_py(py, &serde_json::to_value(r).map_err(error)?)
    }

    #[pyo3(signature=(prompt_ids, candidates, *, gold_index, stop_id, mix, max_tile_values=None))]
    #[allow(clippy::too_many_arguments)]
    fn geometry_line_menu_gradients(
        &self,
        py: Python<'_>,
        prompt_ids: &Bound<'_, PyAny>,
        candidates: &Bound<'_, PyAny>,
        gold_index: &Bound<'_, PyAny>,
        stop_id: &Bound<'_, PyAny>,
        mix: &Bound<'_, PyAny>,
        max_tile_values: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<PyNativeCausalLmAdaptationGradients> {
        let cap = max_tile_values.map(dimension).transpose()?;
        self.inner.line_readout_tile_rows(cap).map_err(error)?;
        let (b, gold, mix) = line_menu::extract(
            &self.inner,
            prompt_ids,
            candidates,
            gold_index,
            stop_id,
            mix,
            true,
        )?;
        py.detach(|| {
            self.inner.geometry_line_menu_gradients_with_tile_limit(
                &b.prompt, &b.lines, gold, b.stop, mix, cap,
            )
        })
        .map(|inner| PyNativeCausalLmAdaptationGradients { inner })
        .map_err(error)
    }

    /// Prefer the very same next token in the first prefix, relative to the other prefix.
    #[pyo3(signature=(preferred_ids, other_ids, target_id, *, margin=None))]
    fn context_token_preference(
        &self,
        py: Python<'_>,
        preferred_ids: &Bound<'_, PyAny>,
        other_ids: &Bound<'_, PyAny>,
        target_id: &Bound<'_, PyAny>,
        margin: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Py<PyAny>> {
        let (a, b, k, m) = context_preference_inputs(
            &self.inner,
            preferred_ids,
            other_ids,
            target_id,
            margin,
            false,
        )?;
        let r = py
            .detach(|| self.inner.context_token_preference(&a, &b, k, m))
            .map_err(error)?;
        crate::json::json_to_py(py, &serde_json::to_value(r).map_err(error)?)
    }

    #[pyo3(signature=(preferred_ids, other_ids, target_id, *, margin=None))]
    fn geometry_context_token_preference_gradients(
        &self,
        py: Python<'_>,
        preferred_ids: &Bound<'_, PyAny>,
        other_ids: &Bound<'_, PyAny>,
        target_id: &Bound<'_, PyAny>,
        margin: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<PyNativeCausalLmAdaptationGradients> {
        let (a, b, k, m) = context_preference_inputs(
            &self.inner,
            preferred_ids,
            other_ids,
            target_id,
            margin,
            true,
        )?;
        py.detach(|| {
            self.inner
                .geometry_context_token_preference_gradients(&a, &b, k, m)
        })
        .map(|inner| PyNativeCausalLmAdaptationGradients { inner })
        .map_err(error)
    }

    /// Compare a two-token gap across two causal prefixes. No sampling or update.
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature=(first_ids, second_ids, token_ids, objective, *, reference_center=None, stiffness=None))]
    fn paired_token_gap(
        &self,
        py: Python<'_>,
        first_ids: &Bound<'_, PyAny>,
        second_ids: &Bound<'_, PyAny>,
        token_ids: &Bound<'_, PyAny>,
        objective: &str,
        reference_center: Option<&Bound<'_, PyAny>>,
        stiffness: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Py<PyAny>> {
        let q = paired_gap::collect(
            &self.inner,
            first_ids,
            second_ids,
            token_ids,
            objective,
            reference_center,
            stiffness,
            false,
        )?;
        let report = py
            .detach(|| {
                self.inner
                    .paired_token_gap(&q.first, &q.second, q.ids, q.objective)
            })
            .map_err(error)?;
        crate::json::json_to_py(py, &serde_json::to_value(report).map_err(error)?)
    }

    /// Sealed geometry-only contribution of one matched pair, compatible with native cohort steps.
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature=(first_ids, second_ids, token_ids, objective, *, reference_center=None, stiffness=None))]
    fn geometry_paired_token_gap_gradients(
        &self,
        py: Python<'_>,
        first_ids: &Bound<'_, PyAny>,
        second_ids: &Bound<'_, PyAny>,
        token_ids: &Bound<'_, PyAny>,
        objective: &str,
        reference_center: Option<&Bound<'_, PyAny>>,
        stiffness: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<PyNativeCausalLmAdaptationGradients> {
        let q = paired_gap::collect(
            &self.inner,
            first_ids,
            second_ids,
            token_ids,
            objective,
            reference_center,
            stiffness,
            true,
        )?;
        py.detach(|| {
            self.inner
                .geometry_paired_token_gap_gradients(&q.first, &q.second, q.ids, q.objective)
        })
        .map(|inner| PyNativeCausalLmAdaptationGradients { inner })
        .map_err(error)
    }

    /// Label-free full-line, menu-conditional and per-token NLLs including the stop.
    #[pyo3(signature=(prompt_ids, candidates, *, stop_id))]
    fn score_lines(
        &self,
        py: Python<'_>,
        prompt_ids: &Bound<'_, PyAny>,
        candidates: &Bound<'_, PyAny>,
        stop_id: &Bound<'_, PyAny>,
    ) -> PyResult<Py<PyAny>> {
        let b = line_menu::collect(&self.inner, prompt_ids, candidates, stop_id, None, false)?;
        let r = py
            .detach(|| self.inner.score_lines(&b.prompt, &b.lines, b.stop))
            .map_err(error)?;
        crate::json::json_to_py(py, &serde_json::to_value(r).map_err(error)?)
    }

    /// One Rust pullback for a set, menu or subset of complete answers.
    #[pyo3(signature=(prompt_ids, candidates, *, stop_id, objective, mode, max_tile_values=None))]
    fn line_adaptation_gradients(
        &self,
        py: Python<'_>,
        prompt_ids: &Bound<'_, PyAny>,
        candidates: &Bound<'_, PyAny>,
        stop_id: &Bound<'_, PyAny>,
        objective: &Bound<'_, PyAny>,
        mode: &str,
        max_tile_values: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<PyNativeCausalLmAdaptationGradients> {
        use st_nn::causal_lm::CausalLmLineObjective;
        let mode = session::mode(mode)?;
        self.inner.validate_adaptation_mode(mode).map_err(error)?;
        let cap = max_tile_values.map(dimension).transpose()?;
        self.inner.line_readout_tile_rows(cap).map_err(error)?;
        let spec =
            session_input::payload_with_limit(objective, CausalLmLineObjective::MAX_SPEC_BYTES)?;
        let spec: CausalLmLineObjective = serde_json::from_slice(spec.as_bytes()).map_err(error)?;
        let stop = dimension(stop_id)?;
        let items = line_menu::LineItems::new(candidates, 1)?;
        let n = prompt_ids.len()?;
        spec.training_shape_for(&self.inner, n, &items.lengths, stop, mode)
            .map_err(error)?;
        let prompt = tokens(prompt_ids, n)?;
        let lines = items.into_ids()?;
        py.detach(|| spec.gradients_for(&self.inner, &prompt, &lines, stop, cap, mode))
            .map(|inner| PyNativeCausalLmAdaptationGradients { inner })
            .map_err(error)
    }

    /// Absolute probability loss for emitting any one of the terminated alternatives.
    #[pyo3(signature=(prompt_ids, candidates, *, stop_id))]
    fn line_set_loss(
        &self,
        py: Python<'_>,
        prompt_ids: &Bound<'_, PyAny>,
        candidates: &Bound<'_, PyAny>,
        stop_id: &Bound<'_, PyAny>,
    ) -> PyResult<Py<PyAny>> {
        let b = line_menu::collect(&self.inner, prompt_ids, candidates, stop_id, None, false)?;
        let r = py
            .detach(|| self.inner.line_set_loss(&b.prompt, &b.lines, b.stop))
            .map_err(error)?;
        crate::json::json_to_py(py, &serde_json::to_value(r).map_err(error)?)
    }

    #[pyo3(signature=(prompt_ids, candidates, *, stop_id, max_tile_values=None))]
    fn geometry_line_set_gradients(
        &self,
        py: Python<'_>,
        prompt_ids: &Bound<'_, PyAny>,
        candidates: &Bound<'_, PyAny>,
        stop_id: &Bound<'_, PyAny>,
        max_tile_values: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<PyNativeCausalLmAdaptationGradients> {
        let cap = max_tile_values.map(dimension).transpose()?;
        self.inner.line_readout_tile_rows(cap).map_err(error)?;
        let b = line_menu::collect(&self.inner, prompt_ids, candidates, stop_id, None, true)?;
        py.detach(|| {
            self.inner
                .geometry_line_set_gradients_with_tile_limit(&b.prompt, &b.lines, b.stop, cap)
        })
        .map(|inner| PyNativeCausalLmAdaptationGradients { inner })
        .map_err(error)
    }

    /// Conditional likelihood of any accepted terminated line inside the menu.
    #[pyo3(signature=(prompt_ids, candidates, *, accepted_indices, stop_id))]
    fn line_subset_loss(
        &self,
        py: Python<'_>,
        prompt_ids: &Bound<'_, PyAny>,
        candidates: &Bound<'_, PyAny>,
        accepted_indices: &Bound<'_, PyAny>,
        stop_id: &Bound<'_, PyAny>,
    ) -> PyResult<Py<PyAny>> {
        let (b, ids) = line_menu::subset(
            &self.inner,
            prompt_ids,
            candidates,
            accepted_indices,
            stop_id,
            false,
        )?;
        let r = py
            .detach(|| {
                self.inner
                    .line_subset_loss(&b.prompt, &b.lines, &ids, b.stop)
            })
            .map_err(error)?;
        crate::json::json_to_py(py, &serde_json::to_value(r).map_err(error)?)
    }

    #[pyo3(signature=(prompt_ids, candidates, *, accepted_indices, stop_id, max_tile_values=None))]
    fn geometry_line_subset_gradients(
        &self,
        py: Python<'_>,
        prompt_ids: &Bound<'_, PyAny>,
        candidates: &Bound<'_, PyAny>,
        accepted_indices: &Bound<'_, PyAny>,
        stop_id: &Bound<'_, PyAny>,
        max_tile_values: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<PyNativeCausalLmAdaptationGradients> {
        let cap = max_tile_values.map(dimension).transpose()?;
        self.inner.line_readout_tile_rows(cap).map_err(error)?;
        let (b, ids) = line_menu::subset(
            &self.inner,
            prompt_ids,
            candidates,
            accepted_indices,
            stop_id,
            true,
        )?;
        py.detach(|| {
            self.inner.geometry_line_subset_gradients_with_tile_limit(
                &b.prompt, &b.lines, &ids, b.stop, cap,
            )
        })
        .map(|inner| PyNativeCausalLmAdaptationGradients { inner })
        .map_err(error)
    }

    /// Supervised (flat unshifted target position, expected label, sorted rival IDs) triples.
    #[pyo3(signature=(windows, shape, *, contrasts, mix, labels=None))]
    fn geometry_declared_rival_gradients(
        &self,
        py: Python<'_>,
        windows: &Bound<'_, PyAny>,
        shape: &Bound<'_, PyAny>,
        contrasts: &Bound<'_, PyAny>,
        mix: &Bound<'_, PyAny>,
        labels: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<PyNativeCausalLmAdaptationGradients> {
        let w = declared::Window::extract(
            &self.inner,
            windows,
            shape,
            contrasts,
            Some(mix),
            labels,
            declared::Work::Gradient,
        )?;
        py.detach(|| {
            self.inner.geometry_declared_rival_gradients(
                &w.ids,
                w.shape,
                w.labels.as_deref(),
                &w.plan,
                w.mix,
            )
        })
        .map(|inner| PyNativeCausalLmAdaptationGradients { inner })
        .map_err(error)
    }

    /// Return (full CE, declared mixture) as two geometry handles from one decoder forward.
    #[pyo3(signature=(windows, shape, *, contrasts, mix, labels=None))]
    fn geometry_full_and_declared_gradients(
        &self,
        py: Python<'_>,
        windows: &Bound<'_, PyAny>,
        shape: &Bound<'_, PyAny>,
        contrasts: &Bound<'_, PyAny>,
        mix: &Bound<'_, PyAny>,
        labels: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<(
        PyNativeCausalLmAdaptationGradients,
        PyNativeCausalLmAdaptationGradients,
    )> {
        let w = declared::Window::extract(
            &self.inner,
            windows,
            shape,
            contrasts,
            Some(mix),
            labels,
            declared::Work::Pair,
        )?;
        let (full, declared) = py
            .detach(|| {
                self.inner.geometry_full_and_declared_gradients(
                    &w.ids,
                    w.shape,
                    w.labels.as_deref(),
                    &w.plan,
                    w.mix,
                )
            })
            .map_err(error)?;
        Ok((
            PyNativeCausalLmAdaptationGradients { inner: full },
            PyNativeCausalLmAdaptationGradients { inner: declared },
        ))
    }

    /// Forward-only within-set and set-coverage NLL; no adapter required.
    #[pyo3(signature=(windows, shape, *, contrasts, labels=None))]
    fn declared_set_nll(
        &self,
        py: Python<'_>,
        windows: &Bound<'_, PyAny>,
        shape: &Bound<'_, PyAny>,
        contrasts: &Bound<'_, PyAny>,
        labels: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Py<PyAny>> {
        let w = declared::Window::extract(
            &self.inner,
            windows,
            shape,
            contrasts,
            None,
            labels,
            declared::Work::Score,
        )?;
        let scores = py
            .detach(|| {
                self.inner
                    .declared_set_nll(&w.ids, w.shape, w.labels.as_deref(), &w.plan)
            })
            .map_err(error)?;
        crate::json::json_to_py(py, &serde_json::to_value(scores).map_err(error)?)
    }

    /// Return (within-set gradient, set-coverage gradient, scores); same snapshot and decoder forward.
    #[pyo3(signature=(windows, shape, *, contrasts, labels=None))]
    fn geometry_declared_set_gradients(
        &self,
        py: Python<'_>,
        windows: &Bound<'_, PyAny>,
        shape: &Bound<'_, PyAny>,
        contrasts: &Bound<'_, PyAny>,
        labels: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<(
        PyNativeCausalLmAdaptationGradients,
        PyNativeCausalLmAdaptationGradients,
        Py<PyAny>,
    )> {
        let w = declared::Window::extract(
            &self.inner,
            windows,
            shape,
            contrasts,
            None,
            labels,
            declared::Work::Pair,
        )?;
        let (within, coverage, scores) = py
            .detach(|| {
                self.inner.geometry_declared_set_gradients(
                    &w.ids,
                    w.shape,
                    w.labels.as_deref(),
                    &w.plan,
                )
            })
            .map_err(error)?;
        Ok((
            PyNativeCausalLmAdaptationGradients { inner: within },
            PyNativeCausalLmAdaptationGradients { inner: coverage },
            crate::json::json_to_py(py, &serde_json::to_value(scores).map_err(error)?)?,
        ))
    }

    /// One proposal and at most one finite check. A tie/regression returns the original snapshot.
    #[pyo3(signature=(windows, shape, *, contrasts, target_l2, labels=None))]
    fn step_declared_set_geometry_at_distance(
        &self,
        py: Python<'_>,
        windows: &Bound<'_, PyAny>,
        shape: &Bound<'_, PyAny>,
        contrasts: &Bound<'_, PyAny>,
        target_l2: &Bound<'_, PyAny>,
        labels: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<(Self, Py<PyAny>)> {
        reject_bool(target_l2)?;
        let distance = target_l2.extract::<f64>()?;
        let w = declared::Window::extract(
            &self.inner,
            windows,
            shape,
            contrasts,
            None,
            labels,
            declared::Work::CheckedStep(distance),
        )?;
        let (inner, report) = py
            .detach(|| {
                self.inner.step_declared_set_geometry_at_distance(
                    &w.ids,
                    w.shape,
                    w.labels.as_deref(),
                    &w.plan,
                    distance,
                )
            })
            .map_err(error)?;
        Ok((
            Self { inner },
            crate::json::json_to_py(py, &serde_json::to_value(report).map_err(error)?)?,
        ))
    }

    /// Inspect CE, declared and mixed VJPs after one f32 forward; the second
    /// path widens only the backward vocabulary projection.
    #[pyo3(signature=(prompt_ids, target_id, rival_id, *, mix))]
    fn last_attention_mixture_probe(
        &self,
        py: Python<'_>,
        prompt_ids: &Bound<'_, PyAny>,
        target_id: &Bound<'_, PyAny>,
        rival_id: &Bound<'_, PyAny>,
        mix: &Bound<'_, PyAny>,
    ) -> PyResult<Py<PyAny>> {
        let target = dimension(target_id)?;
        let rival = dimension(rival_id)?;
        reject_bool(mix)?;
        let mix = mix.extract::<f64>()?;
        let count = self
            .inner
            .mixture_probe_input_count(prompt_ids.len()?, target, rival, mix)
            .map_err(error)?;
        let ids = tokens(prompt_ids, count)?;
        let report = py
            .detach(|| {
                self.inner
                    .last_attention_mixture_probe(&ids, target, rival, mix)
            })
            .map_err(error)?;
        mixture_probe::to_python(py, report)
    }

    /// Factual final-query Q/K/V and the value-gate derivative. No update.
    fn last_mlp_value_read_signal(
        &self,
        py: Python<'_>,
        prompt_ids: &Bound<'_, PyAny>,
        target_id: &Bound<'_, PyAny>,
        rival_id: &Bound<'_, PyAny>,
    ) -> PyResult<Py<PyAny>> {
        let (target, rival) = (dimension(target_id)?, dimension(rival_id)?);
        let n = self
            .inner
            .value_read_signal_input_count(prompt_ids.len()?, target, rival)
            .map_err(error)?;
        let ids = tokens(prompt_ids, n)?;
        let rec = py
            .detach(|| self.inner.last_mlp_value_read_signal(&ids, target, rival))
            .map_err(error)?;
        crate::json::json_to_py(py, &serde_json::to_value(rec).map_err(error)?)
    }

    /// Per-position prefix features and the factual raw token-margin gradient; no update.
    fn last_mlp_prefix_margin_signal(
        &self,
        py: Python<'_>,
        prompt_ids: &Bound<'_, PyAny>,
        target_id: &Bound<'_, PyAny>,
        rival_id: &Bound<'_, PyAny>,
    ) -> PyResult<Py<PyAny>> {
        let target = dimension(target_id)?;
        let rival = dimension(rival_id)?;
        let n = self
            .inner
            .prefix_margin_signal_input_count(prompt_ids.len()?, target, rival)
            .map_err(error)?;
        let ids = tokens(prompt_ids, n)?;
        let s = py
            .detach(|| {
                self.inner
                    .last_mlp_prefix_margin_signal(&ids, target, rival)
            })
            .map_err(error)?;
        let out = pyo3::types::PyDict::new(py);
        out.set_item("schema", s.schema)?;
        out.set_item("base_model_identity", s.base_model_identity)?;
        out.set_item("lora_artifact_id", s.lora_artifact_id)?;
        out.set_item("frozen_lora_artifact_id", s.frozen_lora_artifact_id)?;
        out.set_item("geometry_artifact_id", s.geometry_artifact_id)?;
        out.set_item("readout_accumulator", s.readout_accumulator.as_str())?;
        out.set_item("site", s.site)?;
        out.set_item(
            "rotation",
            crate::json::json_to_py(py, &serde_json::to_value(s.rotation).map_err(error)?)?,
        )?;
        if let Some(encoding) = s.source_encoding {
            out.set_item("source_encoding", encoding)?;
        }
        if let Some(mix) = s.output_mix {
            out.set_item(
                "output_mix",
                crate::json::json_to_py(py, &serde_json::to_value(mix).map_err(error)?)?,
            )?;
        }
        out.set_item("strength", s.strength)?;
        out.set_item("shape", s.shape.to_vec())?;
        out.set_item(
            "contrast",
            crate::json::json_to_py(py, &serde_json::to_value(s.contrast).map_err(error)?)?,
        )?;
        out.set_item("site_input", s.site_input)?;
        out.set_item("source_features", s.source_features)?;
        out.set_item("upstream", s.upstream)?;
        out.set_item("gate_gradient", s.gate_gradient)?;
        out.set_item("bias_gradient", s.bias_gradient)?;
        Ok(out.into_any().unbind())
    }

    /// Last-token unit logit-margin VJP: four local gate/bias maps, one factual decoder.
    #[pyo3(signature=(prompt_ids, target_id, rival_id, config))]
    fn last_attention_wave_margin_pullbacks(
        &self,
        py: Python<'_>,
        prompt_ids: &Bound<'_, PyAny>,
        target_id: &Bound<'_, PyAny>,
        rival_id: &Bound<'_, PyAny>,
        config: &Bound<'_, PyAny>,
    ) -> PyResult<Py<PyAny>> {
        let target = dimension(target_id)?;
        let rival = dimension(rival_id)?;
        let config = crate::geometry_runtime::wave_config(config)?;
        let count = self
            .inner
            .wave_margin_input_count(prompt_ids.len()?, target, rival, config)
            .map_err(error)?;
        let ids = tokens(prompt_ids, count)?;
        py.detach(|| {
            self.inner
                .last_attention_wave_margin_pullbacks(&ids, target, rival, config)
        })
        .map_err(error)
        .and_then(|p| mixture_probe::wave_margin(py, p))
    }

    /// Four local channel maps on a single factual decoder forward and CE pullback.
    #[pyo3(signature=(windows, shape, config, *, labels=None))]
    fn wave_factorial_observation_json(
        &self,
        py: Python<'_>,
        windows: &Bound<'_, PyAny>,
        shape: &Bound<'_, PyAny>,
        config: &Bound<'_, PyAny>,
        labels: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<String> {
        let config = crate::geometry_runtime::wave_config(config)?;
        self.inner.admit_wave_factorial(config).map_err(error)?;
        let shape = self::shape(shape)?;
        let count = self
            .inner
            .adaptation_labeled_input_count(shape, labels.is_some())
            .map_err(error)?;
        let ids = tokens(windows, count)?;
        let labels = loss_labels(labels, count)?;
        py.detach(|| {
            self.inner
                .wave_factorial_observation(&ids, shape, labels.as_deref(), config)
                .and_then(|r| Ok(serde_json::to_string(&r)?))
        })
        .map_err(error)
    }

    #[pyo3(signature=(gradients, mode, learning_rate))]
    fn step_adaptation_sgd(
        &self,
        py: Python<'_>,
        gradients: &PyNativeCausalLmAdaptationGradients,
        mode: &str,
        learning_rate: &Bound<'_, PyAny>,
    ) -> PyResult<Self> {
        let mode = session::mode(mode)?;
        reject_bool(learning_rate)?;
        let learning_rate = learning_rate.extract::<f32>()?;
        py.detach(|| {
            self.inner
                .step_adaptation_sgd(&gradients.inner, mode, learning_rate)
        })
        .map(|inner| Self { inner })
        .map_err(error)
    }

    /// Same-origin equal-length directions on trainable geometry only. No model work.
    fn geometry_unit_pair_alignment(
        &self,
        py: Python<'_>,
        left: &PyNativeCausalLmAdaptationGradients,
        right: &PyNativeCausalLmAdaptationGradients,
    ) -> PyResult<Py<PyAny>> {
        let r = py
            .detach(|| {
                self.inner
                    .geometry_unit_pair_alignment(&left.inner, &right.inner)
            })
            .map_err(error)?;
        crate::json::json_to_py(py, &serde_json::to_value(r).map_err(error)?)
    }

    /// Average the two unit-gradient steps without amplifying the part left after cancellation.
    #[pyo3(signature=(left, right, *, member_l2))]
    fn step_geometry_unit_pair(
        &self,
        py: Python<'_>,
        left: &PyNativeCausalLmAdaptationGradients,
        right: &PyNativeCausalLmAdaptationGradients,
        member_l2: &Bound<'_, PyAny>,
    ) -> PyResult<(Self, Py<PyAny>)> {
        reject_bool(member_l2)?;
        let distance = member_l2.extract::<f64>()?;
        let (inner, r) = py
            .detach(|| {
                self.inner
                    .step_geometry_unit_pair(&left.inner, &right.inner, distance)
            })
            .map_err(error)?;
        Ok((
            Self { inner },
            crate::json::json_to_py(py, &serde_json::to_value(r).map_err(error)?)?,
        ))
    }

    /// Advance only geometry using a sealed gradient and a previously measured step length.
    fn step_geometry_sgd_at_distance(
        &self,
        py: Python<'_>,
        gradients: &PyNativeCausalLmAdaptationGradients,
        learning_rate: &Bound<'_, PyAny>,
        target_l2: &Bound<'_, PyAny>,
    ) -> PyResult<(Self, Py<PyAny>)> {
        reject_bool(learning_rate)?;
        reject_bool(target_l2)?;
        let rate = learning_rate.extract::<f32>()?;
        let distance = target_l2.extract::<f64>()?;
        let (inner, report) = py
            .detach(|| {
                self.inner
                    .step_geometry_sgd_at_distance(&gradients.inner, rate, distance)
            })
            .map_err(error)?;
        Ok((
            Self { inner },
            crate::json::json_to_py(py, &serde_json::to_value(report).map_err(error)?)?,
        ))
    }

    /// One Euclidean step budget across all selected parameters, before rounding.
    #[pyo3(signature=(gradients, *, mode, target_l2))]
    fn step_adaptation_gradient_at_distance(
        &self,
        py: Python<'_>,
        gradients: &PyNativeCausalLmAdaptationGradients,
        mode: &str,
        target_l2: &Bound<'_, PyAny>,
    ) -> PyResult<(Self, Py<PyAny>)> {
        let mode = session::mode(mode)?;
        reject_bool(target_l2)?;
        let target = target_l2.extract::<f64>()?;
        let (inner, receipt) = py
            .detach(|| {
                self.inner
                    .step_adaptation_gradient_at_distance(&gradients.inner, mode, target)
            })
            .map_err(error)?;
        Ok((
            Self { inner },
            crate::json::json_to_py(py, &serde_json::to_value(receipt).map_err(error)?)?,
        ))
    }

    /// Take a distance-matched step along the sealed gradient before parameter rounding.
    fn step_geometry_gradient_at_distance(
        &self,
        py: Python<'_>,
        gradients: &PyNativeCausalLmAdaptationGradients,
        target_l2: &Bound<'_, PyAny>,
    ) -> PyResult<(Self, Py<PyAny>)> {
        reject_bool(target_l2)?;
        let distance = target_l2.extract::<f64>()?;
        let (inner, report) = py
            .detach(|| {
                self.inner
                    .step_geometry_gradient_at_distance(&gradients.inner, distance)
            })
            .map_err(error)?;
        Ok((
            Self { inner },
            crate::json::json_to_py(py, &serde_json::to_value(report).map_err(error)?)?,
        ))
    }

    /// Apply one equal-vote mean of sealed geometry gradients from this snapshot.
    #[pyo3(signature=(gradients, learning_rate, *, target_l2=None))]
    fn step_geometry_cohort_sgd(
        &self,
        py: Python<'_>,
        gradients: &Bound<'_, PyAny>,
        learning_rate: &Bound<'_, PyAny>,
        target_l2: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<(Self, Py<PyAny>)> {
        let n = gradients.len()?;
        reject_bool(learning_rate)?;
        let rate = learning_rate.extract::<f32>()?;
        let target = target_l2
            .map(|v| {
                reject_bool(v)?;
                v.extract::<f64>()
            })
            .transpose()?;
        self.inner
            .validate_geometry_cohort(n, rate, target)
            .map_err(error)?;
        let owners = groups::members(gradients, n)?;
        let members: Vec<_> = owners.iter().map(|o| &o.get().inner).collect();
        let (inner, receipt) = py
            .detach(|| self.inner.step_geometry_cohort_sgd(&members, rate, target))
            .map_err(error)?;
        Ok((
            Self { inner },
            crate::json::json_to_py(py, &serde_json::to_value(receipt).map_err(error)?)?,
        ))
    }

    /// Fit residual second moments on the last row of each unlabeled training prompt.
    fn calibrate_prefix_residual_metric(
        &self,
        py: Python<'_>,
        prompts: &Bound<'_, PyAny>,
    ) -> PyResult<prefix_metric::PyPrefixResidualMetric> {
        self.calibrate_prefix_metric_impl(py, prompts)
    }

    #[pyo3(signature=(metric, gradients, rule, *, target_rms, max_parameter_l2))]
    fn step_prefix_residual_rms(
        &self,
        py: Python<'_>,
        metric: &prefix_metric::PyPrefixResidualMetric,
        gradients: &Bound<'_, PyAny>,
        rule: &str,
        target_rms: &Bound<'_, PyAny>,
        max_parameter_l2: &Bound<'_, PyAny>,
    ) -> PyResult<(Self, Py<PyAny>)> {
        self.step_prefix_metric_impl(py, metric, gradients, rule, target_rms, max_parameter_l2)
    }

    /// Normalize the f64 equal-vote mean before rounding the updated geometry to f32.
    fn step_geometry_cohort_gradient_at_distance(
        &self,
        py: Python<'_>,
        gradients: &Bound<'_, PyAny>,
        target_l2: &Bound<'_, PyAny>,
    ) -> PyResult<(Self, Py<PyAny>)> {
        let n = gradients.len()?;
        reject_bool(target_l2)?;
        let distance = target_l2.extract::<f64>()?;
        self.inner
            .validate_geometry_cohort_ray(n, distance)
            .map_err(error)?;
        let owners = groups::members(gradients, n)?;
        let members: Vec<_> = owners.iter().map(|o| &o.get().inner).collect();
        let (inner, receipt) = py
            .detach(|| {
                self.inner
                    .step_geometry_cohort_gradient_at_distance(&members, distance)
            })
            .map_err(error)?;
        Ok((
            Self { inner },
            crate::json::json_to_py(py, &serde_json::to_value(receipt).map_err(error)?)?,
        ))
    }

    /// Strict common descent on 2 to 8 groups of same-snapshot geometry-only objectives.
    #[pyo3(signature=(groups, learning_rate, *, target_l2=None))]
    fn step_common_geometry_sgd(
        &self,
        py: Python<'_>,
        groups: &Bound<'_, PyAny>,
        learning_rate: &Bound<'_, PyAny>,
        target_l2: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<(Self, Py<PyAny>)> {
        let n = groups.len()?;
        if !(2..=st_nn::causal_lm::MAX_COMMON_GEOMETRY_GROUPS).contains(&n) {
            return Err(error("expected 2 to 8 geometry groups"));
        }
        reject_bool(learning_rate)?;
        let rate = learning_rate.extract::<f32>()?;
        let target = target_l2
            .map(|v| {
                reject_bool(v)?;
                v.extract::<f64>()
            })
            .transpose()?;
        groups::apply(
            py,
            groups,
            n,
            None,
            |sizes| self.inner.validate_common_geometry(sizes, rate, target),
            |gs| self.inner.step_common_geometry_sgd(gs, rate, target),
        )
    }

    /// Preserve a safe geometry proposal, or repair its direction at the same length.
    #[pyo3(signature=(candidate, groups, *, min_cosine=1e-5))]
    fn guard_geometry_step(
        &self,
        py: Python<'_>,
        candidate: &Self,
        groups: &Bound<'_, PyAny>,
        min_cosine: f64,
    ) -> PyResult<(Self, Py<PyAny>)> {
        let n = groups.len()?;
        if !(1..=st_nn::causal_lm::MAX_GEOMETRY_COHORT_MEMBERS).contains(&n) {
            return Err(error("expected 1 to 256 geometry guard groups"));
        }
        groups::apply(
            py,
            groups,
            n,
            None,
            |sizes| {
                self.inner
                    .validate_geometry_step_guard(&candidate.inner, sizes, min_cosine)
            },
            |gs| {
                self.inner
                    .guard_geometry_step(&candidate.inner, gs, min_cosine)
            },
        )
    }

    /// Steer a safe anchor toward one primary objective while preserving each protected floor.
    #[pyo3(signature=(anchor, primary, protected, *, min_cosine=1e-5))]
    fn steer_geometry_step<'py>(
        &self,
        py: Python<'py>,
        anchor: &Self,
        primary: &Bound<'py, PyAny>,
        protected: &Bound<'py, PyAny>,
        min_cosine: f64,
    ) -> PyResult<(Self, Py<PyAny>)> {
        let n = protected.len()?;
        if !(1..st_nn::causal_lm::MAX_GEOMETRY_COHORT_MEMBERS).contains(&n) {
            return Err(error(
                "expected 1 to 255 protected geometry steering groups",
            ));
        }
        groups::apply(
            py,
            protected,
            n,
            Some(primary),
            |sizes| {
                self.inner
                    .validate_geometry_steering(&anchor.inner, sizes, min_cosine)
            },
            |gs| {
                self.inner
                    .steer_geometry_step(&anchor.inner, gs[0], &gs[1..], min_cosine)
            },
        )
    }

    /// Combine two sealed geometry-only gradients from this snapshot, without another forward.
    #[pyo3(signature=(left, right, learning_rate, *, policy="equal", target_l2=None))]
    fn step_paired_geometry_sgd(
        &self,
        py: Python<'_>,
        left: &PyNativeCausalLmAdaptationGradients,
        right: &PyNativeCausalLmAdaptationGradients,
        learning_rate: &Bound<'_, PyAny>,
        policy: &str,
        target_l2: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<(Self, Py<PyAny>)> {
        reject_bool(learning_rate)?;
        let rate = learning_rate.extract::<f32>()?;
        let distance = target_l2
            .map(|v| {
                reject_bool(v)?;
                v.extract::<f64>()
            })
            .transpose()?;
        let policy =
            serde_json::from_value(serde_json::Value::String(policy.into())).map_err(error)?;
        let (inner, receipt) = py
            .detach(|| {
                self.inner.step_paired_geometry_sgd(
                    &left.inner,
                    &right.inner,
                    rate,
                    policy,
                    distance,
                )
            })
            .map_err(error)?;
        Ok((
            Self { inner },
            crate::json::json_to_py(py, &serde_json::to_value(receipt).map_err(error)?)?,
        ))
    }

    /// Return (updated CE, updated competition, report); neither input model is mutated.
    #[pyo3(signature=(mixed_model, windows, shape, *, learning_rate, rivals, mix, labels=None, coverage_guard=None))]
    #[allow(clippy::too_many_arguments)]
    fn geometry_competition_pair_step(
        &self,
        py: Python<'_>,
        mixed_model: &Self,
        windows: &Bound<'_, PyAny>,
        shape: &Bound<'_, PyAny>,
        learning_rate: &Bound<'_, PyAny>,
        rivals: &Bound<'_, PyAny>,
        mix: &Bound<'_, PyAny>,
        labels: Option<&Bound<'_, PyAny>>,
        coverage_guard: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<(Self, Self, Py<PyAny>)> {
        reject_bool(learning_rate)?;
        let rate = learning_rate.extract::<f32>()?;
        let recipe = competition_recipe(rivals, mix)?;
        let strength = match coverage_guard {
            Some(value) => {
                reject_bool(value)?;
                value.extract::<f64>()?
            }
            None => 0.,
        };
        let pair = py
            .detach(|| {
                self.inner
                    .geometry_competition_pair(&mixed_model.inner, recipe, rate)?
                    .with_coverage_guard(strength)
            })
            .map_err(error)?;
        let shape = self::shape(shape)?;
        let count = pair.input_count(shape, labels.is_some()).map_err(error)?;
        let ids = tokens(windows, count)?;
        let labels = loss_labels(labels, count)?;
        let (ce, mixed, report) = py
            .detach(|| pair.step(&ids, shape, labels.as_deref()))
            .map_err(error)?;
        Ok((
            Self { inner: ce },
            Self { inner: mixed },
            crate::json::json_to_py(py, &serde_json::to_value(report).map_err(error)?)?,
        ))
    }

    /// Attach one native GPT-2 attention output adapter; no foreign computation.
    fn with_lora(
        &self,
        py: Python<'_>,
        layer: &Bound<'_, PyAny>,
        rank: &Bound<'_, PyAny>,
        alpha: &Bound<'_, PyAny>,
    ) -> PyResult<Self> {
        let layer = dimension(layer)?;
        let rank = dimension(rank)?;
        reject_bool(alpha)?;
        let alpha = alpha.extract::<f32>()?;
        py.detach(|| self.inner.with_lora(layer, rank, alpha))
            .map(|inner| Self { inner })
            .map_err(error)
    }

    #[getter]
    fn lora_artifact_id(&self) -> Option<&str> {
        self.inner.lora_artifact_id()
    }

    fn freeze_lora(&self, py: Python<'_>) -> PyResult<Self> {
        py.detach(|| self.inner.freeze_lora())
            .map(|inner| Self { inner })
            .map_err(error)
    }

    #[getter]
    fn frozen_lora_artifact_id(&self) -> Option<&str> {
        self.inner.frozen_lora_artifact_id()
    }

    fn frozen_lora_to_json(&self, py: Python<'_>) -> PyResult<String> {
        py.detach(|| self.inner.frozen_lora_to_json())
            .map_err(error)
    }

    fn with_single_geometry_at(
        &self,
        py: Python<'_>,
        path: &Bound<'_, PyString>,
    ) -> PyResult<Self> {
        let bytes = session_input::text_bytes(path, NativeCausalLm::MAX_GEOMETRY_SITE_BYTES)?;
        let path = std::str::from_utf8(bytes.as_bytes()).map_err(error)?;
        py.detach(|| self.inner.with_single_geometry_at(path))
            .map(|inner| Self { inner })
            .map_err(error)
    }

    /// Attach a causal prefix adapter with trainable gate, bias and retention.
    #[pyo3(signature = (path, options_json=None))]
    fn with_damped_prefix_transport(
        &self,
        py: Python<'_>,
        path: &Bound<'_, PyString>,
        options_json: Option<&Bound<'_, PyString>>,
    ) -> PyResult<Self> {
        self.attach_damped(py, path, options_json, false)
    }

    /// Weight transported history by the current hidden row's disk similarity to earlier rows.
    #[pyo3(signature = (path, options_json=None))]
    fn with_keyed_damped_prefix_transport(
        &self,
        py: Python<'_>,
        path: &Bound<'_, PyString>,
        options_json: Option<&Bound<'_, PyString>>,
    ) -> PyResult<Self> {
        self.attach_damped(py, path, options_json, true)
    }

    fn damped_prefix_transport_retention(&self, path: &Bound<'_, PyString>) -> PyResult<f64> {
        let path = session_input::text_bytes(path, NativeCausalLm::MAX_GEOMETRY_SITE_BYTES)?;
        self.inner
            .damped_prefix_transport_retention(std::str::from_utf8(path.as_bytes()).map_err(error)?)
            .map_err(error)
    }

    fn lora_to_json(&self, py: Python<'_>) -> PyResult<String> {
        py.detach(|| self.inner.lora_to_json()).map_err(error)
    }

    #[pyo3(signature=(payload, *, expected_id=None))]
    fn with_lora_json(
        &self,
        py: Python<'_>,
        payload: &Bound<'_, PyAny>,
        expected_id: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        let id = expected_id.map(session_input::pin).transpose()?;
        let bytes =
            session_input::payload_with_limit(payload, NativeCausalLm::MAX_LORA_ARTIFACT_BYTES)?;
        let raw = std::str::from_utf8(bytes.as_bytes()).map_err(error)?;
        py.detach(|| match id {
            Some(id) => self.inner.with_lora_json_pinned(raw, &id),
            None => self.inner.with_lora_json(raw),
        })
        .map(|inner| Self { inner })
        .map_err(error)
    }

    #[pyo3(signature=(windows, shape, *, labels=None))]
    fn lora_loss_gradients(
        &self,
        py: Python<'_>,
        windows: &Bound<'_, PyAny>,
        shape: &Bound<'_, PyAny>,
        labels: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<PyNativeCausalLmLoraGradients> {
        let shape = self::shape(shape)?;
        let count = self
            .inner
            .lora_labeled_input_count(shape, labels.is_some())
            .map_err(error)?;
        let windows = tokens(windows, count)?;
        let labels = loss_labels(labels, count)?;
        py.detach(|| {
            self.inner
                .lora_loss_gradients_with_labels(&windows, shape, labels.as_deref())
        })
        .map(|inner| PyNativeCausalLmLoraGradients { inner })
        .map_err(error)
    }

    fn step_lora_sgd(
        &self,
        py: Python<'_>,
        gradients: &PyNativeCausalLmLoraGradients,
        learning_rate: &Bound<'_, PyAny>,
    ) -> PyResult<Self> {
        reject_bool(learning_rate)?;
        let learning_rate = learning_rate.extract::<f32>()?;
        py.detach(|| self.inner.step_lora_sgd(&gradients.inner, learning_rate))
            .map(|inner| Self { inner })
            .map_err(error)
    }

    #[staticmethod]
    #[pyo3(signature=(variants, token_documents, context_length, *, microbatch_windows=None, labels=None))]
    fn evaluate_variants(
        py: Python<'_>,
        variants: &Bound<'_, PyAny>,
        token_documents: &Bound<'_, PyAny>,
        context_length: &Bound<'_, PyAny>,
        microbatch_windows: Option<&Bound<'_, PyAny>>,
        labels: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<evaluation::PyNativeCausalLmEvaluationComparison> {
        evaluation::compare(
            py,
            variants,
            token_documents,
            context_length,
            microbatch_windows,
            labels,
        )
    }

    #[pyo3(signature=(token_documents, context_length, *, variants, microbatch_windows=None, labels=None))]
    fn validate_answer_comparison_request(
        &self,
        py: Python<'_>,
        token_documents: &Bound<'_, PyAny>,
        context_length: &Bound<'_, PyAny>,
        variants: &Bound<'_, PyAny>,
        microbatch_windows: Option<&Bound<'_, PyAny>>,
        labels: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<()> {
        self.admit_answer_comparison_request(
            py,
            token_documents,
            context_length,
            variants,
            microbatch_windows,
            labels,
        )
        .map(drop)
    }

    #[pyo3(signature=(token_documents, context_length, *, variants, microbatch_windows=None, labels=None))]
    fn admit_answer_comparison_request(
        &self,
        py: Python<'_>,
        token_documents: &Bound<'_, PyAny>,
        context_length: &Bound<'_, PyAny>,
        variants: &Bound<'_, PyAny>,
        microbatch_windows: Option<&Bound<'_, PyAny>>,
        labels: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<String> {
        evaluation::admit_answer_comparison_request(
            self,
            py,
            token_documents,
            context_length,
            variants,
            microbatch_windows,
            labels,
        )
    }

    #[pyo3(signature=(token_documents, context_length, *, microbatch_windows=None, labels=None))]
    fn evaluate_documents(
        &self,
        py: Python<'_>,
        token_documents: &Bound<'_, PyAny>,
        context_length: &Bound<'_, PyAny>,
        microbatch_windows: Option<&Bound<'_, PyAny>>,
        labels: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<evaluation::PyNativeCausalLmEvaluation> {
        evaluation::evaluate(
            self,
            py,
            token_documents,
            context_length,
            microbatch_windows,
            labels,
        )
    }

    #[staticmethod]
    #[pyo3(signature=(variants, token_documents, context_length, *, microbatch_windows=None, labels=None))]
    fn evaluate_variants_by_answer(
        py: Python<'_>,
        variants: &Bound<'_, PyAny>,
        token_documents: &Bound<'_, PyAny>,
        context_length: &Bound<'_, PyAny>,
        microbatch_windows: Option<&Bound<'_, PyAny>>,
        labels: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<evaluation::PyNativeCausalLmAnswerComparison> {
        evaluation::compare_answers(
            py,
            variants,
            token_documents,
            context_length,
            microbatch_windows,
            labels,
        )
    }

    #[getter]
    fn readout_accumulator(&self) -> &'static str {
        self.inner.readout_accumulator().as_str()
    }

    fn with_readout_accumulator(&self, accumulator: &str) -> PyResult<Self> {
        let accumulator = accumulator
            .parse::<CausalLmReadoutAccumulator>()
            .map_err(error)?;
        Ok(Self {
            inner: self.inner.with_readout_accumulator(accumulator),
        })
    }

    #[getter]
    fn forward_readout_storage(&self) -> &'static str {
        self.inner.forward_readout_storage().as_str()
    }

    #[getter]
    fn readout_panel_bytes(&self) -> usize {
        self.inner.readout_panel_bytes()
    }

    #[getter]
    fn readout_panel_lane_kernel(&self) -> &'static str {
        self.inner.readout_panel_lane_kernel()
    }

    #[getter]
    fn prepared_readout_panel_bytes(&self) -> usize {
        self.inner.prepared_readout_panel_bytes()
    }

    /// Prepare the optional f32 vocabulary layout without warming training or changing this model.
    fn with_prepared_readout_panels(
        &self,
        py: Python<'_>,
        max_panel_bytes: &Bound<'_, PyAny>,
    ) -> PyResult<Self> {
        reject_bool(max_panel_bytes)?;
        let limit = max_panel_bytes.extract::<usize>()?;
        py.detach(|| self.inner.with_prepared_readout_panels(limit))
            .map(|inner| Self { inner })
            .map_err(error)
    }

    #[getter]
    fn host_attention_exp(&self) -> &'static str {
        self.inner.host_attention_exp()
    }

    #[getter]
    fn host_gelu_tanh(&self) -> &'static str {
        self.inner.host_gelu_tanh()
    }

    fn with_forward_readout_storage(&self, storage: &str) -> PyResult<Self> {
        Ok(Self {
            inner: self.inner.with_forward_readout_storage(
                storage.parse::<CausalLmForwardStorage>().map_err(error)?,
            ),
        })
    }

    #[getter]
    fn readout_forward_precision(&self) -> &'static str {
        self.inner
            .readout_accumulator()
            .forward_precision()
            .as_str()
    }

    #[getter]
    fn readout_backward_precision(&self) -> &'static str {
        self.inner
            .readout_accumulator()
            .backward_precision()
            .as_str()
    }

    #[staticmethod]
    #[pyo3(signature = (base, payload, expected_id, *, update, recorded_data_id, post_geometry_id))]
    fn from_training_checkpoint_at(
        py: Python<'_>,
        base: &Self,
        payload: &Bound<'_, PyAny>,
        expected_id: &Bound<'_, PyAny>,
        update: &Bound<'_, PyAny>,
        recorded_data_id: &str,
        post_geometry_id: &str,
    ) -> PyResult<Self> {
        reject_bool(update)?;
        let update = update.extract::<u64>()?;
        let pin = session_input::pin(expected_id)?;
        let payload = session_input::payload_with_limit(
            payload,
            st_nn::causal_lm::NativeCausalLmTrainer::MAX_PAYLOAD_BYTES,
        )?;
        let bytes = payload.as_bytes();
        py.detach(|| {
            NativeCausalLm::from_training_checkpoint_at(
                base.inner.clone(),
                bytes,
                &pin,
                update,
                recorded_data_id,
                post_geometry_id,
            )
        })
        .map(|inner| Self { inner })
        .map_err(error)
    }

    #[staticmethod]
    fn from_training_checkpoint(
        py: Python<'_>,
        base: &Self,
        payload: &Bound<'_, PyAny>,
        expected_id: &Bound<'_, PyAny>,
    ) -> PyResult<Self> {
        let pin = session_input::pin(expected_id)?;
        let payload = session_input::payload_with_limit(
            payload,
            st_nn::causal_lm::NativeCausalLmTrainer::MAX_PAYLOAD_BYTES,
        )?;
        let bytes = payload.as_bytes();
        py.detach(|| NativeCausalLm::from_training_checkpoint(base.inner.clone(), bytes, &pin))
            .map(|inner| Self { inner })
            .map_err(error)
    }

    #[staticmethod]
    #[pyo3(signature = (config_json, weights, *, max_parameter_elements=None, max_activation_elements=None, max_attention_pairs=None, max_logit_elements=None, max_training_checkpoint_elements=None))]
    fn from_gpt2(
        py: Python<'_>,
        config_json: &str,
        weights: &PySafeTensorArchive,
        max_parameter_elements: Option<&Bound<'_, PyAny>>,
        max_activation_elements: Option<&Bound<'_, PyAny>>,
        max_attention_pairs: Option<&Bound<'_, PyAny>>,
        max_logit_elements: Option<&Bound<'_, PyAny>>,
        max_training_checkpoint_elements: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        let limits = gpt2_import::model_limits(
            max_parameter_elements,
            max_activation_elements,
            max_attention_pairs,
            max_logit_elements,
            max_training_checkpoint_elements,
        )?;
        py.detach(|| NativeCausalLm::from_gpt2_json(config_json.as_bytes(), &weights.inner, limits))
            .map(|inner| Self { inner })
            .map_err(error)
    }

    /// Import a pinned GPT-2 file without retaining the entire archive. An untied
    /// config requires a separate lm_head.weight within the same parameter budget.
    #[staticmethod]
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (config_json, weights, *, expected_archive_id, progress=None, max_file_bytes=None, max_parameter_elements=None, max_activation_elements=None, max_attention_pairs=None, max_logit_elements=None, max_training_checkpoint_elements=None))]
    fn from_gpt2_file(
        py: Python<'_>,
        config_json: &Bound<'_, PyString>,
        weights: std::path::PathBuf,
        expected_archive_id: &Bound<'_, PyAny>,
        progress: Option<&Bound<'_, PyAny>>,
        max_file_bytes: Option<&Bound<'_, PyAny>>,
        max_parameter_elements: Option<&Bound<'_, PyAny>>,
        max_activation_elements: Option<&Bound<'_, PyAny>>,
        max_attention_pairs: Option<&Bound<'_, PyAny>>,
        max_logit_elements: Option<&Bound<'_, PyAny>>,
        max_training_checkpoint_elements: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        let limits = gpt2_import::model_limits(
            max_parameter_elements,
            max_activation_elements,
            max_attention_pairs,
            max_logit_elements,
            max_training_checkpoint_elements,
        )?;
        gpt2_import::load(
            py,
            config_json,
            weights,
            expected_archive_id,
            progress,
            max_file_bytes,
            limits,
        )
    }

    #[getter]
    fn execution_backend(&self) -> &'static str {
        "rust_f32_cpu_prepacked"
    }

    #[getter]
    fn base_model_identity(&self) -> &str {
        self.inner.base_model_identity()
    }

    #[getter]
    fn geometry_artifact_id(&self) -> Option<&str> {
        self.inner.geometry_artifact_id()
    }

    fn config_json(&self) -> PyResult<String> {
        serde_json::to_string(self.inner.config()).map_err(error)
    }

    fn geometry_artifact(&self) -> Option<PyGeometryAdapterArtifact> {
        self.inner
            .geometry_artifact()
            .cloned()
            .map(|inner| PyGeometryAdapterArtifact { inner })
    }

    #[pyo3(signature = (*, label_smoothing=None, repetition=None))]
    fn geometry_accumulator(
        &self,
        py: Python<'_>,
        label_smoothing: Option<&Bound<'_, PyAny>>,
        repetition: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<PyNativeCausalLmAccumulator> {
        let objective = loss_objective(label_smoothing, repetition)?;
        py.detach(|| self.inner.geometry_accumulator_with_objective(objective))
            .map(|inner| PyNativeCausalLmAccumulator { inner })
            .map_err(error)
    }

    #[pyo3(signature = (windows, shape, *, labels=None, label_smoothing=None, repetition=None))]
    fn geometry_loss_gradients(
        &self,
        py: Python<'_>,
        windows: &Bound<'_, PyAny>,
        shape: &Bound<'_, PyAny>,
        labels: Option<&Bound<'_, PyAny>>,
        label_smoothing: Option<&Bound<'_, PyAny>>,
        repetition: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<PyNativeCausalLmGradients> {
        let objective = loss_objective(label_smoothing, repetition)?;
        let shape = self::shape(shape)?;
        self.inner
            .validate_objective_shape(shape, objective)
            .map_err(error)?;
        let count = self
            .inner
            .geometry_objective_input_count(shape, labels.is_some())
            .map_err(error)?;
        let windows = tokens(windows, count)?;
        let labels = loss_labels(labels, count)?;
        py.detach(|| {
            self.inner.geometry_loss_gradients_with_objective(
                &windows,
                shape,
                labels.as_deref(),
                objective,
            )
        })
        .map(|inner| PyNativeCausalLmGradients { inner })
        .map_err(error)
    }

    fn step_geometry_sgd(
        &self,
        py: Python<'_>,
        gradients: &PyNativeCausalLmGradients,
        learning_rate: &Bound<'_, PyAny>,
    ) -> PyResult<Self> {
        reject_bool(learning_rate)?;
        let learning_rate = learning_rate.extract::<f32>()?;
        py.detach(|| {
            self.inner
                .step_geometry_sgd(&gradients.inner, learning_rate)
        })
        .map(|inner| Self { inner })
        .map_err(error)
    }

    #[pyo3(signature = (gradients, optimizer, learning_rate, *, weight_decay=None))]
    fn step_geometry_adamw(
        &self,
        py: Python<'_>,
        gradients: &PyNativeCausalLmGradients,
        optimizer: &PyNativeGeometryAdamW,
        learning_rate: &Bound<'_, PyAny>,
        weight_decay: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<(Self, PyNativeGeometryAdamW)> {
        let step = adamw_step(learning_rate, weight_decay)?;
        py.detach(|| {
            self.inner
                .step_geometry_adamw(&gradients.inner, &optimizer.inner, step)
        })
        .map(|(inner, optimizer)| (Self { inner }, PyNativeGeometryAdamW { inner: optimizer }))
        .map_err(error)
    }

    fn with_geometry(
        &self,
        py: Python<'_>,
        artifact: &PyGeometryAdapterArtifact,
    ) -> PyResult<Self> {
        py.detach(|| self.inner.with_geometry(artifact.inner.clone()))
            .map(|inner| Self { inner })
            .map_err(error)
    }

    #[pyo3(signature = (input_ids, shape, *, last_only=false))]
    fn forward(
        &self,
        py: Python<'_>,
        input_ids: &Bound<'_, PyAny>,
        shape: &Bound<'_, PyAny>,
        last_only: bool,
    ) -> PyResult<PyNdTensor> {
        let shape = self::shape(shape)?;
        let count = self.inner.input_count(shape, last_only).map_err(error)?;
        let ids = tokens(input_ids, count)?;
        py.detach(|| self.inner.forward(&ids, shape, last_only))
            .map(|inner| PyNdTensor { inner })
            .map_err(error)
    }

    fn next_token_ids(
        &self,
        py: Python<'_>,
        input_ids: &Bound<'_, PyAny>,
        shape: &Bound<'_, PyAny>,
    ) -> PyResult<Vec<usize>> {
        let shape = self::shape(shape)?;
        let count = self.inner.input_count(shape, true).map_err(error)?;
        let ids = tokens(input_ids, count)?;
        py.detach(|| self.inner.next_token_ids(&ids, shape))
            .map_err(error)
    }

    #[pyo3(signature=(prompt_ids,target_id,alternative_id,*,layer,site,basis="diagonal"))]
    fn projection_contrast_pullback(
        &self,
        py: Python<'_>,
        prompt_ids: &Bound<'_, PyAny>,
        target_id: &Bound<'_, PyAny>,
        alternative_id: &Bound<'_, PyAny>,
        layer: &Bound<'_, PyAny>,
        site: &str,
        basis: &str,
    ) -> PyResult<Py<PyAny>> {
        let (target, alt, spec) =
            projection_probe::spec(target_id, alternative_id, layer, site, basis)?;
        let steps = prompt_ids.len()?;
        self.inner
            .projection_probe_dimensions(steps, target, alt, spec, true)
            .map_err(error)?;
        let ids = tokens(prompt_ids, steps)?;
        let r = py
            .detach(|| {
                self.inner
                    .projection_contrast_pullback(&ids, target, alt, spec)
            })
            .map_err(error)?;
        projection_probe::report(py, r)
    }

    #[pyo3(signature=(prompt_ids,target_id,alternative_id,*,layer,site,bias_f32le,weight_f32le,basis="diagonal"))]
    fn projection_perturbed_contrast(
        &self,
        py: Python<'_>,
        prompt_ids: &Bound<'_, PyAny>,
        target_id: &Bound<'_, PyAny>,
        alternative_id: &Bound<'_, PyAny>,
        layer: &Bound<'_, PyAny>,
        site: &str,
        bias_f32le: &Bound<'_, PyBytes>,
        weight_f32le: &Bound<'_, PyBytes>,
        basis: &str,
    ) -> PyResult<Py<PyAny>> {
        let (target, alt, spec) =
            projection_probe::spec(target_id, alternative_id, layer, site, basis)?;
        let steps = prompt_ids.len()?;
        let (nb, nw) = self
            .inner
            .projection_probe_dimensions(steps, target, alt, spec, false)
            .map_err(error)?;
        let (b, w) = (bias_f32le.as_bytes(), weight_f32le.as_bytes());
        if (b.len(), w.len()) != (nb * 4, nw * 4) {
            return Err(error(
                "projection f32le buffer lengths differ from the admitted basis",
            ));
        }
        let (b, w) = (projection_probe::decode(b)?, projection_probe::decode(w)?);
        let ids = tokens(prompt_ids, steps)?;
        let r = py
            .detach(|| {
                self.inner
                    .projection_perturbed_contrast(&ids, target, alt, spec, &b, &w)
            })
            .map_err(error)?;
        crate::json::json_to_py(py, &serde_json::to_value(r).map_err(error)?)
    }

    /// Raw target vs. alternative logits on the prompt alone, not a forced two-way choice.
    fn next_token_contrast(
        &self,
        py: Python<'_>,
        prompt_ids: &Bound<'_, PyAny>,
        target_id: &Bound<'_, PyAny>,
        alternative_id: &Bound<'_, PyAny>,
    ) -> PyResult<Py<PyAny>> {
        let target_id = dimension(target_id)?;
        let alternative_id = dimension(alternative_id)?;
        let count = self
            .inner
            .next_token_contrast_input_count(prompt_ids.len()?, target_id, alternative_id)
            .map_err(error)?;
        let ids = tokens(prompt_ids, count)?;
        let scores = py
            .detach(|| {
                self.inner
                    .next_token_contrast(&ids, target_id, alternative_id)
            })
            .map_err(error)?;
        crate::json::json_to_py(py, &serde_json::to_value(scores).map_err(error)?)
    }

    /// Rank the target against all vocabulary IDs on one prompt without exporting the logit vector.
    fn next_token_score(
        &self,
        py: Python<'_>,
        prompt_ids: &Bound<'_, PyAny>,
        target_id: &Bound<'_, PyAny>,
    ) -> PyResult<Py<PyAny>> {
        let target = dimension(target_id)?;
        let count = self
            .inner
            .next_token_score_input_count(prompt_ids.len()?, target)
            .map_err(error)?;
        let ids = tokens(prompt_ids, count)?;
        let score = py
            .detach(|| self.inner.next_token_score(&ids, target))
            .map_err(error)?;
        target_score_dict(py, score)
    }

    #[pyo3(signature = (windows, shape, *, labels=None, label_smoothing=None, repetition=None))]
    fn next_token_loss(
        &self,
        py: Python<'_>,
        windows: &Bound<'_, PyAny>,
        shape: &Bound<'_, PyAny>,
        labels: Option<&Bound<'_, PyAny>>,
        label_smoothing: Option<&Bound<'_, PyAny>>,
        repetition: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<f32> {
        let objective = loss_objective(label_smoothing, repetition)?;
        let shape = self::shape(shape)?;
        self.inner
            .validate_objective_shape(shape, objective)
            .map_err(error)?;
        let count = self
            .inner
            .loss_objective_input_count(shape, labels.is_some())
            .map_err(error)?;
        let windows = tokens(windows, count)?;
        let labels = loss_labels(labels, count)?;
        py.detach(|| {
            self.inner
                .next_token_loss_with_objective(&windows, shape, labels.as_deref(), objective)
        })
        .map_err(error)
    }

    /// Restore a trained router and both AdamW moment pairs together.
    fn restore_query_adamw(
        &self,
        py: Python<'_>,
        payload: &Bound<'_, PyBytes>,
        expected_id: &Bound<'_, PyAny>,
    ) -> PyResult<query_geometry::PyQueryAdamW> {
        let pin = session_input::pin(expected_id)?;
        let bytes = payload.as_bytes();
        py.detach(|| self.inner.restore_query_adamw(bytes, &pin))
            .map(query_geometry::PyQueryAdamW)
            .map_err(error)
    }

    fn restore_query_blend(
        &self,
        py: Python<'_>,
        payload: &Bound<'_, PyBytes>,
        expected_id: &Bound<'_, PyAny>,
    ) -> PyResult<query_geometry::PyBlend> {
        let pin = session_input::pin(expected_id)?;
        let bytes = payload.as_bytes();
        py.detach(|| self.inner.restore_query_blend(bytes, &pin))
            .map(query_geometry::PyBlend)
            .map_err(error)
    }

    /// Restore gate and QKV weights on this base using a separately trusted digest.
    fn restore_query_geometry(
        &self,
        py: Python<'_>,
        payload: &Bound<'_, PyBytes>,
        expected_id: &Bound<'_, PyAny>,
    ) -> PyResult<query_geometry::PyGate> {
        let pin = session_input::pin(expected_id)?;
        let bytes = payload.as_bytes();
        py.detach(|| self.inner.restore_query_geometry(bytes, &pin))
            .map(query_geometry::PyGate)
            .map_err(error)
    }

    /// Trainable shared coordinates from token and position embeddings.
    #[pyo3(signature=(layer, dimension, parameters, raw_gain, *, curvature, radius))]
    fn metric_encoder(
        &self,
        layer: &Bound<'_, PyAny>,
        dimension: &Bound<'_, PyAny>,
        parameters: &Bound<'_, PyAny>,
        raw_gain: &Bound<'_, PyAny>,
        curvature: &Bound<'_, PyAny>,
        radius: &Bound<'_, PyAny>,
    ) -> PyResult<metric_encoder::PyEncoder> {
        metric_encoder::bind(
            &self.inner,
            layer,
            dimension,
            parameters,
            raw_gain,
            curvature,
            radius,
        )
    }

    /// Bind [heads,1+head_dim] innovation parameters to this model snapshot.
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (layer, parameters, *, curvature, radius, raw_gain, decay))]
    fn query_geometry(
        &self,
        layer: &Bound<'_, PyAny>,
        parameters: &Bound<'_, PyAny>,
        curvature: &Bound<'_, PyAny>,
        radius: &Bound<'_, PyAny>,
        raw_gain: &Bound<'_, PyAny>,
        decay: &Bound<'_, PyAny>,
    ) -> PyResult<query_geometry::PyGate> {
        query_geometry::bind(
            &self.inner,
            layer,
            parameters,
            [curvature, radius, raw_gain, decay],
            false,
        )
    }

    /// Bind [heads, 2] intercept and innovation-energy slope pairs.
    #[pyo3(signature = (layer, parameters, *, curvature, radius, raw_gain, decay))]
    fn query_energy(
        &self,
        layer: &Bound<'_, PyAny>,
        parameters: &Bound<'_, PyAny>,
        curvature: &Bound<'_, PyAny>,
        radius: &Bound<'_, PyAny>,
        raw_gain: &Bound<'_, PyAny>,
        decay: &Bound<'_, PyAny>,
    ) -> PyResult<query_geometry::PyGate> {
        query_geometry::bind(
            &self.inner,
            layer,
            parameters,
            [curvature, radius, raw_gain, decay],
            true,
        )
    }

    /// Start one routed sequence. Budget includes persistent router state.
    #[pyo3(signature = (layer, router, prompt_ids, *, max_cache_values=None))]
    fn router_prefill(
        &self,
        py: Python<'_>,
        layer: &Bound<'_, PyAny>,
        router: &PyMixture,
        prompt_ids: &Bound<'_, PyAny>,
        max_cache_values: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<PyRouterContext> {
        PyRouterContext::prefill(&self.inner, py, layer, router, prompt_ids, max_cache_values)
    }

    /// Read [B,V] or [B*T,V] flat logits without installing the route on the model.
    #[pyo3(signature = (layer, router, input_ids, *, last_only=true))]
    fn router_logits(
        &self,
        py: Python<'_>,
        layer: &Bound<'_, PyAny>,
        router: &PyMixture,
        input_ids: &Bound<'_, PyAny>,
        last_only: bool,
    ) -> PyResult<Vec<f32>> {
        let plan = self
            .inner
            .router(dimension(layer)?, &router.inner)
            .map_err(error)?;
        let ids = tokens(input_ids, plan.input_count(last_only).map_err(error)?)?;
        py.detach(|| plan.logits(&ids, last_only).map(|x| x.data().to_vec()))
            .map_err(error)
    }

    /// Return (mean CE, selected token count, router gradients) for [B,T+1] IDs.
    #[pyo3(signature = (layer, router, windows, *, labels=None))]
    fn router_loss_gradients(
        &self,
        py: Python<'_>,
        layer: &Bound<'_, PyAny>,
        router: &PyMixture,
        windows: &Bound<'_, PyAny>,
        labels: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<(f32, usize, PyGradients)> {
        let plan = self
            .inner
            .router(dimension(layer)?, &router.inner)
            .map_err(error)?;
        let count = plan.loss_input_count(labels.is_some()).map_err(error)?;
        let ids = tokens(windows, count)?;
        let labels = loss_labels(labels, count)?;
        let result = py
            .detach(|| plan.loss_gradients(&ids, labels.as_deref()))
            .map_err(error)?;
        Ok((
            result.loss,
            result.target_tokens,
            PyGradients {
                inner: result.gradients,
            },
        ))
    }
}

pub fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    qkv::register(module)?;
    wave_attention::register(module)?;
    qkv_session::register(module)?;
    module.add_function(wrap_pyfunction!(score_token_logits_f32le, module)?)?;
    decoding::register(module)?;
    module.add_class::<supervision::PyCausalTargetAlignment>()?;
    module.add_class::<supervision::PyCausalCompletion>()?;
    module.add_class::<PyNativeCausalLm>()?;
    module.add_class::<gpt2_import::PyGpt2ImportProgress>()?;
    module.add_class::<prefix_metric::PyPrefixResidualMetric>()?;
    module.add_class::<scalar_output::PyScalarOutput>()?;
    output_margin::register(module)?;
    conditional_projection::register(module)?;
    module.add_class::<PyNativeCausalLmAccumulator>()?;
    module.add_class::<PyNativeCausalLmGradients>()?;
    module.add_class::<PyNativeCausalLmLoraGradients>()?;
    evaluation::register(module)?;
    training::register(module)?;
    session::register(module)?;
    module.add_class::<line_session::PyLineSession>()?;
    generation::register(module)?;
    context::register(module)?;
    Ok(())
}
