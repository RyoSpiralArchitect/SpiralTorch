//! Thin clients of the same bounded study runner used by native and WASM.
use super::byte_decoder::{PyByteCorpusModelArtifact, PyByteDecoderCheckpoint};
use super::*;
use pyo3::types::{PyBytes, PyInt, PyString};
#[cfg(feature = "wgpu")]
use st_nn::resident::ByteCorpusStudySegment;
use st_nn::resident::{
    ByteCorpusStudy, ByteCorpusStudyCheckpoint, BYTE_CORPUS_CHECKPOINT_SELECTION_MAX_CANDIDATES,
    BYTE_CORPUS_STUDY_MAX_BYTES, BYTE_DECODER_GRAPH_DIAGNOSTIC_MAX_BYTES,
    BYTE_DECODER_GRAPH_DIAGNOSTIC_MAX_GRAPHS, BYTE_DECODER_GRAPH_DIAGNOSTIC_MAX_JSON_BYTES,
};
use std::sync::Arc;

mod boundary;
mod embedding_probe;
mod forward_diagnostic;
mod preparation;
use boundary::PyByteCorpusBoundaryObservation;
use embedding_probe::PyByteEmbeddingObservation;
use forward_diagnostic::PyByteCorpusForwardDiagnosticObservation;

fn value_error(error: impl std::fmt::Display) -> PyErr {
    PyValueError::new_err(error.to_string())
}

pub(super) fn json_input(value: &Bound<'_, PyAny>) -> PyResult<Vec<u8>> {
    bounded_input(
        value,
        BYTE_CORPUS_STUDY_MAX_BYTES,
        "study JSON exceeds 64 MiB",
    )
}

struct ForwardFiles {
    observation: Vec<u8>,
    outcome: Vec<u8>,
    capture: Vec<u8>,
}

fn forward_files(
    observation: &Bound<'_, PyAny>,
    outcome: &Bound<'_, PyAny>,
    capture: &Bound<'_, PyAny>,
) -> PyResult<ForwardFiles> {
    Ok(ForwardFiles {
        observation: bounded_input(observation, 1024, "receipt exceeds 1 KiB")?,
        outcome: json_input(outcome)?,
        capture: bounded_input(
            capture,
            ByteCorpusStudy::FORWARD_COMPARISON_MAX_JSON_BYTES,
            "capture exceeds 16 MiB",
        )?,
    })
}

fn bounded_input(
    value: &Bound<'_, PyAny>,
    limit: usize,
    message: &'static str,
) -> PyResult<Vec<u8>> {
    use std::borrow::Cow;
    let bytes = if let Ok(value) = value.cast::<PyBytes>() {
        Cow::Borrowed(value.as_bytes())
    } else if let Ok(value) = value.cast::<PyString>() {
        if value.len()? > limit {
            return Err(PyValueError::new_err(message));
        }
        // abi3-py38 cannot borrow every Python string. Preserve strict UTF-8,
        // including an error for lone surrogates, without lossy conversion.
        match value.to_cow()? {
            Cow::Borrowed(text) => Cow::Borrowed(text.as_bytes()),
            Cow::Owned(text) => Cow::Owned(text.into_bytes()),
        }
    } else {
        return Err(PyTypeError::new_err(
            "expected exact JSON str or bytes, not a decoded object",
        ));
    };
    if bytes.len() > limit {
        return Err(PyValueError::new_err(message));
    }
    Ok(bytes.into_owned())
}

fn index(value: &Bound<'_, PyAny>) -> PyResult<usize> {
    if value.is_instance_of::<PyBool>() {
        return Err(PyTypeError::new_err(
            "study indices must be integers, not bool",
        ));
    }
    value.extract()
}

fn diagnostic_index(value: &Bound<'_, PyAny>) -> PyResult<usize> {
    if value.is_instance_of::<PyBool>() || !value.is_instance_of::<PyInt>() {
        return Err(PyTypeError::new_err(
            "diagnostic indices and budgets must be Python integers, not bool or coerced values",
        ));
    }
    value.extract()
}

#[cfg(not(feature = "wgpu"))]
fn requires_wgpu<T>() -> PyResult<T> {
    Err(pyo3::exceptions::PyNotImplementedError::new_err(
        "study execution and measured preparation require the wgpu feature",
    ))
}

#[cfg(feature = "wgpu")]
fn on_gpu<T: Send>(
    py: Python<'_>,
    run: impl FnOnce(st_backend_wgpu::runtime::WgpuRuntime) -> PyResult<T> + Send,
) -> PyResult<T> {
    py.detach(move || {
        let (runtime, _) = st_backend_wgpu::runtime::ensure_default_runtime_blocking(
            "python.nn.byte_corpus_study",
        )
        .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
        run(runtime)
    })
}

#[pyclass(name = "ByteCorpusStudy", module = "spiraltorch.nn", frozen)]
pub(super) struct PyByteCorpusStudy {
    inner: Arc<ByteCorpusStudy>,
}

#[pymethods]
impl PyByteCorpusStudy {
    /// Preserve exact request bytes; no implicit JSON reconstruction or device.
    #[staticmethod]
    fn from_json(py: Python<'_>, payload: &Bound<'_, PyAny>) -> PyResult<Self> {
        let input = json_input(payload)?;
        py.detach(move || {
            Ok(Self {
                inner: Arc::new(ByteCorpusStudy::from_json(&input).map_err(value_error)?),
            })
        })
    }

    #[getter]
    fn total_updates(&self) -> usize {
        self.inner.total_updates()
    }

    #[getter]
    fn request_sha256(&self) -> &str {
        self.inner.request_sha256()
    }

    #[getter]
    fn design_schema(&self) -> &str {
        self.inner.design_schema()
    }

    #[getter]
    fn optimizer_recipe_json(&self) -> PyResult<String> {
        self.inner.optimizer_recipe_json().map_err(value_error)
    }

    #[getter]
    fn gradient_clip_recipe_json(&self) -> PyResult<String> {
        self.inner.gradient_clip_recipe_json().map_err(value_error)
    }

    fn checkpoint_size_bound(&self, py: Python<'_>) -> PyResult<usize> {
        py.detach(|| self.inner.checkpoint_size_bound().map_err(value_error))
    }

    fn checkpoint_from_json(
        &self,
        py: Python<'_>,
        payload: &Bound<'_, PyAny>,
    ) -> PyResult<PyByteCorpusStudyCheckpoint> {
        let input = json_input(payload)?;
        py.detach(|| {
            Ok(PyByteCorpusStudyCheckpoint {
                inner: Arc::new(
                    self.inner
                        .checkpoint_from_json(&input)
                        .map_err(value_error)?,
                ),
            })
        })
    }

    /// Host-only, same-cursor comparison of all cases. Returns counts and first
    /// differing locations, not weights or a replacement for raw JSON equality.
    fn compare_checkpoints(
        &self,
        py: Python<'_>,
        left: &PyByteCorpusStudyCheckpoint,
        right: &PyByteCorpusStudyCheckpoint,
    ) -> PyResult<String> {
        py.detach(|| {
            self.inner
                .compare_checkpoints(&left.inner, &right.inner)
                .map_err(value_error)
        })
    }

    /// Compare a restart boundary and both completed histories on the CPU.
    /// The copied prefix is not independent evidence of the saved model.
    fn compare_resume_checkpoints(
        &self,
        py: Python<'_>,
        saved: &PyByteCorpusStudyCheckpoint,
        full: &PyByteCorpusStudyCheckpoint,
        resumed: &PyByteCorpusStudyCheckpoint,
    ) -> PyResult<String> {
        py.detach(|| {
            self.inner
                .compare_resume_checkpoints(&saved.inner, &full.inner, &resumed.inner)
                .map_err(value_error)
        })
    }

    /// Raw staging bytes for a graph capture guaranteed to fit the comparison reader.
    /// Host-only; pass this value as max_bytes for the selected graph diagnostic.
    fn forward_comparison_capture_bytes(&self, py: Python<'_>, case_name: &str) -> PyResult<usize> {
        py.detach(|| {
            self.inner
                .forward_comparison_capture_bytes(case_name)
                .map_err(value_error)
        })
    }

    /// Compare archived pre-backward graph bindings to a same-cursor reference.
    /// Returns diagnostic JSON, without loading a GPU or running the study.
    #[pyo3(signature = (checkpoint, *, observation_json, expected_sha256, outcome_json, capture_json))]
    fn compare_forward_parameters(
        &self,
        py: Python<'_>,
        checkpoint: &PyByteCorpusStudyCheckpoint,
        observation_json: &Bound<'_, PyAny>,
        expected_sha256: &str,
        outcome_json: &Bound<'_, PyAny>,
        capture_json: &Bound<'_, PyAny>,
    ) -> PyResult<String> {
        let files = forward_files(observation_json, outcome_json, capture_json)?;
        py.detach(|| {
            self.inner
                .compare_forward_parameters(
                    &checkpoint.inner,
                    &files.observation,
                    expected_sha256,
                    &files.outcome,
                    &files.capture,
                )
                .map_err(value_error)
        })
    }

    /// Compare a pinned forward's reported CE to its saved logits and request targets.
    /// CPU only. No checkpoint, training, device access or pass/fail tolerance.
    #[pyo3(signature = (*, observation_json, expected_sha256, outcome_json, capture_json))]
    fn compare_forward_loss(
        &self,
        py: Python<'_>,
        observation_json: &Bound<'_, PyAny>,
        expected_sha256: &str,
        outcome_json: &Bound<'_, PyAny>,
        capture_json: &Bound<'_, PyAny>,
    ) -> PyResult<String> {
        let files = forward_files(observation_json, outcome_json, capture_json)?;
        py.detach(|| {
            self.inner
                .compare_forward_loss(
                    &files.observation,
                    expected_sha256,
                    &files.outcome,
                    &files.capture,
                )
                .map_err(value_error)
        })
    }

    /// CPU-only, all-case validation followed by an exact-name model handoff.
    /// Retain the study request/checkpoint for provenance and frozen-rate resume.
    /// Extraction does not promote the model or attest its training history.
    fn case_checkpoint(
        &self,
        py: Python<'_>,
        checkpoint: &PyByteCorpusStudyCheckpoint,
        case_name: &str,
    ) -> PyResult<PyByteDecoderCheckpoint> {
        py.detach(|| {
            self.inner
                .case_checkpoint(&checkpoint.inner, case_name)
                .map(PyByteDecoderCheckpoint::from)
                .map_err(value_error)
        })
    }

    #[pyo3(signature = (checkpoint, case_name, *, policy))]
    fn case_artifact(
        &self,
        py: Python<'_>,
        checkpoint: &PyByteCorpusStudyCheckpoint,
        case_name: &str,
        policy: &str,
    ) -> PyResult<PyByteCorpusModelArtifact> {
        let policy = serde_json::from_value(serde_json::Value::String(policy.to_owned()))
            .map_err(value_error)?;
        py.detach(|| {
            self.inner
                .case_artifact(&checkpoint.inner, case_name, policy)
                .map(PyByteCorpusModelArtifact::from)
                .map_err(value_error)
        })
    }

    /// Select an actual saved model on development CE, without a GPU or promotion.
    /// Returns the immutable artifact and Rust's weight-free decision JSON.
    #[pyo3(signature = (checkpoints, case_name, *, policy))]
    fn select_checkpoint(
        &self,
        py: Python<'_>,
        checkpoints: &Bound<'_, PyAny>,
        case_name: &str,
        policy: &str,
    ) -> PyResult<(PyByteCorpusModelArtifact, String)> {
        let policy = serde_json::from_value(serde_json::Value::String(policy.to_owned()))
            .map_err(value_error)?;
        let checkpoints: Vec<_> = checkpoints
            .try_iter()?
            // Bound extraction before allocating from an untrusted sequence
            // length; Rust owns rejection of the first excess candidate.
            .take(BYTE_CORPUS_CHECKPOINT_SELECTION_MAX_CANDIDATES + 1)
            .map(|item| {
                let item = item?;
                let checkpoint: PyRef<'_, PyByteCorpusStudyCheckpoint> = item.extract()?;
                Ok(checkpoint.inner.clone())
            })
            .collect::<PyResult<Vec<_>>>()?;
        py.detach(|| {
            let refs: Vec<_> = checkpoints.iter().map(Arc::as_ref).collect();
            let selected = self
                .inner
                .select_checkpoint(&refs, case_name, policy)
                .map_err(value_error)?;
            Ok((
                selected.artifact.into(),
                serde_json::to_string(&selected.report).map_err(value_error)?,
            ))
        })
    }

    fn validate_artifact(
        &self,
        py: Python<'_>,
        checkpoint: &PyByteCorpusStudyCheckpoint,
        artifact: &PyByteCorpusModelArtifact,
    ) -> PyResult<()> {
        py.detach(|| {
            self.inner
                .validate_artifact(&checkpoint.inner, artifact.as_inner())
                .map_err(value_error)
        })
    }

    /// CPU-only request, cursor, history and checkpoint ownership validation.
    #[pyo3(signature = (stop_after=None, *, resume=None))]
    fn validate_segment(
        &self,
        py: Python<'_>,
        stop_after: Option<&Bound<'_, PyAny>>,
        resume: Option<&PyByteCorpusStudyCheckpoint>,
    ) -> PyResult<()> {
        let stop = stop_after
            .map(index)
            .transpose()?
            .unwrap_or(self.inner.total_updates());
        py.detach(|| {
            self.inner
                .validate_segment(resume.map(|c| c.inner.as_ref()), stop)
                .map_err(value_error)
        })
    }

    /// Uninterrupted execution without checkpoint capture; returns Rust JSON.
    fn run_wgpu(&self, py: Python<'_>) -> PyResult<String> {
        #[cfg(feature = "wgpu")]
        {
            on_gpu(py, |runtime| {
                let report = pollster::block_on(self.inner.run_with_rejection_context(runtime))
                    .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
                serde_json::to_string(&report).map_err(value_error)
            })
        }
        #[cfg(not(feature = "wgpu"))]
        {
            let _ = py;
            requires_wgpu()
        }
    }

    /// Validate a selected forward in a fresh complete advance without a GPU.
    fn validate_retained_advance(
        &self,
        py: Python<'_>,
        case_name: &str,
        before_update: &Bound<'_, PyAny>,
    ) -> PyResult<()> {
        let update = diagnostic_index(before_update)?;
        py.detach(|| {
            self.inner
                .validate_retained_advance(case_name, update)
                .map_err(value_error)
        })
    }

    /// Retain the N-1 owner after submitting forward N, without a split run.
    /// Save run_outcome_json and checkpoint before calling read_boundary once.
    fn advance_wgpu_with_retained_boundary(
        &self,
        py: Python<'_>,
        case_name: &str,
        before_update: &Bound<'_, PyAny>,
    ) -> PyResult<PyByteCorpusBoundaryObservation> {
        let update = diagnostic_index(before_update)?;
        py.detach(|| {
            self.inner
                .validate_retained_advance(case_name, update)
                .map_err(value_error)
        })?;
        #[cfg(feature = "wgpu")]
        {
            on_gpu(py, |runtime| {
                let segment = pollster::block_on(
                    self.inner
                        .advance_with_retained_boundary(runtime, case_name, update),
                )
                .map_err(value_error)?;
                PyByteCorpusBoundaryObservation::from_observation(
                    segment.observation,
                    segment.checkpoint,
                )
            })
        }
        #[cfg(not(feature = "wgpu"))]
        {
            requires_wgpu()
        }
    }

    /// Diagnostic run in this process, not ordinary run/resume qualification.
    /// Save run_outcome_json before explicitly reading the retained boundary.
    /// Retention changes host work and resource lifetimes, not the optimizer.
    fn run_wgpu_with_retained_boundary(
        &self,
        py: Python<'_>,
        first_checkpoint: &PyByteCorpusStudyCheckpoint,
        case_name: &str,
    ) -> PyResult<PyByteCorpusBoundaryObservation> {
        py.detach(|| {
            self.inner
                .validate_retained_boundary_reference(&first_checkpoint.inner, case_name)
                .map_err(value_error)
        })?;
        #[cfg(feature = "wgpu")]
        {
            on_gpu(py, |runtime| {
                let observed = pollster::block_on(self.inner.run_with_retained_boundary(
                    runtime,
                    &first_checkpoint.inner,
                    case_name,
                ))
                .map_err(value_error)?;
                PyByteCorpusBoundaryObservation::from_observation(observed, None)
            })
        }
        #[cfg(not(feature = "wgpu"))]
        {
            requires_wgpu()
        }
    }

    /// Validate a unique input position in an unclipped SGD run without a GPU.
    fn embedding_update_selection_json(
        &self,
        py: Python<'_>,
        case_name: &str,
        update: &Bound<'_, PyAny>,
        token: &Bound<'_, PyAny>,
        feature: &Bound<'_, PyAny>,
    ) -> PyResult<String> {
        let probe = embedding_probe::select(&self.inner, py, case_name, update, token, feature)?;
        serde_json::to_string(probe.selection()).map_err(value_error)
    }

    /// Observe an uninterrupted study. Save run_outcome_json before reading bits.
    fn run_wgpu_with_embedding_probe(
        &self,
        py: Python<'_>,
        case_name: &str,
        update: &Bound<'_, PyAny>,
        token: &Bound<'_, PyAny>,
        feature: &Bound<'_, PyAny>,
    ) -> PyResult<PyByteEmbeddingObservation> {
        let probe = embedding_probe::select(&self.inner, py, case_name, update, token, feature)?;
        #[cfg(feature = "wgpu")]
        {
            on_gpu(py, |runtime| {
                let observed = pollster::block_on(probe.run(runtime)).map_err(value_error)?;
                PyByteEmbeddingObservation::from_observation(observed)
            })
        }
        #[cfg(not(feature = "wgpu"))]
        {
            let _ = probe;
            requires_wgpu()
        }
    }

    /// CPU-only selection and all-case resume validation; no runtime selection.
    #[pyo3(signature = (case_name, before_update, *, resume=None, max_bytes=None, residual_block=None))]
    fn validate_forward_diagnostic(
        &self,
        py: Python<'_>,
        case_name: &str,
        before_update: &Bound<'_, PyAny>,
        resume: Option<&PyByteCorpusStudyCheckpoint>,
        max_bytes: Option<&Bound<'_, PyAny>>,
        residual_block: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<()> {
        let before_update = diagnostic_index(before_update)?;
        let selection = forward_diagnostic::Selection::parse(residual_block, max_bytes)?;
        py.detach(|| {
            selection.validate(
                &self.inner,
                resume.map(|c| c.inner.as_ref()),
                case_name,
                before_update,
            )
        })
    }

    /// Copy graphs (default), or seven residual-edge buffers for one zero-based block.
    /// The residual payload is bounded to 1 MiB including the seven guard words.
    /// Save the outcome before consuming read_diagnostic_json(). No retries.
    #[pyo3(signature = (case_name, before_update, *, resume=None, max_bytes=None, residual_block=None))]
    fn run_wgpu_with_forward_diagnostic(
        &self,
        py: Python<'_>,
        case_name: &str,
        before_update: &Bound<'_, PyAny>,
        resume: Option<&PyByteCorpusStudyCheckpoint>,
        max_bytes: Option<&Bound<'_, PyAny>>,
        residual_block: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<PyByteCorpusForwardDiagnosticObservation> {
        let before_update = diagnostic_index(before_update)?;
        let selection = forward_diagnostic::Selection::parse(residual_block, max_bytes)?;
        let checkpoint = resume.map(|c| c.inner.as_ref());
        py.detach(|| selection.validate(&self.inner, checkpoint, case_name, before_update))?;
        #[cfg(feature = "wgpu")]
        {
            on_gpu(py, |runtime| {
                if let Some(block) = selection.residual_block {
                    let observation = pollster::block_on(self.inner.run_with_residual_diagnostic(
                        runtime,
                        checkpoint,
                        case_name,
                        before_update,
                        block,
                        selection.max_bytes,
                    ))
                    .map_err(value_error)?;
                    return PyByteCorpusForwardDiagnosticObservation::from_residual(observation);
                }
                let observation = pollster::block_on(self.inner.run_with_forward_diagnostic(
                    runtime,
                    checkpoint,
                    case_name,
                    before_update,
                    selection.max_bytes,
                ))
                .map_err(value_error)?;
                PyByteCorpusForwardDiagnosticObservation::from_observation(observation)
            })
        }
        #[cfg(not(feature = "wgpu"))]
        {
            requires_wgpu()
        }
    }

    /// Copy seven buffers after the selected update's normal receipt, before
    /// evaluation. No pre-backward diagnostic copy. Read the observation once.
    #[pyo3(signature = (case_name, update, *, block, resume=None, max_bytes=None))]
    fn run_wgpu_with_accepted_residual_diagnostic(
        &self,
        py: Python<'_>,
        case_name: &str,
        update: &Bound<'_, PyAny>,
        block: &Bound<'_, PyAny>,
        resume: Option<&PyByteCorpusStudyCheckpoint>,
        max_bytes: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<PyByteCorpusForwardDiagnosticObservation> {
        self.accepted_residual(py, case_name, update, block, resume, max_bytes, None)
    }

    /// Observe an advance, including its all-case checkpoint, in one invocation.
    /// Both update and stop_after are absolute accepted-update indices.
    #[pyo3(signature = (case_name, update, *, block, stop_after=None, resume=None, max_bytes=None))]
    #[allow(clippy::too_many_arguments)]
    fn advance_wgpu_with_accepted_residual_diagnostic(
        &self,
        py: Python<'_>,
        case_name: &str,
        update: &Bound<'_, PyAny>,
        block: &Bound<'_, PyAny>,
        stop_after: Option<&Bound<'_, PyAny>>,
        resume: Option<&PyByteCorpusStudyCheckpoint>,
        max_bytes: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<PyByteCorpusForwardDiagnosticObservation> {
        let stop = stop_after
            .map(diagnostic_index)
            .transpose()?
            .unwrap_or_else(|| self.inner.total_updates());
        self.accepted_residual(py, case_name, update, block, resume, max_bytes, Some(stop))
    }

    /// CPU-only validation of a two-phase feed-layer observation.
    #[pyo3(signature = (case_name, update, *, block, resume=None, max_bytes=None))]
    fn validate_feed_vjp_diagnostic(
        &self,
        py: Python<'_>,
        case_name: &str,
        update: &Bound<'_, PyAny>,
        block: &Bound<'_, PyAny>,
        resume: Option<&PyByteCorpusStudyCheckpoint>,
        max_bytes: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<()> {
        let (update, block, limit) = forward_diagnostic::feed_selection(update, block, max_bytes)?;
        let cp = resume.map(|c| c.inner.as_ref());
        py.detach(|| {
            self.inner
                .validate_feed_vjp_diagnostic(cp, case_name, update, block, limit)
                .map_err(value_error)
        })
    }

    /// Execute the study once, recording one selected layer before and after its actual VJP.
    #[pyo3(signature = (case_name, update, *, block, resume=None, max_bytes=None))]
    fn run_wgpu_with_feed_vjp_diagnostic(
        &self,
        py: Python<'_>,
        case_name: &str,
        update: &Bound<'_, PyAny>,
        block: &Bound<'_, PyAny>,
        resume: Option<&PyByteCorpusStudyCheckpoint>,
        max_bytes: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<PyByteCorpusForwardDiagnosticObservation> {
        let (update, block, limit) = forward_diagnostic::feed_selection(update, block, max_bytes)?;
        let cp = resume.map(|c| c.inner.as_ref());
        py.detach(|| {
            self.inner
                .validate_feed_vjp_diagnostic(cp, case_name, update, block, limit)
                .map_err(value_error)
        })?;
        #[cfg(feature = "wgpu")]
        {
            on_gpu(py, |runtime| {
                let out = pollster::block_on(
                    self.inner
                        .run_with_feed_vjp_diagnostic(runtime, cp, case_name, update, block, limit),
                )
                .map_err(value_error)?;
                PyByteCorpusForwardDiagnosticObservation::from_feed_vjp(out)
            })
        }
        #[cfg(not(feature = "wgpu"))]
        {
            requires_wgpu()
        }
    }

    /// Return staging bytes for one geometry VJP without opening a GPU.
    #[pyo3(signature = (case_name, update, *, resume=None, max_bytes=None))]
    fn validate_geometry_vjp_diagnostic(
        &self,
        py: Python<'_>,
        case_name: &str,
        update: &Bound<'_, PyAny>,
        resume: Option<&PyByteCorpusStudyCheckpoint>,
        max_bytes: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<usize> {
        let (update, limit) = forward_diagnostic::geometry_selection(update, max_bytes)?;
        let cp = resume.map(|c| c.inner.as_ref());
        py.detach(|| {
            self.inner
                .validate_geometry_vjp_diagnostic(cp, case_name, update, limit)
                .map_err(value_error)
        })
    }

    /// Observe one accepted geometry VJP before evaluation. Save the outcome before reading.
    #[pyo3(signature = (case_name, update, *, resume=None, max_bytes=None))]
    fn run_wgpu_with_geometry_vjp_diagnostic(
        &self,
        py: Python<'_>,
        case_name: &str,
        update: &Bound<'_, PyAny>,
        resume: Option<&PyByteCorpusStudyCheckpoint>,
        max_bytes: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<PyByteCorpusForwardDiagnosticObservation> {
        let (update, limit) = forward_diagnostic::geometry_selection(update, max_bytes)?;
        let cp = resume.map(|c| c.inner.as_ref());
        py.detach(|| {
            self.inner
                .validate_geometry_vjp_diagnostic(cp, case_name, update, limit)
                .map_err(value_error)
        })?;
        #[cfg(feature = "wgpu")]
        {
            on_gpu(py, |runtime| {
                let out = pollster::block_on(
                    self.inner
                        .run_with_geometry_vjp_diagnostic(runtime, cp, case_name, update, limit),
                )
                .map_err(value_error)?;
                PyByteCorpusForwardDiagnosticObservation::from_geometry_vjp(out)
            })
        }
        #[cfg(not(feature = "wgpu"))]
        {
            requires_wgpu()
        }
    }

    /// Advance every case atomically to one absolute accepted-update boundary.
    #[pyo3(signature = (stop_after=None, *, resume=None))]
    fn advance_wgpu(
        &self,
        py: Python<'_>,
        stop_after: Option<&Bound<'_, PyAny>>,
        resume: Option<&PyByteCorpusStudyCheckpoint>,
    ) -> PyResult<PyByteCorpusStudySegment> {
        let stop = stop_after
            .map(index)
            .transpose()?
            .unwrap_or(self.inner.total_updates());
        let checkpoint = resume.map(|c| c.inner.as_ref());
        #[cfg(feature = "wgpu")]
        {
            let prepared = py.detach(|| {
                self.inner
                    .prepare_advance(checkpoint, stop)
                    .map_err(value_error)
            })?;
            on_gpu(py, |runtime| {
                let segment = pollster::block_on(
                    self.inner
                        .advance_prepared(runtime, prepared.with_rejection_context()),
                )
                .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
                PyByteCorpusStudySegment::from_segment(segment)
            })
        }
        #[cfg(not(feature = "wgpu"))]
        {
            py.detach(|| {
                self.inner
                    .validate_segment(checkpoint, stop)
                    .map_err(value_error)
            })?;
            requires_wgpu()
        }
    }
}

#[derive(Clone)]
#[pyclass(
    name = "ByteCorpusStudyCheckpoint",
    module = "spiraltorch.nn",
    frozen,
    skip_from_py_object
)]
pub(super) struct PyByteCorpusStudyCheckpoint {
    inner: Arc<ByteCorpusStudyCheckpoint>,
}

#[pymethods]
impl PyByteCorpusStudyCheckpoint {
    #[getter]
    fn completed_updates(&self) -> usize {
        self.inner.completed_updates()
    }

    #[getter]
    fn request_sha256(&self) -> &str {
        self.inner.request_sha256()
    }

    fn to_json(&self, py: Python<'_>) -> PyResult<String> {
        py.detach(|| self.inner.to_json().map_err(value_error))
    }
}

#[pyclass(name = "ByteCorpusStudySegment", module = "spiraltorch.nn", frozen)]
pub(super) struct PyByteCorpusStudySegment {
    report_json: String,
    checkpoint: PyByteCorpusStudyCheckpoint,
}

impl PyByteCorpusStudySegment {
    #[cfg(feature = "wgpu")]
    fn from_segment(segment: ByteCorpusStudySegment) -> PyResult<Self> {
        Ok(Self {
            report_json: serde_json::to_string(&segment.report).map_err(value_error)?,
            checkpoint: PyByteCorpusStudyCheckpoint {
                inner: Arc::new(segment.checkpoint),
            },
        })
    }
}

#[pymethods]
impl PyByteCorpusStudySegment {
    #[getter]
    fn report_json(&self) -> &str {
        &self.report_json
    }

    #[getter]
    fn checkpoint(&self) -> PyByteCorpusStudyCheckpoint {
        self.checkpoint.clone()
    }
}

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PyByteCorpusStudy>()?;
    module.add_class::<PyByteCorpusStudyCheckpoint>()?;
    module.add_class::<PyByteCorpusStudySegment>()?;
    module.add_class::<PyByteCorpusBoundaryObservation>()?;
    module.add_class::<PyByteEmbeddingObservation>()?;
    module.add_class::<PyByteCorpusForwardDiagnosticObservation>()?;
    module.add("BYTE_CORPUS_STUDY_MAX_BYTES", BYTE_CORPUS_STUDY_MAX_BYTES)?;
    module.add(
        "BYTE_DECODER_GRAPH_DIAGNOSTIC_MAX_BYTES",
        BYTE_DECODER_GRAPH_DIAGNOSTIC_MAX_BYTES,
    )?;
    module.add(
        "BYTE_DECODER_GRAPH_DIAGNOSTIC_MAX_GRAPHS",
        BYTE_DECODER_GRAPH_DIAGNOSTIC_MAX_GRAPHS,
    )?;
    module.add(
        "BYTE_DECODER_GRAPH_DIAGNOSTIC_MAX_JSON_BYTES",
        BYTE_DECODER_GRAPH_DIAGNOSTIC_MAX_JSON_BYTES,
    )?;
    module.add(
        "BYTE_DECODER_RESIDUAL_EDGE_MAX_BYTES",
        st_nn::resident::BYTE_DECODER_RESIDUAL_EDGE_MAX_BYTES,
    )?;
    module.add(
        "BYTE_CORPUS_FEED_VJP_MAX_BYTES",
        st_nn::resident::BYTE_CORPUS_FEED_VJP_MAX_BYTES,
    )?;
    module.add(
        "BYTE_CORPUS_GEOMETRY_VJP_MAX_BYTES",
        st_nn::resident::BYTE_CORPUS_GEOMETRY_VJP_MAX_BYTES,
    )?;
    preparation::register(module)
}
