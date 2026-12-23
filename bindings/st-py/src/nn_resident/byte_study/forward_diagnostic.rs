use super::*;
#[cfg(feature = "wgpu")]
use std::sync::Mutex;

pub(super) fn geometry_selection(
    update: &Bound<'_, PyAny>,
    max_bytes: Option<&Bound<'_, PyAny>>,
) -> PyResult<(usize, usize)> {
    Ok((
        diagnostic_index(update)?,
        max_bytes
            .map(diagnostic_index)
            .transpose()?
            .unwrap_or(st_nn::resident::BYTE_CORPUS_GEOMETRY_VJP_MAX_BYTES),
    ))
}

pub(super) fn feed_selection(
    update: &Bound<'_, PyAny>,
    block: &Bound<'_, PyAny>,
    max_bytes: Option<&Bound<'_, PyAny>>,
) -> PyResult<(usize, usize, usize)> {
    Ok((
        diagnostic_index(update)?,
        diagnostic_index(block)?,
        max_bytes
            .map(diagnostic_index)
            .transpose()?
            .unwrap_or(st_nn::resident::BYTE_CORPUS_FEED_VJP_MAX_BYTES),
    ))
}

pub(super) struct Selection {
    pub(super) residual_block: Option<usize>,
    pub(super) max_bytes: usize,
}

impl Selection {
    pub(super) fn parse(
        block: Option<&Bound<'_, PyAny>>,
        max_bytes: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        let residual_block = block.map(diagnostic_index).transpose()?;
        let default = if residual_block.is_some() {
            st_nn::resident::BYTE_DECODER_RESIDUAL_EDGE_MAX_BYTES
        } else {
            BYTE_DECODER_GRAPH_DIAGNOSTIC_MAX_BYTES
        };
        Ok(Self {
            residual_block,
            max_bytes: max_bytes
                .map(diagnostic_index)
                .transpose()?
                .unwrap_or(default),
        })
    }

    pub(super) fn validate(
        &self,
        study: &ByteCorpusStudy,
        resume: Option<&ByteCorpusStudyCheckpoint>,
        name: &str,
        step: usize,
    ) -> PyResult<()> {
        match self.residual_block {
            Some(block) => {
                study.validate_residual_diagnostic(resume, name, step, block, self.max_bytes)
            }
            None => study.validate_forward_diagnostic(resume, name, step, self.max_bytes),
        }
        .map_err(value_error)
    }
}

impl PyByteCorpusStudy {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn accepted_residual(
        &self,
        py: Python<'_>,
        case_name: &str,
        update: &Bound<'_, PyAny>,
        block: &Bound<'_, PyAny>,
        resume: Option<&PyByteCorpusStudyCheckpoint>,
        max_bytes: Option<&Bound<'_, PyAny>>,
        segment_stop: Option<usize>,
    ) -> PyResult<PyByteCorpusForwardDiagnosticObservation> {
        let update = diagnostic_index(update)?;
        let block = diagnostic_index(block)?;
        let limit = max_bytes
            .map(diagnostic_index)
            .transpose()?
            .unwrap_or(st_nn::resident::BYTE_DECODER_RESIDUAL_EDGE_MAX_BYTES);
        let checkpoint = resume.map(|c| c.inner.as_ref());
        let stop = segment_stop.unwrap_or_else(|| self.inner.total_updates());
        py.detach(|| {
            self.inner
                .validate_accepted_residual_segment(
                    checkpoint, stop, case_name, update, block, limit,
                )
                .map_err(value_error)
        })?;
        #[cfg(feature = "wgpu")]
        {
            on_gpu(py, |runtime| {
                if let Some(stop) = segment_stop {
                    let segment =
                        pollster::block_on(self.inner.advance_with_accepted_residual_diagnostic(
                            runtime, checkpoint, stop, case_name, update, block, limit,
                        ))
                        .map_err(value_error)?;
                    let mut observed = PyByteCorpusForwardDiagnosticObservation::from_residual(
                        segment.observation,
                    )?;
                    observed.checkpoint = segment
                        .checkpoint
                        .map(|c| PyByteCorpusStudyCheckpoint { inner: Arc::new(c) });
                    return Ok(observed);
                }
                let observation =
                    pollster::block_on(self.inner.run_with_accepted_residual_diagnostic(
                        runtime, checkpoint, case_name, update, block, limit,
                    ))
                    .map_err(value_error)?;
                PyByteCorpusForwardDiagnosticObservation::from_residual(observation)
            })
        }
        #[cfg(not(feature = "wgpu"))]
        {
            requires_wgpu()
        }
    }
}

#[cfg(feature = "wgpu")]
enum Readback {
    Graph(st_nn::resident::ByteDecoderGraphDiagnosticReadback),
    Residual(st_nn::resident::ByteDecoderResidualReadback),
    FeedVjp(st_nn::resident::ByteCorpusFeedVjpReadback),
    GeometryVjp(st_nn::resident::ByteCorpusGeometryVjpReadback),
}

/// Immutable observed outcome and a separately consumable diagnostic.
#[pyclass(
    name = "ByteCorpusForwardDiagnosticObservation",
    module = "spiraltorch.nn",
    frozen
)]
pub(super) struct PyByteCorpusForwardDiagnosticObservation {
    run_outcome_json: String,
    report_json: Option<String>,
    checkpoint: Option<PyByteCorpusStudyCheckpoint>,
    #[cfg(feature = "wgpu")]
    diagnostic: Mutex<Option<Readback>>,
}

impl PyByteCorpusForwardDiagnosticObservation {
    #[cfg(feature = "wgpu")]
    pub(super) fn from_geometry_vjp(
        observation: st_nn::resident::ByteCorpusForwardDiagnosticObservation<
            st_nn::resident::ByteCorpusGeometryVjpReadback,
        >,
    ) -> PyResult<Self> {
        Self::from_parts(
            observation.run_outcome,
            observation.diagnostic.map(Readback::GeometryVjp),
        )
    }

    #[cfg(feature = "wgpu")]
    pub(super) fn from_feed_vjp(
        observation: st_nn::resident::ByteCorpusForwardDiagnosticObservation<
            st_nn::resident::ByteCorpusFeedVjpReadback,
        >,
    ) -> PyResult<Self> {
        Self::from_parts(
            observation.run_outcome,
            observation.diagnostic.map(Readback::FeedVjp),
        )
    }

    #[cfg(feature = "wgpu")]
    pub(super) fn from_observation(
        observation: st_nn::resident::ByteCorpusForwardDiagnosticObservation,
    ) -> PyResult<Self> {
        Self::from_parts(
            observation.run_outcome,
            observation.diagnostic.map(Readback::Graph),
        )
    }

    #[cfg(feature = "wgpu")]
    pub(super) fn from_residual(
        observation: st_nn::resident::ByteCorpusForwardDiagnosticObservation<
            st_nn::resident::ByteDecoderResidualReadback,
        >,
    ) -> PyResult<Self> {
        Self::from_parts(
            observation.run_outcome,
            observation.diagnostic.map(Readback::Residual),
        )
    }

    #[cfg(feature = "wgpu")]
    fn from_parts(outcome: serde_json::Value, diagnostic: Option<Readback>) -> PyResult<Self> {
        Ok(Self {
            report_json: outcome
                .get("report")
                .map(serde_json::to_string)
                .transpose()
                .map_err(value_error)?,
            run_outcome_json: serde_json::to_string(&outcome).map_err(value_error)?,
            checkpoint: None,
            diagnostic: Mutex::new(diagnostic),
        })
    }
}

#[pymethods]
impl PyByteCorpusForwardDiagnosticObservation {
    /// Original instrumented run outcome, unchanged by diagnostic read errors.
    #[getter]
    fn run_outcome_json(&self) -> &str {
        &self.run_outcome_json
    }

    /// Completed report serialized by Rust, or None for a failed observed run.
    #[getter]
    fn report_json(&self) -> Option<&str> {
        self.report_json.as_deref()
    }

    /// Only an observed, successfully completed advance returns a checkpoint.
    #[getter]
    fn checkpoint(&self) -> Option<PyByteCorpusStudyCheckpoint> {
        self.checkpoint.clone()
    }

    /// Consume once, including on map or encoding failure. Save the outcome first.
    /// Rust emits raw u32 bits; byte budgets bound captured data, not peak memory.
    fn read_diagnostic_json(&self, py: Python<'_>) -> PyResult<String> {
        #[cfg(feature = "wgpu")]
        {
            py.detach(|| {
                let readback = {
                    self.diagnostic
                        .lock()
                        .map_err(|_| PyRuntimeError::new_err("diagnostic lock poisoned"))?
                        .take()
                        .ok_or_else(|| {
                            PyRuntimeError::new_err("diagnostic unavailable or already consumed")
                        })?
                };
                match readback {
                    Readback::Graph(g) => g.read().and_then(|diagnostic| diagnostic.to_json()),
                    Readback::Residual(r) => r.read_json(),
                    Readback::FeedVjp(r) => r.read_json(),
                    Readback::GeometryVjp(r) => r.read_json(),
                }
                .map_err(|e| PyRuntimeError::new_err(e.to_string()))
            })
        }
        #[cfg(not(feature = "wgpu"))]
        {
            let _ = py;
            requires_wgpu()
        }
    }
}
