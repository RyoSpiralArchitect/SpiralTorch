//! Host selection and an independently consumable readback of one actual geometry VJP.
use super::*;
use crate::utils::js_u32;
use js_sys::Number;
use st_nn::resident::BYTE_CORPUS_GEOMETRY_VJP_MAX_BYTES;

#[wasm_bindgen(js_name = ByteCorpusGeometryVjpSelection)]
pub struct WasmByteGeometryVjpSelection {
    case_name: String,
    update: usize,
    capture_bytes: usize,
    max_bytes: usize,
    start_after_update: usize,
    #[cfg(feature = "webgpu")]
    pending: Option<(Rc<ByteCorpusStudy>, Option<ByteCorpusStudyCheckpoint>)>,
}

#[wasm_bindgen(js_class = ByteCorpusStudy)]
impl WasmByteStudy {
    /// Select without a device. Optional resume JSON is parsed and bound by the original study.
    #[wasm_bindgen(js_name = selectGeometryVjpDiagnostic)]
    pub fn select_geometry_vjp_diagnostic(
        &self,
        case_name: JsString,
        update: Number,
        max_bytes: Option<Number>,
        resume_json: Option<JsString>,
    ) -> Result<WasmByteGeometryVjpSelection, JsValue> {
        let update = js_u32(update.as_ref(), "update")? as usize;
        let max_bytes = max_bytes
            .map(|n| js_u32(n.as_ref(), "max_bytes").map(|n| n as usize))
            .transpose()?
            .unwrap_or(BYTE_CORPUS_GEOMETRY_VJP_MAX_BYTES);
        let case_name = text(&case_name, BYTE_CORPUS_STUDY_MAX_BYTES, "case name")?;
        let resume = resume_json
            .as_ref()
            .map(|raw| {
                self.inner
                    .checkpoint_from_json(json(raw)?.as_bytes())
                    .map_err(js_error)
            })
            .transpose()?;
        let capture_bytes = self
            .inner
            .validate_geometry_vjp_diagnostic(resume.as_ref(), &case_name, update, max_bytes)
            .map_err(js_error)?;
        Ok(WasmByteGeometryVjpSelection {
            case_name,
            update,
            capture_bytes,
            max_bytes,
            start_after_update: resume
                .as_ref()
                .map_or(0, ByteCorpusStudyCheckpoint::completed_updates),
            #[cfg(feature = "webgpu")]
            pending: Some((self.inner.clone(), resume)),
        })
    }
}

#[wasm_bindgen(js_class = ByteCorpusGeometryVjpSelection)]
impl WasmByteGeometryVjpSelection {
    #[wasm_bindgen(getter, js_name = caseName)]
    pub fn case_name(&self) -> String {
        self.case_name.clone()
    }
    #[wasm_bindgen(getter)]
    pub fn update(&self) -> usize {
        self.update
    }
    /// Logical staging cost including one validity word per site.
    #[wasm_bindgen(getter, js_name = captureBytes)]
    pub fn capture_bytes(&self) -> usize {
        self.capture_bytes
    }
    #[wasm_bindgen(getter, js_name = maxBytes)]
    pub fn max_bytes(&self) -> usize {
        self.max_bytes
    }
    #[wasm_bindgen(getter, js_name = startAfterUpdate)]
    pub fn start_after_update(&self) -> usize {
        self.start_after_update
    }
}

#[cfg(feature = "webgpu")]
pub use device::WasmByteGeometryVjpObservation;

#[cfg(feature = "webgpu")]
mod device {
    use super::*;
    use crate::wgpu_resident::ensure_runtime;
    use js_sys::Promise;
    use st_nn::resident::ByteCorpusGeometryVjpReadback;
    use wasm_bindgen_futures::future_to_promise;

    #[wasm_bindgen(js_class = ByteCorpusGeometryVjpSelection)]
    impl WasmByteGeometryVjpSelection {
        /// Start once, even if adapter acquisition fails. Freeing this handle does not cancel the future.
        #[wasm_bindgen(js_name = runWebGpu, unchecked_return_type = "Promise<ByteCorpusGeometryVjpObservation>")]
        pub fn run_webgpu(&mut self) -> Result<Promise, JsValue> {
            let (study, resume) = self
                .pending
                .take()
                .ok_or_else(|| js_error("geometry VJP selection already started"))?;
            let case = self.case_name.clone();
            let (update, max_bytes) = (self.update, self.max_bytes);
            Ok(future_to_promise(async move {
                let observation = study
                    .run_with_geometry_vjp_diagnostic(
                        ensure_runtime().await?,
                        resume.as_ref(),
                        &case,
                        update,
                        max_bytes,
                    )
                    .await
                    .map_err(js_error)?;
                Ok(WasmByteGeometryVjpObservation {
                    outcome: observation.run_outcome,
                    diagnostic: observation.diagnostic,
                }
                .into())
            }))
        }
    }

    #[wasm_bindgen(js_name = ByteCorpusGeometryVjpObservation)]
    pub struct WasmByteGeometryVjpObservation {
        outcome: serde_json::Value,
        diagnostic: Option<ByteCorpusGeometryVjpReadback>,
    }

    #[wasm_bindgen(js_class = ByteCorpusGeometryVjpObservation)]
    impl WasmByteGeometryVjpObservation {
        /// Save the original run outcome before trying to map the diagnostic.
        #[wasm_bindgen(getter, js_name = runOutcomeJson)]
        pub fn run_outcome_json(&self) -> Result<String, JsValue> {
            serde_json::to_string(&self.outcome).map_err(js_error)
        }

        #[wasm_bindgen(getter, js_name = reportJson)]
        pub fn report_json(&self) -> Result<Option<String>, JsValue> {
            self.outcome
                .get("report")
                .map(serde_json::to_string)
                .transpose()
                .map_err(js_error)
        }

        /// Take before polling: overlapping reads and map errors cannot trigger another attempt.
        #[wasm_bindgen(js_name = readDiagnosticJson, unchecked_return_type = "Promise<string>")]
        pub fn read_diagnostic_json(&mut self) -> Result<Promise, JsValue> {
            let trace = self.diagnostic.take().ok_or_else(|| {
                js_error("geometry VJP diagnostic unavailable or already consumed")
            })?;
            Ok(future_to_promise(async move {
                trace
                    .read_json_async()
                    .await
                    .map(JsValue::from)
                    .map_err(js_error)
            }))
        }
    }
}
