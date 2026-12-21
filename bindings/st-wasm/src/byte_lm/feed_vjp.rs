//! Host selection and an independently consumable readback of one actual feed VJP.
use super::*;
use crate::utils::js_u32;
use js_sys::Number;
use st_nn::resident::BYTE_CORPUS_FEED_VJP_MAX_BYTES;

#[wasm_bindgen(js_name = ByteCorpusFeedVjpSelection)]
pub struct WasmByteFeedVjpSelection {
    case_name: String,
    update: usize,
    block: usize,
    max_bytes: usize,
    start_after_update: usize,
    #[cfg(feature = "webgpu")]
    pending: Option<(Rc<ByteCorpusStudy>, Option<ByteCorpusStudyCheckpoint>)>,
}

#[wasm_bindgen(js_class = ByteCorpusStudy)]
impl WasmByteStudy {
    /// Select without a device. Optional resume JSON is parsed and bound by the original study.
    #[wasm_bindgen(js_name = selectFeedVjpDiagnostic)]
    pub fn select_feed_vjp_diagnostic(
        &self,
        case_name: JsString,
        update: Number,
        block: Number,
        max_bytes: Option<Number>,
        resume_json: Option<JsString>,
    ) -> Result<WasmByteFeedVjpSelection, JsValue> {
        let update = js_u32(update.as_ref(), "update")? as usize;
        let block = js_u32(block.as_ref(), "block")? as usize;
        let max_bytes = max_bytes
            .map(|n| js_u32(n.as_ref(), "max_bytes").map(|n| n as usize))
            .transpose()?
            .unwrap_or(BYTE_CORPUS_FEED_VJP_MAX_BYTES);
        let case_name = text(&case_name, BYTE_CORPUS_STUDY_MAX_BYTES, "case name")?;
        let resume = resume_json
            .as_ref()
            .map(|raw| {
                self.inner
                    .checkpoint_from_json(json(raw)?.as_bytes())
                    .map_err(js_error)
            })
            .transpose()?;
        self.inner
            .validate_feed_vjp_diagnostic(resume.as_ref(), &case_name, update, block, max_bytes)
            .map_err(js_error)?;
        Ok(WasmByteFeedVjpSelection {
            case_name,
            update,
            block,
            max_bytes,
            start_after_update: resume
                .as_ref()
                .map_or(0, ByteCorpusStudyCheckpoint::completed_updates),
            #[cfg(feature = "webgpu")]
            pending: Some((self.inner.clone(), resume)),
        })
    }
}

#[wasm_bindgen(js_class = ByteCorpusFeedVjpSelection)]
impl WasmByteFeedVjpSelection {
    #[wasm_bindgen(getter, js_name = caseName)]
    pub fn case_name(&self) -> String {
        self.case_name.clone()
    }
    #[wasm_bindgen(getter)]
    pub fn update(&self) -> usize {
        self.update
    }
    #[wasm_bindgen(getter)]
    pub fn block(&self) -> usize {
        self.block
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
pub use device::WasmByteFeedVjpObservation;

#[cfg(feature = "webgpu")]
mod device {
    use super::*;
    use crate::wgpu_resident::ensure_runtime;
    use js_sys::Promise;
    use st_nn::resident::ByteCorpusFeedVjpReadback;
    use wasm_bindgen_futures::future_to_promise;

    #[wasm_bindgen(js_class = ByteCorpusFeedVjpSelection)]
    impl WasmByteFeedVjpSelection {
        /// Start once, even if adapter acquisition fails. Freeing this handle does not cancel the future.
        #[wasm_bindgen(js_name = runWebGpu, unchecked_return_type = "Promise<ByteCorpusFeedVjpObservation>")]
        pub fn run_webgpu(&mut self) -> Result<Promise, JsValue> {
            let (study, resume) = self
                .pending
                .take()
                .ok_or_else(|| js_error("feed VJP selection already started"))?;
            let case = self.case_name.clone();
            let (update, block, max_bytes) = (self.update, self.block, self.max_bytes);
            Ok(future_to_promise(async move {
                let observation = study
                    .run_with_feed_vjp_diagnostic(
                        ensure_runtime().await?,
                        resume.as_ref(),
                        &case,
                        update,
                        block,
                        max_bytes,
                    )
                    .await
                    .map_err(js_error)?;
                Ok(WasmByteFeedVjpObservation {
                    outcome: observation.run_outcome,
                    diagnostic: observation.diagnostic,
                }
                .into())
            }))
        }
    }

    #[wasm_bindgen(js_name = ByteCorpusFeedVjpObservation)]
    pub struct WasmByteFeedVjpObservation {
        outcome: serde_json::Value,
        diagnostic: Option<ByteCorpusFeedVjpReadback>,
    }

    #[wasm_bindgen(js_class = ByteCorpusFeedVjpObservation)]
    impl WasmByteFeedVjpObservation {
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
            let trace = self
                .diagnostic
                .take()
                .ok_or_else(|| js_error("feed VJP diagnostic unavailable or already consumed"))?;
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
