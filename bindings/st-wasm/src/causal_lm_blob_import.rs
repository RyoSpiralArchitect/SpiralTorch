//! Optional import from an immutable native Blob, using bounded byte slices.
use super::*;
use serde::Serialize;
use st_nn::causal_lm::{CausalLmGpt2ImportPhase, CausalLmGpt2ImportProgress, CausalLmResult};
use std::cell::RefCell;
use std::ops::Range;
use std::rc::Rc;
use wasm_bindgen_futures::{future_to_promise, JsFuture};

const BLOB_FILE_BYTES: usize = 576 << 20;
const BLOB_PARAMETERS: usize = 128 << 20;
const BLOB_CHUNKED_CACHE_VALUES: usize = 8 << 20;
const BLOB_LIMITS: CausalLmLimits = CausalLmLimits {
    max_parameter_elements: BLOB_PARAMETERS,
    ..GPT2_LIMITS
};

#[wasm_bindgen(inline_js = r#"
const proto = globalThis.Blob?.prototype;
const apply = Reflect.apply;
const then = Promise.prototype.then;
const size = proto && Object.getOwnPropertyDescriptor(proto, 'size')?.get;
const slice = proto?.slice;
const arrayBuffer = proto?.arrayBuffer;
export function causalLmBlobSize(value, maximum) {
    if (!size || !slice || !arrayBuffer) throw new TypeError('native Blob support is required');
    const n = apply(size, value, []);
    if (!Number.isSafeInteger(n) || n < 8 || n > maximum) {
        throw new RangeError('GPT-2 Blob byte budget');
    }
    return n;
}
export function causalLmReadBlob(value, start, end) {
    return apply(arrayBuffer, apply(slice, value, [start, end]), []);
}
export function causalLmObserveCancellation(result) {
    // A progress-only consumer can cancel and free its handle without calling result().
    // Keep the original rejected Promise intact for callers that do await it.
    apply(then, result, [undefined, () => {}]);
}
"#)]
extern "C" {
    #[wasm_bindgen(catch, js_name = causalLmBlobSize)]
    fn blob_size(value: &JsValue, maximum: usize) -> Result<usize, JsValue>;

    #[wasm_bindgen(catch, js_name = causalLmReadBlob)]
    fn read_blob(value: &JsValue, start: usize, end: usize) -> Result<js_sys::Promise, JsValue>;

    #[wasm_bindgen(js_name = causalLmObserveCancellation)]
    fn observe_cancellation(result: &js_sys::Promise);
}

#[derive(Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
enum ImportStatus {
    Queued,
    Running,
    Cancelling,
    Cancelled,
    Failed,
    Ready,
}

#[derive(Serialize)]
struct ImportState {
    schema: &'static str,
    status: ImportStatus,
    #[serde(flatten)]
    progress: CausalLmGpt2ImportProgress,
}

fn ensure_not_cancelled(state: &RefCell<ImportState>) -> CausalLmResult<()> {
    if state.borrow().status == ImportStatus::Cancelling {
        return Err("GPT-2 Blob import cancelled".into());
    }
    Ok(())
}

async fn read_window(
    blob: JsValue,
    range: Range<usize>,
    state: Rc<RefCell<ImportState>>,
) -> CausalLmResult<Vec<u8>> {
    ensure_not_cancelled(&state)?;
    let promise =
        read_blob(&blob, range.start, range.end).map_err(|_| "cannot slice GPT-2 Blob")?;
    let buffer = JsFuture::from(promise)
        .await
        .map_err(|_| "cannot read GPT-2 Blob slice")?;
    ensure_not_cancelled(&state)?;
    let bytes = Uint8Array::new(&buffer);
    if bytes.length() as usize != range.len() {
        return Err("GPT-2 Blob slice returned a wrong byte count".into());
    }
    Ok(bytes.to_vec())
}

/// Owns one bounded import. The Promise resolves only after native validation
/// and assembly, never to a partial model.
#[wasm_bindgen]
pub struct CausalLmGpt2BlobImport {
    state: Rc<RefCell<ImportState>>,
    result: js_sys::Promise,
}

#[wasm_bindgen]
impl CausalLmGpt2BlobImport {
    #[wasm_bindgen(js_name = progressJson)]
    pub fn progress_json(&self) -> Result<String, JsValue> {
        serde_json::to_string(&*self.state.borrow()).map_err(js_error)
    }

    /// Request cooperative cancellation. Returns false if it was already
    /// requested or the job is terminal. This does not interrupt a pack in progress.
    pub fn cancel(&self) -> bool {
        let mut state = self.state.borrow_mut();
        if matches!(state.status, ImportStatus::Queued | ImportStatus::Running) {
            state.status = ImportStatus::Cancelling;
            drop(state);
            observe_cancellation(&self.result);
            true
        } else {
            false
        }
    }

    /// All calls return the same Promise and model handle.
    #[wasm_bindgen(unchecked_return_type = "Promise<NativeCausalLm>")]
    pub fn result(&self) -> js_sys::Promise {
        self.result.clone()
    }
}

#[wasm_bindgen]
impl NativeCausalLm {
    /// Import a GPT-2 safetensors Blob or File in slices, including a declared separate head.
    /// The original byte-array importer and ordinary prefill admission are unchanged.
    #[wasm_bindgen(js_name = fromGpt2Blob, unchecked_return_type = "Promise<NativeCausalLm>")]
    pub fn from_gpt2_blob(
        config: &JsString,
        #[wasm_bindgen(unchecked_param_type = "Blob")] weights: &JsValue,
    ) -> js_sys::Promise {
        match Self::start_gpt2_blob(config, weights) {
            Ok(job) => job.result(),
            Err(error) => js_sys::Promise::reject(&error),
        }
    }

    #[wasm_bindgen(js_name = startGpt2Blob)]
    pub fn start_gpt2_blob(
        config: &JsString,
        #[wasm_bindgen(unchecked_param_type = "Blob")] weights: &JsValue,
    ) -> Result<CausalLmGpt2BlobImport, JsValue> {
        let len = blob_size(weights, BLOB_FILE_BYTES)?;
        let config = bounded_json_string_from_js(config, 131_072, "GPT-2 config")?;
        let blob = weights.clone();
        let state = Rc::new(RefCell::new(ImportState {
            schema: "spiraltorch.gpt2_blob_import.v1",
            status: ImportStatus::Queued,
            progress: CausalLmGpt2ImportProgress {
                phase: CausalLmGpt2ImportPhase::Header,
                bytes_read: 0,
                total_bytes: len,
                tensors_prepared: 0,
                total_tensors: None,
            },
        }));
        let driver = Rc::clone(&state);
        let result = future_to_promise(async move {
            let loaded = Decoder::from_gpt2_stream_observed(
                config.as_bytes(),
                len,
                BLOB_LIMITS,
                WeightLoadLimits {
                    max_file_bytes: BLOB_FILE_BYTES,
                    max_header_bytes: 1 << 20,
                    max_tensors: 4096,
                    max_tensor_elements: BLOB_PARAMETERS,
                    ..Default::default()
                },
                |range| read_window(blob.clone(), range, Rc::clone(&driver)),
                |progress| {
                    ensure_not_cancelled(&driver)?;
                    let mut state = driver.borrow_mut();
                    state.status = ImportStatus::Running;
                    state.progress = progress;
                    Ok(())
                },
            )
            .await;
            let cancelled = driver.borrow().status == ImportStatus::Cancelling;
            if cancelled {
                driver.borrow_mut().status = ImportStatus::Cancelled;
                let error = js_sys::Error::new("GPT-2 Blob import cancelled");
                error.set_name("AbortError");
                return Err(error.into());
            }
            let model = match loaded {
                Ok(model) => model,
                Err(error) => {
                    driver.borrow_mut().status = ImportStatus::Failed;
                    return Err(js_error(error));
                }
            };
            driver.borrow_mut().status = ImportStatus::Ready;
            Ok(NativeCausalLm {
                model,
                max_chunked_cache_values: BLOB_CHUNKED_CACHE_VALUES,
            }
            .into())
        });
        Ok(CausalLmGpt2BlobImport { state, result })
    }
}
