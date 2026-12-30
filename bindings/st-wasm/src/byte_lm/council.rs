//! Host-only bounded correction. No GPU device or mutable decoding state required.
use super::{ingress, js_error, text};
use crate::utils::js_u32;
use js_sys::{JsString, Number};
use st_nn::resident::{ByteCouncil, ByteCouncilConfig};
use wasm_bindgen::prelude::*;

#[wasm_bindgen(js_name = ByteCouncil)]
pub struct WasmByteCouncil {
    pub(super) inner: ByteCouncil,
}

fn build(config: ByteCouncilConfig) -> Result<WasmByteCouncil, JsValue> {
    Ok(WasmByteCouncil {
        inner: ByteCouncil::new(config).map_err(js_error)?,
    })
}

#[wasm_bindgen(js_class = ByteCouncil)]
impl WasmByteCouncil {
    #[wasm_bindgen(constructor)]
    pub fn new() -> Result<Self, JsValue> {
        build(ByteCouncilConfig::default())
    }

    /// All five flag names are required. No coercion of strings or numbers.
    #[wasm_bindgen(js_name = fromConfigJson)]
    pub fn from_config_json(input: JsString) -> Result<Self, JsValue> {
        let config = text(&input, 256, "byte council config")?;
        if !config.trim_start().starts_with('{') {
            return Err(js_error("expected a byte council configuration object"));
        }
        build(serde_json::from_str(&config).map_err(js_error)?)
    }

    #[wasm_bindgen(js_name = configJson)]
    pub fn config_json(&self) -> Result<String, JsValue> {
        serde_json::to_string(&self.inner.config()).map_err(js_error)
    }

    #[wasm_bindgen(getter)]
    pub fn observations(&self) -> f64 {
        // V1 explicitly caps the count at Number.MAX_SAFE_INTEGER.
        self.inner.observations() as f64
    }

    #[wasm_bindgen(js_name = toBytes)]
    pub fn to_bytes(&self) -> Result<Vec<u8>, JsValue> {
        self.inner.to_bytes().map_err(js_error)
    }

    #[wasm_bindgen(js_name = fromBytes)]
    pub fn from_bytes(
        #[wasm_bindgen(unchecked_param_type = "Uint8Array")] data: JsValue,
    ) -> Result<Self, JsValue> {
        let snapshot = ingress::bytes(&data, ByteCouncil::CHECKPOINT_BYTES)?;
        Ok(Self {
            inner: ByteCouncil::from_bytes(&snapshot).map_err(js_error)?,
        })
    }

    #[wasm_bindgen(js_name = predictJson)]
    pub fn predict_json(
        &self,
        #[wasm_bindgen(unchecked_param_type = "Uint8Array")] window: JsValue,
        #[wasm_bindgen(unchecked_param_type = "Float32Array")] logits: JsValue,
    ) -> Result<String, JsValue> {
        let window = ingress::bounded_bytes(&window, 1, ByteCouncil::MAX_WINDOW_BYTES)?;
        let result = self
            .inner
            .predict(&window, &ingress::logits(&logits)?)
            .map_err(js_error)?;
        serde_json::to_string(&result).map_err(js_error)
    }

    /// Apply one labelled correction. The returned metrics precede the update.
    #[wasm_bindgen(js_name = observeJson)]
    pub fn observe_json(
        &mut self,
        #[wasm_bindgen(unchecked_param_type = "Uint8Array")] window: JsValue,
        #[wasm_bindgen(unchecked_param_type = "Float32Array")] logits: JsValue,
        target: Number,
    ) -> Result<String, JsValue> {
        let target = u8::try_from(js_u32(target.as_ref(), "target")?)
            .map_err(|_| js_error("target must be one byte"))?;
        let window = ingress::bounded_bytes(&window, 1, ByteCouncil::MAX_WINDOW_BYTES)?;
        let logits = ingress::logits(&logits)?;
        let mut next = self.inner.clone();
        let metrics = next.observe(&window, &logits, target).map_err(js_error)?;
        let result = serde_json::to_string(&metrics).map_err(js_error)?;
        self.inner = next;
        Ok(result)
    }
}
