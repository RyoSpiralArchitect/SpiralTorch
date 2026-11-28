use super::*;
use st_nn::causal_lm::NativeCausalLmKeyedReadout as CoreReadout;

#[wasm_bindgen]
pub struct NativeCausalLmKeyedReadout(CoreReadout);

fn gain_value(v: &JsValue) -> Result<f32, JsValue> {
    v.as_f64()
        .map(|n| n as f32)
        .filter(|n| n.is_finite())
        .ok_or_else(|| js_error("gain must be a finite f32 number"))
}

#[wasm_bindgen]
impl NativeCausalLm {
    #[wasm_bindgen(js_name=prepareKeyedReadout)]
    pub fn prepare_keyed_readout(
        &self,
        path: &JsString,
        prompt: &Uint32Array,
        #[wasm_bindgen(unchecked_param_type = "number")] max_cache_values: &JsValue,
    ) -> Result<NativeCausalLmKeyedReadout, JsValue> {
        let cap = cache_value_limit(max_cache_values)?;
        let n = id_count(prompt, WINDOW_IDS)?;
        // Site conversion can grow WASM memory. First own the bounded JS values.
        if n > cap {
            return Err(js_error("prompt exceeds keyed readout budget"));
        }
        let snapshot = id_snapshot(prompt, n)?;
        let path = geometry_site(path)?;
        self.model
            .keyed_readout_input_count(&path, n, cap)
            .map_err(js_error)?;
        let ids = snapshot
            .to_vec()
            .into_iter()
            .map(|v| v as usize)
            .collect::<Vec<_>>();
        self.model
            .prepare_keyed_readout(&path, &ids, cap)
            .map(NativeCausalLmKeyedReadout)
            .map_err(js_error)
    }
}

#[wasm_bindgen]
impl NativeCausalLmKeyedReadout {
    #[wasm_bindgen(getter)]
    pub fn width(&self) -> usize {
        self.0.width()
    }
    #[wasm_bindgen(getter,js_name=tokenCount)]
    pub fn token_count(&self) -> usize {
        self.0.token_count()
    }
    #[wasm_bindgen(getter,js_name=cacheValues)]
    pub fn cache_values(&self) -> usize {
        self.0.cache_values()
    }
    #[wasm_bindgen(js_name=withSuffix)]
    pub fn with_suffix(&self, suffix: &Uint32Array) -> Result<Self, JsValue> {
        let n = id_count(suffix, WINDOW_IDS)?;
        let owned = id_snapshot(suffix, n)?;
        self.0.suffix_input_count(n).map_err(js_error)?;
        let ids = owned
            .to_vec()
            .into_iter()
            .map(|v| v as usize)
            .collect::<Vec<_>>();
        self.0.with_suffix(&ids).map(Self).map_err(js_error)
    }
    pub fn logits(
        &self,
        cue: &Float32Array,
        #[wasm_bindgen(unchecked_param_type = "number")] gain: &JsValue,
    ) -> Result<Vec<f32>, JsValue> {
        let g = gain_value(gain)?;
        let q = cue_snapshot(cue, self.0.width())?.to_vec();
        self.0.logits(&q, g).map_err(js_error)
    }
    #[wasm_bindgen(js_name=tokenNllGradientJson)]
    pub fn token_nll_gradient_json(
        &self,
        cue: &Float32Array,
        #[wasm_bindgen(unchecked_param_type = "number")] target_id: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "number")] gain: &JsValue,
    ) -> Result<String, JsValue> {
        let g = gain_value(gain)?;
        let id = js_u32(target_id, "target ID")? as usize;
        let q = cue_snapshot(cue, self.0.width())?.to_vec();
        let report = self.0.token_nll_gradient(&q, id, g).map_err(js_error)?;
        serde_json::to_string(&report).map_err(js_error)
    }
}
