use super::*;
use st_nn::causal_lm::span_command::{NativeCausalLmSpanCommandGate as Gate, SpanCommandMode};

#[wasm_bindgen]
pub struct NativeCausalLmSpanCommandGate(Gate);

#[wasm_bindgen]
impl NativeCausalLmSpanCommandGate {
    #[wasm_bindgen(js_name=fit)]
    pub fn fit(
        model: &NativeCausalLm,
        copy: &Uint32Array,
        delegate: &Uint32Array,
    ) -> Result<Self, JsValue> {
        let n = id_count(copy, Gate::MAX_PER_CLASS)?;
        let k = id_count(delegate, Gate::MAX_PER_CLASS)?;
        let both = snapshot_ids(super::super::menu_snapshot(copy, n, delegate, k)?);
        let (a, b) = both.split_at(n);
        Gate::fit(&model.model, a, b).map(Self).map_err(js_error)
    }
    #[wasm_bindgen(js_name=fromJson)]
    pub fn from_json(
        model: &NativeCausalLm,
        raw: &JsString,
        pin: &JsString,
    ) -> Result<Self, JsValue> {
        let pin = bounded_json_string_from_js(pin, 71, "command gate identity")?;
        let raw =
            bounded_json_string_from_js(raw, Gate::MAX_JSON_BYTES as u64, "command gate recipe")?;
        Gate::from_json(&model.model, raw.as_bytes(), &pin)
            .map(Self)
            .map_err(js_error)
    }
    #[wasm_bindgen(js_name=toJson)]
    pub fn to_json(&self) -> Result<String, JsValue> {
        self.0.to_json().map_err(js_error)
    }
    #[wasm_bindgen(getter,js_name=gateId)]
    pub fn gate_id(&self) -> String {
        self.0.gate_id().to_owned()
    }
    #[wasm_bindgen(js_name=queryGenerator)]
    pub fn query_generator(
        &self,
        head: &NativeCausalLmBoundRoleArtifact,
        prefix: &NativeCausalLmBoundRolePrefix,
        suffix: &Uint32Array,
        policy: &JsString,
        horizon: &JsValue,
        mode: &JsString,
    ) -> Result<NativeCausalLmSpanQueryGenerator, JsValue> {
        let n = id_count(suffix, WINDOW_IDS)?;
        let suffix = id_snapshot(suffix, n)?;
        let p =
            small_json::<st_nn::causal_lm::CausalLmSpanQueryPolicy>(policy, "span query policy")?;
        let h = js_u32(horizon, "generation horizon")? as usize;
        let mode = SpanCommandMode::parse(&bounded_json_string_from_js(mode, 16, "command mode")?)
            .map_err(js_error)?;
        head.0
            .span_query_input_count(&prefix.0, n, p, h)
            .map_err(js_error)?;
        head.0
            .command_query_generator(&self.0, mode, &prefix.0, &snapshot_ids(suffix), p, h)
            .map(NativeCausalLmSpanQueryGenerator)
            .map_err(js_error)
    }
}
