//! Bounded typed-array transport; ranking, probability and repression belong to st-core.
use crate::utils::{js_error, js_is_typed_array, js_u32};
use js_sys::{Float32Array, Uint32Array};
use st_core::inference::token_decoding::{
    greedy_token_id_f32, prepare_token_candidates_f32, sample_token_id_f32, TokenDecodingConfig,
    TokenSelection,
};
use wasm_bindgen::prelude::*;

struct View {
    buffer: JsValue,
    offset: u32,
    count: u32,
}

fn view(value: &JsValue, brand: &str, name: &str) -> Result<View, JsValue> {
    if !js_is_typed_array(value, brand)? {
        return Err(js_error(format!("{name} must be a {brand}")));
    }
    // Read internal slots, not shadowable properties. Fix the view length before copying,
    // including for subarrays, other realms and growable backing buffers.
    let float_proto = js_sys::Object::get_prototype_of(&Float32Array::new_with_length(0));
    let typed_proto = js_sys::Object::get_prototype_of(float_proto.as_ref());
    let slot = |key: &str| -> Result<JsValue, JsValue> {
        let desc = js_sys::Object::get_own_property_descriptor(&typed_proto, &key.into());
        js_sys::Reflect::get(&desc, &"get".into())?
            .dyn_into::<js_sys::Function>()?
            .call0(value)
    };
    Ok(View {
        buffer: slot("buffer")?,
        offset: js_u32(&slot("byteOffset")?, "byteOffset")?,
        count: js_u32(&slot("length")?, name)?,
    })
}

/// Score raw logits, without decoding, sampling, or loading a language model.
#[wasm_bindgen(js_name = scoreTokenLogitsJsonF32)]
pub fn score_token_logits_json(
    #[wasm_bindgen(unchecked_param_type = "Float32Array")] logits: &JsValue,
    #[wasm_bindgen(unchecked_param_type = "number")] target_id: &JsValue,
) -> Result<String, JsValue> {
    use st_tensor::classification::TargetClassScore;
    let target = js_u32(target_id, "target_id")? as usize;
    let v = view(logits, "Float32Array", "logits")?;
    if v.count as usize > st_core::inference::token_decoding::MAX_VOCABULARY {
        return Err(js_error("logits exceed vocabulary budget"));
    }
    TargetClassScore::validate_domain(v.count as usize, target).map_err(js_error)?;
    let view = Float32Array::new_with_byte_offset_and_length(&v.buffer, v.offset, v.count);
    let score = TargetClassScore::from_logits(&view.to_vec(), target).map_err(js_error)?;
    serde_json::to_string(&score).map_err(js_error)
}

fn inputs(
    logits: &JsValue,
    history: &JsValue,
    json: &str,
    expected: TokenSelection,
) -> Result<(Vec<f32>, Vec<usize>, TokenDecodingConfig), JsValue> {
    let z = view(logits, "Float32Array", "logits")?;
    let h = view(history, "Uint32Array", "history")?;
    if json.len() > 65_536 {
        return Err(js_error("token decoding config exceeds byte budget"));
    }
    let config: TokenDecodingConfig = serde_json::from_str(json).map_err(js_error)?;
    if config.selection != expected {
        return Err(js_error(match expected {
            TokenSelection::Greedy => "expected greedy selection",
            TokenSelection::Sample => "expected sample selection",
        }));
    }
    config
        .validate(z.count as usize, h.count as usize)
        .map_err(js_error)?;
    let logits = Float32Array::new_with_byte_offset_and_length(&z.buffer, z.offset, z.count);
    let history = Uint32Array::new_with_byte_offset_and_length(&h.buffer, h.offset, h.count);
    Ok((
        logits.to_vec(),
        history.to_vec().into_iter().map(|v| v as usize).collect(),
        config,
    ))
}

#[wasm_bindgen(js_name = greedyTokenIdF32)]
pub fn greedy_token_id(
    #[wasm_bindgen(unchecked_param_type = "Float32Array")] logits: &JsValue,
    #[wasm_bindgen(unchecked_param_type = "Uint32Array")] history: &JsValue,
    config_json: &str,
) -> Result<u32, JsValue> {
    let (logits, history, cfg) = inputs(logits, history, config_json, TokenSelection::Greedy)?;
    greedy_token_id_f32(&logits, &history, &cfg)
        .map(|id| id as u32)
        .map_err(js_error)
}

#[wasm_bindgen(js_name = greedyTokenDecisionJsonF32)]
pub fn greedy_token_decision_json(
    #[wasm_bindgen(unchecked_param_type = "Float32Array")] logits: &JsValue,
    #[wasm_bindgen(unchecked_param_type = "Uint32Array")] history: &JsValue,
    config_json: &str,
) -> Result<String, JsValue> {
    let (logits, history, cfg) = inputs(logits, history, config_json, TokenSelection::Greedy)?;
    let decision = prepare_token_candidates_f32(&logits, &history, &cfg)
        .map_err(js_error)?
        .greedy();
    serde_json::to_string(&decision).map_err(js_error)
}

#[wasm_bindgen(js_name = sampleTokenIdF32)]
pub fn sample_token_id(
    #[wasm_bindgen(unchecked_param_type = "Float32Array")] logits: &JsValue,
    #[wasm_bindgen(unchecked_param_type = "Uint32Array")] history: &JsValue,
    #[wasm_bindgen(unchecked_param_type = "number")] uniform: &JsValue,
    config_json: &str,
) -> Result<u32, JsValue> {
    let u = uniform
        .as_f64()
        .ok_or_else(|| js_error("uniform must be a number"))?;
    let (z, h, c) = inputs(logits, history, config_json, TokenSelection::Sample)?;
    sample_token_id_f32(&z, &h, &c, u)
        .map(|id| id as u32)
        .map_err(js_error)
}

#[wasm_bindgen(js_name = sampleTokenDecisionJsonF32)]
pub fn sample_token_decision_json(
    #[wasm_bindgen(unchecked_param_type = "Float32Array")] logits: &JsValue,
    #[wasm_bindgen(unchecked_param_type = "Uint32Array")] history: &JsValue,
    #[wasm_bindgen(unchecked_param_type = "number")] uniform: &JsValue,
    config_json: &str,
) -> Result<String, JsValue> {
    let u = uniform
        .as_f64()
        .ok_or_else(|| js_error("uniform must be a number"))?;
    let (z, h, c) = inputs(logits, history, config_json, TokenSelection::Sample)?;
    let decision = prepare_token_candidates_f32(&z, &h, &c)
        .and_then(|pool| pool.sample(u))
        .map_err(js_error)?;
    serde_json::to_string(&decision).map_err(js_error)
}
