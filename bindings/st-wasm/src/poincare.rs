// SPDX-License-Identifier: AGPL-3.0-or-later
//! CPU/WASM row operations on explicit f32 coordinates, never a GPU dispatch.
use crate::utils::{js_error, js_u32};
use js_sys::{Float32Array, Number};
use st_tensor::{AmegaHypergrad, LanguageWaveEncoder, Tensor};
use wasm_bindgen::prelude::*;

const MAX_CELLS: usize = 262_144;

fn scalar(value: &JsValue, context: &str) -> Result<f32, JsValue> {
    value
        .as_f64()
        .map(|n| n as f32)
        .filter(|n| n.is_finite())
        .ok_or_else(|| js_error(format!("{context} must be a finite f32 number")))
}

// Validate intrinsic slots and snapshot aliases before the first Rust
// allocation. A single memory.grow detaches every old WASM view.
#[wasm_bindgen(inline_js = r#"
const floats = Float32Array, proto = Object.getPrototypeOf(floats.prototype);
const get = (p,k) => Function.prototype.call.bind(Object.getOwnPropertyDescriptor(p,k).get);
const brand = get(proto, Symbol.toStringTag), length = get(proto,'length');
const offset = get(proto, 'byteOffset'), backing = get(proto,'buffer');
const wasmBacking = get(WebAssembly.Memory.prototype,'buffer');
const bytes = get(ArrayBuffer.prototype,'byteLength');
const copy = Function.prototype.call.bind(proto.set);
const resizable = 'resizable' in ArrayBuffer.prototype && get(ArrayBuffer.prototype, 'resizable');
export function pinPoincareRows(view, width, limit, memory) {
    if (brand(view) !== 'Float32Array') throw new TypeError('expected a Float32Array');
    const n = length(view);
    if (!width || !n || n > limit || n % width)
        throw new RangeError('expected nonempty complete rows, at most ' + limit + ' cells');
    const buffer = backing(view);
    bytes(buffer); // No shared storage.
    if (buffer === wasmBacking(memory) || (resizable && resizable(buffer))) {
        const snapshot = new floats(n);
        copy(snapshot, view);
        return snapshot;
    }
    return new floats(buffer, offset(view), n);
}
"#)]
extern "C" {
    #[wasm_bindgen(catch,js_name=pinPoincareRows)]
    fn pin(
        values: &JsValue,
        width: usize,
        limit: usize,
        memory: &JsValue,
    ) -> Result<Float32Array, JsValue>;
}

fn from_pinned(input: Float32Array, width: usize) -> Result<Tensor, JsValue> {
    Tensor::from_vec(input.length() as usize / width, width, input.to_vec()).map_err(js_error)
}

fn matrix(values: &JsValue, width: usize) -> Result<Tensor, JsValue> {
    from_pinned(
        pin(values, width, MAX_CELLS, &wasm_bindgen::memory())?,
        width,
    )
}

/// JSON string array of nonempty text pieces. Return one contiguous
/// [piece, 2 * window] matrix in row-major order.
#[wasm_bindgen(js_name=encodeCausalPiecesJson)]
pub fn encode_causal_pieces_json(
    pieces: &js_sys::JsString,
    window: Number,
    curvature: Number,
    temperature: Number,
) -> Result<Vec<f32>, JsValue> {
    causal_rows(pieces, 0, window, curvature, temperature)
}

/// The same chart coordinates as a full encode, for rows starting at start.
#[wasm_bindgen(js_name=encodeCausalSuffixJson)]
pub fn encode_causal_suffix_json(
    pieces: &js_sys::JsString,
    start: Number,
    window: Number,
    curvature: Number,
    temperature: Number,
) -> Result<Vec<f32>, JsValue> {
    let start = js_u32(&start, "first wave piece")? as usize;
    causal_rows(pieces, start, window, curvature, temperature)
}

fn causal_rows(
    pieces: &js_sys::JsString,
    start: usize,
    window: Number,
    curvature: Number,
    temperature: Number,
) -> Result<Vec<f32>, JsValue> {
    let window = js_u32(&window, "wave window")? as usize;
    let encoder = LanguageWaveEncoder::new(
        scalar(&curvature, "curvature")?,
        scalar(&temperature, "temperature")?,
    )
    .map_err(js_error)?;
    let raw = crate::utils::bounded_json_string_from_js(
        pieces,
        LanguageWaveEncoder::MAX_CAUSAL_BYTES as u64,
        "wave pieces",
    )?;
    if start >= LanguageWaveEncoder::MAX_CAUSAL_BYTES
        || !(1..=LanguageWaveEncoder::MAX_CAUSAL_WINDOW).contains(&window)
    {
        return Err(js_error("wave matrix exceeds WASM budget"));
    }
    use serde::de::{Deserializer, Error, SeqAccess, Visitor};
    struct BoundedPieces(usize);
    impl<'de> Visitor<'de> for BoundedPieces {
        type Value = Vec<String>;
        fn expecting(&self, fmt: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            fmt.write_str("bounded wave piece array")
        }
        fn visit_seq<A: SeqAccess<'de>>(self, mut s: A) -> Result<Self::Value, A::Error> {
            let mut out = Vec::new();
            while let Some(text) = s.next_element::<String>()? {
                if out.len() == self.0 || text.is_empty() {
                    return Err(A::Error::custom("empty piece or excessive wave rows"));
                }
                out.push(text);
            }
            Ok(out)
        }
    }
    let rows = (MAX_CELLS / (2 * window))
        .min(LanguageWaveEncoder::MAX_CAUSAL_DFT_WORK / (window * window));
    let mut de = serde_json::Deserializer::from_str(&raw);
    let limit = (start + rows).min(LanguageWaveEncoder::MAX_CAUSAL_BYTES);
    let values = de.deserialize_seq(BoundedPieces(limit)).map_err(js_error)?;
    de.end().map_err(js_error)?;
    encoder
        .encode_causal_suffix(&values, start, window)
        .map(|x| x.data().to_vec())
        .map_err(js_error)
}

#[wasm_bindgen(js_name=clipPoincareRows)]
pub fn clip_poincare_rows(
    #[wasm_bindgen(unchecked_param_type = "Float32Array")] data: &JsValue,
    width: Number,
    curvature: Number,
) -> Result<Vec<f32>, JsValue> {
    let x = matrix(data, js_u32(width.as_ref(), "row width")? as usize)?;
    let clipped = x
        .clip_to_poincare(scalar(curvature.as_ref(), "curvature")?)
        .map_err(js_error)?;
    Ok(clipped.data().to_vec())
}

#[wasm_bindgen(js_name=poincareDistances)]
pub fn poincare_distances(
    #[wasm_bindgen(unchecked_param_type = "Float32Array")] data: &JsValue,
    #[wasm_bindgen(unchecked_param_type = "Float32Array")] other: &JsValue,
    width: Number,
    curvature: Number,
) -> Result<Vec<f64>, JsValue> {
    let width = js_u32(width.as_ref(), "row width")? as usize;
    let memory = wasm_bindgen::memory();
    let x = pin(data, width, MAX_CELLS, &memory)?;
    let y = pin(other, width, MAX_CELLS, &memory)?;
    let x = from_pinned(x, width)?;
    let y = from_pinned(y, width)?;
    x.poincare_distances(&y, scalar(curvature.as_ref(), "curvature")?)
        .map_err(js_error)
}

/// Standalone Hypergrad tape. applyProjected returns a new array, not a view.
/// No implicit continuation: pass the returned weights to the next step.
#[wasm_bindgen]
pub struct Hypergrad {
    tape: AmegaHypergrad,
}

#[wasm_bindgen]
impl Hypergrad {
    #[wasm_bindgen(constructor)]
    pub fn new(
        curvature: Number,
        learning_rate: Number,
        rows: Number,
        cols: Number,
    ) -> Result<Hypergrad, JsValue> {
        let r = js_u32(rows.as_ref(), "rows")? as usize;
        let c = js_u32(cols.as_ref(), "columns")? as usize;
        if r.checked_mul(c).is_none_or(|n| n == 0 || n > MAX_CELLS) {
            return Err(js_error("expected 1..262144 cells"));
        }
        let tape = AmegaHypergrad::new(
            scalar(curvature.as_ref(), "curvature")?,
            scalar(learning_rate.as_ref(), "learning rate")?,
            r,
            c,
        )
        .map_err(js_error)?;
        Ok(Self { tape })
    }

    #[wasm_bindgen(js_name=accumulateWave)]
    pub fn accumulate_wave(
        &mut self,
        #[wasm_bindgen(unchecked_param_type = "Float32Array")] values: &JsValue,
    ) -> Result<(), JsValue> {
        let wave = matrix(values, self.tape.shape().1)?;
        self.tape.accumulate_wave(&wave).map_err(js_error)
    }

    pub fn gradient(&self) -> Vec<f32> {
        self.tape.gradient().to_vec()
    }

    #[wasm_bindgen(js_name=accumulateVjp)]
    pub fn accumulate_vjp(
        &mut self,
        #[wasm_bindgen(unchecked_param_type = "Float32Array")] values: &JsValue,
    ) -> Result<(), JsValue> {
        let gradient = matrix(values, self.tape.shape().1)?;
        self.tape.accumulate_vjp(&gradient).map_err(js_error)
    }

    pub fn reset(&mut self) {
        self.tape.reset();
    }

    #[wasm_bindgen(js_name=applyProjected)]
    pub fn apply_projected(
        &mut self,
        #[wasm_bindgen(unchecked_param_type = "Float32Array")] values: &JsValue,
    ) -> Result<Vec<f32>, JsValue> {
        let mut weights = matrix(values, self.tape.shape().1)?;
        self.tape.apply_projected(&mut weights).map_err(js_error)?;
        Ok(weights.data().to_vec())
    }
}
