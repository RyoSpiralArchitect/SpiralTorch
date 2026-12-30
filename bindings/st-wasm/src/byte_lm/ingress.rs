//! Snapshot bounded, non-shared inputs without trusting caller properties.
use js_sys::{Float32Array, Uint8Array};
use wasm_bindgen::prelude::*;

#[wasm_bindgen(inline_js = r#"
const U8 = Uint8Array, F32 = Float32Array;
const typed = Object.getPrototypeOf(U8.prototype);
const bind = (f) => Function.prototype.call.bind(f);
const getter = (p, key) => bind(Object.getOwnPropertyDescriptor(p, key).get);
const brand = getter(typed, Symbol.toStringTag);
const length = getter(typed, 'length');
const buffer = getter(typed, 'buffer');
const ordinaryLength = getter(ArrayBuffer.prototype, 'byteLength');
const set = bind(typed.set);
function snapshot(value, expected, Type, min, max) {
    // Use intrinsic getters, not instanceof, species, or shadowable properties.
    if (brand(value) !== expected) throw new TypeError('expected ' + expected);
    const n = length(value);
    if (n < min || n > max) throw new RangeError('array length outside byte model bounds');
    // Shared storage can change while a snapshot is taken.
    ordinaryLength(buffer(value));
    const result = new Type(n);
    set(result, value);
    return result;
}
export function byteLmSnapshotBytes(value, min, max) {
    return snapshot(value, 'Uint8Array', U8, min, max);
}
export function byteLmSnapshotPair(window, logits, max, count) {
    // Both views may alias this module's memory. Snapshot both before
    // a Vec allocation on the Rust side can grow and detach that memory.
    return [snapshot(window, 'Uint8Array', U8, 1, max),
            snapshot(logits, 'Float32Array', F32, count, count)];
}
"#)]
extern "C" {
    #[wasm_bindgen(catch, js_name = byteLmSnapshotBytes)]
    fn snapshot_bytes(value: &JsValue, min: usize, max: usize) -> Result<Uint8Array, JsValue>;

    #[wasm_bindgen(catch, js_name = byteLmSnapshotPair)]
    fn snapshot_pair(
        window: &JsValue,
        logits: &JsValue,
        max: usize,
        count: usize,
    ) -> Result<js_sys::Array, JsValue>;
}

pub(super) fn bounded_bytes(value: &JsValue, min: usize, max: usize) -> Result<Vec<u8>, JsValue> {
    Ok(snapshot_bytes(value, min, max)?.to_vec())
}

pub(super) fn bytes(value: &JsValue, expected: usize) -> Result<Vec<u8>, JsValue> {
    bounded_bytes(value, expected, expected)
}

pub(super) fn council_inputs(
    window: &JsValue,
    logits: &JsValue,
) -> Result<(Vec<u8>, Vec<f32>), JsValue> {
    use st_nn::resident::ByteCouncil;
    let pair = snapshot_pair(
        window,
        logits,
        ByteCouncil::MAX_WINDOW_BYTES,
        ByteCouncil::LOGIT_COUNT,
    )?;
    let bytes = pair.get(0).unchecked_into::<Uint8Array>();
    let scores = pair.get(1).unchecked_into::<Float32Array>();
    Ok((bytes.to_vec(), scores.to_vec()))
}
