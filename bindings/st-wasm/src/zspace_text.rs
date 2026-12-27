// SPDX-License-Identifier: AGPL-3.0-or-later
use crate::utils::bounded_json_value_from_str;
use st_core::inference::zspace_text::{
    ZSpaceTextReport, ZSpaceTextSpec, TEXT_MAX_DEPTH, TEXT_MAX_NODES, TEXT_MAX_WIRE_BYTES,
};

const CONTEXT: &str = "Z-space text";

fn request(text: &str) -> Result<ZSpaceTextSpec, String> {
    let v = bounded_json_value_from_str(
        text,
        TEXT_MAX_WIRE_BYTES,
        TEXT_MAX_NODES,
        TEXT_MAX_DEPTH,
        CONTEXT,
    )?;
    if !v.is_object() {
        return Err("Z-space text requires an object".into());
    }
    serde_json::from_value(v).map_err(|e| e.to_string())
}

#[derive(Debug, serde::Serialize)]
pub struct EncodedTextRows {
    pub report: ZSpaceTextReport,
    pub rows: Vec<Vec<f32>>,
}

pub fn inspect_zspace_texts_from_json(text: &str) -> Result<ZSpaceTextReport, String> {
    request(text)?.inspect().map_err(|e| e.to_string())
}

pub fn encode_zspace_batch_from_json(text: &str) -> Result<EncodedTextRows, String> {
    let batch = request(text)?.encode().map_err(|e| e.to_string())?;
    let rows = batch
        .tensor
        .data()
        .chunks_exact(batch.report.width)
        .map(<[f32]>::to_vec)
        .collect();
    Ok(EncodedTextRows {
        report: batch.report,
        rows,
    })
}

#[cfg(target_arch = "wasm32")]
pub use web::*;

#[cfg(target_arch = "wasm32")]
mod web {
    use super::*;
    use crate::utils::{
        bounded_json_string_from_js, json_to_js_value, snapshot_json_compatible_js_value,
    };
    use js_sys::{JsString, JSON};
    use wasm_bindgen::prelude::*;

    fn snapshot(req: &JsValue) -> Result<JsString, JsValue> {
        let v = snapshot_json_compatible_js_value(
            req,
            TEXT_MAX_WIRE_BYTES,
            TEXT_MAX_NODES,
            TEXT_MAX_DEPTH,
            CONTEXT,
        )?;
        JSON::stringify(&v)
    }

    fn result<T: serde::Serialize>(
        text: &JsString,
        run: fn(&str) -> Result<T, String>,
    ) -> Result<String, JsValue> {
        let body = bounded_json_string_from_js(text, TEXT_MAX_WIRE_BYTES, CONTEXT)?;
        let result = run(&body).map_err(|e| js_sys::Error::new(&e))?;
        serde_json::to_string(&result).map_err(|e| js_sys::Error::new(&e.to_string()).into())
    }

    #[wasm_bindgen(js_name=inspectZSpaceTextsJson)]
    pub fn inspect_zspace_texts_json(text: &JsString) -> Result<String, JsValue> {
        result(text, inspect_zspace_texts_from_json)
    }

    #[wasm_bindgen(js_name=inspectZSpaceTextsObject)]
    pub fn inspect_zspace_texts_object(req: &JsValue) -> Result<JsValue, JsValue> {
        json_to_js_value(&inspect_zspace_texts_json(&snapshot(req)?)?)
    }

    #[wasm_bindgen(js_name=encodeZSpaceBatchJson)]
    pub fn encode_zspace_batch_json(text: &JsString) -> Result<String, JsValue> {
        result(text, encode_zspace_batch_from_json)
    }

    #[wasm_bindgen(js_name=encodeZSpaceBatchObject)]
    pub fn encode_zspace_batch_object(req: &JsValue) -> Result<JsValue, JsValue> {
        json_to_js_value(&encode_zspace_batch_json(&snapshot(req)?)?)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn collision_and_overflow_have_different_contracts() {
        let overflow = r#"{"texts":["a\u0301","a"],"width":2}"#;
        assert_eq!(
            inspect_zspace_texts_from_json(overflow)
                .unwrap()
                .prefix_collisions,
            [vec![0, 1]]
        );
        assert!(encode_zspace_batch_from_json(overflow).is_err());
        let joined = r#"{"texts":["a\u0301","\u00e1"],"width":2,"normalization":"nfc"}"#;
        let batch = encode_zspace_batch_from_json(joined).unwrap();
        assert_eq!(batch.rows[0], batch.rows[1]);
        assert_eq!(batch.report.original_widths, [4, 2]);
        assert_eq!(batch.report.coordinate_collisions.unwrap(), [vec![0, 1]]);
        for bad in [
            r#"[["a"],2]"#,
            r#"{"texts":["a"],"width":2,"truncate":true}"#,
            r#"{"texts":["a"],"width":2,"curvature":0}"#,
        ] {
            assert!(inspect_zspace_texts_from_json(bad).is_err());
        }
    }
}
