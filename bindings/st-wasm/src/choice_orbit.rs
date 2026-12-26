// SPDX-License-Identifier: AGPL-3.0-or-later

use crate::utils::bounded_json_value_from_str;
use st_core::inference::choice_orbit::{
    ChoiceOrbitReadout, ChoiceOrbitRequest, ORBIT_MAX_BYTES, ORBIT_MAX_DEPTH, ORBIT_MAX_NODES,
};

const CONTEXT: &str = "choice orbit";

pub fn zspace_choice_orbit_from_json(text: &str) -> Result<ChoiceOrbitReadout, String> {
    let value = bounded_json_value_from_str(
        text,
        ORBIT_MAX_BYTES,
        ORBIT_MAX_NODES,
        ORBIT_MAX_DEPTH,
        CONTEXT,
    )?;
    if !value.is_object() {
        return Err("choice orbit requires an object".into());
    }
    let request: ChoiceOrbitRequest = serde_json::from_value(value).map_err(|e| e.to_string())?;
    request.evaluate().map_err(|e| e.to_string())
}

#[cfg(target_arch = "wasm32")]
pub use web::*;

#[cfg(target_arch = "wasm32")]
mod web {
    use super::*;
    use crate::utils::{
        bounded_json_string_from_js, js_error, js_u32, json_to_js_value,
        snapshot_json_compatible_js_value,
    };
    use js_sys::{JsString, JSON};
    use st_core::inference::choice_orbit::ChoiceOrbit;
    use wasm_bindgen::prelude::*;

    #[wasm_bindgen(js_name = choiceOrbitOrders)]
    pub fn choice_orbit_orders(size: &JsValue) -> Result<JsValue, JsValue> {
        let plan = ChoiceOrbit::cyclic(js_u32(size, CONTEXT)? as usize).map_err(js_error)?;
        serde_wasm_bindgen::to_value(plan.orders()).map_err(js_error)
    }

    #[wasm_bindgen(js_name = dihedralChoiceOrbitOrders)]
    pub fn dihedral_choice_orbit_orders(size: &JsValue) -> Result<JsValue, JsValue> {
        let plan = ChoiceOrbit::dihedral(js_u32(size, CONTEXT)? as usize).map_err(js_error)?;
        serde_wasm_bindgen::to_value(plan.orders()).map_err(js_error)
    }

    #[wasm_bindgen(js_name = zspaceChoiceOrbitJson)]
    pub fn zspace_choice_orbit_json(request: &JsString) -> Result<String, JsValue> {
        let text = bounded_json_string_from_js(request, ORBIT_MAX_BYTES, CONTEXT)?;
        let result = zspace_choice_orbit_from_json(&text).map_err(js_error)?;
        serde_json::to_string(&result).map_err(js_error)
    }

    #[wasm_bindgen(js_name = zspaceChoiceOrbitObject)]
    pub fn zspace_choice_orbit_object(request: &JsValue) -> Result<JsValue, JsValue> {
        let snapshot = snapshot_json_compatible_js_value(
            request,
            ORBIT_MAX_BYTES,
            ORBIT_MAX_NODES,
            ORBIT_MAX_DEPTH,
            CONTEXT,
        )?;
        let text = JSON::stringify(&snapshot)?;
        json_to_js_value(&zspace_choice_orbit_json(&text)?)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_ambiguous_shape_and_duplicate_fields_before_scoring() {
        for input in [
            r#"[[[1,0],[0,1]],null,"weights"]"#,
            r#"{"rows":[[1,0],[0,1]],"rows":[[0,1],[1,0]]}"#,
            r#"{"rows":[[1,0],[0,1]],"orders":[[0,0],[0,1]]}"#,
            r#"{"rows":[[1,0],[0,1]],"selected":0}"#,
        ] {
            assert!(zspace_choice_orbit_from_json(input).is_err());
        }
        let result = zspace_choice_orbit_from_json(r#"{"rows":[[1,0],[0,1]]}"#).unwrap();
        assert_eq!(result.selected, Some(0));
        assert_eq!(result.probabilities, [1.0, 0.0]);
    }
}
