// SPDX-License-Identifier: AGPL-3.0-or-later

use crate::utils::bounded_json_value_from_str;
use st_core::inference::choice_orbit::{
    ChoiceOrbitPenalty, ChoiceOrbitPenaltyRequest, ChoiceOrbitReadout, ChoiceOrbitRequest,
    ORBIT_MAX_BYTES, ORBIT_MAX_DEPTH, ORBIT_MAX_NODES,
};

const CONTEXT: &str = "choice orbit";

fn orbit_request<T: serde::de::DeserializeOwned>(text: &str) -> Result<T, String> {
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
    serde_json::from_value(value).map_err(|e| e.to_string())
}

pub fn zspace_choice_orbit_from_json(text: &str) -> Result<ChoiceOrbitReadout, String> {
    orbit_request::<ChoiceOrbitRequest>(text)?
        .evaluate()
        .map_err(|e| e.to_string())
}

pub fn choice_orbit_penalty_from_json(text: &str) -> Result<ChoiceOrbitPenalty, String> {
    orbit_request::<ChoiceOrbitPenaltyRequest>(text)?
        .evaluate()
        .map_err(|e| e.to_string())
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

    fn snapshot_request(request: &JsValue) -> Result<JsString, JsValue> {
        let snapshot = snapshot_json_compatible_js_value(
            request,
            ORBIT_MAX_BYTES,
            ORBIT_MAX_NODES,
            ORBIT_MAX_DEPTH,
            CONTEXT,
        )?;
        JSON::stringify(&snapshot)
    }

    #[wasm_bindgen(js_name = zspaceChoiceOrbitObject)]
    pub fn zspace_choice_orbit_object(request: &JsValue) -> Result<JsValue, JsValue> {
        json_to_js_value(&zspace_choice_orbit_json(&snapshot_request(request)?)?)
    }

    #[wasm_bindgen(js_name = choiceOrbitPenaltyJson)]
    pub fn choice_orbit_penalty_json(request: &JsString) -> Result<String, JsValue> {
        let text = bounded_json_string_from_js(request, ORBIT_MAX_BYTES, CONTEXT)?;
        let result = choice_orbit_penalty_from_json(&text).map_err(js_error)?;
        serde_json::to_string(&result).map_err(js_error)
    }

    #[wasm_bindgen(js_name = choiceOrbitPenaltyObject)]
    pub fn choice_orbit_penalty_object(request: &JsValue) -> Result<JsValue, JsValue> {
        json_to_js_value(&choice_orbit_penalty_json(&snapshot_request(request)?)?)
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

    #[test]
    fn supervision_cannot_leak_into_the_readout() {
        let request = r#"{"logits":[[1,2],[2,1]],"target":0,"consistency":1,"alignment":1}"#;
        assert!(zspace_choice_orbit_from_json(request).is_err());
        let loss = choice_orbit_penalty_from_json(request).unwrap();
        assert_eq!(loss.dispersion, 0.0);
        assert!(loss.logit_gradient[0][0] < 0.0);
        assert!(choice_orbit_penalty_from_json(&request.replace("target", "label")).is_err());
        assert!(choice_orbit_penalty_from_json(&request.replace("0,", "0,\"target\":1,")).is_err());
    }
}
