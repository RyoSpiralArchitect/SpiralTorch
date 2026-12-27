// SPDX-License-Identifier: AGPL-3.0-or-later

use crate::utils::bounded_json_value_from_str;
use st_core::inference::choice_orbit::{
    ChoiceEventBounds, ChoiceEventRequest, ChoiceOrbitPenalty, ChoiceOrbitPenaltyRequest,
    ChoiceOrbitReadout, ChoiceOrbitRequest, ChoicePathReport, ChoicePathRequest,
    ChoiceTransportPenalty, ChoiceTransportRequest, ChoiceWeave, ChoiceWeaveSpec, ORBIT_MAX_BYTES,
    ORBIT_MAX_DEPTH, ORBIT_MAX_NODES,
};

const CONTEXT: &str = "choice orbit";

fn bounded_choice_object(text: &str) -> Result<serde_json::Value, String> {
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
    Ok(value)
}

// Called only on already validated, bounded JSON. serde_json converts
// integer tokens outside i64/u64 to floats before the value visitor sees
// them. Verify those tokens against the exact integral decimal expansion,
// not the shortest round-tripping decimal used by JSON.stringify.
fn check_wide_integers(text: &str) -> Result<(), String> {
    let bytes = text.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        match bytes[i] {
            b'"' => {
                i += 1;
                while i < bytes.len() && bytes[i] != b'"' {
                    if bytes[i] == b'\\' {
                        i += 1;
                    }
                    i += 1;
                }
                i += 1;
            }
            b'-' | b'0'..=b'9' => {
                let start = i;
                while i < bytes.len()
                    && matches!(bytes[i], b'-' | b'+' | b'.' | b'e' | b'E' | b'0'..=b'9')
                {
                    i += 1;
                }
                let token = &text[start..i];
                if token.len() >= 20 && !token.contains(['.', 'e', 'E']) {
                    let value = token.parse::<f64>().map_err(|e| e.to_string())?;
                    if format!("{value:.0}") != token {
                        return Err("choice orbit integer cannot be represented exactly as binary64; center the input before conversion".into());
                    }
                }
            }
            _ => i += 1,
        }
    }
    Ok(())
}

fn orbit_request<T: serde::de::DeserializeOwned>(text: &str) -> Result<T, String> {
    let value = bounded_choice_object(text)?;
    check_wide_integers(text)?;
    st_core::inference::choice_orbit::check_choice_integers(&value)?;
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

pub fn choice_target_plan_from_json(
    text: &str,
) -> Result<st_core::inference::choice_orbit::ChoiceTargetPlan, String> {
    orbit_request::<st_core::inference::choice_orbit::ChoiceTargetRequest>(text)?
        .evaluate()
        .map_err(|e| e.to_string())
}

pub fn choice_probe_plan_from_json(
    text: &str,
) -> Result<st_core::inference::choice_orbit::ChoiceProbePlan, String> {
    orbit_request::<st_core::inference::choice_orbit::ChoiceProbeRequest>(text)?
        .evaluate()
        .map_err(|e| e.to_string())
}

pub fn choice_decision_from_json(
    text: &str,
) -> Result<st_core::inference::choice_orbit::ChoiceDecision, String> {
    orbit_request::<st_core::inference::choice_orbit::ChoiceDecisionRequest>(text)?
        .evaluate()
        .map_err(|e| e.to_string())
}

pub fn choice_event_question_from_json(
    text: &str,
) -> Result<st_core::inference::choice_orbit::ChoiceEventQuestion, String> {
    orbit_request::<st_core::inference::choice_orbit::ChoiceEventQuestionRequest>(text)?
        .evaluate()
        .map_err(|e| e.to_string())
}

pub fn choice_limited_event_bounds_from_json(
    text: &str,
) -> Result<st_core::inference::choice_orbit::ChoiceLimitedEventBounds, String> {
    orbit_request::<st_core::inference::choice_orbit::ChoiceLimitedEventRequest>(text)?
        .evaluate()
        .map_err(|e| e.to_string())
}

pub fn choice_event_bounds_from_json(text: &str) -> Result<ChoiceEventBounds, String> {
    orbit_request::<ChoiceEventRequest>(text)?
        .evaluate()
        .map_err(|e| e.to_string())
}

pub fn choice_weave_plan_from_json(text: &str) -> Result<ChoiceWeave, String> {
    orbit_request::<ChoiceWeaveSpec>(text)?
        .build()
        .map_err(|e| e.to_string())
}

pub fn choice_paths_from_json(text: &str) -> Result<ChoicePathReport, String> {
    orbit_request::<ChoicePathRequest>(text)?
        .evaluate()
        .map_err(|e| e.to_string())
}

pub fn choice_transport_penalty_from_json(text: &str) -> Result<ChoiceTransportPenalty, String> {
    orbit_request::<ChoiceTransportRequest>(text)?
        .evaluate()
        .map_err(|e| e.to_string())
}

#[cfg(target_arch = "wasm32")]
pub use web::*;

#[cfg(target_arch = "wasm32")]
mod web {
    use super::*;
    use crate::autograd::AutogradTensor;
    use crate::utils::{
        bounded_json_string_from_js, js_error, js_u32, json_to_js_value,
        snapshot_json_compatible_js_value,
    };
    use js_sys::{JsString, JSON};
    use st_core::inference::choice_orbit::{
        ChoiceDecisionRequest, ChoiceEventQuestionRequest, ChoiceLimitedEventRequest,
        ChoiceProbeRequest, ChoiceTargetRequest,
    };
    use st_core::inference::choice_orbit::{ChoiceOrbit, ChoiceTransport, ChoiceTransportSpec};
    use st_core::inference::choice_orbit::{ChoiceTrace as Cursor, ChoiceTraceSpec};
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

    fn trace_error(error: impl std::fmt::Display) -> JsValue {
        js_sys::Error::new(&format!("choice trace: {error}")).into()
    }

    // JS Numbers are already binary64. JSON.stringify(2**60), for
    // example, uses a nearby integer with the same binary64 value.
    // Check source integer precision only on the raw JSON entry points.
    fn decode_snapshot<T: serde::de::DeserializeOwned>(text: &str) -> Result<T, String> {
        serde_json::from_value(bounded_choice_object(text)?).map_err(|e| e.to_string())
    }

    fn read_object<T: serde::de::DeserializeOwned>(request: &JsValue) -> Result<T, JsValue> {
        let text =
            bounded_json_string_from_js(&snapshot_request(request)?, ORBIT_MAX_BYTES, CONTEXT)?;
        decode_snapshot(&text).map_err(js_error)
    }

    fn object_report(report: impl serde::Serialize) -> Result<JsValue, JsValue> {
        json_to_js_value(&serde_json::to_string(&report).map_err(js_error)?)
    }

    pub(crate) fn trace_request<T: serde::de::DeserializeOwned>(
        request: &JsValue,
    ) -> Result<T, JsValue> {
        let snapshot = snapshot_request(request)
            .and_then(|v| bounded_json_string_from_js(&v, ORBIT_MAX_BYTES, CONTEXT))
            .map_err(|e| trace_error(e.as_string().as_deref().unwrap_or("invalid object")))?;
        decode_snapshot(&snapshot).map_err(|e| {
            trace_error(format!(
                "{e}; use plain objects and arrays (Array.from for typed rows)"
            ))
        })
    }

    fn trace_object(value: &impl serde::Serialize) -> Result<JsValue, JsValue> {
        json_to_js_value(&serde_json::to_string(value).map_err(trace_error)?)
    }

    /// Persistent branch-local state. Request and snapshot keys use snake_case.
    #[wasm_bindgen]
    pub struct ChoiceTrace {
        cursor: Cursor,
    }

    #[wasm_bindgen]
    impl ChoiceTrace {
        #[wasm_bindgen(constructor)]
        pub fn new(spec: &JsValue) -> Result<ChoiceTrace, JsValue> {
            let cursor = trace_request::<ChoiceTraceSpec>(spec)?
                .build()
                .map_err(trace_error)?;
            Ok(Self { cursor })
        }

        pub fn advance(&self, edit: &JsValue) -> Result<ChoiceTrace, JsValue> {
            let cursor = self
                .cursor
                .advance(trace_request(edit)?)
                .map_err(trace_error)?;
            Ok(Self { cursor })
        }

        pub fn frame(&self) -> Result<JsValue, JsValue> {
            trace_object(&self.cursor)
        }

        #[wasm_bindgen(js_name = gatherOrders)]
        pub fn gather_orders(&self) -> Result<JsValue, JsValue> {
            trace_object(&self.cursor.gather_orders().map_err(trace_error)?)
        }

        pub fn outcomes(&self, query: &JsValue) -> Result<JsValue, JsValue> {
            trace_object(
                &self
                    .cursor
                    .outcomes(trace_request(query)?)
                    .map_err(trace_error)?,
            )
        }

        pub fn weighted(&self, laws: &AutogradTensor, query: &JsValue) -> Result<JsValue, JsValue> {
            let table = self
                .cursor
                .outcomes(trace_request(query)?)
                .map_err(trace_error)?;
            trace_object(&laws.trace_weighted(&table)?)
        }

        pub fn readout(
            &self,
            laws: &AutogradTensor,
            query: &JsValue,
        ) -> Result<AutogradTensor, JsValue> {
            let table = self
                .cursor
                .outcomes(trace_request(query)?)
                .map_err(trace_error)?;
            laws.trace_readout(&table)
        }
    }

    pub(crate) fn ledger_spec(request: &JsValue) -> Result<st_tensor::ChoiceLedgerSpec, JsValue> {
        read_object(request)
    }

    pub(crate) fn patch_plan(request: &JsValue) -> Result<st_tensor::ChoicePatch, JsValue> {
        read_object::<st_tensor::ChoicePatchSpec>(request)?
            .build()
            .map_err(js_error)
    }

    pub(crate) fn transport_plan(request: &JsValue) -> Result<ChoiceTransport, JsValue> {
        read_object::<ChoiceTransportSpec>(request)?
            .build()
            .map_err(js_error)
    }

    #[wasm_bindgen(js_name = zspaceChoiceOrbitObject)]
    pub fn zspace_choice_orbit_object(request: &JsValue) -> Result<JsValue, JsValue> {
        object_report(
            read_object::<ChoiceOrbitRequest>(request)?
                .evaluate()
                .map_err(js_error)?,
        )
    }

    #[wasm_bindgen(js_name = choiceOrbitPenaltyJson)]
    pub fn choice_orbit_penalty_json(request: &JsString) -> Result<String, JsValue> {
        let text = bounded_json_string_from_js(request, ORBIT_MAX_BYTES, CONTEXT)?;
        let result = choice_orbit_penalty_from_json(&text).map_err(js_error)?;
        serde_json::to_string(&result).map_err(js_error)
    }

    #[wasm_bindgen(js_name = choiceOrbitPenaltyObject)]
    pub fn choice_orbit_penalty_object(request: &JsValue) -> Result<JsValue, JsValue> {
        object_report(
            read_object::<ChoiceOrbitPenaltyRequest>(request)?
                .evaluate()
                .map_err(js_error)?,
        )
    }

    #[wasm_bindgen(js_name = choiceProbePlanJson)]
    pub fn choice_probe_plan_json(request: &JsString) -> Result<String, JsValue> {
        let text = bounded_json_string_from_js(request, ORBIT_MAX_BYTES, CONTEXT)?;
        let result = choice_probe_plan_from_json(&text).map_err(js_error)?;
        serde_json::to_string(&result).map_err(js_error)
    }

    #[wasm_bindgen(js_name = choiceProbePlanObject)]
    pub fn choice_probe_plan_object(request: &JsValue) -> Result<JsValue, JsValue> {
        object_report(
            read_object::<ChoiceProbeRequest>(request)?
                .evaluate()
                .map_err(js_error)?,
        )
    }

    #[wasm_bindgen(js_name = choiceEventBoundsJson)]
    pub fn choice_event_bounds_json(request: &JsString) -> Result<String, JsValue> {
        let text = bounded_json_string_from_js(request, ORBIT_MAX_BYTES, CONTEXT)?;
        let result = choice_event_bounds_from_json(&text).map_err(js_error)?;
        serde_json::to_string(&result).map_err(js_error)
    }

    #[wasm_bindgen(js_name = choiceDecisionJson)]
    pub fn choice_decision_json(request: &JsString) -> Result<String, JsValue> {
        let text = bounded_json_string_from_js(request, ORBIT_MAX_BYTES, CONTEXT)?;
        let result = choice_decision_from_json(&text).map_err(js_error)?;
        serde_json::to_string(&result).map_err(js_error)
    }

    #[wasm_bindgen(js_name = choiceDecisionObject)]
    pub fn choice_decision_object(request: &JsValue) -> Result<JsValue, JsValue> {
        object_report(
            read_object::<ChoiceDecisionRequest>(request)?
                .evaluate()
                .map_err(js_error)?,
        )
    }

    #[wasm_bindgen(js_name = choiceTargetPlanJson)]
    pub fn choice_target_plan_json(request: &JsString) -> Result<String, JsValue> {
        let text = bounded_json_string_from_js(request, ORBIT_MAX_BYTES, CONTEXT)?;
        let result = choice_target_plan_from_json(&text).map_err(js_error)?;
        serde_json::to_string(&result).map_err(js_error)
    }

    #[wasm_bindgen(js_name = choiceTargetPlanObject)]
    pub fn choice_target_plan_object(request: &JsValue) -> Result<JsValue, JsValue> {
        object_report(
            read_object::<ChoiceTargetRequest>(request)?
                .evaluate()
                .map_err(js_error)?,
        )
    }

    #[wasm_bindgen(js_name = choiceEventQuestionJson)]
    pub fn choice_event_question_json(request: &JsString) -> Result<String, JsValue> {
        let text = bounded_json_string_from_js(request, ORBIT_MAX_BYTES, CONTEXT)?;
        let result = choice_event_question_from_json(&text).map_err(js_error)?;
        serde_json::to_string(&result).map_err(js_error)
    }

    #[wasm_bindgen(js_name = choiceEventQuestionObject)]
    pub fn choice_event_question_object(request: &JsValue) -> Result<JsValue, JsValue> {
        object_report(
            read_object::<ChoiceEventQuestionRequest>(request)?
                .evaluate()
                .map_err(js_error)?,
        )
    }

    #[wasm_bindgen(js_name = choiceLimitedEventBoundsJson)]
    pub fn choice_limited_event_bounds_json(request: &JsString) -> Result<String, JsValue> {
        let text = bounded_json_string_from_js(request, ORBIT_MAX_BYTES, CONTEXT)?;
        let result = choice_limited_event_bounds_from_json(&text).map_err(js_error)?;
        serde_json::to_string(&result).map_err(js_error)
    }

    #[wasm_bindgen(js_name = choiceLimitedEventBoundsObject)]
    pub fn choice_limited_event_bounds_object(request: &JsValue) -> Result<JsValue, JsValue> {
        object_report(
            read_object::<ChoiceLimitedEventRequest>(request)?
                .evaluate()
                .map_err(js_error)?,
        )
    }

    #[wasm_bindgen(js_name = choiceEventBoundsObject)]
    pub fn choice_event_bounds_object(request: &JsValue) -> Result<JsValue, JsValue> {
        object_report(
            read_object::<ChoiceEventRequest>(request)?
                .evaluate()
                .map_err(js_error)?,
        )
    }

    pub(crate) fn weave_plan(request: &JsValue) -> Result<ChoiceWeave, JsValue> {
        read_object::<ChoiceWeaveSpec>(request)?
            .build()
            .map_err(js_error)
    }

    #[wasm_bindgen(js_name = choiceWeavePlanJson)]
    pub fn choice_weave_plan_json(request: &JsString) -> Result<String, JsValue> {
        let text = bounded_json_string_from_js(request, ORBIT_MAX_BYTES, CONTEXT)?;
        let result = choice_weave_plan_from_json(&text).map_err(js_error)?;
        serde_json::to_string(&result).map_err(js_error)
    }

    #[wasm_bindgen(js_name = choiceWeavePlanObject)]
    pub fn choice_weave_plan_object(request: &JsValue) -> Result<JsValue, JsValue> {
        object_report(
            read_object::<ChoiceWeaveSpec>(request)?
                .build()
                .map_err(js_error)?,
        )
    }

    #[wasm_bindgen(js_name = choicePathsJson)]
    pub fn choice_paths_json(request: &JsString) -> Result<String, JsValue> {
        let text = bounded_json_string_from_js(request, ORBIT_MAX_BYTES, CONTEXT)?;
        let result = choice_paths_from_json(&text).map_err(js_error)?;
        serde_json::to_string(&result).map_err(js_error)
    }

    #[wasm_bindgen(js_name = choicePathsObject)]
    pub fn choice_paths_object(request: &JsValue) -> Result<JsValue, JsValue> {
        object_report(
            read_object::<ChoicePathRequest>(request)?
                .evaluate()
                .map_err(js_error)?,
        )
    }

    #[wasm_bindgen(js_name = choiceTransportPenaltyJson)]
    pub fn choice_transport_penalty_json(request: &JsString) -> Result<String, JsValue> {
        let text = bounded_json_string_from_js(request, ORBIT_MAX_BYTES, CONTEXT)?;
        let result = choice_transport_penalty_from_json(&text).map_err(js_error)?;
        serde_json::to_string(&result).map_err(js_error)
    }

    #[wasm_bindgen(js_name = choiceTransportPenaltyObject)]
    pub fn choice_transport_penalty_object(request: &JsValue) -> Result<JsValue, JsValue> {
        object_report(
            read_object::<ChoiceTransportRequest>(request)?
                .evaluate()
                .map_err(js_error)?,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wide_numbers_are_distinct_from_quoted_identifiers_and_floats() {
        let accepted = r#"{"id":"\"18446744073709551617","v":[18446744073709551616,-18446744073709551616,18446744073709551617.0,18446744073709551617e-1]}"#;
        let _: serde_json::Value = orbit_request(accepted).unwrap();
        for n in ["18446744073709551617", "-9223372036854775809"] {
            let raw = format!(r#"{{"v":[{n}]}}"#);
            assert!(orbit_request::<serde_json::Value>(&raw)
                .unwrap_err()
                .contains("exactly"));
        }
    }

    #[test]
    fn probes_account_for_repeated_directions() {
        let text = r#"{"likelihoods":[[1,0,1,0],[1,0,1,0],[1,1,0,0]],"budget":2}"#;
        assert_eq!(choice_probe_plan_from_json(text).unwrap().selected, [0, 2]);
        assert!(choice_probe_plan_from_json(&text.replace('}', r#","answers":[true]}"#)).is_err());
    }

    #[test]
    fn probes_can_optimize_one_supplied_event() {
        let text = r#"{"likelihoods":[[1,0,1,0],[1,1,0,0]],"targets":[[0,0,1,1]],"budget":2}"#;
        assert_eq!(choice_target_plan_from_json(text).unwrap().selected, [1]);
        assert!(choice_target_plan_from_json(&text.replace('}', r#","answers":[true]}"#)).is_err());
    }

    #[test]
    fn event_bounds_check_the_observation_not_a_menu() {
        let text =
            r#"{"left":[1,2,1],"right":[2,2],"event":[[false,true],[true,false],[false,false]]}"#;
        let b = choice_event_bounds_from_json(text).unwrap();
        assert_eq!((b.minimum.count, b.maximum.count), (0, 3));
        assert!(choice_event_bounds_from_json(&text.replace("true", "1")).is_err());
        assert!(choice_event_bounds_from_json(&text.replace('}', r#","orders":[]}"#)).is_err());
    }

    #[test]
    fn weave_keeps_only_fixed_histograms_in_the_request() {
        let req = r#"{"left":[1,1],"right":[1,1]}"#;
        let plan = choice_weave_plan_from_json(req).unwrap();
        assert_eq!(plan.basis()[0], [0.5, 0., 0., 0.5]);
        assert!(choice_weave_plan_from_json(&req.replace('}', r#","routes":[1,0]}"#)).is_err());
        assert!(choice_weave_plan_from_json(&req.replace("1,1", "1.5,1")).is_err());
    }

    #[test]
    fn temporal_mapping_is_forward_and_cannot_override_a_target() {
        let request = r#"{"logits":[[4,0,0],[0,4,0]],"transitions":[[1,2,0]],"move_weight":1,"keep_weight":1}"#;
        let result = choice_transport_penalty_from_json(request).unwrap();
        assert_eq!(result.penalty, 0.0);
        assert_eq!(result.orders[1], [2, 0, 1]);
        assert!(
            choice_transport_penalty_from_json(&request.replace("[1,2,0]", "[1,2,1]")).is_err()
        );
        assert!(
            choice_transport_penalty_from_json(&request.replace('}', r#","target":1}"#)).is_err()
        );
        assert!(
            choice_transport_penalty_from_json(&request.replace('}', r#","move_weight":0}"#))
                .is_err()
        );
    }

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
