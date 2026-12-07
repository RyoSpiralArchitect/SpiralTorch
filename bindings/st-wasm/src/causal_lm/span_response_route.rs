use super::*;
use st_nn::causal_lm::span_response_route::{
    NativeCausalLmSpanResponseRoute as Route, NativeCausalLmSpanResponseRouteFit as Fit,
};

#[wasm_bindgen]
pub struct NativeCausalLmInstructionPairFit(
    pub(super) st_nn::causal_lm::span_response_route::NativeCausalLmInstructionPairFit,
);
#[wasm_bindgen]
impl NativeCausalLmInstructionPairFit {
    #[wasm_bindgen(js_name=addChoicePairJson)]
    pub fn add_choice_pair(
        &mut self,
        pre: &NativeCausalLmBoundRolePrefix,
        tail: &Uint32Array,
        a: &Uint32Array,
        b: &Uint32Array,
        first: &JsValue,
        second: &JsValue,
    ) -> Result<String, JsValue> {
        let choice = [
            js_u32(first, "first alternative index")? as usize,
            js_u32(second, "second alternative index")? as usize,
        ];
        let (n, i, j) = (
            id_count(tail, WINDOW_IDS)?,
            id_count(a, WINDOW_IDS)?,
            id_count(b, WINDOW_IDS)?,
        );
        self.0
            .choice_input_counts(&pre.0, n, i, j, choice)
            .map_err(js_error)?;
        let result = self
            .0
            .add_choice_pair(
                &pre.0,
                &snapshot_ids(id_snapshot(tail, n)?),
                &snapshot_ids(id_snapshot(a, i)?),
                &snapshot_ids(id_snapshot(b, j)?),
                choice,
            )
            .map_err(js_error)?;
        serde_json::to_string(&result).map_err(js_error)
    }
    #[wasm_bindgen(js_name=addPairJson)]
    pub fn add_pair(
        &mut self,
        pre: &NativeCausalLmBoundRolePrefix,
        tail: &Uint32Array,
        first: &Uint32Array,
        second: &Uint32Array,
    ) -> Result<String, JsValue> {
        let (n, a, b) = (
            id_count(tail, WINDOW_IDS)?,
            id_count(first, WINDOW_IDS)?,
            id_count(second, WINDOW_IDS)?,
        );
        self.0.input_counts(&pre.0, n, a, b).map_err(js_error)?;
        let r = self
            .0
            .add_pair(
                &pre.0,
                &snapshot_ids(id_snapshot(tail, n)?),
                &snapshot_ids(id_snapshot(first, a)?),
                &snapshot_ids(id_snapshot(second, b)?),
            )
            .map_err(js_error)?;
        serde_json::to_string(&r).map_err(js_error)
    }
    #[wasm_bindgen(js_name=proposeStep)]
    pub fn propose_step(
        &self,
        objective: &JsString,
    ) -> Result<NativeCausalLmSpanResponseRouteUpdate, JsValue> {
        let text = bounded_json_string_from_js(objective, 8, "instruction fit objective")?;
        let kind = st_nn::causal_lm::span_response_route::InstructionObjective::parse(&text)
            .map_err(js_error)?;
        let r = self.0.propose_step(kind).map_err(js_error)?;
        Ok(NativeCausalLmSpanResponseRouteUpdate {
            report: serde_json::to_string(&r.report).map_err(js_error)?,
            route: Some(r.route),
        })
    }
}
#[wasm_bindgen]
pub struct NativeCausalLmSpanResponseRouteFit(pub(super) Fit);
#[wasm_bindgen]
impl NativeCausalLmSpanResponseRouteFit {
    #[wasm_bindgen(js_name=enableValueContrast)]
    pub fn enable_value_contrast(&mut self) -> Result<(), JsValue> {
        self.0.enable_value_contrast().map_err(js_error)
    }
    #[wasm_bindgen(js_name=proposeValueStep)]
    pub fn propose_value_step(
        &self,
        m: &NativeCausalLm,
        max_norm: &JsValue,
    ) -> Result<NativeCausalLmSpanResponseRouteUpdate, JsValue> {
        let limit = max_norm
            .as_f64()
            .ok_or_else(|| js_error("expected numeric source-value norm"))?;
        let u = self
            .0
            .propose_value_step(&m.model, limit)
            .map_err(js_error)?;
        Ok(NativeCausalLmSpanResponseRouteUpdate {
            report: serde_json::to_string(&u.report).map_err(js_error)?,
            route: Some(u.route),
        })
    }
    #[wasm_bindgen(js_name=proposeValueReliabilityStep)]
    pub fn propose_value_reliability_step(
        &self,
        m: &NativeCausalLm,
        max_norm: &JsValue,
        command: &JsValue,
        evidence: &JsValue,
    ) -> Result<NativeCausalLmSpanResponseRouteUpdate, JsValue> {
        let limit = max_norm
            .as_f64()
            .ok_or_else(|| js_error("expected numeric source-value norm"))?;
        let u = self
            .0
            .propose_value_reliability_step(&m.model, limit, reliability(command, evidence)?)
            .map_err(js_error)?;
        Ok(NativeCausalLmSpanResponseRouteUpdate {
            report: serde_json::to_string(&u.report).map_err(js_error)?,
            route: Some(u.route),
        })
    }
    #[wasm_bindgen(js_name=addAnswerJson)]
    pub fn add_answer_json(
        &mut self,
        pre: &NativeCausalLmBoundRolePrefix,
        suffix: &Uint32Array,
        targets: &Uint32Array,
    ) -> Result<String, JsValue> {
        let (both, n) = teacher_ids(suffix, targets, |n, k| {
            self.0.input_counts(&pre.0, n, k).map_err(js_error)
        })?;
        let (s, t) = both.split_at(n);
        let a = self.0.add_answer(&pre.0, s, t).map_err(js_error)?;
        serde_json::to_string(&a).map_err(js_error)
    }
    #[wasm_bindgen(js_name=proposeStep)]
    pub fn propose_step(&self) -> Result<NativeCausalLmSpanResponseRouteUpdate, JsValue> {
        let u = self.0.propose_step().map_err(js_error)?;
        Ok(NativeCausalLmSpanResponseRouteUpdate {
            report: serde_json::to_string(&u.report).map_err(js_error)?,
            route: Some(u.route),
        })
    }
}
#[wasm_bindgen]
pub struct NativeCausalLmSpanResponseRouteUpdate {
    report: String,
    route: Option<Route>,
}
#[wasm_bindgen]
impl NativeCausalLmSpanResponseRouteUpdate {
    #[wasm_bindgen(js_name=reportJson)]
    pub fn report_json(&self) -> String {
        self.report.clone()
    }
    #[wasm_bindgen(js_name=takeRoute)]
    pub fn take_route(&mut self) -> Option<NativeCausalLmSpanResponseRoute> {
        self.route.take().map(NativeCausalLmSpanResponseRoute)
    }
}
#[wasm_bindgen]
pub struct NativeCausalLmSpanResponseRoute(Route);
#[wasm_bindgen]
impl NativeCausalLmSpanResponseRoute {
    #[wasm_bindgen(js_name=fromJson)]
    pub fn from_json(
        head: &NativeCausalLmBoundRoleArtifact,
        gate: &NativeCausalLmSpanCommandGate,
        response: &NativeCausalLmSpanDelegateResponse,
        payload: &JsString,
        pin: &JsString,
    ) -> Result<Self, JsValue> {
        let id = bounded_json_string_from_js(pin, 71, "paired route identity")?;
        let raw = bounded_json_string_from_js(
            payload,
            Route::MAX_JSON_BYTES as u64,
            "paired route recipe",
        )?;
        Route::from_json(&head.0, &gate.0, &response.0, raw.as_bytes(), &id)
            .map(Self)
            .map_err(js_error)
    }
    #[wasm_bindgen(js_name=fromModelJson)]
    pub fn from_model_json(
        m: &NativeCausalLm,
        head: &NativeCausalLmBoundRoleArtifact,
        gate: &NativeCausalLmSpanCommandGate,
        response: &NativeCausalLmSpanDelegateResponse,
        payload: &JsString,
        pin: &JsString,
    ) -> Result<Self, JsValue> {
        let id = bounded_json_string_from_js(pin, 71, "paired route identity")?;
        let raw = bounded_json_string_from_js(
            payload,
            Route::MAX_JSON_BYTES as u64,
            "paired route recipe",
        )?;
        Route::from_model_json(&m.model, &head.0, &gate.0, &response.0, raw.as_bytes(), &id)
            .map(Self)
            .map_err(js_error)
    }
    #[wasm_bindgen(getter,js_name=artifactId)]
    pub fn artifact_id(&self) -> String {
        self.0.artifact_id().into()
    }
    #[wasm_bindgen(js_name=toJson)]
    pub fn to_json(&self) -> Result<String, JsValue> {
        self.0.to_json().map_err(js_error)
    }
    #[wasm_bindgen(js_name=comparisonCacheBudgetJson)]
    pub fn comparison_cache_budget_json(
        &self,
        pre: &NativeCausalLmBoundRolePrefix,
        n: &JsValue,
        h: &JsValue,
    ) -> Result<String, JsValue> {
        let b = self
            .0
            .comparison_cache_budget(
                &pre.0,
                js_u32(n, "suffix length")? as usize,
                js_u32(h, "horizon")? as usize,
            )
            .map_err(js_error)?;
        serde_json::to_string(&b).map_err(js_error)
    }
    #[wasm_bindgen(js_name=compareResponseJson)]
    pub fn compare_response_json(
        &self,
        pre: &NativeCausalLmBoundRolePrefix,
        suffix: &Uint32Array,
        h: &JsValue,
        cap: &JsValue,
        hashes: &JsValue,
    ) -> Result<String, JsValue> {
        let h = js_u32(h, "horizon")? as usize;
        let cap = js_u32(cap, "two-frontier cache cap")? as usize;
        let hashes = hashes
            .as_bool()
            .ok_or_else(|| js_error("expected boolean hash flag"))?;
        let n = id_count(suffix, WINDOW_IDS)?;
        self.0
            .admit_comparison(&pre.0, n, h, cap, hashes)
            .map_err(js_error)?;
        let r = self
            .0
            .compare_response(
                &pre.0,
                &snapshot_ids(id_snapshot(suffix, n)?),
                h,
                cap,
                hashes,
            )
            .map_err(js_error)?;
        serde_json::to_string(&r).map_err(js_error)
    }
    #[wasm_bindgen(js_name=queryWithoutResponse)]
    pub fn query_without_response(
        &self,
        pre: &NativeCausalLmBoundRolePrefix,
        suffix: &Uint32Array,
        h: &JsValue,
    ) -> Result<NativeCausalLmSpanQueryGenerator, JsValue> {
        let h = js_u32(h, "horizon")? as usize;
        let n = id_count(suffix, WINDOW_IDS)?;
        self.0.input_count(&pre.0, n, h).map_err(js_error)?;
        self.0
            .query_without_response(&pre.0, &snapshot_ids(id_snapshot(suffix, n)?), h)
            .map(NativeCausalLmSpanQueryGenerator)
            .map_err(js_error)
    }
    #[wasm_bindgen(js_name=queryGenerator)]
    pub fn query_generator(
        &self,
        pre: &NativeCausalLmBoundRolePrefix,
        suffix: &Uint32Array,
        horizon: &JsValue,
    ) -> Result<NativeCausalLmSpanQueryGenerator, JsValue> {
        let step = js_u32(horizon, "generation horizon")? as usize;
        let n = id_count(suffix, WINDOW_IDS)?;
        self.0.input_count(&pre.0, n, step).map_err(js_error)?;
        self.0
            .query_generator(&pre.0, &snapshot_ids(id_snapshot(suffix, n)?), step)
            .map(NativeCausalLmSpanQueryGenerator)
            .map_err(js_error)
    }
}
