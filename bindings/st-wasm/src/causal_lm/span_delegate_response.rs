use super::*;
#[path = "span_field_reader.rs"]
mod field;
pub use field::NativeCausalLmSpanFieldReader;
#[path = "span_response_route.rs"]
mod route;
pub use route::{
    NativeCausalLmInstructionPairFit, NativeCausalLmSpanResponseRoute,
    NativeCausalLmSpanResponseRouteFit, NativeCausalLmSpanResponseRouteUpdate,
};
use st_nn::causal_lm::span_delegate_response::{
    DelegateFeatures, NativeCausalLmSpanDelegateFit as Fit,
    NativeCausalLmSpanDelegateResponse as Response,
};

#[wasm_bindgen]
pub struct NativeCausalLmSpanDelegateResponse(Response);
#[wasm_bindgen]
impl NativeCausalLmSpanDelegateResponse {
    #[wasm_bindgen(js_name=fieldReader)]
    pub fn field_reader(
        &self,
        head: &NativeCausalLmBoundRoleArtifact,
        gate: &NativeCausalLmSpanCommandGate,
        policy: &JsString,
        marker: &Uint32Array,
        skip_tokens: &JsValue,
    ) -> Result<NativeCausalLmSpanFieldReader, JsValue> {
        use st_nn::causal_lm::NativeCausalLmSpanFieldReader as Reader;
        let policy =
            small_json::<st_nn::causal_lm::CausalLmSpanQueryPolicy>(policy, "field query policy")?;
        let n = id_count_between(marker, 1, Reader::MAX_MARKER_TOKENS)?;
        let skip = js_u32(skip_tokens, "field start")? as usize;
        Reader::bind(
            &head.0,
            &gate.0,
            &self.0,
            policy,
            &snapshot_ids(id_snapshot(marker, n)?),
            skip,
        )
        .map(NativeCausalLmSpanFieldReader)
        .map_err(js_error)
    }

    #[wasm_bindgen(js_name=instructionPairFit)]
    pub fn instruction_pair_fit(
        &self,
        m: &NativeCausalLm,
        head: &NativeCausalLmBoundRoleArtifact,
        gate: &NativeCausalLmSpanCommandGate,
        policy: &JsString,
        first: &JsValue,
        second: &JsValue,
        max_ticks: &JsValue,
    ) -> Result<NativeCausalLmInstructionPairFit, JsValue> {
        let p =
            small_json::<st_nn::causal_lm::CausalLmSpanQueryPolicy>(policy, "paired query policy")?;
        self.0
            .instruction_pair_fit(
                &m.model,
                &head.0,
                &gate.0,
                p,
                [
                    js_u32(first, "first command")? as usize,
                    js_u32(second, "second command")? as usize,
                ],
                js_u32(max_ticks, "instruction budget")? as usize,
            )
            .map(NativeCausalLmInstructionPairFit)
            .map_err(js_error)
    }
    #[wasm_bindgen(js_name=routeFit)]
    pub fn route_fit(
        &self,
        head: &NativeCausalLmBoundRoleArtifact,
        gate: &NativeCausalLmSpanCommandGate,
        policy: &JsString,
        max_ticks: &JsValue,
    ) -> Result<NativeCausalLmSpanResponseRouteFit, JsValue> {
        let p =
            small_json::<st_nn::causal_lm::CausalLmSpanQueryPolicy>(policy, "paired query policy")?;
        self.0
            .route_fit(
                &head.0,
                &gate.0,
                p,
                js_u32(max_ticks, "threshold budget")? as usize,
            )
            .map(NativeCausalLmSpanResponseRouteFit)
            .map_err(js_error)
    }
    #[wasm_bindgen(js_name=fromJson)]
    pub fn from_json(raw: &JsString, pin: &JsString) -> Result<Self, JsValue> {
        let pin = bounded_json_string_from_js(pin, 71, "delegate response identity")?;
        let raw = bounded_json_string_from_js(
            raw,
            Response::MAX_JSON_BYTES as u64,
            "delegate response recipe",
        )?;
        Response::from_json(raw.as_bytes(), &pin)
            .map(Self)
            .map_err(js_error)
    }
    #[wasm_bindgen(getter,js_name=artifactId)]
    pub fn artifact_id(&self) -> String {
        self.0.artifact_id().to_owned()
    }
    #[wasm_bindgen(js_name=toJson)]
    pub fn to_json(&self) -> Result<String, JsValue> {
        self.0.to_json().map_err(js_error)
    }
    #[wasm_bindgen(js_name=queryGenerator)]
    pub fn query_generator(
        &self,
        head: &NativeCausalLmBoundRoleArtifact,
        gate: &NativeCausalLmSpanCommandGate,
        prefix: &NativeCausalLmBoundRolePrefix,
        suffix: &Uint32Array,
        policy: &JsString,
        horizon: &JsValue,
    ) -> Result<NativeCausalLmSpanQueryGenerator, JsValue> {
        let (n, suffix) = stable_prompt(suffix, 1, WINDOW_IDS)?;
        let p =
            small_json::<st_nn::causal_lm::CausalLmSpanQueryPolicy>(policy, "span query policy")?;
        let h = js_u32(horizon, "generation horizon")? as usize;
        head.0
            .span_query_input_count(&prefix.0, n, p, h)
            .map_err(js_error)?;
        let ids = take_stable_ids(suffix, n)?;
        head.0
            .delegate_response_query_generator(&gate.0, &self.0, &prefix.0, &ids, p, h)
            .map(NativeCausalLmSpanQueryGenerator)
            .map_err(js_error)
    }
}

#[wasm_bindgen]
pub struct NativeCausalLmSpanDelegateFit(pub(super) Fit);
#[wasm_bindgen]
impl NativeCausalLmSpanDelegateFit {
    #[wasm_bindgen(js_name=declareOutputSupport)]
    pub fn declare_output_support(
        &mut self,
        ids: &Uint32Array,
        max_vocab_scores: Option<JsValue>,
    ) -> Result<(), JsValue> {
        let (n, ids) = stable_prompt(ids, 1, Fit::MAX_DECLARED_OUTPUTS)?;
        let budget = max_vocab_scores
            .as_ref()
            .map(|v| js_u32(v, "max_vocab_scores").map(|u| u as usize))
            .transpose()?;
        let ids = take_stable_ids(ids, n)?;
        self.0
            .declare_output_support(&ids, budget)
            .map_err(js_error)
    }
    #[wasm_bindgen(js_name=storageReportJson)]
    pub fn storage_report_json(&self) -> Result<String, JsValue> {
        serde_json::to_string(&self.0.storage_report()).map_err(js_error)
    }
    #[wasm_bindgen(js_name=addAnswer)]
    pub fn add_answer(
        &mut self,
        pre: &NativeCausalLmBoundRolePrefix,
        s: &Uint32Array,
        t: &Uint32Array,
    ) -> Result<usize, JsValue> {
        let (ids, n) = teacher_ids(s, t, |a, b| {
            self.0.input_counts(&pre.0, a, b).map_err(js_error)
        })?;
        let (s, t) = ids.split_at(n);
        self.0.add_answer(&pre.0, s, t).map_err(js_error)
    }
    #[wasm_bindgen(js_name=proposeStep)]
    pub fn propose_step(
        &self,
        max_gain: &JsValue,
        features: &JsString,
    ) -> Result<NativeCausalLmSpanDelegateUpdate, JsValue> {
        let g = max_gain
            .as_f64()
            .ok_or_else(|| js_error("expected numeric delegate gain"))?;
        let mode = DelegateFeatures::parse(&bounded_json_string_from_js(
            features,
            16,
            "delegate features",
        )?)
        .map_err(js_error)?;
        let u = self.0.propose_step(mode, g).map_err(js_error)?;
        Ok(NativeCausalLmSpanDelegateUpdate {
            report: serde_json::to_string(&u.report).map_err(js_error)?,
            response: u.response,
        })
    }
}
#[wasm_bindgen]
pub struct NativeCausalLmSpanDelegateUpdate {
    report: String,
    response: Option<Response>,
}
#[wasm_bindgen]
impl NativeCausalLmSpanDelegateUpdate {
    #[wasm_bindgen(js_name=reportJson)]
    pub fn report_json(&self) -> String {
        self.report.clone()
    }
    #[wasm_bindgen(js_name=takeResponse)]
    pub fn take_response(&mut self) -> Option<NativeCausalLmSpanDelegateResponse> {
        self.response.take().map(NativeCausalLmSpanDelegateResponse)
    }
}
