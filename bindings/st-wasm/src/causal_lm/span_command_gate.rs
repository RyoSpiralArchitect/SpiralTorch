use super::*;
use st_nn::causal_lm::span_command::{NativeCausalLmSpanCommandGate as Gate, SpanCommandMode};
#[path = "span_delegate_response.rs"]
mod delegate;
pub use delegate::{
    NativeCausalLmInstructionPairFit, NativeCausalLmSpanDelegateFit,
    NativeCausalLmSpanDelegateResponse, NativeCausalLmSpanDelegateUpdate,
    NativeCausalLmSpanFieldReader, NativeCausalLmSpanResponseRoute,
    NativeCausalLmSpanResponseRouteFit, NativeCausalLmSpanResponseRouteUpdate,
};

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
    #[wasm_bindgen(js_name=delegateResponseFit)]
    pub fn delegate_response_fit(
        &self,
        head: &NativeCausalLmBoundRoleArtifact,
        policy: &JsString,
    ) -> Result<NativeCausalLmSpanDelegateFit, JsValue> {
        let p =
            small_json::<st_nn::causal_lm::CausalLmSpanQueryPolicy>(policy, "span query policy")?;
        head.0
            .delegate_response_fit(&self.0, p)
            .map(NativeCausalLmSpanDelegateFit)
            .map_err(js_error)
    }
    #[wasm_bindgen(js_name=riskFit)]
    pub fn risk_fit(
        &self,
        head: &NativeCausalLmBoundRoleArtifact,
        policy: &JsString,
        max_ticks: &JsValue,
    ) -> Result<NativeCausalLmSpanCommandRiskFit, JsValue> {
        let p =
            small_json::<st_nn::causal_lm::CausalLmSpanQueryPolicy>(policy, "span query policy")?;
        head.0
            .command_risk_fit(&self.0, p, js_u32(max_ticks, "threshold ticks")? as usize)
            .map(NativeCausalLmSpanCommandRiskFit)
            .map_err(js_error)
    }
    #[wasm_bindgen(js_name=successorFit)]
    pub fn successor_fit(
        &self,
        head: &NativeCausalLmBoundRoleArtifact,
        policy: &JsString,
        max_distance: &JsValue,
        mode: &JsString,
    ) -> Result<NativeCausalLmSpanCommandFit, JsValue> {
        let policy =
            small_json::<st_nn::causal_lm::CausalLmSpanQueryPolicy>(policy, "span query policy")?;
        let mode = SpanCommandMode::parse(&bounded_json_string_from_js(mode, 16, "command mode")?)
            .map_err(js_error)?;
        let distance = max_distance
            .as_f64()
            .ok_or_else(|| js_error("expected numeric command-fit distance"))?;
        head.0
            .command_successor_fit(&self.0, policy, mode, distance)
            .map(NativeCausalLmSpanCommandFit)
            .map_err(js_error)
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
    #[wasm_bindgen(js_name=valueConsensusGenerator)]
    pub fn value_consensus_generator(
        &self,
        head: &NativeCausalLmBoundRoleArtifact,
        prefix: &NativeCausalLmBoundRolePrefix,
        suffix: &Uint32Array,
        policy: &JsString,
        horizon: &JsValue,
        command_error_ticks: &JsValue,
        evidence_error_ticks: &JsValue,
    ) -> Result<NativeCausalLmSpanQueryGenerator, JsValue> {
        let (n, suffix) = stable_prompt(suffix, 1, WINDOW_IDS)?;
        let p =
            small_json::<st_nn::causal_lm::CausalLmSpanQueryPolicy>(policy, "span query policy")?;
        let h = js_u32(horizon, "generation horizon")? as usize;
        let bounds = reliability(command_error_ticks, evidence_error_ticks)?;
        head.0
            .span_query_input_count(&prefix.0, n, p, h)
            .map_err(js_error)?;
        head.0
            .value_consensus_query_generator(
                &self.0,
                bounds,
                &prefix.0,
                &take_stable_ids(suffix, n)?,
                p,
                h,
            )
            .map(NativeCausalLmSpanQueryGenerator)
            .map_err(js_error)
    }
}

fn reliability(
    a: &JsValue,
    b: &JsValue,
) -> Result<st_nn::causal_lm::span_command::SpanValueReliability, JsValue> {
    st_nn::causal_lm::span_command::SpanValueReliability::new(
        js_u32(a, "command error ticks")? as usize,
        js_u32(b, "evidence error ticks")? as usize,
    )
    .map_err(js_error)
}

fn teacher_ids(
    s: &Uint32Array,
    t: &Uint32Array,
    check: impl FnOnce(usize, usize) -> Result<(), JsValue>,
) -> Result<(Vec<usize>, usize), JsValue> {
    // Reject invalid shapes before copying even a memory-backed suffix.
    let n = id_count(s, WINDOW_IDS)?;
    let k = id_count(
        t,
        WINDOW_IDS.min(st_nn::causal_lm::NativeCausalLmSpanCommandFit::MAX_ANSWER),
    )?;
    let memory = wasm_bindgen::memory();
    let s = stable_ids(s, n, &memory)?;
    let t = stable_ids(t, k, &memory)?;
    check(n, k)?;
    Ok((snapshot_ids(super::super::menu_snapshot(&s, n, &t, k)?), n))
}

#[wasm_bindgen]
pub struct NativeCausalLmSpanCommandRiskFit(st_nn::causal_lm::NativeCausalLmSpanCommandRiskFit);

#[wasm_bindgen]
impl NativeCausalLmSpanCommandRiskFit {
    #[wasm_bindgen(js_name=addAnswerJson)]
    pub fn add_answer(
        &mut self,
        prefix: &NativeCausalLmBoundRolePrefix,
        suffix: &Uint32Array,
        targets: &Uint32Array,
    ) -> Result<String, JsValue> {
        let (both, n) = teacher_ids(suffix, targets, |n, k| {
            self.0.input_counts(&prefix.0, n, k).map_err(js_error)
        })?;
        let (s, t) = both.split_at(n);
        let a = self.0.add_answer(&prefix.0, s, t).map_err(js_error)?;
        serde_json::to_string(&a).map_err(js_error)
    }
    #[wasm_bindgen(js_name=proposeDirectionStep)]
    pub fn propose_direction_step(
        &self,
        model: &NativeCausalLm,
        max_norm: &JsValue,
    ) -> Result<NativeCausalLmSpanCommandRiskUpdate, JsValue> {
        let limit = max_norm
            .as_f64()
            .ok_or_else(|| js_error("expected numeric command direction norm"))?;
        let u = self
            .0
            .propose_direction_step(&model.model, limit)
            .map_err(js_error)?;
        Ok(NativeCausalLmSpanCommandRiskUpdate {
            report: serde_json::to_string(&u.report).map_err(js_error)?,
            gate: u.gate,
        })
    }
    #[wasm_bindgen(js_name=proposeDeclarationStep)]
    pub fn propose_declaration_step(
        &self,
        model: &NativeCausalLm,
        max_norm: &JsValue,
    ) -> Result<NativeCausalLmSpanCommandRiskUpdate, JsValue> {
        let limit = max_norm
            .as_f64()
            .ok_or_else(|| js_error("expected numeric command direction norm"))?;
        let u = self
            .0
            .propose_declaration_step(&model.model, limit)
            .map_err(js_error)?;
        Ok(NativeCausalLmSpanCommandRiskUpdate {
            report: serde_json::to_string(&u.report).map_err(js_error)?,
            gate: u.gate,
        })
    }
    #[wasm_bindgen(js_name=enableValueContrast)]
    pub fn enable_value_contrast(&mut self) -> Result<(), JsValue> {
        self.0.enable_value_contrast().map_err(js_error)
    }
    #[wasm_bindgen(js_name=proposeValueStep)]
    pub fn propose_value_step(
        &self,
        model: &NativeCausalLm,
        max_norm: &JsValue,
    ) -> Result<NativeCausalLmSpanCommandRiskUpdate, JsValue> {
        let limit = max_norm
            .as_f64()
            .ok_or_else(|| js_error("expected numeric command direction norm"))?;
        let u = self
            .0
            .propose_value_step(&model.model, limit)
            .map_err(js_error)?;
        Ok(NativeCausalLmSpanCommandRiskUpdate {
            report: serde_json::to_string(&u.report).map_err(js_error)?,
            gate: u.gate,
        })
    }
    #[wasm_bindgen(js_name=proposeValueMarginStep)]
    pub fn propose_value_margin_step(
        &self,
        model: &NativeCausalLm,
        max_norm: &JsValue,
        margin_ticks: &JsValue,
    ) -> Result<NativeCausalLmSpanCommandRiskUpdate, JsValue> {
        let limit = max_norm
            .as_f64()
            .ok_or_else(|| js_error("expected numeric command direction norm"))?;
        let u = self
            .0
            .propose_value_margin_step(
                &model.model,
                limit,
                js_u32(margin_ticks, "score margin ticks")? as usize,
            )
            .map_err(js_error)?;
        Ok(NativeCausalLmSpanCommandRiskUpdate {
            report: serde_json::to_string(&u.report).map_err(js_error)?,
            gate: u.gate,
        })
    }
    #[wasm_bindgen(js_name=proposeValueReliabilityStep)]
    pub fn propose_value_reliability_step(
        &self,
        model: &NativeCausalLm,
        max_norm: &JsValue,
        command_error_ticks: &JsValue,
        evidence_error_ticks: &JsValue,
    ) -> Result<NativeCausalLmSpanCommandRiskUpdate, JsValue> {
        let limit = max_norm
            .as_f64()
            .ok_or_else(|| js_error("expected numeric command direction norm"))?;
        let u = self
            .0
            .propose_value_reliability_step(
                &model.model,
                limit,
                reliability(command_error_ticks, evidence_error_ticks)?,
            )
            .map_err(js_error)?;
        Ok(NativeCausalLmSpanCommandRiskUpdate {
            report: serde_json::to_string(&u.report).map_err(js_error)?,
            gate: u.gate,
        })
    }
    #[wasm_bindgen(js_name=proposeStep)]
    pub fn propose_step(&self) -> Result<NativeCausalLmSpanCommandRiskUpdate, JsValue> {
        let u = self.0.propose_step().map_err(js_error)?;
        Ok(NativeCausalLmSpanCommandRiskUpdate {
            report: serde_json::to_string(&u.report).map_err(js_error)?,
            gate: u.gate,
        })
    }
}

#[wasm_bindgen]
pub struct NativeCausalLmSpanCommandRiskUpdate {
    report: String,
    gate: Option<Gate>,
}
#[wasm_bindgen]
impl NativeCausalLmSpanCommandRiskUpdate {
    #[wasm_bindgen(js_name=reportJson)]
    pub fn report_json(&self) -> String {
        self.report.clone()
    }
    #[wasm_bindgen(js_name=takeGate)]
    pub fn take_gate(&mut self) -> Option<NativeCausalLmSpanCommandGate> {
        self.gate.take().map(NativeCausalLmSpanCommandGate)
    }
}
#[wasm_bindgen]
pub struct NativeCausalLmSpanCommandFit(st_nn::causal_lm::NativeCausalLmSpanCommandFit);

#[wasm_bindgen]
impl NativeCausalLmSpanCommandFit {
    #[wasm_bindgen(js_name=addAnswerJson)]
    pub fn add_answer(
        &mut self,
        prefix: &NativeCausalLmBoundRolePrefix,
        suffix: &Uint32Array,
        targets: &Uint32Array,
    ) -> Result<String, JsValue> {
        let (both, n) = teacher_ids(suffix, targets, |n, k| {
            self.0.input_counts(&prefix.0, n, k).map_err(js_error)
        })?;
        let (s, t) = both.split_at(n);
        let a = self.0.add_answer(&prefix.0, s, t).map_err(js_error)?;
        serde_json::to_string(&a).map_err(js_error)
    }
    #[wasm_bindgen(js_name=proposeStep)]
    pub fn propose_step(&self) -> Result<NativeCausalLmBoundRoleReleaseUpdate, JsValue> {
        let u = self.0.propose_step().map_err(js_error)?;
        NativeCausalLmBoundRoleReleaseUpdate::new(&u.report, u.artifact)
    }
}
