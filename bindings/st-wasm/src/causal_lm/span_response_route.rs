use super::*;
use st_nn::causal_lm::span_response_route::NativeCausalLmProjectedOnsetFit as OnsetFit;
use st_nn::causal_lm::span_response_route::{
    NativeCausalLmInstructionCandidateScan as Scan, NativeCausalLmSpanResponseRoute as Route,
    NativeCausalLmSpanResponseRouteFit as Fit,
};

#[wasm_bindgen]
pub struct NativeCausalLmProjectedContinuationFit(
    st_nn::causal_lm::span_response_route::NativeCausalLmProjectedContinuationFit,
);
#[wasm_bindgen]
impl NativeCausalLmProjectedContinuationFit {
    #[wasm_bindgen(js_name=addAnswer)]
    pub fn add_answer(
        &mut self,
        pre: &NativeCausalLmBoundRolePrefix,
        suffix: &Uint32Array,
        targets: &Uint32Array,
    ) -> Result<usize, JsValue> {
        let (ids, n) = teacher_ids(suffix, targets, |n, k| {
            self.0.input_counts(&pre.0, n, k).map_err(js_error)
        })?;
        let (s, t) = ids.split_at(n);
        self.0.add_answer(&pre.0, s, t).map_err(js_error)
    }
    #[wasm_bindgen(js_name=proposeJson)]
    pub fn propose_json(&self, mode: &JsString) -> Result<String, JsValue> {
        let name = bounded_json_string_from_js(mode, 32, "continuation mode")?;
        let mode =
            st_nn::causal_lm::span_response_route::CausalLmProjectedContinuationMode::parse(&name)
                .map_err(js_error)?;
        serde_json::to_string(&self.0.propose(mode).map_err(js_error)?).map_err(js_error)
    }
}

#[wasm_bindgen]
pub struct NativeCausalLmProjectedStopFit(
    st_nn::causal_lm::span_response_route::NativeCausalLmProjectedStopFit,
);
#[wasm_bindgen]
impl NativeCausalLmProjectedStopFit {
    #[wasm_bindgen(js_name=addAnswer)]
    pub fn add_answer(
        &mut self,
        pre: &NativeCausalLmBoundRolePrefix,
        suffix: &Uint32Array,
        targets: &Uint32Array,
    ) -> Result<usize, JsValue> {
        let (ids, n) = teacher_ids(suffix, targets, |n, k| {
            self.0.input_counts(&pre.0, n, k).map_err(js_error)
        })?;
        let (s, t) = ids.split_at(n);
        self.0.add_answer(&pre.0, s, t).map_err(js_error)
    }
    #[wasm_bindgen(js_name=proposeJson)]
    pub fn propose_json(&self) -> Result<String, JsValue> {
        serde_json::to_string(&self.0.propose().map_err(js_error)?).map_err(js_error)
    }
}
#[wasm_bindgen]
pub struct NativeCausalLmProjectedOnsetFit(OnsetFit);
#[wasm_bindgen]
impl NativeCausalLmProjectedOnsetFit {
    #[wasm_bindgen(js_name=addFirst)]
    pub fn add_first(
        &mut self,
        pre: &NativeCausalLmBoundRolePrefix,
        suffix: &Uint32Array,
        target: &JsValue,
    ) -> Result<bool, JsValue> {
        let (n, suffix) = stable_prompt(suffix, 1, WINDOW_IDS)?;
        self.0.input_count(&pre.0, n).map_err(js_error)?;
        let target = js_u32(target, "first target")? as usize;
        self.0
            .add_first(&pre.0, &take_stable_ids(suffix, n)?, target)
            .map_err(js_error)
    }
    #[wasm_bindgen(js_name=proposeJson)]
    pub fn propose_json(&self) -> Result<String, JsValue> {
        serde_json::to_string(&self.0.propose().map_err(js_error)?).map_err(js_error)
    }
}

#[wasm_bindgen]
pub struct NativeCausalLmInstructionCandidateScan(Scan);
#[wasm_bindgen]
impl NativeCausalLmInstructionCandidateScan {
    pub fn refresh(&mut self, fit: &NativeCausalLmInstructionPairFit) -> Result<usize, JsValue> {
        self.0.refresh(&fit.0).map_err(js_error)
    }

    pub fn consider(
        &mut self,
        pre: &NativeCausalLmBoundRolePrefix,
        tail: &Uint32Array,
    ) -> Result<usize, JsValue> {
        let (n, tail) = stable_prompt(tail, 1, Scan::MAX_QUERY_TOKENS - 1)?;
        self.0.input_count(&pre.0, n).map_err(js_error)?;
        self.0
            .consider(&pre.0, &take_stable_ids(tail, n)?)
            .map_err(js_error)
    }
    #[wasm_bindgen(js_name=rankingJson)]
    pub fn ranking_json(&self) -> Result<String, JsValue> {
        serde_json::to_string(&self.0.ranking()).map_err(js_error)
    }
}

#[wasm_bindgen]
pub struct NativeCausalLmInstructionPairFit(
    pub(super) st_nn::causal_lm::span_response_route::NativeCausalLmInstructionPairFit,
);
#[wasm_bindgen]
pub struct CausalLmInstructionFitCheckpoint {
    payload: String,
    id: String,
}

#[wasm_bindgen]
impl CausalLmInstructionFitCheckpoint {
    #[wasm_bindgen(getter)]
    pub fn payload(&self) -> String {
        self.payload.clone()
    }
    #[wasm_bindgen(getter)]
    pub fn id(&self) -> String {
        self.id.clone()
    }
}

#[wasm_bindgen]
impl NativeCausalLmInstructionPairFit {
    #[wasm_bindgen(js_name=optimalCandidateScan)]
    pub fn optimal_candidate_scan(
        &self,
        objective: &JsString,
    ) -> Result<NativeCausalLmInstructionCandidateScan, JsValue> {
        let text = bounded_json_string_from_js(objective, 8, "instruction fit objective")?;
        let kind = st_nn::causal_lm::span_response_route::InstructionObjective::parse(&text)
            .map_err(js_error)?;
        self.0
            .optimal_candidate_scan(kind)
            .map(NativeCausalLmInstructionCandidateScan)
            .map_err(js_error)
    }

    #[wasm_bindgen(js_name=candidateScan)]
    pub fn candidate_scan(
        &self,
        objective: &JsString,
    ) -> Result<NativeCausalLmInstructionCandidateScan, JsValue> {
        let text = bounded_json_string_from_js(objective, 8, "instruction fit objective")?;
        let kind = st_nn::causal_lm::span_response_route::InstructionObjective::parse(&text)
            .map_err(js_error)?;
        self.0
            .candidate_scan(kind)
            .map(NativeCausalLmInstructionCandidateScan)
            .map_err(js_error)
    }

    pub fn checkpoint(&self) -> Result<CausalLmInstructionFitCheckpoint, JsValue> {
        let (payload, id) = self.0.checkpoint_with_id().map_err(js_error)?;
        Ok(CausalLmInstructionFitCheckpoint { payload, id })
    }

    #[wasm_bindgen(js_name=restoreCheckpoint)]
    pub fn restore_checkpoint(
        &mut self,
        payload: &JsString,
        expected_id: &JsString,
    ) -> Result<(), JsValue> {
        use st_nn::causal_lm::span_response_route::NativeCausalLmInstructionPairFit as PairFit;
        let raw = bounded_json_string_from_js(
            payload,
            PairFit::MAX_CHECKPOINT_BYTES as u64,
            "instruction pair checkpoint",
        )?;
        let pin = bounded_json_string_from_js(expected_id, 71, "instruction pair checkpoint ID")?;
        self.0
            .restore_checkpoint(raw.as_bytes(), &pin)
            .map_err(js_error)
    }

    #[wasm_bindgen(js_name=choicePairCacheValues)]
    pub fn choice_pair_cache_values(
        &self,
        pre: &NativeCausalLmBoundRolePrefix,
        tail: &JsValue,
        a: &JsValue,
        b: &JsValue,
    ) -> Result<usize, JsValue> {
        self.0
            .choice_pair_cache_values(
                &pre.0,
                js_u32(tail, "tail tokens")? as usize,
                js_u32(a, "first answer tokens")? as usize,
                js_u32(b, "second answer tokens")? as usize,
            )
            .map_err(js_error)
    }

    #[allow(clippy::too_many_arguments)]
    #[wasm_bindgen(js_name=addSharedChoicePairJson)]
    pub fn add_shared_choice_pair(
        &mut self,
        pre: &NativeCausalLmBoundRolePrefix,
        tail: &Uint32Array,
        a: &Uint32Array,
        b: &Uint32Array,
        first: &JsValue,
        second: &JsValue,
        cap: &JsValue,
    ) -> Result<String, JsValue> {
        self.collect_choice(
            pre,
            tail,
            [a, b],
            [first, second],
            Some(js_u32(cap, "pair cache values")? as usize),
        )
    }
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
        self.collect_choice(pre, tail, [a, b], [first, second], None)
    }
    #[wasm_bindgen(js_name=addPairJson)]
    pub fn add_pair(
        &mut self,
        pre: &NativeCausalLmBoundRolePrefix,
        tail: &Uint32Array,
        first: &Uint32Array,
        second: &Uint32Array,
    ) -> Result<String, JsValue> {
        let [(n, tail), (a, first), (b, second)] = stable_pair_inputs(tail, first, second, None)?;
        self.0.input_counts(&pre.0, n, a, b).map_err(js_error)?;
        let r = self
            .0
            .add_pair(
                &pre.0,
                &take_stable_ids(tail, n)?,
                &take_stable_ids(first, a)?,
                &take_stable_ids(second, b)?,
            )
            .map_err(js_error)?;
        serde_json::to_string(&r).map_err(js_error)
    }
    #[wasm_bindgen(js_name=proposeStep)]
    pub fn propose_step(
        &self,
        objective: &JsString,
    ) -> Result<NativeCausalLmSpanResponseRouteUpdate, JsValue> {
        self.select_step(objective, None)
    }
    #[wasm_bindgen(js_name=proposeStableStep)]
    pub fn propose_stable_step(
        &self,
        objective: &JsString,
        radius_ticks: &JsValue,
    ) -> Result<NativeCausalLmSpanResponseRouteUpdate, JsValue> {
        self.select_step(
            objective,
            Some(js_u32(radius_ticks, "instruction margin radius")? as usize),
        )
    }
    #[wasm_bindgen(js_name=pairHoldoutJson)]
    pub fn pair_holdout_json(
        &self,
        objective: &JsString,
        radius_ticks: &JsValue,
    ) -> Result<String, JsValue> {
        let text = bounded_json_string_from_js(objective, 8, "instruction fit objective")?;
        let kind = st_nn::causal_lm::span_response_route::InstructionObjective::parse(&text)
            .map_err(js_error)?;
        let radius = js_u32(radius_ticks, "instruction margin radius")? as usize;
        serde_json::to_string(&self.0.pair_holdout(kind, radius).map_err(js_error)?)
            .map_err(js_error)
    }
    #[wasm_bindgen(js_name=proposeCrossFitStep)]
    pub fn propose_cross_fit_step(
        &self,
        objective: &JsString,
    ) -> Result<NativeCausalLmSpanResponseRouteUpdate, JsValue> {
        let text = bounded_json_string_from_js(objective, 8, "instruction fit objective")?;
        let kind = st_nn::causal_lm::span_response_route::InstructionObjective::parse(&text)
            .map_err(js_error)?;
        let result = self.0.propose_cross_fit_step(kind).map_err(js_error)?;
        Ok(NativeCausalLmSpanResponseRouteUpdate {
            report: serde_json::to_string(&result.report).map_err(js_error)?,
            route: Some(result.route),
        })
    }
}
impl NativeCausalLmInstructionPairFit {
    fn select_step(
        &self,
        objective: &JsString,
        radius: Option<usize>,
    ) -> Result<NativeCausalLmSpanResponseRouteUpdate, JsValue> {
        let text = bounded_json_string_from_js(objective, 8, "instruction fit objective")?;
        let kind = st_nn::causal_lm::span_response_route::InstructionObjective::parse(&text)
            .map_err(js_error)?;
        let r = match radius {
            Some(r) => self.0.propose_stable_step(kind, r),
            None => self.0.propose_step(kind),
        }
        .map_err(js_error)?;
        Ok(NativeCausalLmSpanResponseRouteUpdate {
            report: serde_json::to_string(&r.report).map_err(js_error)?,
            route: Some(r.route),
        })
    }
}
// Reject every invalid length before snapshotting even the first alias. Then
// protect all three views before model admission can grow linear memory.
fn stable_pair_inputs(
    tail: &Uint32Array,
    a: &Uint32Array,
    b: &Uint32Array,
    shared_cap: Option<usize>,
) -> Result<[(usize, Uint32Array); 3], JsValue> {
    let max = st_nn::causal_lm::NativeCausalLmSpanCommandFit::MAX_ANSWER;
    let n = id_count(tail, WINDOW_IDS)?;
    let i = id_count(a, max)?;
    let j = id_count(b, max)?;
    // Each frontier includes the command, tail and all but the last answer
    // token. Even ignoring the prefix, each step needs a key and a value.
    // The full model-specific quote follows once memory aliases are stable.
    if shared_cap.is_some_and(|cap| cap < 2 * (2 * n + i + j)) {
        return Err(js_error("shared choice exceeds two-frontier cache budget"));
    }
    let memory = wasm_bindgen::memory();
    Ok([
        (n, stable_ids(tail, n, &memory)?),
        (i, stable_ids(a, i, &memory)?),
        (j, stable_ids(b, j, &memory)?),
    ])
}

impl NativeCausalLmInstructionPairFit {
    fn collect_choice(
        &mut self,
        pre: &NativeCausalLmBoundRolePrefix,
        tail: &Uint32Array,
        [a, b]: [&Uint32Array; 2],
        [first, second]: [&JsValue; 2],
        cap: Option<usize>,
    ) -> Result<String, JsValue> {
        let choice = [
            js_u32(first, "first alternative index")? as usize,
            js_u32(second, "second alternative index")? as usize,
        ];
        if choice.iter().any(|&value| value > 1) {
            return Err(js_error("complete-choice indices must be 0 or 1"));
        }
        let [(n, tail), (i, a), (j, b)] = stable_pair_inputs(tail, a, b, cap)?;
        match cap {
            Some(c) => self
                .0
                .shared_choice_input_counts(&pre.0, n, i, j, choice, c),
            None => self.0.choice_input_counts(&pre.0, n, i, j, choice),
        }
        .map_err(js_error)?;
        let (tail, a, b) = (
            take_stable_ids(tail, n)?,
            take_stable_ids(a, i)?,
            take_stable_ids(b, j)?,
        );
        let result = match cap {
            Some(c) => self
                .0
                .add_shared_choice_pair(&pre.0, &tail, &a, &b, choice, c),
            None => self.0.add_choice_pair(&pre.0, &tail, &a, &b, choice),
        }
        .map_err(js_error)?;
        serde_json::to_string(&result).map_err(js_error)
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
pub struct NativeCausalLmSpanResponseRoute(pub(super) Route);
#[wasm_bindgen]
impl NativeCausalLmSpanResponseRoute {
    #[wasm_bindgen(js_name=projectedContinuationFit)]
    pub fn projected_continuation_fit(
        &self,
        stop: &JsString,
        pin: &JsString,
        ticks: &Uint32Array,
    ) -> Result<NativeCausalLmProjectedContinuationFit, JsValue> {
        let n = id_count(ticks, OnsetFit::MAX_GRID)?;
        let grid = snapshot_ids(id_snapshot(ticks, n)?)
            .into_iter()
            .map(u16::try_from)
            .collect::<Result<Vec<_>, _>>()
            .map_err(js_error)?;
        let raw = bounded_json_string_from_js(stop, Route::MAX_STOP_BYTES as u64, "stop recipe")?;
        let id = bounded_json_string_from_js(pin, 71, "stop identity")?;
        self.0
            .projected_continuation_fit(raw.as_bytes(), &id, &grid)
            .map(NativeCausalLmProjectedContinuationFit)
            .map_err(js_error)
    }
    #[wasm_bindgen(js_name=projectedContinuationGenerator)]
    pub fn projected_continuation_generator(
        &self,
        pre: &NativeCausalLmBoundRolePrefix,
        suffix: &Uint32Array,
        h: &JsValue,
        recipe: &JsString,
        pin: &JsString,
    ) -> Result<NativeCausalLmSpanQueryGenerator, JsValue> {
        let (n, suffix) = stable_prompt(suffix, 1, WINDOW_IDS)?;
        let h = js_u32(h, "continuation horizon")? as usize;
        self.0.input_count(&pre.0, n, h).map_err(js_error)?;
        let raw = bounded_json_string_from_js(
            recipe,
            Route::MAX_CONTINUATION_BYTES as u64,
            "continuation recipe",
        )?;
        let id = bounded_json_string_from_js(pin, 71, "continuation identity")?;
        self.0
            .projected_continuation_generator(
                &pre.0,
                &take_stable_ids(suffix, n)?,
                h,
                raw.as_bytes(),
                &id,
            )
            .map(NativeCausalLmSpanQueryGenerator)
            .map_err(js_error)
    }
    #[wasm_bindgen(js_name=projectedContinuationTeacherJson)]
    pub fn projected_continuation_teacher(
        &self,
        pre: &NativeCausalLmBoundRolePrefix,
        suffix: &Uint32Array,
        targets: &Uint32Array,
        recipe: &JsString,
        pin: &JsString,
    ) -> Result<String, JsValue> {
        let (ids, n) = teacher_ids(suffix, targets, |n, k| {
            self.0.teacher_counts(&pre.0, n, k).map_err(js_error)
        })?;
        let raw = bounded_json_string_from_js(
            recipe,
            Route::MAX_CONTINUATION_BYTES as u64,
            "continuation recipe",
        )?;
        let id = bounded_json_string_from_js(pin, 71, "continuation identity")?;
        let (s, t) = ids.split_at(n);
        serde_json::to_string(
            &self
                .0
                .projected_continuation_teacher(&pre.0, s, t, raw.as_bytes(), &id)
                .map_err(js_error)?,
        )
        .map_err(js_error)
    }

    #[wasm_bindgen(js_name=projectedStopFit)]
    pub fn projected_stop_fit(
        &self,
        onset: &JsString,
        pin: &JsString,
        ticks: &Uint32Array,
    ) -> Result<NativeCausalLmProjectedStopFit, JsValue> {
        let n = id_count(ticks, OnsetFit::MAX_GRID)?;
        let grid = snapshot_ids(id_snapshot(ticks, n)?)
            .into_iter()
            .map(u16::try_from)
            .collect::<Result<Vec<_>, _>>()
            .map_err(js_error)?;
        let raw =
            bounded_json_string_from_js(onset, Route::MAX_ONSET_BYTES as u64, "onset recipe")?;
        let id = bounded_json_string_from_js(pin, 71, "onset identity")?;
        self.0
            .projected_stop_fit(raw.as_bytes(), &id, &grid)
            .map(NativeCausalLmProjectedStopFit)
            .map_err(js_error)
    }
    #[wasm_bindgen(js_name=projectedStopGenerator)]
    pub fn projected_stop_generator(
        &self,
        pre: &NativeCausalLmBoundRolePrefix,
        suffix: &Uint32Array,
        h: &JsValue,
        recipe: &JsString,
        pin: &JsString,
    ) -> Result<NativeCausalLmSpanQueryGenerator, JsValue> {
        let (n, suffix) = stable_prompt(suffix, 1, WINDOW_IDS)?;
        let h = js_u32(h, "stop horizon")? as usize;
        self.0.input_count(&pre.0, n, h).map_err(js_error)?;
        let raw = bounded_json_string_from_js(recipe, Route::MAX_STOP_BYTES as u64, "stop recipe")?;
        let id = bounded_json_string_from_js(pin, 71, "stop identity")?;
        self.0
            .projected_stop_generator(&pre.0, &take_stable_ids(suffix, n)?, h, raw.as_bytes(), &id)
            .map(NativeCausalLmSpanQueryGenerator)
            .map_err(js_error)
    }
    #[wasm_bindgen(js_name=projectedStopTeacherJson)]
    pub fn projected_stop_teacher(
        &self,
        pre: &NativeCausalLmBoundRolePrefix,
        suffix: &Uint32Array,
        targets: &Uint32Array,
        recipe: &JsString,
        pin: &JsString,
    ) -> Result<String, JsValue> {
        let (ids, n) = teacher_ids(suffix, targets, |n, k| {
            self.0.teacher_counts(&pre.0, n, k).map_err(js_error)
        })?;
        let raw = bounded_json_string_from_js(recipe, Route::MAX_STOP_BYTES as u64, "stop recipe")?;
        let id = bounded_json_string_from_js(pin, 71, "stop identity")?;
        let (s, t) = ids.split_at(n);
        serde_json::to_string(
            &self
                .0
                .projected_stop_teacher(&pre.0, s, t, raw.as_bytes(), &id)
                .map_err(js_error)?,
        )
        .map_err(js_error)
    }
    #[wasm_bindgen(js_name=projectedOnsetFit)]
    pub fn projected_onset_fit(
        &self,
        ticks: &Uint32Array,
    ) -> Result<NativeCausalLmProjectedOnsetFit, JsValue> {
        let n = id_count(ticks, OnsetFit::MAX_GRID)?;
        let grid = snapshot_ids(id_snapshot(ticks, n)?)
            .into_iter()
            .map(u16::try_from)
            .collect::<Result<Vec<_>, _>>()
            .map_err(js_error)?;
        self.0
            .projected_onset_fit(&grid)
            .map(NativeCausalLmProjectedOnsetFit)
            .map_err(js_error)
    }
    #[wasm_bindgen(js_name=projectedOnsetGenerator)]
    pub fn projected_onset_generator(
        &self,
        pre: &NativeCausalLmBoundRolePrefix,
        suffix: &Uint32Array,
        h: &JsValue,
        recipe: &JsString,
        pin: &JsString,
    ) -> Result<NativeCausalLmSpanQueryGenerator, JsValue> {
        let (n, suffix) = stable_prompt(suffix, 1, WINDOW_IDS)?;
        let h = js_u32(h, "onset horizon")? as usize;
        self.0.input_count(&pre.0, n, h).map_err(js_error)?;
        let raw =
            bounded_json_string_from_js(recipe, Route::MAX_ONSET_BYTES as u64, "onset recipe")?;
        let id = bounded_json_string_from_js(pin, 71, "onset identity")?;
        self.0
            .projected_onset_generator(&pre.0, &take_stable_ids(suffix, n)?, h, raw.as_bytes(), &id)
            .map(NativeCausalLmSpanQueryGenerator)
            .map_err(js_error)
    }
    #[wasm_bindgen(js_name=projectedOnsetTeacherJson)]
    pub fn projected_onset_teacher(
        &self,
        pre: &NativeCausalLmBoundRolePrefix,
        suffix: &Uint32Array,
        targets: &Uint32Array,
        recipe: &JsString,
        pin: &JsString,
    ) -> Result<String, JsValue> {
        let (ids, n) = teacher_ids(suffix, targets, |n, k| {
            self.0.teacher_counts(&pre.0, n, k).map_err(js_error)
        })?;
        let raw =
            bounded_json_string_from_js(recipe, Route::MAX_ONSET_BYTES as u64, "onset recipe")?;
        let id = bounded_json_string_from_js(pin, 71, "onset identity")?;
        let (s, t) = ids.split_at(n);
        serde_json::to_string(
            &self
                .0
                .projected_onset_teacher(&pre.0, s, t, raw.as_bytes(), &id)
                .map_err(js_error)?,
        )
        .map_err(js_error)
    }
    #[wasm_bindgen(js_name=sharedTeacherAnswerJson)]
    pub fn shared_teacher_answer(
        &self,
        other: &NativeCausalLmSpanResponseRoute,
        prefix: &NativeCausalLmBoundRolePrefix,
        suffix: &Uint32Array,
        targets: &Uint32Array,
    ) -> Result<String, JsValue> {
        let (ids, n) = teacher_ids(suffix, targets, |n, k| {
            self.0
                .shared_teacher_counts(&other.0, &prefix.0, n, k)
                .map_err(js_error)
        })?;
        let (s, t) = ids.split_at(n);
        let a = self
            .0
            .shared_teacher_answer(&other.0, &prefix.0, s, t)
            .map_err(js_error)?;
        serde_json::to_string(&a).map_err(js_error)
    }
    #[wasm_bindgen(js_name=teacherAnswerJson)]
    pub fn teacher_answer(
        &self,
        prefix: &NativeCausalLmBoundRolePrefix,
        suffix: &Uint32Array,
        targets: &Uint32Array,
    ) -> Result<String, JsValue> {
        let (ids, n) = teacher_ids(suffix, targets, |n, k| {
            self.0.teacher_counts(&prefix.0, n, k).map_err(js_error)
        })?;
        let (s, t) = ids.split_at(n);
        serde_json::to_string(&self.0.teacher_answer(&prefix.0, s, t).map_err(js_error)?)
            .map_err(js_error)
    }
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
        let (n, suffix) = stable_prompt(suffix, 1, WINDOW_IDS)?;
        let h = js_u32(h, "horizon")? as usize;
        let cap = js_u32(cap, "two-frontier cache cap")? as usize;
        let hashes = hashes
            .as_bool()
            .ok_or_else(|| js_error("expected boolean hash flag"))?;
        self.0
            .admit_comparison(&pre.0, n, h, cap, hashes)
            .map_err(js_error)?;
        let r = self
            .0
            .compare_response(&pre.0, &take_stable_ids(suffix, n)?, h, cap, hashes)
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
        let (n, suffix) = stable_prompt(suffix, 1, WINDOW_IDS)?;
        let h = js_u32(h, "horizon")? as usize;
        self.0.input_count(&pre.0, n, h).map_err(js_error)?;
        self.0
            .query_without_response(&pre.0, &take_stable_ids(suffix, n)?, h)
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
        let (n, suffix) = stable_prompt(suffix, 1, WINDOW_IDS)?;
        let step = js_u32(horizon, "generation horizon")? as usize;
        self.0.input_count(&pre.0, n, step).map_err(js_error)?;
        self.0
            .query_generator(&pre.0, &take_stable_ids(suffix, n)?, step)
            .map(NativeCausalLmSpanQueryGenerator)
            .map_err(js_error)
    }
}
