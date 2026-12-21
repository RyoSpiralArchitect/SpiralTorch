//! Bound-role inference transport. Rust owns the role, cache, policy, RNG, and checkpoint bytes.
#[wasm_bindgen]
extern "C" {
    #[wasm_bindgen(catch, js_namespace = performance, js_name = now)]
    fn decode_now_ms() -> Result<f64, JsValue>;
}

#[path = "span_command_gate.rs"]
mod command_gate;
use super::{
    admitted_ids, cache_value_limit, cue_snapshot, geometry_site, id_count, id_count_between,
    id_snapshot, keyed_readout, snapshot_ids, stable_ids, NativeCausalLm, WINDOW_IDS,
};
use crate::utils::{bounded_json_string_from_js, js_error, js_u32};
pub use command_gate::{
    NativeCausalLmInstructionPairFit, NativeCausalLmSpanCommandGate, NativeCausalLmSpanDelegateFit,
    NativeCausalLmSpanDelegateResponse, NativeCausalLmSpanDelegateUpdate,
    NativeCausalLmSpanFieldReader, NativeCausalLmSpanResponseRoute,
    NativeCausalLmSpanResponseRouteFit, NativeCausalLmSpanResponseRouteUpdate,
};
use js_sys::{Float32Array, JsString, Uint32Array};
use serde::de::DeserializeOwned;
use st_nn::causal_lm::{
    CausalLmSourcePlaneObjective, CausalLmSourcePlanePolicy, CausalLmSourcePlaneScope,
    CausalLmSuffixMassSearch,
};

fn source_forms(ids: &Uint32Array) -> Result<Vec<usize>, JsValue> {
    let n = id_count_between(ids, 2, CausalLmSourcePlaneObjective::MAX_FORMS)?;
    admitted_ids(ids, n)
}
use st_core::inference::token_decoding::MAX_HISTORY;
use st_nn::causal_lm::delegation::{
    DelegateGainConstraint, DelegationDirection, DelegationFit, GainCalibrationObjective,
    NativeCausalLmSpanBypassReference as BypassReference,
};
use st_nn::causal_lm::{
    CausalLmBoundRoleContentContrast as ContentContrast, CausalLmBoundRoleContinuationPlan,
    CausalLmBoundRoleGenerationConfig as GenerationConfig, CausalLmBoundRoleNllPlan,
    CausalLmBoundRoleObjective, CausalLmBoundRoleReleaseBankPlan, CausalLmBoundRoleReleasePlan,
    CausalLmRoleBinding, CausalLmTokenCueRoute, NativeCausalLmBoundRoleArtifact as Artifact,
    NativeCausalLmBoundRoleGenerator as Generator, NativeCausalLmBoundRolePrefix as Prefix,
    NativeCausalLmBoundRoleReadout as Readout,
    NativeCausalLmPreparedBoundRoleContinuation as PreparedContinuation,
    NativeCausalLmPreparedBoundRoleReleaseBank as PreparedReleaseBank,
};
use st_nn::causal_lm::{
    CausalLmBoundRoleRelease, CausalLmDecisionBasis, CausalLmDecisionLandmarkPlan,
    CausalLmDecisionScope,
};
use std::sync::Arc;
use wasm_bindgen::prelude::*;

fn continuation_release(
    value: Option<JsString>,
) -> Result<Option<CausalLmBoundRoleRelease>, JsValue> {
    value
        .map(|json| {
            let text = bounded_json_string_from_js(
                &json,
                CausalLmBoundRoleContinuationPlan::MAX_RELEASE_JSON_BYTES as u64,
                "bound role continuation release",
            )?;
            CausalLmBoundRoleContinuationPlan::release_from_json(text.as_bytes()).map_err(js_error)
        })
        .transpose()
}

fn objective(
    rival: Option<JsString>,
    objective: Option<JsString>,
) -> Result<Option<CausalLmBoundRoleObjective>, JsValue> {
    if rival.is_some() && objective.is_some() {
        return Err(js_error("pass only one bound role objective"));
    }
    if let Some(value) = objective {
        let text = bounded_json_string_from_js(
            &value,
            CausalLmBoundRoleObjective::MAX_JSON_BYTES as u64,
            "bound role objective",
        )?;
        return CausalLmBoundRoleObjective::from_json(text.as_bytes())
            .map(Some)
            .map_err(js_error);
    }
    rival
        .as_ref()
        .map(competition)
        .transpose()
        .map(|r| r.map(CausalLmBoundRoleObjective::Rival))
}

fn competition(value: &JsString) -> Result<st_nn::causal_lm::RivalCrossEntropy, JsValue> {
    let text = bounded_json_string_from_js(
        value,
        CausalLmBoundRoleNllPlan::MAX_COMPETITION_BYTES as u64,
        "bound role competition",
    )?;
    CausalLmBoundRoleNllPlan::competition_from_json(text.as_bytes()).map_err(js_error)
}

fn small_json<T: DeserializeOwned>(value: &JsString, label: &str) -> Result<T, JsValue> {
    let text = bounded_json_string_from_js(value, 512, label)?;
    serde_json::from_str(&text).map_err(js_error)
}

fn stable_prompt(
    prompt: &Uint32Array,
    min: usize,
    max: usize,
) -> Result<(usize, Uint32Array), JsValue> {
    let n = id_count_between(prompt, min, WINDOW_IDS.min(max))?;
    Ok((n, stable_ids(prompt, n, &wasm_bindgen::memory())?))
}

fn take_stable_ids(ids: Uint32Array, n: usize) -> Result<Vec<usize>, JsValue> {
    id_count_between(&ids, n, n)?;
    Ok(snapshot_ids(ids))
}

#[wasm_bindgen]
pub struct NativeCausalLmBoundRolePrefix(Prefix);

#[wasm_bindgen]
pub struct NativeCausalLmPositionedRoleProbe(st_nn::causal_lm::NativeCausalLmPositionedRoleProbe);

#[wasm_bindgen]
pub struct NativeCausalLmSuffixPositionPair(
    Arc<st_nn::causal_lm::NativeCausalLmSuffixPositionPair>,
);

#[derive(serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct KeySwapInputs {
    route: CausalLmTokenCueRoute,
    key_offsets: [usize; 2],
    value_slots: [usize; 2],
    targets: [usize; 2],
}
#[derive(serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct ObservedKeySwapInputs {
    route: CausalLmTokenCueRoute,
    value_slots: [usize; 2],
    targets: [usize; 2],
}
fn key_options(
    assignment: Option<JsString>,
    initialization: Option<JsString>,
) -> Result<
    (
        st_nn::causal_lm::CausalLmSuffixKeyValueAssignment,
        st_nn::causal_lm::CausalLmSuffixKeyValueInit,
    ),
    JsValue,
> {
    let a = assignment
        .as_ref()
        .map(|s| bounded_json_string_from_js(s, 32, "key/value assignment"))
        .transpose()?;
    let i = initialization
        .as_ref()
        .map(|s| bounded_json_string_from_js(s, 32, "key/value initialization"))
        .transpose()?;
    Ok((
        st_nn::causal_lm::CausalLmSuffixKeyValueAssignment::from_name(
            a.as_deref().unwrap_or("aligned"),
        )
        .map_err(js_error)?,
        st_nn::causal_lm::CausalLmSuffixKeyValueInit::from_name(i.as_deref().unwrap_or("keep"))
            .map_err(js_error)?,
    ))
}
#[wasm_bindgen]
pub struct NativeCausalLmSuffixKeySwapPair(Arc<st_nn::causal_lm::NativeCausalLmSuffixKeySwapPair>);
#[wasm_bindgen]
impl NativeCausalLmSuffixKeySwapPair {
    #[wasm_bindgen(getter,js_name=preparationIds)]
    pub fn preparation_ids(&self) -> Vec<String> {
        self.0.preparation_ids().map(str::to_owned).to_vec()
    }

    /// Two consecutive vocabulary rows, in physical left/right order.
    #[wasm_bindgen(js_name=roleLogits)]
    pub fn role_logits(
        &self,
        artifact: &NativeCausalLmBoundRoleArtifact,
    ) -> Result<Vec<f32>, JsValue> {
        let [mut left, right] = self.0.role_logits(&artifact.0).map_err(js_error)?;
        left.extend(right);
        Ok(left)
    }
}
#[derive(Default)]
#[wasm_bindgen]
pub struct NativeCausalLmSuffixKeySwapPairs(
    Vec<Arc<st_nn::causal_lm::NativeCausalLmSuffixKeySwapPair>>,
);
#[wasm_bindgen]
impl NativeCausalLmSuffixKeySwapPairs {
    #[wasm_bindgen(constructor)]
    pub fn new() -> Self {
        Self::default()
    }
    pub fn add(&mut self, pair: &NativeCausalLmSuffixKeySwapPair) -> Result<(), JsValue> {
        if self.0.len() >= st_nn::causal_lm::NativeCausalLmSuffixKeySwapPair::MAX_PAIRS {
            return Err(js_error("too many key swap pairs"));
        }
        self.0.push(Arc::clone(&pair.0));
        Ok(())
    }
}
#[wasm_bindgen(typescript_custom_section)]
const SUFFIX_POSITION_CREDIT_TYPES: &str = r#"
export interface CausalLmSuffixViewCredit {
    active: boolean;
    nll: number;
    logp_gradient: [number, number, number, number];
    modulation_logp_gradient: [number, number, number, number] | null;
}
export interface CausalLmSuffixPositionCredit {
    schema: "spiraltorch.suffix_position_credit.v1";
    parent_id: string;
    prompt_id: string;
    target_id: number;
    modulation_signal: "cue" | "bound_order" | null;
    preparation_ids: [string, string];
    views: [CausalLmSuffixViewCredit, CausalLmSuffixViewCredit];
}
"#;

#[wasm_bindgen]
impl NativeCausalLmSuffixPositionPair {
    /// Inspect the two Rust VJPs without proposing or installing new weights.
    #[wasm_bindgen(js_name=observeCredit, unchecked_return_type="CausalLmSuffixPositionCredit")]
    pub fn observe_credit(
        &self,
        artifact: &NativeCausalLmBoundRoleArtifact,
    ) -> Result<JsValue, JsValue> {
        let credit = self.0.observe_credit(&artifact.0).map_err(js_error)?;
        serde::Serialize::serialize(&credit, &serde_wasm_bindgen::Serializer::json_compatible())
            .map_err(js_error)
    }
    #[wasm_bindgen(getter, js_name = promptId)]
    pub fn prompt_id(&self) -> String {
        self.0.prompt_id().to_owned()
    }

    /// Two consecutive vocabulary rows: left layout, then right layout.
    #[wasm_bindgen(js_name = roleLogits)]
    pub fn role_logits(
        &self,
        artifact: &NativeCausalLmBoundRoleArtifact,
    ) -> Result<Vec<f32>, JsValue> {
        let [mut left, right] = self.0.role_logits(&artifact.0).map_err(js_error)?;
        left.extend(right);
        Ok(left)
    }
}

#[wasm_bindgen]
#[derive(Default)]
pub struct NativeCausalLmSuffixPositionPairs(
    Vec<Arc<st_nn::causal_lm::NativeCausalLmSuffixPositionPair>>,
);

#[wasm_bindgen]
impl NativeCausalLmSuffixPositionPairs {
    #[wasm_bindgen(constructor)]
    pub fn new() -> Self {
        Self::default()
    }
    pub fn add(&mut self, pair: &NativeCausalLmSuffixPositionPair) -> Result<(), JsValue> {
        if self.0.len() >= st_nn::causal_lm::NativeCausalLmSuffixPositionPair::MAX_PAIRS {
            return Err(js_error("too many suffix position pairs"));
        }
        self.0.push(Arc::clone(&pair.0));
        Ok(())
    }
}

#[wasm_bindgen]
impl NativeCausalLmPositionedRoleProbe {
    #[wasm_bindgen(getter, js_name = tokenCount)]
    pub fn token_count(&self) -> usize {
        self.0.token_count()
    }

    #[wasm_bindgen(getter, js_name = cacheValues)]
    pub fn cache_values(&self) -> usize {
        self.0.cache_values()
    }

    #[wasm_bindgen(js_name = roleLogits)]
    pub fn role_logits(
        &self,
        artifact: &NativeCausalLmBoundRoleArtifact,
    ) -> Result<Vec<f32>, JsValue> {
        self.0.role_logits(&artifact.0).map_err(js_error)
    }
}

#[wasm_bindgen]
pub struct NativeCausalLmBoundRoleReadout(Readout);

#[wasm_bindgen]
pub struct NativeCausalLmPreparedBoundRoleContinuation(Arc<PreparedContinuation>);

#[wasm_bindgen]
pub struct NativeCausalLmSpanBypassReference(Arc<BypassReference>);
#[wasm_bindgen]
impl NativeCausalLmSpanBypassReference {
    #[wasm_bindgen(js_name=reportJson)]
    pub fn report_json(&self) -> Result<String, JsValue> {
        serde_json::to_string(self.0.report()).map_err(js_error)
    }
}
#[wasm_bindgen]
#[derive(Default)]
pub struct NativeCausalLmSpanBypassReferences(Vec<Arc<BypassReference>>);
#[wasm_bindgen]
impl NativeCausalLmSpanBypassReferences {
    #[wasm_bindgen(constructor)]
    pub fn new() -> Self {
        Self::default()
    }
    pub fn add(&mut self, r: &NativeCausalLmSpanBypassReference) -> Result<(), JsValue> {
        if self.0.len() >= Artifact::MAX_SOURCE_RADIUS_CASES {
            return Err(js_error("too many delegate references"));
        }
        self.0.push(r.0.clone());
        Ok(())
    }
}

#[wasm_bindgen]
#[derive(Default)]
pub struct NativeCausalLmBoundRoleNllCases(Vec<Arc<PreparedContinuation>>);

/// Calibration bank. The existing eight-case NLL update has a separate budget.
#[wasm_bindgen]
#[derive(Default)]
pub struct NativeCausalLmSourceRadiusCases(Vec<Arc<PreparedContinuation>>);
#[wasm_bindgen]
impl NativeCausalLmSourceRadiusCases {
    #[wasm_bindgen(constructor)]
    pub fn new() -> Self {
        Self::default()
    }
    pub fn add(&mut self, c: &NativeCausalLmPreparedBoundRoleContinuation) -> Result<(), JsValue> {
        if self.0.len() >= Artifact::MAX_SOURCE_RADIUS_CASES {
            return Err(js_error("too many source radius cases"));
        }
        self.0.push(c.0.clone());
        Ok(())
    }
}

/// Each member retains independent snapshots, possibly from a different LM.
#[wasm_bindgen]
#[derive(Default)]
pub struct NativeCausalLmSourceRadiusCohort(Vec<(Artifact, Vec<Arc<PreparedContinuation>>)>);
#[wasm_bindgen]
impl NativeCausalLmSourceRadiusCohort {
    #[wasm_bindgen(constructor)]
    pub fn new() -> Self {
        Self::default()
    }
    pub fn add(
        &mut self,
        p: &NativeCausalLmBoundRoleArtifact,
        c: &NativeCausalLmSourceRadiusCases,
    ) -> Result<(), JsValue> {
        if self.0.len() >= Artifact::MAX_SOURCE_RADIUS_GROUPS
            || c.0.is_empty()
            || self
                .0
                .iter()
                .any(|(a, _)| a.artifact_id() == p.0.artifact_id())
        {
            return Err(js_error(
                "radius cohort requires distinct parents with nonempty cases within its budget",
            ));
        }
        self.0.push((
            p.0.with_source_plane_scale(1.).map_err(js_error)?,
            c.0.clone(),
        ));
        Ok(())
    }
}
#[wasm_bindgen]
pub struct NativeCausalLmSourceRadiusCohortUpdate {
    report: String,
    parents: Vec<String>,
    artifacts: Option<Vec<Option<Artifact>>>,
}
#[wasm_bindgen]
impl NativeCausalLmSourceRadiusCohortUpdate {
    #[wasm_bindgen(js_name=reportJson)]
    pub fn report_json(&self) -> String {
        self.report.clone()
    }
    #[wasm_bindgen(js_name=takeArtifact)]
    pub fn take_artifact(
        &mut self,
        parent: &NativeCausalLmBoundRoleArtifact,
    ) -> Result<Option<NativeCausalLmBoundRoleArtifact>, JsValue> {
        let i = self
            .parents
            .iter()
            .position(|id| id == parent.0.artifact_id())
            .ok_or_else(|| js_error("not a parent in this radius cohort"))?;
        match &mut self.artifacts {
            None => Ok(None),
            Some(v) => v[i]
                .take()
                .map(|a| Some(NativeCausalLmBoundRoleArtifact(a)))
                .ok_or_else(|| js_error("radius candidate already taken")),
        }
    }
}

impl NativeCausalLmBoundRoleNllCases {
    fn crossed(
        &self,
        ab: &Uint32Array,
    ) -> Result<([&PreparedContinuation; 4], Vec<usize>), JsValue> {
        let [a, b, c, d] = self.0.as_slice() else {
            return Err(js_error("expected four crossed first cases"));
        };
        let n = a.first_prompt_token_count();
        Ok(([a, b, c, d], admitted_ids(ab, id_count_between(ab, n, n)?)?))
    }
}

fn nll_plan(text: &JsString) -> Result<CausalLmBoundRoleNllPlan, JsValue> {
    let text = bounded_json_string_from_js(
        text,
        CausalLmBoundRoleNllPlan::MAX_JSON_BYTES as u64,
        "bound role NLL plan",
    )?;
    CausalLmBoundRoleNllPlan::from_json(text.as_bytes()).map_err(js_error)
}

#[wasm_bindgen]
impl NativeCausalLmBoundRoleNllCases {
    #[wasm_bindgen(constructor)]
    pub fn new() -> Self {
        Self::default()
    }

    pub fn add(
        &mut self,
        prepared: &NativeCausalLmPreparedBoundRoleContinuation,
    ) -> Result<(), JsValue> {
        if self.0.len() >= CausalLmBoundRoleNllPlan::MAX_CASES {
            return Err(js_error("too many bound role NLL cases"));
        }
        self.0.push(prepared.0.clone());
        Ok(())
    }
}

#[wasm_bindgen]
impl NativeCausalLmPreparedBoundRoleContinuation {
    #[wasm_bindgen(getter, js_name = trainingExampleId)]
    pub fn training_example_id(&self) -> String {
        self.0.training_example_id().to_owned()
    }

    #[wasm_bindgen(getter, js_name = preparationId)]
    pub fn preparation_id(&self) -> String {
        self.0.preparation_id().to_owned()
    }

    #[wasm_bindgen(getter, js_name = targetCount)]
    pub fn target_count(&self) -> usize {
        self.0.target_count()
    }

    #[wasm_bindgen(js_name = scoreJson)]
    pub fn score_json(
        &self,
        artifact: &NativeCausalLmBoundRoleArtifact,
        role_release_json: Option<JsString>,
        competition_json: Option<JsString>,
        objective_json: Option<JsString>,
    ) -> Result<String, JsValue> {
        let release = continuation_release(role_release_json)?;
        serde_json::to_string(
            &self
                .0
                .score_with_objective(
                    &artifact.0,
                    release,
                    objective(competition_json, objective_json)?,
                )
                .map_err(js_error)?,
        )
        .map_err(js_error)
    }

    #[wasm_bindgen(js_name=decisionLogits)]
    pub fn decision_logits(
        &self,
        a: &NativeCausalLmBoundRoleArtifact,
        #[wasm_bindgen(unchecked_param_type = "number")] decision: &JsValue,
        role_release_json: Option<JsString>,
    ) -> Result<Float32Array, JsValue> {
        let row = self
            .0
            .decision_logits(
                &a.0,
                js_u32(decision, "landmark decision")? as usize,
                continuation_release(role_release_json)?,
            )
            .map_err(js_error)?;
        Ok(Float32Array::from(row.as_slice()))
    }
    #[wasm_bindgen(js_name=decisionGradientComponentsJson)]
    pub fn decision_gradient_components_json(
        &self,
        artifact: &NativeCausalLmBoundRoleArtifact,
        competition_json: JsString,
        role_release_json: Option<JsString>,
    ) -> Result<String, JsValue> {
        let report = self
            .0
            .decision_gradient_components(
                &artifact.0,
                competition(&competition_json)?,
                continuation_release(role_release_json)?,
            )
            .map_err(js_error)?;
        serde_json::to_string(&report).map_err(js_error)
    }

    #[wasm_bindgen(js_name=decisionGradientTrials, unchecked_return_type="Record<'baseline' | 'norm_only' | 'direction_only' | 'both', NativeCausalLmBoundRoleArtifact> | undefined")]
    pub fn decision_gradient_trials(
        &self,
        artifact: &NativeCausalLmBoundRoleArtifact,
        #[wasm_bindgen(unchecked_param_type = "number")] decision: &JsValue,
        competition_json: JsString,
        #[wasm_bindgen(unchecked_param_type = "number")] max_distance: &JsValue,
        role_release_json: Option<JsString>,
    ) -> Result<JsValue, JsValue> {
        let i = js_u32(decision, "decision")? as usize;
        let d = max_distance
            .as_f64()
            .ok_or_else(|| js_error("role distance must be a number"))?;
        let Some(trials) = self
            .0
            .decision_gradient_trials(
                &artifact.0,
                i,
                competition(&competition_json)?,
                continuation_release(role_release_json)?,
                d,
            )
            .map_err(js_error)?
        else {
            return Ok(JsValue::UNDEFINED);
        };
        let out = js_sys::Object::new();
        for (name, trial) in trials.into_named() {
            js_sys::Reflect::set(
                &out,
                &JsValue::from_str(name),
                &JsValue::from(NativeCausalLmBoundRoleArtifact(trial)),
            )?;
        }
        Ok(out.into())
    }

    #[wasm_bindgen(js_name=proposeSuccessorCredit)]
    pub fn propose_successor_credit(
        &self,
        artifact: &NativeCausalLmBoundRoleArtifact,
        competition_json: JsString,
        #[wasm_bindgen(unchecked_param_type = "number")] max_distance: &JsValue,
        policy: Option<String>,
        role_release_json: Option<JsString>,
    ) -> Result<NativeCausalLmBoundRoleReleaseUpdate, JsValue> {
        let d = max_distance
            .as_f64()
            .ok_or_else(|| js_error("role distance must be a number"))?;
        let policy = st_nn::causal_lm::CausalLmSuccessorCreditPolicy::from_name(
            policy.as_deref().unwrap_or("baseline_protected"),
        )
        .map_err(js_error)?;
        let u = self
            .0
            .propose_successor_credit(
                &artifact.0,
                competition(&competition_json)?,
                policy,
                continuation_release(role_release_json)?,
                d,
            )
            .map_err(js_error)?;
        NativeCausalLmBoundRoleReleaseUpdate::new(&u.report, u.artifact)
    }

    #[wasm_bindgen(js_name=proposeWitnessedSuccessorCredit)]
    pub fn propose_witnessed_successor_credit(
        &self,
        artifact: &NativeCausalLmBoundRoleArtifact,
        left: &NativeCausalLmPreparedBoundRoleContinuation,
        right: &NativeCausalLmPreparedBoundRoleContinuation,
        competition_json: JsString,
        #[wasm_bindgen(unchecked_param_type = "number")] max_distance: &JsValue,
        role_release_json: Option<JsString>,
    ) -> Result<NativeCausalLmBoundRoleReleaseUpdate, JsValue> {
        let d = max_distance
            .as_f64()
            .ok_or_else(|| js_error("role distance must be a number"))?;
        let u = self
            .0
            .propose_witnessed_successor_credit(
                &artifact.0,
                [&left.0, &right.0],
                competition(&competition_json)?,
                continuation_release(role_release_json)?,
                d,
            )
            .map_err(js_error)?;
        NativeCausalLmBoundRoleReleaseUpdate::new(&u.report, u.artifact)
    }

    #[wasm_bindgen(js_name=proposeRoleDoublet)]
    pub fn propose_role_doublet(
        &self,
        other: &NativeCausalLmPreparedBoundRoleContinuation,
        artifact: &NativeCausalLmBoundRoleArtifact,
        plan_json: JsString,
    ) -> Result<NativeCausalLmBoundRoleReleaseUpdate, JsValue> {
        use st_nn::causal_lm::CausalLmRoleDoubletPlan as Plan;
        let text = bounded_json_string_from_js(
            &plan_json,
            Plan::MAX_JSON_BYTES as u64,
            "role doublet plan",
        )?;
        let plan = Plan::from_json(text.as_bytes()).map_err(js_error)?;
        let u = self
            .0
            .propose_role_doublet(&other.0, &artifact.0, &plan)
            .map_err(js_error)?;
        NativeCausalLmBoundRoleReleaseUpdate::new(&u.report, u.artifact)
    }

    #[wasm_bindgen(js_name=compareDecisionRivalsJson)]
    pub fn compare_decision_rivals_json(
        &self,
        origin: &NativeCausalLmBoundRoleArtifact,
        trial: &NativeCausalLmBoundRoleArtifact,
        #[wasm_bindgen(unchecked_param_type = "number")] decision: &JsValue,
        role_release_json: Option<JsString>,
    ) -> Result<String, JsValue> {
        let report = self
            .0
            .compare_decision_rivals(
                &origin.0,
                &trial.0,
                js_u32(decision, "decision")? as usize,
                continuation_release(role_release_json)?,
            )
            .map_err(js_error)?;
        serde_json::to_string(&report).map_err(js_error)
    }
    #[wasm_bindgen(js_name=scoreDecisionJson)]
    pub fn score_decision_json(
        &self,
        a: &NativeCausalLmBoundRoleArtifact,
        #[wasm_bindgen(unchecked_param_type = "number")] decision: &JsValue,
        role_release_json: Option<JsString>,
    ) -> Result<String, JsValue> {
        let score = self
            .0
            .score_decision(
                &a.0,
                js_u32(decision, "landmark decision")? as usize,
                continuation_release(role_release_json)?,
            )
            .map_err(js_error)?;
        serde_json::to_string(&score).map_err(js_error)
    }
    #[wasm_bindgen(js_name=proposeDecisionLandmarkStep)]
    pub fn propose_decision_landmark_step(
        &self,
        a: &NativeCausalLmBoundRoleArtifact,
        #[wasm_bindgen(unchecked_param_type = "number")] decision: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "number")] max_distance: &JsValue,
        role_release_json: Option<JsString>,
    ) -> Result<NativeCausalLmBoundRoleReleaseUpdate, JsValue> {
        let d = max_distance
            .as_f64()
            .ok_or_else(|| js_error("landmark distance must be a number"))?;
        let step = self
            .0
            .propose_decision_landmark_step(
                &a.0,
                js_u32(decision, "landmark decision")? as usize,
                continuation_release(role_release_json)?,
                d,
            )
            .map_err(js_error)?;
        NativeCausalLmBoundRoleReleaseUpdate::new(&step.report, step.artifact)
    }
    #[wasm_bindgen(js_name=scoreSourcePlaneJson)]
    pub fn score_source_plane_json(
        &self,
        artifact: &NativeCausalLmBoundRoleArtifact,
        forms: &Uint32Array,
        objective: &str,
        role_release_json: Option<JsString>,
    ) -> Result<String, JsValue> {
        let score = self
            .0
            .score_source_plane(
                &artifact.0,
                &source_forms(forms)?,
                CausalLmSourcePlaneObjective::from_name(objective).map_err(js_error)?,
                continuation_release(role_release_json)?,
            )
            .map_err(js_error)?;
        serde_json::to_string(&score).map_err(js_error)
    }
    #[wasm_bindgen(js_name=proposeSourcePlaneStep)]
    pub fn propose_source_plane_step(
        &self,
        artifact: &NativeCausalLmBoundRoleArtifact,
        forms: &Uint32Array,
        objective: &str,
        #[wasm_bindgen(unchecked_param_type = "number")] max_distance: &JsValue,
        role_release_json: Option<JsString>,
    ) -> Result<NativeCausalLmBoundRoleReleaseUpdate, JsValue> {
        let d = max_distance
            .as_f64()
            .ok_or_else(|| js_error("source-plane distance must be a number"))?;
        let step = self
            .0
            .propose_source_plane_step(
                &artifact.0,
                &source_forms(forms)?,
                CausalLmSourcePlaneObjective::from_name(objective).map_err(js_error)?,
                continuation_release(role_release_json)?,
                d,
            )
            .map_err(js_error)?;
        NativeCausalLmBoundRoleReleaseUpdate::new(&step.report, step.artifact)
    }
    #[wasm_bindgen(js_name=proposeSourcePlaneAlternatives, unchecked_return_type="Record<'full' | 'membership' | 'conditional', NativeCausalLmBoundRoleReleaseUpdate>")]
    pub fn propose_source_plane_alternatives(
        &self,
        artifact: &NativeCausalLmBoundRoleArtifact,
        forms: &Uint32Array,
        #[wasm_bindgen(unchecked_param_type = "number")] max_distance: &JsValue,
        role_release_json: Option<JsString>,
    ) -> Result<js_sys::Object, JsValue> {
        let d = max_distance
            .as_f64()
            .ok_or_else(|| js_error("source-plane distance must be a number"))?;
        let steps = self
            .0
            .propose_source_plane_alternatives(
                &artifact.0,
                &source_forms(forms)?,
                continuation_release(role_release_json)?,
                d,
            )
            .map_err(js_error)?;
        let updates = steps
            .into_iter()
            .map(|s| {
                let name = s.report.before.objective.as_str();
                NativeCausalLmBoundRoleReleaseUpdate::new(&s.report, s.artifact).map(|u| (name, u))
            })
            .collect::<Result<Vec<_>, _>>()?;
        let out = js_sys::Object::new();
        for (name, update) in updates {
            js_sys::Reflect::set(&out, &JsValue::from_str(name), &JsValue::from(update))?;
        }
        Ok(out)
    }
    #[wasm_bindgen(js_name=scoreCenteredDecisionPairJson)]
    pub fn score_centered_decision_pair_json(
        &self,
        other: &NativeCausalLmPreparedBoundRoleContinuation,
        artifact: &NativeCausalLmBoundRoleArtifact,
        #[wasm_bindgen(unchecked_param_type = "number")] decision: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "number")] mix: &JsValue,
        role_release_json: Option<JsString>,
    ) -> Result<String, JsValue> {
        let m = mix
            .as_f64()
            .ok_or_else(|| js_error("reciprocal mix must be numeric"))?;
        let s = self
            .0
            .score_centered_decision_pair(
                &other.0,
                &artifact.0,
                js_u32(decision, "decision")? as usize,
                continuation_release(role_release_json)?,
                m,
            )
            .map_err(js_error)?;
        serde_json::to_string(&s).map_err(js_error)
    }
    #[wasm_bindgen(js_name=proposeCenteredDecisionPair)]
    pub fn propose_centered_decision_pair(
        &self,
        other: &NativeCausalLmPreparedBoundRoleContinuation,
        artifact: &NativeCausalLmBoundRoleArtifact,
        #[wasm_bindgen(unchecked_param_type = "number")] decision: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "number")] mix: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "number")] max_distance: &JsValue,
        role_release_json: Option<JsString>,
    ) -> Result<NativeCausalLmBoundRoleReleaseUpdate, JsValue> {
        let m = mix
            .as_f64()
            .ok_or_else(|| js_error("reciprocal mix must be numeric"))?;
        let d = max_distance
            .as_f64()
            .ok_or_else(|| js_error("decision radius must be numeric"))?;
        let s = self
            .0
            .propose_centered_decision_pair(
                &other.0,
                &artifact.0,
                js_u32(decision, "decision")? as usize,
                continuation_release(role_release_json)?,
                m,
                d,
            )
            .map_err(js_error)?;
        NativeCausalLmBoundRoleReleaseUpdate::new(&s.report, s.artifact)
    }
}

#[wasm_bindgen]
pub struct NativeCausalLmBoundRoleArtifact(Artifact);

#[wasm_bindgen]
pub struct NativeCausalLmPreparedBoundRoleMatch(
    st_nn::causal_lm::NativeCausalLmPreparedBoundRoleMatch,
);

#[wasm_bindgen]
impl NativeCausalLmPreparedBoundRoleMatch {
    #[wasm_bindgen(getter,js_name=preparationId)]
    pub fn preparation_id(&self) -> String {
        self.0.preparation_id().to_owned()
    }

    #[wasm_bindgen(js_name=scoreJson)]
    pub fn score_json(
        &self,
        a: &NativeCausalLmBoundRoleArtifact,
        #[wasm_bindgen(unchecked_param_type = "number")] mix: &JsValue,
    ) -> Result<String, JsValue> {
        let m = mix
            .as_f64()
            .ok_or_else(|| js_error("matched mix must be a number"))?;
        serde_json::to_string(&self.0.score(&a.0, m).map_err(js_error)?).map_err(js_error)
    }
    pub fn propose(
        &self,
        a: &NativeCausalLmBoundRoleArtifact,
        #[wasm_bindgen(unchecked_param_type = "number")] mix: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "number")] max_distance: &JsValue,
    ) -> Result<NativeCausalLmBoundRoleReleaseUpdate, JsValue> {
        let m = mix
            .as_f64()
            .ok_or_else(|| js_error("matched mix must be a number"))?;
        let d = max_distance
            .as_f64()
            .ok_or_else(|| js_error("matched distance must be a number"))?;
        let r = self.0.propose(&a.0, m, d).map_err(js_error)?;
        NativeCausalLmBoundRoleReleaseUpdate::new(&r.report, r.artifact)
    }
}

#[wasm_bindgen]
pub struct NativeCausalLmBoundRoleGenerator(Generator);

#[wasm_bindgen]
pub struct NativeCausalLmSpanQueryGenerator(st_nn::causal_lm::NativeCausalLmSpanQueryGenerator);

#[wasm_bindgen]
pub struct NativeCausalLmSpanKeySelector(st_nn::causal_lm::NativeCausalLmSpanKeySelector);
#[wasm_bindgen]
impl NativeCausalLmSpanKeySelector {
    #[wasm_bindgen(js_name=preparePolarityQuery)]
    pub fn prepare_polarity_query(
        &self,
        head: &NativeCausalLmBoundRoleArtifact,
        inventory: &NativeCausalLmSpanInventory,
        suffix: &Uint32Array,
        horizon: &JsValue,
    ) -> Result<NativeCausalLmPreparedPolarityQuery, JsValue> {
        let (n, suffix) = stable_prompt(suffix, 1, WINDOW_IDS)?;
        let h = js_u32(horizon, "prepared polarity horizon")? as usize;
        self.0
            .polarity_query_input_count(&head.0, &inventory.0, n, h)
            .map_err(js_error)?;
        self.0
            .prepare_polarity_query(&head.0, &inventory.0, &take_stable_ids(suffix, n)?, h)
            .map(NativeCausalLmPreparedPolarityQuery)
            .map_err(js_error)
    }
    #[wasm_bindgen(js_name=rankAdmissionReportJson)]
    pub fn rank_admission_report_json(&self) -> Result<Option<String>, JsValue> {
        self.0
            .rank_admission_report()
            .map(|r| serde_json::to_string(&r).map_err(js_error))
            .transpose()
    }
    #[wasm_bindgen(js_name=withRankAdmission)]
    pub fn with_rank_admission(&self, trained: &Self) -> Result<Self, JsValue> {
        self.0
            .with_rank_admission(&trained.0)
            .map(Self)
            .map_err(js_error)
    }
    #[wasm_bindgen(js_name=fitRankAdmission)]
    pub fn fit_rank_admission(
        &self,
        head: &NativeCausalLmBoundRoleArtifact,
        model: &NativeCausalLm,
        path: &JsString,
        plan_json: &JsString,
        evidence: &JsString,
    ) -> Result<Self, JsValue> {
        use st_nn::causal_lm::CausalLmSpanKeyFitPlan as Plan;
        let site = geometry_site(path)?;
        let mode = bounded_json_string_from_js(evidence, 16, "rank admission evidence")?;
        let raw =
            bounded_json_string_from_js(plan_json, Plan::MAX_BYTES as u64, "rank admission plan")?;
        self.0
            .fit_rank_admission(
                &head.0,
                &model.model,
                &site,
                &Plan::from_json(raw.as_bytes()).map_err(js_error)?,
                &mode,
            )
            .map(Self)
            .map_err(js_error)
    }
    #[wasm_bindgen(js_name=fitScopeNullResidual)]
    pub fn fit_scope_null_residual(
        &self,
        head: &NativeCausalLmBoundRoleArtifact,
        model: &NativeCausalLm,
        path: &JsString,
        plan_json: &JsString,
        evidence: &JsString,
    ) -> Result<Self, JsValue> {
        use st_nn::causal_lm::CausalLmSpanKeyFitPlan as Plan;
        let site = geometry_site(path)?;
        let mode = bounded_json_string_from_js(evidence, 16, "scope null evidence")?;
        let raw =
            bounded_json_string_from_js(plan_json, Plan::MAX_BYTES as u64, "scope null plan")?;
        self.0
            .fit_scope_null_residual(
                &head.0,
                &model.model,
                &site,
                &Plan::from_json(raw.as_bytes()).map_err(js_error)?,
                &mode,
            )
            .map(Self)
            .map_err(js_error)
    }
    #[wasm_bindgen(js_name=fitGovernorSupport)]
    pub fn fit_governor_support(
        &self,
        head: &NativeCausalLmBoundRoleArtifact,
        model: &NativeCausalLm,
        path: &JsString,
        plan_json: &JsString,
    ) -> Result<Self, JsValue> {
        use st_nn::causal_lm::NativeCausalLmSpanKeySelector as Selector;
        let site = geometry_site(path)?;
        let raw = bounded_json_string_from_js(
            plan_json,
            Selector::MAX_SUPPORT_PLAN_BYTES as u64,
            "local governor support plan",
        )?;
        self.0
            .fit_governor_support(&head.0, &model.model, &site, raw.as_bytes())
            .map(Self)
            .map_err(js_error)
    }
    #[wasm_bindgen(js_name=withGovernorPolarityControl)]
    pub fn with_governor_polarity_control(&self, request_json: &JsString) -> Result<Self, JsValue> {
        use st_nn::causal_lm::NativeCausalLmSpanKeySelector as Selector;
        let raw = bounded_json_string_from_js(
            request_json,
            Selector::MAX_POLARITY_CONTROL_BYTES as u64,
            "governor polarity control",
        )?;
        self.0
            .with_governor_polarity_control(raw.as_bytes())
            .map(Self)
            .map_err(js_error)
    }
    #[wasm_bindgen(getter,js_name=polaritySourceSelectorId)]
    pub fn polarity_source_selector_id(&self) -> Option<String> {
        self.0.polarity_source_selector_id().map(str::to_owned)
    }
    #[wasm_bindgen(js_name=withFrozenScope)]
    pub fn with_frozen_scope(&self, scope: &Self) -> Result<Self, JsValue> {
        self.0
            .with_frozen_scope(&scope.0)
            .map(Self)
            .map_err(js_error)
    }
    #[wasm_bindgen(getter, js_name=sourceScopeSelectorId)]
    pub fn source_scope_selector_id(&self) -> Option<String> {
        self.0.source_scope_selector_id().map(str::to_owned)
    }
    #[wasm_bindgen(js_name=eligibilityReportJson)]
    pub fn eligibility_report_json(&self) -> Result<Option<String>, JsValue> {
        self.0
            .eligibility_report()
            .map(|r| serde_json::to_string(&r).map_err(js_error))
            .transpose()
    }
    #[wasm_bindgen(js_name=withScopeAdmission)]
    pub fn with_scope_admission(&self, policy: &JsString) -> Result<Self, JsValue> {
        let p = bounded_json_string_from_js(policy, 16, "scope eligibility admission")?;
        self.0.with_scope_admission(&p).map(Self).map_err(js_error)
    }
    #[wasm_bindgen(getter,js_name=frozenSelectorId)]
    pub fn frozen_selector_id(&self) -> Option<String> {
        self.0.frozen_selector_id().map(str::to_owned)
    }
    #[wasm_bindgen(js_name=scopeRivalGeometryJson)]
    pub fn scope_rival_geometry_json(
        &self,
        head: &NativeCausalLmBoundRoleArtifact,
        model: &NativeCausalLm,
        path: &JsString,
        plan_json: &JsString,
    ) -> Result<String, JsValue> {
        use st_nn::causal_lm::CausalLmSpanRivalPlan as Plan;
        let site = geometry_site(path)?;
        let raw =
            bounded_json_string_from_js(plan_json, Plan::MAX_BYTES as u64, "span rival probe")?;
        let plan = Plan::from_json(raw.as_bytes()).map_err(js_error)?;
        let report = self
            .0
            .scope_rival_geometry(&head.0, &model.model, &site, &plan)
            .map_err(js_error)?;
        serde_json::to_string(&report).map_err(js_error)
    }
    #[wasm_bindgen(js_name=fitScopeResidual)]
    pub fn fit_scope_residual(
        &self,
        head: &NativeCausalLmBoundRoleArtifact,
        model: &NativeCausalLm,
        path: &JsString,
        plan_json: &JsString,
    ) -> Result<Self, JsValue> {
        use st_nn::causal_lm::CausalLmSpanKeyResidualPlan as Plan;
        let site = geometry_site(path)?;
        let raw = bounded_json_string_from_js(
            plan_json,
            Plan::MAX_BYTES as u64,
            "span scope residual plan",
        )?;
        let plan = Plan::from_json(raw.as_bytes()).map_err(js_error)?;
        self.0
            .fit_scope_residual(&head.0, &model.model, &site, &plan)
            .map(Self)
            .map_err(js_error)
    }
    #[wasm_bindgen(getter, js_name = featureSource)]
    pub fn feature_source(&self) -> String {
        self.0.feature_source().into()
    }

    #[wasm_bindgen(getter,js_name=selectorId)]
    pub fn selector_id(&self) -> String {
        self.0.selector_id().into()
    }
    #[wasm_bindgen(getter,js_name=parentId)]
    pub fn parent_id(&self) -> String {
        self.0.parent_id().into()
    }
    #[wasm_bindgen(js_name=fitReportJson)]
    pub fn fit_report_json(&self) -> Result<String, JsValue> {
        serde_json::to_string(self.0.report()).map_err(js_error)
    }
    #[wasm_bindgen(js_name=toJson)]
    pub fn to_json(&self) -> Result<String, JsValue> {
        self.0.to_json().map_err(js_error)
    }
    #[wasm_bindgen(js_name=fromJson)]
    pub fn from_json(raw: &JsString, pin: &JsString) -> Result<Self, JsValue> {
        use st_nn::causal_lm::NativeCausalLmSpanKeySelector as S;
        let id = bounded_json_string_from_js(pin, 71, "span selector pin")?;
        let raw = bounded_json_string_from_js(raw, S::MAX_BYTES as u64, "span selector artifact")?;
        S::from_json(raw.as_bytes(), &id)
            .map(Self)
            .map_err(js_error)
    }
    #[wasm_bindgen(js_name=queryGenerator)]
    pub fn query_generator(
        &self,
        head: &NativeCausalLmBoundRoleArtifact,
        inventory: &NativeCausalLmSpanInventory,
        suffix: &Uint32Array,
        horizon: &JsValue,
    ) -> Result<NativeCausalLmSpanQueryGenerator, JsValue> {
        let (n, suffix) = stable_prompt(suffix, 1, WINDOW_IDS)?;
        let h = js_u32(horizon, "span selector horizon")? as usize;
        self.0
            .input_count(&head.0, &inventory.0, n, h)
            .map_err(js_error)?;
        self.0
            .query_generator(&head.0, &inventory.0, &take_stable_ids(suffix, n)?, h)
            .map(NativeCausalLmSpanQueryGenerator)
            .map_err(js_error)
    }
}

#[wasm_bindgen]
pub struct NativeCausalLmSpanInventory(st_nn::causal_lm::NativeCausalLmSpanInventory);
#[wasm_bindgen]
impl NativeCausalLmSpanInventory {
    #[wasm_bindgen(js_name=withMarkerCache)]
    pub fn with_marker_cache(
        &self,
        max_rows: &JsValue,
    ) -> Result<NativeCausalLmSpanInventory, JsValue> {
        self.0
            .with_marker_cache(js_u32(max_rows, "marker cache row count")? as usize)
            .map(NativeCausalLmSpanInventory)
            .map_err(js_error)
    }
    #[wasm_bindgen(js_name=markerCacheReportJson)]
    pub fn marker_cache_report_json(&self) -> Result<Option<String>, JsValue> {
        self.0
            .marker_cache_report()
            .map_err(js_error)?
            .as_ref()
            .map(serde_json::to_string)
            .transpose()
            .map_err(js_error)
    }
    #[wasm_bindgen(getter,js_name=tokenCount)]
    pub fn token_count(&self) -> usize {
        self.0.token_count()
    }
    #[wasm_bindgen(getter,js_name=cacheValues)]
    pub fn cache_values(&self) -> usize {
        self.0.cache_values()
    }
}

#[wasm_bindgen]
pub struct NativeCausalLmPreparedPolarityQuery(
    st_nn::causal_lm::NativeCausalLmPreparedPolarityQuery,
);
#[wasm_bindgen]
pub struct NativeCausalLmSpanTapDeployment(st_nn::causal_lm::NativeCausalLmSpanTapDeployment);
#[wasm_bindgen]
impl NativeCausalLmSpanTapDeployment {
    #[wasm_bindgen(js_name=withSpanSuccessorTrustUpdate)]
    pub fn with_span_successor_trust_update(
        &self,
        updated: &NativeCausalLmBoundRoleArtifact,
    ) -> Result<Self, JsValue> {
        self.0
            .with_span_successor_trust_update(&updated.0)
            .map(Self)
            .map_err(js_error)
    }
    #[wasm_bindgen(js_name=withSpanSuccessorUpdate)]
    pub fn with_span_successor_update(
        &self,
        updated: &NativeCausalLmBoundRoleArtifact,
    ) -> Result<Self, JsValue> {
        self.0
            .with_span_successor_update(&updated.0)
            .map(Self)
            .map_err(js_error)
    }
    #[wasm_bindgen(js_name=withSpanStopUpdate)]
    pub fn with_span_stop_update(
        &self,
        updated: &NativeCausalLmBoundRoleArtifact,
    ) -> Result<Self, JsValue> {
        self.0
            .with_span_stop_update(&updated.0)
            .map(Self)
            .map_err(js_error)
    }
    #[wasm_bindgen(getter,js_name=sourceHeadId)]
    pub fn source_head_id(&self) -> String {
        self.0.source_head_id().to_owned()
    }
    #[wasm_bindgen(getter,js_name=readoutHeadId)]
    pub fn readout_head_id(&self) -> String {
        self.0.readout_head_id().to_owned()
    }
    #[wasm_bindgen(js_name=queryGenerator)]
    pub fn query_generator(
        &self,
        selector: &NativeCausalLmSpanKeySelector,
        inventory: &NativeCausalLmSpanInventory,
        suffix: &Uint32Array,
        horizon: &JsValue,
    ) -> Result<NativeCausalLmSpanQueryGenerator, JsValue> {
        let (n, suffix) = stable_prompt(suffix, 1, WINDOW_IDS)?;
        let h = js_u32(horizon, "span tap deployment horizon")? as usize;
        self.0
            .query_input_count(&selector.0, &inventory.0, n, h)
            .map_err(js_error)?;
        self.0
            .query_generator(&selector.0, &inventory.0, &take_stable_ids(suffix, n)?, h)
            .map(NativeCausalLmSpanQueryGenerator)
            .map_err(js_error)
    }
    #[wasm_bindgen(js_name=queryPrepared)]
    pub fn query_prepared(
        &self,
        prepared: &NativeCausalLmPreparedPolarityQuery,
        selector: &NativeCausalLmSpanKeySelector,
    ) -> Result<NativeCausalLmSpanQueryGenerator, JsValue> {
        self.0
            .query_prepared(&prepared.0, &selector.0)
            .map(NativeCausalLmSpanQueryGenerator)
            .map_err(js_error)
    }
}
#[wasm_bindgen]
impl NativeCausalLmPreparedPolarityQuery {
    #[wasm_bindgen(getter,js_name=sourceSelectorId)]
    pub fn source_selector_id(&self) -> String {
        self.0.source_selector_id().to_owned()
    }
    #[wasm_bindgen(getter,js_name=hasCandidateProjection)]
    pub fn has_candidate_projection(&self) -> bool {
        self.0.has_candidate_projection()
    }
    #[wasm_bindgen(js_name=queryGenerator)]
    pub fn query_generator(
        &self,
        selector: &NativeCausalLmSpanKeySelector,
    ) -> Result<NativeCausalLmSpanQueryGenerator, JsValue> {
        self.0
            .query_generator(&selector.0)
            .map(NativeCausalLmSpanQueryGenerator)
            .map_err(js_error)
    }
}

#[wasm_bindgen]
impl NativeCausalLmSpanQueryGenerator {
    #[wasm_bindgen(js_name=commandDecisionJson)]
    pub fn command_decision_json(&self) -> Result<Option<String>, JsValue> {
        self.0
            .command_decision()
            .map(serde_json::to_string)
            .transpose()
            .map_err(js_error)
    }
    #[wasm_bindgen(js_name=successorGainCrossoverJson)]
    pub fn successor_gain_crossover_json(&self, target: &JsValue) -> Result<String, JsValue> {
        let r = self
            .0
            .successor_gain_crossover(js_u32(target, "target token")? as usize)
            .map_err(js_error)?;
        serde_json::to_string(&r).map_err(js_error)
    }
    #[wasm_bindgen(js_name=successorLogitsAtGain)]
    pub fn successor_logits_at_gain(
        &self,
        gain: &JsValue,
    ) -> Result<Option<Float32Array>, JsValue> {
        let g = gain
            .as_f64()
            .ok_or_else(|| js_error("expected a numeric gain"))?;
        Ok(self
            .0
            .successor_logits_at_gain(g)
            .map_err(js_error)?
            .map(|t| Float32Array::from(t.data())))
    }
    #[wasm_bindgen(js_name=selectionJson)]
    pub fn selection_json(&self) -> Result<Option<String>, JsValue> {
        self.0
            .selection()
            .map(serde_json::to_string)
            .transpose()
            .map_err(js_error)
    }
    #[wasm_bindgen(js_name=inventoryJson)]
    pub fn inventory_json(&self) -> Result<Option<String>, JsValue> {
        self.0
            .inventory()
            .map(serde_json::to_string)
            .transpose()
            .map_err(js_error)
    }
    #[wasm_bindgen(getter,js_name=parentId)]
    pub fn parent_id(&self) -> String {
        self.0.parent_id().to_owned()
    }
    #[wasm_bindgen(getter,js_name=policyId)]
    pub fn policy_id(&self) -> String {
        self.0.policy_id().to_owned()
    }
    #[wasm_bindgen(getter,js_name=finishReason)]
    pub fn finish_reason(&self) -> Option<String> {
        self.0.finish_reason().map(str::to_owned)
    }
    #[wasm_bindgen(js_name=observationJson)]
    pub fn observation_json(&self) -> Result<String, JsValue> {
        serde_json::to_string(self.0.observation()).map_err(js_error)
    }
    #[wasm_bindgen(js_name=stepWithLogits,unchecked_return_type="[string, Float32Array] | undefined")]
    pub fn step_with_logits(&mut self) -> Result<JsValue, JsValue> {
        let Some((step, row)) = self.0.step_with_logits().map_err(js_error)? else {
            return Ok(JsValue::UNDEFINED);
        };
        let json = serde_json::to_string(&step).map_err(js_error)?;
        Ok(js_sys::Array::of2(
            &JsValue::from_str(&json),
            Float32Array::from(row.data()).as_ref(),
        )
        .into())
    }
    #[wasm_bindgen(js_name=stepTokenId)]
    pub fn step_token_id(&mut self) -> Result<Option<u32>, JsValue> {
        self.0
            .step_token_id()
            .map(|id| id.map(|v| v as u32))
            .map_err(js_error)
    }
    #[wasm_bindgen(js_name=advanceIds)]
    pub fn advance_ids(
        &mut self,
        #[wasm_bindgen(unchecked_param_type = "number")] count: &JsValue,
    ) -> Result<Vec<u32>, JsValue> {
        let count = js_u32(count, "new token count")? as usize;
        self.0
            .advance_ids(count)
            .map(|ids| word_ids(&ids))
            .map_err(js_error)
    }
}

#[wasm_bindgen]
pub struct NativeCausalLmBoundRoleReleaseUpdate {
    report: String,
    artifact: Option<Artifact>,
}

impl NativeCausalLmBoundRoleReleaseUpdate {
    fn new(report: &impl serde::Serialize, artifact: Option<Artifact>) -> Result<Self, JsValue> {
        Ok(Self {
            report: serde_json::to_string(report).map_err(js_error)?,
            artifact,
        })
    }
}

#[wasm_bindgen]
impl NativeCausalLmBoundRoleReleaseUpdate {
    #[wasm_bindgen(js_name = reportJson)]
    pub fn report_json(&self) -> String {
        self.report.clone()
    }

    /// Transfer the admitted candidate once, without copying its parameters.
    #[wasm_bindgen(js_name = takeArtifact)]
    pub fn take_artifact(&mut self) -> Option<NativeCausalLmBoundRoleArtifact> {
        self.artifact.take().map(NativeCausalLmBoundRoleArtifact)
    }
}

/// Staging for typed WASM handles, without a JS array of borrowed Rust objects.
#[wasm_bindgen]
#[derive(Default)]
pub struct NativeCausalLmBoundRoleReleasePairs(Vec<[Readout; 2]>);

#[wasm_bindgen]
impl NativeCausalLmBoundRoleReleasePairs {
    #[wasm_bindgen(constructor)]
    pub fn new() -> Self {
        Self::default()
    }

    #[wasm_bindgen(js_name = addPair)]
    pub fn add_pair(
        &mut self,
        first: &NativeCausalLmBoundRoleReadout,
        second: &NativeCausalLmBoundRoleReadout,
    ) -> Result<(), JsValue> {
        if self.0.len() >= CausalLmBoundRoleReleaseBankPlan::MAX_CASES {
            return Err(js_error("too many bound role release bank pairs"));
        }
        self.0.push([first.0.clone(), second.0.clone()]);
        Ok(())
    }
}

#[wasm_bindgen]
pub struct NativeCausalLmPreparedBoundRoleReleaseBank(PreparedReleaseBank);

#[wasm_bindgen]
impl NativeCausalLmPreparedBoundRoleReleaseBank {
    #[wasm_bindgen(getter, js_name = caseCount)]
    pub fn case_count(&self) -> usize {
        self.0.case_count()
    }

    pub fn propose(
        &self,
        artifact: &NativeCausalLmBoundRoleArtifact,
        #[wasm_bindgen(unchecked_param_type = "number")] max_distance: &JsValue,
    ) -> Result<NativeCausalLmBoundRoleReleaseUpdate, JsValue> {
        let distance = max_distance
            .as_f64()
            .ok_or_else(|| js_error("role distance must be a number"))?;
        let update = self.0.propose(&artifact.0, distance).map_err(js_error)?;
        NativeCausalLmBoundRoleReleaseUpdate::new(&update.report, update.artifact)
    }
}

#[wasm_bindgen]
pub struct CausalLmBoundRoleGenerationCheckpoint {
    payload: String,
    id: String,
}

#[wasm_bindgen]
impl NativeCausalLm {
    /// Training-shape quote in f32-sized words. Takes no token IDs and performs no prefill.
    #[wasm_bindgen(js_name = boundRoleContinuationBudgetJson)]
    pub fn bound_role_continuation_budget_json(
        &self,
        path: &JsString,
        prefix_tokens: &JsValue,
        suffix_tokens: &JsValue,
        decisions: &JsValue,
        position: &JsValue,
        binding_json: &JsString,
    ) -> Result<String, JsValue> {
        let site = geometry_site(path)?;
        let binding = small_json::<CausalLmRoleBinding>(binding_json, "role binding")?;
        let budget = self
            .model
            .bound_role_continuation_budget(
                &site,
                js_u32(prefix_tokens, "prefix length")? as usize,
                js_u32(suffix_tokens, "suffix length")? as usize,
                js_u32(position, "cue position")? as usize,
                js_u32(decisions, "target decisions")? as usize,
                &binding,
            )
            .map_err(js_error)?;
        serde_json::to_string(&budget).map_err(js_error)
    }

    #[wasm_bindgen(js_name = prepareBoundRolePrefix)]
    pub fn prepare_bound_role_prefix(
        &self,
        path: &JsString,
        prompt: &Uint32Array,
        #[wasm_bindgen(unchecked_param_type = "number")] max_cache_values: &JsValue,
        binding_json: &JsString,
    ) -> Result<NativeCausalLmBoundRolePrefix, JsValue> {
        let cap = cache_value_limit(max_cache_values)?;
        let (n, prompt) = stable_prompt(prompt, 1, cap.min(self.model.config().positions))?;
        let path = geometry_site(path)?;
        let binding = small_json::<CausalLmRoleBinding>(binding_json, "role binding")?;
        self.model
            .bound_role_prefix_input_count(&path, n, cap, &binding)
            .map_err(js_error)?;
        self.model
            .prepare_bound_role_prefix(&path, &take_stable_ids(prompt, n)?, cap, binding)
            .map(NativeCausalLmBoundRolePrefix)
            .map_err(js_error)
    }

    #[wasm_bindgen(js_name = prepareBoundRoleReadout)]
    pub fn prepare_bound_role_readout(
        &self,
        path: &JsString,
        prompt: &Uint32Array,
        #[wasm_bindgen(unchecked_param_type = "number")] max_cache_values: &JsValue,
        route_json: &JsString,
        binding_json: &JsString,
    ) -> Result<NativeCausalLmBoundRoleReadout, JsValue> {
        let cap = cache_value_limit(max_cache_values)?;
        let (n, prompt) = stable_prompt(prompt, 1, cap.min(self.model.config().positions))?;
        let path = geometry_site(path)?;
        let binding = small_json::<CausalLmRoleBinding>(binding_json, "role binding")?;
        let route = small_json::<CausalLmTokenCueRoute>(route_json, "token cue route")?;
        self.model
            .bound_role_readout_input_count(&path, n, cap, route, &binding)
            .map_err(js_error)?;
        self.model
            .prepare_bound_role_readout(&path, &take_stable_ids(prompt, n)?, cap, route, binding)
            .map(NativeCausalLmBoundRoleReadout)
            .map_err(js_error)
    }
}

#[wasm_bindgen]
impl NativeCausalLmBoundRolePrefix {
    #[wasm_bindgen(getter, js_name = tokenCount)]
    pub fn token_count(&self) -> usize {
        self.0.token_count()
    }

    #[wasm_bindgen(getter, js_name = cacheValues)]
    pub fn cache_values(&self) -> usize {
        self.0.cache_values()
    }

    #[wasm_bindgen(getter)]
    pub fn features(&self) -> Vec<f32> {
        self.0.features().to_vec()
    }

    #[wasm_bindgen(js_name=bindSuffixFromPrefixKeys)]
    pub fn bind_suffix_from_prefix_keys(
        &self,
        suffix: &Uint32Array,
        position: &JsValue,
    ) -> Result<NativeCausalLmBoundRoleReadout, JsValue> {
        let pos = js_u32(position, "cue position")? as usize;
        let n = id_count(suffix, WINDOW_IDS)?;
        self.0.prefix_key_route(n, pos).map_err(js_error)?;
        self.0
            .bind_suffix_from_prefix_keys(&admitted_ids(suffix, n)?, pos)
            .map(NativeCausalLmBoundRoleReadout)
            .map_err(js_error)
    }
    #[wasm_bindgen(js_name = bindSuffix)]
    pub fn bind_suffix(
        &self,
        suffix: &Uint32Array,
        route_json: &JsString,
    ) -> Result<NativeCausalLmBoundRoleReadout, JsValue> {
        let (n, suffix) = stable_prompt(suffix, 1, WINDOW_IDS)?;
        let route = small_json::<CausalLmTokenCueRoute>(route_json, "token cue route")?;
        self.0.suffix_input_count(n, route).map_err(js_error)?;
        self.0
            .bind_suffix(&take_stable_ids(suffix, n)?, route)
            .map(NativeCausalLmBoundRoleReadout)
            .map_err(js_error)
    }

    #[wasm_bindgen(js_name=prepareSuffixKeySwapPair)]
    pub fn prepare_suffix_key_swap_pair(
        &self,
        suffix: &Uint32Array,
        plan_json: &JsString,
    ) -> Result<NativeCausalLmSuffixKeySwapPair, JsValue> {
        let n = id_count(suffix, WINDOW_IDS)?;
        let plan = small_json::<KeySwapInputs>(plan_json, "key swap plan")?;
        self.0.suffix_input_count(n, plan.route).map_err(js_error)?;
        let ids = snapshot_ids(id_snapshot(suffix, n)?);
        self.0
            .prepare_suffix_key_swap_pair(
                &ids,
                plan.route,
                plan.key_offsets,
                plan.value_slots,
                plan.targets,
            )
            .map(|p| NativeCausalLmSuffixKeySwapPair(Arc::new(p)))
            .map_err(js_error)
    }
    #[wasm_bindgen(js_name=prepareObservedSuffixKeySwapPair)]
    pub fn prepare_observed_suffix_key_swap_pair(
        &self,
        suffix: &Uint32Array,
        plan_json: &JsString,
    ) -> Result<NativeCausalLmSuffixKeySwapPair, JsValue> {
        let n = id_count(suffix, WINDOW_IDS)?;
        let plan = small_json::<ObservedKeySwapInputs>(plan_json, "observed key swap plan")?;
        self.0.suffix_input_count(n, plan.route).map_err(js_error)?;
        let ids = snapshot_ids(id_snapshot(suffix, n)?);
        self.0
            .prepare_observed_suffix_key_swap_pair(&ids, plan.route, plan.value_slots, plan.targets)
            .map(|p| NativeCausalLmSuffixKeySwapPair(Arc::new(p)))
            .map_err(js_error)
    }
    #[wasm_bindgen(js_name = prepareSuffixPositionPair)]
    pub fn prepare_suffix_position_pair(
        &self,
        suffix: &Uint32Array,
        left: &Uint32Array,
        right: &Uint32Array,
        #[wasm_bindgen(unchecked_param_type = "number")] target_id: &JsValue,
        route_json: &JsString,
    ) -> Result<NativeCausalLmSuffixPositionPair, JsValue> {
        let n = id_count(suffix, WINDOW_IDS)?;
        id_count_between(left, n, n)?;
        id_count_between(right, n, n)?;
        let route = small_json::<CausalLmTokenCueRoute>(route_json, "token cue route")?;
        self.0.suffix_input_count(n, route).map_err(js_error)?;
        let target = js_u32(target_id, "next token")? as usize;
        let joined = snapshot_ids(super::position_pair_snapshot(suffix, left, right, n)?);
        let (ids, rest) = joined.split_at(n);
        let (left, right) = rest.split_at(n);
        self.0
            .prepare_suffix_position_pair(ids, left, right, route, target)
            .map(|p| NativeCausalLmSuffixPositionPair(Arc::new(p)))
            .map_err(js_error)
    }

    #[wasm_bindgen(js_name = probeSuffixPositions)]
    pub fn probe_suffix_positions(
        &self,
        suffix: &Uint32Array,
        positions: &Uint32Array,
        route_json: &JsString,
    ) -> Result<NativeCausalLmPositionedRoleProbe, JsValue> {
        let n = id_count(suffix, WINDOW_IDS)?;
        id_count_between(positions, n, n)?;
        let pair = super::menu_snapshot(suffix, n, positions, n)?;
        let route = small_json::<CausalLmTokenCueRoute>(route_json, "token cue route")?;
        self.0.suffix_input_count(n, route).map_err(js_error)?;
        let pair = snapshot_ids(pair);
        let (ids, coords) = pair.split_at(n);
        self.0
            .probe_suffix_positions(ids, coords, route)
            .map(NativeCausalLmPositionedRoleProbe)
            .map_err(js_error)
    }
}

#[wasm_bindgen]
impl NativeCausalLmBoundRoleReadout {
    #[wasm_bindgen(js_name=observedSuffixBoundKeys)]
    pub fn observed_suffix_bound_keys(&self) -> Result<JsValue, JsValue> {
        let report = self.0.observed_suffix_bound_keys().map_err(js_error)?;
        serde::Serialize::serialize(&report, &serde_wasm_bindgen::Serializer::json_compatible())
            .map_err(js_error)
    }
    /// Seal two companion slots from this exact cached origin, not supplied target IDs.
    #[wasm_bindgen(js_name = observeCompanions)]
    pub fn observe_companions(
        &self,
        prompt: &Uint32Array,
        positions: &Uint32Array,
        #[wasm_bindgen(unchecked_param_type = "number")] key_decision: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "number")] apply_decision: &JsValue,
    ) -> Result<Self, JsValue> {
        let n = self.0.token_count();
        id_count_between(prompt, n, n)?;
        id_count_between(positions, 2, 2)?;
        let snapshot = super::menu_snapshot(prompt, n, positions, 2)?;
        let key = js_u32(key_decision, "companion key decision")? as usize;
        let apply = js_u32(apply_decision, "companion application decision")? as usize;
        let words = snapshot_ids(snapshot);
        let (ids, pair) = words.split_at(n);
        self.0
            .observe_companions(ids, [pair[0], pair[1]], key, apply)
            .map(Self)
            .map_err(js_error)
    }

    #[wasm_bindgen(js_name = prepareContinuation)]
    pub fn prepare_continuation(
        &self,
        plan_json: &JsString,
    ) -> Result<NativeCausalLmPreparedBoundRoleContinuation, JsValue> {
        let text = bounded_json_string_from_js(
            plan_json,
            CausalLmBoundRoleContinuationPlan::MAX_JSON_BYTES as u64,
            "bound role continuation plan",
        )?;
        let plan =
            CausalLmBoundRoleContinuationPlan::from_json(text.as_bytes()).map_err(js_error)?;
        self.0
            .prepare_continuation(&plan)
            .map(Arc::new)
            .map(NativeCausalLmPreparedBoundRoleContinuation)
            .map_err(js_error)
    }

    #[wasm_bindgen(getter, js_name = tokenCount)]
    pub fn token_count(&self) -> usize {
        self.0.token_count()
    }

    #[wasm_bindgen(getter)]
    pub fn width(&self) -> usize {
        self.0.width()
    }

    #[wasm_bindgen(getter, js_name = roleValues)]
    pub fn role_values(&self) -> usize {
        self.0.role_values()
    }

    #[wasm_bindgen(getter, js_name = cacheValues)]
    pub fn cache_values(&self) -> usize {
        self.0.cache_values()
    }

    #[wasm_bindgen(getter)]
    pub fn features(&self) -> Vec<f32> {
        self.0.features().to_vec()
    }

    #[wasm_bindgen(js_name = withSuffix)]
    pub fn with_suffix(&self, suffix: &Uint32Array) -> Result<Self, JsValue> {
        let n = id_count(suffix, WINDOW_IDS)?;
        self.0.suffix_input_count(n).map_err(js_error)?;
        self.0
            .with_suffix(&admitted_ids(suffix, n)?)
            .map(Self)
            .map_err(js_error)
    }

    /// Share the prepared decoder state with the observed positions reversed.
    #[wasm_bindgen(js_name = reversedBinding)]
    pub fn reversed_binding(&self) -> Result<Self, JsValue> {
        self.0.reversed_binding().map(Self).map_err(js_error)
    }
}

fn swap_inputs(
    pairs: &NativeCausalLmSuffixKeySwapPairs,
    max_distance: &JsValue,
    strength: &JsValue,
    right_order: Option<Uint32Array>,
) -> Result<(f64, f64, Option<Vec<usize>>), JsValue> {
    let d = max_distance
        .as_f64()
        .ok_or_else(|| js_error("expected numeric distance"))?;
    let s = strength
        .as_f64()
        .ok_or_else(|| js_error("expected numeric bias strength"))?;
    Ok((d, s, swap_order(pairs, right_order)?))
}
fn swap_order(
    pairs: &NativeCausalLmSuffixKeySwapPairs,
    right_order: Option<Uint32Array>,
) -> Result<Option<Vec<usize>>, JsValue> {
    let n = pairs.0.len();
    right_order
        .map(|v| {
            id_count_between(&v, n, n)?;
            Ok(snapshot_ids(id_snapshot(&v, n)?))
        })
        .transpose()
}
#[wasm_bindgen]
pub struct NativeCausalLmSuffixCeTrack(st_nn::causal_lm::NativeCausalLmSuffixCeTrack);
#[wasm_bindgen]
impl NativeCausalLmSuffixCeTrack {
    #[wasm_bindgen(getter)]
    pub fn attempts(&self) -> u32 {
        self.0.attempts()
    }
    #[wasm_bindgen(getter,js_name=committedSteps)]
    pub fn committed_steps(&self) -> u32 {
        self.0.committed_steps()
    }
    #[wasm_bindgen(getter)]
    pub fn finished(&self) -> bool {
        self.0.finished()
    }
    #[wasm_bindgen(getter,js_name=checkpointId)]
    pub fn checkpoint_id(&self) -> String {
        self.0.checkpoint_id().to_owned()
    }
    #[wasm_bindgen(js_name=studentArtifact)]
    pub fn student_artifact(&self) -> NativeCausalLmBoundRoleArtifact {
        NativeCausalLmBoundRoleArtifact(self.0.student().clone())
    }
    #[wasm_bindgen(js_name=referenceArtifact)]
    pub fn reference_artifact(&self) -> NativeCausalLmBoundRoleArtifact {
        NativeCausalLmBoundRoleArtifact(self.0.reference().clone())
    }
    #[wasm_bindgen(js_name=advanceJson)]
    pub fn advance_json(&mut self) -> Result<String, JsValue> {
        serde_json::to_string(&self.0.advance().map_err(js_error)?).map_err(js_error)
    }
    #[wasm_bindgen(js_name=replayToCheckpoint)]
    pub fn replay_to_checkpoint(
        &mut self,
        attempts: &JsValue,
        expected_id: &str,
    ) -> Result<(), JsValue> {
        self.0
            .replay_to_checkpoint(js_u32(attempts, "CE track attempts")?, expected_id)
            .map_err(js_error)
    }
}
impl NativeCausalLmBoundRoleArtifact {
    /// Rust-side compatibility for callers of the original WASM wrapper.
    pub fn with_suffix_key_value_readout(
        &self,
        keys: &Uint32Array,
        values: &Uint32Array,
        assignment: Option<JsString>,
    ) -> Result<Self, JsValue> {
        self.with_suffix_key_value_readout_init(keys, values, assignment, None)
    }
    fn key_swap_dispatch(
        &self,
        guarded: Option<CausalLmSuffixMassSearch>,
        pairs: &NativeCausalLmSuffixKeySwapPairs,
        max_distance: &JsValue,
        strength: &JsValue,
        right_order: Option<Uint32Array>,
    ) -> Result<NativeCausalLmBoundRoleReleaseUpdate, JsValue> {
        let (d, s, order) = swap_inputs(pairs, max_distance, strength, right_order)?;
        let rows = pairs.0.iter().map(Arc::as_ref).collect::<Vec<_>>();
        let u = if let Some(policy) = guarded {
            self.0
                .propose_suffix_mass_search_step(&rows, d, s, policy, order.as_deref())
        } else {
            self.0
                .propose_suffix_key_swap_step(&rows, d, s, order.as_deref())
        }
        .map_err(js_error)?;
        NativeCausalLmBoundRoleReleaseUpdate::new(&u.report, u.artifact)
    }
}

#[wasm_bindgen]
impl NativeCausalLmBoundRoleArtifact {
    #[wasm_bindgen(js_name=bindSpanTapUpdate)]
    pub fn bind_span_tap_update(
        &self,
        updated: &Self,
    ) -> Result<NativeCausalLmSpanTapDeployment, JsValue> {
        self.0
            .bind_span_tap_update(&updated.0)
            .map(NativeCausalLmSpanTapDeployment)
            .map_err(js_error)
    }
    #[wasm_bindgen(js_name=fitSpanKeySelector)]
    pub fn fit_span_key_selector(
        &self,
        model: &NativeCausalLm,
        path: &JsString,
        policy_json: &JsString,
        plan_json: &JsString,
    ) -> Result<NativeCausalLmSpanKeySelector, JsValue> {
        use st_nn::causal_lm::{CausalLmSpanInventoryPolicy, CausalLmSpanKeyFitPlan};
        let site = geometry_site(path)?;
        let policy =
            small_json::<CausalLmSpanInventoryPolicy>(policy_json, "span inventory policy")?;
        let raw = bounded_json_string_from_js(
            plan_json,
            CausalLmSpanKeyFitPlan::MAX_BYTES as u64,
            "span selector plan",
        )?;
        let plan = CausalLmSpanKeyFitPlan::from_json(raw.as_bytes()).map_err(js_error)?;
        self.0
            .fit_span_key_selector(&model.model, &site, policy, &plan)
            .map(NativeCausalLmSpanKeySelector)
            .map_err(js_error)
    }
    #[wasm_bindgen(js_name=spanQueryCacheRequirement)]
    pub fn span_query_cache_requirement(
        &self,
        model: &NativeCausalLm,
        path: &JsString,
        prefix_tokens: &JsValue,
        suffix_tokens: &JsValue,
        max_new_tokens: &JsValue,
        policy_json: &JsString,
    ) -> Result<usize, JsValue> {
        let site = geometry_site(path)?;
        let policy = small_json::<st_nn::causal_lm::CausalLmSpanQueryPolicy>(
            policy_json,
            "span query policy",
        )?;
        self.0
            .span_query_cache_requirement(
                &model.model,
                &site,
                js_u32(prefix_tokens, "prefix length")? as usize,
                js_u32(suffix_tokens, "suffix length")? as usize,
                js_u32(max_new_tokens, "generation horizon")? as usize,
                policy,
            )
            .map_err(js_error)
    }

    #[wasm_bindgen(js_name=spanInventoryCacheRequirement)]
    pub fn span_inventory_cache_requirement(
        &self,
        model: &NativeCausalLm,
        path: &JsString,
        prefix_tokens: &JsValue,
        suffix_tokens: &JsValue,
        max_new_tokens: &JsValue,
        policy_json: &JsString,
    ) -> Result<usize, JsValue> {
        let site = geometry_site(path)?;
        let policy = small_json::<st_nn::causal_lm::CausalLmSpanInventoryPolicy>(
            policy_json,
            "span inventory policy",
        )?;
        self.0
            .span_inventory_cache_requirement(
                &model.model,
                &site,
                js_u32(prefix_tokens, "prefix length")? as usize,
                js_u32(suffix_tokens, "suffix length")? as usize,
                js_u32(max_new_tokens, "generation horizon")? as usize,
                policy,
            )
            .map_err(js_error)
    }

    #[wasm_bindgen(js_name=prepareSpanInventory)]
    pub fn prepare_span_inventory(
        &self,
        model: &NativeCausalLm,
        path: &JsString,
        prefix: &Uint32Array,
        max_cache_values: &JsValue,
        policy_json: &JsString,
    ) -> Result<NativeCausalLmSpanInventory, JsValue> {
        let (n, prefix) = stable_prompt(prefix, 1, WINDOW_IDS)?;
        let cap = cache_value_limit(max_cache_values)?;
        let site = geometry_site(path)?;
        let policy = small_json::<st_nn::causal_lm::CausalLmSpanInventoryPolicy>(
            policy_json,
            "span inventory policy",
        )?;
        self.0
            .span_inventory_input_count(&model.model, &site, n, cap, policy)
            .map_err(js_error)?;
        self.0
            .prepare_span_inventory(
                &model.model,
                &site,
                &take_stable_ids(prefix, n)?,
                cap,
                policy,
            )
            .map(NativeCausalLmSpanInventory)
            .map_err(js_error)
    }
    #[wasm_bindgen(js_name=inventoryQueryGenerator)]
    pub fn inventory_query_generator(
        &self,
        inventory: &NativeCausalLmSpanInventory,
        suffix: &Uint32Array,
        horizon: &JsValue,
    ) -> Result<NativeCausalLmSpanQueryGenerator, JsValue> {
        let (n, suffix) = stable_prompt(suffix, 1, WINDOW_IDS)?;
        let h = js_u32(horizon, "generation horizon")? as usize;
        self.0
            .inventory_query_input_count(&inventory.0, n, h)
            .map_err(js_error)?;
        self.0
            .inventory_query_generator(&inventory.0, &take_stable_ids(suffix, n)?, h)
            .map(NativeCausalLmSpanQueryGenerator)
            .map_err(js_error)
    }
    #[wasm_bindgen(js_name=spanQueryGenerator)]
    pub fn span_query_generator(
        &self,
        prefix: &NativeCausalLmBoundRolePrefix,
        suffix: &Uint32Array,
        boundary: &JsValue,
        cap: &JsValue,
        horizon: &JsValue,
    ) -> Result<NativeCausalLmSpanQueryGenerator, JsValue> {
        let (n, suffix) = stable_prompt(suffix, 1, WINDOW_IDS)?;
        let policy = st_nn::causal_lm::CausalLmSpanQueryPolicy {
            boundary_id: js_u32(boundary, "question boundary")? as usize,
            max_query_tokens: js_u32(cap, "question token cap")? as usize,
        };
        let max = js_u32(horizon, "generation horizon")? as usize;
        self.0
            .span_query_input_count(&prefix.0, n, policy, max)
            .map_err(js_error)?;
        self.0
            .span_query_generator(&prefix.0, &take_stable_ids(suffix, n)?, policy, max)
            .map(NativeCausalLmSpanQueryGenerator)
            .map_err(js_error)
    }
    #[allow(clippy::too_many_arguments)]
    #[wasm_bindgen(js_name=prepareMatchedContrast)]
    pub fn prepare_matched_contrast(
        &self,
        low: &NativeCausalLmBoundRoleReadout,
        high: &NativeCausalLmBoundRoleReadout,
        low_ids: &Uint32Array,
        high_ids: &Uint32Array,
        #[wasm_bindgen(unchecked_param_type = "number")] low_target: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "number")] high_target: &JsValue,
    ) -> Result<NativeCausalLmPreparedBoundRoleMatch, JsValue> {
        let n = low.0.token_count();
        if high.0.token_count() != n {
            return Err(js_error("matched prefixes require equal admitted lengths"));
        }
        id_count_between(low_ids, n, n)?;
        id_count_between(high_ids, n, n)?;
        let t = [
            js_u32(low_target, "low target")? as usize,
            js_u32(high_target, "high target")? as usize,
        ];
        let words = snapshot_ids(super::menu_snapshot(low_ids, n, high_ids, n)?);
        let (x, y) = words.split_at(n);
        self.0
            .prepare_matched_contrast(&low.0, &high.0, x, y, t)
            .map(NativeCausalLmPreparedBoundRoleMatch)
            .map_err(js_error)
    }

    #[wasm_bindgen(js_name = roleDistanceTo)]
    pub fn role_distance_to(&self, endpoint: &Self) -> Result<f64, JsValue> {
        self.0.role_distance_to(&endpoint.0).map_err(js_error)
    }

    #[wasm_bindgen(js_name = roleToward)]
    pub fn role_toward(
        &self,
        endpoint: &Self,
        #[wasm_bindgen(unchecked_param_type = "number")] max_distance: &JsValue,
    ) -> Result<Self, JsValue> {
        let radius = max_distance
            .as_f64()
            .ok_or_else(|| js_error("role distance must be a number"))?;
        self.0
            .role_toward(&endpoint.0, radius)
            .map(Self)
            .map_err(js_error)
    }

    #[wasm_bindgen(js_name=withDecisionLandmarks)]
    pub fn with_decision_landmarks(
        &self,
        cases: &NativeCausalLmBoundRoleNllCases,
        plan_json: &JsString,
    ) -> Result<Self, JsValue> {
        let text = bounded_json_string_from_js(
            plan_json,
            CausalLmDecisionLandmarkPlan::MAX_JSON_BYTES as u64,
            "decision landmarks",
        )?;
        let plan = CausalLmDecisionLandmarkPlan::from_json(text.as_bytes()).map_err(js_error)?;
        let samples = cases.0.iter().map(Arc::as_ref).collect::<Vec<_>>();
        self.0
            .with_decision_landmarks(&samples, plan)
            .map(Self)
            .map_err(js_error)
    }
    #[wasm_bindgen(js_name=withDecisionLandmarkPolicy)]
    pub fn with_decision_landmark_policy(&self, basis: &str, scope: &str) -> Result<Self, JsValue> {
        self.0
            .with_decision_landmark_policy(
                CausalLmDecisionBasis::from_name(basis).map_err(js_error)?,
                CausalLmDecisionScope::from_name(scope).map_err(js_error)?,
            )
            .map(Self)
            .map_err(js_error)
    }
    #[wasm_bindgen(getter, js_name=sourcePlaneGains)]
    pub fn source_plane_gains(&self) -> Option<Vec<f32>> {
        self.0.source_plane_gains().map(Vec::from)
    }
    #[wasm_bindgen(getter, js_name=sourcePlaneScope)]
    pub fn source_plane_scope(&self) -> Option<String> {
        self.0.source_plane_scope().map(|s| s.as_str().to_owned())
    }
    #[wasm_bindgen(js_name=withSourcePlaneScale)]
    pub fn with_source_plane_scale(
        &self,
        #[wasm_bindgen(unchecked_param_type = "number")] factor: &JsValue,
    ) -> Result<Self, JsValue> {
        let v = factor
            .as_f64()
            .ok_or_else(|| js_error("source-plane scale must be a number"))?;
        self.0
            .with_source_plane_scale(v)
            .map(Self)
            .map_err(js_error)
    }
    #[wasm_bindgen(js_name=withSuffixOccurrenceContrast)]
    pub fn with_suffix_occurrence_contrast(&self) -> Result<Self, JsValue> {
        self.0
            .with_suffix_occurrence_contrast()
            .map(Self)
            .map_err(js_error)
    }
    #[wasm_bindgen(js_name=withoutSuffixOccurrenceContrast)]
    pub fn without_suffix_occurrence_contrast(&self) -> Result<Self, JsValue> {
        self.0
            .without_suffix_occurrence_contrast()
            .map(Self)
            .map_err(js_error)
    }
    #[wasm_bindgen(js_name=withSuffixKeyValueReadout)]
    pub fn with_suffix_key_value_readout_init(
        &self,
        keys: &Uint32Array,
        values: &Uint32Array,
        assignment: Option<JsString>,
        initialization: Option<JsString>,
    ) -> Result<Self, JsValue> {
        id_count_between(keys, 2, 2)?;
        id_count_between(values, 2, 2)?;
        let words = snapshot_ids(super::menu_snapshot(keys, 2, values, 2)?);
        let (mode, init) = key_options(assignment, initialization)?;
        self.0
            .with_suffix_key_value_readout_init(
                [words[0], words[1]],
                [words[2], words[3]],
                mode,
                init,
            )
            .map(Self)
            .map_err(js_error)
    }
    #[wasm_bindgen(js_name=withoutSuffixKeyValueReadout)]
    pub fn without_suffix_key_value_readout(&self) -> Result<Self, JsValue> {
        self.0
            .without_suffix_key_value_readout()
            .map(Self)
            .map_err(js_error)
    }
    #[wasm_bindgen(js_name=withSuffixValueSpans)]
    pub fn with_suffix_value_spans(
        &self,
        start: &JsValue,
        delimiter: &JsValue,
        max_tokens: &JsValue,
        follow: Option<JsValue>,
    ) -> Result<Self, JsValue> {
        let follow = follow
            .map(|v| {
                v.as_bool()
                    .ok_or_else(|| js_error("follow must be a boolean"))
            })
            .transpose()?
            .unwrap_or(true);
        self.0
            .with_suffix_value_spans(
                js_u32(start, "start id")? as usize,
                js_u32(delimiter, "delimiter id")? as usize,
                js_u32(max_tokens, "max value tokens")? as usize,
                follow,
            )
            .map(Self)
            .map_err(js_error)
    }
    #[wasm_bindgen(js_name=withSpanPrefixKeys)]
    pub fn with_span_prefix_keys(&self, enabled: Option<JsValue>) -> Result<Self, JsValue> {
        let enabled = enabled
            .map(|v| {
                v.as_bool()
                    .ok_or_else(|| js_error("enabled must be boolean"))
            })
            .transpose()?
            .unwrap_or(true);
        self.0
            .with_span_prefix_keys(enabled)
            .map(Self)
            .map_err(js_error)
    }
    #[wasm_bindgen(js_name=withSpanStopPhase)]
    pub fn with_span_stop_phase(&self, mode: &str) -> Result<Self, JsValue> {
        self.0
            .with_span_stop_phase(mode)
            .map(Self)
            .map_err(js_error)
    }
    #[wasm_bindgen(js_name=withoutSpanStopPhase)]
    pub fn without_span_stop_phase(&self) -> Result<Self, JsValue> {
        self.0.without_span_stop_phase().map(Self).map_err(js_error)
    }
    #[wasm_bindgen(getter,js_name=spanStopPhaseJson)]
    pub fn span_stop_phase_json(&self) -> Result<String, JsValue> {
        serde_json::to_string(&self.0.span_stop_phase()).map_err(js_error)
    }
    #[wasm_bindgen(js_name=proposeSpanStopStep)]
    pub fn propose_span_stop_step(
        &self,
        cases: &NativeCausalLmSourceRadiusCases,
        max_distance: &JsValue,
    ) -> Result<NativeCausalLmBoundRoleReleaseUpdate, JsValue> {
        let d = max_distance
            .as_f64()
            .ok_or_else(|| js_error("span step requires a numeric distance"))?;
        let rows = cases.0.iter().map(Arc::as_ref).collect::<Vec<_>>();
        let u = self.0.propose_span_stop_step(&rows, d).map_err(js_error)?;
        NativeCausalLmBoundRoleReleaseUpdate::new(&u.report, u.artifact)
    }
    #[wasm_bindgen(js_name=withSpanSuccessorTrust)]
    pub fn with_span_successor_trust(
        &self,
        feature: &JsString,
        marker: &JsValue,
        anchors: &Uint32Array,
    ) -> Result<Self, JsValue> {
        self.with_span_successor_trust_transfer(
            feature,
            marker,
            anchors,
            &JsString::from("sigmoid"),
        )
    }
    #[wasm_bindgen(getter,js_name=spanSuccessorTrustWindowJson)]
    pub fn span_successor_trust_window_json(&self) -> Result<String, JsValue> {
        serde_json::to_string(&self.0.span_successor_trust_window().map_err(js_error)?)
            .map_err(js_error)
    }
    #[wasm_bindgen(js_name=withSpanSuccessorTrustMidpoint)]
    pub fn with_span_successor_trust_midpoint(
        &self,
        coordinate: &JsValue,
    ) -> Result<Self, JsValue> {
        let x = coordinate
            .as_f64()
            .ok_or_else(|| js_error("expected a numeric midpoint"))?;
        self.0
            .with_span_successor_trust_midpoint(x)
            .map(Self)
            .map_err(js_error)
    }
    #[wasm_bindgen(getter,js_name=spanSuccessorTrustPolicyJson)]
    pub fn span_successor_trust_policy_json(&self) -> Result<String, JsValue> {
        serde_json::to_string(&self.0.span_successor_trust_policy()).map_err(js_error)
    }
    #[wasm_bindgen(js_name=withSpanSuccessorTrustTransfer)]
    pub fn with_span_successor_trust_transfer(
        &self,
        feature: &JsString,
        marker: &JsValue,
        anchors: &Uint32Array,
        transfer: &JsString,
    ) -> Result<Self, JsValue> {
        id_count_between(anchors, 2, 2)?;
        let aa = snapshot_ids(id_snapshot(anchors, 2)?);
        self.0
            .with_span_successor_trust_transfer(
                &bounded_json_string_from_js(feature, 32, "trust feature")?,
                js_u32(marker, "trust marker")? as usize,
                [aa[0], aa[1]],
                &bounded_json_string_from_js(transfer, 32, "trust transfer")?,
            )
            .map(Self)
            .map_err(js_error)
    }
    #[wasm_bindgen(js_name=withoutSpanSuccessorTrust)]
    pub fn without_span_successor_trust(&self) -> Result<Self, JsValue> {
        self.0
            .without_span_successor_trust()
            .map(Self)
            .map_err(js_error)
    }
    #[wasm_bindgen(getter,js_name=spanSuccessorTrustWeightsJson)]
    pub fn span_successor_trust_weights_json(&self) -> Result<String, JsValue> {
        serde_json::to_string(&self.0.span_successor_trust_weights()).map_err(js_error)
    }
    #[wasm_bindgen(js_name=observeSpanSuccessorTrust)]
    pub fn observe_span_successor_trust(
        &self,
        case: &NativeCausalLmPreparedBoundRoleContinuation,
        decision: &JsValue,
    ) -> Result<String, JsValue> {
        let r = self
            .0
            .observe_span_successor_trust(&case.0, js_u32(decision, "decision")? as usize)
            .map_err(js_error)?;
        serde_json::to_string(&r).map_err(js_error)
    }
    #[wasm_bindgen(js_name=proposeSpanSuccessorTrustStep)]
    pub fn propose_span_successor_trust_step(
        &self,
        cases: &NativeCausalLmSourceRadiusCases,
        max_distance: &JsValue,
    ) -> Result<NativeCausalLmBoundRoleReleaseUpdate, JsValue> {
        let d = max_distance
            .as_f64()
            .ok_or_else(|| js_error("trust step requires a numeric distance"))?;
        let rows = cases.0.iter().map(Arc::as_ref).collect::<Vec<_>>();
        let u = self
            .0
            .propose_span_successor_trust_step(&rows, d)
            .map_err(js_error)?;
        NativeCausalLmBoundRoleReleaseUpdate::new(&u.report, u.artifact)
    }
    #[wasm_bindgen(js_name=proposePartitionedSpanSuccessorTrustStep)]
    pub fn propose_partitioned_span_successor_trust_step(
        &self,
        cases: &NativeCausalLmSourceRadiusCases,
        split_at: &JsValue,
        max_distance: &JsValue,
    ) -> Result<NativeCausalLmBoundRoleReleaseUpdate, JsValue> {
        let at = js_u32(split_at, "split_at")? as usize;
        let d = max_distance
            .as_f64()
            .ok_or_else(|| js_error("trust step requires a numeric distance"))?;
        let rows = cases.0.iter().map(Arc::as_ref).collect::<Vec<_>>();
        let u = self
            .0
            .propose_partitioned_span_successor_trust_step(&rows, at, d)
            .map_err(js_error)?;
        NativeCausalLmBoundRoleReleaseUpdate::new(&u.report, u.artifact)
    }
    #[wasm_bindgen(js_name=proposeBacktrackedSpanSuccessorTrustStep)]
    pub fn propose_backtracked_span_successor_trust_step(
        &self,
        cases: &NativeCausalLmSourceRadiusCases,
        max_distance: &JsValue,
        max_trials: &JsValue,
        split_at: Option<JsValue>,
    ) -> Result<NativeCausalLmBoundRoleReleaseUpdate, JsValue> {
        let d = max_distance
            .as_f64()
            .ok_or_else(|| js_error("trust step requires a numeric distance"))?;
        let limit = js_u32(max_trials, "max_trials")? as usize;
        let at = split_at
            .as_ref()
            .filter(|x| !x.is_null() && !x.is_undefined())
            .map(|x| js_u32(x, "split_at").map(|v| v as usize))
            .transpose()?;
        let rows = cases.0.iter().map(Arc::as_ref).collect::<Vec<_>>();
        let u = self
            .0
            .propose_backtracked_span_successor_trust_step(&rows, d, limit, at)
            .map_err(js_error)?;
        NativeCausalLmBoundRoleReleaseUpdate::new(&u.report, u.artifact)
    }
    #[wasm_bindgen(js_name=prepareSpanBypassReference)]
    pub fn prepare_span_bypass_reference(
        &self,
        prompt: &NativeCausalLmBoundRoleReadout,
        horizon: &JsValue,
    ) -> Result<NativeCausalLmSpanBypassReference, JsValue> {
        let n = js_u32(horizon, "horizon")? as usize;
        self.0
            .prepare_span_bypass_reference(&prompt.0, n)
            .map(|r| NativeCausalLmSpanBypassReference(Arc::new(r)))
            .map_err(js_error)
    }
    #[wasm_bindgen(js_name=fitSpanGainCalibration)]
    pub fn fit_span_gain_calibration(
        &self,
        copies: &NativeCausalLmSourceRadiusCases,
        references: &NativeCausalLmSpanBypassReferences,
        required_copy_margin: &JsValue,
    ) -> Result<NativeCausalLmBoundRoleReleaseUpdate, JsValue> {
        self.fit_span_gain_calibration_with_constraint(
            copies,
            references,
            required_copy_margin,
            "soft",
        )
    }
    #[wasm_bindgen(js_name=fitSpanGainCalibrationWithConstraint)]
    pub fn fit_span_gain_calibration_with_constraint(
        &self,
        copies: &NativeCausalLmSourceRadiusCases,
        references: &NativeCausalLmSpanBypassReferences,
        required_copy_margin: &JsValue,
        delegate_constraint: &str,
    ) -> Result<NativeCausalLmBoundRoleReleaseUpdate, JsValue> {
        self.fit_span_gain_calibration_with_objective(
            copies,
            references,
            required_copy_margin,
            delegate_constraint,
            "latent_mse",
        )
    }
    #[wasm_bindgen(js_name=fitSpanGainCalibrationWithObjective)]
    pub fn fit_span_gain_calibration_with_objective(
        &self,
        copies: &NativeCausalLmSourceRadiusCases,
        references: &NativeCausalLmSpanBypassReferences,
        required_copy_margin: &JsValue,
        delegate_constraint: &str,
        objective: &str,
    ) -> Result<NativeCausalLmBoundRoleReleaseUpdate, JsValue> {
        let constraint = DelegateGainConstraint::parse(delegate_constraint).map_err(js_error)?;
        let objective = GainCalibrationObjective::parse(objective).map_err(js_error)?;
        let gap = required_copy_margin
            .as_f64()
            .ok_or_else(|| js_error("expected numeric copy clearance"))?;
        let cs = copies.0.iter().map(Arc::as_ref).collect::<Vec<_>>();
        let rs = references.0.iter().map(Arc::as_ref).collect::<Vec<_>>();
        let u = self
            .0
            .fit_span_gain_calibration_with_objective(&cs, &rs, gap, constraint, objective)
            .map_err(js_error)?;
        NativeCausalLmBoundRoleReleaseUpdate::new(&u.report, u.artifact)
    }
    #[wasm_bindgen(js_name=proposeSpanDelegationStep)]
    pub fn propose_span_delegation_step(
        &self,
        copies: &NativeCausalLmSourceRadiusCases,
        references: &NativeCausalLmSpanBypassReferences,
        fit: &str,
        max_distance: &JsValue,
        max_trials: &JsValue,
    ) -> Result<NativeCausalLmBoundRoleReleaseUpdate, JsValue> {
        self.propose_span_delegation_step_with_direction(
            copies,
            references,
            fit,
            max_distance,
            max_trials,
            "loss_gradient",
        )
    }
    #[wasm_bindgen(js_name=proposeSpanDelegationStepWithDirection)]
    pub fn propose_span_delegation_step_with_direction(
        &self,
        copies: &NativeCausalLmSourceRadiusCases,
        references: &NativeCausalLmSpanBypassReferences,
        fit: &str,
        max_distance: &JsValue,
        max_trials: &JsValue,
        direction: &str,
    ) -> Result<NativeCausalLmBoundRoleReleaseUpdate, JsValue> {
        let direction = DelegationDirection::from_name(direction).map_err(js_error)?;
        let fit = DelegationFit::from_name(fit).map_err(js_error)?;
        let d = max_distance
            .as_f64()
            .ok_or_else(|| js_error("expected numeric delegation distance"))?;
        let n = js_u32(max_trials, "max_trials")? as usize;
        let cs = copies.0.iter().map(Arc::as_ref).collect::<Vec<_>>();
        let rs = references.0.iter().map(Arc::as_ref).collect::<Vec<_>>();
        let u = self
            .0
            .propose_span_delegation_step_with_direction(&cs, &rs, fit, d, n, direction)
            .map_err(js_error)?;
        NativeCausalLmBoundRoleReleaseUpdate::new(&u.report, u.artifact)
    }
    #[wasm_bindgen(js_name=withSpanSuccessor)]
    pub fn with_span_successor(&self, mode: &str) -> Result<Self, JsValue> {
        self.0.with_span_successor(mode).map(Self).map_err(js_error)
    }
    #[wasm_bindgen(js_name=withoutSpanSuccessor)]
    pub fn without_span_successor(&self) -> Result<Self, JsValue> {
        self.0.without_span_successor().map(Self).map_err(js_error)
    }
    #[wasm_bindgen(getter,js_name=spanSuccessorJson)]
    pub fn span_successor_json(&self) -> Result<String, JsValue> {
        serde_json::to_string(&self.0.span_successor()).map_err(js_error)
    }
    #[wasm_bindgen(js_name=proposeSpanSuccessorStep)]
    pub fn propose_span_successor_step(
        &self,
        cases: &NativeCausalLmSourceRadiusCases,
        max_distance: &JsValue,
    ) -> Result<NativeCausalLmBoundRoleReleaseUpdate, JsValue> {
        let d = max_distance
            .as_f64()
            .ok_or_else(|| js_error("span step requires a numeric distance"))?;
        let rows = cases.0.iter().map(Arc::as_ref).collect::<Vec<_>>();
        let u = self
            .0
            .propose_span_successor_step(&rows, d)
            .map_err(js_error)?;
        NativeCausalLmBoundRoleReleaseUpdate::new(&u.report, u.artifact)
    }
    #[wasm_bindgen(js_name=proposeSpanTrajectoryStep)]
    pub fn propose_span_trajectory_step(
        &self,
        cases: &NativeCausalLmSourceRadiusCases,
        max_distance: &JsValue,
        fit: &str,
    ) -> Result<NativeCausalLmBoundRoleReleaseUpdate, JsValue> {
        let d = max_distance
            .as_f64()
            .ok_or_else(|| js_error("span step requires a numeric distance"))?;
        let fit = st_nn::causal_lm::CausalLmSpanFit::from_name(fit).map_err(js_error)?;
        let rows = cases.0.iter().map(Arc::as_ref).collect::<Vec<_>>();
        let u = self
            .0
            .propose_span_trajectory_step(&rows, d, fit)
            .map_err(js_error)?;
        NativeCausalLmBoundRoleReleaseUpdate::new(&u.report, u.artifact)
    }
    #[wasm_bindgen(js_name=withoutSuffixValueSpans)]
    pub fn without_suffix_value_spans(&self) -> Result<Self, JsValue> {
        self.0
            .without_suffix_value_spans()
            .map(Self)
            .map_err(js_error)
    }
    #[wasm_bindgen(js_name=withObservedSuffixKeySource)]
    pub fn with_observed_suffix_key_source(&self) -> Result<Self, JsValue> {
        self.0
            .with_observed_suffix_key_source()
            .map(Self)
            .map_err(js_error)
    }
    #[wasm_bindgen(js_name=withObservedSuffixKeyValueReadout)]
    pub fn with_observed_suffix_key_value_readout(
        &self,
        values: &Uint32Array,
        assignment: Option<JsString>,
        initialization: Option<JsString>,
    ) -> Result<Self, JsValue> {
        id_count_between(values, 2, 2)?;
        let slots = snapshot_ids(id_snapshot(values, 2)?);
        let (mode, init) = key_options(assignment, initialization)?;
        self.0
            .with_observed_suffix_key_value_readout([slots[0], slots[1]], mode, init)
            .map(Self)
            .map_err(js_error)
    }
    #[wasm_bindgen(js_name=withSuffixOccurrenceOrderControl)]
    pub fn with_suffix_occurrence_order_control(&self) -> Result<Self, JsValue> {
        self.0
            .with_suffix_occurrence_order_control()
            .map(Self)
            .map_err(js_error)
    }
    #[wasm_bindgen(js_name=withSuffixModulation)]
    pub fn with_suffix_modulation(&self, signal: &str) -> Result<Self, JsValue> {
        let signal = st_nn::causal_lm::CausalLmSuffixSignal::from_name(signal).map_err(js_error)?;
        self.0
            .with_suffix_modulation(signal)
            .map(Self)
            .map_err(js_error)
    }
    #[wasm_bindgen(js_name=withoutSuffixModulation)]
    pub fn without_suffix_modulation(&self) -> Result<Self, JsValue> {
        self.0
            .without_suffix_modulation()
            .map(Self)
            .map_err(js_error)
    }
    #[wasm_bindgen(js_name=suffixModulationWeights)]
    pub fn suffix_modulation_weights(&self) -> Option<Vec<f32>> {
        self.0.suffix_modulation_weights().map(Vec::from)
    }
    #[wasm_bindgen(js_name=withSuffixReadout)]
    pub fn with_suffix_readout(&self, mode: &str, scope: &str) -> Result<Self, JsValue> {
        let m = st_nn::causal_lm::CausalLmSuffixReadoutMode::from_name(mode).map_err(js_error)?;
        let s = CausalLmSourcePlaneScope::from_name(scope).map_err(js_error)?;
        self.0.with_suffix_readout(m, s).map(Self).map_err(js_error)
    }
    #[wasm_bindgen(js_name=withoutSuffixReadout)]
    pub fn without_suffix_readout(&self) -> Result<Self, JsValue> {
        self.0.without_suffix_readout().map(Self).map_err(js_error)
    }
    #[wasm_bindgen(js_name=suffixReadoutWeights)]
    pub fn suffix_readout_weights(&self) -> Option<Vec<f32>> {
        self.0.suffix_readout_weights().map(Vec::from)
    }
    #[wasm_bindgen(js_name=proposeSuffixPositionPairStep)]
    pub fn propose_suffix_position_pair_step(
        &self,
        cases: &NativeCausalLmSuffixPositionPairs,
        max_distance: &JsValue,
    ) -> Result<NativeCausalLmBoundRoleReleaseUpdate, JsValue> {
        let d = max_distance
            .as_f64()
            .ok_or_else(|| js_error("suffix step requires a numeric distance"))?;
        let rows: Vec<_> = cases.0.iter().map(Arc::as_ref).collect();
        let u = self
            .0
            .propose_suffix_position_pair_step(&rows, d)
            .map_err(js_error)?;
        NativeCausalLmBoundRoleReleaseUpdate::new(&u.report, u.artifact)
    }
    #[wasm_bindgen(js_name=suffixPairingPreflightJson)]
    pub fn suffix_pairing_preflight_json(
        &self,
        pairs: &NativeCausalLmSuffixKeySwapPairs,
        right_order: Option<Uint32Array>,
    ) -> Result<String, JsValue> {
        let order = swap_order(pairs, right_order)?;
        let rows = pairs.0.iter().map(Arc::as_ref).collect::<Vec<_>>();
        let report = self
            .0
            .suffix_pairing_preflight(&rows, order.as_deref())
            .map_err(js_error)?;
        serde_json::to_string(&report).map_err(js_error)
    }
    #[wasm_bindgen(js_name=proposeSuffixPairCeStep)]
    pub fn propose_suffix_pair_ce_step(
        &self,
        pairs: &NativeCausalLmSuffixKeySwapPairs,
        max_distance: &JsValue,
    ) -> Result<NativeCausalLmBoundRoleReleaseUpdate, JsValue> {
        let d = max_distance
            .as_f64()
            .ok_or_else(|| js_error("expected numeric distance"))?;
        let rows = pairs.0.iter().map(Arc::as_ref).collect::<Vec<_>>();
        let u = self
            .0
            .propose_suffix_pair_ce_step(&rows, d)
            .map_err(js_error)?;
        NativeCausalLmBoundRoleReleaseUpdate::new(&u.report, u.artifact)
    }
    /// Training only: "worst_excess" replaces mean conditional NLL with worst
    /// at unit strength, retaining the full-CE acceptance check.
    #[wasm_bindgen(js_name=proposeSuffixPairMarginStep)]
    pub fn propose_suffix_pair_margin_step(
        &self,
        pairs: &NativeCausalLmSuffixKeySwapPairs,
        max_distance: &JsValue,
        strength: &JsValue,
        reduction: &str,
        right_order: Option<Uint32Array>,
    ) -> Result<NativeCausalLmBoundRoleReleaseUpdate, JsValue> {
        let mode = st_nn::causal_lm::CausalLmSuffixPairReduction::from_name(reduction)
            .map_err(js_error)?;
        let (d, s, order) = swap_inputs(pairs, max_distance, strength, right_order)?;
        let rows = pairs.0.iter().map(Arc::as_ref).collect::<Vec<_>>();
        let u = self
            .0
            .propose_suffix_pair_margin_step(&rows, d, s, mode, order.as_deref())
            .map_err(js_error)?;
        NativeCausalLmBoundRoleReleaseUpdate::new(&u.report, u.artifact)
    }
    #[wasm_bindgen(js_name=proposeSuffixKeySwapStep)]
    pub fn propose_suffix_key_swap_step(
        &self,
        pairs: &NativeCausalLmSuffixKeySwapPairs,
        max_distance: &JsValue,
        strength: &JsValue,
        right_order: Option<Uint32Array>,
    ) -> Result<NativeCausalLmBoundRoleReleaseUpdate, JsValue> {
        self.key_swap_dispatch(None, pairs, max_distance, strength, right_order)
    }
    #[wasm_bindgen(js_name=proposeSuffixMassGuardStep)]
    pub fn propose_suffix_mass_guard_step(
        &self,
        pairs: &NativeCausalLmSuffixKeySwapPairs,
        max_distance: &JsValue,
        strength: &JsValue,
        right_order: Option<Uint32Array>,
    ) -> Result<NativeCausalLmBoundRoleReleaseUpdate, JsValue> {
        self.key_swap_dispatch(
            Some(CausalLmSuffixMassSearch::Fixed),
            pairs,
            max_distance,
            strength,
            right_order,
        )
    }
    #[wasm_bindgen(js_name=proposeSuffixMassSearchStep)]
    pub fn propose_suffix_mass_search_step(
        &self,
        pairs: &NativeCausalLmSuffixKeySwapPairs,
        max_distance: &JsValue,
        strength: &JsValue,
        search: &str,
        right_order: Option<Uint32Array>,
    ) -> Result<NativeCausalLmBoundRoleReleaseUpdate, JsValue> {
        let policy = CausalLmSuffixMassSearch::from_name(search).map_err(js_error)?;
        self.key_swap_dispatch(Some(policy), pairs, max_distance, strength, right_order)
    }
    #[wasm_bindgen(js_name=beginSuffixCeTrack)]
    pub fn begin_suffix_ce_track(
        &self,
        pairs: &NativeCausalLmSuffixKeySwapPairs,
        max_distance: &JsValue,
        strength: &JsValue,
        gate: &str,
        max_steps: &JsValue,
        right_order: Option<Uint32Array>,
    ) -> Result<NativeCausalLmSuffixCeTrack, JsValue> {
        let gate = st_nn::causal_lm::CausalLmSuffixCeGate::from_name(gate).map_err(js_error)?;
        let count = js_u32(max_steps, "CE track step budget")?;
        let (d, s, order) = swap_inputs(pairs, max_distance, strength, right_order)?;
        self.0
            .begin_suffix_ce_track(pairs.0.clone(), d, s, gate, count, order.as_deref())
            .map(NativeCausalLmSuffixCeTrack)
            .map_err(js_error)
    }
    #[wasm_bindgen(js_name=proposeSuffixAddressStep)]
    pub fn propose_suffix_address_step(
        &self,
        cases: &NativeCausalLmSourceRadiusCases,
        max_distance: &JsValue,
        fit: &str,
    ) -> Result<NativeCausalLmBoundRoleReleaseUpdate, JsValue> {
        let radius = max_distance
            .as_f64()
            .ok_or_else(|| js_error("suffix step requires a numeric distance"))?;
        let fit = st_nn::causal_lm::CausalLmSuffixAddressFit::from_name(fit).map_err(js_error)?;
        let rows: Vec<_> = cases.0.iter().map(Arc::as_ref).collect();
        let u = self
            .0
            .propose_suffix_address_step(&rows, radius, fit)
            .map_err(js_error)?;
        NativeCausalLmBoundRoleReleaseUpdate::new(&u.report, u.artifact)
    }
    #[wasm_bindgen(js_name=proposeSuffixReadoutStep)]
    pub fn propose_suffix_readout_step(
        &self,
        cases: &NativeCausalLmSourceRadiusCases,
        max_distance: &JsValue,
        competition_json: Option<JsString>,
    ) -> Result<NativeCausalLmBoundRoleReleaseUpdate, JsValue> {
        let recipe = competition_json.as_ref().map(competition).transpose()?;
        let d = max_distance
            .as_f64()
            .ok_or_else(|| js_error("suffix step requires a numeric distance"))?;
        let rows: Vec<_> = cases.0.iter().map(Arc::as_ref).collect();
        let u = self
            .0
            .propose_suffix_readout_step_with_competition(&rows, d, recipe)
            .map_err(js_error)?;
        NativeCausalLmBoundRoleReleaseUpdate::new(&u.report, u.artifact)
    }
    #[wasm_bindgen(js_name=withSourcePlaneScope)]
    pub fn with_source_plane_scope(&self, scope: &str) -> Result<Self, JsValue> {
        self.0
            .with_source_plane_scope(CausalLmSourcePlaneScope::from_name(scope).map_err(js_error)?)
            .map(Self)
            .map_err(js_error)
    }
    #[wasm_bindgen(js_name=withSourcePlaneTurn)]
    pub fn with_source_plane_turn(
        &self,
        #[wasm_bindgen(unchecked_param_type = "number")] turns: &JsValue,
    ) -> Result<Self, JsValue> {
        let turns = turns
            .as_f64()
            .ok_or_else(|| js_error("source-plane turn must be a number"))?;
        self.0
            .with_source_plane_turn(turns)
            .map(Self)
            .map_err(js_error)
    }
    #[wasm_bindgen(js_name=withSourcePlane)]
    pub fn with_source_plane(&self) -> Result<Self, JsValue> {
        self.0.with_source_plane().map(Self).map_err(js_error)
    }
    #[wasm_bindgen(js_name=withSourcePlanePolicy)]
    pub fn with_source_plane_policy(&self, policy: &str) -> Result<Self, JsValue> {
        self.0
            .with_source_plane_policy(
                CausalLmSourcePlanePolicy::from_name(policy).map_err(js_error)?,
            )
            .map(Self)
            .map_err(js_error)
    }
    #[wasm_bindgen(js_name=withoutSourcePlane)]
    pub fn without_source_plane(&self) -> Result<Self, JsValue> {
        self.0.without_source_plane().map(Self).map_err(js_error)
    }
    #[wasm_bindgen(js_name=withCenteredDecisionResidual)]
    pub fn with_centered_decision_residual(&self) -> Result<Self, JsValue> {
        self.0
            .with_centered_decision_residual()
            .map(Self)
            .map_err(js_error)
    }
    #[wasm_bindgen(js_name=withCenteredDecisionPolicy)]
    pub fn with_centered_decision_policy(&self, policy: &str) -> Result<Self, JsValue> {
        let policy = st_nn::causal_lm::CausalLmCenteredDecisionPolicy::from_name(policy)
            .map_err(js_error)?;
        self.0
            .with_centered_decision_policy(policy)
            .map(Self)
            .map_err(js_error)
    }
    #[wasm_bindgen(js_name=withoutCenteredDecisionResidual)]
    pub fn without_centered_decision_residual(&self) -> Result<Self, JsValue> {
        self.0
            .without_centered_decision_residual()
            .map(Self)
            .map_err(js_error)
    }
    #[wasm_bindgen(js_name=withoutDecisionLandmarks)]
    pub fn without_decision_landmarks(&self) -> Result<Self, JsValue> {
        self.0
            .without_decision_landmarks()
            .map(Self)
            .map_err(js_error)
    }
    #[wasm_bindgen(js_name = withPrefixRotation)]
    pub fn with_prefix_rotation(
        &self,
        low: &NativeCausalLmBoundRoleReadout,
        high: &NativeCausalLmBoundRoleReadout,
        mode: &str,
    ) -> Result<Self, JsValue> {
        self.0
            .with_prefix_rotation(&low.0, &high.0, mode)
            .map(Self)
            .map_err(js_error)
    }

    #[wasm_bindgen(js_name = withPrefixRotationMode)]
    pub fn with_prefix_rotation_mode(&self, mode: &str) -> Result<Self, JsValue> {
        self.0
            .with_prefix_rotation_mode(mode)
            .map(Self)
            .map_err(js_error)
    }

    #[wasm_bindgen(js_name = withoutPrefixRotation)]
    pub fn without_prefix_rotation(&self) -> Result<Self, JsValue> {
        self.0.without_prefix_rotation().map(Self).map_err(js_error)
    }

    #[wasm_bindgen(js_name = withPrefixCueCarrier)]
    pub fn with_prefix_cue_carrier(&self, mode: &str) -> Result<Self, JsValue> {
        let mode = st_nn::causal_lm::CausalLmPrefixCueCarrier::from_name(mode).map_err(js_error)?;
        self.0
            .with_prefix_cue_carrier(mode)
            .map(Self)
            .map_err(js_error)
    }

    #[wasm_bindgen(js_name = withoutPrefixCueCarrier)]
    pub fn without_prefix_cue_carrier(&self) -> Result<Self, JsValue> {
        self.0
            .without_prefix_cue_carrier()
            .map(Self)
            .map_err(js_error)
    }

    #[wasm_bindgen(js_name = prefixRotationObservationJson)]
    pub fn prefix_rotation_observation_json(
        &self,
        view: &NativeCausalLmBoundRoleReadout,
    ) -> Result<String, JsValue> {
        serde_json::to_string(
            &self
                .0
                .prefix_rotation_observation(&view.0)
                .map_err(js_error)?,
        )
        .map_err(js_error)
    }

    #[wasm_bindgen(js_name = withCompanionLink)]
    pub fn with_companion_link(
        &self,
        readout: &NativeCausalLmBoundRoleReadout,
    ) -> Result<Self, JsValue> {
        self.0
            .with_companion_link(&readout.0)
            .map(Self)
            .map_err(js_error)
    }

    #[wasm_bindgen(js_name = withoutCompanionLink)]
    pub fn without_companion_link(&self) -> Result<Self, JsValue> {
        self.0.without_companion_link().map(Self).map_err(js_error)
    }

    /// Set or clear a bounded fixed contrast derived from two observed positions.
    #[wasm_bindgen(js_name = withContentContrast)]
    pub fn with_content_contrast(&self, contrast_json: Option<JsString>) -> Result<Self, JsValue> {
        let contrast = contrast_json
            .as_ref()
            .map(|json| {
                let text = bounded_json_string_from_js(
                    json,
                    ContentContrast::MAX_JSON_BYTES as u64,
                    "bound role content contrast",
                )?;
                ContentContrast::from_json(text.as_bytes()).map_err(js_error)
            })
            .transpose()?;
        self.0
            .with_content_contrast(contrast)
            .map(Self)
            .map_err(js_error)
    }

    /// Select the output scope of the fixed content term, not of the learned role.
    #[wasm_bindgen(js_name = withContentOutputScope)]
    pub fn with_content_output_scope(&self, scope: &JsString) -> Result<Self, JsValue> {
        let scope = bounded_json_string_from_js(scope, 32, "bound role content output scope")?;
        self.0
            .with_content_output_scope(&scope)
            .map(Self)
            .map_err(js_error)
    }

    /// Scope the fixed contrast to observed IDs for the first N predictions, then use all IDs.
    #[wasm_bindgen(js_name = withObservedContentPrefix)]
    pub fn with_observed_content_prefix(
        &self,
        #[wasm_bindgen(unchecked_param_type = "number")] decisions: &JsValue,
    ) -> Result<Self, JsValue> {
        let n = js_u32(decisions, "observed content prefix length")? as usize;
        self.0
            .with_observed_content_prefix(n)
            .map(Self)
            .map_err(js_error)
    }

    /// Read a two-column precision reference without running the vocabulary head.
    #[wasm_bindgen(js_name = normalizedContentPrecisionJson)]
    pub fn normalized_content_precision_json(
        &self,
        readout: &NativeCausalLmBoundRoleReadout,
    ) -> Result<String, JsValue> {
        let report = self
            .0
            .normalized_content_precision(&readout.0)
            .map_err(js_error)?;
        serde_json::to_string(&report).map_err(js_error)
    }

    /// Freeze one route locally. Pinned multi-route artifacts from Rust/Python
    /// can also be loaded unchanged with fromJson.
    #[wasm_bindgen(js_name = fromReadout)]
    pub fn from_readout(
        readout: &NativeCausalLmBoundRoleReadout,
        shared: &Float32Array,
        role: &Float32Array,
        #[wasm_bindgen(unchecked_param_type = "number")] gain: &JsValue,
        site: &JsString,
    ) -> Result<Self, JsValue> {
        let gain = keyed_readout::gain_value(gain)?;
        // Snapshot both arrays before site parsing or Rust allocation grows WASM memory.
        let shared = cue_snapshot(shared, readout.0.width())?;
        let role = cue_snapshot(role, readout.0.role_values())?;
        let site = keyed_readout::role_site(site)?;
        Artifact::from_readouts(&[&readout.0], &shared.to_vec(), &role.to_vec(), gain, site)
            .map(Self)
            .map_err(js_error)
    }

    #[wasm_bindgen(js_name = fromJson)]
    pub fn from_json(payload: &JsString, expected_id: &JsString) -> Result<Self, JsValue> {
        let pin = bounded_json_string_from_js(expected_id, 71, "bound role pin")?;
        let text = bounded_json_string_from_js(
            payload,
            Artifact::MAX_PAYLOAD_BYTES as u64,
            "bound role artifact",
        )?;
        Artifact::from_json(text.as_bytes(), &pin)
            .map(Self)
            .map_err(js_error)
    }

    #[wasm_bindgen(js_name = toJson)]
    pub fn to_json(&self) -> Result<String, JsValue> {
        self.0.to_json().map_err(js_error)
    }

    #[wasm_bindgen(getter, js_name = artifactId)]
    pub fn artifact_id(&self) -> String {
        self.0.artifact_id().to_owned()
    }

    #[wasm_bindgen(getter, js_name = roleParameters)]
    pub fn role_parameters(&self) -> Vec<f32> {
        self.0.role_parameters().to_vec()
    }

    /// Check a prepared origin without projecting logits or advancing the cache.
    #[wasm_bindgen(js_name = validateOrigin)]
    pub fn validate_origin(&self, readout: &NativeCausalLmBoundRoleReadout) -> Result<(), JsValue> {
        self.0.validate_origin(&readout.0).map_err(js_error)
    }

    #[wasm_bindgen(js_name = roleLogits)]
    pub fn role_logits(
        &self,
        readout: &NativeCausalLmBoundRoleReadout,
    ) -> Result<Vec<f32>, JsValue> {
        self.0.role_logits(&readout.0).map_err(js_error)
    }

    /// Unscaled scores on an already advanced readout; zero denotes the first prediction.
    #[wasm_bindgen(js_name = roleLogitsAfter)]
    pub fn role_logits_after(
        &self,
        readout: &NativeCausalLmBoundRoleReadout,
        #[wasm_bindgen(unchecked_param_type = "number")] completed_decisions: &JsValue,
    ) -> Result<Vec<f32>, JsValue> {
        let n = js_u32(completed_decisions, "completed decisions")? as usize;
        self.0.role_logits_after(&readout.0, n).map_err(js_error)
    }

    #[wasm_bindgen(js_name = proposeReleaseStep)]
    pub fn propose_release_step(
        &self,
        first: &NativeCausalLmBoundRoleReadout,
        second: &NativeCausalLmBoundRoleReadout,
        plan_json: &JsString,
    ) -> Result<NativeCausalLmBoundRoleReleaseUpdate, JsValue> {
        let text = bounded_json_string_from_js(
            plan_json,
            CausalLmBoundRoleReleasePlan::MAX_JSON_BYTES as u64,
            "bound role release training plan",
        )?;
        let plan = CausalLmBoundRoleReleasePlan::from_json(text.as_bytes()).map_err(js_error)?;
        let update = self
            .0
            .propose_release_step(&first.0, &second.0, &plan)
            .map_err(js_error)?;
        NativeCausalLmBoundRoleReleaseUpdate::new(&update.report, update.artifact)
    }

    #[wasm_bindgen(js_name = prepareReleaseBank)]
    pub fn prepare_release_bank(
        &self,
        pairs: &NativeCausalLmBoundRoleReleasePairs,
        plan_json: &JsString,
    ) -> Result<NativeCausalLmPreparedBoundRoleReleaseBank, JsValue> {
        let text = bounded_json_string_from_js(
            plan_json,
            CausalLmBoundRoleReleaseBankPlan::MAX_JSON_BYTES as u64,
            "bound role release bank plan",
        )?;
        let plan =
            CausalLmBoundRoleReleaseBankPlan::from_json(text.as_bytes()).map_err(js_error)?;
        let views: Vec<_> = pairs
            .0
            .iter()
            .map(|[first, second]| [first, second])
            .collect();
        self.0
            .prepare_release_bank(&views, &plan)
            .map(NativeCausalLmPreparedBoundRoleReleaseBank)
            .map_err(js_error)
    }

    #[wasm_bindgen(js_name = proposeCrossedFirstStep)]
    pub fn propose_crossed_first_step(
        &self,
        cases: &NativeCausalLmBoundRoleNllCases,
        ab_positive: &Uint32Array,
        #[wasm_bindgen(unchecked_param_type = "number")] mix: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "number")] max_distance: &JsValue,
    ) -> Result<NativeCausalLmBoundRoleReleaseUpdate, JsValue> {
        let mix = mix
            .as_f64()
            .ok_or_else(|| js_error("crossed mix must be a number"))?;
        let max_distance = max_distance
            .as_f64()
            .ok_or_else(|| js_error("role distance must be a number"))?;
        let (samples, prompt) = cases.crossed(ab_positive)?;
        let u = self
            .0
            .propose_crossed_first_step(samples, &prompt, mix, max_distance)
            .map_err(js_error)?;
        NativeCausalLmBoundRoleReleaseUpdate::new(&u.report, u.artifact)
    }

    #[wasm_bindgen(js_name = proposeCrossedFirstOutsideStep)]
    pub fn propose_crossed_first_outside_step(
        &self,
        cases: &NativeCausalLmBoundRoleNllCases,
        ab_positive: &Uint32Array,
        #[wasm_bindgen(unchecked_param_type = "number")] mix: &JsValue,
        outside_policy: &str,
        #[wasm_bindgen(unchecked_param_type = "number")] outside_weight: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "number")] max_distance: &JsValue,
    ) -> Result<NativeCausalLmBoundRoleReleaseUpdate, JsValue> {
        let mix = mix
            .as_f64()
            .ok_or_else(|| js_error("crossed mix must be a number"))?;
        let outside_weight = outside_weight
            .as_f64()
            .ok_or_else(|| js_error("outside weight must be a number"))?;
        let max_distance = max_distance
            .as_f64()
            .ok_or_else(|| js_error("role distance must be a number"))?;
        let policy =
            st_nn::causal_lm::OpenOutsidePressure::from_name(outside_policy).map_err(js_error)?;
        let (samples, prompt) = cases.crossed(ab_positive)?;
        let u = self
            .0
            .propose_crossed_first_outside_step(
                samples,
                &prompt,
                mix,
                policy,
                outside_weight,
                max_distance,
            )
            .map_err(js_error)?;
        NativeCausalLmBoundRoleReleaseUpdate::new(&u.report, u.artifact)
    }

    #[wasm_bindgen(js_name = fitSourceRadiusCohort)]
    pub fn fit_source_radius_cohort(
        cohort: &NativeCausalLmSourceRadiusCohort,
        #[wasm_bindgen(unchecked_param_type = "number")] max_scale: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "number")] l2: &JsValue,
    ) -> Result<NativeCausalLmSourceRadiusCohortUpdate, JsValue> {
        let number = |v: &JsValue| {
            v.as_f64()
                .ok_or_else(|| js_error("source radius fit requires numeric parameters"))
        };
        let rows: Vec<Vec<_>> = cohort
            .0
            .iter()
            .map(|(_, cs)| cs.iter().map(Arc::as_ref).collect())
            .collect();
        let groups: Vec<_> = cohort
            .0
            .iter()
            .zip(&rows)
            .map(|((p, _), cs)| (p, cs.as_slice()))
            .collect();
        let u = Artifact::fit_source_radius_cohort(&groups, number(max_scale)?, number(l2)?)
            .map_err(js_error)?;
        Ok(NativeCausalLmSourceRadiusCohortUpdate {
            report: serde_json::to_string(&u.report).map_err(js_error)?,
            parents: u.report.members.into_iter().map(|m| m.parent_id).collect(),
            artifacts: u.artifacts.map(|v| v.into_iter().map(Some).collect()),
        })
    }
    #[wasm_bindgen(js_name = fitSourcePlaneRadius)]
    pub fn fit_source_plane_radius(
        &self,
        cases: &NativeCausalLmSourceRadiusCases,
        #[wasm_bindgen(unchecked_param_type = "number")] max_scale: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "number")] l2: &JsValue,
    ) -> Result<NativeCausalLmBoundRoleReleaseUpdate, JsValue> {
        let number = |n: &JsValue| {
            n.as_f64()
                .ok_or_else(|| js_error("source radius fit requires numeric parameters"))
        };
        let rows: Vec<_> = cases.0.iter().map(Arc::as_ref).collect();
        let u = self
            .0
            .fit_source_plane_radius(&rows, number(max_scale)?, number(l2)?)
            .map_err(js_error)?;
        NativeCausalLmBoundRoleReleaseUpdate::new(&u.report, u.artifact)
    }
    #[wasm_bindgen(js_name = proposeCrossedSourcePlaneStep)]
    pub fn propose_crossed_source_plane_step(
        &self,
        cases: &NativeCausalLmBoundRoleNllCases,
        ab_positive: &Uint32Array,
        fit: &str,
        #[wasm_bindgen(unchecked_param_type = "number")] max_distance: &JsValue,
    ) -> Result<NativeCausalLmBoundRoleReleaseUpdate, JsValue> {
        let max_distance = max_distance
            .as_f64()
            .ok_or_else(|| js_error("role distance must be a number"))?;
        let fit = st_nn::causal_lm::CausalLmCrossedPlaneFit::from_name(fit).map_err(js_error)?;
        let (samples, prompt) = cases.crossed(ab_positive)?;
        let u = self
            .0
            .propose_crossed_source_plane_step(samples, &prompt, fit, max_distance)
            .map_err(js_error)?;
        NativeCausalLmBoundRoleReleaseUpdate::new(&u.report, u.artifact)
    }

    #[wasm_bindgen(js_name = proposeContinuationNllStep)]
    pub fn propose_continuation_nll_step(
        &self,
        cases: &NativeCausalLmBoundRoleNllCases,
        plan_json: &JsString,
        competition_json: Option<JsString>,
        objective_json: Option<JsString>,
    ) -> Result<NativeCausalLmBoundRoleReleaseUpdate, JsValue> {
        let plan = nll_plan(plan_json)?;
        let samples: Vec<_> = cases.0.iter().map(Arc::as_ref).collect();
        let update = self
            .0
            .propose_continuation_nll_with_objective(
                &samples,
                &plan,
                objective(competition_json, objective_json)?,
            )
            .map_err(js_error)?;
        NativeCausalLmBoundRoleReleaseUpdate::new(&update.report, update.artifact)
    }

    #[wasm_bindgen(js_name=proposeContinuationNllAlternatives, unchecked_return_type="Record<'full' | 'membership' | 'conditional', NativeCausalLmBoundRoleReleaseUpdate>")]
    pub fn propose_continuation_nll_alternatives(
        &self,
        cases: &NativeCausalLmBoundRoleNllCases,
        plan_json: &JsString,
    ) -> Result<js_sys::Object, JsValue> {
        let plan = nll_plan(plan_json)?;
        let samples: Vec<_> = cases.0.iter().map(Arc::as_ref).collect();
        let all = self
            .0
            .propose_continuation_nll_alternatives(&samples, &plan)
            .map_err(js_error)?;
        let updates = all
            .into_named()
            .into_iter()
            .map(|(name, u)| {
                NativeCausalLmBoundRoleReleaseUpdate::new(&u.report, u.artifact)
                    .map(|update| (name, update))
            })
            .collect::<Result<Vec<_>, _>>()?;
        let out = js_sys::Object::new();
        for (name, update) in updates {
            js_sys::Reflect::set(&out, &JsValue::from_str(name), &JsValue::from(update))?;
        }
        Ok(out)
    }

    #[wasm_bindgen(js_name = greedyGenerator)]
    pub fn greedy_generator(
        &self,
        readout: &NativeCausalLmBoundRoleReadout,
        #[wasm_bindgen(unchecked_param_type = "number")] max_new_tokens: &JsValue,
        eos_ids: Option<Uint32Array>,
    ) -> Result<NativeCausalLmBoundRoleGenerator, JsValue> {
        let max = js_u32(max_new_tokens, "new token limit")? as usize;
        Generator::validate_length(max).map_err(js_error)?;
        let eos = match eos_ids {
            Some(ids) => {
                let n = id_count_between(&ids, 0, Generator::MAX_EOS_IDS)?;
                admitted_ids(&ids, n)?
            }
            None => Vec::new(),
        };
        self.0
            .greedy_generator(&readout.0, max, &eos)
            .map(NativeCausalLmBoundRoleGenerator)
            .map_err(js_error)
    }

    pub fn generator(
        &self,
        readout: &NativeCausalLmBoundRoleReadout,
        prompt: &Uint32Array,
        config_json: &JsString,
    ) -> Result<NativeCausalLmBoundRoleGenerator, JsValue> {
        let count = readout.0.token_count();
        let (n, prompt) = stable_prompt(prompt, count, count.min(MAX_HISTORY))?;
        let text = bounded_json_string_from_js(
            config_json,
            GenerationConfig::MAX_JSON_BYTES as u64,
            "bound role generation config",
        )?;
        let config = GenerationConfig::from_json(text.as_bytes()).map_err(js_error)?;
        self.0
            .generator_input_count(&readout.0, n, &config)
            .map_err(js_error)?;
        self.0
            .generator(&readout.0, take_stable_ids(prompt, n)?, config)
            .map(NativeCausalLmBoundRoleGenerator)
            .map_err(js_error)
    }

    #[wasm_bindgen(js_name = restoreGenerator)]
    pub fn restore_generator(
        &self,
        readout: &NativeCausalLmBoundRoleReadout,
        payload: &JsString,
        expected_id: &JsString,
        prompt: Option<Uint32Array>,
    ) -> Result<NativeCausalLmBoundRoleGenerator, JsValue> {
        if expected_id.length() != 71 {
            return Err(js_error("invalid bound role checkpoint pin"));
        }
        let prompt = prompt
            .map(|ids| {
                let count = readout.0.token_count();
                let n = id_count_between(&ids, 0, count.min(MAX_HISTORY))?;
                if n != 0 && n != count {
                    return Err(js_error(
                        "bound role restore prompt length differs from cached input",
                    ));
                }
                Ok::<_, JsValue>((n, stable_ids(&ids, n, &wasm_bindgen::memory())?))
            })
            .transpose()?;
        let pin = bounded_json_string_from_js(expected_id, 71, "bound role checkpoint pin")?;
        let text = bounded_json_string_from_js(
            payload,
            Generator::MAX_CHECKPOINT_BYTES as u64,
            "bound role generation checkpoint",
        )?;
        let prepared = self
            .0
            .prepare_generator_restore(&readout.0, text.as_bytes(), &pin)
            .map_err(js_error)?;
        if prompt.as_ref().map_or(0, |(n, _)| *n) != prepared.prompt_input_count() {
            return Err(js_error(
                "bound role restore prompt length differs from checkpoint mode",
            ));
        }
        let ids = prompt
            .map(|(n, ids)| take_stable_ids(ids, n))
            .transpose()?
            .unwrap_or_default();
        prepared
            .restore(ids)
            .map(NativeCausalLmBoundRoleGenerator)
            .map_err(js_error)
    }
}

fn word_ids(ids: &[usize]) -> Vec<u32> {
    // Core token IDs are admitted below the token decoding vocabulary limit.
    ids.iter().map(|&id| id as u32).collect()
}

#[wasm_bindgen]
impl NativeCausalLmBoundRoleGenerator {
    #[wasm_bindgen(getter, js_name = artifactId)]
    pub fn artifact_id(&self) -> String {
        self.0.artifact_id().to_owned()
    }

    #[wasm_bindgen(getter, js_name = generatedIds)]
    pub fn generated_ids(&self) -> Vec<u32> {
        word_ids(self.0.generated_ids())
    }

    #[wasm_bindgen(getter, js_name = evaluatedTokenCount)]
    pub fn evaluated_token_count(&self) -> usize {
        self.0.evaluated_token_count()
    }

    #[wasm_bindgen(getter, js_name = cacheValues)]
    pub fn cache_values(&self) -> usize {
        self.0.cache_values()
    }

    #[wasm_bindgen(getter, js_name = finishReason)]
    pub fn finish_reason(&self) -> Option<String> {
        self.0.finish_reason().map(str::to_owned)
    }

    #[wasm_bindgen(getter)]
    pub fn finished(&self) -> bool {
        self.0.finished()
    }

    #[wasm_bindgen(js_name = stepJson)]
    pub fn step_json(&mut self) -> Result<Option<String>, JsValue> {
        self.0
            .step()
            .map_err(js_error)?
            .map(|row| serde_json::to_string(&row).map_err(js_error))
            .transpose()
    }

    #[wasm_bindgen(js_name = stepTokenId)]
    pub fn step_token_id(&mut self) -> Result<Option<u32>, JsValue> {
        self.0
            .step_token_id()
            .map(|id| id.map(|i| i as u32))
            .map_err(js_error)
    }

    /// Return the usual step JSON and an owned, unfiltered vocabulary row.
    #[wasm_bindgen(js_name = stepWithLogits, unchecked_return_type = "[string, Float32Array] | undefined")]
    pub fn step_with_logits(&mut self) -> Result<JsValue, JsValue> {
        let Some((report, row)) = self.0.step_with_logits().map_err(js_error)? else {
            return Ok(JsValue::UNDEFINED);
        };
        let json = serde_json::to_string(&report).map_err(js_error)?;
        let scores = Float32Array::from(row.data());
        Ok(js_sys::Array::of2(&JsValue::from_str(&json), scores.as_ref()).into())
    }

    #[wasm_bindgen(js_name = advanceIds)]
    pub fn advance_ids(
        &mut self,
        #[wasm_bindgen(unchecked_param_type = "number")] count: &JsValue,
    ) -> Result<Vec<u32>, JsValue> {
        let count = js_u32(count, "new token count")? as usize;
        self.0
            .advance_ids(count)
            .map(|ids| word_ids(&ids))
            .map_err(js_error)
    }

    /// Measure Rust's actual IDs-only stages; no vocabulary row crosses into JavaScript.
    #[wasm_bindgen(js_name = advanceIdsProfiledJson)]
    pub fn advance_ids_profiled_json(
        &mut self,
        #[wasm_bindgen(unchecked_param_type = "number")] count: &JsValue,
    ) -> Result<String, JsValue> {
        let count = js_u32(count, "new token count")? as usize;
        let profile = self
            .0
            .advance_ids_profiled(count, || {
                decode_now_ms().map_err(|_| "performance.now is unavailable".into())
            })
            .map_err(js_error)?;
        serde_json::to_string(&profile).map_err(js_error)
    }

    /// Share the frozen cache and start an independent cursor without replay.
    pub fn fork(&self) -> Self {
        Self(self.0.clone())
    }

    /// Prepare an in-memory checkpoint. The browser owns its durable storage.
    pub fn checkpoint(&self) -> Result<CausalLmBoundRoleGenerationCheckpoint, JsValue> {
        self.0
            .checkpoint_with_id()
            .map(|(payload, id)| CausalLmBoundRoleGenerationCheckpoint { payload, id })
            .map_err(js_error)
    }
}

#[wasm_bindgen]
impl CausalLmBoundRoleGenerationCheckpoint {
    #[wasm_bindgen(getter)]
    pub fn payload(&self) -> String {
        self.payload.clone()
    }

    #[wasm_bindgen(getter)]
    pub fn id(&self) -> String {
        self.id.clone()
    }
}
