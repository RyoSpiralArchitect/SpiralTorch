use super::*;
use st_nn::causal_lm::NativeCausalLmSpanFieldReader as Reader;

#[wasm_bindgen]
pub struct NativeCausalLmSpanFieldReader(pub(super) Reader);
#[wasm_bindgen]
impl NativeCausalLmSpanFieldReader {
    #[wasm_bindgen(js_name=tiedInstructionPairFit)]
    pub fn tied_instruction_pair_fit(
        &self,
        m: &NativeCausalLm,
        first: &JsValue,
        second: &JsValue,
        ticks: &JsValue,
        grade: &JsString,
    ) -> Result<NativeCausalLmInstructionPairFit, JsValue> {
        let grade = bounded_json_string_from_js(
            grade,
            Reader::MAX_GRADE_JSON_BYTES as u64,
            "grade schema",
        )?;
        self.0
            .tied_instruction_pair_fit(
                &m.model,
                [
                    js_u32(first, "first command")? as usize,
                    js_u32(second, "second command")? as usize,
                ],
                js_u32(ticks, "instruction budget")? as usize,
                grade.as_bytes(),
            )
            .map(NativeCausalLmInstructionPairFit)
            .map_err(js_error)
    }
    #[wasm_bindgen(js_name=fromJson)]
    pub fn from_json(
        head: &NativeCausalLmBoundRoleArtifact,
        gate: &NativeCausalLmSpanCommandGate,
        response: &NativeCausalLmSpanDelegateResponse,
        raw: &JsString,
        pin: &JsString,
    ) -> Result<Self, JsValue> {
        let id = bounded_json_string_from_js(pin, 71, "field reader ID")?;
        let bytes =
            bounded_json_string_from_js(raw, Reader::MAX_JSON_BYTES as u64, "field reader recipe")?;
        Reader::from_json(&head.0, &gate.0, &response.0, bytes.as_bytes(), &id)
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
    #[wasm_bindgen(js_name=fieldStart)]
    pub fn field_start(&self, prefix: &NativeCausalLmBoundRolePrefix) -> usize {
        self.0.field_start(&prefix.0)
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
        let a = self.0.teacher_answer(&prefix.0, s, t).map_err(js_error)?;
        serde_json::to_string(&a).map_err(js_error)
    }
    #[wasm_bindgen(js_name=queryGenerator)]
    pub fn query_generator(
        &self,
        prefix: &NativeCausalLmBoundRolePrefix,
        suffix: &Uint32Array,
        h: &JsValue,
    ) -> Result<NativeCausalLmSpanQueryGenerator, JsValue> {
        let h = js_u32(h, "field query horizon")? as usize;
        let n = id_count(suffix, WINDOW_IDS)?;
        self.0.input_count(&prefix.0, n, h).map_err(js_error)?;
        self.0
            .query_generator(&prefix.0, &snapshot_ids(id_snapshot(suffix, n)?), h)
            .map(NativeCausalLmSpanQueryGenerator)
            .map_err(js_error)
    }
}
