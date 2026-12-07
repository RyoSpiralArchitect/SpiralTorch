//! A marker in the observed prefix selects where a frozen source reader starts.
//! It never removes tokens from the LM prompt or from the gate's declaration.
use super::*;
#[path = "span_shared_teacher.rs"]
mod shared_teacher;
use crate::causal_lm::{
    span_delegate_response::NativeCausalLmSpanDelegateResponse as Response,
    span_response_route::{
        CausalLmSpanResponseRouteAnswer, FieldTieScope, GradeClasses,
        NativeCausalLmInstructionPairFit, NativeCausalLmSpanResponseRoute as Route,
    },
};

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Recipe {
    schema: String,
    head: String,
    gate: String,
    response: String,
    policy: CausalLmSpanQueryPolicy,
    marker: Vec<usize>,
    skip_tokens: usize,
}

/// An inference and teacher-forcing view of the same three frozen artifacts.
/// The marker must be wholly within the final 32 actual prefix IDs. No suffix,
/// label or generated ID participates. Offsets count tokens, not words.
pub struct NativeCausalLmSpanFieldReader {
    head: NativeCausalLmBoundRoleArtifact,
    gate: NativeCausalLmSpanCommandGate,
    response: Response,
    recipe: Recipe,
    id: String,
}

impl NativeCausalLmSpanFieldReader {
    pub(crate) fn tie_scope(&self, grade: GradeClasses) -> CausalLmResult<FieldTieScope> {
        let span = self.head.query_span(self.recipe.policy)?;
        let grade = grade.canonical(
            self.recipe.skip_tokens,
            self.head.payload.runtime.vocabulary,
            [span.start, span.delimiter, self.recipe.policy.boundary_id],
        )?;
        Ok(FieldTieScope {
            reader_id: self.id.clone(),
            marker: self.recipe.marker.clone(),
            skip_tokens: self.recipe.skip_tokens,
            grade,
        })
    }

    /// Learn an instruction correction on declared same-grade records only. Unknown tags
    /// never qualify, even if their physical token IDs happen to be equal.
    pub fn tied_instruction_pair_fit(
        &self,
        model: &NativeCausalLm,
        ends: [usize; 2],
        max_ticks: usize,
        grade_json: &[u8],
    ) -> CausalLmResult<NativeCausalLmInstructionPairFit> {
        if grade_json.len() > GradeClasses::MAX_BYTES {
            return Err("grade schema exceeds byte bound".into());
        }
        let scope = self.tie_scope(serde_json::from_slice(grade_json)?)?;
        let mut fit = self.response.instruction_pair_fit(
            model,
            &self.head,
            &self.gate,
            self.recipe.policy,
            ends,
            max_ticks,
        )?;
        fit.field_tie = Some(scope);
        Ok(fit)
    }
    pub const MAX_MARKER_TOKENS: usize = 8;
    pub const MAX_GRADE_JSON_BYTES: usize = GradeClasses::MAX_BYTES;
    pub const MAX_JSON_BYTES: usize = 2048;

    pub fn bind(
        head: &NativeCausalLmBoundRoleArtifact,
        gate: &NativeCausalLmSpanCommandGate,
        response: &Response,
        policy: CausalLmSpanQueryPolicy,
        marker: &[usize],
        skip_tokens: usize,
    ) -> CausalLmResult<Self> {
        head.check_delegate_response(gate, response, policy)?;
        let span = head.query_span(policy)?;
        if !(1..=Self::MAX_MARKER_TOKENS).contains(&marker.len())
            || marker.iter().any(|&v| v >= head.payload.runtime.vocabulary)
            || !(1..span.max_tokens).contains(&skip_tokens)
        {
            return Err("invalid source field marker or token offset".into());
        }
        let recipe = Recipe {
            schema: "spiraltorch.observed_prefix_source_field.v1".into(),
            head: head.artifact_id().into(),
            gate: gate.gate_id().into(),
            response: response.artifact_id().into(),
            policy,
            marker: marker.to_vec(),
            skip_tokens,
        };
        let id = format!("sha256:{:x}", Sha256::digest(serde_json::to_vec(&recipe)?));
        Ok(Self {
            head: head.clone(),
            gate: gate.clone(),
            response: response.clone(),
            recipe,
            id,
        })
    }

    pub fn artifact_id(&self) -> &str {
        &self.id
    }
    pub fn to_json(&self) -> CausalLmResult<String> {
        Ok(serde_json::to_string(&self.recipe)?)
    }
    pub fn from_json(
        head: &NativeCausalLmBoundRoleArtifact,
        gate: &NativeCausalLmSpanCommandGate,
        response: &Response,
        raw: &[u8],
        expected: &str,
    ) -> CausalLmResult<Self> {
        if raw.len() > Self::MAX_JSON_BYTES
            || expected.len() != 71
            || format!("sha256:{:x}", Sha256::digest(raw)) != expected
        {
            return Err("source field recipe size or identity mismatch".into());
        }
        let r: Recipe = serde_json::from_slice(raw)?;
        let reader = Self::bind(head, gate, response, r.policy, &r.marker, r.skip_tokens)?;
        if reader.id != expected {
            return Err("noncanonical source field recipe or wrong parents".into());
        }
        Ok(reader)
    }

    /// Requested offset only. A closed gate still serves the original fallback.
    pub fn field_start(&self, prefix: &NativeCausalLmBoundRolePrefix) -> usize {
        if prefix.recent_field_marker(&self.recipe.marker) {
            self.recipe.skip_tokens
        } else {
            0
        }
    }
    pub fn input_count(
        &self,
        prefix: &NativeCausalLmBoundRolePrefix,
        n: usize,
        h: usize,
    ) -> CausalLmResult<usize> {
        self.head
            .span_query_input_count(prefix, n, self.recipe.policy, h)
    }
    pub fn teacher_counts(
        &self,
        prefix: &NativeCausalLmBoundRolePrefix,
        n: usize,
        k: usize,
    ) -> CausalLmResult<()> {
        learning::admit_counts(&self.head, prefix, self.recipe.policy, n, k, 0, 0)
    }
    pub fn query_generator(
        &self,
        prefix: &NativeCausalLmBoundRolePrefix,
        suffix: &[usize],
        horizon: usize,
    ) -> CausalLmResult<NativeCausalLmSpanQueryGenerator> {
        let start = self.field_start(prefix);
        let q = self.head.configured_query(
            prefix,
            suffix,
            self.recipe.policy,
            horizon,
            Some((&self.gate, SpanCommandMode::Geometry, None)),
            None,
            start,
        )?;
        let mut q = NativeCausalLmBoundRoleArtifact::attach_to_cursor(q, &self.response)?;
        q.policy_id = field_policy_id(&q.policy_id, &self.id, start);
        Ok(q)
    }

    /// Return losses on the same gold history, even when the gate chose the other
    /// branch. No route is fitted, and no teacher observations survive the call.
    pub fn teacher_answer(
        &self,
        prefix: &NativeCausalLmBoundRolePrefix,
        suffix: &[usize],
        targets: &[usize],
    ) -> CausalLmResult<CausalLmSpanResponseRouteAnswer> {
        shared_teacher::View::Reader(self).single(prefix, suffix, targets)
    }
}

fn field_policy_id(base: &str, reader: &str, start: usize) -> String {
    let mut h = Sha256::new();
    h.update(b"spiraltorch.source_field_cursor.v1\0");
    h.update(base.as_bytes());
    h.update(reader.as_bytes());
    h.update((start as u64).to_le_bytes());
    format!("sha256:{:x}", h.finalize())
}
impl FieldTieScope {
    pub(super) fn start(&self, pre: &NativeCausalLmBoundRolePrefix) -> usize {
        if pre.recent_field_marker(&self.marker) {
            self.skip_tokens
        } else {
            0
        }
    }
}
impl Route {
    pub(super) fn field_start(&self, pre: &NativeCausalLmBoundRolePrefix) -> usize {
        self.field_tie().map_or(0, |s| s.start(pre))
    }
    pub(super) fn stamp_policy(&self, pre: &NativeCausalLmBoundRolePrefix, base: String) -> String {
        match self.field_tie() {
            Some(s) => field_policy_id(&base, &s.reader_id, s.start(pre)),
            None => base,
        }
    }
    pub fn teacher_counts(
        &self,
        pre: &NativeCausalLmBoundRolePrefix,
        n: usize,
        k: usize,
    ) -> CausalLmResult<()> {
        let (head, _, _, p) = self.components();
        learning::admit_counts(head, pre, p, n, k, 0, 0)
    }
    pub fn teacher_answer(
        &self,
        pre: &NativeCausalLmBoundRolePrefix,
        wire: &[usize],
        targets: &[usize],
    ) -> CausalLmResult<CausalLmSpanResponseRouteAnswer> {
        shared_teacher::View::Route(self).single(pre, wire, targets)
    }
}
