//! A marker in the observed prefix selects where a frozen source reader starts.
//! It never removes tokens from the LM prompt or from the gate's declaration.
use super::*;
use crate::causal_lm::{
    span_delegate_response::NativeCausalLmSpanDelegateResponse as Response,
    span_response_route::CausalLmSpanResponseRouteAnswer,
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
    pub const MAX_MARKER_TOKENS: usize = 8;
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
        let mut h = Sha256::new();
        h.update(b"spiraltorch.source_field_cursor.v1\0");
        h.update(q.policy_id.as_bytes());
        h.update(self.id.as_bytes());
        h.update((start as u64).to_le_bytes());
        q.policy_id = format!("sha256:{:x}", h.finalize());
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
        Ok(self
            .head
            .score_frozen_answer(
                &self.gate,
                self.recipe.policy,
                Some(&self.response),
                prefix,
                suffix,
                targets,
                self.field_start(prefix),
            )?
            .0)
    }
}
