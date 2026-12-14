//! Causal transport from a previously emitted key to its observed companion.
use super::super::contrast::projected_gap;
use super::*;
use serde::Deserialize;
use sha2::{Digest, Sha256};

#[derive(Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct CompanionLink {
    pub(super) positions: [usize; 2],
    pub(super) key_decision: usize,
    pub(super) apply_decision: usize,
}

impl CompanionLink {
    pub(super) fn validate(self, keys: [usize; 2], tokens: usize) -> CausalLmResult<()> {
        let [a, b] = self.positions;
        if a == b || a >= tokens || b >= tokens || keys.contains(&a) || keys.contains(&b) {
            return Err("companion positions must be distinct from each other and the observed keys, and inside the prompt".into());
        }
        if self.key_decision == 0
            || self.key_decision >= self.apply_decision
            || self.apply_decision > NativeCausalLmBoundRoleGenerator::MAX_NEW_TOKENS
        {
            return Err(
                "companion decisions require 1 <= key < application <= generation limit".into(),
            );
        }
        Ok(())
    }
}

#[derive(Clone, Copy)]
pub(super) struct CompanionTrace {
    pub(super) link: CompanionLink,
    pub(super) values: [usize; 2],
    pub(super) origin_tokens: usize,
    key_seen: Option<usize>,
}

impl CompanionTrace {
    pub(super) fn from_prompt(link: CompanionLink, prompt: &[usize]) -> Self {
        Self {
            link,
            values: link.positions.map(|i| prompt[i]),
            origin_tokens: prompt.len(),
            key_seen: None,
        }
    }

    pub(super) fn advanced(mut self, previous_tokens: usize, suffix: &[usize]) -> Self {
        let completed = previous_tokens - self.origin_tokens;
        if let Some(id) = (self.link.key_decision - 1)
            .checked_sub(completed)
            .and_then(|i| suffix.get(i))
        {
            self.key_seen = Some(*id);
        }
        self
    }

    pub(super) fn reversed(mut self) -> Self {
        self.link.positions.reverse();
        self.values.reverse();
        self
    }

    pub(super) fn seal(self, h: &mut Sha256) {
        h.update(b"spiraltorch.bound_role.companion_trace.v1\0");
        for word in self.link.positions.into_iter().chain(self.values).chain([
            self.link.key_decision,
            self.link.apply_decision,
            self.origin_tokens,
        ]) {
            h.update((word as u64).to_le_bytes());
        }
        h.update([u8::from(self.key_seen.is_some())]);
        if let Some(key) = self.key_seen {
            h.update((key as u64).to_le_bytes());
        }
    }
}

/// Fixed two-column projection. Only the softmax seed changes for NLL
/// learning: this offset has no derivative with respect to the learned role.
#[derive(Clone, Copy)]
pub(super) struct LinkedColumns {
    link: CompanionLink,
    half_gap: f64,
}

impl LinkedColumns {
    pub(super) fn prepare(
        link: CompanionLink,
        contrast: CausalLmBoundRoleContentContrast,
        view: &NativeCausalLmBoundRoleReadout,
    ) -> CausalLmResult<Self> {
        let trace = view
            .companion
            .filter(|t| t.link == link)
            .ok_or("bound role companion mapping mismatch")?;
        let keyed = view.layout().0;
        let route = f64::from(keyed.role_route()?.scale).abs();
        let keys = view.bound_token_ids();
        if trace.values[0] == trace.values[1] || keys[0] == keys[1] || route == 0. {
            return Ok(Self { link, half_gap: 0. });
        }
        let d = contrast.displacement_for_tokens(view, trace.values)?;
        // Project onto the zero-sum pair; direction comes from the emitted
        // key, not the sign of the ordinal route. An inactive route stays off.
        let half_gap = 0.5 * projected_gap(keyed.output_weight_rows(trace.values)?, &d) * route;
        if !half_gap.is_finite() {
            return Err("nonfinite companion projection".into());
        }
        Ok(Self { link, half_gap })
    }

    pub(super) fn apply(
        self,
        view: &NativeCausalLmBoundRoleReadout,
        completed: usize,
        scale: Option<f32>,
        logits: &mut [f32],
    ) -> CausalLmResult<()> {
        let trace = view
            .companion
            .filter(|t| t.link == self.link)
            .ok_or("bound role companion mapping mismatch")?;
        if view.token_count().checked_sub(trace.origin_tokens) != Some(completed) {
            return Err("companion decision clock differs from the prepared origin".into());
        }
        if completed != self.link.apply_decision - 1 {
            return Ok(());
        }
        let key = trace
            .key_seen
            .ok_or("companion projection missing prior decision")?;
        let [a, b] = view.bound_token_ids();
        let [left, right] = trace.values;
        if a == b || left == right || (key != a && key != b) {
            return Ok(());
        }
        let gain = self.half_gap * f64::from(scale.unwrap_or(1.));
        if gain == 0. {
            return Ok(());
        }
        let shift = if key == a { gain } else { -gain };
        let l = (f64::from(logits[left]) + shift) as f32;
        let r = (f64::from(logits[right]) - shift) as f32;
        if !l.is_finite() || !r.is_finite() {
            return Err("nonfinite linked companion score".into());
        }
        logits[left] = l;
        logits[right] = r;
        Ok(())
    }
}
