//! Evaluate a fitted readout against unmodified delegation, keeping the source gate fixed.
use super::*;
use crate::causal_lm::span_response_route::{
    CausalLmResponseCompareBudget as Budget, CausalLmResponseComparison as Comparison,
    CausalLmResponseTrajectory as Path, NativeCausalLmSpanResponseRoute as Pair,
};
use st_core::inference::token_decoding::{greedy_token_id_f32, TokenDecodingConfig};

fn hash(row: &[f32]) -> String {
    let mut digest = Sha256::new();
    let mut buf = [0u8; 1024];
    for chunk in row.chunks(buf.len() / 4) {
        for (out, f) in buf.chunks_exact_mut(4).zip(chunk) {
            out.copy_from_slice(&f.to_le_bytes());
        }
        digest.update(&buf[..4 * chunk.len()]);
    }
    format!("{:x}", digest.finalize())
}
struct Trace {
    ids: Vec<usize>,
    hashes: Option<Vec<String>>,
}
impl Trace {
    fn new(hashes: bool) -> Self {
        Self {
            ids: vec![],
            hashes: hashes.then(Vec::new),
        }
    }
    fn known(&mut self, id: usize, z: &[f32]) {
        self.ids.push(id);
        if let Some(h) = &mut self.hashes {
            h.push(hash(z));
        }
    }
    fn select(&mut self, z: &[f32]) -> CausalLmResult<usize> {
        let id = greedy_token_id_f32(z, &[], &TokenDecodingConfig::default())?;
        self.known(id, z);
        Ok(id)
    }
    fn end(&self, h: usize, eos: usize) -> Option<&'static str> {
        if self.ids.last() == Some(&eos) {
            Some("eos")
        } else if self.ids.len() == h {
            Some("length")
        } else {
            None
        }
    }
    fn finish(self, h: usize, eos: usize) -> CausalLmResult<Path> {
        let why = self.end(h, eos).ok_or("incomplete response comparison")?;
        Ok(Path {
            token_ids: self.ids,
            finish_reason: why,
            logit_sha256: self.hashes,
        })
    }
    fn tail(
        &mut self,
        split: &NativeCausalLmKeyedReadout,
        h: usize,
        eos: usize,
        r: Option<&NativeCausalLmSpanDelegateResponse>,
    ) -> CausalLmResult<()> {
        if self.end(h, eos).is_some() {
            return Ok(());
        }
        let mut state = split.with_suffix(&[*self.ids.last().ok_or("empty divergence")?])?;
        loop {
            let mut z = state.model.context_readout(&state.last)?;
            if let Some(response) = r {
                response.apply(state.last.data(), z.data_mut())?
            }
            let token = self.select(z.data())?;
            if self.end(h, eos).is_some() {
                return Ok(());
            }
            state = state.with_suffix(&[token])?;
        }
    }
}

impl Pair {
    pub const MAX_COMPARISON_HASH_VALUES: usize = 1 << 25;
    /// An ordinary streaming cursor for the already-deployed gate without its closed response.
    /// This is not forced bypass: source-open prompts still use the full source head.
    pub fn query_without_response(
        &self,
        pre: &NativeCausalLmBoundRolePrefix,
        ids: &[usize],
        h: usize,
    ) -> CausalLmResult<NativeCausalLmSpanQueryGenerator> {
        let mut q = self.unsealed_response_query(pre, ids, h)?;
        q.policy_id = self.stamp_policy(pre, q.policy_id);
        Ok(q)
    }
    pub(super) fn unsealed_response_query(
        &self,
        pre: &NativeCausalLmBoundRolePrefix,
        ids: &[usize],
        h: usize,
    ) -> CausalLmResult<NativeCausalLmSpanQueryGenerator> {
        let (head, gate, _, policy) = self.components();
        head.configured_query(
            pre,
            ids,
            policy,
            h,
            Some((gate, SpanCommandMode::Geometry, None)),
            self.instruction_adjustment(),
            self.field_start(pre),
        )
    }
    /// Shape-only; no suffix IDs are inspected or cache rows evaluated.
    pub fn comparison_cache_budget(
        &self,
        pre: &NativeCausalLmBoundRolePrefix,
        n: usize,
        h: usize,
    ) -> CausalLmResult<Budget> {
        self.input_count(pre, n, h)?;
        let branch = pre.query_words(n, h)?;
        let pair = branch
            .checked_mul(2)
            .ok_or("response pair cache bound overflow")?;
        let v = pre.query_runtime().0.config.vocabulary;
        let hashes = v
            .checked_mul(h)
            .and_then(|n| n.checked_mul(2))
            .ok_or("response comparison hash extent overflow")?;
        Ok(Budget {
            branch_cache_values: branch,
            pair_cache_values: pair,
            potential_hash_values: hashes,
            max_hash_values: Self::MAX_COMPARISON_HASH_VALUES,
        })
    }
    /// For FFI: check the two-frontier ceiling and optional hashing work before copying IDs.
    pub fn admit_comparison(
        &self,
        pre: &NativeCausalLmBoundRolePrefix,
        n: usize,
        h: usize,
        cap: usize,
        hashes: bool,
    ) -> CausalLmResult<Budget> {
        let b = self.comparison_cache_budget(pre, n, h)?;
        if cap < b.pair_cache_values || hashes && b.potential_hash_values > b.max_hash_values {
            return Err("two-frontier cache or full-row hashing budget exceeded".into());
        }
        Ok(b)
    }
    /// Two unfiltered free rollouts, with one suffix prefill. Once tokens differ the immutable
    /// split frontier seeds each remaining tail in turn; neither tail consumes the other's IDs.
    pub fn compare_response(
        &self,
        pre: &NativeCausalLmBoundRolePrefix,
        ids: &[usize],
        h: usize,
        cap: usize,
        hashes: bool,
    ) -> CausalLmResult<Comparison> {
        let budget = self.admit_comparison(pre, ids.len(), h, cap, hashes)?;
        let (_, _, response, _) = self.components();
        let mut q = self.unsealed_response_query(pre, ids, h)?;
        let command = q.command.take().ok_or("missing fixed response gate")?;
        let applied = command.confirmed_delegate();
        let deployed_policy_id = self.stamp_policy(pre, response_policy_id(&q.policy_id, response));
        let raw_policy_id = self.stamp_policy(pre, q.policy_id.clone());
        let eos = q.eos;
        let mut raw = Trace::new(hashes);
        let (raw, deployed, shared, first) = if !applied {
            if hashes {
                while let Some((step, z)) = q.step_with_logits()? {
                    raw.known(step.token_id, z.data());
                }
            } else {
                while let Some(id) = q.step_token_id()? {
                    raw.ids.push(id);
                }
            }
            let steps = raw.ids.len();
            let path = raw.finish(h, eos)?;
            (path.clone(), path, steps, None)
        } else {
            let Cursor::Base(base) = q.cursor else {
                return Err("confirmed delegate lost its raw frontier".into());
            };
            let mut state = base.into_initial_row()?;
            let mut dep = Trace::new(hashes);
            let fork = loop {
                let mut z = state.model.context_readout(&state.last)?;
                let a = raw.select(z.data())?;
                response.apply(state.last.data(), z.data_mut())?;
                let b = dep.select(z.data())?;
                if a != b {
                    break Some(raw.ids.len());
                }
                if raw.end(h, eos).is_some() {
                    break None;
                }
                state = state.with_suffix(&[a])?;
            };
            let shared = raw.ids.len();
            if fork.is_some() {
                raw.tail(&state, h, eos, None)?;
                dep.tail(&state, h, eos, Some(response))?;
            }
            (raw.finish(h, eos)?, dep.finish(h, eos)?, shared, fork)
        };
        Ok(Comparison {
            schema: "spiraltorch.fixed_route_free_response.v1",
            route_id: self.artifact_id().into(),
            response_id: response.artifact_id().into(),
            raw_policy_id,
            deployed_policy_id,
            command,
            response_applied: applied,
            shared_history_steps: shared,
            first_different_token: first,
            budget,
            raw,
            deployed,
        })
    }
}
