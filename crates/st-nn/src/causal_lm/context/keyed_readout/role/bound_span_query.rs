//! Inference adapter for a learned span head. Only actual question tokens can move a route.
use super::super::bound_prefix::CachedRolePrefix;
use super::super::suffix_readout::ValueSpans;
use super::*;
#[path = "bound_span_inventory.rs"]
mod inventory;
pub use inventory::{
    CausalLmSpanDecisionMarginReport, CausalLmSpanEligibilityDecision,
    CausalLmSpanEligibilityReport, CausalLmSpanInventoryObservation, CausalLmSpanInventoryPolicy,
    CausalLmSpanKeyDecision, CausalLmSpanKeyFitPlan, CausalLmSpanKeyFitReport,
    CausalLmSpanKeyResidualPlan, CausalLmSpanMarkerCacheReport, CausalLmSpanMarkerWork,
    CausalLmSpanNullResidualReport, CausalLmSpanPolarFrameReport,
    CausalLmSpanRankAdmissionDecision, CausalLmSpanRankAdmissionReport,
    CausalLmSpanResidualDecision, CausalLmSpanRivalPlan, CausalLmSpanRivalReport,
    CausalLmSpanRivalRow, NativeCausalLmPreparedPolarityQuery, NativeCausalLmSpanInventory,
    NativeCausalLmSpanKeySelector, NativeCausalLmSpanTapDeployment,
};
use st_core::inference::token_decoding::{greedy_token_id_f32, TokenDecodingConfig};

#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct CausalLmSpanQueryPolicy {
    pub boundary_id: usize,
    pub max_query_tokens: usize,
}

#[derive(Clone, Debug, Serialize, PartialEq, Eq)]
pub struct CausalLmSpanQueryObservation {
    pub reason: &'static str,
    pub inspected_query_tokens: usize,
    pub boundary_position: Option<usize>,
    pub cue_position: Option<usize>,
}

impl CausalLmSpanQueryPolicy {
    fn question(
        self,
        start: usize,
        ids: &[usize],
    ) -> (Option<usize>, CausalLmSpanQueryObservation) {
        let end = ids
            .iter()
            .take(self.max_query_tokens + 1)
            .position(|&id| id == self.boundary_id);
        let out = CausalLmSpanQueryObservation {
            reason: "no_boundary_in_window",
            inspected_query_tokens: end.unwrap_or(ids.len().min(self.max_query_tokens + 1)),
            boundary_position: end.map(|i| start + i),
            cue_position: None,
        };
        (end, out)
    }

    fn locate(
        self,
        start: usize,
        ids: &[usize],
        keys: [usize; 2],
        p: ValueSpans,
    ) -> CausalLmSpanQueryObservation {
        let (end, mut out) = self.question(start, ids);
        let Some(end) = end else { return out };
        let clause = &ids[..end];
        if keys[0] == keys[1]
            || keys
                .iter()
                .any(|id| [self.boundary_id, p.start, p.delimiter].contains(id))
        {
            out.reason = "indistinct_or_reserved_keys";
        } else if clause.iter().any(|&id| id == p.start || id == p.delimiter) {
            out.reason = "source_marker_before_boundary";
        } else {
            let mut hits = clause
                .iter()
                .enumerate()
                .filter(|(_, id)| keys.contains(id));
            match (hits.next(), hits.next()) {
                (None, _) => out.reason = "missing_query_key",
                (Some(_), Some(_)) => out.reason = "ambiguous_query_key",
                (Some((i, _)), None) => {
                    let source = &ids[end + 1..];
                    let header = p.column(source, 0).map(|(_, n)| n);
                    if header.is_some_and(|n| {
                        CausalLmSuffixBoundKeys::resolve_before(source, n, keys)
                            .located()
                            .is_some()
                    }) {
                        out.reason = "located";
                        out.cue_position = Some(start + i);
                    } else {
                        out.reason = "invalid_declarations_or_values";
                    }
                }
            }
        }
        out
    }
}

enum Cursor {
    Located(NativeCausalLmBoundRoleGenerator),
    Base {
        row: NativeCausalLmKeyedReadout,
        previous: Option<usize>,
        completed: usize,
    },
}

/// A single free-running greedy interface. An abstention bypasses the *whole*
/// bound-role readout, not just the sparse suffix term. Model adapters stay active.
pub struct NativeCausalLmSpanQueryGenerator {
    observation: CausalLmSpanQueryObservation,
    selection: Option<CausalLmSpanKeyDecision>,
    inventory: Option<CausalLmSpanInventoryObservation>,
    parent_id: String,
    policy_id: String,
    cursor: Cursor,
    horizon: usize,
    eos: usize,
}

impl NativeCausalLmBoundRoleArtifact {
    fn query_span(&self, policy: CausalLmSpanQueryPolicy) -> CausalLmResult<ValueSpans> {
        let p = self
            .payload
            .suffix_readout
            .and_then(|s| s.value_spans)
            .filter(|s| s.prefix_keys && s.follow)
            .ok_or("query locator requires a following prefix-key span artifact")?;
        if self.payload.companion_link.is_some()
            || policy.boundary_id >= self.payload.runtime.vocabulary
            || [p.start, p.delimiter].contains(&policy.boundary_id)
            || !(1..=64).contains(&policy.max_query_tokens)
        {
            return Err("invalid span query policy or unsupported companion".into());
        }
        Ok(p)
    }

    /// Validate the parent even on an abstention, before an FFI caller copies IDs.
    pub fn span_query_input_count(
        &self,
        prefix: &NativeCausalLmBoundRolePrefix,
        n: usize,
        policy: CausalLmSpanQueryPolicy,
        horizon: usize,
    ) -> CausalLmResult<usize> {
        self.query_span(policy)?;
        let (m, slot, packed, binding) = prefix.query_runtime();
        if Runtime::for_model(m, slot, packed)? != self.payload.runtime
            || binding != &self.payload.binding
        {
            return Err("span query runtime or prefix binding mismatch".into());
        }
        prefix.cache.admit_query(n, horizon)
    }

    /// One bounded question clause, two observed prefix keys, no positions or labels from the caller.
    /// EOS is the head's own value delimiter; neither arm forces it into the output.
    pub fn span_query_generator(
        &self,
        prefix: &NativeCausalLmBoundRolePrefix,
        ids: &[usize],
        policy: CausalLmSpanQueryPolicy,
        horizon: usize,
    ) -> CausalLmResult<NativeCausalLmSpanQueryGenerator> {
        self.span_query_input_count(prefix, ids.len(), policy, horizon)?;
        let p = self.query_span(policy)?;
        let start = prefix.token_count();
        let mut observation = policy.locate(start, ids, prefix.query_keys(), p);
        let cursor = self.start_observed_query(
            &prefix.cache,
            Some(prefix),
            &mut observation,
            ids,
            horizon,
            p,
        )?;
        let mut h = Sha256::new();
        h.update(b"spiraltorch.span_query_policy.v1\0");
        h.update(self.artifact_id().as_bytes());
        h.update((policy.boundary_id as u64).to_le_bytes());
        h.update((policy.max_query_tokens as u64).to_le_bytes());
        Ok(NativeCausalLmSpanQueryGenerator {
            observation,
            inventory: None,
            selection: None,
            parent_id: self.artifact_id().to_owned(),
            policy_id: format!("sha256:{:x}", h.finalize()),
            cursor,
            horizon,
            eos: p.delimiter,
        })
    }
    fn start_observed_query(
        &self,
        cache: &CachedRolePrefix,
        bound: Option<&NativeCausalLmBoundRolePrefix>,
        observation: &mut CausalLmSpanQueryObservation,
        ids: &[usize],
        horizon: usize,
        p: ValueSpans,
    ) -> CausalLmResult<Cursor> {
        let start = cache.token_count();
        // Token identity can separate the declarations even when the actual cue geometry cannot.
        if observation.cue_position.is_some()
            && bound.is_some_and(|p| !p.has_distinct_query_anchors())
        {
            observation.reason = "coincident_anchor_embeddings";
            observation.cue_position = None;
        }
        Ok(
            if let (Some(cue), Some(end)) =
                (observation.cue_position, observation.boundary_position)
            {
                let prefix = bound.ok_or("located query is missing observed bindings")?;
                let view = prefix
                    .bind_suffix_from_prefix_keys(ids, cue)?
                    .with_query_boundary(end, &ids[end - start + 1..]);
                // One private observation-scoped child; no public method broadens v21 admission.
                let mut payload = self.payload.clone();
                payload.binding = prefix.query_runtime().3.clone();
                payload.routes = vec![prefix.prefix_key_route(ids.len(), cue)?];
                Cursor::Located(Self::admit(payload)?.greedy_generator(
                    &view,
                    horizon,
                    &[p.delimiter],
                )?)
            } else {
                Cursor::Base {
                    row: cache.query_without_readout(ids)?,
                    previous: None,
                    completed: 0,
                }
            },
        )
    }
}

impl NativeCausalLmSpanQueryGenerator {
    /// Inspect but do not consume the next eligible direct-logit decision. Finished
    /// returns None; an unlocated or ineligible step has no such intervention.
    pub fn successor_gain_crossover(
        &self,
        target: usize,
    ) -> CausalLmResult<Option<crate::causal_lm::span_crossover::SpanGainCrossover>> {
        if self.finish_reason().is_some() {
            return Ok(None);
        }
        match &self.cursor {
            Cursor::Located(g) => g
                .inspect_successor_crossing(&self.parent_id, target)
                .map(Some),
            Cursor::Base { .. } => Err("unlocated span query has no direct successor".into()),
        }
    }
    /// Counterfactual full vocabulary row. Does not advance the cursor or change its weights.
    pub fn successor_logits_at_gain(&self, gain: f64) -> CausalLmResult<Option<Tensor>> {
        if self.finish_reason().is_some() {
            return Ok(None);
        }
        match &self.cursor {
            Cursor::Located(g) => Ok(Some(g.direct_gain_projection(gain)?.0.logits)),
            Cursor::Base { .. } => Err("unlocated span query has no direct successor".into()),
        }
    }
    pub fn selection(&self) -> Option<&CausalLmSpanKeyDecision> {
        self.selection.as_ref()
    }
    pub fn inventory(&self) -> Option<&CausalLmSpanInventoryObservation> {
        self.inventory.as_ref()
    }
    pub fn observation(&self) -> &CausalLmSpanQueryObservation {
        &self.observation
    }
    pub fn parent_id(&self) -> &str {
        &self.parent_id
    }
    pub fn policy_id(&self) -> &str {
        &self.policy_id
    }
    pub fn finish_reason(&self) -> Option<&'static str> {
        match &self.cursor {
            Cursor::Located(g) => g.finish_reason(),
            Cursor::Base {
                previous: Some(id), ..
            } if *id == self.eos => Some("eos"),
            Cursor::Base { completed, .. } if *completed == self.horizon => Some("length"),
            _ => None,
        }
    }

    pub fn step_with_logits(
        &mut self,
    ) -> CausalLmResult<Option<(CausalLmBoundRoleGenerationStep, Tensor)>> {
        if self.finish_reason().is_some() {
            return Ok(None);
        }
        match &mut self.cursor {
            Cursor::Located(g) => g.step_with_logits(),
            Cursor::Base {
                row,
                previous,
                completed,
            } => {
                let next = previous.map(|id| row.with_suffix(&[id])).transpose()?;
                let current = next.as_ref().unwrap_or(row);
                let logits = current.model.context_readout(&current.last)?;
                let token_id =
                    greedy_token_id_f32(logits.data(), &[], &TokenDecodingConfig::default())?;
                let evaluated_tokens = current.token_count();
                if let Some(next) = next {
                    *row = next;
                }
                *previous = Some(token_id);
                *completed += 1;
                let report = CausalLmBoundRoleGenerationStep {
                    step: *completed,
                    token_id,
                    logit: f64::from(logits.data()[token_id]),
                    evaluated_tokens,
                    finish_reason: self.finish_reason(),
                    decoding: None,
                    sampling_uniform: None,
                    role_scale: None,
                };
                Ok(Some((report, logits)))
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn only_one_observed_key_in_the_first_bounded_clause_can_open_the_readout() {
        let p = ValueSpans {
            start: 25,
            delimiter: 26,
            max_tokens: 3,
            follow: true,
            prefix_keys: true,
        };
        let policy = CausalLmSpanQueryPolicy {
            boundary_id: 13,
            max_query_tokens: 4,
        };
        let run = |clause: &[usize], source: &[usize]| {
            policy.locate(11, &[clause, source].concat(), [5, 7], p)
        };
        let src = [7, 5, 25, 8, 26, 9, 26];
        for pos in 0..4 {
            let mut a = [1, 1, 1, 1, 13];
            a[pos] = 5;
            let got = run(&a, &src);
            assert_eq!(
                (got.reason, got.cue_position, got.boundary_position),
                ("located", Some(11 + pos), Some(15))
            );
        }
        for (clause, reason) in [
            (&[1, 1, 13][..], "missing_query_key"),
            (&[5, 5, 13], "ambiguous_query_key"),
            (&[5, 7, 13], "ambiguous_query_key"),
            (&[5, 1, 1, 1, 1, 13], "no_boundary_in_window"),
            (&[25, 5, 13], "source_marker_before_boundary"),
            (&[13, 5], "missing_query_key"),
        ] {
            assert_eq!(run(clause, &src).reason, reason);
        }
        assert_eq!(
            run(&[5, 13], &[7, 25, 5, 26, 8, 26]).reason,
            "invalid_declarations_or_values"
        );
    }
}
