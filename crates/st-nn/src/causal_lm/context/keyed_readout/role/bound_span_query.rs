//! Inference adapter for a learned span head. Only actual question tokens can move a route.
use super::super::bound_prefix::CachedRolePrefix;
use super::super::prompt_history::DeclaredKeyHeader;
use super::super::suffix_readout::ValueSpans;
use super::*;
use crate::causal_lm::span_command::{
    declaration::DeclarationSlot,
    value::{readable_items, DeclaredValues},
    NativeCausalLmSpanCommandGate, SpanCommandDecision, SpanCommandMode, SpanValueReliability,
};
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
#[path = "span_base_cursor.rs"]
mod base_cursor;
#[path = "span_delegate_fit.rs"]
mod delegate_fit;
#[path = "span_field_reader.rs"]
mod field_reader;
use base_cursor::BaseCursor;
pub use field_reader::NativeCausalLmSpanFieldReader;
#[path = "span_command_risk.rs"]
mod risk;
pub use risk::{
    CausalLmSpanCommandAxisReport, CausalLmSpanCommandAxisUpdate, CausalLmSpanCommandRiskAnswer,
    CausalLmSpanCommandRiskReport, CausalLmSpanCommandRiskUpdate, NativeCausalLmSpanCommandRiskFit,
};
#[path = "span_command_learning.rs"]
mod learning;
// Keep large logit differences separate from the small centered partition.
fn projected_terms(logits: &[f32], target: usize) -> CausalLmResult<[f64; 3]> {
    let score = super::continuation::raw_score(logits, target);
    if !score.nll.is_finite() {
        return Err("nonfinite projected loss".into());
    }
    Ok([
        f64::from(logits[score.top]),
        -f64::from(logits[target]),
        score.centered_log_partition,
    ])
}

#[path = "span_projected_continuation_cursor.rs"]
mod projected_continuation;
#[path = "span_projected_onset_cursor.rs"]
mod projected_onset;
#[path = "span_projected_stop_cursor.rs"]
mod projected_stop;
pub use learning::{
    CausalLmSpanCommandFitAnswer, CausalLmSpanCommandFitReport, CausalLmSpanCommandFitUpdate,
    NativeCausalLmSpanCommandFit,
};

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

    /// Key resolution stops at the opener; the value parser owns the rest of the source.
    fn declaration_header(
        self,
        ids: &[usize],
        end: usize,
        p: ValueSpans,
    ) -> Result<&[usize], &'static str> {
        if ids[..end]
            .iter()
            .any(|&id| id == p.start || id == p.delimiter)
        {
            return Err("source_marker_before_boundary");
        }
        let source = &ids[end + 1..];
        let n = source
            .iter()
            .take(DeclaredKeyHeader::CAPACITY + 1)
            .position(|&id| id == p.start)
            .ok_or("unbounded_source_header")?;
        let header = &source[..n];
        if header
            .iter()
            .any(|&id| id == self.boundary_id || id == p.delimiter)
        {
            return Err("invalid_source_header");
        }
        Ok(header)
    }

    fn locate(
        self,
        start: usize,
        ids: &[usize],
        keys: [usize; 2],
        p: ValueSpans,
    ) -> CausalLmSpanQueryObservation {
        self.locate_with_declaration(start, ids, keys, p).0
    }

    fn locate_with_declaration(
        self,
        start: usize,
        ids: &[usize],
        keys: [usize; 2],
        p: ValueSpans,
    ) -> (CausalLmSpanQueryObservation, Option<DeclaredValues<'_>>) {
        let (end, mut out) = self.question(start, ids);
        let Some(end) = end else { return (out, None) };
        if keys[0] == keys[1]
            || keys
                .iter()
                .any(|id| [self.boundary_id, p.start, p.delimiter].contains(id))
        {
            out.reason = "indistinct_or_reserved_keys";
            return (out, None);
        }
        let header = match self.declaration_header(ids, end, p) {
            Ok(header) => header,
            Err(why) => {
                out.reason = why;
                return (out, None);
            }
        };
        let mut hits = ids[..end]
            .iter()
            .enumerate()
            .filter(|(_, id)| keys.contains(id));
        match (hits.next(), hits.next()) {
            (None, _) => out.reason = "missing_query_key",
            (Some(_), Some(_)) => out.reason = "ambiguous_query_key",
            (Some((i, &cue)), None) => {
                let pair = p.source_values(&ids[end + 1..]).and_then(|(_, values)| {
                    let (_, ordered) =
                        CausalLmSuffixBoundKeys::resolve_before(header, header.len(), keys)
                            .located()?;
                    Some(DeclaredValues {
                        slot: DeclarationSlot::locate(cue, ordered)?,
                        values,
                    })
                });
                if let Some(pair) = pair {
                    out.reason = "located";
                    out.cue_position = Some(start + i);
                    return (out, Some(pair));
                }
                out.reason = "invalid_declarations_or_values";
            }
        }
        (out, None)
    }
}

impl CausalLmSpanQueryObservation {
    fn admit_anchor_geometry(&mut self, bound: Option<&NativeCausalLmBoundRolePrefix>) {
        // Distinct token IDs need not have distinct embedding rows.
        if self.cue_position.is_some() && bound.is_some_and(|p| !p.has_distinct_query_anchors()) {
            self.reason = "coincident_anchor_embeddings";
            self.cue_position = None;
        }
    }
}

enum Cursor {
    Located(NativeCausalLmBoundRoleGenerator),
    Base(BaseCursor),
}

/// A single free-running greedy interface. An abstention bypasses the *whole*
/// bound-role readout, not just the sparse suffix term. Model adapters stay active.
pub struct NativeCausalLmSpanQueryGenerator {
    observation: CausalLmSpanQueryObservation,
    command: Option<SpanCommandDecision>,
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
            || self
                .span_successor_trust_policy()
                .is_some_and(|(_, _, marker, _)| marker == policy.boundary_id)
            || !(1..=64).contains(&policy.max_query_tokens)
        {
            return Err("invalid span query policy or unsupported companion".into());
        }
        Ok(p)
    }

    /// Minimum persistent f32 words for this artifact's fixed binding and a single
    /// greedy query, including a command veto. The last emitted token stays pending.
    /// Checks shapes, runtime and policy, but neither reads IDs nor reserves memory.
    pub fn span_query_cache_requirement(
        &self,
        model: &NativeCausalLm,
        path: &str,
        prefix_tokens: usize,
        suffix_tokens: usize,
        max_new_tokens: usize,
        policy: CausalLmSpanQueryPolicy,
    ) -> CausalLmResult<usize> {
        self.query_span(policy)?;
        let a = model.bound_role_prefix_admission(
            path,
            prefix_tokens,
            CachedRolePrefix::QUOTE_LIMIT,
            &self.payload.binding,
        )?;
        let packed = model.backward_head.get().is_some_and(Result::is_ok);
        if !self
            .payload
            .runtime
            .matches_current(Runtime::for_model(model, a.slot, packed)?)
        {
            return Err("span query model or keyed site mismatch".into());
        }
        CachedRolePrefix::query_requirement(model, prefix_tokens, suffix_tokens, max_new_tokens, &a)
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
        if !self
            .payload
            .runtime
            .matches_current(Runtime::for_model(m, slot, packed)?)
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
        self.fixed_query(prefix, ids, policy, horizon, None)
    }

    /// After the ordinary locator succeeds, optionally veto the whole readout using
    /// only a single command before the bound key. The same base KV branch is retained.
    pub fn command_query_generator(
        &self,
        gate: &NativeCausalLmSpanCommandGate,
        mode: SpanCommandMode,
        prefix: &NativeCausalLmBoundRolePrefix,
        ids: &[usize],
        policy: CausalLmSpanQueryPolicy,
        horizon: usize,
    ) -> CausalLmResult<NativeCausalLmSpanQueryGenerator> {
        self.fixed_query(prefix, ids, policy, horizon, Some((gate, mode, None)))
    }

    /// Apply the whole source readout only if every score in the declared component box opens it.
    /// On disagreement keep the same keyed base cursor, without generating any role tokens first.
    pub fn value_consensus_query_generator(
        &self,
        gate: &NativeCausalLmSpanCommandGate,
        bounds: SpanValueReliability,
        prefix: &NativeCausalLmBoundRolePrefix,
        ids: &[usize],
        policy: CausalLmSpanQueryPolicy,
        horizon: usize,
    ) -> CausalLmResult<NativeCausalLmSpanQueryGenerator> {
        gate.require_value_axis()?;
        self.fixed_query(
            prefix,
            ids,
            policy,
            horizon,
            Some((gate, SpanCommandMode::Geometry, Some(bounds))),
        )
    }

    fn inspect_command(
        &self,
        prefix: &NativeCausalLmBoundRolePrefix,
        ids: &[usize],
        policy: CausalLmSpanQueryPolicy,
        (observation, pair): (
            &mut CausalLmSpanQueryObservation,
            Option<DeclaredValues<'_>>,
        ),
        gate: &NativeCausalLmSpanCommandGate,
        routing: (SpanCommandMode, Option<SpanValueReliability>),
    ) -> CausalLmResult<SpanCommandDecision> {
        gate.check_scope(self.artifact_id(), policy)?;
        observation.admit_anchor_geometry(Some(prefix));
        let start = prefix.token_count();
        let token = if observation.reason == "located"
            && observation.cue_position == start.checked_add(1)
            && observation.boundary_position == start.checked_add(2)
        {
            ids.first().copied()
        } else {
            None
        };
        gate.decide_with_policy(
            &prefix.cache.model,
            routing,
            observation.reason,
            token,
            pair,
        )
    }

    fn fixed_query(
        &self,
        prefix: &NativeCausalLmBoundRolePrefix,
        ids: &[usize],
        policy: CausalLmSpanQueryPolicy,
        horizon: usize,
        gate: Option<(
            &NativeCausalLmSpanCommandGate,
            SpanCommandMode,
            Option<SpanValueReliability>,
        )>,
    ) -> CausalLmResult<NativeCausalLmSpanQueryGenerator> {
        self.fixed_query_adjusted(prefix, ids, policy, horizon, gate, None)
    }
    fn fixed_query_adjusted(
        &self,
        prefix: &NativeCausalLmBoundRolePrefix,
        ids: &[usize],
        policy: CausalLmSpanQueryPolicy,
        horizon: usize,
        gate: Option<(
            &NativeCausalLmSpanCommandGate,
            SpanCommandMode,
            Option<SpanValueReliability>,
        )>,
        adjustment: Option<&crate::causal_lm::span_response_route::InstructionAdjustment>,
    ) -> CausalLmResult<NativeCausalLmSpanQueryGenerator> {
        self.configured_query(prefix, ids, policy, horizon, gate, adjustment, 0)
    }
    #[allow(clippy::too_many_arguments)]
    fn configured_query(
        &self,
        prefix: &NativeCausalLmBoundRolePrefix,
        ids: &[usize],
        policy: CausalLmSpanQueryPolicy,
        horizon: usize,
        gate: Option<(
            &NativeCausalLmSpanCommandGate,
            SpanCommandMode,
            Option<SpanValueReliability>,
        )>,
        adjustment: Option<&crate::causal_lm::span_response_route::InstructionAdjustment>,
        field_start: usize,
    ) -> CausalLmResult<NativeCausalLmSpanQueryGenerator> {
        self.span_query_input_count(prefix, ids.len(), policy, horizon)?;
        let p = self.query_span(policy)?;
        let start = prefix.token_count();
        let (mut observation, slot) =
            policy.locate_with_declaration(start, ids, prefix.query_keys(), p);
        let command = if let Some((gate, mode, bounds)) = gate {
            let mut d = self.inspect_command(
                prefix,
                ids,
                policy,
                (&mut observation, slot),
                gate,
                (mode, bounds),
            )?;
            if let Some(a) = adjustment {
                a.apply(&prefix.cache.model, gate, &mut d, slot)?;
            }
            if observation.cue_position.is_some() && !d.allow_role {
                observation.cue_position = None;
                observation.reason = d.reason;
            }
            Some(d)
        } else {
            None
        };
        let cursor = self.start_observed_query_from(
            &prefix.cache,
            Some(prefix),
            &mut observation,
            ids,
            horizon,
            p,
            field_start,
        )?;
        let mut h = Sha256::new();
        h.update(b"spiraltorch.span_query_policy.v1\0");
        h.update(self.artifact_id().as_bytes());
        h.update((policy.boundary_id as u64).to_le_bytes());
        h.update((policy.max_query_tokens as u64).to_le_bytes());
        if let Some(d) = &command {
            h.update(b"span_command_gate.v1\0");
            h.update(d.gate_id.as_bytes());
            h.update(d.mode.name().as_bytes());
            if let Some((_, _, Some(bounds))) = gate {
                h.update(b"value_consensus.v1\0");
                for ticks in bounds.widths() {
                    h.update(ticks.to_le_bytes());
                }
            }
        }
        Ok(NativeCausalLmSpanQueryGenerator {
            observation,
            command,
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
        self.start_observed_query_from(cache, bound, observation, ids, horizon, p, 0)
    }
    #[allow(clippy::too_many_arguments)]
    fn start_observed_query_from(
        &self,
        cache: &CachedRolePrefix,
        bound: Option<&NativeCausalLmBoundRolePrefix>,
        observation: &mut CausalLmSpanQueryObservation,
        ids: &[usize],
        horizon: usize,
        p: ValueSpans,
        field_start: usize,
    ) -> CausalLmResult<Cursor> {
        let start = cache.token_count();
        observation.admit_anchor_geometry(bound);
        Ok(
            if let (Some(cue), Some(end)) =
                (observation.cue_position, observation.boundary_position)
            {
                let prefix = bound.ok_or("located query is missing observed bindings")?;
                let declarations = &ids[end - start + 1..];
                if field_start != 0
                    && p.source_values(declarations)
                        .and_then(|(_, vs)| readable_items(vs, field_start))
                        .is_none()
                {
                    return Err("requested field is absent from a declared value".into());
                }
                let mut view = prefix
                    .bind_suffix_from_prefix_keys(ids, cue)?
                    .with_query_boundary(end, declarations);
                view.span_field_start = field_start;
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
                Cursor::Base(BaseCursor::new(cache.query_without_readout(ids)?))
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
            Cursor::Base(_) => Err("unlocated span query has no direct successor".into()),
        }
    }
    /// Counterfactual full vocabulary row. Does not advance the cursor or change its weights.
    pub fn successor_logits_at_gain(&self, gain: f64) -> CausalLmResult<Option<Tensor>> {
        if self.finish_reason().is_some() {
            return Ok(None);
        }
        match &self.cursor {
            Cursor::Located(g) => Ok(Some(g.direct_gain_projection(gain)?.0.logits)),
            Cursor::Base(_) => Err("unlocated span query has no direct successor".into()),
        }
    }
    pub fn command_decision(&self) -> Option<&SpanCommandDecision> {
        self.command.as_ref()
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
            Cursor::Base(b) => b.finish_reason(self.horizon, self.eos),
        }
    }

    pub fn step_with_logits(
        &mut self,
    ) -> CausalLmResult<Option<(CausalLmBoundRoleGenerationStep, Tensor)>> {
        match &mut self.cursor {
            Cursor::Located(g) => g.step_with_logits(),
            Cursor::Base(b) => b.step_with_logits(self.horizon, self.eos),
        }
    }

    /// Advance once without constructing a report or returning a vocabulary row.
    pub fn step_token_id(&mut self) -> CausalLmResult<Option<usize>> {
        match &mut self.cursor {
            Cursor::Located(g) => g.step_token_id(),
            Cursor::Base(b) => b.step_token_id(self.horizon, self.eos),
        }
    }

    /// Return only new IDs, up to count (1..=1024), EOS or the sealed horizon.
    /// A failed call commits neither IDs nor their evaluated cache history.
    pub fn advance_ids(&mut self, count: usize) -> CausalLmResult<Vec<usize>> {
        match &mut self.cursor {
            Cursor::Located(g) => g.advance_ids(count),
            Cursor::Base(b) => b.advance_ids(count, self.horizon, self.eos),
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
        let slot = |key, a, b| {
            policy
                .locate_with_declaration(11, &[1, key, 13, a, b, 25, 7, 26, 5, 26], [5, 7], p)
                .1
                .map(|pair| pair.slot)
        };
        for (a, b) in [(5, 7), (7, 5)] {
            assert_eq!(slot(a, a, b), Some(DeclarationSlot::First));
            assert_eq!(slot(b, a, b), Some(DeclarationSlot::Second));
        }
        assert_eq!(slot(5, 5, 5), None);
        assert_eq!(slot(5, 7, 1), None);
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
