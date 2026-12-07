//! Pair the optional response head with exactly the closed, scored geometry branch.
use super::*;
use crate::causal_lm::span_delegate_response::{
    self as response, Case, CausalLmDelegateResponseUpdate, Decision, DelegateFeatures,
    DelegateResponseApplication, NativeCausalLmSpanDelegateFit, NativeCausalLmSpanDelegateResponse,
};
use std::collections::BTreeSet;

#[path = "span_response_fork.rs"]
mod response_fork;

fn response_policy_id(raw: &str, response: &NativeCausalLmSpanDelegateResponse) -> String {
    let mut h = Sha256::new();
    h.update(b"spiraltorch.span_delegate_response_policy.v1\0");
    h.update(raw.as_bytes());
    h.update(response.artifact_id().as_bytes());
    format!("sha256:{:x}", h.finalize())
}

fn confirmed(d: &SpanCommandDecision) -> bool {
    d.mode == SpanCommandMode::Geometry
        && d.score.is_some()
        && !d.allow_role
        && d.reason == "command_delegate"
}

impl NativeCausalLmBoundRoleArtifact {
    pub fn delegate_response_fit(
        &self,
        gate: &NativeCausalLmSpanCommandGate,
        policy: CausalLmSpanQueryPolicy,
    ) -> CausalLmResult<NativeCausalLmSpanDelegateFit> {
        self.query_span(policy)?;
        gate.check_scope(self.artifact_id(), policy)?;
        if gate.base_id() != self.payload.runtime.base_model_identity
            || !(1..=response::MAX_WIDTH).contains(&self.payload.runtime.width)
        {
            return Err("incompatible delegate response runtime or hidden width".into());
        }
        Ok(NativeCausalLmSpanDelegateFit {
            head: self.clone(),
            gate: gate.clone(),
            policy,
            cases: vec![],
            capture: response::CapturePlan::default(),
            decisions: 0,
        })
    }

    pub(in crate::causal_lm) fn check_delegate_response(
        &self,
        gate: &NativeCausalLmSpanCommandGate,
        response: &NativeCausalLmSpanDelegateResponse,
        policy: CausalLmSpanQueryPolicy,
    ) -> CausalLmResult<()> {
        self.query_span(policy)?;
        gate.check_scope(self.artifact_id(), policy)?;
        let rt = &self.payload.runtime;
        response.check(
            &rt.base_model_identity,
            self.artifact_id(),
            gate.gate_id(),
            policy,
            rt.width,
            rt.vocabulary,
        )
    }
    /// Opt in on a scored, closed command, not on a missing key or a parser abstention.
    pub fn delegate_response_query_generator(
        &self,
        gate: &NativeCausalLmSpanCommandGate,
        response: &NativeCausalLmSpanDelegateResponse,
        prefix: &NativeCausalLmBoundRolePrefix,
        ids: &[usize],
        policy: CausalLmSpanQueryPolicy,
        horizon: usize,
    ) -> CausalLmResult<NativeCausalLmSpanQueryGenerator> {
        self.check_delegate_response(gate, response, policy)?;
        self.serving_response_cursor(gate, response, prefix, ids, policy, horizon)
    }

    // Only the pinned original or a validated derived gate reaches this helper.
    fn serving_response_cursor(
        &self,
        gate: &NativeCausalLmSpanCommandGate,
        response: &NativeCausalLmSpanDelegateResponse,
        prefix: &NativeCausalLmBoundRolePrefix,
        ids: &[usize],
        policy: CausalLmSpanQueryPolicy,
        horizon: usize,
    ) -> CausalLmResult<NativeCausalLmSpanQueryGenerator> {
        let q = self.command_query_generator(
            gate,
            SpanCommandMode::Geometry,
            prefix,
            ids,
            policy,
            horizon,
        )?;
        Self::attach_to_cursor(q, response)
    }
    pub(super) fn attach_to_cursor(
        mut q: NativeCausalLmSpanQueryGenerator,
        response: &NativeCausalLmSpanDelegateResponse,
    ) -> CausalLmResult<NativeCausalLmSpanQueryGenerator> {
        let d = q.command.as_mut().ok_or("missing command decision")?;
        let applied = confirmed(d);
        if applied {
            let Cursor::Base(b) = &mut q.cursor else {
                return Err("confirmed delegate did not retain a base branch".into());
            };
            b.attach_response(response.clone());
        }
        d.delegate_response = Some(DelegateResponseApplication {
            id: response.artifact_id().into(),
            applied,
        });
        q.policy_id = response_policy_id(&q.policy_id, response);
        Ok(q)
    }
}

impl crate::causal_lm::span_response_route::NativeCausalLmSpanResponseRoute {
    pub fn query_generator(
        &self,
        prefix: &NativeCausalLmBoundRolePrefix,
        ids: &[usize],
        horizon: usize,
    ) -> CausalLmResult<NativeCausalLmSpanQueryGenerator> {
        let (_, _, response, _) = self.components();
        NativeCausalLmBoundRoleArtifact::attach_to_cursor(
            self.query_without_response(prefix, ids, horizon)?,
            response,
        )
    }
}

impl NativeCausalLmSpanDelegateFit {
    pub const MAX_DECLARED_OUTPUTS: usize = response::MAX_COLUMNS;

    /// Choose compact collection before the first answer. The list is a superset of
    /// future training targets, not a prediction mask; only observed targets are fitted.
    pub fn declare_output_support(
        &mut self,
        ids: &[usize],
        max_vocab_scores: Option<usize>,
    ) -> CausalLmResult<()> {
        if !self.cases.is_empty() || !matches!(&self.capture, response::CapturePlan::Dense) {
            return Err("output support must be declared once, before training".into());
        }
        self.capture = response::CapturePlan::declared(
            ids,
            self.head.payload.runtime.vocabulary,
            max_vocab_scores,
        )?;
        Ok(())
    }

    /// Counts retained numeric observations, excluding model, temporary outputs and allocation overhead.
    pub fn storage_report(&self) -> response::CausalLmDelegateStorageReport {
        response::storage_report(
            &self.cases,
            self.head.payload.runtime.vocabulary,
            &self.capture,
        )
    }

    pub fn input_counts(
        &self,
        prefix: &NativeCausalLmBoundRolePrefix,
        n: usize,
        k: usize,
    ) -> CausalLmResult<()> {
        learning::admit_counts_with_budget(
            &self.head,
            prefix,
            self.policy,
            n,
            k,
            self.cases.len(),
            self.decisions,
            self.capture.max_scores(),
        )?;
        if self
            .head
            .payload
            .runtime
            .width
            .checked_mul(self.decisions + k)
            .is_none_or(|v| v > 1 << 18)
        {
            return Err("delegate hidden-state training budget exceeded".into());
        }
        Ok(())
    }
    /// One teacher pass on the unchanged base. Rejected inputs do not mutate the batch.
    pub fn add_answer(
        &mut self,
        prefix: &NativeCausalLmBoundRolePrefix,
        suffix: &[usize],
        targets: &[usize],
    ) -> CausalLmResult<usize> {
        self.input_counts(prefix, suffix.len(), targets.len())?;
        self.capture.check_targets(targets)?;
        learning::check_ids(&self.head, self.policy, suffix, targets)?;
        let digest = prefix.physical_query_digest(suffix);
        let at = match self.cases.binary_search_by_key(&digest, |c| c.prompt) {
            Ok(_) => return Err("duplicate delegate response prompt".into()),
            Err(i) => i,
        };
        let count = self
            .cases
            .iter()
            .flat_map(|c| c.decisions.iter().map(|d| d.target))
            .chain(targets.iter().copied())
            .collect::<BTreeSet<_>>()
            .len();
        if count > response::MAX_COLUMNS
            || count * (1 + self.head.payload.runtime.width) > response::MAX_PARAMS
        {
            return Err("delegate response support exceeds training bounds".into());
        }
        let span = self.head.query_span(self.policy)?;
        let (mut obs, pair) = self.policy.locate_with_declaration(
            prefix.token_count(),
            suffix,
            prefix.query_keys(),
            span,
        );
        let d = self.head.inspect_command(
            prefix,
            suffix,
            self.policy,
            (&mut obs, pair),
            &self.gate,
            (SpanCommandMode::Geometry, None),
        )?;
        if !confirmed(&d) {
            return Err("delegate response requires an explicitly scored, closed command".into());
        }
        let mut cursor = BaseCursor::new(prefix.cache.query_without_readout(suffix)?);
        let mut ds = Vec::with_capacity(targets.len());
        for &target in targets {
            let (hidden, logits) = cursor.teacher_observation(target)?;
            ds.push(Decision {
                target,
                hidden,
                logits: self.capture.capture(logits)?,
            });
        }
        self.cases.insert(
            at,
            Case {
                prompt: digest,
                decisions: ds,
            },
        );
        self.decisions += targets.len();
        Ok(targets.len())
    }
    pub fn propose_step(
        &self,
        features: DelegateFeatures,
        max_gain: f64,
    ) -> CausalLmResult<CausalLmDelegateResponseUpdate> {
        let rt = &self.head.payload.runtime;
        response::fit(
            &self.cases,
            &rt.base_model_identity,
            self.head.artifact_id(),
            self.gate.gate_id(),
            self.policy,
            rt.width,
            rt.vocabulary,
            features,
            max_gain,
        )
    }
}
