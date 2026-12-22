//! Bounded, cached decoding under one frozen bound-role intervention.
use super::bound_artifact::BoundRoleGenerationCue;
use super::bound_readout_identity::readout_id;
use super::bound_role_release as release;
use super::bound_role_scoped_projection::BoundRoleProjectionScratch;
use super::{
    CausalLmBoundRoleRelease, NativeCausalLmBoundRoleArtifact, NativeCausalLmBoundRoleReadout,
};
use crate::causal_lm::{
    decode_profile::{unobserved, Mark, Timer},
    generation::{token_decision_f32, token_id_f32, validate_eos_ids, MAX_EOS_IDS, MAX_NEW_TOKENS},
    CausalLmBoundRoleDecodeProfile, CausalLmGenerationConfig, CausalLmResult,
};
use serde::{Deserialize, Serialize};
use st_core::inference::token_decoding::{
    greedy_token_id_f32, TokenDecision, TokenDecodingConfig, TokenDistribution, MAX_HISTORY,
};
use st_tensor::Tensor;
use std::sync::Arc;

#[path = "bound_generation_checkpoint.rs"]
mod checkpoint;
#[cfg(all(test, not(target_arch = "wasm32")))]
#[path = "bound_shortlist_profile.rs"]
mod shortlist_profile;
pub use checkpoint::{
    CausalLmPreparedBoundRoleGenerationInterval, CausalLmPreparedBoundRoleRestore,
};

/// The usual token-selection policy with execution fixed to the prepared KV cache.
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct CausalLmBoundRoleGenerationConfig {
    pub max_new_tokens: usize,
    #[serde(default)]
    pub eos_token_ids: Vec<usize>,
    #[serde(default)]
    pub seed: u64,
    #[serde(default)]
    pub decoding: TokenDecodingConfig,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub role_release: Option<CausalLmBoundRoleRelease>,
}

impl CausalLmBoundRoleGenerationConfig {
    pub const MAX_JSON_BYTES: usize = CausalLmGenerationConfig::MAX_JSON_BYTES;

    pub fn from_json(json: &[u8]) -> CausalLmResult<Self> {
        if json.len() > Self::MAX_JSON_BYTES {
            return Err("bound role generation config exceeds byte budget".into());
        }
        Ok(serde_json::from_slice(json)?)
    }
}

#[derive(Debug, Serialize, PartialEq)]
pub struct CausalLmBoundRoleGenerationStep {
    pub step: usize,
    pub token_id: usize,
    /// The selected binary32 logit widened exactly for JSON clients.
    pub logit: f64,
    pub evaluated_tokens: usize,
    pub finish_reason: Option<&'static str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub decoding: Option<TokenDecision>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub sampling_uniform: Option<f64>,
    /// The applied binary32 role scale, widened exactly for JSON clients.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub role_scale: Option<f64>,
}

#[derive(Clone, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct BoundRoleDecoding {
    config: TokenDecodingConfig,
    seed: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    role_release: Option<release::StoredRelease>,
}

struct Decision {
    token_id: usize,
    raw_logit: f32,
    decoding: Option<TokenDecision>,
    uniform: Option<f64>,
    role_scale: Option<f32>,
}

/// Holds KV for the last evaluated prefix. The most recently generated ID
/// becomes a cache query only when another decision is requested.
#[derive(Clone)]
pub struct NativeCausalLmBoundRoleGenerator {
    artifact_id: String,
    origin_id: String,
    cue: Arc<BoundRoleGenerationCue>,
    readout: NativeCausalLmBoundRoleReadout,
    max_new_tokens: usize,
    eos_ids: Vec<usize>,
    // The fast greedy API retains only IDs it generated, not the prompt.
    tokens: Vec<usize>,
    prompt_length: usize,
    decoding: Option<Arc<BoundRoleDecoding>>,
    release_scratch: BoundRoleProjectionScratch,
}

fn admit(
    readout: &NativeCausalLmBoundRoleReadout,
    max_new_tokens: usize,
    eos_token_ids: &[usize],
    decoding: &TokenDecodingConfig,
    role_release: Option<CausalLmBoundRoleRelease>,
) -> CausalLmResult<()> {
    NativeCausalLmBoundRoleGenerator::validate_length(max_new_tokens)?;
    if let Some(release) = role_release {
        release.validate(max_new_tokens)?;
    }
    let (r, _) = readout.layout();
    let vocab = r.model.config.vocabulary;
    validate_eos_ids(eos_token_ids, vocab)?;
    if let TokenDistribution::ZSpace { config } = &decoding.distribution {
        // These counters survive in a pinned checkpoint, including when a
        // short prompt makes the requested window immaterial on this host.
        if [
            config.repression_window,
            config.ngram_window,
            config.ngram_size,
        ]
        .into_iter()
        .any(|n| u32::try_from(n).is_err())
        {
            return Err("bound role decoding windows must fit a portable u32 checkpoint".into());
        }
    }
    let total = r
        .token_count()
        .checked_add(max_new_tokens)
        .filter(|&n| n <= MAX_HISTORY)
        .ok_or("bound role generation token count exceeds budget")?;
    decoding.validate(vocab, total - 1)?;
    if max_new_tokens > 1 {
        // Admit the largest *one-token query*, not a fictitious batched append.
        r.model.cached_query_count(total - 1, 1, r.kv_limit)?;
    }
    Ok(())
}

impl NativeCausalLmBoundRoleArtifact {
    /// Unfiltered greedy decoding with no need to retain or supply the prompt.
    pub fn greedy_generator(
        &self,
        readout: &NativeCausalLmBoundRoleReadout,
        max_new_tokens: usize,
        eos_token_ids: &[usize],
    ) -> CausalLmResult<NativeCausalLmBoundRoleGenerator> {
        admit(
            readout,
            max_new_tokens,
            eos_token_ids,
            &TokenDecodingConfig::default(),
            None,
        )?;
        self.start_cursor(
            readout,
            max_new_tokens,
            eos_token_ids.to_vec(),
            Vec::new(),
            None,
        )
    }

    /// Admit a configured cursor before a foreign caller extracts any token IDs.
    pub fn generator_input_count(
        &self,
        readout: &NativeCausalLmBoundRoleReadout,
        prompt_length: usize,
        config: &CausalLmBoundRoleGenerationConfig,
    ) -> CausalLmResult<usize> {
        if prompt_length != readout.layout().0.token_count() {
            return Err("bound role generation prompt length differs from cached input".into());
        }
        admit(
            readout,
            config.max_new_tokens,
            &config.eos_token_ids,
            &config.decoding,
            config.role_release,
        )?;
        self.validate_readout(readout)?;
        Ok(prompt_length)
    }

    /// Use the native history-aware policy and seeded draws. The prompt must
    /// reproduce the exact ID sequence used to create this readout, including
    /// any suffixes already appended. No history replay or fallback is needed.
    pub fn generator(
        &self,
        readout: &NativeCausalLmBoundRoleReadout,
        prompt_ids: Vec<usize>,
        config: CausalLmBoundRoleGenerationConfig,
    ) -> CausalLmResult<NativeCausalLmBoundRoleGenerator> {
        self.generator_input_count(readout, prompt_ids.len(), &config)?;
        if !readout.matches_history(&prompt_ids) {
            return Err("bound role generation prompt IDs differ from cached input".into());
        }
        self.start_cursor(
            readout,
            config.max_new_tokens,
            config.eos_token_ids,
            prompt_ids,
            Some(Arc::new(BoundRoleDecoding {
                config: config.decoding,
                seed: config.seed,
                role_release: config.role_release.map(Into::into),
            })),
        )
    }

    fn start_cursor(
        &self,
        readout: &NativeCausalLmBoundRoleReadout,
        max_new_tokens: usize,
        eos_ids: Vec<usize>,
        mut tokens: Vec<usize>,
        decoding: Option<Arc<BoundRoleDecoding>>,
    ) -> CausalLmResult<NativeCausalLmBoundRoleGenerator> {
        let cue = self.generation_cue(readout)?;
        let prompt_length = tokens.len();
        tokens.try_reserve(max_new_tokens)?;
        Ok(NativeCausalLmBoundRoleGenerator {
            artifact_id: self.artifact_id().to_owned(),
            origin_id: readout_id(readout)?,
            cue: Arc::new(cue),
            readout: readout.clone(),
            max_new_tokens,
            eos_ids,
            tokens,
            prompt_length,
            decoding,
            release_scratch: BoundRoleProjectionScratch::default(),
        })
    }
}

impl NativeCausalLmBoundRoleGenerator {
    pub const MAX_NEW_TOKENS: usize = MAX_NEW_TOKENS;
    pub const MAX_EOS_IDS: usize = MAX_EOS_IDS;

    pub fn validate_length(count: usize) -> CausalLmResult<()> {
        if !(1..=MAX_NEW_TOKENS).contains(&count) {
            return Err("bound role generation requires 1..=1024 tokens".into());
        }
        Ok(())
    }

    pub fn artifact_id(&self) -> &str {
        &self.artifact_id
    }

    pub fn generated_ids(&self) -> &[usize] {
        &self.tokens[self.prompt_length..]
    }

    pub fn evaluated_token_count(&self) -> usize {
        self.readout.layout().0.token_count()
    }

    pub fn cache_values(&self) -> usize {
        self.readout.cache_values()
    }

    pub fn finish_reason(&self) -> Option<&'static str> {
        let ids = self.generated_ids();
        if ids.last().is_some_and(|id| self.eos_ids.contains(id)) {
            Some("eos")
        } else if ids.len() == self.max_new_tokens {
            Some("length")
        } else {
            None
        }
    }

    pub fn finished(&self) -> bool {
        self.finish_reason().is_some()
    }

    pub fn step(&mut self) -> CausalLmResult<Option<CausalLmBoundRoleGenerationStep>> {
        Ok(self.step_with_logits()?.map(|(report, _)| report))
    }

    /// Advance once and return the exact (1, vocabulary) f32 row used to choose
    /// the token, after role release and before decoding filters or sampling.
    /// The caller owns the row; the cursor and its checkpoint never retain it.
    pub fn step_with_logits(
        &mut self,
    ) -> CausalLmResult<Option<(CausalLmBoundRoleGenerationStep, Tensor)>> {
        Ok(self.advance_one(true)?.map(|(d, logits)| {
            (
                CausalLmBoundRoleGenerationStep {
                    step: self.generated_ids().len(),
                    token_id: d.token_id,
                    logit: f64::from(d.raw_logit),
                    evaluated_tokens: self.evaluated_token_count(),
                    finish_reason: self.finish_reason(),
                    decoding: d.decoding,
                    sampling_uniform: d.uniform,
                    role_scale: d.role_scale.map(f64::from),
                },
                logits,
            )
        }))
    }

    pub fn step_token_id(&mut self) -> CausalLmResult<Option<usize>> {
        Ok(self.advance_one(false)?.map(|(d, _)| d.token_id))
    }

    /// Append up to count decisions, committing none if any query or score fails.
    pub fn advance_ids(&mut self, count: usize) -> CausalLmResult<Vec<usize>> {
        self.advance_ids_marked(count, unobserved)
    }

    /// Advance the same transactional cursor with an explicit monotonic host clock
    /// in milliseconds. Errors, including a failed clock, publish no token.
    pub fn advance_ids_profiled(
        &mut self,
        count: usize,
        mut now_ms: impl FnMut() -> CausalLmResult<f64>,
    ) -> CausalLmResult<CausalLmBoundRoleDecodeProfile> {
        let mut timer = Timer::new();
        let ids = self.advance_ids_marked(count, |phase| timer.mark(phase, now_ms()?))?;
        Ok(timer.finish(ids))
    }

    fn advance_ids_marked(
        &mut self,
        count: usize,
        mut mark: impl FnMut(Mark) -> CausalLmResult<()>,
    ) -> CausalLmResult<Vec<usize>> {
        Self::validate_length(count)?;
        if self.finished() {
            return Ok(Vec::new());
        }
        let mut candidate = self.clone();
        let visits = count.min(self.max_new_tokens - self.generated_ids().len());
        let mut ids = Vec::with_capacity(visits);
        for _ in 0..visits {
            let Some((decision, _)) = candidate.advance_one_marked(false, &mut mark)? else {
                break;
            };
            ids.push(decision.token_id);
        }
        *self = candidate;
        Ok(ids)
    }

    fn next_readout(&self) -> CausalLmResult<NativeCausalLmBoundRoleReadout> {
        match self.generated_ids().last() {
            Some(&id) => self.readout.with_suffix(&[id]),
            None => Ok(self.readout.clone()),
        }
    }

    pub(super) fn active_projected_onset(&self) -> CausalLmResult<bool> {
        self.cue
            .mixed
            .at_decision(0)
            .active_projected_onset(&self.readout)
    }

    pub(super) fn set_projected_stop_ticks(&mut self, ticks: u16) -> CausalLmResult<()> {
        if self.readout.span_field_start == 0 || !self.generated_ids().is_empty() {
            return Err("stop requires an unconsumed projected source".into());
        }
        self.readout.projected_stop_ticks = ticks;
        Ok(())
    }

    // Consume a teacher ID only after computing the deployed full-vocabulary row and phase.
    pub(super) fn endpoint_teacher_row(
        &mut self,
        target: usize,
        observe: bool,
    ) -> CausalLmResult<(Tensor, f64)> {
        self.teacher_basis_row(target, |mix, view| {
            if observe {
                Ok(mix.projected_stop_mass(view)?.map_or(0., |(_, p)| p))
            } else {
                Ok(0.)
            }
        })
    }

    pub(super) fn continuation_teacher_row(
        &mut self,
        target: usize,
        observe: bool,
    ) -> CausalLmResult<(
        Tensor,
        crate::causal_lm::span_response_route::ContinuationBasis,
    )> {
        self.teacher_basis_row(target, |mix, view| {
            if observe {
                mix.continuation_basis(view)
            } else {
                Ok(Default::default())
            }
        })
    }

    pub(super) fn set_continuation(
        &mut self,
        knob: crate::causal_lm::span_response_route::ContinuationKnob,
    ) -> CausalLmResult<()> {
        if self.readout.span_field_start == 0 || !self.generated_ids().is_empty() {
            return Err("continuation requires an unconsumed projected source".into());
        }
        self.readout.projected_continuation = Some(knob);
        Ok(())
    }

    fn teacher_basis_row<T>(
        &mut self,
        target: usize,
        observe: impl FnOnce(
            super::bound_role_scoped_projection::DecisionMix<'_>,
            &NativeCausalLmBoundRoleReadout,
        ) -> CausalLmResult<T>,
    ) -> CausalLmResult<(Tensor, T)> {
        if self.decoding.is_some() || self.finished() {
            return Err("expected active greedy teacher".into());
        }
        let view = self.next_readout()?;
        let completed = self.generated_ids().len();
        let basis = observe(self.cue.mixed.at_decision(completed), &view)?;
        let row = self.role_logits(&view, completed, None)?;
        self.tokens.try_reserve(1)?;
        self.tokens.push(target);
        self.readout = view;
        Ok((row, basis))
    }

    pub(super) fn set_projected_onset_ticks(&mut self, ticks: u16) -> CausalLmResult<()> {
        if self.readout.span_field_start == 0 || !self.generated_ids().is_empty() {
            return Err("onset requires an unconsumed projected source".into());
        }
        self.readout.projected_onset_ticks = ticks;
        Ok(())
    }

    // Only the private, unfiltered training cursor may append the observed target.
    // Its own basis and row are computed before that target becomes history.
    pub(super) fn teacher_direct_row(
        &mut self,
        target: usize,
    ) -> CausalLmResult<(Tensor, [(usize, f64); 2])> {
        if self.decoding.is_some() || self.finished() {
            return Err("expected an active unfiltered teacher cursor".into());
        }
        let view = self.next_readout()?;
        let c = &self.cue;
        let row = c
            .mixed
            .at_decision(self.generated_ids().len())
            .direct_fit_row(&view, &c.shared, c.gain, c.site, &mut self.release_scratch)?;
        self.tokens.try_reserve(1)?;
        self.tokens.push(target);
        self.readout = view;
        Ok(row)
    }

    fn direct_gain_view(&self, gain: f64) -> CausalLmResult<NativeCausalLmBoundRoleReadout> {
        if self.decoding.is_some() {
            return Err("direct gain inspection requires unfiltered greedy decoding".into());
        }
        if !(0. ..=1.).contains(&gain) {
            return Err("successor gain must be finite and in [0,1]".into());
        }
        self.next_readout()
    }

    fn direct_gain_row(
        &self,
        view: &NativeCausalLmBoundRoleReadout,
        gain: f64,
    ) -> CausalLmResult<super::bound_role_scoped_projection::DirectGainRow> {
        let c = &self.cue;
        c.mixed
            .at_decision(self.generated_ids().len())
            .direct_gain_row(view, &c.shared, c.gain, c.site, gain)
    }

    pub(super) fn direct_gain_projection(
        &self,
        gain: f64,
    ) -> CausalLmResult<(super::bound_role_scoped_projection::DirectGainRow, usize)> {
        let view = self.direct_gain_view(gain)?;
        Ok((
            self.direct_gain_row(&view, gain)?,
            view.layout().0.token_count(),
        ))
    }

    pub(super) fn inspect_successor_crossing(
        &self,
        parent: &str,
        target: usize,
    ) -> CausalLmResult<crate::causal_lm::span_crossover::SpanGainCrossover> {
        use crate::causal_lm::span_crossover::{compare, GainContext};
        if target >= self.readout.layout().0.model.config.vocabulary {
            return Err("target outside vocabulary".into());
        }
        let mut view = self.direct_gain_view(0.)?;
        let completed = self.generated_ids().len();
        // The stop term only moves the delimiter (zero direct mass). Continuation
        // can overlap the direct columns, so detach it from this inspection view.
        let after = if let Some(knob) = view
            .projected_continuation
            .take()
            .filter(|_| completed != 0)
        {
            self.cue
                .mixed
                .at_decision(completed)
                .continuation_basis(&view)?
                .direction(knob.mode, knob.delimiter)
                .map(|(id, w)| (id, f64::from(knob.ticks) / 1024. * w))
        } else {
            [(0, 0.); 2]
        };
        let row = self.direct_gain_row(&view, 0.)?;
        compare(
            row.logits.data(),
            target,
            row.weight,
            row.columns,
            after,
            row.deployed,
            GainContext {
                parent,
                route: &self.artifact_id,
                decision: completed + 1,
                evaluated_tokens: view.layout().0.token_count(),
            },
        )
    }

    // The ordinary role and bypass heads read the same final hidden state. Score both
    // before the target enters the single shared teacher cache.
    pub(super) fn observe_route_teacher<T>(
        &mut self,
        target: usize,
        observe: impl FnOnce(&Tensor, Tensor, Tensor) -> CausalLmResult<T>,
    ) -> CausalLmResult<T> {
        if self.decoding.is_some() || self.finished() {
            return Err("expected an active unfiltered teacher cursor".into());
        }
        let view = self.next_readout()?;
        let r = view.layout().0;
        let base = r.model.context_readout(&r.last)?;
        let role = self.role_logits(&view, self.generated_ids().len(), None)?;
        let result = observe(&r.last, base, role)?;
        self.tokens.try_reserve(1)?;
        self.tokens.push(target);
        self.readout = view;
        Ok(result)
    }

    /// Two gold tokens can be scored on one row; neither is in KV until the next call.
    pub(super) fn split_route_teacher<T>(
        &mut self,
        targets: [usize; 2],
        observe: impl FnOnce(&Tensor, Tensor, Tensor) -> CausalLmResult<T>,
    ) -> CausalLmResult<(T, Self)> {
        let result = self.observe_route_teacher(targets[0], observe)?;
        // Scratch belongs to the active tail, not to the shared model history.
        let scratch = std::mem::take(&mut self.release_scratch);
        let mut other = self.clone();
        self.release_scratch = scratch;
        *other
            .tokens
            .last_mut()
            .expect("teacher just appended the pending ID") = targets[1];
        Ok((result, other))
    }

    fn role_logits(
        &mut self,
        view: &NativeCausalLmBoundRoleReadout,
        completed: usize,
        scale: Option<f32>,
    ) -> CausalLmResult<Tensor> {
        let c = &self.cue;
        Ok(c.mixed
            .at_decision(completed)
            .project_at(
                view,
                &c.shared,
                c.gain,
                c.site,
                scale,
                &mut self.release_scratch,
            )?
            .1)
    }

    fn advance_one(&mut self, reported: bool) -> CausalLmResult<Option<(Decision, Tensor)>> {
        self.advance_one_marked(reported, &mut unobserved)
    }

    fn advance_one_marked(
        &mut self,
        reported: bool,
        mark: &mut impl FnMut(Mark) -> CausalLmResult<()>,
    ) -> CausalLmResult<Option<(Decision, Tensor)>> {
        if self.finished() {
            return Ok(None);
        }
        let completed = self.generated_ids().len();
        let role_scale = self
            .decoding
            .as_ref()
            .and_then(|p| p.role_release)
            .map(CausalLmBoundRoleRelease::from)
            .map(|release| release.scale(completed));
        mark(Mark::Begin)?;
        let next = self.next_readout()?;
        mark(Mark::SuffixReady)?;
        let scores = self.role_logits(&next, completed, role_scale)?;
        mark(Mark::ScoresReady)?;
        let logits = scores.data();
        let (id, decoding, uniform) = match &self.decoding {
            Some(p) if reported => {
                let (decision, uniform) =
                    token_decision_f32(logits, &self.tokens, &p.config, p.seed, completed)?;
                (decision.token_id, Some(decision), uniform)
            }
            Some(p) => (
                token_id_f32(logits, &self.tokens, &p.config, p.seed, completed)?,
                None,
                None,
            ),
            None => (
                greedy_token_id_f32(logits, &[], &TokenDecodingConfig::default())?,
                None,
                None,
            ),
        };
        mark(Mark::IdReady)?;
        self.tokens.try_reserve(1)?;
        self.tokens.push(id);
        self.readout = next;
        Ok(Some((
            Decision {
                token_id: id,
                raw_logit: logits[id],
                decoding,
                uniform,
                role_scale,
            },
            scores,
        )))
    }
}
