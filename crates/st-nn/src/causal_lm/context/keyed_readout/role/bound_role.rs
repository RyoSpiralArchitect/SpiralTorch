//! Make the role displacement depend on two observed prefix positions.
use super::super::margin::{norm, rounded_step};
use super::backtrack::{backtrack_with_direction, backtracked_common_step};
use super::bound_role_companion::{CompanionLink, CompanionTrace};
use super::common_bank::{guarded_common_step, CommonStepOptions};
use super::common_direction::PreparedSearch;
use super::direction_control::{control, ControlledDirection};
use super::direction_refinement::MAX_CORRECTIONS;
use super::paired_step::validate_role_step_radius;
use super::prompt_history::{BoundRolePromptHistory, DeclaredKeyHeader};
use super::*;
use crate::causal_lm::sum::Sum;
use std::sync::Arc;

pub const MAX_BOUND_ROLE_AXES: usize = 8;
pub const MAX_BOUND_ROLE_VALUES: usize = 32_768;

/// A fixed, label-free embedding feature: selected coordinates of
/// `embedding[position[0]] - embedding[position[1]]`, in the stored unit ball.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CausalLmRoleBinding {
    pub positions: [usize; 2],
    pub axes: Vec<usize>,
}

impl CausalLmRoleBinding {
    pub(super) fn admit(
        &self,
        steps: usize,
        width: usize,
        cache_values: usize,
    ) -> CausalLmResult<usize> {
        self.validate(steps, width)?;
        cache_values
            .checked_sub(self.axes.len())
            .ok_or_else(|| "bound role features exceed the cache budget".into())
    }

    pub(super) fn validate(&self, steps: usize, width: usize) -> CausalLmResult<()> {
        let [a, b] = self.positions;
        if a == b || a >= steps || b >= steps {
            return Err("bound role needs two distinct positions in the prompt".into());
        }
        if !(1..=MAX_BOUND_ROLE_AXES).contains(&self.axes.len())
            || self
                .axes
                .iter()
                .enumerate()
                .any(|(i, &axis)| axis >= width || self.axes[..i].contains(&axis))
        {
            return Err("bound role needs at most eight distinct in-range embedding axes".into());
        }
        if width
            .checked_mul(self.axes.len())
            .is_none_or(|n| n > MAX_BOUND_ROLE_VALUES)
        {
            return Err("bound role exceeds its parameter budget".into());
        }
        Ok(())
    }

    pub(super) fn observe(
        &self,
        model: &NativeCausalLm,
        ids: &[usize],
    ) -> CausalLmResult<Arc<BoundRoleObservation>> {
        self.observe_tokens(model, self.positions.map(|i| ids[i]))
    }

    pub(super) fn observe_tokens(
        &self,
        model: &NativeCausalLm,
        tokens: [usize; 2],
    ) -> CausalLmResult<Arc<BoundRoleObservation>> {
        if tokens.iter().any(|&id| id >= model.config.vocabulary) {
            return Err("bound role observed token is outside the vocabulary".into());
        }
        let rows = model.token.gather_rows(&tokens)?;
        let (a, b) = rows.data().split_at(model.config.width);
        let delta: Vec<_> = self
            .axes
            .iter()
            .map(|&i| f64::from(a[i]) - f64::from(b[i]))
            .collect();
        if delta.iter().any(|v| !v.is_finite()) {
            return Err("nonfinite bound role feature".into());
        }
        let zero = [0.; MAX_BOUND_ROLE_AXES];
        let length = norm(delta.iter().copied());
        Ok(Arc::new(BoundRoleObservation {
            token_ids: tokens,
            distinct_anchors: a != b,
            features: rounded_step(&zero[..delta.len()], &delta, length, 1., 1.),
        }))
    }
}

pub(super) struct BoundRoleObservation {
    pub(super) token_ids: [usize; 2],
    pub(super) distinct_anchors: bool,
    pub(super) features: Vec<f32>,
}

/// A routed readout with an additional frozen content observation. The matrix
/// is caller-owned and row-major: one hidden-width role row per feature axis.
#[derive(Clone)]
pub struct NativeCausalLmBoundRoleReadout {
    inner: Arc<NativeCausalLmKeyedReadout>,
    binding: CausalLmRoleBinding,
    observation: Arc<BoundRoleObservation>,
    history: BoundRolePromptHistory,
    header: DeclaredKeyHeader,
    pub(super) span_boundary: Option<usize>,
    pub(super) span_field_start: usize,
    pub(super) projected_onset_ticks: u16,
    pub(super) projected_stop_ticks: u16,
    pub(super) projected_continuation:
        Option<crate::causal_lm::span_response_route::ContinuationKnob>,
    pub(super) companion: Option<CompanionTrace>,
}

impl NativeCausalLm {
    /// Admit all persistent values before reading caller-owned prompt IDs.
    pub fn bound_role_readout_input_count(
        &self,
        path: &str,
        steps: usize,
        cache_values: usize,
        route: CausalLmTokenCueRoute,
        binding: &CausalLmRoleBinding,
    ) -> CausalLmResult<usize> {
        let cap = binding.admit(steps, self.config.width, cache_values)?;
        self.token_routed_readout_input_count(path, steps, cap, route)
    }

    pub fn prepare_bound_role_readout(
        &self,
        path: &str,
        ids: &[usize],
        cache_values: usize,
        route: CausalLmTokenCueRoute,
        binding: CausalLmRoleBinding,
    ) -> CausalLmResult<NativeCausalLmBoundRoleReadout> {
        let cap = binding.admit(ids.len(), self.config.width, cache_values)?;
        self.token_routed_readout_input_count(path, ids.len(), cap, route)?;
        let observation = binding.observe(self, ids)?;
        let inner = self.prepare_token_routed_readout(path, ids, cap, route)?;
        Ok(NativeCausalLmBoundRoleReadout::from_readout(
            inner,
            binding,
            observation,
            BoundRolePromptHistory::new(ids),
            DeclaredKeyHeader::default().appended(&ids[route.position + 1..]),
        ))
    }
}

impl NativeCausalLmBoundRoleReadout {
    pub(super) fn layout(&self) -> (&NativeCausalLmKeyedReadout, &CausalLmRoleBinding) {
        (&self.inner, &self.binding)
    }

    pub(super) fn from_readout(
        inner: NativeCausalLmKeyedReadout,
        binding: CausalLmRoleBinding,
        observation: Arc<BoundRoleObservation>,
        history: BoundRolePromptHistory,
        header: DeclaredKeyHeader,
    ) -> Self {
        Self {
            inner: Arc::new(inner),
            binding,
            observation,
            history,
            header,
            span_boundary: None,
            span_field_start: 0,
            projected_onset_ticks: 0,
            projected_stop_ticks: 0,
            projected_continuation: None,
            companion: None,
        }
    }

    pub fn features(&self) -> &[f32] {
        &self.observation.features
    }

    pub(super) fn bound_token_ids(&self) -> [usize; 2] {
        self.observation.token_ids
    }
    pub(super) fn declared_keys(&self, offsets: [usize; 2]) -> Option<[usize; 2]> {
        self.header.get(offsets)
    }

    /// Locate unique occurrences of the two bound prefix IDs after the cue.
    /// No labels, declaration offsets, vocabulary scan or additional decode.
    pub fn observed_suffix_bound_keys(&self) -> CausalLmResult<CausalLmSuffixBoundKeys> {
        let cue = self.inner.role_route()?.selector.position;
        self.require_prefix_observations(cue)?;
        Ok(CausalLmSuffixBoundKeys::resolve(
            self.header.observed(),
            self.token_count() - cue - 1,
            self.bound_token_ids(),
        ))
    }

    pub(super) fn require_prefix_observations(&self, cue: usize) -> CausalLmResult<()> {
        if self.binding.positions.iter().any(|&p| p >= cue) {
            return Err(
                "observed suffix keys require both bindings strictly before the cue".into(),
            );
        }
        Ok(())
    }

    pub(super) fn post_cue_tail_repeated(&self, cue_position: usize) -> Option<bool> {
        (self.token_count().saturating_sub(cue_position) >= 3)
            .then(|| self.history.terminal_repeat())
    }

    pub(super) fn post_cue_recent(&self, cue: usize) -> Option<&[usize]> {
        let cue = self.span_boundary.unwrap_or(cue);
        self.history
            .recent(self.token_count().checked_sub(cue.checked_add(1)?)?)
    }

    pub(super) fn bound_keys_before(&self, before: usize) -> Option<[usize; 2]> {
        CausalLmSuffixBoundKeys::resolve_before(
            self.header.observed(),
            before,
            self.bound_token_ids(),
        )
        .located()
        .map(|(_, ids)| ids)
    }

    pub(super) fn with_query_boundary(mut self, boundary: usize, declarations: &[usize]) -> Self {
        self.span_boundary = Some(boundary);
        self.header = DeclaredKeyHeader::default().appended(declarations);
        self
    }

    pub(super) fn post_cue_window(&self, cue_position: usize) -> Option<[usize; 4]> {
        (self.token_count().saturating_sub(cue_position) >= 5).then(|| self.history.tail())
    }

    pub(super) fn matches_history(&self, ids: &[usize]) -> bool {
        ids.len() == self.inner.token_count() && self.history.matches(ids)
    }

    pub(super) fn preparation_digests(&self) -> ([u8; 32], [u8; 32]) {
        self.history.preparation_digests()
    }

    pub fn width(&self) -> usize {
        self.inner.width()
    }

    pub fn token_count(&self) -> usize {
        self.inner.token_count()
    }

    pub fn role_values(&self) -> usize {
        self.features().len() * self.width()
    }

    pub fn cache_values(&self) -> usize {
        self.inner.cache_values() + self.features().len()
    }

    /// Attach two companion positions in the actual cached prompt. Keys are
    /// the existing binding positions; decisions are one-based relative to
    /// this origin. Only the two IDs and one past decision are retained.
    pub fn observe_companions(
        &self,
        prompt: &[usize],
        positions: [usize; 2],
        key_decision: usize,
        apply_decision: usize,
    ) -> CausalLmResult<Self> {
        let link = CompanionLink {
            positions,
            key_decision,
            apply_decision,
        };
        link.validate(self.binding.positions, self.token_count())?;
        if !self.matches_history(prompt) {
            return Err("companion prompt differs from cached input".into());
        }
        let mut next = self.clone();
        next.companion = Some(CompanionTrace::from_prompt(link, prompt));
        Ok(next)
    }

    pub fn suffix_input_count(&self, added: usize) -> CausalLmResult<usize> {
        self.inner.suffix_input_count(added)
    }

    /// Swap the two observed positions while sharing the prepared decoder
    /// state, terminal row, prompt history and route. This does not replay the
    /// prompt or require its IDs again.
    ///
    /// Both learned features and fixed content now use the reversed binding.
    /// Use a compatible artifact pinned to that order; this is not a
    /// fixed-contrast-only sign flip.
    pub fn reversed_binding(&self) -> CausalLmResult<Self> {
        let mut binding = self.binding.clone();
        binding.positions.reverse();
        let [first, second] = self.bound_token_ids();
        let observation = binding.observe_tokens(&self.inner.model, [second, first])?;
        Ok(Self {
            inner: Arc::clone(&self.inner),
            binding,
            observation,
            history: self.history.clone(),
            header: self.header,
            span_boundary: self.span_boundary,
            span_field_start: self.span_field_start,
            projected_onset_ticks: self.projected_onset_ticks,
            projected_stop_ticks: self.projected_stop_ticks,
            projected_continuation: self.projected_continuation,
            companion: self.companion.map(CompanionTrace::reversed),
        })
    }

    /// The bound positions are absolute; appending never rebinds the prefix.
    pub fn with_suffix(&self, ids: &[usize]) -> CausalLmResult<Self> {
        let mut next = Self::from_readout(
            self.inner.with_suffix(ids)?,
            self.binding.clone(),
            self.observation.clone(),
            self.history.with_suffix(ids),
            self.header.appended(ids),
        );
        next.companion = self.companion.map(|s| s.advanced(self.token_count(), ids));
        next.span_boundary = self.span_boundary;
        next.span_field_start = self.span_field_start;
        next.projected_stop_ticks = self.projected_stop_ticks;
        next.projected_continuation = self.projected_continuation;
        Ok(next)
    }

    pub(super) fn mix(&self, role: &[f32]) -> CausalLmResult<Vec<f32>> {
        self.mix_with_features(role, self.features())
    }

    pub(super) fn mix_with_features(
        &self,
        role: &[f32],
        features: &[f32],
    ) -> CausalLmResult<Vec<f32>> {
        let base = self.features().len();
        if (features.len() != base && features.len() != base + 2)
            || features.len().checked_mul(self.width()) != Some(role.len())
            || role.len() > MAX_BOUND_ROLE_VALUES
            || role.iter().any(|v| !v.is_finite())
        {
            return Err("bound role needs a finite matrix of features by hidden width".into());
        }
        let width = self.width();
        let rows = role.chunks_exact(width);
        (0..width)
            .map(|j| {
                let mut value = Sum::default();
                for (&f, row) in features.iter().zip(rows.clone()) {
                    value.add(f64::from(f) * f64::from(row[j]));
                }
                let out = value.value() as f32;
                if !out.is_finite() {
                    return Err("bound role displacement exceeds finite f32".into());
                }
                Ok(out)
            })
            .collect()
    }

    /// Infer from observed content and learned rows; never takes supervision IDs.
    pub fn role_logits(
        &self,
        shared: &[f32],
        role: &[f32],
        gain: f32,
        site: CausalLmRoleSite,
    ) -> CausalLmResult<Vec<f32>> {
        self.inner
            .role_cue_logits_at(shared, &self.mix(role)?, gain, site)
    }

    fn lane(
        &self,
        shared: &[f32],
        role: &[f32],
        tokens: [usize; 2],
        gain: f32,
        site: CausalLmRoleSite,
    ) -> CausalLmResult<([f64; 2], Vec<f64>)> {
        let (logits, grad) =
            self.inner
                .paired_margin_lane(shared, &self.mix(role)?, tokens, gain, site)?;
        let lifted = self
            .features()
            .iter()
            .flat_map(|&f| grad.iter().map(move |&g| g * f64::from(f)))
            .collect();
        Ok((logits, lifted))
    }

    fn margin(
        &self,
        shared: &[f32],
        role: &[f32],
        tokens: [usize; 2],
        gain: f32,
        site: CausalLmRoleSite,
    ) -> CausalLmResult<[f64; 2]> {
        self.inner
            .role_margin_logits(shared, &self.mix(role)?, tokens, gain, site)
    }
}

/// Label orientation is the same as for an ordinary bank pair. The tokens
/// influence training margins only, never the input features or routing.
#[derive(Clone, Copy)]
pub struct CausalLmBoundRolePair<'a> {
    pub first: &'a NativeCausalLmBoundRoleReadout,
    pub second: &'a NativeCausalLmBoundRoleReadout,
    pub tokens: [usize; 2],
}

impl CausalLmBoundRolePair<'_> {
    pub(super) fn margin_logits(
        self,
        shared: &[f32],
        role: &[f32],
        gain: f32,
        site: CausalLmRoleSite,
    ) -> CausalLmResult<[[f64; 2]; 2]> {
        Ok([
            self.first.margin(shared, role, self.tokens, gain, site)?,
            self.second
                .margin(shared, role, [self.tokens[1], self.tokens[0]], gain, site)?,
        ])
    }
}

pub(super) struct BoundLanes {
    pub(super) gradients: Vec<Vec<f64>>,
    pub(super) checks: Vec<CausalLmPairedRoleBankCheck>,
}

pub(super) fn bound_lanes(
    pairs: &[CausalLmBoundRolePair<'_>],
    shared: &[f32],
    role: &[f32],
    gain: f32,
    site: CausalLmRoleSite,
) -> CausalLmResult<BoundLanes> {
    bound_lanes_with_route_policy(
        pairs,
        shared,
        role,
        gain,
        site,
        CausalLmBoundRoleRoutePolicy::BankWide,
    )
}

pub(super) fn bound_lanes_with_route_policy(
    pairs: &[CausalLmBoundRolePair<'_>],
    shared: &[f32],
    role: &[f32],
    gain: f32,
    site: CausalLmRoleSite,
    route_policy: CausalLmBoundRoleRoutePolicy,
) -> CausalLmResult<BoundLanes> {
    admit_paired_role_bank(pairs.len(), 0)?;
    let binding = &pairs[0].first.binding;
    if pairs
        .iter()
        .any(|p| &p.first.binding != binding || &p.second.binding != binding)
    {
        return Err("paired bound roles require the same positions and ordered axes".into());
    }
    let layout: Vec<_> = pairs
        .iter()
        .map(|p| CausalLmRoleBankPair {
            first: &p.first.inner,
            second: &p.second.inner,
            tokens: p.tokens,
        })
        .collect();
    super::route_bank::validate_role_routes(&layout, 0, route_policy)?;
    let mut gradients = Vec::with_capacity(2 * pairs.len());
    let mut checks = Vec::with_capacity(pairs.len());
    for (pair_index, p) in pairs.iter().enumerate() {
        let reversed = [p.tokens[1], p.tokens[0]];
        let (x, g) = p.first.lane(shared, role, p.tokens, gain, site)?;
        let (y, h) = p.second.lane(shared, role, reversed, gain, site)?;
        gradients.extend([g, h]);
        checks.push(CausalLmPairedRoleBankCheck {
            pair_index,
            tokens: p.tokens,
            before_logits: [x, y],
            trial_logits: None,
            margin_gains: None,
        });
    }
    Ok(BoundLanes { gradients, checks })
}

/// Solve in the flattened matrix coordinates, then guard the real rounded
/// role on every pair. The radius is a Frobenius bound on the parameter step.
pub fn propose_paired_bound_role_common_step(
    pairs: &[CausalLmBoundRolePair<'_>],
    shared: &[f32],
    role: &[f32],
    gain: f32,
    site: CausalLmRoleSite,
    max_distance: f64,
) -> CausalLmResult<CausalLmPairedRoleCommonStep> {
    validate_role_step_radius(max_distance)?;
    let BoundLanes { gradients, checks } = bound_lanes(pairs, shared, role, gain, site)?;
    guarded_common_step(
        role,
        CommonStepOptions {
            schema: "spiraltorch.paired_bound_role_common_step.v1",
            gain,
            site,
            max_distance,
        },
        gradients,
        checks,
        |i, v| pairs[i].margin_logits(shared, v, gain, site),
    )
}

/// Try a bounded sequence of halvings from the same origin and common ray.
/// Keep the first stored matrix that improves a margin without harming any
/// supplied lane. An evaluation error propagates without trying a new radius.
pub fn propose_paired_bound_role_backtracked_step(
    pairs: &[CausalLmBoundRolePair<'_>],
    shared: &[f32],
    role: &[f32],
    gain: f32,
    site: CausalLmRoleSite,
    options: CausalLmRoleBacktrackOptions,
) -> CausalLmResult<CausalLmPairedRoleBacktrackedStep> {
    options.validate()?;
    let BoundLanes { gradients, checks } = bound_lanes(pairs, shared, role, gain, site)?;
    backtracked_common_step(
        role,
        CommonStepOptions {
            schema: "spiraltorch.paired_bound_role_backtracked_step.v1",
            gain,
            site,
            max_distance: options.max_distance,
        },
        options.max_trials,
        gradients,
        checks,
        |i, v| pairs[i].margin_logits(shared, v, gain, site),
    )
}

#[derive(Debug, Serialize)]
pub struct CausalLmPairedRoleRefinedStep {
    pub schema: &'static str,
    pub first_search: CausalLmRoleFirstSearch,
    pub refinement: Option<CausalLmRoleHullRefinement>,
    pub step: CausalLmPairedRoleBacktrackedStep,
}

/// Opt-in refinement on a direction refusal. The actual stored role is still
/// accepted only by the original all-lane measured-logit guard.
pub fn propose_paired_bound_role_refined_step(
    pairs: &[CausalLmBoundRolePair<'_>],
    shared: &[f32],
    role: &[f32],
    gain: f32,
    site: CausalLmRoleSite,
    options: CausalLmRoleBacktrackOptions,
    capture_vectors: bool,
) -> CausalLmResult<CausalLmPairedRoleRefinedStep> {
    let report = propose_paired_bound_role_controlled_step(
        pairs,
        shared,
        role,
        gain,
        site,
        options,
        CausalLmRoleDirectionFallback::RefineFace {
            max_corrections: MAX_CORRECTIONS,
            capture_vectors,
        },
    )?;
    Ok(CausalLmPairedRoleRefinedStep {
        schema: "spiraltorch.paired_bound_role_refined_step.v1",
        first_search: report.first_search,
        refinement: report.refinement,
        step: report.step,
    })
}

#[derive(Debug, Serialize)]
pub struct CausalLmPairedRoleControlledStep {
    pub schema: &'static str,
    pub fallback: CausalLmRoleDirectionFallback,
    pub first_search: CausalLmRoleFirstSearch,
    /// Additional original-search updates. The step includes both phases.
    pub extension_steps: usize,
    pub refinement: Option<CausalLmRoleHullRefinement>,
    pub step: CausalLmPairedRoleBacktrackedStep,
}

/// Select a bounded direction fallback before the original rounded,
/// all-lane guard. At a fixed origin both policies see one gradient bank
/// and use the same radius ladder. Nothing is committed by a proposal.
pub fn propose_paired_bound_role_controlled_step(
    pairs: &[CausalLmBoundRolePair<'_>],
    shared: &[f32],
    role: &[f32],
    gain: f32,
    site: CausalLmRoleSite,
    options: CausalLmRoleBacktrackOptions,
    fallback: CausalLmRoleDirectionFallback,
) -> CausalLmResult<CausalLmPairedRoleControlledStep> {
    options.validate()?;
    fallback.validate()?;
    admit_paired_role_bank(pairs.len(), 0)?;
    let width = pairs[0].first.role_values();
    fallback.admit_capture(2 * pairs.len() * width, width)?;
    let BoundLanes { gradients, checks } = bound_lanes(pairs, shared, role, gain, site)?;
    guarded_controlled_step(
        role,
        CommonStepOptions {
            schema: "spiraltorch.paired_bound_role_backtracked_step.v1",
            gain,
            site,
            max_distance: options.max_distance,
        },
        options.max_trials,
        &control(&PreparedSearch::new(gradients)?, fallback),
        checks,
        |i, v| pairs[i].margin_logits(shared, v, gain, site),
    )
}

pub(super) fn guarded_controlled_step(
    role: &[f32],
    options: CommonStepOptions,
    max_trials: usize,
    direction: &ControlledDirection,
    checks: Vec<CausalLmPairedRoleBankCheck>,
    score: impl FnMut(usize, &[f32]) -> CausalLmResult<[[f64; 2]; 2]>,
) -> CausalLmResult<CausalLmPairedRoleControlledStep> {
    let step =
        backtrack_with_direction(role, options, max_trials, &direction.outcome, checks, score)?;
    Ok(CausalLmPairedRoleControlledStep {
        schema: "spiraltorch.paired_bound_role_controlled_step.v1",
        fallback: direction.fallback,
        first_search: direction.first_search,
        extension_steps: direction.extension_steps,
        refinement: direction.refinement.clone(),
        step,
    })
}
