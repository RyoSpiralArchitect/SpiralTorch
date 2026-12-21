//! Reuse content-bound prefix work before the query route has been observed.
use super::bound_role::BoundRoleObservation;
use super::prompt_history::BoundRolePromptHistory;
use super::prompt_history::DeclaredKeyHeader;
use super::*;
use std::sync::Arc;

/// A frozen keyed prefix and its bound content coordinates. Each continuation
/// supplies its own newly observed route marker; the prefix itself never moves.
pub struct NativeCausalLmBoundRolePrefix {
    pub(super) cache: Arc<CachedRolePrefix>,
    binding: CausalLmRoleBinding,
    observation: Arc<BoundRoleObservation>,
}

pub(super) struct CachedRolePrefix {
    pub(super) model: NativeCausalLm,
    branch: KvBranch,
    pub(super) slot: (usize, usize),
    kv_limit: usize,
    pub(super) use_existing_pack: bool,
    history: BoundRolePromptHistory,
}

impl NativeCausalLm {
    pub(super) fn bound_role_prefix_admission(
        &self,
        path: &str,
        steps: usize,
        cache_values: usize,
        binding: &CausalLmRoleBinding,
    ) -> CausalLmResult<ReadoutAdmission> {
        self.readout_admission(
            path,
            steps,
            self.bound_role_readout_cap(steps, cache_values, binding)?,
            None,
        )
    }

    fn bound_role_readout_cap(
        &self,
        steps: usize,
        cap: usize,
        binding: &CausalLmRoleBinding,
    ) -> CausalLmResult<usize> {
        // Reserve the late route multiplier before the terminal row and decoder history.
        binding
            .admit(steps, self.config.width, cap)?
            .checked_sub(1)
            .ok_or_else(|| "bound role prefix needs room for the route multiplier".into())
    }

    /// Admit the seed and all reserved readout state before extracting IDs.
    pub fn bound_role_prefix_input_count(
        &self,
        path: &str,
        steps: usize,
        cache_values: usize,
        binding: &CausalLmRoleBinding,
    ) -> CausalLmResult<usize> {
        Ok(self
            .bound_role_prefix_admission(path, steps, cache_values, binding)?
            .ids)
    }

    /// Quote the fixed-binding training path before inspecting a single token or label.
    /// Matches prepare_bound_role_prefix, a cue inside its suffix, and prepare_continuation.
    /// Token identity, membership of the cue in the two bound keys, and gold IDs still
    /// require actual input admission. This does not reserve memory for a bank of answers.
    pub fn bound_role_continuation_budget(
        &self,
        path: &str,
        prefix_tokens: usize,
        suffix_tokens: usize,
        position: usize,
        decisions: usize,
        binding: &CausalLmRoleBinding,
    ) -> CausalLmResult<crate::causal_lm::CausalLmBoundRoleContinuationBudget> {
        use crate::causal_lm::CausalLmBoundRoleContinuationBudget as Budget;
        let offset = Budget::last_offset(decisions)?;
        let ceiling = isize::MAX as usize / 4;
        let a = self.bound_role_prefix_admission(path, prefix_tokens, ceiling, binding)?;
        let start = checked_suffix_end(self, prefix_tokens, suffix_tokens, a.kv_limit)?;
        if !(prefix_tokens..start).contains(&position) {
            return Err("bound role suffix must contain the route position".into());
        }
        let (last_snapshot_tokens, required_cache_values) =
            Budget::snapshot_words(self, start, offset, a.kv_limit, binding.axes.len())?;
        Ok(Budget {
            required_cache_values,
            retained_snapshot_upper_values: Budget::retained_upper(
                required_cache_values,
                decisions,
            )?,
            snapshot_limit_values: CausalLmBoundRoleReleasePlan::MAX_SNAPSHOT_VALUES,
            last_snapshot_tokens,
            decisions,
        })
    }

    /// Prefill once for several query suffixes. Both content binding positions
    /// must already exist in these IDs; no supervision or route ID is read here.
    pub fn prepare_bound_role_prefix(
        &self,
        path: &str,
        ids: &[usize],
        cache_values: usize,
        binding: CausalLmRoleBinding,
    ) -> CausalLmResult<NativeCausalLmBoundRolePrefix> {
        let admission =
            self.bound_role_prefix_admission(path, ids.len(), cache_values, &binding)?;
        let observation = binding.observe(self, ids)?;
        Ok(NativeCausalLmBoundRolePrefix {
            cache: CachedRolePrefix::prefill(self, ids, admission)?,
            binding,
            observation,
        })
    }
}

impl CachedRolePrefix {
    pub(super) fn prefill(
        model: &NativeCausalLm,
        ids: &[usize],
        admission: ReadoutAdmission,
    ) -> CausalLmResult<Arc<Self>> {
        let ReadoutAdmission { slot, kv_limit, .. } = admission;
        let (branch, _) =
            NativeCausalLmContext::prefill_hidden(model, ids, kv_limit, LastBlockWork::Full)?;
        Ok(Arc::new(Self {
            model: model.clone(),
            branch,
            slot,
            kv_limit,
            use_existing_pack: model.backward_head.get().is_some_and(Result::is_ok),
            history: BoundRolePromptHistory::new(ids),
        }))
    }

    pub(super) fn token_count(&self) -> usize {
        self.branch.steps
    }
    pub(super) fn cache_values(&self) -> usize {
        block_cache_values(&self.branch.blocks)
    }
    pub(super) fn bind_observed(
        self: &Arc<Self>,
        binding: CausalLmRoleBinding,
        keys: [usize; 2],
    ) -> CausalLmResult<NativeCausalLmBoundRolePrefix> {
        binding.validate(self.token_count(), self.model.config.width)?;
        let observation = binding.observe_tokens(&self.model, keys)?;
        Ok(NativeCausalLmBoundRolePrefix {
            cache: Arc::clone(self),
            binding,
            observation,
        })
    }

    pub(super) fn admit_query(&self, n: usize, horizon: usize) -> CausalLmResult<usize> {
        Self::admit_extent(&self.model, self.token_count(), n, horizon, self.kv_limit)?;
        Ok(n)
    }

    pub(super) const QUOTE_LIMIT: usize = isize::MAX as usize / 4;

    /// Convert the admitted KV extent back to the caller's total persistent-word budget.
    pub(super) fn query_requirement(
        model: &NativeCausalLm,
        prefix: usize,
        suffix: usize,
        horizon: usize,
        admission_at_limit: &ReadoutAdmission,
    ) -> CausalLmResult<usize> {
        Self::query_words(model, prefix, suffix, horizon, admission_at_limit.kv_limit)
    }
    fn query_words(
        model: &NativeCausalLm,
        prefix: usize,
        suffix: usize,
        horizon: usize,
        limit: usize,
    ) -> CausalLmResult<usize> {
        let last = Self::admit_extent(model, prefix, suffix, horizon, limit)?;
        let kv = model.context_cache_values(last, limit)?;
        Ok(kv + (Self::QUOTE_LIMIT - limit))
    }

    pub(super) fn admit_extent(
        model: &NativeCausalLm,
        prefix: usize,
        suffix: usize,
        horizon: usize,
        kv_limit: usize,
    ) -> CausalLmResult<usize> {
        NativeCausalLmBoundRoleGenerator::validate_length(horizon)?;
        let steps = checked_suffix_end(model, prefix, suffix, kv_limit)?;
        let last = steps
            .checked_add(horizon - 1)
            .ok_or("query length overflow")?;
        if last >= st_core::inference::token_decoding::MAX_HISTORY {
            return Err("query exceeds the generation history budget".into());
        }
        if horizon > 1 {
            model.cached_query_count(last, 1, kv_limit)?;
        }
        Ok(last)
    }

    pub(super) fn query_without_readout(
        &self,
        ids: &[usize],
    ) -> CausalLmResult<NativeCausalLmKeyedReadout> {
        let (branch, hidden) = NativeCausalLmContext::suffix_hidden_for(
            &self.model,
            self.kv_limit,
            self.branch.prefix(),
            ids,
            None,
            LastBlockWork::Full,
        )?;
        NativeCausalLmKeyedReadout::finish(
            &self.model,
            branch,
            hidden,
            self.slot,
            self.kv_limit,
            self.use_existing_pack,
            None,
        )
    }
}
impl NativeCausalLmBoundRolePrefix {
    pub(super) fn recent_field_marker(&self, marker: &[usize]) -> bool {
        // The window ends at the physical prefix, before any query, source or target.
        self.cache
            .history
            .has_field_marker(self.token_count(), marker)
    }

    pub(super) fn query_words(&self, n: usize, horizon: usize) -> CausalLmResult<usize> {
        let m = &self.cache.model;
        let count = self.token_count();
        let cap = m.bound_role_readout_cap(count, CachedRolePrefix::QUOTE_LIMIT, &self.binding)?;
        CachedRolePrefix::query_words(m, count, n, horizon, m.readout_kv_limit(cap, false)?)
    }
    pub(super) fn query_runtime(
        &self,
    ) -> (&NativeCausalLm, (usize, usize), bool, &CausalLmRoleBinding) {
        (
            &self.cache.model,
            self.cache.slot,
            self.cache.use_existing_pack,
            &self.binding,
        )
    }
    pub(super) fn has_distinct_query_anchors(&self) -> bool {
        self.observation.distinct_anchors
    }

    pub(super) fn physical_query_digest(&self, suffix: &[usize]) -> [u8; 32] {
        self.cache
            .history
            .with_suffix(suffix)
            .preparation_digests()
            .0
    }

    pub(super) fn instruction_pair_digest(&self, ends: [usize; 2], tail: &[usize]) -> [u8; 32] {
        self.cache
            .history
            .instruction_pair_digest(self.token_count(), ends, tail)
    }

    pub(super) fn query_keys(&self) -> [usize; 2] {
        self.observation.token_ids
    }
    pub fn token_count(&self) -> usize {
        self.cache.branch.steps
    }

    pub fn features(&self) -> &[f32] {
        &self.observation.features
    }

    /// Retained numeric state now, excluding the reserved child-only row and multiplier.
    pub fn cache_values(&self) -> usize {
        self.cache.cache_values() + self.features().len()
    }

    /// Locate the actual swap first; labels only supervise the resulting pair.
    pub fn prepare_observed_suffix_key_swap_pair(
        &self,
        ids: &[usize],
        route: CausalLmTokenCueRoute,
        slots: [usize; 2],
        targets: [usize; 2],
    ) -> CausalLmResult<NativeCausalLmSuffixKeySwapPair> {
        self.suffix_input_count(ids.len(), route)?;
        let post = &ids[route.position - self.token_count() + 1..];
        let (keys, _) =
            CausalLmSuffixBoundKeys::resolve(post, post.len(), self.observation.token_ids)
                .located()
                .ok_or("observed key swap requires one declaration of each bound prefix ID")?;
        self.prepare_suffix_key_swap_pair(ids, route, keys, slots, targets)
    }

    pub fn suffix_input_count(
        &self,
        added: usize,
        route: CausalLmTokenCueRoute,
    ) -> CausalLmResult<usize> {
        let start = self.token_count();
        let steps = checked_suffix_end(&self.cache.model, start, added, self.cache.kv_limit)?;
        route.admit(steps, self.cache.model.config.vocabulary)?;
        if route.position < start {
            return Err("bound role suffix must contain the route position".into());
        }
        Ok(added)
    }

    /// Append only the supplied suffix. The route position is absolute in
    /// the combined prompt and must fall in the suffix. The returned readout
    /// can be used for label-free inference or in any compatible training bank.
    pub fn bind_suffix(
        &self,
        ids: &[usize],
        route: CausalLmTokenCueRoute,
    ) -> CausalLmResult<NativeCausalLmBoundRoleReadout> {
        self.read_suffix(ids, route, None)
    }

    /// Admit before a binding copies external IDs. Only the two actual bound
    /// prefix IDs, in their observed order, may become cue anchors.
    pub fn prefix_key_route(
        &self,
        added: usize,
        position: usize,
    ) -> CausalLmResult<CausalLmTokenCueRoute> {
        let [positive_id, negative_id] = self.observation.token_ids;
        let route = CausalLmTokenCueRoute {
            position,
            positive_id,
            negative_id,
        };
        self.suffix_input_count(added, route)?;
        Ok(route)
    }

    pub fn bind_suffix_from_prefix_keys(
        &self,
        ids: &[usize],
        position: usize,
    ) -> CausalLmResult<NativeCausalLmBoundRoleReadout> {
        let route = self.prefix_key_route(ids.len(), position)?;
        if !self
            .observation
            .token_ids
            .contains(&ids[position - self.token_count()])
        {
            return Err("cue must be one of the two observed prefix keys".into());
        }
        self.bind_suffix(ids, route)
    }

    /// Override only the learned absolute position of each actual suffix token.
    /// Repeated or skipped coordinates do not insert, delete or mask KV entries.
    pub fn probe_suffix_positions(
        &self,
        ids: &[usize],
        positions: &[usize],
        route: CausalLmTokenCueRoute,
    ) -> CausalLmResult<NativeCausalLmPositionedRoleProbe> {
        if ids.len() != positions.len() {
            return Err("suffix requires one position per token".into());
        }
        self.read_suffix(ids, route, Some(positions))
            .map(NativeCausalLmPositionedRoleProbe)
    }

    fn read_suffix(
        &self,
        ids: &[usize],
        route: CausalLmTokenCueRoute,
        positions: Option<&[usize]>,
    ) -> CausalLmResult<NativeCausalLmBoundRoleReadout> {
        self.suffix_input_count(ids.len(), route)?;
        let observed = ids[route.position - self.token_count()];
        let header =
            DeclaredKeyHeader::default().appended(&ids[route.position - self.token_count() + 1..]);
        let route = route.prepare_observed(&self.cache.model, observed)?;
        let (branch, hidden) = NativeCausalLmContext::suffix_hidden_with_positions(
            &self.cache.model,
            self.cache.kv_limit,
            self.cache.branch.prefix(),
            ids,
            positions,
            None,
            LastBlockWork::Full,
        )?;
        let readout = NativeCausalLmKeyedReadout::finish(
            &self.cache.model,
            branch,
            hidden,
            self.cache.slot,
            self.cache.kv_limit,
            self.cache.use_existing_pack,
            Some(route),
        )?;
        let mut history = self.cache.history.with_suffix(ids);
        if let Some(coords) = positions {
            history.seal_suffix_positions(self.token_count(), coords);
        }
        Ok(NativeCausalLmBoundRoleReadout::from_readout(
            readout,
            self.binding.clone(),
            self.observation.clone(),
            history,
            header,
        ))
    }

    /// Two terminal CE observations of one physical suffix and one gold token.
    /// Each arm is decoded independently, even for an identical-position control.
    pub fn prepare_suffix_position_pair(
        &self,
        ids: &[usize],
        left: &[usize],
        right: &[usize],
        route: CausalLmTokenCueRoute,
        target: usize,
    ) -> CausalLmResult<NativeCausalLmSuffixPositionPair> {
        self.suffix_input_count(ids.len(), route)?;
        if target >= self.cache.model.config.vocabulary
            || [left, right].iter().any(|p| {
                p.len() != ids.len() || p.iter().any(|&x| x >= self.cache.model.config.positions)
            })
        {
            return Err("invalid suffix position pair coordinates or next token".into());
        }
        let a = self.read_suffix(ids, route, Some(left))?;
        NativeCausalLmSuffixPositionPair::admit_views(&a)?;
        let b = self.read_suffix(ids, route, Some(right))?;
        NativeCausalLmSuffixPositionPair::from_matching_views(a, b, target)
    }
}

/// Terminal readout at explicit embedding coordinates. No resumable cursor is
/// exposed: a future token's lookup coordinate is not implied by the KV length.
pub struct NativeCausalLmPositionedRoleProbe(NativeCausalLmBoundRoleReadout);

impl NativeCausalLmPositionedRoleProbe {
    pub fn token_count(&self) -> usize {
        self.0.token_count()
    }

    pub fn cache_values(&self) -> usize {
        self.0.cache_values()
    }

    pub fn role_logits(
        &self,
        artifact: &NativeCausalLmBoundRoleArtifact,
    ) -> CausalLmResult<Vec<f32>> {
        artifact.role_logits(&self.0)
    }
}
