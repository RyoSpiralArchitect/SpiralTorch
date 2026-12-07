//! Reuse content-bound prefix work before the query route has been observed.
use super::bound_role::BoundRoleObservation;
use super::prompt_history::BoundRolePromptHistory;
use super::prompt_history::DeclaredKeyHeader;
use super::*;
use std::sync::Arc;

/// A frozen keyed prefix and its bound content coordinates. Each continuation
/// supplies its own newly observed route marker; the prefix itself never moves.
pub struct NativeCausalLmBoundRolePrefix {
    model: NativeCausalLm,
    branch: KvBranch,
    slot: (usize, usize),
    kv_limit: usize,
    use_existing_pack: bool,
    binding: CausalLmRoleBinding,
    observation: Arc<BoundRoleObservation>,
    history: BoundRolePromptHistory,
}

impl NativeCausalLm {
    fn bound_role_prefix_admission(
        &self,
        path: &str,
        steps: usize,
        cache_values: usize,
        binding: &CausalLmRoleBinding,
    ) -> CausalLmResult<ReadoutAdmission> {
        let cap = binding.admit(steps, self.config.width, cache_values)?;
        // Reserve the late route multiplier now, and a terminal row for each child.
        let cap = cap
            .checked_sub(1)
            .ok_or("bound role prefix needs room for the route multiplier")?;
        self.readout_admission(path, steps, cap, None)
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

    /// Prefill once for several query suffixes. Both content binding positions
    /// must already exist in these IDs; no supervision or route ID is read here.
    pub fn prepare_bound_role_prefix(
        &self,
        path: &str,
        ids: &[usize],
        cache_values: usize,
        binding: CausalLmRoleBinding,
    ) -> CausalLmResult<NativeCausalLmBoundRolePrefix> {
        let ReadoutAdmission { slot, kv_limit, .. } =
            self.bound_role_prefix_admission(path, ids.len(), cache_values, &binding)?;
        let observation = binding.observe(self, ids)?;
        let (branch, _) =
            NativeCausalLmContext::prefill_hidden(self, ids, kv_limit, LastBlockWork::Full)?;
        Ok(NativeCausalLmBoundRolePrefix {
            model: self.clone(),
            branch,
            slot,
            kv_limit,
            use_existing_pack: self.backward_head.get().is_some_and(Result::is_ok),
            binding,
            observation,
            history: BoundRolePromptHistory::new(ids),
        })
    }
}

impl NativeCausalLmBoundRolePrefix {
    pub fn token_count(&self) -> usize {
        self.branch.steps
    }

    pub fn features(&self) -> &[f32] {
        &self.observation.features
    }

    /// Retained numeric state now, excluding the reserved child-only row and multiplier.
    pub fn cache_values(&self) -> usize {
        block_cache_values(&self.branch.blocks) + self.features().len()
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
        let steps = checked_suffix_end(&self.model, start, added, self.kv_limit)?;
        route.admit(steps, self.model.config.vocabulary)?;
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
        let route = route.prepare_observed(&self.model, observed)?;
        let (branch, hidden) = NativeCausalLmContext::suffix_hidden_with_positions(
            &self.model,
            self.kv_limit,
            self.branch.prefix(),
            ids,
            positions,
            None,
            LastBlockWork::Full,
        )?;
        let readout = NativeCausalLmKeyedReadout::finish(
            &self.model,
            branch,
            hidden,
            self.slot,
            self.kv_limit,
            self.use_existing_pack,
            Some(route),
        )?;
        let mut history = self.history.with_suffix(ids);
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
        if target >= self.model.config.vocabulary
            || [left, right].iter().any(|p| {
                p.len() != ids.len() || p.iter().any(|&x| x >= self.model.config.positions)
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
