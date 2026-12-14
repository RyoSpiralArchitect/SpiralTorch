//! Reuse content-bound prefix work before the query route has been observed.
use super::bound_role::BoundRoleObservation;
use super::prompt_history::BoundRolePromptHistory;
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
        self.suffix_input_count(ids.len(), route)?;
        let observed = ids[route.position - self.token_count()];
        let route = route.prepare_observed(&self.model, observed)?;
        let (branch, hidden) = NativeCausalLmContext::suffix_hidden_for(
            &self.model,
            self.kv_limit,
            self.branch.prefix(),
            ids,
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
        Ok(NativeCausalLmBoundRoleReadout::from_readout(
            readout,
            self.binding.clone(),
            self.observation.clone(),
            self.history.with_suffix(ids),
        ))
    }
}
