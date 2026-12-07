//! One source observation, many independently admitted/decoded polarity interventions.
use super::*;

type Candidates<'a> = ([Shared; 3], [&'a [usize]; 2]);

#[derive(Clone)]
pub(super) struct Layout {
    inventory: CausalLmSpanInventoryObservation,
    observation: CausalLmSpanQueryObservation,
    policy: CausalLmSpanInventoryPolicy,
    p: ValueSpans,
}
impl Layout {
    pub(super) fn inspect<'a>(
        inv: &'a NativeCausalLmSpanInventory,
        ids: &'a [usize],
        p: ValueSpans,
        select: bool,
    ) -> (Self, Option<Candidates<'a>>) {
        let [a, b] = inv.template.positions;
        let pre = inv.token_count();
        let (inventory, observation) = inv.window.observe(pre, ids, inv.policy, p, a > b);
        let candidates = match (
            select,
            inventory.status,
            &inv.window,
            inventory.header_window,
        ) {
            (
                true,
                "ambiguous_shared_keys",
                InventoryWindow::Observed { start, ids: field },
                Some([lo, hi]),
            ) => {
                let header = &ids[lo - pre..hi - pre];
                shared(field, *start, header)
                    .ok()
                    .and_then(|v| v.try_into().ok())
                    .map(|all| (all, [field.as_slice(), header]))
            }
            _ => None,
        };
        (
            Self {
                inventory,
                observation,
                policy: inv.policy,
                p,
            },
            candidates,
        )
    }
    pub(super) fn start(
        self,
        head: &NativeCausalLmBoundRoleArtifact,
        cache: &Arc<CachedRolePrefix>,
        ids: &[usize],
        horizon: usize,
        selector_id: Option<&str>,
        selected: Option<([Shared; 3], CausalLmSpanKeyDecision)>,
    ) -> CausalLmResult<NativeCausalLmSpanQueryGenerator> {
        let Self {
            mut inventory,
            mut observation,
            policy,
            p,
        } = self;
        let binding = &head.payload.binding;
        let [a, b] = binding.positions;
        let mut selection = None;
        if let Some((all, decision)) = selected {
            if let Some(drop) = decision.dropped_id {
                let mut kept = all.into_iter().filter(|c| c.id != drop);
                let (Some(x), Some(y), None) = (kept.next(), kept.next(), kept.next()) else {
                    return Err("invalid selected key pair".into());
                };
                let pair = if a > b { [y, x] } else { [x, y] };
                let keys = pair.map(|c| c.id);
                inventory.status = "selected";
                inventory.positions = Some(pair.map(|c| c.position));
                inventory.token_ids = Some(keys);
                observation = policy.query().locate(cache.token_count(), ids, keys, p);
            } else {
                inventory.status = "selector_abstained";
                observation.reason = "selector_abstained";
            }
            selection = Some(decision);
        }
        let bound = if observation.cue_position.is_some() {
            let positions = inventory
                .positions
                .ok_or("missing observed span positions")?;
            let keys = inventory.token_ids.ok_or("missing observed span keys")?;
            Some(cache.bind_observed(
                CausalLmRoleBinding {
                    positions,
                    axes: binding.axes.clone(),
                },
                keys,
            )?)
        } else {
            None
        };
        let cursor =
            head.start_observed_query(cache, bound.as_ref(), &mut observation, ids, horizon, p)?;
        let mut h = Sha256::new();
        h.update(b"spiraltorch.span_inventory_policy.v1\0");
        h.update(head.artifact_id().as_bytes());
        for id in [
            policy.boundary_id,
            policy.max_query_tokens,
            policy.max_prefix_tokens,
        ] {
            h.update((id as u64).to_le_bytes());
        }
        if let Some(id) = selector_id {
            h.update(b"learned_selector.v1\0");
            h.update(id.as_bytes());
        }
        Ok(NativeCausalLmSpanQueryGenerator {
            command: None,
            selection,
            observation,
            inventory: Some(inventory),
            parent_id: head.artifact_id().to_owned(),
            policy_id: format!("sha256:{:x}", h.finalize()),
            cursor,
            horizon,
            eos: p.delimiter,
        })
    }
}

/// Immutable single-question factory. Shares the prefix and compact pre-admission observations;
/// does not retain marker hidden rows, other cursors, next tokens, or vocabulary logits.
pub struct NativeCausalLmPreparedPolarityQuery {
    source: String,
    head: NativeCausalLmBoundRoleArtifact,
    cache: Arc<CachedRolePrefix>,
    ids: Vec<usize>,
    horizon: usize,
    layout: Layout,
    projection: Option<([Shared; 3], selector::PolarityProjection)>,
}
impl NativeCausalLmSpanKeySelector {
    /// Validate the fit, head, inventory and context budget before copying foreign suffix IDs.
    pub fn polarity_query_input_count(
        &self,
        head: &NativeCausalLmBoundRoleArtifact,
        inv: &NativeCausalLmSpanInventory,
        n: usize,
        horizon: usize,
    ) -> CausalLmResult<usize> {
        self.admit_polarity_source()?;
        self.input_count(head, inv, n, horizon)
    }
    pub fn prepare_polarity_query(
        &self,
        head: &NativeCausalLmBoundRoleArtifact,
        inv: &NativeCausalLmSpanInventory,
        ids: &[usize],
        horizon: usize,
    ) -> CausalLmResult<NativeCausalLmPreparedPolarityQuery> {
        self.polarity_query_input_count(head, inv, ids.len(), horizon)?;
        if ids.iter().any(|&id| id >= head.payload.runtime.vocabulary) {
            return Err("suffix contains a token outside the model vocabulary".into());
        }
        let p = head.query_span(inv.policy.query())?;
        let (layout, candidates) = Layout::inspect(inv, ids, p, true);
        let projection = candidates
            .map(|(all, fields)| {
                self.polarity_projection(
                    &inv.cache.model,
                    &all,
                    fields,
                    p.start,
                    inv.marker_cache.as_ref(),
                )
                .map(|r| (all, r))
            })
            .transpose()?;
        Ok(NativeCausalLmPreparedPolarityQuery {
            source: self.selector_id().to_owned(),
            head: head.clone(),
            cache: Arc::clone(&inv.cache),
            ids: ids.to_vec(),
            horizon,
            layout,
            projection,
        })
    }
}
impl NativeCausalLmPreparedPolarityQuery {
    pub fn source_selector_id(&self) -> &str {
        &self.source
    }
    pub fn has_candidate_projection(&self) -> bool {
        self.projection.is_some()
    }
    /// Each cursor owns its suffix and generation history. Even on fallback, check the source pin first.
    pub fn query_generator(
        &self,
        selector: &NativeCausalLmSpanKeySelector,
    ) -> CausalLmResult<NativeCausalLmSpanQueryGenerator> {
        self.generate(&self.head, selector)
    }

    pub(super) fn generate_deployed(
        &self,
        deployment: &NativeCausalLmSpanTapDeployment,
        selector: &NativeCausalLmSpanKeySelector,
    ) -> CausalLmResult<NativeCausalLmSpanQueryGenerator> {
        if self.head.artifact_id() != deployment.source_head_id() {
            return Err(
                "prepared polarity query does not belong to the deployment source head".into(),
            );
        }
        self.generate(deployment.readout(), selector)
    }

    fn generate(
        &self,
        readout: &NativeCausalLmBoundRoleArtifact,
        selector: &NativeCausalLmSpanKeySelector,
    ) -> CausalLmResult<NativeCausalLmSpanQueryGenerator> {
        if selector.selector_id() != self.source
            && selector.polarity_source_selector_id() != Some(self.source.as_str())
        {
            return Err(
                "selector does not belong to the prepared polarity query's source fit".into(),
            );
        }
        let selection = self
            .projection
            .as_ref()
            .map(|(all, p)| p.decision(selector).map(|d| (*all, d)))
            .transpose()?;
        self.layout.clone().start(
            readout,
            &self.cache,
            &self.ids,
            self.horizon,
            Some(selector.selector_id()),
            selection,
        )
    }
}
