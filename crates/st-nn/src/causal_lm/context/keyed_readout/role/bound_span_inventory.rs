//! Bind observed prefix coordinates by cross-referencing two declaration windows.
//! Neither the question mention nor the value tokens participate in discovering the keys.
use super::super::super::prompt_history::DeclaredKeyHeader;
use super::*;
use std::sync::Arc;
#[path = "span_marker_cache.rs"]
mod marker_cache;
pub use marker_cache::CausalLmSpanMarkerCacheReport;
#[path = "span_key_selector.rs"]
mod selector;
pub use selector::{
    CausalLmSpanDecisionMarginReport, CausalLmSpanEligibilityDecision,
    CausalLmSpanEligibilityReport, CausalLmSpanKeyDecision, CausalLmSpanKeyFitPlan,
    CausalLmSpanKeyFitReport, CausalLmSpanKeyResidualPlan, CausalLmSpanMarkerWork,
    CausalLmSpanNullResidualReport, CausalLmSpanPolarFrameReport,
    CausalLmSpanRankAdmissionDecision, CausalLmSpanRankAdmissionReport,
    CausalLmSpanResidualDecision, CausalLmSpanRivalPlan, CausalLmSpanRivalReport,
    CausalLmSpanRivalRow, NativeCausalLmSpanKeySelector,
};

#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct CausalLmSpanInventoryPolicy {
    pub boundary_id: usize,
    pub max_prefix_tokens: usize,
    pub max_query_tokens: usize,
}

impl CausalLmSpanInventoryPolicy {
    fn query(self) -> CausalLmSpanQueryPolicy {
        CausalLmSpanQueryPolicy {
            boundary_id: self.boundary_id,
            max_query_tokens: self.max_query_tokens,
        }
    }
}

/// Bounds are half-open absolute token indices. Matched positions and IDs are
/// reported in the learned binding's orientation, not in suffix-header order.
#[derive(Clone, Debug, Serialize, PartialEq, Eq)]
pub struct CausalLmSpanInventoryObservation {
    pub status: &'static str,
    pub prefix_window: Option<[usize; 2]>,
    pub header_window: Option<[usize; 2]>,
    pub positions: Option<[usize; 2]>,
    pub token_ids: Option<[usize; 2]>,
}

#[derive(Clone)]
enum InventoryWindow {
    Invalid(&'static str),
    Observed { start: usize, ids: Vec<usize> },
}

#[derive(Clone, Copy)]
struct Shared {
    id: usize,
    position: usize,
    offsets: [usize; 2],
}

fn shared(field: &[usize], start: usize, header: &[usize]) -> Result<Vec<Shared>, &'static str> {
    let mut hits: Vec<Shared> = Vec::with_capacity(3);
    for (i, &id) in field.iter().enumerate() {
        let mut in_header = header.iter().enumerate().filter(|(_, v)| **v == id);
        let Some((j, _)) = in_header.next() else {
            continue;
        };
        if hits.len() == 3 || in_header.next().is_some() || hits.iter().any(|h| h.id == id) {
            return Err("ambiguous_shared_keys");
        }
        hits.push(Shared {
            id,
            position: start + i,
            offsets: [i, j],
        });
    }
    Ok(hits)
}
impl InventoryWindow {
    fn read(prefix: &[usize], policy: CausalLmSpanInventoryPolicy, span: ValueSpans) -> Self {
        if prefix.len() > policy.max_prefix_tokens {
            return Self::Invalid("prefix_over_window");
        }
        let mut starts = prefix.iter().enumerate().filter(|(_, v)| **v == span.start);
        let Some((open, _)) = starts.next() else {
            return Self::Invalid("missing_prefix_opener");
        };
        if starts.next().is_some() {
            return Self::Invalid("multiple_prefix_openers");
        }
        let Some(field) = prefix[open + 1..].strip_suffix(&[policy.boundary_id]) else {
            return Self::Invalid("unclosed_prefix_field");
        };
        if field.len() < 2
            || field
                .iter()
                .any(|&v| v == policy.boundary_id || v == span.delimiter)
        {
            return Self::Invalid("invalid_prefix_field");
        }
        Self::Observed {
            start: open + 1,
            ids: field.to_vec(),
        }
    }
    fn observe(
        &self,
        pre: usize,
        ids: &[usize],
        policy: CausalLmSpanInventoryPolicy,
        span: ValueSpans,
        reverse: bool,
    ) -> (
        CausalLmSpanInventoryObservation,
        CausalLmSpanQueryObservation,
    ) {
        let (end, mut query) = policy.query().question(pre, ids);
        let mut report = CausalLmSpanInventoryObservation {
            status: "unresolved",
            prefix_window: None,
            header_window: None,
            positions: None,
            token_ids: None,
        };
        let result = (|| -> Result<(), &'static str> {
            let (start, field) = match self {
                Self::Invalid(why) => return Err(why),
                Self::Observed { start, ids } => (*start, ids.as_slice()),
            };
            report.prefix_window = Some([start, start + field.len()]);
            let end = end.ok_or("no_boundary_in_window")?;
            if ids[..end]
                .iter()
                .any(|&id| id == span.start || id == span.delimiter)
            {
                return Err("source_marker_before_boundary");
            }
            let source = &ids[end + 1..];
            let n = source
                .iter()
                .take(DeclaredKeyHeader::CAPACITY + 1)
                .position(|&v| v == span.start)
                .ok_or("unbounded_source_header")?;
            let header = &source[..n];
            if header
                .iter()
                .any(|&v| v == policy.boundary_id || v == span.delimiter)
            {
                return Err("invalid_source_header");
            }
            report.header_window = Some([pre + end + 1, pre + end + 1 + n]);
            let candidates = shared(field, start, header)?;
            let [left, right] = candidates.as_slice() else {
                return Err(if candidates.len() < 2 {
                    "missing_shared_keys"
                } else {
                    "ambiguous_shared_keys"
                });
            };
            let mut positions = [left.position, right.position];
            let mut tokens = [left.id, right.id];
            if reverse {
                positions.reverse();
                tokens.reverse();
            }
            report.positions = Some(positions);
            report.token_ids = Some(tokens);
            query = policy.query().locate(pre, ids, tokens, span);
            Ok(())
        })();
        match result {
            Ok(()) => report.status = "matched",
            Err(why) => {
                report.status = why;
                query.reason = why;
            }
        }
        (report, query)
    }
}

/// One actual decoder prefill, reusable under compatible heads. Only the bounded
/// registration field is retained as token metadata; no targets or full prompt copies.
pub struct NativeCausalLmSpanInventory {
    cache: Arc<CachedRolePrefix>,
    marker_cache: Option<marker_cache::Local>,
    window: InventoryWindow,
    policy: CausalLmSpanInventoryPolicy,
    template: CausalLmRoleBinding,
    markers: [usize; 2],
}

impl NativeCausalLmSpanInventory {
    /// Share this exact frozen prefill, but start an independent, empty local marker LRU.
    /// The extra FP32 storage is bounded by max_rows * model width, separate from the KV budget.
    pub fn with_marker_cache(&self, max_rows: usize) -> CausalLmResult<Self> {
        Ok(Self {
            cache: Arc::clone(&self.cache),
            window: self.window.clone(),
            policy: self.policy,
            template: self.template.clone(),
            markers: self.markers,
            marker_cache: Some(marker_cache::Local::new(
                max_rows,
                self.cache.model.config.width,
            )?),
        })
    }
    pub fn marker_cache_report(&self) -> CausalLmResult<Option<CausalLmSpanMarkerCacheReport>> {
        self.marker_cache
            .as_ref()
            .map(marker_cache::Local::report)
            .transpose()
    }
    pub fn token_count(&self) -> usize {
        self.cache.token_count()
    }
    pub fn cache_values(&self) -> usize {
        self.cache.cache_values()
    }
}

impl NativeCausalLmBoundRoleArtifact {
    fn inventory_admission(
        &self,
        model: &NativeCausalLm,
        path: &str,
        n: usize,
        budget: usize,
        policy: CausalLmSpanInventoryPolicy,
    ) -> CausalLmResult<(ReadoutAdmission, ValueSpans)> {
        let span = self.query_span(policy.query())?;
        if !(2..=128).contains(&policy.max_prefix_tokens) {
            return Err("inventory prefix bound must be in 2..=128".into());
        }
        // Reserve precisely the same future feature rows and scalar as the fixed binding.
        let budget = budget
            .checked_sub(self.payload.binding.axes.len() + 1)
            .ok_or("insufficient inventory cache budget")?;
        let a = model.readout_admission(path, n, budget, None)?;
        let packed = model.backward_head.get().is_some_and(Result::is_ok);
        if Runtime::for_model(model, a.slot, packed)? != self.payload.runtime {
            return Err("span inventory model or keyed site mismatch".into());
        }
        Ok((a, span))
    }

    pub fn span_inventory_input_count(
        &self,
        model: &NativeCausalLm,
        path: &str,
        n: usize,
        cache_values: usize,
        policy: CausalLmSpanInventoryPolicy,
    ) -> CausalLmResult<usize> {
        Ok(self
            .inventory_admission(model, path, n, cache_values, policy)?
            .0
            .ids)
    }

    pub fn prepare_span_inventory(
        &self,
        model: &NativeCausalLm,
        path: &str,
        ids: &[usize],
        cache_values: usize,
        policy: CausalLmSpanInventoryPolicy,
    ) -> CausalLmResult<NativeCausalLmSpanInventory> {
        let (a, p) = self.inventory_admission(model, path, ids.len(), cache_values, policy)?;
        let window = InventoryWindow::read(ids, policy, p);
        Ok(NativeCausalLmSpanInventory {
            cache: CachedRolePrefix::prefill(model, ids, a)?,
            marker_cache: None,
            policy,
            window,
            template: self.payload.binding.clone(),
            markers: [p.start, p.delimiter],
        })
    }

    pub fn inventory_query_input_count(
        &self,
        inv: &NativeCausalLmSpanInventory,
        n: usize,
        horizon: usize,
    ) -> CausalLmResult<usize> {
        let p = self.query_span(inv.policy.query())?;
        let c = &inv.cache;
        if [p.start, p.delimiter] != inv.markers
            || inv.template != self.payload.binding
            || Runtime::for_model(&c.model, c.slot, c.use_existing_pack)? != self.payload.runtime
        {
            return Err("span inventory runtime, grammar or binding template mismatch".into());
        }
        c.admit_query(n, horizon)
    }

    pub fn inventory_query_generator(
        &self,
        inv: &NativeCausalLmSpanInventory,
        ids: &[usize],
        horizon: usize,
    ) -> CausalLmResult<NativeCausalLmSpanQueryGenerator> {
        self.inventory_query_inner(inv, ids, horizon, None)
    }

    fn inventory_query_inner(
        &self,
        inv: &NativeCausalLmSpanInventory,
        ids: &[usize],
        horizon: usize,
        selector: Option<&NativeCausalLmSpanKeySelector>,
    ) -> CausalLmResult<NativeCausalLmSpanQueryGenerator> {
        self.inventory_query_input_count(inv, ids.len(), horizon)?;
        if let Some(selector) = selector {
            selector.admit(self, inv.policy)?;
        }
        let p = self.query_span(inv.policy.query())?;
        let [a, b] = inv.template.positions;
        let (mut inventory, mut observation) =
            inv.window
                .observe(inv.token_count(), ids, inv.policy, p, a > b);
        let mut selection = None;
        if let (
            Some(selector),
            "ambiguous_shared_keys",
            InventoryWindow::Observed { start, ids: field },
            Some([lo, hi]),
        ) = (
            selector,
            inventory.status,
            &inv.window,
            inventory.header_window,
        ) {
            let pre = inv.token_count();
            if let Ok(candidates) = shared(field, *start, &ids[lo - pre..hi - pre]) {
                if let [x, y, z] = candidates.as_slice() {
                    let all = [*x, *y, *z];
                    let decision = selector.decide(
                        &inv.cache.model,
                        &all,
                        [field, &ids[lo - pre..hi - pre]],
                        p.start,
                        inv.marker_cache.as_ref(),
                    )?;
                    if let Some(drop) = decision.dropped_id {
                        let mut kept = all.into_iter().filter(|c| c.id != drop);
                        let (Some(x), Some(y)) = (kept.next(), kept.next()) else {
                            return Err("invalid selected key pair".into());
                        };
                        let pair = if a > b { [y, x] } else { [x, y] };
                        let keys = pair.map(|c| c.id);
                        inventory.status = "selected";
                        inventory.positions = Some(pair.map(|c| c.position));
                        inventory.token_ids = Some(keys);
                        observation = inv.policy.query().locate(pre, ids, keys, p);
                    } else {
                        inventory.status = "selector_abstained";
                        observation.reason = "selector_abstained";
                    }
                    selection = Some(decision);
                }
            }
        }
        let bound = if observation.cue_position.is_some() {
            let positions = inventory
                .positions
                .ok_or("missing observed span positions")?;
            let keys = inventory.token_ids.ok_or("missing observed span keys")?;
            Some(inv.cache.bind_observed(
                CausalLmRoleBinding {
                    positions,
                    axes: inv.template.axes.clone(),
                },
                keys,
            )?)
        } else {
            None
        };
        let cursor = self.start_observed_query(
            &inv.cache,
            bound.as_ref(),
            &mut observation,
            ids,
            horizon,
            p,
        )?;
        let mut h = Sha256::new();
        h.update(b"spiraltorch.span_inventory_policy.v1\0");
        h.update(self.artifact_id().as_bytes());
        for id in [
            inv.policy.boundary_id,
            inv.policy.max_query_tokens,
            inv.policy.max_prefix_tokens,
        ] {
            h.update((id as u64).to_le_bytes());
        }
        if let Some(selector) = selector {
            h.update(b"learned_selector.v1\0");
            h.update(selector.selector_id().as_bytes());
        }
        Ok(NativeCausalLmSpanQueryGenerator {
            selection,
            observation,
            inventory: Some(inventory),
            parent_id: self.artifact_id().to_owned(),
            policy_id: format!("sha256:{:x}", h.finalize()),
            cursor,
            horizon,
            eos: p.delimiter,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn matches_only_two_unique_tokens_in_the_observed_windows() {
        let p = ValueSpans {
            start: 25,
            delimiter: 26,
            max_tokens: 3,
            follow: true,
            prefix_keys: true,
        };
        let policy = CausalLmSpanInventoryPolicy {
            boundary_id: 13,
            max_query_tokens: 4,
            max_prefix_tokens: 15,
        };
        let run = |pre: &[usize], hdr: &[usize], rev| {
            let s = [&[1, 5, 13][..], hdr, &[25, 4, 26, 7, 26]].concat();
            InventoryWindow::read(pre, policy, p).observe(pre.len(), &s, policy, p, rev)
        };
        let pre = [13, 25, 8, 5, 3, 7, 13];
        for (hdr, rev, positions) in [(&[7, 5][..], false, [3, 5]), (&[5, 7], true, [5, 3])] {
            let (r, q) = run(&pre, hdr, rev);
            assert_eq!(
                (r.positions, r.header_window, q.cue_position),
                (Some(positions), Some([10, 12]), Some(8))
            );
        }
        // 7 occurs in the value but cannot supply a missing registration match.
        for (pre, hdr, why) in [
            (&pre[..], &[5][..], "missing_shared_keys"),
            (&pre, &[5, 7, 8], "ambiguous_shared_keys"),
            (&pre, &[5, 7, 7], "ambiguous_shared_keys"),
            (&[25, 5, 5, 7, 13], &[5, 7], "ambiguous_shared_keys"),
            (&[25, 5, 25, 7, 13], &[5, 7], "multiple_prefix_openers"),
            (&[25, 5, 7], &[5, 7], "unclosed_prefix_field"),
            (&[1; 16], &[5, 7], "prefix_over_window"),
        ] {
            let (r, q) = run(pre, hdr, false);
            assert_eq!(
                (r.status, q.reason, r.positions, q.cue_position),
                (why, why, None, None)
            );
        }
    }
}
