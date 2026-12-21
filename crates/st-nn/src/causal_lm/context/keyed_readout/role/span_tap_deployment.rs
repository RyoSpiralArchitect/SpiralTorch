//! Apply a separately pinned output update without rewriting or refitting upstream key selectors.
use super::*;

/// An explicit pairing, not evidence of how the output coefficients were obtained.
pub struct NativeCausalLmSpanTapDeployment {
    source: NativeCausalLmBoundRoleArtifact,
    updated: Option<NativeCausalLmBoundRoleArtifact>,
}

impl NativeCausalLmBoundRoleArtifact {
    /// Only final shared taps and existing modulation weights may differ. Normalize just
    /// those bits and compare the complete canonical identity, including future fields.
    pub fn bind_span_tap_update(
        &self,
        updated: &Self,
    ) -> CausalLmResult<NativeCausalLmSpanTapDeployment> {
        let source = self
            .payload
            .suffix_readout
            .filter(|s| s.value_spans.is_some_and(|p| p.prefix_keys && p.follow))
            .filter(|_| self.payload.companion_link.is_none())
            .ok_or("tap deployment requires a following prefix-key span head")?;
        if self.artifact_id() == updated.artifact_id() {
            return Ok(NativeCausalLmSpanTapDeployment {
                source: self.clone(),
                updated: None,
            });
        }
        let mut normalized = updated.payload.clone();
        let target = normalized
            .suffix_readout
            .as_mut()
            .ok_or("missing updated span readout")?;
        target.tap_bits = source.tap_bits;
        match (source.modulation, target.modulation.as_mut()) {
            (Some(a), Some(b)) => b.weight_bits = a.weight_bits,
            (None, None) => (),
            _ => return Err("span tap update changed modulation layout".into()),
        }
        let id = format!(
            "sha256:{:x}",
            Sha256::digest(serde_json::to_vec(&normalized)?)
        );
        if id != self.artifact_id() {
            return Err("span tap update changed fields outside the output coefficients".into());
        }
        Ok(NativeCausalLmSpanTapDeployment {
            source: self.clone(),
            updated: Some(updated.clone()),
        })
    }
}

impl NativeCausalLmSpanTapDeployment {
    /// Chain a stop-only update on the active readout. The original selector head
    /// and all non-phase fields (including the already learned taps) stay pinned.
    pub fn with_span_stop_update(
        &self,
        updated: &NativeCausalLmBoundRoleArtifact,
    ) -> CausalLmResult<Self> {
        let active = self.readout();
        let (mode, _) = updated
            .span_stop_phase()
            .ok_or("missing updated stop phase")?;
        if active.span_stop_phase().is_some_and(|(old, _)| old != mode) {
            return Err("stop phase update changed mode".into());
        }
        let mut normalized = updated.payload.clone();
        normalized
            .suffix_readout
            .as_mut()
            .ok_or("missing span readout")?
            .stop_phase = active.payload.suffix_readout.and_then(|s| s.stop_phase);
        self.checked_update(
            updated,
            normalized,
            "span stop update changed fields outside the active stop phase",
        )
    }

    /// Pair a successor-only update with the currently active readout, not just
    /// the original selector head. Its stop rule, learned taps and source remain pinned.
    pub fn with_span_successor_update(
        &self,
        updated: &NativeCausalLmBoundRoleArtifact,
    ) -> CausalLmResult<Self> {
        let active = self.readout();
        let (mode, _) = updated
            .span_successor()
            .ok_or("missing source successor update")?;
        if active.span_successor().is_some_and(|(old, _)| old != mode) {
            return Err("source successor update changed mode".into());
        }
        let mut normalized = updated.payload.clone();
        normalized
            .suffix_readout
            .as_mut()
            .ok_or("missing span readout")?
            .successor = active.payload.suffix_readout.and_then(|s| s.successor);
        self.checked_update(
            updated,
            normalized,
            "span successor update changed fields outside the active successor",
        )
    }

    /// Change just the tag gate on the active successor, keeping every upstream identity.
    pub fn with_span_successor_trust_update(
        &self,
        updated: &NativeCausalLmBoundRoleArtifact,
    ) -> CausalLmResult<Self> {
        let old = self
            .readout()
            .payload
            .suffix_readout
            .and_then(|s| s.successor_trust);
        let mut p = updated.payload.clone();
        let slot = p
            .suffix_readout
            .as_mut()
            .ok_or("missing successor readout")?;
        let new = slot.successor_trust.ok_or("missing updated source trust")?;
        if old.is_some_and(|g| !g.same_policy(new)) {
            return Err("source trust update changed policy".into());
        }
        slot.successor_trust = old;
        self.checked_update(
            updated,
            p,
            "source trust update changed other output fields",
        )
    }

    fn checked_update(
        &self,
        updated: &NativeCausalLmBoundRoleArtifact,
        mut normalized: Payload,
        mismatch: &'static str,
    ) -> CausalLmResult<Self> {
        normalized.schema = normalized.schema().to_owned();
        let id = format!(
            "sha256:{:x}",
            Sha256::digest(serde_json::to_vec(&normalized)?)
        );
        if id != self.readout_head_id() {
            return Err(mismatch.into());
        }
        Ok(Self {
            source: self.source.clone(),
            updated: Some(updated.clone()),
        })
    }
    pub fn source_head_id(&self) -> &str {
        self.source.artifact_id()
    }
    pub fn readout_head_id(&self) -> &str {
        self.readout().artifact_id()
    }
    pub(super) fn readout(&self) -> &NativeCausalLmBoundRoleArtifact {
        self.updated.as_ref().unwrap_or(&self.source)
    }
    pub fn query_input_count(
        &self,
        selector: &NativeCausalLmSpanKeySelector,
        inventory: &NativeCausalLmSpanInventory,
        n: usize,
        horizon: usize,
    ) -> CausalLmResult<usize> {
        self.readout().query_span(inventory.policy.query())?;
        selector.input_count(&self.source, inventory, n, horizon)
    }
    /// Select on the original head; bind and decode with the updated one.
    pub fn query_generator(
        &self,
        selector: &NativeCausalLmSpanKeySelector,
        inventory: &NativeCausalLmSpanInventory,
        ids: &[usize],
        horizon: usize,
    ) -> CausalLmResult<NativeCausalLmSpanQueryGenerator> {
        self.source.inventory_query_with_readout(
            self.readout(),
            inventory,
            ids,
            horizon,
            Some(selector),
        )
    }
    /// Reuse a previously prepared source observation, without more marker work.
    pub fn query_prepared(
        &self,
        prepared: &NativeCausalLmPreparedPolarityQuery,
        selector: &NativeCausalLmSpanKeySelector,
    ) -> CausalLmResult<NativeCausalLmSpanQueryGenerator> {
        prepared.generate_deployed(self, selector)
    }
}
