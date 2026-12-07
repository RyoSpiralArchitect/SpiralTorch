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
