//! Replace only the lexical prior at inference. Both source selectors remain independently pinned.
use super::*;

#[derive(Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Stored {
    source_scope_selector_id: String,
    lexical_selector_id: String,
    lexical_json: String,
}

impl Stored {
    pub(super) fn restore(&self, w: &Wire) -> CausalLmResult<Box<NativeCausalLmSpanKeySelector>> {
        if w.frozen.is_none()
            || w.set.is_none()
            || !w.features.is_scope()
            || !valid_id(&self.source_scope_selector_id)
            || !valid_id(&self.lexical_selector_id)
        {
            return Err("transfer requires pinned lexical and set-supervised sources".into());
        }
        // The scope pin precedes transfer, rank admission and local support.
        let mut scope = w.clone();
        scope.transfer = None;
        scope.admission = None;
        scope.support = None;
        scope.schema = scope.rank_schema().into();
        if format!("sha256:{:x}", Sha256::digest(serde_json::to_vec(&scope)?))
            != self.source_scope_selector_id
        {
            return Err("transferred scope source pin mismatch".into());
        }
        let lex: Wire = serde_json::from_str(&self.lexical_json)?;
        if lex.anchor.is_some()
            || lex.admission.is_some()
            || lex.transfer.is_some()
            || lex.frozen.is_some()
            || lex.set.is_some()
            || !matches!(
                lex.features,
                Feature::TokenEmbedding | Feature::GovernorCarrierDelta
            )
            || lex.mode != Mode::Both
            || lex.width != w.width
            || lex.policy != w.policy
            || lex.parent_id != w.parent_id
            || lex.min_margin_bits != w.min_margin_bits
            || serde_json::to_string(&lex)? != self.lexical_json
        {
            return Err("incompatible or nested transferred lexical prior".into());
        }
        let base = NativeCausalLmSpanKeySelector::new(lex)?;
        if base.selector_id() != self.lexical_selector_id {
            return Err("transferred lexical source pin mismatch".into());
        }
        Ok(Box::new(base))
    }
}

impl NativeCausalLmSpanKeySelector {
    /// Use this lexical selector with an independently fitted scope correction.
    /// The source fit report and admission policy belong to `scope`; no update is performed.
    pub fn with_frozen_scope(&self, scope: &Self) -> CausalLmResult<Self> {
        if !matches!(
            scope.wire.schema.as_str(),
            SET_SCHEMA
                | CONTRAST_SCHEMA
                | CROSSED_SCHEMA
                | POLAR_SCHEMA
                | DECISION_MARGIN_SCHEMA
                | BLOCK_SCHEMA
                | ANCHOR_SCHEMA
                | CANDIDATE_GAP_SCHEMA
        ) || scope.wire.set.is_none()
            || !matches!(self.wire.schema.as_str(), SCHEMA | CARRIER_SCHEMA)
            || self.wire.mode != Mode::Both
            || self.wire.width != scope.wire.width
            || self.wire.parent_id != scope.wire.parent_id
            || self.wire.policy != scope.wire.policy
            || self.wire.min_margin_bits != scope.wire.min_margin_bits
        {
            return Err(
                "scope transfer needs compatible, nonnested lexical and set-supervised sources"
                    .into(),
            );
        }
        let mut w = scope.wire.clone();
        w.schema = TRANSFER_SCHEMA.into();
        w.transfer = Some(Stored {
            source_scope_selector_id: scope.id.clone(),
            lexical_selector_id: self.id.clone(),
            lexical_json: self.to_json()?,
        });
        Self::new(w)
    }
    pub fn source_scope_selector_id(&self) -> Option<&str> {
        self.wire
            .transfer
            .as_ref()
            .map(|s| s.source_scope_selector_id.as_str())
    }
}
