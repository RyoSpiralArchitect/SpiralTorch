//! Keep the learned polarized projection in its original (unscaled) coordinate system.
//! Only the zero-initialized continuation lives in the trace-matched direct sum.
use super::*;

#[derive(Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub(super) enum SharedBlock {
    Frozen,
    Trainable,
}

#[derive(Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Plan {
    pub(super) selector_id: String,
    pub(super) shared: SharedBlock,
}

#[derive(Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Stored {
    pub(super) plan: Plan,
    source_json: String,
}

pub(super) fn add(base: [f64; 3], delta: [f64; 3]) -> [f64; 3] {
    std::array::from_fn(|i| {
        if delta[i] == 0. {
            base[i]
        } else {
            base[i] + delta[i]
        }
    })
}
impl SharedBlock {
    pub(super) fn start(self, width: usize) -> usize {
        if self == Self::Frozen {
            width
        } else {
            0
        }
    }
}
impl Plan {
    pub(super) fn check_source(&self, s: &NativeCausalLmSpanKeySelector) -> CausalLmResult<()> {
        if self.selector_id != s.id
            || s.wire.schema != POLAR_SCHEMA
            || s.wire.set.is_none()
            || s.wire.features != Feature::LocalPolarizedCarrier
            || s.base.is_none()
        {
            return Err(
                "anchored continuation needs its pinned, uncomposed polarized scope".into(),
            );
        }
        Ok(())
    }
}
impl Stored {
    pub(super) fn new(plan: &Plan, source: &NativeCausalLmSpanKeySelector) -> CausalLmResult<Self> {
        plan.check_source(source)?;
        Ok(Self {
            plan: plan.clone(),
            source_json: source.to_json()?,
        })
    }
    pub(super) fn restore(&self, w: &Wire) -> CausalLmResult<Box<NativeCausalLmSpanKeySelector>> {
        if w.features != Feature::LocalPolarizedGoverned
            || w.set.is_none()
            || w.report.decision_margin.is_some()
            || !valid_id(&self.plan.selector_id)
            || self.source_json.len() > NativeCausalLmSpanKeySelector::MAX_BYTES
            || w.weight_bits
                .chunks_exact(2 * w.width)
                .any(|v| v[..self.plan.shared.start(w.width)].iter().any(|&b| b != 0))
        {
            return Err("invalid anchored continuation or nonzero frozen delta".into());
        }
        let source: Wire = serde_json::from_str(&self.source_json)?;
        if source.anchor.is_some()
            || source.transfer.is_some()
            || source.admission.is_some()
            || source.schema != POLAR_SCHEMA
            || source.features != Feature::LocalPolarizedCarrier
            || source.parent_id != w.parent_id
            || source.policy != w.policy
            || source.width != w.width
            || source.min_margin_bits != w.min_margin_bits
            || source.report.decision_margin.is_some()
            || serde_json::to_string(&source)? != self.source_json
        {
            return Err("incompatible or nested polarized scope anchor".into());
        }
        let a = NativeCausalLmSpanKeySelector::new(source)?;
        self.plan.check_source(&a)?;
        if a.frozen_selector_id() != w.frozen.as_ref().map(residual::Frozen::lexical_id) {
            return Err("scope anchor lexical origin mismatch".into());
        }
        let frame = w
            .report
            .polar_frame
            .as_ref()
            .ok_or("missing continuation frame")?;
        if !a
            .wire
            .report
            .polar_frame
            .as_ref()
            .is_some_and(|f| f.same_orientation(frame))
        {
            return Err("scope anchor orientation mismatch".into());
        }
        Ok(Box::new(a))
    }
}
