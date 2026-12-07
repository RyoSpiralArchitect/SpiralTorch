//! Optional three-way omission classifier, tied to one frozen head and inventory grammar.
use super::*;
use std::collections::BTreeMap;

#[path = "span_key_selector_fit.rs"]
mod fit;
pub use fit::{CausalLmSpanKeyFitPlan, CausalLmSpanKeyFitReport};

#[path = "span_marker_context.rs"]
mod context_features;
pub use context_features::CausalLmSpanMarkerWork;
use context_features::{Feature, Table};

#[path = "span_crossed_scope.rs"]
mod crossed;
#[path = "span_modifier_contrast.rs"]
mod modifier;
#[path = "span_polar_transport.rs"]
mod polar;
pub use polar::CausalLmSpanPolarFrameReport;
const POLAR_SCHEMA: &str = "spiraltorch.span_key_selector.polarized_carrier.v1";
const CROSSED_SCHEMA: &str = "spiraltorch.span_key_selector.crossed_scope.v1";
const SINGLETON_GATE_SCHEMA: &str = "spiraltorch.span_key_selector.singleton_rank_admission.v1";
const CONTRAST_SCHEMA: &str = "spiraltorch.span_key_selector.modifier_contrast.v1";

#[path = "span_rank_admission.rs"]
mod admission;
pub use admission::{CausalLmSpanRankAdmissionDecision, CausalLmSpanRankAdmissionReport};
const ADMISSION_SCHEMA: &str = "spiraltorch.span_key_selector.rank_admission.v1";

#[path = "span_lexical_transfer.rs"]
mod transfer;
const TRANSFER_SCHEMA: &str = "spiraltorch.span_key_selector.frozen_scope_transfer.v1";
const CARRIER_SCHEMA: &str = "spiraltorch.span_key_selector.governor_carrier.v1";

#[path = "span_scope_residual.rs"]
mod residual;
pub use residual::CausalLmSpanKeyResidualPlan;

#[path = "span_eligibility.rs"]
mod eligibility;
pub use eligibility::{CausalLmSpanEligibilityDecision, CausalLmSpanEligibilityReport};
const SET_SCHEMA: &str = "spiraltorch.span_key_selector.scope_eligibility.v4";
const RESIDUAL_SCHEMA: &str = "spiraltorch.span_key_selector.lexical_scope_residual.v3";
const CONTEXT_SCHEMA: &str = "spiraltorch.span_key_selector.causal_markers.v2";
const SCHEMA: &str = "spiraltorch.span_key_selector.angular_markers.v1";
const MAX_WIDTH: usize = 4096;

#[derive(Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
enum Mode {
    Both,
    PrefixOnly,
    HeaderOnly,
}
impl Mode {
    fn active(self, side: usize) -> bool {
        matches!(
            (self, side),
            (Self::Both, _) | (Self::PrefixOnly, 0) | (Self::HeaderOnly, 1)
        )
    }
}

#[derive(Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Wire {
    schema: String,
    parent_id: String,
    policy: CausalLmSpanInventoryPolicy,
    width: usize,
    mode: Mode,
    #[serde(default, skip_serializing_if = "Feature::is_embedding")]
    features: Feature,
    min_margin_bits: u32,
    bias_bits: u32,
    weight_bits: Vec<u32>,
    report: fit::StoredFit,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    frozen: Option<residual::Frozen>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    set: Option<eligibility::Stored>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    transfer: Option<transfer::Stored>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    admission: Option<admission::Stored>,
}

#[derive(Clone, Debug, Serialize, PartialEq)]
pub struct CausalLmSpanResidualDecision {
    pub lexical_selector_id: String,
    pub lexical_scores: [f64; 3],
    pub corrections: [f64; 3],
    /// Actual signed multipliers [candidate][field]; absent on legacy paths, zero on bare fields.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub polar_multipliers: Option<[[f64; 2]; 3]>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub source_scope_selector_id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub lexical_feature_work: Option<CausalLmSpanMarkerWork>,
}

/// Frozen candidate scores; the null score is zero unless a separate admission model is present.
/// Candidate IDs label the scores but never enter their features.
#[derive(Clone, Debug, Serialize, PartialEq)]
pub struct CausalLmSpanKeyDecision {
    pub selector_id: String,
    pub candidate_ids: [usize; 3],
    pub scores: [f64; 3],
    pub best_gap: f64,
    pub required_gap: f64,
    pub dropped_id: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub feature_work: Option<CausalLmSpanMarkerWork>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub residual: Option<CausalLmSpanResidualDecision>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub eligibility: Option<CausalLmSpanEligibilityDecision>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub admission: Option<CausalLmSpanRankAdmissionDecision>,
}

pub struct NativeCausalLmSpanKeySelector {
    wire: Wire,
    id: String,
    weights: Vec<f32>,
    report: CausalLmSpanKeyFitReport,
    base: Option<Box<Self>>,
    transfer_base: Option<Box<Self>>,
}

fn leader(scores: [f64; 3]) -> (usize, f64) {
    let mut best = 0;
    for i in 1..3 {
        if scores[i] > scores[best] {
            best = i;
        }
    }
    let rival = (0..3)
        .filter(|&i| i != best)
        .fold(f64::NEG_INFINITY, |v, i| v.max(scores[i]));
    (best, rival)
}
fn choose_against(scores: [f64; 3], null: f64, required: f64) -> (f64, Option<usize>) {
    let (best, rival) = leader(scores);
    let gap = scores[best] - rival.max(null);
    (gap, (gap >= required).then_some(best))
}
#[cfg(test)]
fn choose(scores: [f64; 3], required: f64) -> (f64, Option<usize>) {
    choose_against(scores, 0., required)
}

impl Wire {
    fn admission_schema(&self) -> &'static str {
        if self.set.as_ref().is_some_and(|s| !s.gap_only()) {
            SINGLETON_GATE_SCHEMA
        } else {
            ADMISSION_SCHEMA
        }
    }
    fn rank_schema(&self) -> &'static str {
        if self.transfer.is_some() {
            TRANSFER_SCHEMA
        } else if self.report.polar_frame.is_some() {
            POLAR_SCHEMA
        } else if self.report.crossed.is_some() {
            CROSSED_SCHEMA
        } else if self.features == Feature::GovernorCarrierDelta {
            CARRIER_SCHEMA
        } else if self.features.is_scope_contrast() {
            CONTRAST_SCHEMA
        } else if self.set.is_some() {
            SET_SCHEMA
        } else if self.features == Feature::LocalScopeEffect {
            RESIDUAL_SCHEMA
        } else if self.features.is_embedding() {
            SCHEMA
        } else {
            CONTEXT_SCHEMA
        }
    }
}

impl NativeCausalLmSpanKeySelector {
    pub const MAX_BYTES: usize = 192 * 1024;
    fn new(wire: Wire) -> CausalLmResult<Self> {
        let w = wire.width;
        let margin = f32::from_bits(wire.min_margin_bits);
        let bias = f32::from_bits(wire.bias_bits);
        let report = wire.report.decode();
        if wire.schema
            != if wire.admission.is_some() {
                wire.admission_schema()
            } else {
                wire.rank_schema()
            }
            || wire
                .set
                .as_ref()
                .is_some_and(|s| !wire.features.is_scope() || !s.valid(&report))
            || (wire.frozen.is_some() != wire.features.is_scope())
            || (wire.report.polar_frame.is_some()
                != (wire.features == Feature::LocalPolarizedCarrier))
            || (wire.report.crossed.is_some() && (wire.frozen.is_none() || wire.set.is_none()))
            || (report.feature_work.is_some() == wire.features.is_embedding())
            || !valid_id(&wire.parent_id)
            || !(1..=MAX_WIDTH).contains(&w)
            || !(2..=128).contains(&wire.policy.max_prefix_tokens)
            || !(1..=64).contains(&wire.policy.max_query_tokens)
            || !(margin > 0. && margin <= 16.)
            || !(bias.abs() <= 1024.)
            || wire.weight_bits.len() != 2 * w
            || !report.valid()
        {
            return Err("invalid span key selector contract".into());
        }
        let weights: Vec<_> = wire
            .weight_bits
            .iter()
            .copied()
            .map(f32::from_bits)
            .collect();
        if !weights
            .iter()
            .enumerate()
            .all(|(i, v)| v.abs() <= 1024. && (wire.mode.active(i / w) || v.to_bits() == 0))
        {
            return Err("invalid or nonzero disabled span selector weights".into());
        }
        let raw = serde_json::to_vec(&wire)?;
        if raw.len() > Self::MAX_BYTES {
            return Err("span selector exceeds wire budget".into());
        }
        let base = wire
            .frozen
            .as_ref()
            .map(|f| f.restore(&wire, &report))
            .transpose()?;
        let transfer_base = wire
            .transfer
            .as_ref()
            .map(|t| t.restore(&wire))
            .transpose()?;
        let s = Self {
            base,
            transfer_base,
            id: format!("sha256:{:x}", Sha256::digest(raw)),
            wire,
            weights,
            report,
        };
        if let Some(g) = &s.wire.admission {
            g.validate(&s)?;
        }
        Ok(s)
    }
    pub fn selector_id(&self) -> &str {
        &self.id
    }
    pub fn parent_id(&self) -> &str {
        &self.wire.parent_id
    }
    pub fn feature_source(&self) -> &'static str {
        self.wire.features.name()
    }
    pub fn frozen_selector_id(&self) -> Option<&str> {
        self.transfer_base
            .as_deref()
            .or(self.base.as_deref())
            .map(Self::selector_id)
    }
    pub fn report(&self) -> &CausalLmSpanKeyFitReport {
        &self.report
    }
    pub fn to_json(&self) -> CausalLmResult<String> {
        Ok(serde_json::to_string(&self.wire)?)
    }
    pub fn from_json(raw: &[u8], expected_id: &str) -> CausalLmResult<Self> {
        if raw.len() > Self::MAX_BYTES || !valid_id(expected_id) {
            return Err("invalid span selector size or pin".into());
        }
        let s = Self::new(serde_json::from_slice(raw)?)?;
        if s.id != expected_id {
            return Err("span selector identity mismatch".into());
        }
        Ok(s)
    }
    pub(super) fn admit(
        &self,
        h: &NativeCausalLmBoundRoleArtifact,
        policy: CausalLmSpanInventoryPolicy,
    ) -> CausalLmResult<()> {
        if self.parent_id() != h.artifact_id()
            || self.wire.policy != policy
            || self.wire.width != h.payload.runtime.width
        {
            return Err("span selector parent or grammar mismatch".into());
        }
        Ok(())
    }
    fn projections(&self, table: &Table, m: [[usize; 2]; 3]) -> ([f64; 3], [[f64; 2]; 3]) {
        let w = self.wire.width;
        let lanes = m.map(|row| {
            std::array::from_fn(|side| {
                if !self.wire.mode.active(side) {
                    return 0.;
                }
                self.weights[side * w..(side + 1) * w]
                    .iter()
                    .zip(&table.rows[row[side]])
                    .map(|(&a, &b)| f64::from(a) * f64::from(b))
                    .sum::<f64>()
            })
        });
        let scores = lanes.map(|row| {
            let mut z = f64::from(f32::from_bits(self.wire.bias_bits));
            for (side, x) in row.into_iter().enumerate() {
                if self.wire.mode.active(side) {
                    z += x;
                }
            }
            z
        });
        (scores, lanes)
    }
    pub(super) fn decide(
        &self,
        model: &NativeCausalLm,
        c: &[Shared; 3],
        fields: [&[usize]; 2],
        mask: usize,
        cache: Option<&marker_cache::Local>,
    ) -> CausalLmResult<CausalLmSpanKeyDecision> {
        let w = self.wire.width;
        let mut table = Table::new(w, self.wire.features);
        let mut m = table.markers(c, fields, mask);
        let scoped = m.iter().flatten().any(|&i| i != 0);
        let feature_work = table.materialize_cached(model, mask, cache)?;
        let lexical_probe = |base: &Self| -> CausalLmResult<_> {
            let mut lex = Table::new(w, base.wire.features);
            let keys = lex.markers(c, fields, mask);
            let work = lex.materialize_cached(model, mask, cache)?;
            Ok((base.projections(&lex, keys), keys, work))
        };
        let serving_base = self.transfer_base.as_deref().or(self.base.as_deref());
        let lexical = serving_base.map(lexical_probe).transpose()?;
        let polar_multipliers = if let Some(frame) = &self.wire.report.polar_frame {
            let fit_base = self
                .base
                .as_deref()
                .ok_or("polar frame needs its training prior")?;
            let mut lanes = if serving_base.is_some_and(|b| b.id == fit_base.id) {
                let ((_, lanes), _, _) = lexical
                    .as_ref()
                    .ok_or("missing polar lexical coordinates")?;
                *lanes
            } else {
                // A transfer replaces only the additive prior, never the original orientation.
                let ((_, lanes), _, _) = lexical_probe(fit_base)?;
                lanes
            };
            frame.orient(
                &mut table,
                std::slice::from_mut(&mut m),
                std::slice::from_mut(&mut lanes),
            )?;
            Some(lanes)
        } else {
            None
        };
        let (increments, root_lanes) = self.projections(&table, m);
        let (scores, residual, lanes, lex_keys) =
            if let Some((base, ((lexical_scores, lexical_lanes), keys, lexical_feature_work))) =
                serving_base.zip(lexical)
            {
                let scores = std::array::from_fn(|i| {
                    if self.wire.set.is_some() && increments[i] == 0. {
                        lexical_scores[i]
                    } else {
                        lexical_scores[i] + increments[i]
                    }
                });
                (
                    scores,
                    Some(CausalLmSpanResidualDecision {
                        lexical_selector_id: base.id.clone(),
                        lexical_scores,
                        corrections: increments,
                        polar_multipliers,
                        source_scope_selector_id: self
                            .source_scope_selector_id()
                            .map(str::to_owned),
                        lexical_feature_work,
                    }),
                    lexical_lanes,
                    keys,
                )
            } else {
                (increments, None, root_lanes, m)
            };
        let required_gap = f64::from(f32::from_bits(self.wire.min_margin_bits));
        let admission = self.wire.admission.as_ref().map(|g| {
            g.decision(
                scores,
                lanes,
                required_gap,
                lex_keys.iter().flatten().all(|&v| v != 0),
            )
        });
        let (best_gap, proposed) = choose_against(
            scores,
            admission.as_ref().map_or(0., |a| a.null_score),
            required_gap,
        );
        let eligibility = self
            .wire
            .set
            .as_ref()
            .map(|s| s.decision(scores, scoped, proposed.is_some()));
        let drop = proposed.filter(|_| {
            !eligibility.as_ref().is_some_and(|e| e.vetoed)
                && admission.as_ref().is_none_or(|a| a.complete_markers)
        });
        Ok(CausalLmSpanKeyDecision {
            selector_id: self.id.clone(),
            candidate_ids: c.map(|x| x.id),
            scores,
            best_gap,
            required_gap,
            dropped_id: drop.map(|i| c[i].id),
            feature_work,
            residual,
            eligibility,
            admission,
        })
    }
    /// Admit the parent, grammar, KV budget and horizon before copying foreign IDs.
    pub fn input_count(
        &self,
        h: &NativeCausalLmBoundRoleArtifact,
        inv: &NativeCausalLmSpanInventory,
        n: usize,
        horizon: usize,
    ) -> CausalLmResult<usize> {
        self.admit(h, inv.policy)?;
        h.inventory_query_input_count(inv, n, horizon)
    }
    pub fn query_generator(
        &self,
        h: &NativeCausalLmBoundRoleArtifact,
        inv: &NativeCausalLmSpanInventory,
        ids: &[usize],
        horizon: usize,
    ) -> CausalLmResult<NativeCausalLmSpanQueryGenerator> {
        h.inventory_query_inner(inv, ids, horizon, Some(self))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn neither_a_tie_nor_the_largest_negative_logit_can_override_abstention() {
        assert_eq!(choose([4., 4., 0.], 0.5), (0., None));
        assert_eq!(choose([-1., -2., -3.], 0.5), (-1., None));
        assert_eq!(choose([0., 1., 0.6], 0.5).1, None);
        assert_eq!(choose([0., 1., 0.5], 0.5).1, Some(1));
    }
}
