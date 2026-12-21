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

#[path = "span_candidate_gap.rs"]
mod candidate_gap;
#[path = "span_crossed_scope.rs"]
mod crossed;
#[path = "span_decision_margin.rs"]
mod decision_margin;
const CANDIDATE_GAP_SCHEMA: &str = "spiraltorch.span_key_selector.candidate_gap.v1";
#[path = "span_rival_geometry.rs"]
mod rival_geometry;
pub use rival_geometry::{CausalLmSpanRivalPlan, CausalLmSpanRivalReport, CausalLmSpanRivalRow};
#[path = "span_scope_anchor.rs"]
mod anchor;
#[path = "span_governor_blocks.rs"]
mod blocks;
#[path = "span_polarity_projection.rs"]
mod polarity_projection;
#[path = "span_governor_support.rs"]
mod support;
pub(super) use polarity_projection::PolarityProjection;
use polarity_projection::Projected;
const SUPPORT_SCHEMA: &str = "spiraltorch.span_key_selector.local_governor_support.v1";
#[path = "span_modifier_contrast.rs"]
mod modifier;
#[path = "span_polar_transport.rs"]
mod polar;
pub use decision_margin::CausalLmSpanDecisionMarginReport;
const DECISION_MARGIN_SCHEMA: &str = "spiraltorch.span_key_selector.decision_margin.v1";
pub use polar::CausalLmSpanPolarFrameReport;
const POLAR_SCHEMA: &str = "spiraltorch.span_key_selector.polarized_carrier.v1";
const BLOCK_SCHEMA: &str = "spiraltorch.span_key_selector.polarized_governed.v1";
const ANCHOR_SCHEMA: &str = "spiraltorch.span_key_selector.anchored_governor.v1";
const CROSSED_SCHEMA: &str = "spiraltorch.span_key_selector.crossed_scope.v1";
const SINGLETON_GATE_SCHEMA: &str = "spiraltorch.span_key_selector.singleton_rank_admission.v1";
const CONTRAST_SCHEMA: &str = "spiraltorch.span_key_selector.modifier_contrast.v1";

#[path = "span_rank_admission.rs"]
mod admission;
#[path = "span_scope_null.rs"]
mod scope_null;
pub use scope_null::CausalLmSpanNullResidualReport;
const SCOPE_NULL_SCHEMA: &str = "spiraltorch.span_key_selector.scope_null_residual.v1";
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

#[derive(Clone, Copy)]
enum Coordinates {
    Carrier,
    Served,
}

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
    #[serde(default, skip_serializing_if = "Option::is_none")]
    anchor: Option<anchor::Stored>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    support: Option<support::Stored>,
}

#[derive(Clone, Debug, Serialize, PartialEq)]
pub struct CausalLmSpanResidualDecision {
    pub lexical_selector_id: String,
    pub lexical_scores: [f64; 3],
    pub corrections: [f64; 3],
    /// On anchored paths, add this fixed correction to the lexical score before the learned delta.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub anchor_corrections: Option<[f64; 3]>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub learned_corrections: Option<[f64; 3]>,
    /// Signed multipliers indexed by candidate, then field. Absent on legacy paths; zero on bare fields.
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
    /// All three candidates have a non-candidate predecessor in both declaration fields,
    /// regardless of which lanes are scored. An observed zero embedding still counts.
    pub complete_markers: bool,
    pub dropped_id: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub feature_work: Option<CausalLmSpanMarkerWork>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub residual: Option<CausalLmSpanResidualDecision>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub eligibility: Option<CausalLmSpanEligibilityDecision>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub admission: Option<CausalLmSpanRankAdmissionDecision>,
    /// Signed support corrections by candidate and field (prefix, header), before admission.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub governor_support: Option<[[f64; 2]; 3]>,
}

pub struct NativeCausalLmSpanKeySelector {
    wire: Wire,
    id: String,
    weights: Vec<f32>,
    report: CausalLmSpanKeyFitReport,
    base: Option<Box<Self>>,
    transfer_base: Option<Box<Self>>,
    anchor_base: Option<Box<Self>>,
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
        if let Some(support) = &self.support {
            return support.schema();
        }
        if self
            .admission
            .as_ref()
            .is_some_and(|g| g.scope_null.is_some())
        {
            SCOPE_NULL_SCHEMA
        } else if self.set.as_ref().is_some_and(|s| !s.gap_only()) {
            SINGLETON_GATE_SCHEMA
        } else {
            ADMISSION_SCHEMA
        }
    }
    fn rank_schema(&self) -> &'static str {
        if self.transfer.is_some() {
            TRANSFER_SCHEMA
        } else if self.report.candidate_gap.is_some() {
            CANDIDATE_GAP_SCHEMA
        } else if self.anchor.is_some() {
            ANCHOR_SCHEMA
        } else if self.features == Feature::LocalPolarizedGoverned {
            BLOCK_SCHEMA
        } else if self.report.decision_margin.is_some() {
            DECISION_MARGIN_SCHEMA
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
            || wire.report.candidate_gap.as_ref().is_some_and(|g| {
                wire.set.is_none()
                    || wire.frozen.is_none()
                    || wire.report.decision_margin.is_some()
                    || !g.valid()
            })
            || (wire.report.decision_margin.is_some()
                && (wire.set.is_none() || wire.frozen.is_none()))
            || (wire.report.polar_frame.is_some() != wire.features.polar())
            || (report
                .polar_frame
                .as_ref()
                .is_some_and(|f| f.block_traces.is_some())
                != (wire.features == Feature::LocalPolarizedGoverned))
            || (wire.report.crossed.is_some() && (wire.frozen.is_none() || wire.set.is_none()))
            || (report.feature_work.is_some() == wire.features.is_embedding())
            || !valid_id(&wire.parent_id)
            || !(1..=MAX_WIDTH).contains(&w)
            || !(2..=128).contains(&wire.policy.max_prefix_tokens)
            || !(1..=64).contains(&wire.policy.max_query_tokens)
            || !(margin > 0. && margin <= 16.)
            || !(bias.abs() <= 1024.)
            || wire.weight_bits.len() != 2 * wire.features.parameter_width(w)
            || !report.valid_for_origin(wire.anchor.is_some())
        {
            return Err("invalid span key selector contract".into());
        }
        let weights: Vec<_> = wire
            .weight_bits
            .iter()
            .copied()
            .map(f32::from_bits)
            .collect();
        if !weights.iter().enumerate().all(|(i, v)| {
            v.abs() <= 1024.
                && (wire.mode.active(i / wire.features.parameter_width(w)) || v.to_bits() == 0)
        }) {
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
            anchor_base: wire.anchor.as_ref().map(|a| a.restore(&wire)).transpose()?,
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
        if let Some(support) = &s.wire.support {
            support.validate(&s.wire)?;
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
    fn lane_projection(&self, row: &[f32], side: usize) -> f64 {
        let w = self.wire.features.parameter_width(self.wire.width);
        if !self.wire.mode.active(side) {
            return 0.;
        }
        self.weights[side * w..(side + 1) * w]
            .iter()
            .zip(row)
            .map(|(&a, &b)| f64::from(a) * f64::from(b))
            .sum()
    }
    fn projections(&self, table: &Table, m: [[usize; 2]; 3]) -> ([f64; 3], [[f64; 2]; 3]) {
        let lanes = m.map(|row| {
            std::array::from_fn(|side| self.lane_projection(&table.rows[row[side]], side))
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
        self.decide_observing(model, c, fields, mask, cache, |_, _| ())
    }
    fn decide_observing(
        &self,
        model: &NativeCausalLm,
        c: &[Shared; 3],
        fields: [&[usize]; 2],
        mask: usize,
        cache: Option<&marker_cache::Local>,
        observe: impl FnOnce(&Table, [[usize; 2]; 3]),
    ) -> CausalLmResult<CausalLmSpanKeyDecision> {
        self.decide_inner(
            model,
            c,
            fields,
            mask,
            cache,
            (Coordinates::Served, observe),
            None,
        )
        .map(|(d, _)| d)
    }
    #[allow(clippy::too_many_arguments)]
    fn decide_inner(
        &self,
        model: &NativeCausalLm,
        c: &[Shared; 3],
        fields: [&[usize]; 2],
        mask: usize,
        cache: Option<&marker_cache::Local>,
        observation: (Coordinates, impl FnOnce(&Table, [[usize; 2]; 3])),
        collect_null: Option<bool>,
    ) -> CausalLmResult<(CausalLmSpanKeyDecision, Option<scope_null::Observation>)> {
        let (projected, table, markers) =
            self.project(model, c, fields, mask, cache, observation)?;
        self.finish_projection(projected, Some((&table, markers)), collect_null)
    }

    // Mirror project(): the serving prior and a distinct orientation prior
    // each run a separate table, even when they use identical input tokens.
    fn preflight_projection(
        &self,
        model: &NativeCausalLm,
        c: &[Shared; 3],
        fields: [&[usize]; 2],
        mask: usize,
        total: &mut CausalLmSpanMarkerWork,
    ) -> CausalLmResult<[[usize; 2]; 3]> {
        let mut table = Table::new(self.wire.width, self.wire.features);
        let markers = table.markers(c, fields, mask);
        table.preflight(model, mask, total)?;
        let serving = self.transfer_base.as_deref().or(self.base.as_deref());
        let orientation = self.base.as_deref().filter(|fit| {
            self.wire.report.polar_frame.is_some() && !serving.is_some_and(|b| b.id == fit.id)
        });
        for owner in [serving, orientation].into_iter().flatten() {
            if !owner.wire.features.is_embedding() {
                let mut table = Table::new(self.wire.width, owner.wire.features);
                table.markers(c, fields, mask);
                table.preflight(model, mask, total)?;
            }
        }
        Ok(markers)
    }

    fn project(
        &self,
        model: &NativeCausalLm,
        c: &[Shared; 3],
        fields: [&[usize]; 2],
        mask: usize,
        cache: Option<&marker_cache::Local>,
        observation: (Coordinates, impl FnOnce(&Table, [[usize; 2]; 3])),
    ) -> CausalLmResult<(Projected, Table, [[usize; 2]; 3])> {
        let w = self.wire.width;
        let mut table = Table::new(w, self.wire.features);
        let mut m = table.markers(c, fields, mask);
        let scoped = m.iter().flatten().any(|&i| i != 0);
        let feature_work = table.materialize_cached(model, mask, cache)?;
        // The first raw block is independent of the governor. Polar orientation can erase it.
        let served_observer = match observation {
            (Coordinates::Carrier, visit) => {
                visit(&table, m);
                None
            }
            (Coordinates::Served, visit) => Some(visit),
        };
        let support = self.wire.support.as_ref();
        let raw_support = support
            .filter(|s| s.uses_carrier())
            .map(|s| s.corrections(c, fields, &table, m));
        let lexical_probe = |base: &Self| -> CausalLmResult<_> {
            let mut lex = Table::new(w, base.wire.features);
            let keys = lex.markers(c, fields, mask);
            let work = lex.materialize_cached(model, mask, cache)?;
            Ok((base.projections(&lex, keys), keys, work))
        };
        let serving_base = self.transfer_base.as_deref().or(self.base.as_deref());
        let lexical = serving_base.map(lexical_probe).transpose()?;
        let mut anchor_corrections = None;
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
            if let Some(a) = &self.anchor_base {
                anchor_corrections = Some(a.projections(&table, m).0);
            }
            frame.scale_for_serving(&mut table)?;
            Some(lanes)
        } else {
            None
        };
        if let Some(visit) = served_observer {
            visit(&table, m);
        }
        let (increments, root_lanes) = self.projections(&table, m);
        let (scores, residual, lanes, lex_keys) =
            if let Some((base, ((lexical_scores, lexical_lanes), keys, lexical_feature_work))) =
                serving_base.zip(lexical)
            {
                let origin =
                    anchor_corrections.map_or(lexical_scores, |c| anchor::add(lexical_scores, c));
                let scores = std::array::from_fn(|i| {
                    if self.wire.set.is_some() && increments[i] == 0. {
                        origin[i]
                    } else {
                        origin[i] + increments[i]
                    }
                });
                (
                    scores,
                    Some(CausalLmSpanResidualDecision {
                        lexical_selector_id: base.id.clone(),
                        lexical_scores,
                        corrections: anchor_corrections
                            .map_or(increments, |c| anchor::add(c, increments)),
                        anchor_corrections,
                        learned_corrections: anchor_corrections.map(|_| increments),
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
        let governor_support =
            raw_support.or_else(|| support.map(|s| s.corrections(c, fields, &table, m)));
        Ok((
            Projected {
                candidate_ids: c.map(|x| x.id),
                scores,
                lanes,
                residual,
                feature_work,
                scoped,
                complete: lex_keys.iter().flatten().all(|&v| v != 0),
                governor_support,
            },
            table,
            m,
        ))
    }

    fn finish_projection(
        &self,
        projected: Projected,
        null_features: Option<(&Table, [[usize; 2]; 3])>,
        collect_null: Option<bool>,
    ) -> CausalLmResult<(CausalLmSpanKeyDecision, Option<scope_null::Observation>)> {
        let Projected {
            candidate_ids,
            scores,
            lanes,
            residual,
            feature_work,
            scoped,
            complete,
            governor_support,
        } = projected;
        let scores =
            governor_support.map_or(scores, |d| anchor::add(scores, d.map(|v| v[0] + v[1])));
        let required_gap = f64::from(f32::from_bits(self.wire.min_margin_bits));
        let mut admission = self
            .wire
            .admission
            .as_ref()
            .map(|g| g.decision(scores, lanes, required_gap, complete));
        let trained = self
            .wire
            .admission
            .as_ref()
            .and_then(|g| g.scope_null.as_ref());
        let mut null_observation = None;
        if let (Some(geometry), Some(gate), Some(res)) = (
            collect_null.or_else(|| trained.map(scope_null::Stored::geometry)),
            admission.as_mut(),
            residual.as_ref(),
        ) {
            let (table, m) = null_features.ok_or("missing contextual features for scope null")?;
            null_observation = scope_null::Observation::read(
                scores,
                required_gap,
                scoped,
                res,
                gate,
                table,
                m,
                geometry,
            );
            if let (Some(o), Some(fit)) = (&null_observation, trained) {
                fit.apply(o, scores, gate);
            }
        }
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
        // The ungated classifier scores missing predecessors as zero rows. A fitted rank gate
        // requires all lexical markers it was trained on, independently of the numeric margin.
        let drop = proposed.filter(|_| {
            (self.wire.admission.is_none() || complete)
                && !eligibility.as_ref().is_some_and(|e| e.vetoed)
        });
        Ok((
            CausalLmSpanKeyDecision {
                selector_id: self.id.clone(),
                candidate_ids,
                scores,
                best_gap,
                required_gap,
                complete_markers: complete,
                dropped_id: drop.map(|i| candidate_ids[i]),
                feature_work,
                residual,
                eligibility,
                admission,
                governor_support,
            },
            null_observation,
        ))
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
