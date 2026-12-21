//! A full-batch likelihood step on shared and optional signal-dependent suffix taps.
use super::super::super::margin::{capped_segment, norm, rounded_step, segment_search_radius};
use super::super::common_bank::role_step_distance;
use super::super::paired_step::validate_role_step_radius;
use super::super::source_plane::dot;
use super::super::suffix_modulation::StoredSuffixModulation;
use super::continuation::raw_score;
use super::*;
use crate::causal_lm::sum::Sum;
use st_tensor::classification::RivalCrossEntropy;
use std::collections::HashSet;
#[path = "bound_suffix_address_gradient.rs"]
mod address_gradient;
pub use address_gradient::{CausalLmSuffixAddressFit, CausalLmSuffixAddressStepReport};
#[path = "bound_suffix_ce_track.rs"]
mod ce_track;
#[path = "bound_suffix_competition.rs"]
mod competition;
#[path = "bound_suffix_credit.rs"]
mod credit;
#[path = "bound_suffix_key_swap.rs"]
mod key_swap;
pub use ce_track::{
    CausalLmSuffixCeFloor, CausalLmSuffixCeGate, CausalLmSuffixCeTrackStep,
    NativeCausalLmSuffixCeTrack,
};
#[path = "bound_suffix_mass_guard.rs"]
mod mass_guard;
#[path = "bound_suffix_mass_search.rs"]
mod mass_search;
pub use mass_search::{
    CausalLmSuffixMassSearch, CausalLmSuffixMassSearchReport, CausalLmSuffixMassVisit,
};
#[path = "bound_suffix_pair_bias.rs"]
mod pair_bias;
#[path = "bound_suffix_pair_margin.rs"]
mod pair_margin;
#[path = "bound_suffix_pair_preflight.rs"]
mod pair_preflight;
pub use pair_preflight::{CausalLmSuffixPairingControl, CausalLmSuffixPairingPreflight};
#[path = "bound_suffix_pair_rows.rs"]
mod pair_rows;
pub use key_swap::NativeCausalLmSuffixKeySwapPair;
pub use mass_guard::{
    CausalLmSuffixMassGuardReport, CausalLmSuffixMassMetric, CausalLmSuffixMassProbe,
};
pub use pair_bias::{CausalLmSuffixPairBiasReport, CausalLmSuffixPairBiasScore};
pub use pair_margin::{
    CausalLmSuffixPairMarginReport, CausalLmSuffixPairMarginScore, CausalLmSuffixPairReduction,
};

enum SuffixObjective {
    Ce(Option<RivalCrossEntropy>),
    Positions(Vec<String>),
    Address(CausalLmSuffixAddressFit),
    Margins(key_swap::PairSpec, pair_margin::MarginPlan),
    KeySwaps(
        key_swap::PairSpec,
        Option<CausalLmSuffixMassSearch>,
        Option<CausalLmSuffixCeFloor>,
    ),
}
#[path = "bound_suffix_position_pair.rs"]
mod position_pair;
use competition::CompetitionTotals;
pub use competition::{CausalLmSuffixCompetitionReport, CausalLmSuffixCompetitionScore};
pub use credit::{CausalLmSuffixPositionCredit, CausalLmSuffixViewCredit};
#[path = "bound_suffix_span_learning.rs"]
mod span_learning;
pub use position_pair::NativeCausalLmSuffixPositionPair;
pub use span_learning::{
    delegation, CausalLmSpanBacktrackReport, CausalLmSpanBacktrackUpdate, CausalLmSpanFit,
    CausalLmSpanLoss, CausalLmSpanRadiusTrial, CausalLmSpanStep, CausalLmSpanTrustObservation,
    CausalLmSpanUpdate,
};

#[derive(Debug, Serialize)]
pub struct CausalLmSuffixModulationReport {
    pub signal: CausalLmSuffixSignal,
    pub before_weights: [f32; 4],
    pub trial_weights: Option<[f32; 4]>,
    pub logp_gradient: [f64; 4],
}
#[derive(Debug, Serialize)]
pub struct CausalLmSuffixReadoutReport {
    pub schema: &'static str,
    pub parent_id: String,
    pub preparation_ids: Vec<String>,
    /// Physical prompt hashes, in left/right pair order. Absent for ordinary CE.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub position_pair_prompt_ids: Option<Vec<String>>,
    pub active_cases: usize,
    pub before_weights: [f32; 4],
    pub trial_weights: Option<[f32; 4]>,
    pub logp_gradient: [f64; 4],
    pub max_distance: f64,
    pub trial_distance: f64,
    pub before_nll: f64,
    pub trial_nll: Option<f64>,
    pub trial_id: Option<String>,
    pub deployed_id: String,
    pub status: CausalLmPairedRoleCommonStatus,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub modulation: Option<CausalLmSuffixModulationReport>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub competition: Option<CausalLmSuffixCompetitionReport>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub address_step: Option<CausalLmSuffixAddressStepReport>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub pair_bias: Option<CausalLmSuffixPairBiasReport>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub pair_margin: Option<CausalLmSuffixPairMarginReport>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub mass_guard: Option<CausalLmSuffixMassGuardReport>,
}
pub struct CausalLmSuffixReadoutUpdate {
    pub report: CausalLmSuffixReadoutReport,
    pub artifact: Option<NativeCausalLmBoundRoleArtifact>,
}
impl NativeCausalLmBoundRoleArtifact {
    pub fn with_suffix_readout(
        &self,
        mode: CausalLmSuffixReadoutMode,
        scope: CausalLmSourcePlaneScope,
    ) -> CausalLmResult<Self> {
        if self.payload.suffix_readout.is_some() {
            return Err("suffix readout already present".into());
        }
        let mut p = self.payload.clone();
        p.suffix_readout = Some(StoredSuffixReadout {
            mode,
            scope,
            tap_bits: [0; 4],
            modulation: None,
            occurrence_origin: None,
            value_spans: None,
            stop_phase: None,
            successor: None,
            successor_trust: None,
        });
        p.schema = p.schema().to_owned();
        Self::admit(p)
    }
    pub fn without_suffix_readout(&self) -> CausalLmResult<Self> {
        let mut p = self.payload.clone();
        p.suffix_readout.take().ok_or("missing suffix readout")?;
        p.schema = p.schema().to_owned();
        Self::admit(p)
    }
    pub fn suffix_readout_weights(&self) -> Option<[f32; 4]> {
        self.payload
            .suffix_readout
            .map(|r| r.tap_bits.map(f32::from_bits))
    }

    /// Distinguish repeated suffix tokens by their factual value cache. The
    /// current coefficients become a frozen origin, preserving existing logits.
    pub fn with_suffix_occurrence_contrast(&self) -> CausalLmResult<Self> {
        self.attach_suffix_occurrence(false)
    }

    /// Matched negative control. Reverse the assignment of cached rows within
    /// each repeated token when the two observed bound token IDs descend.
    /// The backbone, lexical terms, magnitude for a duplicate pair, and the
    /// zero-at-attachment guarantee are unchanged. No target or caller flag.
    pub fn with_suffix_occurrence_order_control(&self) -> CausalLmResult<Self> {
        self.attach_suffix_occurrence(true)
    }

    fn attach_suffix_occurrence(
        &self,
        reverse_on_descending_binding: bool,
    ) -> CausalLmResult<Self> {
        let mut p = self.payload.clone();
        p.suffix_readout
            .as_mut()
            .ok_or("missing suffix readout")?
            .enable_occurrence(reverse_on_descending_binding)?;
        p.schema = p.schema().to_owned();
        Self::admit(p)
    }
    /// Drop only the contextual correction; keep the current lexical weights.
    pub fn without_suffix_occurrence_contrast(&self) -> CausalLmResult<Self> {
        self.detach_suffix_correction(false)
    }
    /// Route two observed suffix values by comparing the cue embedding with two
    /// earlier declared key embeddings. The remaining two matching witness slots
    /// supply the learned differential gain, initially zero relative to this origin.
    pub fn with_suffix_key_value_readout(
        &self,
        key_offsets: [usize; 2],
        value_slots: [usize; 2],
        assignment: CausalLmSuffixKeyValueAssignment,
    ) -> CausalLmResult<Self> {
        self.with_suffix_key_value_readout_init(
            key_offsets,
            value_slots,
            assignment,
            CausalLmSuffixKeyValueInit::Keep,
        )
    }
    /// Retain selected lexical tap channels *before* freezing the key/value origin.
    /// This is a new artifact, not a rewrite of an existing addressed checkpoint.
    pub fn with_suffix_key_value_readout_init(
        &self,
        key_offsets: [usize; 2],
        value_slots: [usize; 2],
        assignment: CausalLmSuffixKeyValueAssignment,
        init: CausalLmSuffixKeyValueInit,
    ) -> CausalLmResult<Self> {
        let mut p = self.payload.clone();
        p.suffix_readout
            .as_mut()
            .ok_or("missing suffix readout")?
            .enable_key_value(key_offsets, value_slots, assignment, init)?;
        p.schema = p.schema().to_owned();
        Self::admit(p)
    }
    /// Use unique observed occurrences of the two bound prefix IDs, in header order.
    /// Missing or ambiguous declarations contribute no addressed displacement.
    pub fn with_observed_suffix_key_value_readout(
        &self,
        value_slots: [usize; 2],
        assignment: CausalLmSuffixKeyValueAssignment,
        init: CausalLmSuffixKeyValueInit,
    ) -> CausalLmResult<Self> {
        let mut p = self.payload.clone();
        p.suffix_readout
            .as_mut()
            .ok_or("missing suffix readout")?
            .enable_observed_keys(value_slots, assignment, init)?;
        p.schema = p.schema().to_owned();
        Self::admit(p)
    }
    /// Switch a trained positional address to observed bound keys without rebasing
    /// its differential gain. Idempotent on v19; rejects an unaddressed readout.
    pub fn with_observed_suffix_key_source(&self) -> CausalLmResult<Self> {
        let mut p = self.payload.clone();
        p.suffix_readout
            .as_mut()
            .ok_or("missing suffix readout")?
            .observe_existing_keys()?;
        p.schema = p.schema().to_owned();
        Self::admit(p)
    }
    /// Transfer the learned taps to two delimited source values. Only the
    /// generated prefix advances the cursor; the full output vocabulary stays open.
    pub fn with_suffix_value_spans(
        &self,
        start: usize,
        delimiter: usize,
        max_tokens: usize,
        follow: bool,
    ) -> CausalLmResult<Self> {
        let mut p = self.payload.clone();
        let prefix_keys = p
            .suffix_readout
            .and_then(|s| s.value_spans)
            .is_some_and(|s| s.prefix_keys);
        p.suffix_readout
            .as_mut()
            .ok_or("missing suffix readout")?
            .value_spans = Some(super::super::suffix_readout::ValueSpans {
            start,
            delimiter,
            max_tokens,
            follow,
            prefix_keys,
        });
        p.schema = p.schema().to_owned();
        Self::admit(p)
    }
    /// Add a neutral phase, or retain an existing phase of the same kind without resetting it.
    pub fn with_span_stop_phase(&self, mode: &str) -> CausalLmResult<Self> {
        let mut p = self.payload.clone();
        let slot = p.suffix_readout.as_mut().ok_or("missing suffix readout")?;
        let new = super::super::suffix_readout::StopPhase::zero(mode)?;
        if let Some(old) = slot.stop_phase {
            if old.name() != new.name() {
                return Err("remove the existing stop phase before changing its mode".into());
            }
        } else {
            slot.stop_phase = Some(new);
        }
        p.schema = p.schema().to_owned();
        Self::admit(p)
    }

    /// Enable bounded, full-vocabulary continuation evidence; a same-mode call retains fitted weights.
    pub fn with_span_successor(&self, mode: &str) -> CausalLmResult<Self> {
        let mut p = self.payload.clone();
        let slot = p.suffix_readout.as_mut().ok_or("missing suffix readout")?;
        let new = super::super::suffix_readout::Successor::zero(mode)?;
        if let Some(old) = slot.successor {
            if old.name() != new.name() {
                return Err("remove the source successor before changing mode".into());
            }
        } else {
            slot.successor = Some(new);
        }
        p.schema = p.schema().to_owned();
        Self::admit(p)
    }

    pub fn with_span_successor_trust(
        &self,
        feature: &str,
        marker: usize,
        anchors: [usize; 2],
    ) -> CausalLmResult<Self> {
        self.with_span_successor_trust_transfer(feature, marker, anchors, "sigmoid")
    }
    /// Opt-in gain law for a pinned direct-logit successor. A zero gain skips its
    /// write entirely. Changing a trained policy requires starting from the ungated head.
    pub fn with_span_successor_trust_transfer(
        &self,
        feature: &str,
        marker: usize,
        anchors: [usize; 2],
        transfer: &str,
    ) -> CausalLmResult<Self> {
        let mut p = self.payload.clone();
        let s = p.suffix_readout.as_mut().ok_or("missing successor")?;
        let new =
            super::super::suffix_readout::SourceTrust::new(feature, transfer, marker, anchors)?;
        if let Some(old) = s.successor_trust {
            if !old.same_policy(new) {
                return Err("remove source trust before changing its policy".into());
            }
        } else {
            s.successor_trust = Some(new);
        }
        p.schema = p.schema().to_owned();
        Self::admit(p)
    }
    pub fn without_span_successor_trust(&self) -> CausalLmResult<Self> {
        let mut p = self.payload.clone();
        p.suffix_readout
            .as_mut()
            .and_then(|s| s.successor_trust.take())
            .ok_or("missing source trust")?;
        p.schema = p.schema().to_owned();
        Self::admit(p)
    }
    pub fn span_successor_trust_policy(
        &self,
    ) -> Option<(&'static str, &'static str, usize, [usize; 2])> {
        self.payload
            .suffix_readout?
            .successor_trust
            .map(|g| g.policy())
    }
    pub fn span_successor_trust_weights(&self) -> Option<[f32; 2]> {
        self.payload
            .suffix_readout?
            .successor_trust
            .map(|g| g.weights())
    }

    pub fn without_span_successor(&self) -> CausalLmResult<Self> {
        let mut p = self.payload.clone();
        p.suffix_readout
            .as_mut()
            .and_then(|s| s.successor.take())
            .ok_or("missing span successor")?;
        p.schema = p.schema().to_owned();
        Self::admit(p)
    }

    pub fn span_successor(&self) -> Option<(&'static str, f32)> {
        self.payload
            .suffix_readout?
            .successor
            .map(|s| (s.name(), s.weight()))
    }

    pub fn without_span_stop_phase(&self) -> CausalLmResult<Self> {
        let mut p = self.payload.clone();
        p.suffix_readout
            .as_mut()
            .and_then(|s| s.stop_phase.take())
            .ok_or("missing span stop phase")?;
        p.schema = p.schema().to_owned();
        Self::admit(p)
    }

    pub fn span_stop_phase(&self) -> Option<(&'static str, [f32; 2])> {
        self.payload
            .suffix_readout?
            .stop_phase
            .map(|p| (p.name(), p.weights()))
    }

    pub fn without_suffix_value_spans(&self) -> CausalLmResult<Self> {
        let mut p = self.payload.clone();
        p.suffix_readout
            .as_mut()
            .and_then(|s| s.value_spans.take())
            .ok_or("missing suffix value spans")?;
        p.schema = p.schema().to_owned();
        Self::admit(p)
    }

    /// Retain registered cue positions, binding, runtime and learned weights.
    /// Opt in to cue anchors obtained strictly from the two actual prefix keys.
    pub fn with_span_prefix_keys(&self, enabled: bool) -> CausalLmResult<Self> {
        let mut p = self.payload.clone();
        p.suffix_readout
            .as_mut()
            .and_then(|s| s.value_spans.as_mut())
            .ok_or("prefix-key routing requires a span readout")?
            .prefix_keys = enabled;
        p.schema = p.schema().to_owned();
        Self::admit(p)
    }
    /// Disable addressing but keep the trained lexical and modulation weights.
    pub fn without_suffix_key_value_readout(&self) -> CausalLmResult<Self> {
        self.detach_suffix_correction(true)
    }
    fn detach_suffix_correction(&self, key_value: bool) -> CausalLmResult<Self> {
        let mut p = self.payload.clone();
        let origin = p
            .suffix_readout
            .as_mut()
            .and_then(|s| s.occurrence_origin.take())
            .ok_or("missing suffix correction")?;
        if origin.key_value.is_some() != key_value {
            return Err("suffix correction kind mismatch".into());
        }
        p.schema = p.schema().to_owned();
        Self::admit(p)
    }

    /// Add four zero-initialized weights. The chosen scalar is read from the prompt,
    /// never supplied by the inference caller. Existing shared taps are preserved.
    pub fn with_suffix_modulation(&self, signal: CausalLmSuffixSignal) -> CausalLmResult<Self> {
        let mut p = self.payload.clone();
        let slot = p.suffix_readout.as_mut().ok_or("missing suffix readout")?;
        if slot.occurrence_origin.is_some() {
            return Err("remove occurrence contrast before changing modulation".into());
        }
        if slot.modulation.is_some() {
            return Err("suffix modulation already present".into());
        }
        slot.modulation = Some(StoredSuffixModulation {
            signal,
            weight_bits: [0; 4],
        });
        p.schema = p.schema().to_owned();
        Self::admit(p)
    }
    /// Remove only the signal-dependent weights, retaining the shared taps.
    pub fn without_suffix_modulation(&self) -> CausalLmResult<Self> {
        let mut p = self.payload.clone();
        if p.suffix_readout
            .is_some_and(|s| s.occurrence_origin.is_some())
        {
            return Err("remove occurrence contrast before changing modulation".into());
        }
        p.suffix_readout
            .as_mut()
            .and_then(|s| s.modulation.take())
            .ok_or("missing suffix modulation")?;
        p.schema = p.schema().to_owned();
        Self::admit(p)
    }
    pub fn suffix_modulation_weights(&self) -> Option<[f32; 4]> {
        self.payload
            .suffix_readout?
            .modulation
            .map(|m| m.weight_bits.map(f32::from_bits))
    }

    /// One bounded proposal in tap space. Inactive rows still count in the mean.
    /// Deploy only after reevaluating the actual f32 candidate on every case.
    pub fn propose_suffix_readout_step(
        &self,
        cases: &[&NativeCausalLmPreparedBoundRoleContinuation],
        max_distance: f64,
    ) -> CausalLmResult<CausalLmSuffixReadoutUpdate> {
        self.propose_suffix_readout_step_with_competition(cases, max_distance, None)
    }

    /// The rival recipe affects supervised gradients and acceptance only. A
    /// returned candidate must improve both full CE and the reselected objective.
    pub fn propose_suffix_readout_step_with_competition(
        &self,
        cases: &[&NativeCausalLmPreparedBoundRoleContinuation],
        max_distance: f64,
        recipe: Option<RivalCrossEntropy>,
    ) -> CausalLmResult<CausalLmSuffixReadoutUpdate> {
        self.suffix_step_inner(cases, max_distance, SuffixObjective::Ce(recipe))
    }

    /// Train the normal two-key readout with explicit control over the
    /// witness-difference and complementary gradient channels. The unrestricted
    /// CE gradient remains in the report; inference and artifact schema do not change.
    pub fn propose_suffix_address_step(
        &self,
        cases: &[&NativeCausalLmPreparedBoundRoleContinuation],
        max_distance: f64,
        fit: CausalLmSuffixAddressFit,
    ) -> CausalLmResult<CausalLmSuffixReadoutUpdate> {
        self.suffix_step_inner(cases, max_distance, SuffixObjective::Address(fit))
    }

    /// Equal-weight CE over each physical example's two position layouts. An
    /// identical control is legal inside a pair, never as a repeated example.
    pub fn propose_suffix_position_pair_step(
        &self,
        pairs: &[&NativeCausalLmSuffixPositionPair],
        max_distance: f64,
    ) -> CausalLmResult<CausalLmSuffixReadoutUpdate> {
        if !(1..=NativeCausalLmSuffixPositionPair::MAX_PAIRS).contains(&pairs.len()) {
            return Err("invalid suffix position pair count".into());
        }
        let mut seen = HashSet::new();
        let mut cases = Vec::with_capacity(2 * pairs.len());
        let mut ids = Vec::with_capacity(pairs.len());
        for pair in pairs {
            if !seen.insert(pair.prompt_id()) {
                return Err("repeated physical prompt in position pair batch".into());
            }
            ids.push(pair.prompt_id().to_owned());
            cases.extend(pair.cases.iter());
        }
        self.suffix_step_inner(&cases, max_distance, SuffixObjective::Positions(ids))
    }

    fn admit_suffix_work(&self, count: usize) -> CausalLmResult<()> {
        if !(1..=Self::MAX_SOURCE_RADIUS_CASES).contains(&count)
            || self
                .payload
                .runtime
                .vocabulary
                .checked_mul(count)
                .is_none_or(|n| n > 1 << 22)
        {
            return Err("suffix readout case or vocabulary budget exceeded".into());
        }
        Ok(())
    }

    fn single_target_slot(&self) -> CausalLmResult<StoredSuffixReadout> {
        let slot = self
            .payload
            .suffix_readout
            .ok_or("missing suffix readout")?;
        if slot.value_spans.is_some() {
            return Err("single-target suffix fitting cannot optimize span trajectories; fit legacy taps before transfer".into());
        }
        Ok(slot)
    }

    fn suffix_step_inner(
        &self,
        cases: &[&NativeCausalLmPreparedBoundRoleContinuation],
        max_distance: f64,
        objective: SuffixObjective,
    ) -> CausalLmResult<CausalLmSuffixReadoutUpdate> {
        validate_role_step_radius(max_distance)?;
        let policy = match &objective {
            SuffixObjective::KeySwaps(_, policy, _) => *policy,
            _ => None,
        };
        let guarded = policy.is_some();
        let search = policy.filter(|p| *p != CausalLmSuffixMassSearch::Fixed);
        let (recipe, pair_ids, address_fit, bias_spec, track, margin) = match objective {
            SuffixObjective::Ce(recipe) => (recipe, None, None, None, None, None),
            SuffixObjective::Positions(ids) => (None, Some(ids), None, None, None, None),
            SuffixObjective::Address(fit) => (None, None, Some(fit), None, None, None),
            SuffixObjective::KeySwaps(spec, _, track) => {
                (None, None, None, Some(spec), track, None)
            }
            SuffixObjective::Margins(spec, plan) => {
                (None, None, None, Some(spec), None, Some(plan))
            }
        };
        if let Some(r) = recipe {
            r.validate(self.payload.runtime.vocabulary)?;
        }
        let slot = self.single_target_slot()?;
        self.admit_suffix_work(cases.len())?;
        if pair_ids.is_none() {
            self.require_distinct_observations(cases)?;
        }
        let slots = address_fit.map(|_| slot.address_witnesses()).transpose()?;
        for c in cases {
            let (v, _, t) = c.point(1)?;
            if c.target_count() != 1 || t.foil_id.is_some() {
                return Err("suffix readout needs distinct single targets without foils".into());
            }
            self.validate_origin(v)?;
            if slots.is_some() || bias_spec.is_some() {
                slot.check_address_wire(v)?;
            }
        }
        let mut loss = Sum::default();
        let mut pressures = recipe.map(CompetitionTotals::new);
        let mut grads: [Sum; 4] = std::array::from_fn(|_| Sum::default());
        let mut mod_grads: [Sum; 4] = std::array::from_fn(|_| Sum::default());
        let mut paired = bias_spec.as_ref().map(pair_rows::PairRows::new);
        let mut mass = bias_spec
            .as_ref()
            .filter(|_| guarded)
            .map(mass_guard::MassRows::new);
        let mut active_cases = 0;
        for c in cases {
            let view = credit::pullback_at(
                self,
                c,
                slot,
                1,
                pressures.as_mut(),
                paired.as_mut(),
                mass.as_mut(),
            )?;
            loss.add(view.nll);
            if view.active {
                active_cases += 1;
                for (i, g) in view.logp_gradient.into_iter().enumerate() {
                    grads[i].add(g);
                    if let Some(m) = view.modulation_logp_gradient {
                        mod_grads[i].add(m[i]);
                    }
                }
            }
        }
        let n = cases.len() as u64;
        let grad = grads.map(|s| s.mean(n));
        let mod_grad = mod_grads.map(|s| s.mean(n));
        let before = slot.tap_bits.map(f32::from_bits);
        let mut point = before.to_vec();
        let mut direction = grad.to_vec();
        let modulation = slot.modulation.map(|m| {
            let weights = m.weight_bits.map(f32::from_bits);
            point.extend(weights);
            direction.extend(mod_grad);
            CausalLmSuffixModulationReport {
                signal: m.signal,
                before_weights: weights,
                trial_weights: None,
                logp_gradient: mod_grad,
            }
        });
        let address_step = address_fit
            .zip(slots)
            .map(|(fit, slots)| CausalLmSuffixAddressStepReport::new(fit, slots, &direction))
            .transpose()?;
        if let Some(h) = &address_step {
            direction.clone_from(&h.direction);
        }
        let before_nll = loss.mean(n);
        let mut pair_bias = None;
        let mut pair_margin = None;
        if let Some((rows, spec)) = paired.zip(bias_spec.as_ref()) {
            let mut combine = |g: [f64; 8]| {
                let auxiliary = g[..direction.len()].to_vec();
                for (d, &p) in direction.iter_mut().zip(&auxiliary) {
                    *d -= spec.strength * p;
                }
                (auxiliary, direction.clone())
            };
            if let Some(plan) = &margin {
                let (before, g) = rows.finish_margin(before_nll, plan)?;
                let (loss_gradient, direction) = combine(g);
                pair_margin = Some(CausalLmSuffixPairMarginReport {
                    reduction: plan.reduction,
                    strength: spec.strength,
                    right_order: spec.order.clone(),
                    value_ids: spec.values.clone(),
                    row_targets: plan.targets.clone(),
                    loss_gradient,
                    direction,
                    before,
                    trial: None,
                });
            } else {
                let (before, g) = rows.finish_bias(before_nll)?;
                let (penalty_gradient, direction) = combine(g);
                pair_bias = Some(CausalLmSuffixPairBiasReport {
                    strength: spec.strength,
                    right_order: spec.order.clone(),
                    value_ids: spec.values.clone(),
                    penalty_gradient,
                    direction,
                    before,
                    trial: None,
                });
            }
        }
        let slope = norm(direction.iter().copied());
        if !before_nll.is_finite() || !slope.is_finite() || direction.iter().any(|x| !x.is_finite())
        {
            return Err("nonfinite suffix readout objective".into());
        }
        let mut report = CausalLmSuffixReadoutReport {
            competition: recipe
                .zip(pressures.map(CompetitionTotals::finish).transpose()?)
                .map(|(recipe, before)| CausalLmSuffixCompetitionReport {
                    recipe,
                    before,
                    trial: None,
                }),
            mass_guard: None,
            schema: if pair_margin
                .as_ref()
                .is_some_and(|r| r.reduction == CausalLmSuffixPairReduction::WorstExcess)
            {
                "spiraltorch.suffix_readout_step.v12"
            } else if pair_margin.as_ref().is_some_and(|r| {
                matches!(
                    r.reduction,
                    CausalLmSuffixPairReduction::FixedLeft
                        | CausalLmSuffixPairReduction::FixedRight
                )
            }) {
                "spiraltorch.suffix_readout_step.v11"
            } else if pair_margin.is_some() {
                "spiraltorch.suffix_readout_step.v10"
            } else if track.is_some() {
                "spiraltorch.suffix_readout_step.v9"
            } else if search.is_some() {
                "spiraltorch.suffix_readout_step.v8"
            } else if guarded {
                "spiraltorch.suffix_readout_step.v7"
            } else if pair_bias.is_some() {
                "spiraltorch.suffix_readout_step.v6"
            } else if address_step.is_some() {
                "spiraltorch.suffix_readout_step.v5"
            } else if pair_ids.is_some() {
                "spiraltorch.suffix_readout_step.v4"
            } else if recipe.is_some() {
                "spiraltorch.suffix_readout_step.v3"
            } else if modulation.is_some() {
                "spiraltorch.suffix_readout_step.v2"
            } else {
                "spiraltorch.suffix_readout_step.v1"
            },
            modulation,
            parent_id: self.id.clone(),
            address_step,
            pair_bias,
            pair_margin,
            position_pair_prompt_ids: pair_ids,
            preparation_ids: cases
                .iter()
                .map(|c| c.preparation_id().to_owned())
                .collect(),
            active_cases,
            before_weights: before,
            trial_weights: None,
            logp_gradient: grad,
            max_distance,
            trial_distance: 0.,
            before_nll,
            trial_nll: None,
            trial_id: None,
            deployed_id: self.id.clone(),
            status: CausalLmPairedRoleCommonStatus::NoActiveGradient,
        };
        if let Some(mass) = mass {
            return self.mass_frontier(
                cases,
                slot,
                &point,
                bias_spec.as_ref().ok_or("missing guard pairs")?,
                mass,
                search,
                track,
                report,
            );
        }
        let mut artifact = None;
        if slope > 0. {
            let distance_cap = match address_fit {
                Some(fit) if fit != CausalLmSuffixAddressFit::Joint => {
                    address_gradient::box_distance(&point, &direction, slope, max_distance)
                }
                _ => max_distance,
            };
            let mut step = rounded_step(&point, &direction, slope, distance_cap, max_distance);
            for x in &mut step {
                *x = x.clamp(-StoredSuffixReadout::LIMIT, StoredSuffixReadout::LIMIT);
            }
            let after = std::array::from_fn(|i| step[i]);
            let mod_after = slot.modulation.map(|mut m| {
                let weights = std::array::from_fn(|i| step[i + 4]);
                if let Some(ref mut report) = report.modulation {
                    report.trial_weights = Some(weights);
                }
                m.weight_bits = weights.map(f32::to_bits);
                m
            });
            let distance = role_step_distance(&point, &step);
            let preserves_channel = report
                .address_step
                .as_mut()
                .is_none_or(|h| h.measure(&point, &step));
            report.trial_distance = distance;
            report.trial_weights = Some(after);
            if distance == 0. {
                report.status = CausalLmPairedRoleCommonStatus::RoundedToOrigin;
            } else if !preserves_channel {
                report.status = CausalLmPairedRoleCommonStatus::DirectionUnresolved;
            } else {
                if distance > max_distance {
                    return Err("rounded suffix step exceeds radius".into());
                }
                let mut p = self.payload.clone();
                p.suffix_readout = Some(StoredSuffixReadout {
                    tap_bits: after.map(f32::to_bits),
                    modulation: mod_after,
                    ..slot
                });
                let trial = Self::admit(p)?;
                let mut sum = Sum::default();
                let mut trial_pressures = recipe.map(CompetitionTotals::new);
                let mut trial_pairs = bias_spec.as_ref().map(pair_rows::PairRows::new);
                for c in cases {
                    let z = c.decision_logit_tensor(&trial, 1, None)?;
                    let target = c.point(1)?.2.token_id;
                    let nll = raw_score(z.data(), target).nll;
                    sum.add(nll);
                    if let Some(lane) = &mut trial_pairs {
                        lane.candidate(z.data())?;
                    }
                    if let Some(lane) = &mut trial_pressures {
                        lane.observe(z.data(), target, nll, None)?;
                    }
                }
                let loss = sum.mean(n);
                if !loss.is_finite() {
                    return Err("nonfinite suffix readout candidate".into());
                }
                report.trial_nll = Some(loss);
                report.trial_id = Some(trial.id.clone());
                let (before_obj, trial_obj) =
                    if let Some((r, lane)) = report.competition.as_mut().zip(trial_pressures) {
                        let score = lane.finish()?;
                        let values = (r.before.mean_objective_nll, score.mean_objective_nll);
                        r.trial = Some(score);
                        values
                    } else if let Some(lane) = trial_pairs {
                        if let Some((r, plan)) = report.pair_margin.as_mut().zip(margin.as_ref()) {
                            let (score, _) = lane.finish_margin(loss, plan)?;
                            let values = (r.before.objective, score.objective);
                            r.trial = Some(score);
                            values
                        } else {
                            let r = report
                                .pair_bias
                                .as_mut()
                                .ok_or("missing paired training report")?;
                            let (score, _) = lane.finish_bias(loss)?;
                            let values = (r.before.objective, score.objective);
                            r.trial = Some(score);
                            values
                        }
                    } else {
                        (before_nll, loss)
                    };
                report.status = competition::decide([before_nll, before_obj], [loss, trial_obj]);
                if report.status == CausalLmPairedRoleCommonStatus::Accepted {
                    report.deployed_id = trial.id.clone();
                    artifact = Some(trial);
                }
            }
        }
        Ok(CausalLmSuffixReadoutUpdate { report, artifact })
    }
}
