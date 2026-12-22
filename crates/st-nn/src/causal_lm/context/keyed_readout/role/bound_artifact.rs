//! Durable inference parameters for compatible prepared bound-role readouts.
use super::bound_role_companion::{CompanionLink, LinkedColumns};
use super::bound_role_content::{add_content_to_mix, StoredContentContrast};
use super::bound_role_rotation::{Frame, Mode, StoredRotation};
use super::bound_role_scoped_projection::{
    BoundRoleMix, BoundRoleProjectionScratch, LiveRotation, ObservedContent,
};
use super::source_plane::StoredSourcePlane;
use super::suffix_readout::StoredSuffixReadout;
use super::*;
use crate::causal_lm::readout_policy::ForwardReadoutPack;
use serde::Deserialize;
use sha2::{Digest, Sha256};

#[path = "bound_role_matched.rs"]
mod matched;
#[path = "bound_role_release_learning.rs"]
mod release_learning;
pub use matched::{
    CausalLmBoundRoleMatchReport, CausalLmBoundRoleMatchScore, CausalLmBoundRoleMatchUpdate,
    NativeCausalLmPreparedBoundRoleMatch,
};
pub use release_learning::{
    CausalLmBoundRoleReleaseObservation, CausalLmBoundRoleReleasePlan,
    CausalLmBoundRoleReleaseReport, CausalLmBoundRoleReleaseUpdate,
};

const SCHEMA: &str = "spiraltorch.bound_role_artifact.v1";
const CONTENT_SCHEMA: &str = "spiraltorch.bound_role_artifact.v2";
const SCOPED_CONTENT_SCHEMA: &str = "spiraltorch.bound_role_artifact.v3";
const PREFIX_CONTENT_SCHEMA: &str = "spiraltorch.bound_role_artifact.v4";
const COMPANION_SCHEMA: &str = "spiraltorch.bound_role_artifact.v5";
const ROTATION_SCHEMA: &str = "spiraltorch.bound_role_artifact.v6";
const CARRIER_SCHEMA: &str = "spiraltorch.bound_role_artifact.v7";
const LANDMARK_SCHEMA: &str = "spiraltorch.bound_role_artifact.v8";
const CENTERED_DECISION_SCHEMA: &str = "spiraltorch.bound_role_artifact.v9";
const SOURCE_PLANE_SCHEMA: &str = "spiraltorch.bound_role_artifact.v10";
const RESIDUAL_SOURCE_PLANE_SCHEMA: &str = "spiraltorch.bound_role_artifact.v11";
const CUE_SCOPED_SOURCE_PLANE_SCHEMA: &str = "spiraltorch.bound_role_artifact.v12";
const TAIL_SCOPED_SOURCE_PLANE_SCHEMA: &str = "spiraltorch.bound_role_artifact.v13";
const SUFFIX_READOUT_SCHEMA: &str = "spiraltorch.bound_role_artifact.v14";
const MODULATED_SUFFIX_SCHEMA: &str = "spiraltorch.bound_role_artifact.v15";
const OCCURRENCE_SUFFIX_SCHEMA: &str = "spiraltorch.bound_role_artifact.v16";
const PERMUTED_OCCURRENCE_SCHEMA: &str = "spiraltorch.bound_role_artifact.v17";
const KEY_VALUE_SUFFIX_SCHEMA: &str = "spiraltorch.bound_role_artifact.v18";
const OBSERVED_KEY_SUFFIX_SCHEMA: &str = "spiraltorch.bound_role_artifact.v19";
const OBSERVED_SPAN_SCHEMA: &str = "spiraltorch.bound_role_artifact.v20";
const PREFIX_KEY_SPAN_SCHEMA: &str = "spiraltorch.bound_role_artifact.v21";
#[path = "bound_span_query.rs"]
mod span_query;
pub use span_query::{
    CausalLmSpanCommandAxisReport, CausalLmSpanCommandAxisUpdate, CausalLmSpanCommandFitAnswer,
    CausalLmSpanCommandFitReport, CausalLmSpanCommandFitUpdate, CausalLmSpanCommandRiskAnswer,
    CausalLmSpanCommandRiskReport, CausalLmSpanCommandRiskUpdate, CausalLmSpanDecisionMarginReport,
    CausalLmSpanEligibilityDecision, CausalLmSpanEligibilityReport,
    CausalLmSpanInventoryObservation, CausalLmSpanInventoryPolicy, CausalLmSpanKeyDecision,
    CausalLmSpanKeyFitPlan, CausalLmSpanKeyFitReport, CausalLmSpanKeyResidualPlan,
    CausalLmSpanMarkerCacheReport, CausalLmSpanMarkerWork, CausalLmSpanNullResidualReport,
    CausalLmSpanPolarFrameReport, CausalLmSpanQueryObservation, CausalLmSpanQueryPolicy,
    CausalLmSpanRankAdmissionDecision, CausalLmSpanRankAdmissionReport,
    CausalLmSpanResidualDecision, CausalLmSpanRivalPlan, CausalLmSpanRivalReport,
    CausalLmSpanRivalRow, NativeCausalLmPreparedPolarityQuery, NativeCausalLmSpanCommandFit,
    NativeCausalLmSpanCommandRiskFit, NativeCausalLmSpanFieldReader, NativeCausalLmSpanInventory,
    NativeCausalLmSpanKeySelector, NativeCausalLmSpanQueryGenerator,
    NativeCausalLmSpanTapDeployment,
};
#[path = "bound_suffix_readout_learning.rs"]
mod suffix_learning;
pub use suffix_learning::{
    delegation, CausalLmSpanBacktrackReport, CausalLmSpanBacktrackUpdate, CausalLmSpanFit,
    CausalLmSpanLoss, CausalLmSpanRadiusTrial, CausalLmSpanStep, CausalLmSpanTrustObservation,
    CausalLmSpanUpdate, CausalLmSuffixAddressFit, CausalLmSuffixAddressStepReport,
    CausalLmSuffixCeFloor, CausalLmSuffixCeGate, CausalLmSuffixCeTrackStep,
    CausalLmSuffixCompetitionReport, CausalLmSuffixCompetitionScore, CausalLmSuffixMassGuardReport,
    CausalLmSuffixMassMetric, CausalLmSuffixMassProbe, CausalLmSuffixMassSearch,
    CausalLmSuffixMassSearchReport, CausalLmSuffixMassVisit, CausalLmSuffixModulationReport,
    CausalLmSuffixPairBiasReport, CausalLmSuffixPairBiasScore, CausalLmSuffixPairMarginReport,
    CausalLmSuffixPairMarginScore, CausalLmSuffixPairReduction, CausalLmSuffixPairingControl,
    CausalLmSuffixPairingPreflight, CausalLmSuffixPositionCredit, CausalLmSuffixReadoutReport,
    CausalLmSuffixReadoutUpdate, CausalLmSuffixViewCredit, NativeCausalLmSuffixCeTrack,
    NativeCausalLmSuffixKeySwapPair, NativeCausalLmSuffixPositionPair,
};
#[path = "bound_crossed_first.rs"]
mod crossed_first;
#[path = "bound_source_plane_learning.rs"]
mod source_learning;
pub use crossed_first::{
    CausalLmCrossedFirstReport, CausalLmCrossedFirstScore, CausalLmCrossedFirstUpdate,
};
pub use source_learning::{
    CausalLmCrossedPlaneFit, CausalLmCrossedPlaneReport, CausalLmCrossedPlaneScore,
    CausalLmCrossedPlaneUpdate, CausalLmSourcePlaneObjective, CausalLmSourcePlaneReport,
    CausalLmSourcePlaneScore, CausalLmSourcePlaneUpdate, CausalLmSourceRadiusCohortReport,
    CausalLmSourceRadiusCohortUpdate, CausalLmSourceRadiusMember, CausalLmSourceRadiusReport,
    CausalLmSourceRadiusUpdate,
};
#[path = "bound_centered_decision.rs"]
mod centered_decision;
#[path = "bound_loss_guard.rs"]
mod loss_guard;
use super::decision_landmarks::StoredLandmarks;
pub use centered_decision::{
    CausalLmCenteredPairReport, CausalLmCenteredPairScore, CausalLmCenteredPairUpdate,
};
#[path = "bound_decision_learning.rs"]
mod decision_learning;
#[path = "bound_rival_transition.rs"]
mod rival_transition;
pub use decision_learning::{
    CausalLmDecisionLandmarkReport, CausalLmDecisionLandmarkScore, CausalLmDecisionLandmarkUpdate,
};
pub use rival_transition::CausalLmDecisionRivalTransition;

#[derive(Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub(super) enum CachedRolePack {
    Panels,
    Transpose,
}

impl CachedRolePack {
    pub(super) fn of(m: &NativeCausalLm, captured: bool) -> Option<Self> {
        m.keyed_cached_pack(captured).map(|p| match p {
            ForwardReadoutPack::Panels(_) => Self::Panels,
            ForwardReadoutPack::Transpose(_) => Self::Transpose,
        })
    }
}

#[path = "bound_role_content_precision.rs"]
mod content_precision;
#[path = "bound_role_continuation.rs"]
mod continuation;
#[path = "bound_doublet_step.rs"]
mod doublet;
#[path = "bound_role_endpoint.rs"]
mod endpoint;
#[path = "bound_role_gradient_trials.rs"]
mod gradient_trials;
pub use content_precision::{
    CausalLmBoundRoleContentPrecision, CausalLmBoundRoleContentPrecisionArm,
};
pub use gradient_trials::CausalLmBoundRoleGradientTrials;
#[path = "bound_successor_credit.rs"]
mod successor_credit;
#[path = "bound_witness_credit.rs"]
mod witness_credit;
pub use successor_credit::{
    CausalLmSuccessorCreditChoice, CausalLmSuccessorCreditPolicy, CausalLmSuccessorCreditReport,
    CausalLmSuccessorCreditScore, CausalLmSuccessorCreditUpdate,
};
pub use witness_credit::{
    CausalLmCreditWitness, CausalLmCreditWitnessComparison, CausalLmCreditWitnessScore,
    CausalLmWitnessCreditReport, CausalLmWitnessCreditUpdate,
};
#[path = "bound_role_continuation_nll.rs"]
mod continuation_nll;
pub use continuation_nll::{
    CausalLmBoundRoleNllAlternatives, CausalLmBoundRoleNllCase, CausalLmBoundRoleNllCheck,
    CausalLmBoundRoleNllPlan, CausalLmBoundRoleNllReport, CausalLmBoundRoleNllUpdate,
};
#[path = "bound_role_release_bank.rs"]
mod release_bank;
pub use continuation::{
    CausalLmBoundRoleContinuationFoil, CausalLmBoundRoleContinuationPlan,
    CausalLmBoundRoleContinuationReport, CausalLmBoundRoleContinuationStep,
    CausalLmBoundRoleContinuationTarget, CausalLmBoundRoleDecisionGradient,
    CausalLmBoundRoleGradientComponents, NativeCausalLmPreparedBoundRoleContinuation,
};
#[path = "bound_role_release_calibration.rs"]
mod release_calibration;
pub use release_bank::{
    CausalLmBoundRoleReleaseBankCase, CausalLmBoundRoleReleaseBankCaseReport,
    CausalLmBoundRoleReleaseBankObservation, CausalLmBoundRoleReleaseBankPlan,
    CausalLmBoundRoleReleaseBankReport, CausalLmBoundRoleReleaseBankUpdate,
    NativeCausalLmPreparedBoundRoleReleaseBank,
};
pub use release_calibration::{
    CausalLmBoundRoleReleaseCalibrationReport, CausalLmBoundRoleReleaseCalibrationStatus,
};

#[derive(Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Runtime {
    base_model_identity: String,
    geometry_artifact_id: String,
    lora_artifact_id: Option<String>,
    slot: (usize, usize),
    width: usize,
    vocabulary: usize,
    context: usize,
    readout_accumulator: CausalLmReadoutAccumulator,
    forward_storage: String,
    use_existing_pack: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pack_kind: Option<CachedRolePack>,
    host_attention_exp: String,
    host_gelu_tanh: String,
}

impl Runtime {
    // A v1 writer could record a warm training cache without its layout. Only
    // f64 forward is independent of both possible layouts. Keep the wire
    // fields unchanged so the pinned artifact and its checkpoints stay valid.
    fn legacy_f64_pack(&self) -> bool {
        self.use_existing_pack
            && self.pack_kind.is_none()
            && self.readout_accumulator.forward_precision() == CausalLmHeadPrecision::F64
    }

    fn admits_pack(&self, storage: CausalLmForwardStorage) -> bool {
        match (self.use_existing_pack, self.pack_kind) {
            (false, None) => true,
            (true, _) if storage == CausalLmForwardStorage::OriginalPacked => false,
            (true, None) => self.legacy_f64_pack(),
            (true, Some(kind)) => {
                self.readout_accumulator.forward_precision() == CausalLmHeadPrecision::F32
                    && (kind == CachedRolePack::Panels
                        || storage == CausalLmForwardStorage::PreferCachedTranspose)
            }
            _ => false,
        }
    }

    fn matches_current(&self, mut current: Self) -> bool {
        if self.legacy_f64_pack() {
            current.use_existing_pack = true;
        }
        *self == current
    }

    fn of(r: &NativeCausalLmKeyedReadout) -> CausalLmResult<Self> {
        Self::for_model(&r.model, r.slot, r.use_existing_pack)
    }

    fn for_model(m: &NativeCausalLm, slot: (usize, usize), packed: bool) -> CausalLmResult<Self> {
        let pack_kind = CachedRolePack::of(m, packed);
        Ok(Self {
            base_model_identity: m.base_model_identity().to_owned(),
            geometry_artifact_id: m
                .geometry_artifact_id()
                .ok_or("missing keyed geometry")?
                .to_owned(),
            lora_artifact_id: m.lora_artifact_id().map(str::to_owned),
            slot,
            width: m.config.width,
            vocabulary: m.config.vocabulary,
            context: m.config.positions,
            readout_accumulator: m.readout_accumulator,
            forward_storage: m.forward_storage.as_str().to_owned(),
            use_existing_pack: pack_kind.is_some(),
            pack_kind,
            host_attention_exp: m.host_attention_exp().to_owned(),
            host_gelu_tanh: m.host_gelu_tanh().to_owned(),
        })
    }
}

#[derive(Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Payload {
    schema: String,
    runtime: Runtime,
    binding: CausalLmRoleBinding,
    routes: Vec<CausalLmTokenCueRoute>,
    site: CausalLmRoleSite,
    gain_bits: u32,
    shared_bits: Vec<u32>,
    role_bits: Vec<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    content_contrast: Option<StoredContentContrast>,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    observed_content_only: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    observed_content_prefix_steps: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    companion_link: Option<CompanionLink>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    prefix_rotation: Option<StoredRotation>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    decision_landmarks: Option<StoredLandmarks>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    source_plane: Option<StoredSourcePlane>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    suffix_readout: Option<StoredSuffixReadout>,
}

impl Payload {
    fn schema(&self) -> &'static str {
        if let Some(slot) = self.suffix_readout {
            if let Some(g) = slot.successor_trust {
                return if g.extended() {
                    "spiraltorch.bound_role_artifact.v25"
                } else {
                    "spiraltorch.bound_role_artifact.v24"
                };
            }
            if slot.successor.is_some() {
                return "spiraltorch.bound_role_artifact.v23";
            }
            if slot.stop_phase.is_some() {
                return "spiraltorch.bound_role_artifact.v22";
            }
            if slot.value_spans.is_some_and(|p| p.prefix_keys) {
                return PREFIX_KEY_SPAN_SCHEMA;
            }
            if slot.value_spans.is_some() {
                return OBSERVED_SPAN_SCHEMA;
            }
            if slot.uses_observed_keys() {
                return OBSERVED_KEY_SUFFIX_SCHEMA;
            }
            if slot
                .occurrence_origin
                .is_some_and(|o| o.key_value.is_some())
            {
                return KEY_VALUE_SUFFIX_SCHEMA;
            }
            return if slot
                .occurrence_origin
                .is_some_and(|o| o.reverse_on_descending_binding)
            {
                PERMUTED_OCCURRENCE_SCHEMA
            } else if slot.occurrence_origin.is_some() {
                OCCURRENCE_SUFFIX_SCHEMA
            } else if slot.modulation.is_some() {
                MODULATED_SUFFIX_SCHEMA
            } else {
                SUFFIX_READOUT_SCHEMA
            };
        }
        if let Some(plane) = self.source_plane {
            if plane.scope.required_tail().is_some() {
                return TAIL_SCOPED_SOURCE_PLANE_SCHEMA;
            }
            if plane.scope == CausalLmSourcePlaneScope::CueAnchors {
                return CUE_SCOPED_SOURCE_PLANE_SCHEMA;
            }
            return if self.site == CausalLmRoleSite::Residual {
                RESIDUAL_SOURCE_PLANE_SCHEMA
            } else {
                SOURCE_PLANE_SCHEMA
            };
        }
        if let Some(bank) = &self.decision_landmarks {
            return if bank.centered.is_some() {
                CENTERED_DECISION_SCHEMA
            } else {
                LANDMARK_SCHEMA
            };
        }
        if let Some(rotation) = &self.prefix_rotation {
            return if rotation.frame.cue_carrier.is_some() {
                CARRIER_SCHEMA
            } else {
                ROTATION_SCHEMA
            };
        }
        if self.companion_link.is_some() {
            return COMPANION_SCHEMA;
        }
        if self.observed_content_prefix_steps.is_some() {
            return PREFIX_CONTENT_SCHEMA;
        }
        match (self.content_contrast.is_some(), self.observed_content_only) {
            (_, true) => SCOPED_CONTENT_SCHEMA,
            (true, false) => CONTENT_SCHEMA,
            (false, false) => SCHEMA,
        }
    }

    fn residual_values(&self) -> CausalLmResult<usize> {
        let augmented = self
            .prefix_rotation
            .as_ref()
            .is_some_and(|r| r.frame.cue_carrier.is_some());
        let axes = self.binding.axes.len() + if augmented { 2 } else { 0 };
        self.runtime
            .width
            .checked_mul(axes)
            .filter(|&n| n <= MAX_BOUND_ROLE_VALUES)
            .ok_or_else(|| "bound residual exceeds its parameter budget".into())
    }
}

fn route_key(r: &CausalLmTokenCueRoute) -> (usize, usize, usize) {
    (r.position, r.positive_id, r.negative_id)
}

fn valid_id(id: &str) -> bool {
    id.strip_prefix("sha256:").is_some_and(|s| {
        s.len() == 64
            && s.bytes()
                .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
    })
}

/// A bound matrix and its application contract, not a certificate of training
/// or of a margin guarantee on new inputs. The caller pins the artifact ID.
#[derive(Clone)]
pub struct NativeCausalLmBoundRoleArtifact {
    payload: Payload,
    id: String,
    shared: Vec<f32>,
    role: Vec<f32>,
    landmarks: Option<std::sync::Arc<StoredLandmarks>>,
}

pub(super) struct BoundRoleGenerationCue {
    pub(super) shared: Vec<f32>,
    pub(super) mixed: BoundRoleMix,
    pub(super) gain: f32,
    pub(super) site: CausalLmRoleSite,
}

impl NativeCausalLmBoundRoleArtifact {
    pub const MAX_PAYLOAD_BYTES: usize = 1024 * 1024;
    pub const MAX_READOUTS: usize = 2 * MAX_PAIRED_ROLE_BANK_PAIRS;

    pub fn admit_readout_count(count: usize) -> CausalLmResult<()> {
        if !(1..=Self::MAX_READOUTS).contains(&count) {
            return Err(format!(
                "bound role artifact needs 1..={} prepared readouts",
                Self::MAX_READOUTS
            )
            .into());
        }
        Ok(())
    }

    /// Wrap existing role parameters without preparing a training origin,
    /// reading target IDs, running gradients or evaluating the vocabulary.
    /// Every readout must have the same runtime and binding; their distinct
    /// selectors become the allowed routes, up to one training bank's limit.
    pub fn from_readouts(
        readouts: &[&NativeCausalLmBoundRoleReadout],
        shared: &[f32],
        role: &[f32],
        gain: f32,
        site: CausalLmRoleSite,
    ) -> CausalLmResult<Self> {
        Self::admit_readout_count(readouts.len())?;
        Self::freeze(readouts.iter().copied(), shared, role, gain, site)
    }

    pub(super) fn freeze<'a>(
        mut readouts: impl Iterator<Item = &'a NativeCausalLmBoundRoleReadout>,
        shared: &[f32],
        role: &[f32],
        gain: f32,
        site: CausalLmRoleSite,
    ) -> CausalLmResult<Self> {
        let first = readouts
            .next()
            .ok_or("bound role artifact needs a readout")?;
        let (r, binding) = first.layout();
        let runtime = Runtime::of(r)?;
        let mut routes = vec![r.role_route()?.selector];
        for readout in readouts {
            let (next, b) = readout.layout();
            if Runtime::of(next)? != runtime || b != binding {
                return Err("bound role artifact needs one runtime and binding".into());
            }
            routes.push(next.role_route()?.selector);
        }
        routes.sort_unstable_by_key(route_key);
        routes.dedup();
        if shared.len() != runtime.width || role.len() != first.role_values() {
            return Err("invalid bound role artifact matrix or shared cue length".into());
        }
        Self::admit(Payload {
            schema: SCHEMA.to_owned(),
            runtime,
            binding: binding.clone(),
            routes,
            site,
            gain_bits: gain.to_bits(),
            shared_bits: shared.iter().map(|v| v.to_bits()).collect(),
            role_bits: role.iter().map(|v| v.to_bits()).collect(),
            content_contrast: None,
            observed_content_only: false,
            observed_content_prefix_steps: None,
            companion_link: None,
            prefix_rotation: None,
            decision_landmarks: None,
            source_plane: None,
            suffix_readout: None,
        })
    }

    fn admit(payload: Payload) -> CausalLmResult<Self> {
        let r = &payload.runtime;
        let storage: CausalLmForwardStorage = r.forward_storage.parse()?;
        if let Some(contrast) = payload.content_contrast {
            contrast.decode()?;
        }
        if let Some(n) = payload.observed_content_prefix_steps {
            if payload.observed_content_only
                || !(1..=NativeCausalLmBoundRoleGenerator::MAX_NEW_TOKENS).contains(&n)
            {
                return Err("invalid or conflicting observed content prefix".into());
            }
        }
        if let Some(link) = payload.companion_link {
            link.validate(payload.binding.positions, r.context)?;
        }
        if (payload.observed_content_only
            || payload.observed_content_prefix_steps.is_some()
            || payload.companion_link.is_some())
            && (payload.content_contrast.is_none() || payload.site != CausalLmRoleSite::Normalized)
        {
            return Err("observed-token content requires a normalized content contrast".into());
        }
        if payload.schema != payload.schema()
            || r.width == 0
            || !valid_id(&r.base_model_identity)
            || !valid_id(&r.geometry_artifact_id)
            || r.lora_artifact_id
                .as_deref()
                .is_some_and(|id| !valid_id(id))
            || !r.admits_pack(storage)
        {
            return Err("invalid bound role artifact runtime".into());
        }
        payload.binding.validate(r.context, r.width)?;
        if let Some(taps) = payload.suffix_readout {
            if payload.site == CausalLmRoleSite::History {
                return Err("suffix readout needs a normalized or residual role site".into());
            }
            taps.validate()?;
            if let Some(g) = taps.successor_trust {
                g.validate(taps, r.vocabulary)?;
            }
            if taps
                .value_spans
                .is_some_and(|p| !p.valid(r.vocabulary) || !taps.span_layout_valid())
            {
                return Err("span readout needs distinct in-vocabulary markers, 1..=8 value tokens and chronological lexical or observed [0,2] addressing".into());
            }
        }
        if let Some(plane) = payload.source_plane {
            if payload.site == CausalLmRoleSite::History {
                return Err("source plane needs a normalized or residual role site".into());
            }
            plane.validate()?;
        }
        if let Some(l) = &payload.decision_landmarks {
            if payload.site != CausalLmRoleSite::Normalized {
                return Err("decision landmarks need a normalized site".into());
            }
            l.validate(r.width)?;
        }
        if let Some(rotation) = &payload.prefix_rotation {
            if payload.site != CausalLmRoleSite::Normalized {
                return Err("prefix rotation requires a normalized role site".into());
            }
            rotation.validate(r.width, payload.binding.axes.len())?;
        }
        if !(1..=MAX_PAIRED_ROLE_BANK_PAIRS).contains(&payload.routes.len())
            || payload
                .routes
                .windows(2)
                .any(|q| route_key(&q[0]) >= route_key(&q[1]))
        {
            return Err("invalid bound role artifact route set".into());
        }
        for &q in &payload.routes {
            q.admit(r.context, r.vocabulary)?;
        }
        if payload.shared_bits.len() != r.width
            || payload.role_bits.len() != payload.residual_values()?
            || !f32::from_bits(payload.gain_bits).is_finite()
            || payload
                .shared_bits
                .iter()
                .chain(&payload.role_bits)
                .any(|&v| !f32::from_bits(v).is_finite())
        {
            return Err("invalid bound role artifact values".into());
        }
        let canonical = serde_json::to_vec(&payload)?;
        if canonical.len() > Self::MAX_PAYLOAD_BYTES {
            return Err("bound role artifact exceeds byte budget".into());
        }
        let id = format!("sha256:{:x}", Sha256::digest(&canonical));
        let shared = payload
            .shared_bits
            .iter()
            .copied()
            .map(f32::from_bits)
            .collect();
        let role = payload
            .role_bits
            .iter()
            .copied()
            .map(f32::from_bits)
            .collect();
        let landmarks = payload.decision_landmarks.clone().map(std::sync::Arc::new);
        Ok(Self {
            landmarks,
            payload,
            id,
            shared,
            role,
        })
    }

    /// Verify a caller-pinned ID over the canonical payload, not over arbitrary
    /// JSON formatting. Binary32 words (including signed zero) are exact.
    pub fn from_json(json: &[u8], expected_id: &str) -> CausalLmResult<Self> {
        if json.len() > Self::MAX_PAYLOAD_BYTES || !valid_id(expected_id) {
            return Err("invalid bound role artifact size or expected ID".into());
        }
        let artifact = Self::admit(serde_json::from_slice(json)?)?;
        if artifact.id != expected_id {
            return Err("bound role artifact ID mismatch".into());
        }
        Ok(artifact)
    }

    pub fn to_json(&self) -> CausalLmResult<String> {
        Ok(serde_json::to_string(&self.payload)?)
    }

    pub fn artifact_id(&self) -> &str {
        &self.id
    }

    pub fn role_parameters(&self) -> &[f32] {
        &self.role
    }

    /// Fit a fixed frame to two prepared training prefixes, in low/high order.
    /// Freeze the existing role as a prior; only the new zero matrix is trainable.
    pub fn with_prefix_rotation(
        &self,
        low: &NativeCausalLmBoundRoleReadout,
        high: &NativeCausalLmBoundRoleReadout,
        mode: &str,
    ) -> CausalLmResult<Self> {
        let mode = Mode::parse(mode)?;
        if self.payload.prefix_rotation.is_some()
            || self.payload.site != CausalLmRoleSite::Normalized
        {
            return Err("prefix rotation needs an unrotated normalized role artifact".into());
        }
        self.validate_origin(low)?;
        self.validate_origin(high)?;
        let frame = Frame::fit(low, high, mode)?;
        let mut p = self.payload.clone();
        let count = p.role_bits.len();
        let frozen_role_bits = std::mem::replace(&mut p.role_bits, vec![0; count]);
        p.prefix_rotation = Some(StoredRotation {
            frame,
            frozen_role_bits,
        });
        p.schema = p.schema().to_owned();
        Self::admit(p)
    }

    /// Switch only the applied rotation; preserve the exact frame and learned residual.
    pub fn with_prefix_rotation_mode(&self, mode: &str) -> CausalLmResult<Self> {
        let mut p = self.payload.clone();
        p.prefix_rotation
            .as_mut()
            .ok_or("missing prefix rotation")?
            .frame
            .mode = Mode::parse(mode)?;
        Self::admit(p)
    }

    /// Drop the residual and restore the frozen prior, not a flattened learned matrix.
    pub fn without_prefix_rotation(&self) -> CausalLmResult<Self> {
        let mut p = self.payload.clone();
        p.role_bits = p
            .prefix_rotation
            .take()
            .ok_or("missing prefix rotation")?
            .frozen_role_bits;
        p.schema = p.schema().to_owned();
        Self::admit(p)
    }

    /// Extend the rotated lexical matrix with two zero-initialized cue-only rows.
    /// Switching carrier on an existing v7 artifact preserves every parameter.
    pub fn with_prefix_cue_carrier(&self, mode: CausalLmPrefixCueCarrier) -> CausalLmResult<Self> {
        let mut p = self.payload.clone();
        p.prefix_rotation
            .as_mut()
            .ok_or("missing prefix rotation")?
            .frame
            .cue_carrier = Some(mode);
        p.role_bits.resize(p.residual_values()?, 0);
        p.schema = p.schema().to_owned();
        Self::admit(p)
    }

    /// Discard only the two cue rows, retaining the fitted frame and lexical residual (v6).
    pub fn without_prefix_cue_carrier(&self) -> CausalLmResult<Self> {
        let mut p = self.payload.clone();
        p.prefix_rotation
            .as_mut()
            .and_then(|r| r.frame.cue_carrier.take())
            .ok_or("missing prefix cue carrier")?;
        p.role_bits.truncate(p.residual_values()?);
        p.schema = p.schema().to_owned();
        Self::admit(p)
    }

    /// Applied cosine, sine and feature coordinates for this causal prefix.
    pub fn prefix_rotation_observation(
        &self,
        readout: &NativeCausalLmBoundRoleReadout,
    ) -> CausalLmResult<(f64, f64, Vec<f32>)> {
        self.validate_readout(readout)?;
        let mut features = Vec::new();
        let (c, s) = self
            .payload
            .prefix_rotation
            .as_ref()
            .ok_or("missing prefix rotation")?
            .frame
            .features(readout, &mut features)?;
        Ok((c, s, features))
    }

    /// Return a new pinned artifact with an optional fixed content term.
    /// Removing the term restores the v1 bytes for the same learned parameters.
    pub fn with_content_contrast(
        &self,
        contrast: Option<CausalLmBoundRoleContentContrast>,
    ) -> CausalLmResult<Self> {
        let mut payload = self.payload.clone();
        payload.content_contrast = contrast.map(StoredContentContrast::from);
        if contrast.is_none() {
            payload.observed_content_only = false;
            payload.observed_content_prefix_steps = None;
            payload.companion_link = None;
        }
        payload.schema = payload.schema().to_owned();
        Self::admit(payload)
    }

    /// Keep the learned displacement on the full vocabulary. In
    /// `observed_tokens` mode a fixed normalized content contrast changes
    /// only the scores of the two observed tokens, not their alternatives.
    /// `vocabulary` restores dense primary contrast, retaining any companion link.
    pub fn with_content_output_scope(&self, scope: &str) -> CausalLmResult<Self> {
        let mut payload = self.payload.clone();
        payload.observed_content_only = match scope {
            "vocabulary" => false,
            "observed_tokens" => true,
            _ => return Err("content output scope must be vocabulary or observed_tokens".into()),
        };
        payload.observed_content_prefix_steps = None;
        payload.schema = payload.schema().to_owned();
        Self::admit(payload)
    }

    /// Limit the fixed normalized contrast to the two observed IDs on the first
    /// `decisions` predictions, then apply it to the full vocabulary. The
    /// learned displacement is always dense. The counter starts at the prepared
    /// origin, not at token zero of the prompt; release scaling is independent.
    pub fn with_observed_content_prefix(&self, decisions: usize) -> CausalLmResult<Self> {
        let mut payload = self.payload.clone();
        payload.observed_content_only = false;
        payload.observed_content_prefix_steps = Some(decisions);
        payload.schema = payload.schema().to_owned();
        Self::admit(payload)
    }

    /// Pin the readout's positional companion rule, not its token IDs.
    /// The source readout must be at the origin where the mapping was observed.
    pub fn with_companion_link(
        &self,
        readout: &NativeCausalLmBoundRoleReadout,
    ) -> CausalLmResult<Self> {
        let mut payload = self.payload.clone();
        payload.companion_link = Some(
            readout
                .companion
                .ok_or("missing companion observation")?
                .link,
        );
        payload.schema = payload.schema().to_owned();
        let next = Self::admit(payload)?;
        next.validate_origin(readout)?;
        Ok(next)
    }

    pub fn without_companion_link(&self) -> CausalLmResult<Self> {
        let mut payload = self.payload.clone();
        payload.companion_link = None;
        payload.schema = payload.schema().to_owned();
        Self::admit(payload)
    }

    pub(super) fn mixed_role(
        &self,
        readout: &NativeCausalLmBoundRoleReadout,
        role: &[f32],
    ) -> CausalLmResult<BoundRoleMix> {
        let rotation = self
            .payload
            .prefix_rotation
            .as_ref()
            .map(|r| -> CausalLmResult<_> {
                Ok(LiveRotation {
                    frame: r.frame.clone(),
                    prior: r.prior(readout)?,
                    residual: role.to_vec(),
                    fixed: None,
                })
            })
            .transpose()?;
        let mut mix = BoundRoleMix {
            source_plane: self.payload.source_plane,
            suffix_readout: self.payload.suffix_readout,
            landmarks: self.landmarks.clone(),
            full: match &rotation {
                Some(r) => r.prior.clone(),
                None => readout.mix(role)?,
            },
            rotation,
            observed: None,
            linked: None,
        };
        if let Some(contrast) = self.payload.content_contrast {
            let contrast = contrast.decode()?;
            mix.linked = self
                .payload
                .companion_link
                .map(|link| LinkedColumns::prepare(link, contrast, readout))
                .transpose()?;
            if self.payload.observed_content_only
                || self.payload.observed_content_prefix_steps.is_some()
            {
                mix.observed = Some(ObservedContent {
                    learned: mix.full.clone(),
                    tokens: readout.bound_token_ids(),
                    prefix_steps: self.payload.observed_content_prefix_steps,
                });
            }
            let fixed = contrast.displacement(readout)?;
            if let Some(r) = &mut mix.rotation {
                r.fixed = Some(fixed);
            } else {
                add_content_to_mix(&mut mix.full, &fixed)?;
            }
        }
        Ok(mix)
    }

    fn replace_role(&self, role: &[f32]) -> CausalLmResult<Self> {
        let mut candidate = self.payload.clone();
        candidate.role_bits = role.iter().map(|v| v.to_bits()).collect();
        Self::admit(candidate)
    }

    pub(super) fn validate_readout(
        &self,
        readout: &NativeCausalLmBoundRoleReadout,
    ) -> CausalLmResult<()> {
        let (r, binding) = readout.layout();
        let cue = r.role_route()?;
        let key = route_key(&cue.selector);
        if self
            .payload
            .suffix_readout
            .is_some_and(|s| s.uses_observed_keys())
        {
            readout.require_prefix_observations(cue.selector.position)?;
        }
        let route_allowed = if self
            .payload
            .suffix_readout
            .and_then(|s| s.value_spans)
            .is_some_and(|p| p.prefix_keys)
        {
            let bound = readout.bound_token_ids();
            bound == [cue.selector.positive_id, cue.selector.negative_id]
                && bound.contains(&cue.observed_id)
                && binding.positions.iter().all(|&p| p < cue.selector.position)
                && self
                    .payload
                    .routes
                    .iter()
                    .any(|r| r.position == cue.selector.position)
        } else {
            self.payload
                .routes
                .binary_search_by_key(&key, route_key)
                .is_ok()
        };
        if let Some(link) = self.payload.companion_link {
            if readout.companion.map(|t| t.link) != Some(link) {
                return Err("bound role companion mapping mismatch".into());
            }
        }
        if !self.payload.runtime.matches_current(Runtime::of(r)?)
            || binding != &self.payload.binding
            || !route_allowed
        {
            // Report only trusted field names, not values supplied by the artifact.
            let runtime = &self.payload.runtime;
            let features = match (
                runtime.host_attention_exp != r.model.host_attention_exp(),
                runtime.host_gelu_tanh != r.model.host_gelu_tanh(),
            ) {
                (true, true) => "portable-host-attention-exp and portable-host-gelu",
                (true, false) => "portable-host-attention-exp",
                (false, true) => "portable-host-gelu",
                (false, false) => {
                    return Err(
                        "bound role artifact readout runtime, binding or route mismatch".into(),
                    )
                }
            };
            return Err(format!(
                "bound role host arithmetic mismatch: align {features} across clients"
            )
            .into());
        }
        Ok(())
    }

    // These banks require one parent binding and one target. Cue position
    // controls the header offsets; cache segment boundaries and foils do not.
    fn require_distinct_observations(
        &self,
        cases: &[&NativeCausalLmPreparedBoundRoleContinuation],
    ) -> CausalLmResult<()> {
        let mut seen = std::collections::HashSet::with_capacity(cases.len());
        for row in cases {
            let (origin, _, target) = row.point(1)?;
            let cue = origin.layout().0.role_route()?;
            let tail = origin.post_cue_tail_repeated(cue.selector.position);
            // Equal, saturated cue coordinates need not activate the same scopes.
            let plane = self
                .payload
                .source_plane
                .is_some_and(|p| p.scope.accepts(cue, tail));
            let suffix = self.payload.suffix_readout.is_some_and(|s| {
                let repeated = if s.value_spans.is_some() {
                    Some(false)
                } else {
                    tail
                };
                s.scope.accepts(cue, repeated)
            });
            let key = (
                origin.preparation_digests().0,
                cue.selector.position,
                if cue.scale == 0. {
                    0
                } else {
                    cue.scale.to_bits()
                },
                plane,
                suffix,
                target.token_id,
            );
            if !seen.insert(key) {
                return Err("duplicate bound role training observation".into());
            }
        }
        Ok(())
    }

    /// Check the runtime, binding, route and companion origin before handing off
    /// a prepared readout. This performs no projection or decoding. It does not
    /// validate a checkpoint, generation budget or continuation targets.
    pub fn validate_origin(&self, readout: &NativeCausalLmBoundRoleReadout) -> CausalLmResult<()> {
        self.validate_readout(readout)?;
        if self.payload.companion_link.is_some()
            && readout
                .companion
                .is_some_and(|s| s.origin_tokens != readout.token_count())
        {
            return Err("bound role companion needs its original prepared readout".into());
        }
        Ok(())
    }

    pub(super) fn generation_cue(
        &self,
        readout: &NativeCausalLmBoundRoleReadout,
    ) -> CausalLmResult<BoundRoleGenerationCue> {
        self.validate_origin(readout)?;
        Ok(BoundRoleGenerationCue {
            shared: self.shared.clone(),
            mixed: self.mixed_role(readout, &self.role)?,
            gain: f32::from_bits(self.payload.gain_bits),
            site: self.payload.site,
        })
    }

    /// Apply the frozen values only on the admitted runtime, coordinates and
    /// selector set. The observed marker and features still come from the input.
    pub fn role_logits(
        &self,
        readout: &NativeCausalLmBoundRoleReadout,
    ) -> CausalLmResult<Vec<f32>> {
        self.role_logits_after(readout, 0)
    }

    /// Unscaled next-token scores on a caller-advanced readout. Pass the
    /// number of decisions already taken since its generation origin. This
    /// selects the output scope only; it does not append tokens or apply a fade.
    pub fn role_logits_after(
        &self,
        readout: &NativeCausalLmBoundRoleReadout,
        completed_decisions: usize,
    ) -> CausalLmResult<Vec<f32>> {
        if completed_decisions >= NativeCausalLmBoundRoleGenerator::MAX_NEW_TOKENS {
            return Err("bound role decision exceeds generation limit".into());
        }
        self.validate_readout(readout)?;
        let (_, logits) = self
            .mixed_role(readout, &self.role)?
            .at_decision(completed_decisions)
            .project_at(
                readout,
                &self.shared,
                f32::from_bits(self.payload.gain_bits),
                self.payload.site,
                None,
                &mut BoundRoleProjectionScratch::default(),
            )?;
        Ok(logits.data().to_vec())
    }
}
