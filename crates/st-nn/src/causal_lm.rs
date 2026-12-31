//! Native causal language models with frozen base weights and trainable geometry.
//! The first importer is HF GPT-2; Python performs no transformer arithmetic.

use crate::geometry_artifact::GeometryAdapterArtifact;
use crate::geometry_runtime::NativeGeometryRuntime;
use crate::weights::SafeTensorArchive;
use serde::{Deserialize, Serialize};
pub use st_tensor::classification::OpenOutsidePressure;
use st_tensor::{
    CrossEntropyConfig, LayerNormBackend, MatmulBackend, NdTensor, PackedB, Tensor,
    TensorUtilBackend,
};
use std::sync::{Arc, OnceLock};

mod adaptation;
mod adaptation_ray;
mod anchor_kl;
mod checkpoint;
mod common_geometry;
mod competition_pair;
mod context;
mod context_preference;
mod damped_geometry;
mod declared_set_step;
mod decode_profile;
mod decoder;
mod evaluation;
mod generation;
mod geometry_cohort;
mod gpt2;
mod gradient_alignment;
mod key_lag;
mod learning;
mod lm_router;
mod metric_encoder;
mod query_geometry;
mod query_score_basis;
pub use context::{
    CausalLmRouterSuffix, NativeCausalLmRouterContext, QueryGeometryBlendContext,
    QueryGeometryContext,
};
pub use lm_router::{CausalLmRouter, CausalLmRouterLoss};
pub use metric_encoder::{
    MetricEncoder, MetricEncoderConfig, MetricEncoderContext, MetricEncoderLoss, MetricProduct,
    MetricProductContext, ProductMetric, ProductMetricAlignment, ProductMetricBank,
    ProductMetricBudget, ProductMetricChoice, ProductMetricFit, ProductMetricRace,
    ProductMetricRecall, ProductMetricRefinement, ProductMetricTracker, ProjectivePlaneChoice,
    ProjectivePlaneProbe, ProjectiveTangentStep, RankedChartSession, RankedChartStep,
    RankedChartUpdate, RecallSource,
};
pub use query_geometry::{
    QueryBindingCalibration, QueryBindingReadout, QueryBindingTransport, QueryBlendMode,
    QueryCueLagSupport, QueryCueResponse, QueryCueStatus, QueryCueSupport, QueryFieldRule,
    QueryFrameAlignment, QueryGeometryAdamW, QueryGeometryBlend, QueryGeometryBlendLoss,
    QueryGeometryCalibration, QueryGeometryConfig, QueryGeometryLoss, QueryGeometryRead,
    QueryGeometryRouter, QueryGeometryStability, QueryRecordAlias, QueryRecordBoundary,
    QuerySourceRule, QueryValueAlignment,
};
pub use query_score_basis::QueryScoreBasis;
mod embedding;
pub use embedding::CausalEmbeddingSource;
mod line_menu;
mod line_session;
mod line_set;
mod lora;
mod mixture_probe;
mod objective;
mod observation;
mod output_margin;
mod paired_geometry;
mod paired_token_gap;
mod prefix_signal;
mod value_read;
pub use value_read::CausalLmValueReadSignal;
mod bound_role_budget;
mod bound_role_objective;
mod role_doublet;
pub use role_doublet::{
    CausalLmDoubletAssignment, CausalLmDoubletPolicy, CausalLmMatchedOutsideAssignment,
    CausalLmRoleDoubletPlan, CausalLmRoleDoubletReport, CausalLmRoleDoubletStatus,
    CausalLmRoleDoubletUpdate,
};
mod projection_probe;
mod qkv_training;
mod quartet_projection;
mod readout_policy;
mod repetition;
pub mod route_calibration;
mod scalar_output;
mod session;
pub mod simplex_window;
pub mod span_command;
pub mod span_crossover;
pub mod span_delegate_response;
pub mod span_response_route;
mod sum;
pub use bound_role_budget::CausalLmBoundRoleContinuationBudget;
pub use bound_role_objective::CausalLmBoundRoleObjective;
pub(crate) use sum::Sum as CompensatedSum;
mod token_menu;
mod training;
mod wave_margin;
pub use adaptation::{CausalLmAdaptationMode, NativeCausalLmAdaptationGradients};
pub use adaptation_ray::{CausalLmAdaptationRayGroup, CausalLmAdaptationRayStep};
pub use anchor_kl::{
    CausalLmAnchorDirection, CausalLmAnchorKlCriterion, CausalLmAnchorKlMatch,
    CausalLmAnchorKlPeak, CausalLmAnchorKlPolicy, CausalLmAnchorKlRefusal, CausalLmAnchorKlTrial,
    CausalLmRawRayMiss, CausalLmSecantAnchor, CausalLmSecantMidpoint, CausalLmSecantReport,
    CausalLmSensitivityAxis, CausalLmSensitivityBasis, CausalLmSensitivityPrediction,
    CausalLmSensitivityReport, CausalLmSensitivitySelect,
};
pub use checkpoint::{CausalLmPreparedCheckpointFile, CheckpointPublicationUncertain};
pub use common_geometry::hull::CommonDirectionRefusal;
pub use common_geometry::{
    CausalLmCommonGeometryStep, CausalLmGeometrySteeringStep, CausalLmGeometryStepGuard,
    MAX_COMMON_GEOMETRY_GROUPS,
};
pub use competition_pair::{CausalLmGeometryCompetitionPair, CausalLmGeometryCompetitionStep};
pub use context::{
    admit_paired_role_bank, prepare_paired_bound_role_origin,
    prepare_paired_bound_role_origin_with_route_policy, propose_paired_bound_role_backtracked_step,
    propose_paired_bound_role_common_step, propose_paired_bound_role_controlled_step,
    propose_paired_bound_role_refined_step, propose_paired_role_bank_step,
    propose_paired_role_bank_step_with_route_policy, propose_paired_role_common_step,
    propose_paired_role_common_step_with_route_policy, CausalLmBoundRoleContentContrast,
    CausalLmBoundRoleContentPrecision, CausalLmBoundRoleContentPrecisionArm,
    CausalLmBoundRoleContentSpace, CausalLmBoundRoleContinuationFoil,
    CausalLmBoundRoleContinuationPlan, CausalLmBoundRoleContinuationReport,
    CausalLmBoundRoleContinuationStep, CausalLmBoundRoleContinuationTarget,
    CausalLmBoundRoleGenerationConfig, CausalLmBoundRoleGenerationStep,
    CausalLmBoundRoleMatchReport, CausalLmBoundRoleMatchScore, CausalLmBoundRoleMatchUpdate,
    CausalLmBoundRoleNllAlternatives, CausalLmBoundRoleNllCase, CausalLmBoundRoleNllCheck,
    CausalLmBoundRoleNllPlan, CausalLmBoundRoleNllReport, CausalLmBoundRoleNllUpdate,
    CausalLmBoundRolePair, CausalLmBoundRoleRelease, CausalLmBoundRoleReleaseBankCase,
    CausalLmBoundRoleReleaseBankCaseReport, CausalLmBoundRoleReleaseBankObservation,
    CausalLmBoundRoleReleaseBankPlan, CausalLmBoundRoleReleaseBankReport,
    CausalLmBoundRoleReleaseBankUpdate, CausalLmBoundRoleReleaseCalibrationReport,
    CausalLmBoundRoleReleaseCalibrationStatus, CausalLmBoundRoleReleaseObservation,
    CausalLmBoundRoleReleasePlan, CausalLmBoundRoleReleaseReport, CausalLmBoundRoleReleaseUpdate,
    CausalLmBoundRoleRoutePolicy, CausalLmCenteredDecisionPolicy, CausalLmCenteredPairReport,
    CausalLmCenteredPairScore, CausalLmCenteredPairUpdate, CausalLmChunkedPrefillLimits,
    CausalLmChunkedPrefillPlan, CausalLmCrossedFirstReport, CausalLmCrossedFirstScore,
    CausalLmCrossedFirstUpdate, CausalLmCrossedPlaneFit, CausalLmCrossedPlaneReport,
    CausalLmCrossedPlaneScore, CausalLmCrossedPlaneUpdate, CausalLmCueAxisCandidate,
    CausalLmCueAxisFit, CausalLmCueAxisOptions, CausalLmCueResponse, CausalLmCueTokenGradient,
    CausalLmDecisionBasis, CausalLmDecisionLandmarkPlan, CausalLmDecisionLandmarkReport,
    CausalLmDecisionLandmarkScore, CausalLmDecisionLandmarkUpdate, CausalLmDecisionScope,
    CausalLmNormalizedRoleContrast, CausalLmPairedRoleBacktrackedStep, CausalLmPairedRoleBankCheck,
    CausalLmPairedRoleBankStatus, CausalLmPairedRoleBankStep, CausalLmPairedRoleCommonStatus,
    CausalLmPairedRoleCommonStep, CausalLmPairedRoleControlledStep, CausalLmPairedRoleDirection,
    CausalLmPairedRoleRefinedStep, CausalLmPairedRoleStep, CausalLmPairedRoleStepOptions,
    CausalLmPairedRoleStepStatus, CausalLmPrefixCueCarrier,
    CausalLmPreparedBoundRoleGenerationInterval, CausalLmPreparedBoundRoleRestore,
    CausalLmPreparedCueRoute, CausalLmRoleBacktrackOptions, CausalLmRoleBankPair,
    CausalLmRoleBinding, CausalLmRoleCueGradient, CausalLmRoleDirectionFallback,
    CausalLmRoleFirstSearch, CausalLmRoleHullRefinement, CausalLmRoleMarginGradient,
    CausalLmRoleMarginProposal, CausalLmRoleRadiusObjective, CausalLmRoleRadiusSelection,
    CausalLmRoleRadiusTrial, CausalLmRoleRefinementStatus, CausalLmRoleSite,
    CausalLmSourcePlaneObjective, CausalLmSourcePlanePolicy, CausalLmSourcePlaneReport,
    CausalLmSourcePlaneScope, CausalLmSourcePlaneScore, CausalLmSourcePlaneUpdate,
    CausalLmSourceRadiusCohortReport, CausalLmSourceRadiusCohortUpdate, CausalLmSourceRadiusMember,
    CausalLmSourceRadiusReport, CausalLmSourceRadiusUpdate, CausalLmTokenCueRoute,
    NativeCausalLmBoundRoleArtifact, NativeCausalLmBoundRoleGenerator,
    NativeCausalLmBoundRoleOrigin, NativeCausalLmBoundRolePrefix, NativeCausalLmBoundRoleReadout,
    NativeCausalLmBoundRoleRecovery, NativeCausalLmContext, NativeCausalLmKeyedReadout,
    NativeCausalLmPositionedRoleProbe, NativeCausalLmPreparedBoundRoleContinuation,
    NativeCausalLmPreparedBoundRoleMatch, NativeCausalLmPreparedBoundRoleReleaseBank,
    NativeCausalLmSuffixPositionPair, MAX_BOUND_ROLE_AXES, MAX_BOUND_ROLE_VALUES,
    MAX_PAIRED_ROLE_BANK_PAIRS, MAX_ROLE_RADIUS_TRIALS,
};
pub use context::{
    delegation, CausalLmSpanBacktrackReport, CausalLmSpanBacktrackUpdate,
    CausalLmSpanCommandAxisReport, CausalLmSpanCommandAxisUpdate, CausalLmSpanCommandFitAnswer,
    CausalLmSpanCommandFitReport, CausalLmSpanCommandFitUpdate, CausalLmSpanCommandRiskAnswer,
    CausalLmSpanCommandRiskReport, CausalLmSpanCommandRiskUpdate, CausalLmSpanDecisionMarginReport,
    CausalLmSpanEligibilityDecision, CausalLmSpanEligibilityReport, CausalLmSpanFit,
    CausalLmSpanInventoryObservation, CausalLmSpanInventoryPolicy, CausalLmSpanKeyDecision,
    CausalLmSpanKeyFitPlan, CausalLmSpanKeyFitReport, CausalLmSpanKeyResidualPlan,
    CausalLmSpanLoss, CausalLmSpanMarkerCacheReport, CausalLmSpanMarkerWork,
    CausalLmSpanNullResidualReport, CausalLmSpanPolarFrameReport, CausalLmSpanQueryObservation,
    CausalLmSpanQueryPolicy, CausalLmSpanRadiusTrial, CausalLmSpanRankAdmissionDecision,
    CausalLmSpanRankAdmissionReport, CausalLmSpanResidualDecision, CausalLmSpanRivalPlan,
    CausalLmSpanRivalReport, CausalLmSpanRivalRow, CausalLmSpanStep, CausalLmSpanTrustObservation,
    CausalLmSpanUpdate, CausalLmSuffixAddressFit, CausalLmSuffixAddressStepReport,
    CausalLmSuffixBoundKeys, CausalLmSuffixCeFloor, CausalLmSuffixCeGate,
    CausalLmSuffixCeTrackStep, CausalLmSuffixCompetitionReport, CausalLmSuffixCompetitionScore,
    CausalLmSuffixKeyValueAssignment, CausalLmSuffixKeyValueInit, CausalLmSuffixMassGuardReport,
    CausalLmSuffixMassMetric, CausalLmSuffixMassProbe, CausalLmSuffixMassSearch,
    CausalLmSuffixMassSearchReport, CausalLmSuffixMassVisit, CausalLmSuffixModulationReport,
    CausalLmSuffixPairBiasReport, CausalLmSuffixPairBiasScore, CausalLmSuffixPairMarginReport,
    CausalLmSuffixPairMarginScore, CausalLmSuffixPairReduction, CausalLmSuffixPairingControl,
    CausalLmSuffixPairingPreflight, CausalLmSuffixPositionCredit, CausalLmSuffixReadoutMode,
    CausalLmSuffixReadoutReport, CausalLmSuffixReadoutUpdate, CausalLmSuffixSignal,
    CausalLmSuffixViewCredit, NativeCausalLmPreparedPolarityQuery, NativeCausalLmSpanCommandFit,
    NativeCausalLmSpanCommandRiskFit, NativeCausalLmSpanFieldReader, NativeCausalLmSpanInventory,
    NativeCausalLmSpanKeySelector, NativeCausalLmSpanQueryGenerator,
    NativeCausalLmSpanTapDeployment, NativeCausalLmSuffixCeTrack, NativeCausalLmSuffixKeySwapPair,
};
pub use context::{
    CausalLmBoundRoleDecisionGradient, CausalLmBoundRoleGradientComponents,
    CausalLmBoundRoleGradientTrials, CausalLmDecisionRivalTransition,
};
pub use context::{
    CausalLmCreditWitness, CausalLmCreditWitnessComparison, CausalLmCreditWitnessScore,
    CausalLmSuccessorCreditChoice, CausalLmSuccessorCreditPolicy, CausalLmSuccessorCreditReport,
    CausalLmSuccessorCreditScore, CausalLmSuccessorCreditUpdate, CausalLmWitnessCreditReport,
    CausalLmWitnessCreditUpdate,
};
pub use declared_set_step::CausalLmDeclaredSetStep;
pub use decode_profile::CausalLmBoundRoleDecodeProfile;
pub use evaluation::{
    CausalLmAnswerComparison, CausalLmAnswerContrast, CausalLmAnswerScore, CausalLmEvaluation,
    CausalLmEvaluationComparison, CausalLmEvaluationConfig, CausalLmLabeledAnswerCorpus,
    CausalLmScoredAnswer, MAX_ANSWER_SCORE_CELLS, MAX_EVALUATION_TOKENS, MAX_EVALUATION_VARIANTS,
};
pub use generation::{
    CausalLmGenerationConfig, CausalLmGenerationExecution, CausalLmGenerationStep,
    CausalLmPreparedGenerationInterval, NativeCausalLmGenerator,
};
pub use geometry_cohort::{
    CausalLmGeometryCohortRayStep, CausalLmGeometryCohortStep, CausalLmPrefixResidualMetric,
    PrefixMetricRule, PrefixResidualStep, MAX_GEOMETRY_COHORT_ELEMENTS,
    MAX_GEOMETRY_COHORT_MEMBERS,
};
pub use gpt2::{CausalLmGpt2ImportPhase, CausalLmGpt2ImportProgress};
pub use gradient_alignment::{CausalLmGradientAlignment, CausalLmGradientPairStats};
pub use key_lag::CausalLmKeyLag;
pub use learning::{NativeCausalLmAccumulator, NativeCausalLmGradients};
pub use line_menu::{CausalLmLineMenuReport, MAX_LINE_MENU_CANDIDATES, MAX_LINE_MENU_TARGETS};
pub use line_session::{
    CausalLmLineAdaptationStep, CausalLmLineAttempt, CausalLmLineObjective,
    CausalLmLineSessionReport, CausalLmLineSessionStep, NativeCausalLmLineTrainingSession,
};
pub use line_set::{
    CausalLmCachedLineScores, CausalLmLineScores, CausalLmLineSetReport, CausalLmLineSubsetReport,
    CausalLmLineTrainingWork,
};
pub use lora::NativeCausalLmLoraGradients;
pub use mixture_probe::{
    CausalLmMixtureObjectiveTrace, CausalLmMixturePath, CausalLmMixtureProbe,
    MAX_MIXTURE_PROBE_ELEMENTS,
};
pub use objective::CausalLmObjective;
use objective::PreparedCausalWindow;
pub use observation::{
    CausalLmAdaptationObservation, CausalLmAdaptationSite, CausalLmObservedTrainingStep,
    CausalLmSiteObservation, CausalLmSitePullback,
};
pub use output_margin::{
    CausalLmOutputContrastBank, CausalLmOutputMarginBank, CausalLmOutputMarginDirection,
    CausalLmOutputMarginRule, MAX_OUTPUT_CONTRAST_ROWS,
};
pub use paired_geometry::{
    CausalLmGeometryUnitPair, CausalLmGeometryUnitPairStep, CausalLmPairDisplacement,
    CausalLmPairWeighting, CausalLmPairedGeometryStep, CausalLmUnitPairBlock,
};
pub use paired_token_gap::{
    CausalLmPairedGapObjective, CausalLmPairedGapReport, CausalLmWeakestLaneReport,
};
pub use prefix_signal::{CausalLmPrefixMarginSignal, MAX_PREFIX_SIGNAL_VALUES};
pub use projection_probe::{
    CausalLmProjectionBasis, CausalLmProjectionPullback, CausalLmProjectionSite,
    CausalLmProjectionSpec,
};
pub use qkv_training::{
    CausalLmQkvAnswerComparison, CausalLmQkvComparison, CausalLmQkvDocumentStep,
    CausalLmQkvEvaluation, CausalLmQkvGradientClip, CausalLmQkvRivalWindowStep,
    CausalLmQkvSmoothedStep, CausalLmQkvStep, CausalLmQkvTrainingConfig, CausalLmQkvTrainingResume,
    CausalLmQkvTrainingStep, CausalLmQkvWindowStep, CausalLmWaveArm, CausalLmWaveAtlas,
    CausalLmWaveConfig, CausalLmWaveDecision, CausalLmWaveGradient, CausalLmWaveGuard,
    CausalLmWavePair, CausalLmWavePartitionGradient, CausalLmWaveRowDecision, CausalLmWaveStep,
    CausalLmWaveSymbol, NativeCausalLmQkvAdamW, NativeCausalLmQkvTrainer,
    NativeCausalLmWaveAttention, NativeCausalLmWaveContext,
};
pub use quartet_projection::{
    CausalLmAnswerBinding, CausalLmAnswerCorrection, CausalLmAnswerGuard,
    CausalLmAnswerGuardStatus, CausalLmAnswerGuardStep, CausalLmAnswerPoint,
    CausalLmAnswerProjectionStep, CausalLmAnswerProtection, CausalLmAnswerTrial,
    CausalLmBindingGradientObservation, CausalLmConditionalAnswerBatch,
    CausalLmConditionalAnswerComparison, CausalLmConditionalAnswerConfig,
    CausalLmConditionalAnswerPoint, CausalLmConditionalAnswerPrefixBank,
    CausalLmConditionalAnswerSessionRestore, CausalLmConditionalAnswerSessionStep,
    CausalLmConditionalAnswerStep, CausalLmConditionalAnswerTrial,
    CausalLmConditionalMarginRetention, CausalLmConditionalRetentionCheck,
    CausalLmConditionalRetentionLogMassCheck, CausalLmConditionalRetentionLogOutsideCheck,
    CausalLmConditionalRetentionMassCheck, CausalLmConditionalRetentionOutsideCheck,
    CausalLmConditionalRetentionRestore, CausalLmConditionalScoredSnapshot, CausalLmLossGradient,
    CausalLmPairedAnswerScore, CausalLmPreparedConditionalAnswerBatch,
    CausalLmPreparedConditionalAnswerInterval, CausalLmQuartetObjective, CausalLmQuartetStep,
    CausalLmRetainedConditionalAnswerStep, ConditionalCheckpointPublicationUncertain,
    NativeCausalLmConditionalAnswerSession, NativeCausalLmConditionalServingSnapshot,
    NativeCausalLmProjectionPrefix, NativeCausalLmRankOneProjection, MAX_CONDITIONAL_BANK_ROWS,
};
pub use readout_policy::{
    CausalLmForwardStorage, CausalLmHeadPrecision, CausalLmReadoutAccumulator,
};
pub use repetition::CausalLmRepetition;
pub use scalar_output::{
    CausalLmScalarPairLoss, CausalLmScalarPairStep, CausalLmScalarSearch,
    CausalLmScalarSearchReport, CausalLmScalarSearchStatus, CausalLmScalarTrial,
    NativeCausalLmScalarOutput, MAX_SCALAR_OUTPUT_PAIRS, MAX_SCALAR_SEARCH_TRIALS,
};
pub use session::{
    CausalLmMatchedTrainingStep, CausalLmPrefixCacheAction, CausalLmPrefixCacheStats,
    CausalLmSessionWindowPolicy, CausalLmTrainingSessionConfig, CausalLmTrainingSessionResume,
    CausalLmTrainingSessionStep, NativeCausalLmTrainingPrefixCache, NativeCausalLmTrainingSession,
};
pub use st_core::runtime::zspace_repetition_scope::RepetitionNormalization;
pub use st_tensor::classification::{
    ContextTokenPreference, DeclaredRivalReport, DeclaredRivalRow, DeclaredSetNll,
    RivalCrossEntropy, RivalCrossEntropyReport, TargetClassScore, MAX_DECLARED_RIVAL_IDS,
    MAX_RIVAL_CLASSES,
};
use st_tensor::classification::{RivalCoverageGuard, RivalCoverageReference};
pub use token_menu::CausalLmTokenMenuScore;
pub use training::{
    CausalLmObservedCheckpointFiles, CausalLmTrainingConfig, CausalLmTrainingResume,
    CausalLmTrainingStep, NativeCausalLmTrainer,
};
pub use wave_margin::CausalLmWaveMarginPullbacks;
#[cfg(all(test, not(target_arch = "wasm32")))]
mod tests;

pub type CausalLmResult<T> = Result<T, Box<dyn std::error::Error + Send + Sync>>;
type TransposeCache = Arc<OnceLock<Result<PackedB, String>>>;

/// Raw last-position logits for two named IDs, plus the unrestricted greedy choice.
#[derive(Clone, Copy, Debug, PartialEq, Serialize)]
pub struct CausalLmTokenContrast {
    pub prompt_tokens: usize,
    pub target_id: usize,
    pub alternative_id: usize,
    pub greedy_id: usize,
    pub target_logit: f64,
    pub alternative_logit: f64,
    /// Difference after widening both f32 logits, with no sampling or temperature transform.
    pub target_minus_alternative: f64,
}

fn greedy_id(row: &[f32]) -> usize {
    let mut best = 0;
    for index in 1..row.len() {
        if row[index] > row[best] {
            best = index;
        }
    }
    best
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CausalLmConfig {
    pub vocabulary: usize,
    pub positions: usize,
    pub width: usize,
    pub heads: usize,
    pub layers: usize,
    pub intermediate: usize,
    pub norm_epsilon: f32,
    pub scale_attention: bool,
    pub inverse_layer_scale: bool,
    pub tied_head: bool,
}

#[derive(Debug, Clone, Copy)]
pub struct CausalLmLimits {
    pub max_parameter_elements: usize,
    pub max_activation_elements: usize,
    pub max_attention_pairs: usize,
    pub max_logit_elements: usize,
    pub max_training_checkpoint_elements: usize,
}

impl Default for CausalLmLimits {
    fn default() -> Self {
        Self {
            max_parameter_elements: 200_000_000,
            max_activation_elements: 16_777_216,
            max_attention_pairs: 4_194_304,
            max_logit_elements: 16_777_216,
            max_training_checkpoint_elements: 16_777_216,
        }
    }
}

impl CausalLmLimits {
    pub fn validate(self) -> CausalLmResult<()> {
        for limit in [
            self.max_parameter_elements,
            self.max_activation_elements,
            self.max_attention_pairs,
            self.max_logit_elements,
            self.max_training_checkpoint_elements,
        ] {
            if limit == 0 || limit > isize::MAX as usize / 4 {
                return Err(
                    "causal LM budgets must be positive addressable f32 element counts".into(),
                );
            }
        }
        Ok(())
    }
}

#[derive(Clone, Debug)]
struct Dense {
    weight: PackedB,
    backward_weight: TransposeCache,
    bias: Tensor,
}

impl Dense {
    fn forward(&self, input: &Tensor) -> CausalLmResult<Tensor> {
        Ok(input.matmul_prepacked_bias_with_backend(
            &self.weight,
            self.bias.data(),
            MatmulBackend::CpuSimd,
        )?)
    }
}

#[derive(Clone, Debug)]
struct Norm {
    gamma: Tensor,
    beta: Tensor,
}

impl Norm {
    fn forward(&self, input: &Tensor, epsilon: f32) -> CausalLmResult<Tensor> {
        Ok(input.layer_norm_affine_with_backend(
            &self.gamma,
            &self.beta,
            epsilon,
            LayerNormBackend::Cpu,
        )?)
    }
}

#[derive(Clone, Debug)]
struct DecoderBlock {
    first_norm: Norm,
    qkv: Dense,
    output: Dense,
    second_norm: Norm,
    expand: Dense,
    contract: Dense,
}

/// Full unpadded prefixes with learned absolute positions, pre-norm residual
/// attention/MLP blocks and a vocabulary head. No dropout or base-weight updates.
/// The separate context owns K/V. Clones share frozen parameters, not a foreign framework.
#[derive(Clone, Debug)]
pub struct NativeCausalLm {
    config: CausalLmConfig,
    key_lag: Option<CausalLmKeyLag>,
    limits: CausalLmLimits,
    base_id: String,
    token: Tensor,
    position: Tensor,
    blocks: Vec<DecoderBlock>,
    final_norm: Norm,
    head: PackedB,
    forward_panels: Option<Arc<st_tensor::CpuReadoutPanels>>,
    backward_head: Arc<OnceLock<Result<readout_policy::TrainingHeadPack, String>>>,
    geometry: Option<Arc<NativeGeometryRuntime>>,
    lora: Option<Arc<lora::NativeLoraAdapter>>,
    // Part of base_id, never an optimizer owner or an additional active LoRA.
    frozen_lora: Option<Arc<lora::NativeLoraAdapter>>,
    readout_accumulator: CausalLmReadoutAccumulator,
    forward_storage: CausalLmForwardStorage,
}

fn product(values: &[usize], budget: usize, label: &'static str) -> CausalLmResult<usize> {
    values
        .iter()
        .try_fold(1usize, |n, &v| n.checked_mul(v))
        .filter(|&n| n <= budget)
        .ok_or_else(|| format!("causal LM {label} exceeds budget").into())
}

impl NativeCausalLm {
    /// Import one local GPT-2 safetensors snapshot; not arbitrary remote code or
    /// a generic HF architecture loader. Shape/config admission precedes packing.
    pub fn from_gpt2_json(
        config: &[u8],
        weights: &SafeTensorArchive,
        limits: CausalLmLimits,
    ) -> CausalLmResult<Self> {
        gpt2::load(config, weights, limits)
    }

    /// Import an archive in bounded byte ranges using the output layout in
    /// the GPT-2 config. An untied head is required and counts toward the same
    /// total parameter budget; it is never inferred from a missing tensor.
    /// Header admission precedes the first payload read; payload windows are at most 1 MiB.
    pub async fn from_gpt2_stream<F, Fut>(
        config: &[u8],
        file_len: usize,
        limits: CausalLmLimits,
        archive_limits: crate::weights::WeightLoadLimits,
        read: F,
    ) -> CausalLmResult<Self>
    where
        F: FnMut(std::ops::Range<usize>) -> Fut,
        Fut: std::future::Future<Output = CausalLmResult<Vec<u8>>>,
    {
        Self::from_gpt2_stream_observed(config, file_len, limits, archive_limits, read, |_| Ok(()))
            .await
    }

    /// Like [`Self::from_gpt2_stream`], with cooperative progress and cancellation.
    /// A callback error aborts the import before any model is returned.
    pub async fn from_gpt2_stream_observed<F, Fut, Observe>(
        config: &[u8],
        file_len: usize,
        limits: CausalLmLimits,
        archive_limits: crate::weights::WeightLoadLimits,
        read: F,
        observe: Observe,
    ) -> CausalLmResult<Self>
    where
        F: FnMut(std::ops::Range<usize>) -> Fut,
        Fut: std::future::Future<Output = CausalLmResult<Vec<u8>>>,
        Observe: FnMut(CausalLmGpt2ImportProgress) -> CausalLmResult<()>,
    {
        gpt2::load_stream(
            gpt2::config(config, limits)?,
            file_len,
            limits,
            archive_limits,
            read,
            observe,
            None,
        )
        .await
    }

    /// Import a tied GPT-2 archive from stable, exact byte ranges. The header,
    /// complete model shape and budgets are validated before payload reads.
    /// Payload windows are at most 1 MiB; identity hashes all original bytes.
    pub async fn from_gpt2_tied_stream<F, Fut>(
        config: &[u8],
        file_len: usize,
        limits: CausalLmLimits,
        archive_limits: crate::weights::WeightLoadLimits,
        read: F,
    ) -> CausalLmResult<Self>
    where
        F: FnMut(std::ops::Range<usize>) -> Fut,
        Fut: std::future::Future<Output = CausalLmResult<Vec<u8>>>,
    {
        Self::from_gpt2_tied_stream_observed(config, file_len, limits, archive_limits, read, |_| {
            Ok(())
        })
        .await
    }

    /// The same staged importer, reporting byte and tensor progress at read
    /// boundaries. Returning an error from the observer stops the import and
    /// drops any partial weights. There is no model until all checks pass.
    pub async fn from_gpt2_tied_stream_observed<F, Fut, Observe>(
        config: &[u8],
        file_len: usize,
        limits: CausalLmLimits,
        archive_limits: crate::weights::WeightLoadLimits,
        read: F,
        observe: Observe,
    ) -> CausalLmResult<Self>
    where
        F: FnMut(std::ops::Range<usize>) -> Fut,
        Fut: std::future::Future<Output = CausalLmResult<Vec<u8>>>,
        Observe: FnMut(CausalLmGpt2ImportProgress) -> CausalLmResult<()>,
    {
        let parsed = gpt2::config(config, limits)?;
        if !parsed.0.tied_head {
            return Err("staged GPT-2 import requires tied word embeddings".into());
        }
        gpt2::load_stream(
            parsed,
            file_len,
            limits,
            archive_limits,
            read,
            observe,
            None,
        )
        .await
    }

    pub fn config(&self) -> &CausalLmConfig {
        &self.config
    }

    pub fn readout_accumulator(&self) -> CausalLmReadoutAccumulator {
        self.readout_accumulator
    }

    /// Preserve frozen/geometry storage while explicitly choosing readout arithmetic.
    /// Training and generation checkpoints bind this policy independently of weight identity.
    pub fn with_readout_accumulator(&self, accumulator: CausalLmReadoutAccumulator) -> Self {
        let mut model = self.clone();
        model.readout_accumulator = accumulator;
        model
    }

    pub fn base_model_identity(&self) -> &str {
        &self.base_id
    }

    /// Build-level host attention math, independent of the checkpoint and vocabulary head.
    pub fn host_attention_exp(&self) -> &'static str {
        st_kernel_contracts::attention::HOST_ATTENTION_EXP
    }

    /// Build-level host GELU tanh policy, independent of the checkpoint.
    pub fn host_gelu_tanh(&self) -> &'static str {
        st_kernel_contracts::elementwise::HOST_GELU_TANH
    }

    pub fn geometry_artifact_id(&self) -> Option<&str> {
        self.geometry
            .as_ref()
            .map(|runtime| runtime.artifact().artifact_id())
    }

    pub fn geometry_artifact(&self) -> Option<&GeometryAdapterArtifact> {
        self.geometry.as_ref().map(|runtime| runtime.artifact())
    }

    pub const MAX_GEOMETRY_SITE_BYTES: usize = 64;

    fn supports_geometry_site(&self, path: &str) -> bool {
        self.geometry_history_slot(path).is_some()
    }

    // InferenceBlockCache stores attention, MLP and block-output histories in this order.
    fn geometry_history_slot(&self, path: &str) -> Option<(usize, usize)> {
        if path.len() > Self::MAX_GEOMETRY_SITE_BYTES {
            return None;
        }
        let rest = path.strip_prefix("transformer.h.")?;
        let (layer, slot) = match rest.split_once('.') {
            None => (rest, 2),
            Some((layer, "attn")) => (layer, 0),
            Some((layer, "mlp")) => (layer, 1),
            _ => return None,
        };
        if layer.is_empty()
            || !layer.bytes().all(|b| b.is_ascii_digit())
            || (layer.len() > 1 && layer.starts_with('0'))
        {
            return None;
        }
        let layer = layer.parse::<usize>().ok()?;
        (layer < self.config.layers).then_some((layer, slot))
    }

    /// Move the single attached geometry without changing its weights or recipe.
    /// Multiple placements are never collapsed or implicitly selected.
    pub fn with_single_geometry_at(&self, path: &str) -> CausalLmResult<Self> {
        if !self.supports_geometry_site(path) {
            return Err("unsupported native geometry placement".into());
        }
        let artifact = self
            .geometry_artifact()
            .ok_or("no attached geometry to move")?;
        let [placement] = artifact.record().placements.as_slice() else {
            return Err("moving geometry requires exactly one placement".into());
        };
        if placement.path == path {
            return Ok(self.clone());
        }
        let mut record = artifact.record().clone();
        record.placements[0].path = path.to_owned();
        self.with_geometry(GeometryAdapterArtifact::create(record)?)
    }

    /// Attach existing native recipes at GPT-2-compatible branch output paths:
    /// transformer.h.N.attn, transformer.h.N.mlp, or transformer.h.N.
    /// No placements are ignored and the frozen checkpoint identity must match.
    pub fn with_geometry(&self, artifact: GeometryAdapterArtifact) -> CausalLmResult<Self> {
        if artifact.record().base_model_identity != self.base_id {
            return Err("geometry belongs to a different native base model".into());
        }
        let runtime = NativeGeometryRuntime::new(artifact);
        for placement in &runtime.artifact().record().placements {
            if !self.supports_geometry_site(&placement.path) {
                return Err(
                    format!("unsupported native geometry placement: {}", placement.path).into(),
                );
            }
            let (width, _) = runtime.sequence_dimensions(&placement.path, [1, 1])?;
            if let Some((route, _)) = placement.recipe.value_gate() {
                if !placement.path.ends_with(".mlp")
                    || matches!(route,crate::geometry_artifact::AttentionValueRoute::Fixed {position} if position as usize >= self.config.positions)
                {
                    return Err(
                        "attention value gate requires an MLP site and an addressable position"
                            .into(),
                    );
                }
            }
            if width != self.config.width {
                return Err("geometry feature width differs from the native model".into());
            }
        }
        let mut next = self.clone();
        next.geometry = Some(Arc::new(runtime));
        next.validate_adaptation_placement()?;
        Ok(next)
    }

    /// Validate work before a binding extracts token IDs or any activation is allocated.
    pub fn input_count(&self, shape: [usize; 2], last_only: bool) -> CausalLmResult<usize> {
        let rows = self.context_input_count(shape)?;
        self.logit_count(if last_only { shape[0] } else { rows })?;
        Ok(rows)
    }

    fn logit_count(&self, rows: usize) -> CausalLmResult<usize> {
        product(
            &[rows, self.config.vocabulary],
            self.limits.max_logit_elements,
            "logits",
        )
    }

    fn full_attention_pairs(
        &self,
        shape: [usize; 2],
        budget: usize,
        label: &'static str,
    ) -> CausalLmResult<usize> {
        self.attention_pairs_through(shape, self.config.layers, budget, label)
    }

    fn attention_pairs_through(
        &self,
        [batch, steps]: [usize; 2],
        blocks: usize,
        budget: usize,
        label: &'static str,
    ) -> CausalLmResult<usize> {
        product(
            &[blocks, batch, self.config.heads, steps, steps],
            budget,
            label,
        )
    }

    fn context_input_count(&self, shape: [usize; 2]) -> CausalLmResult<usize> {
        self.qkv_input_count(shape, self.config.layers)
    }

    // Charge QKV even at layer zero, but only charge attention, MLP and
    // post-attention geometry for blocks executed in full.
    fn qkv_input_count(&self, shape: [usize; 2], blocks: usize) -> CausalLmResult<usize> {
        let [batch, steps] = shape;
        let c = &self.config;
        if batch == 0 || steps == 0 || steps > c.positions {
            return Err(
                "native causal LM requires nonempty full prefixes within position capacity".into(),
            );
        }
        let rows = product(&shape, self.limits.max_activation_elements, "token rows")?;
        product(
            &[rows, c.width, 3],
            self.limits.max_activation_elements,
            "QKV activations",
        )?;
        if blocks == 0 {
            return Ok(rows);
        }
        product(
            &[rows, c.intermediate],
            self.limits.max_activation_elements,
            "MLP activations",
        )?;
        self.attention_pairs_through(
            shape,
            blocks,
            self.limits.max_attention_pairs,
            "total attention pairs",
        )?;
        if let Some(runtime) = &self.geometry {
            for placement in &runtime.artifact().record().placements {
                if blocks < c.layers
                    && self
                        .geometry_history_slot(&placement.path)
                        .is_some_and(|(layer, _)| layer >= blocks)
                {
                    continue;
                }
                runtime.sequence_dimensions(&placement.path, shape)?;
            }
        }
        Ok(rows)
    }

    pub fn forward(
        &self,
        input_ids: &[usize],
        shape: [usize; 2],
        last_only: bool,
    ) -> CausalLmResult<NdTensor> {
        let logits = self.logits(input_ids, shape, last_only)?;
        Ok(logits.into_nd()?.reshape(&[
            shape[0],
            if last_only { 1 } else { shape[1] },
            self.config.vocabulary,
        ])?)
    }

    /// A [1, vocabulary] host tensor from the last position, without an N-D readback.
    pub fn next_token_logits(&self, prompt_ids: &[usize]) -> CausalLmResult<Tensor> {
        self.logits(prompt_ids, [1, prompt_ids.len()], true)
    }

    pub fn next_token_ids(
        &self,
        input_ids: &[usize],
        shape: [usize; 2],
    ) -> CausalLmResult<Vec<usize>> {
        let logits = self.logits(input_ids, shape, true)?;
        Ok(logits
            .data()
            .chunks_exact(self.config.vocabulary)
            .map(greedy_id)
            .collect())
    }

    fn check_contrast_candidates(
        &self,
        target_id: usize,
        alternative_id: usize,
    ) -> CausalLmResult<()> {
        if target_id == alternative_id || target_id.max(alternative_id) >= self.config.vocabulary {
            return Err("next-token contrast requires two distinct in-vocabulary IDs".into());
        }
        Ok(())
    }

    /// Check the candidate IDs and shape before a client copies the prompt.
    pub fn next_token_contrast_input_count(
        &self,
        prompt_tokens: usize,
        target_id: usize,
        alternative_id: usize,
    ) -> CausalLmResult<usize> {
        self.check_contrast_candidates(target_id, alternative_id)?;
        self.input_count([1, prompt_tokens], true)
    }

    pub fn next_token_score_input_count(
        &self,
        prompt_tokens: usize,
        target_id: usize,
    ) -> CausalLmResult<usize> {
        TargetClassScore::validate_domain(self.config.vocabulary, target_id)?;
        self.input_count([1, prompt_tokens], true)
    }

    /// One readout of the prompt's final position, without feeding the target or copying the
    /// full vocabulary to the caller. Ties, rank, margin and NLL use tensor classification.
    pub fn next_token_score(
        &self,
        prompt_ids: &[usize],
        target_id: usize,
    ) -> CausalLmResult<TargetClassScore> {
        TargetClassScore::validate_domain(self.config.vocabulary, target_id)?;
        let logits = self.next_token_logits(prompt_ids)?;
        Ok(TargetClassScore::from_logits(logits.data(), target_id)?)
    }

    /// Inspect one unpadded prompt. Neither candidate is appended to the input.
    /// The greedy choice is over the entire vocabulary; ties keep the lowest ID.
    pub fn next_token_contrast(
        &self,
        prompt_ids: &[usize],
        target_id: usize,
        alternative_id: usize,
    ) -> CausalLmResult<CausalLmTokenContrast> {
        self.check_contrast_candidates(target_id, alternative_id)?;
        let logits = self.next_token_logits(prompt_ids)?;
        Ok(Self::contrast_row(
            logits.data(),
            prompt_ids.len(),
            target_id,
            alternative_id,
        ))
    }

    fn contrast_row(
        row: &[f32],
        prompt_tokens: usize,
        target_id: usize,
        alternative_id: usize,
    ) -> CausalLmTokenContrast {
        let target_logit = f64::from(row[target_id]);
        let alternative_logit = f64::from(row[alternative_id]);
        CausalLmTokenContrast {
            prompt_tokens,
            target_id,
            alternative_id,
            greedy_id: greedy_id(row),
            target_logit,
            alternative_logit,
            target_minus_alternative: target_logit - alternative_logit,
        }
    }

    /// Mean teacher-forced next-token NLL for B independent windows of T+1 IDs.
    /// Labels are shifted within each row only; all shifted targets participate.
    pub fn next_token_loss(&self, windows: &[usize], shape: [usize; 2]) -> CausalLmResult<f32> {
        self.next_token_loss_with_objective(windows, shape, None, CausalLmObjective::default())
    }

    fn logits(&self, ids: &[usize], shape: [usize; 2], last_only: bool) -> CausalLmResult<Tensor> {
        self.input_count(shape, last_only)?;
        self.logits_from_hidden(self.decode_hidden(ids, shape)?, shape, last_only)
    }

    fn logits_from_hidden(
        &self,
        hidden: Tensor,
        shape: [usize; 2],
        last_only: bool,
    ) -> CausalLmResult<Tensor> {
        let [batch, steps] = shape;
        let hidden = if last_only {
            hidden.gather_rows(&(0..batch).map(|b| (b + 1) * steps - 1).collect::<Vec<_>>())?
        } else {
            hidden
        };
        let normalized = self.final_norm.forward(&hidden, self.config.norm_epsilon)?;
        self.project_readout(&normalized)
    }

    fn decode_hidden(&self, ids: &[usize], shape: [usize; 2]) -> CausalLmResult<Tensor> {
        self.forward_blocks(self.embed(ids, shape)?, shape, 0..self.blocks.len())
    }

    fn forward_blocks(
        &self,
        mut hidden: Tensor,
        shape: [usize; 2],
        blocks: std::ops::Range<usize>,
    ) -> CausalLmResult<Tensor> {
        for index in blocks {
            hidden = self
                .run_block(index, hidden, shape, decoder::BlockPass::Forward)?
                .output;
        }
        Ok(hidden)
    }
}
