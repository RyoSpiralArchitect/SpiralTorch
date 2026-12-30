// SPDX-License-Identifier: AGPL-3.0-or-later
// © 2025 Ryo ∴ SpiralArchitect (kishkavsesvit@icloud.com)
// Part of SpiralTorch — Licensed under AGPL-3.0-or-later.
// Unauthorized derivative works or closed redistribution prohibited under AGPL §13.

//! High-level neural module API built on top of SpiralTorch primitives.
//!
//! This crate offers a lightweight `nn.Module` style surface that keeps the
//! stack entirely in Rust while remaining fully compatible with the hypergrad
//! tape and SpiralK planners.

#[cfg(test)]
pub(crate) fn test_global_state_lock() -> std::sync::MutexGuard<'static, ()> {
    static LOCK: std::sync::OnceLock<std::sync::Mutex<()>> = std::sync::OnceLock::new();
    LOCK.get_or_init(|| std::sync::Mutex::new(()))
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
}

#[cfg(all(test, feature = "wgpu"))]
pub(crate) fn test_backend_policy(
    caps: st_core::backend::device_caps::DeviceCaps,
    tensor_util_wgpu_min_values: usize,
) -> st_core::backend::execution_plan::BackendPolicy {
    use st_core::backend::execution_plan::{AcceleratorFallback, ExecutionConfig};

    st_core::backend::execution_plan::BackendPolicy::from_device_caps_with_config(
        caps,
        ExecutionConfig::new(AcceleratorFallback::Allow, tensor_util_wgpu_min_values),
    )
}

pub mod causal_lm;
pub mod cloud;
pub mod dataset;
pub mod discovery;
pub mod execution;
pub mod geometry_artifact;
pub mod geometry_runtime;
pub mod gnn;
#[cfg(feature = "golden")]
pub mod golden;
mod golden_barycenter;
pub mod highlevel;
pub mod injector;
pub mod io;
pub mod language;
pub mod language_supervision;
pub mod language_windows;
pub mod layers;
pub mod lightning;
pub mod loss;
pub mod mixed_precision;
pub mod module;
pub mod optim;
pub mod plan;
pub mod query_mixture;
pub mod resident;
pub mod roundtable;
pub mod schedule;
pub mod trainer;
pub mod weights;
pub mod z_rba;
pub mod zspace_coherence;

pub use dataset::{from_vec as dataset_from_vec, BatchIter, DataLoader, Dataset};
pub use discovery::{
    ModuleCategory, ModuleDiscoveryRegistry, ModuleMetadata, ModulePipelineBuilder,
};
pub use execution::{
    current_accelerator_fallback, current_attention_backend, current_backend_policy,
    current_layer_norm_backend, current_matmul_backend, current_prepacked_matmul_backend,
    current_softmax_backend, current_tensor_util_backend, current_tensor_util_backend_for_values,
    push_backend_policy, AcceleratorFallback, BackendPolicy, BackendPolicyGuard, ExecutionConfig,
    RuntimeExecutionContext, RuntimeExecutionPlanError, RuntimeExecutionPlanPayload,
    TrainerExecutionContext,
};
pub use gnn::{
    embed_into_biome, flows_to_canvas_tensor, flows_to_canvas_tensor_with_shape,
    fold_into_roundtable, fold_with_band_energy, AggregationReducer, GraphActivation, GraphBatch,
    GraphBatchReadoutEntry, GraphBatchReadoutErrorEntry, GraphBatchReadoutErrorTrace,
    GraphBatchReadoutTrace, GraphConsensusBridge, GraphConsensusDigest, GraphContext,
    GraphContextBuilder, GraphLayerSpec, GraphMonadExport, GraphNormalization, GraphReadout,
    NeighborhoodAggregation, QuadBandEnergy, RoundtableBandInfluence, RoundtableBandSignal,
    ZSpaceGraphBatchRegressor, ZSpaceGraphConvolution, ZSpaceGraphNetwork,
    ZSpaceGraphNetworkBuilder, ZSpaceGraphRegressor,
};
#[cfg(all(feature = "golden", feature = "kdsl"))]
pub use golden::golden_barycenter_adaptation_session;
#[cfg(feature = "golden")]
pub use golden::{
    golden_barycenter_execution_signature, validate_golden_barycenter_output, CouncilDigest,
    CouncilEvidence, GoldenBarycenterReceipt, GoldenBlackcatPulse, GoldenCooperativeDirective,
    GoldenCouncilSnapshot, GoldenEpochReport, GoldenRetriever, GoldenRetrieverConfig,
    GoldenSelfRewriteConfig, GoldenTrainedWorker, GoldenTrainingOutput, GoldenWorkerEpoch,
    GOLDEN_BARYCENTER_CANDIDATE_CONTRACT_VERSION, GOLDEN_BARYCENTER_DEFAULT_ATOL,
    GOLDEN_BARYCENTER_DEFAULT_RTOL,
};
pub use highlevel::{BarycenterConfig, DifferentialTrace, SpiralSession, SpiralSessionBuilder};
pub use injector::Injector;
pub use io::{
    load_bincode, load_json, load_state_dict_bincode, load_state_dict_json, save_bincode,
    save_json, save_state_dict_bincode, save_state_dict_json,
};
pub use language::entropy as desire_entropy;
pub use language::{
    constant, warmup, ConceptHint, DesireAutomatedStep, DesireAutomation, DesireAvoidanceReport,
    DesireChannelSink, DesireGraphBridge, DesireGraphEvent, DesireGraphSummary, DesireLagrangian,
    DesireLogRecord, DesireLogReplay, DesireLogbook, DesirePhase, DesirePipeline,
    DesirePipelineBuilder, DesirePipelineEvent, DesirePipelineSink, DesireRewriteTrigger,
    DesireRoundtableBridge, DesireRoundtableEvent, DesireRoundtableImpulse,
    DesireRoundtableSummary, DesireSchedule, DesireSolution, DesireTelemetryBundle,
    DesireTelemetrySink, DesireTrainerBridge, DesireTrainerEvent, DesireTrainerSummary,
    DesireTriggerBuffer, DesireTriggerEvent, DesireWeights, DistanceMatrix, EntropicGwSolver,
    GeometryBiasConfig, GeometryBiasContext, GeometryBiasMetrics, GeometryBiasSnapshot,
    GeometryBiasUpdate, GeometryCoherenceSample, LanguagePipeline, LanguagePipelineBuilder,
    MaxwellDesireBridge, NarrativeHint, NarrativeSummary, PipelineError, PipelineResult,
    RepressionField, SemanticBridge, SparseKernel, SymbolGeometry, TemperatureController,
};
#[cfg(feature = "psi")]
pub use language::{DesirePsiBridge, DesirePsiEvent, DesirePsiSummary};
pub use layers::channel_affine::{
    ChannelAffineKernel, ChannelAffineLearningBatch, ChannelAffineVjp,
};
pub use layers::conv::{AvgPool2d, Conv1d, Conv2d, Conv3d, Conv4d, Conv6da, MaxPool2d};
pub use layers::linear::Linear;
pub use layers::lora_linear::LoraLinear;
pub use layers::sequential::Sequential;
pub use layers::wave_gate::{
    WaveGate, WaveGateConditioning, WaveGateKernel, WaveGateLearningBatch, WaveGateVjp,
};
pub use layers::wave_rnn::WaveRnn;
pub use layers::zspace_projector::ZSpaceProjector;
pub use layers::{
    BatchNorm1d, Dropout, Embedding, Gelu, HamiltonJacobiAudit, HamiltonJacobiBackwardAudit,
    HamiltonJacobiConfig, HamiltonJacobiFlow, HamiltonJacobiTensorBackward,
    HamiltonJacobiTensorStep, KleinGordonAudit, KleinGordonBackwardAudit, KleinGordonConfig,
    KleinGordonPropagation, KleinGordonTensorBackward, KleinGordonTensorStep, LayerNorm, Lstm,
    Relu, Scaler, StochasticSchrodingerAudit, StochasticSchrodingerBackwardAudit,
    StochasticSchrodingerConfig, StochasticSchrodingerLayer, ToposGateLayout, ToposResonator,
    ToposResonatorAudit, ToposResonatorBackwardAudit, ToposResonatorConfig,
    ToposResonatorTensorBackward, ToposResonatorTensorStep, ZRelativityModule, ZSpaceBatchNorm1d,
    ZSpaceBatchNormTelemetry, ZSpaceCoherenceScan, ZSpaceCoherenceWaveBlock, ZSpaceLayerNorm,
    ZSpaceLayerNormTelemetry, ZSpaceMixer,
};
pub use lightning::{
    LightningBuilder, LightningConfig, LightningConfigBuilder, LightningEpoch, LightningReport,
    LightningStage, LightningStageReport, SpiralLightning,
};
pub use loss::{
    CategoricalCrossEntropy, ChoiceOrbitCrossEntropy, CrossEntropyWithLogits,
    HyperbolicCrossEntropy, Loss, MeanSquaredError,
};
pub use module::{Module, Parameter};
pub use optim::{
    LocalLearningRateAdapter, LrScheduler, OptimizerMode, SpectralLrAdapter,
    SpectralLrAdapterState, WarmupCosineScheduler, ZSpaceOptimizer, ZSpaceOptimizerState,
    ZSpaceParameterControlReceipt, ZSpaceParameterOptimizer, ZSpaceParameterOptimizerState,
};
pub use plan::RankPlanner;
pub use roundtable::{
    simulate_proposal_locally, BlackcatModerator, BlackcatScore, DistConfig, DistMode,
    GlobalProposal, HeurOp, HeurOpKind, HeurOpLog, MetaConductor, MetaSummary, ModeratorMinutes,
    OutcomeBand, RoundtableGnnBridge, RoundtableNode,
};
pub use schedule::{
    BandEnergy, GradientBands, RoundtableConfig, RoundtableExecutionContextError,
    RoundtableSchedule,
};
pub use st_core::runtime::blackcat::{
    BlackCatRuntime, BlackcatRuntimeStats, ChoiceGroups, StepMetrics,
};
#[cfg(feature = "selfsup")]
pub use trainer::selfsup::{
    InfoNCEConfig, InfoNCEEpochMetrics, SelfSupBatch, SelfSupEpoch, SelfSupEpochReport,
    SelfSupEpochTelemetry, SelfSupObjective, SelfSupPlanReport, SelfSupStage, SelfSupStageReport,
};
pub use trainer::{
    EpochStats, EpochTensorBackendStats, ModuleTrainer, SoftLogicConfig, SpectralAdjustmentMetrics,
    SpectralLearningRatePolicy, TextInfusionEvery, TextInfusionMode, TrainerAccumulatorSyncStats,
    TrainerCheckpointError, TrainerOptimizerState, TrainingEpochStats, TrainingRunConfig,
    TrainingRunReport,
};
pub use z_rba::{
    AttentionTelemetry as ZAttentionTelemetry, BetaGate, BetaGateConfig, BetaGateSample, CovHead,
    CovHeadTelemetry, ReliabilityBin as ZReliabilityBin, SimpleZFrame, ZCov, ZIndex,
    ZMetricWeights, ZRBAConfig, ZRBAMetrics, ZRBATelemetry, ZTelemetryBundle, ZTensor, ZRBA,
};
#[cfg(feature = "psi")]
pub use zspace_coherence::BranchPsiReading;
pub use zspace_coherence::{
    coherence_relation_tensor, heatmaps_to_zpulses, is_swap_invariant, run_multibranch_demo,
    run_zspace_learning_pass, ArnoldTongueSummary, BackendCapabilities, BranchAtlasFragment,
    CircleLockMapConfig, CoherenceBackend, CoherenceEngine, CoherenceLabel, CoherenceObservation,
    CoherenceSignature, DomainConcept, DomainLinguisticProfile, HeatmapAnalytics, HeatmapResult,
    LinguisticChannelReport, LinguisticContour, MellinBasis, MetaMembConfig, MetaMembSampler,
    PreDiscardPolicy, PreDiscardRegulator, PsiBranchState, PsiSynchroConfig, PsiSynchroPulse,
    PsiSynchroResult, PsiTelemetryConfig, SyncState, SynchroBus, SynchroEvent,
    ZSpaceCoherenceClassificationPayload, ZSpaceCoherenceClassificationPolicy,
    ZSpaceCoherenceControlPayload, ZSpaceCoherenceDistributionSummary,
    ZSpaceCoherenceDistributionWitness, ZSpaceCoherenceSequencer, ZSpaceTextVae, ZSpaceTrace,
    ZSpaceTraceConfig, ZSpaceTraceDecodeError, ZSpaceTraceEvent, ZSpaceTraceRecord,
    ZSpaceTraceRecorder, ZSpaceVae, ZSpaceVaeBatchStats, ZSpaceVaeOptimizerKind, ZSpaceVaeState,
    ZSpaceVaeStats,
};
#[cfg(feature = "golden")]
pub use zspace_coherence::{heatmaps_to_golden_telemetry, PsiGoldenTelemetry};

pub use mixed_precision::{autocast_enabled, AutocastGuard, GradScaler};
pub use st_core::telemetry::chrono::{ChronoFrame, ChronoSummary, ChronoTimeline};
pub use st_tensor::topos::OpenCartesianTopos;
pub use st_tensor::{
    AmegaHypergrad, ComplexTensor, LanguageWaveEncoder, PureResult, Tensor, TensorError,
};
pub use st_text::{ResonanceNarrative, TextResonator};
