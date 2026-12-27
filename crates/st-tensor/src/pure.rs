// SPDX-License-Identifier: AGPL-3.0-or-later
// © 2025 Ryo ∴ SpiralArchitect (kishkavsesvit@icloud.com)
// Part of SpiralTorch — Licensed under AGPL-3.0-or-later.
// Unauthorized derivative works or closed redistribution prohibited under AGPL §13.

//! Pure Rust tensor, complex wave, and non-Euclidean learning primitives with
//! only lightweight external dependencies.
//!
//! The goal of this module is to offer a pragmatic starting point for
//! high-dimensional experimentation that **does not rely on PyTorch, NumPy, or
//! any other native bindings**. Everything here is written in safe Rust so it
//! can serve as a foundation for a fully independent learning stack that stays
//! responsive even when the surrounding platform is sandboxed.

pub mod differential;
pub mod fractal;
pub mod measure;
mod poincare;
pub mod python;
mod readout_panels;
mod realgrad_checkpoint;
pub use realgrad_checkpoint::Coordinates as CheckpointCoordinates;
pub mod topos;
pub mod wasm_canvas;
mod wide_matmul;

pub use readout_panels::CpuReadoutPanels;

pub use self::differential::{
    DifferentialResonance, FunctorDifferential, HomotopyDifferential, InfinityDifferential,
    RecursiveDifferential, SpiralDifferential,
};
pub use self::measure::{
    nirt_weight_update, tesla_tail_spectrum, z_space_barycenter, z_space_barycenter_guarded,
    BarycenterIntermediate, TeslaTail, TeslaTailLine, ZSpaceBarycenter,
};
pub use self::topos::{
    topos_optimizer_gradient_bias_amplitude, topos_optimizer_gradient_bias_basis,
    topos_optimizer_gradient_clip_threshold, GraphGuardProfile, GraphGuardReport,
    LawvereTierneyGuard, ModalityProfile, MultiModalAtlas, MultiModalBiome, MultiModalToposGuard,
    OpenCartesianTopos, OpenCartesianToposCheckpoint, RewardBoundary, RewardBoundarySignal,
    RewriteMonad, TensorBiome, ToposAtlas, ToposControlPlanOptions, ToposControlSignal,
    ToposControlSignalInput, ToposControlSignalPayload, ToposInferenceHints,
    ToposInferenceHintsInput, ToposInferenceHintsPayload, ToposInferencePlan,
    ToposInferencePlanOptions, ToposInferencePlanPayload, ToposOptimizerApplicationPayload,
    ToposOptimizerGradientStep, ToposOptimizerSnapshotPayload, ToposOptimizerStateCheckpoint,
    ToposOptimizerStateControl, ToposRuntimeMode, ToposRuntimeProfile, ToposRuntimeProfileInput,
    ToposRuntimeProfilePayload, ToposRuntimeRoute, ToposRuntimeRoutePayload,
    ToposRuntimeRouteScores, ToposRuntimeRouteScoresPayload, ToposTrainingHints,
    ToposTrainingHintsInput, ToposTrainingHintsPayload, ToposTrainingPlan,
    ToposTrainingPlanPayload, ToposZSpaceProjection, ToposZSpaceProjectionOptions,
    ToposZSpaceProjectionPayload, ZBox, ZBoxSite, TOPOS_CONTROL_SIGNAL_CONTRACT_VERSION,
    TOPOS_CONTROL_SIGNAL_KIND, TOPOS_CONTROL_SIGNAL_SEMANTIC_BACKEND,
    TOPOS_CONTROL_SIGNAL_SEMANTIC_OWNER, TOPOS_OPTIMIZER_GRADIENT_BIAS_BASIS_DIM,
    TOPOS_OPTIMIZER_GRADIENT_BIAS_NORMALIZATION, TOPOS_OPTIMIZER_GRADIENT_BIAS_RULE,
    TOPOS_OPTIMIZER_GRADIENT_CLIP_NORMALIZATION, TOPOS_OPTIMIZER_GRADIENT_CLIP_RULE,
    TOPOS_OPTIMIZER_MOMENTUM_RULE, TOPOS_OPTIMIZER_SNAPSHOT_CONTRACT_VERSION,
    TOPOS_OPTIMIZER_SNAPSHOT_KIND, TOPOS_OPTIMIZER_SNAPSHOT_MAX_SEQUENCE,
    TOPOS_OPTIMIZER_SNAPSHOT_SEMANTIC_BACKEND, TOPOS_OPTIMIZER_SNAPSHOT_SEMANTIC_OWNER,
    TOPOS_RUNTIME_ROUTE_CONTRACT_VERSION, TOPOS_RUNTIME_ROUTE_KIND,
    TOPOS_RUNTIME_ROUTE_SEMANTIC_BACKEND, TOPOS_RUNTIME_ROUTE_SEMANTIC_OWNER,
    TOPOS_ZSPACE_PROJECTION_BASE_GRADIENT_DIM, TOPOS_ZSPACE_PROJECTION_CONTRACT_VERSION,
    TOPOS_ZSPACE_PROJECTION_GRADIENT_BASIS, TOPOS_ZSPACE_PROJECTION_GRADIENT_CHANNELS,
    TOPOS_ZSPACE_PROJECTION_GRADIENT_FORMULA, TOPOS_ZSPACE_PROJECTION_KIND,
    TOPOS_ZSPACE_PROJECTION_MAX_GRADIENT_DIM, TOPOS_ZSPACE_PROJECTION_SEMANTIC_BACKEND,
    TOPOS_ZSPACE_PROJECTION_SEMANTIC_OWNER,
};

#[cfg(feature = "hip")]
use crate::backend::hip_dense;
#[cfg(feature = "wgpu_dense")]
use crate::backend::wgpu_dense;
use crate::backend::{cpu_dense, faer_dense};
use crate::dlpack::{
    self, DLDevice, DLDeviceType, DLManagedTensor, DLManagedTensorVersioned, DlpackCopyPolicy,
    DlpackExportOptions, DlpackProtocol, ExportData, ForeignTensor, ManagedTensor,
};
#[cfg(test)]
use crate::dlpack::{drop_exported_state, DLDataType, DLDataTypeCode, DLTensor};
use crate::execution::{
    emit_tensor_execution_receipt, prepare_tensor_execution, PreparedTensorExecution,
    TensorExecutionCompletion, TensorExecutionFallback,
};
use crate::execution_capability::{
    TensorExecutionBackend, TensorExecutionWorkload, TensorUtilOperation,
};
use crate::hardmax::{HardmaxBackend, HardmaxFusionPlan, HardmaxFusionResult, HardmaxMode};
use crate::memory::{
    aligned_from_slice, aligned_from_vec, aligned_with_capacity, aligned_zeroed, is_ptr_aligned,
    AlignedVec,
};
use core::fmt;
use rand::distributions::{Distribution, Uniform};
use rand::rngs::StdRng;
#[allow(unused_imports)]
use rand_distr::StandardNormal;
use rayon::{current_num_threads, prelude::*};
use serde::{Deserialize, Serialize};
use spiral_config::determinism;
use std::cell::{Cell, RefCell};
use std::convert::TryFrom;
use std::error::Error;
use std::f32::consts::PI;
#[cfg(test)]
use std::ffi::c_void;
use std::mem;
use std::ops::{Deref, DerefMut};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Weak};

/// Result alias used throughout the pure module.
pub type PureResult<T> = Result<T, TensorError>;

/// Errors emitted by tensor and wave utilities.
#[derive(Clone, Debug, PartialEq)]
pub enum TensorError {
    /// A tensor constructor received an invalid shape.
    InvalidDimensions { rows: usize, cols: usize },
    /// Data provided to a constructor or operator does not match the tensor shape.
    DataLength { expected: usize, got: usize },
    /// An operator was asked to combine tensors of incompatible shapes.
    ShapeMismatch {
        left: (usize, usize),
        right: (usize, usize),
    },
    /// Reverse-mode autodiff needs an explicit seed for non-scalar outputs.
    NonScalarBackward { rows: usize, cols: usize },
    /// A value that must be strictly negative curvature was not.
    NonHyperbolicCurvature { curvature: f32 },
    /// Temperature must stay positive for wave encoders.
    NonPositiveTemperature { temperature: f32 },
    /// Learning rate must be positive for hypergrad optimizers.
    NonPositiveLearningRate { rate: f32 },
    /// Coherence weights that scale fractal relations must stay positive.
    NonPositiveCoherence { coherence: f32 },
    /// Tension weights that soften relations must stay positive.
    NonPositiveTension { tension: f32 },
    /// Topos tolerance must stay positive to avoid degeneracy.
    NonPositiveTolerance { tolerance: f32 },
    /// Topos saturation window must stay positive.
    NonPositiveSaturation { saturation: f32 },
    /// Tensor biome weights must stay positive when accumulating shoots.
    NonPositiveWeight { weight: f32 },
    /// Computation received an empty input which would otherwise trigger a panic.
    EmptyInput(&'static str),
    /// Weighted Z-space barycenter collapsed because the total KL + entropy temperature vanished.
    DegenerateBarycenter { effective_weight: f32 },
    /// Attempted to load or update a parameter that was missing from the state dict.
    MissingParameter { name: String },
    /// Wrapper around I/O failures when persisting or restoring tensors.
    IoError { message: String },
    /// Wrapper around serde failures when deserialising tensors.
    SerializationError { message: String },
    /// A helper expected matching curvature parameters but received different values.
    CurvatureMismatch { expected: f32, got: f32 },
    /// Numeric guard detected a non-finite value that would otherwise propagate NaNs.
    NonFiniteValue { label: &'static str, value: f32 },
    /// The requested tensor volume exceeds the configured open-cartesian topos boundary.
    TensorVolumeExceeded {
        label: &'static str,
        volume: usize,
        max_volume: usize,
    },
    /// Loop detection tripped for an open-cartesian topos traversal.
    LoopDetected { depth: usize, max_depth: usize },
    /// A bounded probability projection cannot place unit mass on the active support.
    ProbabilityProjectionInfeasible {
        active_values: usize,
        density_min: f32,
        density_max: f32,
    },
    /// The conjugate-gradient operator violated the positive-definite contract.
    ConjugateGradientBreakdown { iteration: usize, denominator: f64 },
    /// Conjugate gradient solver could not reach the requested tolerance.
    ConjugateGradientDiverged { residual: f64, tolerance: f64 },
    /// Execution failed on an accelerator backend.
    BackendFailure {
        backend: &'static str,
        message: String,
    },
    /// Porosity parameters must stay within [0, 1].
    PorosityOutOfRange { porosity: f32 },
    /// Generic configuration violation for pure-language helpers.
    InvalidValue { label: &'static str },
    /// The tensor orientation is not supported by the requested computation.
    UnsupportedLayout { label: &'static str },
    /// Interoperability bridge encountered an unsupported or malformed DLPack tensor.
    DlpackError { message: String },
    /// The requested interchange protocol cannot preserve storage without a copy.
    DlpackCopyRequired,
    /// Generic error with a custom message.
    Generic(String),
}

impl fmt::Display for TensorError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            TensorError::InvalidDimensions { rows, cols } => {
                write!(f, "invalid tensor dimensions ({rows} x {cols})")
            }
            TensorError::DataLength { expected, got } => {
                write!(f, "data length mismatch: expected {expected}, got {got}")
            }
            TensorError::ShapeMismatch { left, right } => {
                write!(
                    f,
                    "shape mismatch: left={:?}, right={:?} cannot be combined",
                    left, right
                )
            }
            TensorError::NonScalarBackward { rows, cols } => {
                write!(
                    f,
                    "backward() requires a scalar 1 x 1 output; received {rows} x {cols}; use backward_with_grad() with an explicit output gradient for a vector-Jacobian product"
                )
            }
            TensorError::NonHyperbolicCurvature { curvature } => {
                write!(
                    f,
                    "hyperbolic operations require negative curvature; received {curvature}"
                )
            }
            TensorError::NonPositiveTemperature { temperature } => {
                write!(
                    f,
                    "language wave encoder temperature must be positive, got {temperature}"
                )
            }
            TensorError::NonPositiveLearningRate { rate } => {
                write!(f, "learning rate must be positive, got {rate}")
            }
            TensorError::NonPositiveCoherence { coherence } => {
                write!(f, "coherence must be positive, got {coherence}")
            }
            TensorError::NonPositiveTension { tension } => {
                write!(f, "tension must be positive, got {tension}")
            }
            TensorError::NonPositiveTolerance { tolerance } => {
                write!(f, "tolerance must be positive, got {tolerance}")
            }
            TensorError::NonPositiveSaturation { saturation } => {
                write!(f, "saturation window must be positive, got {saturation}")
            }
            TensorError::NonPositiveWeight { weight } => {
                write!(f, "tensor biome weight must be positive, got {weight}")
            }
            TensorError::EmptyInput(label) => {
                write!(f, "{label} must not be empty for this computation")
            }
            TensorError::DegenerateBarycenter { effective_weight } => {
                write!(
                    f,
                    "z-space barycenter degenerates when the total weight temperature ({effective_weight}) is non-positive"
                )
            }
            TensorError::CurvatureMismatch { expected, got } => {
                write!(
                    f,
                    "curvature mismatch: expected {expected} but pipeline reports {got}"
                )
            }
            TensorError::NonFiniteValue { label, value } => {
                write!(f, "non-finite value detected for {label}: {value}")
            }
            TensorError::MissingParameter { name } => {
                write!(f, "missing parameter '{name}' while loading module state")
            }
            TensorError::IoError { message } => {
                write!(f, "i/o error while handling tensor data: {message}")
            }
            TensorError::SerializationError { message } => {
                write!(
                    f,
                    "serialization error while handling tensor data: {message}"
                )
            }
            TensorError::TensorVolumeExceeded {
                label,
                volume,
                max_volume,
            } => {
                write!(
                    f,
                    "tensor '{label}' volume {volume} exceeds open-cartesian capacity {max_volume}"
                )
            }
            TensorError::LoopDetected { depth, max_depth } => {
                write!(
                    f,
                    "topos traversal depth {depth} exceeded loop-free ceiling {max_depth}"
                )
            }
            TensorError::ProbabilityProjectionInfeasible {
                active_values,
                density_min,
                density_max,
            } => {
                write!(
                    f,
                    "cannot project unit probability mass across {active_values} active values within [{density_min}, {density_max}]"
                )
            }
            TensorError::ConjugateGradientBreakdown {
                iteration,
                denominator,
            } => {
                write!(
                    f,
                    "conjugate gradient lost its positive-definite direction at iteration {iteration} (p^T A p = {denominator})"
                )
            }
            TensorError::ConjugateGradientDiverged {
                residual,
                tolerance,
            } => {
                write!(
                    f,
                    "conjugate gradient residual {residual} failed to reach tolerance {tolerance}"
                )
            }
            TensorError::BackendFailure { backend, message } => {
                write!(f, "{backend} backend failure: {message}")
            }
            TensorError::PorosityOutOfRange { porosity } => {
                write!(f, "porosity must lie in [0, 1]; received {porosity}")
            }
            TensorError::InvalidValue { label } => {
                write!(f, "invalid value: {label}")
            }
            TensorError::UnsupportedLayout { label } => {
                write!(
                    f,
                    "requested operation requires a different tensor layout ({label})"
                )
            }
            TensorError::DlpackError { message } => {
                write!(f, "dlpack error: {message}")
            }
            TensorError::DlpackCopyRequired => {
                write!(
                    f,
                    "DLPack export requires a copy to preserve read-only storage"
                )
            }
            TensorError::Generic(message) => {
                write!(f, "{message}")
            }
        }
    }
}

impl Error for TensorError {}

/// Explicit matrix multiplication backend selection. `Auto` defers to the heuristics, while
/// `CpuFaer`/`GpuWgpu` force the respective accelerators.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MatmulBackend {
    /// Use heuristics to pick the best available backend.
    Auto,
    /// Force the SIMD-accelerated faer kernel.
    CpuFaer,
    /// Use the built-in tiled SIMD micro-kernel.
    CpuSimd,
    /// Always fallback to the scalar implementation.
    CpuNaive,
    /// Force the compute-path GEMM running through WGPU.
    #[cfg(feature = "wgpu_dense")]
    GpuWgpu,
    /// Execute GEMM via the HIP backend when available.
    #[cfg(feature = "hip")]
    GpuHip,
}

impl MatmulBackend {
    /// Stable identifier used by Rust-owned execution-plan contracts.
    pub const fn execution_id(self) -> &'static str {
        match self {
            MatmulBackend::Auto => "auto",
            MatmulBackend::CpuFaer => "faer",
            MatmulBackend::CpuSimd => "cpu_simd",
            MatmulBackend::CpuNaive => "naive",
            #[cfg(feature = "wgpu_dense")]
            MatmulBackend::GpuWgpu => "wgpu",
            #[cfg(feature = "hip")]
            MatmulBackend::GpuHip => "hip",
        }
    }

    const fn tensor_execution_backend(self) -> TensorExecutionBackend {
        match self {
            Self::Auto => TensorExecutionBackend::Auto,
            Self::CpuFaer => TensorExecutionBackend::Faer,
            Self::CpuSimd => TensorExecutionBackend::CpuSimd,
            Self::CpuNaive => TensorExecutionBackend::Naive,
            #[cfg(feature = "wgpu_dense")]
            Self::GpuWgpu => TensorExecutionBackend::Wgpu,
            #[cfg(feature = "hip")]
            Self::GpuHip => TensorExecutionBackend::Hip,
        }
    }

    fn label(self) -> &'static str {
        match self {
            MatmulBackend::CpuSimd => "simd",
            _ => self.execution_id(),
        }
    }
}

impl fmt::Display for MatmulBackend {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str((*self).label())
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct FusedMatmulExecution {
    backend: &'static str,
    matmul_backend: &'static str,
    epilogue_backend: &'static str,
    fusion: &'static str,
}

impl FusedMatmulExecution {
    const fn host(matmul_backend: &'static str) -> Self {
        Self {
            backend: matmul_backend,
            matmul_backend,
            epilogue_backend: "cpu_scalar",
            fusion: "host_pipeline",
        }
    }

    #[cfg(feature = "wgpu_dense")]
    const fn wgpu() -> Self {
        Self {
            backend: "wgpu",
            matmul_backend: "wgpu",
            epilogue_backend: "wgpu",
            fusion: "single_dispatch",
        }
    }

    #[cfg(feature = "hip")]
    const fn hip() -> Self {
        Self {
            backend: "hip",
            matmul_backend: "hip",
            epilogue_backend: "hip",
            fusion: "single_stream",
        }
    }
}

fn strict_gpu_path() -> bool {
    crate::execution::current_accelerator_fallback().is_strict()
}

fn strict_gpu_fallback_error(
    backend: &'static str,
    op: &'static str,
    message: String,
) -> TensorError {
    TensorError::BackendFailure {
        backend,
        message: format!("{op} {backend} path failed ({message}); fallback disabled"),
    }
}

#[cfg(feature = "wgpu_dense")]
fn wgpu_runtime_unavailable(message: &str) -> bool {
    message.contains("no suitable WGPU adapter")
        || message.contains("failed to initialize WGPU")
        || message.contains("WGPU backend not available")
}

const WGPU_RUNTIME_FALLBACK_REASON: &str = "runtime_unavailable";

fn wgpu_runtime_fallback_meta(
    to_backend: &'static str,
    reason: &'static str,
    message: Option<&str>,
) -> serde_json::Value {
    let mut data = serde_json::Map::new();
    data.insert("from".to_string(), serde_json::json!("wgpu"));
    data.insert("to".to_string(), serde_json::json!(to_backend));
    data.insert("reason".to_string(), serde_json::json!(reason));
    if let Some(message) = message {
        data.insert("message".to_string(), serde_json::json!(message));
    }
    serde_json::Value::Object(data)
}

#[cfg(feature = "wgpu_dense")]
fn wgpu_backend_runtime_unavailable(error: &TensorError) -> bool {
    matches!(
        error,
        TensorError::BackendFailure {
            backend: "wgpu",
            message,
        } if wgpu_runtime_unavailable(message)
    )
}

fn execution_contract_error(error: impl fmt::Display) -> TensorError {
    TensorError::BackendFailure {
        backend: "execution_contract",
        message: error.to_string(),
    }
}

fn execution_dimension(value: usize) -> PureResult<u64> {
    u64::try_from(value).map_err(|_| {
        execution_contract_error(format_args!(
            "tensor dimension {value} exceeds the u64 execution receipt contract"
        ))
    })
}

fn prepare_component_execution(
    workload: TensorExecutionWorkload,
    operation: &'static str,
    selected_backend: TensorExecutionBackend,
) -> PureResult<PreparedTensorExecution> {
    prepare_tensor_execution(workload, operation, selected_backend)
        .map_err(execution_contract_error)
}

fn completed_component_execution(
    prepared: PreparedTensorExecution,
    backend_used: &'static str,
    runtime_fallback: bool,
) -> PureResult<TensorExecutionCompletion> {
    let executed_backend =
        TensorExecutionBackend::from_execution_id(backend_used).ok_or_else(|| {
            execution_contract_error(format_args!(
                "operation completed with unknown backend identifier '{backend_used}'"
            ))
        })?;
    let fallback = runtime_fallback.then(|| {
        TensorExecutionFallback::runtime_unavailable(TensorExecutionBackend::Wgpu, executed_backend)
    });
    prepared
        .complete(executed_backend, fallback)
        .map_err(execution_contract_error)
}

fn completed_no_op_execution(
    prepared: PreparedTensorExecution,
) -> PureResult<TensorExecutionCompletion> {
    prepared.complete_no_op().map_err(execution_contract_error)
}

/// Explicit backend selection for row-wise softmax.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SoftmaxBackend {
    /// Allow SpiralTorch to pick the most appropriate backend.
    Auto,
    /// Force the pure Rust implementation.
    Cpu,
    /// Execute on the WGPU accelerator backend when available.
    #[cfg(feature = "wgpu_dense")]
    GpuWgpu,
}

impl SoftmaxBackend {
    /// Stable identifier used by Rust-owned execution-plan contracts.
    pub const fn execution_id(self) -> &'static str {
        match self {
            SoftmaxBackend::Auto => "auto",
            SoftmaxBackend::Cpu => "cpu",
            #[cfg(feature = "wgpu_dense")]
            SoftmaxBackend::GpuWgpu => "wgpu",
        }
    }

    const fn tensor_execution_backend(self) -> TensorExecutionBackend {
        match self {
            Self::Auto => TensorExecutionBackend::Auto,
            Self::Cpu => TensorExecutionBackend::Cpu,
            #[cfg(feature = "wgpu_dense")]
            Self::GpuWgpu => TensorExecutionBackend::Wgpu,
        }
    }

    fn label(self) -> &'static str {
        self.execution_id()
    }
}

impl fmt::Display for SoftmaxBackend {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.label())
    }
}

const SPIRAL_PROJECTOR_RANK: usize = 24;
const SPIRAL_PROJECTOR_WEIGHT: f64 = 0.75;
const SPIRAL_PROJECTOR_RAMANUJAN_ITERS: usize = 6;
const SPIRAL_LEECH_PACKING_DENSITY: f64 = 0.001_929_574_309_403_922_5;
// Preserve the existing value on toolchains predating std's GOLDEN_RATIO.
const GOLDEN_RATIO: f64 = f64::from_bits(0x3ff9_e377_9b97_f4a8);
const GOLDEN_RATIO_CONJUGATE: f64 = 0.618_033_988_749_894_8;
const GOLDEN_RATIO_BIAS: f64 = 0.381_966_011_250_105_1;

/// Aggregate telemetry captured while building the spiral consensus weights.
#[derive(Clone, Copy, Debug)]
pub struct SpiralConsensusStats {
    /// The golden ratio φ used for the fusion.
    pub phi: f64,
    /// The conjugate of φ (1/φ) scaling the softmax contribution.
    pub phi_conjugate: f64,
    /// Complementary bias (1 - 1/φ) applied to the hardmax mask.
    pub phi_bias: f64,
    /// Ratio between π and the Ramanujan approximation employed.
    pub ramanujan_ratio: f64,
    /// Absolute deviation between the approximation and true π.
    pub ramanujan_delta: f64,
    /// Average enrichment contributed by the Leech lattice weighting.
    pub average_enrichment: f64,
    /// Mean Shannon entropy observed in the softmax rows.
    pub mean_entropy: f64,
    /// Mean cardinality of the hardmax mask per row.
    pub mean_hardmass: f64,
    /// Average per-row coherence balancing entropy, hardmass, and enrichment.
    pub spiral_coherence: f64,
}

impl Default for SpiralConsensusStats {
    fn default() -> Self {
        let approximation = ramanujan_pi(SPIRAL_PROJECTOR_RAMANUJAN_ITERS);
        let pi = std::f64::consts::PI;
        let (ramanujan_ratio, ramanujan_delta) =
            if approximation.is_finite() && approximation > f64::EPSILON {
                (pi / approximation, (approximation - pi).abs())
            } else {
                (1.0, pi.abs())
            };

        Self {
            phi: GOLDEN_RATIO,
            phi_conjugate: GOLDEN_RATIO_CONJUGATE,
            phi_bias: GOLDEN_RATIO_BIAS,
            ramanujan_ratio,
            ramanujan_delta,
            average_enrichment: 0.0,
            mean_entropy: 0.0,
            mean_hardmass: 0.0,
            spiral_coherence: 0.0,
        }
    }
}

/// Combined softmax, hardmax, and spiral consensus payload returned by
/// [`Tensor::row_softmax_hardmax_spiral`].
#[derive(Clone, Debug)]
pub struct SpiralSoftmaxHardmax {
    /// Softmax probabilities.
    pub softmax: Tensor,
    /// Hardmax mask (argmax indicators).
    pub hardmax: Tensor,
    /// Spiral consensus weights blending soft and hard responses.
    pub spiral: Tensor,
    /// Aggregated telemetry describing the consensus fusion.
    pub metrics: SpiralConsensusStats,
}

impl SpiralSoftmaxHardmax {
    /// Decomposes the payload into its constituent parts.
    pub fn into_parts(self) -> (Tensor, Tensor, Tensor, SpiralConsensusStats) {
        (self.softmax, self.hardmax, self.spiral, self.metrics)
    }
}

fn ramanujan_pi(iterations: usize) -> f64 {
    let iterations = iterations.max(1);
    let base = 396_f64.powi(4);
    let prefactor = (2.0 * 2.0_f64.sqrt()) / 9801.0;
    let mut sum = 0.0_f64;
    let mut factor = 1.0_f64;
    for k in 0..iterations {
        let kf = k as f64;
        sum += factor * (1103.0 + 26390.0 * kf);
        if k + 1 < iterations {
            let next = kf + 1.0;
            let numerator =
                (4.0 * next - 3.0) * (4.0 * next - 2.0) * (4.0 * next - 1.0) * (4.0 * next);
            let denominator = next.powi(4) * base;
            factor *= numerator / denominator;
        }
    }
    (prefactor * sum).recip()
}

pub(crate) fn spiral_softmax_hardmax_consensus(
    softmax: &[f32],
    hardmax: &[f32],
    rows: usize,
    cols: usize,
) -> (Vec<f32>, SpiralConsensusStats) {
    let expected = rows.saturating_mul(cols);
    if expected == 0 || softmax.len() != expected || hardmax.len() != expected {
        return (vec![0.0; expected], SpiralConsensusStats::default());
    }

    let approximation = ramanujan_pi(SPIRAL_PROJECTOR_RAMANUJAN_ITERS);
    let pi = std::f64::consts::PI;
    let ramanujan_ratio = if approximation > f64::EPSILON {
        pi / approximation
    } else {
        1.0
    };
    let ramanujan_delta = (approximation - pi).abs();
    let sqrt_rank = (SPIRAL_PROJECTOR_RANK as f64).sqrt();
    let leech_scale =
        SPIRAL_PROJECTOR_WEIGHT * SPIRAL_LEECH_PACKING_DENSITY * sqrt_rank * ramanujan_ratio;

    let mut fused = vec![0.0; expected];
    let mut total_entropy = 0.0_f64;
    let mut total_hardmass = 0.0_f64;
    let mut total_enrichment = 0.0_f64;
    let mut total_coherence = 0.0_f64;

    for row in 0..rows {
        let offset = row * cols;
        let row_soft = &softmax[offset..offset + cols];
        let row_hard = &hardmax[offset..offset + cols];

        let mut entropy = 0.0_f64;
        let mut hardmass = 0.0_f64;

        for (&prob, &mask) in row_soft.iter().zip(row_hard.iter()) {
            let p = f64::from(if prob.is_finite() { prob.max(0.0) } else { 0.0 });
            let m = f64::from(if mask.is_finite() { mask.max(0.0) } else { 0.0 });

            if p > 0.0 {
                entropy -= p * p.ln();
            }
            hardmass += m;
        }

        let geodesic = entropy * ramanujan_ratio + hardmass * GOLDEN_RATIO;
        let geodesic = if geodesic.is_finite() { geodesic } else { 0.0 };
        let enrichment = if geodesic > f64::EPSILON {
            leech_scale * geodesic
        } else {
            0.0
        };
        let enrichment = if enrichment.is_finite() {
            enrichment.max(0.0)
        } else {
            0.0
        };
        let raw_scale = 1.0 + enrichment;
        let scale = raw_scale.clamp(0.0, f32::MAX as f64) as f32;
        total_entropy += entropy;
        total_hardmass += hardmass;
        total_enrichment += enrichment;

        let entropy_norm = (entropy / (entropy + 1.0)).clamp(0.0, 1.0);
        let hardmass_norm = (hardmass / cols as f64).clamp(0.0, 1.0);
        let enrichment_norm = (enrichment / (1.0 + enrichment.abs())).clamp(0.0, 1.0);
        total_coherence += (entropy_norm + hardmass_norm + enrichment_norm) / 3.0;

        for (index, (&prob, &mask)) in row_soft.iter().zip(row_hard.iter()).enumerate() {
            let sanitized_prob = if prob.is_finite() { prob.max(0.0) } else { 0.0 };
            let sanitized_mask = if mask.is_finite() { mask.max(0.0) } else { 0.0 };

            let fused_value = (GOLDEN_RATIO_CONJUGATE as f32) * sanitized_prob
                + (GOLDEN_RATIO_BIAS as f32) * sanitized_mask;
            let candidate = scale * fused_value;
            fused[offset + index] = if candidate.is_finite() {
                candidate.max(0.0)
            } else {
                0.0
            };
        }
    }

    if rows == 0 {
        return (fused, SpiralConsensusStats::default());
    }

    let rows_f64 = rows as f64;
    let stats = SpiralConsensusStats {
        phi: GOLDEN_RATIO,
        phi_conjugate: GOLDEN_RATIO_CONJUGATE,
        phi_bias: GOLDEN_RATIO_BIAS,
        ramanujan_ratio,
        ramanujan_delta,
        average_enrichment: total_enrichment / rows_f64,
        mean_entropy: total_entropy / rows_f64,
        mean_hardmass: total_hardmass / rows_f64,
        spiral_coherence: total_coherence / rows_f64,
    };

    (fused, stats)
}

/// Explicit backend selection for fused attention.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AttentionBackend {
    /// Allow SpiralTorch to pick the most appropriate backend.
    Auto,
    /// Force the pure Rust implementation.
    Cpu,
    /// Execute on the WGPU fused kernel when available.
    GpuWgpu,
}

impl AttentionBackend {
    /// Stable identifier used by Rust-owned execution-plan contracts.
    pub const fn execution_id(self) -> &'static str {
        match self {
            AttentionBackend::Auto => "auto",
            AttentionBackend::Cpu => "cpu",
            AttentionBackend::GpuWgpu => "wgpu",
        }
    }

    const fn tensor_execution_backend(self) -> TensorExecutionBackend {
        match self {
            Self::Auto => TensorExecutionBackend::Auto,
            Self::Cpu => TensorExecutionBackend::Cpu,
            Self::GpuWgpu => TensorExecutionBackend::Wgpu,
        }
    }

    fn label(self) -> &'static str {
        self.execution_id()
    }
}

impl fmt::Display for AttentionBackend {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.label())
    }
}

/// Explicit backend selection for layer normalisation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LayerNormBackend {
    /// Allow SpiralTorch to pick the most appropriate backend.
    Auto,
    /// Force the pure Rust implementation.
    Cpu,
    /// Execute on the WGPU fused kernel when available.
    GpuWgpu,
}

impl LayerNormBackend {
    /// Stable identifier used by Rust-owned execution-plan contracts.
    pub const fn execution_id(self) -> &'static str {
        match self {
            LayerNormBackend::Auto => "auto",
            LayerNormBackend::Cpu => "cpu",
            LayerNormBackend::GpuWgpu => "wgpu",
        }
    }

    const fn tensor_execution_backend(self) -> TensorExecutionBackend {
        match self {
            Self::Auto => TensorExecutionBackend::Auto,
            Self::Cpu => TensorExecutionBackend::Cpu,
            Self::GpuWgpu => TensorExecutionBackend::Wgpu,
        }
    }

    fn label(self) -> &'static str {
        self.execution_id()
    }
}

impl fmt::Display for LayerNormBackend {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.label())
    }
}

/// Explicit backend selection for small tensor utility kernels.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TensorUtilBackend {
    /// Keep the legacy tensor utility path.
    Auto,
    /// Force the pure Rust implementation.
    Cpu,
    /// Execute on WGPU utility kernels when available.
    GpuWgpu,
}

impl TensorUtilBackend {
    /// Stable identifier used by Rust-owned execution-plan contracts.
    pub const fn execution_id(self) -> &'static str {
        match self {
            TensorUtilBackend::Auto => "auto",
            TensorUtilBackend::Cpu => "cpu",
            TensorUtilBackend::GpuWgpu => "wgpu",
        }
    }

    const fn tensor_execution_backend(self) -> TensorExecutionBackend {
        match self {
            Self::Auto => TensorExecutionBackend::Auto,
            Self::Cpu => TensorExecutionBackend::Cpu,
            Self::GpuWgpu => TensorExecutionBackend::Wgpu,
        }
    }

    fn label(self) -> &'static str {
        self.execution_id()
    }
}

impl fmt::Display for TensorUtilBackend {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.label())
    }
}

#[derive(Clone, Debug)]
enum TensorBacking {
    Owned(Arc<AlignedVec>),
    Snapshot(Arc<AlignedVec>),
    Foreign(ForeignTensor),
}

#[derive(Debug)]
pub(crate) struct TensorBuffer {
    backing: TensorBacking,
    mutable_exported: AtomicBool,
}

impl Clone for TensorBuffer {
    fn clone(&self) -> Self {
        // An outer COW clone must not create separately tracked writable
        // buffers sharing the same values. Tensor::clone still only clones Arc.
        match &self.backing {
            TensorBacking::Owned(values) => Self::from_aligned(aligned_from_slice(values)),
            TensorBacking::Snapshot(values) => Self {
                backing: TensorBacking::Snapshot(Arc::clone(values)),
                mutable_exported: AtomicBool::new(false),
            },
            TensorBacking::Foreign(foreign) => Self::from_foreign(foreign.clone()),
        }
    }
}

impl TensorBuffer {
    fn from_aligned(data: AlignedVec) -> Self {
        Self {
            backing: TensorBacking::Owned(Arc::new(data)),
            mutable_exported: AtomicBool::new(false),
        }
    }

    fn from_foreign(foreign: ForeignTensor) -> Self {
        Self {
            backing: TensorBacking::Foreign(foreign),
            mutable_exported: AtomicBool::new(false),
        }
    }

    fn as_slice(&self) -> &[f32] {
        match &self.backing {
            TensorBacking::Owned(vec) | TensorBacking::Snapshot(vec) => vec.as_slice(),
            TensorBacking::Foreign(foreign) => foreign.as_slice(),
        }
    }

    fn make_mut_slice(&mut self) -> &mut [f32] {
        if let TensorBacking::Snapshot(vec) = &self.backing {
            self.backing = TensorBacking::Owned(Arc::clone(vec));
        }
        if let TensorBacking::Foreign(foreign) = &self.backing {
            let owned = aligned_from_slice(foreign.as_slice());
            self.backing = TensorBacking::Owned(Arc::new(owned));
            *self.mutable_exported.get_mut() = false;
        }

        if let TensorBacking::Owned(vec) = &mut self.backing {
            if Arc::strong_count(vec) > 1 {
                // Detach from packs, snapshots and live external producers.
                *self.mutable_exported.get_mut() = false;
            }
            Arc::make_mut(vec).as_mut_slice()
        } else {
            unreachable!()
        }
    }

    fn as_ptr(&self) -> *const f32 {
        match &self.backing {
            TensorBacking::Owned(vec) | TensorBacking::Snapshot(vec) => vec.as_ptr(),
            TensorBacking::Foreign(foreign) => foreign.as_ptr(),
        }
    }

    fn export_handle(&self) -> ExportData {
        match &self.backing {
            TensorBacking::Owned(vec) => ExportData::Owned(Arc::clone(vec)),
            TensorBacking::Snapshot(vec) => ExportData::ReadOnly(Arc::clone(vec)),
            TensorBacking::Foreign(foreign) => ExportData::Foreign(foreign.clone()),
        }
    }

    fn try_clone_owned(&self) -> Option<Arc<AlignedVec>> {
        match &self.backing {
            TensorBacking::Owned(vec) | TensorBacking::Snapshot(vec) => Some(Arc::clone(vec)),
            TensorBacking::Foreign(_) => None,
        }
    }

    fn content_is_tracked(&self) -> bool {
        !matches!(self.backing, TensorBacking::Foreign(_))
            && !self.mutable_exported.load(Ordering::Acquire)
    }
}

/// Opaque, process-local evidence that a tensor has not changed.
///
/// This is not a hash or a serialized revision. It neither retains the values
/// nor forces a value-sized COW copy. Rust mutation dissociates its weak owner;
/// a later shared writable DLPack export revokes it. A non-match only means the
/// caller must revalidate. Foreign storage is never tracked, even if read-only.
/// External producer writes must be synchronized between Rust operations, as
/// required by the DLPack import/export contract.
#[derive(Clone)]
pub struct TensorContentStamp {
    storage: Weak<TensorBuffer>,
    shape: (usize, usize),
    layout: Layout,
}

impl TensorContentStamp {
    /// Whether the same protected storage, shape and layout are still current.
    pub fn matches(&self, tensor: &Tensor) -> bool {
        self.shape == tensor.shape()
            && self.layout == tensor.layout()
            && self.storage.as_ptr() == Arc::as_ptr(&tensor.data)
            && tensor.data.content_is_tracked()
    }
}

impl fmt::Debug for TensorContentStamp {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("TensorContentStamp")
            .field("shape", &self.shape)
            .field("layout", &self.layout)
            .finish_non_exhaustive()
    }
}

impl Deref for TensorBuffer {
    type Target = [f32];

    fn deref(&self) -> &Self::Target {
        self.as_slice()
    }
}

impl DerefMut for TensorBuffer {
    fn deref_mut(&mut self) -> &mut Self::Target {
        self.make_mut_slice()
    }
}

impl PartialEq for TensorBuffer {
    fn eq(&self, other: &Self) -> bool {
        self.as_slice() == other.as_slice()
    }
}

/// Orientation tag for tensors and packed buffers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Layout {
    RowMajor,
    ColMajor,
    Tiled { tm: u32, tn: u32, tk: u32 },
    Chimera { stripes: u32, tile: u32 },
}

impl Layout {
    #[inline]
    fn as_str(self) -> &'static str {
        match self {
            Layout::RowMajor => "row_major",
            Layout::ColMajor => "col_major",
            Layout::Tiled { .. } => "tiled",
            Layout::Chimera { .. } => "chimera",
        }
    }

    #[inline]
    fn expect_row_major(self, label: &'static str) -> PureResult<()> {
        if matches!(self, Layout::RowMajor) {
            Ok(())
        } else {
            Err(TensorError::UnsupportedLayout { label })
        }
    }

    #[inline]
    fn to_dense(self, rows: usize, cols: usize) -> Result<faer_dense::DenseLayout, TensorError> {
        let _ = (rows, cols);
        match self {
            Layout::RowMajor => Ok(faer_dense::DenseLayout::RowMajor),
            Layout::ColMajor => Ok(faer_dense::DenseLayout::ColMajor),
            Layout::Tiled { .. } => Err(TensorError::UnsupportedLayout {
                label: "tiled layout is not yet supported by the dense kernels",
            }),
            Layout::Chimera { .. } => Err(TensorError::UnsupportedLayout {
                label: "chimera layout cannot be treated as dense",
            }),
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn emit_basic_tensor_op_meta<F>(
    op_name: &'static str,
    rows: usize,
    cols: usize,
    output_rows: usize,
    output_cols: usize,
    layout: Layout,
    backend: &'static str,
    requested_backend: &'static str,
    kernel: &'static str,
    kind: &'static str,
    extra: F,
) where
    F: FnOnce(&mut serde_json::Map<String, serde_json::Value>),
{
    crate::emit_tensor_op_meta(op_name, || {
        let mut data = serde_json::Map::new();
        data.insert("backend".to_string(), serde_json::json!(backend));
        data.insert(
            "requested_backend".to_string(),
            serde_json::json!(requested_backend),
        );
        data.insert("kernel".to_string(), serde_json::json!(kernel));
        data.insert("kind".to_string(), serde_json::json!(kind));
        data.insert("rows".to_string(), serde_json::json!(rows));
        data.insert("cols".to_string(), serde_json::json!(cols));
        data.insert(
            "values".to_string(),
            serde_json::json!(rows.saturating_mul(cols)),
        );
        data.insert("output_rows".to_string(), serde_json::json!(output_rows));
        data.insert("output_cols".to_string(), serde_json::json!(output_cols));
        data.insert(
            "output_values".to_string(),
            serde_json::json!(output_rows.saturating_mul(output_cols)),
        );
        data.insert("layout".to_string(), serde_json::json!(layout.as_str()));
        data.insert(
            "empty".to_string(),
            serde_json::json!(rows == 0 || cols == 0 || output_rows == 0 || output_cols == 0),
        );
        extra(&mut data);
        serde_json::Value::Object(data)
    });
}

#[allow(clippy::too_many_arguments)]
fn emit_tensor_util_cpu_op_meta<F>(
    op_name: &'static str,
    rows: usize,
    cols: usize,
    output_rows: usize,
    output_cols: usize,
    layout: Layout,
    requested_backend: &'static str,
    kind: &'static str,
    extra: F,
) where
    F: FnOnce(&mut serde_json::Map<String, serde_json::Value>),
{
    emit_basic_tensor_op_meta(
        op_name,
        rows,
        cols,
        output_rows,
        output_cols,
        layout,
        "cpu",
        requested_backend,
        "scalar",
        kind,
        |data| {
            extra(data);
            #[cfg(feature = "wgpu_dense")]
            if requested_backend == "wgpu" && !data.contains_key("fallback") {
                data.insert(
                    "fallback".to_string(),
                    wgpu_runtime_fallback_meta("cpu", WGPU_RUNTIME_FALLBACK_REASON, None),
                );
            }
        },
    );
}

fn insert_tensor_shape_meta(
    data: &mut serde_json::Map<String, serde_json::Value>,
    rows: usize,
    cols: usize,
    output_rows: usize,
    output_cols: usize,
    layout: Layout,
) {
    data.insert("rows".to_owned(), serde_json::json!(rows));
    data.insert("cols".to_owned(), serde_json::json!(cols));
    data.insert(
        "values".to_owned(),
        serde_json::json!(rows.saturating_mul(cols)),
    );
    data.insert("output_rows".to_owned(), serde_json::json!(output_rows));
    data.insert("output_cols".to_owned(), serde_json::json!(output_cols));
    data.insert(
        "output_values".to_owned(),
        serde_json::json!(output_rows.saturating_mul(output_cols)),
    );
    data.insert("layout".to_owned(), serde_json::json!(layout.as_str()));
    data.insert(
        "empty".to_owned(),
        serde_json::json!(rows == 0 || cols == 0 || output_rows == 0 || output_cols == 0),
    );
}

#[allow(clippy::too_many_arguments)]
fn emit_cpu_tensor_op_meta<F>(
    op_name: &'static str,
    rows: usize,
    cols: usize,
    output_rows: usize,
    output_cols: usize,
    layout: Layout,
    kind: &'static str,
    extra: F,
) where
    F: FnOnce(&mut serde_json::Map<String, serde_json::Value>),
{
    emit_tensor_util_cpu_op_meta(
        op_name,
        rows,
        cols,
        output_rows,
        output_cols,
        layout,
        "auto",
        kind,
        extra,
    );
}

#[cfg(feature = "wgpu_dense")]
fn row_l2_projection_stats(data: &[f32], rows: usize, cols: usize) -> (usize, f32) {
    let mut nonzero_rows = 0usize;
    let mut max_row_l2 = 0.0f32;
    for r in 0..rows {
        let start = r * cols;
        let end = start + cols;
        let norm = data[start..end]
            .iter()
            .map(|&v| f64::from(v).powi(2))
            .sum::<f64>()
            .sqrt();
        max_row_l2 = max_row_l2.max(norm as f32);
        if norm > 0.0 {
            nonzero_rows = nonzero_rows.saturating_add(1);
        }
    }
    (nonzero_rows, max_row_l2)
}

fn porous_mix_value(value: f32, saturation: f32, porosity: f32) -> f32 {
    topos::porous_mix(value, saturation, porosity)
}

#[cfg(feature = "wgpu_dense")]
#[allow(clippy::too_many_arguments)]
fn emit_wgpu_tensor_op_meta<F>(
    op_name: &'static str,
    requested_backend: &'static str,
    rows: usize,
    cols: usize,
    output_rows: usize,
    output_cols: usize,
    layout: Layout,
    kind: &'static str,
    kernel: &'static str,
    extra: F,
) where
    F: FnOnce(&mut serde_json::Map<String, serde_json::Value>),
{
    crate::emit_tensor_op_meta(op_name, || {
        let mut data = serde_json::Map::new();
        data.insert("backend".to_string(), serde_json::json!("wgpu_dense"));
        data.insert(
            "requested_backend".to_string(),
            serde_json::json!(requested_backend),
        );
        data.insert("kernel".to_string(), serde_json::json!(kernel));
        data.insert("kind".to_string(), serde_json::json!(kind));
        data.insert("rows".to_string(), serde_json::json!(rows));
        data.insert("cols".to_string(), serde_json::json!(cols));
        data.insert(
            "values".to_string(),
            serde_json::json!(rows.saturating_mul(cols)),
        );
        data.insert("output_rows".to_string(), serde_json::json!(output_rows));
        data.insert("output_cols".to_string(), serde_json::json!(output_cols));
        data.insert(
            "output_values".to_string(),
            serde_json::json!(output_rows.saturating_mul(output_cols)),
        );
        data.insert("layout".to_string(), serde_json::json!(layout.as_str()));
        data.insert(
            "empty".to_string(),
            serde_json::json!(rows == 0 || cols == 0 || output_rows == 0 || output_cols == 0),
        );
        extra(&mut data);
        serde_json::Value::Object(data)
    });
}

/// Tile configuration used when preparing packed matrices for matmul.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Tile {
    pub tm: u32,
    pub tn: u32,
    pub tk: u32,
}

impl Tile {
    pub const fn new(tm: u32, tn: u32, tk: u32) -> Self {
        Self { tm, tn, tk }
    }

    pub const fn col_major() -> Self {
        Self::new(1, 1, 1)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PackedLayout {
    ColMajor,
    Tiled { tm: u32, tn: u32, tk: u32 },
}

impl PackedLayout {
    #[inline]
    fn as_str(self) -> &'static str {
        match self {
            PackedLayout::ColMajor => "col_major",
            PackedLayout::Tiled { .. } => "tiled",
        }
    }

    fn to_dense(self) -> faer_dense::DenseLayout {
        match self {
            PackedLayout::ColMajor => faer_dense::DenseLayout::ColMajor,
            PackedLayout::Tiled { .. } => faer_dense::DenseLayout::ColMajor,
        }
    }
}

/// Prepacked representation of the right-hand side operand used by matmul.
#[derive(Clone, Debug)]
pub struct PackedB {
    cols: usize,
    inner: usize,
    tile: Tile,
    layout: PackedLayout,
    buf: Arc<AlignedVec>,
}

impl PackedB {
    /// Pack the transposed operand directly, without a temporary dense tensor.
    /// Frozen-model pullbacks can cache this second orientation across steps.
    pub fn transposed(&self) -> PureResult<Self> {
        if self.layout != PackedLayout::ColMajor {
            return Err(TensorError::UnsupportedLayout {
                label: "transposing a packed operand requires column-major storage",
            });
        }
        let mut packed = aligned_zeroed(self.buf.len());
        crate::backend::transpose::transpose_into(
            self.buf.as_slice(),
            &mut packed,
            self.cols,
            self.inner,
        );
        Ok(Self {
            cols: self.inner,
            inner: self.cols,
            tile: self.tile,
            layout: PackedLayout::ColMajor,
            buf: Arc::new(packed),
        })
    }

    pub fn from_tensor(tensor: &Tensor, tile: Tile) -> PureResult<Self> {
        match tensor.layout {
            Layout::RowMajor => Self::from_row_major(tensor, tile),
            Layout::ColMajor => Ok(Self::from_col_major(tensor, tile)),
            Layout::Tiled { .. } => Err(TensorError::UnsupportedLayout {
                label: "packing tiled tensors is not yet supported",
            }),
            Layout::Chimera { .. } => Err(TensorError::UnsupportedLayout {
                label: "convert chimera tensors to row major before packing",
            }),
        }
    }

    fn from_row_major(tensor: &Tensor, tile: Tile) -> PureResult<Self> {
        let rows = tensor.rows;
        let cols = tensor.cols;
        let mut packed = aligned_zeroed(rows * cols);
        crate::backend::transpose::transpose_into(tensor.data(), &mut packed, rows, cols);
        Ok(Self {
            cols,
            inner: rows,
            tile,
            layout: PackedLayout::ColMajor,
            buf: Arc::new(packed),
        })
    }

    fn from_col_major(tensor: &Tensor, tile: Tile) -> Self {
        let rows = tensor.rows;
        let cols = tensor.cols;
        let buf = tensor
            .data
            .try_clone_owned()
            .unwrap_or_else(|| Arc::new(aligned_from_slice(tensor.data())));
        Self {
            cols,
            inner: rows,
            tile,
            layout: PackedLayout::ColMajor,
            buf,
        }
    }

    pub fn from_tensor_transpose(tensor: &Tensor, tile: Tile) -> PureResult<Self> {
        match tensor.layout {
            Layout::RowMajor => Self::from_row_major_transpose(tensor, tile),
            Layout::ColMajor => Self::from_col_major_transpose(tensor, tile),
            Layout::Tiled { .. } => Err(TensorError::UnsupportedLayout {
                label: "packing tiled tensors is not yet supported",
            }),
            Layout::Chimera { .. } => Err(TensorError::UnsupportedLayout {
                label: "convert chimera tensors to row major before packing",
            }),
        }
    }

    fn from_row_major_transpose(tensor: &Tensor, tile: Tile) -> PureResult<Self> {
        let rows = tensor.rows;
        let cols = tensor.cols;
        let buf = tensor
            .data
            .try_clone_owned()
            .unwrap_or_else(|| Arc::new(aligned_from_slice(tensor.data())));
        Ok(Self {
            cols: rows,
            inner: cols,
            tile,
            layout: PackedLayout::ColMajor,
            buf,
        })
    }

    fn from_col_major_transpose(tensor: &Tensor, tile: Tile) -> PureResult<Self> {
        let mut packed = aligned_zeroed(tensor.len());
        crate::backend::transpose::transpose_into(
            tensor.data(),
            &mut packed,
            tensor.cols,
            tensor.rows,
        );
        Ok(Self {
            cols: tensor.rows,
            inner: tensor.cols,
            tile,
            layout: PackedLayout::ColMajor,
            buf: Arc::new(packed),
        })
    }

    #[inline]
    pub fn cols(&self) -> usize {
        self.cols
    }

    #[inline]
    pub fn inner(&self) -> usize {
        self.inner
    }

    #[inline]
    pub fn tile(&self) -> Tile {
        self.tile
    }

    #[inline]
    pub fn layout(&self) -> PackedLayout {
        self.layout
    }

    #[inline]
    pub fn as_slice(&self) -> &[f32] {
        self.buf.as_slice()
    }
}

/// A simple 2D tensor backed by a reference-counted buffer with explicit layout metadata.
#[derive(Clone, Debug)]
pub struct Tensor {
    data: Arc<TensorBuffer>,
    rows: usize,
    cols: usize,
    layout: Layout,
}

impl PartialEq for Tensor {
    fn eq(&self, other: &Self) -> bool {
        self.rows == other.rows
            && self.cols == other.cols
            && self.layout == other.layout
            && self.data.as_slice() == other.data.as_slice()
    }
}

impl Tensor {
    fn from_aligned(
        rows: usize,
        cols: usize,
        data: AlignedVec,
        layout: Layout,
    ) -> PureResult<Self> {
        let expected = rows * cols;
        if expected != data.len() {
            return Err(TensorError::DataLength {
                expected,
                got: data.len(),
            });
        }
        Ok(Self {
            data: Arc::new(TensorBuffer::from_aligned(data)),
            rows,
            cols,
            layout,
        })
    }

    fn seedable_rng(seed: Option<u64>, label: &str) -> StdRng {
        determinism::rng_from_optional(seed, label)
    }

    /// Create a tensor filled with zeros.
    pub fn zeros(rows: usize, cols: usize) -> PureResult<Self> {
        let len = rows
            .checked_mul(cols)
            .ok_or(TensorError::InvalidDimensions { rows, cols })?;
        let data = AlignedVec::try_zeroed(len).ok_or(TensorError::InvalidValue {
            label: "cannot allocate aligned tensor storage",
        })?;
        Self::from_aligned(rows, cols, data, Layout::RowMajor)
    }

    /// Create a tensor from raw data. The provided vector must match
    /// `rows * cols` elements.
    pub fn from_vec(rows: usize, cols: usize, data: Vec<f32>) -> PureResult<Self> {
        let data = aligned_from_vec(data);
        Self::from_aligned(rows, cols, data, Layout::RowMajor)
    }

    /// Construct a tensor by sampling a uniform distribution in `[min, max)`.
    ///
    /// When `seed` is provided the RNG becomes deterministic which makes tests
    /// and benchmarks reproducible. Otherwise entropy from the host is used.
    pub fn random_uniform(
        rows: usize,
        cols: usize,
        min: f32,
        max: f32,
        seed: Option<u64>,
    ) -> PureResult<Self> {
        if rows == 0 || cols == 0 {
            return Err(TensorError::InvalidDimensions { rows, cols });
        }
        if min.partial_cmp(&max) != Some(std::cmp::Ordering::Less) {
            return Err(TensorError::InvalidValue {
                label: "random_uniform_bounds",
            });
        }
        let mut rng = Self::seedable_rng(seed, "st-tensor/tensor/uniform");
        let distribution = Uniform::new(min, max);
        let mut data = aligned_with_capacity(rows * cols);
        for _ in 0..rows * cols {
            data.push(distribution.sample(&mut rng));
        }
        Self::from_aligned(rows, cols, data, Layout::RowMajor)
    }

    /// Construct a tensor by sampling a normal distribution with the provided
    /// mean and standard deviation.
    pub fn random_normal(
        rows: usize,
        cols: usize,
        mean: f32,
        std: f32,
        seed: Option<u64>,
    ) -> PureResult<Self> {
        if rows == 0 || cols == 0 {
            return Err(TensorError::InvalidDimensions { rows, cols });
        }
        if std <= 0.0 {
            return Err(TensorError::InvalidValue {
                label: "random_normal_std",
            });
        }
        let mut rng = Self::seedable_rng(seed, "st-tensor/tensor/normal");
        let gaussian = StandardNormal;
        let mut data = aligned_with_capacity(rows * cols);
        for _ in 0..rows * cols {
            let sample: f64 = gaussian.sample(&mut rng);
            data.push(mean + std * sample as f32);
        }
        Self::from_aligned(rows, cols, data, Layout::RowMajor)
    }

    /// Construct a tensor by applying a generator function to each coordinate.
    pub fn from_fn<F>(rows: usize, cols: usize, mut f: F) -> PureResult<Self>
    where
        F: FnMut(usize, usize) -> f32,
    {
        let mut data = aligned_with_capacity(rows * cols);
        for r in 0..rows {
            for c in 0..cols {
                data.push(f(r, c));
            }
        }
        Self::from_aligned(rows, cols, data, Layout::RowMajor)
    }

    /// Returns the `(rows, cols)` pair of the tensor.
    pub fn shape(&self) -> (usize, usize) {
        (self.rows, self.cols)
    }

    /// Total number of elements stored in the tensor.
    #[inline]
    pub fn len(&self) -> usize {
        self.rows * self.cols
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Returns the logical stride for advancing one row and one column.
    pub fn strides(&self) -> PureResult<(usize, usize)> {
        match self.layout {
            Layout::RowMajor => Ok((self.cols, 1)),
            Layout::ColMajor => Ok((1, self.rows)),
            Layout::Tiled { .. } => Err(TensorError::UnsupportedLayout {
                label: "tiled layout does not expose uniform strides",
            }),
            Layout::Chimera { .. } => Err(TensorError::UnsupportedLayout {
                label: "chimera layout does not have uniform row/col strides",
            }),
        }
    }

    /// Checks whether the tensor storage is contiguous for row- or column-major traversals.
    #[inline]
    pub fn is_contiguous(&self) -> bool {
        matches!(self.layout, Layout::RowMajor | Layout::ColMajor)
    }

    /// Returns `true` when the backing buffer is aligned to the requested byte boundary.
    #[inline]
    pub fn is_aligned_to(&self, alignment: usize) -> bool {
        is_ptr_aligned(self.data.as_ref().as_ptr(), alignment)
    }

    /// Returns `true` when the buffer is 16-byte aligned which enables `vec4` access on GPUs.
    #[inline]
    pub fn is_vec4_aligned(&self) -> bool {
        self.is_aligned_to(16)
    }

    /// Returns the layout descriptor attached to the tensor.
    pub fn layout(&self) -> Layout {
        self.layout
    }

    /// Returns a tensor whose buffer is reorganised to match the requested layout.
    pub fn to_layout(&self, layout: Layout) -> PureResult<Tensor> {
        if layout == self.layout {
            return Ok(self.clone());
        }

        match (self.layout, layout) {
            (Layout::RowMajor, Layout::ColMajor) => {
                let mut data = aligned_zeroed(self.len());
                crate::backend::transpose::transpose_into(
                    self.data(),
                    &mut data,
                    self.rows,
                    self.cols,
                );
                Tensor::from_aligned(self.rows, self.cols, data, Layout::ColMajor)
            }
            (Layout::ColMajor, Layout::RowMajor) => {
                let mut data = aligned_zeroed(self.len());
                crate::backend::transpose::transpose_into(
                    self.data(),
                    &mut data,
                    self.cols,
                    self.rows,
                );
                Tensor::from_aligned(self.rows, self.cols, data, Layout::RowMajor)
            }
            (Layout::RowMajor, Layout::Chimera { stripes, tile }) => {
                Self::convert_row_major_to_chimera(self, stripes, tile)
            }
            (Layout::Chimera { stripes, tile }, Layout::RowMajor) => {
                Self::convert_chimera_to_row_major(self, stripes, tile)
            }
            (Layout::Chimera { stripes, tile }, Layout::ColMajor) => {
                Self::convert_chimera_to_row_major(self, stripes, tile)?.to_layout(layout)
            }
            (Layout::ColMajor, Layout::Chimera { .. }) => {
                self.to_layout(Layout::RowMajor)?.to_layout(layout)
            }
            (
                Layout::Chimera {
                    stripes: src_stripes,
                    tile: src_tile,
                },
                Layout::Chimera {
                    stripes: dst_stripes,
                    tile: dst_tile,
                },
            ) => {
                if src_stripes == dst_stripes && src_tile == dst_tile {
                    Ok(self.clone())
                } else {
                    Self::convert_chimera_to_row_major(self, src_stripes, src_tile)?
                        .to_layout(layout)
                }
            }
            _ => Err(TensorError::UnsupportedLayout {
                label: "layout conversion requires row- or col-major tensors",
            }),
        }
    }

    fn convert_row_major_to_chimera(
        tensor: &Tensor,
        stripes: u32,
        tile: u32,
    ) -> PureResult<Tensor> {
        if stripes == 0 || tile == 0 {
            return Err(TensorError::UnsupportedLayout {
                label: "chimera layout requires positive stripes and tile",
            });
        }

        let stripes = stripes as usize;
        let tile = tile as usize;
        if stripes * tile != tensor.cols {
            return Err(TensorError::UnsupportedLayout {
                label: "chimera layout expects stripes * tile to equal the column count",
            });
        }

        let mut data = aligned_zeroed(tensor.len());
        let source = tensor.data();
        for r in 0..tensor.rows {
            let src_row_offset = r * tensor.cols;
            let dst_row_offset = r * tensor.cols;
            for c in 0..tensor.cols {
                let stripe = c / tile;
                let within = c % tile;
                let dst_index = dst_row_offset + within * stripes + stripe;
                data[dst_index] = source[src_row_offset + c];
            }
        }

        Tensor::from_aligned(
            tensor.rows,
            tensor.cols,
            data,
            Layout::Chimera {
                stripes: stripes as u32,
                tile: tile as u32,
            },
        )
    }

    fn convert_chimera_to_row_major(
        tensor: &Tensor,
        stripes: u32,
        tile: u32,
    ) -> PureResult<Tensor> {
        if stripes == 0 || tile == 0 {
            return Err(TensorError::UnsupportedLayout {
                label: "chimera layout requires positive stripes and tile",
            });
        }

        let stripes = stripes as usize;
        let tile = tile as usize;
        if stripes * tile != tensor.cols {
            return Err(TensorError::UnsupportedLayout {
                label: "chimera layout expects stripes * tile to equal the column count",
            });
        }

        let mut data = aligned_zeroed(tensor.len());
        let source = tensor.data();
        for r in 0..tensor.rows {
            let dst_row_offset = r * tensor.cols;
            let src_row_offset = r * tensor.cols;
            for stripe in 0..stripes {
                for within in 0..tile {
                    let c = stripe * tile + within;
                    let src_index = src_row_offset + within * stripes + stripe;
                    data[dst_row_offset + c] = source[src_index];
                }
            }
        }

        Tensor::from_aligned(tensor.rows, tensor.cols, data, Layout::RowMajor)
    }

    /// Returns a read-only view of the underlying buffer.
    pub fn data(&self) -> &[f32] {
        self.data.as_slice()
    }

    /// Returns a mutable view of the underlying buffer.
    pub fn data_mut(&mut self) -> &mut [f32] {
        self.layout = Layout::RowMajor;
        self.storage_mut()
    }

    /// Mutate physical storage without relabeling column-major coordinates.
    /// Use for pointwise operations that are independent of element order.
    pub fn storage_mut(&mut self) -> &mut [f32] {
        Arc::make_mut(&mut self.data).make_mut_slice()
    }

    /// Capture a cheap change detector, or `None` for externally mutable data.
    /// Inspect it with [`TensorContentStamp::matches`] before reusing any result.
    pub fn content_stamp(&self) -> Option<TensorContentStamp> {
        self.data.content_is_tracked().then(|| TensorContentStamp {
            storage: Arc::downgrade(&self.data),
            shape: self.shape(),
            layout: self.layout(),
        })
    }

    /// Captures an isolated value that exports read-only storage through DLPack.
    ///
    /// Mutable or foreign storage is copied. Existing snapshots can be shared;
    /// subsequent Rust mutation detaches from any other snapshot owners.
    pub fn snapshot(&self) -> Self {
        self.clone().into_snapshot()
    }

    /// Captures a snapshot, reusing uniquely owned native storage without copying.
    ///
    /// Shared mutable storage and all foreign storage are copied so pre-existing
    /// aliases cannot change the snapshot, even after a read-only foreign import.
    pub fn into_snapshot(mut self) -> Self {
        if self.is_snapshot() {
            return self;
        }
        let values = match &self.data.backing {
            TensorBacking::Owned(values)
                if Arc::strong_count(&self.data) == 1 && Arc::strong_count(values) == 1 =>
            {
                Arc::clone(values)
            }
            _ => Arc::new(aligned_from_slice(self.data())),
        };
        self.data = Arc::new(TensorBuffer {
            backing: TensorBacking::Snapshot(values),
            mutable_exported: AtomicBool::new(false),
        });
        self
    }

    /// Whether this handle currently owns protected snapshot storage.
    pub fn is_snapshot(&self) -> bool {
        matches!(&self.data.backing, TensorBacking::Snapshot(_))
    }

    /// Return the DLPack device descriptor for this tensor.
    pub fn dlpack_device(&self) -> DLDevice {
        DLDevice {
            device_type: DLDeviceType::Cpu as i32,
            device_id: 0,
        }
    }

    /// Export a legacy capsule handle. Read-only foreign storage is copied
    /// because the legacy ABI cannot express its mutation restriction.
    pub fn to_dlpack(&self) -> PureResult<*mut DLManagedTensor> {
        Ok(self
            .export_dlpack(DlpackExportOptions {
                protocol: DlpackProtocol::Legacy,
                copy: DlpackCopyPolicy::IfNeeded,
            })?
            .into_raw()
            .cast())
    }

    /// Export a DLPack 1.0 handle. An explicit copy owns independent writable
    /// storage; otherwise read-only flags and shared-buffer lifetimes are preserved.
    pub fn to_dlpack_versioned(&self, copy: bool) -> PureResult<*mut DLManagedTensorVersioned> {
        Ok(self
            .export_dlpack(DlpackExportOptions {
                protocol: DlpackProtocol::Versioned,
                copy: if copy {
                    DlpackCopyPolicy::Always
                } else {
                    DlpackCopyPolicy::Never
                },
            })?
            .into_raw()
            .cast())
    }

    /// Export an owned, automatically released DLPack handle. Rust callers can
    /// pass it directly to [`Self::from_managed_dlpack`] without using raw pointers.
    pub fn export_dlpack(&self, options: DlpackExportOptions) -> PureResult<ManagedTensor> {
        self.layout.expect_row_major("dlpack export")?;
        let managed =
            dlpack::export_tensor(self.data.export_handle(), self.rows, self.cols, options)?;
        if options.copy != DlpackCopyPolicy::Always
            && matches!(self.data.backing, TensorBacking::Owned(_))
        {
            self.data.mutable_exported.store(true, Ordering::Release);
        }
        Ok(managed)
    }

    /// Return a zero-copy view of the tensor with new row/column dimensions.
    pub fn view(&self, rows: usize, cols: usize) -> PureResult<Tensor> {
        let expected = rows
            .checked_mul(cols)
            .ok_or(TensorError::InvalidDimensions { rows, cols })?;
        if expected != self.len() {
            return Err(TensorError::DataLength {
                expected,
                got: self.len(),
            });
        }
        self.layout
            .expect_row_major("Tensor::view requires row-major storage")?;
        Ok(Tensor {
            data: Arc::clone(&self.data),
            rows,
            cols,
            layout: Layout::RowMajor,
        })
    }

    /// Consume an owned DLPack handle, sharing contiguous 2D CPU f32 storage.
    /// Foreign storage is materialized before any Rust mutation. The producer
    /// is released exactly once, including when descriptor validation fails.
    pub fn from_managed_dlpack(managed: ManagedTensor) -> PureResult<Self> {
        let (foreign, rows, cols) = dlpack::import_tensor(managed)?;
        Ok(Self {
            data: Arc::new(TensorBuffer::from_foreign(foreign)),
            rows,
            cols,
            layout: Layout::RowMajor,
        })
    }

    /// Consume a legacy producer handle on success or error.
    ///
    /// # Safety
    /// The pointer ownership, buffer lifetime, and synchronization requirements
    /// of [`ManagedTensor::from_legacy`] apply. The pointer must not be used again
    /// after this call, including if validation fails.
    pub unsafe fn from_dlpack(managed: *mut DLManagedTensor) -> PureResult<Self> {
        Self::from_managed_dlpack(unsafe { ManagedTensor::from_legacy(managed)? })
    }

    /// Consume a versioned producer handle on success or error.
    ///
    /// # Safety
    /// The requirements of [`ManagedTensor::from_versioned`] apply. Unknown major
    /// versions are released without accessing fields beyond the stable prefix.
    pub unsafe fn from_dlpack_versioned(
        managed: *mut DLManagedTensorVersioned,
    ) -> PureResult<Self> {
        Self::from_managed_dlpack(unsafe { ManagedTensor::from_versioned(managed)? })
    }

    /// Matrix multiply (`self @ other`).
    pub fn matmul(&self, other: &Tensor) -> PureResult<Tensor> {
        self.matmul_with_backend(other, MatmulBackend::Auto)
    }

    /// Matrix multiply with an explicit backend selection.
    pub fn matmul_with_backend(
        &self,
        other: &Tensor,
        backend: MatmulBackend,
    ) -> PureResult<Tensor> {
        let rows = self.rows;
        let cols = other.cols;
        let mut tensor = Tensor::zeros(rows, cols)?;
        self.matmul_into_with_backend(other, &mut tensor, backend)?;
        Ok(tensor)
    }

    /// Matrix multiply into an existing tensor buffer.
    pub fn matmul_into_with_backend(
        &self,
        other: &Tensor,
        dst: &mut Tensor,
        backend: MatmulBackend,
    ) -> PureResult<()> {
        if self.cols != other.rows {
            return Err(TensorError::ShapeMismatch {
                left: self.shape(),
                right: other.shape(),
            });
        }
        let rows = self.rows;
        let cols = other.cols;
        let inner = self.cols;

        if dst.rows != rows || dst.cols != cols {
            return Err(TensorError::ShapeMismatch {
                left: (rows, cols),
                right: dst.shape(),
            });
        }

        if Arc::ptr_eq(&self.data, &dst.data) || Arc::ptr_eq(&other.data, &dst.data) {
            return Err(TensorError::InvalidValue {
                label: "matmul_out_alias",
            });
        }

        self.layout.expect_row_major("matmul lhs")?;
        dst.layout.expect_row_major("matmul destination")?;
        dst.layout = Layout::RowMajor;
        let execution = prepare_component_execution(
            TensorExecutionWorkload::DenseMatmul {
                rows: execution_dimension(rows)?,
                inner: execution_dimension(inner)?,
                cols: execution_dimension(cols)?,
            },
            "matmul",
            backend.tensor_execution_backend(),
        )?;

        let lhs = self.data();
        let mut scratch = aligned_zeroed(rows * cols);
        let work_slice = scratch.as_mut_slice();
        #[cfg(feature = "wgpu_dense")]
        let mut fallback_reason: Option<&'static str> = None;
        #[cfg(feature = "wgpu_dense")]
        let mut fallback_message: Option<String> = None;
        #[cfg(not(feature = "wgpu_dense"))]
        let fallback_reason: Option<&'static str> = None;
        #[cfg(not(feature = "wgpu_dense"))]
        let fallback_message: Option<String> = None;

        let completion = if rows == 0 || cols == 0 {
            completed_no_op_execution(execution)?
        } else {
            let backend_used = match backend {
                MatmulBackend::Auto => {
                    self.matmul_auto_into(other, work_slice, rows, inner, cols)?
                }
                MatmulBackend::CpuSimd => {
                    if !matches!(other.layout, Layout::RowMajor) {
                        return Err(TensorError::UnsupportedLayout {
                            label: "simd matmul expects row-major rhs",
                        });
                    }
                    cpu_dense::matmul_into(work_slice, lhs, other.data(), rows, inner, cols)
                        .map_err(|message| TensorError::BackendFailure {
                            backend: "cpu_simd",
                            message,
                        })?;
                    "cpu_simd"
                }
                MatmulBackend::CpuNaive => {
                    let packed = PackedB::from_tensor(other, Tile::col_major())?;
                    matmul_naive_packed_into(work_slice, lhs, rows, inner, cols, &packed);
                    "naive"
                }
                MatmulBackend::CpuFaer => {
                    let packed = PackedB::from_tensor(other, Tile::col_major())?;
                    let lhs_layout = self.layout.to_dense(rows, inner)?;
                    let rhs_layout = packed.layout().to_dense();
                    faer_dense::matmul_oriented_into(
                        work_slice,
                        lhs,
                        lhs_layout,
                        packed.as_slice(),
                        rhs_layout,
                        rows,
                        inner,
                        cols,
                    )
                    .map_err(|message| TensorError::BackendFailure {
                        backend: "faer",
                        message,
                    })?;
                    "faer"
                }
                #[cfg(feature = "wgpu_dense")]
                MatmulBackend::GpuWgpu => {
                    if !matches!(other.layout, Layout::RowMajor) {
                        return Err(TensorError::UnsupportedLayout {
                            label: "wgpu matmul expects row-major rhs",
                        });
                    }
                    let rhs = other.data();
                    match matmul_wgpu(lhs, rhs, rows, inner, cols) {
                        Ok(buffer) => {
                            work_slice.copy_from_slice(&buffer);
                            "wgpu"
                        }
                        Err(error)
                            if !strict_gpu_path() && wgpu_backend_runtime_unavailable(&error) =>
                        {
                            let packed = PackedB::from_tensor(other, Tile::col_major())?;
                            matmul_naive_packed_into(work_slice, lhs, rows, inner, cols, &packed);
                            fallback_reason = Some(WGPU_RUNTIME_FALLBACK_REASON);
                            fallback_message = Some(error.to_string());
                            "naive"
                        }
                        Err(error) => return Err(error),
                    }
                }
                #[cfg(feature = "hip")]
                MatmulBackend::GpuHip => {
                    if !matches!(other.layout, Layout::RowMajor) {
                        return Err(TensorError::UnsupportedLayout {
                            label: "hip matmul expects row-major rhs",
                        });
                    }
                    let rhs = other.data();
                    hip_dense::matmul_into(lhs, rhs, work_slice, rows, inner, cols).map_err(
                        |message| TensorError::BackendFailure {
                            backend: "hip",
                            message,
                        },
                    )?;
                    "hip"
                }
            };
            completed_component_execution(execution, backend_used, fallback_reason.is_some())?
        };
        Self::validate_finite_tensor_util_slice("matmul_output", scratch.as_slice())?;
        dst.data_mut().copy_from_slice(scratch.as_slice());

        crate::emit_tensor_op(
            "matmul",
            &[self.rows, self.cols, other.rows, other.cols],
            &[rows, cols],
        );
        emit_tensor_execution_receipt(completion, |data| {
            data.insert("rows".to_owned(), serde_json::json!(rows));
            data.insert("inner".to_owned(), serde_json::json!(inner));
            data.insert("cols".to_owned(), serde_json::json!(cols));
            data.insert(
                "lhs_layout".to_owned(),
                serde_json::json!(self.layout.as_str()),
            );
            data.insert(
                "rhs_layout".to_owned(),
                serde_json::json!(other.layout.as_str()),
            );
            if let Some(reason) = fallback_reason {
                data.insert(
                    "fallback".to_owned(),
                    wgpu_runtime_fallback_meta("naive", reason, fallback_message.as_deref()),
                );
            }
        });
        Ok(())
    }

    /// Matrix multiply followed by a scalar multiply, fused where the backend supports it.
    pub fn matmul_scaled_with_backend(
        &self,
        other: &Tensor,
        scale: f32,
        backend: MatmulBackend,
    ) -> PureResult<Tensor> {
        if self.cols != other.rows {
            return Err(TensorError::ShapeMismatch {
                left: self.shape(),
                right: other.shape(),
            });
        }
        Self::validate_scale_factor("matmul_scaled_factor", scale)?;

        let rows = self.rows;
        let cols = other.cols;
        let inner = self.cols;
        let mut tensor = Tensor::zeros(rows, cols)?;

        self.layout.expect_row_major("matmul lhs")?;
        tensor.layout.expect_row_major("matmul destination")?;
        tensor.layout = Layout::RowMajor;
        let execution = prepare_component_execution(
            TensorExecutionWorkload::DenseMatmul {
                rows: execution_dimension(rows)?,
                inner: execution_dimension(inner)?,
                cols: execution_dimension(cols)?,
            },
            "matmul_scaled",
            backend.tensor_execution_backend(),
        )?;

        let lhs = self.data();
        let dst_slice = tensor.data_mut();
        #[cfg(feature = "wgpu_dense")]
        let mut fallback_reason: Option<&'static str> = None;
        #[cfg(feature = "wgpu_dense")]
        let mut fallback_message: Option<String> = None;
        #[cfg(not(feature = "wgpu_dense"))]
        let fallback_reason: Option<&'static str> = None;
        #[cfg(not(feature = "wgpu_dense"))]
        let fallback_message: Option<String> = None;

        let completion = if rows == 0 || cols == 0 {
            completed_no_op_execution(execution)?
        } else {
            let backend_used = match backend {
                MatmulBackend::Auto => {
                    self.matmul_scaled_auto_into(other, scale, dst_slice, rows, inner, cols)?
                }
                MatmulBackend::CpuSimd => {
                    if !matches!(other.layout, Layout::RowMajor) {
                        return Err(TensorError::UnsupportedLayout {
                            label: "simd matmul expects row-major rhs",
                        });
                    }
                    cpu_dense::matmul_into(dst_slice, lhs, other.data(), rows, inner, cols)
                        .map_err(|message| TensorError::BackendFailure {
                            backend: "cpu_simd",
                            message,
                        })?;
                    scale_inplace(dst_slice, scale);
                    "cpu_simd"
                }
                MatmulBackend::CpuNaive => {
                    let packed = PackedB::from_tensor(other, Tile::col_major())?;
                    matmul_naive_packed_into(dst_slice, lhs, rows, inner, cols, &packed);
                    scale_inplace(dst_slice, scale);
                    "naive"
                }
                MatmulBackend::CpuFaer => {
                    let packed = PackedB::from_tensor(other, Tile::col_major())?;
                    let lhs_layout = self.layout.to_dense(rows, inner)?;
                    let rhs_layout = packed.layout().to_dense();
                    faer_dense::matmul_oriented_into(
                        dst_slice,
                        lhs,
                        lhs_layout,
                        packed.as_slice(),
                        rhs_layout,
                        rows,
                        inner,
                        cols,
                    )
                    .map_err(|message| TensorError::BackendFailure {
                        backend: "faer",
                        message,
                    })?;
                    scale_inplace(dst_slice, scale);
                    "faer"
                }
                #[cfg(feature = "wgpu_dense")]
                MatmulBackend::GpuWgpu => {
                    if !matches!(other.layout, Layout::RowMajor) {
                        return Err(TensorError::UnsupportedLayout {
                            label: "wgpu matmul expects row-major rhs",
                        });
                    }
                    match matmul_scaled_wgpu(lhs, other.data(), rows, inner, cols, scale) {
                        Ok(buffer) => {
                            dst_slice.copy_from_slice(&buffer);
                            "wgpu"
                        }
                        Err(error)
                            if !strict_gpu_path() && wgpu_backend_runtime_unavailable(&error) =>
                        {
                            let packed = PackedB::from_tensor(other, Tile::col_major())?;
                            matmul_naive_packed_into(dst_slice, lhs, rows, inner, cols, &packed);
                            scale_inplace(dst_slice, scale);
                            fallback_reason = Some(WGPU_RUNTIME_FALLBACK_REASON);
                            fallback_message = Some(error.to_string());
                            "naive"
                        }
                        Err(error) => return Err(error),
                    }
                }
                #[cfg(feature = "hip")]
                MatmulBackend::GpuHip => {
                    if !matches!(other.layout, Layout::RowMajor) {
                        return Err(TensorError::UnsupportedLayout {
                            label: "hip matmul expects row-major rhs",
                        });
                    }
                    hip_dense::matmul_scaled_into(
                        lhs,
                        other.data(),
                        dst_slice,
                        rows,
                        inner,
                        cols,
                        scale,
                    )
                    .map_err(|message| TensorError::BackendFailure {
                        backend: "hip",
                        message,
                    })?;
                    "hip"
                }
            };
            completed_component_execution(execution, backend_used, fallback_reason.is_some())?
        };
        Self::validate_finite_tensor_util_slice("matmul_scaled_output", dst_slice)?;

        crate::emit_tensor_op(
            "matmul_scaled",
            &[self.rows, self.cols, other.rows, other.cols],
            &[rows, cols],
        );
        emit_tensor_execution_receipt(completion, |data| {
            data.insert("rows".to_owned(), serde_json::json!(rows));
            data.insert("inner".to_owned(), serde_json::json!(inner));
            data.insert("cols".to_owned(), serde_json::json!(cols));
            data.insert(
                "lhs_layout".to_owned(),
                serde_json::json!(self.layout.as_str()),
            );
            data.insert(
                "rhs_layout".to_owned(),
                serde_json::json!(other.layout.as_str()),
            );
            data.insert("scale".to_owned(), serde_json::json!(scale));
            if let Some(reason) = fallback_reason {
                data.insert(
                    "fallback".to_owned(),
                    wgpu_runtime_fallback_meta("naive", reason, fallback_message.as_deref()),
                );
            }
        });
        Ok(tensor)
    }

    /// Computes `self.T @ other * scale` without materialising `self.T`.
    pub fn matmul_lhs_transpose_scaled_with_backend(
        &self,
        other: &Tensor,
        scale: f32,
        backend: MatmulBackend,
    ) -> PureResult<Tensor> {
        if self.rows != other.rows {
            return Err(TensorError::ShapeMismatch {
                left: self.shape(),
                right: other.shape(),
            });
        }
        Self::validate_scale_factor("matmul_lhs_transpose_scaled_factor", scale)?;

        let rows = self.cols;
        let inner = self.rows;
        let cols = other.cols;
        let mut tensor = Tensor::zeros(rows, cols)?;

        self.layout.expect_row_major("matmul lhs")?;
        other.layout.expect_row_major("matmul rhs")?;
        tensor.layout.expect_row_major("matmul destination")?;
        tensor.layout = Layout::RowMajor;
        let execution = prepare_component_execution(
            TensorExecutionWorkload::DenseMatmul {
                rows: execution_dimension(rows)?,
                inner: execution_dimension(inner)?,
                cols: execution_dimension(cols)?,
            },
            "matmul_lhs_transpose_scaled",
            backend.tensor_execution_backend(),
        )?;

        let dst_slice = tensor.data_mut();
        #[cfg(feature = "wgpu_dense")]
        let mut fallback_reason: Option<&'static str> = None;
        #[cfg(feature = "wgpu_dense")]
        let mut fallback_message: Option<String> = None;
        #[cfg(not(feature = "wgpu_dense"))]
        let fallback_reason: Option<&'static str> = None;
        #[cfg(not(feature = "wgpu_dense"))]
        let fallback_message: Option<String> = None;
        let completion = if rows == 0 || cols == 0 {
            completed_no_op_execution(execution)?
        } else {
            let backend_used = match backend {
                MatmulBackend::Auto => self.matmul_lhs_transpose_scaled_auto_into(
                    other, scale, dst_slice, rows, inner, cols,
                )?,
                MatmulBackend::CpuSimd => {
                    let mut lhs_transposed = aligned_zeroed(self.len());
                    for source_row in 0..inner {
                        for source_col in 0..rows {
                            lhs_transposed[source_col * inner + source_row] =
                                self.data()[source_row * rows + source_col];
                        }
                    }
                    cpu_dense::matmul_into(
                        dst_slice,
                        lhs_transposed.as_slice(),
                        other.data(),
                        rows,
                        inner,
                        cols,
                    )
                    .map_err(|message| TensorError::BackendFailure {
                        backend: "cpu_simd",
                        message,
                    })?;
                    scale_inplace(dst_slice, scale);
                    "cpu_simd"
                }
                MatmulBackend::CpuNaive => {
                    matmul_lhs_transpose_scaled_naive_into(
                        dst_slice,
                        self.data(),
                        other.data(),
                        inner,
                        rows,
                        cols,
                        scale,
                    );
                    "naive"
                }
                MatmulBackend::CpuFaer => {
                    faer_dense::matmul_oriented_into(
                        dst_slice,
                        self.data(),
                        faer_dense::DenseLayout::ColMajor,
                        other.data(),
                        other.layout.to_dense(inner, cols)?,
                        rows,
                        inner,
                        cols,
                    )
                    .map_err(|message| TensorError::BackendFailure {
                        backend: "faer",
                        message,
                    })?;
                    scale_inplace(dst_slice, scale);
                    "faer"
                }
                #[cfg(feature = "wgpu_dense")]
                MatmulBackend::GpuWgpu => {
                    match matmul_lhs_transpose_scaled_wgpu(
                        self.data(),
                        other.data(),
                        inner,
                        rows,
                        cols,
                        scale,
                    ) {
                        Ok(buffer) => {
                            dst_slice.copy_from_slice(&buffer);
                            "wgpu"
                        }
                        Err(error)
                            if !strict_gpu_path() && wgpu_backend_runtime_unavailable(&error) =>
                        {
                            matmul_lhs_transpose_scaled_naive_into(
                                dst_slice,
                                self.data(),
                                other.data(),
                                inner,
                                rows,
                                cols,
                                scale,
                            );
                            fallback_reason = Some(WGPU_RUNTIME_FALLBACK_REASON);
                            fallback_message = Some(error.to_string());
                            "naive"
                        }
                        Err(error) => return Err(error),
                    }
                }
                #[cfg(feature = "hip")]
                MatmulBackend::GpuHip => {
                    hip_dense::matmul_lhs_transpose_scaled_into(
                        self.data(),
                        other.data(),
                        dst_slice,
                        rows,
                        inner,
                        cols,
                        scale,
                    )
                    .map_err(|message| TensorError::BackendFailure {
                        backend: "hip",
                        message,
                    })?;
                    "hip"
                }
            };
            completed_component_execution(execution, backend_used, fallback_reason.is_some())?
        };
        Self::validate_finite_tensor_util_slice("matmul_lhs_transpose_scaled_output", dst_slice)?;

        crate::emit_tensor_op(
            "matmul_lhs_transpose_scaled",
            &[self.rows, self.cols, other.rows, other.cols],
            &[rows, cols],
        );
        emit_tensor_execution_receipt(completion, |data| {
            data.insert("rows".to_owned(), serde_json::json!(rows));
            data.insert("inner".to_owned(), serde_json::json!(inner));
            data.insert("cols".to_owned(), serde_json::json!(cols));
            data.insert(
                "lhs_layout".to_owned(),
                serde_json::json!(self.layout.as_str()),
            );
            data.insert(
                "rhs_layout".to_owned(),
                serde_json::json!(other.layout.as_str()),
            );
            data.insert("lhs_transpose".to_owned(), serde_json::json!(true));
            data.insert("scale".to_owned(), serde_json::json!(scale));
            if let Some(reason) = fallback_reason {
                data.insert(
                    "fallback".to_owned(),
                    wgpu_runtime_fallback_meta("naive", reason, fallback_message.as_deref()),
                );
            }
        });
        Ok(tensor)
    }

    /// Matrix multiply using a prepacked right-hand side operand.
    pub fn matmul_prepacked(&self, packed: &PackedB) -> PureResult<Tensor> {
        self.matmul_prepacked_with_backend(packed, MatmulBackend::Auto)
    }

    /// Matrix multiply against a prepacked operand with an explicit backend selection.
    pub fn matmul_prepacked_with_backend(
        &self,
        packed: &PackedB,
        backend: MatmulBackend,
    ) -> PureResult<Tensor> {
        let rows = self.rows;
        let cols = packed.cols();
        let mut tensor = Tensor::zeros(rows, cols)?;
        self.matmul_prepacked_into_with_backend(packed, &mut tensor, backend)?;
        Ok(tensor)
    }

    /// Matrix multiply against a prepacked operand followed by row-wise bias addition.
    pub fn matmul_prepacked_bias(&self, packed: &PackedB, bias: &[f32]) -> PureResult<Tensor> {
        self.matmul_prepacked_bias_with_backend(packed, bias, MatmulBackend::Auto)
    }

    /// Matrix multiply against a prepacked operand with fused bias where the backend supports it.
    pub fn matmul_prepacked_bias_with_backend(
        &self,
        packed: &PackedB,
        bias: &[f32],
        backend: MatmulBackend,
    ) -> PureResult<Tensor> {
        if self.cols != packed.inner() {
            return Err(TensorError::ShapeMismatch {
                left: self.shape(),
                right: (packed.inner(), packed.cols()),
            });
        }
        if bias.len() != packed.cols() {
            return Err(TensorError::DataLength {
                expected: packed.cols(),
                got: bias.len(),
            });
        }
        Self::validate_finite_tensor_util_slice("matmul_prepacked_bias_bias", bias)?;

        let rows = self.rows;
        let cols = packed.cols();
        let inner = packed.inner();
        let mut tensor = Tensor::zeros(rows, cols)?;

        self.layout.expect_row_major("matmul lhs")?;
        tensor.layout.expect_row_major("matmul destination")?;
        tensor.layout = Layout::RowMajor;
        let execution = prepare_component_execution(
            TensorExecutionWorkload::PrepackedMatmul {
                rows: execution_dimension(rows)?,
                inner: execution_dimension(inner)?,
                cols: execution_dimension(cols)?,
                bias: true,
            },
            "matmul_prepacked_bias",
            backend.tensor_execution_backend(),
        )?;

        let lhs = self.data();
        let dst_slice = tensor.data_mut();
        #[cfg(feature = "wgpu_dense")]
        let mut fallback_reason: Option<&'static str> = None;
        #[cfg(feature = "wgpu_dense")]
        let mut fallback_message: Option<String> = None;
        #[cfg(not(feature = "wgpu_dense"))]
        let fallback_reason: Option<&'static str> = None;
        #[cfg(not(feature = "wgpu_dense"))]
        let fallback_message: Option<String> = None;

        let completion = if rows == 0 || cols == 0 {
            completed_no_op_execution(execution)?
        } else {
            let backend_used = match backend {
                MatmulBackend::Auto => self
                    .matmul_prepacked_bias_auto_into(packed, bias, dst_slice, rows, inner, cols)?,
                MatmulBackend::CpuSimd => {
                    if !matches!(packed.layout(), PackedLayout::ColMajor) {
                        return Err(TensorError::UnsupportedLayout {
                            label: "simd matmul expects col-major packed rhs",
                        });
                    }
                    cpu_dense::matmul_packed_into(
                        dst_slice,
                        lhs,
                        packed.as_slice(),
                        rows,
                        inner,
                        cols,
                    )
                    .map_err(|message| TensorError::BackendFailure {
                        backend: "cpu_simd",
                        message,
                    })?;
                    add_bias_inplace(dst_slice, rows, cols, bias);
                    "cpu_simd"
                }
                MatmulBackend::CpuNaive => {
                    matmul_naive_packed_into(dst_slice, lhs, rows, inner, cols, packed);
                    add_bias_inplace(dst_slice, rows, cols, bias);
                    "naive"
                }
                MatmulBackend::CpuFaer => {
                    let lhs_layout = self.layout.to_dense(rows, inner)?;
                    let rhs_layout = packed.layout().to_dense();
                    faer_dense::matmul_oriented_into(
                        dst_slice,
                        lhs,
                        lhs_layout,
                        packed.as_slice(),
                        rhs_layout,
                        rows,
                        inner,
                        cols,
                    )
                    .map_err(|message| TensorError::BackendFailure {
                        backend: "faer",
                        message,
                    })?;
                    add_bias_inplace(dst_slice, rows, cols, bias);
                    "faer"
                }
                #[cfg(feature = "wgpu_dense")]
                MatmulBackend::GpuWgpu => {
                    match wgpu_dense::matmul_prepacked_bias(lhs, packed, bias, rows, inner, cols) {
                        Ok(buffer) => {
                            dst_slice.copy_from_slice(&buffer);
                            "wgpu"
                        }
                        Err(message)
                            if !strict_gpu_path() && wgpu_runtime_unavailable(&message) =>
                        {
                            matmul_naive_packed_into(dst_slice, lhs, rows, inner, cols, packed);
                            add_bias_inplace(dst_slice, rows, cols, bias);
                            fallback_reason = Some(WGPU_RUNTIME_FALLBACK_REASON);
                            fallback_message = Some(message);
                            "naive"
                        }
                        Err(message) => {
                            return Err(TensorError::BackendFailure {
                                backend: "wgpu",
                                message,
                            });
                        }
                    }
                }
                #[cfg(feature = "hip")]
                MatmulBackend::GpuHip => {
                    return Err(TensorError::BackendFailure {
                        backend: "hip",
                        message: "hip matmul does not yet support prepacked operands".into(),
                    });
                }
            };
            completed_component_execution(execution, backend_used, fallback_reason.is_some())?
        };
        Self::validate_finite_tensor_util_slice("matmul_prepacked_bias_output", dst_slice)?;

        crate::emit_tensor_op(
            "matmul_prepacked_bias",
            &[self.rows, self.cols, packed.inner(), packed.cols()],
            &[rows, cols],
        );
        emit_tensor_execution_receipt(completion, |data| {
            data.insert("rows".to_owned(), serde_json::json!(rows));
            data.insert("inner".to_owned(), serde_json::json!(inner));
            data.insert("cols".to_owned(), serde_json::json!(cols));
            data.insert(
                "lhs_layout".to_owned(),
                serde_json::json!(self.layout.as_str()),
            );
            data.insert("rhs_layout".to_owned(), serde_json::json!("packed"));
            data.insert(
                "packed_layout".to_owned(),
                serde_json::json!(packed.layout().as_str()),
            );
            data.insert(
                "packed_tile".to_owned(),
                serde_json::json!({
                    "tm": packed.tile().tm,
                    "tn": packed.tile().tn,
                    "tk": packed.tile().tk,
                }),
            );
            data.insert("fused_bias".to_owned(), serde_json::json!(true));
            if let Some(reason) = fallback_reason {
                data.insert(
                    "fallback".to_owned(),
                    wgpu_runtime_fallback_meta("naive", reason, fallback_message.as_deref()),
                );
            }
        });
        Ok(tensor)
    }

    /// Matrix multiply into an existing tensor buffer using a prepacked operand.
    pub fn matmul_prepacked_into_with_backend(
        &self,
        packed: &PackedB,
        dst: &mut Tensor,
        backend: MatmulBackend,
    ) -> PureResult<()> {
        if self.cols != packed.inner() {
            return Err(TensorError::ShapeMismatch {
                left: self.shape(),
                right: (packed.inner(), packed.cols()),
            });
        }

        let rows = self.rows;
        let cols = packed.cols();
        let inner = packed.inner();

        if dst.rows != rows || dst.cols != cols {
            return Err(TensorError::ShapeMismatch {
                left: (rows, cols),
                right: dst.shape(),
            });
        }

        if Arc::ptr_eq(&self.data, &dst.data) {
            return Err(TensorError::InvalidValue {
                label: "matmul_out_alias",
            });
        }

        self.layout.expect_row_major("matmul lhs")?;
        dst.layout.expect_row_major("matmul destination")?;
        dst.layout = Layout::RowMajor;
        let execution = prepare_component_execution(
            TensorExecutionWorkload::PrepackedMatmul {
                rows: execution_dimension(rows)?,
                inner: execution_dimension(inner)?,
                cols: execution_dimension(cols)?,
                bias: false,
            },
            "matmul_prepacked",
            backend.tensor_execution_backend(),
        )?;

        let lhs = self.data();
        let mut scratch = aligned_zeroed(rows * cols);
        let work_slice = scratch.as_mut_slice();
        #[cfg(feature = "wgpu_dense")]
        let mut fallback_reason: Option<&'static str> = None;
        #[cfg(feature = "wgpu_dense")]
        let mut fallback_message: Option<String> = None;
        #[cfg(not(feature = "wgpu_dense"))]
        let fallback_reason: Option<&'static str> = None;
        #[cfg(not(feature = "wgpu_dense"))]
        let fallback_message: Option<String> = None;

        let completion = if rows == 0 || cols == 0 {
            completed_no_op_execution(execution)?
        } else {
            let backend_used = match backend {
                MatmulBackend::Auto => {
                    self.matmul_prepacked_auto_into(packed, work_slice, rows, inner, cols)?
                }
                MatmulBackend::CpuSimd => {
                    if !matches!(packed.layout(), PackedLayout::ColMajor) {
                        return Err(TensorError::UnsupportedLayout {
                            label: "simd matmul expects col-major packed rhs",
                        });
                    }
                    cpu_dense::matmul_packed_into(
                        work_slice,
                        lhs,
                        packed.as_slice(),
                        rows,
                        inner,
                        cols,
                    )
                    .map_err(|message| TensorError::BackendFailure {
                        backend: "cpu_simd",
                        message,
                    })?;
                    "cpu_simd"
                }
                MatmulBackend::CpuNaive => {
                    matmul_naive_packed_into(work_slice, lhs, rows, inner, cols, packed);
                    "naive"
                }
                MatmulBackend::CpuFaer => {
                    let lhs_layout = self.layout.to_dense(rows, inner)?;
                    let rhs_layout = packed.layout().to_dense();
                    faer_dense::matmul_oriented_into(
                        work_slice,
                        lhs,
                        lhs_layout,
                        packed.as_slice(),
                        rhs_layout,
                        rows,
                        inner,
                        cols,
                    )
                    .map_err(|message| TensorError::BackendFailure {
                        backend: "faer",
                        message,
                    })?;
                    "faer"
                }
                #[cfg(feature = "wgpu_dense")]
                MatmulBackend::GpuWgpu => {
                    match wgpu_dense::matmul_prepacked(lhs, packed, rows, inner, cols) {
                        Ok(buffer) => {
                            work_slice.copy_from_slice(&buffer);
                            "wgpu"
                        }
                        Err(message)
                            if !strict_gpu_path() && wgpu_runtime_unavailable(&message) =>
                        {
                            matmul_naive_packed_into(work_slice, lhs, rows, inner, cols, packed);
                            fallback_reason = Some(WGPU_RUNTIME_FALLBACK_REASON);
                            fallback_message = Some(message);
                            "naive"
                        }
                        Err(message) => {
                            return Err(TensorError::BackendFailure {
                                backend: "wgpu",
                                message,
                            });
                        }
                    }
                }
                #[cfg(feature = "hip")]
                MatmulBackend::GpuHip => {
                    return Err(TensorError::BackendFailure {
                        backend: "hip",
                        message: "hip matmul does not yet support prepacked operands".into(),
                    });
                }
            };
            completed_component_execution(execution, backend_used, fallback_reason.is_some())?
        };
        Self::validate_finite_tensor_util_slice("matmul_prepacked_output", scratch.as_slice())?;
        dst.data_mut().copy_from_slice(scratch.as_slice());

        crate::emit_tensor_op(
            "matmul_prepacked",
            &[self.rows, self.cols, packed.inner(), packed.cols()],
            &[rows, cols],
        );
        emit_tensor_execution_receipt(completion, |data| {
            data.insert("rows".to_owned(), serde_json::json!(rows));
            data.insert("inner".to_owned(), serde_json::json!(inner));
            data.insert("cols".to_owned(), serde_json::json!(cols));
            data.insert(
                "lhs_layout".to_owned(),
                serde_json::json!(self.layout.as_str()),
            );
            data.insert("rhs_layout".to_owned(), serde_json::json!("packed"));
            data.insert(
                "packed_layout".to_owned(),
                serde_json::json!(packed.layout().as_str()),
            );
            data.insert(
                "packed_tile".to_owned(),
                serde_json::json!({
                    "tm": packed.tile().tm,
                    "tn": packed.tile().tn,
                    "tk": packed.tile().tk,
                }),
            );
            if let Some(reason) = fallback_reason {
                data.insert(
                    "fallback".to_owned(),
                    wgpu_runtime_fallback_meta("naive", reason, fallback_message.as_deref()),
                );
            }
        });
        Ok(())
    }

    /// Matrix multiply writing into an existing tensor using automatic backend selection.
    pub fn matmul_into(&self, other: &Tensor, dst: &mut Tensor) -> PureResult<()> {
        self.matmul_into_with_backend(other, dst, MatmulBackend::Auto)
    }

    fn matmul_auto_into(
        &self,
        other: &Tensor,
        dst: &mut [f32],
        rows: usize,
        inner: usize,
        cols: usize,
    ) -> PureResult<&'static str> {
        #[cfg(feature = "wgpu_dense")]
        {
            if matches!(other.layout, Layout::RowMajor)
                && wgpu_dense::is_available()
                && wgpu_dense::should_use(rows, inner, cols)
            {
                match wgpu_dense::matmul(self.data(), other.data(), rows, inner, cols) {
                    Ok(buffer) => {
                        dst.copy_from_slice(&buffer);
                        return Ok("wgpu");
                    }
                    Err(message) if strict_gpu_path() => {
                        return Err(strict_gpu_fallback_error("wgpu", "matmul", message));
                    }
                    Err(_) => {}
                }
            }
        }

        #[cfg(feature = "hip")]
        {
            if matches!(other.layout, Layout::RowMajor)
                && hip_dense::is_available()
                && hip_dense::should_use(rows, inner, cols)
            {
                match hip_dense::matmul_into(self.data(), other.data(), dst, rows, inner, cols) {
                    Ok(()) => return Ok("hip"),
                    Err(message) if strict_gpu_path() => {
                        return Err(strict_gpu_fallback_error("hip", "matmul", message));
                    }
                    Err(_) => {}
                }
            }
        }

        if matches!(other.layout, Layout::RowMajor) && cpu_dense::should_use(rows, inner, cols) {
            if let Ok(()) =
                cpu_dense::matmul_into(dst, self.data(), other.data(), rows, inner, cols)
            {
                return Ok("cpu_simd");
            }
        }

        let packed = PackedB::from_tensor(other, Tile::col_major())?;
        self.matmul_prepacked_auto_into(&packed, dst, rows, inner, cols)
    }

    fn matmul_scaled_auto_into(
        &self,
        other: &Tensor,
        scale: f32,
        dst: &mut [f32],
        rows: usize,
        inner: usize,
        cols: usize,
    ) -> PureResult<&'static str> {
        #[cfg(feature = "wgpu_dense")]
        {
            if matches!(other.layout, Layout::RowMajor)
                && wgpu_dense::is_available()
                && wgpu_dense::should_use(rows, inner, cols)
            {
                match wgpu_dense::matmul_scaled(self.data(), other.data(), rows, inner, cols, scale)
                {
                    Ok(buffer) => {
                        dst.copy_from_slice(&buffer);
                        return Ok("wgpu");
                    }
                    Err(message) if strict_gpu_path() => {
                        return Err(strict_gpu_fallback_error("wgpu", "matmul_scaled", message));
                    }
                    Err(_) => {}
                }
            }
        }

        #[cfg(feature = "hip")]
        {
            if matches!(other.layout, Layout::RowMajor)
                && hip_dense::is_available()
                && hip_dense::should_use(rows, inner, cols)
            {
                match hip_dense::matmul_scaled_into(
                    self.data(),
                    other.data(),
                    dst,
                    rows,
                    inner,
                    cols,
                    scale,
                ) {
                    Ok(()) => return Ok("hip"),
                    Err(message) if strict_gpu_path() => {
                        return Err(strict_gpu_fallback_error("hip", "matmul_scaled", message));
                    }
                    Err(_) => {}
                }
            }
        }

        if matches!(other.layout, Layout::RowMajor) && cpu_dense::should_use(rows, inner, cols) {
            if let Ok(()) =
                cpu_dense::matmul_into(dst, self.data(), other.data(), rows, inner, cols)
            {
                scale_inplace(dst, scale);
                return Ok("cpu_simd");
            }
        }

        if faer_dense::is_available() && faer_dense::should_use(rows, inner, cols) {
            let packed = PackedB::from_tensor(other, Tile::col_major())?;
            if let Ok(()) = faer_dense::matmul_oriented_into(
                dst,
                self.data(),
                self.layout.to_dense(rows, inner)?,
                packed.as_slice(),
                packed.layout().to_dense(),
                rows,
                inner,
                cols,
            ) {
                scale_inplace(dst, scale);
                return Ok("faer");
            }
        }

        let packed = PackedB::from_tensor(other, Tile::col_major())?;
        matmul_naive_packed_into(dst, self.data(), rows, inner, cols, &packed);
        scale_inplace(dst, scale);
        Ok("naive")
    }

    fn matmul_lhs_transpose_scaled_auto_into(
        &self,
        other: &Tensor,
        scale: f32,
        dst: &mut [f32],
        rows: usize,
        inner: usize,
        cols: usize,
    ) -> PureResult<&'static str> {
        #[cfg(feature = "wgpu_dense")]
        {
            if wgpu_dense::is_available() && wgpu_dense::should_use(rows, inner, cols) {
                match wgpu_dense::matmul_lhs_transpose_scaled(
                    self.data(),
                    other.data(),
                    inner,
                    rows,
                    cols,
                    scale,
                ) {
                    Ok(buffer) => {
                        dst.copy_from_slice(&buffer);
                        return Ok("wgpu");
                    }
                    Err(message) if strict_gpu_path() => {
                        return Err(strict_gpu_fallback_error(
                            "wgpu",
                            "matmul_lhs_transpose_scaled",
                            message,
                        ));
                    }
                    Err(_) => {}
                }
            }
        }

        #[cfg(feature = "hip")]
        {
            if hip_dense::is_available() && hip_dense::should_use(rows, inner, cols) {
                match hip_dense::matmul_lhs_transpose_scaled_into(
                    self.data(),
                    other.data(),
                    dst,
                    rows,
                    inner,
                    cols,
                    scale,
                ) {
                    Ok(()) => return Ok("hip"),
                    Err(message) if strict_gpu_path() => {
                        return Err(strict_gpu_fallback_error(
                            "hip",
                            "matmul_lhs_transpose_scaled",
                            message,
                        ));
                    }
                    Err(_) => {}
                }
            }
        }

        if faer_dense::is_available()
            && faer_dense::should_use(rows, inner, cols)
            && faer_dense::matmul_oriented_into(
                dst,
                self.data(),
                faer_dense::DenseLayout::ColMajor,
                other.data(),
                other.layout.to_dense(inner, cols)?,
                rows,
                inner,
                cols,
            )
            .is_ok()
        {
            scale_inplace(dst, scale);
            return Ok("faer");
        }

        matmul_lhs_transpose_scaled_naive_into(
            dst,
            self.data(),
            other.data(),
            inner,
            rows,
            cols,
            scale,
        );
        Ok("naive")
    }

    fn matmul_prepacked_auto_into(
        &self,
        packed: &PackedB,
        dst: &mut [f32],
        rows: usize,
        inner: usize,
        cols: usize,
    ) -> PureResult<&'static str> {
        #[cfg(feature = "wgpu_dense")]
        {
            if wgpu_dense::is_available() && wgpu_dense::should_use(rows, inner, cols) {
                match wgpu_dense::matmul_prepacked(self.data(), packed, rows, inner, cols) {
                    Ok(buffer) => {
                        dst.copy_from_slice(&buffer);
                        return Ok("wgpu");
                    }
                    Err(message) if strict_gpu_path() => {
                        return Err(strict_gpu_fallback_error(
                            "wgpu",
                            "matmul_prepacked",
                            message,
                        ));
                    }
                    Err(_) => {}
                }
            }
        }

        if faer_dense::is_available() && faer_dense::should_use(rows, inner, cols) {
            if let Ok(()) = faer_dense::matmul_oriented_into(
                dst,
                self.data(),
                self.layout.to_dense(rows, inner)?,
                packed.as_slice(),
                packed.layout().to_dense(),
                rows,
                inner,
                cols,
            ) {
                return Ok("faer");
            }
        }

        if cpu_dense::should_use(rows, inner, cols)
            && cpu_dense::matmul_packed_into(dst, self.data(), packed.as_slice(), rows, inner, cols)
                .is_ok()
        {
            return Ok("cpu_simd");
        }

        matmul_naive_packed_into(dst, self.data(), rows, inner, cols, packed);
        Ok("naive")
    }

    fn matmul_prepacked_bias_auto_into(
        &self,
        packed: &PackedB,
        bias: &[f32],
        dst: &mut [f32],
        rows: usize,
        inner: usize,
        cols: usize,
    ) -> PureResult<&'static str> {
        #[cfg(feature = "wgpu_dense")]
        {
            if wgpu_dense::is_available() && wgpu_dense::should_use(rows, inner, cols) {
                match wgpu_dense::matmul_prepacked_bias(
                    self.data(),
                    packed,
                    bias,
                    rows,
                    inner,
                    cols,
                ) {
                    Ok(buffer) => {
                        dst.copy_from_slice(&buffer);
                        return Ok("wgpu");
                    }
                    Err(message) if strict_gpu_path() => {
                        return Err(strict_gpu_fallback_error(
                            "wgpu",
                            "matmul_prepacked_bias",
                            message,
                        ));
                    }
                    Err(_) => {}
                }
            }
        }

        if faer_dense::is_available() && faer_dense::should_use(rows, inner, cols) {
            if let Ok(()) = faer_dense::matmul_oriented_into(
                dst,
                self.data(),
                self.layout.to_dense(rows, inner)?,
                packed.as_slice(),
                packed.layout().to_dense(),
                rows,
                inner,
                cols,
            ) {
                add_bias_inplace(dst, rows, cols, bias);
                return Ok("faer");
            }
        }

        if cpu_dense::should_use(rows, inner, cols)
            && cpu_dense::matmul_packed_into(dst, self.data(), packed.as_slice(), rows, inner, cols)
                .is_ok()
        {
            add_bias_inplace(dst, rows, cols, bias);
            return Ok("cpu_simd");
        }

        matmul_naive_packed_into(dst, self.data(), rows, inner, cols, packed);
        add_bias_inplace(dst, rows, cols, bias);
        Ok("naive")
    }

    /// Row-wise softmax using automatic backend selection.
    pub fn row_softmax(&self) -> PureResult<Tensor> {
        self.row_softmax_with_backend(SoftmaxBackend::Auto)
    }

    /// Row-wise softmax with explicit backend control.
    pub fn row_softmax_with_backend(&self, backend: SoftmaxBackend) -> PureResult<Tensor> {
        let rows = self.rows;
        let cols = self.cols;
        Self::validate_finite_tensor_util_slice("row_softmax_input", self.data())?;
        let execution = prepare_component_execution(
            TensorExecutionWorkload::Softmax {
                rows: execution_dimension(rows)?,
                cols: execution_dimension(cols)?,
            },
            "row_softmax",
            backend.tensor_execution_backend(),
        )?;

        let (output, completion, fallback_reason) = if rows == 0 || cols == 0 {
            (
                Tensor::zeros(rows, cols)?,
                completed_no_op_execution(execution)?,
                None,
            )
        } else {
            let (output, backend_used, fallback_reason) = match backend {
                SoftmaxBackend::Auto => self
                    .row_softmax_auto(rows, cols)
                    .map(|(tensor, backend)| (tensor, backend, None::<&'static str>)),
                SoftmaxBackend::Cpu => {
                    let buffer = row_softmax_cpu(self.data(), rows, cols);
                    Tensor::from_vec(rows, cols, buffer)
                        .map(|tensor| (tensor, "cpu", None::<&'static str>))
                }
                #[cfg(feature = "wgpu_dense")]
                SoftmaxBackend::GpuWgpu => self.row_softmax_wgpu_or_cpu(rows, cols),
            }?;
            let completion =
                completed_component_execution(execution, backend_used, fallback_reason.is_some())?;
            (output, completion, fallback_reason)
        };
        Self::validate_finite_tensor_util_slice("row_softmax_output", output.data())?;

        crate::emit_tensor_op("row_softmax", &[rows, cols], &[rows, cols]);
        emit_tensor_execution_receipt(completion, |data| {
            data.insert("rows".to_owned(), serde_json::json!(rows));
            data.insert("cols".to_owned(), serde_json::json!(cols));
            data.insert("layout".to_owned(), serde_json::json!(self.layout.as_str()));
            if let Some(reason) = fallback_reason {
                data.insert(
                    "fallback".to_owned(),
                    wgpu_runtime_fallback_meta("cpu", reason, None),
                );
            }
        });
        Ok(output)
    }

    /// Row-wise softmax probabilities with accompanying hardmax mask using automatic backend selection.
    pub fn row_softmax_hardmax(&self) -> PureResult<(Tensor, Tensor)> {
        self.row_softmax_hardmax_with_backend(SoftmaxBackend::Auto)
    }

    /// Row-wise softmax and hardmax pair with explicit backend control.
    pub fn row_softmax_hardmax_with_backend(
        &self,
        backend: SoftmaxBackend,
    ) -> PureResult<(Tensor, Tensor)> {
        let rows = self.rows;
        let cols = self.cols;
        Self::validate_finite_tensor_util_slice("row_softmax_hardmax_input", self.data())?;

        let (output, backend_used, fallback_reason) = match backend {
            SoftmaxBackend::Auto => self
                .row_softmax_hardmax_auto(rows, cols)
                .map(|(pair, backend)| (pair, backend, None::<&'static str>)),
            SoftmaxBackend::Cpu => {
                let result = self.hardmax_fusion(
                    rows,
                    cols,
                    HardmaxBackend::Cpu,
                    HardmaxMode::SoftmaxAndMask,
                )?;
                let backend_used = result.backend;
                let fallback_reason = result.fallback_reason;
                self.fusion_pair_to_tensors(rows, cols, result)
                    .map(|pair| (pair, backend_used, fallback_reason))
            }
            #[cfg(feature = "wgpu_dense")]
            SoftmaxBackend::GpuWgpu => {
                let result =
                    self.hardmax_fusion_wgpu_or_cpu(rows, cols, HardmaxMode::SoftmaxAndMask)?;
                let backend_used = result.backend;
                let fallback_reason = result.fallback_reason;
                self.fusion_pair_to_tensors(rows, cols, result)
                    .map(|pair| (pair, backend_used, fallback_reason))
            }
        }?;
        Self::validate_finite_tensor_util_slice("row_softmax_hardmax_softmax", output.0.data())?;
        Self::validate_finite_tensor_util_slice("row_softmax_hardmax_hardmax", output.1.data())?;

        crate::emit_tensor_op("row_softmax_hardmax", &[rows, cols], &[rows, cols]);
        if backend_used != "wgpu_dense" {
            crate::emit_tensor_op_meta("row_softmax_hardmax", || {
                serde_json::json!({
                    "backend": backend_used,
                    "requested_backend": backend.label(),
                    "rows": rows,
                    "cols": cols,
                    "layout": self.layout.as_str(),
                    "fallback": fallback_reason
                        .map(|reason| wgpu_runtime_fallback_meta("cpu", reason, None)),
                })
            });
        }
        Ok(output)
    }

    /// Row-wise softmax, hardmax, and spiral consensus payload using automatic backend selection.
    pub fn row_softmax_hardmax_spiral(&self) -> PureResult<SpiralSoftmaxHardmax> {
        self.row_softmax_hardmax_spiral_with_backend(SoftmaxBackend::Auto)
    }

    /// Row-wise softmax/hardmax/spiral payload with explicit backend control.
    pub fn row_softmax_hardmax_spiral_with_backend(
        &self,
        backend: SoftmaxBackend,
    ) -> PureResult<SpiralSoftmaxHardmax> {
        let rows = self.rows;
        let cols = self.cols;
        Self::validate_finite_tensor_util_slice("row_softmax_hardmax_spiral_input", self.data())?;

        let (output, backend_used, fallback_reason) = match backend {
            SoftmaxBackend::Auto => self
                .row_softmax_hardmax_spiral_auto(rows, cols)
                .map(|(spiral, backend)| (spiral, backend, None::<&'static str>)),
            SoftmaxBackend::Cpu => {
                let result = self.hardmax_fusion(
                    rows,
                    cols,
                    HardmaxBackend::Cpu,
                    HardmaxMode::SoftmaxAndMask,
                )?;
                let backend_used = result.backend;
                let fallback_reason = result.fallback_reason;
                self.fusion_pair_to_spiral(rows, cols, result)
                    .map(|spiral| (spiral, backend_used, fallback_reason))
            }
            #[cfg(feature = "wgpu_dense")]
            SoftmaxBackend::GpuWgpu => {
                let result =
                    self.hardmax_fusion_wgpu_or_cpu(rows, cols, HardmaxMode::SoftmaxAndMask)?;
                let backend_used = result.backend;
                let fallback_reason = result.fallback_reason;
                self.fusion_pair_to_spiral(rows, cols, result)
                    .map(|spiral| (spiral, backend_used, fallback_reason))
            }
        }?;
        Self::validate_finite_tensor_util_slice(
            "row_softmax_hardmax_spiral_softmax",
            output.softmax.data(),
        )?;
        Self::validate_finite_tensor_util_slice(
            "row_softmax_hardmax_spiral_hardmax",
            output.hardmax.data(),
        )?;
        Self::validate_finite_tensor_util_slice(
            "row_softmax_hardmax_spiral_spiral",
            output.spiral.data(),
        )?;

        crate::emit_tensor_op("row_softmax_hardmax_spiral", &[rows, cols], &[rows, cols]);
        if backend_used != "wgpu_dense" {
            crate::emit_tensor_op_meta("row_softmax_hardmax_spiral", || {
                serde_json::json!({
                    "backend": backend_used,
                    "requested_backend": backend.label(),
                    "rows": rows,
                    "cols": cols,
                    "layout": self.layout.as_str(),
                    "fallback": fallback_reason
                        .map(|reason| wgpu_runtime_fallback_meta("cpu", reason, None)),
                })
            });
        }
        Ok(output)
    }

    /// Row-wise hardmax using automatic backend selection.
    pub fn row_hardmax(&self) -> PureResult<Tensor> {
        self.row_hardmax_with_backend(HardmaxBackend::Auto)
    }

    /// Row-wise hardmax with explicit backend control.
    pub fn row_hardmax_with_backend(&self, backend: HardmaxBackend) -> PureResult<Tensor> {
        let rows = self.rows;
        let cols = self.cols;
        Self::validate_finite_tensor_util_slice("row_hardmax_input", self.data())?;

        let (output, backend_used, fallback_reason) = match backend {
            HardmaxBackend::Auto => self
                .row_hardmax_auto(rows, cols)
                .map(|(tensor, backend)| (tensor, backend, None::<&'static str>)),
            HardmaxBackend::Cpu => {
                let result =
                    self.hardmax_fusion(rows, cols, HardmaxBackend::Cpu, HardmaxMode::MaskOnly)?;
                let backend_used = result.backend;
                let fallback_reason = result.fallback_reason;
                Tensor::from_vec(rows, cols, result.hardmax)
                    .map(|tensor| (tensor, backend_used, fallback_reason))
            }
            #[cfg(feature = "wgpu_dense")]
            HardmaxBackend::GpuWgpu => {
                let result = self.hardmax_fusion_wgpu_or_cpu(rows, cols, HardmaxMode::MaskOnly)?;
                let backend_used = result.backend;
                let fallback_reason = result.fallback_reason;
                Tensor::from_vec(rows, cols, result.hardmax)
                    .map(|tensor| (tensor, backend_used, fallback_reason))
            }
        }?;
        Self::validate_finite_tensor_util_slice("row_hardmax_output", output.data())?;

        crate::emit_tensor_op("row_hardmax", &[rows, cols], &[rows, cols]);
        if backend_used != "wgpu_dense" {
            crate::emit_tensor_op_meta("row_hardmax", || {
                serde_json::json!({
                    "backend": backend_used,
                    "requested_backend": backend.label(),
                    "rows": rows,
                    "cols": cols,
                    "layout": self.layout.as_str(),
                    "fallback": fallback_reason
                        .map(|reason| wgpu_runtime_fallback_meta("cpu", reason, None)),
                })
            });
        }
        Ok(output)
    }

    #[cfg(feature = "wgpu_dense")]
    fn row_softmax_wgpu_or_cpu(
        &self,
        rows: usize,
        cols: usize,
    ) -> PureResult<(Tensor, &'static str, Option<&'static str>)> {
        match wgpu_dense::row_softmax(self.data(), rows, cols, self.layout) {
            Ok(data) => {
                Tensor::from_vec(rows, cols, data).map(|tensor| (tensor, "wgpu_dense", None))
            }
            Err(message) if !strict_gpu_path() && wgpu_runtime_unavailable(&message) => {
                let buffer = row_softmax_cpu(self.data(), rows, cols);
                Tensor::from_vec(rows, cols, buffer)
                    .map(|tensor| (tensor, "cpu", Some(WGPU_RUNTIME_FALLBACK_REASON)))
            }
            Err(message) => Err(TensorError::BackendFailure {
                backend: "wgpu",
                message,
            }),
        }
    }

    #[cfg(feature = "wgpu_dense")]
    fn hardmax_fusion_wgpu_or_cpu(
        &self,
        rows: usize,
        cols: usize,
        mode: HardmaxMode,
    ) -> PureResult<HardmaxFusionResult> {
        match self.hardmax_fusion(rows, cols, HardmaxBackend::GpuWgpu, mode) {
            Ok(result) => Ok(result),
            Err(error) if !strict_gpu_path() && wgpu_backend_runtime_unavailable(&error) => {
                let mut result = self.hardmax_fusion(rows, cols, HardmaxBackend::Cpu, mode)?;
                result.fallback_reason = Some(WGPU_RUNTIME_FALLBACK_REASON);
                Ok(result)
            }
            Err(error) => Err(error),
        }
    }

    fn row_softmax_auto(&self, rows: usize, cols: usize) -> PureResult<(Tensor, &'static str)> {
        #[cfg(feature = "wgpu_dense")]
        {
            if wgpu_dense::is_available() && wgpu_dense::supports_row_softmax(rows, cols) {
                match wgpu_dense::row_softmax(self.data(), rows, cols, self.layout) {
                    Ok(buffer) => {
                        return Tensor::from_vec(rows, cols, buffer)
                            .map(|tensor| (tensor, "wgpu_dense"));
                    }
                    Err(message) if strict_gpu_path() => {
                        return Err(strict_gpu_fallback_error("wgpu", "row_softmax", message));
                    }
                    Err(_) => {}
                }
            }
        }

        let buffer = row_softmax_cpu(self.data(), rows, cols);
        Tensor::from_vec(rows, cols, buffer).map(|tensor| (tensor, "cpu"))
    }

    fn row_softmax_hardmax_auto(
        &self,
        rows: usize,
        cols: usize,
    ) -> PureResult<((Tensor, Tensor), &'static str)> {
        let result = self.hardmax_fusion(
            rows,
            cols,
            HardmaxBackend::Auto,
            HardmaxMode::SoftmaxAndMask,
        )?;
        let backend_used = result.backend;
        self.fusion_pair_to_tensors(rows, cols, result)
            .map(|pair| (pair, backend_used))
    }

    fn row_softmax_hardmax_spiral_auto(
        &self,
        rows: usize,
        cols: usize,
    ) -> PureResult<(SpiralSoftmaxHardmax, &'static str)> {
        let result = self.hardmax_fusion(
            rows,
            cols,
            HardmaxBackend::Auto,
            HardmaxMode::SoftmaxAndMask,
        )?;
        let backend_used = result.backend;
        self.fusion_pair_to_spiral(rows, cols, result)
            .map(|spiral| (spiral, backend_used))
    }

    fn row_hardmax_auto(&self, rows: usize, cols: usize) -> PureResult<(Tensor, &'static str)> {
        let result =
            self.hardmax_fusion(rows, cols, HardmaxBackend::Auto, HardmaxMode::MaskOnly)?;
        let backend_used = result.backend;
        Tensor::from_vec(rows, cols, result.hardmax).map(|tensor| (tensor, backend_used))
    }

    fn hardmax_fusion(
        &self,
        rows: usize,
        cols: usize,
        backend: HardmaxBackend,
        mode: HardmaxMode,
    ) -> PureResult<HardmaxFusionResult> {
        HardmaxFusionPlan::new(self.data(), rows, cols)
            .layout(self.layout)
            .backend(backend)
            .mode(mode)
            .execute()
    }

    fn fusion_pair_to_tensors(
        &self,
        rows: usize,
        cols: usize,
        result: HardmaxFusionResult,
    ) -> PureResult<(Tensor, Tensor)> {
        let soft = result.softmax.ok_or_else(|| TensorError::BackendFailure {
            backend: "hardmax",
            message: "fusion result missing softmax payload".into(),
        })?;
        let soft_tensor = Tensor::from_vec(rows, cols, soft)?;
        let hard_tensor = Tensor::from_vec(rows, cols, result.hardmax)?;
        Ok((soft_tensor, hard_tensor))
    }

    fn fusion_pair_to_spiral(
        &self,
        rows: usize,
        cols: usize,
        result: HardmaxFusionResult,
    ) -> PureResult<SpiralSoftmaxHardmax> {
        let HardmaxFusionResult {
            backend: _,
            fallback_reason: _,
            softmax,
            hardmax,
            dp_reductions,
            einsum,
            fused_ops,
        } = result;

        let soft = softmax.ok_or_else(|| TensorError::BackendFailure {
            backend: "hardmax",
            message: "fusion result missing softmax payload".into(),
        })?;
        let hard = hardmax;
        let (spiral, mut metrics) = spiral_softmax_hardmax_consensus(&soft, &hard, rows, cols);

        if rows > 0 && cols > 0 {
            let total = (rows as f64) * (cols as f64);
            if total.is_finite() && total > 0.0 {
                let dp_ratio = (dp_reductions as f64) / total;
                let blended = (metrics.spiral_coherence + dp_ratio.clamp(0.0, 1.0)) * 0.5;
                metrics.spiral_coherence = blended;

                let fused_bias = if fused_ops.contains("wgpu") {
                    0.25
                } else if fused_ops.contains("par") {
                    0.18
                } else {
                    0.1
                };
                metrics.average_enrichment *= 1.0 + fused_bias * dp_ratio;

                if einsum.contains("argmax") {
                    metrics.mean_hardmass = metrics.mean_hardmass.max(dp_ratio);
                }
            }
        }

        let soft_tensor = Tensor::from_vec(rows, cols, soft)?;
        let hard_tensor = Tensor::from_vec(rows, cols, hard)?;
        let spiral_tensor = Tensor::from_vec(rows, cols, spiral)?;
        Ok(SpiralSoftmaxHardmax {
            softmax: soft_tensor,
            hardmax: hard_tensor,
            spiral: spiral_tensor,
            metrics,
        })
    }

    /// Layer normalisation over the last dimension (`cols`) with affine parameters.
    pub fn layer_norm_affine(
        &self,
        gamma: &Tensor,
        beta: &Tensor,
        epsilon: f32,
    ) -> PureResult<Tensor> {
        self.layer_norm_affine_with_backend(gamma, beta, epsilon, LayerNormBackend::Auto)
    }

    /// Layer normalisation with explicit backend control.
    pub fn layer_norm_affine_with_backend(
        &self,
        gamma: &Tensor,
        beta: &Tensor,
        epsilon: f32,
        backend: LayerNormBackend,
    ) -> PureResult<Tensor> {
        self.layer_norm_affine_add_impl(None, gamma, beta, epsilon, backend)
    }

    /// Layer normalisation over `self + residual` with affine parameters.
    pub fn layer_norm_affine_add(
        &self,
        residual: &Tensor,
        gamma: &Tensor,
        beta: &Tensor,
        epsilon: f32,
    ) -> PureResult<Tensor> {
        self.layer_norm_affine_add_with_backend(
            residual,
            gamma,
            beta,
            epsilon,
            LayerNormBackend::Auto,
        )
    }

    /// Layer normalisation over `self + residual` with explicit backend control.
    pub fn layer_norm_affine_add_with_backend(
        &self,
        residual: &Tensor,
        gamma: &Tensor,
        beta: &Tensor,
        epsilon: f32,
        backend: LayerNormBackend,
    ) -> PureResult<Tensor> {
        self.layer_norm_affine_add_impl(Some(residual), gamma, beta, epsilon, backend)
    }

    fn layer_norm_affine_add_impl(
        &self,
        residual: Option<&Tensor>,
        gamma: &Tensor,
        beta: &Tensor,
        epsilon: f32,
        backend: LayerNormBackend,
    ) -> PureResult<Tensor> {
        if !epsilon.is_finite() || epsilon < 0.0 {
            return Err(TensorError::NonFiniteValue {
                label: "layernorm_epsilon",
                value: epsilon,
            });
        }

        let (rows, cols) = self.shape();
        if cols == 0 {
            return Err(TensorError::InvalidDimensions { rows, cols });
        }
        self.layout.expect_row_major("layer_norm input")?;

        if gamma.shape() != (1, cols) {
            return Err(TensorError::ShapeMismatch {
                left: gamma.shape(),
                right: (1, cols),
            });
        }
        if beta.shape() != (1, cols) {
            return Err(TensorError::ShapeMismatch {
                left: beta.shape(),
                right: (1, cols),
            });
        }
        gamma.layout.expect_row_major("layer_norm gamma")?;
        beta.layout.expect_row_major("layer_norm beta")?;
        Self::validate_finite_tensor_util_slice("layer_norm_input", self.data())?;
        Self::validate_finite_tensor_util_slice("layer_norm_gamma", gamma.data())?;
        Self::validate_finite_tensor_util_slice("layer_norm_beta", beta.data())?;

        let residual_data = if let Some(residual) = residual {
            if residual.shape() != (rows, cols) {
                return Err(TensorError::ShapeMismatch {
                    left: residual.shape(),
                    right: (rows, cols),
                });
            }
            residual.layout.expect_row_major("layer_norm residual")?;
            Self::validate_finite_tensor_util_slice("layer_norm_residual", residual.data())?;
            Some(residual.data())
        } else {
            None
        };
        crate::normalization::validate_layer_norm_values(
            self.data(),
            residual_data,
            cols,
            epsilon,
        )?;
        let execution = prepare_component_execution(
            TensorExecutionWorkload::LayerNorm {
                rows: execution_dimension(rows)?,
                cols: execution_dimension(cols)?,
            },
            "layer_norm",
            backend.tensor_execution_backend(),
        )?;

        if rows == 0 {
            let tensor = Tensor::zeros(rows, cols)?;
            crate::emit_tensor_op("layer_norm", &[rows, cols], &[rows, cols]);
            emit_tensor_execution_receipt(completed_no_op_execution(execution)?, |data| {
                data.insert("rows".to_owned(), serde_json::json!(rows));
                data.insert("cols".to_owned(), serde_json::json!(cols));
                data.insert("epsilon".to_owned(), serde_json::json!(epsilon));
                data.insert(
                    "flags".to_owned(),
                    serde_json::json!({
                        "use_residual": residual_data.is_some(),
                        "empty": true,
                    }),
                );
            });
            return Ok(tensor);
        }

        let volume = rows
            .checked_mul(cols)
            .ok_or_else(|| TensorError::TensorVolumeExceeded {
                label: "layer_norm",
                volume: rows,
                max_volume: usize::MAX / cols.max(1),
            })?;

        let gamma_slice = gamma.data();
        let beta_slice = beta.data();
        #[cfg(feature = "wgpu_dense")]
        let mut fallback_reason: Option<&'static str> = None;
        #[cfg(feature = "wgpu_dense")]
        let mut fallback_message: Option<String> = None;
        #[cfg(not(feature = "wgpu_dense"))]
        let fallback_reason: Option<&'static str> = None;
        #[cfg(not(feature = "wgpu_dense"))]
        let fallback_message: Option<String> = None;

        let (tensor, backend_used): (Tensor, &'static str) = match backend {
            LayerNormBackend::Auto => {
                let prefer_wgpu = volume >= 4096;
                #[cfg(feature = "wgpu_dense")]
                {
                    if prefer_wgpu
                        && wgpu_dense::is_available()
                        && wgpu_dense::supports_layer_norm(rows, cols)
                    {
                        match Self::layer_norm_wgpu(
                            self.data(),
                            residual_data,
                            gamma_slice,
                            beta_slice,
                            rows,
                            cols,
                            epsilon,
                        ) {
                            Ok(tensor) => (tensor, "wgpu_dense"),
                            Err(message) if strict_gpu_path() => {
                                return Err(strict_gpu_fallback_error(
                                    "wgpu",
                                    "layer_norm",
                                    message,
                                ));
                            }
                            Err(_) => (
                                self.layer_norm_cpu(
                                    residual_data,
                                    gamma_slice,
                                    beta_slice,
                                    epsilon,
                                )?,
                                "cpu",
                            ),
                        }
                    } else {
                        (
                            self.layer_norm_cpu(residual_data, gamma_slice, beta_slice, epsilon)?,
                            "cpu",
                        )
                    }
                }
                #[cfg(not(feature = "wgpu_dense"))]
                {
                    let _ = prefer_wgpu;
                    (
                        self.layer_norm_cpu(residual_data, gamma_slice, beta_slice, epsilon)?,
                        "cpu",
                    )
                }
            }
            LayerNormBackend::Cpu => (
                self.layer_norm_cpu(residual_data, gamma_slice, beta_slice, epsilon)?,
                "cpu",
            ),
            LayerNormBackend::GpuWgpu => {
                #[cfg(feature = "wgpu_dense")]
                {
                    if !wgpu_dense::supports_layer_norm(rows, cols) {
                        return Err(TensorError::BackendFailure {
                            backend: "wgpu",
                            message: format!(
                                "layer_norm does not support shape {}x{} on the WGPU backend",
                                rows, cols
                            ),
                        });
                    }
                    match Self::layer_norm_wgpu(
                        self.data(),
                        residual_data,
                        gamma_slice,
                        beta_slice,
                        rows,
                        cols,
                        epsilon,
                    ) {
                        Ok(tensor) => (tensor, "wgpu_dense"),
                        Err(message)
                            if !strict_gpu_path() && wgpu_runtime_unavailable(&message) =>
                        {
                            let tensor = self.layer_norm_cpu(
                                residual_data,
                                gamma_slice,
                                beta_slice,
                                epsilon,
                            )?;
                            fallback_reason = Some(WGPU_RUNTIME_FALLBACK_REASON);
                            fallback_message = Some(message);
                            (tensor, "cpu")
                        }
                        Err(message) => {
                            return Err(TensorError::BackendFailure {
                                backend: "wgpu",
                                message,
                            });
                        }
                    }
                }
                #[cfg(not(feature = "wgpu_dense"))]
                {
                    return Err(TensorError::BackendFailure {
                        backend: "wgpu",
                        message: "wgpu backend disabled at compile time".into(),
                    });
                }
            }
        };
        let completion =
            completed_component_execution(execution, backend_used, fallback_reason.is_some())?;

        crate::emit_tensor_op("layer_norm", &[rows, cols], &[rows, cols]);
        emit_tensor_execution_receipt(completion, |data| {
            data.insert("rows".to_owned(), serde_json::json!(rows));
            data.insert("cols".to_owned(), serde_json::json!(cols));
            data.insert("epsilon".to_owned(), serde_json::json!(epsilon));
            data.insert(
                "flags".to_owned(),
                serde_json::json!({
                    "use_residual": residual_data.is_some(),
                }),
            );
            if let Some(reason) = fallback_reason {
                data.insert(
                    "fallback".to_owned(),
                    wgpu_runtime_fallback_meta("cpu", reason, fallback_message.as_deref()),
                );
            }
        });
        Ok(tensor)
    }

    #[cfg(feature = "wgpu_dense")]
    fn layer_norm_wgpu(
        input: &[f32],
        residual: Option<&[f32]>,
        gamma: &[f32],
        beta: &[f32],
        rows: usize,
        cols: usize,
        epsilon: f32,
    ) -> Result<Tensor, String> {
        let buffer = match residual {
            Some(residual_slice) => wgpu_dense::layer_norm_affine_add(
                input,
                residual_slice,
                gamma,
                beta,
                rows,
                cols,
                epsilon,
            ),
            None => wgpu_dense::layer_norm_affine(input, gamma, beta, rows, cols, epsilon),
        }?;
        Tensor::validate_finite_tensor_util_slice("layer_norm_output", buffer.as_slice())
            .map_err(|error| error.to_string())?;
        Tensor::from_vec(rows, cols, buffer).map_err(|error| error.to_string())
    }

    fn layer_norm_cpu(
        &self,
        residual: Option<&[f32]>,
        gamma: &[f32],
        beta: &[f32],
        epsilon: f32,
    ) -> PureResult<Tensor> {
        let (rows, cols) = self.shape();
        let mut output = vec![0.0f32; rows * cols];
        let input = self.data();

        for r in 0..rows {
            let offset = r * cols;
            let row = &input[offset..offset + cols];
            let row_residual = residual.map(|values| &values[offset..offset + cols]);
            let stats = crate::normalization::LayerNormRowStats::new(row, row_residual, epsilon);
            for c in 0..cols {
                let idx = offset + c;
                let normed =
                    stats.normalize(crate::normalization::layer_norm_value(row, row_residual, c));
                Self::validate_finite_tensor_util_value("layer_norm_normed", normed)?;
                output[idx] = normed * gamma[c] + beta[c];
                Self::validate_finite_tensor_util_value("layer_norm_output", output[idx])?;
            }
        }

        Tensor::from_vec(rows, cols, output)
    }

    /// Scaled dot-product attention using automatic backend selection.
    pub fn scaled_dot_attention(
        &self,
        keys: &Tensor,
        values: &Tensor,
        contexts: usize,
        sequence: usize,
        scale: f32,
    ) -> PureResult<Tensor> {
        self.scaled_dot_attention_with_backend(
            keys,
            values,
            contexts,
            sequence,
            scale,
            None,
            None,
            AttentionBackend::Auto,
        )
    }

    /// Scaled dot-product attention with optional biases and backend override.
    #[allow(clippy::too_many_arguments)]
    pub fn scaled_dot_attention_with_backend(
        &self,
        keys: &Tensor,
        values: &Tensor,
        contexts: usize,
        sequence: usize,
        scale: f32,
        z_bias: Option<&Tensor>,
        attn_bias: Option<&Tensor>,
        backend: AttentionBackend,
    ) -> PureResult<Tensor> {
        let expected_rows =
            contexts
                .checked_mul(sequence)
                .ok_or_else(|| TensorError::TensorVolumeExceeded {
                    label: "attention contexts*sequence",
                    volume: contexts,
                    max_volume: usize::MAX / sequence.max(1),
                })?;

        if self.rows != expected_rows {
            return Err(TensorError::ShapeMismatch {
                left: self.shape(),
                right: (expected_rows, self.cols),
            });
        }
        if keys.rows != expected_rows || keys.cols != self.cols {
            return Err(TensorError::ShapeMismatch {
                left: keys.shape(),
                right: (expected_rows, self.cols),
            });
        }
        if values.rows != expected_rows || values.cols != self.cols {
            return Err(TensorError::ShapeMismatch {
                left: values.shape(),
                right: (expected_rows, self.cols),
            });
        }

        let z_bias_slice = if let Some(bias) = z_bias {
            let (rows, cols) = bias.shape();
            if rows != contexts || cols != sequence {
                return Err(TensorError::ShapeMismatch {
                    left: bias.shape(),
                    right: (contexts, sequence),
                });
            }
            Some(bias.data())
        } else {
            None
        };

        let attn_bias_slice = if let Some(bias) = attn_bias {
            let (rows, cols) = bias.shape();
            if rows != expected_rows || cols != sequence {
                return Err(TensorError::ShapeMismatch {
                    left: bias.shape(),
                    right: (expected_rows, sequence),
                });
            }
            Some(bias.data())
        } else {
            None
        };

        Self::validate_scale_factor("scaled_dot_attention_scale", scale)?;
        Self::validate_finite_tensor_util_slice("scaled_dot_attention_query", self.data())?;
        Self::validate_finite_tensor_util_slice("scaled_dot_attention_key", keys.data())?;
        Self::validate_finite_tensor_util_slice("scaled_dot_attention_value", values.data())?;
        if let Some(bias) = z_bias_slice {
            Self::validate_finite_tensor_util_slice("scaled_dot_attention_z_bias", bias)?;
        }
        if let Some(bias) = attn_bias_slice {
            Self::validate_finite_tensor_util_slice("scaled_dot_attention_attn_bias", bias)?;
        }

        let head_dim = self.cols;
        let execution = prepare_component_execution(
            TensorExecutionWorkload::Attention {
                contexts: execution_dimension(contexts)?,
                sequence: execution_dimension(sequence)?,
                head_dim: execution_dimension(head_dim)?,
                z_bias: z_bias_slice.is_some(),
                attn_bias: attn_bias_slice.is_some(),
            },
            "scaled_dot_attention",
            backend.tensor_execution_backend(),
        )?;
        if expected_rows == 0 || head_dim == 0 {
            let tensor = Tensor::zeros(expected_rows, head_dim)?;
            crate::emit_tensor_op(
                "scaled_dot_attention",
                &[expected_rows, head_dim],
                &[expected_rows, head_dim],
            );
            emit_tensor_execution_receipt(completed_no_op_execution(execution)?, |data| {
                data.insert("contexts".to_owned(), serde_json::json!(contexts));
                data.insert("sequence".to_owned(), serde_json::json!(sequence));
                data.insert("head_dim".to_owned(), serde_json::json!(head_dim));
                data.insert("scale".to_owned(), serde_json::json!(scale));
                data.insert(
                    "flags".to_owned(),
                    serde_json::json!({
                        "use_z_bias": z_bias_slice.is_some(),
                        "use_attn_bias": attn_bias_slice.is_some(),
                        "empty": true,
                    }),
                );
            });
            return Ok(tensor);
        }
        let queries = self.data();
        let keys_data = keys.data();
        let values_data = values.data();
        #[cfg(feature = "wgpu_dense")]
        let mut fallback_reason: Option<&'static str> = None;
        #[cfg(feature = "wgpu_dense")]
        let mut fallback_message: Option<String> = None;
        #[cfg(not(feature = "wgpu_dense"))]
        let fallback_reason: Option<&'static str> = None;
        #[cfg(not(feature = "wgpu_dense"))]
        let fallback_message: Option<String> = None;

        let make_tensor = |buffer: Vec<f32>| {
            Self::validate_finite_tensor_util_slice(
                "scaled_dot_attention_output",
                buffer.as_slice(),
            )?;
            Tensor::from_vec(expected_rows, head_dim, buffer)
        };

        let (tensor, backend_used): (Tensor, &'static str) = match backend {
            AttentionBackend::Auto => {
                let wgpu_tensor: Option<Tensor> = {
                    #[cfg(feature = "wgpu_dense")]
                    {
                        if wgpu_dense::is_available()
                            && wgpu_dense::supports_fused_attention(contexts, sequence, head_dim)
                        {
                            match wgpu_dense::fused_attention(
                                queries,
                                keys_data,
                                values_data,
                                contexts,
                                sequence,
                                head_dim,
                                scale,
                                z_bias_slice,
                                attn_bias_slice,
                            ) {
                                Ok(buffer) => Some(make_tensor(buffer)?),
                                Err(message) if strict_gpu_path() => {
                                    return Err(strict_gpu_fallback_error(
                                        "wgpu",
                                        "scaled_dot_attention",
                                        message,
                                    ));
                                }
                                Err(_) => None,
                            }
                        } else {
                            None
                        }
                    }
                    #[cfg(not(feature = "wgpu_dense"))]
                    {
                        None
                    }
                };

                if let Some(tensor) = wgpu_tensor {
                    Ok((tensor, "wgpu_dense"))
                } else {
                    let buffer = fused_attention_cpu(
                        queries,
                        keys_data,
                        values_data,
                        contexts,
                        sequence,
                        head_dim,
                        scale,
                        z_bias_slice,
                        attn_bias_slice,
                    )?;
                    make_tensor(buffer).map(|tensor| (tensor, "cpu"))
                }
            }
            AttentionBackend::Cpu => {
                let buffer = fused_attention_cpu(
                    queries,
                    keys_data,
                    values_data,
                    contexts,
                    sequence,
                    head_dim,
                    scale,
                    z_bias_slice,
                    attn_bias_slice,
                )?;
                make_tensor(buffer).map(|tensor| (tensor, "cpu"))
            }
            #[cfg(feature = "wgpu_dense")]
            AttentionBackend::GpuWgpu => {
                match wgpu_dense::fused_attention(
                    queries,
                    keys_data,
                    values_data,
                    contexts,
                    sequence,
                    head_dim,
                    scale,
                    z_bias_slice,
                    attn_bias_slice,
                ) {
                    Ok(data) => make_tensor(data).map(|tensor| (tensor, "wgpu_dense")),
                    Err(message) if !strict_gpu_path() && wgpu_runtime_unavailable(&message) => {
                        let buffer = fused_attention_cpu(
                            queries,
                            keys_data,
                            values_data,
                            contexts,
                            sequence,
                            head_dim,
                            scale,
                            z_bias_slice,
                            attn_bias_slice,
                        )?;
                        fallback_reason = Some(WGPU_RUNTIME_FALLBACK_REASON);
                        fallback_message = Some(message);
                        make_tensor(buffer).map(|tensor| (tensor, "cpu"))
                    }
                    Err(message) => Err(TensorError::BackendFailure {
                        backend: "wgpu",
                        message,
                    }),
                }
            }
            #[cfg(not(feature = "wgpu_dense"))]
            AttentionBackend::GpuWgpu => Err(TensorError::BackendFailure {
                backend: "wgpu",
                message: "wgpu backend disabled at compile time".into(),
            }),
        }?;
        let completion =
            completed_component_execution(execution, backend_used, fallback_reason.is_some())?;

        crate::emit_tensor_op(
            "scaled_dot_attention",
            &[expected_rows, head_dim],
            &[expected_rows, head_dim],
        );
        emit_tensor_execution_receipt(completion, |data| {
            data.insert("contexts".to_owned(), serde_json::json!(contexts));
            data.insert("sequence".to_owned(), serde_json::json!(sequence));
            data.insert("head_dim".to_owned(), serde_json::json!(head_dim));
            data.insert("scale".to_owned(), serde_json::json!(scale));
            data.insert(
                "flags".to_owned(),
                serde_json::json!({
                    "use_z_bias": z_bias_slice.is_some(),
                    "use_attn_bias": attn_bias_slice.is_some(),
                }),
            );
            if let Some(reason) = fallback_reason {
                data.insert(
                    "fallback".to_owned(),
                    wgpu_runtime_fallback_meta("cpu", reason, fallback_message.as_deref()),
                );
            }
        });
        Ok(tensor)
    }

    /// Matrix multiply using the WGPU backend when available.
    #[cfg(feature = "wgpu_dense")]
    pub fn matmul_wgpu(&self, other: &Tensor) -> PureResult<Tensor> {
        if self.cols != other.rows {
            return Err(TensorError::ShapeMismatch {
                left: self.shape(),
                right: other.shape(),
            });
        }
        let data = wgpu_dense::matmul(self.data(), other.data(), self.rows, self.cols, other.cols)
            .map_err(|message| TensorError::BackendFailure {
                backend: "wgpu",
                message,
            })?;
        Tensor::from_vec(self.rows, other.cols, data)
    }

    #[allow(clippy::too_many_arguments)]
    fn emit_fused_matmul_meta(
        &self,
        op_name: &'static str,
        other: &Tensor,
        requested_backend: MatmulBackend,
        execution: FusedMatmulExecution,
        rows: usize,
        inner: usize,
        cols: usize,
    ) {
        crate::emit_tensor_op(
            op_name,
            &[self.rows, self.cols, other.rows, other.cols],
            &[rows, cols],
        );
        crate::emit_tensor_op_meta(op_name, || {
            serde_json::json!({
                "backend": execution.backend,
                "requested_backend": requested_backend.label(),
                "matmul_backend": execution.matmul_backend,
                "epilogue_backend": execution.epilogue_backend,
                "fusion": execution.fusion,
                "rows": rows,
                "inner": inner,
                "cols": cols,
                "lhs_layout": self.layout.as_str(),
                "rhs_layout": other.layout.as_str(),
            })
        });
    }

    /// Matrix multiply followed by bias addition and ReLU activation.
    pub fn matmul_bias_relu(&self, other: &Tensor, bias: &[f32]) -> PureResult<Tensor> {
        self.matmul_bias_relu_with_backend(other, bias, MatmulBackend::Auto)
    }

    /// Matrix multiply followed by bias addition and ReLU activation with explicit backend control.
    pub fn matmul_bias_relu_with_backend(
        &self,
        other: &Tensor,
        bias: &[f32],
        backend: MatmulBackend,
    ) -> PureResult<Tensor> {
        if self.cols != other.rows {
            return Err(TensorError::ShapeMismatch {
                left: self.shape(),
                right: other.shape(),
            });
        }
        if other.cols != bias.len() {
            return Err(TensorError::DataLength {
                expected: other.cols,
                got: bias.len(),
            });
        }

        let rows = self.rows;
        let cols = other.cols;
        let mut tensor = Tensor::zeros(rows, cols)?;
        self.matmul_bias_relu_into_with_backend(other, bias, &mut tensor, backend)?;
        Ok(tensor)
    }

    pub fn matmul_bias_relu_into_with_backend(
        &self,
        other: &Tensor,
        bias: &[f32],
        dst: &mut Tensor,
        backend: MatmulBackend,
    ) -> PureResult<()> {
        if self.cols != other.rows {
            return Err(TensorError::ShapeMismatch {
                left: self.shape(),
                right: other.shape(),
            });
        }
        if dst.rows != self.rows || dst.cols != other.cols {
            return Err(TensorError::ShapeMismatch {
                left: (self.rows, other.cols),
                right: dst.shape(),
            });
        }
        if other.cols != bias.len() {
            return Err(TensorError::DataLength {
                expected: other.cols,
                got: bias.len(),
            });
        }
        Self::validate_finite_tensor_util_slice("matmul_bias_relu_bias", bias)?;
        if Arc::ptr_eq(&self.data, &dst.data) || Arc::ptr_eq(&other.data, &dst.data) {
            return Err(TensorError::InvalidValue {
                label: "matmul_out_alias",
            });
        }

        let rows = self.rows;
        let cols = other.cols;
        let inner = self.cols;
        let mut scratch = aligned_zeroed(rows * cols);
        let work_slice = scratch.as_mut_slice();

        let backend_used = match backend {
            MatmulBackend::Auto => {
                self.matmul_bias_relu_into_auto(other, bias, work_slice, rows, inner, cols)?
            }
            MatmulBackend::CpuSimd => {
                cpu_dense::matmul_into(work_slice, self.data(), other.data(), rows, inner, cols)
                    .map_err(|message| TensorError::BackendFailure {
                        backend: "cpu_simd",
                        message,
                    })?;
                add_bias_relu_inplace(work_slice, rows, cols, bias);
                FusedMatmulExecution::host("cpu_simd")
            }
            MatmulBackend::CpuNaive => {
                matmul_naive_into(work_slice, self.data(), other.data(), rows, inner, cols);
                add_bias_relu_inplace(work_slice, rows, cols, bias);
                FusedMatmulExecution::host("naive")
            }
            MatmulBackend::CpuFaer => {
                faer_dense::matmul_into(work_slice, self.data(), other.data(), rows, inner, cols)
                    .map_err(|message| TensorError::BackendFailure {
                    backend: "faer",
                    message,
                })?;
                add_bias_relu_inplace(work_slice, rows, cols, bias);
                FusedMatmulExecution::host("faer")
            }
            #[cfg(feature = "wgpu_dense")]
            MatmulBackend::GpuWgpu => {
                let data = wgpu_dense::matmul_bias_relu(
                    self.data(),
                    other.data(),
                    bias,
                    rows,
                    inner,
                    cols,
                )
                .map_err(|message| TensorError::BackendFailure {
                    backend: "wgpu",
                    message,
                })?;
                work_slice.copy_from_slice(&data);
                FusedMatmulExecution::wgpu()
            }
            #[cfg(feature = "hip")]
            MatmulBackend::GpuHip => {
                hip_dense::matmul_bias_relu_into(
                    self.data(),
                    other.data(),
                    bias,
                    work_slice,
                    rows,
                    inner,
                    cols,
                )
                .map_err(|message| TensorError::BackendFailure {
                    backend: "hip",
                    message,
                })?;
                FusedMatmulExecution::hip()
            }
        };
        Self::validate_finite_tensor_util_slice("matmul_bias_relu_output", scratch.as_slice())?;
        dst.data_mut().copy_from_slice(scratch.as_slice());

        self.emit_fused_matmul_meta(
            "matmul_bias_relu",
            other,
            backend,
            backend_used,
            rows,
            inner,
            cols,
        );
        Ok(())
    }

    fn matmul_bias_relu_into_auto(
        &self,
        other: &Tensor,
        bias: &[f32],
        dst: &mut [f32],
        rows: usize,
        inner: usize,
        cols: usize,
    ) -> PureResult<FusedMatmulExecution> {
        #[cfg(feature = "wgpu_dense")]
        {
            if wgpu_dense::is_available() && wgpu_dense::should_use(rows, inner, cols) {
                match wgpu_dense::matmul_bias_relu(
                    self.data(),
                    other.data(),
                    bias,
                    rows,
                    inner,
                    cols,
                ) {
                    Ok(buffer) => {
                        dst.copy_from_slice(&buffer);
                        return Ok(FusedMatmulExecution::wgpu());
                    }
                    Err(message) if strict_gpu_path() => {
                        return Err(strict_gpu_fallback_error(
                            "wgpu",
                            "matmul_bias_relu",
                            message,
                        ));
                    }
                    Err(_) => {}
                }
            }
        }

        #[cfg(feature = "hip")]
        {
            if hip_dense::is_available() && hip_dense::should_use(rows, inner, cols) {
                match hip_dense::matmul_bias_relu_into(
                    self.data(),
                    other.data(),
                    bias,
                    dst,
                    rows,
                    inner,
                    cols,
                ) {
                    Ok(()) => return Ok(FusedMatmulExecution::hip()),
                    Err(message) if strict_gpu_path() => {
                        return Err(strict_gpu_fallback_error(
                            "hip",
                            "matmul_bias_relu",
                            message,
                        ));
                    }
                    Err(_) => {}
                }
            }
        }

        if cpu_dense::should_use(rows, inner, cols) {
            if let Ok(()) =
                cpu_dense::matmul_into(dst, self.data(), other.data(), rows, inner, cols)
            {
                add_bias_relu_inplace(dst, rows, cols, bias);
                return Ok(FusedMatmulExecution::host("cpu_simd"));
            }
        }

        if faer_dense::is_available() && faer_dense::should_use(rows, inner, cols) {
            if let Ok(()) =
                faer_dense::matmul_into(dst, self.data(), other.data(), rows, inner, cols)
            {
                add_bias_relu_inplace(dst, rows, cols, bias);
                return Ok(FusedMatmulExecution::host("faer"));
            }
        }

        matmul_naive_into(dst, self.data(), other.data(), rows, inner, cols);
        add_bias_relu_inplace(dst, rows, cols, bias);
        Ok(FusedMatmulExecution::host("naive"))
    }

    /// Matrix multiply followed by bias addition and GELU activation.
    pub fn matmul_bias_gelu(&self, other: &Tensor, bias: &[f32]) -> PureResult<Tensor> {
        self.matmul_bias_gelu_with_backend(other, bias, MatmulBackend::Auto)
    }

    /// Matrix multiply followed by bias addition and GELU activation with explicit backend control.
    pub fn matmul_bias_gelu_with_backend(
        &self,
        other: &Tensor,
        bias: &[f32],
        backend: MatmulBackend,
    ) -> PureResult<Tensor> {
        if self.cols != other.rows {
            return Err(TensorError::ShapeMismatch {
                left: self.shape(),
                right: other.shape(),
            });
        }
        if other.cols != bias.len() {
            return Err(TensorError::DataLength {
                expected: other.cols,
                got: bias.len(),
            });
        }
        Self::validate_finite_tensor_util_slice("matmul_bias_gelu_bias", bias)?;

        let rows = self.rows;
        let cols = other.cols;
        let inner = self.cols;

        let (data, backend_used) = match backend {
            MatmulBackend::Auto => self.matmul_bias_gelu_auto(other, bias, rows, inner, cols)?,
            MatmulBackend::CpuSimd => {
                let mut buffer = vec![0.0; rows * cols];
                cpu_dense::matmul_into(&mut buffer, self.data(), other.data(), rows, inner, cols)
                    .map_err(|message| TensorError::BackendFailure {
                    backend: "cpu_simd",
                    message,
                })?;
                add_bias_gelu_inplace(&mut buffer, rows, cols, bias);
                (buffer, FusedMatmulExecution::host("cpu_simd"))
            }
            MatmulBackend::CpuNaive => {
                let mut buffer = matmul_naive(self.data(), other.data(), rows, inner, cols);
                add_bias_gelu_inplace(&mut buffer, rows, cols, bias);
                (buffer, FusedMatmulExecution::host("naive"))
            }
            MatmulBackend::CpuFaer => {
                let mut buffer = faer_dense::matmul(self.data(), other.data(), rows, inner, cols)
                    .map_err(|message| TensorError::BackendFailure {
                    backend: "faer",
                    message,
                })?;
                add_bias_gelu_inplace(&mut buffer, rows, cols, bias);
                (buffer, FusedMatmulExecution::host("faer"))
            }
            #[cfg(feature = "wgpu_dense")]
            MatmulBackend::GpuWgpu => {
                let buffer = wgpu_dense::matmul_bias_gelu(
                    self.data(),
                    other.data(),
                    bias,
                    rows,
                    inner,
                    cols,
                )
                .map_err(|message| TensorError::BackendFailure {
                    backend: "wgpu",
                    message,
                })?;
                (buffer, FusedMatmulExecution::wgpu())
            }
            #[cfg(feature = "hip")]
            MatmulBackend::GpuHip => {
                let mut buffer = vec![0.0; rows * cols];
                hip_dense::matmul_bias_gelu_into(
                    self.data(),
                    other.data(),
                    bias,
                    &mut buffer,
                    rows,
                    inner,
                    cols,
                )
                .map_err(|message| TensorError::BackendFailure {
                    backend: "hip",
                    message,
                })?;
                (buffer, FusedMatmulExecution::hip())
            }
        };

        Self::validate_finite_tensor_util_slice("matmul_bias_gelu_output", data.as_slice())?;
        let tensor = Tensor::from_vec(rows, cols, data)?;
        self.emit_fused_matmul_meta(
            "matmul_bias_gelu",
            other,
            backend,
            backend_used,
            rows,
            inner,
            cols,
        );
        Ok(tensor)
    }

    fn matmul_bias_gelu_auto(
        &self,
        other: &Tensor,
        bias: &[f32],
        rows: usize,
        inner: usize,
        cols: usize,
    ) -> PureResult<(Vec<f32>, FusedMatmulExecution)> {
        #[cfg(feature = "wgpu_dense")]
        {
            if wgpu_dense::is_available() && wgpu_dense::should_use(rows, inner, cols) {
                match wgpu_dense::matmul_bias_gelu(
                    self.data(),
                    other.data(),
                    bias,
                    rows,
                    inner,
                    cols,
                ) {
                    Ok(buffer) => return Ok((buffer, FusedMatmulExecution::wgpu())),
                    Err(message) if strict_gpu_path() => {
                        return Err(strict_gpu_fallback_error(
                            "wgpu",
                            "matmul_bias_gelu",
                            message,
                        ));
                    }
                    Err(_) => {}
                }
            }
        }

        #[cfg(feature = "hip")]
        {
            if hip_dense::is_available() && hip_dense::should_use(rows, inner, cols) {
                let mut buffer = vec![0.0; rows * cols];
                match hip_dense::matmul_bias_gelu_into(
                    self.data(),
                    other.data(),
                    bias,
                    &mut buffer,
                    rows,
                    inner,
                    cols,
                ) {
                    Ok(()) => return Ok((buffer, FusedMatmulExecution::hip())),
                    Err(message) if strict_gpu_path() => {
                        return Err(strict_gpu_fallback_error(
                            "hip",
                            "matmul_bias_gelu",
                            message,
                        ));
                    }
                    Err(_) => {}
                }
            }
        }

        if cpu_dense::should_use(rows, inner, cols) {
            let mut buffer = vec![0.0; rows * cols];
            if cpu_dense::matmul_into(&mut buffer, self.data(), other.data(), rows, inner, cols)
                .is_ok()
            {
                add_bias_gelu_inplace(&mut buffer, rows, cols, bias);
                return Ok((buffer, FusedMatmulExecution::host("cpu_simd")));
            }
        }

        if faer_dense::is_available() && faer_dense::should_use(rows, inner, cols) {
            if let Ok(mut buffer) = faer_dense::matmul(self.data(), other.data(), rows, inner, cols)
            {
                add_bias_gelu_inplace(&mut buffer, rows, cols, bias);
                return Ok((buffer, FusedMatmulExecution::host("faer")));
            }
        }

        let mut buffer = matmul_naive(self.data(), other.data(), rows, inner, cols);
        add_bias_gelu_inplace(&mut buffer, rows, cols, bias);
        Ok((buffer, FusedMatmulExecution::host("naive")))
    }

    /// Matrix multiply with bias, residual addition, and ReLU activation.
    pub fn matmul_bias_add_relu(
        &self,
        other: &Tensor,
        bias: &[f32],
        residual: &Tensor,
    ) -> PureResult<Tensor> {
        self.matmul_bias_add_relu_with_backend(other, bias, residual, MatmulBackend::Auto)
    }

    /// Matrix multiply with bias, residual addition, and ReLU activation with explicit backend control.
    pub fn matmul_bias_add_relu_with_backend(
        &self,
        other: &Tensor,
        bias: &[f32],
        residual: &Tensor,
        backend: MatmulBackend,
    ) -> PureResult<Tensor> {
        if self.cols != other.rows {
            return Err(TensorError::ShapeMismatch {
                left: self.shape(),
                right: other.shape(),
            });
        }
        if other.cols != bias.len() {
            return Err(TensorError::DataLength {
                expected: other.cols,
                got: bias.len(),
            });
        }
        if residual.shape() != (self.rows, other.cols) {
            return Err(TensorError::ShapeMismatch {
                left: residual.shape(),
                right: (self.rows, other.cols),
            });
        }

        let rows = self.rows;
        let cols = other.cols;
        let mut tensor = Tensor::zeros(rows, cols)?;
        self.matmul_bias_add_relu_into_with_backend(other, bias, residual, &mut tensor, backend)?;
        Ok(tensor)
    }

    pub fn matmul_bias_add_relu_into_with_backend(
        &self,
        other: &Tensor,
        bias: &[f32],
        residual: &Tensor,
        dst: &mut Tensor,
        backend: MatmulBackend,
    ) -> PureResult<()> {
        if self.cols != other.rows {
            return Err(TensorError::ShapeMismatch {
                left: self.shape(),
                right: other.shape(),
            });
        }
        if dst.rows != self.rows || dst.cols != other.cols {
            return Err(TensorError::ShapeMismatch {
                left: (self.rows, other.cols),
                right: dst.shape(),
            });
        }
        if other.cols != bias.len() {
            return Err(TensorError::DataLength {
                expected: other.cols,
                got: bias.len(),
            });
        }
        Self::validate_finite_tensor_util_slice("matmul_bias_add_relu_bias", bias)?;
        if residual.shape() != (self.rows, other.cols) {
            return Err(TensorError::ShapeMismatch {
                left: residual.shape(),
                right: (self.rows, other.cols),
            });
        }
        Self::validate_finite_tensor_util_slice("matmul_bias_add_relu_residual", residual.data())?;
        if Arc::ptr_eq(&self.data, &dst.data)
            || Arc::ptr_eq(&other.data, &dst.data)
            || Arc::ptr_eq(&residual.data, &dst.data)
        {
            return Err(TensorError::InvalidValue {
                label: "matmul_out_alias",
            });
        }

        let rows = self.rows;
        let cols = other.cols;
        let inner = self.cols;
        let mut scratch = aligned_zeroed(rows * cols);
        let work_slice = scratch.as_mut_slice();

        let backend_used = match backend {
            MatmulBackend::Auto => self.matmul_bias_add_relu_into_auto(
                other, bias, residual, work_slice, rows, inner, cols,
            )?,
            MatmulBackend::CpuSimd => {
                cpu_dense::matmul_into(work_slice, self.data(), other.data(), rows, inner, cols)
                    .map_err(|message| TensorError::BackendFailure {
                        backend: "cpu_simd",
                        message,
                    })?;
                add_bias_residual_relu_inplace(work_slice, rows, cols, bias, residual.data());
                FusedMatmulExecution::host("cpu_simd")
            }
            MatmulBackend::CpuNaive => {
                matmul_naive_into(work_slice, self.data(), other.data(), rows, inner, cols);
                add_bias_residual_relu_inplace(work_slice, rows, cols, bias, residual.data());
                FusedMatmulExecution::host("naive")
            }
            MatmulBackend::CpuFaer => {
                faer_dense::matmul_into(work_slice, self.data(), other.data(), rows, inner, cols)
                    .map_err(|message| TensorError::BackendFailure {
                    backend: "faer",
                    message,
                })?;
                add_bias_residual_relu_inplace(work_slice, rows, cols, bias, residual.data());
                FusedMatmulExecution::host("faer")
            }
            #[cfg(feature = "wgpu_dense")]
            MatmulBackend::GpuWgpu => {
                let data = wgpu_dense::matmul_bias_add_relu(
                    self.data(),
                    other.data(),
                    bias,
                    residual.data(),
                    rows,
                    inner,
                    cols,
                )
                .map_err(|message| TensorError::BackendFailure {
                    backend: "wgpu",
                    message,
                })?;
                work_slice.copy_from_slice(&data);
                FusedMatmulExecution::wgpu()
            }
            #[cfg(feature = "hip")]
            MatmulBackend::GpuHip => {
                hip_dense::matmul_bias_add_relu_into(
                    self.data(),
                    other.data(),
                    bias,
                    residual.data(),
                    work_slice,
                    rows,
                    inner,
                    cols,
                )
                .map_err(|message| TensorError::BackendFailure {
                    backend: "hip",
                    message,
                })?;
                FusedMatmulExecution::hip()
            }
        };
        Self::validate_finite_tensor_util_slice("matmul_bias_add_relu_output", scratch.as_slice())?;
        dst.data_mut().copy_from_slice(scratch.as_slice());

        self.emit_fused_matmul_meta(
            "matmul_bias_add_relu",
            other,
            backend,
            backend_used,
            rows,
            inner,
            cols,
        );
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn matmul_bias_add_relu_into_auto(
        &self,
        other: &Tensor,
        bias: &[f32],
        residual: &Tensor,
        dst: &mut [f32],
        rows: usize,
        inner: usize,
        cols: usize,
    ) -> PureResult<FusedMatmulExecution> {
        #[cfg(feature = "wgpu_dense")]
        {
            if wgpu_dense::is_available() && wgpu_dense::should_use(rows, inner, cols) {
                match wgpu_dense::matmul_bias_add_relu(
                    self.data(),
                    other.data(),
                    bias,
                    residual.data(),
                    rows,
                    inner,
                    cols,
                ) {
                    Ok(buffer) => {
                        dst.copy_from_slice(&buffer);
                        return Ok(FusedMatmulExecution::wgpu());
                    }
                    Err(message) if strict_gpu_path() => {
                        return Err(strict_gpu_fallback_error(
                            "wgpu",
                            "matmul_bias_add_relu",
                            message,
                        ));
                    }
                    Err(_) => {}
                }
            }
        }

        #[cfg(feature = "hip")]
        {
            if hip_dense::is_available() && hip_dense::should_use(rows, inner, cols) {
                match hip_dense::matmul_bias_add_relu_into(
                    self.data(),
                    other.data(),
                    bias,
                    residual.data(),
                    dst,
                    rows,
                    inner,
                    cols,
                ) {
                    Ok(()) => return Ok(FusedMatmulExecution::hip()),
                    Err(message) if strict_gpu_path() => {
                        return Err(strict_gpu_fallback_error(
                            "hip",
                            "matmul_bias_add_relu",
                            message,
                        ));
                    }
                    Err(_) => {}
                }
            }
        }

        if cpu_dense::should_use(rows, inner, cols) {
            if let Ok(()) =
                cpu_dense::matmul_into(dst, self.data(), other.data(), rows, inner, cols)
            {
                add_bias_residual_relu_inplace(dst, rows, cols, bias, residual.data());
                return Ok(FusedMatmulExecution::host("cpu_simd"));
            }
        }

        if faer_dense::is_available() && faer_dense::should_use(rows, inner, cols) {
            if let Ok(()) =
                faer_dense::matmul_into(dst, self.data(), other.data(), rows, inner, cols)
            {
                add_bias_residual_relu_inplace(dst, rows, cols, bias, residual.data());
                return Ok(FusedMatmulExecution::host("faer"));
            }
        }

        matmul_naive_into(dst, self.data(), other.data(), rows, inner, cols);
        add_bias_residual_relu_inplace(dst, rows, cols, bias, residual.data());
        Ok(FusedMatmulExecution::host("naive"))
    }

    /// Matrix multiply with bias, residual addition, and GELU activation.
    pub fn matmul_bias_add_gelu(
        &self,
        other: &Tensor,
        bias: &[f32],
        residual: &Tensor,
    ) -> PureResult<Tensor> {
        self.matmul_bias_add_gelu_with_backend(other, bias, residual, MatmulBackend::Auto)
    }

    /// Matrix multiply with bias, residual addition, and GELU activation with explicit backend control.
    pub fn matmul_bias_add_gelu_with_backend(
        &self,
        other: &Tensor,
        bias: &[f32],
        residual: &Tensor,
        backend: MatmulBackend,
    ) -> PureResult<Tensor> {
        if self.cols != other.rows {
            return Err(TensorError::ShapeMismatch {
                left: self.shape(),
                right: other.shape(),
            });
        }
        if other.cols != bias.len() {
            return Err(TensorError::DataLength {
                expected: other.cols,
                got: bias.len(),
            });
        }
        Self::validate_finite_tensor_util_slice("matmul_bias_add_gelu_bias", bias)?;
        if residual.shape() != (self.rows, other.cols) {
            return Err(TensorError::ShapeMismatch {
                left: residual.shape(),
                right: (self.rows, other.cols),
            });
        }
        Self::validate_finite_tensor_util_slice("matmul_bias_add_gelu_residual", residual.data())?;

        let rows = self.rows;
        let cols = other.cols;
        let inner = self.cols;

        let (data, backend_used) = match backend {
            MatmulBackend::Auto => {
                self.matmul_bias_add_gelu_auto(other, bias, residual, rows, inner, cols)?
            }
            MatmulBackend::CpuSimd => {
                let mut buffer = vec![0.0; rows * cols];
                cpu_dense::matmul_into(&mut buffer, self.data(), other.data(), rows, inner, cols)
                    .map_err(|message| TensorError::BackendFailure {
                    backend: "cpu_simd",
                    message,
                })?;
                add_bias_residual_gelu_inplace(&mut buffer, rows, cols, bias, residual.data());
                (buffer, FusedMatmulExecution::host("cpu_simd"))
            }
            MatmulBackend::CpuNaive => {
                let mut buffer = matmul_naive(self.data(), other.data(), rows, inner, cols);
                add_bias_residual_gelu_inplace(&mut buffer, rows, cols, bias, residual.data());
                (buffer, FusedMatmulExecution::host("naive"))
            }
            MatmulBackend::CpuFaer => {
                let mut buffer = faer_dense::matmul(self.data(), other.data(), rows, inner, cols)
                    .map_err(|message| TensorError::BackendFailure {
                    backend: "faer",
                    message,
                })?;
                add_bias_residual_gelu_inplace(&mut buffer, rows, cols, bias, residual.data());
                (buffer, FusedMatmulExecution::host("faer"))
            }
            #[cfg(feature = "wgpu_dense")]
            MatmulBackend::GpuWgpu => {
                let buffer = wgpu_dense::matmul_bias_add_gelu(
                    self.data(),
                    other.data(),
                    bias,
                    residual.data(),
                    rows,
                    inner,
                    cols,
                )
                .map_err(|message| TensorError::BackendFailure {
                    backend: "wgpu",
                    message,
                })?;
                (buffer, FusedMatmulExecution::wgpu())
            }
            #[cfg(feature = "hip")]
            MatmulBackend::GpuHip => {
                let mut buffer = vec![0.0; rows * cols];
                hip_dense::matmul_bias_add_gelu_into(
                    self.data(),
                    other.data(),
                    bias,
                    residual.data(),
                    &mut buffer,
                    rows,
                    inner,
                    cols,
                )
                .map_err(|message| TensorError::BackendFailure {
                    backend: "hip",
                    message,
                })?;
                (buffer, FusedMatmulExecution::hip())
            }
        };

        Self::validate_finite_tensor_util_slice("matmul_bias_add_gelu_output", data.as_slice())?;
        let tensor = Tensor::from_vec(rows, cols, data)?;
        self.emit_fused_matmul_meta(
            "matmul_bias_add_gelu",
            other,
            backend,
            backend_used,
            rows,
            inner,
            cols,
        );
        Ok(tensor)
    }

    fn matmul_bias_add_gelu_auto(
        &self,
        other: &Tensor,
        bias: &[f32],
        residual: &Tensor,
        rows: usize,
        inner: usize,
        cols: usize,
    ) -> PureResult<(Vec<f32>, FusedMatmulExecution)> {
        #[cfg(feature = "wgpu_dense")]
        {
            if wgpu_dense::is_available() && wgpu_dense::should_use(rows, inner, cols) {
                match wgpu_dense::matmul_bias_add_gelu(
                    self.data(),
                    other.data(),
                    bias,
                    residual.data(),
                    rows,
                    inner,
                    cols,
                ) {
                    Ok(buffer) => return Ok((buffer, FusedMatmulExecution::wgpu())),
                    Err(message) if strict_gpu_path() => {
                        return Err(strict_gpu_fallback_error(
                            "wgpu",
                            "matmul_bias_add_gelu",
                            message,
                        ));
                    }
                    Err(_) => {}
                }
            }
        }

        #[cfg(feature = "hip")]
        {
            if hip_dense::is_available() && hip_dense::should_use(rows, inner, cols) {
                let mut buffer = vec![0.0; rows * cols];
                match hip_dense::matmul_bias_add_gelu_into(
                    self.data(),
                    other.data(),
                    bias,
                    residual.data(),
                    &mut buffer,
                    rows,
                    inner,
                    cols,
                ) {
                    Ok(()) => return Ok((buffer, FusedMatmulExecution::hip())),
                    Err(message) if strict_gpu_path() => {
                        return Err(strict_gpu_fallback_error(
                            "hip",
                            "matmul_bias_add_gelu",
                            message,
                        ));
                    }
                    Err(_) => {}
                }
            }
        }

        if cpu_dense::should_use(rows, inner, cols) {
            let mut buffer = vec![0.0; rows * cols];
            if cpu_dense::matmul_into(&mut buffer, self.data(), other.data(), rows, inner, cols)
                .is_ok()
            {
                add_bias_residual_gelu_inplace(&mut buffer, rows, cols, bias, residual.data());
                return Ok((buffer, FusedMatmulExecution::host("cpu_simd")));
            }
        }

        if faer_dense::is_available() && faer_dense::should_use(rows, inner, cols) {
            if let Ok(mut buffer) = faer_dense::matmul(self.data(), other.data(), rows, inner, cols)
            {
                add_bias_residual_gelu_inplace(&mut buffer, rows, cols, bias, residual.data());
                return Ok((buffer, FusedMatmulExecution::host("faer")));
            }
        }

        let mut buffer = matmul_naive(self.data(), other.data(), rows, inner, cols);
        add_bias_residual_gelu_inplace(&mut buffer, rows, cols, bias, residual.data());
        Ok((buffer, FusedMatmulExecution::host("naive")))
    }

    /// Element-wise addition.
    pub fn add(&self, other: &Tensor) -> PureResult<Tensor> {
        self.add_with_backend(other, TensorUtilBackend::Auto)
    }

    /// Element-wise addition with an explicit utility backend selection.
    pub fn add_with_backend(
        &self,
        other: &Tensor,
        _backend: TensorUtilBackend,
    ) -> PureResult<Tensor> {
        if self.shape() != other.shape() {
            return Err(TensorError::ShapeMismatch {
                left: self.shape(),
                right: other.shape(),
            });
        }
        if self.layout != Layout::RowMajor || other.layout != Layout::RowMajor {
            return self
                .to_layout(Layout::RowMajor)?
                .add_with_backend(&other.to_layout(Layout::RowMajor)?, _backend);
        }
        #[cfg(feature = "wgpu_dense")]
        let mut wgpu_failure: Option<String> = None;

        #[cfg(feature = "wgpu_dense")]
        {
            if matches!(_backend, TensorUtilBackend::GpuWgpu)
                && self.rows > 0
                && self.cols > 0
                && wgpu_dense::is_available()
            {
                match wgpu_dense::add(self.data(), other.data(), self.rows, self.cols) {
                    Ok(buffer) => {
                        for &output in &buffer {
                            Self::validate_finite_tensor_util_value("add_output", output)?;
                        }
                        let output = Tensor::from_vec(self.rows, self.cols, buffer)?;
                        crate::emit_tensor_op(
                            "add",
                            &[self.rows, self.cols, other.rows, other.cols],
                            &[self.rows, self.cols],
                        );
                        emit_wgpu_tensor_op_meta(
                            "add",
                            _backend.label(),
                            self.rows,
                            self.cols,
                            self.rows,
                            self.cols,
                            self.layout,
                            "elementwise",
                            "tensor_util.add",
                            |data| {
                                data.insert("rhs_rows".to_string(), serde_json::json!(other.rows));
                                data.insert("rhs_cols".to_string(), serde_json::json!(other.cols));
                                data.insert(
                                    "rhs_layout".to_string(),
                                    serde_json::json!(other.layout.as_str()),
                                );
                            },
                        );
                        return Ok(output);
                    }
                    Err(message) if strict_gpu_path() => {
                        return Err(strict_gpu_fallback_error("wgpu", "add", message));
                    }
                    Err(message) => {
                        wgpu_failure = Some(message);
                    }
                }
            }
        }

        let mut data = aligned_with_capacity(self.len());
        for (a, b) in self.data.iter().zip(other.data.iter()) {
            let output = a + b;
            Self::validate_finite_tensor_util_value("add_output", output)?;
            data.push(output);
        }
        let output = Tensor::from_aligned(self.rows, self.cols, data, Layout::RowMajor)?;
        crate::emit_tensor_op(
            "add",
            &[self.rows, self.cols, other.rows, other.cols],
            &[self.rows, self.cols],
        );
        emit_tensor_util_cpu_op_meta(
            "add",
            self.rows,
            self.cols,
            self.rows,
            self.cols,
            self.layout,
            _backend.label(),
            "elementwise",
            |data| {
                data.insert("rhs_rows".to_string(), serde_json::json!(other.rows));
                data.insert("rhs_cols".to_string(), serde_json::json!(other.cols));
                data.insert(
                    "rhs_layout".to_string(),
                    serde_json::json!(other.layout.as_str()),
                );
                #[cfg(feature = "wgpu_dense")]
                if let Some(message) = wgpu_failure.as_deref() {
                    data.insert(
                        "fallback".to_string(),
                        wgpu_runtime_fallback_meta(
                            "cpu",
                            WGPU_RUNTIME_FALLBACK_REASON,
                            Some(message),
                        ),
                    );
                }
            },
        );
        Ok(output)
    }

    /// Element-wise subtraction.
    pub fn sub(&self, other: &Tensor) -> PureResult<Tensor> {
        self.sub_with_backend(other, TensorUtilBackend::Auto)
    }

    /// Element-wise subtraction with an explicit utility backend selection.
    pub fn sub_with_backend(
        &self,
        other: &Tensor,
        _backend: TensorUtilBackend,
    ) -> PureResult<Tensor> {
        if self.shape() != other.shape() {
            return Err(TensorError::ShapeMismatch {
                left: self.shape(),
                right: other.shape(),
            });
        }
        if self.layout != Layout::RowMajor || other.layout != Layout::RowMajor {
            return self
                .to_layout(Layout::RowMajor)?
                .sub_with_backend(&other.to_layout(Layout::RowMajor)?, _backend);
        }
        #[cfg(feature = "wgpu_dense")]
        let mut wgpu_failure: Option<String> = None;

        #[cfg(feature = "wgpu_dense")]
        {
            if matches!(_backend, TensorUtilBackend::GpuWgpu)
                && self.rows > 0
                && self.cols > 0
                && wgpu_dense::is_available()
            {
                match wgpu_dense::sub(self.data(), other.data(), self.rows, self.cols) {
                    Ok(buffer) => {
                        for &output in &buffer {
                            Self::validate_finite_tensor_util_value("sub_output", output)?;
                        }
                        let output = Tensor::from_vec(self.rows, self.cols, buffer)?;
                        crate::emit_tensor_op(
                            "sub",
                            &[self.rows, self.cols, other.rows, other.cols],
                            &[self.rows, self.cols],
                        );
                        emit_wgpu_tensor_op_meta(
                            "sub",
                            _backend.label(),
                            self.rows,
                            self.cols,
                            self.rows,
                            self.cols,
                            self.layout,
                            "elementwise",
                            "tensor_util.sub",
                            |data| {
                                data.insert("rhs_rows".to_string(), serde_json::json!(other.rows));
                                data.insert("rhs_cols".to_string(), serde_json::json!(other.cols));
                                data.insert(
                                    "rhs_layout".to_string(),
                                    serde_json::json!(other.layout.as_str()),
                                );
                            },
                        );
                        return Ok(output);
                    }
                    Err(message) if strict_gpu_path() => {
                        return Err(strict_gpu_fallback_error("wgpu", "sub", message));
                    }
                    Err(message) => {
                        wgpu_failure = Some(message);
                    }
                }
            }
        }

        let mut data = aligned_with_capacity(self.len());
        for (a, b) in self.data.iter().zip(other.data.iter()) {
            let output = a - b;
            Self::validate_finite_tensor_util_value("sub_output", output)?;
            data.push(output);
        }
        let output = Tensor::from_aligned(self.rows, self.cols, data, Layout::RowMajor)?;
        crate::emit_tensor_op(
            "sub",
            &[self.rows, self.cols, other.rows, other.cols],
            &[self.rows, self.cols],
        );
        emit_tensor_util_cpu_op_meta(
            "sub",
            self.rows,
            self.cols,
            self.rows,
            self.cols,
            self.layout,
            _backend.label(),
            "elementwise",
            |data| {
                data.insert("rhs_rows".to_string(), serde_json::json!(other.rows));
                data.insert("rhs_cols".to_string(), serde_json::json!(other.cols));
                data.insert(
                    "rhs_layout".to_string(),
                    serde_json::json!(other.layout.as_str()),
                );
                #[cfg(feature = "wgpu_dense")]
                if let Some(message) = wgpu_failure.as_deref() {
                    data.insert(
                        "fallback".to_string(),
                        wgpu_runtime_fallback_meta(
                            "cpu",
                            WGPU_RUNTIME_FALLBACK_REASON,
                            Some(message),
                        ),
                    );
                }
            },
        );
        Ok(output)
    }

    /// Returns a new tensor where every element is scaled by `value`.
    pub fn scale(&self, value: f32) -> PureResult<Tensor> {
        self.scale_with_backend(value, TensorUtilBackend::Auto)
    }

    fn validate_finite_tensor_util_value(label: &'static str, value: f32) -> PureResult<()> {
        if !value.is_finite() {
            return Err(TensorError::NonFiniteValue { label, value });
        }
        Ok(())
    }

    fn validate_finite_tensor_util_slice(label: &'static str, values: &[f32]) -> PureResult<()> {
        for &value in values {
            Self::validate_finite_tensor_util_value(label, value)?;
        }
        Ok(())
    }

    fn validate_scale_factor(label: &'static str, scale: f32) -> PureResult<()> {
        if !scale.is_finite() {
            return Err(TensorError::NonFiniteValue {
                label,
                value: scale,
            });
        }
        Ok(())
    }

    fn checked_scale_output(input: f32, scale: f32) -> PureResult<f32> {
        Self::validate_scale_factor("scale_factor", scale)?;
        let output = input * scale;
        Self::validate_finite_tensor_util_value("scale_output", output)?;
        Ok(output)
    }

    fn validate_add_scaled_outputs(lhs: &[f32], rhs: &[f32], scale: f32) -> PureResult<()> {
        Self::validate_scale_factor("add_scaled_factor", scale)?;
        for (&a, &b) in lhs.iter().zip(rhs.iter()) {
            let delta = scale * b;
            Self::validate_finite_tensor_util_value("add_scaled_delta", delta)?;
            let output = a + delta;
            Self::validate_finite_tensor_util_value("add_scaled_output", output)?;
        }
        Ok(())
    }

    fn validate_add_row_outputs(
        rows: usize,
        cols: usize,
        lhs: &[f32],
        bias: &[f32],
    ) -> PureResult<()> {
        for &value in bias {
            Self::validate_finite_tensor_util_value("add_row_bias", value)?;
        }
        for row in 0..rows {
            let offset = row * cols;
            for col in 0..cols {
                let output = lhs[offset + col] + bias[col];
                Self::validate_finite_tensor_util_value("add_row_output", output)?;
            }
        }
        Ok(())
    }

    fn validate_mul_row_outputs(
        rows: usize,
        cols: usize,
        lhs: &[f32],
        row: &[f32],
    ) -> PureResult<()> {
        for &value in row {
            Self::validate_finite_tensor_util_value("mul_row_rhs", value)?;
        }
        for row_idx in 0..rows {
            let offset = row_idx * cols;
            for col in 0..cols {
                let output = lhs[offset + col] * row[col];
                Self::validate_finite_tensor_util_value("mul_row_output", output)?;
            }
        }
        Ok(())
    }

    fn validate_row_affine_outputs(
        rows: usize,
        cols: usize,
        lhs: &[f32],
        scale_row: &[f32],
        bias_row: &[f32],
    ) -> PureResult<()> {
        for &value in scale_row {
            Self::validate_finite_tensor_util_value("row_affine_scale", value)?;
        }
        for &value in bias_row {
            Self::validate_finite_tensor_util_value("row_affine_bias", value)?;
        }
        for row_idx in 0..rows {
            let offset = row_idx * cols;
            for col in 0..cols {
                let output = lhs[offset + col] * scale_row[col] + bias_row[col];
                Self::validate_finite_tensor_util_value("row_affine_output", output)?;
            }
        }
        Ok(())
    }

    /// Returns a scaled tensor with an explicit utility backend selection.
    pub fn scale_with_backend(
        &self,
        value: f32,
        _backend: TensorUtilBackend,
    ) -> PureResult<Tensor> {
        Self::validate_scale_factor("scale_factor", value)?;
        let execution = prepare_component_execution(
            TensorExecutionWorkload::TensorUtil {
                operation: TensorUtilOperation::Scale,
                rows: execution_dimension(self.rows)?,
                cols: execution_dimension(self.cols)?,
            },
            "scale",
            _backend.tensor_execution_backend(),
        )?;
        #[cfg(feature = "wgpu_dense")]
        let mut wgpu_failure: Option<String> = None;

        #[cfg(feature = "wgpu_dense")]
        {
            if matches!(_backend, TensorUtilBackend::GpuWgpu)
                && self.rows > 0
                && self.cols > 0
                && wgpu_dense::is_available()
            {
                match wgpu_dense::scale(self.data(), self.rows, self.cols, value) {
                    Ok(buffer) => {
                        for &output in &buffer {
                            Self::validate_finite_tensor_util_value("scale_output", output)?;
                        }
                        let output = Tensor::from_aligned(
                            self.rows,
                            self.cols,
                            aligned_from_vec(buffer),
                            self.layout,
                        )?;
                        crate::emit_tensor_op(
                            "scale",
                            &[self.rows, self.cols],
                            &[self.rows, self.cols],
                        );
                        let completion = completed_component_execution(execution, "wgpu", false)?;
                        emit_tensor_execution_receipt(completion, |data| {
                            data.insert("rows".to_owned(), serde_json::json!(self.rows));
                            data.insert("cols".to_owned(), serde_json::json!(self.cols));
                            data.insert(
                                "values".to_owned(),
                                serde_json::json!(self.rows.saturating_mul(self.cols)),
                            );
                            data.insert(
                                "layout".to_owned(),
                                serde_json::json!(self.layout.as_str()),
                            );
                            data.insert("kind".to_owned(), serde_json::json!("elementwise"));
                            data.insert(
                                "kernel".to_owned(),
                                serde_json::json!("tensor_util.scale"),
                            );
                            data.insert("scale".to_owned(), serde_json::json!(value));
                        });
                        return Ok(output);
                    }
                    Err(message) if !strict_gpu_path() && wgpu_runtime_unavailable(&message) => {
                        wgpu_failure = Some(message);
                    }
                    Err(message) => {
                        return Err(TensorError::BackendFailure {
                            backend: "wgpu",
                            message,
                        });
                    }
                }
            }
        }

        let mut data = aligned_with_capacity(self.len());
        for &a in self.data.iter() {
            data.push(Self::checked_scale_output(a, value)?);
        }
        let output = Tensor::from_aligned(self.rows, self.cols, data, self.layout)?;
        let is_empty = self.rows == 0 || self.cols == 0;
        let runtime_fallback = matches!(_backend, TensorUtilBackend::GpuWgpu) && !is_empty;
        let completion = if is_empty {
            completed_no_op_execution(execution)?
        } else {
            completed_component_execution(execution, "cpu", runtime_fallback)?
        };
        crate::emit_tensor_op("scale", &[self.rows, self.cols], &[self.rows, self.cols]);
        emit_tensor_execution_receipt(completion, |data| {
            data.insert("rows".to_owned(), serde_json::json!(self.rows));
            data.insert("cols".to_owned(), serde_json::json!(self.cols));
            data.insert(
                "values".to_owned(),
                serde_json::json!(self.rows.saturating_mul(self.cols)),
            );
            data.insert("layout".to_owned(), serde_json::json!(self.layout.as_str()));
            data.insert("kind".to_owned(), serde_json::json!("elementwise"));
            data.insert("kernel".to_owned(), serde_json::json!("scalar"));
            data.insert("scale".to_owned(), serde_json::json!(value));
            if runtime_fallback {
                #[cfg(feature = "wgpu_dense")]
                let message = wgpu_failure.as_deref();
                #[cfg(not(feature = "wgpu_dense"))]
                let message = Some("WGPU support is not compiled into this build");
                data.insert(
                    "fallback".to_owned(),
                    wgpu_runtime_fallback_meta("cpu", WGPU_RUNTIME_FALLBACK_REASON, message),
                );
            }
        });
        Ok(output)
    }

    /// Element-wise product (Hadamard) between two tensors of identical shape.
    pub fn hadamard(&self, other: &Tensor) -> PureResult<Tensor> {
        self.hadamard_with_backend(other, TensorUtilBackend::Auto)
    }

    /// Element-wise product with an explicit utility backend selection.
    pub fn hadamard_with_backend(
        &self,
        other: &Tensor,
        _backend: TensorUtilBackend,
    ) -> PureResult<Tensor> {
        if self.shape() != other.shape() {
            return Err(TensorError::ShapeMismatch {
                left: self.shape(),
                right: other.shape(),
            });
        }
        if self.layout != Layout::RowMajor || other.layout != Layout::RowMajor {
            return self
                .to_layout(Layout::RowMajor)?
                .hadamard_with_backend(&other.to_layout(Layout::RowMajor)?, _backend);
        }
        #[cfg(feature = "wgpu_dense")]
        let mut wgpu_failure: Option<String> = None;

        #[cfg(feature = "wgpu_dense")]
        {
            if matches!(_backend, TensorUtilBackend::GpuWgpu)
                && self.rows > 0
                && self.cols > 0
                && wgpu_dense::is_available()
            {
                match wgpu_dense::hadamard(self.data(), other.data(), self.rows, self.cols) {
                    Ok(buffer) => {
                        for &output in &buffer {
                            Self::validate_finite_tensor_util_value("hadamard_output", output)?;
                        }
                        let output = Tensor::from_vec(self.rows, self.cols, buffer)?;
                        crate::emit_tensor_op(
                            "hadamard",
                            &[self.rows, self.cols, other.rows, other.cols],
                            &[self.rows, self.cols],
                        );
                        emit_wgpu_tensor_op_meta(
                            "hadamard",
                            _backend.label(),
                            self.rows,
                            self.cols,
                            self.rows,
                            self.cols,
                            self.layout,
                            "elementwise",
                            "tensor_util.hadamard",
                            |data| {
                                data.insert("rhs_rows".to_string(), serde_json::json!(other.rows));
                                data.insert("rhs_cols".to_string(), serde_json::json!(other.cols));
                                data.insert(
                                    "rhs_layout".to_string(),
                                    serde_json::json!(other.layout.as_str()),
                                );
                            },
                        );
                        return Ok(output);
                    }
                    Err(message) if strict_gpu_path() => {
                        return Err(strict_gpu_fallback_error("wgpu", "hadamard", message));
                    }
                    Err(message) => {
                        wgpu_failure = Some(message);
                    }
                }
            }
        }

        let mut data = aligned_with_capacity(self.len());
        for (a, b) in self.data.iter().zip(other.data.iter()) {
            let output = a * b;
            Self::validate_finite_tensor_util_value("hadamard_output", output)?;
            data.push(output);
        }
        let output = Tensor::from_aligned(self.rows, self.cols, data, Layout::RowMajor)?;
        crate::emit_tensor_op(
            "hadamard",
            &[self.rows, self.cols, other.rows, other.cols],
            &[self.rows, self.cols],
        );
        emit_tensor_util_cpu_op_meta(
            "hadamard",
            self.rows,
            self.cols,
            self.rows,
            self.cols,
            self.layout,
            _backend.label(),
            "elementwise",
            |data| {
                data.insert("rhs_rows".to_string(), serde_json::json!(other.rows));
                data.insert("rhs_cols".to_string(), serde_json::json!(other.cols));
                data.insert(
                    "rhs_layout".to_string(),
                    serde_json::json!(other.layout.as_str()),
                );
                #[cfg(feature = "wgpu_dense")]
                if let Some(message) = wgpu_failure.as_deref() {
                    data.insert(
                        "fallback".to_string(),
                        wgpu_runtime_fallback_meta(
                            "cpu",
                            WGPU_RUNTIME_FALLBACK_REASON,
                            Some(message),
                        ),
                    );
                }
            },
        );
        Ok(output)
    }

    /// Multiplies every tensor row by a row vector.
    pub fn mul_row(&self, row: &[f32]) -> PureResult<Tensor> {
        self.mul_row_with_backend(row, TensorUtilBackend::Auto)
    }

    /// Multiplies every tensor row by a row vector with an explicit utility backend.
    pub fn mul_row_with_backend(
        &self,
        row: &[f32],
        _backend: TensorUtilBackend,
    ) -> PureResult<Tensor> {
        if row.len() != self.cols {
            return Err(TensorError::DataLength {
                expected: self.cols,
                got: row.len(),
            });
        }
        Self::validate_mul_row_outputs(self.rows, self.cols, self.data(), row)?;
        #[cfg(feature = "wgpu_dense")]
        let mut wgpu_failure: Option<String> = None;

        #[cfg(feature = "wgpu_dense")]
        {
            if matches!(_backend, TensorUtilBackend::GpuWgpu)
                && self.rows > 0
                && self.cols > 0
                && wgpu_dense::is_available()
            {
                match wgpu_dense::mul_row(self.data(), row, self.rows, self.cols) {
                    Ok(buffer) => {
                        for &output in &buffer {
                            Self::validate_finite_tensor_util_value("mul_row_output", output)?;
                        }
                        let output = Tensor::from_vec(self.rows, self.cols, buffer)?;
                        crate::emit_tensor_op(
                            "mul_row",
                            &[self.rows, self.cols, 1, row.len()],
                            &[self.rows, self.cols],
                        );
                        emit_wgpu_tensor_op_meta(
                            "mul_row",
                            _backend.label(),
                            self.rows,
                            self.cols,
                            self.rows,
                            self.cols,
                            self.layout,
                            "broadcast",
                            "tensor_util.mul_row",
                            |data| {
                                data.insert("rhs_cols".to_string(), serde_json::json!(row.len()));
                            },
                        );
                        return Ok(output);
                    }
                    Err(message) if strict_gpu_path() => {
                        return Err(strict_gpu_fallback_error("wgpu", "mul_row", message));
                    }
                    Err(message) => {
                        wgpu_failure = Some(message);
                    }
                }
            }
        }

        let mut data = aligned_with_capacity(self.len());
        for row_idx in 0..self.rows {
            let offset = row_idx * self.cols;
            for (col, gain) in row.iter().copied().enumerate().take(self.cols) {
                let value = self.data()[offset + col];
                let output = value * gain;
                Self::validate_finite_tensor_util_value("mul_row_output", output)?;
                data.push(output);
            }
        }
        let output = Tensor::from_aligned(self.rows, self.cols, data, Layout::RowMajor)?;
        crate::emit_tensor_op(
            "mul_row",
            &[self.rows, self.cols, 1, row.len()],
            &[self.rows, self.cols],
        );
        emit_tensor_util_cpu_op_meta(
            "mul_row",
            self.rows,
            self.cols,
            self.rows,
            self.cols,
            self.layout,
            _backend.label(),
            "broadcast",
            |data| {
                data.insert("rhs_cols".to_string(), serde_json::json!(row.len()));
                #[cfg(feature = "wgpu_dense")]
                if let Some(message) = wgpu_failure.as_deref() {
                    data.insert(
                        "fallback".to_string(),
                        wgpu_runtime_fallback_meta(
                            "cpu",
                            WGPU_RUNTIME_FALLBACK_REASON,
                            Some(message),
                        ),
                    );
                }
            },
        );
        Ok(output)
    }

    /// Applies a row-wise affine transform: `output[row, col] = self[row, col] * scale[col] + bias[col]`.
    pub fn row_affine(&self, scale_row: &[f32], bias_row: &[f32]) -> PureResult<Tensor> {
        self.row_affine_with_backend(scale_row, bias_row, TensorUtilBackend::Auto)
    }

    /// Applies a row-wise affine transform with an explicit utility backend.
    pub fn row_affine_with_backend(
        &self,
        scale_row: &[f32],
        bias_row: &[f32],
        _backend: TensorUtilBackend,
    ) -> PureResult<Tensor> {
        if scale_row.len() != self.cols {
            return Err(TensorError::DataLength {
                expected: self.cols,
                got: scale_row.len(),
            });
        }
        if bias_row.len() != self.cols {
            return Err(TensorError::DataLength {
                expected: self.cols,
                got: bias_row.len(),
            });
        }
        Self::validate_row_affine_outputs(self.rows, self.cols, self.data(), scale_row, bias_row)?;
        #[cfg(feature = "wgpu_dense")]
        let mut wgpu_failure: Option<String> = None;

        #[cfg(feature = "wgpu_dense")]
        {
            if matches!(_backend, TensorUtilBackend::GpuWgpu)
                && self.rows > 0
                && self.cols > 0
                && wgpu_dense::is_available()
            {
                match wgpu_dense::row_affine(self.data(), scale_row, bias_row, self.rows, self.cols)
                {
                    Ok(buffer) => {
                        for &output in &buffer {
                            Self::validate_finite_tensor_util_value("row_affine_output", output)?;
                        }
                        let output = Tensor::from_vec(self.rows, self.cols, buffer)?;
                        crate::emit_tensor_op(
                            "row_affine",
                            &[self.rows, self.cols, 1, scale_row.len(), 1, bias_row.len()],
                            &[self.rows, self.cols],
                        );
                        emit_wgpu_tensor_op_meta(
                            "row_affine",
                            _backend.label(),
                            self.rows,
                            self.cols,
                            self.rows,
                            self.cols,
                            self.layout,
                            "broadcast",
                            "tensor_util.row_affine",
                            |data| {
                                data.insert(
                                    "scale_cols".to_string(),
                                    serde_json::json!(scale_row.len()),
                                );
                                data.insert(
                                    "bias_cols".to_string(),
                                    serde_json::json!(bias_row.len()),
                                );
                            },
                        );
                        return Ok(output);
                    }
                    Err(message) if strict_gpu_path() => {
                        return Err(strict_gpu_fallback_error("wgpu", "row_affine", message));
                    }
                    Err(message) => {
                        wgpu_failure = Some(message);
                    }
                }
            }
        }

        let mut data = aligned_with_capacity(self.len());
        for row_idx in 0..self.rows {
            let offset = row_idx * self.cols;
            for col in 0..self.cols {
                let value = self.data()[offset + col];
                let output = value * scale_row[col] + bias_row[col];
                Self::validate_finite_tensor_util_value("row_affine_output", output)?;
                data.push(output);
            }
        }
        let output = Tensor::from_aligned(self.rows, self.cols, data, Layout::RowMajor)?;
        crate::emit_tensor_op(
            "row_affine",
            &[self.rows, self.cols, 1, scale_row.len(), 1, bias_row.len()],
            &[self.rows, self.cols],
        );
        emit_tensor_util_cpu_op_meta(
            "row_affine",
            self.rows,
            self.cols,
            self.rows,
            self.cols,
            self.layout,
            _backend.label(),
            "broadcast",
            |data| {
                data.insert("scale_cols".to_string(), serde_json::json!(scale_row.len()));
                data.insert("bias_cols".to_string(), serde_json::json!(bias_row.len()));
                #[cfg(feature = "wgpu_dense")]
                if let Some(message) = wgpu_failure.as_deref() {
                    data.insert(
                        "fallback".to_string(),
                        wgpu_runtime_fallback_meta(
                            "cpu",
                            WGPU_RUNTIME_FALLBACK_REASON,
                            Some(message),
                        ),
                    );
                }
            },
        );
        Ok(output)
    }

    /// Add a scaled tensor to this tensor (`self += scale * other`).
    pub fn add_scaled(&mut self, other: &Tensor, scale: f32) -> PureResult<()> {
        self.add_scaled_with_backend(other, scale, TensorUtilBackend::Auto)
    }

    /// Add a scaled tensor in-place with an explicit utility backend selection.
    pub fn add_scaled_with_backend(
        &mut self,
        other: &Tensor,
        scale: f32,
        _backend: TensorUtilBackend,
    ) -> PureResult<()> {
        if self.shape() != other.shape() {
            return Err(TensorError::ShapeMismatch {
                left: self.shape(),
                right: other.shape(),
            });
        }
        let other = other.to_layout(self.layout())?;
        Self::validate_add_scaled_outputs(self.data(), other.data(), scale)?;
        #[cfg(not(feature = "wgpu_dense"))]
        if matches!(_backend, TensorUtilBackend::GpuWgpu)
            && !self.data().is_empty()
            && strict_gpu_path()
        {
            return Err(strict_gpu_fallback_error(
                "wgpu",
                "add_scaled",
                "WGPU backend not available in this build".into(),
            ));
        }
        #[cfg(feature = "wgpu_dense")]
        let mut wgpu_failure: Option<String> = None;

        #[cfg(feature = "wgpu_dense")]
        {
            if matches!(_backend, TensorUtilBackend::GpuWgpu) && self.rows > 0 && self.cols > 0 {
                let input_layout = self.layout;
                match wgpu_dense::add_scaled(self.data(), other.data(), self.rows, self.cols, scale)
                {
                    Ok(buffer) => {
                        for &output in &buffer {
                            Self::validate_finite_tensor_util_value("add_scaled_output", output)?;
                        }
                        self.data = Arc::new(TensorBuffer::from_aligned(aligned_from_vec(buffer)));
                        // The elementwise kernel preserves the aligned storage order.
                        crate::emit_tensor_op(
                            "add_scaled",
                            &[self.rows, self.cols, other.rows, other.cols],
                            &[self.rows, self.cols],
                        );
                        emit_wgpu_tensor_op_meta(
                            "add_scaled",
                            _backend.label(),
                            self.rows,
                            self.cols,
                            self.rows,
                            self.cols,
                            input_layout,
                            "elementwise_inplace",
                            "tensor_util.add_scaled",
                            |data| {
                                data.insert("rhs_rows".to_string(), serde_json::json!(other.rows));
                                data.insert("rhs_cols".to_string(), serde_json::json!(other.cols));
                                data.insert(
                                    "rhs_layout".to_string(),
                                    serde_json::json!(other.layout.as_str()),
                                );
                                data.insert("scale".to_string(), serde_json::json!(scale));
                            },
                        );
                        return Ok(());
                    }
                    Err(message) if strict_gpu_path() => {
                        return Err(strict_gpu_fallback_error("wgpu", "add_scaled", message));
                    }
                    Err(message) => {
                        wgpu_failure = Some(message);
                    }
                }
            }
        }

        let data = Arc::make_mut(&mut self.data);
        for (a, b) in data.iter_mut().zip(other.data.iter()) {
            *a += scale * b;
        }
        crate::emit_tensor_op(
            "add_scaled",
            &[self.rows, self.cols, other.rows, other.cols],
            &[self.rows, self.cols],
        );
        emit_tensor_util_cpu_op_meta(
            "add_scaled",
            self.rows,
            self.cols,
            self.rows,
            self.cols,
            self.layout,
            _backend.label(),
            "elementwise_inplace",
            |data| {
                data.insert("rhs_rows".to_string(), serde_json::json!(other.rows));
                data.insert("rhs_cols".to_string(), serde_json::json!(other.cols));
                data.insert(
                    "rhs_layout".to_string(),
                    serde_json::json!(other.layout.as_str()),
                );
                data.insert("scale".to_string(), serde_json::json!(scale));
                #[cfg(feature = "wgpu_dense")]
                if let Some(message) = wgpu_failure.as_deref() {
                    data.insert(
                        "fallback".to_string(),
                        wgpu_runtime_fallback_meta(
                            "cpu",
                            WGPU_RUNTIME_FALLBACK_REASON,
                            Some(message),
                        ),
                    );
                }
            },
        );
        Ok(())
    }

    /// Add the provided row vector to every row (`self[row] += bias`).
    pub fn add_row_inplace(&mut self, bias: &[f32]) -> PureResult<()> {
        self.add_row_inplace_with_backend(bias, TensorUtilBackend::Auto)
    }

    /// Add a row vector in-place with an explicit utility backend selection.
    pub fn add_row_inplace_with_backend(
        &mut self,
        bias: &[f32],
        _backend: TensorUtilBackend,
    ) -> PureResult<()> {
        let rows = self.rows;
        let cols = self.cols;
        let input_layout = self.layout;
        if bias.len() != self.cols {
            return Err(TensorError::DataLength {
                expected: self.cols,
                got: bias.len(),
            });
        }
        let row_major_input = self.to_layout(Layout::RowMajor)?;
        let input = row_major_input.data();
        Self::validate_add_row_outputs(rows, cols, input, bias)?;
        let execution = prepare_component_execution(
            TensorExecutionWorkload::TensorUtil {
                operation: TensorUtilOperation::AddRow,
                rows: execution_dimension(rows)?,
                cols: execution_dimension(cols)?,
            },
            "add_row_inplace",
            _backend.tensor_execution_backend(),
        )?;
        let is_empty = rows == 0 || cols == 0;
        if is_empty {
            let completion = completed_no_op_execution(execution)?;
            crate::emit_tensor_op(
                "add_row_inplace",
                &[rows, cols, 1, bias.len()],
                &[rows, cols],
            );
            emit_tensor_execution_receipt(completion, |data| {
                insert_tensor_shape_meta(data, rows, cols, rows, cols, input_layout);
                data.insert("kind".to_owned(), serde_json::json!("broadcast_inplace"));
                data.insert("bias_cols".to_owned(), serde_json::json!(bias.len()));
                data.insert("kernel".to_owned(), serde_json::json!("no_op"));
            });
            return Ok(());
        }
        #[cfg(feature = "wgpu_dense")]
        let mut wgpu_failure: Option<String> = None;

        #[cfg(feature = "wgpu_dense")]
        {
            if matches!(_backend, TensorUtilBackend::GpuWgpu) && wgpu_dense::is_available() {
                match wgpu_dense::add_row(input, bias, rows, cols) {
                    Ok(buffer) => {
                        Self::validate_finite_tensor_util_slice("add_row_output", &buffer)?;
                        let completion = completed_component_execution(execution, "wgpu", false)?;
                        self.data = Arc::new(TensorBuffer::from_aligned(aligned_from_vec(buffer)));
                        self.layout = Layout::RowMajor;
                        crate::emit_tensor_op(
                            "add_row_inplace",
                            &[rows, cols, 1, bias.len()],
                            &[rows, cols],
                        );
                        emit_tensor_execution_receipt(completion, |data| {
                            insert_tensor_shape_meta(data, rows, cols, rows, cols, input_layout);
                            data.insert("kind".to_owned(), serde_json::json!("broadcast_inplace"));
                            data.insert("bias_cols".to_owned(), serde_json::json!(bias.len()));
                            data.insert(
                                "kernel".to_owned(),
                                serde_json::json!("tensor_util.add_row"),
                            );
                        });
                        return Ok(());
                    }
                    Err(message) if !strict_gpu_path() && wgpu_runtime_unavailable(&message) => {
                        wgpu_failure = Some(message);
                    }
                    Err(message) => {
                        return Err(TensorError::BackendFailure {
                            backend: "wgpu",
                            message,
                        });
                    }
                }
            }
        }

        let mut buffer = input.to_vec();
        for row in buffer.chunks_mut(cols) {
            for (value, &bias) in row.iter_mut().zip(bias) {
                *value += bias;
            }
        }
        Self::validate_finite_tensor_util_slice("add_row_output", &buffer)?;
        let runtime_fallback = matches!(_backend, TensorUtilBackend::GpuWgpu);
        let completion = completed_component_execution(execution, "cpu", runtime_fallback)?;
        self.data = Arc::new(TensorBuffer::from_aligned(aligned_from_vec(buffer)));
        self.layout = Layout::RowMajor;
        crate::emit_tensor_op(
            "add_row_inplace",
            &[rows, cols, 1, bias.len()],
            &[rows, cols],
        );
        emit_tensor_execution_receipt(completion, |data| {
            insert_tensor_shape_meta(data, rows, cols, rows, cols, input_layout);
            data.insert("kind".to_owned(), serde_json::json!("broadcast_inplace"));
            data.insert("bias_cols".to_owned(), serde_json::json!(bias.len()));
            data.insert("kernel".to_owned(), serde_json::json!("scalar"));
            if runtime_fallback {
                #[cfg(feature = "wgpu_dense")]
                let message = wgpu_failure.as_deref();
                #[cfg(not(feature = "wgpu_dense"))]
                let message = Some("WGPU support is not compiled into this build");
                data.insert(
                    "fallback".to_owned(),
                    wgpu_runtime_fallback_meta("cpu", WGPU_RUNTIME_FALLBACK_REASON, message),
                );
            }
        });
        Ok(())
    }

    /// Apply the ReLU activation in-place (`self[i] = max(self[i], 0)`).
    pub fn relu_inplace(&mut self) {
        let data = Arc::make_mut(&mut self.data);
        for value in data.iter_mut() {
            if *value < 0.0 {
                *value = 0.0;
            }
        }
        crate::emit_tensor_op(
            "relu_inplace",
            &[self.rows, self.cols],
            &[self.rows, self.cols],
        );
        emit_cpu_tensor_op_meta(
            "relu_inplace",
            self.rows,
            self.cols,
            self.rows,
            self.cols,
            self.layout,
            "activation_inplace",
            |_| {},
        );
    }

    /// Return a ReLU-activated tensor (`output[i] = max(self[i], 0)`).
    pub fn relu(&self) -> PureResult<Tensor> {
        self.relu_with_backend(TensorUtilBackend::Auto)
    }

    /// Return a ReLU-activated tensor with an explicit utility backend selection.
    pub fn relu_with_backend(&self, _backend: TensorUtilBackend) -> PureResult<Tensor> {
        #[cfg(feature = "wgpu_dense")]
        let mut wgpu_failure: Option<String> = None;

        #[cfg(feature = "wgpu_dense")]
        {
            if matches!(_backend, TensorUtilBackend::GpuWgpu)
                && self.rows > 0
                && self.cols > 0
                && wgpu_dense::is_available()
            {
                match wgpu_dense::relu(self.data(), self.rows, self.cols) {
                    Ok(buffer) => {
                        for &output in &buffer {
                            Self::validate_finite_tensor_util_value("relu_output", output)?;
                        }
                        let output = Tensor::from_vec(self.rows, self.cols, buffer)?;
                        crate::emit_tensor_op(
                            "relu",
                            &[self.rows, self.cols],
                            &[self.rows, self.cols],
                        );
                        emit_wgpu_tensor_op_meta(
                            "relu",
                            _backend.label(),
                            self.rows,
                            self.cols,
                            self.rows,
                            self.cols,
                            self.layout,
                            "activation",
                            "tensor_util.relu",
                            |_| {},
                        );
                        return Ok(output);
                    }
                    Err(message) if strict_gpu_path() => {
                        return Err(strict_gpu_fallback_error("wgpu", "relu", message));
                    }
                    Err(message) => {
                        wgpu_failure = Some(message);
                    }
                }
            }
        }

        let mut data = aligned_with_capacity(self.len());
        for &value in self.data.iter() {
            let output = value.max(0.0);
            Self::validate_finite_tensor_util_value("relu_output", output)?;
            data.push(output);
        }
        let output = Tensor::from_aligned(self.rows, self.cols, data, Layout::RowMajor)?;
        crate::emit_tensor_op("relu", &[self.rows, self.cols], &[self.rows, self.cols]);
        emit_tensor_util_cpu_op_meta(
            "relu",
            self.rows,
            self.cols,
            self.rows,
            self.cols,
            self.layout,
            _backend.label(),
            "activation",
            |_meta| {
                #[cfg(feature = "wgpu_dense")]
                if let Some(message) = wgpu_failure.as_deref() {
                    _meta.insert(
                        "fallback".to_string(),
                        wgpu_runtime_fallback_meta(
                            "cpu",
                            WGPU_RUNTIME_FALLBACK_REASON,
                            Some(message),
                        ),
                    );
                }
            },
        );
        Ok(output)
    }

    /// Return checked tanh-GELU on the CPU, with a row-major result.
    ///
    /// Reject non-finite inputs and intermediate powers, preserving the neural
    /// layer's checked forward policy. The input and its aliases remain unchanged.
    pub fn try_gelu(&self) -> PureResult<Tensor> {
        let bounded = validate_gelu_input(self.data())?;
        let row_major;
        let input = if self.layout == Layout::RowMajor {
            self
        } else {
            row_major = self.to_layout(Layout::RowMajor)?;
            &row_major
        };
        let mut data = aligned_with_capacity(self.len());
        if bounded {
            for &value in input.data() {
                data.push(gelu(value));
            }
        } else {
            for &value in input.data() {
                data.push(checked_gelu_finite(value)?);
            }
        }
        Tensor::from_aligned(self.rows, self.cols, data, Layout::RowMajor)
    }

    /// Consume this tensor and apply the same checked policy as [`Self::try_gelu`].
    ///
    /// Reuse only uniquely owned, tracked row-major storage. Shared buffers,
    /// snapshots, external storage and other layouts use a fresh output instead.
    /// Weak content stamps are invalidated even when the values allocation is reused.
    pub fn try_into_gelu(mut self) -> PureResult<Tensor> {
        let reusable = self.layout == Layout::RowMajor
            && Arc::strong_count(&self.data) == 1
            && self.data.content_is_tracked()
            && matches!(&self.data.backing, TensorBacking::Owned(values)
                if Arc::strong_count(values) == 1);
        if !reusable {
            return self.try_gelu();
        }
        let bounded = validate_gelu_input(self.data())?;
        let data = Arc::make_mut(&mut self.data).make_mut_slice();
        if bounded {
            for value in data {
                *value = gelu(*value);
            }
        } else {
            for value in data {
                *value = checked_gelu_finite(*value)?;
            }
        }
        Ok(self)
    }

    /// Apply the GELU activation in-place (`self[i] = GELU(self[i])`).
    pub fn gelu_inplace(&mut self) {
        let data = Arc::make_mut(&mut self.data);
        for value in data.iter_mut() {
            *value = gelu(*value);
        }
        crate::emit_tensor_op(
            "gelu_inplace",
            &[self.rows, self.cols],
            &[self.rows, self.cols],
        );
        emit_cpu_tensor_op_meta(
            "gelu_inplace",
            self.rows,
            self.cols,
            self.rows,
            self.cols,
            self.layout,
            "activation_inplace",
            |_| {},
        );
    }

    /// Applies the derivative of GELU to the provided gradient tensor.
    pub fn gelu_backward(&self, grad_output: &Tensor) -> PureResult<Tensor> {
        self.gelu_backward_with_backend(grad_output, TensorUtilBackend::Auto)
    }

    /// Applies the derivative of GELU to the provided gradient tensor with explicit backend control.
    pub fn gelu_backward_with_backend(
        &self,
        grad_output: &Tensor,
        backend: TensorUtilBackend,
    ) -> PureResult<Tensor> {
        if self.shape() != grad_output.shape() {
            return Err(TensorError::ShapeMismatch {
                left: self.shape(),
                right: grad_output.shape(),
            });
        }
        let (rows, cols) = self.shape();
        Self::validate_finite_tensor_util_slice("gelu_backward_input", self.data())?;
        Self::validate_finite_tensor_util_slice("gelu_backward_seed", grad_output.data())?;
        if self.is_empty() {
            crate::emit_tensor_op("gelu_backward", &[rows, cols, rows, cols], &[rows, cols]);
            emit_basic_tensor_op_meta(
                "gelu_backward",
                rows,
                cols,
                rows,
                cols,
                self.layout,
                "no_op",
                backend.label(),
                "empty",
                "gradient",
                |_| {},
            );
            return Tensor::zeros(rows, cols);
        }

        // Backends consume logical row-major pairs, not arbitrary storage order.
        let input_row_major;
        let input = if self.layout == Layout::RowMajor {
            self
        } else {
            input_row_major = self.to_layout(Layout::RowMajor)?;
            &input_row_major
        };
        let seed_row_major;
        let seed = if grad_output.layout == Layout::RowMajor {
            grad_output
        } else {
            seed_row_major = grad_output.to_layout(Layout::RowMajor)?;
            &seed_row_major
        };

        #[cfg(feature = "wgpu_dense")]
        let mut wgpu_failure: Option<String> = None;

        match backend {
            TensorUtilBackend::Auto =>
            {
                #[cfg(feature = "wgpu_dense")]
                if wgpu_dense::is_available() {
                    match wgpu_dense::gelu_backward(input.data(), seed.data(), rows, cols) {
                        Ok(buffer) => {
                            Self::validate_finite_tensor_util_slice(
                                "gelu_backward_output",
                                &buffer,
                            )?;
                            let output = Tensor::from_vec(rows, cols, buffer)?;
                            crate::emit_tensor_op(
                                "gelu_backward",
                                &[self.rows, self.cols, grad_output.rows, grad_output.cols],
                                &[rows, cols],
                            );
                            crate::emit_tensor_op_meta("gelu_backward", || {
                                serde_json::json!({
                                    "backend": "wgpu_dense",
                                    "requested_backend": backend.label(),
                                    "rows": rows,
                                    "cols": cols,
                                })
                            });
                            return Ok(output);
                        }
                        Err(message) if strict_gpu_path() => {
                            return Err(strict_gpu_fallback_error(
                                "wgpu",
                                "gelu_backward",
                                message,
                            ));
                        }
                        Err(message) => {
                            wgpu_failure = Some(message);
                        }
                    }
                }
            }
            TensorUtilBackend::Cpu => {}
            TensorUtilBackend::GpuWgpu => {
                #[cfg(feature = "wgpu_dense")]
                {
                    match wgpu_dense::gelu_backward(input.data(), seed.data(), rows, cols) {
                        Ok(buffer) => {
                            Self::validate_finite_tensor_util_slice(
                                "gelu_backward_output",
                                &buffer,
                            )?;
                            let output = Tensor::from_vec(rows, cols, buffer)?;
                            crate::emit_tensor_op(
                                "gelu_backward",
                                &[self.rows, self.cols, grad_output.rows, grad_output.cols],
                                &[rows, cols],
                            );
                            crate::emit_tensor_op_meta("gelu_backward", || {
                                serde_json::json!({
                                    "backend": "wgpu_dense",
                                    "requested_backend": backend.label(),
                                    "rows": rows,
                                    "cols": cols,
                                })
                            });
                            return Ok(output);
                        }
                        Err(message) => {
                            return Err(TensorError::BackendFailure {
                                backend: "wgpu",
                                message,
                            });
                        }
                    }
                }
                #[cfg(not(feature = "wgpu_dense"))]
                {
                    return Err(TensorError::BackendFailure {
                        backend: "wgpu",
                        message: "wgpu backend disabled at compile time".into(),
                    });
                }
            }
        }

        let mut data = aligned_with_capacity(rows * cols);
        for (z, g) in input.data().iter().zip(seed.data().iter()) {
            data.push(gelu_prime(*z) * g);
        }
        Self::validate_finite_tensor_util_slice("gelu_backward_output", &data)?;
        let output = Tensor::from_aligned(rows, cols, data, Layout::RowMajor)?;
        #[cfg(feature = "wgpu_dense")]
        let (fallback_from, fallback_message) = if let Some(message) = wgpu_failure.as_deref() {
            (Some("wgpu"), Some(message))
        } else {
            (None, None)
        };
        #[cfg(not(feature = "wgpu_dense"))]
        let (fallback_from, fallback_message): (Option<&str>, Option<&str>) = (None, None);

        crate::emit_tensor_op(
            "gelu_backward",
            &[self.rows, self.cols, grad_output.rows, grad_output.cols],
            &[rows, cols],
        );
        crate::emit_tensor_op_meta("gelu_backward", || {
            serde_json::json!({
                "backend": "cpu",
                "requested_backend": backend.label(),
                "rows": rows,
                "cols": cols,
                "fallback": {
                    "from": fallback_from,
                    "message": fallback_message,
                }
            })
        });
        Ok(output)
    }

    /// Returns the transpose of the tensor.
    pub fn transpose(&self) -> Tensor {
        self.transpose_with_backend(TensorUtilBackend::Auto)
            .expect("transpose requires a supported tensor layout")
    }

    /// Returns the transpose of the tensor with an explicit utility backend selection.
    pub fn transpose_with_backend(&self, _backend: TensorUtilBackend) -> PureResult<Tensor> {
        #[cfg(feature = "wgpu_dense")]
        let mut wgpu_failure: Option<String> = None;

        #[cfg(feature = "wgpu_dense")]
        {
            if matches!(_backend, TensorUtilBackend::GpuWgpu)
                && self.rows > 0
                && self.cols > 0
                && wgpu_dense::is_available()
            {
                let row_major;
                let input = if self.layout == Layout::RowMajor {
                    self
                } else {
                    row_major = self.to_layout(Layout::RowMajor)?;
                    &row_major
                };
                match wgpu_dense::transpose(input.data(), self.rows, self.cols) {
                    Ok(buffer) => {
                        let output = Tensor::from_vec(self.cols, self.rows, buffer)?;
                        crate::emit_tensor_op(
                            "transpose",
                            &[self.rows, self.cols],
                            &[output.rows, output.cols],
                        );
                        emit_wgpu_tensor_op_meta(
                            "transpose",
                            _backend.label(),
                            self.rows,
                            self.cols,
                            output.rows,
                            output.cols,
                            self.layout,
                            "layout",
                            "tensor_util.transpose",
                            |_| {},
                        );
                        return Ok(output);
                    }
                    Err(message) if strict_gpu_path() => {
                        return Err(strict_gpu_fallback_error("wgpu", "transpose", message));
                    }
                    Err(message) => {
                        wgpu_failure = Some(message);
                    }
                }
            }
        }

        let data = if self.layout == Layout::ColMajor {
            // Column-major A already stores row-major A^T. Only snapshots can
            // share: exporting the result via DLPack must not expose the input
            // through a writable alias that bypasses Rust copy-on-write.
            if self.is_snapshot() {
                self.data.clone()
            } else {
                Arc::new(TensorBuffer::from_aligned(aligned_from_slice(self.data())))
            }
        } else {
            let row_major;
            let input = if self.layout == Layout::RowMajor {
                self
            } else {
                row_major = self.to_layout(Layout::RowMajor)?;
                &row_major
            };
            let mut data = aligned_zeroed(self.len());
            crate::backend::transpose::transpose_into(
                input.data(),
                &mut data,
                self.rows,
                self.cols,
            );
            Arc::new(TensorBuffer::from_aligned(data))
        };
        let output = Tensor {
            data,
            rows: self.cols,
            cols: self.rows,
            layout: Layout::RowMajor,
        };
        crate::emit_tensor_op(
            "transpose",
            &[self.rows, self.cols],
            &[output.rows, output.cols],
        );
        emit_tensor_util_cpu_op_meta(
            "transpose",
            self.rows,
            self.cols,
            output.rows,
            output.cols,
            self.layout,
            _backend.label(),
            "layout",
            |_data| {
                #[cfg(feature = "wgpu_dense")]
                if let Some(message) = wgpu_failure.as_deref() {
                    _data.insert(
                        "fallback".to_string(),
                        wgpu_runtime_fallback_meta(
                            "cpu",
                            WGPU_RUNTIME_FALLBACK_REASON,
                            Some(message),
                        ),
                    );
                }
            },
        );
        Ok(output)
    }

    /// Returns a reshaped tensor when the requested dimensions are compatible.
    pub fn reshape(&self, rows: usize, cols: usize) -> PureResult<Tensor> {
        if rows * cols != self.len() {
            return Err(TensorError::DataLength {
                expected: rows * cols,
                got: self.len(),
            });
        }

        let zero_copy = matches!(self.layout, Layout::RowMajor);
        let output = if zero_copy {
            self.view(rows, cols)?
        } else {
            let row_major = self.to_layout(Layout::RowMajor)?;
            row_major.view(rows, cols)?
        };
        crate::emit_tensor_op("reshape", &[self.rows, self.cols], &[rows, cols]);
        emit_basic_tensor_op_meta(
            "reshape",
            self.rows,
            self.cols,
            rows,
            cols,
            self.layout,
            if zero_copy { "view" } else { "cpu" },
            "auto",
            if zero_copy { "metadata" } else { "scalar" },
            "layout",
            |data| {
                data.insert("zero_copy".to_string(), serde_json::json!(zero_copy));
            },
        );
        Ok(output)
    }

    /// Returns the maximum over rows for each column.
    pub fn try_max_axis0(&self) -> PureResult<Vec<f32>> {
        self.try_max_axis0_with_backend(TensorUtilBackend::Auto)
    }

    /// Returns the maximum over rows for each column with an explicit utility backend.
    pub fn try_max_axis0_with_backend(&self, _backend: TensorUtilBackend) -> PureResult<Vec<f32>> {
        if self.rows == 0 {
            return Err(TensorError::EmptyInput("max_axis0_rows"));
        }
        Self::validate_finite_tensor_util_slice("max_axis0_input", self.data())?;
        let row_major_input = self.to_layout(Layout::RowMajor)?;
        let input = row_major_input.data();
        let execution = prepare_component_execution(
            TensorExecutionWorkload::TensorUtil {
                operation: TensorUtilOperation::MaxAxis0,
                rows: execution_dimension(self.rows)?,
                cols: execution_dimension(self.cols)?,
            },
            "max_axis0",
            _backend.tensor_execution_backend(),
        )?;
        #[cfg(feature = "wgpu_dense")]
        let mut wgpu_failure: Option<String> = None;

        #[cfg(feature = "wgpu_dense")]
        {
            if matches!(_backend, TensorUtilBackend::GpuWgpu)
                && self.cols > 0
                && wgpu_dense::is_available()
            {
                match wgpu_dense::max_axis0(input, self.rows, self.cols) {
                    Ok(buffer) => {
                        Self::validate_finite_tensor_util_slice("max_axis0_output", &buffer)?;
                        crate::emit_tensor_op(
                            "max_axis0",
                            &[self.rows, self.cols],
                            &[1, self.cols],
                        );
                        let completion = completed_component_execution(execution, "wgpu", false)?;
                        emit_tensor_execution_receipt(completion, |data| {
                            data.insert("rows".to_owned(), serde_json::json!(self.rows));
                            data.insert("cols".to_owned(), serde_json::json!(self.cols));
                            data.insert(
                                "values".to_owned(),
                                serde_json::json!(self.rows.saturating_mul(self.cols)),
                            );
                            data.insert(
                                "layout".to_owned(),
                                serde_json::json!(self.layout.as_str()),
                            );
                            data.insert("kind".to_owned(), serde_json::json!("reduction"));
                            data.insert("axis".to_owned(), serde_json::json!(0));
                            data.insert(
                                "kernel".to_owned(),
                                serde_json::json!("tensor_util.max_axis0"),
                            );
                        });
                        return Ok(buffer);
                    }
                    Err(message) if !strict_gpu_path() && wgpu_runtime_unavailable(&message) => {
                        wgpu_failure = Some(message);
                    }
                    Err(message) => {
                        return Err(TensorError::BackendFailure {
                            backend: "wgpu",
                            message,
                        });
                    }
                }
            }
        }

        let mut maxima = vec![f32::NEG_INFINITY; self.cols];
        if self.cols > 0 {
            for row in input.chunks(self.cols) {
                for (maximum, &value) in maxima.iter_mut().zip(row) {
                    *maximum = maximum.max(value);
                }
            }
        }
        Self::validate_finite_tensor_util_slice("max_axis0_output", &maxima)?;
        let is_empty = self.cols == 0;
        let runtime_fallback = matches!(_backend, TensorUtilBackend::GpuWgpu) && !is_empty;
        let completion = if is_empty {
            completed_no_op_execution(execution)?
        } else {
            completed_component_execution(execution, "cpu", runtime_fallback)?
        };
        crate::emit_tensor_op("max_axis0", &[self.rows, self.cols], &[1, self.cols]);
        emit_tensor_execution_receipt(completion, |data| {
            data.insert("rows".to_owned(), serde_json::json!(self.rows));
            data.insert("cols".to_owned(), serde_json::json!(self.cols));
            data.insert(
                "values".to_owned(),
                serde_json::json!(self.rows.saturating_mul(self.cols)),
            );
            data.insert("layout".to_owned(), serde_json::json!(self.layout.as_str()));
            data.insert("kind".to_owned(), serde_json::json!("reduction"));
            data.insert("axis".to_owned(), serde_json::json!(0));
            data.insert("kernel".to_owned(), serde_json::json!("scalar"));
            if runtime_fallback {
                #[cfg(feature = "wgpu_dense")]
                let message = wgpu_failure.as_deref();
                #[cfg(not(feature = "wgpu_dense"))]
                let message = Some("WGPU support is not compiled into this build");
                data.insert(
                    "fallback".to_owned(),
                    wgpu_runtime_fallback_meta("cpu", WGPU_RUNTIME_FALLBACK_REASON, message),
                );
            }
        });
        Ok(maxima)
    }

    /// Propagates an axis-0 maximum gradient, splitting ties evenly per column.
    pub fn try_max_axis0_backward(&self, grad_output: &Tensor) -> PureResult<Tensor> {
        self.try_max_axis0_backward_with_backend(grad_output, TensorUtilBackend::Auto)
    }

    /// Propagates an axis-0 maximum gradient with an explicit utility backend.
    pub fn try_max_axis0_backward_with_backend(
        &self,
        grad_output: &Tensor,
        _backend: TensorUtilBackend,
    ) -> PureResult<Tensor> {
        if self.rows == 0 {
            return Err(TensorError::EmptyInput("max_axis0_backward_rows"));
        }
        if grad_output.shape() != (1, self.cols) {
            return Err(TensorError::ShapeMismatch {
                left: grad_output.shape(),
                right: (1, self.cols),
            });
        }
        Self::validate_finite_tensor_util_slice("max_axis0_backward_input", self.data())?;
        Self::validate_finite_tensor_util_slice("max_axis0_backward_gradient", grad_output.data())?;
        let row_major_input = self.to_layout(Layout::RowMajor)?;
        let row_major_gradient = grad_output.to_layout(Layout::RowMajor)?;
        let input = row_major_input.data();
        let gradient = row_major_gradient.data();
        let execution = prepare_component_execution(
            TensorExecutionWorkload::TensorUtil {
                operation: TensorUtilOperation::MaxAxis0Backward,
                rows: execution_dimension(self.rows)?,
                cols: execution_dimension(self.cols)?,
            },
            "max_axis0_backward",
            _backend.tensor_execution_backend(),
        )?;
        #[cfg(feature = "wgpu_dense")]
        let mut wgpu_failure: Option<String> = None;

        #[cfg(feature = "wgpu_dense")]
        {
            if matches!(_backend, TensorUtilBackend::GpuWgpu)
                && self.cols > 0
                && wgpu_dense::is_available()
            {
                match wgpu_dense::max_axis0_backward(input, gradient, self.rows, self.cols) {
                    Ok(buffer) => {
                        Self::validate_finite_tensor_util_slice(
                            "max_axis0_backward_output",
                            &buffer,
                        )?;
                        let output = Tensor::from_vec(self.rows, self.cols, buffer)?;
                        crate::emit_tensor_op(
                            "max_axis0_backward",
                            &[self.rows, self.cols],
                            &[self.rows, self.cols],
                        );
                        let completion = completed_component_execution(execution, "wgpu", false)?;
                        emit_tensor_execution_receipt(completion, |data| {
                            data.insert("rows".to_owned(), serde_json::json!(self.rows));
                            data.insert("cols".to_owned(), serde_json::json!(self.cols));
                            data.insert(
                                "values".to_owned(),
                                serde_json::json!(self.rows.saturating_mul(self.cols)),
                            );
                            data.insert(
                                "layout".to_owned(),
                                serde_json::json!(self.layout.as_str()),
                            );
                            data.insert("kind".to_owned(), serde_json::json!("reduction_backward"));
                            data.insert("axis".to_owned(), serde_json::json!(0));
                            data.insert("tie_policy".to_owned(), serde_json::json!("equal_split"));
                            data.insert(
                                "kernel".to_owned(),
                                serde_json::json!("tensor_util.max_axis0_backward"),
                            );
                        });
                        return Ok(output);
                    }
                    Err(message) if !strict_gpu_path() && wgpu_runtime_unavailable(&message) => {
                        wgpu_failure = Some(message);
                    }
                    Err(message) => {
                        return Err(TensorError::BackendFailure {
                            backend: "wgpu",
                            message,
                        });
                    }
                }
            }
        }

        let mut output = Tensor::zeros(self.rows, self.cols)?;
        let mut maxima = vec![f32::NEG_INFINITY; self.cols];
        if self.cols > 0 {
            for row in input.chunks(self.cols) {
                for (maximum, &value) in maxima.iter_mut().zip(row) {
                    *maximum = maximum.max(value);
                }
            }
            let mut tie_counts = vec![0usize; self.cols];
            for row in input.chunks(self.cols) {
                for (col, (&value, &maximum)) in row.iter().zip(&maxima).enumerate() {
                    if value == maximum {
                        tie_counts[col] += 1;
                    }
                }
            }
            let output_data = output.data_mut();
            for (col, &tie_count) in tie_counts.iter().enumerate() {
                if tie_count == 0 {
                    return Err(TensorError::InvalidValue {
                        label: "max_axis0_backward_ties",
                    });
                }
                let tied_gradient = gradient[col] / tie_count as f32;
                Self::validate_finite_tensor_util_value(
                    "max_axis0_backward_output",
                    tied_gradient,
                )?;
                for row in 0..self.rows {
                    let index = row * self.cols + col;
                    if input[index] == maxima[col] {
                        output_data[index] = tied_gradient;
                    }
                }
            }
        }
        let is_empty = self.cols == 0;
        let runtime_fallback = matches!(_backend, TensorUtilBackend::GpuWgpu) && !is_empty;
        let completion = if is_empty {
            completed_no_op_execution(execution)?
        } else {
            completed_component_execution(execution, "cpu", runtime_fallback)?
        };
        crate::emit_tensor_op(
            "max_axis0_backward",
            &[self.rows, self.cols],
            &[self.rows, self.cols],
        );
        emit_tensor_execution_receipt(completion, |data| {
            data.insert("rows".to_owned(), serde_json::json!(self.rows));
            data.insert("cols".to_owned(), serde_json::json!(self.cols));
            data.insert(
                "values".to_owned(),
                serde_json::json!(self.rows.saturating_mul(self.cols)),
            );
            data.insert("layout".to_owned(), serde_json::json!(self.layout.as_str()));
            data.insert("kind".to_owned(), serde_json::json!("reduction_backward"));
            data.insert("axis".to_owned(), serde_json::json!(0));
            data.insert("tie_policy".to_owned(), serde_json::json!("equal_split"));
            data.insert("kernel".to_owned(), serde_json::json!("scalar"));
            if runtime_fallback {
                #[cfg(feature = "wgpu_dense")]
                let message = wgpu_failure.as_deref();
                #[cfg(not(feature = "wgpu_dense"))]
                let message = Some("WGPU support is not compiled into this build");
                data.insert(
                    "fallback".to_owned(),
                    wgpu_runtime_fallback_meta("cpu", WGPU_RUNTIME_FALLBACK_REASON, message),
                );
            }
        });
        Ok(output)
    }

    /// Returns the sum over rows for each column.
    ///
    /// # Panics
    ///
    /// Panics when numeric validation or the active execution contract fails.
    /// Use [`Tensor::try_sum_axis0`] when the caller needs to recover.
    pub fn sum_axis0(&self) -> Vec<f32> {
        self.sum_axis0_with_backend(TensorUtilBackend::Auto)
    }

    /// Returns the sum over rows for each column with an explicit utility backend.
    ///
    /// # Panics
    ///
    /// Panics when numeric validation or the active execution contract fails.
    /// Use [`Tensor::try_sum_axis0_with_backend`] when the caller needs to recover.
    pub fn sum_axis0_with_backend(&self, _backend: TensorUtilBackend) -> Vec<f32> {
        self.try_sum_axis0_with_backend(_backend)
            .unwrap_or_else(|error| panic!("sum_axis0 failed: {error}"))
    }

    /// Fallible sum over rows for each column with finite-output validation.
    pub fn try_sum_axis0(&self) -> PureResult<Vec<f32>> {
        self.try_sum_axis0_with_backend(TensorUtilBackend::Auto)
    }

    /// Fallible sum over rows for each column with an explicit utility backend.
    /// The CPU path accumulates in f64 before validating the final f32 result.
    pub fn try_sum_axis0_with_backend(&self, _backend: TensorUtilBackend) -> PureResult<Vec<f32>> {
        let rows = self.rows;
        let cols = self.cols;
        Self::validate_finite_tensor_util_slice("sum_axis0_input", self.data())?;
        let row_major_input = self.to_layout(Layout::RowMajor)?;
        let input = row_major_input.data();
        let execution = prepare_component_execution(
            TensorExecutionWorkload::TensorUtil {
                operation: TensorUtilOperation::SumAxis0,
                rows: execution_dimension(rows)?,
                cols: execution_dimension(cols)?,
            },
            "sum_axis0",
            _backend.tensor_execution_backend(),
        )?;
        #[cfg(feature = "wgpu_dense")]
        let mut wgpu_failure: Option<String> = None;
        if cols == 0 {
            let completion = completed_no_op_execution(execution)?;
            crate::emit_tensor_op("sum_axis0", &[rows, cols], &[1, cols]);
            emit_tensor_execution_receipt(completion, |data| {
                insert_tensor_shape_meta(data, rows, cols, 1, cols, self.layout);
                data.insert("kind".to_owned(), serde_json::json!("reduction"));
                data.insert("axis".to_owned(), serde_json::json!(0));
                data.insert("kernel".to_owned(), serde_json::json!("no_op"));
            });
            return Ok(Vec::new());
        }
        #[cfg(feature = "wgpu_dense")]
        {
            if matches!(_backend, TensorUtilBackend::GpuWgpu)
                && rows > 0
                && wgpu_dense::is_available()
            {
                match wgpu_dense::sum_axis0(input, rows, cols) {
                    Ok(buffer) => {
                        Self::validate_finite_tensor_util_slice("sum_axis0_output", &buffer)?;
                        let completion = completed_component_execution(execution, "wgpu", false)?;
                        crate::emit_tensor_op("sum_axis0", &[rows, cols], &[1, cols]);
                        emit_tensor_execution_receipt(completion, |data| {
                            insert_tensor_shape_meta(data, rows, cols, 1, cols, self.layout);
                            data.insert("kind".to_owned(), serde_json::json!("reduction"));
                            data.insert("axis".to_owned(), serde_json::json!(0));
                            data.insert(
                                "kernel".to_owned(),
                                serde_json::json!("tensor_util.sum_axis0"),
                            );
                        });
                        return Ok(buffer);
                    }
                    Err(message) if !strict_gpu_path() && wgpu_runtime_unavailable(&message) => {
                        wgpu_failure = Some(message);
                    }
                    Err(message) => {
                        return Err(TensorError::BackendFailure {
                            backend: "wgpu",
                            message,
                        });
                    }
                }
            }
        }
        // Finite terms may overflow f32 transiently before later rows cancel.
        let mut wide_sums = vec![0.0f64; cols];
        for row in input.chunks(cols) {
            for (sum, &value) in wide_sums.iter_mut().zip(row) {
                *sum += f64::from(value);
            }
        }
        let sums: Vec<f32> = wide_sums.into_iter().map(|sum| sum as f32).collect();
        Self::validate_finite_tensor_util_slice("sum_axis0_output", &sums)?;
        let runtime_fallback = matches!(_backend, TensorUtilBackend::GpuWgpu);
        let completion = completed_component_execution(execution, "cpu", runtime_fallback)?;
        crate::emit_tensor_op("sum_axis0", &[rows, cols], &[1, cols]);
        emit_tensor_execution_receipt(completion, |data| {
            insert_tensor_shape_meta(data, rows, cols, 1, cols, self.layout);
            data.insert("kind".to_owned(), serde_json::json!("reduction"));
            data.insert("axis".to_owned(), serde_json::json!(0));
            data.insert("kernel".to_owned(), serde_json::json!("scalar"));
            data.insert("accumulator_dtype".to_owned(), serde_json::json!("f64"));
            if runtime_fallback {
                #[cfg(feature = "wgpu_dense")]
                let message = wgpu_failure.as_deref();
                #[cfg(not(feature = "wgpu_dense"))]
                let message = Some("WGPU support is not compiled into this build");
                data.insert(
                    "fallback".to_owned(),
                    wgpu_runtime_fallback_meta("cpu", WGPU_RUNTIME_FALLBACK_REASON, message),
                );
            }
        });
        Ok(sums)
    }

    /// Returns the sum over rows for each column multiplied by `scale`.
    ///
    /// # Panics
    ///
    /// Panics when numeric validation or the active execution contract fails.
    /// Use [`Tensor::try_sum_axis0_scaled_with_backend`] when the caller needs to recover.
    pub fn sum_axis0_scaled_with_backend(
        &self,
        scale: f32,
        _backend: TensorUtilBackend,
    ) -> Vec<f32> {
        self.try_sum_axis0_scaled_with_backend(scale, _backend)
            .unwrap_or_else(|error| panic!("sum_axis0_scaled failed: {error}"))
    }

    /// Fallible sum over rows multiplied by `scale` with finite-output validation.
    pub fn try_sum_axis0_scaled_with_backend(
        &self,
        scale: f32,
        _backend: TensorUtilBackend,
    ) -> PureResult<Vec<f32>> {
        let rows = self.rows;
        let cols = self.cols;
        Self::validate_scale_factor("sum_axis0_scaled_factor", scale)?;
        Self::validate_finite_tensor_util_slice("sum_axis0_scaled_input", self.data())?;
        let row_major_input = self.to_layout(Layout::RowMajor)?;
        let input = row_major_input.data();
        let execution = prepare_component_execution(
            TensorExecutionWorkload::TensorUtil {
                operation: TensorUtilOperation::SumAxis0Scaled,
                rows: execution_dimension(rows)?,
                cols: execution_dimension(cols)?,
            },
            "sum_axis0_scaled",
            _backend.tensor_execution_backend(),
        )?;
        let mut sums = vec![0.0; cols];
        #[cfg(feature = "wgpu_dense")]
        let mut wgpu_failure: Option<String> = None;
        if cols == 0 {
            let completion = completed_no_op_execution(execution)?;
            crate::emit_tensor_op("sum_axis0_scaled", &[rows, cols], &[1, cols]);
            emit_tensor_execution_receipt(completion, |data| {
                insert_tensor_shape_meta(data, rows, cols, 1, cols, self.layout);
                data.insert("kind".to_owned(), serde_json::json!("reduction"));
                data.insert("axis".to_owned(), serde_json::json!(0));
                data.insert("scale".to_owned(), serde_json::json!(scale));
                data.insert("kernel".to_owned(), serde_json::json!("no_op"));
            });
            return Ok(sums);
        }
        #[cfg(feature = "wgpu_dense")]
        {
            if matches!(_backend, TensorUtilBackend::GpuWgpu)
                && rows > 0
                && wgpu_dense::is_available()
            {
                match wgpu_dense::sum_axis0_scaled(input, rows, cols, scale) {
                    Ok(buffer) => {
                        Self::validate_finite_tensor_util_slice(
                            "sum_axis0_scaled_output",
                            &buffer,
                        )?;
                        let completion = completed_component_execution(execution, "wgpu", false)?;
                        crate::emit_tensor_op("sum_axis0_scaled", &[rows, cols], &[1, cols]);
                        emit_tensor_execution_receipt(completion, |data| {
                            insert_tensor_shape_meta(data, rows, cols, 1, cols, self.layout);
                            data.insert("kind".to_owned(), serde_json::json!("reduction"));
                            data.insert("axis".to_owned(), serde_json::json!(0));
                            data.insert("scale".to_owned(), serde_json::json!(scale));
                            data.insert(
                                "kernel".to_owned(),
                                serde_json::json!("tensor_util.sum_axis0_scaled"),
                            );
                        });
                        return Ok(buffer);
                    }
                    Err(message) if !strict_gpu_path() && wgpu_runtime_unavailable(&message) => {
                        wgpu_failure = Some(message);
                    }
                    Err(message) => {
                        return Err(TensorError::BackendFailure {
                            backend: "wgpu",
                            message,
                        });
                    }
                }
            }
        }
        for row in input.chunks(self.cols) {
            for (sum, value) in sums.iter_mut().zip(row.iter()) {
                Self::validate_finite_tensor_util_value("sum_axis0_scaled_input", *value)?;
                *sum += *value;
                Self::validate_finite_tensor_util_value("sum_axis0_scaled_accumulator", *sum)?;
            }
        }
        for sum in &mut sums {
            *sum *= scale;
            Self::validate_finite_tensor_util_value("sum_axis0_scaled_output", *sum)?;
        }
        let runtime_fallback = matches!(_backend, TensorUtilBackend::GpuWgpu);
        let completion = completed_component_execution(execution, "cpu", runtime_fallback)?;
        crate::emit_tensor_op("sum_axis0_scaled", &[rows, cols], &[1, cols]);
        emit_tensor_execution_receipt(completion, |data| {
            insert_tensor_shape_meta(data, rows, cols, 1, cols, self.layout);
            data.insert("kind".to_owned(), serde_json::json!("reduction"));
            data.insert("axis".to_owned(), serde_json::json!(0));
            data.insert("scale".to_owned(), serde_json::json!(scale));
            data.insert("kernel".to_owned(), serde_json::json!("scalar"));
            if runtime_fallback {
                #[cfg(feature = "wgpu_dense")]
                let message = wgpu_failure.as_deref();
                #[cfg(not(feature = "wgpu_dense"))]
                let message = Some("WGPU support is not compiled into this build");
                data.insert(
                    "fallback".to_owned(),
                    wgpu_runtime_fallback_meta("cpu", WGPU_RUNTIME_FALLBACK_REASON, message),
                );
            }
        });
        Ok(sums)
    }

    /// Returns the sum over columns for each row.
    pub fn sum_axis1(&self) -> Vec<f32> {
        self.try_sum_axis1().unwrap_or_else(|_| {
            let mut sums = vec![0.0; self.rows];
            if self.cols == 0 {
                return sums;
            }
            for (slot, row) in sums.iter_mut().zip(self.data().chunks(self.cols)) {
                *slot = row.iter().copied().sum();
            }
            sums
        })
    }

    /// Fallible sum over columns for each row with finite-output validation.
    pub fn try_sum_axis1(&self) -> PureResult<Vec<f32>> {
        let mut sums = vec![0.0; self.rows];
        if self.cols == 0 {
            crate::emit_tensor_op("sum_axis1", &[self.rows, self.cols], &[self.rows, 1]);
            emit_cpu_tensor_op_meta(
                "sum_axis1",
                self.rows,
                self.cols,
                self.rows,
                1,
                self.layout,
                "reduction",
                |data| {
                    data.insert("axis".to_string(), serde_json::json!(1));
                },
            );
            return Ok(sums);
        }
        for (slot, row) in sums.iter_mut().zip(self.data().chunks(self.cols)) {
            for &value in row {
                Self::validate_finite_tensor_util_value("sum_axis1_input", value)?;
                *slot += value;
                Self::validate_finite_tensor_util_value("sum_axis1_output", *slot)?;
            }
        }
        crate::emit_tensor_op("sum_axis1", &[self.rows, self.cols], &[self.rows, 1]);
        emit_cpu_tensor_op_meta(
            "sum_axis1",
            self.rows,
            self.cols,
            self.rows,
            1,
            self.layout,
            "reduction",
            |data| {
                data.insert("axis".to_string(), serde_json::json!(1));
            },
        );
        Ok(sums)
    }

    /// Concatenates tensors row-wise producing a new tensor whose row count is the sum
    /// of the inputs while preserving the shared column dimension.
    pub fn cat_rows(tensors: &[Tensor]) -> PureResult<Tensor> {
        if tensors.is_empty() {
            return Err(TensorError::EmptyInput("Tensor::cat_rows"));
        }
        let cols = tensors[0].cols;
        let mut total_rows = 0usize;
        for tensor in tensors {
            if tensor.cols != cols {
                return Err(TensorError::ShapeMismatch {
                    left: tensor.shape(),
                    right: (tensor.rows, cols),
                });
            }
            total_rows += tensor.rows;
        }
        let mut data = aligned_with_capacity(total_rows * cols);
        for tensor in tensors {
            data.extend_from_slice(tensor.data.as_slice());
        }
        let output = Tensor::from_aligned(total_rows, cols, data, Layout::RowMajor)?;
        crate::emit_tensor_op(
            "cat_rows",
            &[tensors.len(), total_rows, cols],
            &[total_rows, cols],
        );
        emit_cpu_tensor_op_meta(
            "cat_rows",
            total_rows,
            cols,
            total_rows,
            cols,
            Layout::RowMajor,
            "copy",
            |data| {
                data.insert("inputs".to_string(), serde_json::json!(tensors.len()));
            },
        );
        Ok(output)
    }

    /// Computes the squared L2 norm of the tensor.
    pub fn squared_l2_norm(&self) -> f32 {
        self.squared_l2_norm_cpu(TensorUtilBackend::Auto.label(), None)
    }

    fn squared_l2_norm_cpu(&self, requested_backend: &'static str, fallback: Option<&str>) -> f32 {
        let sum_squares = self.data.iter().map(|v| v * v).sum();
        crate::emit_tensor_op("squared_l2_norm", &[self.rows, self.cols], &[1, 1]);
        emit_basic_tensor_op_meta(
            "squared_l2_norm",
            self.rows,
            self.cols,
            1,
            1,
            self.layout,
            "cpu",
            requested_backend,
            "scalar",
            "diagnostic_reduction",
            |data| {
                data.insert("reduction".to_string(), serde_json::json!("sum_squares"));
                data.insert("result".to_string(), serde_json::json!(sum_squares));
                if let Some(message) = fallback {
                    data.insert(
                        "fallback".to_string(),
                        wgpu_runtime_fallback_meta(
                            "cpu",
                            WGPU_RUNTIME_FALLBACK_REASON,
                            Some(message),
                        ),
                    );
                }
            },
        );
        sum_squares
    }

    /// Computes the squared L2 norm with an explicit utility backend.
    pub fn squared_l2_norm_with_backend(&self, _backend: TensorUtilBackend) -> PureResult<f32> {
        #[cfg(feature = "wgpu_dense")]
        let mut wgpu_failure: Option<String> = None;

        #[cfg(feature = "wgpu_dense")]
        {
            if matches!(_backend, TensorUtilBackend::GpuWgpu)
                && self.rows > 0
                && self.cols > 0
                && wgpu_dense::is_available()
            {
                match wgpu_dense::sum_squares(self.data(), self.rows, self.cols) {
                    Ok(sum_squares) => {
                        Self::validate_finite_tensor_util_value(
                            "squared_l2_norm_output",
                            sum_squares,
                        )?;
                        crate::emit_tensor_op("squared_l2_norm", &[self.rows, self.cols], &[1, 1]);
                        emit_wgpu_tensor_op_meta(
                            "squared_l2_norm",
                            _backend.label(),
                            self.rows,
                            self.cols,
                            1,
                            1,
                            self.layout,
                            "diagnostic_reduction",
                            "tensor_util.sum_squares",
                            |data| {
                                data.insert(
                                    "reduction".to_string(),
                                    serde_json::json!("sum_squares"),
                                );
                                data.insert("result".to_string(), serde_json::json!(sum_squares));
                            },
                        );
                        return Ok(sum_squares);
                    }
                    Err(message) if strict_gpu_path() => {
                        return Err(strict_gpu_fallback_error(
                            "wgpu",
                            "squared_l2_norm",
                            message,
                        ));
                    }
                    Err(message) => {
                        wgpu_failure = Some(message);
                    }
                }
            }
        }

        Ok(self.squared_l2_norm_cpu(_backend.label(), {
            #[cfg(feature = "wgpu_dense")]
            {
                wgpu_failure.as_deref()
            }
            #[cfg(not(feature = "wgpu_dense"))]
            {
                None
            }
        }))
    }

    /// Computes the L1 sum of absolute values.
    pub fn sum_abs(&self) -> f32 {
        self.sum_abs_cpu(TensorUtilBackend::Auto.label(), None)
    }

    fn sum_abs_cpu(&self, requested_backend: &'static str, fallback: Option<&str>) -> f32 {
        let sum_abs = self.data.iter().map(|value| value.abs()).sum();
        crate::emit_tensor_op("sum_abs", &[self.rows, self.cols], &[1, 1]);
        emit_basic_tensor_op_meta(
            "sum_abs",
            self.rows,
            self.cols,
            1,
            1,
            self.layout,
            "cpu",
            requested_backend,
            "scalar",
            "diagnostic_reduction",
            |data| {
                data.insert("reduction".to_string(), serde_json::json!("sum_abs"));
                data.insert("result".to_string(), serde_json::json!(sum_abs));
                if let Some(message) = fallback {
                    data.insert(
                        "fallback".to_string(),
                        wgpu_runtime_fallback_meta(
                            "cpu",
                            WGPU_RUNTIME_FALLBACK_REASON,
                            Some(message),
                        ),
                    );
                }
            },
        );
        sum_abs
    }

    /// Computes the L1 sum of absolute values with an explicit utility backend.
    pub fn sum_abs_with_backend(&self, _backend: TensorUtilBackend) -> PureResult<f32> {
        #[cfg(feature = "wgpu_dense")]
        let mut wgpu_failure: Option<String> = None;

        #[cfg(feature = "wgpu_dense")]
        {
            if matches!(_backend, TensorUtilBackend::GpuWgpu)
                && self.rows > 0
                && self.cols > 0
                && wgpu_dense::is_available()
            {
                match wgpu_dense::sum_abs(self.data(), self.rows, self.cols) {
                    Ok(sum_abs) => {
                        Self::validate_finite_tensor_util_value("sum_abs_output", sum_abs)?;
                        crate::emit_tensor_op("sum_abs", &[self.rows, self.cols], &[1, 1]);
                        emit_wgpu_tensor_op_meta(
                            "sum_abs",
                            _backend.label(),
                            self.rows,
                            self.cols,
                            1,
                            1,
                            self.layout,
                            "diagnostic_reduction",
                            "tensor_util.sum_abs",
                            |data| {
                                data.insert("reduction".to_string(), serde_json::json!("sum_abs"));
                                data.insert("result".to_string(), serde_json::json!(sum_abs));
                            },
                        );
                        return Ok(sum_abs);
                    }
                    Err(message) if strict_gpu_path() => {
                        return Err(strict_gpu_fallback_error("wgpu", "sum_abs", message));
                    }
                    Err(message) => {
                        wgpu_failure = Some(message);
                    }
                }
            }
        }

        Ok(self.sum_abs_cpu(_backend.label(), {
            #[cfg(feature = "wgpu_dense")]
            {
                wgpu_failure.as_deref()
            }
            #[cfg(not(feature = "wgpu_dense"))]
            {
                None
            }
        }))
    }

    /// Apply the legacy radial tanh map to each row. This is not an
    /// idempotent clip. For strict chart coordinates see [Self::clip_to_poincare].
    pub fn project_to_poincare(&self, curvature: f32) -> PureResult<Tensor> {
        self.project_to_poincare_with_backend(curvature, TensorUtilBackend::Auto)
    }

    /// Projects onto the Poincaré ball with an explicit utility backend.
    pub fn project_to_poincare_with_backend(
        &self,
        curvature: f32,
        _backend: TensorUtilBackend,
    ) -> PureResult<Tensor> {
        if !curvature.is_finite() || curvature >= 0.0 {
            return Err(TensorError::NonHyperbolicCurvature { curvature });
        }
        let scale = (-curvature).sqrt();
        if self.layout() != Layout::RowMajor {
            return self
                .to_layout(Layout::RowMajor)?
                .project_to_poincare_with_backend(curvature, _backend);
        }
        #[cfg(not(feature = "wgpu_dense"))]
        if matches!(_backend, TensorUtilBackend::GpuWgpu)
            && !self.data().is_empty()
            && strict_gpu_path()
        {
            return Err(strict_gpu_fallback_error(
                "wgpu",
                "project_to_poincare",
                "WGPU backend not available in this build".into(),
            ));
        }
        #[cfg(feature = "wgpu_dense")]
        let mut wgpu_failure: Option<String> = None;

        #[cfg(feature = "wgpu_dense")]
        {
            if matches!(_backend, TensorUtilBackend::GpuWgpu) && self.rows > 0 && self.cols > 0 {
                match wgpu_dense::project_to_poincare(self.data(), self.rows, self.cols, curvature)
                {
                    Ok(buffer) => {
                        let output = Tensor::from_vec(self.rows, self.cols, buffer)?;
                        let (nonzero_rows, max_row_l2) =
                            row_l2_projection_stats(self.data(), self.rows, self.cols);
                        crate::emit_tensor_op(
                            "project_to_poincare",
                            &[self.rows, self.cols],
                            &[output.rows, output.cols],
                        );
                        emit_wgpu_tensor_op_meta(
                            "project_to_poincare",
                            _backend.label(),
                            self.rows,
                            self.cols,
                            output.rows,
                            output.cols,
                            self.layout,
                            "hyperbolic_projection",
                            "tensor_util.project_to_poincare",
                            |data| {
                                data.insert("curvature".to_string(), serde_json::json!(curvature));
                                data.insert("scale".to_string(), serde_json::json!(scale));
                                data.insert(
                                    "nonzero_rows".to_string(),
                                    serde_json::json!(nonzero_rows),
                                );
                                data.insert(
                                    "max_row_l2".to_string(),
                                    serde_json::json!(max_row_l2),
                                );
                            },
                        );
                        return Ok(output);
                    }
                    Err(message) if strict_gpu_path() => {
                        return Err(strict_gpu_fallback_error(
                            "wgpu",
                            "project_to_poincare",
                            message,
                        ));
                    }
                    Err(message) => {
                        wgpu_failure = Some(message);
                    }
                }
            }
        }

        let mut data = aligned_with_capacity(self.len());
        let mut nonzero_rows = 0usize;
        let mut max_row_l2 = 0.0f32;
        for r in 0..self.rows {
            let start = r * self.cols;
            let end = start + self.cols;
            let chunk = &self.data[start..end];
            let norm = chunk
                .iter()
                .map(|&v| f64::from(v).powi(2))
                .sum::<f64>()
                .sqrt();
            max_row_l2 = max_row_l2.max(norm as f32);
            if norm > 0.0 {
                nonzero_rows = nonzero_rows.saturating_add(1);
                let clip = (norm / f64::from(scale)).tanh();
                let factor = clip / norm;
                for v in chunk {
                    data.push((f64::from(*v) * factor) as f32);
                }
            } else {
                data.extend_from_slice(chunk);
            }
        }
        let output = Tensor::from_aligned(self.rows, self.cols, data, Layout::RowMajor)?;
        crate::emit_tensor_op(
            "project_to_poincare",
            &[self.rows, self.cols],
            &[output.rows, output.cols],
        );
        emit_tensor_util_cpu_op_meta(
            "project_to_poincare",
            self.rows,
            self.cols,
            output.rows,
            output.cols,
            self.layout,
            _backend.label(),
            "hyperbolic_projection",
            |data| {
                data.insert("curvature".to_string(), serde_json::json!(curvature));
                data.insert("scale".to_string(), serde_json::json!(scale));
                data.insert("nonzero_rows".to_string(), serde_json::json!(nonzero_rows));
                data.insert("max_row_l2".to_string(), serde_json::json!(max_row_l2));
                #[cfg(feature = "wgpu_dense")]
                if let Some(message) = wgpu_failure.as_deref() {
                    data.insert(
                        "fallback".to_string(),
                        wgpu_runtime_fallback_meta(
                            "cpu",
                            WGPU_RUNTIME_FALLBACK_REASON,
                            Some(message),
                        ),
                    );
                }
            },
        );
        Ok(output)
    }

    /// Applies a row-wise affine gate and projects the result onto the Poincaré ball.
    #[allow(clippy::too_many_arguments)]
    pub fn wave_gate_project_with_backend(
        &self,
        gate: &[f32],
        bias: &[f32],
        curvature: f32,
        saturation: f32,
        porosity: f32,
        _backend: TensorUtilBackend,
    ) -> PureResult<Tensor> {
        if !curvature.is_finite() || curvature >= 0.0 {
            return Err(TensorError::NonHyperbolicCurvature { curvature });
        }
        if gate.len() != self.cols {
            return Err(TensorError::DataLength {
                expected: self.cols,
                got: gate.len(),
            });
        }
        if bias.len() != self.cols {
            return Err(TensorError::DataLength {
                expected: self.cols,
                got: bias.len(),
            });
        }
        let scale = (-curvature).sqrt();
        #[cfg(feature = "wgpu_dense")]
        let mut wgpu_failure: Option<String> = None;

        #[cfg(feature = "wgpu_dense")]
        {
            if matches!(_backend, TensorUtilBackend::GpuWgpu)
                && self.rows > 0
                && self.cols > 0
                && wgpu_dense::is_available()
            {
                match wgpu_dense::wave_gate_project(
                    self.data(),
                    gate,
                    bias,
                    self.rows,
                    self.cols,
                    curvature,
                    saturation,
                    porosity,
                ) {
                    Ok(buffer) => {
                        let output = Tensor::from_vec(self.rows, self.cols, buffer)?;
                        crate::emit_tensor_op(
                            "wave_gate_project",
                            &[self.rows, self.cols, 1, gate.len(), 1, bias.len()],
                            &[output.rows, output.cols],
                        );
                        emit_wgpu_tensor_op_meta(
                            "wave_gate_project",
                            _backend.label(),
                            self.rows,
                            self.cols,
                            output.rows,
                            output.cols,
                            self.layout,
                            "fused_hyperbolic_projection",
                            "tensor_util.wave_gate_project",
                            |data| {
                                data.insert("curvature".to_string(), serde_json::json!(curvature));
                                data.insert("scale".to_string(), serde_json::json!(scale));
                                data.insert(
                                    "saturation".to_string(),
                                    serde_json::json!(saturation),
                                );
                                data.insert("porosity".to_string(), serde_json::json!(porosity));
                                data.insert("gate_cols".to_string(), serde_json::json!(gate.len()));
                                data.insert("bias_cols".to_string(), serde_json::json!(bias.len()));
                            },
                        );
                        return Ok(output);
                    }
                    Err(message) if strict_gpu_path() => {
                        return Err(strict_gpu_fallback_error(
                            "wgpu",
                            "wave_gate_project",
                            message,
                        ));
                    }
                    Err(message) => {
                        wgpu_failure = Some(message);
                    }
                }
            }
        }

        let mut gated = aligned_with_capacity(self.len());
        for r in 0..self.rows {
            let offset = r * self.cols;
            for c in 0..self.cols {
                let value = self.data[offset + c] * gate[c] + bias[c];
                gated.push(porous_mix_value(value, saturation, porosity));
            }
        }
        let mut data = aligned_with_capacity(self.len());
        for r in 0..self.rows {
            let start = r * self.cols;
            let end = start + self.cols;
            let chunk = &gated[start..end];
            let norm = chunk
                .iter()
                .map(|&v| f64::from(v).powi(2))
                .sum::<f64>()
                .sqrt();
            if norm > 0.0 {
                let clip = (norm / f64::from(scale)).tanh();
                let factor = clip / norm;
                for v in chunk {
                    data.push((f64::from(*v) * factor) as f32);
                }
            } else {
                data.extend_from_slice(chunk);
            }
        }
        let output = Tensor::from_aligned(self.rows, self.cols, data, Layout::RowMajor)?;
        crate::emit_tensor_op(
            "wave_gate_project",
            &[self.rows, self.cols, 1, gate.len(), 1, bias.len()],
            &[output.rows, output.cols],
        );
        emit_tensor_util_cpu_op_meta(
            "wave_gate_project",
            self.rows,
            self.cols,
            output.rows,
            output.cols,
            self.layout,
            _backend.label(),
            "fused_hyperbolic_projection",
            |data| {
                data.insert("curvature".to_string(), serde_json::json!(curvature));
                data.insert("scale".to_string(), serde_json::json!(scale));
                data.insert("saturation".to_string(), serde_json::json!(saturation));
                data.insert("porosity".to_string(), serde_json::json!(porosity));
                data.insert("gate_cols".to_string(), serde_json::json!(gate.len()));
                data.insert("bias_cols".to_string(), serde_json::json!(bias.len()));
                #[cfg(feature = "wgpu_dense")]
                if let Some(message) = wgpu_failure.as_deref() {
                    data.insert(
                        "fallback".to_string(),
                        wgpu_runtime_fallback_meta(
                            "cpu",
                            WGPU_RUNTIME_FALLBACK_REASON,
                            Some(message),
                        ),
                    );
                }
            },
        );
        Ok(output)
    }

    /// Legacy estimate between flattened tensors. For the strict per-row
    /// metric used in attention see [Self::poincare_distances].
    pub fn hyperbolic_distance(&self, other: &Tensor, curvature: f32) -> PureResult<f32> {
        if self.shape() != other.shape() {
            return Err(TensorError::ShapeMismatch {
                left: self.shape(),
                right: other.shape(),
            });
        }
        if curvature >= 0.0 {
            return Err(TensorError::NonHyperbolicCurvature { curvature });
        }
        let scale = (-curvature).sqrt();
        let mut sum_norm = 0.0f32;
        let mut sum_inner = 0.0f32;
        for (a, b) in self.data.iter().zip(other.data.iter()) {
            let pa = a / scale;
            let pb = b / scale;
            sum_norm += (pa - pb).powi(2);
            sum_inner += (1.0 - pa.powi(2)) * (1.0 - pb.powi(2));
        }
        let denom = sum_inner.max(1e-6).sqrt();
        let distance = 2.0 * (1.0 + (sum_norm / denom)).acosh();
        crate::emit_tensor_op(
            "hyperbolic_distance",
            &[self.rows, self.cols, other.rows, other.cols],
            &[1, 1],
        );
        emit_cpu_tensor_op_meta(
            "hyperbolic_distance",
            self.rows,
            self.cols,
            1,
            1,
            self.layout,
            "hyperbolic_distance",
            |data| {
                data.insert("rhs_rows".to_string(), serde_json::json!(other.rows));
                data.insert("rhs_cols".to_string(), serde_json::json!(other.cols));
                data.insert(
                    "rhs_layout".to_string(),
                    serde_json::json!(other.layout.as_str()),
                );
                data.insert("curvature".to_string(), serde_json::json!(curvature));
                data.insert("scale".to_string(), serde_json::json!(scale));
                data.insert("sum_norm".to_string(), serde_json::json!(sum_norm));
                data.insert("sum_inner".to_string(), serde_json::json!(sum_inner));
                data.insert("denom".to_string(), serde_json::json!(denom));
                data.insert("distance".to_string(), serde_json::json!(distance));
            },
        );
        Ok(distance)
    }
}

/// Computes the mean squared error between `predictions` and `targets`.
pub fn mean_squared_error(predictions: &Tensor, targets: &Tensor) -> PureResult<f32> {
    mean_squared_error_with_backend(predictions, targets, TensorUtilBackend::Auto)
}

/// Computes mean squared error with an explicit tensor utility backend for the reduction tail.
pub fn mean_squared_error_with_backend(
    predictions: &Tensor,
    targets: &Tensor,
    backend: TensorUtilBackend,
) -> PureResult<f32> {
    if predictions.shape() != targets.shape() {
        return Err(TensorError::ShapeMismatch {
            left: predictions.shape(),
            right: targets.shape(),
        });
    }
    crate::emit_tensor_op(
        "mean_squared_error",
        &[
            predictions.rows,
            predictions.cols,
            targets.rows,
            targets.cols,
        ],
        &[1, 1],
    );
    emit_basic_tensor_op_meta(
        "mean_squared_error",
        predictions.rows,
        predictions.cols,
        1,
        1,
        predictions.layout,
        "composite",
        backend.label(),
        "tensor_util.mean_squared_error",
        "reduction",
        |data| {
            data.insert("rhs_rows".to_string(), serde_json::json!(targets.rows));
            data.insert("rhs_cols".to_string(), serde_json::json!(targets.cols));
            data.insert(
                "rhs_layout".to_string(),
                serde_json::json!(targets.layout.as_str()),
            );
            data.insert("reduction".to_string(), serde_json::json!("mean"));
            data.insert(
                "reduction_backend".to_string(),
                serde_json::json!(backend.label()),
            );
        },
    );
    let values = predictions.rows.saturating_mul(predictions.cols);
    if values == 0 {
        return Ok(0.0);
    }
    Tensor::validate_finite_tensor_util_slice("mse_prediction", predictions.data())?;
    Tensor::validate_finite_tensor_util_slice("mse_target", targets.data())?;
    let diff =
        relabel_tensor_non_finite(predictions.sub_with_backend(targets, backend), "mse_diff")?;
    mean_squared_error_from_diff_labels(
        &diff,
        "mse_diff",
        "mse_squared_diff",
        "mse_column_mean",
        "mean_squared_error",
        backend,
    )
}

fn relabel_tensor_non_finite<T>(result: PureResult<T>, label: &'static str) -> PureResult<T> {
    match result {
        Err(TensorError::NonFiniteValue { value, .. }) => {
            Err(TensorError::NonFiniteValue { label, value })
        }
        other => other,
    }
}

fn mean_squared_error_from_diff_labels(
    diff: &Tensor,
    diff_label: &'static str,
    squared_label: &'static str,
    column_mean_label: &'static str,
    mean_label: &'static str,
    backend: TensorUtilBackend,
) -> PureResult<f32> {
    let values = diff.data().len();
    if values == 0 {
        return Ok(0.0);
    }
    Tensor::validate_finite_tensor_util_slice(diff_label, diff.data())?;
    let squared =
        relabel_tensor_non_finite(diff.hadamard_with_backend(diff, backend), squared_label)?;
    let column_means = relabel_tensor_non_finite(
        squared.try_sum_axis0_scaled_with_backend(1.0 / values as f32, backend),
        column_mean_label,
    )?;
    let mut mean = 0.0f32;
    for value in column_means {
        Tensor::validate_finite_tensor_util_value(column_mean_label, value)?;
        mean += value;
        Tensor::validate_finite_tensor_util_value(mean_label, mean)?;
    }
    Ok(mean)
}

/// A minimal fully-connected linear model.
///
/// The model keeps its weights and bias in plain Rust vectors so it can be
/// embedded in `no_std` friendly environments (alloc-only) and easily extended
/// with additional layers.
#[derive(Clone, Debug)]
pub struct LinearModel {
    weights: Tensor,
    bias: Vec<f32>,
    packed_weights: RefCell<Option<PackedB>>,
}

impl LinearModel {
    /// Creates a new linear model with small deterministic parameters.
    pub fn new(input_dim: usize, output_dim: usize) -> PureResult<Self> {
        if input_dim == 0 || output_dim == 0 {
            return Err(TensorError::InvalidDimensions {
                rows: input_dim,
                cols: output_dim,
            });
        }
        let mut weights = Tensor::zeros(input_dim, output_dim)?;
        let mut scale = 0.01f32;
        for w in weights.data_mut().iter_mut() {
            *w = scale;
            scale += 0.01;
        }
        Ok(Self {
            weights,
            bias: vec![0.0; output_dim],
            packed_weights: RefCell::new(None),
        })
    }

    /// Runs a forward pass: `inputs @ weights + bias`.
    pub fn forward(&self, inputs: &Tensor) -> PureResult<Tensor> {
        self.forward_with_backend(inputs, MatmulBackend::Auto)
    }

    /// Runs a forward pass with an explicit matmul backend.
    pub fn forward_with_backend(
        &self,
        inputs: &Tensor,
        backend: MatmulBackend,
    ) -> PureResult<Tensor> {
        if inputs.shape().1 != self.weights.shape().0 {
            return Err(TensorError::ShapeMismatch {
                left: inputs.shape(),
                right: self.weights.shape(),
            });
        }
        let pack = self.ensure_packed_weights()?;
        inputs.matmul_prepacked_bias_with_backend(&pack, &self.bias, backend)
    }

    /// Performs a single batch of gradient descent and returns the batch loss.
    pub fn train_batch(
        &mut self,
        inputs: &Tensor,
        targets: &Tensor,
        learning_rate: f32,
    ) -> PureResult<f32> {
        self.train_batch_with_backend(
            inputs,
            targets,
            learning_rate,
            MatmulBackend::Auto,
            TensorUtilBackend::Auto,
        )
    }

    /// Performs a single batch of gradient descent with explicit compute backends.
    pub fn train_batch_with_backend(
        &mut self,
        inputs: &Tensor,
        targets: &Tensor,
        learning_rate: f32,
        matmul_backend: MatmulBackend,
        tensor_backend: TensorUtilBackend,
    ) -> PureResult<f32> {
        if inputs.shape().0 != targets.shape().0 {
            return Err(TensorError::ShapeMismatch {
                left: inputs.shape(),
                right: targets.shape(),
            });
        }
        if targets.shape().1 != self.weights.shape().1 {
            return Err(TensorError::ShapeMismatch {
                left: targets.shape(),
                right: self.weights.shape(),
            });
        }
        Tensor::validate_finite_tensor_util_value("linear_model_learning_rate", learning_rate)?;
        let batch_size = inputs.shape().0 as f32;
        let pack = self.ensure_packed_weights()?;
        let predictions =
            inputs.matmul_prepacked_bias_with_backend(&pack, &self.bias, matmul_backend)?;
        let diff = relabel_tensor_non_finite(
            predictions.sub_with_backend(targets, tensor_backend),
            "linear_model_mse_diff",
        )?;
        let batch_loss = mean_squared_error_from_diff_with_backend(&diff, tensor_backend)?;
        let grad_w = inputs.matmul_lhs_transpose_scaled_with_backend(
            &diff,
            1.0 / batch_size,
            matmul_backend,
        )?;
        let grad_b = relabel_tensor_non_finite(
            diff.try_sum_axis0_scaled_with_backend(1.0 / batch_size, tensor_backend),
            "linear_model_bias_gradient",
        )?;
        for val in &grad_b {
            Tensor::validate_finite_tensor_util_value("linear_model_bias_gradient", *val)?;
        }
        let mut next_bias = self.bias.clone();
        for (b, g) in next_bias.iter_mut().zip(grad_b.iter()) {
            let delta = learning_rate * g;
            Tensor::validate_finite_tensor_util_value("linear_model_bias_delta", delta)?;
            *b -= delta;
            Tensor::validate_finite_tensor_util_value("linear_model_bias", *b)?;
        }
        self.weights
            .add_scaled_with_backend(&grad_w, -learning_rate, tensor_backend)?;
        self.bias = next_bias;
        self.packed_weights.borrow_mut().take();
        Ok(batch_loss)
    }

    /// Returns a reference to the model weights.
    pub fn weights(&self) -> &Tensor {
        &self.weights
    }

    /// Returns a reference to the model bias.
    pub fn bias(&self) -> &[f32] {
        &self.bias
    }

    fn ensure_packed_weights(&self) -> PureResult<PackedB> {
        if let Some(existing) = self.packed_weights.borrow().clone() {
            return Ok(existing);
        }
        let pack = PackedB::from_tensor(&self.weights, Tile::col_major())?;
        *self.packed_weights.borrow_mut() = Some(pack.clone());
        Ok(pack)
    }
}

fn mean_squared_error_from_diff_with_backend(
    diff: &Tensor,
    backend: TensorUtilBackend,
) -> PureResult<f32> {
    mean_squared_error_from_diff_labels(
        diff,
        "linear_model_mse_diff",
        "linear_model_mse_squared_diff",
        "linear_model_mse_column_mean",
        "linear_model_mse",
        backend,
    )
}

/// Lightweight complex number for wave encodings without external crates.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct Complex32 {
    pub re: f32,
    pub im: f32,
}

impl Complex32 {
    pub const fn new(re: f32, im: f32) -> Self {
        Self { re, im }
    }

    pub const fn zero() -> Self {
        Self { re: 0.0, im: 0.0 }
    }

    pub fn modulus(self) -> f32 {
        (self.re * self.re + self.im * self.im).sqrt()
    }

    pub fn argument(self) -> f32 {
        self.im.atan2(self.re)
    }
}

impl core::ops::Add for Complex32 {
    type Output = Self;

    fn add(self, rhs: Self) -> Self::Output {
        Self::new(self.re + rhs.re, self.im + rhs.im)
    }
}

impl core::ops::AddAssign for Complex32 {
    fn add_assign(&mut self, rhs: Self) {
        self.re += rhs.re;
        self.im += rhs.im;
    }
}

impl core::ops::Mul for Complex32 {
    type Output = Self;

    fn mul(self, rhs: Self) -> Self::Output {
        Self::new(
            self.re * rhs.re - self.im * rhs.im,
            self.re * rhs.im + self.im * rhs.re,
        )
    }
}

impl core::ops::Mul<f32> for Complex32 {
    type Output = Self;

    fn mul(self, rhs: f32) -> Self::Output {
        Self::new(self.re * rhs, self.im * rhs)
    }
}

impl core::ops::Sub for Complex32 {
    type Output = Self;

    fn sub(self, rhs: Self) -> Self::Output {
        Self::new(self.re - rhs.re, self.im - rhs.im)
    }
}

/// Complex tensor storing WGSL/FFT-friendly waveforms.
#[derive(Clone, Debug, PartialEq)]
pub struct ComplexTensor {
    data: Vec<Complex32>,
    rows: usize,
    cols: usize,
}

impl ComplexTensor {
    pub fn zeros(rows: usize, cols: usize) -> PureResult<Self> {
        if rows == 0 || cols == 0 {
            return Err(TensorError::InvalidDimensions { rows, cols });
        }
        Ok(Self {
            data: vec![Complex32::zero(); rows * cols],
            rows,
            cols,
        })
    }

    pub fn from_vec(rows: usize, cols: usize, data: Vec<Complex32>) -> PureResult<Self> {
        if rows == 0 || cols == 0 {
            return Err(TensorError::InvalidDimensions { rows, cols });
        }
        let expected = rows * cols;
        if expected != data.len() {
            return Err(TensorError::DataLength {
                expected,
                got: data.len(),
            });
        }
        Ok(Self { data, rows, cols })
    }

    pub fn shape(&self) -> (usize, usize) {
        (self.rows, self.cols)
    }

    pub fn data(&self) -> &[Complex32] {
        &self.data
    }

    /// Converts the complex tensor into a real tensor by splitting real/imag parts.
    pub fn to_tensor(&self) -> PureResult<Tensor> {
        let mut data = Vec::with_capacity(self.data.len() * 2);
        for value in &self.data {
            data.push(value.re);
            data.push(value.im);
        }
        Tensor::from_vec(self.rows, self.cols * 2, data)
    }

    pub fn matmul(&self, other: &ComplexTensor) -> PureResult<Self> {
        if self.cols != other.rows {
            return Err(TensorError::ShapeMismatch {
                left: self.shape(),
                right: other.shape(),
            });
        }
        let mut out = ComplexTensor::zeros(self.rows, other.cols)?;
        for r in 0..self.rows {
            for k in 0..self.cols {
                let a = self.data[r * self.cols + k];
                let row_offset = k * other.cols;
                for c in 0..other.cols {
                    out.data[r * other.cols + c] += a * other.data[row_offset + c];
                }
            }
        }
        Ok(out)
    }
}

fn discrete_fourier_transform<T: Copy>(signal: &[T]) -> PureResult<Vec<Complex32>>
where
    Complex32: core::ops::Mul<T, Output = Complex32>,
{
    let n = signal.len();
    if n == 0 {
        return Ok(Vec::new());
    }
    let factor = -2.0 * PI / n as f32;
    let mut out = Vec::with_capacity(n);
    for k in 0..n {
        let mut accum = Complex32::zero();
        for (idx, &value) in signal.iter().enumerate() {
            let angle = factor * (k as f32) * (idx as f32);
            let basis = Complex32::new(angle.cos(), angle.sin());
            accum += basis * value;
        }
        // A non-finite DC term can otherwise look like a finite unit vector
        // after tanh and atan2. Reject it before returning even the raw wave.
        for value in [accum.re, accum.im] {
            if !value.is_finite() {
                return Err(TensorError::NonFiniteValue {
                    label: "language_wave_spectrum",
                    value,
                });
            }
        }
        out.push(accum);
    }
    Ok(out)
}

/// Encodes language streams into complex Z-space waves without tokenization.
#[derive(Clone, Debug)]
pub struct LanguageWaveEncoder {
    curvature: f32,
    temperature: f32,
}

impl LanguageWaveEncoder {
    pub fn new(curvature: f32, temperature: f32) -> PureResult<Self> {
        if !curvature.is_finite() || curvature >= 0.0 {
            return Err(TensorError::NonHyperbolicCurvature { curvature });
        }
        if !temperature.is_finite() || temperature <= 0.0 {
            return Err(TensorError::NonPositiveTemperature { temperature });
        }
        Ok(Self {
            curvature,
            temperature,
        })
    }

    /// Returns the curvature used for Z-space encodings.
    pub fn curvature(&self) -> f32 {
        self.curvature
    }

    /// Returns the thermal scaling applied to the wavefront.
    pub fn temperature(&self) -> f32 {
        self.temperature
    }

    /// Convert a sentence directly into a complex wave on the Z-space manifold.
    pub fn encode_wave(&self, text: &str) -> PureResult<ComplexTensor> {
        let char_count = text.chars().count();
        if char_count == 0 {
            return Err(TensorError::EmptyInput("text"));
        }
        let mut signal = Vec::with_capacity(char_count);
        let denom = char_count as f32;
        for (idx, ch) in text.chars().enumerate() {
            let ordinal = ch as u32;
            let bucket = (ordinal % 1024) as f32 / 1024.0;
            let envelope = ((idx as f32 + 1.0) / denom).sin().abs();
            signal.push((bucket + envelope) * self.temperature);
        }
        let spectrum = discrete_fourier_transform(&signal)?;
        ComplexTensor::from_vec(1, spectrum.len(), spectrum)
    }

    /// Keep the original low ten bits and positional envelope in the
    /// real channel. Put the remaining Unicode quotient in quadrature.
    /// Signal symbols are distinct before floating-point scaling; this
    /// does not make the finite-precision projected representation unique.
    pub fn encode_lifted_wave(&self, text: &str) -> PureResult<ComplexTensor> {
        if text.chars().all(|c| u32::from(c) < 1024) {
            return self.encode_wave(text);
        }
        let n = text.chars().count();
        let signal: Vec<_> = text
            .chars()
            .enumerate()
            .map(|(i, c)| {
                let code = u32::from(c);
                let low = (code % 1024) as f32 / 1024.;
                // 0x110000 scalar slots divided into 1088 groups of 1024.
                let high = (code / 1024) as f32 / 1088.;
                let envelope = ((i as f32 + 1.) / n as f32).sin().abs();
                Complex32::new((low + envelope) * self.temperature, high * self.temperature)
            })
            .collect();
        ComplexTensor::from_vec(1, n, discrete_fourier_transform(&signal)?)
    }

    /// Projects the encoded wave into a hyperbolic chart for transformer-friendly inference.
    pub fn encode_z_space(&self, text: &str) -> PureResult<Tensor> {
        self.project_wave(&self.encode_wave(text)?)
    }

    pub fn encode_lifted_z_space(&self, text: &str) -> PureResult<Tensor> {
        self.project_wave(&self.encode_lifted_wave(text)?)
    }

    fn project_wave(&self, wave: &ComplexTensor) -> PureResult<Tensor> {
        if wave.data().is_empty() {
            return Err(TensorError::EmptyInput("wave"));
        }
        let mut coords = Vec::with_capacity(wave.data().len() * 2);
        let curvature_scale = (-self.curvature).sqrt();
        for complex in wave.data() {
            let norm = complex.modulus();
            // Preserve ordinary f32 results. Recover when a square overflows
            // or is subnormal even though the components themselves are finite.
            let radius = if norm.is_finite() && norm >= f32::MIN_POSITIVE.sqrt() {
                (norm * curvature_scale).tanh()
            } else {
                let wide = f64::from(complex.re).hypot(f64::from(complex.im));
                (wide * f64::from(curvature_scale)).tanh() as f32
            };
            let angle = complex.argument();
            coords.push(radius * angle.cos());
            coords.push(radius * angle.sin());
        }
        let euclid = Tensor::from_vec(1, coords.len(), coords)?;
        euclid.project_to_poincare(self.curvature)
    }
}

/// Hyperbolic gradient accumulator for zero-traceback learning loops.
///
/// The optimiser keeps its own curvature-aligned gradient buffer and can
/// integrate Euclidean tensors, complex waves, or direct text streams emitted
/// by [`LanguageWaveEncoder`]. Every update is projected back onto the
/// Poincaré ball so state never escapes the non-Euclidean manifold.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HypergradTelemetry {
    summary: GradientSummary,
    curvature: f32,
    learning_rate: f32,
    saturation: f32,
    porosity: f32,
    tolerance: f32,
    max_depth: usize,
    max_volume: usize,
    finite_count: usize,
    non_finite_count: usize,
    non_finite_ratio: f32,
    rows: usize,
    cols: usize,
}

impl HypergradTelemetry {
    #[inline]
    pub fn summary(&self) -> GradientSummary {
        self.summary
    }

    #[inline]
    pub fn curvature(&self) -> f32 {
        self.curvature
    }

    #[inline]
    pub fn learning_rate(&self) -> f32 {
        self.learning_rate
    }

    #[inline]
    pub fn saturation(&self) -> f32 {
        self.saturation
    }

    #[inline]
    pub fn porosity(&self) -> f32 {
        self.porosity
    }

    #[inline]
    pub fn tolerance(&self) -> f32 {
        self.tolerance
    }

    #[inline]
    pub fn max_depth(&self) -> usize {
        self.max_depth
    }

    #[inline]
    pub fn max_volume(&self) -> usize {
        self.max_volume
    }

    #[inline]
    pub fn finite_count(&self) -> usize {
        self.finite_count
    }

    #[inline]
    pub fn non_finite_count(&self) -> usize {
        self.non_finite_count
    }

    #[inline]
    pub fn non_finite_ratio(&self) -> f32 {
        self.non_finite_ratio
    }

    #[inline]
    pub fn shape(&self) -> (usize, usize) {
        (self.rows, self.cols)
    }

    #[inline]
    pub fn volume(&self) -> usize {
        self.rows.saturating_mul(self.cols)
    }
}

pub struct AmegaHypergrad {
    curvature: f32,
    learning_rate: f32,
    rows: usize,
    cols: usize,
    gradient: Vec<f32>,
    summary: Cell<GradientSummary>,
    summary_dirty: Cell<bool>,
    min_dirty: Cell<bool>,
    max_dirty: Cell<bool>,
    linf_dirty: Cell<bool>,
    topos: topos::OpenCartesianTopos,
    optimizer_state_control: ToposOptimizerStateControl,
    optimizer_momentum: Vec<f32>,
}

/// Serializable state required to continue an [`AmegaHypergrad`] update
/// without resetting its accumulator or Topos momentum.
/// As for realgrad, legacy matrix buffers require known coordinates.
#[derive(Clone, Debug, PartialEq)]
pub struct AmegaHypergradCheckpoint {
    pub curvature: f32,
    pub learning_rate: f32,
    pub rows: usize,
    pub cols: usize,
    pub gradient: Vec<f32>,
    pub topos: OpenCartesianToposCheckpoint,
    pub optimizer_state: ToposOptimizerStateCheckpoint,
    pub optimizer_momentum: Vec<f32>,
}

struct PreparedAmegaUpdate {
    weights: Tensor,
    next_momentum: Option<Vec<f32>>,
}

#[derive(Clone, Copy)]
enum HypergradProjection {
    Radial(TensorUtilBackend),
    OpenBall,
}

struct PreparedHypergradUpdate {
    projection: HypergradProjection,
    update: PreparedAmegaUpdate,
    optimizer_gradient: GradientSummary,
    momentum_before: GradientSummary,
    momentum_after: GradientSummary,
    raw_gradient_rms: f32,
    gradient_bias_amplitude: f32,
    biased_gradient_rms: f64,
    gradient_clip_threshold: Option<f64>,
    gradient_clipped_values: usize,
}

/// Euclidean gradient accumulator that mirrors the hypergradient API while
/// staying entirely within flat-space optimisation loops.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GradientSummary {
    l1: f32,
    l2: f32,
    linf: f32,
    sum: f32,
    sum_squares: f32,
    sum_cubes: f32,
    sum_quartic: f32,
    count: usize,
    min: f32,
    max: f32,
    positive_count: usize,
    negative_count: usize,
    near_zero_count: usize,
}

impl GradientSummary {
    const NEAR_ZERO_EPS: f32 = 1e-5;

    #[inline]
    pub fn from_slice(values: &[f32]) -> Self {
        let mut l1 = 0.0f64;
        let mut sum = 0.0f64;
        let mut sum_squares = 0.0f64;
        let mut sum_cubes = 0.0f64;
        let mut sum_quartic = 0.0f64;
        let mut linf = 0.0f64;
        let mut count = 0usize;
        let mut min = f32::INFINITY;
        let mut max = f32::NEG_INFINITY;
        let mut positive_count = 0usize;
        let mut negative_count = 0usize;
        let mut near_zero_count = 0usize;
        for &value in values {
            if !value.is_finite() {
                continue;
            }
            let value = value as f64;
            let abs = value.abs();
            l1 += abs;
            sum += value;
            let square = value * value;
            sum_squares += square;
            sum_cubes += square * value;
            sum_quartic += square * square;
            linf = linf.max(abs);
            count += 1;
            let value_f32 = value as f32;
            min = min.min(value_f32);
            max = max.max(value_f32);
            if value_f32 > 0.0 {
                positive_count += 1;
            } else if value_f32 < 0.0 {
                negative_count += 1;
            }
            if abs as f32 <= Self::NEAR_ZERO_EPS {
                near_zero_count += 1;
            }
        }
        if count == 0 {
            min = 0.0;
            max = 0.0;
        }
        Self {
            l1: l1 as f32,
            l2: (sum_squares as f32).sqrt(),
            linf: linf as f32,
            sum: sum as f32,
            sum_squares: sum_squares as f32,
            sum_cubes: sum_cubes as f32,
            sum_quartic: sum_quartic as f32,
            count,
            min,
            max,
            positive_count,
            negative_count,
            near_zero_count,
        }
    }

    /// Builds a summary directly from raw moment statistics. `l1` captures the
    /// sum of absolute values, `sum_squares` is the accumulated \(L_2^2\)
    /// energy, `linf` is the maximum absolute entry, and `count` indicates how
    /// many samples contributed to the summary.
    #[inline]
    pub fn from_moments(l1: f32, sum_squares: f32, linf: f32, count: usize) -> Self {
        Self::from_extended_moments(l1, 0.0, sum_squares, 0.0, 0.0, linf, count)
    }

    /// Builds a summary from the provided raw power sums. `sum` is the first
    /// raw moment, `sum_squares`/`sum_cubes`/`sum_quartic` capture the higher
    /// power accumulators.
    #[inline]
    #[allow(clippy::too_many_arguments)]
    pub fn from_extended_moments(
        l1: f32,
        sum: f32,
        sum_squares: f32,
        sum_cubes: f32,
        sum_quartic: f32,
        linf: f32,
        count: usize,
    ) -> Self {
        let l1 = if l1.is_finite() { l1.max(0.0) } else { 0.0 };
        let sum = if sum.is_finite() { sum } else { 0.0 };
        let sum_squares = if sum_squares.is_finite() {
            sum_squares.max(0.0)
        } else {
            0.0
        };
        let sum_cubes = if sum_cubes.is_finite() {
            sum_cubes
        } else {
            0.0
        };
        let sum_quartic = if sum_quartic.is_finite() {
            sum_quartic.max(0.0)
        } else {
            0.0
        };
        let linf = if linf.is_finite() { linf.max(0.0) } else { 0.0 };
        Self {
            l1,
            l2: sum_squares.sqrt(),
            linf,
            sum,
            sum_squares,
            sum_cubes,
            sum_quartic,
            count,
            min: 0.0,
            max: 0.0,
            positive_count: 0,
            negative_count: 0,
            near_zero_count: 0,
        }
    }

    /// Attach support and sign statistics to an existing summary. When the
    /// summary was constructed from aggregated power sums this method can be
    /// used to backfill the additional metrics without reprocessing the raw
    /// gradient samples.
    #[inline]
    #[allow(clippy::too_many_arguments)]
    pub fn with_support(
        mut self,
        min: f32,
        max: f32,
        positive_count: usize,
        negative_count: usize,
        near_zero_count: usize,
    ) -> Self {
        if self.count == 0 {
            self.min = 0.0;
            self.max = 0.0;
            self.positive_count = 0;
            self.negative_count = 0;
            self.near_zero_count = 0;
            return self;
        }

        let mut min = if min.is_finite() { min } else { 0.0 };
        let mut max = if max.is_finite() { max } else { 0.0 };
        if max < min {
            mem::swap(&mut min, &mut max);
        }

        let mut positive_count = positive_count.min(self.count);
        let mut negative_count = negative_count.min(self.count - positive_count);
        let near_zero_count = near_zero_count.min(self.count);

        if positive_count + negative_count > self.count {
            let overflow = positive_count + negative_count - self.count;
            if negative_count >= overflow {
                negative_count -= overflow;
            } else {
                positive_count = positive_count.saturating_sub(overflow - negative_count);
                negative_count = 0;
            }
        }

        self.min = min;
        self.max = max;
        self.positive_count = positive_count;
        self.negative_count = negative_count;
        self.near_zero_count = near_zero_count;
        self
    }

    #[inline]
    pub fn l1(&self) -> f32 {
        self.l1
    }

    #[inline]
    pub fn l2(&self) -> f32 {
        self.l2
    }

    #[inline]
    pub fn linf(&self) -> f32 {
        self.linf
    }

    #[inline]
    pub fn count(&self) -> usize {
        self.count
    }

    /// Returns the signed sum of the gradient entries.
    #[inline]
    pub fn sum(&self) -> f32 {
        self.sum
    }

    #[inline]
    pub fn mean_abs(&self) -> f32 {
        if self.count == 0 {
            0.0
        } else {
            self.l1 / self.count as f32
        }
    }

    #[inline]
    pub fn rms(&self) -> f32 {
        if self.count == 0 {
            0.0
        } else {
            self.l2 / (self.count as f32).sqrt()
        }
    }

    /// Returns the accumulated sum of squares captured by the summary.
    #[inline]
    pub fn sum_squares(&self) -> f32 {
        self.sum_squares
    }

    /// Returns the accumulated sum of cubes captured by the summary.
    #[inline]
    pub fn sum_cubes(&self) -> f32 {
        self.sum_cubes
    }

    /// Returns the accumulated sum of fourth powers captured by the summary.
    #[inline]
    pub fn sum_quartic(&self) -> f32 {
        self.sum_quartic
    }

    /// Minimum gradient value captured by the summary.
    #[inline]
    pub fn min(&self) -> f32 {
        self.min
    }

    /// Maximum gradient value captured by the summary.
    #[inline]
    pub fn max(&self) -> f32 {
        self.max
    }

    /// Difference between the maximum and minimum gradient value.
    #[inline]
    pub fn support_width(&self) -> f32 {
        if self.count == 0 {
            0.0
        } else {
            self.max - self.min
        }
    }

    /// Number of positive entries observed when constructing the summary.
    #[inline]
    pub fn positive_count(&self) -> usize {
        self.positive_count
    }

    /// Number of negative entries observed when constructing the summary.
    #[inline]
    pub fn negative_count(&self) -> usize {
        self.negative_count
    }

    /// Number of entries that landed within the near-zero guard threshold.
    #[inline]
    pub fn near_zero_count(&self) -> usize {
        self.near_zero_count
    }

    /// Number of exact zeros recorded by the summary.
    #[inline]
    pub fn zero_count(&self) -> usize {
        self.count
            .saturating_sub(self.positive_count + self.negative_count)
    }

    /// Population mean of the gradient distribution.
    #[inline]
    pub fn mean(&self) -> f32 {
        if self.count == 0 {
            0.0
        } else {
            self.sum / self.count as f32
        }
    }

    /// Population variance of the gradient distribution.
    #[inline]
    pub fn variance(&self) -> f32 {
        if self.count == 0 {
            return 0.0;
        }
        let n = self.count as f32;
        let mean = self.mean();
        let mean_square = self.sum_squares / n;
        (mean_square - mean * mean).max(0.0)
    }

    /// Standard deviation derived from the population variance.
    #[inline]
    pub fn std(&self) -> f32 {
        self.variance().sqrt()
    }

    /// Fisher-Pearson coefficient of skewness derived from the raw moments.
    #[inline]
    pub fn skewness(&self) -> f32 {
        if self.count < 2 {
            return 0.0;
        }
        let n = self.count as f32;
        let mean = self.mean();
        let mean_square = self.sum_squares / n;
        let variance = (mean_square - mean * mean).max(0.0);
        if variance <= 1e-12 {
            return 0.0;
        }
        let mean_cube = self.sum_cubes / n;
        let central_moment3 = mean_cube - 3.0 * mean * mean_square + 2.0 * mean * mean * mean;
        (central_moment3 / variance.powf(1.5)).clamp(-1e6, 1e6)
    }

    /// Kurtosis (non-excess) derived from the raw moments.
    #[inline]
    pub fn kurtosis(&self) -> f32 {
        if self.count < 2 {
            return 0.0;
        }
        let n = self.count as f32;
        let mean = self.mean();
        let mean_square = self.sum_squares / n;
        let variance = (mean_square - mean * mean).max(0.0);
        if variance <= 1e-12 {
            return 0.0;
        }
        let mean_cube = self.sum_cubes / n;
        let mean_quartic = self.sum_quartic / n;
        let central_moment4 = mean_quartic - 4.0 * mean * mean_cube
            + 6.0 * mean * mean * mean_square
            - 3.0 * mean.powi(4);
        if central_moment4 <= 0.0 {
            0.0
        } else {
            (central_moment4 / (variance * variance)).max(0.0)
        }
    }

    /// Fraction of entries that were positive when constructing the summary.
    #[inline]
    pub fn positive_fraction(&self) -> f32 {
        if self.count == 0 {
            0.0
        } else {
            self.positive_count as f32 / self.count as f32
        }
    }

    /// Fraction of entries that were negative when constructing the summary.
    #[inline]
    pub fn negative_fraction(&self) -> f32 {
        if self.count == 0 {
            0.0
        } else {
            self.negative_count as f32 / self.count as f32
        }
    }

    /// Fraction of entries that landed within the near-zero guard threshold.
    #[inline]
    pub fn near_zero_fraction(&self) -> f32 {
        if self.count == 0 {
            0.0
        } else {
            (self.near_zero_count.min(self.count)) as f32 / self.count as f32
        }
    }

    /// Fraction of exact zero entries captured by the summary.
    #[inline]
    pub fn zero_fraction(&self) -> f32 {
        if self.count == 0 {
            0.0
        } else {
            self.zero_count() as f32 / self.count as f32
        }
    }

    /// Activity score indicating how many entries escaped the near-zero band.
    #[inline]
    pub fn activation(&self) -> f32 {
        if self.count == 0 {
            0.0
        } else {
            1.0 - self.near_zero_fraction()
        }
    }

    /// Signed imbalance between positive and negative entries in `[-1, 1]`.
    #[inline]
    pub fn sign_lean(&self) -> f32 {
        if self.count == 0 {
            0.0
        } else {
            (self.positive_count as f32 - self.negative_count as f32) / self.count as f32
        }
    }

    /// Shannon entropy of the sign distribution normalised to `[0, 1]`.
    #[inline]
    pub fn sign_entropy(&self) -> f32 {
        if self.count == 0 {
            return 0.0;
        }
        let total = self.count as f32;
        let bins = [
            self.positive_count as f32 / total,
            self.negative_count as f32 / total,
            self.zero_count() as f32 / total,
        ];
        let mut non_zero_bins = 0usize;
        let entropy = bins.iter().fold(0.0, |acc, &p| {
            if p > 0.0 {
                non_zero_bins += 1;
                acc - p * p.ln()
            } else {
                acc
            }
        });
        if non_zero_bins <= 1 {
            0.0
        } else {
            let norm = (non_zero_bins as f32).ln();
            if norm > 0.0 {
                (entropy / norm).clamp(0.0, 1.0)
            } else {
                0.0
            }
        }
    }
}

fn insert_gradient_summary_meta(
    data: &mut serde_json::Map<String, serde_json::Value>,
    prefix: &str,
    summary: GradientSummary,
) {
    data.insert(
        format!("{prefix}_finite_values"),
        serde_json::json!(summary.count()),
    );
    data.insert(format!("{prefix}_l1"), serde_json::json!(summary.l1()));
    data.insert(format!("{prefix}_l2"), serde_json::json!(summary.l2()));
    data.insert(format!("{prefix}_linf"), serde_json::json!(summary.linf()));
    data.insert(format!("{prefix}_rms"), serde_json::json!(summary.rms()));
    data.insert(
        format!("{prefix}_mean_abs"),
        serde_json::json!(summary.mean_abs()),
    );
    data.insert(
        format!("{prefix}_near_zero_values"),
        serde_json::json!(summary.near_zero_count()),
    );
}

impl Default for GradientSummary {
    fn default() -> Self {
        Self {
            l1: 0.0,
            l2: 0.0,
            linf: 0.0,
            sum: 0.0,
            sum_squares: 0.0,
            sum_cubes: 0.0,
            sum_quartic: 0.0,
            count: 0,
            min: 0.0,
            max: 0.0,
            positive_count: 0,
            negative_count: 0,
            near_zero_count: 0,
        }
    }
}

/// Interprets paired gradient summaries into high-level signals that can drive
/// Desire Lagrangian feedback loops.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DesireGradientInterpretation {
    hyper_pressure: f32,
    real_pressure: f32,
    balance: f32,
    stability: f32,
    saturation: f32,
    hyper_std: f32,
    real_std: f32,
    sharpness: f32,
    activation: f32,
    sign_alignment: f32,
    sign_entropy: f32,
}

impl DesireGradientInterpretation {
    const EPS: f32 = 1e-6;

    /// Analyse the hypergradient and Euclidean summaries returning a compact
    /// interpretation of their relative magnitudes and stability.
    #[inline]
    pub fn from_summaries(hyper: GradientSummary, real: GradientSummary) -> Self {
        let hyper_pressure = hyper.mean_abs();
        let real_pressure = real.mean_abs();
        let hyper_rms = hyper.rms();
        let real_rms = real.rms();
        let balance = if real_rms > Self::EPS {
            (hyper_rms / real_rms).clamp(0.0, 16.0)
        } else if hyper_rms > Self::EPS {
            16.0
        } else {
            1.0
        };
        let hyper_std = hyper.std();
        let real_std = real.std();
        let hyper_kurtosis = hyper.kurtosis();
        let sharpness = if hyper_std > Self::EPS {
            (hyper_kurtosis - 3.0).abs().min(4.0)
        } else {
            0.0
        };
        let stability_raw = 1.0
            - (hyper_pressure - real_pressure).abs() / (hyper_pressure + real_pressure + Self::EPS);
        let stability = stability_raw.clamp(0.0, 1.0);
        let saturation = hyper.linf().max(real.linf());
        let activation = 0.5 * (hyper.activation() + real.activation());
        let hyper_lean = hyper.sign_lean();
        let real_lean = real.sign_lean();
        let sign_alignment = (1.0 - 0.5 * (hyper_lean - real_lean).abs()).clamp(0.0, 1.0);
        let sign_entropy = 0.5 * (hyper.sign_entropy() + real.sign_entropy());
        Self {
            hyper_pressure,
            real_pressure,
            balance,
            stability,
            saturation,
            hyper_std,
            real_std,
            sharpness,
            activation,
            sign_alignment,
            sign_entropy: sign_entropy.clamp(0.0, 1.0),
        }
    }

    /// Mean absolute magnitude of the hypergradient summary.
    #[inline]
    pub fn hyper_pressure(&self) -> f32 {
        self.hyper_pressure
    }

    /// Mean absolute magnitude of the Euclidean gradient summary.
    #[inline]
    pub fn real_pressure(&self) -> f32 {
        self.real_pressure
    }

    /// Ratio between the hypergradient and Euclidean RMS magnitudes.
    #[inline]
    pub fn balance(&self) -> f32 {
        self.balance
    }

    /// Stability score where `1` indicates matching mean-absolute gradients and
    /// `0` indicates divergent magnitudes.
    #[inline]
    pub fn stability(&self) -> f32 {
        self.stability
    }

    /// Maximum absolute value observed across both summaries.
    #[inline]
    pub fn saturation(&self) -> f32 {
        self.saturation
    }

    /// Standard deviation of the hypergradient summary.
    #[inline]
    pub fn hyper_std(&self) -> f32 {
        self.hyper_std
    }

    /// Standard deviation of the Euclidean gradient summary.
    #[inline]
    pub fn real_std(&self) -> f32 {
        self.real_std
    }

    /// Magnitude of the hypergradient's excess kurtosis.
    #[inline]
    pub fn sharpness(&self) -> f32 {
        self.sharpness
    }

    /// Average activation of the paired summaries (values escaping the near-zero band).
    #[inline]
    pub fn activation(&self) -> f32 {
        self.activation
    }

    /// Alignment score describing how closely the hyper and Euclidean signs agree.
    #[inline]
    pub fn sign_alignment(&self) -> f32 {
        self.sign_alignment
    }

    /// Average Shannon entropy of the sign distribution across the paired summaries.
    #[inline]
    pub fn sign_entropy(&self) -> f32 {
        self.sign_entropy
    }

    /// Gain factor for hypergradient penalties when the two tapes disagree.
    #[inline]
    pub fn penalty_gain(&self) -> f32 {
        let imbalance = (self.balance - 1.0).abs().min(2.0);
        let instability = (1.0 - self.stability).min(1.0);
        let sharpness = (self.sharpness * 0.25).min(1.0);
        let misalignment = (1.0 - self.sign_alignment).min(1.0);
        let dormancy = (1.0 - self.activation).min(1.0);
        (1.0 + 0.35 * imbalance
            + 0.35 * instability
            + 0.2 * sharpness
            + 0.2 * misalignment
            + 0.1 * dormancy)
            .clamp(1.0, 3.5)
    }

    /// Mixing factor used when blending Desire bias updates – drops towards zero
    /// when the gradients disagree so the automation can tread lightly.
    #[inline]
    pub fn bias_mix(&self) -> f32 {
        let softness = (1.0 / (1.0 + 0.5 * self.sharpness)).clamp(0.25, 1.0);
        let alignment = (0.4 + 0.6 * self.sign_alignment).clamp(0.25, 1.0);
        let activation = (0.3 + 0.7 * self.activation).clamp(0.2, 1.0);
        (0.2 + 0.8 * self.stability * softness * alignment * activation).clamp(0.1, 1.0)
    }

    /// Gain used when accumulating avoidance reports during the observation
    /// phase. High saturation dampens the contribution to avoid runaway spikes.
    #[inline]
    pub fn observation_gain(&self) -> f32 {
        let saturation = self.saturation.tanh().clamp(0.0, 1.0);
        let sharpness = (self.sharpness * 0.25).min(1.0);
        let activation = (0.4 + 0.6 * self.activation).clamp(0.2, 1.0);
        let entropy = (0.5 + 0.5 * self.sign_entropy).clamp(0.25, 1.0);
        (0.4 + 0.6 * (1.0 - saturation) * (1.0 - 0.25 * sharpness) * activation * entropy)
            .clamp(0.25, 1.0)
    }

    /// Damping factor that can shrink epsilon-like tolerances when gradients
    /// spike.
    #[inline]
    pub fn damping(&self) -> f32 {
        let saturation = self.saturation.tanh().clamp(0.0, 1.0);
        let dormancy = (1.0 - self.activation).clamp(0.0, 1.0);
        (0.4 + 0.4 * saturation + 0.2 * dormancy).clamp(0.1, 1.0)
    }

    /// Collapse the interpretation into ready-to-apply control signals for
    /// Desire's automation layers. The returned structure encodes the tuned
    /// penalty, mixing, and learning-rate factors so downstream consumers can
    /// steer both the CPU and GPU loops without reimplementing the heuristics.
    #[inline]
    pub fn control(&self) -> DesireGradientControl {
        self.control_with_gain(1.0)
    }

    /// Collapse the interpretation into a control packet while scaling the
    /// adaptive heuristics by `gain`. Passing `0.0` retains the legacy neutral
    /// behaviour whereas `1.0` enables the full tuning guidance.
    #[inline]
    pub fn control_with_gain(&self, gain: f32) -> DesireGradientControl {
        DesireGradientControl::from_interpretation_with_gain(*self, gain)
    }
}

impl Default for DesireGradientInterpretation {
    fn default() -> Self {
        Self {
            hyper_pressure: 0.0,
            real_pressure: 0.0,
            balance: 1.0,
            stability: 1.0,
            saturation: 0.0,
            hyper_std: 0.0,
            real_std: 0.0,
            sharpness: 0.0,
            activation: 0.0,
            sign_alignment: 1.0,
            sign_entropy: 0.0,
        }
    }
}

/// Event bitflags describing notable actions suggested by
/// [`DesireGradientControl`]. The bitmask can be surfaced directly to telemetry
/// systems without additional allocation.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(transparent)]
pub struct DesireControlEvents {
    bits: u32,
}

impl DesireControlEvents {
    pub const NONE: Self = Self { bits: 0 };
    pub const LR_INCREASE: Self = Self { bits: 1 << 0 };
    pub const LR_DECREASE: Self = Self { bits: 1 << 1 };
    pub const LR_CLIPPED: Self = Self { bits: 1 << 2 };
    pub const TEMPERATURE_SUPPRESS: Self = Self { bits: 1 << 3 };
    pub const QUALITY_BOOST: Self = Self { bits: 1 << 4 };
    pub const QUALITY_SUPPRESS: Self = Self { bits: 1 << 5 };
    pub const Z_SUPPRESS: Self = Self { bits: 1 << 6 };
    pub const SLEW_LIMIT: Self = Self { bits: 1 << 7 };

    #[inline]
    pub const fn new(bits: u32) -> Self {
        Self { bits }
    }

    #[inline]
    pub const fn bits(self) -> u32 {
        self.bits
    }

    #[inline]
    pub const fn is_empty(self) -> bool {
        self.bits == 0
    }

    #[inline]
    pub const fn contains(self, other: Self) -> bool {
        (self.bits & other.bits) == other.bits
    }

    #[inline]
    pub const fn insert(self, other: Self) -> Self {
        Self {
            bits: self.bits | other.bits,
        }
    }

    pub fn labels(self) -> Vec<&'static str> {
        let mut labels = Vec::new();
        if self.contains(Self::LR_INCREASE) {
            labels.push("lr_increase");
        }
        if self.contains(Self::LR_DECREASE) {
            labels.push("lr_decrease");
        }
        if self.contains(Self::LR_CLIPPED) {
            labels.push("lr_clipped");
        }
        if self.contains(Self::TEMPERATURE_SUPPRESS) {
            labels.push("temperature_suppress");
        }
        if self.contains(Self::QUALITY_BOOST) {
            labels.push("quality_weight");
        }
        if self.contains(Self::QUALITY_SUPPRESS) {
            labels.push("quality_suppress");
        }
        if self.contains(Self::Z_SUPPRESS) {
            labels.push("z_suppress");
        }
        if self.contains(Self::SLEW_LIMIT) {
            labels.push("lr_slew_limit");
        }
        labels
    }
}

impl Default for DesireControlEvents {
    fn default() -> Self {
        Self::NONE
    }
}

/// Packaged feedback parameters derived from [`DesireGradientInterpretation`]
/// that automation layers can apply directly to gradient tapes, WGSL kernels,
/// and Desire's avoidance/bias mixers.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct DesireGradientControl {
    penalty_gain: f32,
    bias_mix: f32,
    observation_gain: f32,
    damping: f32,
    hyper_rate_scale: f32,
    real_rate_scale: f32,
    operator_mix: f32,
    operator_gain: f32,
    #[serde(default = "DesireGradientControl::default_tuning_gain")]
    tuning_gain: f32,
    #[serde(default = "DesireGradientControl::default_target_entropy")]
    target_entropy: f32,
    #[serde(default = "DesireGradientControl::default_lr_eta")]
    learning_rate_eta: f32,
    #[serde(default = "DesireGradientControl::default_lr_min")]
    learning_rate_min: f32,
    #[serde(default = "DesireGradientControl::default_lr_max")]
    learning_rate_max: f32,
    #[serde(default = "DesireGradientControl::default_lr_slew")]
    learning_rate_slew: f32,
    #[serde(default = "DesireGradientControl::default_clip_norm")]
    clip_norm: f32,
    #[serde(default = "DesireGradientControl::default_clip_floor")]
    clip_floor: f32,
    #[serde(default = "DesireGradientControl::default_clip_ceiling")]
    clip_ceiling: f32,
    #[serde(default = "DesireGradientControl::default_clip_ema")]
    clip_ema: f32,
    #[serde(default = "DesireGradientControl::default_temperature_kappa")]
    temperature_kappa: f32,
    #[serde(default = "DesireGradientControl::default_temperature_slew")]
    temperature_slew: f32,
    #[serde(default = "DesireGradientControl::default_quality_gain")]
    quality_gain: f32,
    #[serde(default = "DesireGradientControl::default_quality_bias")]
    quality_bias: f32,
    #[serde(default = "DesireGradientControl::default_events")]
    events: DesireControlEvents,
}

impl DesireGradientControl {
    const fn default_tuning_gain() -> f32 {
        0.0
    }

    const fn default_target_entropy() -> f32 {
        3.5
    }

    const fn default_lr_eta() -> f32 {
        1.0
    }

    const fn default_lr_min() -> f32 {
        1e-4
    }

    const fn default_lr_max() -> f32 {
        3e-3
    }

    const fn default_lr_slew() -> f32 {
        0.2
    }

    const fn default_clip_norm() -> f32 {
        1.0
    }

    const fn default_clip_floor() -> f32 {
        0.1
    }

    const fn default_clip_ceiling() -> f32 {
        8.0
    }

    const fn default_clip_ema() -> f32 {
        0.5
    }

    const fn default_temperature_kappa() -> f32 {
        0.0
    }

    const fn default_temperature_slew() -> f32 {
        0.15
    }

    const fn default_quality_gain() -> f32 {
        4.0
    }

    const fn default_quality_bias() -> f32 {
        0.1
    }

    const fn default_events() -> DesireControlEvents {
        DesireControlEvents::NONE
    }

    /// Build a control packet from an interpretation, collapsing the
    /// higher-level descriptors into concrete gains and learning-rate scales.
    pub fn from_interpretation(interpretation: DesireGradientInterpretation) -> Self {
        Self::from_interpretation_with_gain(interpretation, 1.0)
    }

    /// Build a control packet while scaling the adaptive heuristics by `gain`.
    pub fn from_interpretation_with_gain(
        interpretation: DesireGradientInterpretation,
        gain: f32,
    ) -> Self {
        DesireControlBuilder::new()
            .with_interpretation(interpretation)
            .with_gain(gain)
            .finalise()
    }

    /// Hypergradient penalty amplification factor mirrored from the
    /// interpretation stage.
    pub fn penalty_gain(&self) -> f32 {
        self.penalty_gain
    }

    /// Desire bias blending factor for integration phases.
    pub fn bias_mix(&self) -> f32 {
        self.bias_mix
    }

    /// Observation accumulation gain applied to avoidance tracking.
    pub fn observation_gain(&self) -> f32 {
        self.observation_gain
    }

    /// Recommended damping factor for epsilon / tolerance schedules.
    pub fn damping(&self) -> f32 {
        self.damping
    }

    /// Multiplicative scale applied to the hypergradient learning rate.
    pub fn hyper_rate_scale(&self) -> f32 {
        self.hyper_rate_scale
    }

    /// Multiplicative scale applied to the Euclidean learning rate.
    pub fn real_rate_scale(&self) -> f32 {
        self.real_rate_scale
    }

    /// Suggested blend factor for GPU hypergradient kernels.
    pub fn operator_mix(&self) -> f32 {
        self.operator_mix
    }

    /// Suggested gain for GPU hypergradient kernels.
    pub fn operator_gain(&self) -> f32 {
        self.operator_gain
    }

    /// Strength applied to the adaptive heuristics. `0.0` disables the tuning
    /// feedback while `1.0` enables the recommended behaviour.
    pub fn tuning_gain(&self) -> f32 {
        self.tuning_gain
    }

    /// Target entropy that the learning-rate controller should chase.
    pub fn target_entropy(&self) -> f32 {
        self.target_entropy
    }

    /// Exponential learning-rate update coefficient.
    pub fn learning_rate_eta(&self) -> f32 {
        self.learning_rate_eta
    }

    /// Lower bound for the adaptive learning rate.
    pub fn learning_rate_min(&self) -> f32 {
        self.learning_rate_min
    }

    /// Upper bound for the adaptive learning rate.
    pub fn learning_rate_max(&self) -> f32 {
        self.learning_rate_max
    }

    /// Maximum relative change permitted between learning-rate updates.
    pub fn learning_rate_slew(&self) -> f32 {
        self.learning_rate_slew
    }

    /// Recommended gradient clipping norm.
    pub fn clip_norm(&self) -> f32 {
        self.clip_norm
    }

    /// Floor applied when smoothing the clipping window.
    pub fn clip_floor(&self) -> f32 {
        self.clip_floor
    }

    /// Ceiling applied when smoothing the clipping window.
    pub fn clip_ceiling(&self) -> f32 {
        self.clip_ceiling
    }

    /// Exponential moving-average factor for the clipping window.
    pub fn clip_ema(&self) -> f32 {
        self.clip_ema
    }

    /// Coupling factor applied when adjusting Desire temperature against the
    /// Z-order magnitude.
    pub fn temperature_kappa(&self) -> f32 {
        self.temperature_kappa
    }

    /// Maximum allowed change in Desire temperature per step.
    pub fn temperature_slew(&self) -> f32 {
        self.temperature_slew
    }

    /// Gain applied when incorporating external quality metrics.
    pub fn quality_gain(&self) -> f32 {
        self.quality_gain
    }

    /// Baseline offset for external quality metrics.
    pub fn quality_bias(&self) -> f32 {
        self.quality_bias
    }

    /// Event bitmask describing the adjustments suggested by the control.
    pub fn events(&self) -> DesireControlEvents {
        self.events
    }
}

impl Default for DesireGradientControl {
    fn default() -> Self {
        Self {
            penalty_gain: 1.0,
            bias_mix: 1.0,
            observation_gain: 1.0,
            damping: 1.0,
            hyper_rate_scale: 1.0,
            real_rate_scale: 1.0,
            operator_mix: 1.0,
            operator_gain: 1.0,
            tuning_gain: Self::default_tuning_gain(),
            target_entropy: Self::default_target_entropy(),
            learning_rate_eta: Self::default_lr_eta(),
            learning_rate_min: Self::default_lr_min(),
            learning_rate_max: Self::default_lr_max(),
            learning_rate_slew: Self::default_lr_slew(),
            clip_norm: Self::default_clip_norm(),
            clip_floor: Self::default_clip_floor(),
            clip_ceiling: Self::default_clip_ceiling(),
            clip_ema: Self::default_clip_ema(),
            temperature_kappa: Self::default_temperature_kappa(),
            temperature_slew: Self::default_temperature_slew(),
            quality_gain: Self::default_quality_gain(),
            quality_bias: Self::default_quality_bias(),
            events: Self::default_events(),
        }
    }
}

impl From<DesireGradientInterpretation> for DesireGradientControl {
    fn from(value: DesireGradientInterpretation) -> Self {
        Self::from_interpretation(value)
    }
}

/// Builder that assembles a [`DesireGradientControl`] packet from
/// interpretation metrics and live telemetry (entropy, Z magnitude, quality
/// estimates, etc.).
#[derive(Clone, Debug)]
pub struct DesireControlBuilder {
    control: DesireGradientControl,
    gain: f32,
    entropy: f32,
    target_entropy: f32,
    entropy_eta: f32,
    lr_min: f32,
    lr_max: f32,
    lr_slew: f32,
    hyper_base: f32,
    real_base: f32,
    operator_mix: f32,
    operator_gain: f32,
    clip_hint: f32,
    clip_floor: f32,
    clip_ceiling: f32,
    clip_ema: f32,
    z_magnitude: f32,
    z_kappa: f32,
    z_slew: f32,
    quality: f32,
    quality_bias: f32,
    quality_gain: f32,
    events: DesireControlEvents,
}

impl DesireControlBuilder {
    fn new() -> Self {
        Self {
            control: DesireGradientControl::default(),
            gain: 1.0,
            entropy: 0.8,
            target_entropy: DesireGradientControl::default_target_entropy(),
            entropy_eta: DesireGradientControl::default_lr_eta(),
            lr_min: DesireGradientControl::default_lr_min(),
            lr_max: DesireGradientControl::default_lr_max(),
            lr_slew: DesireGradientControl::default_lr_slew(),
            hyper_base: 1.0,
            real_base: 1.0,
            operator_mix: 1.0,
            operator_gain: 1.0,
            clip_hint: DesireGradientControl::default_clip_norm(),
            clip_floor: DesireGradientControl::default_clip_floor(),
            clip_ceiling: DesireGradientControl::default_clip_ceiling(),
            clip_ema: DesireGradientControl::default_clip_ema(),
            z_magnitude: 0.0,
            z_kappa: DesireGradientControl::default_temperature_kappa(),
            z_slew: DesireGradientControl::default_temperature_slew(),
            quality: 1.0,
            quality_bias: DesireGradientControl::default_quality_bias(),
            quality_gain: DesireGradientControl::default_quality_gain(),
            events: DesireControlEvents::NONE,
        }
    }

    pub fn with_interpretation(mut self, interpretation: DesireGradientInterpretation) -> Self {
        self.control.penalty_gain = interpretation.penalty_gain();
        self.control.bias_mix = interpretation.bias_mix();
        self.control.observation_gain = interpretation.observation_gain();
        self.control.damping = interpretation.damping();

        let imbalance = (interpretation.balance() - 1.0).clamp(-4.0, 4.0);
        let saturation = interpretation.saturation().tanh().clamp(0.0, 1.0);
        let stability = interpretation.stability().clamp(0.0, 1.0);
        let caution = (1.0 - stability).clamp(0.0, 1.0);
        let activation = interpretation.activation().clamp(0.0, 1.0);
        let dormancy = (1.0 - activation).clamp(0.0, 1.0);
        let alignment = interpretation.sign_alignment().clamp(0.0, 1.0);
        let misalignment = (1.0 - alignment).clamp(0.0, 1.0);
        let sign_entropy = interpretation.sign_entropy().clamp(0.0, 1.0);

        let (hyper_base, real_base) = if imbalance >= 0.0 {
            (
                (1.0 / (1.0 + imbalance)).clamp(0.25, 1.0),
                (1.0 + 0.5 * imbalance).clamp(1.0, 1.8),
            )
        } else {
            (
                (1.0 - 0.5 * imbalance).clamp(1.0, 1.8),
                (1.0 / (1.0 - imbalance)).clamp(0.25, 1.0),
            )
        };

        let hyper_guard =
            (1.0 - 0.6 * caution - 0.4 * saturation - 0.25 * misalignment).clamp(0.2, 1.0);
        let real_guard =
            (1.0 - 0.4 * caution - 0.25 * saturation - 0.2 * dormancy).clamp(0.25, 1.0);
        self.hyper_base = (hyper_base * hyper_guard).clamp(0.25, 1.8);
        self.real_base = (real_base * real_guard).clamp(0.25, 1.8);

        self.operator_mix =
            (0.25 + 0.45 * stability + 0.2 * alignment + 0.1 * sign_entropy).clamp(0.2, 1.0);
        self.operator_gain =
            (self.control.penalty_gain * (1.0 - 0.35 * saturation) * (0.7 + 0.3 * activation))
                .clamp(0.5, 1.6);

        self.target_entropy = 3.5 + 0.8 * caution + 0.6 * (1.0 - sign_entropy);
        self.entropy_eta = (0.08 + 0.14 * caution + 0.05 * misalignment).clamp(0.05, 0.3);
        self.lr_slew = (0.25 - 0.15 * caution - 0.05 * dormancy).clamp(0.05, 0.25);

        let clip_floor = (0.18 + 0.12 * caution + 0.05 * misalignment).clamp(0.15, 0.35);
        let clip_target = interpretation
            .saturation()
            .max(interpretation.hyper_pressure() * (2.5 + 0.5 * misalignment))
            .max(interpretation.real_pressure() * (3.0 + dormancy));
        self.clip_floor = clip_floor;
        let clip_gain = (0.6 + 0.4 * self.gain) * (1.0 + 0.2 * misalignment);
        self.clip_hint = (clip_target * clip_gain).clamp(clip_floor, 32.0);
        self.clip_ceiling = (self.clip_hint * 1.6).max(self.clip_hint + 0.05);
        self.clip_ema = (0.25 + 0.35 * caution + 0.1 * misalignment).clamp(0.2, 0.65);

        self.z_kappa = (0.02 + 0.08 * (1.0 - stability) + 0.04 * misalignment).clamp(0.0, 0.16);
        self.z_slew = (0.22 - 0.1 * caution - 0.05 * dormancy).clamp(0.05, 0.22);

        self.quality_gain = (0.6 + 0.3 * (1.0 - caution) + 0.1 * alignment).clamp(0.4, 1.0);

        self
    }

    pub fn with_gain(mut self, gain: f32) -> Self {
        self.gain = gain.clamp(0.0, 1.0);
        self
    }

    pub fn with_entropy(mut self, entropy: f32) -> Self {
        self.entropy = entropy.max(0.0);
        self
    }

    pub fn with_target_entropy(mut self, target: f32) -> Self {
        self.target_entropy = target.max(0.0);
        self
    }

    pub fn with_entropy_eta(mut self, eta: f32) -> Self {
        self.entropy_eta = eta.max(0.0);
        self
    }

    pub fn with_bounds(mut self, min: f32, max: f32) -> Self {
        self.lr_min = min.min(max).max(1e-8);
        self.lr_max = max.max(self.lr_min + 1e-8);
        self
    }

    pub fn with_slew_limit(mut self, slew: f32) -> Self {
        self.lr_slew = slew.max(0.0);
        self
    }

    pub fn with_clip_p95_hint(mut self, p95: f32) -> Self {
        self.clip_hint = p95.max(0.0);
        self
    }

    pub fn with_clip_parameters(mut self, floor: f32, ceiling: f32, ema: f32) -> Self {
        self.clip_floor = floor.max(0.0);
        self.clip_ceiling = ceiling.max(self.clip_floor + 1e-6);
        self.clip_ema = ema.clamp(0.0, 1.0);
        self
    }

    pub fn with_z_coupling(mut self, magnitude: f32) -> Self {
        self.z_magnitude = magnitude.abs();
        self
    }

    pub fn with_z_strength(mut self, kappa: f32) -> Self {
        self.z_kappa = kappa.max(0.0);
        self
    }

    pub fn with_quality(mut self, quality: f32) -> Self {
        self.quality = quality.max(0.0);
        self
    }

    pub fn with_quality_parameters(mut self, gain: f32, bias: f32) -> Self {
        self.quality_gain = gain.max(0.0);
        self.quality_bias = bias.clamp(0.0, 1.0);
        self
    }

    pub fn finalise(mut self) -> DesireGradientControl {
        self.control.tuning_gain = self.gain;
        self.control.target_entropy = self.target_entropy;
        self.control.learning_rate_eta = self.entropy_eta * self.gain;
        self.control.learning_rate_min = self.lr_min;
        self.control.learning_rate_max = self.lr_max;
        self.control.learning_rate_slew = self.lr_slew;

        self.control.clip_floor = self.clip_floor;
        self.control.clip_ceiling = self.clip_ceiling.max(self.clip_floor + 1e-6);
        self.control.clip_ema = self.clip_ema;
        let clip_norm = self
            .clip_hint
            .clamp(self.control.clip_floor, self.control.clip_ceiling);
        self.control.clip_norm = clip_norm;

        let z_kappa = self.z_kappa * self.gain;
        self.control.temperature_kappa = z_kappa;
        self.control.temperature_slew = self.z_slew;
        let z_suppress = (-z_kappa * self.z_magnitude).exp().clamp(0.05, 1.0);
        if z_kappa > 0.0 && self.z_magnitude > 1e-3 {
            self.events = self.events.insert(DesireControlEvents::Z_SUPPRESS);
            self.events = self
                .events
                .insert(DesireControlEvents::TEMPERATURE_SUPPRESS);
        }

        let entropy_error = (self.target_entropy - self.entropy).clamp(-8.0, 8.0);
        if entropy_error > 0.05 {
            self.events = self.events.insert(DesireControlEvents::LR_INCREASE);
        } else if entropy_error < -0.05 {
            self.events = self.events.insert(DesireControlEvents::LR_DECREASE);
        }

        if (clip_norm - self.control.clip_floor).abs() < 1e-4 {
            self.events = self.events.insert(DesireControlEvents::LR_CLIPPED);
        }

        if self.lr_slew < 0.1 {
            self.events = self.events.insert(DesireControlEvents::SLEW_LIMIT);
        }

        let quality_bias = self.quality_bias;
        self.control.quality_bias = quality_bias;
        let quality_gain = (self.quality_gain * self.gain).max(0.0);
        self.control.quality_gain = quality_gain;
        let q_delta = (self.quality - quality_bias).clamp(-4.0, 4.0);
        let quality_weight = 1.0 / (1.0 + (-quality_gain * q_delta).exp());
        if quality_weight > 0.55 {
            self.events = self.events.insert(DesireControlEvents::QUALITY_BOOST);
        } else if quality_weight < 0.45 {
            self.events = self.events.insert(DesireControlEvents::QUALITY_SUPPRESS);
        }

        let quality_scale = 0.4 + 0.9 * quality_weight;
        self.control.hyper_rate_scale =
            (self.hyper_base * z_suppress * quality_scale).clamp(0.1, 2.0);
        self.control.real_rate_scale =
            (self.real_base * z_suppress * quality_scale).clamp(0.1, 2.0);

        self.control.operator_mix = self.operator_mix;
        self.control.operator_gain = self.operator_gain;
        self.control.events = self.events;
        self.control
    }
}

impl DesireGradientControl {
    pub fn control_with_gain() -> DesireControlBuilder {
        DesireControlBuilder::new()
    }
}

pub struct AmegaRealgrad {
    learning_rate: f32,
    rows: usize,
    cols: usize,
    gradient: Vec<f32>,
    optimizer_state_control: ToposOptimizerStateControl,
    optimizer_momentum: Vec<f32>,
}

/// Serializable state required to continue an [`AmegaRealgrad`] update.
///
/// In-memory buffers are logical row-major. New JSON payloads carry
/// `"coordinates": "row_major"` when storage order matters. If an old matrix is ambiguous, specify
/// `row_major` or `column_major` only after verifying the original storage
/// of both buffers. Mixed or unknown layouts cannot be inferred.
#[derive(Clone, Debug, PartialEq)]
pub struct AmegaRealgradCheckpoint {
    pub learning_rate: f32,
    pub rows: usize,
    pub cols: usize,
    pub gradient: Vec<f32>,
    pub optimizer_state: ToposOptimizerStateCheckpoint,
    pub optimizer_momentum: Vec<f32>,
}

fn validate_amega_checkpoint_shape(
    label: &'static str,
    rows: usize,
    cols: usize,
    gradient: &[f32],
    optimizer_momentum: &[f32],
) -> PureResult<()> {
    if rows == 0 || cols == 0 {
        return Err(TensorError::InvalidDimensions { rows, cols });
    }
    let expected = rows
        .checked_mul(cols)
        .ok_or(TensorError::InvalidValue { label })?;
    if gradient.len() != expected {
        return Err(TensorError::DataLength {
            expected,
            got: gradient.len(),
        });
    }
    if !optimizer_momentum.is_empty() && optimizer_momentum.len() != expected {
        return Err(TensorError::DataLength {
            expected,
            got: optimizer_momentum.len(),
        });
    }
    for &value in gradient.iter().chain(optimizer_momentum) {
        if !value.is_finite() {
            return Err(TensorError::NonFiniteValue { label, value });
        }
    }
    Ok(())
}

impl AmegaHypergrad {
    /// Create a new hypergradient tape with the provided curvature and step size.
    pub fn new(curvature: f32, learning_rate: f32, rows: usize, cols: usize) -> PureResult<Self> {
        if rows == 0 || cols == 0 {
            return Err(TensorError::InvalidDimensions { rows, cols });
        }
        if curvature >= 0.0 || !curvature.is_finite() {
            return Err(TensorError::NonHyperbolicCurvature { curvature });
        }
        if learning_rate <= 0.0 || !learning_rate.is_finite() {
            return Err(TensorError::NonPositiveLearningRate {
                rate: learning_rate,
            });
        }
        let topos = topos::OpenCartesianTopos::new(
            curvature,
            1e-6,
            1e6,
            rows.saturating_mul(cols).saturating_mul(4).max(8),
            rows.saturating_mul(cols),
        )?;
        let gradient = vec![0.0; rows * cols];
        let summary = GradientSummary::from_slice(&gradient);
        Ok(Self {
            curvature,
            learning_rate,
            rows,
            cols,
            gradient,
            summary: Cell::new(summary),
            summary_dirty: Cell::new(false),
            min_dirty: Cell::new(false),
            max_dirty: Cell::new(false),
            linf_dirty: Cell::new(false),
            topos,
            optimizer_state_control: ToposOptimizerStateControl::neutral(),
            optimizer_momentum: Vec::new(),
        })
    }

    /// Captures the complete tape state for a lossless optimizer checkpoint.
    pub fn checkpoint(&self) -> AmegaHypergradCheckpoint {
        AmegaHypergradCheckpoint {
            curvature: self.curvature,
            learning_rate: self.learning_rate,
            rows: self.rows,
            cols: self.cols,
            gradient: self.gradient.clone(),
            topos: self.topos.checkpoint(),
            optimizer_state: self.optimizer_state_control.into(),
            optimizer_momentum: self.optimizer_momentum.clone(),
        }
    }

    /// Reconstructs a tape after validating every transported value.
    pub fn from_checkpoint(checkpoint: AmegaHypergradCheckpoint) -> PureResult<Self> {
        validate_amega_checkpoint_shape(
            "hypergrad_checkpoint",
            checkpoint.rows,
            checkpoint.cols,
            &checkpoint.gradient,
            &checkpoint.optimizer_momentum,
        )?;
        if checkpoint.curvature >= 0.0 || !checkpoint.curvature.is_finite() {
            return Err(TensorError::NonHyperbolicCurvature {
                curvature: checkpoint.curvature,
            });
        }
        if checkpoint.learning_rate <= 0.0 || !checkpoint.learning_rate.is_finite() {
            return Err(TensorError::NonPositiveLearningRate {
                rate: checkpoint.learning_rate,
            });
        }
        if checkpoint.topos.curvature.to_bits() != checkpoint.curvature.to_bits() {
            return Err(TensorError::CurvatureMismatch {
                expected: checkpoint.curvature,
                got: checkpoint.topos.curvature,
            });
        }
        let topos = checkpoint.topos.into_topos()?;
        let optimizer_state_control = checkpoint.optimizer_state.into_control()?;
        let summary = GradientSummary::from_slice(&checkpoint.gradient);
        Ok(Self {
            curvature: checkpoint.curvature,
            learning_rate: checkpoint.learning_rate,
            rows: checkpoint.rows,
            cols: checkpoint.cols,
            gradient: checkpoint.gradient,
            summary: Cell::new(summary),
            summary_dirty: Cell::new(false),
            min_dirty: Cell::new(false),
            max_dirty: Cell::new(false),
            linf_dirty: Cell::new(false),
            topos,
            optimizer_state_control,
            optimizer_momentum: checkpoint.optimizer_momentum,
        })
    }

    /// Builds a hypergradient tape with a caller supplied open-cartesian topos.
    pub fn with_topos(
        curvature: f32,
        learning_rate: f32,
        rows: usize,
        cols: usize,
        topos: topos::OpenCartesianTopos,
    ) -> PureResult<Self> {
        if rows == 0 || cols == 0 {
            return Err(TensorError::InvalidDimensions { rows, cols });
        }
        if curvature >= 0.0 || !curvature.is_finite() {
            return Err(TensorError::NonHyperbolicCurvature { curvature });
        }
        if learning_rate <= 0.0 || !learning_rate.is_finite() {
            return Err(TensorError::NonPositiveLearningRate {
                rate: learning_rate,
            });
        }
        let capacity = rows.saturating_mul(cols);
        if capacity > topos.max_volume() {
            return Err(TensorError::TensorVolumeExceeded {
                label: "hypergradient_tape",
                volume: capacity,
                max_volume: topos.max_volume(),
            });
        }
        let gradient = vec![0.0; capacity];
        let summary = GradientSummary::from_slice(&gradient);
        Ok(Self {
            curvature,
            learning_rate,
            rows,
            cols,
            gradient,
            summary: Cell::new(summary),
            summary_dirty: Cell::new(false),
            min_dirty: Cell::new(false),
            max_dirty: Cell::new(false),
            linf_dirty: Cell::new(false),
            topos,
            optimizer_state_control: ToposOptimizerStateControl::neutral(),
            optimizer_momentum: Vec::new(),
        })
    }

    /// Returns the hyperbolic curvature the tape is operating under.
    pub fn curvature(&self) -> f32 {
        self.curvature
    }

    /// Returns the geometric learning rate used for each Riemannian step.
    pub fn learning_rate(&self) -> f32 {
        self.learning_rate
    }

    /// Returns the `(rows, cols)` dimensions captured by the tape.
    pub fn shape(&self) -> (usize, usize) {
        (self.rows, self.cols)
    }

    /// Provides read-only access to the accumulated gradient buffer.
    pub fn gradient(&self) -> &[f32] {
        &self.gradient
    }

    /// Returns the Rust-owned Topos gradient-state control configured on this tape.
    pub fn optimizer_state_control(&self) -> ToposOptimizerStateControl {
        self.optimizer_state_control
    }

    /// Returns the persistent momentum state used by controlled updates.
    pub fn optimizer_momentum(&self) -> &[f32] {
        &self.optimizer_momentum
    }

    /// Configures a validated Topos gradient-state contract without mutating its history.
    pub fn configure_optimizer_state(&mut self, control: ToposOptimizerStateControl) {
        if !control.is_neutral() && self.optimizer_momentum.len() != self.gradient.len() {
            self.optimizer_momentum = vec![0.0; self.gradient.len()];
        }
        self.optimizer_state_control = control;
    }

    /// Restores stateless gradient semantics while retaining history for explicit inspection.
    pub fn disable_optimizer_state_control(&mut self) {
        self.optimizer_state_control = ToposOptimizerStateControl::neutral();
    }

    /// Clears momentum without discarding an accumulated raw gradient.
    pub fn reset_optimizer_state(&mut self) {
        self.optimizer_momentum.fill(0.0);
    }

    /// Provides mutable access to the accumulated gradient buffer.
    pub fn gradient_mut(&mut self) -> &mut [f32] {
        self.summary_dirty.set(true);
        self.min_dirty.set(true);
        self.max_dirty.set(true);
        self.linf_dirty.set(true);
        &mut self.gradient
    }

    /// Number of finite entries currently tracked by the hypergradient cache.
    pub fn finite_count(&self) -> usize {
        self.summary().count()
    }

    /// Number of non-finite (NaN or Inf) entries present in the gradient.
    pub fn non_finite_count(&self) -> usize {
        let finite = self.summary().count();
        self.gradient.len().saturating_sub(finite)
    }

    /// Fraction of the gradient buffer containing non-finite values.
    pub fn non_finite_ratio(&self) -> f32 {
        let volume = self.gradient.len();
        if volume == 0 {
            0.0
        } else {
            let finite = self.summary().count();
            let non_finite = volume.saturating_sub(finite);
            non_finite as f32 / volume as f32
        }
    }

    /// Returns whether the gradient currently holds any non-finite values.
    pub fn has_non_finite(&self) -> bool {
        self.summary().count() < self.gradient.len()
    }

    /// Summarise the accumulated gradient using basic norm statistics.
    pub fn summary(&self) -> GradientSummary {
        self.ensure_summary_extrema()
    }

    #[inline]
    fn ensure_summary_extrema(&self) -> GradientSummary {
        if self.summary_dirty.get() {
            self.rebuild_summary();
        }
        if self.min_dirty.get() || self.max_dirty.get() || self.linf_dirty.get() {
            let mut summary = self.summary.get();
            let mut min = f32::INFINITY;
            let mut max = f32::NEG_INFINITY;
            let mut linf = 0.0f32;
            let mut any_finite = false;
            for &value in &self.gradient {
                if !value.is_finite() {
                    continue;
                }
                if !any_finite {
                    any_finite = true;
                    min = value;
                    max = value;
                    linf = value.abs();
                } else {
                    min = min.min(value);
                    max = max.max(value);
                    linf = linf.max(value.abs());
                }
            }
            if !any_finite {
                min = 0.0;
                max = 0.0;
                linf = 0.0;
            }
            summary.min = min;
            summary.max = max;
            summary.linf = linf;
            self.summary.set(summary);
            self.min_dirty.set(false);
            self.max_dirty.set(false);
            self.linf_dirty.set(false);
        }
        self.summary.get()
    }

    #[inline]
    fn rebuild_summary(&self) {
        let summary = GradientSummary::from_slice(&self.gradient);
        self.summary.set(summary);
        self.summary_dirty.set(false);
        self.min_dirty.set(false);
        self.max_dirty.set(false);
        self.linf_dirty.set(false);
    }

    fn record_transition(&self, old: f32, new: f32) {
        if old.to_bits() == new.to_bits() {
            return;
        }
        if self.summary_dirty.get() {
            self.rebuild_summary();
            return;
        }
        let old_finite = old.is_finite();
        let new_finite = new.is_finite();
        if !old_finite && !new_finite {
            return;
        }
        if !old_finite && new_finite {
            let mut summary = self.summary.get();
            let new64 = new as f64;
            let new_abs = new64.abs();
            summary.l1 = (summary.l1 as f64 + new_abs).max(0.0) as f32;
            summary.sum = (summary.sum as f64 + new64) as f32;
            let new_sq = new64 * new64;
            let mut sum_squares = summary.sum_squares as f64 + new_sq;
            if sum_squares < 0.0 {
                sum_squares = 0.0;
            }
            summary.sum_squares = sum_squares as f32;
            summary.l2 = summary.sum_squares.sqrt();
            summary.sum_cubes = (summary.sum_cubes as f64 + new_sq * new64) as f32;
            let mut sum_quartic = summary.sum_quartic as f64 + new_sq * new_sq;
            if sum_quartic < 0.0 {
                sum_quartic = 0.0;
            }
            summary.sum_quartic = sum_quartic as f32;
            let capacity = self.gradient.len();
            summary.count = summary.count.saturating_add(1).min(capacity);
            if new > 0.0 {
                summary.positive_count =
                    summary.positive_count.saturating_add(1).min(summary.count);
            } else if new < 0.0 {
                summary.negative_count =
                    summary.negative_count.saturating_add(1).min(summary.count);
            }
            if new_abs as f32 <= GradientSummary::NEAR_ZERO_EPS {
                summary.near_zero_count =
                    summary.near_zero_count.saturating_add(1).min(summary.count);
            }
            if summary.count == 1 {
                summary.min = new;
                summary.max = new;
                summary.linf = new.abs();
                self.min_dirty.set(false);
                self.max_dirty.set(false);
                self.linf_dirty.set(false);
            } else {
                if !self.min_dirty.get() && new < summary.min {
                    summary.min = new;
                }
                if !self.max_dirty.get() && new > summary.max {
                    summary.max = new;
                }
                if !self.linf_dirty.get() {
                    let new_abs_f32 = new.abs();
                    if new_abs_f32 > summary.linf {
                        summary.linf = new_abs_f32;
                    }
                }
            }
            self.summary.set(summary);
            self.summary_dirty.set(false);
            return;
        }
        if old_finite && !new_finite {
            let mut summary = self.summary.get();
            let old64 = old as f64;
            let old_abs = old64.abs();
            let mut l1 = summary.l1 as f64 - old_abs;
            if l1 < 0.0 {
                l1 = 0.0;
            }
            summary.l1 = l1 as f32;
            summary.sum = (summary.sum as f64 - old64) as f32;
            let old_sq = old64 * old64;
            let mut sum_squares = summary.sum_squares as f64 - old_sq;
            if sum_squares < 0.0 {
                sum_squares = 0.0;
            }
            summary.sum_squares = sum_squares as f32;
            summary.l2 = summary.sum_squares.sqrt();
            summary.sum_cubes = (summary.sum_cubes as f64 - old_sq * old64) as f32;
            let mut sum_quartic = summary.sum_quartic as f64 - old_sq * old_sq;
            if sum_quartic < 0.0 {
                sum_quartic = 0.0;
            }
            summary.sum_quartic = sum_quartic as f32;
            if old > 0.0 {
                summary.positive_count = summary.positive_count.saturating_sub(1);
            } else if old < 0.0 {
                summary.negative_count = summary.negative_count.saturating_sub(1);
            }
            if old.abs() <= GradientSummary::NEAR_ZERO_EPS {
                summary.near_zero_count = summary.near_zero_count.saturating_sub(1);
            }
            summary.count = summary.count.saturating_sub(1);
            if summary.count == 0 {
                summary.min = 0.0;
                summary.max = 0.0;
                summary.linf = 0.0;
                summary.positive_count = 0;
                summary.negative_count = 0;
                summary.near_zero_count = 0;
                self.min_dirty.set(false);
                self.max_dirty.set(false);
                self.linf_dirty.set(false);
            } else {
                self.min_dirty.set(true);
                self.max_dirty.set(true);
                self.linf_dirty.set(true);
            }
            self.summary.set(summary);
            self.summary_dirty.set(false);
            return;
        }
        let mut summary = self.summary.get();
        let old64 = old as f64;
        let new64 = new as f64;
        let mut l1 = summary.l1 as f64 + new64.abs() - old64.abs();
        if l1 < 0.0 {
            l1 = 0.0;
        }
        summary.l1 = l1 as f32;
        summary.sum = (summary.sum as f64 + new64 - old64) as f32;
        let old_sq = old64 * old64;
        let new_sq = new64 * new64;
        let mut sum_squares = summary.sum_squares as f64 + new_sq - old_sq;
        if sum_squares < 0.0 {
            sum_squares = 0.0;
        }
        summary.sum_squares = sum_squares as f32;
        summary.l2 = summary.sum_squares.sqrt();
        let old_cubic = old_sq * old64;
        let new_cubic = new_sq * new64;
        summary.sum_cubes = (summary.sum_cubes as f64 + new_cubic - old_cubic) as f32;
        let old_quartic = old_sq * old_sq;
        let new_quartic = new_sq * new_sq;
        let mut sum_quartic = summary.sum_quartic as f64 + new_quartic - old_quartic;
        if sum_quartic < 0.0 {
            sum_quartic = 0.0;
        }
        summary.sum_quartic = sum_quartic as f32;

        if old > 0.0 {
            summary.positive_count = summary.positive_count.saturating_sub(1);
        } else if old < 0.0 {
            summary.negative_count = summary.negative_count.saturating_sub(1);
        }
        if new > 0.0 {
            summary.positive_count = summary.positive_count.saturating_add(1).min(summary.count);
        } else if new < 0.0 {
            summary.negative_count = summary.negative_count.saturating_add(1).min(summary.count);
        }
        if old.abs() <= GradientSummary::NEAR_ZERO_EPS {
            summary.near_zero_count = summary.near_zero_count.saturating_sub(1);
        }
        if new.abs() <= GradientSummary::NEAR_ZERO_EPS {
            summary.near_zero_count = summary.near_zero_count.saturating_add(1).min(summary.count);
        }
        if new < summary.min {
            summary.min = new;
        } else if old <= summary.min && new > old {
            self.min_dirty.set(true);
        }
        if new > summary.max {
            summary.max = new;
        } else if old >= summary.max && new < old {
            self.max_dirty.set(true);
        }
        let new_abs = new.abs();
        if new_abs > summary.linf {
            summary.linf = new_abs;
        } else {
            let old_abs = old.abs();
            if old_abs >= summary.linf && new_abs < old_abs {
                self.linf_dirty.set(true);
            }
        }
        self.summary.set(summary);
        self.summary_dirty.set(false);
    }

    fn telemetry_snapshot(&self) -> HypergradTelemetry {
        let guard = self.topos();
        let summary = self.summary();
        let volume = self.gradient.len();
        let finite_count = summary.count();
        let non_finite_count = volume.saturating_sub(finite_count);
        let non_finite_ratio = if volume == 0 {
            0.0
        } else {
            non_finite_count as f32 / volume as f32
        };
        HypergradTelemetry {
            summary,
            curvature: self.curvature,
            learning_rate: self.learning_rate,
            saturation: guard.saturation(),
            porosity: guard.porosity(),
            tolerance: guard.tolerance(),
            max_depth: guard.max_depth(),
            max_volume: guard.max_volume(),
            finite_count,
            non_finite_count,
            non_finite_ratio,
            rows: self.rows,
            cols: self.cols,
        }
    }

    /// Returns a telemetry bundle that mirrors the tape's guard envelope and
    /// accumulated statistics. Automation layers use the payload to translate
    /// hypergrad magnitudes into Desire feedback and WGSL operator hints.
    pub fn telemetry(&self) -> HypergradTelemetry {
        self.telemetry_snapshot()
    }

    /// Builds a Desire gradient interpretation by pairing the hypergrad tape's
    /// summary with the provided Euclidean gradient statistics.
    pub fn desire_interpretation(&self, real: GradientSummary) -> DesireGradientInterpretation {
        DesireGradientInterpretation::from_summaries(self.summary(), real)
    }

    /// Derives a Desire control packet scaled by `gain` using the tape's
    /// telemetry and the supplied Euclidean gradient summary.
    pub fn desire_control_with_gain(
        &self,
        real: GradientSummary,
        gain: f32,
    ) -> DesireGradientControl {
        DesireGradientControl::from_interpretation_with_gain(self.desire_interpretation(real), gain)
    }

    /// Convenience wrapper over [`Self::desire_control_with_gain`] that applies the
    /// recommended gain of `1.0`.
    pub fn desire_control(&self, real: GradientSummary) -> DesireGradientControl {
        self.desire_control_with_gain(real, 1.0)
    }

    /// Returns the guard topos enforcing open-cartesian safety constraints.
    pub fn topos(&self) -> &topos::OpenCartesianTopos {
        &self.topos
    }

    /// Scales the learning rate used by subsequent hyperbolic updates.
    pub fn scale_learning_rate(&mut self, factor: f32) {
        if factor.is_finite() && factor > 0.0 {
            let next = self.learning_rate * factor;
            if next.is_finite() && next > 0.0 {
                self.learning_rate = next;
            }
        }
    }

    /// Scales the accumulated gradient by `factor` while keeping the cached
    /// summary in sync. Non-finite scaling factors reset the tape to a clean
    /// state to avoid propagating NaNs or infinities through downstream
    /// telemetry.
    pub fn scale_gradient(&mut self, factor: f32) {
        if !factor.is_finite() {
            self.reset();
            return;
        }
        if (factor - 1.0).abs() <= f32::EPSILON {
            return;
        }
        for idx in 0..self.gradient.len() {
            let old = self.gradient[idx];
            let candidate = old * factor;
            let new = self.topos.saturate(candidate);
            if old.to_bits() != new.to_bits() {
                self.gradient[idx] = new;
                self.record_transition(old, new);
            } else {
                self.gradient[idx] = new;
            }
        }
    }

    /// Scales the accumulated gradient through a tensor utility backend before
    /// applying the tape's topos saturation and summary accounting.
    pub fn scale_gradient_with_backend(
        &mut self,
        factor: f32,
        backend: TensorUtilBackend,
    ) -> PureResult<()> {
        if !factor.is_finite() {
            self.reset();
            return Ok(());
        }
        if (factor - 1.0).abs() <= f32::EPSILON {
            return Ok(());
        }
        let gradient = Tensor::from_vec(self.rows, self.cols, self.gradient.clone())?;
        let scaled = gradient
            .scale_with_backend(factor, backend)
            .map_err(|error| match error {
                TensorError::NonFiniteValue { value, .. } => TensorError::NonFiniteValue {
                    label: "hypergrad_scaled_gradient",
                    value,
                },
                other => other,
            })?;
        let mut next_gradient = self.gradient.clone();
        for (idx, &candidate) in scaled.data().iter().enumerate() {
            next_gradient[idx] =
                self.checked_saturated_gradient("hypergrad_scaled_gradient", candidate)?;
        }
        self.commit_gradient(next_gradient);
        Ok(())
    }

    /// Rescales the gradient so its root-mean-square matches `target_rms` and
    /// returns the factor that was applied. When the gradient is dormant the
    /// tape stays untouched and the method returns ``0.0`` to signal no-op
    /// scaling.
    pub fn rescale_rms(&mut self, target_rms: f32) -> f32 {
        if !target_rms.is_finite() {
            return 1.0;
        }
        if target_rms <= 0.0 {
            self.reset();
            return 0.0;
        }
        let summary = self.summary();
        let current_rms = summary.rms();
        if current_rms <= 1e-12 {
            return 0.0;
        }
        let factor = target_rms / current_rms;
        self.scale_gradient(factor);
        factor
    }

    /// Retunes the curvature and learning rate while rebuilding the guard topos.
    /// The accumulated gradient buffer is cleared to avoid mixing incompatible
    /// geometries across updates.
    pub fn retune(&mut self, curvature: f32, learning_rate: f32) -> PureResult<()> {
        if !curvature.is_finite() || curvature >= 0.0 {
            return Err(TensorError::NonHyperbolicCurvature { curvature });
        }
        if !learning_rate.is_finite() || learning_rate <= 0.0 {
            return Err(TensorError::NonPositiveLearningRate {
                rate: learning_rate,
            });
        }
        let topos = topos::OpenCartesianTopos::new(
            curvature,
            self.topos.tolerance(),
            self.topos.saturation(),
            self.topos.max_depth(),
            self.topos.max_volume(),
        )?;
        self.curvature = curvature;
        self.learning_rate = learning_rate;
        self.topos = topos;
        self.reset();
        self.reset_optimizer_state();
        Ok(())
    }

    fn assert_tensor_shape(&self, tensor: &Tensor) -> PureResult<()> {
        if tensor.shape() != (self.rows, self.cols) {
            return Err(TensorError::ShapeMismatch {
                left: tensor.shape(),
                right: (self.rows, self.cols),
            });
        }
        Ok(())
    }

    fn checked_saturated_gradient(&self, label: &'static str, candidate: f32) -> PureResult<f32> {
        if !candidate.is_finite() {
            return Err(TensorError::NonFiniteValue {
                label,
                value: candidate,
            });
        }
        Ok(self.topos.saturate(candidate))
    }

    fn commit_gradient(&mut self, next_gradient: Vec<f32>) {
        for (idx, new) in next_gradient.into_iter().enumerate() {
            let old = self.gradient[idx];
            self.gradient[idx] = new;
            if old.to_bits() != new.to_bits() {
                self.record_transition(old, new);
            }
        }
    }

    fn updated_weights_tensor(&self, weights: &Tensor, gradient: &[f32]) -> PureResult<Tensor> {
        let tolerance = self.topos.tolerance();
        let mut updated = weights.to_layout(Layout::RowMajor)?;
        for (value, grad) in updated.data_mut().iter_mut().zip(gradient.iter()) {
            let original = *value;
            let denom = 1.0 - self.curvature * original * original;
            let step = self.learning_rate / denom.abs().max(tolerance);
            if !step.is_finite() {
                return Err(TensorError::NonFiniteValue {
                    label: "hypergrad_step",
                    value: step,
                });
            }
            let delta = if !denom.is_finite() || step == 0. {
                let wide = 1. - f64::from(self.curvature) * f64::from(original).powi(2);
                (f64::from(self.learning_rate) * f64::from(*grad) / wide.max(f64::from(tolerance)))
                    as f32
            } else {
                step * *grad
            };
            if !delta.is_finite() {
                return Err(TensorError::NonFiniteValue {
                    label: "hypergrad_delta",
                    value: delta,
                });
            }
            let next = original - delta;
            if !next.is_finite() {
                return Err(TensorError::NonFiniteValue {
                    label: "hypergrad_update",
                    value: next,
                });
            }
            *value = self.topos.saturate(next);
        }
        Ok(updated)
    }

    /// Clears the accumulated gradient back to zero.
    pub fn reset(&mut self) {
        for idx in 0..self.gradient.len() {
            let old = self.gradient[idx];
            let new = 0.0f32;
            self.gradient[idx] = new;
            if old.to_bits() != new.to_bits() {
                self.record_transition(old, new);
            }
        }
    }

    /// Accumulates a Euclidean tensor inside the hyperbolic tape using
    /// the standard conformal factor for the Poincaré ball.
    pub fn accumulate_wave(&mut self, tensor: &Tensor) -> PureResult<()> {
        self.accumulate_wave_with_backend(tensor, TensorUtilBackend::Auto)
    }

    /// Accumulates a Euclidean tensor using an explicit tensor utility backend
    /// for the conformal update while keeping CPU-side guards and summaries.
    pub fn accumulate_wave_with_backend(
        &mut self,
        tensor: &Tensor,
        backend: TensorUtilBackend,
    ) -> PureResult<()> {
        self.assert_tensor_shape(tensor)?;
        self.topos.guard_tensor("hypergrad_wave", tensor)?;
        let tolerance = self.topos.tolerance();
        // The tape has one canonical row-major gradient, regardless of the
        // physical layout of each contributing activation.
        let ordered = tensor.to_layout(Layout::RowMajor)?;
        let values = ordered.data();
        let repaired_gradient_values = self
            .gradient
            .iter()
            .filter(|value| !value.is_finite())
            .count();
        #[cfg(not(feature = "wgpu_dense"))]
        if matches!(backend, TensorUtilBackend::GpuWgpu) && !values.is_empty() && strict_gpu_path()
        {
            return Err(strict_gpu_fallback_error(
                "wgpu",
                "hypergrad_accumulate_wave",
                "WGPU backend not available in this build".into(),
            ));
        }
        #[cfg(feature = "wgpu_dense")]
        let mut wgpu_failure: Option<String> = None;

        #[cfg(feature = "wgpu_dense")]
        {
            // Let the dispatch return its initialization error: skipping
            // unavailable adapters here would bypass the strict policy.
            if matches!(backend, TensorUtilBackend::GpuWgpu) && !values.is_empty() {
                let repaired_gradient = (repaired_gradient_values > 0).then(|| {
                    self.gradient
                        .iter()
                        .map(|value| if value.is_finite() { *value } else { 0.0 })
                        .collect::<Vec<_>>()
                });
                let gradient = repaired_gradient.as_deref().unwrap_or(&self.gradient);
                match wgpu_dense::hypergrad_accumulate_wave(
                    gradient,
                    values,
                    self.rows,
                    self.cols,
                    self.curvature,
                    tolerance,
                    self.topos.saturation(),
                    self.topos.porosity(),
                ) {
                    Ok(next_gradient) => {
                        for &candidate in &next_gradient {
                            if !candidate.is_finite() {
                                return Err(TensorError::NonFiniteValue {
                                    label: "hypergrad_accumulate_wave",
                                    value: candidate,
                                });
                            }
                        }
                        self.commit_gradient(next_gradient);
                        crate::emit_tensor_op(
                            "hypergrad_accumulate_wave",
                            &[tensor.rows, tensor.cols],
                            &[self.rows, self.cols],
                        );
                        emit_basic_tensor_op_meta(
                            "hypergrad_accumulate_wave",
                            tensor.rows,
                            tensor.cols,
                            self.rows,
                            self.cols,
                            tensor.layout,
                            "wgpu_dense",
                            backend.label(),
                            "hypergrad.wgpu_accumulate_wave",
                            "gradient_tape_accumulate",
                            |data| {
                                data.insert(
                                    "curvature".to_string(),
                                    serde_json::json!(self.curvature),
                                );
                                data.insert(
                                    "learning_rate".to_string(),
                                    serde_json::json!(self.learning_rate),
                                );
                                data.insert("tolerance".to_string(), serde_json::json!(tolerance));
                                data.insert(
                                    "saturation".to_string(),
                                    serde_json::json!(self.topos.saturation()),
                                );
                                data.insert(
                                    "porosity".to_string(),
                                    serde_json::json!(self.topos.porosity()),
                                );
                                data.insert(
                                    "input_non_finite_values".to_string(),
                                    serde_json::json!(values
                                        .iter()
                                        .filter(|value| !value.is_finite())
                                        .count()),
                                );
                                data.insert(
                                    "gradient_non_finite_values_repaired".to_string(),
                                    serde_json::json!(repaired_gradient_values),
                                );
                                insert_gradient_summary_meta(data, "gradient", self.summary());
                            },
                        );
                        return Ok(());
                    }
                    Err(message) if strict_gpu_path() => {
                        return Err(strict_gpu_fallback_error(
                            "wgpu",
                            "hypergrad_accumulate_wave",
                            message,
                        ));
                    }
                    Err(message) => {
                        wgpu_failure = Some(message);
                    }
                }
            }
        }

        let mut next_gradient = self.gradient.clone();
        for (idx, &value) in values.iter().enumerate() {
            let denom = 1.0 - self.curvature * value * value;
            let update = if denom.is_finite() {
                value / denom.abs().max(tolerance)
            } else {
                // A finite input can overflow its square but still yield
                // a representable derivative, e.g. x=2^64 at curvature -1.
                let x = f64::from(value);
                (x / (1. - f64::from(self.curvature) * x * x).max(f64::from(tolerance))) as f32
            };
            let old = if self.gradient[idx].is_finite() {
                self.gradient[idx]
            } else {
                0.0
            };
            let candidate = old + update;
            next_gradient[idx] =
                self.checked_saturated_gradient("hypergrad_accumulate_wave", candidate)?;
        }
        self.commit_gradient(next_gradient);
        crate::emit_tensor_op(
            "hypergrad_accumulate_wave",
            &[tensor.rows, tensor.cols],
            &[self.rows, self.cols],
        );
        emit_basic_tensor_op_meta(
            "hypergrad_accumulate_wave",
            tensor.rows,
            tensor.cols,
            self.rows,
            self.cols,
            tensor.layout,
            "cpu",
            backend.label(),
            "scalar",
            "gradient_tape_accumulate",
            |data| {
                data.insert("curvature".to_string(), serde_json::json!(self.curvature));
                data.insert(
                    "learning_rate".to_string(),
                    serde_json::json!(self.learning_rate),
                );
                data.insert("tolerance".to_string(), serde_json::json!(tolerance));
                data.insert(
                    "saturation".to_string(),
                    serde_json::json!(self.topos.saturation()),
                );
                data.insert(
                    "input_non_finite_values".to_string(),
                    serde_json::json!(values.iter().filter(|value| !value.is_finite()).count()),
                );
                data.insert(
                    "gradient_non_finite_values_repaired".to_string(),
                    serde_json::json!(repaired_gradient_values),
                );
                #[cfg(feature = "wgpu_dense")]
                if let Some(message) = wgpu_failure.as_deref() {
                    data.insert(
                        "fallback".to_string(),
                        wgpu_runtime_fallback_meta(
                            "cpu",
                            WGPU_RUNTIME_FALLBACK_REASON,
                            Some(message),
                        ),
                    );
                }
                insert_gradient_summary_meta(data, "gradient", self.summary());
            },
        );
        Ok(())
    }

    /// Accumulates a complex wave by unfolding it into real and imaginary lanes.
    pub fn accumulate_complex_wave(&mut self, wave: &ComplexTensor) -> PureResult<()> {
        let tensor = wave.to_tensor()?;
        self.accumulate_wave(&tensor)
    }

    /// Absorbs text directly by encoding it into Z-space using the provided encoder.
    pub fn absorb_text(&mut self, encoder: &LanguageWaveEncoder, text: &str) -> PureResult<()> {
        if (encoder.curvature() - self.curvature).abs() > 1e-6 {
            return Err(TensorError::CurvatureMismatch {
                expected: self.curvature,
                got: encoder.curvature(),
            });
        }
        self.topos.ensure_loop_free(text.chars().count())?;
        let tensor = encoder.encode_z_space(text)?;
        self.accumulate_wave(&tensor)
    }

    /// Integrates a prediction/target pair to build a hyperbolic residual.
    pub fn accumulate_pair(&mut self, prediction: &Tensor, target: &Tensor) -> PureResult<()> {
        self.assert_tensor_shape(prediction)?;
        if prediction.shape() != target.shape() {
            return Err(TensorError::ShapeMismatch {
                left: prediction.shape(),
                right: target.shape(),
            });
        }
        self.topos
            .guard_tensor("hypergrad_prediction", prediction)?;
        self.topos.guard_tensor("hypergrad_target", target)?;
        let ordered_prediction = prediction.to_layout(Layout::RowMajor)?;
        let ordered_target = target.to_layout(Layout::RowMajor)?;
        let prediction_data = ordered_prediction.data();
        let target_data = ordered_target.data();
        let mut next_gradient = self.gradient.clone();
        for idx in 0..self.gradient.len() {
            let delta = prediction_data[idx] - target_data[idx];
            let old = self.gradient[idx];
            let candidate = old + delta;
            next_gradient[idx] =
                self.checked_saturated_gradient("hypergrad_accumulate_pair", candidate)?;
        }
        self.commit_gradient(next_gradient);
        crate::emit_tensor_op(
            "hypergrad_accumulate_pair",
            &[prediction.rows, prediction.cols, target.rows, target.cols],
            &[self.rows, self.cols],
        );
        emit_cpu_tensor_op_meta(
            "hypergrad_accumulate_pair",
            prediction.rows,
            prediction.cols,
            self.rows,
            self.cols,
            prediction.layout,
            "gradient_tape_accumulate",
            |data| {
                data.insert("curvature".to_string(), serde_json::json!(self.curvature));
                data.insert(
                    "learning_rate".to_string(),
                    serde_json::json!(self.learning_rate),
                );
                data.insert("rhs_rows".to_string(), serde_json::json!(target.rows));
                data.insert("rhs_cols".to_string(), serde_json::json!(target.cols));
                data.insert(
                    "rhs_layout".to_string(),
                    serde_json::json!(target.layout.as_str()),
                );
                data.insert(
                    "prediction_non_finite_values".to_string(),
                    serde_json::json!(prediction_data
                        .iter()
                        .filter(|value| !value.is_finite())
                        .count()),
                );
                data.insert(
                    "target_non_finite_values".to_string(),
                    serde_json::json!(target_data
                        .iter()
                        .filter(|value| !value.is_finite())
                        .count()),
                );
                insert_gradient_summary_meta(data, "gradient", self.summary());
            },
        );
        Ok(())
    }

    /// Applies the accumulated gradient with the legacy radial transform.
    /// This does not guarantee open-ball membership at every curvature.
    /// Use [`Self::apply_projected`] for strict clipping. A successful step
    /// clears the gradient buffer.
    pub fn apply(&mut self, weights: &mut Tensor) -> PureResult<()> {
        self.apply_with_backend(weights, TensorUtilBackend::Auto)
    }

    /// Applies the accumulated gradient using an explicit tensor utility backend
    /// for the final legacy radial transform.
    pub fn apply_with_backend(
        &mut self,
        weights: &mut Tensor,
        backend: TensorUtilBackend,
    ) -> PureResult<()> {
        let prepared = self.prepare_apply_with_backend(weights, backend)?;
        self.emit_prepared_update(weights, backend, &prepared);
        self.commit_prepared_update(prepared.update, weights);
        Ok(())
    }

    fn prepare_apply_with_backend(
        &self,
        weights: &Tensor,
        backend: TensorUtilBackend,
    ) -> PureResult<PreparedHypergradUpdate> {
        self.prepare_hypergrad(weights, HypergradProjection::Radial(backend))
    }

    /// CPU-only alternative for row-major weights already in chart coordinates.
    /// Keep the usual gradient, momentum and topos stages. Replace only the
    /// final radial map with an interior-preserving open-ball repair.
    /// The choice is per call, not stored in a checkpoint or inherited by
    /// Amegagrad or ModuleTrainer. Failure commits neither tape nor weights.
    pub fn apply_projected(&mut self, weights: &mut Tensor) -> PureResult<()> {
        if self.curvature.to_bits() != self.topos.curvature().to_bits() {
            return Err(TensorError::CurvatureMismatch {
                expected: self.curvature,
                got: self.topos.curvature(),
            });
        }
        if weights.layout() != Layout::RowMajor {
            return Err(TensorError::UnsupportedLayout {
                label: "projected Hypergrad needs row-major weights",
            });
        }
        let prepared = self.prepare_hypergrad(weights, HypergradProjection::OpenBall)?;
        self.emit_prepared_update(weights, TensorUtilBackend::Cpu, &prepared);
        self.commit_prepared_update(prepared.update, weights);
        Ok(())
    }

    fn prepare_hypergrad(
        &self,
        weights: &Tensor,
        projection: HypergradProjection,
    ) -> PureResult<PreparedHypergradUpdate> {
        self.assert_tensor_shape(weights)?;
        self.topos.guard_tensor("hypergrad_weights", weights)?;
        let gradient_step = if self.optimizer_state_control.is_neutral() {
            None
        } else {
            Some(
                self.optimizer_state_control
                    .gradient_step(&self.gradient, &self.optimizer_momentum)?,
            )
        };
        let applied_gradient = gradient_step
            .as_ref()
            .map(ToposOptimizerGradientStep::applied_gradient)
            .unwrap_or(&self.gradient);
        let updated_weights = self.updated_weights_tensor(weights, applied_gradient)?;
        let raw_momentum = GradientSummary::from_slice(&self.optimizer_momentum);
        let next_momentum_summary = gradient_step.as_ref().map_or(raw_momentum, |step| {
            GradientSummary::from_slice(step.next_momentum())
        });
        let raw_gradient_rms = gradient_step
            .as_ref()
            .map(ToposOptimizerGradientStep::raw_gradient_rms)
            .unwrap_or_else(|| self.summary().rms());
        let gradient_bias_amplitude = gradient_step
            .as_ref()
            .map(ToposOptimizerGradientStep::gradient_bias_amplitude)
            .unwrap_or(0.0);
        let biased_gradient_rms = gradient_step
            .as_ref()
            .map(ToposOptimizerGradientStep::biased_gradient_rms)
            .unwrap_or(raw_gradient_rms as f64);
        let gradient_clip_threshold = gradient_step
            .as_ref()
            .and_then(ToposOptimizerGradientStep::gradient_clip_threshold);
        let gradient_clipped_values = gradient_step
            .as_ref()
            .map(ToposOptimizerGradientStep::clipped_values)
            .unwrap_or(0);
        let optimizer_gradient = GradientSummary::from_slice(applied_gradient);
        let projected = match projection {
            HypergradProjection::Radial(backend) => {
                updated_weights.project_to_poincare_with_backend(self.curvature, backend)?
            }
            HypergradProjection::OpenBall => updated_weights.clip_to_poincare(self.curvature)?,
        };
        self.topos
            .guard_tensor("hypergrad_weights_post_projection", &projected)?;
        let next_momentum = gradient_step.map(ToposOptimizerGradientStep::into_next_momentum);
        Ok(PreparedHypergradUpdate {
            projection,
            update: PreparedAmegaUpdate {
                weights: projected,
                next_momentum,
            },
            optimizer_gradient,
            momentum_before: raw_momentum,
            momentum_after: next_momentum_summary,
            raw_gradient_rms,
            gradient_bias_amplitude,
            biased_gradient_rms,
            gradient_clip_threshold,
            gradient_clipped_values,
        })
    }

    fn emit_prepared_update(
        &self,
        weights: &Tensor,
        backend: TensorUtilBackend,
        prepared: &PreparedHypergradUpdate,
    ) {
        crate::emit_tensor_op(
            "hypergrad_apply_update",
            &[weights.rows, weights.cols, self.rows, self.cols],
            &[weights.rows, weights.cols],
        );
        emit_cpu_tensor_op_meta(
            "hypergrad_apply_update",
            weights.rows,
            weights.cols,
            weights.rows,
            weights.cols,
            weights.layout,
            "gradient_tape_update",
            |data| {
                data.insert("curvature".to_string(), serde_json::json!(self.curvature));
                data.insert(
                    "learning_rate".to_string(),
                    serde_json::json!(self.learning_rate),
                );
                data.insert(
                    "projection_requested_backend".to_string(),
                    serde_json::json!(backend.label()),
                );
                data.insert(
                    "projection_rule".to_string(),
                    serde_json::json!(match prepared.projection {
                        HypergradProjection::Radial(_) => "legacy_radial_tanh",
                        HypergradProjection::OpenBall => "clip_open_ball",
                    }),
                );
                data.insert(
                    "topos_gradient_bias_rule".to_string(),
                    serde_json::json!(self.optimizer_state_control.gradient_bias_rule()),
                );
                data.insert(
                    "topos_gradient_bias_scale".to_string(),
                    serde_json::json!(self.optimizer_state_control.gradient_bias_scale()),
                );
                data.insert(
                    "topos_gradient_bias_amplitude".to_string(),
                    serde_json::json!(prepared.gradient_bias_amplitude),
                );
                data.insert(
                    "topos_raw_gradient_rms".to_string(),
                    serde_json::json!(prepared.raw_gradient_rms),
                );
                data.insert(
                    "topos_biased_gradient_rms".to_string(),
                    serde_json::json!(prepared.biased_gradient_rms),
                );
                data.insert(
                    "topos_gradient_clip_rule".to_string(),
                    serde_json::json!(self.optimizer_state_control.gradient_clip_rule()),
                );
                data.insert(
                    "topos_gradient_clip_normalization".to_string(),
                    serde_json::json!(self.optimizer_state_control.gradient_clip_normalization()),
                );
                data.insert(
                    "topos_gradient_clip_scale".to_string(),
                    serde_json::json!(self.optimizer_state_control.gradient_clip_scale()),
                );
                data.insert(
                    "topos_gradient_clip_threshold".to_string(),
                    serde_json::json!(prepared.gradient_clip_threshold),
                );
                data.insert(
                    "topos_gradient_clipped_values".to_string(),
                    serde_json::json!(prepared.gradient_clipped_values),
                );
                data.insert(
                    "topos_momentum_rule".to_string(),
                    serde_json::json!(self.optimizer_state_control.momentum_rule()),
                );
                data.insert(
                    "topos_momentum_damping".to_string(),
                    serde_json::json!(self.optimizer_state_control.momentum_damping()),
                );
                data.insert(
                    "weight_non_finite_values".to_string(),
                    serde_json::json!(weights
                        .data()
                        .iter()
                        .filter(|value| !value.is_finite())
                        .count()),
                );
                insert_gradient_summary_meta(data, "gradient", self.summary());
                insert_gradient_summary_meta(
                    data,
                    "optimizer_gradient",
                    prepared.optimizer_gradient,
                );
                insert_gradient_summary_meta(
                    data,
                    "optimizer_momentum_before",
                    prepared.momentum_before,
                );
                insert_gradient_summary_meta(
                    data,
                    "optimizer_momentum_after",
                    prepared.momentum_after,
                );
            },
        );
    }

    fn commit_prepared_update(&mut self, prepared: PreparedAmegaUpdate, weights: &mut Tensor) {
        *weights = prepared.weights;
        if let Some(next_momentum) = prepared.next_momentum {
            self.optimizer_momentum = next_momentum;
        }
        self.reset();
    }

    /// Integrates the barycenter intermediate curve so the tape converges towards
    /// the Z-space minimiser through a loss-monotone path.
    pub fn accumulate_barycenter_path(
        &mut self,
        intermediates: &[BarycenterIntermediate],
    ) -> PureResult<()> {
        if intermediates.is_empty() {
            return Err(TensorError::EmptyInput("barycenter_intermediates"));
        }
        for stage in intermediates {
            self.assert_tensor_shape(&stage.density)?;
        }
        let mut stages = intermediates.iter();
        let first = stages
            .next()
            .ok_or(TensorError::EmptyInput("barycenter_intermediates"))?;
        self.accumulate_wave(&first.density)?;
        let mut previous = &first.density;
        for stage in stages {
            self.accumulate_pair(&stage.density, previous)?;
            previous = &stage.density;
        }
        Ok(())
    }
}

impl AmegaRealgrad {
    /// Create a new Euclidean gradient tape with the provided step size.
    pub fn new(learning_rate: f32, rows: usize, cols: usize) -> PureResult<Self> {
        if rows == 0 || cols == 0 {
            return Err(TensorError::InvalidDimensions { rows, cols });
        }
        if learning_rate <= 0.0 || !learning_rate.is_finite() {
            return Err(TensorError::NonPositiveLearningRate {
                rate: learning_rate,
            });
        }
        Ok(Self {
            learning_rate,
            rows,
            cols,
            gradient: vec![0.0; rows * cols],
            optimizer_state_control: ToposOptimizerStateControl::neutral(),
            optimizer_momentum: Vec::new(),
        })
    }

    /// Captures the complete tape state for a lossless optimizer checkpoint.
    pub fn checkpoint(&self) -> AmegaRealgradCheckpoint {
        AmegaRealgradCheckpoint {
            learning_rate: self.learning_rate,
            rows: self.rows,
            cols: self.cols,
            gradient: self.gradient.clone(),
            optimizer_state: self.optimizer_state_control.into(),
            optimizer_momentum: self.optimizer_momentum.clone(),
        }
    }

    /// Reconstructs a tape after validating every transported value.
    pub fn from_checkpoint(checkpoint: AmegaRealgradCheckpoint) -> PureResult<Self> {
        validate_amega_checkpoint_shape(
            "realgrad_checkpoint",
            checkpoint.rows,
            checkpoint.cols,
            &checkpoint.gradient,
            &checkpoint.optimizer_momentum,
        )?;
        if checkpoint.learning_rate <= 0.0 || !checkpoint.learning_rate.is_finite() {
            return Err(TensorError::NonPositiveLearningRate {
                rate: checkpoint.learning_rate,
            });
        }
        let optimizer_state_control = checkpoint.optimizer_state.into_control()?;
        Ok(Self {
            learning_rate: checkpoint.learning_rate,
            rows: checkpoint.rows,
            cols: checkpoint.cols,
            gradient: checkpoint.gradient,
            optimizer_state_control,
            optimizer_momentum: checkpoint.optimizer_momentum,
        })
    }

    /// Returns the learning rate applied during [`Self::apply`].
    pub fn learning_rate(&self) -> f32 {
        self.learning_rate
    }

    /// Adjust the learning rate used for subsequent updates.
    pub fn scale_learning_rate(&mut self, factor: f32) {
        if factor.is_finite() && factor > 0.0 {
            let next = self.learning_rate * factor;
            if next.is_finite() && next > 0.0 {
                self.learning_rate = next;
            }
        }
    }

    /// Dimensions of the gradient buffer.
    pub fn shape(&self) -> (usize, usize) {
        (self.rows, self.cols)
    }

    /// Read-only view into the accumulated gradient.
    pub fn gradient(&self) -> &[f32] {
        &self.gradient
    }

    /// Returns the Rust-owned Topos gradient-state control configured on this tape.
    pub fn optimizer_state_control(&self) -> ToposOptimizerStateControl {
        self.optimizer_state_control
    }

    /// Returns the persistent momentum state used by controlled updates.
    pub fn optimizer_momentum(&self) -> &[f32] {
        &self.optimizer_momentum
    }

    /// Configures a validated Topos gradient-state contract without mutating its history.
    pub fn configure_optimizer_state(&mut self, control: ToposOptimizerStateControl) {
        if !control.is_neutral() && self.optimizer_momentum.len() != self.gradient.len() {
            self.optimizer_momentum = vec![0.0; self.gradient.len()];
        }
        self.optimizer_state_control = control;
    }

    /// Restores stateless gradient semantics while retaining history for explicit inspection.
    pub fn disable_optimizer_state_control(&mut self) {
        self.optimizer_state_control = ToposOptimizerStateControl::neutral();
    }

    /// Clears momentum without discarding an accumulated raw gradient.
    pub fn reset_optimizer_state(&mut self) {
        self.optimizer_momentum.fill(0.0);
    }

    /// Mutable access to the gradient buffer.
    pub fn gradient_mut(&mut self) -> &mut [f32] {
        &mut self.gradient
    }

    /// Scale the accumulated gradient through a tensor utility backend.
    pub fn scale_gradient_with_backend(
        &mut self,
        factor: f32,
        backend: TensorUtilBackend,
    ) -> PureResult<()> {
        if !factor.is_finite() {
            return Ok(());
        }
        if (factor - 1.0).abs() <= f32::EPSILON {
            return Ok(());
        }
        for value in self.gradient.iter().copied() {
            let scaled = value * factor;
            if !scaled.is_finite() {
                return Err(TensorError::NonFiniteValue {
                    label: "realgrad_scaled_gradient",
                    value: scaled,
                });
            }
        }
        let gradient = Tensor::from_vec(self.rows, self.cols, self.gradient.clone())?;
        let scaled = gradient.scale_with_backend(factor, backend)?;
        self.gradient.clear();
        self.gradient.extend_from_slice(scaled.data());
        Ok(())
    }

    /// Summarise the accumulated gradient using basic norm statistics.
    pub fn summary(&self) -> GradientSummary {
        GradientSummary::from_slice(&self.gradient)
    }

    fn assert_tensor_shape(&self, tensor: &Tensor) -> PureResult<()> {
        if tensor.shape() != (self.rows, self.cols) {
            return Err(TensorError::ShapeMismatch {
                left: tensor.shape(),
                right: (self.rows, self.cols),
            });
        }
        Ok(())
    }

    fn validate_update(&self, weights: &Tensor, gradient: &[f32]) -> PureResult<()> {
        for (&weight, &grad) in weights.data().iter().zip(gradient.iter()) {
            let delta = self.learning_rate * grad;
            if !delta.is_finite() {
                return Err(TensorError::NonFiniteValue {
                    label: "realgrad_delta",
                    value: delta,
                });
            }
            let next = weight - delta;
            if !next.is_finite() {
                return Err(TensorError::NonFiniteValue {
                    label: "realgrad_update",
                    value: next,
                });
            }
        }
        Ok(())
    }

    /// Reset the accumulated gradient to zero.
    pub fn reset(&mut self) {
        self.gradient.fill(0.0);
    }

    /// Accumulate an Euclidean tensor into the tape.
    pub fn accumulate_wave(&mut self, tensor: &Tensor) -> PureResult<()> {
        self.assert_tensor_shape(tensor)?;
        let ordered = tensor.to_layout(Layout::RowMajor)?;
        for (grad, value) in self.gradient.iter_mut().zip(ordered.data()) {
            *grad += *value;
        }
        crate::emit_tensor_op(
            "realgrad_accumulate_wave",
            &[tensor.rows, tensor.cols],
            &[self.rows, self.cols],
        );
        emit_cpu_tensor_op_meta(
            "realgrad_accumulate_wave",
            tensor.rows,
            tensor.cols,
            self.rows,
            self.cols,
            tensor.layout,
            "gradient_tape_accumulate",
            |data| {
                data.insert(
                    "learning_rate".to_string(),
                    serde_json::json!(self.learning_rate),
                );
                data.insert(
                    "input_non_finite_values".to_string(),
                    serde_json::json!(tensor
                        .data()
                        .iter()
                        .filter(|value| !value.is_finite())
                        .count()),
                );
                insert_gradient_summary_meta(data, "gradient", self.summary());
            },
        );
        Ok(())
    }

    /// Accumulate a complex wave by flattening it into real/imag lanes.
    pub fn accumulate_complex_wave(&mut self, wave: &ComplexTensor) -> PureResult<()> {
        let tensor = wave.to_tensor()?;
        self.accumulate_wave(&tensor)
    }

    /// Encode text into Z-space and accumulate the resulting tensor.
    pub fn absorb_text(&mut self, encoder: &LanguageWaveEncoder, text: &str) -> PureResult<()> {
        let tensor = encoder.encode_z_space(text)?;
        self.accumulate_wave(&tensor)
    }

    /// Integrate a prediction/target pair as a residual update.
    pub fn accumulate_pair(&mut self, prediction: &Tensor, target: &Tensor) -> PureResult<()> {
        self.assert_tensor_shape(prediction)?;
        if prediction.shape() != target.shape() {
            return Err(TensorError::ShapeMismatch {
                left: prediction.shape(),
                right: target.shape(),
            });
        }
        let ordered_prediction = prediction.to_layout(Layout::RowMajor)?;
        let ordered_target = target.to_layout(Layout::RowMajor)?;
        for ((grad, pred), tgt) in self
            .gradient
            .iter_mut()
            .zip(ordered_prediction.data())
            .zip(ordered_target.data())
        {
            *grad += pred - tgt;
        }
        crate::emit_tensor_op(
            "realgrad_accumulate_pair",
            &[prediction.rows, prediction.cols, target.rows, target.cols],
            &[self.rows, self.cols],
        );
        emit_cpu_tensor_op_meta(
            "realgrad_accumulate_pair",
            prediction.rows,
            prediction.cols,
            self.rows,
            self.cols,
            prediction.layout,
            "gradient_tape_accumulate",
            |data| {
                data.insert(
                    "learning_rate".to_string(),
                    serde_json::json!(self.learning_rate),
                );
                data.insert("rhs_rows".to_string(), serde_json::json!(target.rows));
                data.insert("rhs_cols".to_string(), serde_json::json!(target.cols));
                data.insert(
                    "rhs_layout".to_string(),
                    serde_json::json!(target.layout.as_str()),
                );
                data.insert(
                    "prediction_non_finite_values".to_string(),
                    serde_json::json!(prediction
                        .data()
                        .iter()
                        .filter(|value| !value.is_finite())
                        .count()),
                );
                data.insert(
                    "target_non_finite_values".to_string(),
                    serde_json::json!(target
                        .data()
                        .iter()
                        .filter(|value| !value.is_finite())
                        .count()),
                );
                insert_gradient_summary_meta(data, "gradient", self.summary());
            },
        );
        Ok(())
    }

    /// Apply the accumulated gradient to the provided weights and clear it.
    pub fn apply(&mut self, weights: &mut Tensor) -> PureResult<()> {
        self.apply_with_backend(weights, TensorUtilBackend::Auto)
    }

    /// Apply the accumulated gradient using an explicit tensor utility backend.
    pub fn apply_with_backend(
        &mut self,
        weights: &mut Tensor,
        backend: TensorUtilBackend,
    ) -> PureResult<()> {
        let prepared = self.prepare_apply_with_backend(weights, backend)?;
        self.commit_prepared_update(prepared, weights);
        Ok(())
    }

    fn prepare_apply_with_backend(
        &self,
        weights: &Tensor,
        backend: TensorUtilBackend,
    ) -> PureResult<PreparedAmegaUpdate> {
        self.assert_tensor_shape(weights)?;
        let gradient_step = if self.optimizer_state_control.is_neutral() {
            None
        } else {
            Some(
                self.optimizer_state_control
                    .gradient_step(&self.gradient, &self.optimizer_momentum)?,
            )
        };
        let applied_gradient = gradient_step
            .as_ref()
            .map(ToposOptimizerGradientStep::applied_gradient)
            .unwrap_or(&self.gradient);
        let mut updated_weights = weights.to_layout(Layout::RowMajor)?;
        self.validate_update(&updated_weights, applied_gradient)?;
        let gradient = Tensor::from_vec(self.rows, self.cols, applied_gradient.to_vec())?;
        updated_weights.add_scaled_with_backend(&gradient, -self.learning_rate, backend)?;
        let next_momentum = gradient_step.map(ToposOptimizerGradientStep::into_next_momentum);
        Ok(PreparedAmegaUpdate {
            weights: updated_weights,
            next_momentum,
        })
    }

    fn commit_prepared_update(&mut self, prepared: PreparedAmegaUpdate, weights: &mut Tensor) {
        *weights = prepared.weights;
        if let Some(next_momentum) = prepared.next_momentum {
            self.optimizer_momentum = next_momentum;
        }
        self.reset();
    }
}

/// Configures both Amega tapes through one atomic optimizer boundary.
///
/// Validation and any required momentum allocation complete before rates or
/// controls are mutated, so callers never observe a partially configured pair.
pub fn configure_amegagrad_optimizer(
    hyper: &mut AmegaHypergrad,
    real: &mut AmegaRealgrad,
    hyper_learning_rate: f32,
    real_learning_rate: f32,
    optimizer_state_control: ToposOptimizerStateControl,
) -> PureResult<()> {
    if hyper.shape() != real.shape() {
        return Err(TensorError::ShapeMismatch {
            left: hyper.shape(),
            right: real.shape(),
        });
    }
    if hyper_learning_rate <= 0.0 || !hyper_learning_rate.is_finite() {
        return Err(TensorError::NonPositiveLearningRate {
            rate: hyper_learning_rate,
        });
    }
    if real_learning_rate <= 0.0 || !real_learning_rate.is_finite() {
        return Err(TensorError::NonPositiveLearningRate {
            rate: real_learning_rate,
        });
    }

    let hyper_momentum = (!optimizer_state_control.is_neutral()
        && hyper.optimizer_momentum.len() != hyper.gradient.len())
    .then(|| vec![0.0; hyper.gradient.len()]);
    let real_momentum = (!optimizer_state_control.is_neutral()
        && real.optimizer_momentum.len() != real.gradient.len())
    .then(|| vec![0.0; real.gradient.len()]);

    hyper.learning_rate = hyper_learning_rate;
    real.learning_rate = real_learning_rate;
    hyper.optimizer_state_control = optimizer_state_control;
    real.optimizer_state_control = optimizer_state_control;
    if let Some(momentum) = hyper_momentum {
        hyper.optimizer_momentum = momentum;
    }
    if let Some(momentum) = real_momentum {
        real.optimizer_momentum = momentum;
    }
    Ok(())
}

/// Applies one authoritative Topos optimizer application to both Amega tapes.
pub fn configure_amegagrad_optimizer_application(
    hyper: &mut AmegaHypergrad,
    real: &mut AmegaRealgrad,
    application: &ToposOptimizerApplicationPayload,
) -> PureResult<()> {
    configure_amegagrad_optimizer(
        hyper,
        real,
        application.hyper_learning_rate,
        application.real_learning_rate,
        application.optimizer_state_control(),
    )
}

/// Applies hyperbolic and Euclidean Amega tapes as one atomic optimizer step.
///
/// Both candidate updates are validated before any state is committed. A
/// failure in either tape therefore leaves weights, accumulated gradients, and
/// momentum intact without cloning either tape.
pub fn apply_amegagrad_step(
    hyper: &mut AmegaHypergrad,
    real: &mut AmegaRealgrad,
    weights: &mut Tensor,
) -> PureResult<()> {
    apply_amegagrad_step_with_backend(hyper, real, weights, TensorUtilBackend::Auto)
}

/// Same atomic step with the caller's tensor utility policy for both tapes.
pub fn apply_amegagrad_step_with_backend(
    hyper: &mut AmegaHypergrad,
    real: &mut AmegaRealgrad,
    weights: &mut Tensor,
    backend: TensorUtilBackend,
) -> PureResult<()> {
    let hyper_update = hyper.prepare_apply_with_backend(weights, backend)?;
    let real_update = real.prepare_apply_with_backend(&hyper_update.update.weights, backend)?;

    hyper.emit_prepared_update(weights, backend, &hyper_update);
    hyper.commit_prepared_update(hyper_update.update, weights);
    real.commit_prepared_update(real_update, weights);
    Ok(())
}

const PARALLEL_GEMM_THRESHOLD: usize = 32 * 32 * 32;
const MATMUL_BLOCK_INNER: usize = 64;
const MATMUL_BLOCK_COLS: usize = 128;
const PACKED_MATMUL_COL_BLOCK: usize = 4;

#[inline]
fn should_parallelize(rows: usize, inner: usize, cols: usize) -> bool {
    if current_num_threads() <= 1 {
        return false;
    }
    rows.saturating_mul(inner).saturating_mul(cols) >= PARALLEL_GEMM_THRESHOLD
}

#[inline]
fn fused_axpy(dst: &mut [f32], rhs: &[f32], scale: f32) {
    if scale == 0.0 {
        return;
    }
    debug_assert_eq!(dst.len(), rhs.len());
    let len = dst.len();
    let chunk_len = len - (len % 4);
    let (dst_head, dst_tail) = dst.split_at_mut(chunk_len);
    let (rhs_head, rhs_tail) = rhs.split_at(chunk_len);

    let (dst_chunks, dst_remainder) = dst_head.as_chunks_mut::<4>();
    let (rhs_chunks, rhs_remainder) = rhs_head.as_chunks::<4>();
    debug_assert!(dst_remainder.is_empty());
    debug_assert!(rhs_remainder.is_empty());
    for (dst_chunk, rhs_chunk) in dst_chunks.iter_mut().zip(rhs_chunks) {
        dst_chunk[0] += scale * rhs_chunk[0];
        dst_chunk[1] += scale * rhs_chunk[1];
        dst_chunk[2] += scale * rhs_chunk[2];
        dst_chunk[3] += scale * rhs_chunk[3];
    }

    for (dst_value, &rhs_value) in dst_tail.iter_mut().zip(rhs_tail.iter()) {
        *dst_value += scale * rhs_value;
    }
}

#[inline]
fn matmul_row(dst_row: &mut [f32], lhs_row: &[f32], rhs: &[f32], inner: usize, cols: usize) {
    dst_row.fill(0.0);
    let col_block = MATMUL_BLOCK_COLS.max(1);
    let inner_block = MATMUL_BLOCK_INNER.max(1);
    let mut col_start = 0;
    while col_start < cols {
        let col_end = (col_start + col_block).min(cols);
        let dst_block = &mut dst_row[col_start..col_end];
        let mut k_start = 0;
        while k_start < inner {
            let k_end = (k_start + inner_block).min(inner);
            for k in k_start..k_end {
                let scale = lhs_row[k];
                if scale == 0.0 {
                    continue;
                }
                let rhs_slice = &rhs[k * cols + col_start..k * cols + col_end];
                fused_axpy(dst_block, rhs_slice, scale);
            }
            k_start = k_end;
        }
        col_start = col_end;
    }
}

#[inline]
fn matmul_naive_serial(dst: &mut [f32], lhs: &[f32], rhs: &[f32], inner: usize, cols: usize) {
    for (dst_row, lhs_row) in dst.chunks_mut(cols).zip(lhs.chunks(inner)) {
        matmul_row(dst_row, lhs_row, rhs, inner, cols);
    }
}

#[inline]
fn matmul_naive_parallel(dst: &mut [f32], lhs: &[f32], rhs: &[f32], inner: usize, cols: usize) {
    dst.par_chunks_mut(cols)
        .zip(lhs.par_chunks(inner))
        .for_each(|(dst_row, lhs_row)| matmul_row(dst_row, lhs_row, rhs, inner, cols));
}

fn matmul_lhs_transpose_scaled_naive_into(
    dst: &mut [f32],
    lhs: &[f32],
    rhs: &[f32],
    lhs_rows: usize,
    lhs_cols: usize,
    rhs_cols: usize,
    scale: f32,
) {
    debug_assert_eq!(dst.len(), lhs_cols * rhs_cols);
    debug_assert_eq!(lhs.len(), lhs_rows * lhs_cols);
    debug_assert_eq!(rhs.len(), lhs_rows * rhs_cols);
    for out_row in 0..lhs_cols {
        let dst_offset = out_row * rhs_cols;
        for out_col in 0..rhs_cols {
            let mut acc = 0.0f32;
            for k in 0..lhs_rows {
                acc += lhs[k * lhs_cols + out_row] * rhs[k * rhs_cols + out_col];
            }
            dst[dst_offset + out_col] = acc * scale;
        }
    }
}

#[inline]
fn dot_unrolled(lhs: &[f32], rhs: &[f32]) -> f32 {
    debug_assert_eq!(lhs.len(), rhs.len());
    let mut acc0 = 0.0f32;
    let mut acc1 = 0.0f32;
    let mut acc2 = 0.0f32;
    let mut acc3 = 0.0f32;

    let chunks = lhs.len() / 4;
    for i in 0..chunks {
        let base = i * 4;
        acc0 += lhs[base] * rhs[base];
        acc1 += lhs[base + 1] * rhs[base + 1];
        acc2 += lhs[base + 2] * rhs[base + 2];
        acc3 += lhs[base + 3] * rhs[base + 3];
    }

    let mut sum = acc0 + acc1 + acc2 + acc3;
    for i in chunks * 4..lhs.len() {
        sum += lhs[i] * rhs[i];
    }
    sum
}

#[inline]
fn matmul_naive_packed_row(
    dst_row: &mut [f32],
    lhs_row: &[f32],
    inner: usize,
    cols: usize,
    rhs: &[f32],
) {
    let mut col = 0;
    while col + PACKED_MATMUL_COL_BLOCK <= cols {
        let base0 = col * inner;
        let base1 = base0 + inner;
        let base2 = base1 + inner;
        let base3 = base2 + inner;
        let mut acc0 = 0.0f32;
        let mut acc1 = 0.0f32;
        let mut acc2 = 0.0f32;
        let mut acc3 = 0.0f32;

        let mut k = 0;
        while k + 4 <= inner {
            let l0 = lhs_row[k];
            let l1 = lhs_row[k + 1];
            let l2 = lhs_row[k + 2];
            let l3 = lhs_row[k + 3];

            acc0 += l0 * rhs[base0 + k];
            acc1 += l0 * rhs[base1 + k];
            acc2 += l0 * rhs[base2 + k];
            acc3 += l0 * rhs[base3 + k];

            acc0 += l1 * rhs[base0 + k + 1];
            acc1 += l1 * rhs[base1 + k + 1];
            acc2 += l1 * rhs[base2 + k + 1];
            acc3 += l1 * rhs[base3 + k + 1];

            acc0 += l2 * rhs[base0 + k + 2];
            acc1 += l2 * rhs[base1 + k + 2];
            acc2 += l2 * rhs[base2 + k + 2];
            acc3 += l2 * rhs[base3 + k + 2];

            acc0 += l3 * rhs[base0 + k + 3];
            acc1 += l3 * rhs[base1 + k + 3];
            acc2 += l3 * rhs[base2 + k + 3];
            acc3 += l3 * rhs[base3 + k + 3];

            k += 4;
        }

        while k < inner {
            let lhs_val = lhs_row[k];
            acc0 += lhs_val * rhs[base0 + k];
            acc1 += lhs_val * rhs[base1 + k];
            acc2 += lhs_val * rhs[base2 + k];
            acc3 += lhs_val * rhs[base3 + k];
            k += 1;
        }

        dst_row[col] = acc0;
        dst_row[col + 1] = acc1;
        dst_row[col + 2] = acc2;
        dst_row[col + 3] = acc3;
        col += PACKED_MATMUL_COL_BLOCK;
    }
    while col < cols {
        let base = col * inner;
        let column = &rhs[base..base + inner];
        dst_row[col] = dot_unrolled(lhs_row, column);
        col += 1;
    }
}

#[inline]
fn matmul_naive_packed_serial(
    dst: &mut [f32],
    lhs: &[f32],
    inner: usize,
    cols: usize,
    rhs: &[f32],
) {
    for (dst_row, lhs_row) in dst.chunks_mut(cols).zip(lhs.chunks(inner)) {
        matmul_naive_packed_row(dst_row, lhs_row, inner, cols, rhs);
    }
}

#[inline]
fn matmul_naive_packed_parallel(
    dst: &mut [f32],
    lhs: &[f32],
    inner: usize,
    cols: usize,
    rhs: &[f32],
) {
    dst.par_chunks_mut(cols)
        .zip(lhs.par_chunks(inner))
        .for_each(|(dst_row, lhs_row)| {
            matmul_naive_packed_row(dst_row, lhs_row, inner, cols, rhs);
        });
}

fn matmul_naive_into(
    dst: &mut [f32],
    lhs: &[f32],
    rhs: &[f32],
    rows: usize,
    inner: usize,
    cols: usize,
) {
    debug_assert_eq!(dst.len(), rows * cols);
    if rows == 0 || cols == 0 || inner == 0 {
        dst.fill(0.0);
        return;
    }
    let parallel = should_parallelize(rows, inner, cols) && !determinism::lock_reduction_order();
    if parallel {
        matmul_naive_parallel(dst, lhs, rhs, inner, cols);
    } else {
        matmul_naive_serial(dst, lhs, rhs, inner, cols);
    }
}

fn matmul_naive_packed_into(
    dst: &mut [f32],
    lhs: &[f32],
    rows: usize,
    inner: usize,
    cols: usize,
    packed: &PackedB,
) {
    debug_assert_eq!(dst.len(), rows * cols);
    debug_assert_eq!(inner, packed.inner());
    if rows == 0 || cols == 0 || inner == 0 {
        dst.fill(0.0);
        return;
    }

    let rhs = packed.as_slice();
    match packed.layout() {
        PackedLayout::ColMajor | PackedLayout::Tiled { .. } => {
            let parallel =
                should_parallelize(rows, inner, cols) && !determinism::lock_reduction_order();
            if parallel {
                matmul_naive_packed_parallel(dst, lhs, inner, cols, rhs);
            } else {
                matmul_naive_packed_serial(dst, lhs, inner, cols, rhs);
            }
        }
    }
}

fn matmul_naive(lhs: &[f32], rhs: &[f32], rows: usize, inner: usize, cols: usize) -> Vec<f32> {
    let mut out = vec![0.0; rows * cols];
    matmul_naive_into(&mut out, lhs, rhs, rows, inner, cols);
    out
}

#[allow(clippy::too_many_arguments)]
fn fused_attention_cpu(
    queries: &[f32],
    keys: &[f32],
    values: &[f32],
    contexts: usize,
    sequence: usize,
    head_dim: usize,
    scale: f32,
    z_bias: Option<&[f32]>,
    attn_bias: Option<&[f32]>,
) -> PureResult<Vec<f32>> {
    let total = contexts * sequence * head_dim;
    let mut output = vec![0.0f32; total];
    let mut accum = vec![0.0f32; head_dim];

    for context in 0..contexts {
        let context_offset = context * sequence;
        for query_idx in 0..sequence {
            accum.iter_mut().for_each(|value| *value = 0.0);
            let mut running_max = f32::NEG_INFINITY;
            let mut running_sum = 0.0f32;
            let query_row = context_offset + query_idx;
            let query_offset = query_row * head_dim;

            for key_idx in 0..sequence {
                let key_row = context_offset + key_idx;
                let key_offset = key_row * head_dim;
                let mut dot = 0.0f32;
                for dim in 0..head_dim {
                    dot += queries[query_offset + dim] * keys[key_offset + dim];
                    Tensor::validate_finite_tensor_util_value("scaled_dot_attention_dot", dot)?;
                }

                let mut logit = dot * scale;
                Tensor::validate_finite_tensor_util_value("scaled_dot_attention_logit", logit)?;
                if let Some(bias) = z_bias {
                    logit += bias[context_offset + key_idx];
                    Tensor::validate_finite_tensor_util_value("scaled_dot_attention_logit", logit)?;
                }
                if let Some(bias) = attn_bias {
                    logit += bias[query_row * sequence + key_idx];
                    Tensor::validate_finite_tensor_util_value("scaled_dot_attention_logit", logit)?;
                }

                let new_max = running_max.max(logit);
                let scaled_sum = if running_sum > 0.0 {
                    running_sum * (running_max - new_max).exp()
                } else {
                    0.0
                };
                let exp_curr = (logit - new_max).exp();
                let denom = scaled_sum + exp_curr;
                Tensor::validate_finite_tensor_util_value("scaled_dot_attention_denom", denom)?;
                let alpha = if denom > 0.0 { scaled_sum / denom } else { 0.0 };
                let weight = if denom > 0.0 { exp_curr / denom } else { 0.0 };
                Tensor::validate_finite_tensor_util_value("scaled_dot_attention_weight", alpha)?;
                Tensor::validate_finite_tensor_util_value("scaled_dot_attention_weight", weight)?;
                running_max = new_max;
                running_sum = denom;

                for dim in 0..head_dim {
                    accum[dim] = accum[dim] * alpha + weight * values[key_offset + dim];
                    Tensor::validate_finite_tensor_util_value(
                        "scaled_dot_attention_accumulator",
                        accum[dim],
                    )?;
                }
            }

            output[query_offset..query_offset + head_dim].copy_from_slice(&accum);
        }
    }

    Ok(output)
}

fn cpu_row_softmax_hardmax(data: &[f32], rows: usize, cols: usize) -> (Vec<f32>, Vec<f32>) {
    let expected = rows.saturating_mul(cols);
    if data.len() != expected || expected == 0 {
        return (vec![0.0; expected], vec![0.0; expected]);
    }

    let mut softmax = vec![0.0f32; expected];
    let mut hardmax = vec![0.0f32; expected];

    for row in 0..rows {
        let offset = row * cols;
        let row_slice = &data[offset..offset + cols];

        let mut max_value = f32::NEG_INFINITY;
        let mut max_index = 0usize;
        let mut found = false;
        for (index, &value) in row_slice.iter().enumerate() {
            if value.is_nan() {
                continue;
            }
            if !found || value > max_value {
                max_value = value;
                max_index = index;
                found = true;
            }
        }

        let base = if found && max_value.is_finite() {
            max_value
        } else {
            0.0
        };

        // A long tail of individually sub-ulp terms still changes the
        // denominator. Retain it regardless of whether the peak comes first.
        let mut denom = 0.0f64;
        for (index, &value) in row_slice.iter().enumerate() {
            let weight = if !found || value.is_nan() {
                0.0
            } else {
                (value - base).exp()
            };
            softmax[offset + index] = weight;
            denom += f64::from(weight);
        }

        if found {
            if denom.is_finite() && denom > f64::from(f32::EPSILON) {
                let inv = denom.recip();
                for value in &mut softmax[offset..offset + cols] {
                    *value = (f64::from(*value) * inv) as f32;
                }
            } else {
                for value in &mut softmax[offset..offset + cols] {
                    *value = 0.0;
                }
                softmax[offset + max_index] = 1.0;
            }
            hardmax[offset + max_index] = 1.0;
        }
    }

    (softmax, hardmax)
}

fn row_softmax_cpu(data: &[f32], rows: usize, cols: usize) -> Vec<f32> {
    cpu_row_softmax_hardmax(data, rows, cols).0
}

#[allow(dead_code)]
fn row_hardmax_cpu(data: &[f32], rows: usize, cols: usize) -> Vec<f32> {
    cpu_row_softmax_hardmax(data, rows, cols).1
}

fn scale_inplace(data: &mut [f32], scale: f32) {
    for value in data {
        *value *= scale;
    }
}

fn add_bias_inplace(data: &mut [f32], rows: usize, cols: usize, bias: &[f32]) {
    assert_eq!(data.len(), rows * cols);
    assert_eq!(bias.len(), cols);
    if cols == 0 {
        return;
    }
    for row in data.chunks_mut(cols) {
        for (value, &bias) in row.iter_mut().zip(bias.iter()) {
            *value += bias;
        }
    }
}

fn add_bias_relu_inplace(data: &mut [f32], rows: usize, cols: usize, bias: &[f32]) {
    assert_eq!(data.len(), rows * cols);
    assert_eq!(bias.len(), cols);
    if cols == 0 {
        return;
    }
    for row in data.chunks_mut(cols) {
        for (value, &bias) in row.iter_mut().zip(bias.iter()) {
            let sum = *value + bias;
            *value = if sum > 0.0 { sum } else { 0.0 };
        }
    }
}

fn validate_gelu_input(values: &[f32]) -> PureResult<bool> {
    // At |x| <= 1e12, even x^3 is at most about 1e36, well below
    // f32::MAX. All subsequent GELU intermediates are smaller. Establish
    // that bound during input validation, not once per intermediate.
    let mut bounded = true;
    for &value in values {
        if value.abs() <= 1e12 {
            continue;
        }
        Tensor::validate_finite_tensor_util_value("gelu_input", value)?;
        bounded = false;
    }
    Ok(bounded)
}

fn gelu(x: f32) -> f32 {
    const COEFF: f32 = 0.044_715;
    const SQRT_2_OVER_PI: f32 = 0.797_884_6;
    let x_cubed = x * x * x;
    let t = st_kernel_contracts::elementwise::gelu_tanh(SQRT_2_OVER_PI * (x + COEFF * x_cubed));
    0.5 * x * (1.0 + t)
}

// Called only after validating every input, so input errors keep precedence over
// intermediate overflow. Keep the Module's arithmetic and error labels intact.
fn checked_gelu_finite(value: f32) -> PureResult<f32> {
    const SQRT_2_OVER_PI: f32 = std::f32::consts::FRAC_2_SQRT_PI * std::f32::consts::FRAC_1_SQRT_2;
    let square = value * value;
    Tensor::validate_finite_tensor_util_value("gelu_square", square)?;
    let cubic = square * value;
    Tensor::validate_finite_tensor_util_value("gelu_cubic", cubic)?;
    let inner_arg = value + 0.044715 * cubic;
    Tensor::validate_finite_tensor_util_value("gelu_inner_arg", inner_arg)?;
    let inner = SQRT_2_OVER_PI * inner_arg;
    Tensor::validate_finite_tensor_util_value("gelu_inner", inner)?;
    let tanh_inner = st_kernel_contracts::elementwise::gelu_tanh(inner);
    Tensor::validate_finite_tensor_util_value("gelu_tanh", tanh_inner)?;
    let output = 0.5 * value * (1.0 + tanh_inner);
    Tensor::validate_finite_tensor_util_value("gelu_output", output)?;
    Ok(output)
}

/// Returns the scalar derivative of the tanh-approximate GELU used by Tensor.
///
/// Saturated finite inputs return their limiting derivative without overflowing
/// intermediate powers. Non-finite inputs are rejected. Upper-layer CPU fallback
/// implementations can use this function without duplicating the derivative.
pub fn gelu_derivative(value: f32) -> PureResult<f32> {
    Tensor::validate_finite_tensor_util_value("gelu_backward_input", value)?;
    let derivative = gelu_prime(value);
    Tensor::validate_finite_tensor_util_value("gelu_derivative", derivative)?;
    Ok(derivative)
}

fn gelu_prime(x: f32) -> f32 {
    st_kernel_contracts::elementwise::gelu_derivative(x).unwrap_or(f32::NAN)
}

fn add_bias_gelu_inplace(data: &mut [f32], rows: usize, cols: usize, bias: &[f32]) {
    assert_eq!(data.len(), rows * cols);
    assert_eq!(bias.len(), cols);
    if cols == 0 {
        return;
    }
    for row in data.chunks_mut(cols) {
        for (value, &bias) in row.iter_mut().zip(bias.iter()) {
            *value = gelu(*value + bias);
        }
    }
}

fn add_bias_residual_relu_inplace(
    data: &mut [f32],
    rows: usize,
    cols: usize,
    bias: &[f32],
    residual: &[f32],
) {
    assert_eq!(data.len(), rows * cols);
    assert_eq!(bias.len(), cols);
    assert_eq!(residual.len(), rows * cols);
    if cols == 0 {
        return;
    }
    for (row, residual_row) in data.chunks_mut(cols).zip(residual.chunks(cols)) {
        for ((value, &bias), &residual) in row.iter_mut().zip(bias.iter()).zip(residual_row.iter())
        {
            let sum = *value + bias + residual;
            *value = if sum > 0.0 { sum } else { 0.0 };
        }
    }
}

fn add_bias_residual_gelu_inplace(
    data: &mut [f32],
    rows: usize,
    cols: usize,
    bias: &[f32],
    residual: &[f32],
) {
    assert_eq!(data.len(), rows * cols);
    assert_eq!(bias.len(), cols);
    assert_eq!(residual.len(), rows * cols);
    if cols == 0 {
        return;
    }
    for (row, residual_row) in data.chunks_mut(cols).zip(residual.chunks(cols)) {
        for ((value, &bias), &residual) in row.iter_mut().zip(bias.iter()).zip(residual_row.iter())
        {
            *value = gelu(*value + bias + residual);
        }
    }
}

#[cfg(feature = "wgpu_dense")]
fn matmul_wgpu(
    lhs: &[f32],
    rhs: &[f32],
    rows: usize,
    inner: usize,
    cols: usize,
) -> PureResult<Vec<f32>> {
    wgpu_dense::matmul(lhs, rhs, rows, inner, cols).map_err(|message| TensorError::BackendFailure {
        backend: "wgpu",
        message,
    })
}

#[cfg(feature = "wgpu_dense")]
fn matmul_scaled_wgpu(
    lhs: &[f32],
    rhs: &[f32],
    rows: usize,
    inner: usize,
    cols: usize,
    scale: f32,
) -> PureResult<Vec<f32>> {
    wgpu_dense::matmul_scaled(lhs, rhs, rows, inner, cols, scale).map_err(|message| {
        TensorError::BackendFailure {
            backend: "wgpu",
            message,
        }
    })
}

#[cfg(feature = "wgpu_dense")]
fn matmul_lhs_transpose_scaled_wgpu(
    lhs: &[f32],
    rhs: &[f32],
    lhs_rows: usize,
    lhs_cols: usize,
    rhs_cols: usize,
    scale: f32,
) -> PureResult<Vec<f32>> {
    wgpu_dense::matmul_lhs_transpose_scaled(lhs, rhs, lhs_rows, lhs_cols, rhs_cols, scale).map_err(
        |message| TensorError::BackendFailure {
            backend: "wgpu",
            message,
        },
    )
}

#[cfg(test)]
mod content_stamp_tests;

#[cfg(test)]
mod tests {
    #![allow(clippy::needless_range_loop, clippy::useless_vec)]

    use super::*;
    use ndarray::Array2;
    use std::ffi::OsString;
    use std::ptr;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::{Mutex, OnceLock};

    struct DlpackTestCtx {
        drops: Arc<AtomicUsize>,
        data: Box<[f32]>,
        shape: Box<[i64]>,
        strides: Option<Box<[i64]>>,
    }

    unsafe extern "C" fn dlpack_test_deleter(ptr: *mut DLManagedTensor) {
        if ptr.is_null() {
            return;
        }
        let mut boxed = Box::from_raw(ptr);
        if !boxed.manager_ctx.is_null() {
            let ctx = Box::from_raw(boxed.manager_ctx as *mut DlpackTestCtx);
            ctx.drops.fetch_add(1, Ordering::SeqCst);
            drop(ctx);
            boxed.manager_ctx = ptr::null_mut();
        }
        boxed.deleter = None;
        drop(boxed);
    }

    #[track_caller]
    fn unwrap_ok<T, E: core::fmt::Debug>(result: Result<T, E>) -> T {
        match result {
            Ok(value) => value,
            Err(error) => panic!("expected Ok(..), got Err({error:?})"),
        }
    }

    #[track_caller]
    fn unwrap_err<T, E: core::fmt::Debug>(result: Result<T, E>) -> E {
        match result {
            Ok(_) => panic!("expected Err(..), got Ok(..)"),
            Err(error) => error,
        }
    }

    #[track_caller]
    fn assert_tensor_close(lhs: &Tensor, rhs: &Tensor, tolerance: f32) {
        assert_eq!(lhs.shape(), rhs.shape());
        for (idx, (&left, &right)) in lhs.data().iter().zip(rhs.data()).enumerate() {
            let delta = (left - right).abs();
            assert!(
                delta <= tolerance,
                "tensor mismatch at {idx}: left={left} right={right} delta={delta} tolerance={tolerance}"
            );
        }
    }

    #[cfg(feature = "wgpu_dense")]
    fn wgpu_unavailable(error: &TensorError) -> bool {
        matches!(error, TensorError::BackendFailure { backend, .. } if *backend == "wgpu")
    }

    #[cfg(feature = "wgpu_dense")]
    fn run_wgpu_runtime_tests() -> bool {
        std::env::var("SPIRALTORCH_RUN_WGPU_RUNTIME_TESTS")
            .map(|value| matches!(value.as_str(), "1" | "true" | "TRUE"))
            .unwrap_or(false)
    }

    fn env_lock() -> std::sync::MutexGuard<'static, ()> {
        static ENV_LOCK: OnceLock<Mutex<()>> = OnceLock::new();
        match ENV_LOCK.get_or_init(|| Mutex::new(())).lock() {
            Ok(guard) => guard,
            Err(poisoned) => poisoned.into_inner(),
        }
    }

    fn observer_lock() -> std::sync::MutexGuard<'static, ()> {
        static OBSERVER_LOCK: OnceLock<Mutex<()>> = OnceLock::new();
        match OBSERVER_LOCK.get_or_init(|| Mutex::new(())).lock() {
            Ok(guard) => guard,
            Err(poisoned) => poisoned.into_inner(),
        }
    }

    #[test]
    fn backend_execution_ids_use_the_canonical_contract_vocabulary() {
        assert_eq!(MatmulBackend::Auto.execution_id(), "auto");
        assert_eq!(MatmulBackend::CpuFaer.execution_id(), "faer");
        assert_eq!(MatmulBackend::CpuSimd.execution_id(), "cpu_simd");
        assert_eq!(MatmulBackend::CpuSimd.to_string(), "simd");
        assert_eq!(MatmulBackend::CpuNaive.execution_id(), "naive");
        assert_eq!(LayerNormBackend::Cpu.execution_id(), "cpu");
        assert_eq!(AttentionBackend::GpuWgpu.execution_id(), "wgpu");
        assert_eq!(TensorUtilBackend::GpuWgpu.execution_id(), "wgpu");
        #[cfg(feature = "wgpu_dense")]
        assert_eq!(SoftmaxBackend::GpuWgpu.execution_id(), "wgpu");
        #[cfg(feature = "hip")]
        assert_eq!(MatmulBackend::GpuHip.execution_id(), "hip");
    }

    struct EnvVarRestore {
        key: &'static str,
        previous: Option<OsString>,
    }

    impl EnvVarRestore {
        fn capture(key: &'static str) -> Self {
            Self {
                key,
                previous: std::env::var_os(key),
            }
        }
    }

    impl Drop for EnvVarRestore {
        fn drop(&mut self) {
            if let Some(previous) = &self.previous {
                unsafe { std::env::set_var(self.key, previous) };
            } else {
                unsafe { std::env::remove_var(self.key) };
            }
        }
    }

    fn with_strict_gpu_env<T>(value: Option<&str>, f: impl FnOnce() -> T) -> T {
        let _lock = env_lock();
        let _restore = EnvVarRestore::capture("SPIRALTORCH_STRICT_GPU");
        if let Some(value) = value {
            unsafe { std::env::set_var("SPIRALTORCH_STRICT_GPU", value) };
        } else {
            unsafe { std::env::remove_var("SPIRALTORCH_STRICT_GPU") };
        }
        f()
    }

    #[test]
    fn strict_gpu_env_matches_rankk_truthy_contract() {
        with_strict_gpu_env(None, || assert!(!strict_gpu_path()));
        with_strict_gpu_env(Some("1"), || assert!(strict_gpu_path()));
        with_strict_gpu_env(Some("true"), || assert!(strict_gpu_path()));
        with_strict_gpu_env(Some("TRUE"), || assert!(strict_gpu_path()));
        with_strict_gpu_env(Some("0"), || assert!(!strict_gpu_path()));
        with_strict_gpu_env(Some("false"), || assert!(!strict_gpu_path()));
        with_strict_gpu_env(Some("yes"), || assert!(!strict_gpu_path()));
    }

    #[cfg(feature = "wgpu_dense")]
    #[test]
    fn wgpu_runtime_tests_env_is_opt_in() {
        let _lock = env_lock();
        let _restore = EnvVarRestore::capture("SPIRALTORCH_RUN_WGPU_RUNTIME_TESTS");

        unsafe { std::env::remove_var("SPIRALTORCH_RUN_WGPU_RUNTIME_TESTS") };
        assert!(!run_wgpu_runtime_tests());
        unsafe { std::env::set_var("SPIRALTORCH_RUN_WGPU_RUNTIME_TESTS", "1") };
        assert!(run_wgpu_runtime_tests());
        unsafe { std::env::set_var("SPIRALTORCH_RUN_WGPU_RUNTIME_TESTS", "true") };
        assert!(run_wgpu_runtime_tests());
        unsafe { std::env::set_var("SPIRALTORCH_RUN_WGPU_RUNTIME_TESTS", "TRUE") };
        assert!(run_wgpu_runtime_tests());
        unsafe { std::env::set_var("SPIRALTORCH_RUN_WGPU_RUNTIME_TESTS", "0") };
        assert!(!run_wgpu_runtime_tests());
    }

    #[test]
    fn spiral_consensus_sanitises_non_finite_values() {
        let softmax = [0.5_f32, f32::NAN, -0.2, 1.2];
        let hardmax = [1.0_f32, f32::NAN, -3.0, 0.0];

        let (fused, stats) = spiral_softmax_hardmax_consensus(&softmax, &hardmax, 2, 2);

        assert_eq!(fused.len(), 4);
        assert!(fused.iter().all(|value| value.is_finite() && *value >= 0.0));
        assert!(stats.average_enrichment.is_finite());
        assert!(stats.spiral_coherence.is_finite());
    }

    #[test]
    fn spiral_consensus_bounds_extreme_values() {
        let huge = f32::powi(10.0, 30);
        let softmax = [huge, huge, huge, huge];
        let hardmax = [huge, huge, huge, huge];

        let (fused, stats) = spiral_softmax_hardmax_consensus(&softmax, &hardmax, 2, 2);

        assert_eq!(fused.len(), 4);
        assert!(fused.iter().all(|value| value.is_finite() && *value >= 0.0));
        assert!(stats.average_enrichment.is_finite());
        assert!(stats.spiral_coherence.is_finite());
    }

    #[test]
    fn spiral_consensus_default_metrics_have_constants() {
        let stats = SpiralConsensusStats::default();

        assert!((stats.phi - GOLDEN_RATIO).abs() < 1e-12);
        assert!((stats.phi_conjugate - GOLDEN_RATIO_CONJUGATE).abs() < 1e-12);
        assert!((stats.phi_bias - GOLDEN_RATIO_BIAS).abs() < 1e-12);
        assert!(stats.ramanujan_ratio.is_finite());
        assert!(stats.ramanujan_delta.is_finite());
        assert_eq!(stats.average_enrichment, 0.0);
        assert_eq!(stats.mean_entropy, 0.0);
        assert_eq!(stats.mean_hardmass, 0.0);
        assert_eq!(stats.spiral_coherence, 0.0);
    }

    fn assert_summary_close(actual: GradientSummary, expected: GradientSummary) {
        const EPS: f32 = 1e-5;
        assert!((actual.l1() - expected.l1()).abs() < EPS);
        assert!((actual.l2() - expected.l2()).abs() < EPS);
        assert!((actual.linf() - expected.linf()).abs() < EPS);
        assert!((actual.sum() - expected.sum()).abs() < EPS);
        assert!((actual.sum_squares() - expected.sum_squares()).abs() < EPS);
        assert!((actual.sum_cubes() - expected.sum_cubes()).abs() < EPS);
        assert!((actual.sum_quartic() - expected.sum_quartic()).abs() < EPS);
        assert_eq!(actual.count(), expected.count());
        assert_eq!(actual.positive_count(), expected.positive_count());
        assert_eq!(actual.negative_count(), expected.negative_count());
        assert_eq!(actual.near_zero_count(), expected.near_zero_count());
        assert!((actual.min() - expected.min()).abs() < EPS);
        assert!((actual.max() - expected.max()).abs() < EPS);
    }

    #[test]
    fn matmul_bias_relu_matches_scalar_pipeline() {
        let lhs = unwrap_ok(Tensor::from_vec(
            2,
            3,
            vec![1.0, -2.0, 0.5, 0.25, 1.5, -0.75],
        ));
        let rhs = unwrap_ok(Tensor::from_vec(
            3,
            2,
            vec![0.5, -1.0, 2.0, 0.25, -0.5, 1.0],
        ));
        let bias = vec![0.5, -0.25];

        let fused = unwrap_ok(lhs.matmul_bias_relu(&rhs, &bias));

        let mut reference = unwrap_ok(lhs.matmul(&rhs));
        unwrap_ok(reference.add_row_inplace(&bias));
        reference.relu_inplace();

        assert_eq!(fused.shape(), reference.shape());
        for (a, b) in fused.data().iter().zip(reference.data().iter()) {
            assert!((a - b).abs() < 1e-6);
        }
    }

    #[test]
    fn matmul_bias_relu_rejects_non_finite_bias_on_empty_output() {
        let lhs = unwrap_ok(Tensor::from_vec(0, 1, Vec::new()));
        let rhs = unwrap_ok(Tensor::from_vec(1, 1, vec![1.0]));

        let err = unwrap_err(lhs.matmul_bias_relu_with_backend(
            &rhs,
            &[f32::NAN],
            MatmulBackend::CpuNaive,
        ));

        assert!(matches!(
            err,
            TensorError::NonFiniteValue {
                label: "matmul_bias_relu_bias",
                value,
            } if value.is_nan()
        ));
    }

    #[test]
    fn matmul_bias_relu_into_rejects_overflowing_output_without_mutating_destination() {
        let lhs = unwrap_ok(Tensor::from_vec(1, 1, vec![f32::MAX]));
        let rhs = unwrap_ok(Tensor::from_vec(1, 1, vec![2.0]));
        let mut dst = unwrap_ok(Tensor::from_vec(1, 1, vec![7.0]));
        let before = dst.clone();

        let err = unwrap_err(lhs.matmul_bias_relu_into_with_backend(
            &rhs,
            &[0.0],
            &mut dst,
            MatmulBackend::CpuNaive,
        ));

        assert!(matches!(
            err,
            TensorError::NonFiniteValue {
                label: "matmul_bias_relu_output",
                value,
            } if value.is_infinite()
        ));
        assert_eq!(dst, before);
    }

    #[test]
    fn matmul_bias_gelu_matches_scalar_pipeline() {
        let lhs = unwrap_ok(Tensor::from_vec(
            2,
            4,
            vec![1.0, -1.5, 0.75, 2.0, -0.25, 0.5, 1.25, -0.75],
        ));
        let rhs = unwrap_ok(Tensor::from_vec(
            4,
            3,
            vec![
                0.5, -0.25, 1.0, 1.5, 0.75, -1.0, -0.5, 0.33, 0.8, -0.2, 1.2, 0.6,
            ],
        ));
        let bias = vec![0.1, -0.05, 0.2];

        let fused = unwrap_ok(lhs.matmul_bias_gelu(&rhs, &bias));

        let mut reference = unwrap_ok(lhs.matmul(&rhs));
        unwrap_ok(reference.add_row_inplace(&bias));
        reference.gelu_inplace();

        assert_eq!(fused.shape(), reference.shape());
        for (a, b) in fused.data().iter().zip(reference.data().iter()) {
            assert!((a - b).abs() < 1e-5);
        }
    }

    #[test]
    fn matmul_bias_gelu_rejects_overflowing_output() {
        let lhs = unwrap_ok(Tensor::from_vec(1, 1, vec![f32::MAX]));
        let rhs = unwrap_ok(Tensor::from_vec(1, 1, vec![2.0]));

        let err =
            unwrap_err(lhs.matmul_bias_gelu_with_backend(&rhs, &[0.0], MatmulBackend::CpuNaive));

        assert!(matches!(
            err,
            TensorError::NonFiniteValue {
                label: "matmul_bias_gelu_output",
                value,
            } if value.is_infinite()
        ));
    }

    #[test]
    fn matmul_bias_gelu_zero_axes_preserve_learning_semantics() {
        let empty_rows = unwrap_ok(Tensor::from_vec(0, 2, Vec::new()));
        let rhs = unwrap_ok(Tensor::from_vec(
            2,
            3,
            vec![0.5, -0.25, 1.0, 1.5, 0.75, -1.0],
        ));
        let bias = vec![0.1, -0.05, 0.2];
        let output = unwrap_ok(empty_rows.matmul_bias_gelu_with_backend(
            &rhs,
            &bias,
            MatmulBackend::CpuNaive,
        ));
        assert_eq!(output.shape(), (0, 3));
        assert!(output.data().is_empty());

        let zero_inner_lhs = unwrap_ok(Tensor::from_vec(2, 0, Vec::new()));
        let zero_inner_rhs = unwrap_ok(Tensor::from_vec(0, 3, Vec::new()));
        let output = unwrap_ok(zero_inner_lhs.matmul_bias_gelu_with_backend(
            &zero_inner_rhs,
            &bias,
            MatmulBackend::CpuNaive,
        ));
        assert_eq!(output.shape(), (2, 3));
        let expected = [gelu(bias[0]), gelu(bias[1]), gelu(bias[2])];
        for row in output.data().as_chunks::<3>().0 {
            for (observed, expected) in row.iter().zip(expected.iter()) {
                assert!((observed - expected).abs() < 1.0e-6);
            }
        }
    }

    #[test]
    fn matmul_bias_add_relu_matches_scalar_pipeline() {
        let lhs = unwrap_ok(Tensor::from_vec(
            3,
            4,
            vec![
                1.0, -0.5, 0.25, 2.0, 0.75, -1.25, 1.5, -0.75, 0.33, 0.5, -0.25, 1.0,
            ],
        ));
        let rhs = unwrap_ok(Tensor::from_vec(
            4,
            3,
            vec![
                0.5, 1.25, -0.75, -1.0, 0.75, 0.5, 1.5, -0.25, 0.33, -0.66, 0.25, 0.8,
            ],
        ));
        let bias = vec![0.2, -0.1, 0.05];
        let residual = unwrap_ok(Tensor::from_vec(
            3,
            3,
            vec![0.1, 0.2, -0.3, -0.4, 0.5, 0.6, 0.0, -0.2, 0.3],
        ));

        let fused = unwrap_ok(lhs.matmul_bias_add_relu(&rhs, &bias, &residual));

        let mut reference = unwrap_ok(lhs.matmul(&rhs));
        unwrap_ok(reference.add_row_inplace(&bias));
        let mut reference = unwrap_ok(reference.add(&residual));
        reference.relu_inplace();

        assert_eq!(fused.shape(), reference.shape());
        for (a, b) in fused.data().iter().zip(reference.data().iter()) {
            assert!((a - b).abs() < 1e-6);
        }
    }

    #[test]
    fn matmul_bias_add_relu_into_rejects_overflowing_output_without_mutating_destination() {
        let lhs = unwrap_ok(Tensor::from_vec(1, 1, vec![0.0]));
        let rhs = unwrap_ok(Tensor::from_vec(1, 1, vec![0.0]));
        let residual = unwrap_ok(Tensor::from_vec(1, 1, vec![f32::MAX]));
        let mut dst = unwrap_ok(Tensor::from_vec(1, 1, vec![7.0]));
        let before = dst.clone();

        let err = unwrap_err(lhs.matmul_bias_add_relu_into_with_backend(
            &rhs,
            &[f32::MAX],
            &residual,
            &mut dst,
            MatmulBackend::CpuNaive,
        ));

        assert!(matches!(
            err,
            TensorError::NonFiniteValue {
                label: "matmul_bias_add_relu_output",
                value,
            } if value.is_infinite()
        ));
        assert_eq!(dst, before);
    }

    #[test]
    fn matmul_bias_add_relu_zero_axes_preserve_residual_semantics() {
        let empty_rows = unwrap_ok(Tensor::from_vec(0, 2, Vec::new()));
        let rhs = unwrap_ok(Tensor::from_vec(
            2,
            3,
            vec![0.5, 1.25, -0.75, -1.0, 0.75, 0.5],
        ));
        let bias = vec![0.2, -0.1, 0.05];
        let empty_residual = unwrap_ok(Tensor::from_vec(0, 3, Vec::new()));
        let output = unwrap_ok(empty_rows.matmul_bias_add_relu_with_backend(
            &rhs,
            &bias,
            &empty_residual,
            MatmulBackend::CpuNaive,
        ));
        assert_eq!(output.shape(), (0, 3));
        assert!(output.data().is_empty());

        let zero_inner_lhs = unwrap_ok(Tensor::from_vec(2, 0, Vec::new()));
        let zero_inner_rhs = unwrap_ok(Tensor::from_vec(0, 3, Vec::new()));
        let residual = unwrap_ok(Tensor::from_vec(
            2,
            3,
            vec![0.1, -0.25, 0.0, -0.4, 0.5, 0.2],
        ));
        let output = unwrap_ok(zero_inner_lhs.matmul_bias_add_relu_with_backend(
            &zero_inner_rhs,
            &bias,
            &residual,
            MatmulBackend::CpuNaive,
        ));
        assert_eq!(output.shape(), (2, 3));
        let expected = [
            (bias[0] + 0.1f32).max(0.0),
            (bias[1] - 0.25f32).max(0.0),
            (bias[2] + 0.0f32).max(0.0),
            (bias[0] - 0.4f32).max(0.0),
            (bias[1] + 0.5f32).max(0.0),
            (bias[2] + 0.2f32).max(0.0),
        ];
        for (observed, expected) in output.data().iter().zip(expected.iter()) {
            assert!((observed - expected).abs() < 1.0e-6);
        }
    }

    #[test]
    fn host_gelu_tensor_entry_points_agree_on_observed_f32_inputs() {
        let vals = [0xbe22_c063, 0xbe3c_e4af, 0x3df3_a458, 0x8000_0000].map(f32::from_bits);
        let input = unwrap_ok(Tensor::from_vec(1, vals.len(), vals.to_vec()));
        let expected = vals.map(|x| {
            st_kernel_contracts::elementwise::ElementwiseOp::Gelu
                .apply(x, 0.)
                .unwrap()
                .to_bits()
        });
        let mut inplace = input.clone();
        inplace.gelu_inplace();
        for out in [
            inplace,
            unwrap_ok(input.try_gelu()),
            unwrap_ok(input.try_into_gelu()),
        ] {
            assert_eq!(
                out.data().iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                expected
            );
        }
    }

    #[test]
    fn tensor_gelu_backward_matches_manual() {
        let input = unwrap_ok(Tensor::from_vec(
            2,
            3,
            vec![-1.0, 0.25, 0.75, -0.5, 0.0, 1.25],
        ));
        let grad = unwrap_ok(Tensor::from_vec(
            2,
            3,
            vec![0.5, -0.75, 0.3, -0.2, 0.4, 0.1],
        ));
        let result = unwrap_ok(input.gelu_backward(&grad));
        for ((z, g), value) in input
            .data()
            .iter()
            .zip(grad.data().iter())
            .zip(result.data().iter())
        {
            let expected = gelu_prime(*z) * g;
            assert!((expected - value).abs() < 1e-6);
        }
    }

    #[test]
    fn gelu_backward_observer_meta_reports_backend() {
        let _lock = observer_lock();
        let events = Arc::new(Mutex::new(Vec::new()));
        let captured = events.clone();
        let previous = crate::set_thread_meta_observer(Some(Arc::new(move |event| {
            captured
                .lock()
                .unwrap()
                .push((event.op_name, event.data.clone()));
        })));

        let input = unwrap_ok(Tensor::from_vec(1, 3, vec![-0.75, 0.0, 0.75]));
        let grad = unwrap_ok(Tensor::from_vec(1, 3, vec![0.2, -0.5, 0.3]));
        let _ = unwrap_ok(input.gelu_backward(&grad));
        crate::set_thread_meta_observer(previous);

        let events = events.lock().unwrap();
        let gelu_backward = events
            .iter()
            .find(|(op_name, data)| {
                *op_name == "gelu_backward" && data["rows"] == 1 && data["cols"] == 3
            })
            .expect("gelu backward metadata event");
        assert_eq!(gelu_backward.1["requested_backend"], "auto");
        assert!(gelu_backward.1["backend"].as_str().is_some());
    }

    #[test]
    fn gelu_backward_with_cpu_backend_reports_cpu() {
        let _lock = observer_lock();
        let events = Arc::new(Mutex::new(Vec::new()));
        let captured = events.clone();
        let previous = crate::set_thread_meta_observer(Some(Arc::new(move |event| {
            captured
                .lock()
                .unwrap()
                .push((event.op_name, event.data.clone()));
        })));

        let input = unwrap_ok(Tensor::from_vec(1, 3, vec![-0.75, 0.0, 0.75]));
        let grad = unwrap_ok(Tensor::from_vec(1, 3, vec![0.2, -0.5, 0.3]));
        let _ = unwrap_ok(input.gelu_backward_with_backend(&grad, TensorUtilBackend::Cpu));
        crate::set_thread_meta_observer(previous);

        let events = events.lock().unwrap();
        let gelu_backward = events
            .iter()
            .find(|(op_name, data)| {
                *op_name == "gelu_backward" && data["rows"] == 1 && data["cols"] == 3
            })
            .expect("gelu backward metadata event");
        assert_eq!(gelu_backward.1["requested_backend"], "cpu");
        assert_eq!(gelu_backward.1["backend"], "cpu");
    }

    #[cfg(feature = "wgpu_dense")]
    #[test]
    fn wgpu_fused_gelu_backward_matches_cpu() {
        if !wgpu_dense::is_available() {
            return;
        }
        let rows = 4;
        let cols = 5;
        let z: Vec<f32> = (0..rows * cols).map(|i| (i as f32 * 0.1) - 1.0).collect();
        let grad: Vec<f32> = (0..rows * cols)
            .map(|i| ((i as f32 % 7.0) - 3.0) * 0.2)
            .collect();
        let residual: Vec<f32> = vec![0.05; rows * cols];
        let (gz, dr, db) = unwrap_ok(wgpu_dense::fused_gelu_backward(
            &z,
            &grad,
            Some(&residual),
            rows,
            cols,
        ));

        for ((z_val, g_val), gz_val) in z.iter().zip(grad.iter()).zip(gz.iter()) {
            let expected = gelu_prime(*z_val) * g_val;
            assert!((expected - gz_val).abs() < 1e-5);
        }

        for ((gz_val, residual_val), dr_val) in gz.iter().zip(residual.iter()).zip(dr.iter()) {
            let expected = gz_val + residual_val;
            assert!((expected - dr_val).abs() < 1e-5);
        }

        for c in 0..cols {
            let mut expected = 0.0f32;
            for r in 0..rows {
                expected += gz[r * cols + c];
            }
            assert!((expected - db[c]).abs() < 1e-4);
        }
    }

    #[cfg(feature = "wgpu_dense")]
    #[test]
    fn wgpu_tensor_utils_match_cpu_reference_on_sequence_shapes() {
        if !wgpu_dense::is_available() {
            return;
        }
        let rows = 7;
        let cols = 5;
        let input: Vec<f32> = (0..rows * cols)
            .map(|idx| ((idx as f32 * 0.137).sin() * 0.7) - ((idx % 4) as f32 * 0.03))
            .collect();
        let rhs: Vec<f32> = (0..rows * cols)
            .map(|idx| ((idx as f32 * 0.071).cos() * 0.4) + ((idx % 3) as f32 * 0.02))
            .collect();
        let bias: Vec<f32> = (0..cols).map(|idx| idx as f32 * 0.041 - 0.08).collect();

        let scaled = unwrap_ok(wgpu_dense::scale(&input, rows, cols, -0.25));
        for (idx, value) in scaled.iter().enumerate() {
            let expected = input[idx] * -0.25;
            assert!((expected - value).abs() < 1e-6);
        }

        let subbed = unwrap_ok(wgpu_dense::sub(&input, &rhs, rows, cols));
        for (idx, value) in subbed.iter().enumerate() {
            let expected = input[idx] - rhs[idx];
            assert!((expected - value).abs() < 1e-6);
        }

        let transposed = unwrap_ok(wgpu_dense::transpose(&input, rows, cols));
        for r in 0..rows {
            for c in 0..cols {
                let expected = input[r * cols + c];
                assert!((expected - transposed[c * rows + r]).abs() < 1e-6);
            }
        }

        let token_indices = vec![0.0, 2.0, 1.0, 2.0, 4.0, 0.0];
        let vocab_size = 5;
        let embed_dim = 3;
        let embedding_weights: Vec<f32> = (0..vocab_size * embed_dim)
            .map(|idx| idx as f32 * 0.07 - 0.2)
            .collect();
        let gathered = unwrap_ok(wgpu_dense::embedding_gather(
            &token_indices,
            &embedding_weights,
            token_indices.len(),
            embed_dim,
        ));
        for (token_offset, &token) in token_indices.iter().enumerate() {
            let token = token as usize;
            for dim in 0..embed_dim {
                let expected = embedding_weights[token * embed_dim + dim];
                assert!((expected - gathered[token_offset * embed_dim + dim]).abs() < 1e-6);
            }
        }

        let hidden_dim = 3;
        let gates: Vec<f32> = (0..hidden_dim * 4)
            .map(|idx| (idx as f32 * 0.19).sin() * 0.8 - 0.2)
            .collect();
        let cell_prev: Vec<f32> = (0..hidden_dim)
            .map(|idx| (idx as f32 * 0.31).cos() * 0.3)
            .collect();
        let gate_step = unwrap_ok(wgpu_dense::lstm_forward_gate_step(
            &gates, &cell_prev, hidden_dim,
        ));
        assert_eq!(gate_step.len(), hidden_dim * 6);
        for unit in 0..hidden_dim {
            let i = 1.0 / (1.0 + (-gates[unit]).exp());
            let f = 1.0 / (1.0 + (-gates[hidden_dim + unit]).exp());
            let g = gates[2 * hidden_dim + unit].tanh();
            let o = 1.0 / (1.0 + (-gates[3 * hidden_dim + unit]).exp());
            let cell = f * cell_prev[unit] + i * g;
            let hidden = o * cell.tanh();
            let expected = [i, f, g, o, cell, hidden];
            for (segment, expected_value) in expected.into_iter().enumerate() {
                let actual = gate_step[segment * hidden_dim + unit];
                assert!((actual - expected_value).abs() < 1e-5);
            }
        }

        let grad_output: Vec<f32> = (0..token_indices.len() * embed_dim)
            .map(|idx| idx as f32 * 0.03 - 0.1)
            .collect();
        let scattered = unwrap_ok(wgpu_dense::embedding_scatter_add(
            &token_indices,
            &grad_output,
            token_indices.len(),
            vocab_size,
            embed_dim,
        ));
        for vocab in 0..vocab_size {
            for dim in 0..embed_dim {
                let mut expected = 0.0f32;
                for (token_offset, &token) in token_indices.iter().enumerate() {
                    if token as usize == vocab {
                        expected += grad_output[token_offset * embed_dim + dim];
                    }
                }
                assert!((expected - scattered[vocab * embed_dim + dim]).abs() < 1e-6);
            }
        }

        let seq_batch = 2;
        let seq_steps = 4;
        let seq_features = 3;
        let seq_values: Vec<f32> = (0..seq_batch * seq_steps * seq_features)
            .map(|idx| idx as f32 * 0.031 - 0.2)
            .collect();
        let last_step = unwrap_ok(wgpu_dense::sequence_last_step_gather(
            &seq_values,
            seq_batch,
            seq_steps,
            seq_features,
        ));
        for b in 0..seq_batch {
            for f in 0..seq_features {
                let expected =
                    seq_values[b * seq_steps * seq_features + (seq_steps - 1) * seq_features + f];
                assert!((expected - last_step[b * seq_features + f]).abs() < 1e-6);
            }
        }
        let scattered_last = unwrap_ok(wgpu_dense::sequence_last_step_scatter(
            &last_step,
            seq_batch,
            seq_steps,
            seq_features,
        ));
        for b in 0..seq_batch {
            for step in 0..seq_steps {
                for f in 0..seq_features {
                    let idx = b * seq_steps * seq_features + step * seq_features + f;
                    let expected = if step + 1 == seq_steps {
                        last_step[b * seq_features + f]
                    } else {
                        0.0
                    };
                    assert!((expected - scattered_last[idx]).abs() < 1e-6);
                }
            }
        }

        let coherence_batch = 2;
        let coherence_steps = 4;
        let coherence_dim = 3;
        let coherence_memory = 3;
        let curvature = -1.0f32;
        let temperature = 1.0f32;
        let self_score_scale = 0.25f32;
        let query_residual_scale = 0.5f32;
        let coherence_values: Vec<f32> = (0..coherence_batch * coherence_steps * coherence_dim)
            .map(|idx| ((idx as f32 * 0.173).sin() * 0.6) - 0.15)
            .collect();
        let (coherence_context, coherence_weights) =
            unwrap_ok(wgpu_dense::zspace_coherence_scan_forward(
                &coherence_values,
                coherence_batch,
                coherence_steps,
                coherence_dim,
                coherence_memory,
                curvature,
                temperature,
                self_score_scale,
                query_residual_scale,
            ));
        let start_step = coherence_steps - coherence_memory;
        let order = 1.0 + (-curvature).sqrt().min(4.0);
        let score_pair = |query: &[f32], value: &[f32]| {
            let mse = query
                .iter()
                .zip(value.iter())
                .map(|(&q, &v)| {
                    let diff = q - v;
                    diff * diff
                })
                .sum::<f32>();
            let dist = ((mse / coherence_dim as f32).sqrt() * (-curvature).sqrt() / temperature)
                .max(1.0e-6);
            let score = 1.0 / (dist.powf(order) + 1.0e-12);
            if score.is_finite() {
                score
            } else {
                0.0
            }
        };
        let fallback_weight = |step: usize| {
            if step < start_step {
                return 0.0;
            }
            if self_score_scale > 0.0 {
                return 1.0 / coherence_memory as f32;
            }
            if step + 1 == coherence_steps && coherence_memory > 1 {
                return 0.0;
            }
            1.0 / coherence_memory.saturating_sub(1).max(1) as f32
        };
        for b in 0..coherence_batch {
            let base = b * coherence_steps * coherence_dim;
            let query_start = base + (coherence_steps - 1) * coherence_dim;
            let query = &coherence_values[query_start..query_start + coherence_dim];
            let mut scores = vec![0.0f32; coherence_steps];
            let mut total = 0.0f32;
            for step in start_step..coherence_steps {
                let value_start = base + step * coherence_dim;
                let value = &coherence_values[value_start..value_start + coherence_dim];
                let mut score = score_pair(query, value);
                if step + 1 == coherence_steps {
                    score *= self_score_scale;
                }
                scores[step] = score;
                total += score;
            }
            let total_valid = total.is_finite() && total > 0.0;
            for step in 0..coherence_steps {
                let expected = if total_valid && step >= start_step {
                    scores[step] / total
                } else {
                    fallback_weight(step)
                };
                assert!(
                    (expected - coherence_weights[b * coherence_steps + step]).abs() < 1e-4,
                    "coherence weight mismatch batch={b} step={step}"
                );
            }
            for dim in 0..coherence_dim {
                let mut expected = 0.0f32;
                for step in start_step..coherence_steps {
                    let weight = if total_valid {
                        scores[step] / total
                    } else {
                        fallback_weight(step)
                    };
                    expected += weight * coherence_values[base + step * coherence_dim + dim];
                }
                expected += query_residual_scale * query[dim];
                assert!(
                    (expected - coherence_context[b * coherence_dim + dim]).abs() < 1e-4,
                    "coherence context mismatch batch={b} dim={dim}"
                );
            }
        }

        let coherence_grad_output: Vec<f32> = (0..coherence_batch * coherence_dim)
            .map(|idx| idx as f32 * 0.041 - 0.19)
            .collect();
        let coherence_grad = unwrap_ok(wgpu_dense::zspace_coherence_scan_backward(
            &coherence_values,
            &coherence_grad_output,
            &coherence_weights,
            coherence_batch,
            coherence_steps,
            coherence_dim,
            coherence_memory,
            curvature,
            temperature,
            self_score_scale,
            query_residual_scale,
        ));
        let score_pair_gradient_common =
            |query: &[f32], value: &[f32], score_scale: f32| -> Option<f32> {
                if score_scale == 0.0 {
                    return None;
                }
                let mse = query
                    .iter()
                    .zip(value.iter())
                    .map(|(&q, &v)| {
                        let diff = q - v;
                        diff * diff
                    })
                    .sum::<f32>();
                let dim = coherence_dim as f32;
                let mean = mse / dim.max(1.0);
                if !mean.is_finite() || mean <= 0.0 {
                    return None;
                }
                let sqrt_mean = mean.sqrt();
                let alpha = (-curvature).sqrt() / temperature;
                let unclamped_dist = sqrt_mean * alpha;
                if !unclamped_dist.is_finite() || unclamped_dist <= 1.0e-6 {
                    return None;
                }
                let dist_pow = unclamped_dist.powf(order);
                let denom = dist_pow + 1.0e-12;
                if !denom.is_finite() || denom <= 0.0 {
                    return None;
                }
                let dscore_ddist = -order * unclamped_dist.powf(order - 1.0) / (denom * denom);
                let common = score_scale * dscore_ddist * alpha / (dim * sqrt_mean);
                common.is_finite().then_some(common)
            };
        let mut expected_grad = vec![0.0f32; coherence_values.len()];
        for b in 0..coherence_batch {
            let base = b * coherence_steps * coherence_dim;
            let go_offset = b * coherence_dim;
            for step in 0..coherence_steps {
                let weight = coherence_weights[b * coherence_steps + step];
                let grad_offset = base + step * coherence_dim;
                for dim in 0..coherence_dim {
                    expected_grad[grad_offset + dim] +=
                        weight * coherence_grad_output[go_offset + dim];
                }
            }
            let query_step = coherence_steps - 1;
            let query_offset = base + query_step * coherence_dim;
            for dim in 0..coherence_dim {
                expected_grad[query_offset + dim] +=
                    query_residual_scale * coherence_grad_output[go_offset + dim];
            }

            let query = &coherence_values[query_offset..query_offset + coherence_dim];
            let grad_row = &coherence_grad_output[go_offset..go_offset + coherence_dim];
            let mut scores = vec![0.0f32; coherence_steps];
            let mut total = 0.0f32;
            for step in start_step..coherence_steps {
                let value_offset = base + step * coherence_dim;
                let value = &coherence_values[value_offset..value_offset + coherence_dim];
                let mut score = score_pair(query, value);
                if step == query_step {
                    score *= self_score_scale;
                }
                scores[step] = score;
                total += score;
            }
            if total.is_finite() && total > 0.0 {
                let mut weighted_dot = 0.0f32;
                for step in start_step..coherence_steps {
                    let weight = coherence_weights[b * coherence_steps + step];
                    if weight == 0.0 {
                        continue;
                    }
                    let value_offset = base + step * coherence_dim;
                    let value = &coherence_values[value_offset..value_offset + coherence_dim];
                    let dot = grad_row
                        .iter()
                        .zip(value.iter())
                        .map(|(&grad, &src)| grad * src)
                        .sum::<f32>();
                    weighted_dot += weight * dot;
                }

                for step in start_step..coherence_steps {
                    let score = scores[step];
                    if score == 0.0 {
                        continue;
                    }
                    let value_offset = base + step * coherence_dim;
                    let value = &coherence_values[value_offset..value_offset + coherence_dim];
                    let dot = grad_row
                        .iter()
                        .zip(value.iter())
                        .map(|(&grad, &src)| grad * src)
                        .sum::<f32>();
                    let dloss_dscore = (dot - weighted_dot) / total;
                    if !dloss_dscore.is_finite() || dloss_dscore == 0.0 {
                        continue;
                    }
                    let score_scale = if step == query_step {
                        self_score_scale
                    } else {
                        1.0
                    };
                    let Some(common) = score_pair_gradient_common(query, value, score_scale) else {
                        continue;
                    };
                    for dim in 0..coherence_dim {
                        let delta = query[dim] - value[dim];
                        let contribution = dloss_dscore * common * delta;
                        if contribution.is_finite() {
                            expected_grad[query_offset + dim] += contribution;
                            expected_grad[value_offset + dim] -= contribution;
                        }
                    }
                }
            }
        }
        for (idx, (expected, actual)) in expected_grad.iter().zip(coherence_grad.iter()).enumerate()
        {
            assert!(
                (expected - actual).abs() < 2.0e-3,
                "coherence backward mismatch idx={idx}: expected={expected}, actual={actual}"
            );
        }

        let sum_squares = unwrap_ok(wgpu_dense::sum_squares(&input, rows, cols));
        let expected_sum_squares = input.iter().map(|value| value * value).sum::<f32>();
        assert!((expected_sum_squares - sum_squares).abs() < 1e-5);

        let sum_abs = unwrap_ok(wgpu_dense::sum_abs(&input, rows, cols));
        let expected_sum_abs = input.iter().map(|value| value.abs()).sum::<f32>();
        assert!((expected_sum_abs - sum_abs).abs() < 1e-5);

        let relu = unwrap_ok(wgpu_dense::relu(&input, rows, cols));
        for (expected, actual) in input.iter().map(|value| value.max(0.0)).zip(relu.iter()) {
            assert!((expected - actual).abs() < 1e-6);
        }
        let relu_backward = unwrap_ok(wgpu_dense::relu_backward(&input, &rhs, rows, cols));
        for ((source, grad), actual) in input.iter().zip(rhs.iter()).zip(relu_backward.iter()) {
            let expected = if *source > 0.0 { *grad } else { 0.0 };
            assert!((expected - actual).abs() < 1e-6);
        }

        let row_gate: Vec<f32> = (0..cols).map(|idx| 0.75 + idx as f32 * 0.11).collect();
        let mul_row = unwrap_ok(wgpu_dense::mul_row(&input, &row_gate, rows, cols));
        for r in 0..rows {
            for c in 0..cols {
                let expected = input[r * cols + c] * row_gate[c];
                assert!((expected - mul_row[r * cols + c]).abs() < 1e-6);
            }
        }
        let row_bias: Vec<f32> = (0..cols).map(|idx| idx as f32 * -0.07 + 0.13).collect();
        let row_affine = unwrap_ok(wgpu_dense::row_affine(
            &input, &row_gate, &row_bias, rows, cols,
        ));
        for r in 0..rows {
            for c in 0..cols {
                let expected = input[r * cols + c] * row_gate[c] + row_bias[c];
                assert!((expected - row_affine[r * cols + c]).abs() < 1e-6);
            }
        }

        let kg_momentum: Vec<f32> = (0..rows * cols)
            .map(|idx| ((idx * 5 + 2) % 19) as f32 * 0.013 - 0.09)
            .collect();
        let kg_mass: Vec<f32> = (0..cols).map(|idx| 0.05 + idx as f32 * 0.017).collect();
        let kg_source: Vec<f32> = (0..cols)
            .map(|idx| (idx as f32 * 0.19).sin() * 0.1)
            .collect();
        let kg_time_step = 0.2;
        let kg_damping_half = (-0.5f32 * 0.1 * kg_time_step).exp();
        let kg_laplacian_scale = 0.7f32 * 0.7;
        let kg_self_coupling = 0.03;
        let laplacian = |values: &[f32], idx: usize| {
            if cols == 1 {
                0.0
            } else {
                let col = idx % cols;
                let row_start = idx - col;
                let previous = row_start + if col == 0 { cols - 1 } else { col - 1 };
                let next = row_start + if col + 1 == cols { 0 } else { col + 1 };
                values[previous] - 2.0 * values[idx] + values[next]
            }
        };
        let kg_force = |values: &[f32], idx: usize| {
            let col = idx % cols;
            let value = values[idx];
            kg_laplacian_scale * laplacian(values, idx)
                - kg_mass[col] * value
                - kg_self_coupling * value * value * value
                + kg_source[col]
        };
        let force_initial: Vec<f32> = (0..rows * cols).map(|idx| kg_force(&input, idx)).collect();
        let momentum_half: Vec<f32> = kg_momentum
            .iter()
            .zip(&force_initial)
            .map(|(momentum, force)| kg_damping_half * momentum + 0.5 * kg_time_step * force)
            .collect();
        let expected_field: Vec<f32> = input
            .iter()
            .zip(&momentum_half)
            .map(|(field, momentum)| field + kg_time_step * momentum)
            .collect();
        let force_final: Vec<f32> = (0..rows * cols)
            .map(|idx| kg_force(&expected_field, idx))
            .collect();
        let expected_momentum: Vec<f32> = momentum_half
            .iter()
            .zip(&force_final)
            .map(|(momentum, force)| kg_damping_half * (momentum + 0.5 * kg_time_step * force))
            .collect();
        let (kg_field, kg_momentum_output) = unwrap_ok(wgpu_dense::dynamic_klein_gordon_forward(
            &input,
            &kg_momentum,
            &kg_mass,
            &kg_source,
            rows,
            cols,
            kg_time_step,
            kg_damping_half,
            kg_laplacian_scale,
            kg_self_coupling,
        ));
        for (expected, actual) in expected_field.iter().zip(&kg_field) {
            assert!((expected - actual).abs() < 2e-6);
        }
        for (expected, actual) in expected_momentum.iter().zip(&kg_momentum_output) {
            assert!((expected - actual).abs() < 2e-6);
        }

        let kg_grad_momentum_output: Vec<f32> = (0..rows * cols)
            .map(|idx| ((idx * 3 + 1) % 11) as f32 * 0.017 - 0.07)
            .collect();
        let adjoint_force_final: Vec<f32> = kg_grad_momentum_output
            .iter()
            .map(|grad| 0.5 * kg_time_step * kg_damping_half * grad)
            .collect();
        let mut adjoint_field_final = rhs.clone();
        for idx in 0..rows * cols {
            let col = idx % cols;
            adjoint_field_final[idx] += kg_laplacian_scale * laplacian(&adjoint_force_final, idx)
                - (kg_mass[col]
                    + 3.0 * kg_self_coupling * expected_field[idx] * expected_field[idx])
                    * adjoint_force_final[idx];
        }
        let adjoint_momentum_half: Vec<f32> = kg_grad_momentum_output
            .iter()
            .zip(&adjoint_field_final)
            .map(|(grad, adjoint)| kg_damping_half * grad + kg_time_step * adjoint)
            .collect();
        let adjoint_force_initial: Vec<f32> = adjoint_momentum_half
            .iter()
            .map(|adjoint| 0.5 * kg_time_step * adjoint)
            .collect();
        let mut expected_grad_field = adjoint_field_final.clone();
        for idx in 0..rows * cols {
            let col = idx % cols;
            expected_grad_field[idx] += kg_laplacian_scale * laplacian(&adjoint_force_initial, idx)
                - (kg_mass[col] + 3.0 * kg_self_coupling * input[idx] * input[idx])
                    * adjoint_force_initial[idx];
        }
        let expected_grad_momentum: Vec<f32> = adjoint_momentum_half
            .iter()
            .map(|adjoint| kg_damping_half * adjoint)
            .collect();
        let mut expected_grad_mass = vec![0.0; cols];
        let mut expected_grad_source = vec![0.0; cols];
        for idx in 0..rows * cols {
            let col = idx % cols;
            expected_grad_mass[col] += -expected_field[idx] * adjoint_force_final[idx]
                - input[idx] * adjoint_force_initial[idx];
            expected_grad_source[col] += adjoint_force_final[idx] + adjoint_force_initial[idx];
        }
        let kg_grad = unwrap_ok(wgpu_dense::dynamic_klein_gordon_backward(
            &input,
            &kg_momentum,
            &kg_field,
            &rhs,
            &kg_grad_momentum_output,
            &kg_mass,
            &kg_source,
            rows,
            cols,
            kg_time_step,
            kg_damping_half,
            kg_laplacian_scale,
            kg_self_coupling,
        ));
        for (expected, actual) in expected_grad_field.iter().zip(&kg_grad.0) {
            assert!((expected - actual).abs() < 3e-6);
        }
        for (expected, actual) in expected_grad_momentum.iter().zip(&kg_grad.1) {
            assert!((expected - actual).abs() < 3e-6);
        }
        for (expected, actual) in expected_grad_mass.iter().zip(&kg_grad.2) {
            assert!((expected - actual).abs() < 1e-5);
        }
        for (expected, actual) in expected_grad_source.iter().zip(&kg_grad.3) {
            assert!((expected - actual).abs() < 1e-5);
        }

        let hj_potential: Vec<f32> = (0..cols)
            .map(|idx| ((idx as f32 + 1.0) * 0.13).sin().abs() + 0.1)
            .collect();
        let hj_step = 0.1;
        let hj_gradient_scale = 0.5;
        let hj_inverse_mass = 1.0;
        let hj_diffusion = 0.1;
        let hj_forward = unwrap_ok(wgpu_dense::dynamic_hamilton_jacobi_forward(
            &input,
            &hj_potential,
            rows,
            cols,
            hj_step,
            hj_gradient_scale,
            hj_inverse_mass,
            hj_diffusion,
        ));
        for r in 0..rows {
            for c in 0..cols {
                let idx = r * cols + c;
                let current = input[idx];
                let row_start = r * cols;
                let previous = row_start + if c == 0 { cols - 1 } else { c - 1 };
                let next = row_start + if c + 1 == cols { 0 } else { c + 1 };
                let gradient = if cols == 1 {
                    0.0
                } else {
                    (input[next] - input[previous]) * hj_gradient_scale
                };
                let laplacian_delta = if cols == 1 {
                    0.0
                } else {
                    input[previous] - 2.0 * current + input[next]
                };
                let hamiltonian = 0.5 * hj_inverse_mass * gradient * gradient + hj_potential[c];
                let expected = current - hj_step * hamiltonian + hj_diffusion * laplacian_delta;
                assert!((expected - hj_forward[idx]).abs() < 1e-6);
            }
        }
        let hj_grad = unwrap_ok(wgpu_dense::dynamic_hamilton_jacobi_backward(
            &input,
            &rhs,
            &hj_potential,
            rows,
            cols,
            hj_step,
            hj_gradient_scale,
            hj_inverse_mass,
            hj_diffusion,
        ));
        let mut expected_grad_action = vec![0.0; rows * cols];
        let mut expected_grad_potential = vec![0.0; cols];
        for r in 0..rows {
            let row_start = r * cols;
            for c in 0..cols {
                let idx = row_start + c;
                let upstream = rhs[idx];
                expected_grad_action[idx] += upstream;
                expected_grad_potential[c] += -hj_step * upstream;
                if cols > 1 {
                    let previous = row_start + if c == 0 { cols - 1 } else { c - 1 };
                    let next = row_start + if c + 1 == cols { 0 } else { c + 1 };
                    let gradient = (input[next] - input[previous]) * hj_gradient_scale;
                    let kinetic =
                        hj_step * hj_inverse_mass * gradient * hj_gradient_scale * upstream;
                    expected_grad_action[previous] += kinetic + hj_diffusion * upstream;
                    expected_grad_action[idx] += -2.0 * hj_diffusion * upstream;
                    expected_grad_action[next] += -kinetic + hj_diffusion * upstream;
                }
            }
        }
        for (expected, actual) in expected_grad_action.iter().zip(&hj_grad.0) {
            assert!((expected - actual).abs() < 1e-6);
        }
        for (expected, actual) in expected_grad_potential.iter().zip(&hj_grad.1) {
            assert!((expected - actual).abs() < 1e-5);
        }

        let sch_time_step = 0.15;
        let sch_hopping_rate = 0.7;
        let sch_loss_rate = 0.4;
        let sch_noise_scale = 0.2;
        let sch_potential: Vec<f32> = (0..cols)
            .map(|idx| (0.85 - idx as f32 * 0.03).max(0.1))
            .collect();
        let sch_noise: Vec<f32> = (0..rows * cols)
            .map(|idx| ((idx * 7 + 3) % 17) as f32 * 0.11 - 0.8)
            .collect();
        let sch_forward = unwrap_ok(wgpu_dense::dynamic_schrodinger_forward(
            &input,
            &sch_potential,
            &sch_noise,
            rows,
            cols,
            sch_time_step,
            sch_hopping_rate,
            sch_loss_rate,
            sch_noise_scale,
        ));
        let hopping_angle = sch_hopping_rate * sch_time_step;
        let hopping_cos = hopping_angle.cos();
        let hopping_sin = hopping_angle.sin();
        let damping = (-0.5 * sch_loss_rate * sch_time_step).exp();
        let noise_step = sch_noise_scale * sch_time_step.sqrt();
        for r in 0..rows {
            for c in 0..cols {
                let idx = r * cols + c;
                let phase = sch_potential[c] * sch_time_step + sch_noise[idx] * noise_step;
                let partner = if c.is_multiple_of(2) {
                    (c + 1 < cols).then_some(c + 1)
                } else {
                    Some(c - 1)
                };
                let (expected_real, expected_imaginary) = if let Some(partner) = partner {
                    let partner_idx = r * cols + partner;
                    let partner_phase = sch_potential[partner] * sch_time_step
                        + sch_noise[partner_idx] * noise_step;
                    let mean_phase = 0.5 * phase + 0.5 * partner_phase;
                    (
                        damping
                            * (hopping_cos * input[idx] * phase.cos()
                                - hopping_sin * input[partner_idx] * mean_phase.sin()),
                        damping
                            * (-hopping_cos * input[idx] * phase.sin()
                                - hopping_sin * input[partner_idx] * mean_phase.cos()),
                    )
                } else {
                    (
                        damping * input[idx] * phase.cos(),
                        -damping * input[idx] * phase.sin(),
                    )
                };
                assert!((expected_real - sch_forward.0[idx]).abs() < 1e-6);
                assert!((expected_imaginary - sch_forward.1[idx]).abs() < 1e-6);
                assert!((phase - sch_forward.2[idx]).abs() < 1e-6);
            }
        }
        let sch_grad = unwrap_ok(wgpu_dense::dynamic_schrodinger_backward(
            &input,
            &sch_forward.2,
            &rhs,
            rows,
            cols,
            sch_time_step,
            sch_hopping_rate,
            sch_loss_rate,
        ));
        for r in 0..rows {
            for c in 0..cols {
                let idx = r * cols + c;
                let phase = sch_forward.2[idx];
                let partner = if c.is_multiple_of(2) {
                    (c + 1 < cols).then_some(c + 1)
                } else {
                    Some(c - 1)
                };
                let expected = if let Some(partner) = partner {
                    let partner_idx = r * cols + partner;
                    let mean_phase = 0.5 * phase + 0.5 * sch_forward.2[partner_idx];
                    damping
                        * (rhs[idx] * hopping_cos * phase.cos()
                            - rhs[partner_idx] * hopping_sin * mean_phase.sin())
                } else {
                    damping * rhs[idx] * phase.cos()
                };
                assert!((expected - sch_grad.0[idx]).abs() < 1e-6);
            }
        }
        for c in 0..cols {
            let mut expected = 0.0f32;
            for r in 0..rows {
                let idx = r * cols + c;
                let phase = sch_forward.2[idx];
                let partner = if c.is_multiple_of(2) {
                    (c + 1 < cols).then_some(c + 1)
                } else {
                    Some(c - 1)
                };
                let grad_phase = if let Some(partner) = partner {
                    let partner_idx = r * cols + partner;
                    let mean_phase = 0.5 * phase + 0.5 * sch_forward.2[partner_idx];
                    damping
                        * (rhs[idx]
                            * (-hopping_cos * input[idx] * phase.sin()
                                - 0.5 * hopping_sin * input[partner_idx] * mean_phase.cos())
                            - 0.5 * rhs[partner_idx] * hopping_sin * input[idx] * mean_phase.cos())
                } else {
                    -damping * rhs[idx] * input[idx] * phase.sin()
                };
                expected += grad_phase * sch_time_step;
            }
            assert!((expected - sch_grad.1[c]).abs() < 1e-5);
        }

        let pool_input = vec![
            1.0, 2.0, 5.0, 4.0, 3.0, 6.0, 7.0, 8.0, 0.5, -1.0, 9.0, 2.0, 3.0, 1.5, 4.5, 0.0, 0.2,
            -0.4, 1.1, 0.9, 2.2, 1.7, 0.3, -0.8, 1.4, 3.3, 2.8, 0.6, -1.2, 0.5, 1.8, 2.4,
        ];
        let (pool_values, pool_indices) = unwrap_ok(wgpu_dense::max_pool2d_forward(
            &pool_input,
            1,
            2,
            4,
            4,
            2,
            2,
            2,
            2,
            2,
            2,
            0,
            0,
        ));
        let expected_pool_values = vec![6.0, 8.0, 3.0, 9.0, 2.2, 1.1, 3.3, 2.8];
        let expected_pool_indices = vec![5, 7, 12, 10, 20, 18, 25, 26];
        assert_eq!(pool_indices, expected_pool_indices);
        for (expected, actual) in expected_pool_values.iter().zip(pool_values.iter()) {
            assert!((expected - actual).abs() < 1e-6);
        }
        let pool_grad = vec![0.5, -0.25, 1.0, 0.75, -0.5, 0.2, 0.3, -0.1];
        let pool_grad_input = unwrap_ok(wgpu_dense::max_pool2d_backward(
            &pool_input,
            &pool_grad,
            1,
            2,
            4,
            4,
            2,
            2,
            2,
            2,
            2,
            2,
            0,
            0,
        ));
        for (idx, actual) in pool_grad_input.iter().enumerate() {
            let expected = expected_pool_indices
                .iter()
                .zip(pool_grad.iter())
                .filter_map(|(&winner, &grad)| (winner == idx).then_some(grad))
                .sum::<f32>();
            assert!((expected - actual).abs() < 1e-6);
        }

        let avg_pool_values = unwrap_ok(wgpu_dense::avg_pool2d_forward(
            &pool_input,
            1,
            2,
            4,
            4,
            2,
            2,
            2,
            2,
            2,
            2,
            0,
            0,
        ));
        let expected_avg_pool_values = vec![3.0, 6.0, 1.0, 3.875, 0.925, 0.375, 1.0, 1.9];
        for (expected, actual) in expected_avg_pool_values.iter().zip(avg_pool_values.iter()) {
            assert!((expected - actual).abs() < 1e-6);
        }
        let avg_pool_grad_input = unwrap_ok(wgpu_dense::avg_pool2d_backward(
            &pool_input,
            &pool_grad,
            1,
            2,
            4,
            4,
            2,
            2,
            2,
            2,
            2,
            2,
            0,
            0,
        ));
        let expected_avg_pool_grad_input = vec![
            0.125, 0.125, -0.0625, -0.0625, 0.125, 0.125, -0.0625, -0.0625, 0.25, 0.25, 0.1875,
            0.1875, 0.25, 0.25, 0.1875, 0.1875, -0.125, -0.125, 0.05, 0.05, -0.125, -0.125, 0.05,
            0.05, 0.075, 0.075, -0.025, -0.025, 0.075, 0.075, -0.025, -0.025,
        ];
        for (expected, actual) in expected_avg_pool_grad_input
            .iter()
            .zip(avg_pool_grad_input.iter())
        {
            assert!((expected - actual).abs() < 1e-6);
        }

        let mse_prediction = vec![0.5, -0.5, 1.0, 0.25];
        let mse_target = vec![0.0, 0.0, 1.5, -0.75];
        let mse_loss = unwrap_ok(wgpu_dense::mse_loss_forward(
            &mse_prediction,
            &mse_target,
            2,
            2,
        ));
        let expected_mse = mse_prediction
            .iter()
            .zip(mse_target.iter())
            .map(|(prediction, target)| {
                let diff = *prediction - *target;
                diff * diff
            })
            .sum::<f32>()
            / mse_prediction.len() as f32;
        assert!((expected_mse - mse_loss).abs() < 1e-6);
        let mse_grad = unwrap_ok(wgpu_dense::mse_loss_backward(
            &mse_prediction,
            &mse_target,
            2,
            2,
        ));
        for ((prediction, target), actual) in mse_prediction
            .iter()
            .zip(mse_target.iter())
            .zip(mse_grad.iter())
        {
            let expected = 2.0 * (*prediction - *target) / mse_prediction.len() as f32;
            assert!((expected - actual).abs() < 1e-6);
        }

        let ce_prediction = vec![0.1, 0.6, 0.3, 0.8, 0.1, 0.1];
        let ce_target = vec![0.0, 1.0, 0.0, 1.0, 0.0, 0.0];
        let ce_loss = unwrap_ok(wgpu_dense::categorical_cross_entropy_forward(
            &ce_prediction,
            &ce_target,
            2,
            3,
            1e-9,
        ));
        let expected_ce_loss = (-0.6_f32.ln() - 0.8_f32.ln()) / 2.0;
        assert!((expected_ce_loss - ce_loss).abs() < 1e-6);
        let ce_grad = unwrap_ok(wgpu_dense::categorical_cross_entropy_backward(
            &ce_prediction,
            &ce_target,
            2,
            3,
            1e-9,
        ));
        let expected_ce_grad = vec![0.0, -1.0 / (0.6 * 2.0), 0.0, -1.0 / (0.8 * 2.0), 0.0, 0.0];
        for (expected, actual) in expected_ce_grad.iter().zip(ce_grad.iter()) {
            assert!((expected - actual).abs() < 1e-6);
        }

        let hce_prediction = vec![0.25, -0.5, 0.9, -1.25];
        let hce_target = vec![1.0, 0.0, 0.75, 0.1];
        let hce_curvature = -1.44f32;
        let hce_epsilon = 1e-5f32;
        let hce_scale = (-hce_curvature).sqrt();
        let hce_loss = unwrap_ok(wgpu_dense::hyperbolic_cross_entropy_forward(
            &hce_prediction,
            &hce_target,
            2,
            2,
            hce_curvature,
            hce_epsilon,
        ));
        let stable_softplus = |value: f32| {
            if value > 0.0 {
                value + (-value).exp().ln_1p()
            } else {
                value.exp().ln_1p()
            }
        };
        let expected_hce = hce_prediction
            .iter()
            .zip(hce_target.iter())
            .map(|(prediction, target)| {
                let target = target.clamp(hce_epsilon, 1.0 - hce_epsilon);
                let scaled = prediction * hce_scale;
                let log_sigmoid_pos = -stable_softplus(-scaled);
                let log_sigmoid_neg = -stable_softplus(scaled);
                -target * log_sigmoid_pos - (1.0 - target) * log_sigmoid_neg
            })
            .sum::<f32>()
            / hce_prediction.len() as f32;
        assert!((expected_hce - hce_loss).abs() < 1e-5);
        let hce_grad = unwrap_ok(wgpu_dense::hyperbolic_cross_entropy_backward(
            &hce_prediction,
            &hce_target,
            2,
            2,
            hce_curvature,
            hce_epsilon,
        ));
        for ((prediction, target), actual) in hce_prediction
            .iter()
            .zip(hce_target.iter())
            .zip(hce_grad.iter())
        {
            let target = target.clamp(hce_epsilon, 1.0 - hce_epsilon);
            let scaled = prediction * hce_scale;
            let sigmoid = if scaled >= 0.0 {
                1.0 / (1.0 + (-scaled).exp())
            } else {
                let exp_value = scaled.exp();
                exp_value / (1.0 + exp_value)
            };
            let expected = hce_scale * (sigmoid - target) / hce_prediction.len() as f32;
            assert!((expected - actual).abs() < 1e-6);
        }

        let softmax_input = vec![0.2, -0.1, 0.3, 0.5, 0.0, -0.25];
        let softmax_grad = vec![0.05, -0.02, 0.1, -0.15, 0.2, 0.03];
        let softmax_factor = 0.75;
        let softmax_backward = unwrap_ok(wgpu_dense::zspace_softmax_backward_fixed(
            &softmax_input,
            &softmax_grad,
            2,
            3,
            softmax_factor,
        ));
        for row in 0..2 {
            let offset = row * 3;
            let logits = &softmax_input[offset..offset + 3];
            let grad = &softmax_grad[offset..offset + 3];
            let max_logit = logits
                .iter()
                .map(|value| value * softmax_factor)
                .fold(f32::NEG_INFINITY, f32::max);
            let exp_values = logits
                .iter()
                .map(|value| (value * softmax_factor - max_logit).exp())
                .collect::<Vec<_>>();
            let sum = exp_values.iter().sum::<f32>();
            let probs = exp_values
                .iter()
                .map(|value| value / sum)
                .collect::<Vec<_>>();
            let dot = grad
                .iter()
                .zip(probs.iter())
                .map(|(g, p)| g * p)
                .sum::<f32>();
            for col in 0..3 {
                let expected = softmax_factor * probs[col] * (grad[col] - dot);
                assert!((expected - softmax_backward[offset + col]).abs() < 2e-5);
            }
        }

        let gradient: Vec<f32> = (0..rows * cols)
            .map(|idx| idx as f32 * 0.011 - 0.2)
            .collect();
        let hyper_wave: Vec<f32> = (0..rows * cols)
            .map(|idx| ((idx as f32 * 0.097).sin() * 0.5).clamp(-0.75, 0.75))
            .collect();
        let hyper_next = unwrap_ok(wgpu_dense::hypergrad_accumulate_wave(
            &gradient,
            &hyper_wave,
            rows,
            cols,
            -1.0,
            1e-6,
            1_000_000.0,
            0.2,
        ));
        for idx in 0..gradient.len() {
            let value = hyper_wave[idx];
            let denom = 1.0 + value * value;
            let update = value / denom.abs().max(1e-6);
            let expected = porous_mix_value(gradient[idx] + update, 1_000_000.0, 0.2);
            assert!((expected - hyper_next[idx]).abs() < 1e-5);
        }

        let elementwise_added = unwrap_ok(wgpu_dense::add(&input, &rhs, rows, cols));
        for (idx, value) in elementwise_added.iter().enumerate() {
            let expected = input[idx] + rhs[idx];
            assert!((expected - value).abs() < 1e-6);
        }

        let multiplied = unwrap_ok(wgpu_dense::hadamard(&input, &rhs, rows, cols));
        for (idx, value) in multiplied.iter().enumerate() {
            let expected = input[idx] * rhs[idx];
            assert!((expected - value).abs() < 1e-6);
        }

        let scaled_accum = unwrap_ok(wgpu_dense::add_scaled(&input, &rhs, rows, cols, -0.25));
        for (idx, value) in scaled_accum.iter().enumerate() {
            let expected = input[idx] + rhs[idx] * -0.25;
            assert!((expected - value).abs() < 1e-6);
        }

        let added = unwrap_ok(wgpu_dense::add_row(&input, &bias, rows, cols));
        for r in 0..rows {
            for c in 0..cols {
                let idx = r * cols + c;
                let expected = input[idx] + bias[c];
                assert!((expected - added[idx]).abs() < 1e-6);
            }
        }

        let summed = unwrap_ok(wgpu_dense::sum_axis0(&input, rows, cols));
        for c in 0..cols {
            let mut expected = 0.0f32;
            for r in 0..rows {
                expected += input[r * cols + c];
            }
            assert!((expected - summed[c]).abs() < 1e-5);
        }

        let summed_scaled = unwrap_ok(wgpu_dense::sum_axis0_scaled(&input, rows, cols, 0.25));
        for c in 0..cols {
            let mut expected = 0.0f32;
            for r in 0..rows {
                expected += input[r * cols + c];
            }
            assert!((expected * 0.25 - summed_scaled[c]).abs() < 1e-5);
        }

        let max_input = vec![3.0, 2.0, 3.0, 1.0, 0.0, 2.0];
        let max_gradient = vec![0.6, -0.4];
        let maxima = unwrap_ok(wgpu_dense::max_axis0(&max_input, 3, 2));
        let max_backward = unwrap_ok(wgpu_dense::max_axis0_backward(
            &max_input,
            &max_gradient,
            3,
            2,
        ));
        assert_eq!(maxima, vec![3.0, 2.0]);
        for (actual, expected) in max_backward.iter().zip([0.3, -0.2, 0.3, 0.0, 0.0, -0.2]) {
            assert!((actual - expected).abs() < 1.0e-6);
        }

        let projected = unwrap_ok(wgpu_dense::project_to_poincare(&input, rows, cols, -1.0));
        for r in 0..rows {
            let start = r * cols;
            let end = start + cols;
            let row = &input[start..end];
            let norm = row.iter().map(|value| value * value).sum::<f32>().sqrt();
            let factor = if norm > 0.0 { norm.tanh() / norm } else { 1.0 };
            for c in 0..cols {
                let expected = input[start + c] * factor;
                assert!((expected - projected[start + c]).abs() < 2e-5);
            }
        }

        let gate: Vec<f32> = (0..cols).map(|idx| 0.2 + idx as f32 * 0.03).collect();
        let wave_bias: Vec<f32> = (0..cols).map(|idx| idx as f32 * 0.05 - 0.1).collect();
        let wave = unwrap_ok(wgpu_dense::wave_gate_project(
            &input, &gate, &wave_bias, rows, cols, -1.0, 0.45, 0.2,
        ));
        for r in 0..rows {
            let start = r * cols;
            let mut row = Vec::with_capacity(cols);
            for c in 0..cols {
                row.push(porous_mix_value(
                    input[start + c] * gate[c] + wave_bias[c],
                    0.45,
                    0.2,
                ));
            }
            let norm = row.iter().map(|value| value * value).sum::<f32>().sqrt();
            let factor = if norm > 0.0 { norm.tanh() / norm } else { 1.0 };
            for c in 0..cols {
                let expected = row[c] * factor;
                assert!((expected - wave[start + c]).abs() < 2e-5);
            }
        }
    }

    #[test]
    fn mul_row_cpu_backend_matches_manual_rows() {
        let tensor = unwrap_ok(Tensor::from_vec(2, 3, vec![1.0, -2.0, 0.5, 3.0, 4.0, -1.5]));
        let output =
            unwrap_ok(tensor.mul_row_with_backend(&[0.5, -1.0, 2.0], TensorUtilBackend::Cpu));
        let expected = [0.5, 2.0, 1.0, 1.5, -4.0, -3.0];

        assert_eq!(output.shape(), (2, 3));
        for (expected, actual) in expected.iter().zip(output.data()) {
            assert!((expected - actual).abs() < 1.0e-6);
        }
    }

    #[test]
    fn poincare_projection_preserves_extreme_finite_scales() {
        let tensor = Tensor::from_vec(3, 2, vec![1e-30, 2e-30, 1e20, -2e20, 0.0, 0.0]).unwrap();
        let projected = tensor
            .project_to_poincare_with_backend(-1e-30, TensorUtilBackend::Cpu)
            .unwrap();
        let expected = [
            1e-15,
            2e-15,
            1.0 / 5.0f32.sqrt(),
            -2.0 / 5.0f32.sqrt(),
            0.0,
            0.0,
        ];
        for (&actual, expected) in projected.data().iter().zip(expected) {
            assert!(
                (actual - expected).abs() <= 2e-6 * expected.abs(),
                "actual={actual} expected={expected}"
            );
        }
        for curvature in [f32::NAN, f32::NEG_INFINITY, 0.0] {
            assert!(tensor
                .project_to_poincare_with_backend(curvature, TensorUtilBackend::Cpu)
                .is_err());
        }
    }

    #[cfg(feature = "wgpu_dense")]
    #[test]
    fn poincare_projection_extreme_scales_wgpu_matches_cpu() {
        if !wgpu_dense::is_available() {
            eprintln!("WGPU extreme-scale projection not exercised: adapter unavailable");
            return;
        }
        let tensor = Tensor::from_vec(3, 2, vec![1e-30, 2e-30, 1e20, -2e20, 0.0, 0.0]).unwrap();
        let expected = tensor
            .project_to_poincare_with_backend(-1e-30, TensorUtilBackend::Cpu)
            .unwrap();
        let actual = wgpu_dense::project_to_poincare(tensor.data(), 3, 2, -1e-30).unwrap();
        println!(
            "projection expected={:?} actual={actual:?}",
            expected.data()
        );
        for (&actual, &expected) in actual.iter().zip(expected.data()) {
            assert!(
                (actual - expected).abs() <= 3e-5 * expected.abs(),
                "actual={actual} expected={expected}"
            );
        }
        println!("WGPU extreme-scale projection exercised successfully");
    }

    #[cfg(feature = "wgpu_dense")]
    #[test]
    fn tensor_utility_methods_emit_wgpu_backend_when_available() {
        if !wgpu_dense::is_available() {
            return;
        }
        let _lock = observer_lock();
        let events = Arc::new(Mutex::new(Vec::new()));
        let captured = events.clone();
        let previous = crate::set_thread_meta_observer(Some(Arc::new(move |event| {
            captured
                .lock()
                .unwrap()
                .push((event.op_name, event.data.clone()));
        })));

        let tensor = unwrap_ok(Tensor::from_vec(
            3,
            4,
            vec![
                0.25, -0.5, 0.75, -1.0, 1.25, -1.5, 1.75, -2.0, 0.1, 0.2, -0.3, 0.4,
            ],
        ));
        let _ = unwrap_ok(tensor.scale_with_backend(0.5, TensorUtilBackend::GpuWgpu));
        let rhs = unwrap_ok(Tensor::from_vec(
            3,
            4,
            vec![
                -0.1, 0.2, -0.3, 0.4, -0.5, 0.6, -0.7, 0.8, 0.9, -1.0, 1.1, -1.2,
            ],
        ));
        let _ = unwrap_ok(tensor.add_with_backend(&rhs, TensorUtilBackend::GpuWgpu));
        let _ = unwrap_ok(tensor.hadamard_with_backend(&rhs, TensorUtilBackend::GpuWgpu));
        let _ = unwrap_ok(tensor.relu_with_backend(TensorUtilBackend::GpuWgpu));
        let _ = unwrap_ok(
            tensor.mul_row_with_backend(&[0.2, -0.4, 0.6, -0.8], TensorUtilBackend::GpuWgpu),
        );
        let _ = unwrap_ok(tensor.row_affine_with_backend(
            &[0.2, -0.4, 0.6, -0.8],
            &[0.05, -0.1, 0.15, -0.2],
            TensorUtilBackend::GpuWgpu,
        ));
        let _ = unwrap_ok(tensor.sub_with_backend(&rhs, TensorUtilBackend::GpuWgpu));
        let _ = unwrap_ok(tensor.transpose_with_backend(TensorUtilBackend::GpuWgpu));
        let mut accum = tensor.clone();
        unwrap_ok(accum.add_scaled_with_backend(&rhs, -0.25, TensorUtilBackend::GpuWgpu));
        let mut biased = tensor.clone();
        unwrap_ok(
            biased
                .add_row_inplace_with_backend(&[0.1, -0.2, 0.3, -0.4], TensorUtilBackend::GpuWgpu),
        );
        let _ = tensor.sum_axis0_with_backend(TensorUtilBackend::GpuWgpu);
        let _ = tensor.sum_axis0_scaled_with_backend(0.25, TensorUtilBackend::GpuWgpu);
        let _ = unwrap_ok(tensor.try_max_axis0_with_backend(TensorUtilBackend::GpuWgpu));
        let max_gradient = unwrap_ok(Tensor::from_vec(1, 4, vec![0.1, -0.2, 0.3, -0.4]));
        let _ = unwrap_ok(
            tensor.try_max_axis0_backward_with_backend(&max_gradient, TensorUtilBackend::GpuWgpu),
        );
        let _ = unwrap_ok(tensor.squared_l2_norm_with_backend(TensorUtilBackend::GpuWgpu));
        let _ = unwrap_ok(tensor.sum_abs_with_backend(TensorUtilBackend::GpuWgpu));
        let _ =
            unwrap_ok(tensor.project_to_poincare_with_backend(-1.0, TensorUtilBackend::GpuWgpu));
        let _ = unwrap_ok(tensor.wave_gate_project_with_backend(
            &[0.1, 0.2, 0.3, 0.4],
            &[0.05, -0.05, 0.1, -0.1],
            -1.0,
            1.0,
            0.2,
            TensorUtilBackend::GpuWgpu,
        ));
        crate::set_thread_meta_observer(previous);

        let events = events.lock().unwrap();
        for op_name in [
            "scale",
            "add",
            "hadamard",
            "relu",
            "mul_row",
            "row_affine",
            "sub",
            "transpose",
            "add_scaled",
            "add_row_inplace",
            "sum_axis0",
            "sum_axis0_scaled",
            "max_axis0",
            "max_axis0_backward",
            "squared_l2_norm",
            "sum_abs",
            "project_to_poincare",
            "wave_gate_project",
        ] {
            let (_, data) = events
                .iter()
                .find(|(observed, _)| *observed == op_name)
                .unwrap_or_else(|| panic!("{op_name} metadata event"));
            let has_execution_receipt = matches!(
                op_name,
                "scale"
                    | "add_row_inplace"
                    | "sum_axis0"
                    | "sum_axis0_scaled"
                    | "max_axis0"
                    | "max_axis0_backward"
            );
            let expected_backend = if has_execution_receipt {
                "wgpu"
            } else {
                "wgpu_dense"
            };
            assert_eq!(data["backend"], expected_backend);
            assert_eq!(data["requested_backend"], "wgpu");
            assert!(data["kernel"]
                .as_str()
                .unwrap_or_default()
                .starts_with("tensor_util."));
            if has_execution_receipt {
                assert_eq!(data["event_phase"], "completed");
                assert_eq!(data["route_status"], "direct");
                assert_eq!(data["kernel_backend"], "wgpu_dense");
                assert_eq!(data["execution_receipt"]["executed_backend"], "wgpu");
                assert_eq!(data["execution_receipt"]["kernel_backend"], "wgpu_dense");
            }
        }
    }

    #[test]
    fn matmul_bias_add_gelu_matches_scalar_pipeline() {
        let lhs = unwrap_ok(Tensor::from_vec(
            2,
            3,
            vec![0.5, -1.0, 1.5, 0.25, 0.75, -0.5],
        ));
        let rhs = unwrap_ok(Tensor::from_vec(
            3,
            3,
            vec![1.0, -0.75, 0.5, -0.5, 0.33, 1.25, 0.8, -0.2, 0.4],
        ));
        let bias = vec![0.2, -0.1, 0.05];
        let residual = unwrap_ok(Tensor::from_vec(
            2,
            3,
            vec![0.1, -0.05, 0.0, -0.2, 0.3, 0.4],
        ));

        let fused = unwrap_ok(lhs.matmul_bias_add_gelu(&rhs, &bias, &residual));

        let mut reference = unwrap_ok(lhs.matmul(&rhs));
        unwrap_ok(reference.add_row_inplace(&bias));
        let mut reference = unwrap_ok(reference.add(&residual));
        reference.gelu_inplace();

        assert_eq!(fused.shape(), reference.shape());
        for (a, b) in fused.data().iter().zip(reference.data().iter()) {
            assert!((a - b).abs() < 1e-5);
        }
    }

    #[test]
    fn matmul_bias_add_gelu_rejects_non_finite_residual() {
        let lhs = unwrap_ok(Tensor::from_vec(1, 1, vec![0.0]));
        let rhs = unwrap_ok(Tensor::from_vec(1, 1, vec![0.0]));
        let residual = unwrap_ok(Tensor::from_vec(1, 1, vec![f32::NAN]));

        let err = unwrap_err(lhs.matmul_bias_add_gelu_with_backend(
            &rhs,
            &[0.0],
            &residual,
            MatmulBackend::CpuNaive,
        ));

        assert!(matches!(
            err,
            TensorError::NonFiniteValue {
                label: "matmul_bias_add_gelu_residual",
                value,
            } if value.is_nan()
        ));
    }

    #[test]
    fn matmul_bias_add_gelu_rejects_overflowing_output() {
        let lhs = unwrap_ok(Tensor::from_vec(1, 1, vec![0.0]));
        let rhs = unwrap_ok(Tensor::from_vec(1, 1, vec![0.0]));
        let residual = unwrap_ok(Tensor::from_vec(1, 1, vec![f32::MAX]));

        let err = unwrap_err(lhs.matmul_bias_add_gelu_with_backend(
            &rhs,
            &[f32::MAX],
            &residual,
            MatmulBackend::CpuNaive,
        ));

        assert!(matches!(
            err,
            TensorError::NonFiniteValue {
                label: "matmul_bias_add_gelu_output",
                value,
            } if value.is_infinite()
        ));
    }

    #[cfg(feature = "wgpu_dense")]
    #[test]
    fn matmul_bias_fused_forced_wgpu_matches_cpu_reference_on_edge_tiles() {
        let lhs = unwrap_ok(Tensor::from_vec(
            13,
            9,
            (0..117)
                .map(|idx| ((idx as f32 * 0.071).sin() * 0.8) - ((idx % 11) as f32 * 0.01))
                .collect(),
        ));
        let rhs = unwrap_ok(Tensor::from_vec(
            9,
            7,
            (0..63)
                .map(|idx| ((idx as f32 * 0.113).cos() * 0.6) + ((idx % 5) as f32 * 0.02))
                .collect(),
        ));
        let bias: Vec<f32> = (0..7).map(|idx| idx as f32 * 0.031 - 0.08).collect();
        let residual = unwrap_ok(Tensor::from_vec(
            13,
            7,
            (0..91)
                .map(|idx| ((idx as f32 * 0.037).sin() * 0.15) - 0.03)
                .collect(),
        ));

        let cpu_relu =
            unwrap_ok(lhs.matmul_bias_relu_with_backend(&rhs, &bias, MatmulBackend::CpuNaive));
        let wgpu_relu = match lhs.matmul_bias_relu_with_backend(&rhs, &bias, MatmulBackend::GpuWgpu)
        {
            Ok(value) => value,
            Err(error) if wgpu_unavailable(&error) => return,
            Err(error) => panic!("forced WGPU matmul_bias_relu failed: {error:?}"),
        };
        assert_tensor_close(&cpu_relu, &wgpu_relu, 2e-4);

        let cpu_gelu =
            unwrap_ok(lhs.matmul_bias_gelu_with_backend(&rhs, &bias, MatmulBackend::CpuNaive));
        let wgpu_gelu = match lhs.matmul_bias_gelu_with_backend(&rhs, &bias, MatmulBackend::GpuWgpu)
        {
            Ok(value) => value,
            Err(error) if wgpu_unavailable(&error) => return,
            Err(error) => panic!("forced WGPU matmul_bias_gelu failed: {error:?}"),
        };
        assert_tensor_close(&cpu_gelu, &wgpu_gelu, 2e-4);

        let cpu_add_relu = unwrap_ok(lhs.matmul_bias_add_relu_with_backend(
            &rhs,
            &bias,
            &residual,
            MatmulBackend::CpuNaive,
        ));
        let wgpu_add_relu = match lhs.matmul_bias_add_relu_with_backend(
            &rhs,
            &bias,
            &residual,
            MatmulBackend::GpuWgpu,
        ) {
            Ok(value) => value,
            Err(error) if wgpu_unavailable(&error) => return,
            Err(error) => panic!("forced WGPU matmul_bias_add_relu failed: {error:?}"),
        };
        assert_tensor_close(&cpu_add_relu, &wgpu_add_relu, 2e-4);

        let cpu_add_gelu = unwrap_ok(lhs.matmul_bias_add_gelu_with_backend(
            &rhs,
            &bias,
            &residual,
            MatmulBackend::CpuNaive,
        ));
        let wgpu_add_gelu = match lhs.matmul_bias_add_gelu_with_backend(
            &rhs,
            &bias,
            &residual,
            MatmulBackend::GpuWgpu,
        ) {
            Ok(value) => value,
            Err(error) if wgpu_unavailable(&error) => return,
            Err(error) => panic!("forced WGPU matmul_bias_add_gelu failed: {error:?}"),
        };
        assert_tensor_close(&cpu_add_gelu, &wgpu_add_gelu, 2e-4);
    }

    #[test]
    fn tensor_roundtrip_dlpack_preserves_contents() {
        let tensor = unwrap_ok(Tensor::from_vec(2, 3, vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]));
        let managed = unwrap_ok(tensor.to_dlpack());
        let restored = unsafe { unwrap_ok(Tensor::from_dlpack(managed)) };
        assert_eq!(tensor, restored);
        assert_eq!(tensor.data().as_ptr(), restored.data().as_ptr());
    }

    #[test]
    fn tensor_from_dlpack_calls_deleter_on_error() {
        let drops = Arc::new(AtomicUsize::new(0));
        let ctx = Box::new(DlpackTestCtx {
            drops: Arc::clone(&drops),
            data: vec![0.0; 4].into_boxed_slice(),
            shape: vec![2, 2].into_boxed_slice(),
            strides: Some(vec![2, 1].into_boxed_slice()),
        });
        let data_ptr = ctx.data.as_ptr() as *mut f32;
        let shape_ptr = ctx.shape.as_ptr() as *mut i64;
        let strides_ptr = match ctx.strides.as_ref() {
            Some(strides) => strides.as_ptr() as *mut i64,
            None => ptr::null_mut(),
        };

        let managed = Box::new(DLManagedTensor {
            dl_tensor: DLTensor {
                data: data_ptr as *mut c_void,
                device: DLDevice {
                    device_type: DLDeviceType::Cuda as i32,
                    device_id: 0,
                },
                ndim: 2,
                dtype: DLDataType {
                    code: DLDataTypeCode::Float as u8,
                    bits: 32,
                    lanes: 1,
                },
                shape: shape_ptr,
                strides: strides_ptr,
                byte_offset: 0,
            },
            manager_ctx: Box::into_raw(ctx) as *mut c_void,
            deleter: Some(dlpack_test_deleter),
        });
        let managed_ptr = Box::into_raw(managed);

        let err = unsafe { unwrap_err(Tensor::from_dlpack(managed_ptr)) };
        assert!(matches!(err, TensorError::DlpackError { .. }));
        assert_eq!(drops.load(Ordering::SeqCst), 1);
    }

    #[test]
    fn tensor_from_dlpack_respects_byte_offset() {
        let drops = Arc::new(AtomicUsize::new(0));
        let data: Vec<f32> = (0..16).map(|value| value as f32).collect();
        let ctx = Box::new(DlpackTestCtx {
            drops: Arc::clone(&drops),
            data: data.into_boxed_slice(),
            shape: vec![2, 2].into_boxed_slice(),
            strides: Some(vec![2, 1].into_boxed_slice()),
        });
        let data_ptr = ctx.data.as_ptr() as *mut f32;
        let shape_ptr = ctx.shape.as_ptr() as *mut i64;
        let strides_ptr = match ctx.strides.as_ref() {
            Some(strides) => strides.as_ptr() as *mut i64,
            None => ptr::null_mut(),
        };
        let byte_offset = (mem::size_of::<f32>() * 8) as u64;
        let expected_ptr = data_ptr.wrapping_add(8) as *const f32;

        let managed = Box::new(DLManagedTensor {
            dl_tensor: DLTensor {
                data: data_ptr as *mut c_void,
                device: DLDevice {
                    device_type: DLDeviceType::Cpu as i32,
                    device_id: 0,
                },
                ndim: 2,
                dtype: DLDataType {
                    code: DLDataTypeCode::Float as u8,
                    bits: 32,
                    lanes: 1,
                },
                shape: shape_ptr,
                strides: strides_ptr,
                byte_offset,
            },
            manager_ctx: Box::into_raw(ctx) as *mut c_void,
            deleter: Some(dlpack_test_deleter),
        });
        let managed_ptr = Box::into_raw(managed);

        let tensor = unsafe { unwrap_ok(Tensor::from_dlpack(managed_ptr)) };
        assert_eq!(tensor.data(), &[8.0, 9.0, 10.0, 11.0]);
        assert_eq!(tensor.data().as_ptr(), expected_ptr);
        assert_eq!(drops.load(Ordering::SeqCst), 0);

        drop(tensor);
        assert_eq!(drops.load(Ordering::SeqCst), 1);
    }

    #[test]
    fn tensor_from_dlpack_rejects_misaligned_byte_offset() {
        let drops = Arc::new(AtomicUsize::new(0));
        let ctx = Box::new(DlpackTestCtx {
            drops: Arc::clone(&drops),
            data: vec![0.0; 4].into_boxed_slice(),
            shape: vec![2, 2].into_boxed_slice(),
            strides: Some(vec![2, 1].into_boxed_slice()),
        });
        let data_ptr = ctx.data.as_ptr() as *mut f32;
        let shape_ptr = ctx.shape.as_ptr() as *mut i64;
        let strides_ptr = match ctx.strides.as_ref() {
            Some(strides) => strides.as_ptr() as *mut i64,
            None => ptr::null_mut(),
        };

        let managed = Box::new(DLManagedTensor {
            dl_tensor: DLTensor {
                data: data_ptr as *mut c_void,
                device: DLDevice {
                    device_type: DLDeviceType::Cpu as i32,
                    device_id: 0,
                },
                ndim: 2,
                dtype: DLDataType {
                    code: DLDataTypeCode::Float as u8,
                    bits: 32,
                    lanes: 1,
                },
                shape: shape_ptr,
                strides: strides_ptr,
                byte_offset: 2,
            },
            manager_ctx: Box::into_raw(ctx) as *mut c_void,
            deleter: Some(dlpack_test_deleter),
        });
        let managed_ptr = Box::into_raw(managed);

        let err = unsafe { unwrap_err(Tensor::from_dlpack(managed_ptr)) };
        assert!(matches!(err, TensorError::DlpackError { .. }));
        assert_eq!(drops.load(Ordering::SeqCst), 1);
    }

    #[test]
    fn tensor_to_dlpack_shares_underlying_buffer() {
        let tensor = unwrap_ok(Tensor::from_vec(2, 2, vec![1.0, 2.0, 3.0, 4.0]));
        let ptr = tensor.data.as_ptr();
        let managed = unwrap_ok(tensor.to_dlpack());
        unsafe {
            let dl_tensor = &(*managed).dl_tensor;
            assert_eq!(dl_tensor.data as *mut f32, ptr as *mut f32);
        }
        unsafe {
            drop_exported_state(managed);
        }
    }

    #[test]
    fn tensor_matmul_and_add_work_without_panicking() {
        let a = unwrap_ok(Tensor::from_vec(2, 3, vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]));
        let b = unwrap_ok(Tensor::from_vec(
            3,
            2,
            vec![7.0, 8.0, 9.0, 10.0, 11.0, 12.0],
        ));
        let product = unwrap_ok(a.matmul(&b));
        assert_eq!(product.shape(), (2, 2));
        let expected = unwrap_ok(Tensor::from_vec(2, 2, vec![58.0, 64.0, 139.0, 154.0]));
        assert_eq!(product, expected);

        let addend = unwrap_ok(Tensor::from_vec(2, 2, vec![1.0, 1.0, 1.0, 1.0]));
        let sum = unwrap_ok(product.add(&addend));
        let expected_sum = unwrap_ok(Tensor::from_vec(2, 2, vec![59.0, 65.0, 140.0, 155.0]));
        assert_eq!(sum, expected_sum);
    }

    #[test]
    fn tensor_preserves_zero_sized_axes_for_basic_shape_ops() {
        let empty_rows = unwrap_ok(Tensor::from_vec(0, 3, Vec::new()));
        assert_eq!(empty_rows.shape(), (0, 3));
        assert_eq!(empty_rows.len(), 0);
        assert!(empty_rows.is_empty());
        assert!(empty_rows.data().is_empty());

        let zero_cols = unwrap_ok(Tensor::zeros(2, 0));
        assert_eq!(zero_cols.shape(), (2, 0));
        assert!(zero_cols.data().is_empty());

        let generated = unwrap_ok(Tensor::from_fn(0, 5, |_, _| panic!("generator not called")));
        assert_eq!(generated.shape(), (0, 5));

        let reshaped = unwrap_ok(empty_rows.reshape(3, 0));
        assert_eq!(reshaped.shape(), (3, 0));
        let viewed = unwrap_ok(reshaped.view(0, 3));
        assert_eq!(viewed.shape(), (0, 3));

        let transposed = empty_rows.transpose();
        assert_eq!(transposed.shape(), (3, 0));
        assert!(transposed.data().is_empty());
    }

    #[test]
    fn tensor_zero_sized_axes_flow_through_basic_math() {
        let empty_a = unwrap_ok(Tensor::from_vec(0, 3, Vec::new()));
        let empty_b = unwrap_ok(Tensor::from_vec(0, 3, Vec::new()));
        assert_eq!(unwrap_ok(empty_a.add(&empty_b)).shape(), (0, 3));
        assert_eq!(unwrap_ok(empty_a.sub(&empty_b)).shape(), (0, 3));
        assert_eq!(unwrap_ok(empty_a.scale(2.0)).shape(), (0, 3));
        assert_eq!(unwrap_ok(mean_squared_error(&empty_a, &empty_b)), 0.0);
        assert_eq!(unwrap_ok(empty_a.row_softmax()).shape(), (0, 3));
        let (soft, hard) = unwrap_ok(empty_a.row_softmax_hardmax());
        assert_eq!(soft.shape(), (0, 3));
        assert_eq!(hard.shape(), (0, 3));
        assert!(soft.data().is_empty());
        assert!(hard.data().is_empty());
        let spiral = unwrap_ok(empty_a.row_softmax_hardmax_spiral());
        assert_eq!(spiral.softmax.shape(), (0, 3));
        assert_eq!(spiral.hardmax.shape(), (0, 3));
        assert_eq!(spiral.spiral.shape(), (0, 3));
        assert_eq!(spiral.metrics.average_enrichment, 0.0);
        assert_eq!(spiral.metrics.mean_entropy, 0.0);
        assert_eq!(spiral.metrics.mean_hardmass, 0.0);
        assert_eq!(spiral.metrics.spiral_coherence, 0.0);

        let zero_cols = unwrap_ok(Tensor::from_vec(2, 0, Vec::new()));
        let (soft, hard) = unwrap_ok(zero_cols.row_softmax_hardmax());
        assert_eq!(soft.shape(), (2, 0));
        assert_eq!(hard.shape(), (2, 0));
        assert!(soft.data().is_empty());
        assert!(hard.data().is_empty());
        let spiral = unwrap_ok(zero_cols.row_softmax_hardmax_spiral());
        assert_eq!(spiral.softmax.shape(), (2, 0));
        assert_eq!(spiral.hardmax.shape(), (2, 0));
        assert_eq!(spiral.spiral.shape(), (2, 0));
        assert_eq!(spiral.metrics.average_enrichment, 0.0);
        assert_eq!(spiral.metrics.mean_entropy, 0.0);
        assert_eq!(spiral.metrics.mean_hardmass, 0.0);
        assert_eq!(spiral.metrics.spiral_coherence, 0.0);

        let rhs = unwrap_ok(Tensor::from_vec(3, 2, vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]));
        let product = unwrap_ok(empty_a.matmul(&rhs));
        assert_eq!(product.shape(), (0, 2));
        assert!(product.data().is_empty());

        let lhs = unwrap_ok(Tensor::from_vec(2, 3, vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]));
        let empty_rhs = unwrap_ok(Tensor::from_vec(3, 0, Vec::new()));
        let product = unwrap_ok(lhs.matmul(&empty_rhs));
        assert_eq!(product.shape(), (2, 0));
        assert!(product.data().is_empty());

        let zero_inner_lhs = unwrap_ok(Tensor::from_vec(2, 0, Vec::new()));
        let zero_inner_rhs = unwrap_ok(Tensor::from_vec(0, 3, Vec::new()));
        let product = unwrap_ok(zero_inner_lhs.matmul(&zero_inner_rhs));
        assert_eq!(product.shape(), (2, 3));
        assert_eq!(product.data(), &[0.0; 6]);
    }

    #[test]
    fn tensor_cpu_elementwise_and_reduction_meta_reports_backend() {
        let _lock = observer_lock();
        let events = Arc::new(Mutex::new(Vec::new()));
        let captured = events.clone();
        let previous = crate::set_thread_meta_observer(Some(Arc::new(move |event| {
            captured
                .lock()
                .unwrap()
                .push((event.op_name, event.data.clone()));
        })));

        let a = unwrap_ok(Tensor::from_vec(2, 2, vec![1.0, -2.0, 3.0, -4.0]));
        let b = unwrap_ok(Tensor::from_vec(2, 2, vec![0.5, 1.5, -2.0, 0.25]));
        let _ = unwrap_ok(a.add(&b));
        let _ = unwrap_ok(a.sub(&b));
        let _ = unwrap_ok(a.scale(0.5));
        let _ = unwrap_ok(a.hadamard(&b));
        let mut inplace = a.clone();
        unwrap_ok(inplace.add_scaled(&b, -0.25));
        unwrap_ok(inplace.add_row_inplace(&[0.1, -0.2]));
        inplace.relu_inplace();
        inplace.gelu_inplace();
        let _ = inplace.transpose();
        let _ = unwrap_ok(inplace.reshape(1, 4));
        let _ = inplace.sum_axis0();
        let _ = inplace.sum_axis1();
        let _ = unwrap_ok(Tensor::cat_rows(&[a.clone(), b.clone()]));
        let _ = unwrap_ok(mean_squared_error(&a, &b));
        crate::set_thread_meta_observer(previous);

        let events = events.lock().unwrap();
        let find = |op_name: &'static str| {
            events
                .iter()
                .find(|(observed, _)| *observed == op_name)
                .unwrap_or_else(|| panic!("{op_name} metadata event"))
        };
        for op_name in [
            "add",
            "sub",
            "scale",
            "hadamard",
            "add_scaled",
            "add_row_inplace",
            "relu_inplace",
            "gelu_inplace",
            "transpose",
            "reshape",
            "sum_axis0",
            "sum_axis0_scaled",
            "sum_axis1",
            "cat_rows",
            "mean_squared_error",
        ] {
            let (_, data) = find(op_name);
            if op_name == "reshape" {
                assert_eq!(data["backend"], "view");
                assert_eq!(data["kernel"], "metadata");
                assert_eq!(data["zero_copy"], true);
            } else if op_name == "mean_squared_error" {
                assert_eq!(data["backend"], "composite");
                assert_eq!(data["kernel"], "tensor_util.mean_squared_error");
            } else {
                assert_eq!(data["backend"], "cpu");
                assert_eq!(data["kernel"], "scalar");
            }
            assert_eq!(data["requested_backend"], "auto");
        }

        let (_, scale) = find("scale");
        assert_eq!(scale["kind"], "elementwise");
        assert_eq!(scale["scale"], 0.5);
        let (_, add_scaled) = find("add_scaled");
        assert_eq!(add_scaled["kind"], "elementwise_inplace");
        assert_eq!(add_scaled["scale"], -0.25);
        let (_, sum_axis0) = find("sum_axis0");
        assert_eq!(sum_axis0["kind"], "reduction");
        assert_eq!(sum_axis0["axis"], 0);
        assert_eq!(sum_axis0["output_rows"], 1);
        assert_eq!(sum_axis0["output_cols"], 2);
        let (_, sum_axis0_scaled) = find("sum_axis0_scaled");
        assert_eq!(sum_axis0_scaled["kind"], "reduction");
        assert_eq!(sum_axis0_scaled["axis"], 0);
        assert_eq!(sum_axis0_scaled["scale"], 0.25);
        let (_, cat_rows) = find("cat_rows");
        assert_eq!(cat_rows["kind"], "copy");
        assert_eq!(cat_rows["inputs"], 2);
        assert_eq!(cat_rows["output_rows"], 4);
        let (_, mse) = find("mean_squared_error");
        assert_eq!(mse["kind"], "reduction");
        assert_eq!(mse["reduction"], "mean");
        assert_eq!(mse["reduction_backend"], "auto");
        assert_eq!(mse["output_values"], 1);
    }

    #[test]
    fn tensor_add_rejects_overflowing_output() {
        let lhs = unwrap_ok(Tensor::from_vec(1, 1, vec![f32::MAX]));
        let rhs = unwrap_ok(Tensor::from_vec(1, 1, vec![f32::MAX]));

        let err = lhs.add(&rhs).unwrap_err();

        assert!(matches!(
            err,
            TensorError::NonFiniteValue {
                label: "add_output",
                value,
            } if value.is_infinite()
        ));
    }

    #[test]
    fn tensor_sub_rejects_overflowing_output() {
        let lhs = unwrap_ok(Tensor::from_vec(1, 1, vec![-f32::MAX]));
        let rhs = unwrap_ok(Tensor::from_vec(1, 1, vec![f32::MAX]));

        let err = lhs.sub(&rhs).unwrap_err();

        assert!(matches!(
            err,
            TensorError::NonFiniteValue {
                label: "sub_output",
                value,
            } if value.is_infinite()
        ));
    }

    #[test]
    fn tensor_hadamard_rejects_overflowing_output() {
        let lhs = unwrap_ok(Tensor::from_vec(1, 1, vec![2.0]));
        let rhs = unwrap_ok(Tensor::from_vec(1, 1, vec![f32::MAX]));

        let err = lhs.hadamard(&rhs).unwrap_err();

        assert!(matches!(
            err,
            TensorError::NonFiniteValue {
                label: "hadamard_output",
                value,
            } if value.is_infinite()
        ));
    }

    #[test]
    fn tensor_scale_rejects_non_finite_factor_on_empty_tensor() {
        let tensor = unwrap_ok(Tensor::from_vec(0, 3, Vec::new()));
        let err = tensor.scale(f32::INFINITY).unwrap_err();

        assert!(matches!(
            err,
            TensorError::NonFiniteValue {
                label: "scale_factor",
                value,
            } if value.is_infinite()
        ));
    }

    #[test]
    fn tensor_scale_rejects_overflowing_output() {
        let tensor = unwrap_ok(Tensor::from_vec(1, 1, vec![2.0]));
        let err = tensor.scale(f32::MAX).unwrap_err();

        assert!(matches!(
            err,
            TensorError::NonFiniteValue {
                label: "scale_output",
                value,
            } if value.is_infinite()
        ));
    }

    #[test]
    fn tensor_add_scaled_rejects_non_finite_factor_on_empty_tensor() {
        let mut lhs = unwrap_ok(Tensor::from_vec(0, 3, Vec::new()));
        let rhs = unwrap_ok(Tensor::from_vec(0, 3, Vec::new()));
        let err = lhs.add_scaled(&rhs, f32::NAN).unwrap_err();

        assert!(matches!(
            err,
            TensorError::NonFiniteValue {
                label: "add_scaled_factor",
                value,
            } if value.is_nan()
        ));
    }

    #[test]
    fn tensor_add_scaled_rejects_overflowing_delta_without_mutating_lhs() {
        let mut lhs = unwrap_ok(Tensor::zeros(1, 1));
        let rhs = unwrap_ok(Tensor::from_vec(1, 1, vec![2.0]));
        let before = lhs.clone();

        let err = lhs.add_scaled(&rhs, f32::MAX).unwrap_err();

        assert!(matches!(
            err,
            TensorError::NonFiniteValue {
                label: "add_scaled_delta",
                value,
            } if value.is_infinite()
        ));
        assert_eq!(lhs, before);
    }

    #[test]
    fn tensor_add_scaled_rejects_overflowing_output_without_mutating_lhs() {
        let mut lhs = unwrap_ok(Tensor::from_vec(1, 1, vec![f32::MAX]));
        let rhs = unwrap_ok(Tensor::from_vec(1, 1, vec![0.5]));
        let before = lhs.clone();

        let err = lhs.add_scaled(&rhs, f32::MAX).unwrap_err();

        assert!(matches!(
            err,
            TensorError::NonFiniteValue {
                label: "add_scaled_output",
                value,
            } if value.is_infinite()
        ));
        assert_eq!(lhs, before);
    }

    #[test]
    fn tensor_add_row_rejects_non_finite_bias_on_empty_tensor() {
        let mut tensor = unwrap_ok(Tensor::from_vec(0, 2, Vec::new()));
        let err = tensor.add_row_inplace(&[0.0, f32::NAN]).unwrap_err();

        assert!(matches!(
            err,
            TensorError::NonFiniteValue {
                label: "add_row_bias",
                value,
            } if value.is_nan()
        ));
    }

    #[test]
    fn tensor_add_row_rejects_overflowing_output_without_mutating_lhs() {
        let mut tensor = unwrap_ok(Tensor::from_vec(1, 2, vec![f32::MAX, 1.0]));
        let before = tensor.clone();

        let err = tensor.add_row_inplace(&[f32::MAX, 0.0]).unwrap_err();

        assert!(matches!(
            err,
            TensorError::NonFiniteValue {
                label: "add_row_output",
                value,
            } if value.is_infinite()
        ));
        assert_eq!(tensor, before);
    }

    #[test]
    fn tensor_mean_squared_error_rejects_non_finite_prediction() {
        let prediction = unwrap_ok(Tensor::from_vec(1, 1, vec![f32::INFINITY]));
        let target = unwrap_ok(Tensor::zeros(1, 1));

        let err = mean_squared_error(&prediction, &target).unwrap_err();

        assert!(matches!(
            err,
            TensorError::NonFiniteValue {
                label: "mse_prediction",
                value,
            } if value.is_infinite()
        ));
    }

    #[test]
    fn tensor_mean_squared_error_rejects_overflowing_square() {
        let prediction = unwrap_ok(Tensor::from_vec(1, 1, vec![f32::MAX]));
        let target = unwrap_ok(Tensor::zeros(1, 1));

        let err = mean_squared_error(&prediction, &target).unwrap_err();

        assert!(matches!(
            err,
            TensorError::NonFiniteValue {
                label: "mse_squared_diff",
                value,
            } if value.is_infinite()
        ));
    }

    #[test]
    fn linear_model_train_batch_rejects_overflowing_loss() {
        let mut model = unwrap_ok(LinearModel::new(1, 1));
        let input = unwrap_ok(Tensor::zeros(1, 1));
        let target = unwrap_ok(Tensor::from_vec(1, 1, vec![f32::MAX]));
        let weights_before = model.weights().clone();
        let bias_before = model.bias().to_vec();

        let err = model.train_batch(&input, &target, 0.0).unwrap_err();

        assert!(matches!(
            err,
            TensorError::NonFiniteValue {
                label: "linear_model_mse_squared_diff",
                value,
            } if value.is_infinite()
        ));
        assert_eq!(*model.weights(), weights_before);
        assert_eq!(model.bias(), bias_before.as_slice());
    }

    #[test]
    fn linear_model_train_batch_with_backend_emits_explicit_backend_meta() {
        let _lock = observer_lock();
        let events = Arc::new(Mutex::new(Vec::new()));
        let captured = events.clone();
        let previous = crate::set_thread_meta_observer(Some(Arc::new(move |event| {
            captured
                .lock()
                .unwrap()
                .push((event.op_name, event.data.clone()));
        })));

        let inputs = unwrap_ok(Tensor::from_vec(2, 1, vec![0.0, 1.0]));
        let targets = unwrap_ok(Tensor::from_vec(2, 1, vec![1.0, 3.0]));
        let mut model = unwrap_ok(LinearModel::new(1, 1));
        let loss = unwrap_ok(model.train_batch_with_backend(
            &inputs,
            &targets,
            0.1,
            MatmulBackend::CpuNaive,
            TensorUtilBackend::Cpu,
        ));
        crate::set_thread_meta_observer(previous);

        assert!(loss.is_finite());
        let events = events.lock().unwrap();
        let prepacked_bias = events
            .iter()
            .find(|(op_name, _)| *op_name == "matmul_prepacked_bias")
            .expect("linear model forward prepacked-bias metadata event");
        assert_eq!(prepacked_bias.1["requested_backend"], "naive");
        let squared = events
            .iter()
            .find(|(op_name, _)| *op_name == "hadamard")
            .expect("linear model squared-diff metadata event");
        assert_eq!(squared.1["backend"], "cpu");
        assert_eq!(squared.1["requested_backend"], "cpu");
        let grad_w = events
            .iter()
            .find(|(op_name, _)| *op_name == "matmul_lhs_transpose_scaled")
            .expect("linear model weight-gradient metadata event");
        assert_eq!(grad_w.1["requested_backend"], "naive");
        let grad_b = events
            .iter()
            .find(|(op_name, _)| *op_name == "sum_axis0_scaled")
            .expect("linear model bias-gradient metadata event");
        assert_eq!(grad_b.1["backend"], "cpu");
        assert_eq!(grad_b.1["requested_backend"], "cpu");
        let weight_update = events
            .iter()
            .find(|(op_name, _)| *op_name == "add_scaled")
            .expect("linear model weight-update metadata event");
        assert_eq!(weight_update.1["backend"], "cpu");
        assert_eq!(weight_update.1["requested_backend"], "cpu");
    }

    #[test]
    fn tensor_try_sum_axis0_rejects_overflowing_output() {
        let tensor = unwrap_ok(Tensor::from_vec(2, 1, vec![f32::MAX, f32::MAX]));

        let err = tensor.try_sum_axis0().unwrap_err();

        assert!(matches!(
            err,
            TensorError::NonFiniteValue {
                label: "sum_axis0_output",
                value,
            } if value.is_infinite()
        ));
    }

    #[test]
    fn tensor_max_axis0_backward_splits_ties_and_conserves_each_column_gradient() {
        let tensor = unwrap_ok(Tensor::from_vec(3, 2, vec![3.0, 2.0, 3.0, 1.0, 0.0, 2.0]));
        let gradient = unwrap_ok(Tensor::from_vec(1, 2, vec![0.6, -0.4]));

        let maxima = unwrap_ok(tensor.try_max_axis0_with_backend(TensorUtilBackend::Cpu));
        let backward = unwrap_ok(
            tensor.try_max_axis0_backward_with_backend(&gradient, TensorUtilBackend::Cpu),
        );

        assert_eq!(maxima, vec![3.0, 2.0]);
        assert_eq!(backward.data(), &[0.3, -0.2, 0.3, 0.0, 0.0, -0.2]);
        for col in 0..2 {
            let propagated = (0..3)
                .map(|row| backward.data()[row * 2 + col])
                .sum::<f32>();
            assert!((propagated - gradient.data()[col]).abs() < 1.0e-6);
        }
    }

    #[test]
    fn tensor_axis0_reductions_preserve_logical_values_for_column_major_inputs() {
        let row_major = unwrap_ok(Tensor::from_vec(3, 2, vec![3.0, 2.0, 3.0, 1.0, 0.0, 2.0]));
        let column_major = unwrap_ok(row_major.to_layout(Layout::ColMajor));
        let gradient = unwrap_ok(Tensor::from_vec(1, 2, vec![0.6, -0.4]));

        let maxima = unwrap_ok(column_major.try_max_axis0_with_backend(TensorUtilBackend::Cpu));
        let backward = unwrap_ok(
            column_major.try_max_axis0_backward_with_backend(&gradient, TensorUtilBackend::Cpu),
        );

        assert_eq!(maxima, vec![3.0, 2.0]);
        assert_eq!(backward.data(), &[0.3, -0.2, 0.3, 0.0, 0.0, -0.2]);
        assert_eq!(
            unwrap_ok(column_major.try_sum_axis0_with_backend(TensorUtilBackend::Cpu)),
            vec![6.0, 5.0]
        );
        assert_eq!(
            unwrap_ok(column_major.try_sum_axis0_scaled_with_backend(0.5, TensorUtilBackend::Cpu)),
            vec![3.0, 2.5]
        );
    }

    #[test]
    fn tensor_add_row_preserves_logical_values_for_column_major_inputs() {
        let row_major = unwrap_ok(Tensor::from_vec(
            2,
            3,
            vec![1.0, 2.0, 3.0, -1.0, -2.0, -3.0],
        ));
        let mut expected = row_major.clone();
        unwrap_ok(expected.add_row_inplace_with_backend(&[0.5, -1.0, 2.0], TensorUtilBackend::Cpu));
        let mut column_major = unwrap_ok(row_major.to_layout(Layout::ColMajor));

        unwrap_ok(
            column_major.add_row_inplace_with_backend(&[0.5, -1.0, 2.0], TensorUtilBackend::Cpu),
        );

        assert_eq!(column_major.layout(), Layout::RowMajor);
        assert_eq!(column_major.data(), expected.data());
        assert_eq!(column_major.data(), &[1.5, 1.0, 5.0, -0.5, -3.0, -1.0]);
    }

    #[test]
    fn tensor_max_axis0_backward_matches_finite_differences_at_unique_maxima() {
        let values = vec![1.0, -2.0, 3.0, 0.5, -1.0, 4.0];
        let tensor = unwrap_ok(Tensor::from_vec(3, 2, values.clone()));
        let gradient = unwrap_ok(Tensor::from_vec(1, 2, vec![0.7, -0.4]));
        let analytic = unwrap_ok(
            tensor.try_max_axis0_backward_with_backend(&gradient, TensorUtilBackend::Cpu),
        );
        let epsilon = 1.0e-3;

        for index in 0..values.len() {
            let mut plus = values.clone();
            let mut minus = values.clone();
            plus[index] += epsilon;
            minus[index] -= epsilon;
            let plus = unwrap_ok(Tensor::from_vec(3, 2, plus));
            let minus = unwrap_ok(Tensor::from_vec(3, 2, minus));
            let plus_objective = unwrap_ok(plus.try_max_axis0())
                .iter()
                .zip(gradient.data())
                .map(|(value, grad)| value * grad)
                .sum::<f32>();
            let minus_objective = unwrap_ok(minus.try_max_axis0())
                .iter()
                .zip(gradient.data())
                .map(|(value, grad)| value * grad)
                .sum::<f32>();
            let numerical = (plus_objective - minus_objective) / (2.0 * epsilon);
            assert!(
                (analytic.data()[index] - numerical).abs() < 1.0e-3,
                "gradient mismatch at {index}: analytic={}, numerical={numerical}",
                analytic.data()[index]
            );
        }
    }

    #[test]
    fn tensor_max_axis0_fails_closed_for_invalid_numeric_inputs() {
        let empty_rows = unwrap_ok(Tensor::from_vec(0, 2, Vec::new()));
        assert!(matches!(
            empty_rows.try_max_axis0(),
            Err(TensorError::EmptyInput("max_axis0_rows"))
        ));

        let non_finite = unwrap_ok(Tensor::from_vec(1, 2, vec![f32::NAN, 1.0]));
        assert!(matches!(
            non_finite.try_max_axis0(),
            Err(TensorError::NonFiniteValue {
                label: "max_axis0_input",
                ..
            })
        ));

        let tensor = unwrap_ok(Tensor::from_vec(2, 2, vec![1.0, 2.0, 3.0, 4.0]));
        let non_finite_gradient = unwrap_ok(Tensor::from_vec(1, 2, vec![0.5, f32::INFINITY]));
        assert!(matches!(
            tensor
                .try_max_axis0_backward_with_backend(&non_finite_gradient, TensorUtilBackend::Cpu),
            Err(TensorError::NonFiniteValue {
                label: "max_axis0_backward_gradient",
                ..
            })
        ));

        let zero_columns = unwrap_ok(Tensor::from_vec(3, 0, Vec::new()));
        let zero_gradient = unwrap_ok(Tensor::from_vec(1, 0, Vec::new()));
        assert!(unwrap_ok(zero_columns.try_max_axis0()).is_empty());
        assert_eq!(
            unwrap_ok(
                zero_columns
                    .try_max_axis0_backward_with_backend(&zero_gradient, TensorUtilBackend::Cpu)
            )
            .shape(),
            (3, 0)
        );
    }

    #[test]
    fn tensor_max_axis0_emits_typed_execution_receipts() {
        let _lock = observer_lock();
        let events = Arc::new(Mutex::new(Vec::new()));
        let captured = events.clone();
        let previous = crate::set_thread_meta_observer(Some(Arc::new(move |event| {
            captured
                .lock()
                .unwrap()
                .push((event.op_name, event.data.clone()));
        })));
        let tensor = unwrap_ok(Tensor::from_vec(2, 2, vec![1.0, 4.0, 3.0, 2.0]));
        let gradient = unwrap_ok(Tensor::from_vec(1, 2, vec![0.5, -0.25]));

        let _ = unwrap_ok(tensor.try_max_axis0_with_backend(TensorUtilBackend::Cpu));
        let _ = unwrap_ok(
            tensor.try_max_axis0_backward_with_backend(&gradient, TensorUtilBackend::Cpu),
        );
        crate::set_thread_meta_observer(previous);

        let events = events.lock().unwrap();
        for operation in ["max_axis0", "max_axis0_backward"] {
            let event = events
                .iter()
                .find(|(name, data)| *name == operation && data["event_phase"] == "completed")
                .unwrap_or_else(|| panic!("missing completed {operation} receipt"));
            assert_eq!(
                event.1["semantic_owner"],
                crate::execution::TENSOR_EXECUTION_RECEIPT_SEMANTIC_OWNER
            );
            assert_eq!(event.1["execution_receipt"]["operation"], operation);
            assert_eq!(
                event.1["execution_receipt"]["workload"]["operation"],
                operation
            );
            assert_eq!(event.1["execution_receipt"]["executed_backend"], "cpu");
        }
    }

    #[test]
    fn tensor_linear_readout_utilities_emit_typed_execution_receipts() {
        let _lock = observer_lock();
        let events = Arc::new(Mutex::new(Vec::new()));
        let captured = events.clone();
        let previous = crate::set_thread_meta_observer(Some(Arc::new(move |event| {
            captured
                .lock()
                .unwrap()
                .push((event.op_name, event.data.clone()));
        })));
        let tensor = unwrap_ok(Tensor::from_vec(2, 2, vec![1.0, 4.0, 3.0, 2.0]));
        let mut biased = tensor.clone();

        unwrap_ok(biased.add_row_inplace_with_backend(&[0.5, -0.25], TensorUtilBackend::Cpu));
        let _ = unwrap_ok(tensor.try_sum_axis0_with_backend(TensorUtilBackend::Cpu));
        let _ = unwrap_ok(tensor.try_sum_axis0_scaled_with_backend(0.5, TensorUtilBackend::Cpu));
        crate::set_thread_meta_observer(previous);

        let events = events.lock().unwrap();
        for (operation, workload_operation) in [
            ("add_row_inplace", "add_row"),
            ("sum_axis0", "sum_axis0"),
            ("sum_axis0_scaled", "sum_axis0_scaled"),
        ] {
            let event = events
                .iter()
                .find(|(name, data)| *name == operation && data["event_phase"] == "completed")
                .unwrap_or_else(|| panic!("missing completed {operation} receipt"));
            assert_eq!(
                event.1["semantic_owner"],
                crate::execution::TENSOR_EXECUTION_RECEIPT_SEMANTIC_OWNER
            );
            assert_eq!(event.1["execution_receipt"]["operation"], operation);
            assert_eq!(
                event.1["execution_receipt"]["workload"]["operation"],
                workload_operation
            );
            assert_eq!(event.1["execution_receipt"]["executed_backend"], "cpu");
        }
    }

    #[test]
    fn tensor_axis0_sum_distinguishes_nonempty_identity_from_empty_output() {
        let _lock = observer_lock();
        let events = Arc::new(Mutex::new(Vec::new()));
        let captured = events.clone();
        let previous = crate::set_thread_meta_observer(Some(Arc::new(move |event| {
            captured
                .lock()
                .unwrap()
                .push((event.op_name, event.data.clone()));
        })));
        let zero_rows = unwrap_ok(Tensor::from_vec(0, 2, Vec::new()));
        let zero_cols = unwrap_ok(Tensor::from_vec(3, 0, Vec::new()));

        assert_eq!(
            unwrap_ok(zero_rows.try_sum_axis0_with_backend(TensorUtilBackend::Cpu)),
            vec![0.0, 0.0]
        );
        assert!(unwrap_ok(zero_cols.try_sum_axis0_with_backend(TensorUtilBackend::Cpu)).is_empty());
        crate::set_thread_meta_observer(previous);

        let events = events.lock().unwrap();
        let receipts = events
            .iter()
            .filter(|(name, data)| *name == "sum_axis0" && data["event_phase"] == "completed")
            .map(|(_, data)| &data["execution_receipt"])
            .collect::<Vec<_>>();
        assert_eq!(receipts.len(), 2);
        assert_eq!(receipts[0]["route_status"], "direct");
        assert_eq!(receipts[0]["executed_backend"], "cpu");
        assert_eq!(receipts[1]["route_status"], "no_op");
        assert!(receipts[1].get("executed_backend").is_none());
    }

    #[test]
    #[should_panic(expected = "sum_axis0 failed")]
    fn infallible_sum_wrapper_does_not_reconstruct_invalid_cpu_results() {
        let tensor = unwrap_ok(Tensor::from_vec(1, 2, vec![1.0, f32::NAN]));

        let _ = tensor.sum_axis0();
    }

    #[test]
    #[should_panic(expected = "sum_axis0_scaled failed")]
    fn infallible_sum_wrapper_cannot_bypass_an_active_exact_workload_plan() {
        let workload = TensorExecutionWorkload::TensorUtil {
            operation: TensorUtilOperation::SumAxis0,
            rows: 2,
            cols: 2,
        };
        let binding = unwrap_ok(
            crate::execution::TensorExecutionPlanBinding::try_new_with_workloads(
                [0xa5; 32],
                [TensorExecutionBackend::Cpu; 6],
                [workload],
                spiral_config::execution::AcceleratorFallback::Allow,
                1024,
            ),
        );
        let _plan = crate::execution::push_execution_plan_binding(binding);
        let tensor = unwrap_ok(Tensor::from_vec(2, 2, vec![1.0, 2.0, 3.0, 4.0]));

        let _ = tensor.sum_axis0_scaled_with_backend(0.5, TensorUtilBackend::Cpu);
    }

    #[test]
    fn tensor_try_sum_axis0_scaled_rejects_non_finite_factor_on_empty_tensor() {
        let tensor = unwrap_ok(Tensor::from_vec(0, 2, Vec::new()));

        let err = tensor
            .try_sum_axis0_scaled_with_backend(f32::NAN, TensorUtilBackend::Cpu)
            .unwrap_err();

        assert!(matches!(
            err,
            TensorError::NonFiniteValue {
                label: "sum_axis0_scaled_factor",
                value,
            } if value.is_nan()
        ));
    }

    #[test]
    fn tensor_try_sum_axis0_scaled_rejects_overflowing_output() {
        let tensor = unwrap_ok(Tensor::from_vec(1, 1, vec![2.0]));

        let err = tensor
            .try_sum_axis0_scaled_with_backend(f32::MAX, TensorUtilBackend::Cpu)
            .unwrap_err();

        assert!(matches!(
            err,
            TensorError::NonFiniteValue {
                label: "sum_axis0_scaled_output",
                value,
            } if value.is_infinite()
        ));
    }

    #[test]
    fn tensor_try_sum_axis1_rejects_overflowing_output() {
        let tensor = unwrap_ok(Tensor::from_vec(1, 2, vec![f32::MAX, f32::MAX]));

        let err = tensor.try_sum_axis1().unwrap_err();

        assert!(matches!(
            err,
            TensorError::NonFiniteValue {
                label: "sum_axis1_output",
                value,
            } if value.is_infinite()
        ));
    }

    #[test]
    fn tensor_hyperbolic_diagnostics_meta_reports_backend() {
        let _lock = observer_lock();
        let events = Arc::new(Mutex::new(Vec::new()));
        let captured = events.clone();
        let previous = crate::set_thread_meta_observer(Some(Arc::new(move |event| {
            captured
                .lock()
                .unwrap()
                .push((event.op_name, event.data.clone()));
        })));

        let tensor = unwrap_ok(Tensor::from_vec(2, 2, vec![0.25, -0.5, 0.75, 0.0]));
        let _ = tensor.squared_l2_norm();
        let _ = tensor.sum_abs();
        let projected = unwrap_ok(tensor.project_to_poincare(-1.0));
        let _ = unwrap_ok(projected.hyperbolic_distance(&projected, -1.0));
        crate::set_thread_meta_observer(previous);

        let events = events.lock().unwrap();
        let find = |op_name: &'static str| {
            events
                .iter()
                .find(|(observed, _)| *observed == op_name)
                .unwrap_or_else(|| panic!("{op_name} metadata event"))
        };

        let (_, l2) = find("squared_l2_norm");
        assert_eq!(l2["backend"], "cpu");
        assert_eq!(l2["requested_backend"], "auto");
        assert_eq!(l2["kind"], "diagnostic_reduction");
        assert_eq!(l2["reduction"], "sum_squares");
        assert_eq!(l2["output_rows"], 1);
        assert_eq!(l2["output_cols"], 1);
        assert!(l2["result"].as_f64().unwrap_or(0.0) > 0.0);

        let (_, l1) = find("sum_abs");
        assert_eq!(l1["backend"], "cpu");
        assert_eq!(l1["requested_backend"], "auto");
        assert_eq!(l1["kind"], "diagnostic_reduction");
        assert_eq!(l1["reduction"], "sum_abs");
        assert_eq!(l1["output_rows"], 1);
        assert_eq!(l1["output_cols"], 1);
        assert!(l1["result"].as_f64().unwrap_or(0.0) > 0.0);

        let (_, projection) = find("project_to_poincare");
        assert_eq!(projection["backend"], "cpu");
        assert_eq!(projection["kind"], "hyperbolic_projection");
        assert_eq!(projection["curvature"], -1.0);
        assert_eq!(projection["nonzero_rows"], 2);
        assert_eq!(projection["output_rows"], 2);
        assert_eq!(projection["output_cols"], 2);
        assert!(projection["max_row_l2"].as_f64().unwrap_or(0.0) > 0.0);

        let (_, distance) = find("hyperbolic_distance");
        assert_eq!(distance["backend"], "cpu");
        assert_eq!(distance["kind"], "hyperbolic_distance");
        assert_eq!(distance["rhs_rows"], 2);
        assert_eq!(distance["rhs_cols"], 2);
        assert_eq!(distance["output_values"], 1);
        assert!(distance["distance"].as_f64().unwrap_or(-1.0) >= 0.0);
    }

    #[test]
    fn scaled_dot_attention_zero_sequence_preserves_shape_and_meta() {
        let _lock = observer_lock();
        let events = Arc::new(Mutex::new(Vec::new()));
        let captured = events.clone();
        let previous = crate::set_thread_meta_observer(Some(Arc::new(move |event| {
            captured
                .lock()
                .unwrap()
                .push((event.op_name, event.data.clone()));
        })));

        let queries = unwrap_ok(Tensor::from_vec(0, 4, Vec::new()));
        let keys = unwrap_ok(Tensor::from_vec(0, 4, Vec::new()));
        let values = unwrap_ok(Tensor::from_vec(0, 4, Vec::new()));
        let z_bias = unwrap_ok(Tensor::from_vec(2, 0, Vec::new()));
        let attn_bias = unwrap_ok(Tensor::from_vec(0, 0, Vec::new()));
        let output = unwrap_ok(queries.scaled_dot_attention_with_backend(
            &keys,
            &values,
            2,
            0,
            0.5,
            Some(&z_bias),
            Some(&attn_bias),
            AttentionBackend::Cpu,
        ));
        crate::set_thread_meta_observer(previous);

        assert_eq!(output.shape(), (0, 4));
        assert!(output.data().is_empty());
        let events = events.lock().unwrap();
        let attention = events
            .iter()
            .find(|(op_name, data)| {
                *op_name == "scaled_dot_attention"
                    && data["contexts"] == 2
                    && data["sequence"] == 0
                    && data["head_dim"] == 4
            })
            .expect("empty scaled attention metadata event");
        assert!(attention.1.get("backend").is_none());
        assert_eq!(attention.1["requested_backend"], "cpu");
        assert_eq!(attention.1["route_status"], "no_op");
        assert_eq!(attention.1["event_phase"], "completed");
        assert_eq!(attention.1["execution_receipt"]["route_status"], "no_op");
        assert!(attention.1["execution_receipt"]
            .get("executed_backend")
            .is_none());
        assert_eq!(attention.1["flags"]["empty"], true);
        assert_eq!(attention.1["flags"]["use_z_bias"], true);
        assert_eq!(attention.1["flags"]["use_attn_bias"], true);
    }

    #[test]
    fn scaled_dot_attention_zero_head_dim_preserves_shape() {
        let queries = unwrap_ok(Tensor::from_vec(3, 0, Vec::new()));
        let keys = unwrap_ok(Tensor::from_vec(3, 0, Vec::new()));
        let values = unwrap_ok(Tensor::from_vec(3, 0, Vec::new()));

        let output = unwrap_ok(queries.scaled_dot_attention_with_backend(
            &keys,
            &values,
            1,
            3,
            1.0,
            None,
            None,
            AttentionBackend::Auto,
        ));

        assert_eq!(output.shape(), (3, 0));
        assert!(output.data().is_empty());
    }

    #[test]
    fn scaled_dot_attention_rejects_non_finite_scale_on_empty_output() {
        let queries = unwrap_ok(Tensor::from_vec(0, 4, Vec::new()));
        let keys = unwrap_ok(Tensor::from_vec(0, 4, Vec::new()));
        let values = unwrap_ok(Tensor::from_vec(0, 4, Vec::new()));

        let err = unwrap_err(queries.scaled_dot_attention_with_backend(
            &keys,
            &values,
            2,
            0,
            f32::NAN,
            None,
            None,
            AttentionBackend::Cpu,
        ));

        assert!(matches!(
            err,
            TensorError::NonFiniteValue {
                label: "scaled_dot_attention_scale",
                value,
            } if value.is_nan()
        ));
    }

    #[test]
    fn scaled_dot_attention_rejects_non_finite_bias_on_empty_head_dim() {
        let queries = unwrap_ok(Tensor::from_vec(2, 0, Vec::new()));
        let keys = unwrap_ok(Tensor::from_vec(2, 0, Vec::new()));
        let values = unwrap_ok(Tensor::from_vec(2, 0, Vec::new()));
        let z_bias = unwrap_ok(Tensor::from_vec(1, 2, vec![0.0, f32::NAN]));

        let err = unwrap_err(queries.scaled_dot_attention_with_backend(
            &keys,
            &values,
            1,
            2,
            1.0,
            Some(&z_bias),
            None,
            AttentionBackend::Cpu,
        ));

        assert!(matches!(
            err,
            TensorError::NonFiniteValue {
                label: "scaled_dot_attention_z_bias",
                value,
            } if value.is_nan()
        ));
    }

    #[test]
    fn scaled_dot_attention_rejects_non_finite_attention_bias() {
        let queries = unwrap_ok(Tensor::from_vec(1, 1, vec![0.0]));
        let keys = unwrap_ok(Tensor::from_vec(1, 1, vec![0.0]));
        let values = unwrap_ok(Tensor::from_vec(1, 1, vec![0.0]));
        let attn_bias = unwrap_ok(Tensor::from_vec(1, 1, vec![f32::INFINITY]));

        let err = unwrap_err(queries.scaled_dot_attention_with_backend(
            &keys,
            &values,
            1,
            1,
            1.0,
            None,
            Some(&attn_bias),
            AttentionBackend::Cpu,
        ));

        assert!(matches!(
            err,
            TensorError::NonFiniteValue {
                label: "scaled_dot_attention_attn_bias",
                value,
            } if value.is_infinite()
        ));
    }

    #[test]
    fn scaled_dot_attention_rejects_overflowing_cpu_dot_product() {
        let queries = unwrap_ok(Tensor::from_vec(1, 1, vec![f32::MAX]));
        let keys = unwrap_ok(Tensor::from_vec(1, 1, vec![2.0]));
        let values = unwrap_ok(Tensor::from_vec(1, 1, vec![1.0]));

        let err = unwrap_err(queries.scaled_dot_attention_with_backend(
            &keys,
            &values,
            1,
            1,
            1.0,
            None,
            None,
            AttentionBackend::Cpu,
        ));

        assert!(matches!(
            err,
            TensorError::NonFiniteValue {
                label: "scaled_dot_attention_dot",
                value,
            } if value.is_infinite()
        ));
    }

    #[test]
    fn layer_norm_empty_rows_preserve_shape_and_meta() {
        let _lock = observer_lock();
        let events = Arc::new(Mutex::new(Vec::new()));
        let captured = events.clone();
        let previous = crate::set_thread_meta_observer(Some(Arc::new(move |event| {
            captured
                .lock()
                .unwrap()
                .push((event.op_name, event.data.clone()));
        })));

        let input = unwrap_ok(Tensor::from_vec(0, 3, Vec::new()));
        let residual = unwrap_ok(Tensor::from_vec(0, 3, Vec::new()));
        let gamma = unwrap_ok(Tensor::from_vec(1, 3, vec![1.0, 1.0, 1.0]));
        let beta = unwrap_ok(Tensor::zeros(1, 3));
        let output = unwrap_ok(input.layer_norm_affine_add_with_backend(
            &residual,
            &gamma,
            &beta,
            1.0e-5,
            LayerNormBackend::Cpu,
        ));
        crate::set_thread_meta_observer(previous);

        assert_eq!(output.shape(), (0, 3));
        assert!(output.data().is_empty());
        let events = events.lock().unwrap();
        let layer_norm = events
            .iter()
            .find(|(op_name, data)| {
                *op_name == "layer_norm" && data["rows"] == 0 && data["cols"] == 3
            })
            .expect("empty layer_norm metadata event");
        assert!(layer_norm.1.get("backend").is_none());
        assert_eq!(layer_norm.1["requested_backend"], "cpu");
        assert_eq!(layer_norm.1["route_status"], "no_op");
        assert_eq!(layer_norm.1["event_phase"], "completed");
        assert_eq!(layer_norm.1["execution_receipt"]["route_status"], "no_op");
        assert!(layer_norm.1["execution_receipt"]
            .get("executed_backend")
            .is_none());
        assert_eq!(layer_norm.1["flags"]["empty"], true);
        assert_eq!(layer_norm.1["flags"]["use_residual"], true);
    }

    #[test]
    fn layer_norm_rejects_non_finite_affine_on_empty_rows() {
        let input = unwrap_ok(Tensor::from_vec(0, 3, Vec::new()));
        let gamma = unwrap_ok(Tensor::from_vec(1, 3, vec![1.0, f32::NAN, 1.0]));
        let beta = unwrap_ok(Tensor::zeros(1, 3));

        let err = unwrap_err(input.layer_norm_affine_with_backend(
            &gamma,
            &beta,
            1.0e-5,
            LayerNormBackend::Cpu,
        ));

        assert!(matches!(
            err,
            TensorError::NonFiniteValue {
                label: "layer_norm_gamma",
                value,
            } if value.is_nan()
        ));
    }

    #[test]
    fn layer_norm_rejects_non_finite_residual() {
        let input = unwrap_ok(Tensor::from_vec(1, 2, vec![0.0, 1.0]));
        let residual = unwrap_ok(Tensor::from_vec(1, 2, vec![0.0, f32::INFINITY]));
        let gamma = unwrap_ok(Tensor::from_vec(1, 2, vec![1.0, 1.0]));
        let beta = unwrap_ok(Tensor::zeros(1, 2));

        let err = unwrap_err(input.layer_norm_affine_add_with_backend(
            &residual,
            &gamma,
            &beta,
            1.0e-5,
            LayerNormBackend::Cpu,
        ));

        assert!(matches!(
            err,
            TensorError::NonFiniteValue {
                label: "layer_norm_residual",
                value,
            } if value.is_infinite()
        ));
    }

    #[test]
    fn layer_norm_normalizes_finite_values_whose_variance_exceeds_f32() {
        let input = unwrap_ok(Tensor::from_vec(1, 2, vec![f32::MAX, -f32::MAX]));
        let gamma = unwrap_ok(Tensor::from_vec(1, 2, vec![1.0, 1.0]));
        let beta = unwrap_ok(Tensor::zeros(1, 2));

        let output = unwrap_ok(input.layer_norm_affine_with_backend(
            &gamma,
            &beta,
            1.0e-5,
            LayerNormBackend::Cpu,
        ));

        assert_eq!(output.data(), &[1.0, -1.0]);
    }

    #[test]
    fn tensor_cat_rows_preserves_empty_batches() {
        let empty = unwrap_ok(Tensor::from_vec(0, 3, Vec::new()));
        let rows = unwrap_ok(Tensor::from_vec(2, 3, vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]));
        let combined = unwrap_ok(Tensor::cat_rows(&[empty.clone(), rows.clone()]));
        assert_eq!(combined.shape(), (2, 3));
        assert_eq!(combined.data(), rows.data());

        let all_empty = unwrap_ok(Tensor::cat_rows(&[empty.clone(), empty]));
        assert_eq!(all_empty.shape(), (0, 3));
        assert!(all_empty.data().is_empty());
    }

    #[test]
    fn matmul_prepacked_matches_standard() {
        let lhs = unwrap_ok(Tensor::from_vec(
            4,
            3,
            vec![
                1.0, -0.5, 2.0, 0.25, 1.5, -1.25, 0.75, 0.5, -0.75, 1.0, -1.5, 0.33,
            ],
        ));
        let rhs = unwrap_ok(Tensor::from_vec(
            3,
            5,
            vec![
                0.5, -1.0, 0.25, 1.5, -0.75, 1.0, 0.5, -0.5, 0.75, -1.25, 0.66, 0.8, -0.2, 1.2,
                -0.4,
            ],
        ));
        let packed = unwrap_ok(PackedB::from_tensor(&rhs, Tile::col_major()));
        let standard = unwrap_ok(lhs.matmul(&rhs));
        let prepacked = unwrap_ok(lhs.matmul_prepacked(&packed));
        assert_eq!(standard, prepacked);
    }

    #[test]
    fn matmul_into_rejects_overflowing_output_without_mutating_destination() {
        let lhs = unwrap_ok(Tensor::from_vec(1, 1, vec![f32::MAX]));
        let rhs = unwrap_ok(Tensor::from_vec(1, 1, vec![2.0]));
        let mut dst = unwrap_ok(Tensor::from_vec(1, 1, vec![7.0]));
        let before = dst.clone();

        let err = lhs
            .matmul_into_with_backend(&rhs, &mut dst, MatmulBackend::CpuNaive)
            .unwrap_err();

        assert!(matches!(
            err,
            TensorError::NonFiniteValue {
                label: "matmul_output",
                value,
            } if value.is_infinite()
        ));
        assert_eq!(dst, before);
    }

    #[test]
    fn matmul_prepacked_into_rejects_overflowing_output_without_mutating_destination() {
        let lhs = unwrap_ok(Tensor::from_vec(1, 1, vec![f32::MAX]));
        let rhs = unwrap_ok(Tensor::from_vec(1, 1, vec![2.0]));
        let packed = unwrap_ok(PackedB::from_tensor(&rhs, Tile::col_major()));
        let mut dst = unwrap_ok(Tensor::from_vec(1, 1, vec![7.0]));
        let before = dst.clone();

        let err = lhs
            .matmul_prepacked_into_with_backend(&packed, &mut dst, MatmulBackend::CpuNaive)
            .unwrap_err();

        assert!(matches!(
            err,
            TensorError::NonFiniteValue {
                label: "matmul_prepacked_output",
                value,
            } if value.is_infinite()
        ));
        assert_eq!(dst, before);
    }

    #[test]
    fn matmul_scaled_matches_standard_pipeline() {
        let lhs = unwrap_ok(Tensor::from_vec(
            4,
            3,
            vec![
                1.0, -0.5, 2.0, 0.25, 1.5, -1.25, 0.75, 0.5, -0.75, 1.0, -1.5, 0.33,
            ],
        ));
        let rhs = unwrap_ok(Tensor::from_vec(
            3,
            5,
            vec![
                0.5, -1.0, 0.25, 1.5, -0.75, 1.0, 0.5, -0.5, 0.75, -1.25, 0.66, 0.8, -0.2, 1.2,
                -0.4,
            ],
        ));
        let standard = unwrap_ok(unwrap_ok(lhs.matmul(&rhs)).scale(0.25));
        let scaled = unwrap_ok(lhs.matmul_scaled_with_backend(&rhs, 0.25, MatmulBackend::CpuNaive));
        assert_eq!(standard, scaled);
    }

    #[test]
    fn matmul_lhs_transpose_scaled_matches_standard_pipeline() {
        let lhs = unwrap_ok(Tensor::from_vec(
            4,
            3,
            vec![
                1.0, -0.5, 2.0, 0.25, 1.5, -1.25, 0.75, 0.5, -0.75, 1.0, -1.5, 0.33,
            ],
        ));
        let rhs = unwrap_ok(Tensor::from_vec(
            4,
            5,
            vec![
                0.5, -1.0, 0.25, 1.5, -0.75, 1.0, 0.5, -0.5, 0.75, -1.25, 0.66, 0.8, -0.2, 1.2,
                -0.4, 0.2, -0.1, 0.9, -0.3, 0.7,
            ],
        ));
        let standard = unwrap_ok(unwrap_ok(lhs.transpose().matmul(&rhs)).scale(0.25));
        let scaled = unwrap_ok(lhs.matmul_lhs_transpose_scaled_with_backend(
            &rhs,
            0.25,
            MatmulBackend::CpuNaive,
        ));
        assert_eq!(standard, scaled);
    }

    #[test]
    fn matmul_lhs_transpose_scaled_honors_explicit_cpu_backends() {
        let _lock = observer_lock();
        let events = Arc::new(Mutex::new(Vec::new()));
        let captured = events.clone();
        let previous = crate::set_thread_meta_observer(Some(Arc::new(move |event| {
            captured
                .lock()
                .unwrap()
                .push((event.op_name, event.data.clone()));
        })));
        let lhs = unwrap_ok(Tensor::from_vec(
            4,
            3,
            vec![
                1.0, -0.5, 2.0, 0.25, 1.5, -1.25, 0.75, 0.5, -0.75, 1.0, -1.5, 0.33,
            ],
        ));
        let rhs = unwrap_ok(Tensor::from_vec(
            4,
            5,
            vec![
                0.5, -1.0, 0.25, 1.5, -0.75, 1.0, 0.5, -0.5, 0.75, -1.25, 0.66, 0.8, -0.2, 1.2,
                -0.4, 0.2, -0.1, 0.9, -0.3, 0.7,
            ],
        ));
        let expected = unwrap_ok(unwrap_ok(lhs.transpose().matmul(&rhs)).scale(0.25));

        let backends = vec![
            (MatmulBackend::CpuNaive, "naive", "naive"),
            (MatmulBackend::CpuSimd, "cpu_simd", "cpu_simd"),
            #[cfg(feature = "faer")]
            (MatmulBackend::CpuFaer, "faer", "faer"),
        ];
        for (backend, _, _) in &backends {
            let actual =
                unwrap_ok(lhs.matmul_lhs_transpose_scaled_with_backend(&rhs, 0.25, *backend));
            assert_tensor_close(&actual, &expected, 1.0e-5);
        }
        crate::set_thread_meta_observer(previous);

        let events = events.lock().unwrap();
        for (_, requested, selected) in backends {
            assert!(events.iter().any(|(op_name, data)| {
                *op_name == "matmul_lhs_transpose_scaled"
                    && data["requested_backend"] == requested
                    && data["backend"] == selected
            }));
        }
    }

    #[cfg(all(feature = "hip", not(feature = "hip-real")))]
    #[test]
    fn hip_stub_cannot_execute_explicit_gpu_matmul() {
        let _lock = env_lock();
        let _restore = EnvVarRestore::capture("SPIRALTORCH_FORCE_HIP");
        unsafe { std::env::set_var("SPIRALTORCH_FORCE_HIP", "1") };

        assert!(!hip_dense::is_available());
        let lhs = unwrap_ok(Tensor::from_vec(3, 2, vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]));
        let rhs = unwrap_ok(Tensor::from_vec(2, 2, vec![7.0, 8.0, 9.0, 10.0]));
        let transpose_rhs = unwrap_ok(Tensor::from_vec(
            3,
            2,
            vec![7.0, 8.0, 9.0, 10.0, 11.0, 12.0],
        ));
        let bias = vec![0.25, -0.5];
        let residual = unwrap_ok(Tensor::from_vec(3, 2, vec![0.1; 6]));
        let errors = [
            unwrap_err(lhs.matmul_with_backend(&rhs, MatmulBackend::GpuHip)),
            unwrap_err(lhs.matmul_scaled_with_backend(&rhs, 0.5, MatmulBackend::GpuHip)),
            unwrap_err(lhs.matmul_lhs_transpose_scaled_with_backend(
                &transpose_rhs,
                0.5,
                MatmulBackend::GpuHip,
            )),
            unwrap_err(lhs.matmul_bias_relu_with_backend(&rhs, &bias, MatmulBackend::GpuHip)),
            unwrap_err(lhs.matmul_bias_gelu_with_backend(&rhs, &bias, MatmulBackend::GpuHip)),
            unwrap_err(lhs.matmul_bias_add_relu_with_backend(
                &rhs,
                &bias,
                &residual,
                MatmulBackend::GpuHip,
            )),
            unwrap_err(lhs.matmul_bias_add_gelu_with_backend(
                &rhs,
                &bias,
                &residual,
                MatmulBackend::GpuHip,
            )),
        ];

        for error in errors {
            assert!(matches!(
                error,
                TensorError::BackendFailure {
                    backend: "hip",
                    message,
                } if message.contains("hip-real") && message.contains("CPU contract reference")
            ));
        }
    }

    #[cfg(all(feature = "hip", not(feature = "hip-real")))]
    #[test]
    fn hip_stub_is_never_selected_by_auto_matmul() {
        let _env_lock = env_lock();
        let _observer_lock = observer_lock();
        let _restore = EnvVarRestore::capture("SPIRALTORCH_FORCE_HIP");
        unsafe { std::env::set_var("SPIRALTORCH_FORCE_HIP", "1") };

        let events = Arc::new(Mutex::new(Vec::new()));
        let captured = events.clone();
        let previous = crate::set_thread_meta_observer(Some(Arc::new(move |event| {
            captured
                .lock()
                .unwrap()
                .push((event.op_name, event.data.clone()));
        })));
        let lhs = unwrap_ok(Tensor::from_vec(16, 16, vec![1.0; 256]));
        let rhs = unwrap_ok(Tensor::from_vec(16, 16, vec![0.5; 256]));
        let output = unwrap_ok(lhs.matmul_with_backend(&rhs, MatmulBackend::Auto));
        let fused =
            unwrap_ok(lhs.matmul_bias_relu_with_backend(&rhs, &[0.25; 16], MatmulBackend::Auto));
        crate::set_thread_meta_observer(previous);

        assert!(output
            .data()
            .iter()
            .all(|value| (*value - 8.0).abs() < 1.0e-5));
        assert!(fused
            .data()
            .iter()
            .all(|value| (*value - 8.25).abs() < 1.0e-5));
        let events = events.lock().unwrap();
        let event = events
            .iter()
            .find(|(op_name, _)| *op_name == "matmul")
            .expect("matmul metadata event");
        assert_eq!(event.1["requested_backend"], "auto");
        assert_ne!(event.1["backend"], "hip");
        let fused_event = events
            .iter()
            .find(|(op_name, _)| *op_name == "matmul_bias_relu")
            .expect("fused matmul metadata event");
        assert_eq!(fused_event.1["requested_backend"], "auto");
        assert_ne!(fused_event.1["backend"], "hip");
        assert_ne!(fused_event.1["epilogue_backend"], "hip");
    }

    #[test]
    fn matmul_scaled_rejects_non_finite_scale_on_empty_output() {
        let lhs = unwrap_ok(Tensor::from_vec(0, 3, Vec::new()));
        let rhs = unwrap_ok(Tensor::from_vec(3, 2, vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]));

        let err = lhs
            .matmul_scaled_with_backend(&rhs, f32::NAN, MatmulBackend::CpuNaive)
            .unwrap_err();

        assert!(matches!(
            err,
            TensorError::NonFiniteValue {
                label: "matmul_scaled_factor",
                value,
            } if value.is_nan()
        ));
    }

    #[test]
    fn matmul_scaled_rejects_overflowing_output() {
        let lhs = unwrap_ok(Tensor::from_vec(1, 1, vec![f32::MAX]));
        let rhs = unwrap_ok(Tensor::from_vec(1, 1, vec![2.0]));

        let err = lhs
            .matmul_scaled_with_backend(&rhs, 1.0, MatmulBackend::CpuNaive)
            .unwrap_err();

        assert!(matches!(
            err,
            TensorError::NonFiniteValue {
                label: "matmul_scaled_output",
                value,
            } if value.is_infinite()
        ));
    }

    #[test]
    fn matmul_lhs_transpose_scaled_rejects_non_finite_scale_on_empty_inner() {
        let lhs = unwrap_ok(Tensor::from_vec(0, 3, Vec::new()));
        let rhs = unwrap_ok(Tensor::from_vec(0, 2, Vec::new()));

        let err = lhs
            .matmul_lhs_transpose_scaled_with_backend(&rhs, f32::INFINITY, MatmulBackend::CpuNaive)
            .unwrap_err();

        assert!(matches!(
            err,
            TensorError::NonFiniteValue {
                label: "matmul_lhs_transpose_scaled_factor",
                value,
            } if value.is_infinite()
        ));
    }

    #[test]
    fn matmul_lhs_transpose_scaled_rejects_overflowing_output() {
        let lhs = unwrap_ok(Tensor::from_vec(1, 1, vec![f32::MAX]));
        let rhs = unwrap_ok(Tensor::from_vec(1, 1, vec![2.0]));

        let err = lhs
            .matmul_lhs_transpose_scaled_with_backend(&rhs, 1.0, MatmulBackend::CpuNaive)
            .unwrap_err();

        assert!(matches!(
            err,
            TensorError::NonFiniteValue {
                label: "matmul_lhs_transpose_scaled_output",
                value,
            } if value.is_infinite()
        ));
    }

    #[test]
    fn matmul_prepacked_bias_matches_standard_pipeline() {
        let lhs = unwrap_ok(Tensor::from_vec(
            4,
            3,
            vec![
                1.0, -0.5, 2.0, 0.25, 1.5, -1.25, 0.75, 0.5, -0.75, 1.0, -1.5, 0.33,
            ],
        ));
        let rhs = unwrap_ok(Tensor::from_vec(
            3,
            5,
            vec![
                0.5, -1.0, 0.25, 1.5, -0.75, 1.0, 0.5, -0.5, 0.75, -1.25, 0.66, 0.8, -0.2, 1.2,
                -0.4,
            ],
        ));
        let bias = vec![0.1, -0.2, 0.05, 0.3, -0.15];
        let packed = unwrap_ok(PackedB::from_tensor(&rhs, Tile::col_major()));
        let mut standard = unwrap_ok(lhs.matmul(&rhs));
        unwrap_ok(standard.add_row_inplace(&bias));
        let prepacked = unwrap_ok(lhs.matmul_prepacked_bias(&packed, &bias));
        assert_eq!(standard, prepacked);
    }

    #[test]
    fn matmul_prepacked_bias_rejects_non_finite_bias_on_empty_output() {
        let lhs = unwrap_ok(Tensor::from_vec(0, 1, Vec::new()));
        let rhs = unwrap_ok(Tensor::from_vec(1, 1, vec![1.0]));
        let packed = unwrap_ok(PackedB::from_tensor(&rhs, Tile::col_major()));

        let err = lhs
            .matmul_prepacked_bias_with_backend(&packed, &[f32::NAN], MatmulBackend::CpuNaive)
            .unwrap_err();

        assert!(matches!(
            err,
            TensorError::NonFiniteValue {
                label: "matmul_prepacked_bias_bias",
                value,
            } if value.is_nan()
        ));
    }

    #[test]
    fn matmul_prepacked_bias_rejects_overflowing_output() {
        let lhs = unwrap_ok(Tensor::from_vec(1, 1, vec![f32::MAX]));
        let rhs = unwrap_ok(Tensor::from_vec(1, 1, vec![2.0]));
        let packed = unwrap_ok(PackedB::from_tensor(&rhs, Tile::col_major()));

        let err = lhs
            .matmul_prepacked_bias_with_backend(&packed, &[0.0], MatmulBackend::CpuNaive)
            .unwrap_err();

        assert!(matches!(
            err,
            TensorError::NonFiniteValue {
                label: "matmul_prepacked_bias_output",
                value,
            } if value.is_infinite()
        ));
    }

    #[cfg(feature = "wgpu_dense")]
    #[test]
    fn matmul_prepacked_forced_wgpu_matches_cpu_reference_on_edge_tiles() {
        let lhs = unwrap_ok(Tensor::from_vec(
            12,
            8,
            (0..96)
                .map(|idx| ((idx as f32 * 0.137).sin() * 0.7) + ((idx % 5) as f32 * 0.01))
                .collect(),
        ));
        let rhs = unwrap_ok(Tensor::from_vec(
            8,
            6,
            (0..48)
                .map(|idx| ((idx as f32 * 0.173).cos() * 0.5) - ((idx % 7) as f32 * 0.015))
                .collect(),
        ));
        let packed = unwrap_ok(PackedB::from_tensor(&rhs, Tile::col_major()));
        let cpu = unwrap_ok(lhs.matmul_prepacked_with_backend(&packed, MatmulBackend::CpuNaive));
        let wgpu = match lhs.matmul_prepacked_with_backend(&packed, MatmulBackend::GpuWgpu) {
            Ok(value) => value,
            Err(error) if wgpu_unavailable(&error) => return,
            Err(error) => panic!("forced WGPU prepacked matmul failed: {error:?}"),
        };

        assert_tensor_close(&cpu, &wgpu, 1e-4);
    }

    #[cfg(feature = "wgpu_dense")]
    #[test]
    fn matmul_scaled_forced_wgpu_matches_cpu_reference_on_edge_tiles() {
        let lhs = unwrap_ok(Tensor::from_vec(
            12,
            8,
            (0..96)
                .map(|idx| ((idx as f32 * 0.137).sin() * 0.7) + ((idx % 5) as f32 * 0.01))
                .collect(),
        ));
        let rhs = unwrap_ok(Tensor::from_vec(
            8,
            6,
            (0..48)
                .map(|idx| ((idx as f32 * 0.173).cos() * 0.5) - ((idx % 7) as f32 * 0.015))
                .collect(),
        ));
        let cpu = unwrap_ok(lhs.matmul_scaled_with_backend(&rhs, 0.125, MatmulBackend::CpuNaive));
        let wgpu = match lhs.matmul_scaled_with_backend(&rhs, 0.125, MatmulBackend::GpuWgpu) {
            Ok(value) => value,
            Err(error) if wgpu_unavailable(&error) => return,
            Err(error) => panic!("forced WGPU scaled matmul failed: {error:?}"),
        };

        assert_tensor_close(&cpu, &wgpu, 1e-4);
    }

    #[cfg(feature = "wgpu_dense")]
    #[test]
    fn matmul_lhs_transpose_scaled_forced_wgpu_matches_cpu_reference_on_edge_tiles() {
        let lhs = unwrap_ok(Tensor::from_vec(
            12,
            8,
            (0..96)
                .map(|idx| ((idx as f32 * 0.137).sin() * 0.7) + ((idx % 5) as f32 * 0.01))
                .collect(),
        ));
        let rhs = unwrap_ok(Tensor::from_vec(
            12,
            6,
            (0..72)
                .map(|idx| ((idx as f32 * 0.173).cos() * 0.5) - ((idx % 7) as f32 * 0.015))
                .collect(),
        ));
        let cpu = unwrap_ok(lhs.matmul_lhs_transpose_scaled_with_backend(
            &rhs,
            0.125,
            MatmulBackend::CpuNaive,
        ));
        let wgpu =
            match lhs.matmul_lhs_transpose_scaled_with_backend(&rhs, 0.125, MatmulBackend::GpuWgpu)
            {
                Ok(value) => value,
                Err(error) if wgpu_unavailable(&error) => return,
                Err(error) => panic!("forced WGPU lhs-transpose scaled matmul failed: {error:?}"),
            };

        assert_tensor_close(&cpu, &wgpu, 1e-4);
    }

    #[cfg(feature = "wgpu_dense")]
    #[test]
    fn matmul_prepacked_bias_forced_wgpu_matches_cpu_reference_on_edge_tiles() {
        let lhs = unwrap_ok(Tensor::from_vec(
            12,
            8,
            (0..96)
                .map(|idx| ((idx as f32 * 0.137).sin() * 0.7) + ((idx % 5) as f32 * 0.01))
                .collect(),
        ));
        let rhs = unwrap_ok(Tensor::from_vec(
            8,
            6,
            (0..48)
                .map(|idx| ((idx as f32 * 0.173).cos() * 0.5) - ((idx % 7) as f32 * 0.015))
                .collect(),
        ));
        let bias: Vec<f32> = (0..6).map(|idx| idx as f32 * 0.021 - 0.06).collect();
        let packed = unwrap_ok(PackedB::from_tensor(&rhs, Tile::col_major()));
        let cpu = unwrap_ok(lhs.matmul_prepacked_bias_with_backend(
            &packed,
            &bias,
            MatmulBackend::CpuNaive,
        ));
        let wgpu =
            match lhs.matmul_prepacked_bias_with_backend(&packed, &bias, MatmulBackend::GpuWgpu) {
                Ok(value) => value,
                Err(error) if wgpu_unavailable(&error) => return,
                Err(error) => panic!("forced WGPU prepacked bias matmul failed: {error:?}"),
            };

        assert_tensor_close(&cpu, &wgpu, 1e-4);
    }

    #[test]
    fn wgpu_runtime_fallback_meta_reports_route_reason_and_message() {
        let data = wgpu_runtime_fallback_meta(
            "naive",
            "runtime_unavailable",
            Some("no suitable WGPU adapter found"),
        );

        assert_eq!(data["from"], "wgpu");
        assert_eq!(data["to"], "naive");
        assert_eq!(data["reason"], "runtime_unavailable");
        assert_eq!(data["message"], "no suitable WGPU adapter found");
    }

    #[test]
    fn matmul_observer_meta_reports_selected_backend() {
        let _lock = observer_lock();
        let events = Arc::new(Mutex::new(Vec::new()));
        let captured = events.clone();
        let previous = crate::set_thread_meta_observer(Some(Arc::new(move |event| {
            captured
                .lock()
                .unwrap()
                .push((event.op_name, event.data.clone()));
        })));

        let lhs = unwrap_ok(Tensor::from_vec(
            4,
            3,
            vec![
                1.0, -0.5, 2.0, 0.25, 1.5, -1.25, 0.75, 0.5, -0.75, 1.0, -1.5, 0.33,
            ],
        ));
        let rhs = unwrap_ok(Tensor::from_vec(
            3,
            5,
            vec![
                0.5, -1.0, 0.25, 1.5, -0.75, 1.0, 0.5, -0.5, 0.75, -1.25, 0.66, 0.8, -0.2, 1.2,
                -0.4,
            ],
        ));
        let packed = unwrap_ok(PackedB::from_tensor(&rhs, Tile::col_major()));

        let _ = unwrap_ok(lhs.matmul(&rhs));
        let _ = unwrap_ok(lhs.matmul_prepacked(&packed));
        crate::set_thread_meta_observer(previous);

        let events = events.lock().unwrap();
        let matmul = events
            .iter()
            .find(|(op_name, data)| {
                *op_name == "matmul" && data["rows"] == 4 && data["inner"] == 3 && data["cols"] == 5
            })
            .expect("matmul metadata event");
        assert_eq!(matmul.1["requested_backend"], "auto");
        assert!(matmul.1["backend"].as_str().is_some());
        assert_eq!(matmul.1["event_phase"], "completed");
        assert_eq!(
            matmul.1["execution_receipt"]["route_status"],
            "auto_resolved"
        );
        assert_eq!(
            matmul.1["execution_receipt"]["executed_backend"],
            matmul.1["backend"]
        );
        assert_eq!(matmul.1["rows"], 4);
        assert_eq!(matmul.1["inner"], 3);
        assert_eq!(matmul.1["cols"], 5);

        let prepacked = events
            .iter()
            .find(|(op_name, data)| {
                *op_name == "matmul_prepacked"
                    && data["rows"] == 4
                    && data["inner"] == 3
                    && data["cols"] == 5
            })
            .expect("prepacked matmul metadata event");
        assert_eq!(prepacked.1["requested_backend"], "auto");
        assert!(prepacked.1["backend"].as_str().is_some());
        assert_eq!(prepacked.1["rhs_layout"], "packed");
        assert_eq!(prepacked.1["packed_layout"], "col_major");
    }

    #[test]
    fn empty_component_outputs_emit_no_op_receipts_without_backend_claims() {
        let _lock = observer_lock();
        let events = Arc::new(Mutex::new(Vec::new()));
        let captured = events.clone();
        let previous = crate::set_thread_meta_observer(Some(Arc::new(move |event| {
            captured
                .lock()
                .unwrap()
                .push((event.op_name, event.data.clone()));
        })));

        let lhs = unwrap_ok(Tensor::zeros(0, 3));
        let rhs = unwrap_ok(Tensor::zeros(3, 2));
        let packed = unwrap_ok(PackedB::from_tensor(&rhs, Tile::col_major()));
        let transposed_lhs = unwrap_ok(Tensor::zeros(2, 0));
        let transposed_rhs = unwrap_ok(Tensor::zeros(2, 4));

        let _ = unwrap_ok(lhs.matmul_with_backend(&rhs, MatmulBackend::CpuNaive));
        let _ = unwrap_ok(lhs.matmul_scaled_with_backend(&rhs, 0.5, MatmulBackend::CpuNaive));
        let _ = unwrap_ok(transposed_lhs.matmul_lhs_transpose_scaled_with_backend(
            &transposed_rhs,
            0.5,
            MatmulBackend::CpuNaive,
        ));
        let _ = unwrap_ok(lhs.matmul_prepacked_with_backend(&packed, MatmulBackend::CpuNaive));
        let _ = unwrap_ok(lhs.matmul_prepacked_bias_with_backend(
            &packed,
            &[0.0, 0.0],
            MatmulBackend::CpuNaive,
        ));
        let _ = unwrap_ok(lhs.row_softmax_with_backend(SoftmaxBackend::Cpu));
        let _ = unwrap_ok(lhs.scale_with_backend(2.0, TensorUtilBackend::Cpu));
        crate::set_thread_meta_observer(previous);

        let events = events.lock().unwrap();
        for operation in [
            "matmul",
            "matmul_scaled",
            "matmul_lhs_transpose_scaled",
            "matmul_prepacked",
            "matmul_prepacked_bias",
            "row_softmax",
            "scale",
        ] {
            let event = events
                .iter()
                .find(|(op_name, data)| *op_name == operation && data["event_phase"] == "completed")
                .unwrap_or_else(|| panic!("missing completed {operation} metadata event"));
            assert_eq!(event.1["route_status"], "no_op", "{operation}");
            assert_eq!(event.1["counts_as_execution"], false, "{operation}");
            assert!(event.1.get("backend").is_none(), "{operation}");
            assert!(event.1.get("kernel_backend").is_none(), "{operation}");
            assert_eq!(
                event.1["execution_receipt"]["route_status"], "no_op",
                "{operation}"
            );
            assert!(
                event.1["execution_receipt"]
                    .get("executed_backend")
                    .is_none(),
                "{operation}"
            );
            assert!(
                event.1["execution_receipt"].get("kernel_backend").is_none(),
                "{operation}"
            );
        }
    }

    #[test]
    fn regression_realgrad_checkpoint_does_not_guess_matrix_orientation() {
        let mut tape = unwrap_ok(AmegaRealgrad::new(1., 2, 2));
        tape.gradient_mut()[2] = 1.;
        let mut old = serde_json::to_value(tape.checkpoint()).unwrap();
        old.as_object_mut().unwrap().remove("coordinates");
        let restored = serde_json::from_value::<AmegaRealgradCheckpoint>(old)
            .ok()
            .and_then(|state| AmegaRealgrad::from_checkpoint(state).ok());
        assert!(
            restored.is_none(),
            "legacy pending buffers must specify their coordinates"
        );
    }

    #[cfg(not(feature = "wgpu_dense"))]
    #[test]
    fn regression_forbid_missing_gpu_retains_both_tapes_and_weights() {
        let _fallback = crate::execution::push_accelerator_fallback(
            crate::execution::AcceleratorFallback::Forbid,
        );
        let mut real = unwrap_ok(AmegaRealgrad::new(0.1, 1, 2));
        let mut hyper = unwrap_ok(AmegaHypergrad::new(-1., 0.1, 1, 2));
        hyper.gradient_mut().copy_from_slice(&[0.1, -0.2]);
        real.gradient_mut().copy_from_slice(&[0.2, 0.3]);
        let mut w = unwrap_ok(Tensor::from_vec(1, 2, vec![0., 0.]));
        let before = (hyper.checkpoint(), real.checkpoint());
        let gpu = TensorUtilBackend::GpuWgpu;
        assert!(apply_amegagrad_step_with_backend(&mut hyper, &mut real, &mut w, gpu).is_err());
        assert!(real.apply_with_backend(&mut w, gpu).is_err());
        assert!(w.project_to_poincare_with_backend(-1., gpu).is_err());
        assert_eq!(before, (hyper.checkpoint(), real.checkpoint()));
        assert_eq!(w.data(), &[0., 0.]);
    }

    #[test]
    fn regression_hypergrad_forbid_does_not_commit_unavailable_wgpu() {
        let _fallback = crate::execution::push_accelerator_fallback(
            crate::execution::AcceleratorFallback::Forbid,
        );
        let mut tape = unwrap_ok(AmegaHypergrad::new(-1., 0.05, 1, 2));
        // Even in a WGPU build the wider arithmetic is rejected before
        // device initialization. This test never needs a GPU.
        let input = unwrap_ok(Tensor::from_vec(1, 2, vec![0.25, 2f32.powi(64)]));
        let before = tape.checkpoint();
        let result = tape.accumulate_wave_with_backend(&input, TensorUtilBackend::GpuWgpu);
        assert!(matches!(
            result,
            Err(TensorError::BackendFailure {
                backend: "wgpu",
                ..
            })
        ));
        assert_eq!(tape.checkpoint(), before);
    }

    #[test]
    fn regression_realgrad_pair_and_weight_layout_are_independent() {
        let x = unwrap_ok(Tensor::from_vec(2, 2, vec![0., 1., 0., 0.]));
        let y = unwrap_ok(Tensor::from_vec(2, 2, vec![0., 0., 2., 0.]));
        let mut tape = unwrap_ok(AmegaRealgrad::new(0.25, 2, 2));
        for (p, t) in [
            (&x, &y),
            (&unwrap_ok(x.to_layout(Layout::ColMajor)), &y),
            (&x, &unwrap_ok(y.to_layout(Layout::ColMajor))),
        ] {
            unwrap_ok(tape.accumulate_pair(p, t));
            assert_eq!(tape.gradient(), &[0., 1., -2., 0.]);
            let mut weights = unwrap_ok(x.to_layout(Layout::ColMajor));
            unwrap_ok(tape.apply(&mut weights));
            assert_eq!(
                unwrap_ok(weights.to_layout(Layout::RowMajor)).data(),
                &[0., 0.75, 0.5, 0.]
            );
        }
    }

    #[cfg(not(feature = "wgpu_dense"))]
    #[test]
    fn explicit_wgpu_scale_without_dense_feature_emits_typed_cpu_fallback() {
        let _lock = observer_lock();
        let _fallback = crate::execution::push_accelerator_fallback(
            crate::execution::AcceleratorFallback::Allow,
        );
        let events = Arc::new(Mutex::new(Vec::new()));
        let captured = events.clone();
        let previous = crate::set_thread_meta_observer(Some(Arc::new(move |event| {
            captured
                .lock()
                .unwrap()
                .push((event.op_name, event.data.clone()));
        })));

        let tensor = unwrap_ok(Tensor::from_vec(1, 3, vec![1.0, -2.0, 0.5]));
        let output = unwrap_ok(tensor.scale_with_backend(2.0, TensorUtilBackend::GpuWgpu));
        crate::set_thread_meta_observer(previous);

        assert_eq!(output.data(), &[2.0, -4.0, 1.0]);
        let events = events.lock().unwrap();
        let completed = events
            .iter()
            .find(|(op_name, data)| *op_name == "scale" && data["event_phase"] == "completed")
            .expect("completed scale fallback event");
        assert_eq!(completed.1["backend"], "cpu");
        assert_eq!(completed.1["kernel_backend"], "cpu");
        assert_eq!(completed.1["route_status"], "runtime_fallback");
        assert_eq!(completed.1["fallback"]["from"], "wgpu");
        assert_eq!(completed.1["fallback"]["to"], "cpu");
        assert_eq!(
            completed.1["execution_receipt"]["requested_backend"],
            "wgpu"
        );
        assert_eq!(completed.1["execution_receipt"]["executed_backend"], "cpu");
        assert_eq!(completed.1["execution_receipt"]["kernel_backend"], "cpu");
        assert_eq!(
            completed.1["execution_receipt"]["fallback"]["reason"],
            "runtime_unavailable"
        );
    }

    #[test]
    fn softmax_observer_meta_reports_cpu_backend() {
        let _lock = observer_lock();
        let events = Arc::new(Mutex::new(Vec::new()));
        let captured = events.clone();
        let previous = crate::set_thread_meta_observer(Some(Arc::new(move |event| {
            captured
                .lock()
                .unwrap()
                .push((event.op_name, event.data.clone()));
        })));

        let logits = unwrap_ok(Tensor::from_vec(
            2,
            3,
            vec![1.0, -0.5, 0.25, 0.0, 2.0, -1.0],
        ));
        let _ = unwrap_ok(logits.row_softmax_with_backend(SoftmaxBackend::Cpu));
        crate::set_thread_meta_observer(previous);

        let events = events.lock().unwrap();
        let softmax = events
            .iter()
            .find(|(op_name, data)| {
                *op_name == "row_softmax"
                    && data["rows"] == 2
                    && data["cols"] == 3
                    && data["backend"] == "cpu"
            })
            .expect("row_softmax metadata event");
        assert_eq!(softmax.1["requested_backend"], "cpu");
        assert_eq!(softmax.1["event_phase"], "completed");
        assert_eq!(softmax.1["route_status"], "direct");
        assert_eq!(softmax.1["counts_as_execution"], true);
        assert_eq!(softmax.1["execution_receipt"]["executed_backend"], "cpu");
        assert_eq!(softmax.1["layout"], "row_major");
    }

    #[cfg(feature = "wgpu_dense")]
    #[test]
    fn live_wgpu_components_emit_one_completed_receipt_after_prepared_dispatch() {
        if !wgpu_dense::is_available() {
            return;
        }
        let _lock = observer_lock();
        let _strict = crate::execution::push_accelerator_fallback(
            crate::execution::AcceleratorFallback::Forbid,
        );
        let events = Arc::new(Mutex::new(Vec::new()));
        let captured = events.clone();
        let previous = crate::set_thread_meta_observer(Some(Arc::new(move |event| {
            captured
                .lock()
                .unwrap()
                .push((event.op_name, event.data.clone()));
        })));

        let logits = unwrap_ok(Tensor::from_vec(1, 2, vec![0.0, 1.0]));
        let _ = unwrap_ok(logits.row_softmax_with_backend(SoftmaxBackend::GpuWgpu));

        let input = unwrap_ok(Tensor::from_vec(1, 2, vec![1.0, 3.0]));
        let gamma = unwrap_ok(Tensor::from_vec(1, 2, vec![1.0, 1.0]));
        let beta = unwrap_ok(Tensor::from_vec(1, 2, vec![0.0, 0.0]));
        let _ = unwrap_ok(input.layer_norm_affine_with_backend(
            &gamma,
            &beta,
            1.0e-5,
            LayerNormBackend::GpuWgpu,
        ));

        let queries = unwrap_ok(Tensor::from_vec(1, 2, vec![0.25, -0.5]));
        let keys = unwrap_ok(Tensor::from_vec(1, 2, vec![0.75, 0.5]));
        let values = unwrap_ok(Tensor::from_vec(1, 2, vec![0.125, -0.25]));
        let _ = unwrap_ok(queries.scaled_dot_attention_with_backend(
            &keys,
            &values,
            1,
            1,
            std::f32::consts::FRAC_1_SQRT_2,
            None,
            None,
            AttentionBackend::GpuWgpu,
        ));
        crate::set_thread_meta_observer(previous);

        let events = events.lock().unwrap();
        for (op_name, expected_component) in [
            ("row_softmax", "softmax"),
            ("layer_norm", "layer_norm"),
            ("scaled_dot_attention", "attention"),
        ] {
            let matching: Vec<_> = events
                .iter()
                .filter(|(observed, _)| *observed == op_name)
                .collect();
            assert_eq!(matching.len(), 2, "{op_name} event phases");
            let prepared = matching
                .iter()
                .find(|(_, data)| data["event_phase"] == "dispatch_prepared")
                .unwrap_or_else(|| panic!("{op_name} prepared event"));
            assert_eq!(prepared.1["counts_as_execution"], false);
            assert!(prepared.1.get("execution_receipt").is_none());

            let completed = matching
                .iter()
                .find(|(_, data)| data["event_phase"] == "completed")
                .unwrap_or_else(|| panic!("{op_name} completed event"));
            assert_eq!(completed.1["counts_as_execution"], true);
            assert_eq!(completed.1["backend"], "wgpu");
            assert_eq!(completed.1["kernel_backend"], "wgpu_dense");
            assert_eq!(completed.1["route_status"], "direct");
            assert_eq!(
                completed.1["execution_receipt"]["workload"]["component"],
                expected_component
            );
            assert_eq!(completed.1["execution_receipt"]["executed_backend"], "wgpu");
            assert_eq!(
                completed.1["execution_receipt"]["kernel_backend"],
                "wgpu_dense"
            );
        }
    }

    #[cfg(feature = "wgpu_dense")]
    #[test]
    fn forced_wgpu_softmax_reports_cpu_fallback_when_runtime_missing() {
        if !run_wgpu_runtime_tests() {
            eprintln!(
                "skipping runtime WGPU fallback test; set SPIRALTORCH_RUN_WGPU_RUNTIME_TESTS=1"
            );
            return;
        }
        if wgpu_dense::is_available() {
            return;
        }

        with_strict_gpu_env(None, || {
            let _lock = observer_lock();
            let events = Arc::new(Mutex::new(Vec::new()));
            let captured = events.clone();
            let previous = crate::set_thread_meta_observer(Some(Arc::new(move |event| {
                captured
                    .lock()
                    .unwrap()
                    .push((event.op_name, event.data.clone()));
            })));

            let logits = unwrap_ok(Tensor::from_vec(
                2,
                3,
                vec![1.0, -0.5, 0.25, 0.0, 2.0, -1.0],
            ));
            let _ = unwrap_ok(logits.row_softmax_with_backend(SoftmaxBackend::GpuWgpu));
            let _ = unwrap_ok(logits.row_softmax_hardmax_with_backend(SoftmaxBackend::GpuWgpu));
            let _ = unwrap_ok(logits.row_hardmax_with_backend(HardmaxBackend::GpuWgpu));
            crate::set_thread_meta_observer(previous);

            let events = events.lock().unwrap();
            for op_name in ["row_softmax", "row_softmax_hardmax", "row_hardmax"] {
                let event = events
                    .iter()
                    .find(|(observed, data)| {
                        *observed == op_name
                            && data["requested_backend"] == "wgpu"
                            && data["backend"] == "cpu"
                    })
                    .unwrap_or_else(|| panic!("{op_name} WGPU-to-CPU fallback metadata event"));
                assert_eq!(event.1["rows"], 2);
                assert_eq!(event.1["cols"], 3);
                assert_eq!(event.1["fallback"]["from"], "wgpu");
                assert_eq!(event.1["fallback"]["to"], "cpu");
                assert_eq!(event.1["fallback"]["reason"], WGPU_RUNTIME_FALLBACK_REASON);
            }
        });
    }

    #[test]
    fn row_softmax_rejects_non_finite_logits() {
        let logits = unwrap_ok(Tensor::from_vec(1, 3, vec![0.0, f32::NAN, 1.0]));

        let err = unwrap_err(logits.row_softmax_with_backend(SoftmaxBackend::Cpu));

        assert!(matches!(
            err,
            TensorError::NonFiniteValue {
                label: "row_softmax_input",
                value,
            } if value.is_nan()
        ));
    }

    #[test]
    fn row_softmax_hardmax_rejects_non_finite_logits() {
        let logits = unwrap_ok(Tensor::from_vec(1, 3, vec![0.0, f32::INFINITY, 1.0]));

        let err = unwrap_err(logits.row_softmax_hardmax_with_backend(SoftmaxBackend::Cpu));

        assert!(matches!(
            err,
            TensorError::NonFiniteValue {
                label: "row_softmax_hardmax_input",
                value,
            } if value.is_infinite()
        ));
    }

    #[test]
    fn row_softmax_hardmax_spiral_rejects_non_finite_logits() {
        let logits = unwrap_ok(Tensor::from_vec(1, 3, vec![0.0, f32::NEG_INFINITY, 1.0]));

        let err = unwrap_err(logits.row_softmax_hardmax_spiral_with_backend(SoftmaxBackend::Cpu));

        assert!(matches!(
            err,
            TensorError::NonFiniteValue {
                label: "row_softmax_hardmax_spiral_input",
                value,
            } if value.is_infinite()
        ));
    }

    #[test]
    fn row_hardmax_rejects_non_finite_logits() {
        let logits = unwrap_ok(Tensor::from_vec(1, 3, vec![0.0, f32::NAN, 1.0]));

        let err = unwrap_err(logits.row_hardmax_with_backend(HardmaxBackend::Cpu));

        assert!(matches!(
            err,
            TensorError::NonFiniteValue {
                label: "row_hardmax_input",
                value,
            } if value.is_nan()
        ));
    }

    #[test]
    fn fused_matmul_observer_meta_reports_selected_backend() {
        let _lock = observer_lock();
        let events = Arc::new(Mutex::new(Vec::new()));
        let captured = events.clone();
        let previous = crate::set_thread_meta_observer(Some(Arc::new(move |event| {
            captured
                .lock()
                .unwrap()
                .push((event.op_name, event.data.clone()));
        })));

        let lhs = unwrap_ok(Tensor::from_vec(
            2,
            3,
            vec![0.5, -1.0, 1.5, 0.25, 0.75, -0.5],
        ));
        let rhs = unwrap_ok(Tensor::from_vec(
            3,
            2,
            vec![1.0, -0.75, -0.5, 0.33, 0.8, -0.2],
        ));
        let bias = vec![0.2, -0.1];
        let _ = unwrap_ok(lhs.matmul_bias_gelu_with_backend(&rhs, &bias, MatmulBackend::CpuNaive));
        crate::set_thread_meta_observer(previous);

        let events = events.lock().unwrap();
        let fused = events
            .iter()
            .find(|(op_name, data)| {
                *op_name == "matmul_bias_gelu"
                    && data["rows"] == 2
                    && data["inner"] == 3
                    && data["cols"] == 2
            })
            .expect("fused matmul metadata event");
        assert_eq!(fused.1["backend"], "naive");
        assert_eq!(fused.1["requested_backend"], "naive");
        assert_eq!(fused.1["matmul_backend"], "naive");
        assert_eq!(fused.1["epilogue_backend"], "cpu_scalar");
        assert_eq!(fused.1["fusion"], "host_pipeline");
    }

    #[test]
    fn matmul_prepacked_transpose_matches_standard() {
        let lhs = unwrap_ok(Tensor::from_vec(
            4,
            3,
            vec![
                0.2, -0.4, 0.6, 1.1, -0.9, 0.7, 0.3, -0.2, 0.5, -1.3, 0.8, -0.1,
            ],
        ));
        let rhs = unwrap_ok(Tensor::from_vec(
            5,
            3,
            vec![
                0.1, 0.2, -0.3, 0.4, -0.5, 0.6, -0.7, 0.8, -0.9, 1.0, -1.1, 1.2, -1.3, 1.4, -1.5,
            ],
        ));
        let rhs_t = rhs.transpose();
        let packed_t = unwrap_ok(PackedB::from_tensor_transpose(&rhs, Tile::col_major()));
        let standard = unwrap_ok(lhs.matmul(&rhs_t));
        let prepacked = unwrap_ok(lhs.matmul_prepacked(&packed_t));
        assert_eq!(standard, prepacked);
    }

    #[test]
    fn packed_transposed_operand_reuses_packing_semantics() {
        for (rows, cols) in [(0, 3), (3, 0), (1, 5), (3, 5), (33, 17)] {
            let input = unwrap_ok(Tensor::from_fn(rows, cols, |r, c| {
                (r * cols + c) as f32 * 0.01
            }));
            let packed = unwrap_ok(PackedB::from_tensor(&input, Tile::col_major()));
            let transpose = unwrap_ok(packed.transposed());
            let reference = unwrap_ok(PackedB::from_tensor_transpose(&input, Tile::col_major()));
            assert_eq!((transpose.inner(), transpose.cols()), (cols, rows));
            assert_eq!(transpose.as_slice(), reference.as_slice());
            assert_eq!(
                unwrap_ok(transpose.transposed()).as_slice(),
                packed.as_slice()
            );
            let upstream = unwrap_ok(Tensor::from_fn(2, cols, |r, c| (r + c) as f32 * 0.02));
            assert_eq!(
                unwrap_ok(
                    upstream.matmul_prepacked_with_backend(&transpose, MatmulBackend::CpuSimd)
                ),
                unwrap_ok(upstream.matmul_with_backend(&input.transpose(), MatmulBackend::CpuSimd))
            );
        }
    }

    #[test]
    fn blocked_layout_and_pack_paths_preserve_bits_and_snapshot_isolation() {
        for (rows, cols) in [
            (0, 33),
            (33, 0),
            (1, 65),
            (65, 1),
            (31, 33),
            (33, 65),
            (137, 195),
        ] {
            let values: Vec<_> = (0..rows * cols).map(|i| (i as f32 - 31.0) / 64.0).collect();
            let row = Tensor::from_vec(rows, cols, values.clone()).unwrap();
            let mut column_values = vec![0.0; values.len()];
            for r in 0..rows {
                for c in 0..cols {
                    column_values[c * rows + r] = values[r * cols + c];
                }
            }
            let mut column = row.to_layout(Layout::ColMajor).unwrap();
            assert_eq!(column.data(), column_values);
            assert_eq!(column.to_layout(Layout::RowMajor).unwrap().data(), values);
            let tile = Tile::new(8, 12, 32);
            let pack = PackedB::from_tensor(&row, tile).unwrap();
            assert_eq!(pack.as_slice(), column_values);
            let transposed_pack = PackedB::from_tensor_transpose(&column, tile).unwrap();
            assert_eq!(transposed_pack.as_slice(), values);
            assert_eq!(
                (transposed_pack.inner(), transposed_pack.cols()),
                (cols, rows)
            );
            assert_eq!(transposed_pack.tile(), tile);
            assert_eq!(transposed_pack.layout(), PackedLayout::ColMajor);
            assert_eq!(
                row.transpose_with_backend(TensorUtilBackend::Cpu)
                    .unwrap()
                    .data(),
                column_values
            );
            if !values.is_empty() {
                column.data_mut()[0] = 1000.0;
                assert_eq!(transposed_pack.as_slice(), values);
            }
        }
    }

    #[test]
    fn column_major_transpose_and_packed_transpose_preserve_logical_values() {
        let row = unwrap_ok(Tensor::from_vec(2, 3, vec![1., 2., 3., 4., 5., 6.]));
        let column = unwrap_ok(row.to_layout(Layout::ColMajor));
        let mut transposed = unwrap_ok(column.transpose_with_backend(TensorUtilBackend::Cpu));
        assert_eq!(transposed.shape(), (3, 2));
        assert_eq!(transposed.layout(), Layout::RowMajor);
        assert_eq!(transposed.data(), &[1., 4., 2., 5., 3., 6.]);
        assert_eq!(transposed, row.transpose());
        let packed = unwrap_ok(PackedB::from_tensor_transpose(&column, Tile::col_major()));
        let x = unwrap_ok(Tensor::from_vec(2, 3, vec![1., 0., 2., 3., 1., 4.]));
        assert_eq!(
            unwrap_ok(x.matmul_prepacked(&packed)),
            unwrap_ok(x.matmul(&row.transpose()))
        );
        transposed.data_mut()[0] = 99.;
        assert_eq!(column.data(), &[1., 4., 2., 5., 3., 6.]);
        assert_eq!(row.data(), &[1., 2., 3., 4., 5., 6.]);
        assert_eq!(
            unwrap_ok(Tensor::zeros(0, 3))
                .to_layout(Layout::ColMajor)
                .unwrap()
                .transpose()
                .shape(),
            (3, 0)
        );
    }

    #[test]
    fn column_major_transpose_does_not_export_a_writable_alias_to_its_source() {
        let column = Tensor::from_vec(2, 3, vec![1., 2., 3., 4., 5., 6.])
            .unwrap()
            .to_layout(Layout::ColMajor)
            .unwrap();
        let frozen = column.snapshot();
        let native_result = column.transpose();
        let snapshot_result = frozen.transpose();
        assert_eq!(frozen.data().as_ptr(), snapshot_result.data().as_ptr());
        for result in [&native_result, &snapshot_result] {
            // DLPack remains row-major-only: export the transpose, not its input.
            let export = result.to_dlpack().unwrap();
            let producer = unsafe { (*export).dl_tensor.data.cast::<f32>() };
            let foreign = unsafe { Tensor::from_dlpack(export).unwrap() };
            let foreign_transpose = foreign.transpose();
            // Simulate a producer write while the imported owner is alive.
            unsafe {
                *producer = 99.;
            }
            assert_eq!(foreign.data()[0], 99.);
            assert_eq!(foreign_transpose.shape(), (2, 3));
            assert_eq!(foreign_transpose.data(), &[1., 2., 3., 4., 5., 6.]);
            assert_eq!(column.data(), &[1., 4., 2., 5., 3., 6.]);
            assert_eq!(frozen.data(), &[1., 4., 2., 5., 3., 6.]);
        }
        assert_eq!(snapshot_result.data(), &[1., 4., 2., 5., 3., 6.]);
    }

    #[test]
    #[cfg(all(feature = "wgpu_dense", not(target_arch = "wasm32")))]
    fn column_major_transpose_uses_wgpu_without_changing_logical_values() {
        if !run_wgpu_runtime_tests() {
            return;
        }
        let (runtime, _) = st_backend_wgpu::runtime::ensure_default_runtime_blocking(
            "tensor.column_major_transpose.test",
        )
        .unwrap();
        assert_ne!(runtime.adapter_info().device_type, wgpu::DeviceType::Cpu);
        assert!(wgpu_dense::is_available());
        let _lock = observer_lock();
        for (rows, cols) in [(2, 3), (17, 35)] {
            let row = Tensor::from_vec(
                rows,
                cols,
                (0..rows * cols).map(|i| (i as f32 - 17.) / 8.).collect(),
            )
            .unwrap();
            let expected = row.transpose_with_backend(TensorUtilBackend::Cpu).unwrap();
            for layout in [Layout::RowMajor, Layout::ColMajor] {
                let input = row.to_layout(layout).unwrap();
                let events = Arc::new(Mutex::new(Vec::new()));
                let captured = events.clone();
                let previous = crate::set_thread_meta_observer(Some(Arc::new(move |event| {
                    captured
                        .lock()
                        .unwrap()
                        .push((event.op_name, event.data.clone()));
                })));
                let result = input.transpose_with_backend(TensorUtilBackend::GpuWgpu);
                crate::set_thread_meta_observer(previous);
                assert_eq!(result.unwrap(), expected);
                let events = events.lock().unwrap();
                let (_, data) = events.iter().find(|(op, _)| *op == "transpose").unwrap();
                assert_eq!(data["backend"], "wgpu_dense");
                assert_eq!(data["requested_backend"], "wgpu");
                assert_eq!(data["kernel"], "tensor_util.transpose");
                assert!(data.get("fallback").is_none());
            }
        }
    }

    #[test]
    fn tensor_hadamard_matches_manual_product() {
        let a = unwrap_ok(Tensor::from_vec(2, 2, vec![1.5, -2.0, 0.5, 3.0]));
        let b = unwrap_ok(Tensor::from_vec(2, 2, vec![2.0, 4.0, -1.0, 0.5]));
        let product = unwrap_ok(a.hadamard(&b));
        let expected = unwrap_ok(Tensor::from_vec(2, 2, vec![3.0, -8.0, -0.5, 1.5]));
        assert_eq!(product, expected);
    }

    #[test]
    fn linear_regression_converges_without_tracebacks() {
        let inputs = unwrap_ok(Tensor::from_vec(4, 1, vec![0.0, 1.0, 2.0, 3.0]));
        let targets = unwrap_ok(Tensor::from_vec(4, 1, vec![1.0, 3.0, 5.0, 7.0]));
        let mut model = unwrap_ok(LinearModel::new(1, 1));
        let mut loss = 0.0;
        for _ in 0..200 {
            loss = unwrap_ok(model.train_batch(&inputs, &targets, 0.1));
        }
        assert!(loss < 1e-3, "loss should converge, got {loss}");

        let predictions = unwrap_ok(model.forward(&inputs));
        let mse = unwrap_ok(mean_squared_error(&predictions, &targets));
        assert!(mse < 1e-3, "model should fit the line, got {mse}");

        let weight = model.weights().data()[0];
        let bias = model.bias()[0];
        assert!((weight - 2.0).abs() < 1e-2, "weight too far: {weight}");
        assert!((bias - 1.0).abs() < 1e-2, "bias too far: {bias}");
    }

    #[test]
    fn language_wave_encoder_maps_text_without_tokens() {
        let encoder = unwrap_ok(LanguageWaveEncoder::new(-1.0, 0.5));
        let wave = unwrap_ok(encoder.encode_wave("spiral"));
        assert_eq!(wave.shape(), (1, 6));
        let z = unwrap_ok(encoder.encode_z_space("spiral"));
        assert_eq!(z.shape().0, 1);
        assert_eq!(z.shape().1, 12);
    }

    #[test]
    fn language_wave_rejects_nonfinite_spectra_and_handles_extreme_norms() {
        let hot = unwrap_ok(LanguageWaveEncoder::new(-1., 2e38));
        for wave in [
            hot.encode_wave("\u{661f}\u{661f}"),
            hot.encode_lifted_wave("\u{821f}\u{821f}"),
        ] {
            assert!(matches!(
                wave,
                Err(TensorError::NonFiniteValue {
                    label: "language_wave_spectrum",
                    ..
                })
            ));
        }
        assert!(hot.encode_lifted_z_space("\u{661f}\u{661f}").is_err());
        let tiny = unwrap_ok(LanguageWaveEncoder::new(-1., 1e-26));
        let row = unwrap_ok(tiny.encode_lifted_z_space("\u{821f}"));
        assert!(row.data().iter().all(|v| v.is_finite() && *v > 0.));
        let huge = unwrap_ok(LanguageWaveEncoder::new(-1e-38, 1e20));
        let row = unwrap_ok(huge.encode_lifted_z_space("\u{661f}"));
        assert!(row.data().iter().all(|v| v.is_finite()));
    }

    #[test]
    fn language_wave_lifts_high_bits_and_reuses_the_low_only_path() {
        let encoder = unwrap_ok(LanguageWaveEncoder::new(-1., 0.5));
        for value in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            assert!(LanguageWaveEncoder::new(value, 0.5).is_err());
            assert!(LanguageWaveEncoder::new(-1., value).is_err());
        }
        assert!(encoder.encode_lifted_wave("").is_err());
        let old = unwrap_ok(encoder.encode_wave("A\0\u{3ff}"));
        let low = unwrap_ok(encoder.encode_lifted_wave("A\0\u{3ff}"));
        for (x, y) in old.data().iter().zip(low.data()) {
            assert_eq!(x.re.to_bits(), y.re.to_bits());
            assert_eq!(x.im.to_bits(), y.im.to_bits());
        }
        let base = unwrap_ok(encoder.encode_wave("\0"));
        let high = unwrap_ok(encoder.encode_lifted_wave("\u{400}"));
        assert_eq!(base.data()[0].re, high.data()[0].re);
        assert_eq!(high.data()[0].im, 0.5 / 1088.);
        let last = unwrap_ok(encoder.encode_lifted_wave("\u{10ffff}"));
        assert_eq!(last.data()[0].im, 0.5 * 1087. / 1088.);
    }

    #[test]
    fn amega_hypergrad_tracks_z_space_updates() {
        let encoder = unwrap_ok(LanguageWaveEncoder::new(-1.25, 0.9));
        let z = unwrap_ok(encoder.encode_z_space("non-euclidean waves stay token free"));
        let shape = z.shape();
        let mut hypergrad = unwrap_ok(AmegaHypergrad::new(
            encoder.curvature(),
            0.05,
            shape.0,
            shape.1,
        ));
        unwrap_ok(hypergrad.accumulate_wave(&z));
        let mut weights = unwrap_ok(Tensor::zeros(shape.0, shape.1));
        let targets = unwrap_ok(Tensor::zeros(shape.0, shape.1));
        unwrap_ok(hypergrad.accumulate_pair(&z, &targets));
        unwrap_ok(hypergrad.apply(&mut weights));
        assert_eq!(weights.shape(), shape);
        assert!(weights.squared_l2_norm() > 0.0);
    }

    #[test]
    fn amega_hypergrad_absorbs_text_directly() {
        let encoder = unwrap_ok(LanguageWaveEncoder::new(-0.8, 0.7));
        let z = unwrap_ok(encoder.encode_z_space("SpiralTorch dances in Z-space"));
        let shape = z.shape();
        let mut hypergrad = unwrap_ok(AmegaHypergrad::new(
            encoder.curvature(),
            0.02,
            shape.0,
            shape.1,
        ));
        unwrap_ok(hypergrad.absorb_text(&encoder, "SpiralTorch dances in Z-space"));
        assert!(hypergrad
            .gradient()
            .iter()
            .any(|value| value.abs() > f32::EPSILON));
    }

    #[test]
    fn amega_hypergrad_telemetry_reports_guard_state() {
        let mut hypergrad = unwrap_ok(AmegaHypergrad::new(-1.1, 0.03, 1, 4));
        let tensor = unwrap_ok(Tensor::from_vec(1, 4, vec![0.5, -0.25, 0.75, -0.125]));
        unwrap_ok(hypergrad.accumulate_wave(&tensor));
        let telemetry = hypergrad.telemetry();
        assert_eq!(telemetry.shape(), (1, 4));
        assert_eq!(telemetry.volume(), 4);
        assert_eq!(telemetry.curvature(), -1.1);
        assert_eq!(telemetry.learning_rate(), 0.03);
        let summary = telemetry.summary();
        assert_eq!(summary.count(), 4);
        assert!(summary.l1() > 0.0);
        assert!(telemetry.saturation() > 0.0);
        assert!(telemetry.tolerance() > 0.0);
        assert!(telemetry.max_volume() >= telemetry.volume());
        assert!(telemetry.max_depth() > 0);
    }

    #[test]
    fn amega_hypergrad_desire_control_matches_gain() {
        let mut hypergrad = unwrap_ok(AmegaHypergrad::new(-0.95, 0.04, 1, 3));
        let tensor = unwrap_ok(Tensor::from_vec(1, 3, vec![0.8, -0.4, 0.2]));
        unwrap_ok(hypergrad.accumulate_wave(&tensor));
        let real = GradientSummary::from_slice(&[0.4, -0.2, 0.1]);
        let interpretation = hypergrad.desire_interpretation(real);
        assert!(interpretation.hyper_pressure() > interpretation.real_pressure());
        let neutral = hypergrad.desire_control(real);
        let tempered = hypergrad.desire_control_with_gain(real, 0.5);
        assert!(neutral.penalty_gain() >= tempered.penalty_gain());
        assert!(neutral.hyper_rate_scale() >= tempered.hyper_rate_scale());
        assert!(neutral.events().bits() != 0);
    }

    #[test]
    fn desire_gradient_control_respects_balance() {
        let hyper = GradientSummary::from_slice(&[0.8, -0.6, 0.4, -0.2]);
        let real = GradientSummary::from_slice(&[0.1, -0.05, 0.02, -0.01]);
        let interpretation = DesireGradientInterpretation::from_summaries(hyper, real);
        let control = interpretation.control();
        assert!(control.penalty_gain() >= interpretation.penalty_gain());
        assert!(control.hyper_rate_scale() >= 0.1);
        assert!(control.hyper_rate_scale() <= 2.0);
        assert!(control.real_rate_scale() >= 0.1);
        assert!(control.real_rate_scale() <= 2.0);
        assert!(control.operator_mix() <= 1.0);
        assert!(control.clip_norm() >= control.clip_floor());
        assert!(control.clip_ceiling() >= control.clip_norm());
        assert!(control.learning_rate_min() >= 0.0);
        assert!(control.learning_rate_max() >= control.learning_rate_min());
        assert!(control.temperature_kappa() >= 0.0);
        assert!(control.events().bits() != 0);
    }

    #[test]
    fn desire_gradient_control_scales_with_gain() {
        let hyper = GradientSummary::from_slice(&[0.2, -0.1, 0.05, -0.02]);
        let real = GradientSummary::from_slice(&[0.2, -0.1, 0.05, -0.02]);
        let interpretation = DesireGradientInterpretation::from_summaries(hyper, real);
        let neutral = interpretation.control_with_gain(0.0);
        let tuned = interpretation.control_with_gain(1.0);
        assert!(neutral.learning_rate_eta() <= tuned.learning_rate_eta());
        assert!(neutral.temperature_kappa() <= tuned.temperature_kappa());
        assert!(neutral.quality_gain() <= tuned.quality_gain());
        assert!(tuned.events().bits() >= neutral.events().bits());
    }

    #[test]
    fn desire_control_events_report_labels() {
        let events = DesireControlEvents::LR_INCREASE
            .insert(DesireControlEvents::LR_CLIPPED)
            .insert(DesireControlEvents::QUALITY_SUPPRESS)
            .insert(DesireControlEvents::SLEW_LIMIT);
        let labels = events.labels();
        assert!(labels.contains(&"lr_increase"));
        assert!(labels.contains(&"lr_clipped"));
        assert!(labels.contains(&"quality_suppress"));
        assert!(labels.contains(&"lr_slew_limit"));
    }

    #[test]
    fn desire_control_builder_tracks_entropy_and_bounds() {
        let control = DesireGradientControl::control_with_gain()
            .with_entropy(0.5)
            .with_target_entropy(3.0)
            .with_bounds(1e-4, 5e-3)
            .with_slew_limit(0.05)
            .finalise();
        assert!(control.learning_rate_min() >= 1e-4);
        assert!((control.learning_rate_max() - 5e-3).abs() < 1e-8);
        assert!(control.events().contains(DesireControlEvents::LR_INCREASE));
        assert!(control.events().contains(DesireControlEvents::SLEW_LIMIT));
    }

    #[test]
    fn desire_control_builder_marks_z_suppression() {
        let control = DesireGradientControl::control_with_gain()
            .with_z_strength(0.6)
            .with_z_coupling(2.0)
            .finalise();
        assert!(control.temperature_kappa() > 0.0);
        assert!(control.hyper_rate_scale() < 1.0);
        assert!(control.events().contains(DesireControlEvents::Z_SUPPRESS));
        assert!(control
            .events()
            .contains(DesireControlEvents::TEMPERATURE_SUPPRESS));
    }

    #[test]
    fn desire_control_builder_quality_events() {
        let boosted = DesireGradientControl::control_with_gain()
            .with_quality_parameters(2.0, 0.1)
            .with_quality(0.9)
            .finalise();
        assert!(boosted
            .events()
            .contains(DesireControlEvents::QUALITY_BOOST));

        let suppressed = DesireGradientControl::control_with_gain()
            .with_quality_parameters(2.0, 0.6)
            .with_quality(0.05)
            .finalise();
        assert!(suppressed
            .events()
            .contains(DesireControlEvents::QUALITY_SUPPRESS));
        assert!(suppressed.real_rate_scale() <= boosted.real_rate_scale());
    }

    #[test]
    fn amega_hypergrad_tracks_barycenter_curve() {
        use crate::pure::measure::z_space_barycenter;

        let densities = vec![
            unwrap_ok(Tensor::from_vec(1, 2, vec![0.8, 0.2])),
            unwrap_ok(Tensor::from_vec(1, 2, vec![0.3, 0.7])),
        ];
        let weights = vec![1.0, 2.0];
        let result = unwrap_ok(z_space_barycenter(&weights, &densities, 0.1, 0.0, None));
        let mut tape = unwrap_ok(AmegaHypergrad::new(-1.0, 0.05, 1, 2));
        unwrap_ok(tape.accumulate_barycenter_path(&result.intermediates));
        let gradient = tape.gradient();
        assert!(gradient.iter().any(|value| value.abs() > 0.0));
    }

    #[test]
    fn amega_realgrad_accumulates_and_applies() {
        let mut tape = unwrap_ok(AmegaRealgrad::new(0.1, 1, 3));
        let tensor = unwrap_ok(Tensor::from_vec(1, 3, vec![1.0, -2.0, 0.5]));
        unwrap_ok(tape.accumulate_wave(&tensor));
        let mut weights = unwrap_ok(Tensor::from_vec(1, 3, vec![0.0, 0.0, 0.0]));
        unwrap_ok(tape.apply(&mut weights));
        assert!((weights.data()[0] + 0.1).abs() < 1e-6);
        assert!((weights.data()[1] - 0.2).abs() < 1e-6);
        assert!((weights.data()[2] + 0.05).abs() < 1e-6);
    }

    #[test]
    fn amega_realgrad_applies_rust_owned_topos_bias_and_momentum() {
        let mut basis = [0.0; TOPOS_OPTIMIZER_GRADIENT_BIAS_BASIS_DIM];
        basis[0] = 1.0;
        basis[1] = -1.0;
        let control = unwrap_ok(ToposOptimizerStateControl::new(0.2, basis, 1.0, 0.5));
        let mut tape = unwrap_ok(AmegaRealgrad::new(0.1, 1, 2));
        tape.configure_optimizer_state(control);
        let wave = unwrap_ok(Tensor::from_vec(1, 2, vec![1.0, -1.0]));
        let mut weights = unwrap_ok(Tensor::zeros(1, 2));

        unwrap_ok(tape.accumulate_wave(&wave));
        unwrap_ok(tape.apply(&mut weights));
        assert!((tape.optimizer_momentum()[0] - 0.6).abs() < 1e-6);
        assert!((tape.optimizer_momentum()[1] + 0.6).abs() < 1e-6);
        assert!((weights.data()[0] + 0.06).abs() < 1e-6);
        assert!((weights.data()[1] - 0.06).abs() < 1e-6);

        unwrap_ok(tape.accumulate_wave(&wave));
        unwrap_ok(tape.apply(&mut weights));
        assert!((tape.optimizer_momentum()[0] - 0.9).abs() < 1e-6);
        assert!((tape.optimizer_momentum()[1] + 0.9).abs() < 1e-6);
        assert!((weights.data()[0] + 0.15).abs() < 1e-6);
        assert!((weights.data()[1] - 0.15).abs() < 1e-6);
    }

    #[test]
    fn amega_realgrad_clips_outliers_before_optimizer_momentum() {
        let control = unwrap_ok(ToposOptimizerStateControl::new(
            0.0,
            [0.0; TOPOS_OPTIMIZER_GRADIENT_BIAS_BASIS_DIM],
            0.5,
            0.0,
        ));
        let mut tape = unwrap_ok(AmegaRealgrad::new(
            0.1,
            1,
            TOPOS_OPTIMIZER_GRADIENT_BIAS_BASIS_DIM,
        ));
        tape.configure_optimizer_state(control);
        let mut wave = vec![0.0; TOPOS_OPTIMIZER_GRADIENT_BIAS_BASIS_DIM];
        wave[0] = 10.0;
        let wave = unwrap_ok(Tensor::from_vec(
            1,
            TOPOS_OPTIMIZER_GRADIENT_BIAS_BASIS_DIM,
            wave,
        ));
        let mut weights = unwrap_ok(Tensor::zeros(1, TOPOS_OPTIMIZER_GRADIENT_BIAS_BASIS_DIM));

        unwrap_ok(tape.accumulate_wave(&wave));
        unwrap_ok(tape.apply(&mut weights));

        let threshold = (10.0f32 / (TOPOS_OPTIMIZER_GRADIENT_BIAS_BASIS_DIM as f32).sqrt()) / 0.5;
        assert!((tape.optimizer_momentum()[0] - threshold).abs() < 1e-6);
        assert!((weights.data()[0] + 0.1 * threshold).abs() < 1e-6);
        assert!(tape.optimizer_momentum()[1..]
            .iter()
            .all(|value| *value == 0.0));
    }

    #[test]
    fn amega_tapes_accept_one_optimizer_snapshot_state_contract() {
        let signal = unwrap_ok(ToposControlSignal::from_input(ToposControlSignalInput {
            observed_depth: 4,
            visited_volume: 4,
            max_depth: 8,
            max_volume: 8,
            ..ToposControlSignalInput::default()
        }));
        let snapshot = unwrap_ok(signal.optimizer_snapshot(
            1,
            0.05,
            0.01,
            ToposControlPlanOptions {
                training_gain: 1.0,
                ..ToposControlPlanOptions::default()
            },
            None,
            None,
        ));
        let mut hyper = unwrap_ok(AmegaHypergrad::new(-1.0, 0.05, 1, 2));
        let mut real = unwrap_ok(AmegaRealgrad::new(0.01, 1, 2));
        unwrap_ok(configure_amegagrad_optimizer_application(
            &mut hyper,
            &mut real,
            &snapshot.optimizer_application,
        ));

        assert_eq!(
            hyper.optimizer_state_control(),
            snapshot.optimizer_application.optimizer_state_control()
        );
        assert_eq!(
            real.optimizer_state_control(),
            hyper.optimizer_state_control()
        );
        assert_eq!(
            hyper.learning_rate(),
            snapshot.optimizer_application.hyper_learning_rate
        );
        assert_eq!(
            real.learning_rate(),
            snapshot.optimizer_application.real_learning_rate
        );
        assert!(hyper.optimizer_state_control().gradient_bias_scale() > 0.0);
        assert!(hyper.optimizer_state_control().momentum_damping() > 0.0);
    }

    #[test]
    fn amegagrad_optimizer_configuration_is_atomic() {
        let control = unwrap_ok(ToposOptimizerStateControl::new(
            0.2,
            [0.25; TOPOS_OPTIMIZER_GRADIENT_BIAS_BASIS_DIM],
            1.0,
            0.4,
        ));
        let mut hyper = unwrap_ok(AmegaHypergrad::new(-1.0, 0.05, 1, 2));
        let mut real = unwrap_ok(AmegaRealgrad::new(0.01, 1, 2));

        let error =
            configure_amegagrad_optimizer(&mut hyper, &mut real, 0.02, f32::INFINITY, control)
                .unwrap_err();
        assert!(matches!(
            error,
            TensorError::NonPositiveLearningRate { rate } if rate.is_infinite()
        ));
        assert_eq!(hyper.learning_rate(), 0.05);
        assert_eq!(real.learning_rate(), 0.01);
        assert!(hyper.optimizer_state_control().is_neutral());
        assert!(real.optimizer_state_control().is_neutral());
        assert!(hyper.optimizer_momentum().is_empty());
        assert!(real.optimizer_momentum().is_empty());

        unwrap_ok(configure_amegagrad_optimizer(
            &mut hyper, &mut real, 0.02, 0.03, control,
        ));
        assert_eq!(hyper.learning_rate(), 0.02);
        assert_eq!(real.learning_rate(), 0.03);
        assert_eq!(hyper.optimizer_state_control(), control);
        assert_eq!(real.optimizer_state_control(), control);
        assert_eq!(hyper.optimizer_momentum(), &[0.0, 0.0]);
        assert_eq!(real.optimizer_momentum(), &[0.0, 0.0]);
    }

    #[test]
    fn amegagrad_combined_step_commits_both_tapes_atomically() {
        let wave = unwrap_ok(Tensor::from_vec(1, 2, vec![0.5, -0.25]));
        let mut hyper = unwrap_ok(AmegaHypergrad::new(-1.0, 0.05, 1, 2));
        let mut real = unwrap_ok(AmegaRealgrad::new(0.1, 1, 2));
        unwrap_ok(hyper.accumulate_wave(&wave));
        unwrap_ok(real.accumulate_wave(&wave));
        let mut weights = unwrap_ok(Tensor::zeros(1, 2));

        unwrap_ok(apply_amegagrad_step(&mut hyper, &mut real, &mut weights));

        assert!(weights.squared_l2_norm() > 0.0);
        assert!(hyper.gradient().iter().all(|value| *value == 0.0));
        assert!(real.gradient().iter().all(|value| *value == 0.0));
        assert!(hyper.optimizer_momentum().iter().all(|value| *value == 0.0));
        assert!(real.optimizer_momentum().iter().all(|value| *value == 0.0));
    }

    #[test]
    fn amegagrad_combined_step_rolls_back_a_late_realgrad_failure() {
        let mut hyper = unwrap_ok(AmegaHypergrad::new(-1.0, 0.05, 1, 1));
        let mut real = unwrap_ok(AmegaRealgrad::new(f32::MAX, 1, 1));
        let hyper_wave = unwrap_ok(Tensor::from_vec(1, 1, vec![0.5]));
        let real_wave = unwrap_ok(Tensor::from_vec(1, 1, vec![2.0]));
        unwrap_ok(hyper.accumulate_wave(&hyper_wave));
        unwrap_ok(real.accumulate_wave(&real_wave));
        let mut weights = unwrap_ok(Tensor::zeros(1, 1));
        let weights_before = weights.clone();
        let hyper_gradient_before = hyper.gradient().to_vec();
        let real_gradient_before = real.gradient().to_vec();
        let hyper_momentum_before = hyper.optimizer_momentum().to_vec();
        let real_momentum_before = real.optimizer_momentum().to_vec();

        let error = apply_amegagrad_step(&mut hyper, &mut real, &mut weights).unwrap_err();

        assert!(matches!(
            error,
            TensorError::NonFiniteValue {
                label: "realgrad_delta",
                value,
            } if value.is_infinite()
        ));
        assert_eq!(weights, weights_before);
        assert_eq!(hyper.gradient(), hyper_gradient_before.as_slice());
        assert_eq!(real.gradient(), real_gradient_before.as_slice());
        assert_eq!(hyper.optimizer_momentum(), hyper_momentum_before.as_slice());
        assert_eq!(real.optimizer_momentum(), real_momentum_before.as_slice());
    }

    #[test]
    fn amega_realgrad_absorbs_text() {
        let encoder = unwrap_ok(LanguageWaveEncoder::new(-1.0, 0.6));
        let z = unwrap_ok(encoder.encode_z_space("spiral torch realgrad"));
        let mut tape = unwrap_ok(AmegaRealgrad::new(0.05, z.shape().0, z.shape().1));
        unwrap_ok(tape.absorb_text(&encoder, "spiral torch realgrad"));
        assert!(tape
            .gradient()
            .iter()
            .any(|value| value.abs() > f32::EPSILON));
    }

    #[test]
    fn gradient_summary_reports_norms() {
        let summary = GradientSummary::from_slice(&[1.0, -2.0, 0.0, 3.0]);
        assert_eq!(summary.count(), 4);
        assert!((summary.l1() - 6.0).abs() < 1e-6);
        let expected_l2 = (1.0f32 + 4.0 + 0.0 + 9.0).sqrt();
        assert!((summary.l2() - expected_l2).abs() < 1e-6);
        assert!((summary.mean_abs() - 1.5).abs() < 1e-6);
        let expected_rms = expected_l2 / (4.0f32).sqrt();
        assert!((summary.rms() - expected_rms).abs() < 1e-6);
        assert_eq!(summary.linf(), 3.0);
        assert!((summary.sum() - 2.0).abs() < 1e-6);
        assert!((summary.mean() - 0.5).abs() < 1e-6);
        assert!(summary.variance() > 0.0);
        assert!(summary.std() > 0.0);
        assert!(summary.kurtosis() >= 0.0);
        assert_eq!(summary.min(), -2.0);
        assert_eq!(summary.max(), 3.0);
        assert_eq!(summary.positive_count(), 2);
        assert_eq!(summary.negative_count(), 1);
        assert_eq!(summary.zero_count(), 1);
        assert_eq!(summary.near_zero_count(), 1);
        assert!((summary.activation() - 0.75).abs() < 1e-6);
        assert!((summary.sign_lean() - 0.25).abs() < 1e-6);
        let entropy = summary.sign_entropy();
        assert!(entropy > 0.0 && entropy < 1.0);
    }

    #[test]
    fn gradient_summary_from_moments_matches_slice() {
        let from_slice = GradientSummary::from_slice(&[1.0, -2.0, 0.0, 3.0]);
        let from_moments = GradientSummary::from_moments(6.0, 14.0, 3.0, 4);
        assert!((from_slice.l1() - from_moments.l1()).abs() < 1e-6);
        assert!((from_slice.l2() - from_moments.l2()).abs() < 1e-6);
        assert_eq!(from_slice.count(), from_moments.count());
        assert_eq!(from_slice.linf(), from_moments.linf());
        assert!((from_slice.sum_squares() - from_moments.sum_squares()).abs() < 1e-6);
    }

    #[test]
    fn gradient_summary_extended_moments_matches_slice() {
        let values: [f32; 4] = [1.0, -2.0, 0.0, 3.0];
        let from_slice = GradientSummary::from_slice(&values);
        let sum: f32 = values.iter().sum();
        let sum_squares: f32 = values.iter().map(|v| v * v).sum();
        let sum_cubes: f32 = values.iter().map(|v| v * v * v).sum();
        let sum_quartic: f32 = values.iter().map(|v| v * v * v * v).sum();
        let from_moments = GradientSummary::from_extended_moments(
            6.0,
            sum,
            sum_squares,
            sum_cubes,
            sum_quartic,
            3.0,
            values.len(),
        )
        .with_support(
            from_slice.min(),
            from_slice.max(),
            from_slice.positive_count(),
            from_slice.negative_count(),
            from_slice.near_zero_count(),
        );
        assert!((from_slice.sum() - from_moments.sum()).abs() < 1e-6);
        assert!((from_slice.skewness() - from_moments.skewness()).abs() < 1e-6);
        assert!((from_slice.kurtosis() - from_moments.kurtosis()).abs() < 1e-6);
        assert_eq!(from_slice.positive_count(), from_moments.positive_count());
        assert_eq!(from_slice.negative_count(), from_moments.negative_count());
        assert_eq!(from_slice.near_zero_count(), from_moments.near_zero_count());
        assert!((from_slice.sign_entropy() - from_moments.sign_entropy()).abs() < 1e-6);
    }

    #[test]
    fn desire_gradient_interpretation_balances_metrics() {
        let hyper = GradientSummary::from_slice(&[1.0, -0.5, 0.25, 0.75]);
        let real = GradientSummary::from_slice(&[0.05, -0.1, 0.0, 0.1]);
        let interpretation = DesireGradientInterpretation::from_summaries(hyper, real);
        assert!(interpretation.balance() > 1.0);
        assert!(interpretation.penalty_gain() > 1.0);
        let stable = DesireGradientInterpretation::from_summaries(hyper, hyper);
        assert!(stable.stability() > interpretation.stability());
        assert!(stable.bias_mix() > interpretation.bias_mix());
        assert!(stable.observation_gain() >= interpretation.observation_gain());
        assert!(interpretation.hyper_std() > 0.0);
        assert!(interpretation.sharpness() >= 0.0);
        assert!(interpretation.activation() > 0.0);
        assert!(interpretation.sign_alignment() >= 0.0);
        assert!(interpretation.sign_entropy() > 0.0);
        assert!(stable.sign_alignment() >= interpretation.sign_alignment());
    }

    #[test]
    fn gradient_tapes_surface_summary_metrics() {
        let tensor = unwrap_ok(Tensor::from_vec(1, 3, vec![1.0, -2.0, 4.0]));
        let mut hypergrad = unwrap_ok(AmegaHypergrad::new(-1.0, 0.1, 1, 3));
        unwrap_ok(hypergrad.accumulate_wave(&tensor));
        let hyper_summary = hypergrad.summary();
        assert_eq!(hyper_summary.count(), 3);
        assert!(hyper_summary.l2() > 0.0);

        let mut realgrad = unwrap_ok(AmegaRealgrad::new(0.1, 1, 3));
        unwrap_ok(realgrad.accumulate_wave(&tensor));
        let real_summary = realgrad.summary();
        assert_eq!(real_summary.count(), 3);
        let expected_l1: f32 = tensor.data().iter().map(|value| value.abs()).sum();
        assert!((real_summary.l1() - expected_l1).abs() < 1e-6);
    }

    #[test]
    fn hypergrad_summary_stays_in_sync_with_updates() {
        let mut tape = unwrap_ok(AmegaHypergrad::new(-1.0, 0.05, 2, 2));
        let wave = unwrap_ok(Tensor::from_vec(2, 2, vec![0.5, -0.25, 1.2, -0.9]));
        unwrap_ok(tape.accumulate_wave(&wave));
        let after_wave = tape.summary();
        let expected_wave = GradientSummary::from_slice(tape.gradient());
        assert_summary_close(after_wave, expected_wave);

        let prediction = unwrap_ok(Tensor::from_vec(2, 2, vec![0.8, -0.6, 0.3, -0.1]));
        let target = unwrap_ok(Tensor::from_vec(2, 2, vec![0.2, -0.3, 0.05, -0.15]));
        unwrap_ok(tape.accumulate_pair(&prediction, &target));
        let after_pair = tape.summary();
        let expected_pair = GradientSummary::from_slice(tape.gradient());
        assert_summary_close(after_pair, expected_pair);

        let mut weights = unwrap_ok(Tensor::from_vec(2, 2, vec![0.05, -0.05, 0.1, -0.1]));
        unwrap_ok(tape.apply(&mut weights));
        let reset = tape.summary();
        assert_eq!(reset.count(), 4);
        assert!(reset.l1() <= 1e-5);
        assert!(reset.l2() <= 1e-5);
        assert_eq!(reset.near_zero_count(), reset.count());
        assert!(reset.min().abs() <= 1e-6);
        assert!(reset.max().abs() <= 1e-6);
    }

    #[test]
    fn gradient_tapes_scale_with_backend_preserve_summaries() {
        let wave = unwrap_ok(Tensor::from_vec(2, 2, vec![0.5, -0.25, 1.2, -0.9]));
        let mut hypergrad = unwrap_ok(AmegaHypergrad::new(-1.0, 0.05, 2, 2));
        unwrap_ok(hypergrad.accumulate_wave(&wave));
        unwrap_ok(hypergrad.scale_gradient_with_backend(0.5, TensorUtilBackend::Cpu));
        let hyper_summary = hypergrad.summary();
        let expected_hyper = GradientSummary::from_slice(hypergrad.gradient());
        assert_summary_close(hyper_summary, expected_hyper);

        let mut realgrad = unwrap_ok(AmegaRealgrad::new(0.05, 2, 2));
        unwrap_ok(realgrad.accumulate_wave(&wave));
        unwrap_ok(realgrad.scale_gradient_with_backend(0.5, TensorUtilBackend::Cpu));
        for (scaled, original) in realgrad.gradient().iter().zip(wave.data().iter()) {
            assert!((*scaled - original * 0.5).abs() < 1e-6);
        }
    }

    #[cfg(feature = "wgpu_dense")]
    #[test]
    fn hypergrad_accumulate_wave_can_emit_wgpu_backend_when_forced() {
        if !wgpu_dense::is_available() {
            return;
        }
        let _lock = observer_lock();
        let events = Arc::new(Mutex::new(Vec::new()));
        let captured = events.clone();
        let previous = crate::set_thread_meta_observer(Some(Arc::new(move |event| {
            captured
                .lock()
                .unwrap()
                .push((event.op_name, event.data.clone()));
        })));

        let wave = unwrap_ok(Tensor::from_vec(
            2,
            3,
            vec![0.5, -0.25, 0.75, -0.4, 0.2, 0.1],
        ));
        let mut tape = unwrap_ok(AmegaHypergrad::new(-1.0, 0.05, 2, 3));
        unwrap_ok(tape.accumulate_wave_with_backend(&wave, TensorUtilBackend::GpuWgpu));
        crate::set_thread_meta_observer(previous);

        let expected = GradientSummary::from_slice(tape.gradient());
        assert_summary_close(tape.summary(), expected);
        let events = events.lock().unwrap();
        let (_, data) = events
            .iter()
            .find(|(op_name, data)| {
                *op_name == "hypergrad_accumulate_wave" && data["backend"] == "wgpu_dense"
            })
            .expect("wgpu hypergrad accumulate metadata event");
        assert_eq!(data["requested_backend"], "wgpu");
        assert_eq!(data["kernel"], "hypergrad.wgpu_accumulate_wave");
        assert_eq!(data["gradient_finite_values"], 6);
    }

    #[test]
    fn gradient_tapes_ignore_overflow_learning_rate_scale() {
        let mut hypergrad = unwrap_ok(AmegaHypergrad::new(-1.0, f32::MAX, 1, 1));
        hypergrad.scale_learning_rate(2.0);
        assert_eq!(hypergrad.learning_rate(), f32::MAX);

        let mut realgrad = unwrap_ok(AmegaRealgrad::new(f32::MAX, 1, 1));
        realgrad.scale_learning_rate(2.0);
        assert_eq!(realgrad.learning_rate(), f32::MAX);
    }

    #[test]
    fn hypergrad_rejects_non_finite_constructor_scalars() {
        let err = match AmegaHypergrad::new(-1.0, f32::INFINITY, 1, 1) {
            Ok(_) => panic!("non-finite hypergrad learning rate should be rejected"),
            Err(err) => err,
        };
        assert!(matches!(
            err,
            TensorError::NonPositiveLearningRate { rate } if rate.is_infinite()
        ));

        let err = match AmegaHypergrad::new(f32::NAN, 0.1, 1, 1) {
            Ok(_) => panic!("non-finite hypergrad curvature should be rejected"),
            Err(err) => err,
        };
        assert!(matches!(
            err,
            TensorError::NonHyperbolicCurvature { curvature } if curvature.is_nan()
        ));
    }

    #[test]
    fn hypergrad_rejects_overflowing_apply_without_mutating_state() {
        let mut hypergrad = unwrap_ok(AmegaHypergrad::new(-1.0, f32::MAX, 1, 1));
        hypergrad.gradient_mut()[0] = 2.0;
        let gradient_before = hypergrad.gradient().to_vec();
        let mut weights = unwrap_ok(Tensor::zeros(1, 1));
        let weights_before = weights.clone();

        let err = hypergrad
            .apply_with_backend(&mut weights, TensorUtilBackend::Cpu)
            .unwrap_err();

        assert!(matches!(
            err,
            TensorError::NonFiniteValue {
                label: "hypergrad_delta",
                value,
            } if value.is_infinite()
        ));
        assert_eq!(weights, weights_before);
        assert_eq!(hypergrad.gradient(), gradient_before.as_slice());
    }

    #[test]
    fn hypergrad_rejects_overflowing_gradient_scale_without_mutating_state() {
        let mut hypergrad = unwrap_ok(AmegaHypergrad::new(-1.0, 0.1, 1, 1));
        hypergrad.gradient_mut()[0] = 2.0;
        let gradient_before = hypergrad.gradient().to_vec();

        let err = hypergrad
            .scale_gradient_with_backend(f32::MAX, TensorUtilBackend::Cpu)
            .unwrap_err();

        assert!(matches!(
            err,
            TensorError::NonFiniteValue {
                label: "hypergrad_scaled_gradient",
                value,
            } if value.is_infinite()
        ));
        assert_eq!(hypergrad.gradient(), gradient_before.as_slice());
    }

    #[test]
    fn hypergrad_rejects_overflowing_accumulate_pair_without_mutating_state() {
        let mut hypergrad = unwrap_ok(AmegaHypergrad::new(-1.0, 0.1, 1, 1));
        hypergrad.gradient_mut()[0] = f32::MAX;
        let gradient_before = hypergrad.gradient().to_vec();
        let prediction = unwrap_ok(Tensor::from_vec(1, 1, vec![f32::MAX]));
        let target = unwrap_ok(Tensor::zeros(1, 1));

        let err = hypergrad.accumulate_pair(&prediction, &target).unwrap_err();

        assert!(matches!(
            err,
            TensorError::NonFiniteValue {
                label: "hypergrad_accumulate_pair",
                value,
            } if value.is_infinite()
        ));
        assert_eq!(hypergrad.gradient(), gradient_before.as_slice());
    }

    #[test]
    fn realgrad_rejects_overflowing_apply_without_mutating_state() {
        let mut realgrad = unwrap_ok(AmegaRealgrad::new(f32::MAX, 1, 1));
        let wave = unwrap_ok(Tensor::from_vec(1, 1, vec![2.0]));
        unwrap_ok(realgrad.accumulate_wave(&wave));
        let mut weights = unwrap_ok(Tensor::zeros(1, 1));
        let weights_before = weights.clone();
        let gradient_before = realgrad.gradient().to_vec();

        let err = realgrad
            .apply_with_backend(&mut weights, TensorUtilBackend::Cpu)
            .unwrap_err();

        assert!(matches!(
            err,
            TensorError::NonFiniteValue {
                label: "realgrad_delta",
                value,
            } if value.is_infinite()
        ));
        assert_eq!(weights, weights_before);
        assert_eq!(realgrad.gradient(), gradient_before.as_slice());
    }

    #[test]
    fn realgrad_rejects_overflowing_gradient_scale_without_mutating_state() {
        let mut realgrad = unwrap_ok(AmegaRealgrad::new(0.1, 1, 1));
        let wave = unwrap_ok(Tensor::from_vec(1, 1, vec![2.0]));
        unwrap_ok(realgrad.accumulate_wave(&wave));
        let gradient_before = realgrad.gradient().to_vec();

        let err = realgrad
            .scale_gradient_with_backend(f32::MAX, TensorUtilBackend::Cpu)
            .unwrap_err();

        assert!(matches!(
            err,
            TensorError::NonFiniteValue {
                label: "realgrad_scaled_gradient",
                value,
            } if value.is_infinite()
        ));
        assert_eq!(realgrad.gradient(), gradient_before.as_slice());
    }

    #[test]
    fn realgrad_rejects_overflowing_next_weight_without_mutating_state() {
        let mut realgrad = unwrap_ok(AmegaRealgrad::new(f32::MAX, 1, 1));
        let wave = unwrap_ok(Tensor::from_vec(1, 1, vec![-0.5]));
        unwrap_ok(realgrad.accumulate_wave(&wave));
        let mut weights = unwrap_ok(Tensor::from_vec(1, 1, vec![f32::MAX]));
        let weights_before = weights.clone();
        let gradient_before = realgrad.gradient().to_vec();

        let err = realgrad
            .apply_with_backend(&mut weights, TensorUtilBackend::Cpu)
            .unwrap_err();

        assert!(matches!(
            err,
            TensorError::NonFiniteValue {
                label: "realgrad_update",
                value,
            } if value.is_infinite()
        ));
        assert_eq!(weights, weights_before);
        assert_eq!(realgrad.gradient(), gradient_before.as_slice());
    }

    #[test]
    fn gradient_tapes_apply_with_backend_clear_accumulators() {
        let wave = unwrap_ok(Tensor::from_vec(1, 3, vec![0.5, -0.25, 0.75]));

        let mut hypergrad = unwrap_ok(AmegaHypergrad::new(-1.0, 0.05, 1, 3));
        unwrap_ok(hypergrad.accumulate_wave(&wave));
        let mut hyper_weights = unwrap_ok(Tensor::zeros(1, 3));
        unwrap_ok(hypergrad.apply_with_backend(&mut hyper_weights, TensorUtilBackend::Cpu));
        assert!(hyper_weights.squared_l2_norm() > 0.0);
        assert!(hypergrad.gradient().iter().all(|value| value.abs() <= 1e-6));

        let mut realgrad = unwrap_ok(AmegaRealgrad::new(0.1, 1, 3));
        unwrap_ok(realgrad.accumulate_wave(&wave));
        let mut real_weights = unwrap_ok(Tensor::zeros(1, 3));
        unwrap_ok(realgrad.apply_with_backend(&mut real_weights, TensorUtilBackend::Cpu));
        for (weight, grad) in real_weights.data().iter().zip(wave.data().iter()) {
            assert!((*weight + grad * 0.1).abs() < 1e-6);
        }
        assert!(realgrad.gradient().iter().all(|value| value.abs() <= 1e-6));
    }

    #[test]
    fn gradient_tapes_emit_cpu_metadata_for_accumulate_and_update() {
        let _lock = observer_lock();
        let events = Arc::new(Mutex::new(Vec::new()));
        let captured = events.clone();
        let previous = crate::set_thread_meta_observer(Some(Arc::new(move |event| {
            captured
                .lock()
                .unwrap()
                .push((event.op_name, event.data.clone()));
        })));

        let wave = unwrap_ok(Tensor::from_vec(1, 3, vec![0.5, -0.25, 0.75]));
        let prediction = unwrap_ok(Tensor::from_vec(1, 3, vec![0.6, -0.1, 0.4]));
        let target = unwrap_ok(Tensor::from_vec(1, 3, vec![0.1, 0.2, -0.2]));

        let mut hypergrad = unwrap_ok(AmegaHypergrad::new(-1.0, 0.05, 1, 3));
        unwrap_ok(hypergrad.accumulate_wave(&wave));
        unwrap_ok(hypergrad.accumulate_pair(&prediction, &target));
        let mut weights = unwrap_ok(Tensor::zeros(1, 3));
        unwrap_ok(hypergrad.apply_with_backend(&mut weights, TensorUtilBackend::Cpu));

        let mut realgrad = unwrap_ok(AmegaRealgrad::new(0.1, 1, 3));
        unwrap_ok(realgrad.accumulate_wave(&wave));
        unwrap_ok(realgrad.accumulate_pair(&prediction, &target));

        crate::set_thread_meta_observer(previous);

        let events = events.lock().unwrap();
        let find = |op_name: &'static str| {
            events
                .iter()
                .find(|(observed, _)| *observed == op_name)
                .unwrap_or_else(|| panic!("{op_name} metadata event"))
        };

        let (_, hyper_wave) = find("hypergrad_accumulate_wave");
        assert_eq!(hyper_wave["backend"], "cpu");
        assert_eq!(hyper_wave["kind"], "gradient_tape_accumulate");
        assert_eq!(hyper_wave["curvature"], -1.0);
        assert_eq!(hyper_wave["gradient_finite_values"], 3);
        assert!(hyper_wave["gradient_l2"].as_f64().unwrap_or(0.0) > 0.0);

        let (_, hyper_pair) = find("hypergrad_accumulate_pair");
        assert_eq!(hyper_pair["backend"], "cpu");
        assert_eq!(hyper_pair["rhs_cols"], 3);
        assert_eq!(hyper_pair["target_non_finite_values"], 0);

        let (_, hyper_update) = find("hypergrad_apply_update");
        assert_eq!(hyper_update["backend"], "cpu");
        assert_eq!(hyper_update["kind"], "gradient_tape_update");
        assert_eq!(hyper_update["projection_requested_backend"], "cpu");
        assert_eq!(hyper_update["gradient_finite_values"], 3);

        let (_, real_wave) = find("realgrad_accumulate_wave");
        assert_eq!(real_wave["backend"], "cpu");
        assert_eq!(real_wave["kind"], "gradient_tape_accumulate");
        assert_eq!(real_wave["gradient_finite_values"], 3);

        let (_, real_pair) = find("realgrad_accumulate_pair");
        assert_eq!(real_pair["backend"], "cpu");
        assert_eq!(real_pair["prediction_non_finite_values"], 0);
        assert_eq!(real_pair["target_non_finite_values"], 0);
    }

    #[test]
    fn hypergrad_summary_rebuilds_after_manual_mutation() {
        let mut tape = unwrap_ok(AmegaHypergrad::new(-1.0, 0.05, 2, 3));
        let wave = unwrap_ok(Tensor::from_vec(
            2,
            3,
            vec![0.4, -0.3, 0.2, 0.1, -0.5, 0.75],
        ));
        unwrap_ok(tape.accumulate_wave(&wave));
        {
            let gradient = tape.gradient_mut();
            gradient.copy_from_slice(&[0.8, -0.1, 0.0, -0.25, 0.6, -0.9]);
        }
        let summary = tape.summary();
        let expected = GradientSummary::from_slice(tape.gradient());
        assert_summary_close(summary, expected);
    }

    #[test]
    fn hypergrad_summary_recovers_from_non_finite_entries_incrementally() {
        let mut tape = unwrap_ok(AmegaHypergrad::new(-1.0, 0.05, 1, 4));
        {
            let gradient = tape.gradient_mut();
            gradient.copy_from_slice(&[1.0, -2.0, 3.0, -4.0]);
        }
        let baseline = tape.summary();
        assert_eq!(baseline.count(), 4);
        assert!((baseline.l1() - 10.0).abs() < 1e-6);
        assert_eq!(tape.non_finite_count(), 0);
        assert!(!tape.has_non_finite());
        assert!(tape.non_finite_ratio().abs() < 1e-6);

        {
            let gradient = tape.gradient_mut();
            gradient[1] = f32::NAN;
            gradient[2] = f32::INFINITY;
        }
        let pre_repair = tape.summary();
        assert_eq!(pre_repair.count(), 2);
        assert!((pre_repair.l1() - 5.0).abs() < 1e-6);
        assert_eq!(pre_repair.positive_count(), 1);
        assert_eq!(pre_repair.negative_count(), 1);
        assert_eq!(tape.non_finite_count(), 2);
        assert!(tape.has_non_finite());
        assert!((tape.non_finite_ratio() - 0.5).abs() < 1e-6);

        let zeros = unwrap_ok(Tensor::from_vec(1, 4, vec![0.0f32; 4]));
        unwrap_ok(tape.accumulate_wave(&zeros));

        let repaired = tape.summary();
        assert_eq!(repaired.count(), 4);
        assert!((repaired.l1() - 5.0).abs() < 1e-6);
        assert_eq!(repaired.positive_count(), 1);
        assert_eq!(repaired.negative_count(), 1);
        assert_eq!(repaired.near_zero_count(), 2);
        assert!(repaired.min() <= -4.0);
        assert!(repaired.max() >= 1.0);
        assert_eq!(tape.non_finite_count(), 0);
        assert!(!tape.has_non_finite());
        assert!(tape.non_finite_ratio().abs() < 1e-6);
    }

    #[test]
    fn hypergrad_accumulate_wave_reports_repaired_gradient_values() {
        let mut tape = unwrap_ok(AmegaHypergrad::new(-1.0, 0.05, 1, 3));
        tape.gradient_mut()
            .copy_from_slice(&[f32::NAN, 1.0, f32::INFINITY]);
        let events = Arc::new(Mutex::new(Vec::new()));
        let captured = Arc::clone(&events);
        let previous = crate::set_thread_meta_observer(Some(Arc::new(move |event| {
            captured
                .lock()
                .unwrap()
                .push((event.op_name, event.data.clone()));
        })));

        let zeros = unwrap_ok(Tensor::zeros(1, 3));
        unwrap_ok(tape.accumulate_wave_with_backend(&zeros, TensorUtilBackend::Cpu));
        crate::set_thread_meta_observer(previous);

        assert!(tape.gradient().iter().all(|value| value.is_finite()));
        let events = events.lock().unwrap();
        let event = events
            .iter()
            .find(|(op_name, _)| *op_name == "hypergrad_accumulate_wave")
            .expect("hypergrad accumulate metadata event");
        assert_eq!(event.1["gradient_non_finite_values_repaired"], 2);
    }

    #[test]
    fn hypergrad_retune_updates_curvature_and_resets() {
        let mut tape = unwrap_ok(AmegaHypergrad::new(-1.0, 0.05, 1, 2));
        let tensor = unwrap_ok(Tensor::from_vec(1, 2, vec![0.25, -0.4]));
        unwrap_ok(tape.accumulate_wave(&tensor));
        assert!(tape.gradient().iter().any(|value| value.abs() > 0.0));
        unwrap_ok(tape.retune(-0.5, 0.1));
        assert!((tape.curvature() + 0.5).abs() < 1e-6);
        assert!((tape.learning_rate() - 0.1).abs() < 1e-6);
        assert!(tape.gradient().iter().all(|value| value.abs() < 1e-6));
        let guard = tape.topos();
        assert!((guard.curvature() + 0.5).abs() < 1e-6);
    }

    #[test]
    fn amega_realgrad_accumulates_pair() {
        let mut tape = unwrap_ok(AmegaRealgrad::new(0.01, 1, 2));
        let prediction = unwrap_ok(Tensor::from_vec(1, 2, vec![0.5, -0.5]));
        let target = unwrap_ok(Tensor::from_vec(1, 2, vec![0.25, -0.75]));
        unwrap_ok(tape.accumulate_pair(&prediction, &target));
        assert!((tape.gradient()[0] - 0.25).abs() < 1e-6);
        assert!((tape.gradient()[1] - 0.25).abs() < 1e-6);
    }

    #[test]
    fn amega_hypergrad_checkpoint_preserves_topos_gradient_and_momentum() {
        let guard = unwrap_ok(LawvereTierneyGuard::new(1.0e-5, 250.0, 1.0e-4));
        let site = unwrap_ok(
            ZBoxSite::default_for(-0.7).and_then(|site| site.with_radius_window(0.02, 12.0)),
        )
        .with_guard(guard);
        let topos = unwrap_ok(
            OpenCartesianTopos::new(-0.7, 1.0e-5, 500.0, 32, 2)
                .and_then(|topos| topos.with_porosity(0.4))
                .and_then(|topos| topos.with_site(site)),
        );
        let mut tape = unwrap_ok(AmegaHypergrad::with_topos(-0.7, 0.03, 1, 2, topos));
        let control = unwrap_ok(ToposOptimizerStateControl::new(
            0.1,
            [0.25, -0.25, 0.5, -0.5, 0.1, -0.1, 0.2, -0.2, 0.0, 0.3],
            0.8,
            0.5,
        ));
        tape.configure_optimizer_state(control);
        tape.gradient_mut().copy_from_slice(&[0.4, -0.2]);
        let mut weights = unwrap_ok(Tensor::from_vec(1, 2, vec![0.8, -0.6]));
        unwrap_ok(tape.apply(&mut weights));
        tape.gradient_mut().copy_from_slice(&[0.1, 0.3]);

        let encoded = serde_json::to_string(&tape.checkpoint()).unwrap();
        let decoded: AmegaHypergradCheckpoint = serde_json::from_str(&encoded).unwrap();
        let mut restored = unwrap_ok(AmegaHypergrad::from_checkpoint(decoded));

        assert_eq!(restored.checkpoint(), tape.checkpoint());
        let mut expected_weights = weights.clone();
        let mut restored_weights = weights;
        unwrap_ok(tape.apply(&mut expected_weights));
        unwrap_ok(restored.apply(&mut restored_weights));
        assert_eq!(restored_weights.data(), expected_weights.data());
        assert_eq!(restored.optimizer_momentum(), tape.optimizer_momentum());
    }

    #[test]
    fn amega_realgrad_checkpoint_is_lossless_and_rejects_non_finite_state() {
        let mut tape = unwrap_ok(AmegaRealgrad::new(0.02, 1, 2));
        let control = unwrap_ok(ToposOptimizerStateControl::new(
            0.05,
            [0.1, -0.1, 0.2, -0.2, 0.3, -0.3, 0.4, -0.4, 0.0, 0.2],
            0.9,
            0.4,
        ));
        tape.configure_optimizer_state(control);
        tape.gradient_mut().copy_from_slice(&[0.3, -0.5]);
        let mut weights = unwrap_ok(Tensor::from_vec(1, 2, vec![0.2, 0.7]));
        unwrap_ok(tape.apply(&mut weights));
        tape.gradient_mut().copy_from_slice(&[-0.1, 0.25]);

        let checkpoint = tape.checkpoint();
        let mut restored = unwrap_ok(AmegaRealgrad::from_checkpoint(checkpoint.clone()));
        assert_eq!(restored.checkpoint(), checkpoint);
        let mut expected_weights = weights.clone();
        let mut restored_weights = weights;
        unwrap_ok(tape.apply(&mut expected_weights));
        unwrap_ok(restored.apply(&mut restored_weights));
        assert_eq!(restored_weights.data(), expected_weights.data());

        let mut invalid = checkpoint;
        invalid.optimizer_momentum[0] = f32::NAN;
        assert!(matches!(
            AmegaRealgrad::from_checkpoint(invalid),
            Err(TensorError::NonFiniteValue {
                label: "realgrad_checkpoint",
                ..
            })
        ));
    }

    #[test]
    fn random_uniform_respects_bounds_and_is_convertible_to_ndarray() {
        let tensor = unwrap_ok(Tensor::random_uniform(4, 3, -0.25, 0.75, Some(7)));
        assert_eq!(tensor.shape(), (4, 3));
        assert!(tensor
            .data()
            .iter()
            .all(|value| (-0.25..0.75).contains(value)));
        let array = unwrap_ok(Array2::from_shape_vec((4, 3), tensor.data().to_vec()));
        assert_eq!(array.dim(), (4, 3));
        assert_eq!(array[[0, 0]], tensor.data()[0]);
    }

    #[test]
    fn random_initialisers_are_deterministic_with_seed() {
        let left = unwrap_ok(Tensor::random_normal(2, 2, 0.0, 1.0, Some(42)));
        let right = unwrap_ok(Tensor::random_normal(2, 2, 0.0, 1.0, Some(42)));
        assert_eq!(left.data(), right.data());
    }

    #[test]
    fn random_uniform_rejects_invalid_bounds() {
        let err = unwrap_err(Tensor::random_uniform(2, 2, 1.0, 1.0, None));
        assert!(matches!(err, TensorError::InvalidValue { .. }));
    }
}
