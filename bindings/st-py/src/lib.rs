//! Minimal one-binary PyO3 module: `import spiraltorch`

#![allow(clippy::useless_conversion)]

use pyo3::prelude::*;
use pyo3::types::PyModule;
use pyo3::IntoPyObjectExt;

mod autograd;
mod bounded_text;
#[cfg(feature = "nn")]
mod causal_lm;
#[cfg(feature = "nn")]
mod channel_affine;
mod compat;
mod dataset;
mod elliptic;
mod export;
mod f32_buffer;
mod frac;
mod fractional_learning;
#[cfg(feature = "nn")]
mod geometry_artifact;
#[cfg(feature = "nn")]
mod geometry_runtime;
mod hpo;
mod inference;
mod introspect;
mod json;
mod julia_bridge;
mod kv;
mod nn;
#[cfg(feature = "nn")]
mod nn_resident;
mod ops;
mod planner;
mod plugin;
#[cfg(feature = "nn")]
mod psi_synchro;
mod pure;
mod qr;
#[cfg(feature = "kdsl")]
mod rank_adaptation;
mod rec;
#[cfg(feature = "robotics")]
mod robotics;
mod runtime;
mod safety;
mod scale_stack;
mod selfsup;
mod sot;
mod spiral_rl;
mod spiralk;
mod telemetry;
mod tensor;
mod text;
mod theory;
mod topos_resonator;
mod trainer;
mod vision;
#[cfg(feature = "nn")]
mod wave_gate_learning;
#[cfg(feature = "nn")]
mod weights;
mod wgpu;
mod wgpu_rank;
mod wgpu_resident;
mod wgpu_tensor;
mod zpulse;
mod zspace;
mod zspace_generation_evidence;
mod zspace_optimizer;
mod zspace_periodicity;
mod zspace_repetition_unlikelihood;
mod zspace_runtime_protocol_catalog;
mod zspace_semantic_review;
mod zspace_stochastic_schrodinger;

#[cfg(not(feature = "nn"))]
mod psi_synchro {
    use crate::zpulse::PyZPulse;
    use pyo3::prelude::*;
    use pyo3::types::PyModule;

    pub(crate) fn register(py: Python<'_>, parent: &Bound<PyModule>) -> PyResult<()> {
        let module = PyModule::new(py, "psi")?;
        module.add_class::<PyZPulse>()?;
        module.add("__all__", vec!["ZPulseSnapshot"])?;
        module.add(
            "__doc__",
            "Core Z-pulse snapshots (psychoid synchronization compiled without the 'nn' feature).",
        )?;
        parent.add_submodule(&module)?;
        parent.add("ZPulseSnapshot", module.getattr("ZPulseSnapshot")?)?;
        Ok(())
    }
}

mod extras {
    use super::*;
    use pyo3::types::PyDict;
    use pyo3::wrap_pyfunction;
    use std::sync::atomic::{AtomicU64, Ordering};

    pub const GOLDEN_RATIO: f64 = st_core::util::math::GOLDEN_RATIO;
    pub const GOLDEN_ANGLE: f64 = 2.0 * std::f64::consts::PI / (GOLDEN_RATIO * GOLDEN_RATIO);

    static GLOBAL_SEED: AtomicU64 = AtomicU64::new(0);

    #[pyfunction]
    pub fn set_global_seed(seed: u64) {
        GLOBAL_SEED.store(seed, Ordering::SeqCst);
    }

    #[pyfunction]
    pub fn golden_angle() -> f64 {
        GOLDEN_ANGLE
    }

    #[pyfunction]
    pub fn golden_ratio() -> f64 {
        GOLDEN_RATIO
    }

    #[derive(Clone, Copy, Debug)]
    struct OrbitLength {
        pub actual: usize,
        #[allow(dead_code)]
        pub ideal: usize,
    }

    fn nacci_orbits(order: usize, seeds: &[usize], total_steps: usize) -> Vec<OrbitLength> {
        use std::collections::VecDeque;
        assert!(order > 0, "order must be >= 1");
        let mut window: VecDeque<usize> = if seeds.len() >= order {
            seeds[seeds.len() - order..].iter().copied().collect()
        } else {
            let mut w = vec![1usize; order - seeds.len()];
            w.extend_from_slice(seeds);
            w.into_iter().collect()
        };
        let mut remaining = total_steps;
        let mut out = Vec::new();
        while remaining > 0 {
            let ideal: usize = window.iter().sum::<usize>().max(1);
            let take = ideal.min(remaining);
            out.push(OrbitLength {
                actual: take,
                ideal,
            });
            remaining -= take;
            window.pop_front();
            window.push_back(ideal);
        }
        out
    }

    #[pyfunction]
    pub fn fibonacci_pacing(total_steps: usize) -> Vec<usize> {
        nacci_orbits(2, &[1, 1], total_steps)
            .into_iter()
            .map(|o| o.actual)
            .collect()
    }

    #[pyfunction]
    pub fn pack_nacci_chunks(order: usize, total_steps: usize) -> Vec<usize> {
        let mut seeds = vec![1usize; order.saturating_sub(1)];
        if order > 0 {
            seeds.push(2);
        }
        nacci_orbits(order, &seeds, total_steps)
            .into_iter()
            .map(|o| o.actual)
            .collect()
    }

    #[pyfunction]
    pub fn pack_tribonacci_chunks(total_steps: usize) -> Vec<usize> {
        nacci_orbits(3, &[1, 1, 2], total_steps)
            .into_iter()
            .map(|o| o.actual)
            .collect()
    }

    #[pyfunction]
    pub fn pack_tetranacci_chunks(total_steps: usize) -> Vec<usize> {
        nacci_orbits(4, &[1, 1, 2, 4], total_steps)
            .into_iter()
            .map(|o| o.actual)
            .collect()
    }

    #[pyfunction]
    pub fn build_info(py: Python<'_>) -> PyResult<Py<PyDict>> {
        let dict = PyDict::new(py);
        dict.set_item("package", env!("CARGO_PKG_NAME"))?;
        dict.set_item("version", env!("CARGO_PKG_VERSION"))?;
        dict.set_item(
            "profile",
            if cfg!(debug_assertions) {
                "debug"
            } else {
                "release"
            },
        )?;

        let target = PyDict::new(py);
        target.set_item("arch", std::env::consts::ARCH)?;
        target.set_item("os", std::env::consts::OS)?;
        target.set_item("family", std::env::consts::FAMILY)?;
        target.set_item("pointer_width", usize::BITS)?;
        dict.set_item("target", target)?;

        let features = PyDict::new(py);
        features.set_item("cpu", cfg!(feature = "cpu"))?;
        features.set_item("wgpu", cfg!(feature = "wgpu"))?;
        features.set_item("wgpu-rt", cfg!(feature = "wgpu-rt"))?;
        features.set_item("mps", cfg!(feature = "mps"))?;
        features.set_item("cuda", cfg!(feature = "cuda"))?;
        features.set_item("hip", cfg!(feature = "hip"))?;
        features.set_item("hip-real", cfg!(feature = "hip-real"))?;
        features.set_item("logic", cfg!(feature = "logic"))?;
        features.set_item("logic-learn", cfg!(feature = "logic-learn"))?;
        features.set_item("kdsl", cfg!(feature = "kdsl"))?;
        features.set_item("nn", cfg!(feature = "nn"))?;
        features.set_item("rec", cfg!(feature = "rec"))?;
        features.set_item("text", cfg!(feature = "text"))?;
        features.set_item("selfsup", cfg!(feature = "selfsup"))?;
        features.set_item("robotics", cfg!(feature = "robotics"))?;
        dict.set_item("features", features)?;

        Ok(dict.into())
    }

    // ← 引数名を #[pyo3(signature=...)] と一致させる
    #[pyfunction]
    #[pyo3(signature = (n, total_steps, base_radius, radial_growth, base_height, meso_gain, micro_gain, seed=None))]
    #[allow(clippy::too_many_arguments)]
    pub fn generate_plan_batch_ex(
        py: Python<'_>,
        n: usize,
        total_steps: usize,
        base_radius: f64,
        radial_growth: f64,
        base_height: f64,
        meso_gain: f64,
        micro_gain: f64,
        seed: Option<u64>,
    ) -> PyResult<Vec<Py<PyAny>>> {
        let base_seed = seed.unwrap_or_else(|| GLOBAL_SEED.load(Ordering::SeqCst));
        let params = crate::sot::Sot3DParams {
            base_radius,
            radial_growth,
            base_height,
            meso_gain,
            micro_gain,
        };
        let mut out = Vec::with_capacity(n);
        for i in 0..n {
            let s = base_seed.wrapping_add(i as u64);
            let plan = crate::sot::build_plan_seeded(total_steps, params, s)?;
            let obj = Py::new(py, plan)?.into_py_any(py)?;
            out.push(obj);
        }
        Ok(out)
    }

    pub fn register(py: Python<'_>, m: &Bound<PyModule>) -> PyResult<()> {
        m.add_function(wrap_pyfunction!(set_global_seed, m)?)?;
        m.add_function(wrap_pyfunction!(golden_angle, m)?)?;
        m.add_function(wrap_pyfunction!(golden_ratio, m)?)?;
        m.add_function(wrap_pyfunction!(fibonacci_pacing, m)?)?;
        m.add_function(wrap_pyfunction!(pack_nacci_chunks, m)?)?;
        m.add_function(wrap_pyfunction!(pack_tribonacci_chunks, m)?)?;
        m.add_function(wrap_pyfunction!(pack_tetranacci_chunks, m)?)?;
        m.add_function(wrap_pyfunction!(build_info, m)?)?;
        m.add_function(wrap_pyfunction!(generate_plan_batch_ex, m)?)?;
        m.add(
            "__doc__",
            "SpiralTorch extras: seeds/golden/n-bonacci/chunking/plan-batch",
        )?;
        let _ = py;
        Ok(())
    }
}

// ================// ルート #[pymodule]
fn init_spiraltorch_module(py: Python<'_>, m: &Bound<PyModule>) -> PyResult<()> {
    // 1) トップレベル（そのまま import できる）
    extras::register(py, m)?;
    tensor::register(py, m)?;
    autograd::register(py, m)?;
    compat::register(py, m)?;
    pure::register(py, m)?;
    planner::register(py, m)?;
    spiralk::register(py, m)?;
    #[cfg(feature = "kdsl")]
    rank_adaptation::register(py, m)?;
    psi_synchro::register(py, m)?;
    text::register(py, m)?;
    hpo::register(py, m)?;
    inference::register(py, m)?;
    frac::register(py, m)?;
    fractional_learning::register(m)?;
    #[cfg(feature = "nn")]
    geometry_artifact::register(m)?;
    #[cfg(feature = "nn")]
    geometry_runtime::register(m)?;
    #[cfg(feature = "nn")]
    weights::register(m)?;
    #[cfg(feature = "nn")]
    causal_lm::register(m)?;
    #[cfg(feature = "nn")]
    channel_affine::register(m)?;
    scale_stack::register(py, m)?;
    trainer::register(py, m)?;
    vision::register(py, m)?;
    #[cfg(feature = "robotics")]
    robotics::register(py, m)?;
    zspace::register(py, m)?;
    zspace_generation_evidence::register(py, m)?;
    zspace_optimizer::register(py, m)?;
    zspace_periodicity::register(py, m)?;
    zspace_repetition_unlikelihood::register(py, m)?;
    zspace_runtime_protocol_catalog::register(py, m)?;
    zspace_semantic_review::register(py, m)?;
    elliptic::register(py, m)?;
    topos_resonator::register(m)?;
    #[cfg(feature = "nn")]
    wave_gate_learning::register(m)?;
    theory::register(py, m)?;
    qr::register(py, m)?;
    julia_bridge::register(py, m)?;

    // 2) サブモジュール（空でも import 可）
    nn::register(py, m)?;
    spiral_rl::register(py, m)?;
    rec::register(py, m)?;
    safety::register(py, m)?;
    kv::register(py, m)?;
    wgpu::register(py, m)?;
    telemetry::register(py, m)?;
    runtime::register(py, m)?;
    zspace_stochastic_schrodinger::register(py, m)?;
    plugin::register(py, m)?;
    ops::register_module(py, m)?;

    let sot_module = PyModule::new(py, "spiraltorch.sot")?;
    sot::module(py, &sot_module)?;
    m.add_submodule(&sot_module)?;
    m.add("sot", sot_module.clone().unbind().into_any())?;
    m.add("SoT3DPlan", sot_module.getattr("SoT3DPlan")?)?;
    m.add("SoT3DStep", sot_module.getattr("SoT3DStep")?)?;
    m.add("MacroSummary", sot_module.getattr("MacroSummary")?)?;

    let export_module = PyModule::new(py, "export")?;
    export::register(py, &export_module)?;
    m.add_submodule(&export_module)?;

    let selfsup_mod = PyModule::new(py, "selfsup")?;
    selfsup::register(py, &selfsup_mod)?;
    m.add_submodule(&selfsup_mod)?;

    dataset::register(py, m)?;

    let linalg = PyModule::new(py, "linalg")?;
    linalg.add("__doc__", "Linear algebra utilities")?;
    m.add_submodule(&linalg)?;

    let ecosystem = PyModule::new(py, "ecosystem")?;
    ecosystem.add("__doc__", "Integrations & ecosystem glue")?;
    m.add_submodule(&ecosystem)?;

    // 3) __all__
    #[allow(unused_mut)]
    let mut exports = vec![
        "Tensor",
        "AutogradTensor",
        "AutogradPackedRhs",
        "AUTOGRAD_CONTRACT_VERSION",
        "AUTOGRAD_SEMANTIC_OWNER",
        "from_dlpack",
        "to_dlpack",
        "CpuSimdPackedRhs",
        "cpu_simd_prepack_rhs",
        "ComplexTensor",
        "OpenCartesianTopos",
        "ZBox",
        "ZBoxSite",
        "LanguageWaveEncoder",
        "Hypergrad",
        "Realgrad",
        "TensorBiome",
        "GradientSummary",
        "NonCollapseSnapshot",
        "ZPulseSnapshot",
        "ZSpaceBarycenter",
        "BarycenterIntermediate",
        "z_space_barycenter",
        "mean_tensors_scaled",
        "RankPlan",
        "plan",
        "plan_topk",
        "describe_device",
        "hip_probe",
        "mps_probe",
        "probe_gpu_path",
        "EllipticWarp",
        "EllipticTelemetry",
        "lorentzian_metric_scaled",
        "assemble_zrelativity_model",
        "gaussian_resonance",
        "breathing_resonance",
        "ResonanceProfile",
        "RGOperator",
        "RGFlowTrajectory",
        "RGFlowSolution",
        "RGFlowModel",
        "RgFlowNode",
        "ScaleFixedPoint",
        "RgFlowLattice",
        "spiralk",
        "nn",
        "frac",
        "selfsup",
        "sot",
        "SoT3DPlan",
        "SoT3DStep",
        "MacroSummary",
        "dataset",
        "linalg",
        "spiral_rl",
        "rec",
        "safety",
        "kv",
        "wgpu",
        "telemetry",
        "plugin",
        "ops",
        "ecosystem",
        "hpo",
        "inference",
        "export",
        "LinearModel",
        "ModuleTrainer",
        "LinearTrainer",
        "mean_squared_error",
        "ImageTensor",
        "TransformPipeline",
        "VisionSample",
        "TensorVisionDataset",
        "VisionBatch",
        "VisionDataLoader",
        "VisionModel",
        "CanvasTransformer",
        "CanvasSnapshot",
        "CanvasProjector",
        "ChronoSnapshot",
        "ZSpaceStreamFrame",
        "StreamedVolume",
        "apply_vision_update",
        "vision_dataset_catalog",
        "vision_dataset_descriptor",
        "vision_model_catalog",
        "vision_model_descriptor",
        "vision_transform_audit_catalog",
        "vision_standard_classification_pipeline",
        "vision_create_classification_model",
        "ScaleStack",
        "scalar_scale_stack",
        "semantic_scale_stack",
        "scale_stack",
        "golden_ratio",
        "golden_angle",
        "set_global_seed",
        "fibonacci_pacing",
        "pack_nacci_chunks",
        "pack_tribonacci_chunks",
        "pack_tetranacci_chunks",
        "build_info",
        "generate_plan_batch_ex",
        "describe_wgpu_softmax_variants",
        "gl_coeffs_adaptive",
        "fracdiff_gl_1d",
        "FractionalGlKernel",
        "FractionalGlAngleChart",
        "FractionalGlLearningBatch",
        "FractionalGlGainLearningBatch",
        "fft_radix2",
        "fft_radix4",
        "fft_complex32",
        "fft_real",
        "drl_default_thresholds",
        "drl_analyse_word",
        "drl_analyze_word",
        "drl_existence_load",
        "drl_safe_radii",
        "drl_frame_hazard",
        "drl_trainer_penalty",
        "drl_aggregate_penalty",
        "drl_frame_summary",
        "kv_redis_available",
        "kv_choice_schema_fields",
        "kv_rank_choice_key",
        "kv_choice_key_from_rank_plan",
        "kv_choice_from_rank_plan",
        "kv_json_set_options",
        "kv_redis_set_json",
        "kv_redis_get_json",
        "kv_redis_set_choice",
        "kv_redis_get_choice",
        "kv_redis_push_choice",
        "kv_redis_lrange_choice",
        "wgpu_kernel_reports_available",
        "wgpu_kernel_catalog",
        "wgpu_kernel_descriptor",
        "wgpu_rank_kernel_report",
        "wgpu_kernel_report_from_rank_plan",
        "wgpu_softmax_kernel_report",
        "zspace_eval",
        "zspace_snapshot",
        "softlogic_feedback",
        "clear_zspace_feedback",
        "describe_zspace",
        "softlogic_signal",
        "SpiralKFftPlan",
        "MaxwellSpiralKBridge",
        "MaxwellSpiralKHint",
        "ContextualLagrangianGate",
        "ContextualPulseFrame",
        "token_scale_stack",
        "token_coherence_levels",
    ];

    #[cfg(feature = "robotics")]
    exports.push("robotics");

    #[cfg(feature = "nn")]
    exports.extend_from_slice(&[
        "NetworkTrainer",
        "SafeTensorArchive",
        "CausalTargetAlignment",
        "NativeCausalLm",
        "NativeCausalLmEvaluation",
        "NativeCausalLmEvaluationComparison",
        "NativeCausalLmAnswerComparison",
        "NativeCausalLmGradients",
        "NativeCausalLmLoraGradients",
        "NativeCausalLmAccumulator",
        "NativeCausalLmAdaptationGradients",
        "NativeCausalLmTrainingPrefixCache",
        "NativeCausalLmTrainingSession",
        "NativeCausalLmLineTrainingSession",
        "NativeCausalLmTrainingSessionStep",
        "NativeCausalLmTrainer",
        "NativeCausalLmTrainingStep",
        "NativeCausalLmObservedTrainingStep",
        "NativeCausalLmGenerator",
        "NativeCausalLmContext",
        "NativeCausalLmGenerationStep",
        "NativeGeometryAdamW",
        "NdTensor",
        "ChannelAffineKernel",
        "ChannelAffineLearningBatch",
        "WaveGateKernel",
        "WaveGateLearningBatch",
        "Identity",
        "Scaler",
        "NonLiner",
        "Dropout",
        "ZSpaceCoherenceSequencer",
        "CurvatureScheduler",
        "CurvatureDecision",
        "is_swap_invariant",
    ]);

    #[cfg(feature = "kdsl")]
    exports.extend_from_slice(&[
        "RankAdaptationSession",
        "RankAdaptationSelection",
        "RANK_ADAPTATION_CONTRACT_VERSION",
        "RANK_ADAPTATION_SEMANTIC_OWNER",
        "SpiralKContext",
        "SpiralKWilsonMetrics",
        "SpiralKHeuristicHint",
        "SpiralKAiRewriteConfig",
        "SpiralKAiRewritePrompt",
        "wilson_lower_bound",
        "should_rewrite",
        "synthesize_program",
        "rewrite_with_wilson",
        "rewrite_with_ai",
    ]);

    m.add("__all__", exports)?;
    Ok(())
}

// ================#[pymodule]
// Preserve the existing GIL contract until free-threaded callbacks are audited.
#[pymodule(gil_used = true)]
fn spiraltorch(py: Python<'_>, m: &Bound<PyModule>) -> PyResult<()> {
    init_spiraltorch_module(py, m)
}

// ================#[pymodule] (alias for maturin's `_native` expectation)
#[pymodule(gil_used = true)]
fn spiraltorch_native(py: Python<'_>, m: &Bound<PyModule>) -> PyResult<()> {
    init_spiraltorch_module(py, m)
}
