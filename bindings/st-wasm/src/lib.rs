#![cfg_attr(not(target_arch = "wasm32"), allow(dead_code))]

mod api_llm_policy;
mod autograd;
#[cfg(all(target_arch = "wasm32", feature = "nn"))]
mod causal_lm;
#[cfg(all(target_arch = "wasm32", feature = "nn"))]
mod channel_affine;
mod choice_orbit;
mod cobol;
mod concept_diffusion;
mod cosmology;
mod elliptic_learning;
mod fractal_field;
#[cfg(target_arch = "wasm32")]
mod fractional_learning;
mod free_energy;
mod generation_control;
mod generation_evidence;
#[cfg(all(target_arch = "wasm32", feature = "nn"))]
mod geometry_artifact;
mod imaginary_time_schrodinger;
#[cfg(all(target_arch = "wasm32", feature = "nn"))]
mod language_supervision;
mod periodicity;
#[cfg(target_arch = "wasm32")]
mod poincare;
#[cfg(all(target_arch = "wasm32", feature = "nn"))]
mod query_mixture;
mod rank_adaptation;
mod rank_plan;
mod repetition_unlikelihood;
mod reports;
mod runtime_execution_plan;
mod runtime_probe;
mod runtime_protocol_catalog;
mod runtime_route;
mod scale_stack;
mod semantic_review;
mod temperature_control;
mod tensor_execution_receipt;
mod tensor_mean;
#[cfg(target_arch = "wasm32")]
mod token_decoding;
mod topos_control;
mod topos_policy;
mod topos_resonator;
mod topos_route;
mod trainer_checkpoint;
mod trainer_external;
mod trainer_optimizer;
mod training_projection;
mod zspace_coherence;
mod zspace_fusion;
mod zspace_optimizer;
mod zspace_posterior;
mod zspace_schrodinger_complex;
mod zspace_stochastic_schrodinger;
mod zspace_text;

#[cfg(all(target_arch = "wasm32", feature = "nn"))]
mod byte_lm;
#[cfg(target_arch = "wasm32")]
mod canvas;
#[cfg(target_arch = "wasm32")]
mod cobol_bridge;
#[cfg(target_arch = "wasm32")]
mod fft;
#[cfg(target_arch = "wasm32")]
mod mellin;
#[cfg(all(target_arch = "wasm32", feature = "nn"))]
pub use byte_lm::*;
#[cfg(all(target_arch = "wasm32", feature = "nn"))]
mod nn_resident;
#[cfg(target_arch = "wasm32")]
mod tuner;
mod utils;
#[cfg(all(target_arch = "wasm32", feature = "nn"))]
mod wave_gate_learning;
#[cfg(all(target_arch = "wasm32", feature = "nn"))]
pub use nn_resident::*;
#[cfg(all(target_arch = "wasm32", feature = "nn"))]
pub use query_mixture::*;
#[cfg(all(target_arch = "wasm32", feature = "nn"))]
pub use wave_gate_learning::*;
#[cfg(all(target_arch = "wasm32", feature = "webgpu"))]
mod wgpu_resident;
#[cfg(all(target_arch = "wasm32", feature = "webgpu"))]
pub use wgpu_resident::*;
#[cfg(all(target_arch = "wasm32", feature = "webgpu"))]
mod wgpu_tensor;
#[cfg(all(target_arch = "wasm32", feature = "webgpu"))]
pub use wgpu_tensor::*;
#[cfg(all(target_arch = "wasm32", feature = "webgpu"))]
mod vision_transforms;
#[cfg(all(target_arch = "wasm32", feature = "webgpu"))]
pub use vision_transforms::*;
#[cfg(all(target_arch = "wasm32", feature = "webgpu"))]
mod vision_resident;
#[cfg(all(target_arch = "wasm32", feature = "webgpu"))]
pub use vision_resident::*;
#[cfg(all(target_arch = "wasm32", feature = "webgpu"))]
mod vision_trainer;
#[cfg(all(target_arch = "wasm32", feature = "webgpu"))]
pub use vision_trainer::*;

pub use api_llm_policy::*;
pub use autograd::*;
#[cfg(target_arch = "wasm32")]
pub use canvas::*;
#[cfg(all(target_arch = "wasm32", feature = "nn"))]
pub use causal_lm::*;
#[cfg(all(target_arch = "wasm32", feature = "nn"))]
pub use channel_affine::*;
pub use choice_orbit::*;
pub use cobol::*;
#[cfg(target_arch = "wasm32")]
pub use cobol_bridge::*;
pub use concept_diffusion::*;
pub use cosmology::*;
#[cfg(target_arch = "wasm32")]
pub use elliptic_learning::*;
#[cfg(target_arch = "wasm32")]
pub use fft::*;
pub use fractal_field::*;
#[cfg(target_arch = "wasm32")]
pub use fractional_learning::*;
pub use free_energy::*;
pub use generation_control::*;
pub use generation_evidence::*;
#[cfg(all(target_arch = "wasm32", feature = "nn"))]
pub use geometry_artifact::*;
pub use imaginary_time_schrodinger::*;
#[cfg(all(target_arch = "wasm32", feature = "nn"))]
pub use language_supervision::*;
#[cfg(target_arch = "wasm32")]
pub use mellin::*;
pub use periodicity::*;
#[cfg(target_arch = "wasm32")]
pub use poincare::*;
#[cfg(target_arch = "wasm32")]
pub use rank_adaptation::*;
#[cfg(target_arch = "wasm32")]
pub use rank_plan::*;
pub use repetition_unlikelihood::*;
pub use reports::*;
pub use runtime_execution_plan::*;
pub use runtime_probe::*;
pub use runtime_protocol_catalog::*;
pub use runtime_route::*;
pub use scale_stack::*;
pub use semantic_review::*;
pub use temperature_control::*;
pub use tensor_execution_receipt::*;
pub use tensor_mean::*;
#[cfg(target_arch = "wasm32")]
pub use token_decoding::*;
pub use topos_control::*;
pub use topos_policy::*;
#[cfg(target_arch = "wasm32")]
pub use topos_resonator::*;
pub use topos_route::*;
pub use trainer_checkpoint::*;
pub use trainer_external::*;
pub use trainer_optimizer::*;
pub use training_projection::*;
#[cfg(target_arch = "wasm32")]
pub use tuner::*;
pub use zspace_coherence::*;
pub use zspace_fusion::*;
pub use zspace_optimizer::*;
pub use zspace_posterior::*;
pub use zspace_schrodinger_complex::*;
pub use zspace_stochastic_schrodinger::*;
pub use zspace_text::*;
