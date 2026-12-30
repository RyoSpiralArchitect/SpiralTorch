// SPDX-License-Identifier: AGPL-3.0-or-later
// © 2025 Ryo ∴ SpiralArchitect (kishkavsesvit@icloud.com)
// Part of SpiralTorch — Licensed under AGPL-3.0-or-later.
// Unauthorized derivative works or closed redistribution prohibited under AGPL §13.

pub mod api_llm_route_policy;
pub mod autopilot;
pub mod blackcat;
mod canonical_json;
#[cfg(feature = "golden")]
pub mod golden;
pub(crate) mod persistence;
pub use persistence::{
    atomic_create_new, atomic_create_new_with_status, AtomicNewDestination, AtomicPublishError,
};
#[cfg(feature = "kdsl")]
pub mod rank_adaptation;
pub mod route_selection;
pub mod topos_route_policy;
pub mod trainer_checkpoint;
pub mod trainer_external;
pub mod trainer_optimizer;
pub mod zspace_evidence;
pub mod zspace_generation_evidence;
pub mod zspace_optimizer;
pub mod zspace_optimizer_feedback;
pub mod zspace_periodicity;
pub mod zspace_repetition_objective;
pub mod zspace_repetition_scope;
pub mod zspace_repetition_unlikelihood;
pub mod zspace_runtime_protocol_catalog;
pub mod zspace_semantic_review;
pub mod zspace_stochastic_schrodinger;
