// SPDX-License-Identifier: AGPL-3.0-or-later

#![forbid(unsafe_code)]

//! Pure, backend-neutral kernel semantics for SpiralTorch.
//!
//! This crate owns validated data contracts and CPU reference oracles only. It
//! deliberately contains no runtime routing, device discovery, telemetry,
//! allocation, or foreign-function interfaces.

pub mod adamw;
pub mod attention;
pub mod causal_bias;
pub mod causal_wave;
pub mod classification;
pub mod compaction;
mod compensated;
pub mod cosine;
pub mod elementwise;
pub mod euclidean;
pub mod f32_sum;
pub mod fisher_rao;
pub mod gradient_clip;
pub mod graph;
pub mod indexing;
pub mod layout;
pub mod mixture;
pub mod momentum;
pub mod normalization;
mod pair_bias;
pub use pair_bias::softplus_gain;
pub mod poincare;
pub mod pointwise;
pub mod projective;
pub mod rank;
pub mod sgd;
pub mod signed_source;
pub mod topos_resonator;
