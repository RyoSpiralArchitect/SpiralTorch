// SPDX-License-Identifier: AGPL-3.0-or-later
// © 2025 Ryo ∴ SpiralArchitect (kishkavsesvit@icloud.com)
// Part of SpiralTorch — Licensed under AGPL-3.0-or-later.
// Unauthorized derivative works or closed redistribution prohibited under AGPL §13.

//! SynchroMonolith implementation for PSI synchronisation across Z-space branches.
//!
//! This module transliterates the in-process MetaMEMB sampler and circle-map
//! identification pipeline into a Rust-centric engine that can coordinate
//! multiple branches embedded in the Z space. The design keeps the numerical
//! flow of the original prototype (ticker → sampler → κ(γ) identification →
//! Arnold tongue heat-map) while exposing an idiomatic, deterministic API that
//! can be slotted into higher-level PSI experiments.

use super::circle_map::{
    checked_grid_size, drive_detuning, fit_observations, grid_axis, measure_rotation,
    phase_increment, phase_modulation, PhaseObservation, SectionDeadline,
};
use std::f64::consts::PI;
use std::fmt;
use std::path::{Path, PathBuf};

use ndarray::Array2;
use plotters::prelude::*;
use st_tensor::{emit_tensor_op, emit_tensor_op_meta};
use thiserror::Error;

/// Shared synchronisation state propagated between the in-proc components.
#[derive(Clone, Debug)]
pub struct SyncState {
    pub tau: f64,
    pub step: f64,
    pub seed: u64,
    pub epoch: u64,
    pub gamma: f64,
    pub lam: f64,
    pub wd: f64,
    pub omega0: f64,
    pub drift_coupled: f64,
    pub poincare: bool,
}

impl Default for SyncState {
    fn default() -> Self {
        Self {
            tau: 0.0,
            step: 0.01,
            seed: 42,
            epoch: 0,
            gamma: 1.3,
            lam: 1.0,
            wd: 0.7,
            omega0: 0.72,
            drift_coupled: 1.05,
            poincare: true,
        }
    }
}

/// Minimal MetaMEMB sampler expressed with vector-friendly primitives.
#[derive(Clone, Debug)]
pub struct MetaMembModel {
    delta: [f64; 3],
    omega: [f64; 3],
    theta: [f64; 3],
}

impl Default for MetaMembModel {
    fn default() -> Self {
        Self {
            delta: [0.03, 0.05, 0.02],
            omega: [1.2, 0.9, 1.6],
            theta: [0.0, 1.0, 2.5],
        }
    }
}

impl MetaMembModel {
    /// Compute the phase at time `t`, excluding inactive modulation channels.
    pub fn phi_sample(&self, t: f64, branch: &PsiBranchConfig) -> f64 {
        self.observation(t, branch).turns()
    }

    fn observation(&self, t: f64, branch: &PsiBranchConfig) -> PhaseObservation {
        let gain = branch.lam * libm::pow(branch.drift_coupled, branch.gamma);
        let modulation = phase_modulation(t, gain, &self.delta, &self.omega, &self.theta);
        PhaseObservation::sampled(t, branch.omega0, branch.wd, branch.phase0, modulation)
    }
}

/// Configuration for an individual PSI branch embedded in Z space.
#[derive(Clone, Debug)]
pub struct PsiBranchConfig {
    pub branch_id: String,
    pub gamma: f64,
    pub lam: f64,
    pub wd: f64,
    pub omega0: f64,
    pub drift_coupled: f64,
    pub phase0: f64,
    pub samples: usize,
    pub step: f64,
    pub z_coordinate: f32,
}

impl PsiBranchConfig {
    pub fn with_state(branch_id: impl Into<String>, state: &SyncState, samples: usize) -> Self {
        Self {
            branch_id: branch_id.into(),
            gamma: state.gamma,
            lam: state.lam,
            wd: state.wd,
            omega0: state.omega0,
            drift_coupled: state.drift_coupled,
            phase0: 0.0,
            samples,
            step: state.step,
            z_coordinate: 0.0,
        }
    }
}

/// Aggregated report returned for every synchronised branch.
#[derive(Clone, Debug)]
pub struct PsiBranchReport {
    pub branch: PsiBranchConfig,
    pub phi_samples: Vec<f64>,
    pub omega_hat: f64,
    pub kappa_hat: f64,
    pub rmse: f64,
    pub lam_grid: Vec<f64>,
    pub wd_grid: Vec<f64>,
    pub heatmap: Array2<f64>,
    pub best_lock: RationalLock,
    pub heatmap_path: Option<PathBuf>,
}

/// A rational approximation recovered from the rotation number sweep.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct RationalLock {
    pub p: i32,
    pub q: i32,
    pub error: f64,
    pub lambda: f64,
    pub wd: f64,
}

impl Default for RationalLock {
    fn default() -> Self {
        Self {
            p: 0,
            q: 1,
            error: f64::MAX,
            lambda: 0.0,
            wd: 0.0,
        }
    }
}

impl fmt::Display for RationalLock {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "{}/{} @ λ={:.4} ω_d={:.4} (ε={:.3e})",
            self.p, self.q, self.lambda, self.wd, self.error
        )
    }
}

/// Compatibility errors for [`PsiSynchroMonolith::synchronise_branches`].
/// See [`PsiBranchError`] for the exact failure stage.
#[derive(Debug, Error)]
pub enum PsiSyncError {
    #[error("branch '{branch_id}' has insufficient usable phase samples (requested {samples})")]
    InsufficientSamples { branch_id: String, samples: usize },

    #[error("unable to render heatmap for branch '{branch_id}': {reason}")]
    Plot { branch_id: String, reason: String },
}

/// Detailed errors from [`PsiSynchroMonolith::synchronise_branches_detailed`].
#[derive(Debug, Error)]
#[non_exhaustive]
pub enum PsiBranchError {
    #[error("branch '{branch_id}' requires at least three samples (requested {samples})")]
    InsufficientSamples { branch_id: String, samples: usize },

    #[error("cannot reserve {samples} phase observations for branch '{branch_id}'")]
    ObservationCapacity { branch_id: String, samples: usize },

    #[error("phase increments do not identify a coupling for branch '{branch_id}'")]
    Unidentifiable { branch_id: String },

    #[error("no valid circle-map measurements for branch '{branch_id}'")]
    NoValidCells { branch_id: String },

    #[error("unable to render heatmap for branch '{branch_id}': {reason}")]
    Plot { branch_id: String, reason: String },
}

impl PsiBranchError {
    fn compatibility(self, requested: usize) -> PsiSyncError {
        match self {
            Self::InsufficientSamples { branch_id, samples }
            | Self::ObservationCapacity { branch_id, samples } => {
                PsiSyncError::InsufficientSamples { branch_id, samples }
            }
            Self::Unidentifiable { branch_id } => PsiSyncError::InsufficientSamples {
                branch_id,
                samples: requested,
            },
            Self::NoValidCells { branch_id } => PsiSyncError::Plot {
                branch_id,
                reason: "no valid circle-map measurements".into(),
            },
            Self::Plot { branch_id, reason } => PsiSyncError::Plot { branch_id, reason },
        }
    }
}

/// Configuration shared across the PSI monolith.
#[derive(Clone, Debug)]
pub struct PsiSynchroConfig {
    pub lam_range: (f64, f64, usize),
    pub wd_range: (f64, f64, usize),
    pub burn: usize,
    pub sample: usize,
    pub qmax: usize,
    pub out_dir: Option<PathBuf>,
}

impl Default for PsiSynchroConfig {
    fn default() -> Self {
        Self {
            lam_range: (0.0, 2.0, 60),
            wd_range: (0.3, 1.2, 80),
            burn: 200,
            sample: 300,
            qmax: 8,
            out_dir: None,
        }
    }
}

/// Deterministic translation of the MetaMEMB synchro-monolith.
#[derive(Clone, Debug)]
pub struct PsiSynchroMonolith {
    model: MetaMembModel,
    base_state: SyncState,
    config: PsiSynchroConfig,
}

impl PsiSynchroMonolith {
    pub fn new(base_state: SyncState, config: PsiSynchroConfig) -> Self {
        Self {
            model: MetaMembModel::default(),
            base_state,
            config,
        }
    }

    pub fn with_model(
        base_state: SyncState,
        config: PsiSynchroConfig,
        model: MetaMembModel,
    ) -> Self {
        Self {
            model,
            base_state,
            config,
        }
    }

    /// Runs the synchronisation pipeline for all requested branches.
    ///
    /// Insufficient or unidentifiable observations map to
    /// [`PsiSyncError::InsufficientSamples`]; an unavailable heatmap
    /// (including an empty grid) maps to [`PsiSyncError::Plot`].
    pub fn synchronise_branches(
        &self,
        branches: &[PsiBranchConfig],
    ) -> Result<Vec<PsiBranchReport>, PsiSyncError> {
        branches
            .iter()
            .map(|b| {
                self.run_branch(b.clone())
                    .map_err(|e| e.compatibility(b.samples))
            })
            .collect()
    }

    /// As [`Self::synchronise_branches`], distinguishing storage, fit,
    /// grid and rendering failures. The same branch order and first
    /// failure apply; this does not run a second, diagnostic pass.
    pub fn synchronise_branches_detailed(
        &self,
        branches: &[PsiBranchConfig],
    ) -> Result<Vec<PsiBranchReport>, PsiBranchError> {
        branches
            .iter()
            .map(|b| self.run_branch(b.clone()))
            .collect()
    }

    fn run_branch(&self, branch: PsiBranchConfig) -> Result<PsiBranchReport, PsiBranchError> {
        if branch.samples < 3 {
            return Err(PsiBranchError::InsufficientSamples {
                branch_id: branch.branch_id.clone(),
                samples: branch.samples,
            });
        }

        // Keep the observed drive and clock intact. Clamping a short
        // positive step can invent coincident observations and coupling.
        if !branch.wd.is_finite()
            || branch.wd <= 0.
            || !branch.step.is_finite()
            || branch.step <= 0.
        {
            return Err(PsiBranchError::Unidentifiable {
                branch_id: branch.branch_id,
            });
        }

        let observations = self.sample_branch(&branch)?;
        if observations.len() != branch.samples {
            return Err(PsiBranchError::Unidentifiable {
                branch_id: branch.branch_id,
            });
        }
        let estimate = fit_observations(&observations, branch.lam).ok_or_else(|| {
            PsiBranchError::Unidentifiable {
                branch_id: branch.branch_id.clone(),
            }
        })?;
        let heatmap = self
            .heatmap_for_branch(&branch, estimate.kappa_hat)
            .ok_or_else(|| PsiBranchError::NoValidCells {
                branch_id: branch.branch_id.clone(),
            })?;

        let heatmap_path = if let Some(dir) = &self.config.out_dir {
            Some(
                self.render_heatmap(dir, &branch, &heatmap, estimate.kappa_hat)
                    .map_err(|err| PsiBranchError::Plot {
                        branch_id: branch.branch_id.clone(),
                        reason: err,
                    })?,
            )
        } else {
            None
        };

        let report = PsiBranchReport {
            branch,
            phi_samples: observations
                .into_iter()
                .map(PhaseObservation::turns)
                .collect(),
            omega_hat: estimate.omega_hat,
            kappa_hat: estimate.kappa_hat,
            rmse: estimate.rmse,
            lam_grid: heatmap.lam_grid.clone(),
            wd_grid: heatmap.wd_grid.clone(),
            heatmap: heatmap.matrix,
            best_lock: heatmap.best_lock,
            heatmap_path,
        };
        emit_psi_sync_branch_meta(&self.config, &report);
        Ok(report)
    }

    fn sample_branch(
        &self,
        branch: &PsiBranchConfig,
    ) -> Result<Vec<PhaseObservation>, PsiBranchError> {
        let mut phi = Vec::new();
        phi.try_reserve_exact(branch.samples)
            .map_err(|_| PsiBranchError::ObservationCapacity {
                branch_id: branch.branch_id.clone(),
                samples: branch.samples,
            })?;
        let td = 2.0 * PI / branch.wd;
        let origin = self.base_state.tau;
        let mut next_sample = SectionDeadline::default();
        let mut t = origin;
        while phi.len() < branch.samples {
            // If multiple sections crossed in the same tick, the next
            // deadline is already reached and this returns t unchanged.
            let Some(tick) = next_sample.first_tick(origin, t, branch.step) else {
                break;
            };
            t = tick;
            phi.push(self.model.observation(t, branch));
            next_sample.advance(td);
        }
        Ok(phi)
    }

    fn heatmap_for_branch(
        &self,
        branch: &PsiBranchConfig,
        kappa_hat: f64,
    ) -> Option<HeatmapResult> {
        let (lam_min, lam_max, lam_bins) = self.config.lam_range;
        let (wd_min, wd_max, wd_bins) = self.config.wd_range;
        if lam_bins == 0 || wd_bins == 0 || self.config.sample == 0 {
            return None;
        }

        let cells = checked_grid_size(lam_bins, wd_bins)?;
        let lam_grid = grid_axis(lam_min, lam_max, lam_bins)?;
        let wd_grid = grid_axis(wd_min, wd_max, wd_bins)?;
        let mut data = Vec::new();
        data.try_reserve_exact(cells).ok()?;
        data.resize(cells, 0.);
        let mut matrix = Array2::from_shape_vec((lam_bins, wd_bins), data).ok()?;
        let mut best_lock: Option<RationalLock> = None;

        for (i, &lam) in lam_grid.iter().enumerate() {
            let kappa = kappa_hat * lam;
            for (j, &wd) in wd_grid.iter().enumerate() {
                let Some(omega) = drive_detuning(branch.omega0, wd) else {
                    continue;
                };
                let Some(cell) = measure_rotation(
                    omega,
                    kappa,
                    self.config.burn,
                    self.config.sample,
                    self.config.qmax,
                ) else {
                    continue;
                };
                matrix[[i, j]] = cell.strength;
                if best_lock.is_none_or(|current| cell.error < current.error) {
                    best_lock = Some(RationalLock {
                        p: cell.ratio_p,
                        q: cell.ratio_q,
                        error: cell.error,
                        lambda: lam,
                        wd,
                    });
                }
            }
        }

        Some(HeatmapResult {
            lam_grid,
            wd_grid,
            matrix,
            best_lock: best_lock?,
        })
    }

    fn render_heatmap(
        &self,
        out_dir: &Path,
        branch: &PsiBranchConfig,
        heatmap: &HeatmapResult,
        kappa_hat: f64,
    ) -> Result<PathBuf, String> {
        std::fs::create_dir_all(out_dir).map_err(|e| e.to_string())?;
        let filename = format!(
            "heatmap_{}_gamma_{:.2}.png",
            branch.branch_id.replace(':', "-"),
            branch.gamma
        );
        let path = out_dir.join(filename);
        let root = BitMapBackend::new(&path, (720, 560)).into_drawing_area();
        root.fill(&WHITE)
            .map_err(|e| format!("backend error: {e}"))?;

        {
            let mut chart = ChartBuilder::on(&root)
                .margin(10)
                .caption(
                    format!(
                        "Arnold Tongues — γ={:.3} (κ̂={:.3e})",
                        branch.gamma, kappa_hat
                    ),
                    ("sans-serif", 24.0),
                )
                .set_label_area_size(LabelAreaPosition::Left, 60)
                .set_label_area_size(LabelAreaPosition::Bottom, 60)
                .build_cartesian_2d(
                    *heatmap.wd_grid.first().unwrap()..*heatmap.wd_grid.last().unwrap(),
                    *heatmap.lam_grid.first().unwrap()..*heatmap.lam_grid.last().unwrap(),
                )
                .map_err(|e| format!("chart build error: {e}"))?;

            chart
                .configure_mesh()
                .x_desc("drive frequency ω_d")
                .y_desc("λ (forcing strength)")
                .disable_mesh()
                .draw()
                .map_err(|e| format!("mesh error: {e}"))?;

            let lam_step = if heatmap.lam_grid.len() > 1 {
                heatmap.lam_grid[1] - heatmap.lam_grid[0]
            } else {
                1.0
            };
            let wd_step = if heatmap.wd_grid.len() > 1 {
                heatmap.wd_grid[1] - heatmap.wd_grid[0]
            } else {
                1.0
            };
            let max_strength = heatmap
                .matrix
                .iter()
                .cloned()
                .fold(f64::MIN, f64::max)
                .max(1.0);

            for (i, &lam) in heatmap.lam_grid.iter().enumerate() {
                for (j, &wd) in heatmap.wd_grid.iter().enumerate() {
                    let strength = heatmap.matrix[[i, j]] / max_strength;
                    let color = gradient_color(strength);
                    let rect = Rectangle::new(
                        [
                            (wd - wd_step / 2.0, lam - lam_step / 2.0),
                            (wd + wd_step / 2.0, lam + lam_step / 2.0),
                        ],
                        color.filled(),
                    );
                    chart
                        .draw_series(std::iter::once(rect))
                        .map_err(|e| format!("draw error: {e}"))?;
                }
            }
        }

        let output_path = path.clone();
        root.present().map_err(|e| format!("render error: {e}"))?;

        Ok(output_path)
    }
}

struct HeatmapResult {
    lam_grid: Vec<f64>,
    wd_grid: Vec<f64>,
    matrix: Array2<f64>,
    best_lock: RationalLock,
}

fn gradient_color(norm: f64) -> RGBColor {
    let clamped = norm.clamp(0.0, 1.0);
    let r = (255.0 * clamped) as u8;
    let g = (255.0 * (1.0 - (clamped - 0.5).abs() * 2.0).max(0.0)) as u8;
    let b = (255.0 * (1.0 - clamped)) as u8;
    RGBColor(r, g, b)
}

fn finite_meta_f64(value: f64) -> f64 {
    if value.is_finite() {
        value
    } else {
        0.0
    }
}

fn finite_meta_f32(value: f32) -> f64 {
    if value.is_finite() {
        value as f64
    } else {
        0.0
    }
}

fn heatmap_stats(heatmap: &Array2<f64>) -> (f64, f64, f64, f64) {
    let mut sum = 0.0f64;
    let mut peak = 0.0f64;
    let mut count = 0usize;
    for value in heatmap.iter().copied() {
        if value.is_finite() && value > 0.0 {
            sum += value;
            peak = peak.max(value);
            count += 1;
        }
    }
    let mean = if count == 0 { 0.0 } else { sum / count as f64 };
    let peak_ratio = if sum > 0.0 { peak / sum } else { 0.0 };
    (sum, mean, peak, peak_ratio)
}

fn phi_stats(phi: &[f64]) -> (f64, f64, f64) {
    if phi.is_empty() {
        return (0.0, 0.0, 0.0);
    }
    let mut sum = 0.0f64;
    let mut min = f64::INFINITY;
    let mut max = f64::NEG_INFINITY;
    for value in phi.iter().copied() {
        if value.is_finite() {
            sum += value;
            min = min.min(value);
            max = max.max(value);
        }
    }
    let mean = sum / phi.len() as f64;
    let span = if min.is_finite() && max.is_finite() {
        max - min
    } else {
        0.0
    };
    let drift = phi
        .windows(2)
        .map(|window| phase_increment(window[0], window[1]).abs())
        .sum::<f64>()
        / phi.len().saturating_sub(1).max(1) as f64;
    (mean, span, drift)
}

fn emit_psi_sync_branch_meta(config: &PsiSynchroConfig, report: &PsiBranchReport) {
    let (heatmap_sum, heatmap_mean, heatmap_peak, heatmap_peak_ratio) =
        heatmap_stats(&report.heatmap);
    let (phi_mean, phi_span, phi_abs_drift_mean) = phi_stats(&report.phi_samples);
    let cells = report.heatmap.len();

    emit_tensor_op(
        "psi_sync_branch",
        &[report.phi_samples.len(), cells.max(1)],
        &[report.lam_grid.len().max(1), report.wd_grid.len().max(1)],
    );
    emit_tensor_op_meta("psi_sync_branch", || {
        let mut payload = serde_json::Map::new();
        payload.insert("backend".into(), "cpu".into());
        payload.insert("requested_backend".into(), "auto".into());
        payload.insert("kind".into(), "st_core_psi_sync_branch".into());
        payload.insert("branch_id".into(), report.branch.branch_id.clone().into());
        payload.insert("samples".into(), report.branch.samples.into());
        payload.insert("phi_samples".into(), report.phi_samples.len().into());
        payload.insert("phi_mean".into(), finite_meta_f64(phi_mean).into());
        payload.insert("phi_span".into(), finite_meta_f64(phi_span).into());
        payload.insert(
            "phi_abs_drift_mean".into(),
            finite_meta_f64(phi_abs_drift_mean).into(),
        );
        payload.insert("gamma".into(), finite_meta_f64(report.branch.gamma).into());
        payload.insert("lambda".into(), finite_meta_f64(report.branch.lam).into());
        payload.insert("wd".into(), finite_meta_f64(report.branch.wd).into());
        payload.insert(
            "omega0".into(),
            finite_meta_f64(report.branch.omega0).into(),
        );
        payload.insert(
            "drift_coupled".into(),
            finite_meta_f64(report.branch.drift_coupled).into(),
        );
        payload.insert(
            "z_coordinate".into(),
            finite_meta_f32(report.branch.z_coordinate).into(),
        );
        payload.insert("omega_hat".into(), finite_meta_f64(report.omega_hat).into());
        payload.insert("kappa_hat".into(), finite_meta_f64(report.kappa_hat).into());
        payload.insert("rmse".into(), finite_meta_f64(report.rmse).into());
        payload.insert("lam_bins".into(), report.lam_grid.len().into());
        payload.insert("wd_bins".into(), report.wd_grid.len().into());
        payload.insert("heatmap_cells".into(), cells.into());
        payload.insert("heatmap_sum".into(), finite_meta_f64(heatmap_sum).into());
        payload.insert("heatmap_mean".into(), finite_meta_f64(heatmap_mean).into());
        payload.insert("heatmap_peak".into(), finite_meta_f64(heatmap_peak).into());
        payload.insert(
            "heatmap_peak_ratio".into(),
            finite_meta_f64(heatmap_peak_ratio).into(),
        );
        payload.insert("best_lock_p".into(), report.best_lock.p.into());
        payload.insert("best_lock_q".into(), report.best_lock.q.into());
        payload.insert(
            "best_lock_error".into(),
            finite_meta_f64(report.best_lock.error).into(),
        );
        payload.insert(
            "best_lock_lambda".into(),
            finite_meta_f64(report.best_lock.lambda).into(),
        );
        payload.insert(
            "best_lock_wd".into(),
            finite_meta_f64(report.best_lock.wd).into(),
        );
        payload.insert("burn".into(), config.burn.into());
        payload.insert("sample".into(), config.sample.into());
        payload.insert("qmax".into(), config.qmax.into());
        payload.insert(
            "rendered_heatmap".into(),
            report.heatmap_path.is_some().into(),
        );
        payload.into()
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::{Arc, Mutex};

    #[test]
    fn replay_psi_compatibility_errors_still_match_exhaustively() {
        let state = SyncState::default();
        let branch = PsiBranchConfig::with_state("too many", &state, usize::MAX);
        let run = PsiSynchroMonolith::new(state, PsiSynchroConfig::default());
        let err: PsiSyncError = run.synchronise_branches(&[branch]).unwrap_err();
        match err {
            PsiSyncError::InsufficientSamples { branch_id, samples } => {
                assert_eq!(branch_id, "too many");
                assert_eq!(samples, usize::MAX);
            }
            PsiSyncError::Plot { reason, .. } => panic!("unexpected plot failure: {reason}"),
        }
    }

    #[test]
    fn replay_psi_grace_endpoint_matches_the_zero_origin_reference() {
        let state = SyncState::default();
        let mut branch = PsiBranchConfig::with_state("grace endpoint", &state, 3);
        branch.step = 1.;
        branch.wd = (2. * PI) / (1. + 1e-12);
        branch.lam = 1.;
        branch.omega0 = branch.wd + PI / 4.;
        branch.drift_coupled = 0.;
        let config = PsiSynchroConfig {
            lam_range: (1., 1., 1),
            wd_range: (1., 1., 1),
            burn: 1,
            sample: 1,
            ..PsiSynchroConfig::default()
        };
        let run = PsiSynchroMonolith::new(state, config);
        let expected = [0., 1., 3.].map(|t| run.model.observation(t, &branch).turns());
        let reports = run.synchronise_branches_detailed(&[branch]).unwrap();
        assert_eq!(
            reports[0].phi_samples, expected,
            "kappa={}",
            reports[0].kappa_hat
        );
        assert!(reports[0].kappa_hat < 0.);
    }

    #[test]
    fn replay_psi_rounded_span_preserves_the_fitted_sign() {
        let a = 2f64.powi(30);
        let state = SyncState {
            tau: -a,
            ..SyncState::default()
        };
        let mut branch = PsiBranchConfig::with_state("negative origin", &state, 3);
        branch.step = (a * 0.5).next_down();
        branch.wd = (2. * PI) / a;
        branch.lam = 1.;
        branch.omega0 = 1.25 * branch.wd;
        branch.drift_coupled = 0.;
        let config = PsiSynchroConfig {
            lam_range: (1., 1., 1),
            wd_range: (1., 1., 1),
            burn: 1,
            sample: 1,
            ..PsiSynchroConfig::default()
        };
        let run = PsiSynchroMonolith::new(state, config);
        let mut t = -a;
        let expected = [-a, 0., a].map(|section| {
            while t < section {
                t += branch.step;
            }
            run.model.observation(t, &branch).turns()
        });
        let reports = run.synchronise_branches_detailed(&[branch]).unwrap();
        assert_eq!(
            reports[0].phi_samples, expected,
            "kappa={}",
            reports[0].kappa_hat
        );
        assert!(reports[0].kappa_hat > 0.);
    }

    #[test]
    fn replay_psi_late_clock_finite_times_after_deadline_overflows() {
        let a = 2f64.powi(1023);
        let state = SyncState {
            tau: -a,
            ..SyncState::default()
        };
        let mut branch = PsiBranchConfig::with_state("large period", &state, 3);
        branch.step = a;
        branch.wd = (2. * PI) / a;
        branch.omega0 = 1.25 * branch.wd;
        branch.drift_coupled = 0.;
        let config = PsiSynchroConfig {
            lam_range: (1., 1., 1),
            wd_range: (1., 1., 1),
            burn: 1,
            sample: 1,
            ..PsiSynchroConfig::default()
        };
        let run = PsiSynchroMonolith::new(state, config);
        let expected = [-a, 0., a].map(|t| run.model.observation(t, &branch).turns());
        for (x, y) in expected.iter().zip([0.75, 0., 0.25]) {
            assert!((x - y).abs() < 1e-14);
        }
        let reports = run.synchronise_branches_detailed(&[branch]).unwrap();
        assert_eq!(reports[0].phi_samples, expected);
        assert!(reports[0].kappa_hat.is_finite());
    }

    #[test]
    fn replay_psi_shared_clock_keeps_identifiable_samples_across_zero() {
        let a = 2f64.powi(1023);
        let state = SyncState {
            tau: -1.5 * a,
            ..SyncState::default()
        };
        let mut branch = PsiBranchConfig::with_state("crossing", &state, 3);
        branch.step = a;
        branch.wd = 10. / a;
        branch.omega0 = 6. / a;
        branch.drift_coupled = 0.;
        let config = PsiSynchroConfig {
            lam_range: (1., 1., 1),
            wd_range: (1., 1., 1),
            burn: 1,
            sample: 1,
            ..PsiSynchroConfig::default()
        };
        let run = PsiSynchroMonolith::new(state, config);
        let expected =
            [-1.5 * a, -0.5 * a, 0.5 * a].map(|t| run.model.observation(t, &branch).turns());
        let reports = run.synchronise_branches_detailed(&[branch]).unwrap();
        assert_eq!(reports[0].phi_samples, expected);
        assert!(reports[0].kappa_hat.is_finite());
    }

    #[test]
    fn replay_psi_fast_sections_are_not_consumed_at_a_nonzero_origin() {
        let state = SyncState {
            tau: 1.,
            ..SyncState::default()
        };
        let mut branch = PsiBranchConfig::with_state("fast", &state, 3);
        branch.step = 1.;
        branch.wd = 2. * PI * 2f64.powi(41);
        branch.omega0 = PI / 2.;
        branch.drift_coupled = 0.;
        let config = PsiSynchroConfig {
            lam_range: (1., 1., 1),
            wd_range: (1., 1., 1),
            burn: 1,
            sample: 1,
            ..PsiSynchroConfig::default()
        };
        let run = PsiSynchroMonolith::new(state, config);
        let reports = run.synchronise_branches_detailed(&[branch]).unwrap();
        assert_eq!(reports[0].phi_samples, [0.25, 0.5, 0.5]);
    }

    #[test]
    fn replay_psi_coarse_ticks_preserve_all_crossed_sections() {
        let state = SyncState::default();
        let mut branch = PsiBranchConfig::with_state("coarse", &state, 3);
        branch.step = 2.;
        branch.wd = 2. * PI;
        branch.omega0 = 9. * PI / 4.;
        branch.drift_coupled = 0.;
        let run = PsiSynchroMonolith::new(state, PsiSynchroConfig::default());
        let phi = run.sample_branch(&branch).unwrap();
        let expected = [0., 2., 2.].map(|t| run.model.observation(t, &branch).turns());
        assert_ne!(expected[0], expected[1]);
        assert_eq!(phi.iter().map(|v| v.turns()).collect::<Vec<_>>(), expected);
    }

    #[test]
    fn replay_psi_oversized_observation_set_is_an_error() {
        let state = SyncState::default();
        let branch = PsiBranchConfig::with_state("too many", &state, usize::MAX);
        let run = PsiSynchroMonolith::new(state, PsiSynchroConfig::default());
        assert!(matches!(
            run.synchronise_branches_detailed(&[branch]),
            Err(PsiBranchError::ObservationCapacity {
                samples: usize::MAX,
                ..
            })
        ));
    }

    #[test]
    fn replay_orbit_half_turn_has_no_coupling_in_monolith() {
        let state = SyncState::default();
        let mut branch = PsiBranchConfig::with_state("antipodes", &state, 3);
        branch.step = 1.0;
        branch.wd = 2.0 * PI;
        branch.omega0 = PI;
        branch.phase0 = -(PI / 2.0 + 2.0_f64.powi(-52));
        branch.drift_coupled = 0.0;
        let config = PsiSynchroConfig {
            lam_range: (1.0, 1.0, 1),
            wd_range: (1.0, 1.0, 1),
            burn: 1,
            sample: 1,
            ..PsiSynchroConfig::default()
        };
        let result = PsiSynchroMonolith::new(state, config)
            .run_branch(branch)
            .unwrap();
        assert_eq!(result.kappa_hat, 0.0, "{:?}", result.phi_samples);
        assert_eq!(result.omega_hat, -0.5);
    }

    #[test]
    fn replay_psi_no_seam_coupling_in_monolith() {
        let state = SyncState::default();
        let mut branch = PsiBranchConfig::with_state("seam", &state, 3);
        branch.step = 1.;
        branch.wd = 2. * PI;
        branch.omega0 = 2. * PI * 2f64.powi(-28);
        branch.phase0 = 2. * PI * 2f64.powi(-55);
        branch.lam = 1e-9;
        branch.drift_coupled = 0.;
        let config = PsiSynchroConfig {
            lam_range: (1.0, 1.0, 1),
            wd_range: (1.0, 1.0, 1),
            burn: 1,
            sample: 1,
            ..PsiSynchroConfig::default()
        };
        let result = PsiSynchroMonolith::new(state, config)
            .run_branch(branch)
            .unwrap();
        assert_eq!(result.phi_samples[0], 0.);
        assert_eq!(result.kappa_hat, 0.);
        assert_eq!(result.omega_hat, 2f64.powi(-28));
    }

    #[test]
    fn replay_psi_disabled_envelope_cannot_erase_the_carrier() {
        let t = PI * 2.0_f64.powi(1022);
        let mut branch = PsiBranchConfig::with_state("signal", &SyncState::default(), 3);
        branch.phase0 = -t;
        branch.wd = 1.0;
        branch.omega0 = f64::MIN_POSITIVE / 2.0;
        branch.drift_coupled = 0.0;
        assert_eq!(MetaMembModel::default().phi_sample(t, &branch), 0.25);
        branch.drift_coupled = 1.0;
        let model = MetaMembModel {
            delta: [0.0; 3],
            ..MetaMembModel::default()
        };
        assert_eq!(model.phi_sample(t, &branch), 0.25);
    }

    #[test]
    fn replay_psi_zero_axis_cell_never_wins_the_lock() {
        let h = f64::MIN_POSITIVE / 2.;
        let state = SyncState::default();
        let mut branch = PsiBranchConfig::with_state("zero", &state, 8);
        branch.omega0 = 1.25 * h;
        let config = PsiSynchroConfig {
            lam_range: (0., 0., 1),
            wd_range: (-8. * h, 2. * h, 11),
            burn: 0,
            sample: 1,
            qmax: 1,
            ..PsiSynchroConfig::default()
        };
        let pass = PsiSynchroMonolith::new(state, config);
        let map = pass.heatmap_for_branch(&branch, 0.).unwrap();
        assert_eq!(map.best_lock.wd, h);
        assert_eq!(map.matrix[[0, 8]], 0.);
        assert_eq!(map.wd_grid[8], 0.);
    }

    #[test]
    fn replay_psi_grid_includes_the_declared_carrier() {
        let state = SyncState::default();
        let mut branch = PsiBranchConfig::with_state("end", &state, 8);
        branch.omega0 = 0.87;
        let config = PsiSynchroConfig {
            lam_range: (0., 0., 1),
            wd_range: (0.3, 0.87, 2),
            burn: 0,
            sample: 1,
            qmax: 1,
            ..PsiSynchroConfig::default()
        };
        let pass = PsiSynchroMonolith::new(state, config);
        let map = pass.heatmap_for_branch(&branch, 0.).unwrap();
        assert_eq!((map.best_lock.p, map.best_lock.q), (0, 1));
        assert_eq!(map.wd_grid, [0.3, 0.87]);
    }

    #[test]
    fn replay_psi_an_infinite_drive_has_no_map_cell() {
        let state = SyncState::default();
        let branch = PsiBranchConfig::with_state("a", &state, 8);
        let config = PsiSynchroConfig {
            lam_range: (0.0, 0.0, 1),
            wd_range: (f64::INFINITY, f64::INFINITY, 1),
            ..PsiSynchroConfig::default()
        };
        let pass = PsiSynchroMonolith::new(state, config);
        assert!(pass.heatmap_for_branch(&branch, 1.0).is_none());
    }

    #[test]
    fn monolith_rejects_underidentified_inputs_instead_of_reporting_zero() {
        let state = SyncState::default();
        let mut branch = PsiBranchConfig::with_state("constant", &state, 2);
        branch.omega0 = branch.wd;
        let model = MetaMembModel {
            delta: [0.0; 3],
            ..MetaMembModel::default()
        };
        let pass = PsiSynchroMonolith::with_model(state, PsiSynchroConfig::default(), model);
        assert!(matches!(
            pass.run_branch(branch.clone()),
            Err(PsiBranchError::InsufficientSamples { .. })
        ));
        branch.samples = 8;
        assert!(matches!(
            pass.run_branch(branch),
            Err(PsiBranchError::Unidentifiable { .. })
        ));
    }

    #[test]
    fn no_default_rational_when_the_map_has_no_valid_cells() {
        let state = SyncState::default();
        let branch = PsiBranchConfig::with_state("a", &state, 8);
        for (samples, bins, frequency) in
            [(0, 1, 0.7), (1, 1, 0.0), (1, 0, 0.7), (1, usize::MAX, 0.7)]
        {
            let config = PsiSynchroConfig {
                lam_range: (1.0, 1.0, bins),
                wd_range: (frequency, frequency, 1),
                burn: 1,
                sample: samples,
                ..PsiSynchroConfig::default()
            };
            let model = PsiSynchroMonolith::new(state.clone(), config);
            assert!(matches!(
                model.run_branch(branch.clone()),
                Err(PsiBranchError::NoValidCells { .. })
            ));
        }
    }

    #[test]
    fn a_fixed_point_does_not_prefer_a_half_turn() {
        let state = SyncState {
            omega0: 0.72,
            ..SyncState::default()
        };
        let branch = PsiBranchConfig::with_state("a", &state, 300);
        let config = PsiSynchroConfig {
            lam_range: (1.0, 1.0, 1),
            wd_range: (0.7, 0.7, 1),
            ..PsiSynchroConfig::default()
        };
        let model = PsiSynchroMonolith::new(state, config);
        let result = model
            .heatmap_for_branch(&branch, 1.1180715553605467)
            .unwrap();
        assert_eq!((result.best_lock.p, result.best_lock.q), (0, 1));
        assert!(result.matrix[[0, 0]] > 1e5);
    }

    #[test]
    fn kappa_identification_is_stable() {
        let model = MetaMembModel::default();
        let state = SyncState::default();
        let monolith =
            PsiSynchroMonolith::with_model(state.clone(), PsiSynchroConfig::default(), model);
        let branch = PsiBranchConfig {
            branch_id: "test".into(),
            gamma: state.gamma,
            lam: state.lam,
            wd: state.wd,
            omega0: state.omega0,
            drift_coupled: state.drift_coupled,
            phase0: 0.0,
            samples: 256,
            step: state.step,
            z_coordinate: 0.5,
        };

        let report = monolith
            .synchronise_branches(&[branch])
            .expect("branch report")
            .pop()
            .unwrap();

        assert_eq!(report.phi_samples.len(), 256);
        assert!(report.kappa_hat.is_finite());
        assert!(report.rmse.is_finite());
        assert_eq!(
            report.heatmap.shape(),
            &[monolith.config.lam_range.2, monolith.config.wd_range.2]
        );
        assert!(report.best_lock.error >= 0.0);
    }

    #[test]
    fn synchro_branch_emits_backend_meta() {
        let _lock = crate::telemetry::tensor_observer_lock();
        let events = Arc::new(Mutex::new(Vec::new()));
        let captured = events.clone();
        let previous = st_tensor::set_thread_meta_observer(Some(Arc::new(move |event| {
            captured
                .lock()
                .unwrap()
                .push((event.op_name, event.data.clone()));
        })));

        let state = SyncState::default();
        let config = PsiSynchroConfig {
            lam_range: (0.1, 1.1, 8),
            wd_range: (0.4, 1.0, 9),
            burn: 20,
            sample: 32,
            qmax: 6,
            out_dir: None,
        };
        let monolith = PsiSynchroMonolith::new(state.clone(), config);
        let mut branch = PsiBranchConfig::with_state("trace", &state, 64);
        branch.z_coordinate = 0.25;

        let report = monolith
            .synchronise_branches(&[branch])
            .expect("branch report")
            .pop()
            .unwrap();
        st_tensor::set_thread_meta_observer(previous);

        assert_eq!(report.branch.branch_id, "trace");
        assert_eq!(report.phi_samples.len(), 64);

        let events = events.lock().unwrap();
        let meta = events
            .iter()
            .find(|(op_name, data)| {
                *op_name == "psi_sync_branch" && data["kind"] == "st_core_psi_sync_branch"
            })
            .expect("psi_sync_branch metadata event");
        assert_eq!(meta.1["backend"], "cpu");
        assert_eq!(meta.1["requested_backend"], "auto");
        assert_eq!(meta.1["branch_id"], "trace");
        assert_eq!(meta.1["samples"], 64);
        assert_eq!(meta.1["phi_samples"], 64);
        assert_eq!(meta.1["lam_bins"], 8);
        assert_eq!(meta.1["wd_bins"], 9);
        assert_eq!(meta.1["heatmap_cells"], 72);
        assert_eq!(meta.1["qmax"], 6);
        assert_eq!(meta.1["rendered_heatmap"], false);
        assert!(meta.1["phi_span"].as_f64().unwrap_or(0.0) > 0.0);
        assert!(meta.1["heatmap_peak"].as_f64().unwrap_or(0.0) > 0.0);
        assert!(meta.1["heatmap_peak_ratio"].as_f64().unwrap_or(0.0) > 0.0);
        assert!(meta.1["best_lock_q"].as_i64().unwrap_or(0) >= 1);
        assert!(meta.1["rmse"].as_f64().unwrap_or(-1.0) >= 0.0);
    }
}
