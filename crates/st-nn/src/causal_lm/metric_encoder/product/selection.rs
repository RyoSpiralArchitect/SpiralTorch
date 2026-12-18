// SPDX-License-Identifier: AGPL-3.0-or-later
//! Select a projective chart plane from the current training batch.
use super::*;
use st_kernel_contracts::projective::ProjectivePlane;

const MAX_PLANES: usize = 32;

/// Selection details before SGD. The returned loss partials already include
/// any accepted turn. Use these axes for the subsequent angular SGD step.
#[derive(Clone, Debug)]
pub struct ProjectivePlaneChoice {
    pub axes: [usize; 2],
    /// Signed derivative at the original chart, before any probe.
    pub initial_gradient: f32,
    pub candidates: usize,
    /// None for a resolved first-order signal. Otherwise all candidates
    /// were probed; only the chosen plane's result is retained.
    pub probe: Option<ProjectivePlaneProbe>,
}

impl MetricProduct {
    /// Check the full search budget before reading windows in either binding.
    pub fn plane_selection_input_count(
        &self,
        windows: [usize; 2],
        labels: bool,
        factor: usize,
        radius: f64,
        max_planes: usize,
    ) -> CausalLmResult<usize> {
        if !(1..=MAX_PLANES).contains(&max_planes) {
            return Err("expected max_planes in 1..=32".into());
        }
        let rows = self.factor(factor)?.config.dimension;
        if ProjectivePlane::canonical_axes(rows)?
            .nth(max_planes)
            .is_some()
        {
            return Err("plane budget does not cover the full projective chart".into());
        }
        self.plane_probe_input_count(windows, labels, factor, [1, 2], radius)?;
        self.loss_input_count(windows, labels)
    }

    /// Choose the largest absolute angular derivative. Only if every projected
    /// change is unresolved, compare both endpoints on every canonical plane.
    /// Rank accepted rotations by training CE; exact ties keep the first axes.
    /// A rejected search falls back to the original steepest direction.
    pub fn select_projective_gradients(
        &self,
        ids: &[usize],
        windows: [usize; 2],
        labels: Option<&[i64]>,
        factor: usize,
        radius: f64,
        max_planes: usize,
    ) -> CausalLmResult<(MetricEncoderLoss, MetricEncoderLoss, ProjectivePlaneChoice)> {
        self.plane_selection_input_count(windows, labels.is_some(), factor, radius, max_planes)?;
        let planes = ProjectivePlane::canonical_axes(self.factor(factor)?.config.dimension)?
            .collect::<Vec<_>>();
        self.gradients_over_planes(ids, windows, labels, factor, &planes, radius)
    }

    pub(super) fn gradients_over_planes(
        &self,
        ids: &[usize],
        windows: [usize; 2],
        labels: Option<&[i64]>,
        factor: usize,
        planes: &[[usize; 2]],
        radius: f64,
    ) -> CausalLmResult<(MetricEncoderLoss, MetricEncoderLoss, ProjectivePlaneChoice)> {
        if !(1..=MAX_PLANES).contains(&planes.len()) {
            return Err("invalid projective plane count".into());
        }
        self.loss_input_count(windows, labels.is_some())?;
        let prepared =
            self.left
                .model
                .prepare_objective(ids, windows, labels, Default::default())?;
        let mut window = self.training_window(&prepared)?;
        let (left, right) = window.primal()?.backward()?;
        let partial = if factor == 0 { &left } else { &right };
        let mut slopes = [0.; MAX_PLANES];
        let mut best = 0;
        for (i, &[a, b]) in planes.iter().enumerate() {
            let slope = partial.projective_plane_gradient(a, b)?;
            slopes[i] = slope;
            if slope.abs() > slopes[best].abs() {
                best = i;
            }
        }
        let mut choice = ProjectivePlaneChoice {
            axes: planes[best],
            initial_gradient: slopes[best],
            candidates: planes.len(),
            probe: None,
        };
        if f64::from(choice.initial_gradient).abs() * radius > bend::resolution(partial.loss) {
            return Ok((left, right, choice));
        }

        let center = partial.loss;
        let mut selected_loss = center;
        for (i, &axes) in planes.iter().enumerate() {
            let (next, trial) = self.plane_trials(window, factor, axes, radius, center)?;
            window = next;
            if trial.angle == 0. {
                if i == best && choice.probe.is_none() {
                    choice.probe = Some(trial);
                }
                continue;
            }
            let loss = trial.losses[if trial.angle < 0. { 0 } else { 2 }];
            if loss < selected_loss {
                selected_loss = loss;
                choice.axes = axes;
                choice.initial_gradient = slopes[i];
                choice.probe = Some(trial);
            }
        }
        if selected_loss == center {
            return Ok((left, right, choice));
        }
        drop((left, right));
        let probe = choice.probe.as_ref().ok_or("missing selected endpoint")?;
        let next = window.replacing_parameters(factor, probe.encoder.parameters.clone())?;
        let (a, b) = next.primal()?.backward()?;
        if a.loss != selected_loss || a.target_tokens != probe.target_tokens {
            return Err("projective trial and training objective disagree".into());
        }
        Ok((a, b, choice))
    }
}
