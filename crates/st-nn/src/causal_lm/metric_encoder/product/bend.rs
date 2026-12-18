// SPDX-License-Identifier: AGPL-3.0-or-later
//! Two-sided, loss-checked escape for stationary projective pairings.
use super::*;

/// A proposal for just the probed factor. No gradients or decoder history
/// are retained. The losses correspond to `[-radius, 0, +radius]`.
#[derive(Clone, Debug)]
pub struct ProjectivePlaneProbe {
    pub encoder: MetricEncoder,
    pub losses: [f32; 3],
    pub target_tokens: usize,
    /// Central second difference in loss per radian squared, not the
    /// Poincare curvature and not a full Hessian.
    pub angular_curvature: f64,
    /// Signed rotation actually proposed, or zero when no step was taken.
    pub angle: f64,
}

pub(super) fn resolution(center: f32) -> f64 {
    8. * f64::from(f32::EPSILON) * f64::from(center).abs().max(1.)
}

fn decision(losses: [f32; 3], radius: f64, axes: [usize; 2]) -> CausalLmResult<(f64, f64)> {
    let [minus, center, plus] = losses.map(f64::from);
    if !losses.iter().all(|v| v.is_finite()) {
        return Err("nonfinite projective probe loss".into());
    }
    let curvature = ((minus - center) + (plus - center)) / radius.powi(2);
    // Negative curvature alone is insufficient on a slope. Require both
    // endpoints to improve beyond a scale-aware f32 roundoff guard.
    let angle = if center - minus.max(plus) <= resolution(losses[1]) {
        0.
    } else if plus < minus || (plus == minus && axes[0] < axes[1]) {
        // Reversing the axis order must not reverse the physical tie break.
        radius
    } else {
        -radius
    };
    Ok((curvature, angle))
}

impl MetricProduct {
    pub(super) fn factor(&self, index: usize) -> CausalLmResult<&MetricEncoder> {
        match index {
            0 => Ok(&self.left),
            1 => Ok(&self.right),
            _ => Err("expected product factor 0 (left) or 1 (right)".into()),
        }
    }

    /// Admit a forward-only probe before the bindings copy input arrays.
    pub fn plane_probe_input_count(
        &self,
        windows: [usize; 2],
        labels: bool,
        factor: usize,
        axes: [usize; 2],
        radius: f64,
    ) -> CausalLmResult<usize> {
        self.check_plane(factor, axes, radius)?;
        let n = self
            .left
            .model
            .loss_objective_input_count(windows, labels)?;
        let shape = [windows[0], windows[1] - 1];
        self.admit(shape, shape[1])?;
        Ok(n)
    }

    fn check_plane(&self, factor: usize, axes: [usize; 2], radius: f64) -> CausalLmResult<()> {
        if !(0.001..=std::f64::consts::FRAC_PI_4).contains(&radius) {
            return Err("expected an angular probe radius in [0.001, pi/4] radians".into());
        }
        self.factor(factor)?.projective_plane(axes[0], axes[1])?;
        Ok(())
    }

    pub(super) fn replacing(&self, factor: usize, encoder: MetricEncoder) -> Self {
        let mut pair = self.clone();
        if factor == 0 {
            pair.left = encoder;
        } else {
            pair.right = encoder;
        }
        pair
    }

    /// Score three orientations against exactly the same shifted targets,
    /// holding the gate and the other factor fixed. No backward passes.
    /// Factor 0 is left, 1 is right. Recompose the product with the result
    /// before requesting gradients or building a new prefix.
    pub fn probe_projective_plane(
        &self,
        ids: &[usize],
        windows: [usize; 2],
        labels: Option<&[i64]>,
        factor: usize,
        axes: [usize; 2],
        radius: f64,
    ) -> CausalLmResult<ProjectivePlaneProbe> {
        self.plane_probe_input_count(windows, labels.is_some(), factor, axes, radius)?;
        let prepared =
            self.left
                .model
                .prepare_objective(ids, windows, labels, Default::default())?;
        self.plane_trials(&prepared, factor, axes, radius, None)
    }

    /// Return partials for a single joint update, probing only when the linear
    /// change over the radius is below the CE resolution guard. No SGD here.
    /// None means no trials; a zero-angle probe means both partials were kept.
    /// On acceptance BOTH partials are recalculated at the proposed chart.
    pub fn adaptive_projective_gradients(
        &self,
        ids: &[usize],
        windows: [usize; 2],
        labels: Option<&[i64]>,
        factor: usize,
        axes: [usize; 2],
        radius: f64,
    ) -> CausalLmResult<(
        MetricEncoderLoss,
        MetricEncoderLoss,
        Option<ProjectivePlaneProbe>,
    )> {
        self.check_plane(factor, axes, radius)?;
        let (a, b, choice) =
            self.gradients_over_planes(ids, windows, labels, factor, &[axes], radius)?;
        Ok((a, b, choice.probe))
    }

    pub(super) fn projective_trial_loss(
        &self,
        prepared: &PreparedCausalWindow,
    ) -> CausalLmResult<f32> {
        // Drop the policy tape before projecting the selected rows.
        let (hidden, _) = self.read_hidden(&prepared.input, prepared.shape)?;
        let (_, loss) = self.left.model.causal_readout(hidden, prepared)?;
        if !loss.is_finite() {
            return Err("nonfinite projective probe loss".into());
        }
        Ok(loss)
    }

    pub(super) fn plane_trials(
        &self,
        prepared: &PreparedCausalWindow,
        factor: usize,
        axes: [usize; 2],
        radius: f64,
        center: Option<f32>,
    ) -> CausalLmResult<ProjectivePlaneProbe> {
        let original = self.factor(factor)?;
        let trial = |angle| -> CausalLmResult<f32> {
            let rotated = original.rotated_projective_plane(axes[0], axes[1], angle)?;
            self.replacing(factor, rotated)
                .projective_trial_loss(prepared)
        };
        let center = match center {
            Some(loss) => loss,
            None => self.projective_trial_loss(prepared)?,
        };
        let losses = [trial(-radius)?, center, trial(radius)?];
        let (angular_curvature, angle) = decision(losses, radius, axes)?;
        Ok(ProjectivePlaneProbe {
            encoder: original.rotated_projective_plane(axes[0], axes[1], angle)?,
            losses,
            target_tokens: prepared.target_tokens,
            angular_curvature,
            angle,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn only_a_two_sided_resolved_drop_can_move_the_plane() {
        let pick = |loss| decision(loss, 0.25, [1, 3]).unwrap();
        assert_eq!(pick([0.75, 1., 0.5]), (-12., 0.25));
        assert_eq!(pick([0.5, 1., 0.75]), (-12., -0.25));
        assert_eq!(pick([0.5, 1., 0.5]).1, 0.25);
        assert_eq!(decision([0.5, 1., 0.5], 0.25, [3, 1]).unwrap().1, -0.25);
        assert_eq!(pick([0.5, 1., 1.125]), (-6., 0.));
        assert_eq!(pick([1., 1., 1.]), (0., 0.));
        for x in [0.25, 1., 1024.] {
            assert_eq!(pick([x * (1. - f32::EPSILON), x, 0.]).1, 0.);
        }
        assert!(decision([0., f32::NAN, 0.], 0.25, [1, 3]).is_err());
    }
}
