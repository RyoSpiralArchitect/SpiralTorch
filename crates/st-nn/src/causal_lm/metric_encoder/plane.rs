// SPDX-License-Identifier: AGPL-3.0-or-later
//! Learn a complex pairing without changing the chart's real Gram matrix.
use super::*;
use st_kernel_contracts::projective::{ProjectivePlane, ProjectiveTangent};

impl MetricEncoder {
    pub(super) fn projective_plane(&self, a: usize, b: usize) -> CausalLmResult<ProjectivePlane> {
        if self.product_metric != ProductMetric::ComplexProjective {
            return Err("select complex_projective before rotating the chart".into());
        }
        Ok(ProjectivePlane::new(
            [self.config.dimension, 1 + self.model.config.width],
            [a, b],
        )?)
    }

    /// Rotate two real axes from different complex pairs by an angle in
    /// radians. The returned encoder stores the rotated affine rows, not
    /// an extra transform; existing parameters and prefixes stay immutable.
    pub fn rotated_projective_plane(&self, a: usize, b: usize, angle: f64) -> CausalLmResult<Self> {
        let plane = self.projective_plane(a, b)?;
        if angle == 0. {
            return Ok(self.clone());
        }
        Ok(Self {
            parameters: Arc::new(plane.rotated(&self.parameters, angle)?),
            ..self.clone()
        })
    }
}

impl MetricEncoderLoss {
    fn projective_tangent(&self) -> CausalLmResult<ProjectiveTangent> {
        if !self.product_partial || self.encoder.product_metric != ProductMetric::ComplexProjective
        {
            return Err("joint rotations require a complex projective product partial".into());
        }
        Ok(ProjectiveTangent::new([
            self.encoder.config.dimension,
            1 + self.encoder.model.config.width,
        ])?)
    }

    /// Simultaneous angular derivatives in ProjectivePlane::canonical_axes
    /// order, excluding common unitary motions of the complex components.
    pub fn projective_tangent_gradients(&self) -> CausalLmResult<Vec<f32>> {
        Ok(self
            .projective_tangent()?
            .gradients(&self.encoder.parameters, &self.gradients)?)
    }

    /// Bounded angular SGD in all projective directions at this snapshot.
    /// Clip the whole step, not each angle. Only the chart rows change.
    pub fn sgd_projective_tangent(
        &self,
        rate: f64,
        max_norm: f64,
    ) -> CausalLmResult<MetricEncoder> {
        let step = checked_step(rate)?;
        let tangent = self.projective_tangent()?;
        let angles = tangent.gradients(&self.encoder.parameters, &self.gradients)?;
        if !(max_norm > 0. && max_norm <= 1.) {
            return Err("invalid tangent norm limit".into());
        }
        let norm = angles
            .iter()
            .map(|&g| f64::from(g).powi(2))
            .sum::<f64>()
            .sqrt();
        let length = (f64::from(step.rate()) * norm).min(max_norm);
        if length == 0. {
            return Ok(self.encoder.clone());
        }
        let next = tangent.descent(&self.encoder.parameters, &angles, length)?;
        Ok(MetricEncoder {
            parameters: Arc::new(next),
            ..self.encoder.clone()
        })
    }

    /// d(loss)/d(angle) at this factor's current orientation. Only a
    /// product loss actually uses the selected complex distance.
    pub fn projective_plane_gradient(&self, a: usize, b: usize) -> CausalLmResult<f32> {
        if !self.product_partial {
            return Err("projective plane learning requires a metric product loss".into());
        }
        let plane = self.encoder.projective_plane(a, b)?;
        Ok(plane.angular_gradient(&self.encoder.parameters, &self.gradients)?)
    }

    /// One angular SGD step on the specified plane. No unconstrained
    /// chart, gain, curvature or policy updates are applied.
    pub fn sgd_projective_plane(
        &self,
        a: usize,
        b: usize,
        rate: f64,
    ) -> CausalLmResult<MetricEncoder> {
        let step = checked_step(rate)?;
        let delta = step.candidate(0., self.projective_plane_gradient(a, b)?)?;
        self.encoder
            .rotated_projective_plane(a, b, f64::from(delta))
    }
}
