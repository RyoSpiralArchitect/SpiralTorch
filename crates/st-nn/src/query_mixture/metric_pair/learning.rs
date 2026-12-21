// SPDX-License-Identifier: AGPL-3.0-or-later
use super::{MetricHistory, QuerywiseMixtureSpec};
use crate::query_mixture::{causal::checked_step, RouterError};
use st_kernel_contracts::{
    poincare::{metric_pair_rows, metric_pair_vjp, MetricPairVjp, PoincareBiasSpec, PoincareError},
    sgd::SgdStep,
};
use thiserror::Error;

#[derive(Debug, Error)]
pub enum MetricPairLearningError {
    #[error("metric gradients require a router created from a metric pair")]
    MissingMetric,
    #[error(transparent)]
    Geometry(#[from] PoincareError),
    #[error(transparent)]
    Update(#[from] RouterError),
}

/// Reusable candidate inputs for [`super::MetricPairPlan`]. The projection
/// and optional shared table are independent and are not changed here.
#[derive(Debug)]
pub struct MetricPairParameters {
    pub coordinates: Vec<f32>,
    pub raw_gain: Vec<f32>,
    pub curvature: f32,
}

/// Euclidean derivatives on the independent `[B,T,D]` coordinates, `[H]` raw
/// gains and one signed curvature, with the original immutable inputs.
#[derive(Debug)]
pub struct MetricPairGradients {
    spec: PoincareBiasSpec,
    saved: MetricHistory,
    grad: MetricPairVjp,
}

impl MetricPairGradients {
    pub(in crate::query_mixture) fn new(
        shape: QuerywiseMixtureSpec,
        saved: Option<&MetricHistory>,
        seed: &[f32],
    ) -> Result<Self, MetricPairLearningError> {
        let saved = saved.ok_or(MetricPairLearningError::MissingMetric)?;
        let [b, h, t, _, _] = shape.shape();
        let spec = PoincareBiasSpec::new([b, t, saved.width], h, saved.curvature)?;
        let grad = metric_pair_vjp(spec, &saved.coordinates, &saved.raw_gain, seed)?;
        Ok(Self {
            spec,
            saved: saved.clone(),
            grad,
        })
    }

    pub fn coordinates(&self) -> &[f32] {
        &self.grad.coordinates
    }

    pub fn raw_gain(&self) -> &[f32] {
        &self.grad.raw_gain
    }

    pub fn curvature(&self) -> f32 {
        self.grad.curvature
    }

    /// Propose a plain SGD step. A zero rate freezes that parameter group.
    /// Check the *new* ball and both score channels before returning anything.
    /// This does not clip coordinates, retract, or mutate an existing cache.
    pub fn sgd(
        &self,
        coordinate_rate: f64,
        gain_rate: f64,
        curvature_rate: f64,
    ) -> Result<MetricPairParameters, MetricPairLearningError> {
        let [coord, gain, curve] = [
            checked_step(coordinate_rate)?,
            checked_step(gain_rate)?,
            checked_step(curvature_rate)?,
        ];
        let update = |step: SgdStep, old: &[f32], gradient: &[f32]| {
            old.iter()
                .zip(gradient)
                .map(|(&x, &dx)| {
                    if step.rate() == 0. {
                        Ok(x)
                    } else {
                        step.candidate(x, dx).map_err(RouterError::from)
                    }
                })
                .collect::<Result<Vec<_>, _>>()
        };
        let curvature = curve
            .candidate(self.saved.curvature, self.curvature())
            .map_err(RouterError::from)?;
        let coordinates = update(coord, &self.saved.coordinates, self.coordinates())?;
        let raw_gain = update(gain, &self.saved.raw_gain, self.raw_gain())?;
        let shape = self.spec.shape();
        metric_pair_rows(
            shape,
            shape[1],
            curvature,
            &coordinates,
            &raw_gain,
            &mut vec![0.; self.spec.scores_len() * 2],
        )?;
        Ok(MetricPairParameters {
            coordinates,
            raw_gain,
            curvature,
        })
    }
}

#[cfg(test)]
mod tests;
