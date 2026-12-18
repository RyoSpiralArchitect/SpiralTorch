// SPDX-License-Identifier: AGPL-3.0-or-later
use super::{bounded_spec, MixtureError, ProjectedRouter, QuerywiseMixtureSpec, MAX_VALUES};
use st_kernel_contracts::{
    euclidean::{EuclideanBiasError, EuclideanBiasForward, EuclideanBiasSpec},
    poincare::{PoincareBiasForward, PoincareBiasSpec, PoincareError},
};
use std::sync::Arc;
use thiserror::Error;

mod learning;
pub use learning::{MetricPairGradients, MetricPairLearningError, MetricPairParameters};

// Keep inputs, not distance tapes. Gradients and single-sequence KV
// continuations share these buffers without keeping the score table alive.
#[derive(Clone, Debug)]
pub(crate) struct MetricHistory {
    pub(crate) coordinates: Arc<Vec<f32>>,
    pub(crate) raw_gain: Arc<[f32]>,
    pub(crate) curvature: f32,
    pub(crate) width: usize,
}

#[derive(Debug, Error)]
pub enum MetricPairError {
    #[error(transparent)]
    Ball(#[from] PoincareError),
    #[error(transparent)]
    Flat(#[from] EuclideanBiasError),
    #[error(transparent)]
    Mixture(#[from] MixtureError),
    #[error("metric pair exceeds the coordinate or pair work budget")]
    Budget,
}

/// Compare the ball and its tangent metric on the *same* coordinates and
/// per-head gains. Component order is always `[Poincare, Euclidean]`.
#[derive(Debug)]
pub struct MetricPairPlan {
    ball: PoincareBiasSpec,
    flat: EuclideanBiasSpec,
    spec: QuerywiseMixtureSpec,
}

impl MetricPairPlan {
    /// `[batch, heads, time, coordinate width]`; coordinates are shared by heads.
    pub fn new([b, h, t, d]: [usize; 4], curvature: f32) -> Result<Self, MetricPairError> {
        let ball = PoincareBiasSpec::new([b, t, d], h, curvature)?;
        let spec = bounded_spec([b, h, t, t, 2]).map_err(|_| MetricPairError::Budget)?;
        if ball.coordinates_len() > MAX_VALUES || ball.pairs_len() > 16 * MAX_VALUES / d {
            return Err(MetricPairError::Budget);
        }
        // The Poincare line element at the origin is 2*|dx|.
        let flat = EuclideanBiasSpec::new([b, t, d], h, 4.)?;
        Ok(Self { ball, flat, spec })
    }

    pub fn spec(&self) -> QuerywiseMixtureSpec {
        self.spec
    }

    pub fn coordinates_len(&self) -> usize {
        self.ball.coordinates_len()
    }

    /// Materialize scores and retain a compact snapshot for the optional
    /// [`super::RouterGradients::metric_gradients`] pullback.
    pub fn project(
        &self,
        coordinates: &[f32],
        raw_gain: &[f32],
        projection: Vec<f32>,
        shared_logits: Option<Vec<f32>>,
    ) -> Result<ProjectedRouter, MetricPairError> {
        let mut router = self.project_scores(coordinates, raw_gain, projection, shared_logits)?;
        router.metric = Some(MetricHistory {
            coordinates: Arc::new(coordinates.to_vec()),
            raw_gain: raw_gain.into(),
            curvature: self.ball.curvature(),
            width: self.ball.shape()[2],
        });
        Ok(router)
    }

    /// Keep a chart's existing coordinate allocation for training or KV use.
    pub(crate) fn project_history(
        &self,
        metric: MetricHistory,
        projection: Vec<f32>,
    ) -> Result<ProjectedRouter, MetricPairError> {
        if metric.width != self.ball.shape()[2] || metric.curvature != self.ball.curvature() {
            return Err(MixtureError::Shape.into());
        }
        let mut router =
            self.project_scores(&metric.coordinates, &metric.raw_gain, projection, None)?;
        router.metric = Some(metric);
        Ok(router)
    }

    fn project_scores(
        &self,
        coordinates: &[f32],
        raw_gain: &[f32],
        projection: Vec<f32>,
        shared_logits: Option<Vec<f32>>,
    ) -> Result<ProjectedRouter, MetricPairError> {
        if projection.len() != self.spec.router_len()
            || shared_logits
                .as_ref()
                .is_some_and(|t| t.len() != self.spec.projection_shape()[2])
        {
            return Err(MixtureError::Length.into());
        }
        let ball = PoincareBiasForward::new(self.ball, coordinates, raw_gain)?;
        let flat = EuclideanBiasForward::new(self.flat, coordinates, raw_gain)?;
        let mut components = Vec::with_capacity(self.spec.len());
        for (&a, &b) in ball.scores().iter().zip(flat.scores()) {
            components.extend([a, b]);
        }
        Ok(ProjectedRouter::new(
            self.spec,
            &components,
            projection,
            shared_logits,
        )?)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn chart_history_is_shared_and_must_match_the_plan() {
        let plan = MetricPairPlan::new([1, 1, 2, 1], -1.).unwrap();
        let metric = MetricHistory {
            coordinates: Arc::new(vec![0., 0.5]),
            raw_gain: vec![0.].into(),
            curvature: -1.,
            width: 1,
        };
        let router = plan.project_history(metric.clone(), vec![0.; 4]).unwrap();
        assert!(Arc::ptr_eq(
            &metric.coordinates,
            &router.metric.unwrap().coordinates
        ));
        let wrong = MetricHistory {
            curvature: -2.,
            ..metric
        };
        assert!(plan.project_history(wrong, vec![0.; 4]).is_err());
    }

    #[test]
    fn same_origin_scale_explicit_component_order_and_bounded_work() {
        let plan = MetricPairPlan::new([1, 2, 2, 1], -1.).unwrap();
        let coords = [0., 0.75];
        let gains = [0., 1.];
        let route = plan
            .project(
                &coords,
                &gains,
                vec![0.; 8],
                Some(vec![100., -100., -100., 100.]),
            )
            .unwrap();
        let scores = route.mixture().output();
        let ball = PoincareBiasForward::new(plan.ball, &coords, &gains).unwrap();
        let flat = EuclideanBiasForward::new(plan.flat, &coords, &gains).unwrap();
        assert_eq!(&scores[..4], &ball.scores()[..4]);
        assert_eq!(&scores[4..], &flat.scores()[4..]);
        assert!(ball.scores()[2] < flat.scores()[2]);
        assert!(plan.project(&[0., 1.], &gains, vec![0.; 8], None).is_err());
        assert!(MetricPairPlan::new([1, 1, 2, 0], -1.).is_err());
        assert!(MetricPairPlan::new([1, 1, 2, 1], 0.).is_err());
        assert!(MetricPairPlan::new([1, 1, 512, 256], -1.).is_err());
    }
}
