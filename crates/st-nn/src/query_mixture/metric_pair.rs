// SPDX-License-Identifier: AGPL-3.0-or-later
use super::{bounded_spec, MixtureError, ProjectedRouter, QuerywiseMixtureSpec, MAX_VALUES};
use st_kernel_contracts::{
    euclidean::{EuclideanBiasError, EuclideanBiasForward, EuclideanBiasSpec},
    poincare::{PoincareBiasForward, PoincareBiasSpec, PoincareError},
};
use std::sync::Arc;
use thiserror::Error;

// Keep the geometry inputs for single-sequence KV continuation, not either
// distance tape. Prefix and sibling contexts can share immutable buffers.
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

    /// Materialize frozen features. Router gradients are on the scores, not
    /// on the coordinate or raw gain inputs to this convenience constructor.
    pub fn project(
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
        let mut router = ProjectedRouter::new(self.spec, &components, projection, shared_logits)?;
        if self.spec.shape()[0] == 1 {
            router.metric = Some(MetricHistory {
                coordinates: Arc::new(coordinates.to_vec()),
                raw_gain: raw_gain.into(),
                curvature: self.ball.curvature(),
                width: self.ball.shape()[2],
            });
        }
        Ok(router)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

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
