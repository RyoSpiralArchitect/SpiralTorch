// SPDX-License-Identifier: AGPL-3.0-or-later
//! Compare gate update directions at equal Euclidean parameter travel.
use super::*;
use crate::geometry_artifact::{GradientSize, ParameterRay, RayMotion};

impl QueryGeometryLoss {
    /// Per-head population mean squared distance to the active feature
    /// mean, i.e. the trace, not the average diagonal, of the covariance.
    pub fn feature_variances(&self) -> &[f64] {
        &self.variances
    }

    /// Step against the ordinary gradient, normalizing across all heads.
    pub fn step_at_distance(&self, distance: f64) -> CausalLmResult<QueryGeometryRouter> {
        self.along(&self.gradient_sums, distance)
    }

    /// Normalize the centered SGD direction in stored (b,w) coordinates.
    pub fn step_centered_at_distance(&self, distance: f64) -> CausalLmResult<QueryGeometryRouter> {
        self.centered_ray(distance, |_| 1.)
    }

    /// Divide each centered slope direction by damping plus the active
    /// feature variance of its head, then map back to (b,w) and normalize.
    /// A scalar reference replaces all head variances for a fixed control.
    pub fn step_variance_at_distance(
        &self,
        distance: f64,
        damping: f64,
        reference_variance: Option<f64>,
    ) -> CausalLmResult<QueryGeometryRouter> {
        if !(f64::from(f32::MIN_POSITIVE)..=f64::from(f32::MAX)).contains(&damping)
            || reference_variance.is_some_and(|v| !(0.0..=f64::from(f32::MAX)).contains(&v))
        {
            return Err("expected positive normal f32-range damping and finite nonnegative reference variance in f32 range".into());
        }
        self.centered_ray(distance, |h| {
            damping + reference_variance.unwrap_or(self.variances[h])
        })
    }

    fn centered_ray(
        &self,
        distance: f64,
        divisor: impl Fn(usize) -> f64,
    ) -> CausalLmResult<QueryGeometryRouter> {
        ParameterRay::admit_distance(distance, self.gradient_sums.len())?;
        if distance == 0. {
            return Ok(self.router.clone());
        }
        let direction = centered::direction(
            self.gradient_sums.clone(),
            &self.precise_centers,
            self.router.feature_width(),
            1.,
            Some(&self.sum_errors),
            divisor,
        );
        self.along(&direction, distance)
    }

    pub(super) fn along(
        &self,
        direction: &[f64],
        distance: f64,
    ) -> CausalLmResult<QueryGeometryRouter> {
        let mut next = self.router.clone();
        advance(
            &mut next.parameters,
            direction,
            distance,
            &self.gradients,
            &self.gradient_sums,
            &self.sum_errors,
        )?;
        Ok(next)
    }
}

pub(super) fn advance(
    parameters: &mut Arc<Vec<f32>>,
    direction: &[f64],
    distance: f64,
    gradients: &[f32],
    gradient_sums: &[f64],
    sum_errors: &[f64],
) -> CausalLmResult<()> {
    advance_with_reference(
        parameters,
        direction,
        direction,
        distance,
        gradients,
        gradient_sums,
        sum_errors,
    )
}

// For norm-preserving rotations use the original reduction, so rounding
// the rotated norm cannot change coefficients outside the rotated block.
pub(super) fn advance_with_reference(
    parameters: &mut Arc<Vec<f32>>,
    direction: &[f64],
    norm_source: &[f64],
    distance: f64,
    gradients: &[f32],
    gradient_sums: &[f64],
    sum_errors: &[f64],
) -> CausalLmResult<()> {
    let n = parameters.len();
    if [
        direction.len(),
        norm_source.len(),
        gradients.len(),
        gradient_sums.len(),
        sum_errors.len(),
    ]
    .iter()
    .any(|&v| v != n)
    {
        return Err("wrong query update dimensions".into());
    }
    let mut size = GradientSize::default();
    size.include(norm_source);
    let ray = ParameterRay::new(distance, size.norm(), size.values)?;
    if distance == 0. {
        return Ok(());
    }
    let mut motion = RayMotion::default();
    let mut dot = 0.;
    let mut precise_dot = 0.;
    let mut uncertainty = 0.;
    let mut magnitude = 0.;
    for ((((at, &d), &g), &sum), &error) in Arc::make_mut(parameters)
        .iter_mut()
        .zip(direction)
        .zip(gradients)
        .zip(gradient_sums)
        .zip(sum_errors)
    {
        let before = f64::from(*at);
        ray.apply(at, d, &mut motion)?;
        let delta = f64::from(*at) - before;
        dot += f64::from(g) * delta;
        precise_dot += sum * delta;
        uncertainty += error * delta.abs();
        magnitude += (sum * delta).abs();
    }
    ray.admit_motion(motion.norm(), motion.relative_error())?;
    // RayMotion::dot uses the shaped direction, not the raw gradient.
    // A nonzero residual within the reduction error is not evidence
    // of descent. Normalization would turn it into a full-sized step.
    uncertainty += (magnitude + uncertainty) * (direction.len() as f64 + 4.) * f64::EPSILON;
    if !dot.is_finite()
        || dot >= 0.
        || !precise_dot.is_finite()
        || !uncertainty.is_finite()
        || precise_dot >= -uncertainty
    {
        return Err("rounded gate step is not a first-order descent direction".into());
    }
    Ok(())
}

#[test]
fn adjacent_features_do_not_invent_a_slope_and_large_directions_normalize_before_rounding() {
    let gate = super::super::tests::load()
        .query_energy(
            QueryGeometryConfig {
                layer: 0,
                curvature: -1.,
                radius: 0.5,
                raw_gain: 0.,
                decay: 0.5,
            },
            vec![0.; 4],
        )
        .unwrap();
    let mut pass = QueryPass::new(&gate, [1, 2], None, true).unwrap();
    pass.innovations = Some(vec![1., 1. + f32::EPSILON, 0., 0.]);
    let (precise_centers, variances) = pass.moments(None).unwrap();
    let half = f64::from(f32::EPSILON) / 2.;
    assert_eq!(precise_centers[0], 1. + half);
    assert_eq!(variances[0], half * half);
    let GatePullback {
        gradients,
        gradient_sums,
        sum_errors,
    } = pass.pullback(&[0.5, 0., 0., 0., 0.5, 0., 0., 0.]).unwrap();
    let mut loss = QueryGeometryLoss {
        loss: 0.,
        target_tokens: 2,
        reduction: (0., 2),
        gain: Default::default(),
        self_bias: Default::default(),
        qkv: None,
        gradients,
        gradient_sums,
        sum_errors,
        variances,
        centers: precise_centers.iter().map(|&m| m as f32).collect(),
        precise_centers,
        router: gate,
    };
    let step = loss.step_variance_at_distance(0.125, half, None).unwrap();
    assert_eq!(step.parameters(), &[-0.125, 0., 0., 0.]);
    // A finite raw gradient can produce a centered offset beyond f32.
    loss.gradients[0] = f32::MAX;
    loss.gradient_sums[0] = f64::from(f32::MAX);
    assert_eq!(
        loss.step_centered_at_distance(0.).unwrap().parameters(),
        &[0.; 4]
    );
    assert_eq!(
        loss.step_variance_at_distance(0., half, None)
            .unwrap()
            .parameters(),
        &[0.; 4]
    );
    assert!(loss.step_centered_at_distance(0.125).is_ok());
    assert!(loss.step_variance_at_distance(0.125, half, None).is_ok());
}
