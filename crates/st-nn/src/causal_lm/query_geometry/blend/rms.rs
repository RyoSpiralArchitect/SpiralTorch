// SPDX-License-Identifier: AGPL-3.0-or-later
//! Rescale the learning direction without changing the saved selector or inference.
use super::*;
use crate::geometry_artifact::GradientSize;

fn check_damping(damping: f64) -> CausalLmResult<()> {
    if !(f64::from(f32::MIN_POSITIVE)..=f64::from(f32::MAX)).contains(&damping) {
        return Err("expected positive normal f32-range RMS damping".into());
    }
    Ok(())
}

// One intercept followed by all slopes per expert. A single shared factor
// per head preserves the relative directions across its three experts.
fn balance_slopes(head: &mut [f64], errors: &[f64], moments: &[f64], damping: f64) {
    let stride = moments.len() + 1;
    if moments.iter().all(|m| m + damping == moments[0] + damping) {
        return;
    }
    let mut raw = GradientSize::default();
    let mut shaped = GradientSize::default();
    for (row, bound) in head.chunks_exact(stride).zip(errors.chunks_exact(stride)) {
        // Keep this head's ordinary direction if rotation could amplify
        // a slope indistinguishable from reduction error.
        if (1..stride).any(|j| row[j] != 0. && row[j].abs() <= bound[j]) {
            return;
        }
        raw.include(&row[1..]);
        for (&slope, &m) in row[1..].iter().zip(moments) {
            shaped.include(&[slope / (m + damping)]);
        }
    }
    let norm = shaped.norm();
    if norm == 0. {
        return;
    }
    let ratio = raw.norm() / norm;
    for row in head.chunks_exact_mut(stride) {
        for (slope, &m) in row[1..].iter_mut().zip(moments) {
            *slope = (*slope / (m + damping)) * ratio;
        }
    }
}

impl QueryGeometryBlendLoss {
    /// Mean of each squared feature over queries with a supervised shifted label.
    /// Flat `[head, feature]`, in slope order, excluding the intercept.
    pub fn feature_mean_squares(&self) -> &[f64] {
        &self.moments.squares
    }

    pub(super) fn resolved_gradient(&self) -> Vec<f64> {
        let mut direction = self.pullback.gradient_sums.clone();
        // Do not magnify unresolved cancellation into a full parameter step.
        for (g, &error) in direction.iter_mut().zip(&self.pullback.sum_errors) {
            if g.abs() <= error {
                *g = 0.;
            }
        }
        direction
    }

    /// Take a step in the damped RMS coordinates and normalize the resulting
    /// direction in stored parameter space. No running state or data refit.
    /// The scale uses supervised queries, but the full gradient still includes
    /// paths through earlier positions. This is not a logit-distance guarantee.
    pub fn step_rms_at_distance(
        &self,
        distance: f64,
        damping: f64,
    ) -> CausalLmResult<QueryGeometryBlend> {
        check_damping(damping)?;
        let stride = self.blend.selector.stride();
        let mut direction = self.resolved_gradient();
        for (head, moments) in direction
            .chunks_exact_mut(3 * stride)
            .zip(self.feature_mean_squares().chunks_exact(stride - 1))
        {
            for expert in head.chunks_exact_mut(stride) {
                // In normalized coordinates x' = x/s, w' = w*s. Mapping SGD
                // back applies 1/s twice; the constant feature is always 1.
                expert[0] /= 1. + damping;
                for (slope, &mean_square) in expert[1..].iter_mut().zip(moments) {
                    *slope /= mean_square + damping;
                }
            }
        }
        self.along(&direction, distance)
    }

    /// Redistribute each head's existing slope budget across its features.
    /// Intercepts take exactly the ordinary step
    /// from this loss. The slope L2 constraint is before f32 rounding.
    /// Single-feature selectors take the ordinary step.
    pub fn step_slope_rms_at_distance(
        &self,
        distance: f64,
        damping: f64,
    ) -> CausalLmResult<QueryGeometryBlend> {
        check_damping(damping)?;
        let stride = self.blend.selector.stride();
        if stride == 2 {
            return self.step_at_distance(distance, false);
        }
        let g = &self.pullback;
        let mut direction = g.gradient_sums.clone();
        for ((head, errors), moments) in direction
            .chunks_exact_mut(3 * stride)
            .zip(g.sum_errors.chunks_exact(3 * stride))
            .zip(self.feature_mean_squares().chunks_exact(stride - 1))
        {
            balance_slopes(head, errors, moments, damping);
        }
        let mut next = self.blend.clone();
        metric::advance_with_reference(
            &mut next.parameters,
            &direction,
            &g.gradient_sums,
            distance,
            &g.gradients,
            &g.gradient_sums,
            &g.sum_errors,
        )?;
        Ok(next)
    }
}

#[test]
fn slope_balance_leaves_degenerate_and_unresolved_blocks_alone() {
    let zero = [1., 0., 0., -1., 0., 0., 0., 0., 0.];
    let mut trial = zero;
    balance_slopes(&mut trial, &[0.; 9], &[0., 1.], 0.001);
    assert_eq!(trial, zero);
    let raw = [1., 2., -3., -1., -2., 1., 0., 0., 2.];
    trial = raw;
    balance_slopes(&mut trial, &[0.; 9], &[0.25, 0.25], 0.001);
    assert_eq!(trial, raw);
    let mut errors = [0.; 9];
    errors[5] = 1.;
    balance_slopes(&mut trial, &errors, &[1., 0.], f64::from(f32::MIN_POSITIVE));
    assert_eq!(trial, raw);
    balance_slopes(
        &mut trial,
        &[0.; 9],
        &[1., 0.],
        f64::from(f32::MIN_POSITIVE),
    );
    assert!(trial.iter().all(|v| v.is_finite()));
    assert!(trial[1].abs() < 1e-36 && trial[2] < -3.);
}
