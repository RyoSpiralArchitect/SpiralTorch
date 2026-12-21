// SPDX-License-Identifier: AGPL-3.0-or-later
//! Learn slopes separately from gate log odds at a fixed feature point.
use super::*;
use crate::geometry_artifact::{ParameterRay, MAX_RELATIVE_DELTA_ERROR};

impl QueryGeometryRouter {
    /// Number of entries in a head-major pivot, for bounded client copies.
    pub fn pivot_len(&self) -> usize {
        self.parameters.len() - self.model.config.heads
    }

    /// Mean final-query gate features of unpadded, equal-length training
    /// prompts. Exclude answers. Unlike prefix_energy this preserves heads
    /// and follows the actual gate feature kind. No vocabulary projection.
    pub fn prefix_pivot(&self, ids: &[usize], shape: [usize; 2]) -> CausalLmResult<Vec<f64>> {
        self.prefix_energy_count(shape)?;
        let mut pivot = vec![0.; self.pivot_len()];
        self.visit_prefix_features(ids, shape, self.features, |k, value| {
            pivot[k] += f64::from(value);
        })?;
        for p in &mut pivot {
            *p /= shape[0] as f64;
        }
        self.check_pivot(&pivot)?;
        Ok(pivot)
    }

    fn check_pivot(&self, pivot: &[f64]) -> CausalLmResult<()> {
        if pivot.len() != self.pivot_len()
            || pivot
                .iter()
                .any(|x| !x.is_finite() || x.abs() > f64::from(f32::MAX))
        {
            return Err("expected one finite f32-range pivot per gate feature".into());
        }
        Ok(())
    }

    /// Evaluate b + w.p per head in f64 before rounding or softmax.
    pub fn pivot_logits(&self, pivot: &[f64]) -> CausalLmResult<Vec<f64>> {
        self.check_pivot(pivot)?;
        let width = self.feature_width();
        Ok(self
            .parameters
            .chunks_exact(width + 1)
            .zip(pivot.chunks_exact(width))
            .map(|(head, p)| {
                head[1..]
                    .iter()
                    .zip(p)
                    .fold(f64::from(head[0]), |a, (&w, &x)| a + f64::from(w) * x)
            })
            .collect())
    }

    fn check_locked_motion(&self, next: &Self, pivot: &[f64], distance: f64) -> CausalLmResult<()> {
        let width = self.feature_width();
        for ((old, new), p) in self
            .parameters
            .chunks_exact(width + 1)
            .zip(next.parameters.chunks_exact(width + 1))
            .zip(pivot.chunks_exact(width))
        {
            // Use the displacement itself: subtracting two large logits
            // can hide a violation. Fail closed if cancellation is too large.
            let mut delta = f64::from(new[0]) - f64::from(old[0]);
            let mut magnitude = delta.abs();
            for ((&w, &v), &x) in old[1..].iter().zip(&new[1..]).zip(p) {
                let term = (f64::from(v) - f64::from(w)) * x;
                delta += term;
                magnitude += term.abs();
            }
            let uncertainty = magnitude * (width as f64 + 4.) * f64::EPSILON;
            if delta.abs() + uncertainty > distance * MAX_RELATIVE_DELTA_ERROR {
                return Err("rounded gate step cannot preserve the pivot log odds".into());
            }
        }
        Ok(())
    }
}

impl QueryGeometryLoss {
    /// Take a fixed-distance step in stored coordinates after scaling only
    /// the intercept gradient in coordinates (a = b + w.p, w). Mobility in
    /// `[0,1]`; zero preserves log odds at p up to f32 parameter rounding.
    /// No pivot state is retained by the returned gate.
    pub fn step_pivot_at_distance(
        &self,
        distance: f64,
        pivot: &[f64],
        mobility: f64,
    ) -> CausalLmResult<QueryGeometryRouter> {
        self.router.check_pivot(pivot)?;
        if !(0.0..=1.0).contains(&mobility) {
            return Err("expected pivot mobility in [0,1]".into());
        }
        ParameterRay::admit_distance(distance, self.gradient_sums.len())?;
        if distance == 0. {
            return Ok(self.router.clone());
        }
        let width = self.router.feature_width();
        let mut direction = centered::direction(
            self.gradient_sums.clone(),
            pivot,
            width,
            mobility,
            Some(&self.sum_errors),
            |_| 1.,
        );
        // If only intercepts remain, every positive mobility cancels out.
        // Recover their ratios even if mobility * g_b underflowed.
        if mobility > 0.
            && direction
                .chunks_exact(width + 1)
                .all(|head| head[1..].iter().all(|&s| s == 0.))
        {
            for i in (0..direction.len()).step_by(width + 1) {
                if self.gradient_sums[i].abs() > self.sum_errors[i] {
                    direction[i] = self.gradient_sums[i];
                }
            }
        }
        let scale = direction.iter().map(|v| v.abs()).fold(0., f64::max);
        if scale > 0. {
            for v in &mut direction {
                *v /= scale;
            }
        }
        let next = self.along(&direction, distance)?;
        if mobility == 0. {
            self.router.check_locked_motion(&next, pivot, distance)?;
        }
        Ok(next)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn artificial(energy: bool, values: Vec<f32>, seeds: Vec<f32>) -> QueryGeometryLoss {
        let model = super::super::super::tests::load();
        let cfg = QueryGeometryConfig {
            layer: 0,
            curvature: -1.,
            radius: 0.5,
            raw_gain: 0.,
            decay: 0.5,
        };
        let gate = if energy {
            model.query_energy(cfg, vec![0.; 4])
        } else {
            model.query_geometry(cfg, vec![0., 1., -1., 0., 0., 0.])
        }
        .unwrap();
        let batch = seeds.len() / 4;
        let mut pass = QueryPass::new(&gate, [batch, 1], None, true).unwrap();
        pass.innovations = Some(values);
        let GatePullback {
            gradients,
            gradient_sums,
            sum_errors,
        } = pass.pullback(&seeds).unwrap();
        let (precise_centers, variances) = pass.moments(None).unwrap();
        QueryGeometryLoss {
            loss: 0.,
            target_tokens: batch,
            reduction: (0., batch),
            gain: Default::default(),
            self_bias: Default::default(),
            qkv: None,
            gradients,
            gradient_sums,
            sum_errors,
            centers: precise_centers.iter().map(|&m| m as f32).collect(),
            precise_centers,
            variances,
            router: gate,
        }
    }

    #[test]
    fn repeated_constant_prefixes_cannot_create_motion_from_cancellation() {
        let x = 1. + f32::EPSILON;
        let loss = artificial(
            true,
            [x, 0.].repeat(130),
            [x / 128., 0., 0., 0.].repeat(130),
        );
        let p = [f64::from(x), 0.];
        assert_ne!(loss.gradient_sums[1], p[0] * loss.gradient_sums[0]);
        assert!(loss.step_pivot_at_distance(1. / 32., &p, 0.).is_err());
        let merged = loss.merge(&loss.merge(&loss).unwrap()).unwrap();
        assert!(merged.step_pivot_at_distance(1. / 32., &p, 0.).is_err());
        for m in [1e-200, f64::from_bits(1)] {
            let next = loss.step_pivot_at_distance(1. / 32., &p, m).unwrap();
            assert_eq!(next.parameters(), &[-1. / 32., 0., 0., 0.]);
        }
    }

    #[test]
    fn merging_opposite_gradients_cannot_normalize_roundoff_into_motion() {
        let a = artificial(true, vec![0.5, 0.], vec![5., 0., 0., 0.]);
        let mut seeds = vec![0.; 20];
        seeds[0] = -1.;
        let mut b = artificial(true, [0.5, 0.].repeat(5), seeds);
        b.router = a.router.clone();
        assert_ne!((1. / 6.) * 5. - 5. / 6., 0.);
        let mut cancelled = a.merge(&b).unwrap();
        assert_eq!(cancelled.gradient_sums, [0.; 4]);
        assert!(cancelled.step_at_distance(0.125).is_err());
        assert!(cancelled.step_at_distance(0.).is_ok());
        // Model an inexact intermediate reduction in a longer merge tree.
        cancelled.gradient_sums[0] = f64::EPSILON;
        cancelled.gradients[0] = f64::EPSILON as f32;
        assert!(cancelled.sum_errors[0] > f64::EPSILON);
        assert!(cancelled.step_at_distance(0.125).is_err());
        assert!(cancelled.step_centered_at_distance(0.125).is_err());
        assert!(cancelled
            .step_variance_at_distance(0.125, 0.01, None)
            .is_err());
        assert!(cancelled
            .step_pivot_at_distance(0.125, &[0.; 2], 1.)
            .is_err());
        cancelled.gradient_sums[0] = 1e-12;
        cancelled.gradients[0] = 1e-12;
        assert!(cancelled.step_at_distance(0.125).is_ok());
    }

    #[test]
    fn loss_of_both_slope_steps_must_not_silently_unlock() {
        let loss = artificial(false, vec![0.; 4], vec![1., 0., 0., 0.]);
        let p = [67108864., 67108864., 0., 0.];
        let err = loss.step_pivot_at_distance(1., &p, 0.).unwrap_err();
        assert!(err.to_string().contains("preserve the pivot"));
    }
}
