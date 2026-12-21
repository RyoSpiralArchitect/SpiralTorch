// SPDX-License-Identifier: AGPL-3.0-or-later
//! Train the expert's score amplitude without touching its QKV projection.
use super::*;
use st_kernel_contracts::softplus_gain;

#[derive(Clone, Copy, Debug, Default)]
pub(super) struct ScalarGradient {
    value: f64,
    error: f64,
}

impl ScalarGradient {
    pub(super) fn from_scale(raw: f32, scale: f64) -> CausalLmResult<Self> {
        // Every basis multiplies both components by g = softplus(raw).
        // The kernel differentiates a multiplier at 1 on those components.
        let (g, dg) = softplus_gain(raw);
        let value = if g == 0. { 0. } else { scale * (dg / g) };
        Self::new(value)
    }

    pub(super) fn new(value: f64) -> CausalLmResult<Self> {
        if !value.is_finite() {
            return Err("nonfinite query score gradient".into());
        }
        Ok(Self {
            value,
            error: 4. * f64::EPSILON * value.abs(),
        })
    }

    pub(super) fn merge(self, other: Self, mean: impl Fn(f64, f64) -> f64) -> CausalLmResult<Self> {
        let value = mean(self.value, other.value);
        let error = mean(self.error, other.error)
            + 8. * f64::EPSILON * mean(self.value.abs(), other.value.abs());
        if !value.is_finite() || !error.is_finite() {
            return Err("nonfinite accumulated query score gradient".into());
        }
        Ok(Self { value, error })
    }
}

impl QueryGeometryRouter {
    /// Additive attention logit on the current slot, shared across heads.
    pub fn self_bias(&self) -> f32 {
        self.self_bias
    }

    /// Positive favors the current value, negative favors the prefix.
    /// Independent of the component gain, gate and Q/K/V projections.
    pub fn with_self_bias(&self, bias: f64) -> CausalLmResult<Self> {
        let self_bias = bias as f32;
        if !self_bias.is_finite() || (bias != 0. && self_bias == 0.) {
            return Err("expected representable finite query self bias".into());
        }
        Ok(Self {
            self_bias: if self_bias == 0. { 0. } else { self_bias },
            ..self.clone()
        })
    }

    /// Replace only the pre-softplus gain, e.g. for a matched ablation.
    pub fn with_raw_gain(&self, raw: f64) -> CausalLmResult<Self> {
        let raw_gain = raw as f32;
        if !raw_gain.is_finite() || (raw != 0. && raw_gain == 0.) {
            return Err("expected representable finite query raw gain".into());
        }
        Ok(Self {
            config: QueryGeometryConfig {
                raw_gain,
                ..self.config
            },
            ..self.clone()
        })
    }
}

impl QueryGeometryLoss {
    /// Sum of the current-slot score adjoints, including unscored context.
    pub fn self_bias_gradient(&self) -> f64 {
        self.self_bias.value
    }

    /// Derivative with respect to the one pre-softplus gain shared by all heads.
    pub fn raw_gain_gradient(&self) -> f64 {
        self.gain.value
    }

    /// Reserve `gain_share` of the **squared** parameter distance for the
    /// pre-softplus gain. Independently normalize the gate and scalar
    /// derivatives from this loss. The projection is never updated.
    ///
    /// A zero share freezes the gain; one freezes the gate. Each funded
    /// block must realize its own descent step, even when the other dominates.
    /// For an initially neutral signed gate, take a gate-only step first.
    pub fn step_split_gain_at_distance(
        &self,
        distance: f64,
        gain_share: f64,
    ) -> CausalLmResult<QueryGeometryRouter> {
        self.validate_for(&self.router)?;
        if !(0.0..=1.0).contains(&gain_share) {
            return Err("expected squared gain share in [0,1]".into());
        }
        crate::geometry_artifact::ParameterRay::admit_distance(distance, self.gradients.len() + 1)?;
        if distance == 0. {
            return Ok(self.router.clone());
        }
        if gain_share == 0. {
            return self.step_at_distance(distance);
        }

        let gain_distance = distance * gain_share.sqrt();
        let gate_distance = distance * (1. - gain_share).sqrt();
        if gain_distance == 0. || (gain_share < 1. && gate_distance == 0.) {
            return Err("allocated query step underflowed".into());
        }
        let mut raw = Arc::new(vec![self.router.config.raw_gain]);
        let g = [self.gain.value];
        metric::advance(
            &mut raw,
            &g,
            gain_distance,
            &[self.gain.value as f32],
            &g,
            &[self.gain.error],
        )?;
        self.step_at_distance(gate_distance)?
            .with_raw_gain(f64::from(raw[0]))
    }

    /// Take one L2-normalized step over `[gate parameters..., raw gain]`.
    /// The projection stays frozen, even for a QKV loss. Other optimizers
    /// retain their original gate-only or gate/QKV parameterization.
    pub fn step_with_gain_at_distance(&self, distance: f64) -> CausalLmResult<QueryGeometryRouter> {
        self.score_step(distance, false)
    }

    /// Spend one L2 distance across `[gate..., raw gain, self bias]`.
    /// Freeze QKV. All earlier update methods keep the self bias fixed.
    pub fn step_with_gain_and_self_at_distance(
        &self,
        distance: f64,
    ) -> CausalLmResult<QueryGeometryRouter> {
        self.score_step(distance, true)
    }

    fn score_step(&self, distance: f64, train_self: bool) -> CausalLmResult<QueryGeometryRouter> {
        self.validate_for(&self.router)?;
        if distance == 0. {
            return Ok(self.router.clone());
        }
        let mut values = self.router.parameters().to_vec();
        let mut gradients = self.gradients.clone();
        let mut sums = self.gradient_sums.clone();
        let mut errors = self.sum_errors.clone();
        let mut append = |v, g: ScalarGradient| {
            values.push(v);
            gradients.push(g.value as f32);
            sums.push(g.value);
            errors.push(g.error);
        };
        append(self.router.config.raw_gain, self.gain);
        if train_self {
            append(self.router.self_bias, self.self_bias);
        }
        let mut packed = Arc::new(values);
        metric::advance(&mut packed, &sums, distance, &gradients, &sums, &errors)?;
        let self_bias = if train_self {
            Arc::make_mut(&mut packed)
                .pop()
                .expect("appended self bias")
        } else {
            self.router.self_bias
        };
        let raw_gain = Arc::make_mut(&mut packed).pop().expect("appended gain");
        let mut next = self
            .router
            .with_raw_gain(f64::from(raw_gain))?
            .with_self_bias(f64::from(self_bias))?;
        next.parameters = packed;
        Ok(next)
    }
}
