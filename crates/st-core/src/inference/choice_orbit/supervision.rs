// SPDX-License-Identifier: AGPL-3.0-or-later

use super::{
    average, logit_root_product, sum, variance, ChoiceInput, ChoiceOrbit, ChoiceOrbitError,
};
use serde::Serialize;

super::wire::named_request! {
    /// Local supervision only. Targets are never part of a choice inference request.
    #[derive(Debug)]
    pub struct ChoiceOrbitPenaltyRequest {
        pub logits: Vec<Vec<f64>>,
        pub orders: Option<Vec<Vec<usize>>>,
        pub target: usize,
        pub consistency: f64,
        pub alignment: f64,
    }
}

impl ChoiceOrbitPenaltyRequest {
    pub fn evaluate(self) -> Result<ChoiceOrbitPenalty, ChoiceOrbitError> {
        let orbit = ChoiceOrbit::resolve(self.orders, self.logits.len())?;
        ChoiceOrbitSupervision::new(orbit, self.consistency, self.alignment)?
            .evaluate(&self.logits, self.target)
    }
}

/// Optional addend to a supervised loss, before averaging over examples.
/// This is not the cross entropy, nor a derivative of a remote response.
#[derive(Debug, Serialize)]
pub struct ChoiceOrbitPenalty {
    pub contract_version: &'static str,
    pub semantic_owner: &'static str,
    pub dispersion: f64,
    pub target_hellinger: f64,
    pub penalty: f64,
    /// d(penalty)/d(logits) in display slots.
    pub logit_gradient: Vec<Vec<f64>>,
}

/// Both coefficients are independent. Dispersion alone rewards agreement
/// even for a wrong answer. Alignment measures the squared Hellinger distance
/// of the pooled readout from a point mass on the canonical target.
#[derive(Clone, Debug)]
pub struct ChoiceOrbitSupervision {
    plan: ChoiceOrbit,
    consistency: f64,
    alignment: f64,
}

impl ChoiceOrbitSupervision {
    pub fn new(
        plan: ChoiceOrbit,
        consistency: f64,
        alignment: f64,
    ) -> Result<Self, ChoiceOrbitError> {
        if [consistency, alignment]
            .iter()
            .any(|&v| !(0.0..=f64::from(f32::MAX)).contains(&v))
        {
            return Err(ChoiceOrbitError::Weight);
        }
        Ok(Self {
            plan,
            consistency,
            alignment,
        })
    }

    pub fn plan(&self) -> &ChoiceOrbit {
        &self.plan
    }

    pub fn consistency(&self) -> f64 {
        self.consistency
    }

    pub fn alignment(&self) -> f64 {
        self.alignment
    }

    /// The scalar penalty for one complete orbit, without building a gradient.
    pub fn value(&self, logits: &[Vec<f64>], target: usize) -> Result<f64, ChoiceOrbitError> {
        Ok(self.compute(logits, target, false)?.penalty)
    }

    pub fn evaluate(
        &self,
        logits: &[Vec<f64>],
        target: usize,
    ) -> Result<ChoiceOrbitPenalty, ChoiceOrbitError> {
        self.compute(logits, target, true)
    }

    /// Evaluate the same objective with a common high-precision projection.
    /// Useful if another loss nearly cancels a component of this gradient.
    /// The scalar penalty retains the ordinary evaluation order.
    pub fn evaluate_precise(
        &self,
        logits: &[Vec<f64>],
        target: usize,
    ) -> Result<ChoiceOrbitPenalty, ChoiceOrbitError> {
        let mut result = self.compute(logits, target, false)?;
        result.logit_gradient =
            self.plan
                .joint_pullback(logits, self.consistency, target, self.alignment);
        Ok(result)
    }

    fn compute(
        &self,
        logits: &[Vec<f64>],
        target: usize,
        backward: bool,
    ) -> Result<ChoiceOrbitPenalty, ChoiceOrbitError> {
        if target >= self.plan.orders[0].len() {
            return Err(ChoiceOrbitError::Target);
        }
        let roots = self.plan.transport(logits, ChoiceInput::Logits)?;
        let mean = average(&roots, |x| x);
        let offsets = self
            .plan
            .offsets(logits, ChoiceInput::Logits, &roots, &mean);
        let dispersion = variance(&offsets, 1.);
        // Delay division by the view count. Even for exactly representable
        // roots the mean norm (e.g. 3/5) can round before cancellation.
        let n = roots.len() as f64;
        let total: Vec<_> = (0..mean.len())
            .map(|i| sum(roots.iter().map(|r| r[i])))
            .collect();
        let squared = sum(total.iter().map(|x| x * x));
        let length = squared.sqrt();
        let norm = length / n;
        let correct = total[target] / length;
        // 1 - correct = (1 - correct^2) / (1 + correct). Sum the tail
        // explicitly to retain both loss and gradient near a confident hit.
        let scaled_tail = |scale: f64| {
            mean.iter()
                .enumerate()
                .filter(|(i, _)| *i != target)
                .map(|(_, x)| scale * (x / norm) * (x / norm))
                .sum::<f64>()
        };
        let tail = scaled_tail(1.0);
        let target_hellinger = if correct <= 0.5 {
            1. - correct
        } else {
            tail / (1.0 + correct)
        };
        // A squared root can round to zero even when its weighted contribution
        // is representable. Scale before squaring only in that narrow regime.
        let weighted_alignment = if self.alignment > 1.0 && tail < f64::MIN_POSITIVE {
            scaled_tail(self.alignment) / (1. + correct)
        } else {
            self.alignment * target_hellinger
        };
        let weighted_dispersion = if self.consistency > 1.0 && dispersion < f64::MIN_POSITIVE {
            variance(&offsets, self.consistency)
        } else {
            self.consistency * dispersion
        };
        let penalty = weighted_dispersion + weighted_alignment;
        let denom = 2. * squared * length;
        let factor = total[target] * n * n;
        let product = self.alignment * factor;
        // Test the effective coefficient itself before projecting. If
        // rounded roots make the coefficient vanish, there may be no
        // downstream cancellation left to detect.
        let consistency_term = self.consistency * denom;
        let cancellation =
            (consistency_term - product).abs() < consistency_term.max(product) * 1e-6;
        let logit_gradient = if !backward {
            Vec::new()
        } else if cancellation
            || self.consistency.max(self.alignment) >= 1_048_576.
            || (self.alignment > 0. && roots.iter().flatten().any(|&x| x < f64::MIN_POSITIVE))
        {
            // A rounded-away root can still affect the derivative. Use
            // the same projection even for a label-only objective, so
            // adding a stationary consistency term changes nothing.
            self.plan
                .joint_pullback(logits, self.consistency, target, self.alignment)
        } else {
            // A vanishing target root also affects the non-target slots.
            let weight = if self.alignment == 0. {
                self.consistency
            } else if correct < f64::MIN_POSITIVE && self.alignment > 1.0 {
                let weighted_correct = roots
                    .iter()
                    .zip(self.plan.orders())
                    .zip(logits)
                    .map(|((root, order), row)| {
                        logit_root_product(root, order, row, target, self.alignment)
                    })
                    .sum::<f64>()
                    / roots.len() as f64
                    / norm;
                self.consistency - weighted_correct / (2. * norm * norm)
            } else {
                // c - a * target * n^2 / (2 * length^3), retaining the
                // low part of the second product when the terms cancel.
                (self.consistency.mul_add(denom, -product)
                    - self.alignment.mul_add(factor, -product))
                    / denom
            };
            // Modulo each row's radial direction, the derivative of
            // 1 - mean[target]/norm is a multiple of the agreement residual
            // plus a target impulse. Combine equal directions before applying
            // the Jacobian; project the impulse separately to preserve small
            // label signals in the presence of a large radial term.
            let mut result = self.plan.agreement_pullback(logits, &roots, weight);
            if self.alignment != 0. {
                let radial = std::cell::Cell::new(false);
                let label = self.plan.root_pullback(logits, &roots, &radial, |_, i, _| {
                    if i == target {
                        -self.alignment / (2. * norm)
                    } else {
                        0.
                    }
                });
                let mut cancellation = false;
                for (dst, add) in result.iter_mut().flatten().zip(label.into_iter().flatten()) {
                    *dst += add;
                    cancellation |= dst.abs() < add.abs() * 1e-6;
                }
                if cancellation || radial.get() {
                    result =
                        self.plan
                            .joint_pullback(logits, self.consistency, target, self.alignment);
                }
            }
            result
        };
        Ok(ChoiceOrbitPenalty {
            contract_version: "spiraltorch.choice_orbit_penalty.v1",
            semantic_owner: "st-core::inference::choice_orbit",
            dispersion,
            target_hellinger,
            penalty,
            logit_gradient,
        })
    }
}
