// SPDX-License-Identifier: AGPL-3.0-or-later

use super::{average, spread, ChoiceInput, ChoiceOrbit, ChoiceOrbitError};
use serde::{Deserialize, Serialize};

/// Local supervision only. Targets are never part of a choice inference request.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ChoiceOrbitPenaltyRequest {
    pub logits: Vec<Vec<f64>>,
    pub orders: Option<Vec<Vec<usize>>>,
    pub target: usize,
    pub consistency: f64,
    pub alignment: f64,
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
        let dispersion = spread(&roots, &mean);
        let norm = mean.iter().map(|x| x * x).sum::<f64>().sqrt();
        let correct = mean[target] / norm;
        // 1 - correct = (1 - correct^2) / (1 + correct). Sum the tail
        // explicitly to retain both loss and gradient near a confident hit.
        let tail = mean
            .iter()
            .enumerate()
            .filter(|(i, _)| *i != target)
            .map(|(_, x)| (x / norm).powi(2))
            .sum::<f64>();
        let target_hellinger = tail / (1.0 + correct);
        let penalty = self.consistency * dispersion + self.alignment * target_hellinger;
        let logit_gradient = if backward {
            // d(1 - u_y)/dm = (u_y u - e_y)/||m||, u = m / ||m||.
            self.plan.root_pullback(&roots, |i, x| {
                let tangent = if i == target {
                    -tail
                } else {
                    correct * mean[i] / norm
                };
                self.consistency * (x - mean[i]) + 0.5 * self.alignment * tangent / norm
            })
        } else {
            Vec::new()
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
