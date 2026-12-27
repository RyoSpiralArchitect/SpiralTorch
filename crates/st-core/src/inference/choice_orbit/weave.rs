// SPDX-License-Identifier: AGPL-3.0-or-later

//! Learn dependence without editing either observation. For each orbit
//! order lay both histograms over the same unit interval. Intersections
//! give a joint distribution. Only the mixture of orders is trainable.

use super::{ChoiceOrbit, ChoiceOrbitError, MAX_ORBIT_SIZE};
use serde::Serialize;
use st_tensor::{AutogradTensor, PureResult};
use thiserror::Error;

#[derive(Debug, Error)]
pub enum ChoiceWeaveError {
    #[error("each choice histogram needs 2..=64 counts and positive total mass")]
    Histogram,
    #[error("each orbit order must span the right histogram")]
    Width,
    #[error("choice weave exceeds 4096 order-left-right cells")]
    Size,
    #[error(transparent)]
    Orbit(#[from] ChoiceOrbitError),
}

super::wire::named_request! {
    #[derive(Debug)]
    pub struct ChoiceWeaveSpec {
        /// Counts in canonical order. The totals need not agree.
        pub left: Vec<u32>,
        pub right: Vec<u32>,
        /// Each row lists canonical right IDs along the common interval.
        /// The default is all rotations of the right histogram.
        #[serde(default)]
        pub orders: Option<Vec<Vec<usize>>>,
    }
}

#[derive(Debug, Serialize)]
pub struct ChoiceWeave {
    contract_version: &'static str,
    semantic_owner: &'static str,
    left: Vec<u32>,
    right: Vec<u32>,
    orders: Vec<Vec<usize>>,
    basis: Vec<Vec<f64>>,
    #[serde(skip)]
    tickets: Vec<Vec<u128>>,
}

fn total(counts: &[u32]) -> Result<u128, ChoiceWeaveError> {
    if !(2..=MAX_ORBIT_SIZE).contains(&counts.len()) {
        return Err(ChoiceWeaveError::Histogram);
    }
    let mass = counts.iter().copied().map(u128::from).sum();
    if mass == 0 {
        return Err(ChoiceWeaveError::Histogram);
    }
    Ok(mass)
}

impl ChoiceWeaveSpec {
    pub fn build(self) -> Result<ChoiceWeave, ChoiceWeaveError> {
        let left_mass = total(&self.left)?;
        let right_mass = total(&self.right)?;
        let n = self.left.len();
        let m = self.right.len();
        let orbit = ChoiceOrbit::resolve(self.orders, m)?;
        if orbit.orders()[0].len() != m {
            return Err(ChoiceWeaveError::Width);
        }
        if orbit.orders().len() * n * m > MAX_ORBIT_SIZE * MAX_ORBIT_SIZE {
            return Err(ChoiceWeaveError::Size);
        }

        // Common denominator < 2^76; even unit overlaps survive f32
        // conversion. Touching endpoints have exactly zero intersection.
        let denom = (left_mass * right_mass) as f64;
        let mut tickets = Vec::with_capacity(orbit.orders.len());
        for order in &orbit.orders {
            let mut cells = vec![0; n * m];
            let mut lo = 0;
            for (i, &count) in self.left.iter().enumerate() {
                let hi = lo + u128::from(count) * right_mass;
                let mut begin = 0;
                for &j in order {
                    let end = begin + u128::from(self.right[j]) * left_mass;
                    let width = hi.min(end).saturating_sub(lo.max(begin));
                    cells[i * m + j] = width;
                    begin = end;
                }
                lo = hi;
            }
            tickets.push(cells);
        }
        Ok(ChoiceWeave {
            contract_version: "spiraltorch.choice_weave.v1",
            semantic_owner: "st-core::inference::choice_orbit",
            left: self.left,
            right: self.right,
            orders: orbit.orders,
            basis: tickets
                .iter()
                .map(|r| r.iter().map(|&x| x as f64 / denom).collect())
                .collect(),
            tickets,
        })
    }
}

impl ChoiceWeave {
    /// Each row is a joint law flattened at left_id * right_width + right_id.
    pub fn basis(&self) -> &[Vec<f64>] {
        &self.basis
    }

    pub fn orders(&self) -> &[Vec<usize>] {
        &self.orders
    }

    /// Apply to probability rows, not logits. The graph accounts for the
    /// actual row mass, including f32 rounding. Counts and order selections
    /// are not trainable.
    pub fn joint(&self, weights: &AutogradTensor) -> PureResult<AutogradTensor> {
        weights.choice_count_mixture(&self.tickets)
    }
}

#[cfg(test)]
mod tests;
