// SPDX-License-Identifier: AGPL-3.0-or-later

//! Local consistency across consecutive states, not alternate views of a static answer.
//! A forward permutation maps *all* old IDs to new IDs. Supply observed operations or
//! training-time supervision, never a hidden ground-truth trajectory at inference.

use super::precision::sum;
use super::{ChoiceInput, ChoiceOrbit, ChoiceOrbitError, MAX_ORBIT_SIZE};
use serde::Serialize;
use st_tensor::{AutogradTensor, PureResult, Tensor, TensorError};
use thiserror::Error;

mod tangent;

#[derive(Debug, Error)]
pub enum ChoiceTransportError {
    #[error("choice transport needs 1..=63 transitions on 2..=64 IDs")]
    Size,
    #[error("transition {0} must map every old ID to a distinct new ID of the same width")]
    Transition(usize),
    #[error("move_weight and keep_weight must be nonnegative and finite within f32 range")]
    Weight,
    #[error(transparent)]
    Orbit(#[from] ChoiceOrbitError),
}

super::wire::named_request! {
    /// Binding input for live graphs. Logits come only from the graph node.
    #[derive(Debug)]
    pub struct ChoiceTransportSpec {
        pub transitions: Vec<Vec<usize>>,
        pub move_weight: f64,
        pub keep_weight: f64,
    }
}

impl ChoiceTransportSpec {
    pub fn build(self) -> Result<ChoiceTransport, ChoiceTransportError> {
        ChoiceTransport::new(self.transitions, self.move_weight, self.keep_weight)
    }
}

super::wire::named_request! {
    #[derive(Debug)]
    pub struct ChoiceTransportRequest {
        pub logits: Vec<Vec<f64>>,
        pub transitions: Vec<Vec<usize>>,
        pub move_weight: f64,
        pub keep_weight: f64,
    }
}

impl ChoiceTransportRequest {
    pub fn evaluate(self) -> Result<ChoiceTransportPenalty, ChoiceTransportError> {
        ChoiceTransport::new(self.transitions, self.move_weight, self.keep_weight)?
            .evaluate(&self.logits)
    }
}

/// Contributions to one edge before weighting or averaging over time.
/// A moved ID is not necessarily the answer to the current query.
#[derive(Clone, Debug, Default, Serialize)]
pub struct ChoiceTransportEdge {
    pub moved_ids: usize,
    pub moved_dispersion: f64,
    pub fixed_dispersion: f64,
}

#[derive(Debug, Serialize)]
pub struct ChoiceTransportPenalty {
    pub contract_version: &'static str,
    pub semantic_owner: &'static str,
    /// orders[t][j] names the time-zero ID now occupying slot j.
    pub orders: Vec<Vec<usize>>,
    pub edges: Vec<ChoiceTransportEdge>,
    pub penalty: f64,
    /// Gradient of the mean penalty in each frame's own slot order.
    pub logit_gradient: Vec<Vec<f64>>,
}

/// Reusable plan for a chain of known bijections. Uniform predictions minimize
/// this term too; it is an addend to a supervised loss, not an accuracy metric.
#[derive(Clone, Debug)]
pub struct ChoiceTransport {
    orbit: ChoiceOrbit,
    move_weight: f64,
    keep_weight: f64,
}

impl ChoiceTransport {
    pub fn new(
        transitions: Vec<Vec<usize>>,
        move_weight: f64,
        keep_weight: f64,
    ) -> Result<Self, ChoiceTransportError> {
        let width = transitions.first().map_or(0, Vec::len);
        if !(2..=MAX_ORBIT_SIZE).contains(&width) || transitions.len() >= MAX_ORBIT_SIZE {
            return Err(ChoiceTransportError::Size);
        }
        if [move_weight, keep_weight]
            .iter()
            .any(|w| !(0.0..=f64::from(f32::MAX)).contains(w))
        {
            return Err(ChoiceTransportError::Weight);
        }

        Ok(Self {
            orbit: ChoiceOrbit::new(Self::inverse_orders(&transitions, width)?)?,
            move_weight,
            keep_weight,
        })
    }

    pub(super) fn inverse_orders(
        transitions: &[Vec<usize>],
        width: usize,
    ) -> Result<Vec<Vec<usize>>, ChoiceTransportError> {
        let mut orders = Vec::with_capacity(transitions.len() + 1);
        orders.push((0..width).collect::<Vec<_>>());
        for (t, forward) in transitions.iter().enumerate() {
            if forward.len() != width {
                return Err(ChoiceTransportError::Transition(t));
            }
            // Compose the inverse into the previous frame. Reversing this
            // convention passes a swap test but fails for a three-cycle.
            let mut next = vec![width; width];
            for (old, &new) in forward.iter().enumerate() {
                if new >= width || next[new] != width {
                    return Err(ChoiceTransportError::Transition(t));
                }
                next[new] = orders[t][old];
            }
            orders.push(next);
        }
        Ok(orders)
    }

    pub fn orders(&self) -> &[Vec<usize>] {
        self.orbit.orders()
    }

    /// Scalar addend for a local reverse-mode training graph. A row is a
    /// time step (including the initial state), not an unrelated batch item.
    /// Evaluate on the host in f64 and cast once at the f32 graph boundary.
    pub fn autograd_loss(&self, logits: &AutogradTensor) -> PureResult<AutogradTensor> {
        let shape = (self.orders().len(), self.orders()[0].len());
        if logits.shape() != shape {
            return Err(TensorError::ShapeMismatch {
                left: logits.shape(),
                right: shape,
            });
        }
        logits.scalar_objective(|value| {
            let rows = value
                .data()
                .chunks_exact(shape.1)
                .map(|row| row.iter().copied().map(f64::from).collect())
                .collect::<Vec<_>>();
            let result = self
                .evaluate(&rows)
                .map_err(|_| TensorError::InvalidValue {
                    label: "choice transport logits",
                })?;
            let derivative = result
                .logit_gradient
                .into_iter()
                .flatten()
                .map(|x| x as f32)
                .collect();
            Ok((
                result.penalty as f32,
                Tensor::from_vec(shape.0, shape.1, derivative)?,
            ))
        })
    }

    /// On each edge and old ID, add w/4 times the squared difference of
    /// square-root probabilities at that ID and its image. Mean over edges,
    /// not frames or subsets. Softmax still couples all logits in one frame.
    pub fn evaluate(
        &self,
        logits: &[Vec<f64>],
    ) -> Result<ChoiceTransportPenalty, ChoiceTransportError> {
        let roots = self.orbit.transport(logits, ChoiceInput::Logits)?;
        let frames = roots.len();
        let mut wide = self.move_weight.max(self.keep_weight) >= 1_048_576.;
        let mut tangents = vec![vec![Vec::new(); roots[0].len()]; frames];
        let mut edges = Vec::with_capacity(frames - 1);
        let mut weighted = Vec::with_capacity((frames - 1) * roots[0].len());
        for (t, pair) in self.orders().windows(2).enumerate() {
            let mut edge = ChoiceTransportEdge::default();
            let mut deltas = [0.; MAX_ORBIT_SIZE];
            let mut weights = [0.; MAX_ORBIT_SIZE];
            for (slot, &origin) in pair[0].iter().enumerate() {
                let a = roots[t][origin];
                let b = roots[t + 1][origin];
                let delta = a - b;
                // A fixed ID may differ only through the partitions, even
                // at unit weight. Loss, edge diagnostics and tangent must
                // all use the same normalized roots in this case.
                wide |= delta.abs() < 1e-6 * a.max(b);
                let square = delta * delta;
                let weight = if pair[1][slot] == origin {
                    edge.fixed_dispersion += square;
                    self.keep_weight
                } else {
                    edge.moved_ids += 1;
                    edge.moved_dispersion += square;
                    self.move_weight
                };
                // Weight first: delta^2 alone can underflow near a confident prediction.
                let scaled = weight * delta;
                weighted.push(scaled * delta);
                weights[origin] = weight;
                deltas[origin] = delta;
            }
            for side in 0..2 {
                if wide {
                    break;
                }
                let frame = t + side;
                let other = t + 1 - side;
                let here = tangent::Frame::new(&logits[frame], &roots[frame], &pair[side]);
                let there = tangent::Frame::new(&logits[other], &roots[other], &pair[1 - side]);
                here.accumulate(&there, &weights, &deltas, side == 0, &mut tangents[frame]);
            }
            edge.moved_dispersion *= 0.25;
            edge.fixed_dispersion *= 0.25;
            edges.push(edge);
        }
        let mut logit_gradient = self
            .orders()
            .iter()
            .zip(tangents)
            .map(|(order, row)| {
                order
                    .iter()
                    .map(|&id| {
                        let term = sum(row[id].iter().copied());
                        wide |= row[id].iter().any(|v| term.abs() < v.abs() * 1e-6);
                        term / (4. * edges.len() as f64)
                    })
                    .collect()
            })
            .collect();
        let mut penalty = sum(weighted) / (4.0 * edges.len() as f64);
        if wide {
            let projection = self
                .orbit
                .path_pullback(logits, self.move_weight, self.keep_weight);
            logit_gradient = projection.gradient;
            edges = projection.edges;
            penalty = projection.penalty;
        }
        Ok(ChoiceTransportPenalty {
            contract_version: "spiraltorch.choice_transport.v1",
            semantic_owner: "st-core::inference::choice_orbit",
            orders: self.orders().to_vec(),
            penalty,
            edges,
            logit_gradient,
        })
    }
}

#[cfg(test)]
mod tests;
