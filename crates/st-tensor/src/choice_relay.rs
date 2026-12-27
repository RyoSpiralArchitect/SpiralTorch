// SPDX-License-Identifier: AGPL-3.0-or-later

//! Indirect writes through current (possibly uncertain) references.
//!
//! Three keys identify three *different* rows of a payload. Condition the
//! independent key weights on this event, then mix permutations in role
//! coordinates. Returning a transfer matrix keeps the payload generic and
//! lets matmul propagate gradients through recurrent uses of the same state.

use crate::{Layout, PureResult, Tensor, TensorError};

mod pullback;

/// Each entry maps old role to new role, in lexicographic order.
pub const CHOICE_RELAY_ORDERS: [[usize; 3]; 6] = [
    [0, 1, 2],
    [0, 2, 1],
    [1, 0, 2],
    [1, 2, 0],
    [2, 0, 1],
    [2, 1, 0],
];

fn invalid(label: &'static str) -> TensorError {
    TensorError::InvalidValue { label }
}

fn weights(t: &Tensor) -> PureResult<Vec<f64>> {
    if t.data().iter().any(|&v| !v.is_finite() || v < 0.) {
        return Err(invalid("choice relay needs finite nonnegative weights"));
    }
    Ok(t.to_layout(Layout::RowMajor)?
        .data()
        .iter()
        .copied()
        .map(f64::from)
        .collect())
}

struct Relay {
    n: usize,
    key: Vec<f64>,
    action: [f64; 6],
    raw: [f64; 6],
    mass: f64,
}

impl Relay {
    fn new(keys: &Tensor, routes: &Tensor) -> PureResult<Self> {
        let (r, n) = keys.shape();
        if r != 3 || !(3..=64).contains(&n) || routes.shape() != (1, 6) {
            return Err(invalid(
                "choice relay needs three keys on 3..=64 slots and one row of six route weights",
            ));
        }
        let key = weights(keys)?;
        let w = weights(routes)?;
        let action_mass = w.iter().sum::<f64>();
        if action_mass == 0. {
            return Err(invalid("choice relay has no active route"));
        }
        let action = std::array::from_fn(|i| w[i] / action_mass);
        let mut plan = Self {
            n,
            key,
            action,
            raw: std::array::from_fn(|i| w[i]),
            mass: 0.,
        };
        plan.mass = plan.partition(None);
        if plan.mass == 0. {
            return Err(invalid("choice relay has no distinct address assignment"));
        }
        Ok(plan)
    }

    // Subset DP: add each slot to at most one role. Omitting one slot
    // gives the mass of its untouched assignments without subtracting two
    // nearly equal numbers when it is almost always selected.
    fn partition(&self, omit: Option<usize>) -> f64 {
        let mut sums = [0.; 8];
        sums[0] = 1.;
        for slot in 0..self.n {
            if Some(slot) == omit {
                continue;
            }
            for mask in (1..8).rev() {
                for role in 0..3 {
                    let bit = 1 << role;
                    if mask & bit != 0 {
                        sums[mask] += sums[mask ^ bit] * self.key[role * self.n + slot];
                    }
                }
            }
        }
        sums[7]
    }

    // Include zero-mass assignments in the pullback: changing just one
    // key may make such an assignment possible. Never divide by a key.
    fn visit(&self, mut f: impl FnMut([usize; 3], [f64; 3], f64)) {
        for i in 0..self.n {
            let x = self.key[i];
            for j in 0..self.n {
                if i == j {
                    continue;
                }
                let y = self.key[self.n + j];
                for k in 0..self.n {
                    if k == i || k == j {
                        continue;
                    }
                    let z = self.key[2 * self.n + k];
                    f([i, j, k], [y * z, x * z, x * y], x * y * z);
                }
            }
        }
    }

    fn forward(&self) -> PureResult<Tensor> {
        let mut kernel = [[0.; 3]; 3];
        for (p, order) in self.action.iter().zip(CHOICE_RELAY_ORDERS) {
            for (source, dest) in order.into_iter().enumerate() {
                kernel[dest][source] += p;
            }
        }
        let mut matrix = vec![0.; self.n * self.n];
        for i in 0..self.n {
            matrix[i * self.n + i] = self.partition(Some(i));
        }
        self.visit(|slots, _, mass| {
            if mass == 0. {
                return;
            }
            for (j, &row) in slots.iter().enumerate() {
                for (i, &col) in slots.iter().enumerate() {
                    matrix[row * self.n + col] += mass * kernel[j][i];
                }
            }
        });
        Tensor::from_vec(
            self.n,
            self.n,
            matrix.into_iter().map(|x| (x / self.mass) as f32).collect(),
        )
    }
}

fn gradient(rows: usize, cols: usize, values: &[crate::choice_sum::Sum]) -> PureResult<Tensor> {
    let data: Vec<_> = values
        .iter()
        .map(crate::choice_sum::Sum::rounded_f32)
        .collect();
    if data.iter().any(|v| !v.is_finite()) {
        return Err(invalid("unrepresentable choice relay gradient"));
    }
    Tensor::from_vec(rows, cols, data)
}

impl Tensor {
    /// Three rows of nonnegative reference weights across 3..=64 slots,
    /// conditioned on **distinct** slots. Routes are one row of six
    /// nonnegative weights in [`CHOICE_RELAY_ORDERS`] order, not logits.
    /// Left-multiply the payload by this expected permutation matrix.
    pub fn choice_relay(&self, routes: &Tensor) -> PureResult<Self> {
        Relay::new(self, routes)?.forward()
    }

    /// Derivatives with respect to the unnormalized keys and route masses,
    /// including one-sided derivatives at zero weights.
    pub fn choice_relay_backward(
        &self,
        routes: &Tensor,
        seed: &Tensor,
    ) -> PureResult<(Self, Self)> {
        let g = self.relay_pullback(routes, seed, true, true)?;
        Ok((
            g.keys.unwrap().tensor()?,
            gradient(1, 6, &g.routes.unwrap())?,
        ))
    }

    pub(crate) fn relay_pullback(
        &self,
        routes: &Tensor,
        seed: &Tensor,
        keys: bool,
        actions: bool,
    ) -> PureResult<pullback::Gradients> {
        Relay::new(self, routes)?.backward(seed, keys, actions)
    }
}

#[cfg(test)]
mod tests;
