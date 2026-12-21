// SPDX-License-Identifier: AGPL-3.0-or-later
//! Four rows: AB/left, AB/right, BA/left, BA/right. The first candidate is
//! correct on the diagonal. A role contrast does not constrain other tokens.
use super::context_preference::expansion_sum;
use super::{
    checked_f32, emit_classification_op, finite_row_major, PureResult, Tensor, TensorError,
};

const SOURCE: [f64; 4] = [1., -1., -1., 1.];

#[derive(Clone, Copy, Debug, PartialEq, serde::Serialize)]
pub struct CrossedRoleContrast {
    pub tokens: [usize; 2],
    pub bias: f64,
    pub layout: f64,
    pub cue: f64,
    pub binding: f64,
    /// Half the correctly oriented change on each fixed physical layout.
    pub layout_gains: [f64; 2],
    pub weakest: f64,
    /// IDs, with exact ties broken by the smaller token ID.
    pub pair_winners: [usize; 4],
    pub greedy_ids: [usize; 4],
    pub pair_ties: [bool; 4],
}

fn loss_from_binding(binding: f64) -> f64 {
    let d = -binding;
    d.max(0.) + (-d.abs()).exp().ln_1p()
}

impl CrossedRoleContrast {
    /// Quartet loss before conversion to a scalar f32 tensor.
    pub fn loss_f64(&self) -> f64 {
        loss_from_binding(self.binding)
    }
}

fn prepare(x: &Tensor, ids: [usize; 2]) -> PureResult<(Tensor, [[f64; 2]; 4])> {
    let (rows, cols) = x.shape();
    if rows != 4 || ids[0] == ids[1] || ids.iter().any(|&id| id >= cols) {
        return Err(TensorError::InvalidValue {
            label: "crossed roles require four rows and two distinct in-vocabulary IDs",
        });
    }
    let x = finite_row_major(x, "crossed role logits")?;
    let z = std::array::from_fn(|i| ids.map(|j| f64::from(x.data()[i * cols + j])));
    Ok((x, z))
}

// Keep all eight original terms. Forming four rounded gaps first can erase
// the entire interaction while their common token or cue biases cancel.
fn component(z: [[f64; 2]; 4], sign: [f64; 4]) -> f64 {
    expansion_sum::<8>(std::array::from_fn(|k| {
        let i = k / 2;
        if k % 2 == 0 {
            sign[i] * z[i][0]
        } else {
            -sign[i] * z[i][1]
        }
    })) * 0.25
}

impl Tensor {
    /// Unnormalized, inference-only evidence: separates an interaction from a
    /// static token bias, layout preference and unconditional cue preference.
    pub fn crossed_role_contrast(&self, ids: [usize; 2]) -> PureResult<CrossedRoleContrast> {
        let (x, z) = prepare(self, ids)?;
        let (_, cols) = x.shape();
        let mut greedy_ids = [0; 4];
        for (i, row) in x.data().chunks_exact(cols).enumerate() {
            for j in 1..cols {
                if row[j] > row[greedy_ids[i]] {
                    greedy_ids[i] = j;
                }
            }
        }
        let mut weakest = f64::INFINITY;
        let pair_ties = z.map(|[a, b]| a == b);
        let pair_winners = std::array::from_fn(|i| {
            let [a, b] = z[i];
            weakest = weakest.min(SOURCE[i] * (a - b));
            if a > b || (a == b && ids[0] < ids[1]) {
                ids[0]
            } else {
                ids[1]
            }
        });
        Ok(CrossedRoleContrast {
            tokens: ids,
            bias: component(z, [1.; 4]),
            layout: component(z, [1., 1., -1., -1.]),
            cue: component(z, [1., -1., 1., -1.]),
            binding: component(z, SOURCE),
            layout_gains: [
                2. * component(z, [1., -1., 0., 0.]),
                2. * component(z, [0., 0., -1., 1.]),
            ],
            weakest,
            pair_winners,
            greedy_ids,
            pair_ties,
        })
    }

    /// softplus(-binding). This isolates cue-by-layout selectivity, not full
    /// token likelihood; add ordinary full-vocabulary CE when training a decoder.
    pub fn crossed_role_loss(&self, ids: [usize; 2]) -> PureResult<Tensor> {
        let (_, z) = prepare(self, ids)?;
        let value = checked_f32(loss_from_binding(component(z, SOURCE)), "crossed role loss")?;
        let out = Tensor::from_vec(1, 1, vec![value])?;
        emit_classification_op("crossed_role_loss", self, &out, None);
        Ok(out)
    }

    /// VJP of the single quartet loss. Only the two declared columns receive
    /// signed coefficients, and each lane includes its share of the quartet mean.
    pub fn crossed_role_loss_backward(&self, ids: [usize; 2], seed: &Tensor) -> PureResult<Tensor> {
        if seed.shape() != (1, 1) {
            return Err(TensorError::ShapeMismatch {
                left: seed.shape(),
                right: (1, 1),
            });
        }
        let up = f64::from(finite_row_major(seed, "crossed role seed")?.data()[0]);
        let (_, z) = prepare(self, ids)?;
        let d = -component(z, SOURCE);
        let e = (-d.abs()).exp();
        let w = if d >= 0. { 1. / (1. + e) } else { e / (1. + e) };
        let (n, cols) = self.shape();
        let mut values = vec![0.; self.len()];
        let mag = checked_f32(w * up * 0.25, "crossed role gradient")?;
        if mag != 0. {
            for (i, row) in values.chunks_exact_mut(cols).enumerate() {
                row[ids[1]] = SOURCE[i] as f32 * mag;
                row[ids[0]] = -row[ids[1]];
            }
        }
        let out = Tensor::from_vec(n, cols, values)?;
        emit_classification_op("crossed_role_loss_backward", self, &out, None);
        Ok(out)
    }
}

#[cfg(test)]
mod tests;
