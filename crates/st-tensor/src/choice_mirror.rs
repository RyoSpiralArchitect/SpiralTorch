// SPDX-License-Identifier: AGPL-3.0-or-later

//! Mirror descent on probability rows, not gradient descent on scores.
//! The dual coordinate at zero is finite, so an excluded action may return.

use crate::{choice_sum::Sum, Layout, PureResult, Tensor, TensorError};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ChoiceMirrorGeometry {
    /// Potential (4/3) sum p_i^(3/2); dual coordinate 2 sqrt(p_i).
    Root,
    /// Potential (1/2) sum p_i^2; dual coordinate p_i.
    Euclidean,
}

impl ChoiceMirrorGeometry {
    pub fn parse(name: &str) -> PureResult<Self> {
        match name {
            "root" => Ok(Self::Root),
            "euclidean" => Ok(Self::Euclidean),
            _ => Err(TensorError::InvalidValue {
                label: "choice mirror geometry must be root or euclidean",
            }),
        }
    }

    fn debit(self, mass: &mut Sum, x: &Sum) {
        match self {
            Self::Root => mass.add_scaled(&x.product(x), -1.),
            Self::Euclidean => mass.add_scaled(x, -1.),
        }
    }

    fn project(self, p: &[f32], g: &[f32], rate: f64, out: &mut Vec<f32>) {
        let best = g.iter().copied().fold(f32::INFINITY, f32::min);
        if p.iter().zip(g).all(|(&x, &v)| x == 0. || v == best) {
            out.extend_from_slice(p);
            return;
        }
        let root = self == Self::Root;
        let mut mass = Sum::default();
        let scores: Vec<_> = p
            .iter()
            .zip(g)
            .map(|(&x, &v)| {
                let u = f64::from(x);
                let dual = if root { u.sqrt() } else { u };
                // Reuse the same rounded root for the target mass. Otherwise
                // squaring rounded roots can "revive" a zero with no evidence.
                if root {
                    mass.add_product(dual, dual);
                } else {
                    mass.add(u);
                }
                let mut s = Sum::from(dual);
                s.add(-rate * f64::from(v) * if root { 0.5 } else { 1. });
                s
            })
            .collect();

        // Solve sum (s_i - tau)_+^power = mass. Locate the least active
        // score before finding its small positive residual. Never add a
        // large common gradient to a small probability in one float.
        let mut order = (0..scores.len()).collect::<Vec<_>>();
        order.sort_unstable_by(|&a, &b| scores[b].difference(&scores[a]).total().total_cmp(&0.));
        let residual = |j: usize| {
            let mut free = mass.clone();
            for &i in &order {
                let d = scores[i].difference(&scores[j]);
                if d.total() <= 0. {
                    break;
                }
                self.debit(&mut free, &d);
                if free.total() <= 0. {
                    break;
                }
            }
            free.total()
        };
        let count = order.partition_point(|&j| residual(j) > 0.);
        let pivot = order[count - 1];
        let spare = residual(pivot);
        let offset = if root {
            let first = order[..count]
                .iter()
                .map(|&i| scores[i].difference(&scores[pivot]).total())
                .sum::<f64>();
            spare / (first + (first * first + spare * count as f64).sqrt())
        } else {
            spare / count as f64
        };
        let start = out.len();
        out.resize(start + p.len(), 0.);
        for &i in &order[..count] {
            let v = scores[i].difference(&scores[pivot]).total() + offset;
            let density = if root { v * v } else { v };
            out[start + i] = (density / mass.total()) as f32;
        }
    }
}

impl Tensor {
    /// Projected CPU update of probability rows with 2..=64 entries. The
    /// derivative is with respect to probabilities, not softmax logits.
    /// No state is mutated. Rows supported on gradient minimizers are
    /// preserved bit for bit. Other rows are renormalized after projection.
    pub fn choice_mirror_step(
        &self,
        gradient: &Self,
        rate: f32,
        geometry: ChoiceMirrorGeometry,
    ) -> PureResult<Self> {
        if self.shape() != gradient.shape() {
            return Err(TensorError::ShapeMismatch {
                left: self.shape(),
                right: gradient.shape(),
            });
        }
        if !rate.is_finite() || rate <= 0. {
            return Err(TensorError::NonPositiveLearningRate { rate });
        }
        let (rows, width) = self.shape();
        if rows == 0 || !(2..=64).contains(&width) {
            return Err(TensorError::InvalidValue {
                label: "choice mirror step needs 2..=64 probabilities per row",
            });
        }
        let p = self.to_layout(Layout::RowMajor)?;
        let g = gradient.to_layout(Layout::RowMajor)?;
        if let Some(&v) = g.data().iter().find(|x| !x.is_finite()) {
            return Err(TensorError::NonFiniteValue {
                label: "choice mirror gradient",
                value: v,
            });
        }
        let mut out = Vec::with_capacity(self.len());
        for (row, grad) in p
            .data()
            .chunks_exact(width)
            .zip(g.data().chunks_exact(width))
        {
            if Sum::probability_mass(row).is_none() {
                return Err(TensorError::InvalidValue {
                    label: "choice mirror step requires probability rows with unit mass",
                });
            }
            geometry.project(row, grad, f64::from(rate), &mut out);
        }
        Self::from_vec(rows, width, out)
    }
}

#[cfg(test)]
mod tests;
