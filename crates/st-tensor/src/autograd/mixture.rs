// SPDX-License-Identifier: AGPL-3.0-or-later

//! Convex mixtures of fixed histograms. Keep the integer counts through
//! the contraction, including when a marginal is independent of the route.

use super::{AutogradOperation, AutogradTensor};
use crate::{choice_sum::Sum, Layout, PureResult, Tensor, TensorError};
use std::sync::Arc;

pub(super) struct Counts {
    rows: Vec<Vec<u128>>,
    total: u128,
}

fn invalid(label: &'static str) -> TensorError {
    TensorError::InvalidValue { label }
}

// Each integer limb, and the power-of-two shift on the f32 multiplier,
// fits exactly in f64. Avoid losing a unit at a nearly coincident cut.
fn add_term(out: &mut Sum, mut n: u128, mut v: f64) {
    if n <= 1 << 53 {
        out.add_product(n as f64, v);
        return;
    }
    while n != 0 {
        out.add_product(f64::from(n as u32), v);
        n >>= 32;
        v *= 4294967296.;
    }
}

// A law can have more than 2^53 ballots. Only use the rounded quotient
// to locate a boundary. The exact cross-product decides which side wins.
fn rounded_ratio(n: &Sum, d: &Sum) -> f32 {
    Sum::from(n.total() / d.total()).round_with(|mid| {
        let mut residue = n.clone();
        residue.add_scaled(d, -mid);
        residue.total().partial_cmp(&0.)
    })
}

impl Counts {
    fn mass(&self) -> Sum {
        let mut count = Sum::default();
        add_term(&mut count, self.total, 1.);
        count
    }

    fn new(rows: &[Vec<u128>], width: usize) -> PureResult<Self> {
        if rows.len() != width
            || !(1..=64).contains(&width)
            || rows[0].is_empty()
            || rows[0].len() > 4096 / width
        {
            return Err(invalid(
                "choice mixture requires one histogram per order and at most 4096 cells",
            ));
        }
        let mut total = 0;
        for row in rows {
            let mass = row
                .iter()
                .try_fold(0_u128, |acc, &x| acc.checked_add(x))
                .ok_or(invalid("choice mixture count overflow"))?;
            if row.len() != rows[0].len() || mass == 0 || (total != 0 && total != mass) {
                return Err(invalid(
                    "choice mixture needs aligned histograms of equal positive mass",
                ));
            }
            total = mass;
        }
        Ok(Self {
            rows: rows.to_vec(),
            total,
        })
    }

    fn forward(&self, input: &Tensor) -> PureResult<Tensor> {
        let input = input.to_layout(Layout::RowMajor)?;
        let (n, d) = input.shape();
        let k = self.rows[0].len();
        let size = n
            .checked_mul(k)
            .ok_or(invalid("choice mixture output size overflow"))?;
        let mut out = Vec::with_capacity(size);
        let mut numerator = Sum::default();
        let count = self.mass();
        for row in input.data().chunks_exact(d) {
            let mass = Sum::probability_mass(row).ok_or(invalid(
                "choice mixture requires unit mass probability rows",
            ))?;
            let scale = count.product(&mass);
            for j in 0..k {
                numerator.clear();
                for (&w, counts) in row.iter().zip(&self.rows) {
                    add_term(&mut numerator, counts[j], f64::from(w));
                }
                out.push(rounded_ratio(&numerator, &scale));
            }
        }
        Tensor::from_vec(n, k, out)
    }

    pub(super) fn backward(&self, input: &Tensor, seed: &Tensor) -> PureResult<Tensor> {
        let x = input.to_layout(Layout::RowMajor)?;
        let y = seed.to_layout(Layout::RowMajor)?;
        let (n, d) = x.shape();
        let mut out = Vec::with_capacity(x.len());
        // For each law's payoff b_i, dL/dw_i =
        // (b_i sum(w) - sum(w b)) / (total * sum(w)^2).
        let mut scores = vec![Sum::default(); d];
        let count = self.mass();
        for (row, g) in x
            .data()
            .chunks_exact(d)
            .zip(y.data().chunks_exact(self.rows[0].len()))
        {
            let mut mass = Sum::default();
            let mut expected = Sum::default();
            for ((payoff, counts), &w) in scores.iter_mut().zip(&self.rows).zip(row) {
                payoff.clear();
                for (&c, &v) in counts.iter().zip(g) {
                    add_term(payoff, c, f64::from(v));
                }
                mass.add(f64::from(w));
                expected.add_scaled(payoff, f64::from(w));
            }
            let scale = count.product(&mass).product(&mass);
            for payoff in &scores {
                let num = payoff.product(&mass).difference(&expected);
                let value = rounded_ratio(&num, &scale);
                if !value.is_finite() {
                    return Err(TensorError::NonFiniteValue {
                        label: "choice mixture gradient",
                        value,
                    });
                }
                out.push(value);
            }
        }
        Tensor::from_vec(n, d, out)
    }
}

impl AutogradTensor {
    /// Mix equal-total, non-trainable count histograms. Each input row
    /// contains one probability per histogram (1..=64). Account for the
    /// actual row sum in forward and backward; reject unnormalized scores.
    pub fn choice_count_mixture(&self, counts: &[Vec<u128>]) -> PureResult<Self> {
        if self.shape().0 == 0 {
            return Err(TensorError::EmptyInput("choice mixture"));
        }
        let basis = Arc::new(Counts::new(counts, self.shape().1)?);
        Self::from_operation(
            basis.forward(self.value())?,
            AutogradOperation::ChoiceCountMixture {
                input: self.clone(),
                basis,
            },
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn layout_gate_exact_integer_denominator_at_overflow() {
        let n = (1u128 << 53) + 3;
        let counts = Counts::new(&[vec![n - 1, 1, 0], vec![0, 0, n]], 2).unwrap();
        let input = Tensor::from_vec(1, 2, vec![1., 0.]).unwrap();
        let seed =
            Tensor::from_vec(1, 3, vec![-2f32.powi(103), -2f32.powi(104), f32::MAX]).unwrap();
        let outcome = counts.backward(&input, &seed);
        assert!(
            matches!(outcome,Err(TensorError::NonFiniteValue{value,..}) if value.is_infinite()),
            "{outcome:?}"
        );
    }
    #[test]
    fn a_single_fixed_history_has_no_weight_derivative() {
        let w = AutogradTensor::variable(Tensor::from_vec(1, 1, vec![1.]).unwrap()).unwrap();
        let y = w.choice_count_mixture(&[vec![1, 3]]).unwrap();
        assert_eq!(y.value().data(), &[0.25, 0.75]);
        y.backward_with_grad(&Tensor::from_vec(1, 2, vec![2., 7.]).unwrap())
            .unwrap();
        assert_eq!(w.grad().unwrap().data(), &[0.]);
    }

    #[test]
    fn one_vote_in_a_large_population_still_distinguishes_payoffs() {
        let n = 1u128 << 85;
        let x = AutogradTensor::variable(Tensor::from_vec(1, 2, vec![0.5, 0.5]).unwrap()).unwrap();
        let y = x
            .choice_count_mixture(&[vec![n + 1, n - 1], vec![n, n]])
            .unwrap();
        y.backward_with_grad(&Tensor::from_vec(1, 2, vec![2.0_f32.powi(87), 0.]).unwrap())
            .unwrap();
        assert_eq!(x.grad().unwrap().data(), &[1., -1.]);
        assert!(x.choice_count_mixture(&[vec![1, 0], vec![1, 1]]).is_err());
        assert!(x
            .choice_count_mixture(&[vec![u128::MAX, 1], vec![1, 1]])
            .is_err());
    }
}
