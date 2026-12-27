// SPDX-License-Identifier: AGPL-3.0-or-later

//! Compactly supported routing. A zero route is absent, not a small update.

use crate::{choice_sum::Sum, Layout, PureResult, Tensor, TensorError};

fn rows(input: &Tensor, label: &'static str) -> PureResult<Tensor> {
    if input.data().is_empty() {
        return Err(TensorError::EmptyInput(label));
    }
    if let Some(&value) = input.data().iter().find(|x| !x.is_finite()) {
        return Err(TensorError::NonFiniteValue { label, value });
    }
    input.to_layout(Layout::RowMajor)
}

// Is the threshold below this candidate? Squaring an already rounded
// difference can disconnect a live edge. Each separate half-f32 product
// is exact in f64. The expansion keeps the sign even at a support change.
fn surplus(sorted: &[f64], pivot: f64) -> f64 {
    let mut left = Sum::from(1.);
    for &v in sorted {
        if v <= pivot {
            break;
        }
        if v - pivot > 1. {
            return -1.;
        }
        left.add(-v * v);
        left.add(2. * v * pivot);
        left.add(-pivot * pivot);
    }
    left.total()
}

// Find tau with sum(max(x_i / 2 - tau, 0)^2) = 1. Solve for the
// *smallest positive root* relative to its own score so that 2 and
// 2^-60 can both retain support. Never form tau in global coordinates.
pub(crate) fn roots(row: &[f32], work: &mut Vec<f64>) -> (f64, f64) {
    let half = |&v: &f32| f64::from(v) * 0.5;
    work.clear();
    let max = row.iter().map(half).fold(f64::NEG_INFINITY, f64::max);
    work.extend(row.iter().map(half).filter(|v| max - *v <= 1.));
    work.sort_unstable_by(|a, b| b.total_cmp(a));
    let count = work.partition_point(|&v| surplus(work, v) > 0.);
    let pivot = work[count - 1];
    let spare = surplus(work, pivot);
    let first = work[..count].iter().map(|&x| x - pivot).sum::<f64>();
    let least = spare / (first + (first * first + spare * count as f64).sqrt());
    work.clear();
    work.extend(
        row.iter()
            .map(half)
            .map(|v| if v >= pivot { (v - pivot) + least } else { 0. }),
    );
    (pivot, least)
}

impl Tensor {
    /// Row-wise 1.5-entmax on finite logits. The entries are nonnegative,
    /// sum to one up to f32 rounding, and can be exactly zero. A unique
    /// winner ahead by at least 2 receives all mass and zero derivative.
    pub fn row_entmax15(&self) -> PureResult<Self> {
        let input = rows(self, "row entmax logits")?;
        let (n, d) = input.shape();
        let mut work = Vec::with_capacity(d);
        let mut out = Vec::with_capacity(input.len());
        for row in input.data().chunks_exact(d) {
            roots(row, &mut work);
            out.extend(work.iter().map(|r| (r * r) as f32));
        }
        Self::from_vec(n, d, out)
    }

    /// Pull back a cotangent on probabilities to this tensor's logits.
    /// Use the same f64 support as the forward pass, not its rounded output.
    pub fn row_entmax15_backward(&self, seed: &Self) -> PureResult<Self> {
        if self.shape() != seed.shape() {
            return Err(TensorError::ShapeMismatch {
                left: seed.shape(),
                right: self.shape(),
            });
        }
        let input = rows(self, "row entmax logits")?;
        let seed = rows(seed, "row entmax seed")?;
        let (n, d) = input.shape();
        let mut work = Vec::with_capacity(d);
        let mut out = Vec::with_capacity(input.len());
        for (row, g) in input
            .data()
            .chunks_exact(d)
            .zip(seed.data().chunks_exact(d))
        {
            let (pivot, least) = roots(row, &mut work);
            let mut total = Sum::default();
            let mut weighted = Sum::default();
            // All active roots share the same offset. Keep it separate
            // so that a balanced upstream signal cancels it exactly.
            for ((&r, &score), &v) in work.iter().zip(row).zip(g) {
                if r > 0. {
                    for term in [f64::from(score) * 0.5, -pivot, least] {
                        total.add(term);
                        weighted.add_product(term, f64::from(v));
                    }
                }
            }
            let norm = total.total();
            let mut delta = Sum::default();
            for (&r, &v) in work.iter().zip(g) {
                if r == 0. {
                    out.push(0.);
                    continue;
                }
                delta.clear();
                delta.add_scaled(&total, f64::from(v));
                delta.add_scaled(&weighted, -1.);
                let value = (r * (delta.total() / norm)) as f32;
                if !value.is_finite() {
                    return Err(TensorError::NonFiniteValue {
                        label: "row entmax gradient",
                        value,
                    });
                }
                out.push(value);
            }
        }
        Self::from_vec(n, d, out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::AutogradTensor;

    fn row(x: &[f32]) -> Tensor {
        Tensor::from_vec(1, x.len(), x.to_vec()).unwrap()
    }

    #[test]
    fn support_includes_ties_but_not_the_threshold() {
        let x = Tensor::from_vec(
            3,
            4,
            vec![
                2.,
                0.,
                -1.,
                -2.,
                f32::MAX,
                f32::MAX,
                -f32::MAX,
                0.,
                0.,
                0.,
                0.,
                0.,
            ],
        )
        .unwrap();
        let y = x.row_entmax15().unwrap();
        assert_eq!(
            y.data(),
            &[1., 0., 0., 0., 0.5, 0.5, 0., 0., 0.25, 0.25, 0.25, 0.25]
        );
        let z = row(&[0., 0., 0., 0., -1.]);
        assert_eq!(
            z.row_entmax15().unwrap().data(),
            &[0.25, 0.25, 0.25, 0.25, 0.]
        );
        let dy = z
            .row_entmax15_backward(&row(&[0., 0., 0., 0., -f32::MAX]))
            .unwrap();
        assert_eq!(dy.data(), &[0.; 5]);
        assert_eq!(dy.data()[4].to_bits(), 0);
        assert!(z.row_entmax15_backward(&row(&[1.; 4])).is_err());
        let d = x
            .row_entmax15_backward(&Tensor::from_vec(3, 4, vec![f32::MAX; 12]).unwrap())
            .unwrap();
        assert_eq!(d.data(), &[0.; 12]);
    }

    // Independent scalar bisection; this does not use a sorted active set.
    fn reference(x: &[f64]) -> Vec<f64> {
        let p = |tau: f64| {
            x.iter()
                .map(|&v| (v / 2. - tau).max(0.).powi(2))
                .collect::<Vec<_>>()
        };
        let mut hi = x.iter().copied().fold(f64::NEG_INFINITY, f64::max) / 2.;
        let mut lo = hi - 1.;
        for _ in 0..80 {
            let m = (hi + lo) / 2.;
            if p(m).iter().sum::<f64>() > 1. {
                lo = m;
            } else {
                hi = m;
            }
        }
        p(hi)
    }

    #[test]
    fn autograd_matches_a_separate_scalar_root_solver() {
        for n in [1, 2, 3, 7, 32, 129] {
            let x = (0..n)
                .map(|i| (i as f32 * 0.172).sin() * 1.7)
                .collect::<Vec<_>>();
            let g = (0..n).map(|i| (i as f32 * 0.39).cos()).collect::<Vec<_>>();
            let v = AutogradTensor::variable(row(&x)).unwrap();
            let y = v.row_entmax15().unwrap();
            assert_eq!(y.operation_name(), "row_entmax15");
            y.backward_with_grad(&row(&g)).unwrap();
            let dx = v.grad().unwrap();
            let mut u = x.iter().map(|&v| f64::from(v)).collect::<Vec<_>>();
            let p = reference(&u);
            let dot = |u: &[f64]| {
                reference(u)
                    .iter()
                    .zip(&g)
                    .map(|(&a, &b)| a * f64::from(b))
                    .sum::<f64>()
            };
            for i in 0..n {
                assert!((p[i] - f64::from(y.value().data()[i])).abs() < 4e-8);
                let orig = u[i];
                let h = 1e-6;
                u[i] = orig + h;
                let plus = dot(&u);
                u[i] = orig - h;
                let minus = dot(&u);
                u[i] = orig;
                assert!(((plus - minus) / (2. * h) - f64::from(dx.data()[i])).abs() < 3e-7);
            }
        }
    }

    #[test]
    fn centered_linear_score_terms_cancel_before_root_rounding() {
        let b = 2.0_f32.powi(56);
        let dx = row(&[0., 0.5, 1., 0.5])
            .row_entmax15_backward(&row(&[b, -2. * b, b, 0.]))
            .unwrap();
        assert_eq!(dx.data()[3], 0.);
    }

    #[test]
    fn near_threshold_edges_are_not_invented_or_lost() {
        let s = 2.0_f32.powi(-60);
        let x = row(&[2., s, 0.]);
        let p = x.row_entmax15().unwrap();
        assert_eq!(p.data(), &[1., s * s / 4., 0.]);
        let dx = x.row_entmax15_backward(&row(&[0., 1., 0.])).unwrap();
        assert_eq!(dx.data(), &[-s / 2., s / 2., 0.]);
        let exact = row(&[1.875, 0.5, 0.3125, 0.3125, 0.1875, 0.0625, 0.]);
        assert_eq!(exact.row_entmax15().unwrap().data()[6], 0.);
        let dy = x.row_entmax15_backward(&row(&[1., 0., 0.])).unwrap();
        assert_eq!(dy.data(), &[s / 2., -s / 2., 0.]);
        let big = 2.0_f32.powi(100);
        let dz = row(&[0.; 4])
            .row_entmax15_backward(&row(&[big, 1., -big, 0.]))
            .unwrap();
        assert_eq!(dz.data(), &[big / 2., 0.375, -big / 2., -0.125]);
    }
}
