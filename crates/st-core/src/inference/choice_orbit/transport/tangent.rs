// SPDX-License-Identifier: AGPL-3.0-or-later
//! Antisymmetric edge pullback. Each pair contributes opposite signs to
//! the two logit coordinates. Do not mix weights before projecting.

use super::super::{logit_root_product, precision::gap, MAX_ORBIT_SIZE};

pub(super) struct Frame<'a> {
    logits: &'a [f64],
    roots: &'a [f64],
    order: &'a [usize],
    canonical: [f64; MAX_ORBIT_SIZE],
}

impl<'a> Frame<'a> {
    pub(super) fn new(logits: &'a [f64], roots: &'a [f64], order: &'a [usize]) -> Self {
        let mut canonical = [0.; MAX_ORBIT_SIZE];
        for (&value, &id) in logits.iter().zip(order) {
            canonical[id] = value;
        }
        Self {
            logits,
            roots,
            order,
            canonical,
        }
    }

    fn product(&self, id: usize, scale: f64) -> f64 {
        logit_root_product(self.roots, self.order, self.logits, id, scale)
    }

    pub(super) fn accumulate(
        &self,
        other: &Self,
        weights: &[f64],
        deltas: &[f64],
        left: bool,
        out: &mut [Vec<f64>],
    ) {
        let x = self.roots;
        let y = other.roots;
        for i in 0..x.len() {
            for j in i + 1..x.len() {
                // x_i x_j [x_j w_i (x_i-y_i) - x_i w_j (x_j-y_j)].
                // The shared part is proportional to x_i y_j - x_j y_i;
                // no large radial term is ever formed.
                let mut emit = |v| {
                    if v != 0. {
                        let contribution = self.product(i, self.product(j, v));
                        out[i].push(contribution);
                        out[j].push(-contribution);
                    }
                };
                let common = weights[i].min(weights[j]);
                if common > 0. {
                    let a = x[i] * y[j];
                    let b = x[j] * y[i];
                    if a.min(b) > f64::MIN_POSITIVE && (a - b).abs() < 0.125 * a.max(b) {
                        let d = 0.5
                            * gap(
                                self.canonical[i],
                                self.canonical[j],
                                other.canonical[i],
                                other.canonical[j],
                            );
                        emit(if d > 0. {
                            -common * a * (-d).exp_m1()
                        } else {
                            common * b * d.exp_m1()
                        });
                    } else {
                        emit(x[i] * other.product(j, common));
                        emit(-x[j] * other.product(i, common));
                    }
                }
                let sign = if left { 1. } else { -1. };
                if weights[i] > common {
                    emit(x[j] * (sign * (weights[i] - common) * deltas[i]));
                }
                if weights[j] > common {
                    emit(-x[i] * (sign * (weights[j] - common) * deltas[j]));
                }
            }
        }
    }
}
