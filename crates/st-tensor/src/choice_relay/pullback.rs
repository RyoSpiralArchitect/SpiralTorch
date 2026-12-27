// SPDX-License-Identifier: AGPL-3.0-or-later
use super::{gradient, invalid, Relay, CHOICE_RELAY_ORDERS};
use crate::{choice_sum::Sum, Layout, PureResult, Tensor, TensorError};

pub(crate) struct Gradients {
    pub keys: Option<KeyGradients>,
    pub routes: Option<Vec<Sum>>,
}

pub(crate) struct KeyGradients {
    pub cells: Vec<Sum>,
}

impl KeyGradients {
    pub(crate) fn tensor(&self) -> PureResult<Tensor> {
        gradient(3, self.cells.len() / 3, &self.cells)
    }
}

fn quotient(dn: &Sum, z: &Sum, dz: &Sum, num: &Sum) -> Sum {
    let mut x = dn.product(z);
    x.add_scaled(&dz.product(num), -1.);
    x
}

impl Relay {
    pub(super) fn backward(
        &self,
        seed: &Tensor,
        keys: bool,
        routes: bool,
    ) -> PureResult<Gradients> {
        let n = self.n;
        if seed.shape() != (n, n) {
            return Err(TensorError::ShapeMismatch {
                left: seed.shape(),
                right: (n, n),
            });
        }
        if seed.data().iter().any(|v| !v.is_finite()) {
            return Err(invalid("non-finite choice relay seed"));
        }
        let seed = seed.to_layout(Layout::RowMajor)?;
        let entry = |row: usize, col: usize| f64::from(seed.data()[row * n + col]);

        // N / (Z A) is the seeded expectation minus the identity payoff.
        // Z = sum of injective triple masses, A = sum of route weights.
        // Use the raw (dyadic) f32 values until the final division. In
        // particular, N'Z - NZ' can be tiny even when Z' is near one.
        let mut dz = vec![Sum::default(); 3 * n];
        let mut dn = vec![Sum::default(); 3 * n];
        let mut per_route: [Sum; 6] = std::array::from_fn(|_| Sum::default());
        let mut mass = Sum::default();
        let mut effect = Sum::default();
        let mut delta = Sum::default();
        let mut z = Sum::default();
        self.visit(|slots, cofactors, weight| {
            if weight == 0. && (!keys || cofactors == [0.; 3]) {
                return;
            }
            mass.clear();
            mass.add_product(cofactors[0], self.key[slots[0]]);
            z.add_scaled(&mass, 1.);
            effect.clear();
            for (p, order) in CHOICE_RELAY_ORDERS.iter().enumerate().skip(1) {
                if (!routes || weight == 0.) && self.raw[p] == 0. {
                    continue;
                }
                delta.clear();
                for (i, &j) in order.iter().enumerate() {
                    if i != j {
                        delta.add(entry(slots[j], slots[i]));
                        delta.add(-entry(slots[i], slots[i]));
                    }
                }
                if weight != 0. {
                    per_route[p].add_product_sum(&delta, &mass);
                }
                if keys {
                    effect.add_scaled(&delta, self.raw[p]);
                }
            }
            if keys {
                for i in 0..3 {
                    let j = i * n + slots[i];
                    dz[j].add(cofactors[i]);
                    dn[j].add_scaled(&effect, cofactors[i]);
                }
            }
        });
        let mut a = Sum::default();
        let mut num = Sum::default();
        for (i, &w) in self.raw.iter().enumerate() {
            a.add(w);
            num.add_scaled(&per_route[i], w);
        }

        let mut result = Gradients {
            keys: None,
            routes: None,
        };
        if routes {
            let mut center = Sum::default();
            center.add_scaled(&num, -1.);
            let scale = a.product(&a).product(&z);
            result.routes = Some(
                per_route
                    .iter()
                    .map(|d| {
                        let mut x = d.product(&a);
                        x.add_scaled(&center, 1.);
                        x.divided_by(&scale)
                    })
                    .collect(),
            );
        }
        if keys {
            // Divide before applying another Jacobian: the raw numerator
            // already contains up to seven full-range f32 factors.
            let scale = z.product(&z).product(&a);
            let cells = dn
                .iter()
                .zip(&dz)
                .map(|(d, dz)| quotient(d, &z, dz, &num).divided_by(&scale))
                .collect::<Vec<_>>();
            result.keys = Some(KeyGradients { cells });
        }
        Ok(result)
    }
}
