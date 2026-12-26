// SPDX-License-Identifier: AGPL-3.0-or-later

use super::{ChoiceInput, ChoiceOrbit};

// Keep the low part when the running sum changes scale.
pub(super) fn sum(values: impl IntoIterator<Item = f64>) -> f64 {
    let mut total = 0f64;
    let mut low = 0.;
    for x in values {
        let next = total + x;
        low += if total.abs() >= x.abs() {
            (total - next) + x
        } else {
            (x - next) + total
        };
        total = next;
    }
    total + low
}

pub(super) fn ranked_roots(z: &[f64], root: &[f64], order: &[usize]) -> Vec<(f64, f64)> {
    let mut ranked = z
        .iter()
        .zip(order)
        .map(|(&x, &i)| (x, root[i]))
        .collect::<Vec<_>>();
    ranked.sort_unstable_by(|a, b| b.0.total_cmp(&a.0));
    ranked
}

// (x-u)-(y-v). A gap such as (1-0)-(1-1e-17) must not disappear
// before the two differences are compared. Scale only to avoid overflow.
fn gap(x: f64, u: f64, y: f64, v: f64) -> f64 {
    if x == y {
        return v - u;
    }
    if u == v {
        return x - y;
    }
    let terms = [x, -u, -y, v];
    if terms.iter().any(|a| a.abs() >= f64::MAX / 4.) {
        4. * sum(terms.map(|a| 0.25 * a))
    } else {
        sum(terms)
    }
}

// a-b = sum_j ((a*r_j)^2 - (b*l_j)^2)/(a+b) for any pairing of two
// unit vectors l,r. Pair by rank to cancel unchanged tails. The ratio of
// each pair of squares is exp((x-u)-(y-v)); exponentiate only negative gaps.
pub(super) fn close_root_difference(
    (x, a): (f64, f64),
    (y, b): (f64, f64),
    left: &[(f64, f64)],
    right: &[(f64, f64)],
) -> f64 {
    sum(left.iter().zip(right).map(|(&(u, l), &(v, r))| {
        let d = gap(x, u, y, v);
        if d > 0. {
            -(-d).exp_m1() * (a / (a + b)) * a * r * r
        } else {
            d.exp_m1() * (b / (a + b)) * b * l * l
        }
    }))
}

impl ChoiceOrbit {
    /// Root residuals shared by inference, consistency and supervised loss.
    /// Use a common origin for near-coincident coordinates: their accurately
    /// computed differences can be representable even when the roots tie.
    pub(super) fn offsets(
        &self,
        rows: &[Vec<f64>],
        input: ChoiceInput,
        roots: &[Vec<f64>],
        mean: &[f64],
    ) -> Vec<Vec<f64>> {
        let mut offsets: Vec<Vec<_>> = roots
            .iter()
            .map(|r| r.iter().zip(mean).map(|(x, m)| x - m).collect())
            .collect();
        if input != ChoiceInput::Logits {
            return offsets;
        }
        let mut ranked = None;
        for (slot, &id) in self.orders[0].iter().enumerate() {
            let b = roots[0][id];
            if b == 0. || !roots.iter().all(|r| (r[id] - b).abs() < 1e-6 * b) {
                continue;
            }
            let pairs = ranked.get_or_insert_with(|| {
                rows.iter()
                    .zip(roots)
                    .zip(&self.orders)
                    .map(|((row, root), order)| ranked_roots(row, root, order))
                    .collect::<Vec<_>>()
            });
            offsets[0][id] = 0.;
            for v in 1..roots.len() {
                let i = self.orders[v].iter().position(|&x| x == id).unwrap();
                offsets[v][id] = close_root_difference(
                    (rows[v][i], roots[v][id]),
                    (rows[0][slot], b),
                    &pairs[v],
                    &pairs[0],
                );
            }
            let center = sum(offsets.iter().map(|r| r[id])) / offsets.len() as f64;
            for row in &mut offsets {
                row[id] -= center;
            }
        }
        offsets
    }
}

pub(super) fn variance(offsets: &[Vec<f64>], scale: f64) -> f64 {
    sum(offsets.iter().flatten().map(|x| scale * x * x)) / offsets.len() as f64
}
