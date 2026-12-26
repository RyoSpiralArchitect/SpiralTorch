// SPDX-License-Identifier: AGPL-3.0-or-later

use super::{ChoiceInput, ChoiceOrbit};

// Maintain a nonoverlapping expansion. A single compensation value still
// loses the smallest tail when three or more scales cancel in mixed order.
pub(super) fn sum(values: impl IntoIterator<Item = f64>) -> f64 {
    let mut parts: Vec<f64> = Vec::new();
    for mut x in values {
        if x == 0. {
            continue;
        }
        let mut used = 0;
        for i in 0..parts.len() {
            let mut y = parts[i];
            if x.abs() < y.abs() {
                std::mem::swap(&mut x, &mut y);
            }
            let high = x + y;
            let low = y - (high - x);
            if low != 0. {
                parts[used] = low;
                used += 1;
            }
            x = high;
        }
        parts.truncate(used);
        if x != 0. {
            parts.push(x);
        }
    }
    // Equal terms can cancel down to an empty expansion. Return positive
    // zero on every client, including JavaScript's signed-zero comparison.
    let Some(mut high) = parts.pop() else {
        return 0.;
    };
    // Round only once, from the largest nonoverlapping terms downward.
    // At a midpoint the sign of the next smaller part breaks the tie.
    while let Some(next) = parts.pop() {
        let previous = high;
        high += next;
        let error = next - (high - previous);
        if error != 0. {
            if parts
                .last()
                .is_some_and(|tail| tail.is_sign_negative() == error.is_sign_negative())
            {
                let step = 2. * error;
                let neighbor = high + step;
                if neighbor - high == step {
                    high = neighbor;
                }
            }
            break;
        }
    }
    high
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
    // Project before averaging. A distant third view can round a real
    // difference between two almost identical views out of the mean.
    pub(super) fn agreement_pullback(
        &self,
        rows: &[Vec<f64>],
        roots: &[Vec<f64>],
        scale: f64,
    ) -> Vec<Vec<f64>> {
        let canonical: Vec<_> = rows
            .iter()
            .zip(&self.orders)
            .map(|(row, order)| {
                let mut z = vec![0.; order.len()];
                for (&id, &value) in order.iter().zip(row) {
                    z[id] = value;
                }
                z
            })
            .collect();
        let peaks: Vec<_> = roots
            .iter()
            .map(|x| (0..x.len()).max_by(|&a, &b| x[a].total_cmp(&x[b])).unwrap())
            .collect();
        self.root_pullback(rows, roots, |v, i, xi| {
            let p = peaks[v];
            if i == p || scale == 0. {
                return 0.;
            }
            let ratio = xi / roots[v][p];
            let z = &canonical[v];
            // Modulo the radial direction, x_i - y_i becomes
            // y_p * x_i/x_p - y_i. Recover near ties from log ratios.
            let tangent = sum(roots.iter().zip(&canonical).flat_map(|(y, other)| {
                let a = y[p] * ratio;
                let b = y[i];
                if a == 0. || b == 0. || (a - b).abs() >= 0.125 * a.max(b) {
                    // A tiny term lost to a local subtraction can be the
                    // one that cancels a tail elsewhere in the orbit.
                    return [a, -b, y[p].mul_add(ratio, -a)];
                }
                let d = 0.5 * gap(z[i], z[p], other[i], other[p]);
                let difference = if d > 0. {
                    -a * (-d).exp_m1()
                } else {
                    b * d.exp_m1()
                };
                [difference, 0., 0.]
            }));
            scale * tangent / roots.len() as f64
        })
    }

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
        let mut ranked = None;
        for (slot, &id) in self.orders[0].iter().enumerate() {
            let b = roots[0][id];
            if input != ChoiceInput::Logits
                || b == 0.
                || !roots.iter().all(|r| (r[id] - b).abs() < 1e-6 * b)
            {
                // A rounded mean can coincide with a sample. Subtract
                // its residual in the much smaller offset coordinates.
                let center = sum(offsets.iter().map(|r| r[id])) / offsets.len() as f64;
                for row in &mut offsets {
                    row[id] -= center;
                }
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
