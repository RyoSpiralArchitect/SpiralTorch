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
    paired_difference((x, a), (y, b), left, right, None)
}

// As above, but allow a = root(x) * exp((i-p)/2). Keep i and p
// separate: adding them to x first may round away the perturbation.
fn paired_difference(
    (x, a): (f64, f64),
    (y, b): (f64, f64),
    left: &[(f64, f64)],
    right: &[(f64, f64)],
    shift: Option<(f64, f64)>,
) -> f64 {
    // Collect neighboring ranks against the same reference. For close
    // logits, exp(d)-1 rounds to d; opposite perturbations then lose the
    // entire change of the partition function. Keep the linear and
    // nonlinear terms separate until the whole cluster has been summed.
    let mut groups = Vec::new();
    let mut terms = Vec::new();
    let mut anchor: Option<(f64, f64)> = None;
    for (&(u, l), &(v, r)) in left.iter().zip(right) {
        let d = if let Some((i, p)) = shift {
            let terms = [x, -u, -y, v, i, -p];
            if terms.iter().any(|a| a.abs() >= f64::MAX / 8.) {
                8. * sum(terms.map(|a| 0.125 * a))
            } else {
                sum(terms)
            }
        } else {
            gap(x, u, y, v)
        };
        if d == 0. {
            continue;
        }
        if d.abs() <= 0.01 {
            if anchor.is_none_or(|(z, _)| (u - z).abs() > 0.01) {
                if let Some((_, scale)) = anchor {
                    groups.push(scale * sum(terms.drain(..)));
                }
                anchor = Some((u, (b / (a + b)) * b * l * l));
            }
            let shift = u - anchor.unwrap().0;
            // exp(shift) expm1(d), with the first-order term isolated.
            let rest = if d.abs() < 1e-3 {
                d * d * (0.5 + d * (1. / 6. + d * (1. / 24. + d * (1. / 120. + d / 720.))))
            } else {
                d.exp_m1() - d
            };
            terms.extend([d, rest, shift.exp_m1() * d.exp_m1()]);
            continue;
        }
        groups.push(if d > 0. {
            -(-d).exp_m1() * (a / (a + b)) * a * r * r
        } else {
            d.exp_m1() * (b / (a + b)) * b * l * l
        });
    }
    if let Some((_, scale)) = anchor {
        groups.push(scale * sum(terms));
    }
    sum(groups)
}

// Cancellation between *different* views can be as sharp as a tie
// inside one view. In that case subtract matched ranks before rounding
// root values. The permutation is legal because each column is summed.
struct Opposites<'a> {
    roots: &'a [Vec<f64>],
    logits: &'a [Vec<f64>],
    profiles: std::cell::OnceCell<Vec<Vec<(f64, f64)>>>,
}

impl Opposites<'_> {
    fn tangent(&self, v: usize, p: usize, i: usize, ratio: f64) -> f64 {
        let rank = |id: usize| {
            let mut rows: Vec<_> = (0..self.roots.len()).filter(|&j| j != v).collect();
            rows.sort_unstable_by(|&s, &t| self.roots[t][id].total_cmp(&self.roots[s][id]));
            rows
        };
        let r = self.roots;
        let z = self.logits;
        let profiles = self.profiles.get_or_init(|| {
            z.iter()
                .zip(r)
                .map(|(row, root)| {
                    let mut ordered: Vec<_> =
                        row.iter().copied().zip(root.iter().copied()).collect();
                    ordered.sort_unstable_by(|a, b| b.0.total_cmp(&a.0));
                    ordered
                })
                .collect()
        });
        sum(rank(p).into_iter().zip(rank(i)).flat_map(|(s, t)| {
            let a = r[s][p] * ratio;
            let b = r[t][i];
            if a == 0. || b == 0. || (a - b).abs() >= 0.125 * a.max(b) {
                return [a, -b, r[s][p].mul_add(ratio, -a)];
            }
            let difference = paired_difference(
                (z[s][p], a),
                (z[t][i], b),
                &profiles[s],
                &profiles[t],
                Some((z[v][i], z[v][p])),
            );
            [difference, 0., 0.]
        }))
    }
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
        let opposites = Opposites {
            roots,
            logits: &canonical,
            profiles: std::cell::OnceCell::new(),
        };
        self.root_pullback(rows, roots, |v, i, xi| {
            let p = peaks[v];
            if i == p || scale == 0. {
                return 0.;
            }
            let ratio = xi / roots[v][p];
            let z = &canonical[v];
            // Modulo the radial direction, x_i - y_i becomes
            // y_p * x_i/x_p - y_i. Recover near ties from log ratios.
            let mut largest = 0f64;
            let mut tangent = sum(roots.iter().zip(&canonical).flat_map(|(y, other)| {
                let a = y[p] * ratio;
                let b = y[i];
                if a == 0. || b == 0. || (a - b).abs() >= 0.125 * a.max(b) {
                    largest = largest.max((a - b).abs());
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
            if ratio > 0. && tangent.abs() < largest * 1e-6 {
                tangent = opposites.tangent(v, p, i, ratio);
            }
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
