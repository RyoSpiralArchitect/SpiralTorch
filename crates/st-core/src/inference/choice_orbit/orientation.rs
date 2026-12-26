// SPDX-License-Identifier: AGPL-3.0-or-later

use super::{
    average, decide, project, variance, ChoiceInput, ChoiceOrbit, ChoiceOrbitError, MAX_ORBIT_SIZE,
};
use serde::Serialize;

/// Compare rotations of the ring of canonical IDs with rotations of its mirror.
/// A stable decision can still be wrong. For n > 3 this is not all permutations.
#[derive(Debug, Serialize)]
pub struct OrientationContrast {
    pub forward_selected: Option<usize>,
    pub reverse_selected: Option<usize>,
    /// The pooled winner only when both separate non-tied decisions agree with it.
    pub stable_selected: Option<usize>,
    /// Mean within-orientation dispersion. Together with between, sums to D.
    pub within: f64,
    /// Squared distance between unprojected group means divided by four.
    pub between: f64,
}

impl ChoiceOrbit {
    /// All n left rotations, then all n left rotations of [0, n-1, ..., 1].
    pub fn dihedral(size: usize) -> Result<Self, ChoiceOrbitError> {
        if !(3..=MAX_ORBIT_SIZE / 2).contains(&size) {
            return Err(ChoiceOrbitError::DihedralSize);
        }
        let mut orders = Self::cyclic(size)?.orders;
        for shift in 0..size {
            orders.push((0..size).map(|j| (2 * size - shift - j) % size).collect());
        }
        Self::new(orders)
    }

    pub(super) fn orientation_contrast(
        &self,
        rows: &[Vec<f64>],
        input: ChoiceInput,
        roots: &[Vec<f64>],
        offsets: &[Vec<f64>],
        pooled: Option<usize>,
    ) -> Option<OrientationContrast> {
        let n = self.orders[0].len();
        if n < 3 || roots.len() != 2 * n || !self.balanced {
            return None;
        }
        // Infer membership from the permutations, not the order of the rows.
        // Each (orientation, first ID) must occur exactly once.
        let mut seen = [[false; MAX_ORBIT_SIZE]; 2];
        let mut groups = [Vec::with_capacity(n), Vec::with_capacity(n)];
        for (view, order) in self.orders.iter().enumerate() {
            let start = order[0];
            let direction = (n + order[1] - start) % n;
            if direction != 1 && direction != n - 1 {
                return None;
            }
            let group = usize::from(direction != 1);
            if seen[group][start]
                || order
                    .iter()
                    .enumerate()
                    .any(|(i, &id)| id != (start + i * direction) % n)
            {
                return None;
            }
            seen[group][start] = true;
            groups[group].push(view);
        }
        let [(a, forward, d1), (b, reverse, d2)] = groups.map(|group| {
            // Keep a common origin for between-group comparisons, but not
            // for within-group variance: a distant opposite orientation
            // could otherwise hide a small spread in this group.
            let subgroup = Self {
                orders: group.iter().map(|&v| self.orders[v].clone()).collect(),
                balanced: true,
            };
            let inputs: Vec<_> = group.iter().map(|&v| rows[v].clone()).collect();
            let values: Vec<_> = group.iter().map(|&v| roots[v].clone()).collect();
            let residuals: Vec<_> = group.iter().map(|&v| offsets[v].clone()).collect();
            let mean = average(&values, |x| x);
            let local = subgroup.offsets(&inputs, input, &values, &mean);
            let winner = decide(&project(&mean).0).0;
            (average(&residuals, |x| x), winner, variance(&local, 1.))
        });
        let between = a.iter().zip(b).map(|(x, y)| (x - y).powi(2)).sum::<f64>() / 4.0;
        Some(OrientationContrast {
            forward_selected: forward,
            reverse_selected: reverse,
            stable_selected: pooled.filter(|&i| forward == Some(i) && reverse == Some(i)),
            within: (d1 + d2) * 0.5,
            between,
        })
    }
}
