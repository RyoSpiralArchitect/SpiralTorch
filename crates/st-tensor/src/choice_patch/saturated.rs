// SPDX-License-Identifier: AGPL-3.0-or-later
//! Resolve a saturated shared-route tie in one pass. Unequal scores,
//! ordinary gaps or opposing evidence defer to the full pullback.

use super::{ChoicePatch, ChoicePatchGeometry, PureResult, Tensor};
use crate::choice_sum::Sum;

impl ChoicePatch {
    pub(super) fn certify_saturated_routes(
        &self,
        state: &Tensor,
        routes: &Tensor,
        seed: &Tensor,
        dst: &mut [Sum],
    ) -> PureResult<bool> {
        if !matches!(self.geometry, ChoicePatchGeometry::Probability)
            || routes.data().iter().any(|&v| v != routes.data()[0])
        {
            return Ok(false);
        }
        let k = dst.len();
        let mut selected = vec![vec![Sum::default(); k]; k];
        let mut prior = Sum::default();
        let mut directions = vec![0i8; k];
        let mut eligible = true;
        self.visit(state, routes, |pos, _, x, _, row| {
            if !eligible || row.is_none() {
                return Ok(());
            }
            for j in 0..x.len() {
                let g = f64::from(seed.data()[pos + j]);
                if g == 0. {
                    continue;
                }
                let top = self
                    .sources
                    .iter()
                    .map(|src| x[src[j]])
                    .fold(f32::NEG_INFINITY, f32::max);
                let mut m = 0;
                for src in &self.sources {
                    let v = x[src[j]];
                    if v == top {
                        m += 1;
                    } else if f64::from(top) - f64::from(v) < 580. {
                        eligible = false;
                        return Ok(());
                    }
                }
                if m == k {
                    continue;
                }
                prior.add(g);
                for (a, src) in self.sources.iter().enumerate() {
                    let hit = x[src[j]] == top;
                    if hit {
                        selected[m][a].add(g);
                    }
                    // Each tied winner has strictly less than 1/m, and
                    // each loser strictly more than zero responsibility.
                    let sign = if hit == (g > 0.) { -1 } else { 1 };
                    if directions[a] == -sign {
                        eligible = false;
                        return Ok(());
                    }
                    directions[a] = sign;
                }
            }
            Ok(())
        })?;
        if !eligible {
            return Ok(false);
        }
        // All denominators are counts, not one exponential per row.
        // Even 2^64 seeds of magnitude 2^128 and 64 routes give an
        // absolute tail below 2^64 * 2^128 * 64 * exp(-579) < 2^-600.
        // The extra unit more than covers rounding in the gap check.
        let prior = prior.divided_by(&Sum::from(k as f64));
        let mut certified = Vec::with_capacity(k);
        for (a, sign) in directions.into_iter().enumerate() {
            let mut value = Sum::default();
            value.add_scaled(&prior, -1.);
            for (m, bucket) in selected.iter().enumerate().skip(1) {
                if bucket[a].total() != 0. {
                    value.add_scaled(&bucket[a].divided_by(&Sum::from(m as f64)), 1.);
                }
            }
            value.enclose_tiny_correction(sign);
            if value.rounded_f32().is_nan() {
                return Ok(false);
            }
            certified.push(value);
        }
        dst.swap_with_slice(&mut certified);
        Ok(true)
    }
}
