// SPDX-License-Identifier: AGPL-3.0-or-later
//! Fit one bounded query projection per head without a coordinate search.
use super::*;

pub(super) fn validate(values: &[f32], width: usize, heads: usize) -> CausalLmResult<()> {
    if values.len() != width {
        return Err("expected one query direction per head".into());
    }
    let mut active = false;
    for row in values.chunks_exact(width / heads) {
        let n2 = row.iter().map(|&x| f64::from(x).powi(2)).sum::<f64>();
        if n2 != 0. {
            if !n2.is_finite() || (n2 - 1.).abs() > 1e-6 {
                return Err("expected unit or inactive query directions".into());
            }
            active = true;
        }
    }
    if !active {
        return Err("no resolved query direction".into());
    }
    Ok(())
}

impl QueryGeometryBlend {
    /// Head-major unit vectors. A zero vector disables the feature on that head.
    pub fn query_directions(&self) -> Option<&[f32]> {
        match &self.selector {
            Selector::Directions(values) | Selector::Aligned(values, _) => Some(values),
            _ => None,
        }
    }

    pub fn query_direction_count(&self) -> CausalLmResult<usize> {
        if self.selector.stride() != 2 {
            return Err("remove selector residuals before choosing query directions".into());
        }
        let m = &self.experts[0].model;
        let limit = MAX_VALUES.min(m.limits.max_parameter_elements);
        if m.config.width > limit.saturating_sub(self.parameters.len()) {
            return Err("query directions exceed the selector budget".into());
        }
        Ok(m.config.width)
    }

    /// Replace the input without changing slopes, intercepts or frozen policies.
    pub fn with_query_directions(&self, values: &[f32]) -> CausalLmResult<Self> {
        let width = self.query_direction_count()?;
        validate(values, width, self.experts[0].model.config.heads)?;
        Ok(Self {
            selector: Selector::Directions(values.into()),
            ..self.clone()
        })
    }

    /// Supervised fit on training pairs, not evaluation prompts. Each head uses
    /// the strongest covariance with a difference in whole-expert costs. These
    /// are proxy targets, not head-specific counterfactuals. Coefficients start
    /// at zero so a slope trained on a different feature cannot leak through.
    pub fn fit_query_directions(
        &self,
        windows: &[usize],
        shape: [usize; 2],
        pair_mix: f64,
    ) -> CausalLmResult<Self> {
        let width = self.query_direction_count()?;
        self.calibration_input_count(shape, pair_mix)?;
        let (q, risks) = self.collect_observations(windows, shape, pair_mix, None)?;
        let heads = self.experts[0].model.config.heads;
        let mut next = self.with_query_directions(&estimate(&q, &risks, width, heads))?;
        next.parameters = Arc::new(vec![0.; self.parameters.len()]);
        Ok(next)
    }
}

// Center both variables across pairs, not tokens. Subtract a fixed origin
// first so constant features and constant expert gaps give exact zeros.
fn estimate(q: &[f32], risks: &[f64], width: usize, heads: usize) -> Vec<f32> {
    let pairs = risks.len() / 3;
    let d = width / heads;
    let mut means = vec![0.; width];
    let mut spread = vec![0.; heads];
    let feature = |row: &[f32], j: usize| {
        0.5 * ((f64::from(row[j]) - f64::from(q[j]))
            + (f64::from(row[width + j]) - f64::from(q[width + j])))
    };
    for row in q.chunks_exact(2 * width) {
        for (j, m) in means.iter_mut().enumerate() {
            *m += feature(row, j) / pairs as f64;
        }
    }
    let mut directions = vec![0.; width];
    let mut best = vec![0.; heads];
    for (a, b) in [(0, 1), (0, 2), (1, 2)] {
        let gap = |r: &[f64]| (r[a] - r[b]) - (risks[a] - risks[b]);
        let avg = risks.chunks_exact(3).map(gap).sum::<f64>() / pairs as f64;
        let mut cross = vec![0.; width];
        let mut variation = 0.;
        for (row, r) in q.chunks_exact(2 * width).zip(risks.chunks_exact(3)) {
            let y = gap(r) - avg;
            variation += y * y;
            for (j, v) in cross.iter_mut().enumerate() {
                let x = feature(row, j) - means[j];
                *v += x * y;
                if (a, b) == (0, 1) {
                    spread[j / d] += x * x;
                }
            }
        }
        for (h, values) in cross.chunks_exact(d).enumerate() {
            let norm = values.iter().map(|x| x * x).sum::<f64>().sqrt();
            // Do not turn floating-point cancellation into a unit direction.
            let floor = 32. * f64::EPSILON * pairs as f64 * (variation * spread[h]).sqrt();
            if norm > floor && norm > best[h] {
                best[h] = norm;
                for (to, &v) in directions[h * d..(h + 1) * d].iter_mut().zip(values) {
                    *to = (v / norm) as f32;
                }
            }
        }
    }
    directions
}

#[test]
fn covariance_rejects_shared_difficulty_and_is_head_local() {
    let mut q = Vec::new();
    let mut risks = Vec::new();
    for x in [-1., 1.] {
        for y in [-1., 1.] {
            let row = [0.3 * x, 0.4 * x, 0., 0.5 * y, 0.25, 0.];
            q.extend(row);
            q.extend(row);
            let common = 10. + 2. * f64::from(x) + 3. * f64::from(y);
            risks.extend([common + f64::from(x), common, common + f64::from(y)]);
        }
    }
    assert_eq!(estimate(&q, &risks, 6, 3), vec![0.6, 0.8, 0., -1., 0., 0.]);
    assert_eq!(estimate(&q, &[1., 2., 3.].repeat(4), 6, 3), vec![0.; 6]);
}
