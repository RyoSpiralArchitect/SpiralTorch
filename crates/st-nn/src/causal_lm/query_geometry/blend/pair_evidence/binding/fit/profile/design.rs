// SPDX-License-Identifier: AGPL-3.0-or-later
//! Label-free design for the two controls of a fixed-reference binding curve.
use super::*;

impl QueryGeometryBlend {
    /// Maximum total rows (observed plus candidate) in a single group design.
    pub const MAX_BINDING_DESIGN_ROWS: usize = 1 << 17;

    /// Flat row-major `[rows, 2]` square-root factors of the token CE Hessian
    /// at weak = strong = reference_gain. No target IDs enter the design.
    /// For row u the information matrix is u u^T, not diag(u).
    pub fn binding_curve_factors(
        &self,
        rows: usize,
        logits: &[f32],
        pairs: &[usize],
        features: &[f32],
        weights: &[f32],
        reference_gain: f64,
    ) -> CausalLmResult<Vec<f64>> {
        self.binding_curve_factors_on(rows, logits, pairs, features, weights, reference_gain, None)
    }

    /// Hessian factors with an optional routing coordinate t. The
    /// opposition a sets the amplitude, while `[1-t,t]` sets the direction.
    #[allow(clippy::too_many_arguments)]
    pub fn binding_curve_factors_on(
        &self,
        rows: usize,
        logits: &[f32],
        pairs: &[usize],
        features: &[f32],
        weights: &[f32],
        reference_gain: f64,
        coordinates: Option<&[f64]>,
    ) -> CausalLmResult<Vec<f64>> {
        check_coordinates(rows, coordinates)?;
        check_reference(reference_gain)?;
        self.check_binding_map(weights)?;
        let data = self.binding(rows, logits, pairs, features)?;
        let map: Vec<_> = weights.iter().copied().map(f64::from).collect();
        let mut out = Vec::with_capacity(rows * 2);
        for (i, (z, f)) in logits.chunks_exact(data.cols).zip(data.rows()).enumerate() {
            let score = data.score(f, &map);
            let a = opposition(concordance(data.moment(z, f), score), reference_gain);
            if a == 0. {
                out.extend([0., 0.]);
                continue;
            }

            // The target contributes only a linear term. Differentiate the
            // log normalizer over pair masses, conditional on their union.
            let evidence = &f[2 * data.width..];
            let mut total = 0.;
            let mut mean = 0.;
            let mut scatter = sum::Sum::default();
            for (m, &v) in data.masses(z).zip(evidence) {
                let d = score * f64::from(v);
                let mass = m * (reference_gain * d).exp();
                if mass == 0. {
                    continue;
                }
                let next = total + mass;
                let delta = d - mean;
                scatter.add(mass * (total / next) * delta * delta);
                mean += (mass / next) * delta;
                total = next;
            }
            let scale = a * (scatter.value() / total).sqrt();
            let t = coordinate(coordinates, i, a);
            out.extend([scale * (1. - t), scale * t]);
        }
        Ok(out)
    }

    /// Greedily maximize log det(I + sum u u^T). The first known_rows
    /// factors seed the design. Remaining rows are consecutive groups of
    /// group_rows; return zero-based group indices relative to that suffix.
    /// Ties prefer earlier groups. Zero-information groups are never selected,
    /// so the result may be shorter than the requested budget.
    pub fn select_binding_curve_groups(
        factors: &[f64],
        known_rows: usize,
        group_rows: usize,
        budget: usize,
    ) -> CausalLmResult<Vec<usize>> {
        let (rows, rest) = factors.as_chunks::<2>();
        if !rest.is_empty() || rows.len() > Self::MAX_BINDING_DESIGN_ROWS {
            return Err("expected bounded pairs of curve factors".into());
        }
        let candidates = rows.get(known_rows..).ok_or("too many known rows")?;
        if group_rows == 0
            || !candidates.len().is_multiple_of(group_rows)
            || budget > candidates.len() / group_rows
        {
            return Err("invalid binding group layout or budget".into());
        }
        // ||B|| <= 8 and unit query coordinates bound the standard deviation.
        if !factors.iter().all(|v| (0.0..=8.001).contains(v)) {
            return Err("expected finite nonnegative binding curve factors".into());
        }
        if budget == 0 {
            return Ok(Vec::new());
        }
        product(&[candidates.len(), budget], 1 << 24, "binding group search")?;
        let mut design = Design::identity();
        for row in &rows[..known_rows] {
            design.add(*row);
        }
        let mut selected = vec![false; candidates.len() / group_rows];
        let mut indices = Vec::with_capacity(budget);
        for _ in 0..budget {
            let mut best = None;
            let mut gain = 0.;
            for (i, group) in candidates.chunks_exact(group_rows).enumerate() {
                if selected[i] {
                    continue;
                }
                let mut next = design;
                let mut increase = 0.;
                for &row in group {
                    increase += next.add(row);
                }
                if increase > gain {
                    gain = increase;
                    best = Some((i, next));
                }
            }
            let Some((i, next)) = best else { break };
            design = next;
            selected[i] = true;
            indices.push(i);
        }
        Ok(indices)
    }
}

#[derive(Clone, Copy)]
struct Design {
    xx: f64,
    xy: f64,
    yy: f64,
}

impl Design {
    fn identity() -> Self {
        Self {
            xx: 1.,
            xy: 0.,
            yy: 1.,
        }
    }

    // det(M + u u^T) - det(M) = u^T adj(M) u. Compute the increment
    // directly so a small candidate is not lost against a large determinant.
    fn add(&mut self, [x, y]: [f64; 2]) -> f64 {
        let increase = self.yy * x * x + self.xx * y * y - 2. * self.xy * x * y;
        self.xx += x * x;
        self.xy += x * y;
        self.yy += y * y;
        increase
    }
}
