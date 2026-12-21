// SPDX-License-Identifier: AGPL-3.0-or-later
//! Recover only the action supported by matched, unlabeled Q coordinates.
use super::*;
use nalgebra::{linalg::SVD, DMatrix};

/// An observed partial isometry per head. The unseen complement is never
/// completed arbitrarily, even if a numerical solver supplies a basis for it.
#[derive(Clone, Debug)]
pub struct QueryFrameAlignment {
    dim: usize,
    blocks: Vec<f32>,
    ranks: Vec<usize>,
    errors: Vec<f64>,
}

impl QueryFrameAlignment {
    /// Number of supported directions in each head.
    pub fn ranks(&self) -> &[usize] {
        &self.ranks
    }

    /// Maximum relative reconstruction error over both kinds of anchors per head.
    pub fn max_relative_errors(&self) -> &[f64] {
        &self.errors
    }

    /// A complete frame only when every head was fully observed.
    pub fn frame(&self) -> Option<&[f32]> {
        self.ranks
            .iter()
            .all(|&n| n == self.dim)
            .then_some(&self.blocks)
    }

    pub fn binding_weight_count(&self) -> usize {
        self.blocks.len()
    }

    /// A readout can be identified without a full frame if both its row and
    /// column spaces are in the observed source subspace of each head.
    pub fn transport_pair_binding(&self, weights: &[f32]) -> CausalLmResult<Vec<f32>> {
        QueryGeometryBlend::validate_binding_weights(self.blocks.len(), weights)?;
        let dim = self.dim;
        let forward = Frame {
            blocks: &self.blocks,
            dim,
        };
        let moved = forward.transport(weights);
        QueryGeometryBlend::validate_binding_weights(self.blocks.len(), &moved)?;
        // For T = U_r V_r^T, the round trip is P B P, P = V_r V_r^T.
        // Check the actual narrowed map, not just its Frobenius norm.
        let mut transpose = vec![0.; dim * dim];
        for ((r, b), m) in forward
            .heads()
            .zip(weights.chunks_exact(dim * dim))
            .zip(moved.chunks_exact(dim * dim))
        {
            for (i, &v) in r.iter().enumerate() {
                transpose[(i % dim) * dim + i / dim] = v;
            }
            let back = Frame {
                blocks: &transpose,
                dim,
            }
            .transport(m);
            let scale = dot(b, b);
            let err = b
                .iter()
                .zip(back)
                .map(|(&x, y)| (f64::from(x) - f64::from(y)).powi(2))
                .sum::<f64>();
            if !err.is_finite() || err > 1e-10 * scale {
                return Err("binding map is not supported by the observed query directions".into());
            }
        }
        Ok(moved)
    }
}

// Cross moment is target * source^T. Only the polar factor on its numerical
// range is identifiable. In particular SVD(null) must not supply a rotation.
pub(in crate::causal_lm::query_geometry::blend) fn partial_polar(
    cross: DMatrix<f64>,
    out: &mut [f32],
) -> CausalLmResult<usize> {
    let d = cross.nrows();
    if cross.iter().all(|&x| x == 0.) {
        return Ok(0);
    }
    if d == 1 {
        out[0] = cross[(0, 0)].signum() as f32;
        return Ok(1);
    }
    let svd = SVD::try_new_unordered(cross, true, true, 8. * f64::EPSILON, 32 * d)
        .ok_or("query alignment factorization did not converge")?;
    let u = svd.u.ok_or("missing target query directions")?;
    let vt = svd.v_t.ok_or("missing source query directions")?;
    let values = svd.singular_values;
    if !values.iter().all(|s| s.is_finite()) {
        return Err("nonfinite query spectrum".into());
    }
    let floor = 1e-6 * values.max();
    let active: Vec<_> = (0..d).filter(|&i| values[i] > floor).collect();
    for (index, p) in out.iter_mut().enumerate() {
        let (i, j) = (index / d, index % d);
        *p = active.iter().map(|&k| u[(i, k)] * vt[(k, j)]).sum::<f64>() as f32;
        if !p.is_finite() {
            return Err("nonfinite query correspondence".into());
        }
    }
    Ok(active.len())
}

impl QueryGeometryBlend {
    /// Match the x and y coordinates of two forward_pair_binding feature
    /// buffers in the same prompt and slot order. No labels, V support,
    /// readout weights, or decoder parameters participate in the solve.
    pub fn fit_pair_alignment(
        &self,
        rows: usize,
        pairs: &[usize],
        source: &[f32],
        target: &[f32],
    ) -> CausalLmResult<QueryFrameAlignment> {
        self.pair_contrast_count(rows, pairs)?;
        self.check_binding_features(rows, pairs.len(), source)?;
        self.check_binding_features(rows, pairs.len(), target)?;
        let c = &self.experts[0].model.config;
        let d = c.width / c.heads;
        let n = self.binding_weight_count()?;
        product(&[n, d], 16 * MAX_VALUES, "query alignment factorization")?;
        let stride = source.len() / rows;
        let mut blocks = vec![0.; n];
        let mut ranks = Vec::with_capacity(c.heads);
        let mut errors = Vec::with_capacity(c.heads);
        for (h, block) in blocks.chunks_exact_mut(d * d).enumerate() {
            let anchors = || {
                source
                    .chunks_exact(stride)
                    .zip(target.chunks_exact(stride))
                    .flat_map(|(a, b)| {
                        [h * d, c.width + h * d]
                            .map(|start| (&a[start..start + d], &b[start..start + d]))
                    })
            };
            let mut cross = DMatrix::<f64>::zeros(d, d);
            for (x, y) in anchors() {
                for (j, &a) in x.iter().enumerate() {
                    if a != 0. {
                        for (i, &b) in y.iter().enumerate() {
                            cross[(i, j)] += f64::from(a) * f64::from(b);
                        }
                    }
                }
            }
            ranks.push(partial_polar(cross, block)?);
            let mut worst = 0f64;
            for (x, y) in anchors() {
                let scale = dot(x, x).max(dot(y, y));
                if scale == 0. {
                    continue;
                }
                let err = block
                    .chunks_exact(d)
                    .zip(y)
                    .map(|(r, &v)| (dot(r, x) - f64::from(v)).powi(2))
                    .sum::<f64>();
                let relative = (err / scale).sqrt();
                if !relative.is_finite() || relative > 1e-4 {
                    return Err("paired queries do not support a common head-local isometry".into());
                }
                worst = worst.max(relative);
            }
            errors.push(worst);
        }
        if ranks.iter().all(|&rank| rank == 0) {
            return Err("no observed query directions".into());
        }
        let learned = QueryFrameAlignment {
            dim: d,
            blocks,
            ranks,
            errors,
        };
        if let Some(full) = learned.frame() {
            self.checked_frame(full)?;
        }
        Ok(learned)
    }
}
