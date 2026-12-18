// SPDX-License-Identifier: AGPL-3.0-or-later
//! A small per-head metric in the selector's actual feature coordinates.
use super::*;

#[derive(Debug)]
pub(super) struct FeatureMoments {
    pub(super) squares: Vec<f64>,
    gram: Vec<f64>,
}

impl FeatureMoments {
    // Decoder passes use [batch, query, head, feature]. Teaching passes
    // have already gathered just the final prompt query from each row.
    pub(super) fn collect(
        features: &[f32],
        heads: usize,
        stride: usize,
        rows: usize,
        selected: Option<&[usize]>,
    ) -> CausalLmResult<Self> {
        let n = selected.map_or(rows, <[usize]>::len);
        if n == 0 || heads == 0 || !(2..=MAX_STRIDE).contains(&stride) {
            return Err("invalid query blend feature shape".into());
        }
        let size = product(&[heads, stride, stride], MAX_VALUES, "selector Gram")?;
        let width = heads * (stride - 1);
        if rows.checked_mul(width) != Some(features.len()) {
            return Err("incomplete query blend feature statistics".into());
        }
        let mut gram = vec![0.; size];
        for i in 0..n {
            let row = selected.map_or(i, |indices| indices[i]);
            if row >= rows {
                return Err("invalid supervised query blend row".into());
            }
            let values = &features[row * width..(row + 1) * width];
            for (head, values) in gram
                .chunks_exact_mut(stride * stride)
                .zip(values.chunks_exact(stride - 1))
            {
                let mut x = [1.; MAX_STRIDE];
                for (v, &value) in x[1..].iter_mut().zip(values) {
                    *v = f64::from(value);
                }
                for j in 0..stride {
                    for k in 0..=j {
                        head[j * stride + k] += x[j] * x[k];
                    }
                }
            }
        }
        let mut squares = Vec::with_capacity(width);
        for head in gram.chunks_exact_mut(stride * stride) {
            for j in 0..stride {
                for k in 0..=j {
                    let entry = head[j * stride + k] / n as f64;
                    if !entry.is_finite() {
                        return Err("nonfinite query blend feature moment".into());
                    }
                    head[j * stride + k] = entry;
                    head[k * stride + j] = entry;
                }
                if j != 0 {
                    squares.push(head[j * stride + j]);
                }
            }
        }
        Ok(Self { squares, gram })
    }
}

// Factor G + damping I once, then solve for the three experts. Do not
// invert G: one-label batches and redundant polynomial columns are common.
fn solve(gram: &[f64], stride: usize, damping: f64, directions: &mut [f64]) -> CausalLmResult<()> {
    let mut lower = [[0.; MAX_STRIDE]; MAX_STRIDE];
    for i in 0..stride {
        for j in 0..=i {
            let mut v = gram[i * stride + j];
            if i == j {
                v += damping;
            }
            for k in 0..j {
                v -= lower[i][k] * lower[j][k];
            }
            lower[i][j] = if i == j {
                if !v.is_finite() || v <= 0. {
                    return Err("invalid regularized selector Gram".into());
                }
                v.sqrt()
            } else {
                v / lower[j][j]
            };
        }
    }
    for rhs in directions.chunks_exact_mut(stride) {
        for i in 0..stride {
            let mut v = rhs[i];
            for j in 0..i {
                v -= lower[i][j] * rhs[j];
            }
            rhs[i] = v / lower[i][i];
        }
        for i in (0..stride).rev() {
            let mut v = rhs[i];
            for j in i + 1..stride {
                v -= lower[j][i] * rhs[j];
            }
            rhs[i] = v / lower[i][i];
        }
    }
    Ok(())
}

impl QueryGeometryBlendLoss {
    /// Mean x x^T on supervised queries, `[head, coefficient, coefficient]`,
    /// row major. x starts with 1 and follows the selector's stored order.
    pub fn feature_gram(&self) -> &[f64] {
        &self.moments.gram
    }

    /// Apply (G + damping I)^-1 per head and expert before one global
    /// parameter-distance normalization. Not a Fisher or decoder Hessian.
    /// The damped solve can move coordinates with zero raw gradient.
    pub fn step_gram_at_distance(
        &self,
        distance: f64,
        damping: f64,
    ) -> CausalLmResult<QueryGeometryBlend> {
        // Keep the diagonal shift resolvable even for a singular batch.
        if !(f64::from(f32::EPSILON)..=f64::from(f32::MAX)).contains(&damping) {
            return Err("expected selector Gram damping in [f32::EPSILON, f32::MAX]".into());
        }
        let stride = self.blend.selector.stride();
        let mut direction = self.resolved_gradient();
        for (head, g) in direction
            .chunks_exact_mut(3 * stride)
            .zip(self.feature_gram().chunks_exact(stride * stride))
        {
            solve(g, stride, damping, head)?;
        }
        self.along(&direction, distance)
    }
}
