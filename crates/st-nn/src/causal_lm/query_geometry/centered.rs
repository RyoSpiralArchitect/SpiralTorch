// SPDX-License-Identifier: AGPL-3.0-or-later
//! Center the optimizer, not the forward pass or the inference cache.
use super::*;

impl QueryPass {
    pub(super) fn moments(
        &self,
        selected: Option<&[usize]>,
    ) -> CausalLmResult<(Vec<f64>, Vec<f64>)> {
        let [batch, heads, steps, _, _] = self.spec.shape();
        let width = self.gate.feature_width();
        let x = self
            .innovations
            .as_ref()
            .ok_or("missing query gate features")?;
        let mut sum = vec![0f64; heads * width];
        let mut scatter = vec![0f64; heads];
        // Shifted-label indices are [B,T], gate features are [B,H,T,F].
        let count = selected.map_or(batch * steps, <[usize]>::len);
        for i in 0..count {
            let row = selected.map_or(i, |rows| rows[i]);
            let (b, t) = (row / steps, row % steps);
            for (h, dst) in sum.chunks_exact_mut(width).enumerate() {
                let start = ((b * heads + h) * steps + t) * width;
                // Online trace update: i/(i+1) * ||x - previous_mean||^2.
                // Keep the mean in f64 until after centering the slopes.
                let mut delta2 = 0.;
                for (a, &v) in dst.iter_mut().zip(&x[start..start + width]) {
                    let value = f64::from(v);
                    if i != 0 {
                        delta2 += (value - *a / i as f64).powi(2);
                    }
                    *a += value;
                }
                scatter[h] += delta2 * i as f64 / (i + 1) as f64;
            }
        }
        // prepare_objective already rejected batches without active targets.
        for v in &mut scatter {
            *v /= count as f64;
        }
        for m in &mut sum {
            *m /= count as f64;
        }
        Ok((sum, scatter))
    }
}

// Transform the f64 sums before narrowing: with one directly supervised
// query, rounding g_w before subtracting mu*g_b can invent a slope update.
pub(super) fn direction<T: Copy + Into<f64>>(
    mut sums: Vec<f64>,
    centers: &[T],
    width: usize,
    mobility: f64,
    errors: Option<&[f64]>,
    divisor: impl Fn(usize) -> f64,
) -> Vec<f64> {
    for (h, (head, mu)) in sums
        .chunks_exact_mut(width + 1)
        .zip(centers.chunks_exact(width))
        .enumerate()
    {
        let scale = divisor(h);
        let gb = head[0];
        let noise = errors.map(|e| &e[h * (width + 1)..]);
        let mut offset = if noise.is_some_and(|e| gb.abs() <= e[0]) {
            0.
        } else {
            mobility * gb
        };
        for (j, (slope, &center)) in head[1..].iter_mut().zip(mu).enumerate() {
            let m = center.into();
            let residual = *slope - m * gb;
            // A locked pivot must not turn cancellation noise into a full step.
            *slope = if noise.is_some_and(|e| residual.abs() <= e[j + 1] + m.abs() * e[0]) {
                0.
            } else {
                residual / scale
            };
            offset -= m * *slope;
        }
        head[0] = offset;
    }
    sums
}

impl QueryGeometryLoss {
    /// Mean gate features over queries with a non-ignored shifted target.
    /// Head-major `[H,D]` for components or `[H,1]` for energy. This is distinct
    /// from the causal running mean used to construct each innovation.
    pub fn feature_centers(&self) -> &[f32] {
        &self.centers
    }

    /// SGD in coordinates (a = b + w.mu, w), holding the per-head feature
    /// center mu fixed for this step. Return ordinary (b,w) parameters.
    /// Gradients include indirect effects even at unscored positions.
    pub fn sgd_centered(&self, rate: f64) -> CausalLmResult<QueryGeometryRouter> {
        // Preserve legacy SGD's f32 centers and direction rounding.
        let direction: Vec<f32> = direction(
            self.gradient_sums.clone(),
            &self.centers,
            self.router.feature_width(),
            1.,
            None,
            |_| 1.,
        )
        .into_iter()
        .map(|v| v as f32)
        .collect();
        self.update(rate, &direction, false)
    }
}
