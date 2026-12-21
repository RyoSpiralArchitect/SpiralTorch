// SPDX-License-Identifier: AGPL-3.0-or-later
//! Change the Q/K coordinate system of a frozen blend, not its value space.
use super::*;
mod alignment;
pub(super) use alignment::partial_polar;
pub use alignment::QueryFrameAlignment;

struct Frame<'a> {
    blocks: &'a [f32],
    dim: usize,
}

fn dot(x: &[f32], y: &[f32]) -> f64 {
    x.iter()
        .zip(y)
        .map(|(&a, &b)| f64::from(a) * f64::from(b))
        .sum()
}

impl Frame<'_> {
    fn heads(&self) -> impl Iterator<Item = &[f32]> {
        self.blocks.chunks_exact(self.dim * self.dim)
    }

    fn fixes_axis(&self, axis: usize) -> bool {
        self.heads().all(|block| {
            let row = &block[axis * self.dim..(axis + 1) * self.dim];
            row.iter()
                .enumerate()
                .all(|(j, &x)| x == if j == axis { 1. } else { 0. })
        })
    }

    fn vector(&self, values: &[f32]) -> CausalLmResult<Vec<f32>> {
        let mut rotated = Vec::with_capacity(values.len());
        for (r, x) in self.heads().zip(values.chunks_exact(self.dim)) {
            for row in r.chunks_exact(self.dim) {
                let v = dot(row, x) as f32;
                if !v.is_finite() {
                    return Err("query frame vector overflow".into());
                }
                rotated.push(v);
            }
        }
        Ok(rotated)
    }

    fn selector(&self, selector: &Selector) -> CausalLmResult<Selector> {
        Ok(match selector {
            Selector::QueryAxis(axis) if !self.fixes_axis(*axis) => {
                let direction: Vec<_> = self
                    .blocks
                    .chunks_exact(self.dim)
                    .map(|row| row[*axis])
                    .collect();
                Selector::Directions(direction.into())
            }
            Selector::Directions(v) => Selector::Directions(self.vector(v)?.into()),
            Selector::Aligned(v, mode) => Selector::Aligned(self.vector(v)?.into(), *mode),
            _ => selector.clone(),
        })
    }

    fn gate(&self, expert: &QueryGeometryRouter) -> CausalLmResult<Arc<Vec<f32>>> {
        if expert
            .source_axis()
            .is_some_and(|axis| !self.fixes_axis(axis))
        {
            return Err("query frame would move an expert's fixed source axis".into());
        }
        if expert.uses_innovation_energy() {
            return Ok(expert.parameters.clone());
        }
        let mut params = expert.parameters().to_vec();
        for (r, head) in self.heads().zip(params.chunks_exact_mut(self.dim + 1)) {
            let before = head[1..].to_vec();
            for (p, row) in head[1..].iter_mut().zip(r.chunks_exact(self.dim)) {
                *p = dot(row, &before) as f32;
                if !p.is_finite() {
                    return Err("query frame gate overflow".into());
                }
            }
        }
        Ok(Arc::new(params))
    }

    fn projection(&self, owner: &QueryGeometryRouter) -> CausalLmResult<Vec<f32>> {
        let w = owner.model.config.width;
        let bias = owner.model.blocks[owner.config.layer].qkv.bias.data();
        // Existing checkpoints pin packed weights, not new biases. Never
        // produce a rotated snapshot that changes meaning after restore.
        for b in bias[..2 * w].chunks_exact(w) {
            for (r, head) in self.heads().zip(b.chunks_exact(self.dim)) {
                if r.chunks_exact(self.dim)
                    .zip(head)
                    .any(|(row, &v)| dot(row, head) != f64::from(v))
                {
                    return Err("query frame must preserve the frozen Q and K biases".into());
                }
            }
        }
        let old = owner.qkv_weights()?;
        let mut new = old.to_vec();
        let mut scratch = vec![0f64; w];
        // Packed output-major [Q|K|V, head, D, width]. Rotate entire
        // contiguous weight rows and leave the V block bit-for-bit intact.
        for (chunk, out) in new[..2 * w * w].chunks_exact_mut(self.dim * w).enumerate() {
            let start = chunk * self.dim * w;
            let src = &old[start..start + self.dim * w];
            let h = chunk % owner.model.config.heads;
            let block = &self.blocks[h * self.dim * self.dim..(h + 1) * self.dim * self.dim];
            for (row, dst) in block.chunks_exact(self.dim).zip(out.chunks_exact_mut(w)) {
                scratch.fill(0.);
                for (&a, x) in row.iter().zip(src.chunks_exact(w)) {
                    if a != 0. {
                        for (v, &b) in scratch.iter_mut().zip(x) {
                            *v += f64::from(a) * f64::from(b);
                        }
                    }
                }
                for (p, &x) in dst.iter_mut().zip(&scratch) {
                    *p = x as f32;
                    if !p.is_finite() {
                        return Err("query frame projection overflow".into());
                    }
                }
            }
        }
        Ok(new)
    }
}

impl QueryGeometryBlend {
    fn checked_frame<'a>(&self, blocks: &'a [f32]) -> CausalLmResult<Frame<'a>> {
        let c = &self.experts[0].model.config;
        let dim = c.width / c.heads;
        if blocks.len() != self.binding_weight_count()? || !blocks.iter().all(|x| x.is_finite()) {
            return Err("expected finite [heads, head_width, head_width] query frame".into());
        }
        product(&[3, blocks.len(), dim], 1 << 28, "query frame work")?;
        let frame = Frame { blocks, dim };
        for r in frame.heads() {
            let mut residual = 0.;
            for (i, u) in r.chunks_exact(dim).enumerate() {
                residual += (dot(u, u) - 1.).powi(2);
                for v in r[..i * dim].chunks_exact(dim) {
                    residual += 2. * dot(u, v).powi(2);
                }
            }
            if residual > 1e-12 {
                return Err("expected an orthogonal query frame per head".into());
            }
        }
        Ok(frame)
    }

    /// Re-express Q, K, innovation slopes and selector directions under
    /// x' = R x. Flat row-major `[heads, head_width, head_width]`. No cache
    /// or optimizer state is transferred. Fixed source axes and frozen Q/K
    /// biases must be invariant. The original blend remains unchanged.
    pub fn with_query_frame(&self, frame: &[f32]) -> CausalLmResult<Self> {
        let owner = &self.experts[0];
        let width = owner.model.config.width;
        owner.qkv_weights()?;
        product(
            &[2, width, width, width / owner.model.config.heads],
            1 << 28,
            "query frame projection work",
        )?;
        let r = self.checked_frame(frame)?;
        let selector = r.selector(&self.selector)?;
        owner.selector_count(&selector)?;
        let mut experts = self.experts.clone();
        for gate in &mut experts {
            gate.parameters = r.gate(gate)?;
        }
        let projection = r.projection(owner)?;
        let mut model = (*owner.model).clone();
        NativeCausalLmQkvAdamW::install_projection(&mut model, owner.config.layer, projection)?;
        let shared = Arc::new(model);
        for gate in &mut experts {
            gate.model = shared.clone();
        }
        Ok(Self {
            experts,
            selector,
            parameters: self.parameters.clone(),
        })
    }

    /// Carry a paired readout to the new frame without labels or refitting:
    /// x'^T (R B R^T) y' = x^T B y, independently per head.
    pub fn transport_pair_binding(
        &self,
        weights: &[f32],
        frame: &[f32],
    ) -> CausalLmResult<Vec<f32>> {
        self.check_binding_map(weights)?;
        let r = self.checked_frame(frame)?;
        let out = r.transport(weights);
        self.check_binding_map(&out)?;
        Ok(out)
    }
}

impl Frame<'_> {
    // Both known frames and learned partial isometries use the same contraction.
    fn transport(&self, weights: &[f32]) -> Vec<f32> {
        let d = self.dim;
        let mut out = Vec::with_capacity(weights.len());
        let mut left = vec![0.; d];
        for (rotation, b) in self.heads().zip(weights.chunks_exact(d * d)) {
            for row in rotation.chunks_exact(d) {
                left.fill(0f64);
                for (&a, src) in row.iter().zip(b.chunks_exact(d)) {
                    for (dst, &v) in left.iter_mut().zip(src) {
                        *dst += f64::from(a) * f64::from(v);
                    }
                }
                for col in rotation.chunks_exact(d) {
                    out.push(
                        left.iter()
                            .zip(col)
                            .map(|(&x, &y)| x * f64::from(y))
                            .sum::<f64>() as f32,
                    );
                }
            }
        }
        out
    }
}
