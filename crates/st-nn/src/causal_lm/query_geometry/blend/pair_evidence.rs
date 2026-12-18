// SPDX-License-Identifier: AGPL-3.0-or-later
//! A signed local value read, not a reconstruction of later decoder blocks.
use super::*;
mod binding;
pub use binding::{QueryBindingCalibration, QueryBindingTransport};
mod residual;
mod tempering;

impl QueryGeometryBlend {
    /// Size of a row-major `[batch, pairs]` contrast buffer.
    pub fn pair_contrast_count(&self, rows: usize, pairs: &[usize]) -> CausalLmResult<usize> {
        self.pair_mass_logit_count(rows)?;
        pair_mass::validate_pairs(self.pair_mass_logit_count(1)?, pairs)?;
        Ok(rows * (pairs.len() / 2))
    }

    /// Final raw logits, primary selector signal per row and V contrasts per pair.
    /// One soft decoder pass, no answer IDs, no training tape.
    pub fn forward_pair_evidence(
        &self,
        ids: &[usize],
        shape: [usize; 2],
        pairs: &[usize],
    ) -> CausalLmResult<(Tensor, Vec<f32>, Vec<f32>)> {
        self.pair_contrast_count(shape[0], pairs)?;
        let (logits, (signals, contrasts)) = self.read_with_probe(
            ids,
            shape,
            true,
            BlendMode::Soft,
            Some(PairProbe {
                pairs,
                positions: None,
            }),
            |pass| Ok((pass.pair_signals()?, pass.contrasts)),
        )?;
        Ok((logits, signals, contrasts))
    }

    fn token_rows(&self) -> CausalLmResult<&[f32]> {
        let model = &self.experts[0].model;
        let width = model.config.width;
        let head = &model.head;
        if head.layout() != st_tensor::PackedLayout::ColMajor
            || head.inner() != width
            || head.cols().checked_mul(width) != Some(head.as_slice().len())
        {
            return Err("expected contiguous output token rows".into());
        }
        Ok(head.as_slice())
    }

    pub(in crate::causal_lm) fn value_contrasts(
        &self,
        rows: usize,
        steps: usize,
        values: &[f32],
        pairs: &[usize],
    ) -> CausalLmResult<Vec<f32>> {
        let n = self.pair_contrast_count(rows, pairs)?;
        let gate = &self.experts[0];
        let model = &gate.model;
        let layer = gate.config.layer;
        let width = model.config.width;
        let heads = model.config.heads;
        let dim = width / heads;
        if steps == 0
            || rows.checked_mul(steps).and_then(|v| v.checked_mul(width)) != Some(values.len())
            || !values.iter().all(|v| v.is_finite())
        {
            return Err("invalid head-major value history".into());
        }
        if steps == 1 {
            return Ok(vec![0.; n]);
        }
        let tokens = self.token_rows()?;
        // [B,H,T,D] -> [B,2,H*D]. Use the same prefix summation order for KV
        // branches and full reads. The current value never enters the mean.
        let mut endpoints = vec![
            0.;
            product(
                &[rows, 2, width],
                model.limits.max_activation_elements,
                "pair values"
            )?
        ];
        for (i, history) in values.chunks_exact(steps * dim).enumerate() {
            let start = (i / heads) * 2 * width + (i % heads) * dim;
            let (past, current) = history.split_at((steps - 1) * dim);
            endpoints[start..start + dim].copy_from_slice(current);
            for j in 0..dim {
                let mut total = sum::Sum::default();
                for v in past.chunks_exact(dim) {
                    total.add(f64::from(v[j]));
                }
                endpoints[start + width + j] = (total.value() / (steps - 1) as f64) as f32;
            }
        }
        let projected = model.project_attention_displacement(
            layer,
            &Tensor::from_vec(2 * rows, width, endpoints)?,
        )?;
        let token = |id: usize| &tokens[id * width..(id + 1) * width];
        let mut out = Vec::with_capacity(n);
        for row in projected.data().chunks_exact(2 * width) {
            let (now, past) = row.split_at(width);
            for &[i, j] in pairs.as_chunks::<2>().0 {
                let response = |v: &[f32]| {
                    let mut gap = sum::Sum::default();
                    for (&x, (&a, &c)) in v.iter().zip(token(i).iter().zip(token(j))) {
                        let u = f64::from(x);
                        gap.add(f64::from(a) * u);
                        gap.add(-f64::from(c) * u);
                    }
                    let d = gap.value();
                    d / (1. + d * d).sqrt()
                };
                let value = 0.5 * (response(now) - response(past));
                if !value.is_finite() {
                    return Err("nonfinite projected pair evidence".into());
                }
                out.push(value as f32);
            }
        }
        Ok(out)
    }
}
