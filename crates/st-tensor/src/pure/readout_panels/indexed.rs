//! One-row CPU VJP over the specified output columns of a packed readout.
use super::*;
#[cfg(test)]
mod tests;

impl PackedB {
    /// Multiply one indexed row by the transpose of this column-major head.
    /// Only listed columns are operands; IDs must be unique and in ascending
    /// vocabulary order. For finite weights this matches zero extension to
    /// a full vocabulary row followed by the sequential-f32 CPU pullback.
    pub fn pullback_indexed_row_cpu(&self, seed: &[(usize, f32)]) -> PureResult<Tensor> {
        self.indexed_row(seed, false)
    }

    /// Same sparse product, preserving the wide dense kernel's original four
    /// vocabulary lanes and its tail-before-cast (not a compact-ID reduction).
    pub fn pullback_indexed_row_wide(&self, seed: &[(usize, f32)]) -> PureResult<Tensor> {
        self.indexed_row(seed, true)
    }

    fn indexed_row(&self, seed: &[(usize, f32)], wide: bool) -> PureResult<Tensor> {
        if self.layout() != PackedLayout::ColMajor {
            return Err(TensorError::UnsupportedLayout {
                label: "indexed CPU readout requires column-major weights",
            });
        }
        let (vocab, width) = (self.cols(), self.inner());
        if seed.len() > vocab
            || seed.windows(2).any(|p| p[0].0 >= p[1].0)
            || seed.iter().any(|&(i, v)| i >= vocab || !v.is_finite())
        {
            return Err(TensorError::InvalidValue {
                label: "indexed readout requires sorted unique in-range IDs and finite seeds",
            });
        }
        AlignedVec::checked_layout(width).ok_or(TensorError::InvalidValue {
            label: "indexed readout output exceeds addressable storage",
        })?;
        let execution = prepare_component_execution(
            TensorExecutionWorkload::PrepackedMatmul {
                rows: 1,
                inner: execution_dimension(vocab)?,
                cols: execution_dimension(width)?,
                bias: false,
            },
            "matmul_prepacked",
            TensorExecutionBackend::CpuSimd,
        )?;
        let mut out = Tensor::zeros(1, width)?;
        let completion = if width == 0 {
            completed_no_op_execution(execution)?
        } else {
            let weights = self.as_slice();
            if wide {
                wide_into(out.data_mut(), weights, vocab, seed);
            } else {
                for &(id, coeff) in seed {
                    let row = &weights[id * width..(id + 1) * width];
                    for (v, &w) in out.data_mut().iter_mut().zip(row) {
                        *v += coeff * w;
                    }
                }
            }
            Tensor::validate_finite_tensor_util_slice("matmul_prepacked_output", out.data())?;
            completed_component_execution(execution, "cpu_simd", false)?
        };
        crate::emit_tensor_op("matmul_prepacked", &[1, vocab, vocab, width], &[1, width]);
        emit_tensor_execution_receipt(completion, |data| {
            data.insert("rows".into(), 1.into());
            data.insert("inner".into(), vocab.into());
            data.insert("cols".into(), width.into());
            data.insert("active_columns".into(), seed.len().into());
            data.insert("lhs_layout".into(), "indexed_row".into());
            data.insert("rhs_layout".into(), "packed".into());
            data.insert("packed_layout".into(), "col_major".into());
            data.insert("rhs_transpose".into(), true.into());
            data.insert("kernel".into(), "cpu_readout_indexed_row".into());
            data.insert(
                "accumulator_dtype".into(),
                (if wide { "f64" } else { "f32" }).into(),
            );
        });
        Ok(out)
    }
}

fn wide_into(out: &mut [f32], weights: &[f32], vocab: usize, seed: &[(usize, f32)]) {
    const TILE: usize = 64;
    let width = out.len();
    let full = vocab / 4 * 4;
    let (body, tail) = seed.split_at(seed.partition_point(|&(id, _)| id < full));
    for (k, tile) in out.chunks_mut(TILE).enumerate() {
        let offset = k * TILE;
        let mut sums = [[0.0f64; TILE]; 4];
        for &(id, coeff) in body {
            let start = id * width + offset;
            let g = f64::from(coeff);
            let lane = &mut sums[id % 4][..tile.len()];
            for (v, &w) in lane.iter_mut().zip(&weights[start..start + tile.len()]) {
                *v += g * f64::from(w);
            }
        }
        for (j, v) in tile.iter_mut().enumerate() {
            *v = cpu_dense::finish_wide_dot(
                std::array::from_fn(|i| sums[i][j]),
                tail.iter()
                    .map(|&(id, g)| (g, weights[id * width + offset + j])),
            );
        }
    }
}
