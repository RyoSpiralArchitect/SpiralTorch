//! Explicit wide-accumulator CPU projection over existing frozen packed weights.
use super::*;

impl Tensor {
    /// Pairwise row dot products (self * other^T), with f64 accumulation and
    /// f32 storage/output. An owned row-major RHS already has the packed
    /// orientation needed by the CPU wide kernel.
    pub fn row_gram_wide(&self, other: &Self) -> PureResult<Self> {
        self.layout.expect_row_major("row Gram lhs")?;
        other.layout.expect_row_major("row Gram rhs")?;
        if self.cols != other.cols {
            return Err(TensorError::ShapeMismatch {
                left: self.shape(),
                right: other.shape(),
            });
        }
        self.matmul_prepacked_wide(&PackedB::from_tensor_transpose(other, Tile::col_major())?)
    }

    /// f32 inputs and output with four fixed f64 partial sums per dot product.
    /// CPU-only, including WASM CPU. No implicit WGPU or foreign fallback.
    pub fn matmul_prepacked_wide(&self, packed: &PackedB) -> PureResult<Self> {
        if self.cols != packed.inner() {
            return Err(TensorError::ShapeMismatch {
                left: self.shape(),
                right: (packed.inner(), packed.cols()),
            });
        }
        self.layout.expect_row_major("wide matmul lhs")?;
        if !matches!(packed.layout(), PackedLayout::ColMajor) {
            return Err(TensorError::UnsupportedLayout {
                label: "wide matmul expects col-major packed rhs",
            });
        }
        let (rows, inner, cols) = (self.rows, self.cols, packed.cols());
        rows.checked_mul(cols)
            .and_then(AlignedVec::checked_layout)
            .ok_or(TensorError::InvalidValue {
                label: "wide matmul output exceeds addressable storage",
            })?;
        let execution = prepare_component_execution(
            TensorExecutionWorkload::PrepackedMatmul {
                rows: execution_dimension(rows)?,
                inner: execution_dimension(inner)?,
                cols: execution_dimension(cols)?,
                bias: false,
            },
            "matmul_prepacked",
            TensorExecutionBackend::CpuSimd,
        )?;
        let mut output = Tensor::zeros(rows, cols)?;
        let completion = if rows == 0 || cols == 0 {
            completed_no_op_execution(execution)?
        } else {
            cpu_dense::matmul_packed_wide_into(
                output.data_mut(),
                self.data(),
                packed.as_slice(),
                rows,
                inner,
                cols,
            )
            .map_err(|message| TensorError::BackendFailure {
                backend: "cpu_simd",
                message,
            })?;
            Self::validate_finite_tensor_util_slice("matmul_prepacked_output", output.data())?;
            completed_component_execution(execution, "cpu_simd", false)?
        };
        crate::emit_tensor_op(
            "matmul_prepacked",
            &[rows, inner, inner, cols],
            &[rows, cols],
        );
        emit_tensor_execution_receipt(completion, |data| {
            data.insert("rows".into(), serde_json::json!(rows));
            data.insert("inner".into(), serde_json::json!(inner));
            data.insert("cols".into(), serde_json::json!(cols));
            data.insert("accumulator_dtype".into(), serde_json::json!("f64"));
            data.insert(
                "kernel".into(),
                serde_json::json!("packed_column_dot_wide_v1"),
            );
            data.insert("rhs_layout".into(), serde_json::json!("packed"));
            data.insert(
                "packed_layout".into(),
                serde_json::json!(packed.layout().as_str()),
            );
        });
        Ok(output)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn packed(rows: usize, cols: usize, values: Vec<f32>) -> PackedB {
        PackedB::from_tensor(
            &Tensor::from_vec(rows, cols, values).unwrap(),
            Tile::col_major(),
        )
        .unwrap()
    }

    #[test]
    fn wide_gram_pairs_rows_without_an_explicit_transpose() {
        let a = Tensor::from_vec(2, 4, vec![1., 1., 1., 1., 1., 0., 0., 0.]).unwrap();
        let b = Tensor::from_vec(
            3,
            4,
            vec![1e8, 1., -1e8, 1., 2., -3., 4., -5., 0., 0., 0., 0.],
        )
        .unwrap();
        let cross = a.row_gram_wide(&b).unwrap();
        assert_eq!(cross.shape(), (2, 3));
        assert_eq!(cross.data(), &[2., -2., 0., 1e8, 2., 0.]);
        assert_eq!(a.row_gram_wide(&a).unwrap().data(), &[4., 1., 1., 1.]);
        let empty = Tensor::zeros(3, 0).unwrap();
        assert_eq!(
            empty
                .row_gram_wide(&Tensor::zeros(2, 0).unwrap())
                .unwrap()
                .data(),
            &[0.; 6]
        );
        assert!(a.row_gram_wide(&empty).is_err());
        let mut bad = a.clone();
        bad.layout = Layout::ColMajor;
        assert!(a.row_gram_wide(&bad).is_err());
        assert!(bad.row_gram_wide(&a).is_err());
        assert!(Tensor::zeros(usize::MAX, 0)
            .unwrap()
            .row_gram_wide(&empty)
            .is_err());
    }

    #[test]
    fn wide_projection_recovers_cancellation_without_changing_default_contract() {
        let lhs = Tensor::from_vec(1, 4, vec![1.0; 4]).unwrap();
        let rhs = packed(4, 1, vec![1e8, 1., -1e8, 1.]);
        assert_eq!(lhs.matmul_prepacked_wide(&rhs).unwrap().data(), &[2.]);
        assert_eq!(
            lhs.matmul_prepacked_with_backend(&rhs, MatmulBackend::CpuSimd)
                .unwrap()
                .data(),
            &[1.]
        );
        let lhs = Tensor::from_vec(1, 2, vec![2., 2.]).unwrap();
        let rhs = packed(2, 1, vec![f32::MAX, -f32::MAX]);
        assert_eq!(lhs.matmul_prepacked_wide(&rhs).unwrap().data(), &[0.]);
    }

    #[test]
    fn packed_wide_projection_preserves_lane_order_and_every_tail_length() {
        const ROWS: usize = 3;
        const COLS: usize = 9;
        let stress = [1e25, 1., 2., -3., 1., -2., 4., 0., -1e25, 2., -1., -0.];
        for inner in 1..=17 {
            let lhs: Vec<f32> = (0..ROWS * inner)
                .map(|i| [1., -1., 0.5, f32::from_bits(1)][(i / inner + i % inner) % 4])
                .collect();
            let rhs: Vec<f32> = (0..inner * COLS)
                .map(|i| stress[(i / COLS + i % COLS) % stress.len()])
                .collect();
            let result = Tensor::from_vec(ROWS, inner, lhs.clone())
                .unwrap()
                .matmul_prepacked_wide(&packed(inner, COLS, rhs.clone()))
                .unwrap();
            for row in 0..ROWS {
                for col in 0..COLS {
                    let term = |k| f64::from(lhs[row * inner + k]) * f64::from(rhs[k * COLS + col]);
                    let full = inner / 4 * 4;
                    let [a, b, c, d] = std::array::from_fn(|lane| {
                        (lane..full).step_by(4).fold(0.0, |sum, k| sum + term(k))
                    });
                    let expected = (full..inner).fold((a + b) + (c + d), |sum, k| sum + term(k));
                    assert_eq!(
                        result.data()[row * COLS + col].to_bits(),
                        (expected as f32).to_bits(),
                        "inner={inner} row={row} col={col}"
                    );
                }
            }
        }
    }

    #[test]
    fn wide_projection_rejects_bad_shapes_layouts_and_nonfinite_results() {
        let lhs = Tensor::from_vec(1, 2, vec![2., 2.]).unwrap();
        assert!(lhs.matmul_prepacked_wide(&packed(1, 1, vec![1.])).is_err());
        for values in [
            vec![f32::MAX; 2],
            vec![f32::NAN, 1.],
            vec![f32::INFINITY, 1.],
        ] {
            assert!(lhs.matmul_prepacked_wide(&packed(2, 1, values)).is_err());
        }
        let mut rhs = packed(2, 1, vec![1., 1.]);
        rhs.layout = PackedLayout::Tiled {
            tm: 2,
            tn: 1,
            tk: 2,
        };
        assert!(lhs.matmul_prepacked_wide(&rhs).is_err());
        let mut column_lhs = lhs;
        column_lhs.layout = Layout::ColMajor;
        assert!(column_lhs
            .matmul_prepacked_wide(&packed(2, 1, vec![1., 1.]))
            .is_err());
    }

    #[test]
    fn wide_projection_handles_zero_extents() {
        for (rows, inner, cols) in [(0, 4, 2), (2, 4, 0), (2, 0, 3)] {
            let lhs = Tensor::zeros(rows, inner).unwrap();
            let rhs = packed(inner, cols, vec![0.; inner * cols]);
            let out = lhs.matmul_prepacked_wide(&rhs).unwrap();
            assert_eq!(out.shape(), (rows, cols));
            assert!(out.data().iter().all(|&v| v == 0.));
        }
    }

    #[test]
    fn wide_projection_rejects_overflow_before_allocating_empty_inner_product() {
        let byte_boundary = isize::MAX as usize / std::mem::size_of::<f32>();
        for (rows, cols) in [(usize::MAX, 2), (byte_boundary, 2), (byte_boundary, 1)] {
            let rhs = packed(0, cols, vec![]);
            let lhs = Tensor::zeros(rows, 0).unwrap();
            assert!(matches!(
                lhs.matmul_prepacked_wide(&rhs),
                Err(TensorError::InvalidValue {
                    label: "wide matmul output exceeds addressable storage"
                })
            ));
        }
    }
}
