// SPDX-License-Identifier: AGPL-3.0-or-later
//! Strict row coordinates using the same open-ball rule as attention.
use super::{emit_cpu_tensor_op_meta, Layout, PureResult, Tensor, TensorError};
use st_kernel_contracts::poincare::{chart_squared_distance, clip_chart_rows, PoincareError};
use std::borrow::Cow;

fn chart_error(error: PoincareError) -> TensorError {
    let label = match error {
        PoincareError::Domain => "Poincare row outside the open curvature ball",
        PoincareError::NonFinite => "non-finite Poincare coordinate or distance",
        _ => "invalid Poincare chart",
    };
    TensorError::InvalidValue { label }
}

fn validate(tensor: &Tensor, curvature: f32) -> PureResult<()> {
    if !curvature.is_finite() || curvature >= 0. {
        return Err(TensorError::NonHyperbolicCurvature { curvature });
    }
    if tensor.is_empty() {
        return Err(TensorError::EmptyInput("Poincare rows"));
    }
    Ok(())
}

fn rows(tensor: &Tensor) -> PureResult<Cow<'_, Tensor>> {
    if tensor.layout() == Layout::RowMajor {
        Ok(Cow::Borrowed(tensor))
    } else {
        Ok(Cow::Owned(tensor.to_layout(Layout::RowMajor)?))
    }
}

impl Tensor {
    /// CPU-only radial boundary repair. Return row-major coordinates, leaving
    /// every point strictly inside radius 1/sqrt(-curvature) unchanged.
    /// Unlike `project_to_poincare`, this operation is idempotent.
    pub fn clip_to_poincare(&self, curvature: f32) -> PureResult<Self> {
        validate(self, curvature)?;
        let mut out = self.to_layout(Layout::RowMajor)?;
        let count = clip_chart_rows(out.data_mut(), self.cols, curvature).map_err(chart_error)?;
        crate::emit_tensor_op(
            "clip_to_poincare",
            &[self.rows, self.cols],
            &[self.rows, self.cols],
        );
        emit_cpu_tensor_op_meta(
            "clip_to_poincare",
            self.rows,
            self.cols,
            self.rows,
            self.cols,
            self.layout,
            "open_ball_boundary_repair",
            |data| {
                data.insert("curvature".into(), serde_json::json!(curvature));
                data.insert("repaired_rows".into(), serde_json::json!(count));
            },
        );
        Ok(out)
    }

    /// Strict geodesic distance per row, with the right tensor optionally a
    /// single query row. Uses the same chart as the Poincare attention bias,
    /// without its gain, squaring or f32 cast. No implicit boundary repair.
    pub fn poincare_distances(&self, other: &Self, curvature: f32) -> PureResult<Vec<f64>> {
        validate(self, curvature)?;
        if self.cols != other.cols || (other.rows != self.rows && other.rows != 1) {
            return Err(TensorError::ShapeMismatch {
                left: self.shape(),
                right: other.shape(),
            });
        }
        let lhs = rows(self)?;
        let rhs = rows(other)?;
        let mut out = Vec::with_capacity(self.rows);
        for (u, v) in lhs
            .data()
            .chunks_exact(self.cols)
            .zip(rhs.data().chunks_exact(self.cols).cycle())
        {
            let distance = chart_squared_distance(u, v, curvature)
                .map_err(chart_error)?
                .sqrt();
            if !distance.is_finite() {
                return Err(chart_error(PoincareError::NonFinite));
            }
            out.push(distance);
        }
        crate::emit_tensor_op(
            "poincare_distances",
            &[self.rows, self.cols, other.rows, other.cols],
            &[self.rows, 1],
        );
        emit_cpu_tensor_op_meta(
            "poincare_distances",
            self.rows,
            self.cols,
            self.rows,
            1,
            self.layout,
            "open_ball_distance",
            |data| {
                data.insert("curvature".into(), serde_json::json!(curvature));
                data.insert("rhs_rows".into(), serde_json::json!(other.rows));
                data.insert("output_dtype".into(), serde_json::json!("f64"));
            },
        );
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{AmegaHypergrad, ToposOptimizerStateControl};

    #[test]
    fn tape_reads_logical_rows_and_keeps_representable_extreme_gradients() -> PureResult<()> {
        let mut tape = AmegaHypergrad::new(-1., 0.5, 2, 2)?;
        let wave = Tensor::from_vec(2, 2, vec![0., 1., 0., 0.])?.to_layout(Layout::ColMajor)?;
        tape.accumulate_wave(&wave)?;
        assert_eq!(tape.gradient(), &[0., 0.5, 0., 0.]);
        let mut w = Tensor::zeros(2, 2)?;
        tape.apply_projected(&mut w)?;
        assert_eq!(w.data(), &[0., -0.25, 0., 0.]);
        tape.accumulate_pair(&wave, &Tensor::from_vec(2, 2, vec![0., 0., 0.5, 0.])?)?;
        assert_eq!(tape.gradient(), &[0., 1., -0.5, 0.]);
        let old = tape.checkpoint();
        assert!(tape.retune(-1., f32::NAN).is_err());
        assert_eq!(old, tape.checkpoint());
        let mut large = AmegaHypergrad::new(-1., 2f32.powi(63), 1, 1)?;
        let x = Tensor::from_vec(1, 1, vec![2f32.powi(64)])?;
        large.accumulate_wave(&x)?;
        assert_eq!(large.gradient(), &[2f32.powi(-64)]);
        let mut zero = Tensor::zeros(1, 1)?;
        large.apply_projected(&mut zero)?;
        assert_eq!(zero.data(), &[-0.5]);
        Ok(())
    }

    #[test]
    fn projected_steps_preserve_interior_rows_without_removing_legacy_behavior() -> PureResult<()> {
        let mut tape = AmegaHypergrad::new(-1., 0.1, 2, 1)?;
        let mut point = Tensor::from_vec(2, 1, vec![0.75, -0.5])?;
        for _ in 0..32 {
            tape.apply_projected(&mut point)?;
            assert_eq!(point.data(), &[0.75, -0.5]);
        }
        let mut radial = point.clone();
        tape.apply(&mut radial)?;
        assert_eq!(
            radial.data(),
            &[0.75f64.tanh() as f32, (-0.5f64).tanh() as f32]
        );
        tape.gradient_mut()[0] = 0.5;
        tape.apply_projected(&mut point)?;
        assert_eq!(point.data(), &[0.75 - 0.1 * 0.5 / (1. + 0.75 * 0.75), -0.5]);
        assert_eq!(tape.gradient(), &[0., 0.]);
        tape.retune(-4., 0.1)?;
        tape.apply_projected(&mut point)?;
        assert!(point.data().iter().all(|v| v.abs() < 0.5));
        Ok(())
    }

    #[test]
    fn projected_step_is_atomic_and_replays_with_momentum() -> PureResult<()> {
        let mut tape = AmegaHypergrad::new(-4., 0.02, 1, 2)?;
        tape.configure_optimizer_state(ToposOptimizerStateControl::new(
            0.1,
            [0.25, -0.25, 0.5, -0.5, 0.1, -0.1, 0.2, -0.2, 0., 0.3],
            0.8,
            0.5,
        )?);
        let mut point = Tensor::from_vec(1, 2, vec![0.8, -0.6])?;
        tape.gradient_mut().copy_from_slice(&[0.4, -0.2]);
        tape.apply_projected(&mut point)?;
        tape.gradient_mut().copy_from_slice(&[0.1, 0.3]);
        let state = tape.checkpoint();
        assert!(state.optimizer_momentum.iter().any(|&v| v != 0.));
        for mut bad in [
            Tensor::from_vec(1, 2, vec![0., f32::INFINITY])?,
            point.to_layout(Layout::ColMajor)?,
            Tensor::zeros(2, 1)?,
        ] {
            let frozen = bad.clone();
            assert!(tape.apply_projected(&mut bad).is_err());
            assert_eq!(frozen.data(), bad.data());
            assert_eq!(state, tape.checkpoint());
        }
        let mut replay = AmegaHypergrad::from_checkpoint(state)?;
        let mut next = point.clone();
        tape.apply_projected(&mut point)?;
        replay.apply_projected(&mut next)?;
        assert_eq!(point.data(), next.data());
        assert_eq!(tape.checkpoint(), replay.checkpoint());
        let mut hot = AmegaHypergrad::new(-1., f32::MAX, 1, 1)?;
        hot.gradient_mut()[0] = 2.;
        let before = hot.checkpoint();
        let mut zero = Tensor::zeros(1, 1)?;
        assert!(hot.apply_projected(&mut zero).is_err());
        assert_eq!(before, hot.checkpoint());
        assert_eq!(zero.data(), &[0.]);
        Ok(())
    }

    #[test]
    fn metric_respects_padding_layout_radius_and_broadcast() -> PureResult<()> {
        for k in [-0.25f32, -1., -4.] {
            let x = 0.25 / (-k).sqrt();
            let table = Tensor::from_vec(2, 2, vec![0., x, 0., -x])?;
            let paired = Tensor::from_vec(2, 2, vec![0., x, 0., x])?;
            let query = Tensor::from_vec(1, 2, vec![0., x])?;
            let expected = 4. * 0.25f64.atanh() / f64::from(-k).sqrt();
            let d = table.poincare_distances(&query, k)?;
            assert_eq!(d[0], 0.);
            assert!((d[1] - expected).abs() < 1e-14);
            let col = table.to_layout(Layout::ColMajor)?;
            assert_eq!(
                d,
                col.poincare_distances(&paired.to_layout(Layout::ColMajor)?, k)?
            );
            assert_eq!(
                d,
                Tensor::from_vec(2, 1, vec![x, -x])?
                    .poincare_distances(&Tensor::from_vec(1, 1, vec![x])?, k)?
            );
            let same = col.clip_to_poincare(k)?;
            assert_eq!(same.layout(), Layout::RowMajor);
            assert_eq!(same.data(), table.data());
            assert!(query.poincare_distances(&table, k).is_err());
        }
        Ok(())
    }

    #[test]
    fn strict_distances_never_silently_change_the_input() -> PureResult<()> {
        let q = Tensor::zeros(1, 2)?;
        let x = Tensor::from_vec(2, 2, vec![0.1, 0., 1., 0.])?;
        assert!(x.poincare_distances(&q, -1.).is_err());
        let y = x.clip_to_poincare(-1.)?;
        assert!(y.poincare_distances(&q, -1.)?[1] > 10.);
        assert_eq!(x.data(), &[0.1, 0., 1., 0.]);
        assert_eq!(y.data(), y.clip_to_poincare(-1.)?.data());
        for k in [0., f32::NAN, 1., f32::NEG_INFINITY] {
            assert!(x.clip_to_poincare(k).is_err());
            assert!(x.poincare_distances(&q, k).is_err());
        }
        let bad = Tensor::from_vec(1, 2, vec![0., f32::NAN])?;
        assert!(bad.poincare_distances(&q, -1.).is_err());
        assert!(bad.clip_to_poincare(-1.).is_err());
        Ok(())
    }
}
