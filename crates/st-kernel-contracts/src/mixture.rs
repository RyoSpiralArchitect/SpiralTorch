// SPDX-License-Identifier: AGPL-3.0-or-later
//! Headwise convex mixtures. The router is shared over batch/positions, not
//! conditioned on a future token. Gradients are sums, never implicit means.
use thiserror::Error;

mod exact;
mod querywise;
pub use querywise::{
    KeyMargin, QuerywiseMixtureForward, QuerywiseMixtureSpec, QuerywiseMixtureVjp,
    QuerywiseProjectionVjp, QuerywiseSelection,
};

pub const MAX_COMPONENTS: usize = 8;

#[derive(Debug, Error, PartialEq)]
pub enum MixtureError {
    #[error("mixture needs nonempty [batch,heads,positions,components], with 2..=8 components")]
    Shape,
    #[error("mixture dimensions exceed portable addressing")]
    Overflow,
    #[error("mixture input, router or cotangent shape mismatch")]
    Length,
    #[error("mixture input, output or derivative is non-finite")]
    NonFinite,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HeadwiseMixtureSpec {
    shape: [usize; 4],
    len: usize,
}

impl HeadwiseMixtureSpec {
    pub fn new(shape: [usize; 4]) -> Result<Self, MixtureError> {
        if shape.contains(&0) || !(2..=MAX_COMPONENTS).contains(&shape[3]) {
            return Err(MixtureError::Shape);
        }
        let len = shape
            .iter()
            .try_fold(1usize, |a, b| a.checked_mul(*b))
            .ok_or(MixtureError::Overflow)?;
        u32::try_from(len).map_err(|_| MixtureError::Overflow)?;
        Ok(Self { shape, len })
    }
    pub fn shape(self) -> [usize; 4] {
        self.shape
    }
    pub fn len(self) -> usize {
        self.len
    }
    pub fn is_empty(self) -> bool {
        false
    }
    pub fn output_len(self) -> usize {
        self.len / self.shape[3]
    }
    pub fn router_len(self) -> usize {
        self.shape[1] * self.shape[3]
    }
    pub fn validate_lengths(self, input: usize, logits: usize) -> Result<(), MixtureError> {
        if input != self.len || logits != self.router_len() {
            return Err(MixtureError::Length);
        }
        Ok(())
    }
}

fn finite(v: f32) -> Result<f32, MixtureError> {
    if v.is_finite() {
        Ok(v)
    } else {
        Err(MixtureError::NonFinite)
    }
}

#[derive(Clone, Debug)]
pub struct HeadwiseMixtureForward {
    spec: HeadwiseMixtureSpec,
    input: Vec<f32>,
    weights: Vec<f32>,
    output: Vec<f32>,
}

#[derive(Debug)]
pub struct HeadwiseMixtureVjp {
    pub input: Vec<f32>,
    pub logits: Vec<f32>,
}

impl HeadwiseMixtureForward {
    /// `output[b,h,p] = sum_k softmax(logits[h,:])[k] * input[b,h,p,k]`.
    pub fn new(
        spec: HeadwiseMixtureSpec,
        input: &[f32],
        logits: &[f32],
    ) -> Result<Self, MixtureError> {
        Self::from_rows(spec, input, logits, |h| h)
    }

    fn from_rows(
        spec: HeadwiseMixtureSpec,
        input: &[f32],
        logits: &[f32],
        source_row: impl Fn(usize) -> usize,
    ) -> Result<Self, MixtureError> {
        spec.validate_lengths(input.len(), logits.len())?;
        for &v in input.iter().chain(logits) {
            finite(v)?;
        }
        let [_, heads, positions, components] = spec.shape;
        let mut weights = vec![0.; logits.len()];
        for (h, weight) in weights.chunks_exact_mut(components).enumerate() {
            let start = source_row(h) * components;
            let row = &logits[start..start + components];
            let maximum = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let mut total = 0.;
            for (w, &v) in weight.iter_mut().zip(row) {
                // A negative infinite difference of finite extreme logits is
                // a valid zero softmax mass, not a non-finite model parameter.
                *w = (v - maximum).exp();
                total = finite(total + *w)?;
            }
            for w in weight {
                *w = finite(*w / total)?;
            }
        }
        let mut output = vec![0.; spec.output_len()];
        for (i, (row, y)) in input.chunks_exact(components).zip(&mut output).enumerate() {
            let h = i / positions % heads;
            for (x, w) in row
                .iter()
                .zip(&weights[h * components..(h + 1) * components])
            {
                *y = finite(*y + finite(x * w)?)?;
            }
        }
        Ok(Self {
            spec,
            input: input.to_vec(),
            weights,
            output,
        })
    }
    pub fn output(&self) -> &[f32] {
        &self.output
    }
    pub fn weights(&self) -> &[f32] {
        &self.weights
    }
    /// Router pullbacks sum primitive products of stored f32 operands exactly,
    /// rounding once to f32 after all component, position and batch cancellation.
    /// This does not make the softmax weights themselves exact real numbers.
    pub fn backward(&self, seed: &[f32]) -> Result<HeadwiseMixtureVjp, MixtureError> {
        self.backward_rows(seed, |h| h)
    }

    fn backward_rows(
        &self,
        seed: &[f32],
        destination_row: impl Fn(usize) -> usize,
    ) -> Result<HeadwiseMixtureVjp, MixtureError> {
        if seed.len() != self.spec.output_len() {
            return Err(MixtureError::Length);
        }
        for &s in seed {
            finite(s)?;
        }
        let [batch, heads, positions, components] = self.spec.shape;
        let mut input = vec![0.; self.spec.len];
        let mut logits = vec![0.; self.spec.router_len()];
        // A query-local router can have B*H*Q groups. Finish one at a time,
        // keeping every batch and position in the same exact sum until then.
        for h in 0..heads {
            let mut reduced: [exact::RouterSum; MAX_COMPONENTS] = Default::default();
            let weights = &self.weights[h * components..(h + 1) * components];
            for b in 0..batch {
                let start = (b * heads + h) * positions;
                for (p, &s) in seed[start..start + positions].iter().enumerate() {
                    let offset = (start + p) * components;
                    let row = &self.input[offset..offset + components];
                    for (k, &wk) in weights.iter().enumerate() {
                        input[offset + k] = finite(s * wk)?;
                        if s == 0. || wk == 0. {
                            continue;
                        }
                        // Each unordered pair contributes +/- s*wk*wj*(xk-xj).
                        // Keep the two products separate: xk-xj can overflow f32.
                        let (previous, current) = reduced.split_at_mut(k);
                        for (j, other) in previous.iter_mut().enumerate() {
                            let wj = weights[j];
                            if wj == 0. || row[k] == row[j] {
                                continue;
                            }
                            current[0].exchange(other, [s, wk, wj, row[k]]);
                            other.exchange(&mut current[0], [s, wk, wj, row[j]]);
                        }
                    }
                }
            }
            let start = destination_row(h) * components;
            for (k, total) in reduced[..components].iter().enumerate() {
                logits[start + k] = finite(total.total())?;
            }
        }
        Ok(HeadwiseMixtureVjp { input, logits })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn uniform_router_matches_closed_form_for_every_channel_count() {
        for k in 2..=MAX_COMPONENTS {
            let spec = HeadwiseMixtureSpec::new([2, 1, 2, k]).unwrap();
            let scores: Vec<_> = (0..k).map(|i| (i % 3) as f32 - 1.).collect();
            let f = HeadwiseMixtureForward::new(spec, &scores.repeat(4), &vec![0.; k]).unwrap();
            let large = 2f32.powi(120);
            let g = f.backward(&[large, -0., 1., -large]).unwrap();
            // The seeds sum to 1. For constant weight w the derivative is
            // w^2 (k*x_i - sum(x)); the small integer factor fits exactly in f64
            // even after multiplying two stored binary32 weights.
            let w = f64::from(1.0f32 / k as f32);
            let sum = scores.iter().sum::<f32>();
            for (&x, &logit) in scores.iter().zip(&g.logits) {
                let expected = (w * w * f64::from(k as f32 * x - sum)) as f32;
                assert_eq!(logit.to_bits(), expected.to_bits(), "k={k}");
            }
            assert!(g.input[k..2 * k]
                .iter()
                .all(|x| x.to_bits() == (-0.0f32).to_bits()));
        }
    }

    #[test]
    fn opposite_logits_do_not_round_component_differences_early() {
        let spec = HeadwiseMixtureSpec::new([1, 2, 1, 2]).unwrap();
        let tape =
            HeadwiseMixtureForward::new(spec, &[f32::MAX, -f32::MAX, 0., 1.], &[0.; 4]).unwrap();
        let g = tape.backward(&[1., f32::from_bits(1)]).unwrap();
        assert_eq!(g.logits[..2], [f32::MAX / 2., -f32::MAX / 2.]);
        assert_eq!(g.logits[2].to_bits(), (-0.0f32).to_bits());
        assert_eq!(g.logits[3].to_bits(), 0);
    }

    #[test]
    fn exact_scratch_is_local_to_a_head_not_a_batch_or_position() {
        let spec = HeadwiseMixtureSpec::new([3, 2, 2, 2]).unwrap();
        let x = [0., 2., 1., 5., 4., 0., 9., 1.].repeat(3);
        let large = 2f32.powi(120);
        let seed = [
            large, large, -large, large, 2., 3., -1., 4., -large, -large, large, -large,
        ];
        let f = HeadwiseMixtureForward::new(spec, &x, &[0.; 4]).unwrap();
        let g = f.backward(&seed).unwrap();
        assert_eq!(g.logits, [-4., 4., 7., -7.]);
        let (rows, remainder) = g.input.as_chunks::<2>();
        assert!(remainder.is_empty());
        assert_eq!(rows.len(), seed.len());
        for (&row, s) in rows.iter().zip(seed) {
            assert_eq!(row, [s * 0.5; 2]);
        }
        assert_eq!(f.backward(&[0.; 12]).unwrap().logits, [0.; 4]);
    }

    #[test]
    fn nested_cancellation_retains_a_finite_router_gradient() {
        let large = 2f32.powi(124);
        let small = 2f64.powi(-124) as f32;
        let x = [0., 2f32.powi(120)].repeat(5);
        let seed = [large, 1., small, -1., -large];
        let f = HeadwiseMixtureForward::new(
            HeadwiseMixtureSpec::new([1, 1, 5, 2]).unwrap(),
            &x,
            &[0., 0.],
        )
        .unwrap();
        assert_eq!(f.backward(&seed).unwrap().logits, [-0.015625, 0.015625]);
    }

    #[test]
    fn dynamic_range_router_reduction_keeps_cancelled_residual() {
        let x = [0., 2., 0., 2., 0., 2.];
        for exponent in [24, 60, 96, 124] {
            let seed = [2f32.powi(exponent), 1., -2f32.powi(exponent)];
            let shared = HeadwiseMixtureForward::new(
                HeadwiseMixtureSpec::new([1, 1, 3, 2]).unwrap(),
                &x,
                &[0., 0.],
            )
            .unwrap();
            assert_eq!(shared.backward(&seed).unwrap().logits, [-0.5, 0.5]);
            let query = QuerywiseMixtureForward::new(
                QuerywiseMixtureSpec::new([1, 1, 1, 3, 2]).unwrap(),
                &x,
                &[0., 0.],
            )
            .unwrap();
            assert_eq!(query.backward(&seed).unwrap().logits, [-0.5, 0.5]);
        }
    }

    #[test]
    fn shape_and_portable_lengths_are_checked() {
        for shape in [
            [0, 1, 1, 3],
            [1, 0, 1, 3],
            [1, 1, 0, 3],
            [1, 1, 1, 1],
            [1, 1, 1, 9],
        ] {
            assert_eq!(HeadwiseMixtureSpec::new(shape), Err(MixtureError::Shape));
        }
        assert_eq!(
            HeadwiseMixtureSpec::new([usize::MAX, 2, 1, 3]),
            Err(MixtureError::Overflow)
        );
        assert_eq!(
            HeadwiseMixtureSpec::new([u32::MAX as usize, 1, 1, 3]),
            Err(MixtureError::Overflow)
        );
        let spec = HeadwiseMixtureSpec::new([2, 3, 5, 3]).unwrap();
        assert_eq!(
            (spec.len(), spec.output_len(), spec.router_len()),
            (90, 30, 9)
        );
        assert!(spec.validate_lengths(90, 9).is_ok());
        assert!(spec.validate_lengths(90, 3).is_err());
    }

    #[test]
    fn vjp_matches_directional_differences_for_inputs_and_router() {
        let spec = HeadwiseMixtureSpec::new([2, 2, 3, 3]).unwrap();
        let x: Vec<_> = (0..spec.len()).map(|i| (i as f32 * 0.7).sin()).collect();
        let logits = vec![-0.2, 0.7, -0.8, 1.2, -0.3, 0.6];
        let seed: Vec<_> = (0..spec.output_len())
            .map(|i| (i as f32 * 0.3).cos())
            .collect();
        let f = HeadwiseMixtureForward::new(spec, &x, &logits).unwrap();
        let g = f.backward(&seed).unwrap();
        let loss = |x: &[f32], l: &[f32]| -> f32 {
            HeadwiseMixtureForward::new(spec, x, l)
                .unwrap()
                .output()
                .iter()
                .zip(&seed)
                .map(|(a, b)| a * b)
                .sum()
        };
        for (values, grad, router) in [(&x, &g.input, false), (&logits, &g.logits, true)] {
            for i in 0..values.len() {
                let mut a = values.clone();
                let mut b = values.clone();
                a[i] += 0.002;
                b[i] -= 0.002;
                let numeric = if router {
                    (loss(&x, &a) - loss(&x, &b)) / 0.004
                } else {
                    (loss(&a, &logits) - loss(&b, &logits)) / 0.004
                };
                assert!(
                    (numeric - grad[i]).abs() < 2e-4,
                    "{router} {i}: {numeric} != {}",
                    grad[i]
                );
            }
        }
        for row in g.logits.as_chunks::<3>().0 {
            assert!(row.iter().sum::<f32>().abs() < 1e-6);
        }
    }

    #[test]
    fn saturated_finite_logits_and_shared_batch_router() {
        let spec = HeadwiseMixtureSpec::new([2, 1, 1, 3]).unwrap();
        let f = HeadwiseMixtureForward::new(
            spec,
            &[1., 2., 3., 4., 5., 6.],
            &[-f32::MAX, f32::MAX, 0.],
        )
        .unwrap();
        assert_eq!(f.weights(), &[0., 1., 0.]);
        assert_eq!(f.output(), &[2., 5.]);
        let g = f.backward(&[2., 3.]).unwrap();
        assert_eq!(g.input, [0., 2., 0., 0., 3., 0.]);
        assert_eq!(g.logits, [0., 0., 0.]);
    }

    #[test]
    fn saturated_router_has_zero_vjp_even_with_large_components() {
        let spec = HeadwiseMixtureSpec::new([1, 1, 1, 2]).unwrap();
        let large = 2f32.powi(120);
        for logits in [
            [-f32::MAX, f32::MAX],
            [-f32::MAX, f32::MAX / 4.],
            [-f32::MAX / 4., f32::MAX],
            [-128., f32::MIN_POSITIVE],
            [-f32::MIN_POSITIVE, 128.],
        ] {
            let forward = HeadwiseMixtureForward::new(spec, &[0., large], &logits).unwrap();
            assert_eq!(forward.weights(), [0., 1.]);
            assert_eq!(forward.output(), [large]);
            let gradient = forward.backward(&[1.]).unwrap();
            assert_eq!(gradient.input, [0., 1.]);
            assert_eq!(gradient.logits, [0., 0.]);
        }
        // A small but representable mass still matters to a large component.
        let forward = HeadwiseMixtureForward::new(spec, &[0., large], &[-40., 40.]).unwrap();
        let gradient = forward.backward(&[1.]).unwrap();
        assert!(forward.weights()[0] > 0.);
        assert!(gradient.logits[0] < -1. && gradient.logits[1] > 1.);
    }

    #[test]
    fn nonfinite_and_shape_mismatches_are_not_silently_ignored() {
        let s = HeadwiseMixtureSpec::new([1, 1, 1, 2]).unwrap();
        assert!(HeadwiseMixtureForward::new(s, &[1., f32::NAN], &[0., 0.]).is_err());
        assert!(HeadwiseMixtureForward::new(s, &[1., 2.], &[0., f32::INFINITY]).is_err());
        assert!(HeadwiseMixtureForward::new(s, &[1.], &[0., 0.]).is_err());
        let f = HeadwiseMixtureForward::new(s, &[1., 2.], &[0., 0.]).unwrap();
        assert!(f.backward(&[f32::NAN]).is_err());
        assert!(f.backward(&[]).is_err());
        let gradient = f.backward(&[f32::MAX]).unwrap();
        assert_eq!(gradient.input, [f32::MAX / 2.; 2]);
        assert_eq!(gradient.logits, [-f32::MAX / 4., f32::MAX / 4.]);
    }

    #[test]
    fn wide_centering_keeps_finite_vjps_and_removes_identical_components() {
        let s = HeadwiseMixtureSpec::new([2, 1, 1, 3]).unwrap();
        let same = HeadwiseMixtureForward::new(s, &[f32::MAX; 6], &[-0.3, 0.2, 0.7]).unwrap();
        assert_eq!(same.backward(&[f32::MAX; 2]).unwrap().logits, [0.; 3]);
        let two = HeadwiseMixtureForward::new(
            HeadwiseMixtureSpec::new([1, 1, 1, 2]).unwrap(),
            &[1., 3.],
            &[0., 0.],
        )
        .unwrap();
        assert_eq!(
            two.backward(&[f32::MAX]).unwrap().logits,
            [-f32::MAX / 2., f32::MAX / 2.]
        );
        let overflow = HeadwiseMixtureForward::new(
            HeadwiseMixtureSpec::new([1, 1, 1, 2]).unwrap(),
            &[1., 10.],
            &[0., 0.],
        )
        .unwrap();
        assert!(overflow.backward(&[f32::MAX]).is_err());
    }

    #[test]
    fn centering_precedes_position_and_batch_reduction() {
        for shape in [[1, 1, 2, 2], [2, 1, 1, 2]] {
            let forward = HeadwiseMixtureForward::new(
                HeadwiseMixtureSpec::new(shape).unwrap(),
                &[f32::MAX, f32::MAX, 1., 2.],
                &[0., 0.],
            )
            .unwrap();
            assert_eq!(forward.output(), &[f32::MAX, 1.5]);
            let gradient = forward.backward(&[1., 1.]).unwrap();
            assert_eq!(gradient.input, [0.5; 4]);
            assert_eq!(gradient.logits, [-0.25, 0.25]);
        }
    }
}
