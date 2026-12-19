// SPDX-License-Identifier: AGPL-3.0-or-later
//! Joint rotation of all non-unitary directions of a small complex chart.
use super::{ProjectivePlane, ProjectivePlaneError, Sum};
use thiserror::Error;

const MAX_ROWS: usize = 12;
type Matrix = [[f64; MAX_ROWS]; MAX_ROWS];

#[derive(Debug, Error, PartialEq)]
pub enum ProjectiveTangentError {
    #[error(transparent)]
    Plane(#[from] ProjectivePlaneError),
    #[error("joint projective rotation requires 4 to 12 real rows")]
    Rows,
    #[error("expected max_norm in (0, 1] radians")]
    Norm,
}

/// Orthogonal projection onto the skew generators that anticommute with
/// complex multiplication by i. The complementary unitary motion preserves
/// projective distances. Parameter rows include the affine intercept.
#[derive(Clone, Copy, Debug)]
pub struct ProjectiveTangent {
    shape: [usize; 2],
}

impl ProjectiveTangent {
    pub fn new(shape: [usize; 2]) -> Result<Self, ProjectiveTangentError> {
        if !(4..=MAX_ROWS).contains(&shape[0]) {
            return Err(ProjectiveTangentError::Rows);
        }
        ProjectivePlane::new(shape, [1, 2])?;
        Ok(Self { shape })
    }

    /// The two generators rotate complementary pairs of rows. Splitting
    /// the angle equally makes this a unit Frobenius norm generator with
    /// the same projective effect as the original coordinate rotation.
    fn basis(self) -> impl Iterator<Item = [([usize; 2], f64); 2]> {
        ProjectivePlane::canonical_axes(self.shape[0])
            .expect("validated complex chart")
            .map(|[a, b]| {
                let sign = if b % 2 == 0 { 0.5 } else { -0.5 };
                [([a, b], 0.5), ([a - 1, b ^ 1], sign)]
            })
    }

    /// One derivative per canonical plane, in canonical_axes order.
    pub fn gradients(self, p: &[f32], grad: &[f32]) -> Result<Vec<f32>, ProjectiveTangentError> {
        if p.len() != self.shape[0] * self.shape[1] || grad.len() != p.len() {
            return Err(ProjectivePlaneError::Length.into());
        }
        if !p.iter().chain(grad).all(|x| x.is_finite()) {
            return Err(ProjectivePlaneError::NonFinite.into());
        }
        self.basis()
            .map(|basis| {
                let mut sum = Sum::default();
                for (axes, scale) in basis {
                    ProjectivePlane::new(self.shape, axes)?.add_gradient(p, grad, scale, &mut sum);
                }
                let g = sum.into_f32();
                if !g.is_finite() {
                    return Err(ProjectivePlaneError::NonFinite.into());
                }
                Ok(g)
            })
            .collect()
    }

    /// Apply exp(A) once, not a product of ordered Givens rotations.
    /// The L2 norm of the coefficients equals the Frobenius norm of A.
    pub fn rotated(
        self,
        p: &[f32],
        angles: &[f32],
        max_norm: f64,
    ) -> Result<Vec<f32>, ProjectiveTangentError> {
        self.apply(p, angles, max_norm, false)
    }

    /// Move a specified distance along the negative gradient. Unlike
    /// clipping an SGD step, normalize *before* rounding the coefficients.
    /// A zero gradient has no direction and keeps the original chart.
    pub fn descent(
        self,
        p: &[f32],
        gradient: &[f32],
        length: f64,
    ) -> Result<Vec<f32>, ProjectiveTangentError> {
        self.apply(p, gradient, length, true)
    }

    fn apply(
        self,
        p: &[f32],
        angles: &[f32],
        max_norm: f64,
        descent: bool,
    ) -> Result<Vec<f32>, ProjectiveTangentError> {
        let [n, stride] = self.shape;
        if !(max_norm > 0. && max_norm <= 1.) {
            return Err(ProjectiveTangentError::Norm);
        }
        if p.len() != n * stride || angles.len() != (n / 2) * (n / 2 - 1) {
            return Err(ProjectivePlaneError::Length.into());
        }
        if !angles.iter().chain(p).all(|x| x.is_finite()) {
            return Err(ProjectivePlaneError::NonFinite.into());
        }
        let norm = angles
            .iter()
            .map(|&x| f64::from(x).powi(2))
            .sum::<f64>()
            .sqrt();
        if norm == 0. {
            return Ok(p.to_vec());
        }
        let scale = if descent {
            -max_norm / norm
        } else {
            (max_norm / norm).min(1.)
        };
        let mut generator = [[0.; MAX_ROWS]; MAX_ROWS];
        for (basis, &angle) in self.basis().zip(angles) {
            for ([a, b], weight) in basis {
                let v = weight * f64::from(angle) * scale;
                generator[b][a] = v;
                generator[a][b] = -v;
            }
        }
        let change = exp_minus_identity(&generator, n);
        let mut out = p.to_vec();
        let mut sum = Sum::default();
        for (i, row) in change[..n].iter().enumerate() {
            for col in 0..stride {
                let index = i * stride + col;
                sum.clear();
                sum.add(f64::from(p[index]));
                for (j, &v) in row[..n].iter().enumerate() {
                    sum.product(v, f64::from(p[j * stride + col]));
                }
                let value = sum.total() as f32;
                if !value.is_finite() {
                    return Err(ProjectivePlaneError::NonFinite.into());
                }
                out[index] = value;
            }
        }
        Ok(out)
    }
}

// Horner evaluation omits the identity so small diagonal changes survive.
// ||A||_F <= 1 bounds the Taylor remainder by e / 19! before rounding.
fn exp_minus_identity(a: &Matrix, n: usize) -> Matrix {
    let mut result = [[0.; MAX_ROWS]; MAX_ROWS];
    for order in (1..=18).rev() {
        let mut next = [[0.; MAX_ROWS]; MAX_ROWS];
        for (i, row) in a[..n].iter().enumerate() {
            for (j, slot) in next[i][..n].iter_mut().enumerate() {
                let product = row[..n]
                    .iter()
                    .zip(&result)
                    .map(|(&x, y)| x * y[j])
                    .sum::<f64>();
                *slot = (row[j] + product) / f64::from(order);
            }
        }
        result = next;
    }
    result
}

#[cfg(test)]
mod tests {
    use super::*;

    fn dot(p: &[f32], g: &[f32]) -> f64 {
        p.iter()
            .zip(g)
            .map(|(&x, &y)| f64::from(x) * f64::from(y))
            .sum()
    }

    #[test]
    fn each_tangent_is_a_normalized_horizontal_lift() {
        let op = ProjectiveTangent::new([6, 3]).unwrap();
        let p: Vec<f32> = (0..18).map(|i| (i as f32 * 0.7).sin()).collect();
        let g: Vec<f32> = (0..18).map(|i| (i as f32 * 0.35).cos()).collect();
        let slopes = op.gradients(&p, &g).unwrap();
        for (i, &slope) in slopes.iter().enumerate() {
            let at = |angle| {
                let mut v = [0.; 6];
                v[i] = angle;
                op.rotated(&p, &v, 1.).unwrap()
            };
            let h = 1. / 128.;
            let numerical = (dot(&at(h), &g) - dot(&at(-h), &g)) / (2. * f64::from(h));
            assert!((numerical - f64::from(slope)).abs() < 3e-5);
            let axes = ProjectivePlane::canonical_axes(6).unwrap().nth(i).unwrap();
            let single = ProjectivePlane::new([6, 3], axes)
                .unwrap()
                .rotated(&p, 0.75)
                .unwrap();
            let joint = at(0.75);
            let imaginary = |rows: &[f32]| {
                rows.as_chunks::<6>()
                    .0
                    .iter()
                    .map(|r| f64::from(r[0]) * f64::from(r[4]) - f64::from(r[3]) * f64::from(r[1]))
                    .sum::<f64>()
            };
            assert!((imaginary(&single) - imaginary(&joint)).abs() < 3e-7);
        }
    }

    #[test]
    fn normalized_descent_is_scale_invariant_even_for_subnormals() {
        let op = ProjectiveTangent::new([4, 1]).unwrap();
        let p = [-0., 1., 2., 3.];
        let expected = op.rotated(&p, &[-1., 1.], 0.25).unwrap();
        for g in [f32::from_bits(1), 0.125, 1., f32::MAX] {
            assert_eq!(op.descent(&p, &[g, -g], 0.25).unwrap(), expected);
        }
        assert_eq!(
            op.descent(&p, &[0.; 2], 0.25).unwrap()[0].to_bits(),
            (-0f32).to_bits()
        );
        assert!(op.descent(&p, &[1., 0.], f64::NAN).is_err());
        assert!(op.descent(&p, &[1., 0.], 1.01).is_err());
        assert!(op.descent(&p, &[1.], 0.25).is_err());
    }

    #[test]
    fn overlapping_planes_preserve_gram_and_reverse_in_one_step() {
        for d in (4..=12).step_by(2) {
            let op = ProjectiveTangent::new([d, d]).unwrap();
            let eye: Vec<_> = (0..d * d)
                .map(|i| if i % (d + 1) == 0 { 1. } else { 0. })
                .collect();
            let v: Vec<_> = (0..(d / 2) * (d / 2 - 1)).map(|i| i as f32 + 1.).collect();
            let forward = op.rotated(&eye, &v, 1.).unwrap();
            let back = op
                .rotated(&forward, &v.iter().map(|x| -x).collect::<Vec<_>>(), 1.)
                .unwrap();
            assert_ne!(forward, eye);
            assert_eq!(
                forward,
                op.rotated(&eye, &v.iter().map(|x| x * 2.).collect::<Vec<_>>(), 1.)
                    .unwrap()
            );
            for (i, row) in forward.chunks_exact(d).enumerate() {
                for (j, other) in forward.chunks_exact(d).enumerate() {
                    let target = eye[i * d + j];
                    assert!((dot(row, other) - f64::from(target)).abs() < 2e-7);
                    assert!((back[i * d + j] - target).abs() < 2e-7);
                }
            }
        }
    }

    #[test]
    fn unitary_motion_cancels_even_before_narrowing_and_invalid_steps_fail() {
        let op = ProjectiveTangent::new([4, 1]).unwrap();
        // The large equal single-plane derivatives cancel in the projection.
        let aligned = ProjectiveTangent::new([4, 2]).unwrap();
        let rows = [f32::MAX, 0., 0., f32::MAX, 0., 0., 0., 0.];
        assert_eq!(
            aligned
                .gradients(&rows, &[0., 0., 0., 0., 2., 0., 0., 2.])
                .unwrap(),
            [0., 0.]
        );
        let p = [f32::MAX, f32::MAX, 0., 0.];
        assert_eq!(
            op.gradients(&p, &[0., 0., 2., 2.]).unwrap_err(),
            ProjectiveTangentError::Plane(ProjectivePlaneError::NonFinite)
        );
        let q = [f32::MAX, 0., 0., 0.];
        let g = [0., 1., 0., 0.];
        assert_eq!(op.gradients(&q, &g).unwrap(), [0., 0.]);
        let z = [-0., 1., -2., 3.];
        assert_eq!(
            op.rotated(&z, &[0.; 2], 1.).unwrap()[0].to_bits(),
            (-0f32).to_bits()
        );
        for rows in [2, 3, 5, 14] {
            assert!(ProjectiveTangent::new([rows, 1]).is_err());
        }
        for bad in [0., -1., 1.001, f64::INFINITY, f64::NAN] {
            assert!(op.rotated(&z, &[0.; 2], bad).is_err());
        }
        assert!(op.gradients(&z, &[0.; 3]).is_err());
        assert!(op.gradients(&z, &[f32::NAN; 4]).is_err());
        assert!(op.rotated(&z, &[0.; 1], 1.).is_err());
        assert!(op.rotated(&z, &[f32::NAN; 2], 1.).is_err());
        assert!(op.rotated(&[f32::MAX; 4], &[1., 0.], 1.).is_err());
    }
}
