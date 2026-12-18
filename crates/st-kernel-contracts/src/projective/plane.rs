// SPDX-License-Identifier: AGPL-3.0-or-later
//! Givens rotations of two affine output rows, including their intercepts.
//! The radial ball map commutes with real orthogonal transformations.
//! Folding a rotation into the chart avoids any extra work at decode time.
use super::Sum;
use thiserror::Error;

#[derive(Debug, Error, PartialEq)]
pub enum ProjectivePlaneError {
    #[error("expected an even number of nonempty rows and axes in distinct complex pairs")]
    Axes,
    #[error("projective plane exceeds portable addressing")]
    Overflow,
    #[error("incorrect projective plane parameter or gradient length")]
    Length,
    #[error("non-finite projective plane value, angle or result")]
    NonFinite,
}

#[derive(Clone, Copy, Debug)]
pub struct ProjectivePlane {
    offsets: [usize; 2],
    stride: usize,
    len: usize,
}

impl ProjectivePlane {
    /// One representative of each cross-component coordinate rotation,
    /// in ascending axis order. Common unitary changes preserve the chord:
    /// rotating both real and imaginary rows by the same angle is unitary,
    /// as is rotating the two crossed planes by opposite angles.
    pub fn canonical_axes(
        rows: usize,
    ) -> Result<impl Iterator<Item = [usize; 2]>, ProjectivePlaneError> {
        if rows < 4 || !rows.is_multiple_of(2) {
            return Err(ProjectivePlaneError::Axes);
        }
        Ok((1..rows)
            .step_by(2)
            .flat_map(move |a| (a + 1..rows).map(move |b| [a, b])))
    }

    /// Real axes are zero-based in the interleaved chart. Rotating within
    /// a single complex component would only change a shared phase.
    pub fn new(
        [rows, stride]: [usize; 2],
        [a, b]: [usize; 2],
    ) -> Result<Self, ProjectivePlaneError> {
        if stride == 0 || !rows.is_multiple_of(2) || a >= rows || b >= rows || a / 2 == b / 2 {
            return Err(ProjectivePlaneError::Axes);
        }
        let len = super::count(&[rows, stride]).map_err(|_| ProjectivePlaneError::Overflow)?;
        Ok(Self {
            offsets: [a * stride, b * stride],
            stride,
            len,
        })
    }

    fn validate(self, p: &[f32]) -> Result<(), ProjectivePlaneError> {
        if p.len() != self.len {
            return Err(ProjectivePlaneError::Length);
        }
        if p.iter().any(|x| !x.is_finite()) {
            return Err(ProjectivePlaneError::NonFinite);
        }
        Ok(())
    }

    /// Left multiply rows (a,b) by `[[cos,-sin],[sin,cos]]`. Angles in radians.
    pub fn rotated(self, p: &[f32], angle: f64) -> Result<Vec<f32>, ProjectivePlaneError> {
        self.validate(p)?;
        if !angle.is_finite() {
            return Err(ProjectivePlaneError::NonFinite);
        }
        let mut next = p.to_vec();
        if angle == 0. {
            return Ok(next);
        }
        let [a, b] = self.offsets;
        let (s, c) = angle.sin_cos();
        for j in 0..self.stride {
            let x = f64::from(p[a + j]);
            let y = f64::from(p[b + j]);
            next[a + j] = (c * x - s * y) as f32;
            next[b + j] = (s * x + c * y) as f32;
            if !next[a + j].is_finite() || !next[b + j].is_finite() {
                return Err(ProjectivePlaneError::NonFinite);
            }
        }
        Ok(next)
    }

    /// Derivative at zero of the loss under an additional rotation.
    /// Accumulate the two products separately so cancellation between
    /// large coefficients cannot erase a small angular signal.
    pub fn angular_gradient(self, p: &[f32], grad: &[f32]) -> Result<f32, ProjectivePlaneError> {
        let mut sum = Sum::default();
        self.validate(p)?;
        self.validate(grad)?;
        self.add_gradient(p, grad, 1., &mut sum);
        let v = sum.into_f32();
        v.is_finite()
            .then_some(v)
            .ok_or(ProjectivePlaneError::NonFinite)
    }

    /// Accumulate from arrays validated once for this chart shape.
    pub(super) fn add_gradient(self, p: &[f32], grad: &[f32], scale: f64, sum: &mut Sum) {
        let [a, b] = self.offsets;
        for j in 0..self.stride {
            sum.add(scale * f64::from(p[a + j]) * f64::from(grad[b + j]));
            sum.add(-scale * f64::from(p[b + j]) * f64::from(grad[a + j]));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f64::consts::FRAC_PI_4;

    #[test]
    fn canonical_planes_cover_both_kinds_of_unitary_equivalence() {
        assert!(ProjectivePlane::canonical_axes(2).is_err());
        assert!(ProjectivePlane::canonical_axes(5).is_err());
        let planes = ProjectivePlane::canonical_axes(6)
            .unwrap()
            .collect::<Vec<_>>();
        assert_eq!(planes, [[1, 2], [1, 3], [1, 4], [1, 5], [3, 4], [3, 5]]);
        // Two points as columns, with the homogeneous coordinate fixed.
        let p = [1., 2., -3., 0.5, 0.25, 4., 1., -2., 3., 1., 0.5, -1.];
        let distance = |axes, angle| {
            let rotated = ProjectivePlane::new([6, 2], axes)
                .unwrap()
                .rotated(&p, angle)
                .unwrap();
            let column = |i: usize| {
                [1., 0.]
                    .into_iter()
                    .chain(rotated.iter().skip(i).step_by(2).copied().map(f64::from))
                    .collect::<Vec<_>>()
            };
            super::super::complex_projective_chord_squared(&column(0), &column(1)).unwrap()
        };
        for [a, b] in planes {
            let other = [a - 1, b ^ 1];
            for angle in [-0.625, 0.25] {
                let equivalent = if b % 2 == 1 { -angle } else { angle };
                assert!((distance([a, b], angle) - distance(other, equivalent)).abs() < 2e-7);
            }
        }
    }

    #[test]
    fn rotation_preserves_real_gram_and_reverses_with_axes() {
        let p = [1., -2., 3., 1., -0., 0.5, 0.25, 0.75];
        let r = ProjectivePlane::new([4, 2], [1, 3]).unwrap();
        let inverse = ProjectivePlane::new([4, 2], [3, 1]).unwrap();
        let q = r.rotated(&p, FRAC_PI_4).unwrap();
        assert_eq!(q, inverse.rotated(&p, -FRAC_PI_4).unwrap());
        assert_eq!(q[4].to_bits(), (-0f32).to_bits());
        assert_eq!(r.rotated(&p, -0.).unwrap()[4].to_bits(), (-0f32).to_bits());
        for i in 0..2 {
            for j in 0..2 {
                let gram = |v: &[f32]| v.chunks(2).map(|row| row[i] * row[j]).sum::<f32>();
                assert!((gram(&q) - gram(&p)).abs() < 2e-6);
            }
        }
        let grad = [-2., 1., 0.5, -0.5, 0., 0., 1., -2.];
        let g = r.angular_gradient(&q, &grad).unwrap();
        assert_eq!(g, -inverse.angular_gradient(&q, &grad).unwrap());
        let dot = |t| {
            r.rotated(&p, t)
                .unwrap()
                .iter()
                .zip(grad)
                .map(|(&x, y)| f64::from(x) * f64::from(y))
                .sum::<f64>()
        };
        let h = 1. / 256.;
        assert!(((dot(FRAC_PI_4 + h) - dot(FRAC_PI_4 - h)) / (2. * h) - f64::from(g)).abs() < 1e-4);
    }

    #[test]
    fn angular_signal_survives_cancellation_and_rejects_overflow() {
        use ProjectivePlaneError::*;
        let r = ProjectivePlane::new([4, 3], [0, 2]).unwrap();
        let mut p = [0.; 12];
        p[..3].copy_from_slice(&[f32::MAX, 1., -f32::MAX]);
        assert_eq!(r.angular_gradient(&p, &[1.; 12]), Ok(1.));
        p[2] = f32::MAX;
        assert_eq!(r.angular_gradient(&p, &[1.; 12]), Err(NonFinite));
        p[6] = f32::MAX;
        assert_eq!(r.rotated(&p, FRAC_PI_4), Err(NonFinite));
        assert_eq!(r.rotated(&p, f64::INFINITY), Err(NonFinite));
        assert_eq!(r.angular_gradient(&p, &[]), Err(Length));
        p[11] = f32::NAN;
        assert_eq!(r.rotated(&p, 0.), Err(NonFinite));
        for (shape, axes) in [
            ([3, 1], [0, 2]),
            ([4, 0], [0, 2]),
            ([4, 1], [1, 1]),
            ([4, 1], [0, 1]),
            ([4, 1], [0, 4]),
        ] {
            assert_eq!(ProjectivePlane::new(shape, axes).unwrap_err(), Axes);
        }
        assert_eq!(
            ProjectivePlane::new([4, usize::MAX], [0, 2]).unwrap_err(),
            Overflow
        );
    }
}
