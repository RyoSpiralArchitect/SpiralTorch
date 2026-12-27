// SPDX-License-Identifier: AGPL-3.0-or-later
use super::{margin_with_scratch, PoincareError};

/// Repair only boundary and exterior rows, returning the number repaired.
/// Interior rows are bitwise unchanged, even closer to the boundary than
/// the target radius. This is not a geodesic update or a closed-ball clamp.
///
/// Use a private candidate buffer and discard it on error.
pub fn clip_chart_rows(
    coordinates: &mut [f32],
    width: usize,
    curvature: f32,
) -> Result<usize, PoincareError> {
    if width == 0 || coordinates.is_empty() {
        return Err(PoincareError::Shape);
    }
    if !coordinates.len().is_multiple_of(width) {
        return Err(PoincareError::Length);
    }
    if !curvature.is_finite() || curvature >= 0. {
        return Err(PoincareError::Curvature);
    }
    if coordinates.iter().any(|v| !v.is_finite()) {
        return Err(PoincareError::NonFinite);
    }
    let magnitude = -f64::from(curvature);
    let mut scratch = Vec::new();
    let mut repaired = 0;
    for row in coordinates.chunks_exact_mut(width) {
        let margin = margin_with_scratch(row, magnitude, &mut scratch);
        if margin > 0. {
            continue;
        }
        // 1 - margin = |curvature| * squared norm. Separate f32 rounding
        // of each component can push a boundary result back outside.
        let factor = (1. - 4. * f64::from(f32::EPSILON)) / (1. - margin).sqrt();
        for v in row.iter_mut() {
            *v = (f64::from(*v) * factor) as f32;
        }
        if margin_with_scratch(row, magnitude, &mut scratch) <= 0. {
            return Err(PoincareError::Domain);
        }
        repaired += 1;
    }
    Ok(repaired)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::poincare::chart_squared_distance;

    #[test]
    fn exact_interior_margin_including_signed_zero_survives() {
        let u = 2f32.powi(-24);
        let mut points = [
            1. - u,
            2f32.powi(-12) * (1. - u),
            2f32.powi(-12),
            u * (1. - u),
            -0.,
            0.,
            -0.,
            0.,
        ];
        let before = points.map(f32::to_bits);
        assert_eq!(clip_chart_rows(&mut points, 4, -1.), Ok(0));
        assert_eq!(before, points.map(f32::to_bits));
    }

    #[test]
    fn repair_is_radial_strict_and_idempotent() {
        for (k, repairs) in [
            (-0.25, 2),
            (-1., 3),
            (-4., 3),
            (-f32::MAX, 3),
            (-f32::from_bits(1), 1),
        ] {
            let mut rows = [0., 0., 3., -4., f32::MAX, -f32::MAX, 1., 0.];
            let before = rows;
            let (pairs, tail) = before.as_chunks::<2>();
            assert!(tail.is_empty());
            let expected = pairs
                .iter()
                .filter(|&r| chart_squared_distance(r, r, k) == Err(PoincareError::Domain))
                .count();
            assert_eq!(expected, repairs);
            assert_eq!(clip_chart_rows(&mut rows, 2, k), Ok(expected));
            for (p, q) in pairs.iter().zip(rows.as_chunks::<2>().0) {
                assert_eq!(chart_squared_distance(q, q, k), Ok(0.));
                if chart_squared_distance(p, p, k).is_ok() {
                    assert_eq!(p, q);
                } else {
                    let norm = f64::from(q[0]).hypot(f64::from(q[1])) * (-f64::from(k)).sqrt();
                    assert!((0.999999..1.).contains(&norm));
                    assert!((p[1] / p[0] - q[1] / q[0]).abs() < 3e-7);
                }
            }
            let once = rows.map(f32::to_bits);
            assert_eq!(clip_chart_rows(&mut rows, 2, k), Ok(0));
            assert_eq!(once, rows.map(f32::to_bits));
        }
    }

    #[test]
    fn subnormal_coordinates_on_an_interior_row_are_bit_preserved() {
        let t = f32::from_bits(1);
        let mut points = [t, -t, 2., -t];
        assert_eq!(clip_chart_rows(&mut points, 2, -1.), Ok(1));
        assert_eq!(points[..2], [t, -t]);
        assert_eq!(points[3], 0.);
        assert_eq!(
            chart_squared_distance(&points[2..], &points[2..], -1.),
            Ok(0.)
        );
    }

    #[test]
    fn boundary_takes_one_ulp_seriously_and_rejects_bad_inputs() {
        let mut x = [1f32.next_down(), 1., 1f32.next_up()];
        assert_eq!(clip_chart_rows(&mut x, 1, -1.), Ok(2));
        assert_eq!(x[0], 1f32.next_down());
        assert_eq!(x[1], x[2]);
        assert!(x[1] < x[0]);
        assert_eq!(clip_chart_rows(&mut x, 0, -1.), Err(PoincareError::Shape));
        assert_eq!(clip_chart_rows(&mut [], 1, -1.), Err(PoincareError::Shape));
        assert_eq!(clip_chart_rows(&mut x, 2, -1.), Err(PoincareError::Length));
        for v in [f32::INFINITY, f32::NEG_INFINITY, f32::NAN] {
            assert_eq!(
                clip_chart_rows(&mut [3., v], 1, -1.),
                Err(PoincareError::NonFinite)
            );
            assert_eq!(clip_chart_rows(&mut x, 1, v), Err(PoincareError::Curvature));
        }
    }
}
