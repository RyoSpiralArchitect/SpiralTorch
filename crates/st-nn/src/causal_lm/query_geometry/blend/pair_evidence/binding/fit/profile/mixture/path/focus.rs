// SPDX-License-Identifier: AGPL-3.0-or-later
//! A bounded, direction-preserving coordinate for binding curves and routes.
use super::*;

impl QueryGeometryBlend {
    /// Normalize positions within the span and sharpen around its midpoint.
    /// For signed displacement d = 2q - 1, use s*d / (1 + (s-1)*abs(d)).
    /// The finite slope s >= 1 is measured in normalized coordinates.
    /// A slope of one gives the unmodified signed coordinate. To learn
    /// how much to sharpen, fit a path between the two resulting routes.
    pub fn binding_focus_coordinates(
        &self,
        rows: usize,
        positions: &[f64],
        span: [f64; 2],
        slope: f64,
    ) -> CausalLmResult<Vec<f64>> {
        self.pair_mass_logit_count(rows)?;
        if !slope.is_finite() || slope < 1. {
            return Err("expected a finite binding focus slope >= 1".into());
        }
        let mut q = profile_axis(PathAxis::Signed, rows, positions, span)?;
        if slope != 1. {
            for x in &mut q {
                // Evaluate from the nearer endpoint: (1 + d')/2 would
                // erase small positive coordinates on the low side.
                let den = 1. + (slope - 1.) * (2. * *x - 1.).abs();
                *x = if *x <= 0.5 {
                    *x / den
                } else {
                    1. - (1. - *x) / den
                };
            }
        }
        Ok(q)
    }
}
