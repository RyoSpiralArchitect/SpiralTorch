// SPDX-License-Identifier: AGPL-3.0-or-later
//! Let query radius change the response to signed key tilt, or give the
//! additive control an equally sized nonlinear radial term instead.
use super::*;

impl QueryGeometryBlend {
    /// Check the expanded parameter budget before allocating client input.
    pub fn quadratic_residual_count(&self) -> CausalLmResult<usize> {
        if self.selector != Selector::RadialTilt {
            return Err("quadratic residual requires a signed radial key blend".into());
        }
        Ok(self.experts[0].selector_count(&Selector::RadialInteraction)? / 4)
    }

    /// Append one coefficient per `[head, expert]` for radius * signed tilt.
    /// The matched control replaces only this term with radius squared.
    pub fn with_quadratic_residual(
        &self,
        slopes: &[f32],
        radius_squared: bool,
    ) -> CausalLmResult<Self> {
        if slopes.len() != self.quadratic_residual_count()? || !slopes.iter().all(|v| v.is_finite())
        {
            return Err("expected finite [heads,3] quadratic residual slopes".into());
        }
        let parameters = self
            .parameters
            .chunks_exact(3)
            .zip(slopes)
            .flat_map(|(p, &w)| [p[0], p[1], p[2], w])
            .collect();
        Ok(Self {
            selector: if radius_squared {
                Selector::RadialSquare
            } else {
                Selector::RadialInteraction
            },
            parameters: Arc::new(parameters),
            experts: self.experts.clone(),
        })
    }

    /// Keep the current intercept, radius and signed tilt columns.
    pub fn without_quadratic_residual(&self) -> CausalLmResult<Self> {
        if !matches!(
            self.selector,
            Selector::RadialInteraction | Selector::RadialSquare
        ) {
            return Err("expected a quadratic residual".into());
        }
        let parameters = self
            .parameters
            .chunks_exact(4)
            .flat_map(|p| [p[0], p[1], p[2]])
            .collect();
        Ok(Self {
            selector: Selector::RadialTilt,
            parameters: Arc::new(parameters),
            experts: self.experts.clone(),
        })
    }
}

impl QueryGeometryBlendLoss {
    /// Freeze all three original columns, including the signed key slope.
    pub fn step_quadratic_residual_at_distance(
        &self,
        distance: f64,
    ) -> CausalLmResult<QueryGeometryBlend> {
        if !matches!(
            self.blend.selector,
            Selector::RadialInteraction | Selector::RadialSquare
        ) {
            return Err("quadratic-only training requires a quadratic residual".into());
        }
        self.step_last_column(distance)
    }
}
