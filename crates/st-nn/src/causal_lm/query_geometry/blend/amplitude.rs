// SPDX-License-Identifier: AGPL-3.0-or-later
//! Add a direction-dependent radial response to a trained amplitude selector.
use super::*;
use QueryValueAlignment::{Amplitude, RadialEven, RadialOdd};

impl QueryGeometryBlend {
    /// Append one zero-initialized coefficient per expert and head. The
    /// magnitude control ignores only the sign of x in the interaction.
    pub fn with_amplitude_interaction(&self, magnitude_only: bool) -> CausalLmResult<Self> {
        let Selector::Aligned(v, Amplitude) = &self.selector else {
            return Err("expected an amplitude value alignment selector".into());
        };
        let mode = if magnitude_only {
            RadialEven
        } else {
            RadialOdd
        };
        self.resize_amplitude(Selector::Aligned(v.clone(), mode))
    }

    /// Retain the current intercept, signed projection, V agreement and radius.
    pub fn without_amplitude_interaction(&self) -> CausalLmResult<Self> {
        let Selector::Aligned(v, RadialOdd | RadialEven) = &self.selector else {
            return Err("expected a radial interaction".into());
        };
        self.resize_amplitude(Selector::Aligned(v.clone(), Amplitude))
    }

    fn resize_amplitude(&self, selector: Selector) -> CausalLmResult<Self> {
        let n = self.experts[0].selector_count(&selector)?;
        let mut parameters = vec![0.; n];
        for (to, from) in parameters
            .chunks_exact_mut(selector.stride())
            .zip(self.parameters.chunks_exact(self.selector.stride()))
        {
            to[..4].copy_from_slice(&from[..4]);
        }
        Ok(Self {
            selector,
            parameters: Arc::new(parameters),
            experts: self.experts.clone(),
        })
    }
}

impl QueryGeometryBlendLoss {
    /// Train only the x*r or |x|*r slopes, freezing the parent amplitude model.
    pub fn step_amplitude_interaction_at_distance(
        &self,
        distance: f64,
    ) -> CausalLmResult<QueryGeometryBlend> {
        if !matches!(
            self.blend.selector,
            Selector::Aligned(_, RadialOdd | RadialEven)
        ) {
            return Err("interaction-only training requires a radial interaction".into());
        }
        self.step_last_column(distance)
    }
}
