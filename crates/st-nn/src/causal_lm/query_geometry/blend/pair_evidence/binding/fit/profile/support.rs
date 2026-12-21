// SPDX-License-Identifier: AGPL-3.0-or-later
//! Attenuate a conditional router toward its pooled reference off support.
use super::*;

pub(super) fn check_routers(
    rows: usize,
    route: &[f64],
    routers: [[f64; 2]; 2],
    coordinates: &[f64],
) -> CausalLmResult<()> {
    check_coordinates(rows, Some(route))?;
    check_coordinates(rows, Some(coordinates))?;
    if !routers
        .as_flattened()
        .iter()
        .all(|v| (0.0..=1.0).contains(v))
    {
        return Err("expected two finite router endpoints in [0, 1] for each fit".into());
    }
    Ok(())
}

impl QueryGeometryBlend {
    /// Return the second curve's weight per row. Both routers must use
    /// the same route, curves and binding map. Only the extra displacement
    /// from pooled to conditional is attenuated.
    ///
    /// The two anchors are distinct calibration modes, not range limits.
    /// Each has triangular support with radius half their separation.
    /// Supply pre-binding coordinates, for example binding_source_affinities.
    /// Pass the result as the route with endpoints `[0., 1.]` to
    /// routed_binding_mix_logits. No target labels or batch statistics enter.
    pub fn supported_binding_mix_weights(
        &self,
        rows: usize,
        route: &[f64],
        pooled: [f64; 2],
        conditional: [f64; 2],
        coordinates: &[f64],
        anchors: [f64; 2],
    ) -> CausalLmResult<Vec<f64>> {
        self.pair_mass_logit_count(rows)?;
        check_routers(rows, route, [pooled, conditional], coordinates)?;
        let [lo, hi] = anchors;
        if !anchors.iter().all(|v| (0.0..=1.0).contains(v)) || hi - lo <= 1e-6 {
            return Err("expected ordered anchors in [0, 1] separated by more than 1e-6".into());
        }

        let radius = (hi - lo) * 0.5;
        Ok(route
            .iter()
            .zip(coordinates)
            .map(|(&x, &t)| {
                let distance = (t - lo).abs().min((t - hi).abs());
                let retain = (1. - distance / radius).max(0.);
                let base = MixWeight::routed(pooled, x);
                let full = MixWeight::routed(conditional, x);
                MixWeight::routed([base, full], retain)
            })
            .collect())
    }
}
