//! Inference- and training-compatible gain dilation, independent of cue scope.
use super::*;

fn scaled(g: [f32; 2], factor: f64) -> CausalLmResult<[f32; 2]> {
    if !factor.is_finite() || factor < 0. {
        return Err("source-plane scale must be finite and nonnegative".into());
    }
    if factor == 1. {
        return Ok(g);
    }
    if factor == 0. {
        return Ok([0.; 2]);
    }
    let mut next = [0.; 2];
    for (dest, x) in next.iter_mut().zip(g) {
        let ideal = f64::from(x) * factor;
        if !ideal.is_finite() || ideal.abs() > f64::from(StoredSourcePlane::MAX_GAIN) {
            return Err("scaled source-plane gain exceeds the stored limit".into());
        }
        let rounded = ideal as f32;
        // Do not silently drop the smaller axis even when the total norm is unchanged.
        if (x != 0. && rounded == 0.)
            || (f64::from(rounded) - ideal).abs() > 2. * f64::from(f32::EPSILON) * ideal.abs()
        {
            return Err("source-plane scale cannot preserve a coordinate at f32 precision".into());
        }
        *dest = rounded;
    }
    Ok(next)
}

impl NativeCausalLmBoundRoleArtifact {
    /// Dilate both joint gains along their existing ray. No logits are scaled
    /// and neither the residual role, inference scope nor later decisions change.
    /// A positive factor must preserve every nonzero coordinate to 2*f32::EPSILON
    /// relative precision. Zero clears the gains without removing their trainable slot.
    pub fn with_source_plane_scale(&self, factor: f64) -> CausalLmResult<Self> {
        let plane = self.payload.source_plane.ok_or("missing source plane")?;
        if plane.policy != CausalLmSourcePlanePolicy::Joint {
            return Err("source-plane scale requires the joint inference policy".into());
        }
        self.with_plane_gains(scaled(plane.gain_bits.map(f32::from_bits), factor)?)
    }
    pub fn source_plane_scope(&self) -> Option<CausalLmSourcePlaneScope> {
        self.payload.source_plane.map(|p| p.scope)
    }
    /// Limit only the source plane to the two exact input cue IDs. The existing
    /// continuous route still controls the warm model; no output ID is excluded.
    pub fn with_source_plane_scope(&self, scope: CausalLmSourcePlaneScope) -> CausalLmResult<Self> {
        let mut p = self.payload.clone();
        p.source_plane.as_mut().ok_or("missing source plane")?.scope = scope;
        p.schema = p.schema().to_owned();
        Self::admit(p)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn radial_scale_preserves_each_coordinate_and_rejects_clipping_or_underflow() {
        let tiny = f32::from_bits(1);
        assert_eq!(
            scaled([tiny, -0.], 2.).unwrap().map(f32::to_bits),
            [2, (-0.0_f32).to_bits()]
        );
        assert_eq!(
            scaled([-0., tiny], 1.).unwrap().map(f32::to_bits),
            [(-0.0_f32).to_bits(), 1]
        );
        assert_eq!(scaled([-0., -3.], -0.).unwrap().map(f32::to_bits), [0, 0]);
        assert_eq!(scaled([1.25, -0.5], 2.).unwrap(), [2.5, -1.]);
        assert!(scaled([32.5, tiny], 2.).is_err());
        assert!(scaled([1., tiny], 0.5).is_err());
        assert!(scaled([1., tiny], f64::from_bits(1)).is_err());
        assert!(scaled([32., 0.], f64::MAX).is_err());
        for n in [-1., f64::NAN, f64::INFINITY] {
            assert!(scaled([0.; 2], n).is_err());
        }
    }
}
