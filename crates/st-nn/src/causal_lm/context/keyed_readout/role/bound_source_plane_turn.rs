//! Rotate the stored gains, never the vocabulary scores or the prompt-dependent basis.
use super::*;

fn turn(g: [f32; 2], turns: f64) -> CausalLmResult<[f32; 2]> {
    if !(-0.5..=0.5).contains(&turns) {
        return Err("source-plane turn must be finite and within half a revolution".into());
    }
    let [a, b] = g;
    if turns == 0. || g == [0.; 2] {
        return Ok(g);
    }
    // Signed permutations avoid a sine residual even for subnormal gains.
    let next = if turns == 0.25 {
        [-b, a]
    } else if turns == -0.25 {
        [b, -a]
    } else if turns.abs() == 0.5 {
        [-a, -b]
    } else {
        let (s, c) = libm::sincos(turns * std::f64::consts::TAU);
        let (x, y) = (f64::from(a), f64::from(b));
        [(c * x - s * y) as f32, (s * x + c * y) as f32]
    };
    if next.iter().any(|v| v.abs() > StoredSourcePlane::MAX_GAIN) {
        return Err("rotated source-plane gain exceeds the stored limit".into());
    }
    let len = |[x, y]: [f32; 2]| libm::hypot(f64::from(x), f64::from(y));
    let original = len(g);
    if (len(next) - original).abs() > 2. * f64::from(f32::EPSILON) * original {
        return Err(
            "source-plane turn cannot preserve the stored gain norm at f32 precision".into(),
        );
    }
    Ok(next)
}

impl NativeCausalLmBoundRoleArtifact {
    /// Stored coordinates, in common then cue-routed order, before any inference policy.
    pub fn source_plane_gains(&self) -> Option<[f32; 2]> {
        self.payload
            .source_plane
            .map(|p| p.gain_bits.map(f32::from_bits))
    }
    /// Return a deployable copy with its joint gain vector rotated by a signed
    /// fraction of one revolution. Positive turns exchange common for routed.
    /// The stored length is preserved to 2*f32::EPSILON relative; out-of-range
    /// and unrepresentable rotations fail rather than clipping. This does not
    /// promise constant logit distance or change any later decoding decision's rule.
    pub fn with_source_plane_turn(&self, turns: f64) -> CausalLmResult<Self> {
        let plane = self.payload.source_plane.ok_or("missing source plane")?;
        if plane.policy != CausalLmSourcePlanePolicy::Joint {
            return Err("source-plane turn requires the joint inference policy".into());
        }
        self.with_plane_gains(turn(plane.gain_bits.map(f32::from_bits), turns)?)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn cardinals_are_exact_and_unrepresentable_turns_are_not_clipped() {
        let g = [-0.0, f32::from_bits(1)];
        let q = turn(g, 0.25).unwrap();
        assert_eq!(q.map(f32::to_bits), [-g[1], g[0]].map(f32::to_bits));
        assert_eq!(
            turn(q, -0.25).unwrap().map(f32::to_bits),
            g.map(f32::to_bits)
        );
        assert_eq!(turn(g, -0.5).unwrap(), turn(g, 0.5).unwrap());
        assert_eq!(turn(g, -0.).unwrap().map(f32::to_bits), g.map(f32::to_bits));
        assert!(turn([f32::from_bits(1), 0.], 0.125).is_err());
        assert!(turn([64., 64.], 0.125).is_err());
        for bad in [f64::NAN, f64::NEG_INFINITY, 0.501] {
            assert!(turn([0.; 2], bad).is_err());
        }
    }
    #[test]
    fn positive_turn_has_the_documented_orientation() {
        let g = turn([2., 0.], 0.125).unwrap();
        assert_eq!(g, [std::f32::consts::SQRT_2; 2]);
        let g = turn([0., 2.], 0.125).unwrap();
        assert_eq!(g, [-std::f32::consts::SQRT_2, std::f32::consts::SQRT_2]);
    }
}
