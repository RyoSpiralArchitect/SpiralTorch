//! Rotate the stored gains, never the vocabulary scores or the prompt-dependent basis.
use super::*;

fn turn(g: [f32; 2], turns: f64) -> CausalLmResult<[f32; 2]> {
    if !(-0.5..=0.5).contains(&turns) {
        return Err("source-plane turn must be finite and within half a revolution".into());
    }
    if turns == 0. || g == [0.; 2] {
        return Ok(g);
    }
    // Reduce around an exact signed permutation, including at the box faces.
    let quarter = (turns * 4.).round();
    let [x, y] = g.map(f64::from);
    let [a, b] = match quarter as i32 {
        1 => [-y, x],
        -1 => [y, -x],
        2 | -2 => [-x, -y],
        _ => [x, y],
    };
    let remainder = turns - quarter * 0.25;
    if remainder == 0. {
        return Ok([a as f32, b as f32]);
    }
    // Compare the displacement to the available room *before* adding it.
    // At 64 even a nonzero outward move can round back to 64 in f64.
    let (s, c) = libm::sincos(remainder * std::f64::consts::PI);
    let da = -2. * s * (a * s + b * c);
    let db = 2. * s * (a * c - b * s);
    let cap = f64::from(StoredSourcePlane::MAX_GAIN);
    if da > cap - a || da < -cap - a || db > cap - b || db < -cap - b {
        return Err("rotated source-plane gain exceeds the stored limit".into());
    }
    let target = [a + da, b + db];
    let next = target.map(|v| v as f32);
    let error = libm::hypot(
        f64::from(next[0]) - target[0],
        f64::from(next[1]) - target[1],
    );
    if next == g || error > 2. * f64::from(f32::EPSILON) * libm::hypot(a, b) {
        return Err("source-plane turn is not representable at the stored precision".into());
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
    /// The stored vector must match the rotated target within two f32 epsilons
    /// of its original length. A nonzero turn of a nonzero vector must move it.
    /// Out-of-range and unrepresentable turns fail rather than clipping. This does not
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
        // Same stored norm, wrong direction: the nearest f32 vector did not move.
        assert!(turn([f32::from_bits(1), 0.], 0.0625).is_err());
        // This one moves to [0,u] with the right length, but not the requested angle.
        assert!(turn([f32::from_bits(1), 0.], 0.1875).is_err());
        assert_ne!(turn([1., 0.], 1e-12).unwrap(), [1., 0.]);
        assert_eq!(
            turn([-0., 0.], 0.0625).unwrap().map(f32::to_bits),
            [-0.0f32, 0.].map(f32::to_bits)
        );
        assert!(turn([64., 64.], 0.125).is_err());
        assert!(turn([64., 1.], -1e-8).is_err());
        assert!(turn([-64., 1.], 1e-8).is_err());
        assert!(turn([64., 1.], 1e-8).is_ok());
        let edge = [64., 2_f32.powi(-20)];
        assert!(turn(edge, -1e-9).is_err());
        assert!(turn(edge, 0.25 - 1e-9).is_err());
        assert!(turn(edge, 0.25 + 1e-9).is_ok());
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
