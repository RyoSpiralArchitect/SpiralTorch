// SPDX-License-Identifier: AGPL-3.0-or-later
//! Interval comparison of tangent cosines on a fixed support anchor.
use super::{CausalLmResult, QuerySourceRule::TangentCosine, SourceVote};

#[derive(Clone, Copy, Debug)]
pub(super) struct AngularGuard {
    sin: f64,
    cos: f64,
}

impl AngularGuard {
    pub(super) fn new(max_turn: f64) -> CausalLmResult<Self> {
        if !(0.0..=std::f64::consts::PI).contains(&max_turn) {
            return Err("expected max_turn in radians between 0 and pi".into());
        }
        let (sin, cos) = max_turn.sin_cos();
        Ok(Self { sin, cos })
    }

    // cos(min(pi, acos(score) + max_turn)). Clamp before the cosine
    // starts to rise again; the upper endpoint follows by reflection.
    fn lower(self, score: f64) -> f64 {
        if score <= -self.cos {
            -1.
        } else {
            score * self.cos - (1. - score * score).sqrt() * self.sin
        }
    }

    pub(super) fn beats(self, preferred: f64, other: f64) -> bool {
        self.lower(preferred) + self.lower(-other) > f64::from(f32::EPSILON)
    }
}

impl SourceVote for AngularGuard {
    fn winner(
        self,
        o: &[f32],
        a: &[f32],
        b: &[f32],
        positive: &[f32],
        negative: &[f32],
    ) -> Option<usize> {
        let ap = TangentCosine.score(o, a, positive)?;
        let an = TangentCosine.score(o, a, negative)?;
        let bp = TangentCosine.score(o, b, positive)?;
        let bn = TangentCosine.score(o, b, negative)?;
        if self.beats(ap, an) && self.beats(bn, bp) {
            Some(0)
        } else if self.beats(bp, bn) && self.beats(an, ap) {
            Some(1)
        } else {
            None
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f64::consts::PI;

    #[test]
    fn endpoints_match_angle_space_including_saturation() {
        for invalid in [
            f64::NAN,
            f64::INFINITY,
            f64::NEG_INFINITY,
            -1e-12,
            PI + 1e-12,
        ] {
            assert!(AngularGuard::new(invalid).is_err());
        }
        for i in 0..=64 {
            let turn = i as f64 * PI / 64.;
            let guard = AngularGuard::new(turn).unwrap();
            for j in 0..=64 {
                let angle = j as f64 * PI / 64.;
                let score = angle.cos();
                assert!((guard.lower(score) - (angle + turn).min(PI).cos()).abs() < 1e-13);
                assert!((-guard.lower(-score) - (angle - turn).max(0.).cos()).abs() < 1e-13);
            }
        }
    }

    #[test]
    fn an_uncertain_candidate_vetoes_even_a_perfect_opponent() {
        let o = [1., 0., 0.];
        let p = [1., 1., 0.];
        let n = [1., -1., 0.];
        let a = [1., 0.005, 1.];
        let b = [1., -0.005, 1.];
        for (turn, expected) in [(0., Some(0)), (0.004, Some(0)), (0.005, None), (PI, None)] {
            let g = AngularGuard::new(turn).unwrap();
            assert_eq!(g.winner(&o, &a, &n, &p, &n), expected);
            assert_eq!(g.winner(&o, &p, &b, &p, &n), expected);
            assert_eq!(g.winner(&o, &a, &b, &p, &n), expected);
            assert_eq!(g.winner(&o, &b, &a, &p, &n), expected.map(|_| 1));
            assert_eq!(g.winner(&o, &a, &b, &n, &p), expected.map(|_| 1));
            assert_eq!(g.winner(&o, &a, &b, &n, &o), None);
        }
    }

    #[test]
    fn preserves_non_antipodal_preferences_and_strict_epsilon() {
        let g = AngularGuard::new(0.).unwrap();
        let eps = f64::from(f32::EPSILON);
        assert!(!g.beats(eps, 0.));
        assert!(g.beats(2. * eps, 0.));
        let o = [1., 0., 0.];
        let p = [1., 3., 4.];
        let n = [1., -3., 4.];
        for (a, b) in [(p, n), (n, p), (p, p), (o, n)] {
            assert_eq!(
                g.winner(&o, &a, &b, &p, &n),
                TangentCosine.winner(&o, &a, &b, &p, &n)
            );
        }
        // The labels are separated by 2 * asin(0.6) radians.
        assert_eq!(
            AngularGuard::new(0.64).unwrap().winner(&o, &p, &n, &p, &n),
            Some(0)
        );
        assert_eq!(
            AngularGuard::new(0.65).unwrap().winner(&o, &p, &n, &p, &n),
            None
        );
    }
}
