//! Fit only the length of a fixed stored ray on first-decision training examples.
use super::*;
use crate::causal_lm::sum::Sum;
use std::collections::HashSet;
#[path = "bound_source_radius_cohort.rs"]
mod cohort;
pub use cohort::{
    CausalLmSourceRadiusCohortReport, CausalLmSourceRadiusCohortUpdate, CausalLmSourceRadiusMember,
};

#[derive(Debug, Serialize)]
pub struct CausalLmSourceRadiusReport {
    pub schema: &'static str,
    pub parent_id: String,
    pub deployed_id: String,
    pub preparation_ids: Vec<String>,
    pub max_scale: f64,
    pub l2: f64,
    pub proposed_scale: f64,
    pub deployed_scale: f64,
    pub derivative_at_one: f64,
    pub derivative_at_proposal: f64,
    pub before_nll: f64,
    pub trial_nll: f64,
    pub trial_penalty: f64,
    pub status: CausalLmPairedRoleCommonStatus,
}
pub struct CausalLmSourceRadiusUpdate {
    pub report: CausalLmSourceRadiusReport,
    pub artifact: Option<NativeCausalLmBoundRoleArtifact>,
}

struct Chord(Vec<[f64; 2]>);
impl Chord {
    fn new(zero: &[f32], parent: &[f32], gold: usize) -> Self {
        let t = f64::from(parent[gold]);
        let d = t - f64::from(zero[gold]);
        Self(
            zero.iter()
                .zip(parent)
                .map(|(&a, &b)| {
                    let b = f64::from(b);
                    [b - t, (b - f64::from(a)) - d]
                })
                .collect(),
        )
    }
    fn derivative(&self, radius: f64) -> f64 {
        // Center both relative logit and slope on the target. In particular,
        // when its probability rounds to one we still sum its competitors.
        let offset = radius - 1.;
        let peak = self
            .0
            .iter()
            .map(|[b, d]| b + offset * d)
            .fold(f64::NEG_INFINITY, f64::max);
        let mut mass = Sum::default();
        let mut pull = Sum::default();
        for &[b, d] in &self.0 {
            let w = libm::exp((b + offset * d) - peak);
            mass.add(w);
            pull.add(w * d);
        }
        pull.value() / mass.value()
    }
}
fn mean_slope(rows: &[Chord], r: f64) -> f64 {
    let mut s = Sum::default();
    for row in rows {
        s.add(row.derivative(r));
    }
    s.mean(rows.len() as u64)
}
fn solve_by(upper: f64, l2: f64, slope: impl Fn(f64) -> f64) -> (f64, f64, f64) {
    let derivative = |r: f64| slope(r) + l2 * (r - 1.);
    let start = derivative(1.);
    if start == 0. {
        return (1., start, start);
    }
    let bound = if start < 0. { upper } else { 0. };
    let slope = derivative(bound);
    if (start < 0. && slope <= 0.) || (start > 0. && slope >= 0.) {
        return (bound, start, slope);
    }
    let (mut lo, mut hi) = (bound.min(1.), bound.max(1.));
    for _ in 0..44 {
        let mid = lo + (hi - lo) * 0.5;
        let d = derivative(mid);
        if d == 0. {
            return (mid, start, d);
        }
        if d < 0. {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    let r = lo + (hi - lo) * 0.5;
    (r, start, derivative(r))
}
impl NativeCausalLmBoundRoleArtifact {
    pub const MAX_SOURCE_RADIUS_CASES: usize = 128;
    const MAX_SOURCE_RADIUS_LOGITS: usize = 1 << 22;

    /// Fit a multiplier of the current nonzero joint gain vector, not a logit
    /// temperature. Every sample has one first target and equal weight. Solve
    /// mean full CE + l2*(r-1)^2/2 on the 0x/1x logit chord for 0 <= r <=
    /// max_scale. A separately reprojected f32 artifact must improve both the
    /// actual mean CE and penalized objective before it is returned.
    pub fn fit_source_plane_radius(
        &self,
        cases: &[&NativeCausalLmPreparedBoundRoleContinuation],
        max_scale: f64,
        l2: f64,
    ) -> CausalLmResult<CausalLmSourceRadiusUpdate> {
        let u = Self::fit_source_radius_cohort(&[(self, cases)], max_scale, l2)?;
        let h = u.report;
        let member = h.members.into_iter().next().expect("one radius group");
        Ok(CausalLmSourceRadiusUpdate {
            report: CausalLmSourceRadiusReport {
                schema: "spiraltorch.first_source_radius_fit.v1",
                parent_id: member.parent_id,
                deployed_id: member.deployed_id,
                preparation_ids: member.preparation_ids,
                max_scale,
                l2,
                proposed_scale: h.proposed_scale,
                deployed_scale: h.deployed_scale,
                derivative_at_one: h.derivative_at_one,
                derivative_at_proposal: h.derivative_at_proposal,
                before_nll: member.before_nll,
                trial_nll: member.trial_nll,
                trial_penalty: h.trial_penalty,
                status: h.status,
            },
            artifact: u.artifacts.and_then(|mut a| a.pop()),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn solve(rows: &[Chord], upper: f64, l2: f64) -> (f64, f64, f64) {
        solve_by(upper, l2, |r| mean_slope(rows, r))
    }
    fn row(gold: usize) -> Chord {
        Chord::new(&[8., 8.], &[15., 16.], gold)
    }
    #[test]
    fn bounded_likelihood_finds_interior_edges_and_flat_direction() {
        let rows = [row(1), row(1), row(0)];
        let (r, d, g) = solve(&rows, 4., 0.);
        assert!((r - std::f64::consts::LN_2).abs() < 1e-12 && d > 0. && g.abs() < 1e-12);
        assert_eq!(solve(&[row(1)], 4., 0.).0, 4.);
        assert_eq!(solve(&[row(0)], 4., 0.).0, 0.);
        assert_eq!(
            solve(&[Chord::new(&[1., 2.], &[3., 4.], 0)], 4., 0.),
            (1., 0., 0.)
        );
        let regularized = solve(&rows, 4., 0.125).0;
        assert!(regularized > r && regularized < 1.);
        assert!(Chord::new(&[0., 0.], &[0., 64.], 1).derivative(1.) < 0.);
    }
}
