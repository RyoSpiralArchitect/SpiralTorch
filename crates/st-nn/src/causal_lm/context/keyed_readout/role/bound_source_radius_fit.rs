//! Fit only the length of a fixed stored ray on first-decision training examples.
use super::*;
use crate::causal_lm::sum::Sum;
use std::collections::HashSet;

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
fn solve(rows: &[Chord], upper: f64, l2: f64) -> (f64, f64, f64) {
    let derivative = |r: f64| {
        let mut s = Sum::default();
        for row in rows {
            s.add(row.derivative(r));
        }
        s.mean(rows.len() as u64) + l2 * (r - 1.)
    };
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
        use CausalLmPairedRoleCommonStatus::*;
        if !(1..=Self::MAX_SOURCE_RADIUS_CASES).contains(&cases.len())
            || !(1. ..=64.).contains(&max_scale)
            || !l2.is_finite()
            || l2 < 0.
            || !(l2 * max_scale * max_scale).is_finite()
        {
            return Err(
                "invalid source radius fit count, maximum scale [1,64] or L2 penalty".into(),
            );
        }
        let gains = self.source_plane_gains().ok_or("missing source ray")?;
        if gains == [0.; 2] {
            return Err("cannot fit a radius without a nonzero source direction".into());
        }
        let zero = self.with_source_plane_scale(0.)?;
        self.with_source_plane_scale(max_scale)?;
        let mut seen = HashSet::new();
        let mut cells = 0usize;
        for c in cases {
            let (view, _, t) = c.point(1)?;
            if c.target_count() != 1 || t.foil_id.is_some() || !seen.insert(c.preparation_id()) {
                return Err(
                    "source radius fitting requires distinct single targets without foils".into(),
                );
            }
            cells = cells
                .checked_add(view.layout().0.model.config.vocabulary)
                .filter(|&n| n <= Self::MAX_SOURCE_RADIUS_LOGITS)
                .ok_or("source radius logit budget exceeded")?;
        }
        let mut rows = Vec::with_capacity(cases.len());
        let mut losses = Sum::default();
        for c in cases {
            let t = c.point(1)?.2.token_id;
            let z0 = c.decision_logit_tensor(&zero, 1, None)?;
            let z1 = c.decision_logit_tensor(self, 1, None)?;
            losses.add(raw_score(z1.data(), t).nll);
            rows.push(Chord::new(z0.data(), z1.data(), t));
        }
        let before = losses.mean(cases.len() as u64);
        let (r, d1, dr) = solve(&rows, max_scale, l2);
        let trial = self.with_source_plane_scale(r)?;
        let changed = trial.artifact_id() != self.artifact_id();
        let after = if changed {
            let mut loss = Sum::default();
            for c in cases {
                let z = c.decision_logit_tensor(&trial, 1, None)?;
                loss.add(raw_score(z.data(), c.point(1)?.2.token_id).nll);
            }
            loss.mean(cases.len() as u64)
        } else {
            before
        };
        let penalty = (r - 1.) * (r - 1.) * 0.5 * l2;
        // Compare the improvement against the penalty; don't round the penalty
        // away by adding it to a much larger CE first.
        let gain = before - after;
        let status = if !changed {
            if d1 == 0. {
                NoActiveGradient
            } else {
                RoundedToOrigin
            }
        } else if gain > penalty {
            Accepted
        } else if gain < penalty {
            WouldRegress
        } else {
            NoMeasuredGain
        };
        let accepted = status == Accepted;
        Ok(CausalLmSourceRadiusUpdate {
            report: CausalLmSourceRadiusReport {
                schema: "spiraltorch.first_source_radius_fit.v1",
                parent_id: self.artifact_id().into(),
                deployed_id: if accepted {
                    trial.artifact_id()
                } else {
                    self.artifact_id()
                }
                .into(),
                preparation_ids: cases
                    .iter()
                    .map(|c| c.preparation_id().to_owned())
                    .collect(),
                max_scale,
                l2,
                proposed_scale: r,
                deployed_scale: if accepted { r } else { 1. },
                derivative_at_one: d1,
                derivative_at_proposal: dr,
                before_nll: before,
                trial_nll: after,
                trial_penalty: penalty,
                status,
            },
            artifact: accepted.then_some(trial),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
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
