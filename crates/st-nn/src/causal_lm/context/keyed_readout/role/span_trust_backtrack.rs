//! Search one bounded path. Each scored trial is a child of the
//! original head, never of the last rejected candidate.
use super::*;

#[derive(Clone, Debug, Serialize)]
pub struct CausalLmSpanRadiusTrial<L = CausalLmSpanLoss> {
    pub radius: f64,
    pub trial_distance: f64,
    pub trial_weights: Option<Vec<f32>>,
    pub trial_id: Option<String>,
    pub trial: Option<L>,
    pub status: CausalLmPairedRoleCommonStatus,
    /// One-based earlier attempt with exactly the same stored f32 coefficients.
    pub reused_attempt: Option<usize>,
}

#[derive(Debug, Serialize)]
pub struct CausalLmSpanBacktrackReport {
    pub schema: &'static str,
    pub initial_radius: f64,
    pub max_trials: usize,
    pub parent_gradient_passes: usize,
    pub candidate_score_passes: usize,
    pub attempts: Vec<CausalLmSpanRadiusTrial>,
    /// Same fields and meaning as a one-shot step at the terminal radius.
    pub step: CausalLmSpanStep,
}
pub struct CausalLmSpanBacktrackUpdate {
    pub report: CausalLmSpanBacktrackReport,
    pub artifact: Option<NativeCausalLmBoundRoleArtifact>,
}

pub(super) struct Trace<L = CausalLmSpanLoss> {
    limit: usize,
    trials: Vec<CausalLmSpanRadiusTrial<L>>,
    scores: usize,
}

impl<L> Trace<L> {
    pub(super) fn new(limit: usize) -> CausalLmResult<Self> {
        if !(1..=NativeCausalLmBoundRoleArtifact::MAX_SPAN_TRUST_RADIUS_TRIALS).contains(&limit) {
            return Err("source trust radius search requires 1..=4 trials".into());
        }
        Ok(Self {
            limit,
            trials: Vec::with_capacity(limit),
            scores: 0,
        })
    }
    pub(super) fn finish(self) -> (usize, Vec<CausalLmSpanRadiusTrial<L>>) {
        (self.scores, self.trials)
    }
    fn find(&self, point: &[f32]) -> Option<(usize, &CausalLmSpanRadiusTrial<L>)> {
        self.trials.iter().enumerate().find(|(_, t)| {
            t.trial_weights.as_ref().is_some_and(|w| {
                w.len() == point.len()
                    && w.iter().zip(point).all(|(x, y)| x.to_bits() == y.to_bits())
            })
        })
    }
}

pub(super) fn select<A, L: Clone>(
    origin: &[f32],
    grad: &[f64],
    slope: f64,
    radius: f64,
    trace: Option<&mut Trace<L>>,
    evaluate: impl FnMut(&[f32]) -> CausalLmResult<(String, A, L, CausalLmPairedRoleCommonStatus)>,
) -> CausalLmResult<(CausalLmSpanRadiusTrial<L>, Option<A>)> {
    use CausalLmPairedRoleCommonStatus::*;
    select_path(
        origin,
        radius,
        trace,
        if slope == 0. {
            NoActiveGradient
        } else {
            RoundedToOrigin
        },
        |r| rounded_step(origin, grad, slope, r, r),
        evaluate,
    )
}

pub(super) fn select_path<A, L: Clone>(
    origin: &[f32],
    mut radius: f64,
    mut trace: Option<&mut Trace<L>>,
    stationary: CausalLmPairedRoleCommonStatus,
    point_at: impl Fn(f64) -> Vec<f32>,
    mut evaluate: impl FnMut(&[f32]) -> CausalLmResult<(String, A, L, CausalLmPairedRoleCommonStatus)>,
) -> CausalLmResult<(CausalLmSpanRadiusTrial<L>, Option<A>)> {
    use CausalLmPairedRoleCommonStatus::*;
    let limit = trace.as_ref().map_or(1, |t| t.limit);
    for i in 1..=limit {
        let mut point = point_at(radius);
        for x in &mut point {
            *x = x.clamp(-StoredSuffixReadout::LIMIT, StoredSuffixReadout::LIMIT);
        }
        let distance = role_step_distance(origin, &point);
        if !distance.is_finite() || distance > radius {
            return Err("rounded whole-answer step outside radius".into());
        }
        let mut child = None;
        let trial = if distance == 0. {
            CausalLmSpanRadiusTrial {
                radius,
                trial_distance: 0.,
                trial_weights: None,
                trial_id: None,
                trial: None,
                status: stationary,
                reused_attempt: None,
            }
        } else if let Some((j, prev)) = trace.as_ref().and_then(|t| t.find(&point)) {
            let mut repeated = prev.clone();
            repeated.radius = radius;
            repeated.reused_attempt = Some(j + 1);
            repeated
        } else {
            let (id, artifact, loss, status) = evaluate(&point)?;
            if let Some(t) = trace.as_mut() {
                t.scores += 1;
            }
            if status == Accepted {
                child = Some(artifact);
            }
            CausalLmSpanRadiusTrial {
                radius,
                trial_distance: distance,
                trial_weights: Some(point),
                trial_id: Some(id),
                trial: Some(loss),
                status,
                reused_attempt: None,
            }
        };
        let terminal = i == limit || !matches!(trial.status, WouldRegress | NoMeasuredGain);
        if let Some(t) = trace.as_mut() {
            t.trials.push(trial.clone());
        }
        if terminal {
            return Ok((trial, child));
        }
        radius *= 0.5;
    }
    unreachable!("nonempty bounded radius sequence")
}

impl NativeCausalLmBoundRoleArtifact {
    pub const MAX_SPAN_TRUST_RADIUS_TRIALS: usize = 4;
    /// At most four radii (d, d/2, ...), one parent gradient, and the first
    /// strictly lower measured full-answer CE. A flat gradient or unrepresentable
    /// displacement stops without a candidate forward. Errors are not retries.
    pub fn propose_backtracked_span_successor_trust_step(
        &self,
        cases: &[&NativeCausalLmPreparedBoundRoleContinuation],
        max_distance: f64,
        max_trials: usize,
        split_at: Option<usize>,
    ) -> CausalLmResult<CausalLmSpanBacktrackUpdate> {
        let mut trace = Trace::new(max_trials)?;
        let update = self.span_step_traced(
            cases,
            max_distance,
            CausalLmSpanFit::FullAnswer,
            Parameters::Trust,
            split_at,
            Some(&mut trace),
        )?;
        let report = CausalLmSpanBacktrackReport {
            schema: "spiraltorch.span_source_trust_backtrack.v1",
            initial_radius: max_distance,
            max_trials,
            parent_gradient_passes: 1,
            candidate_score_passes: trace.scores,
            attempts: trace.trials,
            step: update.report,
        };
        Ok(CausalLmSpanBacktrackUpdate {
            report,
            artifact: update.artifact,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use CausalLmPairedRoleCommonStatus::*;
    fn loss(x: f64) -> CausalLmSpanLoss {
        CausalLmSpanLoss {
            mean_answer_nll: x,
            first_nll: x,
            body_nll: x,
            stop_nll: x,
        }
    }
    #[test]
    fn first_strict_improvement_not_the_minimum_and_no_measured_gain_does_not_end_search() {
        let mut t = Trace::new(4).unwrap();
        let base = 0.25f64.powi(2);
        let (last, child) = select(&[0.], &[1.], 1., 1., Some(&mut t), |w| {
            let f = (f64::from(w[0]) - 0.25).powi(2);
            Ok((
                format!("{}", w[0]),
                w[0],
                loss(f),
                competition::decide([base; 2], [f; 2]),
            ))
        })
        .unwrap();
        assert_eq!(
            t.trials.iter().map(|v| v.status).collect::<Vec<_>>(),
            [WouldRegress, NoMeasuredGain, Accepted]
        );
        assert_eq!(last.radius, 0.25);
        assert_eq!(child, Some(0.25));
        assert_eq!(t.scores, 3);
        let mut t = Trace::new(4).unwrap();
        let (_, child) = select(&[0.], &[1.], 1., 1., Some(&mut t), |w| {
            Ok(("id".into(), w[0], loss(0.), Accepted))
        })
        .unwrap();
        assert_eq!(child, Some(1.));
        assert_eq!(t.scores, 1);
    }
    #[test]
    fn repeated_stored_points_are_scored_once_and_failures_do_not_change_the_parent() {
        let mut t = Trace::new(4).unwrap();
        let mut calls = 0;
        let (_, child) = select(
            &[StoredSuffixReadout::LIMIT - 1.],
            &[1.],
            1.,
            8.,
            Some(&mut t),
            |_| {
                calls += 1;
                Ok(("same".into(), (), loss(1.), WouldRegress))
            },
        )
        .unwrap();
        assert!(child.is_none());
        assert_eq!((t.scores, calls), (1, 1));
        assert_eq!(
            t.trials
                .iter()
                .map(|v| v.reused_attempt)
                .collect::<Vec<_>>(),
            [None, Some(1), Some(1), Some(1)]
        );
        for (grad, slope, radius, status) in [
            (0., 0., 1., NoActiveGradient),
            (1., 1., 0., RoundedToOrigin),
        ] {
            let mut t = Trace::new(4).unwrap();
            let (last, _) =
                select::<(), CausalLmSpanLoss>(&[0.], &[grad], slope, radius, Some(&mut t), |_| {
                    panic!("flat steps must not be scored")
                })
                .unwrap();
            assert_eq!((last.status, t.scores, t.trials.len()), (status, 0, 1));
        }
        let mut t = Trace::new(4).unwrap();
        let mut calls = 0;
        assert!(
            select::<(), CausalLmSpanLoss>(&[0.], &[1.], 1., 1., Some(&mut t), |_| {
                calls += 1;
                Err("score failed".into())
            })
            .is_err()
        );
        assert_eq!(calls, 1);
        assert!(t.trials.is_empty());
        for limit in [0, 5, usize::MAX] {
            assert!(Trace::<CausalLmSpanLoss>::new(limit).is_err());
        }
    }
}
