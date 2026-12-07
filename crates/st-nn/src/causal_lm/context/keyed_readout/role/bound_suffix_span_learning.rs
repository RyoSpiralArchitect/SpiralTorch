//! Differentiate every causal decision of a complete source value, including stopping.
use super::*;

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum CausalLmSpanFit {
    FullAnswer,
    FirstToken,
}
impl CausalLmSpanFit {
    pub fn from_name(name: &str) -> CausalLmResult<Self> {
        match name {
            "full_answer" => Ok(Self::FullAnswer),
            "first_token" => Ok(Self::FirstToken),
            _ => Err("span objective must be full_answer or first_token".into()),
        }
    }
    fn weight(self, decision: usize, len: usize) -> f64 {
        match self {
            Self::FullAnswer => 1. / len as f64,
            Self::FirstToken => {
                if decision == 1 {
                    1.
                } else {
                    0.
                }
            }
        }
    }
    fn objective(self, s: &CausalLmSpanLoss) -> f64 {
        match self {
            Self::FullAnswer => s.mean_answer_nll,
            Self::FirstToken => s.first_nll,
        }
    }
}

#[derive(Debug, Serialize)]
pub struct CausalLmSpanLoss {
    /// Equal weight per answer, then equal weight per token inside that answer.
    pub mean_answer_nll: f64,
    pub first_nll: f64,
    /// Body mean is token-weighted. Stop and first each have one observation per answer.
    pub body_nll: f64,
    pub stop_nll: f64,
}
#[derive(Debug, Serialize)]
pub struct CausalLmSpanStep {
    pub schema: &'static str,
    pub fit: CausalLmSpanFit,
    pub parent_id: String,
    pub preparation_ids: Vec<String>,
    pub answers: usize,
    pub decisions: usize,
    pub before: CausalLmSpanLoss,
    pub trial: Option<CausalLmSpanLoss>,
    pub before_weights: Vec<f32>,
    pub trial_weights: Option<Vec<f32>>,
    /// Ascent of the selected negative loss: shared taps, then modulation if present.
    pub logp_gradient: Vec<f64>,
    pub max_distance: f64,
    pub trial_distance: f64,
    pub trial_id: Option<String>,
    pub deployed_id: String,
    pub status: CausalLmPairedRoleCommonStatus,
}
pub struct CausalLmSpanUpdate {
    pub report: CausalLmSpanStep,
    pub artifact: Option<NativeCausalLmBoundRoleArtifact>,
}

struct Batch<'a> {
    cases: &'a [&'a NativeCausalLmPreparedBoundRoleContinuation],
    decisions: usize,
}
impl<'a> Batch<'a> {
    fn admit(
        a: &NativeCausalLmBoundRoleArtifact,
        cases: &'a [&'a NativeCausalLmPreparedBoundRoleContinuation],
        slot: StoredSuffixReadout,
    ) -> CausalLmResult<Self> {
        let p = slot
            .value_spans
            .filter(|s| s.follow)
            .ok_or("whole-answer training requires a following span policy")?;
        a.admit_suffix_work(cases.len())?;
        let decisions = cases
            .iter()
            .try_fold(0usize, |n, c| n.checked_add(c.target_count()))
            .ok_or("span decision count overflow")?;
        a.admit_suffix_work(decisions)?;
        let mut origins = HashSet::new();
        for c in cases {
            let count = c.target_count();
            if !(2..=p.max_tokens + 1).contains(&count) {
                return Err("invalid whole-answer span length".into());
            }
            let origin = c.point(1)?.0;
            a.validate_origin(origin)?;
            if !origins.insert(origin.preparation_digests().0) {
                return Err("duplicate physical span training prompt".into());
            }
            for d in 1..=count {
                let (_, v, t) = c.point(d)?;
                if t.foil_id.is_some() {
                    return Err("span fit uses full-vocabulary CE, not a supplied foil".into());
                }
                slot.check_span_target(v, d - 1, t.token_id, d == count)?;
            }
        }
        Ok(Self { cases, decisions })
    }
    fn pass(
        &self,
        a: &NativeCausalLmBoundRoleArtifact,
        slot: StoredSuffixReadout,
        fit: CausalLmSpanFit,
        pullback: bool,
    ) -> CausalLmResult<(CausalLmSpanLoss, Vec<f64>)> {
        let mut gradient = vec![Sum::default(); if slot.modulation.is_some() { 8 } else { 4 }];
        let (mut full, mut body, mut stop, mut first) = (
            Sum::default(),
            Sum::default(),
            Sum::default(),
            Sum::default(),
        );
        for c in self.cases {
            let len = c.target_count();
            let mut answer = Sum::default();
            for d in 1..=len {
                let loss = if pullback {
                    let v = credit::pullback_at(a, c, slot, d, None, None, None)?;
                    if !v.active {
                        return Err("inactive whole-answer pullback".into());
                    }
                    let w = fit.weight(d, len);
                    for (g, v) in gradient.iter_mut().zip(
                        v.logp_gradient
                            .into_iter()
                            .chain(v.modulation_logp_gradient.into_iter().flatten()),
                    ) {
                        g.add(w * v);
                    }
                    v.nll
                } else {
                    let (_, _, target) = c.point(d)?;
                    let z = c.decision_logit_tensor(a, d, None)?;
                    raw_score(z.data(), target.token_id).nll
                };
                if !loss.is_finite() {
                    return Err("nonfinite whole-answer loss".into());
                }
                answer.add(loss);
                if d == 1 {
                    first.add(loss)
                }
                if d == len {
                    stop.add(loss)
                } else {
                    body.add(loss)
                }
            }
            full.add(answer.mean(len as u64));
        }
        let n = self.cases.len() as u64;
        Ok((
            CausalLmSpanLoss {
                mean_answer_nll: full.mean(n),
                first_nll: first.mean(n),
                body_nll: body.mean(self.decisions as u64 - n),
                stop_nll: stop.mean(n),
            },
            gradient.iter().map(|g| g.mean(n)).collect(),
        ))
    }
}

impl NativeCausalLmBoundRoleArtifact {
    /// Only the suffix taps are trainable. Prepared snapshots exclude their own
    /// targets. Accepted children must strictly improve the selected measured CE.
    pub fn propose_span_trajectory_step(
        &self,
        cases: &[&NativeCausalLmPreparedBoundRoleContinuation],
        max_distance: f64,
        fit: CausalLmSpanFit,
    ) -> CausalLmResult<CausalLmSpanUpdate> {
        use CausalLmPairedRoleCommonStatus::*;
        validate_role_step_radius(max_distance)?;
        let slot = self.payload.suffix_readout.ok_or("missing span readout")?;
        let batch = Batch::admit(self, cases, slot)?;
        let (before, grad) = batch.pass(self, slot, fit, true)?;
        let slope = norm(grad.iter().copied());
        if !slope.is_finite() || grad.iter().any(|g| !g.is_finite()) {
            return Err("nonfinite whole-answer gradient".into());
        }
        let point: Vec<_> = slot
            .tap_bits
            .into_iter()
            .chain(slot.modulation.into_iter().flat_map(|m| m.weight_bits))
            .map(f32::from_bits)
            .collect();
        let mut step = rounded_step(&point, &grad, slope, max_distance, max_distance);
        for x in &mut step {
            *x = x.clamp(-StoredSuffixReadout::LIMIT, StoredSuffixReadout::LIMIT);
        }
        let distance = role_step_distance(&point, &step);
        if distance > max_distance {
            return Err("rounded whole-answer step outside radius".into());
        }
        let mut report = CausalLmSpanStep {
            schema: "spiraltorch.span_trajectory_step.v1",
            fit,
            parent_id: self.id.clone(),
            preparation_ids: cases
                .iter()
                .map(|c| c.preparation_id().to_owned())
                .collect(),
            answers: cases.len(),
            decisions: batch.decisions,
            before,
            trial: None,
            before_weights: point,
            trial_weights: None,
            logp_gradient: grad,
            max_distance,
            trial_distance: distance,
            trial_id: None,
            deployed_id: self.id.clone(),
            status: if slope == 0. {
                NoActiveGradient
            } else {
                RoundedToOrigin
            },
        };
        let mut artifact = None;
        if distance > 0. {
            let trial = self.frontier_trial(slot, &step)?;
            let (after, _) =
                batch.pass(&trial, trial.payload.suffix_readout.unwrap(), fit, false)?;
            let (prev, next) = (fit.objective(&report.before), fit.objective(&after));
            report.status = competition::decide([prev; 2], [next; 2]);
            report.trial_id = Some(trial.id.clone());
            report.trial = Some(after);
            report.trial_weights = Some(step);
            if report.status == Accepted {
                report.deployed_id = trial.id.clone();
                artifact = Some(trial)
            }
        }
        Ok(CausalLmSpanUpdate { report, artifact })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn each_answer_has_unit_weight_including_its_stop_and_first_only_really_abates_later_credit() {
        for n in 2..=9 {
            for fit in [CausalLmSpanFit::FullAnswer, CausalLmSpanFit::FirstToken] {
                assert!(((1..=n).map(|d| fit.weight(d, n)).sum::<f64>() - 1.).abs() < 1e-12);
                assert_eq!(fit.weight(n, n) > 0., fit == CausalLmSpanFit::FullAnswer);
            }
        }
    }
}
