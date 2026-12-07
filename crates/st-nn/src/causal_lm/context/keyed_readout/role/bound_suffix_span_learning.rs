//! Differentiate every causal decision of a complete source value, including stopping.
use super::*;

#[path = "span_trust_backtrack.rs"]
mod backtrack;
#[path = "span_delegation.rs"]
pub mod delegation;
pub use backtrack::{
    CausalLmSpanBacktrackReport, CausalLmSpanBacktrackUpdate, CausalLmSpanRadiusTrial,
};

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

#[derive(Clone, Debug, Serialize)]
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
    /// For the opt-in mixed fit only: positive-mass source targets and non-source content targets.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub mixed_credit_decisions: Option<[usize; 2]>,
    /// Decisions in each explicitly bounded partition; normalization is global.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub decision_partitions: Option<[usize; 2]>,
    pub before: CausalLmSpanLoss,
    pub trial: Option<CausalLmSpanLoss>,
    pub before_weights: Vec<f32>,
    pub trial_weights: Option<Vec<f32>>,
    /// Ascent of log likelihood in the reported group's order: taps then modulation,
    /// the two stop-phase coefficients, one successor coefficient, or the two source-trust weights.
    pub logp_gradient: Vec<f64>,
    pub max_distance: f64,
    pub trial_distance: f64,
    pub trial_id: Option<String>,
    pub deployed_id: String,
    pub status: CausalLmPairedRoleCommonStatus,
}
#[derive(Debug, Serialize)]
pub struct CausalLmSpanTrustObservation {
    pub schema: &'static str,
    pub parent_id: String,
    pub preparation_id: String,
    pub decision: usize,
    pub state: &'static str,
    pub tag_id: Option<usize>,
    pub coordinate: Option<f64>,
    pub gain: f64,
    pub eligible: bool,
    pub applied_weight: f64,
}
pub struct CausalLmSpanUpdate {
    pub report: CausalLmSpanStep,
    pub artifact: Option<NativeCausalLmBoundRoleArtifact>,
}

#[derive(Clone, Copy)]
enum Parameters {
    Taps,
    Stop,
    Successor,
    Trust,
}

impl Parameters {
    fn point(self, slot: StoredSuffixReadout) -> CausalLmResult<Vec<f32>> {
        Ok(match self {
            Self::Taps => slot
                .tap_bits
                .into_iter()
                .chain(slot.modulation.into_iter().flat_map(|m| m.weight_bits))
                .map(f32::from_bits)
                .collect(),
            Self::Trust => slot
                .successor_trust
                .ok_or("missing source trust")?
                .weights()
                .to_vec(),
            Self::Successor => {
                if slot.successor_trust.is_some() {
                    return Err("remove source trust before refitting its pinned successor".into());
                }
                vec![slot.successor.ok_or("missing span successor")?.weight()]
            }
            Self::Stop => slot
                .stop_phase
                .ok_or("missing span stop phase")?
                .weights()
                .to_vec(),
        })
    }
    fn trial(
        self,
        a: &NativeCausalLmBoundRoleArtifact,
        slot: StoredSuffixReadout,
        step: &[f32],
    ) -> CausalLmResult<NativeCausalLmBoundRoleArtifact> {
        match self {
            Self::Taps => a.frontier_trial(slot, step),
            Self::Trust => {
                let mut p = a.payload.clone();
                p.suffix_readout
                    .as_mut()
                    .and_then(|s| s.successor_trust.as_mut())
                    .ok_or("missing source trust")?
                    .set_weights(step.try_into()?);
                NativeCausalLmBoundRoleArtifact::admit(p)
            }
            Self::Successor => {
                let [w] = step else {
                    return Err("expected one source successor coefficient".into());
                };
                let mut p = a.payload.clone();
                p.suffix_readout
                    .as_mut()
                    .and_then(|s| s.successor.as_mut())
                    .ok_or("missing span successor")?
                    .set_weight(*w);
                NativeCausalLmBoundRoleArtifact::admit(p)
            }
            Self::Stop => {
                let mut p = a.payload.clone();
                p.suffix_readout
                    .as_mut()
                    .and_then(|s| s.stop_phase.as_mut())
                    .ok_or("missing span stop phase")?
                    .set_weights(step.try_into()?);
                NativeCausalLmBoundRoleArtifact::admit(p)
            }
        }
    }
}

fn trust_pullback(
    slot: StoredSuffixReadout,
    v: &NativeCausalLmBoundRoleReadout,
    completed: usize,
    weight: f64,
    logit_ascent: impl Fn(usize) -> f64,
) -> CausalLmResult<[f64; 2]> {
    use super::super::super::suffix_readout::SuccessorBasis;
    let Some(SuccessorBasis::Logit(cols)) = slot.successor_basis(v, completed)? else {
        return Ok([0.; 2]);
    };
    let sig = slot
        .successor_trust
        .ok_or("missing source trust")?
        .signal(slot, v, completed)?;
    let x = sig.coordinate.ok_or("missing mixed trust coordinate")?;
    let credit = cols
        .into_iter()
        .filter(|(_, m)| *m != 0.)
        .map(|(id, m)| m * logit_ascent(id))
        .sum::<f64>();
    let db = weight
        * f64::from(slot.successor.ok_or("missing successor")?.weight())
        * sig.derivative
        * credit;
    Ok([db, db * x])
}

struct Batch<'a> {
    regions: [&'a [&'a NativeCausalLmPreparedBoundRoleContinuation]; 2],
    decision_partitions: Option<[usize; 2]>,
    decisions: usize,
    mixed: Option<[usize; 2]>,
}
impl<'a> Batch<'a> {
    fn admit(
        a: &NativeCausalLmBoundRoleArtifact,
        cases: &'a [&'a NativeCausalLmPreparedBoundRoleContinuation],
        slot: StoredSuffixReadout,
        group: Parameters,
        split: Option<usize>,
    ) -> CausalLmResult<Self> {
        use super::super::super::suffix_readout::SuccessorBasis;
        let trust = if matches!(group, Parameters::Trust) {
            Some(slot.successor_trust.ok_or("missing source trust")?)
        } else {
            None
        };
        let mut support = [0usize; 2];
        let p = slot
            .value_spans
            .filter(|s| s.follow)
            .ok_or("whole-answer training requires a following span policy")?;
        a.admit_suffix_work(cases.len())?;
        let at = match split {
            Some(i) if trust.is_some() && i > 0 && i < cases.len() => i,
            Some(_) => return Err("expected two nonempty source trust partitions".into()),
            None => cases.len(),
        };
        let (left, right) = cases.split_at(at);
        let regions = [left, right];
        let mut sizes = [0usize; 2];
        for (i, rows) in regions.iter().enumerate().filter(|(_, r)| !r.is_empty()) {
            let n = rows
                .iter()
                .try_fold(0usize, |n, c| n.checked_add(c.target_count()))
                .ok_or("span decision count overflow")?;
            a.admit_suffix_work(n)?;
            sizes[i] = n;
        }
        let decisions = sizes.iter().sum();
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
            let before = support;
            if let Some(g) = trust {
                if g.signal(slot, origin, 0)?.state != "tagged" {
                    return Err("mixed trust training requires one observed instruction tag".into());
                }
            }
            for d in 1..=count {
                let (_, v, t) = c.point(d)?;
                if t.foil_id.is_some() {
                    return Err("span fit uses full-vocabulary CE, not a supplied foil".into());
                }
                if trust.is_none() {
                    slot.check_span_target(v, d - 1, t.token_id, d == count)?;
                } else {
                    if (t.token_id == p.delimiter) != (d == count) {
                        return Err(
                            "mixed trust fit requires a whole answer ending in its delimiter"
                                .into(),
                        );
                    }
                    if let Some(SuccessorBasis::Logit(cols)) = slot.successor_basis(v, d - 1)? {
                        if t.token_id != p.delimiter {
                            if cols.iter().any(|(id, m)| *id == t.token_id && *m > 0.) {
                                support[0] += 1;
                            } else if cols.iter().all(|(id, _)| *id != t.token_id) {
                                support[1] += 1;
                            }
                        }
                    }
                }
            }
            if trust.is_some() && before == support {
                return Err("mixed trust example has no eligible content decision".into());
            }
        }
        if trust.is_some() && support.contains(&0) {
            return Err(
                "mixed trust training needs both supported and outside-source decisions".into(),
            );
        }
        Ok(Self {
            regions,
            decision_partitions: split.map(|_| sizes),
            decisions,
            mixed: trust.map(|_| support),
        })
    }
    fn pass(
        &self,
        a: &NativeCausalLmBoundRoleArtifact,
        slot: StoredSuffixReadout,
        fit: CausalLmSpanFit,
        group: Parameters,
        pullback: bool,
    ) -> CausalLmResult<(CausalLmSpanLoss, Vec<f64>)> {
        let mut gradient = vec![Sum::default(); group.point(slot)?.len()];
        let (mut full, mut body, mut stop, mut first) = (
            Sum::default(),
            Sum::default(),
            Sum::default(),
            Sum::default(),
        );
        // Keep the running sums across the boundary; do not average two shard means.
        for c in self.regions.iter().flat_map(|region| region.iter()) {
            let len = c.target_count();
            let mut answer = Sum::default();
            for d in 1..=len {
                let loss = if pullback && matches!(group, Parameters::Trust) {
                    let (_, v, t) = c.point(d)?;
                    let z = c.decision_logit_tensor(a, d, None)?;
                    let raw = raw_score(z.data(), t.token_id);
                    let g = trust_pullback(slot, v, d - 1, fit.weight(d, len), |id| {
                        raw.logp_at(z.data(), t.token_id, id)
                    })?;
                    gradient[0].add(g[0]);
                    gradient[1].add(g[1]);
                    raw.nll
                } else if pullback && matches!(group, Parameters::Successor) {
                    use super::super::super::suffix_readout::SuccessorBasis;
                    let (_, view, t) = c.point(d)?;
                    let z = c.decision_logit_tensor(a, d, None)?;
                    let raw = raw_score(z.data(), t.token_id);
                    let credit = match slot.successor_basis(view, d - 1)? {
                        Some(SuccessorBasis::Logit(cols)) => cols
                            .into_iter()
                            .filter(|(_, mass)| *mass != 0.)
                            .map(|(id, mass)| mass * raw.logp_at(z.data(), t.token_id, id))
                            .sum(),
                        Some(SuccessorBasis::Embedding(axis)) => {
                            let h = view
                                .layout()
                                .0
                                .head_pullback(&raw.logp_seed(z.data(), t.token_id)?)?;
                            dot(&axis, h.data().iter().copied().map(f64::from))
                        }
                        None => 0.,
                    };
                    gradient[0].add(fit.weight(d, len) * credit);
                    raw.nll
                } else if pullback && matches!(group, Parameters::Stop) {
                    let (_, view, target) = c.point(d)?;
                    let (p, axis) = slot
                        .stop_basis(view, d - 1)?
                        .ok_or("inactive span stop pullback")?;
                    let z = c.decision_logit_tensor(a, d, None)?;
                    let raw = raw_score(z.data(), target.token_id);
                    let seed = raw.logp_seed(z.data(), target.token_id)?;
                    let h = view.layout().0.head_pullback(&seed)?;
                    let credit =
                        dot(&axis, h.data().iter().copied().map(f64::from)) * fit.weight(d, len);
                    gradient[0].add((1. - p) * credit);
                    gradient[1].add(p * credit);
                    raw.nll
                } else if pullback {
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
        let n = self.regions.iter().map(|r| r.len() as u64).sum::<u64>();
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
        self.propose_span_step(cases, max_distance, fit, Parameters::Taps)
    }

    /// Observe the causal gate without changing weights or reading the sealed target.
    pub fn observe_span_successor_trust(
        &self,
        c: &NativeCausalLmPreparedBoundRoleContinuation,
        decision: usize,
    ) -> CausalLmResult<CausalLmSpanTrustObservation> {
        let (origin, v, _) = c.point(decision)?;
        self.validate_origin(origin)?;
        let s = self
            .payload
            .suffix_readout
            .ok_or("missing source readout")?;
        let sig = s
            .successor_trust
            .ok_or("missing source trust")?
            .signal(s, v, decision - 1)?;
        let eligible = s.successor_basis(v, decision - 1)?.is_some();
        Ok(CausalLmSpanTrustObservation {
            schema: "spiraltorch.span_source_trust_observation.v1",
            parent_id: self.id.clone(),
            preparation_id: c.preparation_id().to_owned(),
            decision,
            state: sig.state,
            tag_id: sig.tag,
            coordinate: sig.coordinate,
            gain: sig.gain,
            eligible,
            applied_weight: if eligible {
                sig.gain * f64::from(s.successor.ok_or("missing successor")?.weight())
            } else {
                0.
            },
        })
    }

    /// Fit only the open/end delimiter coefficients using complete-answer CE.
    pub fn propose_span_stop_step(
        &self,
        cases: &[&NativeCausalLmPreparedBoundRoleContinuation],
        max_distance: f64,
    ) -> CausalLmResult<CausalLmSpanUpdate> {
        self.propose_span_step(
            cases,
            max_distance,
            CausalLmSpanFit::FullAnswer,
            Parameters::Stop,
        )
    }

    /// Fit just the scalar successor coefficient, including unchanged decisions
    /// in the full-answer loss. No teacher labels are used to build the basis.
    pub fn propose_span_successor_step(
        &self,
        cases: &[&NativeCausalLmPreparedBoundRoleContinuation],
        max_distance: f64,
    ) -> CausalLmResult<CausalLmSpanUpdate> {
        self.propose_span_step(
            cases,
            max_distance,
            CausalLmSpanFit::FullAnswer,
            Parameters::Successor,
        )
    }

    /// Full-vocabulary CE on explicitly marked, mixed source and non-source answers.
    /// Only the trust bias and tag slope can change.
    pub fn propose_span_successor_trust_step(
        &self,
        cases: &[&NativeCausalLmPreparedBoundRoleContinuation],
        max_distance: f64,
    ) -> CausalLmResult<CausalLmSpanUpdate> {
        self.propose_span_step(
            cases,
            max_distance,
            CausalLmSpanFit::FullAnswer,
            Parameters::Trust,
        )
    }

    /// One global update streamed over two contiguous partitions. Each partition must
    /// independently fit the usual decision/vocabulary budget; the answer cap, duplicate
    /// detection, and positive/negative admission apply to the entire ordered cohort.
    pub fn propose_partitioned_span_successor_trust_step(
        &self,
        cases: &[&NativeCausalLmPreparedBoundRoleContinuation],
        split_at: usize,
        max_distance: f64,
    ) -> CausalLmResult<CausalLmSpanUpdate> {
        self.span_step_inner(
            cases,
            max_distance,
            CausalLmSpanFit::FullAnswer,
            Parameters::Trust,
            Some(split_at),
        )
    }

    fn propose_span_step(
        &self,
        cases: &[&NativeCausalLmPreparedBoundRoleContinuation],
        max_distance: f64,
        fit: CausalLmSpanFit,
        group: Parameters,
    ) -> CausalLmResult<CausalLmSpanUpdate> {
        self.span_step_inner(cases, max_distance, fit, group, None)
    }

    fn span_step_inner(
        &self,
        cases: &[&NativeCausalLmPreparedBoundRoleContinuation],
        max_distance: f64,
        fit: CausalLmSpanFit,
        group: Parameters,
        split: Option<usize>,
    ) -> CausalLmResult<CausalLmSpanUpdate> {
        self.span_step_traced(cases, max_distance, fit, group, split, None)
    }

    fn span_step_traced(
        &self,
        cases: &[&NativeCausalLmPreparedBoundRoleContinuation],
        max_distance: f64,
        fit: CausalLmSpanFit,
        group: Parameters,
        split: Option<usize>,
        trace: Option<&mut backtrack::Trace>,
    ) -> CausalLmResult<CausalLmSpanUpdate> {
        validate_role_step_radius(max_distance)?;
        let slot = self.payload.suffix_readout.ok_or("missing span readout")?;
        let point = group.point(slot)?;
        let batch = Batch::admit(self, cases, slot, group, split)?;
        let (before, grad) = batch.pass(self, slot, fit, group, true)?;
        let slope = norm(grad.iter().copied());
        if !slope.is_finite() || grad.iter().any(|g| !g.is_finite()) {
            return Err("nonfinite whole-answer gradient".into());
        }
        let (trial, artifact) =
            backtrack::select(&point, &grad, slope, max_distance, trace, |step| {
                let child = group.trial(self, slot, step)?;
                let (after, _) = batch.pass(
                    &child,
                    child.payload.suffix_readout.unwrap(),
                    fit,
                    group,
                    false,
                )?;
                let status =
                    competition::decide([fit.objective(&before); 2], [fit.objective(&after); 2]);
                Ok((child.id.clone(), child, after, status))
            })?;
        let deployed_id = artifact
            .as_ref()
            .map_or_else(|| self.id.clone(), |a| a.id.clone());
        let report = CausalLmSpanStep {
            schema: match group {
                Parameters::Taps => "spiraltorch.span_trajectory_step.v1",
                Parameters::Stop => "spiraltorch.span_stop_phase_step.v1",
                Parameters::Successor => "spiraltorch.span_successor_step.v1",
                Parameters::Trust => "spiraltorch.span_source_trust_step.v1",
            },
            fit,
            parent_id: self.id.clone(),
            preparation_ids: cases
                .iter()
                .map(|c| c.preparation_id().to_owned())
                .collect(),
            answers: cases.len(),
            decisions: batch.decisions,
            mixed_credit_decisions: batch.mixed,
            decision_partitions: batch.decision_partitions,
            before,
            trial: trial.trial,
            before_weights: point,
            trial_weights: trial.trial_weights,
            logp_gradient: grad,
            max_distance: trial.radius,
            trial_distance: trial.trial_distance,
            trial_id: trial.trial_id,
            deployed_id,
            status: trial.status,
        };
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
