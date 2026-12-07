//! Learn a bounded hard routing threshold from counterfactual teacher-forced losses.
use super::super::continuation::raw_score;
use super::*;
use crate::causal_lm::{span_command::TICK_SCALE, sum::Sum};

use crate::causal_lm::span_delegate_response::NativeCausalLmSpanDelegateResponse as FrozenResponse;
use crate::causal_lm::span_response_route::CausalLmSpanResponseRouteAnswer as RouteAnswer;
#[path = "span_choice_teacher.rs"]
mod choice_teacher;
#[path = "span_command_direction_fit.rs"]
mod direction;
#[path = "span_instruction_candidate_inspect.rs"]
mod instruction_candidate_inspect;
#[path = "span_instruction_choice_fit.rs"]
mod instruction_choice_fit;
#[path = "span_instruction_pair_fit.rs"]
mod instruction_pair_fit;
#[path = "span_response_route_fit.rs"]
mod response_route_fit;
pub use direction::{CausalLmSpanCommandAxisReport, CausalLmSpanCommandAxisUpdate};

struct Case {
    prompt: [u8; 32],
    command_id: Option<usize>,
    slot: Option<DeclarationSlot>,
    values: Option<crate::causal_lm::span_command::value::ValueContrast>,
    score: Option<f64>,
    closed_nll: f64,
    role_nll: Option<f64>,
}

impl Case {
    fn opens(&self, ticks: i16) -> bool {
        self.score
            .is_some_and(|s| s > f64::from(ticks) / TICK_SCALE)
    }
    fn nll(&self, ticks: i16) -> f64 {
        if self.opens(ticks) {
            self.role_nll.expect("scored command has a role loss")
        } else {
            self.closed_nll
        }
    }
}

/// A sealed batch of prompt digests, command metadata and paired mean losses.
/// Unordered, signed value-token counts are retained only with explicit opt-in.
pub struct NativeCausalLmSpanCommandRiskFit {
    head: NativeCausalLmBoundRoleArtifact,
    gate: NativeCausalLmSpanCommandGate,
    policy: CausalLmSpanQueryPolicy,
    max_ticks: i16,
    capture_values: bool,
    cases: Vec<Case>,
    decisions: usize,
}

#[derive(Debug, Serialize)]
pub struct CausalLmSpanCommandRiskAnswer {
    pub command: SpanCommandDecision,
    pub base_nll: Vec<f64>,
    /// None when command syntax or geometry fails. Such examples must always delegate.
    pub role_nll: Option<Vec<f64>>,
}

#[derive(Debug, Serialize)]
pub struct CausalLmSpanCommandRiskReport {
    pub schema: &'static str,
    pub parent_gate_id: String,
    pub deployed_gate_id: String,
    pub head_id: String,
    pub policy: CausalLmSpanQueryPolicy,
    pub max_ticks: i16,
    pub deployed_ticks: i16,
    /// Includes the unmodified zero threshold.
    pub partitions: usize,
    pub answers: usize,
    pub scored_answers: usize,
    pub decisions: usize,
    pub opened: usize,
    pub closed: usize,
    pub helped: usize,
    pub hurt: usize,
    pub before_mean_nll: f64,
    pub deployed_mean_nll: f64,
    pub status: &'static str,
}

pub struct CausalLmSpanCommandRiskUpdate {
    pub report: CausalLmSpanCommandRiskReport,
    pub gate: Option<NativeCausalLmSpanCommandGate>,
}

fn mean(xs: &[f64]) -> f64 {
    let mut s = Sum::default();
    for &x in xs {
        s.add(x);
    }
    s.mean(xs.len() as u64)
}

fn losses<const N: usize>(z: &Tensor, ids: [usize; N]) -> CausalLmResult<[f64; N]> {
    let row = z.data();
    if N == 0 || ids.iter().any(|&id| id >= row.len()) || row.iter().any(|x| !x.is_finite()) {
        return Err("invalid command-risk logit row".into());
    }
    let score = raw_score(row, ids[0]);
    Ok(ids.map(|id| {
        if id == ids[0] {
            score.nll
        } else {
            score.other_nll(row, id)
        }
    }))
}

fn loss(z: &Tensor, id: usize) -> CausalLmResult<f64> {
    Ok(losses(z, [id])?[0])
}

fn risk(cases: &[Case], t: i16) -> f64 {
    let mut s = Sum::default();
    for c in cases {
        s.add(c.nll(t));
    }
    s.mean(cases.len() as u64)
}

fn select(cases: &[Case], limit: i16, protects: impl Fn(i16) -> bool) -> (i16, usize, f64, f64) {
    let mut candidates = vec![];
    for score in cases.iter().filter_map(|c| c.score) {
        // Strict >: at an exactly representable score, closing includes equality
        // whereas opening needs the next tick below it.
        let edge = (score * TICK_SCALE).ceil() - if score <= 0. { 1. } else { 0. };
        if edge.abs() <= f64::from(limit) && protects(edge as i16) {
            candidates.push(edge as i16);
        }
    }
    candidates.sort_unstable_by_key(|&t| (t.unsigned_abs(), t));
    candidates.dedup();
    let before = risk(cases, 0);
    let (mut ticks, mut best) = (0, before);
    for &t in &candidates {
        let v = risk(cases, t);
        if v < best {
            ticks = t;
            best = v;
        }
    }
    (ticks, candidates.len() + 1, before, best)
}

impl NativeCausalLmBoundRoleArtifact {
    /// Optimize the whole-role decision, not its content weights. The learned gate
    /// is bound to this immutable head and query policy; original command labels stay on their sides.
    pub fn command_risk_fit(
        &self,
        gate: &NativeCausalLmSpanCommandGate,
        policy: CausalLmSpanQueryPolicy,
        max_ticks: usize,
    ) -> CausalLmResult<NativeCausalLmSpanCommandRiskFit> {
        self.query_span(policy)?;
        if max_ticks > 1023
            || gate.is_calibrated()
            || gate.base_id() != self.payload.runtime.base_model_identity
        {
            return Err(
                "command risk fit requires a matching original contrast and 0..=1023 ticks".into(),
            );
        }
        Ok(NativeCausalLmSpanCommandRiskFit {
            head: self.clone(),
            gate: gate.clone(),
            policy,
            max_ticks: max_ticks as i16,
            capture_values: false,
            cases: vec![],
            decisions: 0,
        })
    }
}

impl NativeCausalLmSpanCommandRiskFit {
    /// Opt in before adding answers: retain the bounded, unordered difference of value-token
    /// counts in each scored case, not the prompt, gold, or a caller-selected source.
    pub fn enable_value_contrast(&mut self) -> CausalLmResult<()> {
        if !self.cases.is_empty() {
            return Err("enable value contrasts before recording answers".into());
        }
        self.capture_values = true;
        Ok(())
    }

    pub fn input_counts(
        &self,
        prefix: &NativeCausalLmBoundRolePrefix,
        n: usize,
        k: usize,
    ) -> CausalLmResult<()> {
        learning::admit_counts(
            &self.head,
            prefix,
            self.policy,
            n,
            k,
            self.cases.len(),
            self.decisions,
        )
    }

    pub fn add_answer(
        &mut self,
        prefix: &NativeCausalLmBoundRolePrefix,
        suffix: &[usize],
        targets: &[usize],
    ) -> CausalLmResult<CausalLmSpanCommandRiskAnswer> {
        Ok(self.collect_answer(prefix, suffix, targets, None)?.0)
    }

    fn collect_answer(
        &mut self,
        prefix: &NativeCausalLmBoundRolePrefix,
        suffix: &[usize],
        targets: &[usize],
        response: Option<&FrozenResponse>,
    ) -> CausalLmResult<(CausalLmSpanCommandRiskAnswer, Option<Vec<f64>>)> {
        let k = targets.len();
        self.input_counts(prefix, suffix.len(), k)?;
        let prompt = prefix.physical_query_digest(suffix);
        let pos = match self.cases.binary_search_by_key(&prompt, |c| c.prompt) {
            Ok(_) => return Err("duplicate physical command-risk prompt".into()),
            Err(at) => at,
        };
        let (answer, slot) = self.head.score_frozen_answer(
            &self.gate,
            self.policy,
            response,
            prefix,
            suffix,
            targets,
            0,
        )?;
        let branches = &answer.branches;
        // Sort by physical ID so input order cannot change a reduction or tie break.
        self.cases.try_reserve(1)?;
        self.cases.insert(
            pos,
            Case {
                prompt,
                score: branches.command.score,
                command_id: branches.command.command_id,
                slot: slot.map(|v| v.slot),
                values: slot
                    .filter(|_| self.capture_values && branches.command.score.is_some())
                    .map(DeclaredValues::contrast),
                closed_nll: mean(answer.response_nll.as_deref().unwrap_or(&branches.base_nll)),
                role_nll: branches.role_nll.as_deref().map(mean),
            },
        );
        self.decisions += k;
        Ok((answer.branches, answer.response_nll))
    }
}

impl NativeCausalLmBoundRoleArtifact {
    fn frozen_command<'a>(
        &self,
        gate: &NativeCausalLmSpanCommandGate,
        policy: CausalLmSpanQueryPolicy,
        prefix: &NativeCausalLmBoundRolePrefix,
        suffix: &'a [usize],
        span: ValueSpans,
    ) -> CausalLmResult<(
        CausalLmSpanQueryObservation,
        Option<DeclaredValues<'a>>,
        SpanCommandDecision,
    )> {
        let (mut obs, slot) =
            policy.locate_with_declaration(prefix.token_count(), suffix, prefix.query_keys(), span);
        let command = self.inspect_command(
            prefix,
            suffix,
            policy,
            (&mut obs, slot),
            gate,
            (SpanCommandMode::Geometry, None),
        )?;
        Ok((obs, slot, command))
    }

    // Neither a standalone teacher nor a paired candidate needs to clone the
    // three experts, fingerprint the prompt, or allocate a one-use fit batch.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn score_frozen_answer<'a>(
        &self,
        gate: &NativeCausalLmSpanCommandGate,
        policy: CausalLmSpanQueryPolicy,
        response: Option<&FrozenResponse>,
        prefix: &NativeCausalLmBoundRolePrefix,
        suffix: &'a [usize],
        targets: &[usize],
        field_start: usize,
    ) -> CausalLmResult<(RouteAnswer, Option<DeclaredValues<'a>>)> {
        let k = targets.len();
        learning::admit_counts(self, prefix, policy, suffix.len(), k, 0, 0)?;
        learning::check_ids(self, policy, suffix, targets)?;
        let span = self.query_span(policy)?;
        let (mut obs, slot, command) = self.frozen_command(gate, policy, prefix, suffix, span)?;
        let mut base_nll = Vec::with_capacity(k);
        let mut response_nll = response
            .filter(|_| command.score.is_some())
            .map(|_| Vec::with_capacity(k));
        let role_nll = if command.score.is_some() {
            let Cursor::Located(mut g) = self.start_observed_query_from(
                &prefix.cache,
                Some(prefix),
                &mut obs,
                suffix,
                k,
                span,
                field_start,
            )?
            else {
                return Err("scored command lost its declared source location".into());
            };
            let mut role = Vec::with_capacity(k);
            for &id in targets {
                let (b, r) = g.observe_route_teacher(id, |hidden, mut base, z| {
                    let b = loss(&base, id)?;
                    let r = loss(&z, id)?;
                    if let Some((expert, record)) = response.zip(response_nll.as_mut()) {
                        expert.apply(hidden.data(), base.data_mut())?;
                        record.push(loss(&base, id)?);
                    }
                    Ok((b, r))
                })?;
                base_nll.push(b);
                role.push(r);
            }
            Some(role)
        } else {
            let mut g = BaseCursor::new(prefix.cache.query_without_readout(suffix)?);
            for &id in targets {
                base_nll.push(loss(&g.teacher_row(id)?, id)?);
            }
            None
        };
        Ok((
            RouteAnswer {
                branches: CausalLmSpanCommandRiskAnswer {
                    command,
                    base_nll,
                    role_nll,
                },
                response_nll,
            },
            slot,
        ))
    }
}

impl NativeCausalLmSpanCommandRiskFit {
    pub fn propose_step(&self) -> CausalLmResult<CausalLmSpanCommandRiskUpdate> {
        if self.cases.is_empty() {
            return Err("command risk fit is empty".into());
        }
        let (ticks, partitions, before_mean_nll, deployed_mean_nll) =
            select(&self.cases, self.max_ticks, |t| {
                self.gate.protects_examples(t)
            });
        let gate = if ticks == 0 {
            None
        } else {
            Some(
                self.gate
                    .with_threshold(self.head.artifact_id(), self.policy, ticks)?,
            )
        };
        let count = |f: &dyn Fn(&Case) -> bool| self.cases.iter().filter(|c| f(c)).count();
        let report = CausalLmSpanCommandRiskReport {
            schema: "spiraltorch.command_risk_fit.v1",
            parent_gate_id: self.gate.gate_id().into(),
            deployed_gate_id: gate.as_ref().unwrap_or(&self.gate).gate_id().into(),
            head_id: self.head.artifact_id().into(),
            policy: self.policy,
            max_ticks: self.max_ticks,
            deployed_ticks: ticks,
            partitions,
            answers: self.cases.len(),
            scored_answers: count(&|c| c.score.is_some()),
            decisions: self.decisions,
            opened: count(&|c| !c.opens(0) && c.opens(ticks)),
            closed: count(&|c| c.opens(0) && !c.opens(ticks)),
            helped: count(&|c| c.nll(ticks) < c.nll(0)),
            hurt: count(&|c| c.nll(ticks) > c.nll(0)),
            before_mean_nll,
            deployed_mean_nll,
            status: if gate.is_some() {
                "accepted"
            } else {
                "no_measured_gain"
            },
        };
        Ok(CausalLmSpanCommandRiskUpdate { report, gate })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn shared_partition_preserves_ties_and_tiny_winning_losses() {
        for (z, ids) in [
            (vec![100., 0., 0.], [1, 0]),
            (vec![3., 3., 1.], [1, 0]),
            (vec![-1e20, 1e20, 0.], [0, 2]),
        ] {
            let v = Tensor::from_vec(1, z.len(), z.clone()).unwrap();
            let n = losses(&v, ids).unwrap();
            assert_eq!(
                n.map(f64::to_bits),
                ids.map(|i| raw_score(&z, i).nll.to_bits())
            );
            if z[0] == 100. {
                assert!(n[1] > 0. && n[1] < f64::EPSILON);
            }
        }
    }
    fn c(s: Option<f64>, b: f64, r: f64) -> Case {
        Case {
            prompt: [0; 32],
            command_id: None,
            slot: None,
            values: None,
            score: s,
            closed_nll: b,
            role_nll: s.map(|_| r),
        }
    }
    #[test]
    fn reachable_partitions_match_exhaustive_strict_thresholds_including_ties() {
        let mut a = vec![
            c(None, 2., 0.),
            c(Some(0.), 1., 0.2),
            c(Some(0.5), 0.1, 3.),
            c(Some(-0.5), 2., 0.5),
            c(Some(-0.5), 0., 2.),
            c(Some(-1.), 3., 1.),
            c(Some(1.), 1., 5.),
            c(Some(0.9999), 2., 1.),
        ];
        for _ in 0..a.len() {
            for limit in [0i16, 1, 511, 512, 513, 1023] {
                let (best, _, _, after) = select(&a, limit, |_| true);
                let exhaustive = (-limit..=limit)
                    .min_by(|&x, &y| {
                        risk(&a, x)
                            .total_cmp(&risk(&a, y))
                            .then_with(|| (x.abs(), x).cmp(&(y.abs(), y)))
                    })
                    .unwrap();
                assert_eq!(best, exhaustive);
                assert_eq!(after, risk(&a, exhaustive));
            }
            a.pop();
        }
        assert_eq!(select(&[c(Some(0.), 1., 0.)], 1, |_| false).0, 0);
        assert_eq!(select(&[c(Some(-0.5), 1., 0.)], 513, |_| true).0, -513);
        assert_eq!(select(&[c(Some(0.5), 0., 1.)], 512, |_| true).0, 512);
    }
}
