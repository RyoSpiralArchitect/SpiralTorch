//! A signed, one-dimensional correction to an already deployed command gate.
//! Only the two instruction words differ within a training pair; experts never move.
use super::*;
use crate::causal_lm::{
    context::AnswerCost,
    span_command::{axis::LearnedAxis, SpanCommandDecision, TICK_SCALE},
    NativeCausalLm as Model,
};
use std::collections::{BTreeMap, BTreeSet};

#[path = "span_instruction_acquisition.rs"]
mod acquisition;
pub use acquisition::{
    CausalLmInstructionCandidate, CausalLmInstructionCandidateRanking,
    NativeCausalLmInstructionCandidateScan,
};

#[path = "span_instruction_fit_checkpoint.rs"]
mod checkpoint;

#[path = "span_instruction_radius_fit.rs"]
mod radius_fit;
pub use radius_fit::{CausalLmInstructionRadiusBand, CausalLmInstructionRadiusFitReport};

#[path = "span_instruction_holdout.rs"]
mod holdout;
pub use holdout::{
    CausalLmInstructionFold, CausalLmInstructionHeldCost, CausalLmInstructionPairHoldout,
};

const MAX_TICKS: i16 = 16 * 1024;
pub(crate) struct InstructionAxis {
    pub(crate) ends: [usize; 2],
    axis: LearnedAxis,
    pub(crate) endpoints: [f64; 2],
}
impl InstructionAxis {
    pub(crate) fn new(m: &Model, g: &Gate, ends: [usize; 2]) -> CausalLmResult<Arc<Self>> {
        let axis = g.instruction_axis(m, ends)?;
        let endpoints = [axis.slope(m, ends[0])?, axis.slope(m, ends[1])?];
        Ok(Arc::new(Self {
            ends,
            axis,
            endpoints,
        }))
    }
}
#[derive(Clone, Debug, Serialize)]
pub struct InstructionShiftDecision {
    pub parent_gate_id: String,
    pub before_score: f64,
    pub alignment: f64,
    pub ticks: i16,
}
pub(crate) struct InstructionAdjustment {
    scope: Option<FieldTieScope>,
    axis: Arc<InstructionAxis>,
    ticks: i16,
    id: String,
}
fn moved(s: f64, d: f64, t: i16) -> f64 {
    s + (f64::from(t) / TICK_SCALE) * d
}
impl InstructionAdjustment {
    pub(crate) fn apply(
        &self,
        m: &Model,
        g: &Gate,
        d: &mut SpanCommandDecision,
        declaration: Option<crate::causal_lm::span_command::value::DeclaredValues<'_>>,
    ) -> CausalLmResult<()> {
        if self.scope.as_ref().is_some_and(|s| {
            !s.matches(declaration)
                || d.score.is_none()
                || d.command_id.is_some_and(|w| g.original_anchor(w))
        }) {
            return Ok(());
        }
        let parent = std::mem::replace(&mut d.gate_id, self.id.clone());
        if let Some(s) = d.score {
            let word = d.command_id.ok_or("scored instruction lacks its command")?;
            let alignment = if g.original_anchor(word) {
                0.
            } else {
                self.axis.axis.slope(m, word)?
            };
            let score = moved(s, alignment, self.ticks);
            d.instruction_shift = Some(InstructionShiftDecision {
                parent_gate_id: parent,
                before_score: s,
                alignment,
                ticks: self.ticks,
            });
            d.score = Some(score);
            d.allow_role = score > f64::from(d.threshold_ticks.unwrap_or(0)) / TICK_SCALE;
            d.reason = if d.allow_role {
                "command_copy"
            } else {
                "command_delegate"
            };
        }
        Ok(())
    }
}
impl NativeCausalLmSpanResponseRoute {
    pub(crate) fn bind_instruction(
        head: &Head,
        parent: &Gate,
        response: &Response,
        policy: Policy,
        axis: Arc<InstructionAxis>,
        ticks: i16,
        scope: Option<FieldTieScope>,
    ) -> CausalLmResult<Self> {
        head.check_delegate_response(parent, response, policy)?;
        if ticks.unsigned_abs() > MAX_TICKS as u16 {
            return Err("instruction correction exceeds the signed tick bound".into());
        }
        let ends = axis.ends;
        let gate_id = if ticks == 0 {
            parent.gate_id().to_owned()
        } else {
            let mut h = Sha256::new();
            if let Some(s) = &scope {
                h.update(b"spiraltorch.field_tied_command_tilt.v1\0");
                h.update(serde_json::to_vec(s)?);
            } else {
                h.update(b"spiraltorch.command_instruction_tilt.v1\0");
            }
            h.update(parent.gate_id());
            h.update(head.artifact_id());
            for n in [
                policy.boundary_id,
                policy.max_query_tokens,
                ends[0],
                ends[1],
            ] {
                h.update((n as u64).to_le_bytes());
            }
            h.update(ticks.to_le_bytes());
            format!("sha256:{:x}", h.finalize())
        };
        let recipe = Recipe {
            schema: if scope.is_some() {
                FIELD_TIE_SCHEMA
            } else {
                INSTRUCTION_SCHEMA
            }
            .into(),
            head: head.artifact_id().into(),
            parent_gate: parent.gate_id().into(),
            deployed_gate: gate_id.clone(),
            response: response.artifact_id().into(),
            policy,
            ticks,
            value_terms: None,
            instruction: Some(ends),
            field_tie: scope.clone(),
        };
        let raw = serde_json::to_vec(&recipe)?;
        if raw.len() > Self::MAX_JSON_BYTES {
            return Err("instruction recipe exceeds byte bound".into());
        }
        Ok(Self(Arc::new(Bound {
            id: format!("sha256:{:x}", Sha256::digest(raw)),
            recipe,
            head: head.clone(),
            gate: parent.clone(),
            response: response.clone(),
            adjustment: (ticks != 0).then_some(InstructionAdjustment {
                scope,
                axis,
                ticks,
                id: gate_id,
            }),
        })))
    }
}

#[derive(Clone, Copy, Debug, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum InstructionObjective {
    Ordinary,
    Response,
}
fn loss_kind(choice: bool) -> &'static str {
    if choice {
        "conditional_over_two_complete_sequences"
    } else {
        "per_answer_mean_full_vocab_nll"
    }
}
impl InstructionObjective {
    pub fn parse(s: &str) -> CausalLmResult<Self> {
        match s {
            "ordinary" => Ok(Self::Ordinary),
            "response" => Ok(Self::Response),
            _ => Err("expected ordinary or response closed cost".into()),
        }
    }
}
#[derive(Debug, Serialize)]
pub struct CausalLmInstructionPairAnswer {
    pub first: CausalLmSpanResponseRouteAnswer,
    pub second: CausalLmSpanResponseRouteAnswer,
    pub alignments: [f64; 2],
}
#[derive(Debug, Serialize)]
pub struct CausalLmInstructionTiltReport {
    pub schema: &'static str,
    pub parent_gate: String,
    pub response: String,
    pub route_id: String,
    pub deployed_gate: String,
    pub objective: InstructionObjective,
    pub ticks: i16,
    pub max_ticks: i16,
    pub candidates: usize,
    pub pairs: usize,
    pub decisions: usize,
    pub before_ordinary_nll: f64,
    pub after_ordinary_nll: f64,
    pub before_response_nll: f64,
    pub after_response_nll: f64,
    pub status: &'static str,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub choice_supervision: Option<CausalLmCompleteChoiceSupervision>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub grade_tie_pairs: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub training_margin: Option<CausalLmInstructionMargin>,
}
pub(crate) struct Observation {
    // Absolute answers retain their unrounded source, ordinary and response costs.
    // Complete choices already have one conditional scalar per branch.
    pub(in crate::causal_lm) precise: Option<[AnswerCost; 3]>,
    pub(crate) score: f64,
    pub(crate) cut: f64,
    pub(crate) alignment: f64,
    pub(crate) source: f64,
    pub(crate) ordinary: f64,
    pub(crate) response: f64,
}
impl Observation {
    fn accumulate(&self, total: &mut AnswerCost, open: bool, objective: InstructionObjective) {
        if let Some(costs) = &self.precise {
            let i = match (open, objective) {
                (true, _) => 0,
                (false, InstructionObjective::Ordinary) => 1,
                (false, InstructionObjective::Response) => 2,
            };
            total.accumulate(&costs[i]);
        } else {
            total.add_token(
                1,
                [if open {
                    self.source
                } else {
                    self.closed_cost(objective)
                }],
            );
        }
    }

    fn open(&self, t: i16) -> bool {
        moved(self.score, self.alignment, t) > self.cut
    }

    fn closed_cost(&self, objective: InstructionObjective) -> f64 {
        match objective {
            InstructionObjective::Ordinary => self.ordinary,
            InstructionObjective::Response => self.response,
        }
    }
}
pub(crate) struct CollectedPair {
    index: usize,
    rows: [Observation; 2],
    lengths: [u8; 2],
    eligible: bool,
    concordant: Option<bool>,
}

pub struct NativeCausalLmInstructionPairFit {
    pub(crate) field_tie: Option<FieldTieScope>,
    pub(crate) tie_pairs: usize,
    pub(crate) head: Head,
    pub(crate) parent: Gate,
    pub(crate) response: Response,
    pub(crate) policy: Policy,
    pub(crate) axis: Arc<InstructionAxis>,
    pub(crate) cases: BTreeMap<[u8; 32], CollectedPair>,
    pub(crate) decisions: usize,
    encoded_bytes: usize,
    pub(crate) concordant_choices: Option<usize>,
    limit: i16,
}
impl Response {
    pub fn instruction_pair_fit(
        &self,
        model: &Model,
        head: &Head,
        parent: &Gate,
        policy: Policy,
        endpoints: [usize; 2],
        max_ticks: usize,
    ) -> CausalLmResult<NativeCausalLmInstructionPairFit> {
        head.check_delegate_response(parent, self, policy)?;
        if max_ticks > MAX_TICKS as usize {
            return Err("instruction tilt budget exceeds 16384 ticks".into());
        }
        let axis = InstructionAxis::new(model, parent, endpoints)?;
        Ok(NativeCausalLmInstructionPairFit {
            field_tie: None,
            tie_pairs: 0,
            head: head.clone(),
            parent: parent.clone(),
            response: self.clone(),
            policy,
            axis,
            cases: BTreeMap::new(),
            decisions: 0,
            encoded_bytes: 0,
            concordant_choices: None,
            limit: max_ticks as i16,
        })
    }
}
fn candidates<'a>(rows: impl Iterator<Item = &'a Observation>, limit: i16) -> Vec<i16> {
    let mut candidates = BTreeSet::from([0]);
    for x in rows {
        for sign in [-1, 1] {
            if x.open(0) == x.open(sign * limit) {
                continue;
            }
            let (mut lo, mut hi) = (1, limit);
            while lo < hi {
                let mid = lo + (hi - lo) / 2;
                if x.open(sign * mid) == x.open(0) {
                    lo = mid + 1
                } else {
                    hi = mid
                }
            }
            candidates.insert(sign * lo);
        }
    }
    let mut out: Vec<_> = candidates.into_iter().collect();
    out.sort_by_key(|&t| (t.unsigned_abs(), t));
    out
}
struct Optimum {
    trial: Vec<i16>,
    winner: i16,
    base: [f64; 2],
    best: [f64; 2],
}

fn optimum<'a>(
    rows: impl Iterator<Item = &'a Observation> + Clone,
    pairs: usize,
    limit: i16,
    objective: InstructionObjective,
) -> Optimum {
    optimum_and_ties(rows, pairs, limit, objective, None)
}

fn optimum_and_ties<'a>(
    rows: impl Iterator<Item = &'a Observation> + Clone,
    pairs: usize,
    limit: i16,
    objective: InstructionObjective,
    mut ties: Option<&mut Vec<i16>>,
) -> Optimum {
    let risks = |t| {
        let (mut a, mut b) = (AnswerCost::default(), AnswerCost::default());
        for x in rows.clone() {
            let on = x.open(t);
            x.accumulate(&mut a, on, InstructionObjective::Ordinary);
            x.accumulate(&mut b, on, InstructionObjective::Response);
        }
        [a, b]
    };
    let trial = candidates(rows.clone(), limit);
    let base = risks(0);
    let which = match objective {
        InstructionObjective::Ordinary => 0,
        InstructionObjective::Response => 1,
    };
    let (mut winner, mut best) = (0, base.clone());
    if let Some(v) = &mut ties {
        v.clear();
        v.push(0);
    }
    for &t in trial.iter().skip(1) {
        let r = risks(t);
        let order = r[which].compare(&best[which]);
        if order.is_lt() {
            winner = t;
            best = r;
            if let Some(v) = &mut ties {
                v.clear();
            }
        }
        if let Some(v) = &mut ties {
            if order.is_le() {
                v.push(t);
            }
        }
    }
    Optimum {
        trial,
        winner,
        base: base.map(|x| x.answer_mean(2 * pairs)),
        best: best.map(|x| x.answer_mean(2 * pairs)),
    }
}

impl NativeCausalLmInstructionPairFit {
    pub(crate) fn record_pair(
        &mut self,
        digest: [u8; 32],
        rows: [Observation; 2],
        lengths: [usize; 2],
        eligible: bool,
        concordant: Option<bool>,
    ) -> CausalLmResult<()> {
        if (!self.cases.is_empty() && self.concordant_choices.is_some() != concordant.is_some())
            || (self.field_tie.is_none() && !eligible)
            || (concordant.is_some() && lengths == [1, 1])
            || rows
                .iter()
                .any(|r| r.precise.is_some() == concordant.is_some())
        {
            return Err("incompatible instruction pair supervision or eligibility".into());
        }
        let index = self.cases.len();
        let repeats = if concordant.is_some() { 2 } else { 1 };
        let mut decisions = self.decisions;
        for (i, k) in lengths.into_iter().cycle().take(2 * repeats).enumerate() {
            self.head.admit_command_work(
                k,
                index * 2 * repeats + i,
                decisions,
                crate::causal_lm::NativeCausalLmSpanCommandFit::DEFAULT_VOCAB_SCORES,
            )?;
            decisions += k;
        }
        if self.cases.contains_key(&digest) {
            return Err("duplicate physical instruction pair".into());
        }
        let pair = CollectedPair {
            index,
            rows,
            lengths: lengths.map(|k| k as u8),
            eligible,
            concordant,
        };
        self.encoded_bytes = self.appended_size(digest, &pair)?;
        self.cases.insert(digest, pair);
        self.decisions = decisions;
        self.tie_pairs += usize::from(self.field_tie.is_some() && eligible);
        if let Some(same) = concordant {
            *self.concordant_choices.get_or_insert(0) += usize::from(same);
        }
        Ok(())
    }

    pub fn propose_step(
        &self,
        objective: InstructionObjective,
    ) -> CausalLmResult<CausalLmSpanResponseRouteUpdate<CausalLmInstructionTiltReport>> {
        self.select_step(objective, None)
    }

    /// Keep every branch decision of the minimum-movement optimum. For a strict
    /// improvement, move the least additional distance needed for the requested
    /// symmetric tick radius, or attain the largest feasible radius. This is a
    /// training-set coefficient guarantee, not a certificate for new prompts.
    pub fn propose_stable_step(
        &self,
        objective: InstructionObjective,
        radius_ticks: usize,
    ) -> CausalLmResult<CausalLmSpanResponseRouteUpdate<CausalLmInstructionTiltReport>> {
        if radius_ticks > self.limit as usize {
            return Err("training margin radius exceeds the fitted tick budget".into());
        }
        self.select_step(objective, Some(radius_ticks as u16))
    }
    fn select_step(
        &self,
        objective: InstructionObjective,
        radius: Option<u16>,
    ) -> CausalLmResult<CausalLmSpanResponseRouteUpdate<CausalLmInstructionTiltReport>> {
        if self.cases.is_empty() {
            return Err("instruction fit has no complete pairs".into());
        }
        let Optimum {
            trial,
            mut winner,
            base,
            best,
        } = optimum(
            self.cases.values().flat_map(|p| &p.rows),
            self.cases.len(),
            self.limit,
            objective,
        );
        let training_margin = radius.map(|radius| {
            let (stable, certificate) = super::margin::select(&trial, winner, self.limit, radius);
            winner = stable;
            certificate
        });
        let route = NativeCausalLmSpanResponseRoute::bind_instruction(
            &self.head,
            &self.parent,
            &self.response,
            self.policy,
            self.axis.clone(),
            winner,
            self.field_tie.clone(),
        )?;
        let report = CausalLmInstructionTiltReport {
            schema: if self.field_tie.is_some() {
                "spiraltorch.field_tied_instruction_fit.v1"
            } else if self.concordant_choices.is_some() {
                "spiraltorch.instruction_complete_choice_fit.v1"
            } else {
                "spiraltorch.instruction_pair_cost_fit.v1"
            },
            parent_gate: self.parent.gate_id().into(),
            response: self.response.artifact_id().into(),
            route_id: route.artifact_id().into(),
            deployed_gate: route.0.recipe.deployed_gate.clone(),
            objective,
            ticks: winner,
            max_ticks: self.limit,
            candidates: trial.len(),
            pairs: self.cases.len(),
            decisions: self.decisions,
            grade_tie_pairs: self.field_tie.as_ref().map(|_| self.tie_pairs),
            training_margin,
            before_ordinary_nll: base[0],
            after_ordinary_nll: best[0],
            before_response_nll: base[1],
            after_response_nll: best[1],
            choice_supervision: self.concordant_choices.map(|n| {
                CausalLmCompleteChoiceSupervision {
                    normalization: "conditional_over_two_complete_sequences",
                    teacher_paths: 4 * self.cases.len(),
                    concordant_pairs: n,
                }
            }),
            status: if winner == 0 {
                "kept_parent"
            } else {
                "accepted"
            },
        };
        Ok(CausalLmSpanResponseRouteUpdate { report, route })
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn constant_controls_cannot_hide_a_choice_gain() {
        let row = |alignment, source, ordinary| Observation {
            alignment,
            source,
            ordinary,
            score: 0.,
            cut: 0.,
            response: ordinary,
            precise: None,
        };
        let control = || row(0., 0., libm::log(2.));
        let small = row(
            1.,
            libm::log1p(libm::exp(-41.)),
            libm::log1p(libm::exp(-40.)),
        );
        let rows = [small, control(), control(), control()];
        for n in [1, 2] {
            let opt = optimum(rows[..2 * n].iter(), n, 1, InstructionObjective::Response);
            assert_eq!(opt.winner, 1);
        }
    }

    #[test]
    fn absolute_answer_corrections_preserve_the_winner_across_serialization() {
        let h = 2_f64.powi(60);
        let answer = |shift| {
            let mut s = AnswerCost::default();
            s.add_token(2, [h, shift]);
            s
        };
        let exact = [answer(-4.), answer(0.), answer(0.)];
        let restored = exact.each_ref().map(|x| {
            let mean = x.answer_mean(1);
            let bits = serde_json::to_string(
                &x.corrections(mean)
                    .into_iter()
                    .map(f64::to_bits)
                    .collect::<Vec<_>>(),
            )
            .unwrap();
            let parts = serde_json::from_str::<Vec<u64>>(&bits)
                .unwrap()
                .into_iter()
                .map(f64::from_bits)
                .collect::<Vec<_>>();
            AnswerCost::from_corrections(mean, &parts).unwrap()
        });
        for costs in [exact, restored] {
            let rows = [
                Observation {
                    score: 0.,
                    cut: 0.,
                    alignment: 1.,
                    source: h / 2.,
                    ordinary: h / 2.,
                    response: h / 2.,
                    precise: Some(costs),
                },
                Observation {
                    score: 0.,
                    cut: 0.,
                    alignment: 1.,
                    source: 2.,
                    ordinary: 1.,
                    response: 1.,
                    precise: None,
                },
            ];
            let opt = optimum(rows.iter(), 1, 1, InstructionObjective::Ordinary);
            assert_eq!(opt.base, opt.best);
            assert_eq!(opt.winner, 1);
        }
    }

    #[test]
    fn symmetric_training_margin_matches_a_brute_force_decision_oracle() {
        let rows: Vec<_> = [
            (0., 1., 0.),
            (0., -1., 0.),
            (1. / 1024., -1., 0.),
            (-1. / 1024., 1., 0.),
            (0.25, 0.125, 0.125),
            (0.7, -0.5, -0.2),
            (0., 0., 0.),
            (-0.3, 1e-12, 0.),
            (16., 1., 0.),
            (-16., -1., 0.),
        ]
        .into_iter()
        .map(|(score, alignment, cut)| Observation {
            precise: None,
            score,
            alignment,
            cut,
            source: 0.,
            ordinary: 1.,
            response: 2.,
        })
        .collect();
        for limit in [0, 1, 7, 256, 16384] {
            let cs = candidates(rows.iter(), limit);
            let pattern = |t| {
                rows.iter()
                    .enumerate()
                    .fold(0u32, |mask, (i, x)| mask | (u32::from(x.open(t)) << i))
            };
            let mut cells = BTreeMap::<u32, Vec<i16>>::new();
            for t in -limit..=limit {
                cells.entry(pattern(t)).or_default().push(t);
            }
            for points in cells.values() {
                let nearest = *points
                    .iter()
                    .min_by_key(|&&t| (t.unsigned_abs(), t))
                    .unwrap();
                let (low, high) = (points[0], *points.last().unwrap());
                assert!(cs.contains(&nearest));
                for request in [0, 1, 7, 256, limit as u16]
                    .into_iter()
                    .filter(|&n| n <= limit as u16)
                {
                    let (t, r) = super::super::margin::select(&cs, nearest, limit, request);
                    let dist = |t: i16| {
                        (i32::from(t) - i32::from(low)).min(i32::from(high) - i32::from(t)) as u16
                    };
                    let expected = if nearest == 0 {
                        0
                    } else {
                        *points
                            .iter()
                            .min_by_key(|&&x| {
                                (request.saturating_sub(dist(x)), x.unsigned_abs(), x)
                            })
                            .unwrap()
                    };
                    assert_eq!(
                        (
                            r.decision_interval,
                            r.nearest_ticks,
                            t,
                            r.certified_radius_ticks
                        ),
                        ([low, high], nearest, expected, dist(expected))
                    );
                }
            }
        }
        let (t, r) = super::super::margin::select(&[0], 0, MAX_TICKS, MAX_TICKS as u16);
        assert_eq!((t, r.certified_radius_ticks), (0, MAX_TICKS as u16));
    }
    #[test]
    fn strict_signed_boundaries_cover_each_reachable_partition() {
        let rows: Vec<_> = [
            (-0.25, 1.),
            (0.25, -1.),
            (0., -0.5),
            (0., 0.),
            (-0.013, 0.02),
            (1., 0.33333),
        ]
        .into_iter()
        .map(|(s, a)| Observation {
            precise: None,
            score: s,
            alignment: a,
            cut: 0.,
            source: 0.,
            ordinary: 0.,
            response: 0.,
        })
        .collect();
        for limit in [0, 1, 256, 1023, 16384] {
            let cs = candidates(rows.iter(), limit);
            let pat = |t| rows.iter().map(|x| x.open(t)).collect::<Vec<_>>();
            let mut nearest = BTreeMap::new();
            for t in -limit..=limit {
                let k = (t.unsigned_abs(), t);
                nearest
                    .entry(pat(t))
                    .and_modify(|v| {
                        if k < *v {
                            *v = k
                        }
                    })
                    .or_insert(k);
            }
            for (_, (_, t)) in nearest {
                assert!(cs.contains(&t))
            }
        }
    }
}
