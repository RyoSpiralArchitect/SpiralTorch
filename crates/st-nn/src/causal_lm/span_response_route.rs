//! A portable, scoped pair of source threshold and frozen delegate vocabulary readout.
use super::{
    span_command::NativeCausalLmSpanCommandGate as Gate,
    span_delegate_response::NativeCausalLmSpanDelegateResponse as Response, CausalLmResult,
    CausalLmSpanCommandRiskAnswer, CausalLmSpanCommandRiskReport,
    CausalLmSpanQueryPolicy as Policy, NativeCausalLmBoundRoleArtifact as Head,
    NativeCausalLmBoundRolePrefix as Prefix, NativeCausalLmSpanCommandRiskFit as Risk,
};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::sync::Arc;

#[path = "span_response_compare.rs"]
mod compare;
pub use compare::{
    CausalLmResponseCompareBudget, CausalLmResponseComparison, CausalLmResponseTrajectory,
};

#[path = "span_complete_choice.rs"]
mod choice;
pub use choice::{
    CausalLmCompleteChoiceAnswer, CausalLmCompleteChoiceCosts, CausalLmCompleteChoicePair,
    CausalLmCompleteChoiceSupervision,
};
pub(crate) use choice::{ChoiceToken, ChoiceTrace};

#[path = "span_instruction_tilt.rs"]
mod instruction;
#[path = "span_instruction_margin.rs"]
mod margin;
pub use instruction::{
    CausalLmInstructionCandidate, CausalLmInstructionCandidateRanking, CausalLmInstructionFold,
    CausalLmInstructionHeldCost, CausalLmInstructionPairAnswer, CausalLmInstructionPairHoldout,
    CausalLmInstructionRadiusBand, CausalLmInstructionRadiusFitReport,
    CausalLmInstructionTiltReport, InstructionObjective, InstructionShiftDecision,
    NativeCausalLmInstructionCandidateScan, NativeCausalLmInstructionPairFit,
};
pub(crate) use instruction::{
    InstructionAdjustment, InstructionAxis, Observation as InstructionObservation,
};
pub use margin::CausalLmInstructionMargin;

#[path = "span_field_tie.rs"]
mod field_tie;
use super::context::AnswerCost;
pub(crate) use field_tie::{FieldTieScope, GradeClasses};

// Compare nearby projected rows in the target frame. Separately rounded
// partitions can be identical even when the new winner is a worse prediction.
// `row` supplies unchanged logits; each change supplies both served f32 endpoints.
pub(in crate::causal_lm) fn projected_loss(
    row: &[f32],
    target: usize,
    changes: &[(usize, f32, f32)],
    parent: [f64; 3],
    candidate: [f64; 3],
) -> [f64; 4] {
    use crate::causal_lm::sum::Sum;
    let delta = |a: f32, b: f32| f64::from(b) - f64::from(a);
    let absolute = |[a, b, c]: [f64; 3]| [a, b, c, 0.];
    // A subnormal tail times a small relative shift can underflow even
    // when the directly evaluated partition crosses a representable step.
    if !parent[2].is_normal() || !candidate[2].is_normal() {
        return absolute(candidate);
    }
    if changes.iter().any(|&(_, a, b)| delta(a, b).abs() > 1e-5) {
        return absolute(candidate);
    }
    if changes.iter().all(|&(_, a, b)| a == b) {
        return absolute(parent);
    }
    let changed = |i| changes.iter().find(|&&(id, _, _)| id == i);
    let dt = changed(target).map_or(0., |&(_, a, b)| delta(a, b));
    let mut shift = Sum::default();
    for (i, &v) in row.iter().enumerate() {
        let (old, relative) = match changed(i) {
            Some(&(_, a, b)) => (a, delta(a, b) - dt),
            None => (v, -dt),
        };
        if relative != 0. {
            shift.add(libm::exp(f64::from(old) - parent[0]) * libm::expm1(relative));
        }
    }
    let correction = libm::log1p(shift.value() / libm::exp(parent[2]));
    [parent[0], parent[1], parent[2], correction]
}

// Each answer contributes its mean token loss. Keep the exact token weights and
// the three log-loss terms until selection, not just until each reported mean.
fn projected_grid<'a>(
    width: usize,
    rows: impl ExactSizeIterator<Item = &'a [AnswerCost]>,
) -> (usize, Vec<f64>) {
    let count = rows.len();
    let mut totals = vec![AnswerCost::default(); width];
    for row in rows {
        debug_assert_eq!(row.len(), width);
        for (total, cost) in totals.iter_mut().zip(row) {
            total.accumulate(cost);
        }
    }
    let mut best = 0;
    for i in 1..width {
        if totals[i].compare(&totals[best]).is_lt() {
            best = i;
        }
    }
    (best, totals.iter().map(|s| s.answer_mean(count)).collect())
}

impl NativeCausalLmSpanResponseRoute {
    fn projected_counts(
        &self,
        prefix: &Prefix,
        n: usize,
        k: usize,
        prompts: usize,
        decisions: usize,
    ) -> CausalLmResult<usize> {
        self.0.head.admit_command_work(
            k,
            prompts,
            decisions,
            super::NativeCausalLmSpanCommandFit::DEFAULT_VOCAB_SCORES,
        )?;
        self.input_count(prefix, n, k)
    }
}

#[test]
fn projected_choice_keeps_strict_gains_below_the_display_ulp() {
    let mut fixed = [AnswerCost::default(), AnswerCost::default()];
    for cost in &mut fixed {
        cost.add_token(1, [std::f64::consts::LN_2]);
    }
    let moving = [40., 41.].map(|z| {
        let mut cost = AnswerCost::default();
        cost.add_token(2, [z, -z, libm::log1p(libm::exp(-z))]);
        cost.add_token(2, [1.]);
        cost
    });
    let (best, means) = projected_grid(2, [fixed.as_slice(), moving.as_slice()].into_iter());
    assert_eq!(means[0].to_bits(), means[1].to_bits());
    assert_eq!(best, 1);
    assert_eq!(projected_grid(2, [fixed.as_slice()].into_iter()).0, 0);
}

#[path = "span_projected_onset.rs"]
mod onset;
pub use onset::{CausalLmProjectedOnsetReport, NativeCausalLmProjectedOnsetFit};
#[path = "span_projected_stop.rs"]
mod stop;
pub(crate) use stop::StopRecipe;
#[path = "span_projected_continuation.rs"]
mod progress;
pub(crate) use progress::basis::{ContinuationBasis, ContinuationKnob};
pub(crate) use progress::ProgressPartition;
pub use progress::{
    CausalLmProjectedContinuationMode, CausalLmProjectedContinuationReport,
    CausalLmProjectedContinuationTrace, NativeCausalLmProjectedContinuationFit,
};
pub use stop::{
    CausalLmProjectedStopFitReport, CausalLmProjectedStopTrace, NativeCausalLmProjectedStopFit,
};
const FIELD_TIE_SCHEMA: &str = "spiraltorch.field_tied_instruction_route.v1";
const INSTRUCTION_SCHEMA: &str = "spiraltorch.paired_instruction_response_route.v1";
const SCHEMA: &str = "spiraltorch.paired_span_response_route.v1";
const VALUE_SCHEMA: &str = "spiraltorch.paired_span_value_response_route.v1";

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Recipe {
    schema: String,
    head: String,
    parent_gate: String,
    response: String,
    deployed_gate: String,
    policy: Policy,
    ticks: i16,
    // Only present on value routes. Threshold recipes retain their original canonical bytes.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    value_terms: Option<Vec<(usize, i16)>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    instruction: Option<[usize; 2]>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    field_tie: Option<FieldTieScope>,
}
struct Bound {
    recipe: Recipe,
    id: String,
    head: Head,
    gate: Gate,
    response: Response,
    adjustment: Option<InstructionAdjustment>,
}
/// Restore this small artifact against all three pinned parents. It never mutates or
/// makes the response generally portable to a different gate.
#[derive(Clone)]
pub struct NativeCausalLmSpanResponseRoute(Arc<Bound>);

pub struct NativeCausalLmSpanResponseRouteFit {
    pub(crate) risk: Risk,
    pub(crate) response: Response,
}
#[derive(Debug, Serialize)]
pub struct CausalLmSpanResponseRouteAnswer {
    #[serde(flatten)]
    pub branches: CausalLmSpanCommandRiskAnswer,
    /// A scored command has both expert losses even if the original threshold selects the source.
    /// An unscored clause always uses ordinary base logits; neither expert is evaluated.
    pub response_nll: Option<Vec<f64>>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum CausalLmTeacherBranch {
    Ordinary,
    Source,
    Response,
}

#[derive(Debug, Serialize)]
pub struct CausalLmTeacherArm {
    pub artifact_id: String,
    pub command: super::span_command::SpanCommandDecision,
    pub selected: CausalLmTeacherBranch,
}

/// Two deployed decisions on one physical gold history. Losses are stored once.
#[derive(Debug, Serialize)]
pub struct CausalLmSharedTeacherAnswer {
    pub schema: &'static str,
    pub arms: [CausalLmTeacherArm; 2],
    pub base_nll: Vec<f64>,
    pub role_nll: Option<Vec<f64>>,
    pub response_nll: Option<Vec<f64>>,
}
impl CausalLmSharedTeacherAnswer {
    pub fn selected_nll(&self, arm: usize) -> Option<&[f64]> {
        match self.arms.get(arm)?.selected {
            CausalLmTeacherBranch::Ordinary => Some(&self.base_nll),
            CausalLmTeacherBranch::Source => self.role_nll.as_deref(),
            CausalLmTeacherBranch::Response => self.response_nll.as_deref(),
        }
    }
}
#[derive(Debug, Serialize)]
pub struct CausalLmSpanResponseRouteReport {
    pub schema: &'static str,
    pub parent_response_id: String,
    pub route_id: String,
    /// All closed-branch costs here are the deployed ones, not the unmodified base proxy.
    pub threshold: CausalLmSpanCommandRiskReport,
}
#[derive(Debug, Serialize)]
pub struct CausalLmSpanValueResponseReport {
    pub schema: &'static str,
    pub parent_response_id: String,
    pub route_id: String,
    pub axis: super::CausalLmSpanCommandAxisReport,
}
pub struct CausalLmSpanResponseRouteUpdate<R = CausalLmSpanResponseRouteReport> {
    pub report: R,
    pub route: NativeCausalLmSpanResponseRoute,
}
impl NativeCausalLmSpanResponseRoute {
    pub const MAX_JSON_BYTES: usize = 2048;
    pub(crate) fn bind(
        head: &Head,
        parent: &Gate,
        response: &Response,
        policy: Policy,
        ticks: i16,
    ) -> CausalLmResult<Self> {
        head.check_delegate_response(parent, response, policy)?;
        if parent.is_calibrated() {
            return Err("paired threshold requires the original command contrast".into());
        }
        let gate = if ticks == 0 {
            parent.clone()
        } else {
            parent.with_threshold(head.artifact_id(), policy, ticks)?
        };
        Self::seal(head, parent, response, policy, gate, ticks, None)
    }
    pub(crate) fn bind_value(
        head: &Head,
        parent: &Gate,
        response: &Response,
        policy: Policy,
        deployed: Option<Gate>,
    ) -> CausalLmResult<Self> {
        let Some(gate) = deployed else {
            return Self::bind(head, parent, response, policy, 0);
        };
        head.check_delegate_response(parent, response, policy)?;
        gate.check_scope(head.artifact_id(), policy)?;
        let (ticks, terms) = gate.value_axis_parameters(parent)?;
        let terms = terms.to_vec();
        Self::seal(
            head,
            parent,
            response,
            policy,
            gate,
            ticks as i16,
            Some(terms),
        )
    }
    fn seal(
        head: &Head,
        parent: &Gate,
        response: &Response,
        policy: Policy,
        gate: Gate,
        ticks: i16,
        value_terms: Option<Vec<(usize, i16)>>,
    ) -> CausalLmResult<Self> {
        let recipe = Recipe {
            schema: if value_terms.is_some() {
                VALUE_SCHEMA
            } else {
                SCHEMA
            }
            .into(),
            head: head.artifact_id().into(),
            parent_gate: parent.gate_id().into(),
            response: response.artifact_id().into(),
            deployed_gate: gate.gate_id().into(),
            policy,
            ticks,
            value_terms,
            instruction: None,
            field_tie: None,
        };
        let raw = serde_json::to_vec(&recipe)?;
        if raw.len() > Self::MAX_JSON_BYTES {
            return Err("paired route exceeds recipe budget".into());
        }
        let id = format!("sha256:{:x}", Sha256::digest(&raw));
        Ok(Self(Arc::new(Bound {
            recipe,
            id,
            head: head.clone(),
            gate,
            response: response.clone(),
            adjustment: None,
        })))
    }
    pub fn from_json(
        head: &Head,
        parent: &Gate,
        response: &Response,
        raw: &[u8],
        expected_id: &str,
    ) -> CausalLmResult<Self> {
        let recipe = Self::read_recipe(raw, expected_id)?;
        if recipe.schema != SCHEMA || recipe.value_terms.is_some() {
            return Err("source-value route requires its frozen model".into());
        }
        Self::verify(
            Self::bind(head, parent, response, recipe.policy, recipe.ticks)?,
            expected_id,
        )
    }
    /// Restore either kind of route. For a value route the axis is rebuilt from its
    /// pinned model embeddings and quantized coefficients, never from supplied floats.
    pub fn from_model_json(
        model: &super::NativeCausalLm,
        head: &Head,
        parent: &Gate,
        response: &Response,
        raw: &[u8],
        expected_id: &str,
    ) -> CausalLmResult<Self> {
        let recipe = Self::read_recipe(raw, expected_id)?;
        if recipe.schema == INSTRUCTION_SCHEMA || recipe.schema == FIELD_TIE_SCHEMA {
            if recipe.value_terms.is_some()
                || (recipe.schema == FIELD_TIE_SCHEMA) != recipe.field_tie.is_some()
            {
                return Err("mixed instruction and source-value route recipe".into());
            }
            let ends = recipe.instruction.ok_or("missing instruction endpoints")?;
            let axis = InstructionAxis::new(model, parent, ends)?;
            let scope = if let Some(s) = recipe.field_tie {
                let reader = super::NativeCausalLmSpanFieldReader::bind(
                    head,
                    parent,
                    response,
                    recipe.policy,
                    &s.marker,
                    s.skip_tokens,
                )?;
                let rebuilt = reader.tie_scope(s.grade.clone())?;
                if rebuilt != s {
                    return Err("field scope identity or classes mismatch".into());
                }
                Some(rebuilt)
            } else {
                None
            };
            return Self::verify(
                Self::bind_instruction(
                    head,
                    parent,
                    response,
                    recipe.policy,
                    axis,
                    recipe.ticks,
                    scope,
                )?,
                expected_id,
            );
        }
        if model.base_model_identity() != parent.base_id()
            || parent.is_calibrated()
            || recipe.instruction.is_some()
        {
            return Err("paired route needs its frozen model and original contrast".into());
        }
        let route = match (recipe.schema.as_str(), recipe.value_terms) {
            (SCHEMA, None) => Self::bind(head, parent, response, recipe.policy, recipe.ticks)?,
            (VALUE_SCHEMA, Some(terms)) if recipe.ticks > 0 => {
                head.check_delegate_response(parent, response, recipe.policy)?;
                let gate = parent.restore_value_axis(
                    model,
                    head.artifact_id(),
                    recipe.policy,
                    recipe.ticks as u16,
                    &terms,
                )?;
                Self::bind_value(head, parent, response, recipe.policy, Some(gate))?
            }
            _ => return Err("unknown or malformed paired route recipe".into()),
        };
        Self::verify(route, expected_id)
    }
    fn read_recipe(raw: &[u8], expected_id: &str) -> CausalLmResult<Recipe> {
        if raw.len() > Self::MAX_JSON_BYTES
            || expected_id.len() != 71
            || format!("sha256:{:x}", Sha256::digest(raw)) != expected_id
        {
            return Err("paired route recipe size or identity mismatch".into());
        }
        Ok(serde_json::from_slice(raw)?)
    }
    fn verify(bound: Self, expected_id: &str) -> CausalLmResult<Self> {
        if bound.artifact_id() != expected_id {
            return Err("noncanonical paired route or incompatible parents".into());
        }
        Ok(bound)
    }
    pub fn artifact_id(&self) -> &str {
        &self.0.id
    }
    pub fn to_json(&self) -> CausalLmResult<String> {
        Ok(serde_json::to_string(&self.0.recipe)?)
    }
    pub fn input_count(&self, prefix: &Prefix, n: usize, horizon: usize) -> CausalLmResult<usize> {
        self.0
            .head
            .span_query_input_count(prefix, n, self.0.recipe.policy, horizon)
    }
    pub(crate) fn instruction_adjustment(&self) -> Option<&InstructionAdjustment> {
        self.0.adjustment.as_ref()
    }
    pub(crate) fn field_tie(&self) -> Option<&FieldTieScope> {
        self.0.recipe.field_tie.as_ref()
    }
    pub(crate) fn components(&self) -> (&Head, &Gate, &Response, Policy) {
        (
            &self.0.head,
            &self.0.gate,
            &self.0.response,
            self.0.recipe.policy,
        )
    }
}
impl Response {
    /// Learn only the routing threshold. Both expert heads and all decoder weights stay frozen.
    pub fn route_fit(
        &self,
        head: &Head,
        gate: &Gate,
        policy: Policy,
        max_ticks: usize,
    ) -> CausalLmResult<NativeCausalLmSpanResponseRouteFit> {
        head.check_delegate_response(gate, self, policy)?;
        let risk = head.command_risk_fit(gate, policy, max_ticks)?;
        Ok(NativeCausalLmSpanResponseRouteFit {
            risk,
            response: self.clone(),
        })
    }
}
