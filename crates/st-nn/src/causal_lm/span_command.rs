//! Opt-in whole-role veto for the bounded `command key boundary` query grammar.
//! Frozen command examples define the initial contrast. Paired full-answer losses
//! can learn a head-bound offset or a direction orthogonal to the original anchors.
use super::{CausalLmResult, CausalLmSpanQueryPolicy, NativeCausalLm};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

#[path = "span_command_axis.rs"]
pub(crate) mod axis;
#[path = "span_command_declaration.rs"]
pub(crate) mod declaration;
#[path = "span_value_reliability.rs"]
mod reliability;
#[path = "span_source_value.rs"]
pub(crate) mod value;
use axis::{AxisRecipe, LearnedAxis};
use declaration::Conditioning;
pub use reliability::{
    SpanValueReliability, SpanValueReliabilityDecision, SpanValueReliabilityFitReport,
};
const SCHEMA: &str = "spiraltorch.span_command_contrast.v1";
const ORIENTED: &str = "spiraltorch.span_command_axis_gate.v1";
const DECLARATION: &str = "spiraltorch.span_command_declaration_axis_gate.v1";
const VALUE: &str = "spiraltorch.span_source_value_axis_gate.v1";
const ROUTED: &str = "spiraltorch.span_command_risk_gate.v1";
pub(crate) const TICK_SCALE: f64 = 1024.;

#[derive(Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Calibration {
    head: String,
    policy: CausalLmSpanQueryPolicy,
    ticks: i16,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum SpanCommandMode {
    Geometry,
    SeenCopy,
    Bypass,
}
impl SpanCommandMode {
    pub fn parse(s: &str) -> CausalLmResult<Self> {
        match s {
            "geometry" => Ok(Self::Geometry),
            "seen_copy" => Ok(Self::SeenCopy),
            "bypass" => Ok(Self::Bypass),
            _ => Err("expected geometry, seen_copy or bypass command mode".into()),
        }
    }
    pub fn name(self) -> &'static str {
        match self {
            Self::Geometry => "geometry",
            Self::SeenCopy => "seen_copy",
            Self::Bypass => "bypass",
        }
    }
}

/// Training risk under independently bounded additive errors in each normalized command score.
#[derive(Debug, Serialize)]
pub struct SpanCommandMarginReport {
    pub score_radius_ticks: u16,
    pub before_worst_mean_nll: f64,
    pub deployed_worst_mean_nll: f64,
    pub before_ambiguous: usize,
    pub deployed_ambiguous: usize,
    pub selection: &'static str,
}

#[derive(Clone, Debug, Serialize)]
pub struct SpanCommandDecision {
    pub gate_id: String,
    pub mode: SpanCommandMode,
    pub syntax_reason: &'static str,
    pub command_id: Option<usize>,
    /// Signed distance in units of the training half-gap. No score for controls or malformed clauses.
    pub score: Option<f64>,
    /// Nonzero only for a scored learned geometry decision; compare score to ticks/1024.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub threshold_ticks: Option<i16>,
    /// For a learned direction only: the original normalized contrast score, before the residual.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub parent_score: Option<f64>,
    /// Only for a contextual geometry score: 0 or 1 in observed declaration order.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub declaration_index: Option<u8>,
    /// Only for explicit value-consensus serving. A malformed clause has no score or bounds.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reliability: Option<SpanValueReliabilityDecision>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub delegate_response: Option<super::span_delegate_response::DelegateResponseApplication>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub instruction_shift: Option<super::span_response_route::InstructionShiftDecision>,
    pub allow_role: bool,
    pub reason: &'static str,
}
impl SpanCommandDecision {
    pub(crate) fn confirmed_delegate(&self) -> bool {
        self.mode == SpanCommandMode::Geometry
            && self.score.is_some()
            && !self.allow_role
            && self.reason == "command_delegate"
    }
}

#[derive(Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Recipe {
    schema: String,
    base: String,
    copy: Vec<usize>,
    delegate: Vec<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    calibration: Option<Calibration>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    axis: Option<AxisRecipe>,
}

#[derive(Clone)]
pub struct NativeCausalLmSpanCommandGate {
    recipe: Recipe,
    id: String,
    direction: Vec<f64>,
    residual: Option<Vec<f64>>,
    lo: f64,
    hi: f64,
}

fn normalized(row: &[f32]) -> CausalLmResult<Option<Vec<f64>>> {
    let n = libm::sqrt(row.iter().map(|&v| f64::from(v) * f64::from(v)).sum());
    if !n.is_finite() {
        return Err("nonfinite command embedding".into());
    }
    Ok((n > 0.).then(|| row.iter().map(|&v| f64::from(v) / n).collect()))
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

fn unit(model: &NativeCausalLm, id: usize) -> CausalLmResult<Option<Vec<f64>>> {
    if id >= model.config.vocabulary {
        return Err("command outside model vocabulary".into());
    }
    normalized(model.token.gather_rows(&[id])?.data())
}

impl NativeCausalLmSpanCommandGate {
    pub const MAX_PER_CLASS: usize = 32;
    pub const MAX_JSON_BYTES: usize = 4096;

    /// Two unordered, disjoint sets of instruction IDs. No prompt, payload or answer is observed.
    pub fn fit(model: &NativeCausalLm, copy: &[usize], delegate: &[usize]) -> CausalLmResult<Self> {
        let canon = |ids: &[usize]| -> CausalLmResult<Vec<usize>> {
            if !(1..=Self::MAX_PER_CLASS).contains(&ids.len()) {
                return Err("expected 1..=32 training commands per class".into());
            }
            let mut out = ids.to_vec();
            out.sort_unstable();
            if out.windows(2).any(|w| w[0] == w[1])
                || out.iter().any(|&id| id >= model.config.vocabulary)
            {
                return Err("duplicate or out-of-vocabulary training command".into());
            }
            Ok(out)
        };
        let copy = canon(copy)?;
        let delegate = canon(delegate)?;
        if copy.iter().any(|id| delegate.binary_search(id).is_ok()) || model.config.width > 16384 {
            return Err("conflicting command labels or excessive embedding width".into());
        }
        let n = copy.len();
        let rows = copy
            .iter()
            .chain(&delegate)
            .map(|&id| unit(model, id)?.ok_or_else(|| "zero training command embedding".into()))
            .collect::<CausalLmResult<Vec<_>>>()?;
        let mut direction = vec![0.; model.config.width];
        for (i, x) in rows.iter().enumerate() {
            let scale = if i < n {
                1. / n as f64
            } else {
                -1. / delegate.len() as f64
            };
            for (d, x) in direction.iter_mut().zip(x) {
                *d += scale * x;
            }
        }
        let lo = rows[n..]
            .iter()
            .map(|x| dot(x, &direction))
            .fold(f64::NEG_INFINITY, f64::max);
        let hi = rows[..n]
            .iter()
            .map(|x| dot(x, &direction))
            .fold(f64::INFINITY, f64::min);
        if hi - lo <= 64. * f64::EPSILON * (1. + hi.abs().max(lo.abs())) {
            return Err("command classes do not separate on their centroid contrast".into());
        }
        let recipe = Recipe {
            schema: SCHEMA.to_owned(),
            base: model.base_id.clone(),
            copy,
            delegate,
            calibration: None,
            axis: None,
        };
        let id = format!("sha256:{:x}", Sha256::digest(serde_json::to_vec(&recipe)?));
        Ok(Self {
            recipe,
            id,
            direction,
            residual: None,
            lo,
            hi,
        })
    }

    pub(crate) fn base_id(&self) -> &str {
        &self.recipe.base
    }

    fn score_raw(&self, raw: f64) -> f64 {
        (raw - (self.hi + self.lo) * 0.5) / ((self.hi - self.lo) * 0.5)
    }

    pub(crate) fn value_leverage(&self, s: f64) -> f64 {
        // Semicircle through the immutable class margins: zero at and outside either training anchor.
        let lo = self.score_raw(self.lo);
        let u = ((s - lo) / (self.score_raw(self.hi) - lo)).clamp(0., 1.);
        2. * libm::sqrt(u * (1. - u))
    }

    pub(crate) fn original_anchor(&self, id: usize) -> bool {
        self.recipe.copy.binary_search(&id).is_ok()
            || self.recipe.delegate.binary_search(&id).is_ok()
    }
    pub(crate) fn instruction_axis(
        &self,
        m: &NativeCausalLm,
        ends: [usize; 2],
    ) -> CausalLmResult<axis::LearnedAxis> {
        if m.base_model_identity() != self.base_id()
            || ends[0] == ends[1]
            || ends.iter().any(|&id| self.original_anchor(id))
        {
            return Err(
                "instruction endpoints must be distinct, non-anchor commands on the frozen model"
                    .into(),
            );
        }
        let root = Self::fit(m, &self.recipe.copy, &self.recipe.delegate)?;
        let mut terms = [(ends[0], -i16::MAX), (ends[1], i16::MAX)];
        terms.sort_unstable();
        axis::restore(&root, m, &terms)
    }

    pub(crate) fn protects_examples(&self, ticks: i16) -> bool {
        let cut = f64::from(ticks) / TICK_SCALE;
        self.score_raw(self.lo) <= cut && self.score_raw(self.hi) > cut
    }

    pub(crate) fn require_value_axis(&self) -> CausalLmResult<()> {
        if self.recipe.schema != VALUE {
            return Err("value consensus requires a learned source-value gate".into());
        }
        Ok(())
    }

    pub(crate) fn is_calibrated(&self) -> bool {
        self.recipe.calibration.is_some() || self.recipe.axis.is_some()
    }

    pub(crate) fn threshold_ticks(&self) -> Option<i16> {
        self.recipe.calibration.as_ref().map(|c| c.ticks)
    }

    pub(crate) fn check_scope(
        &self,
        head: &str,
        policy: CausalLmSpanQueryPolicy,
    ) -> CausalLmResult<()> {
        if self
            .recipe
            .calibration
            .as_ref()
            .is_some_and(|c| c.head != head || c.policy != policy)
            || self
                .recipe
                .axis
                .as_ref()
                .is_some_and(|a| a.head != head || a.policy != policy)
        {
            return Err("learned command gate belongs to another head or query policy".into());
        }
        Ok(())
    }

    pub(crate) fn value_axis_parameters(
        &self,
        parent: &Self,
    ) -> CausalLmResult<(u16, &[(usize, i16)])> {
        if parent.is_calibrated()
            || self.base_id() != parent.base_id()
            || self.recipe.copy != parent.recipe.copy
            || self.recipe.delegate != parent.recipe.delegate
        {
            return Err("source-value gate belongs to a different parent contrast".into());
        }
        self.require_value_axis()?;
        let a = self
            .recipe
            .axis
            .as_ref()
            .ok_or("missing source-value axis")?;
        Ok((a.ticks, &a.terms))
    }

    pub(crate) fn restore_value_axis(
        &self,
        model: &NativeCausalLm,
        head: &str,
        policy: CausalLmSpanQueryPolicy,
        ticks: u16,
        terms: &[(usize, i16)],
    ) -> CausalLmResult<Self> {
        if self.is_calibrated()
            || self.base_id() != model.base_model_identity()
            || policy.boundary_id >= model.config.vocabulary
        {
            return Err("value route requires its original contrast and frozen model".into());
        }
        self.with_axis(
            head,
            policy,
            ticks,
            axis::restore(self, model, terms)?,
            Conditioning::ByValue,
        )
    }

    pub(crate) fn with_threshold(
        &self,
        head: &str,
        policy: CausalLmSpanQueryPolicy,
        ticks: i16,
    ) -> CausalLmResult<Self> {
        if self.is_calibrated()
            || ticks == 0
            || ticks.unsigned_abs() > 1023
            || !self.protects_examples(ticks)
            || !Self::valid_scope(head, policy)
        {
            return Err("invalid or unprotected command threshold".into());
        }
        let mut g = self.clone();
        g.recipe.schema = ROUTED.into();
        g.recipe.calibration = Some(Calibration {
            head: head.into(),
            policy,
            ticks,
        });
        g.id = format!(
            "sha256:{:x}",
            Sha256::digest(serde_json::to_vec(&g.recipe)?)
        );
        Ok(g)
    }

    fn valid_scope(head: &str, policy: CausalLmSpanQueryPolicy) -> bool {
        (1..=64).contains(&policy.max_query_tokens)
            && head.strip_prefix("sha256:").is_some_and(|h| {
                h.len() == 64
                    && h.bytes()
                        .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
            })
    }

    pub(crate) fn with_axis(
        &self,
        head: &str,
        policy: CausalLmSpanQueryPolicy,
        ticks: u16,
        axis: LearnedAxis,
        condition: Conditioning,
    ) -> CausalLmResult<Self> {
        if self.is_calibrated()
            || !Self::valid_scope(head, policy)
            || !(1..=axis::MAX_TICKS).contains(&ticks)
        {
            return Err("invalid command direction scope or step".into());
        }
        let mut g = self.clone();
        g.recipe.schema = match condition {
            Conditioning::Command => ORIENTED,
            Conditioning::ByDeclaration => DECLARATION,
            Conditioning::ByValue => VALUE,
        }
        .into();
        g.recipe.axis = Some(AxisRecipe {
            head: head.into(),
            policy,
            ticks,
            terms: axis.terms,
        });
        g.residual = Some(axis.vector);
        g.id = format!(
            "sha256:{:x}",
            Sha256::digest(serde_json::to_vec(&g.recipe)?)
        );
        Ok(g)
    }

    pub fn gate_id(&self) -> &str {
        &self.id
    }
    pub fn to_json(&self) -> CausalLmResult<String> {
        Ok(serde_json::to_string(&self.recipe)?)
    }

    /// Rebuild from canonical content-bound evidence and immutable embeddings, not foreign floats.
    pub fn from_json(
        model: &NativeCausalLm,
        raw: &[u8],
        expected_id: &str,
    ) -> CausalLmResult<Self> {
        if raw.len() > Self::MAX_JSON_BYTES || expected_id.len() != 71 {
            return Err("invalid command recipe size or identity".into());
        }
        if format!("sha256:{:x}", Sha256::digest(raw)) != expected_id {
            return Err("command gate recipe hash mismatch".into());
        }
        let r: Recipe = serde_json::from_slice(raw)?;
        if r.base != model.base_id {
            return Err("command gate frozen base mismatch".into());
        }
        let gate = Self::fit(model, &r.copy, &r.delegate)?;
        let gate = match (r.schema.as_str(), r.calibration, r.axis) {
            (SCHEMA, None, None) => gate,
            (ROUTED, Some(c), None) if c.policy.boundary_id < model.config.vocabulary => {
                gate.with_threshold(&c.head, c.policy, c.ticks)?
            }
            (schema @ (ORIENTED | DECLARATION | VALUE), None, Some(a))
                if a.policy.boundary_id < model.config.vocabulary =>
            {
                let axis = axis::restore(&gate, model, &a.terms)?;
                let condition = match schema {
                    VALUE => Conditioning::ByValue,
                    DECLARATION => Conditioning::ByDeclaration,
                    _ => Conditioning::Command,
                };
                gate.with_axis(&a.head, a.policy, a.ticks, axis, condition)?
            }
            _ => return Err("command gate schema or calibration mismatch".into()),
        };
        if gate.id != expected_id || gate.to_json()?.as_bytes() != raw {
            return Err("command gate identity or canonical recipe mismatch".into());
        }
        Ok(gate)
    }

    #[cfg(test)]
    pub(crate) fn decide(
        &self,
        model: &NativeCausalLm,
        mode: SpanCommandMode,
        syntax: &'static str,
        command: Option<usize>,
    ) -> CausalLmResult<SpanCommandDecision> {
        self.decide_at(model, mode, syntax, command, None)
    }

    #[cfg(test)]
    pub(crate) fn decide_at(
        &self,
        model: &NativeCausalLm,
        mode: SpanCommandMode,
        syntax: &'static str,
        command: Option<usize>,
        pair: Option<value::DeclaredValues<'_>>,
    ) -> CausalLmResult<SpanCommandDecision> {
        self.decide_with_policy(model, (mode, None), syntax, command, pair)
    }

    pub(crate) fn decide_with_policy(
        &self,
        model: &NativeCausalLm,
        (mode, bounds): (SpanCommandMode, Option<SpanValueReliability>),
        syntax: &'static str,
        command: Option<usize>,
        pair: Option<value::DeclaredValues<'_>>,
    ) -> CausalLmResult<SpanCommandDecision> {
        if self.recipe.base != model.base_id {
            return Err("command gate belongs to a different frozen base".into());
        }
        let mut d = SpanCommandDecision {
            gate_id: self.id.clone(),
            mode,
            syntax_reason: syntax,
            command_id: command,
            score: None,
            threshold_ticks: None,
            parent_score: None,
            declaration_index: None,
            reliability: None,
            delegate_response: None,
            instruction_shift: None,
            allow_role: false,
            reason: "syntax_abstained",
        };
        if syntax != "located" {
            return Ok(d);
        }
        let Some(id) = command else {
            d.reason = "unsupported_command_clause";
            return Ok(d);
        };
        match mode {
            SpanCommandMode::Bypass => {
                d.reason = "command_bypass";
                return Ok(d);
            }
            SpanCommandMode::SeenCopy => {
                d.allow_role = self.recipe.copy.binary_search(&id).is_ok();
            }
            SpanCommandMode::Geometry => {
                let Some(x) = unit(model, id)? else {
                    d.reason = "zero_command_embedding";
                    return Ok(d);
                };
                let raw = dot(&self.direction, &x);
                let parent = self.score_raw(raw);
                let s = match (&self.recipe.axis, &self.residual) {
                    (Some(a), Some(v)) => {
                        let slope = if matches!(self.recipe.schema.as_str(), DECLARATION | VALUE) {
                            let Some(observed) = pair else {
                                d.reason = "missing_declaration_context";
                                return Ok(d);
                            };
                            d.declaration_index = Some(observed.slot.index());
                            if self.recipe.schema == VALUE {
                                let weight = self.value_leverage(parent);
                                if weight == 0. {
                                    0.
                                } else {
                                    value::slope(observed.contrast().weighted(weight), |id| {
                                        value::project(model, v, id)
                                    })?
                                }
                            } else {
                                observed.slot.sign() * dot(v, &x)
                            }
                        } else {
                            dot(v, &x)
                        };
                        d.parent_score = Some(parent);
                        d.reliability = bounds.map(|b| b.decision(parent, slope, a.ticks));
                        axis::adjusted(parent, slope, a.ticks)
                    }
                    (None, None) => parent,
                    _ => return Err("incomplete command direction".into()),
                };
                d.score = Some(s);
                d.threshold_ticks = self.threshold_ticks();
                d.allow_role = s > f64::from(d.threshold_ticks.unwrap_or(0)) / TICK_SCALE;
            }
        }
        if d.reliability
            .as_ref()
            .is_some_and(|w| w.consensus == "ambiguous")
        {
            d.allow_role = false;
            d.reason = "source_value_uncertain";
            return Ok(d);
        }
        d.reason = if d.allow_role {
            "command_copy"
        } else {
            "command_delegate"
        };
        Ok(d)
    }
}
