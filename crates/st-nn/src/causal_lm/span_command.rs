//! Opt-in whole-role veto for the bounded `command key boundary` query grammar.
//! Only frozen token embeddings and the two training label sets define the separator.
use super::{CausalLmResult, NativeCausalLm};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

const SCHEMA: &str = "spiraltorch.span_command_contrast.v1";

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

#[derive(Debug, Serialize)]
pub struct SpanCommandDecision {
    pub gate_id: String,
    pub mode: SpanCommandMode,
    pub syntax_reason: &'static str,
    pub command_id: Option<usize>,
    /// Signed distance in units of the training half-gap. No score for controls or malformed clauses.
    pub score: Option<f64>,
    pub allow_role: bool,
    pub reason: &'static str,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Recipe {
    schema: String,
    base: String,
    copy: Vec<usize>,
    delegate: Vec<usize>,
}

pub struct NativeCausalLmSpanCommandGate {
    recipe: Recipe,
    id: String,
    direction: Vec<f64>,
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
    pub const MAX_JSON_BYTES: usize = 2048;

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
        };
        let id = format!("sha256:{:x}", Sha256::digest(serde_json::to_vec(&recipe)?));
        Ok(Self {
            recipe,
            id,
            direction,
            lo,
            hi,
        })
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
        let r: Recipe = serde_json::from_slice(raw)?;
        if r.schema != SCHEMA || r.base != model.base_id {
            return Err("command gate schema or frozen base mismatch".into());
        }
        let gate = Self::fit(model, &r.copy, &r.delegate)?;
        if gate.id != expected_id || gate.to_json()?.as_bytes() != raw {
            return Err("command gate identity or canonical recipe mismatch".into());
        }
        Ok(gate)
    }

    pub(crate) fn decide(
        &self,
        model: &NativeCausalLm,
        mode: SpanCommandMode,
        syntax: &'static str,
        command: Option<usize>,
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
                let s = (raw - (self.hi + self.lo) * 0.5) / ((self.hi - self.lo) * 0.5);
                d.score = Some(s);
                d.allow_role = s > 0.;
            }
        }
        d.reason = if d.allow_role {
            "command_copy"
        } else {
            "command_delegate"
        };
        Ok(d)
    }
}
