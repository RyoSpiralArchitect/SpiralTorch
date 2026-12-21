//! An optional vocabulary readout on confirmed geometric delegates. The learned
//! coefficients touch only supported output columns; no answer or mask enters decoding.
use super::{sum::Sum, CausalLmResult, CausalLmSpanQueryPolicy};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::sync::Arc;

#[cfg(test)]
#[path = "span_delegate_response_tests.rs"]
mod contract_tests;
#[path = "span_delegate_storage.rs"]
mod storage;
pub use storage::CausalLmDelegateStorageReport;
pub(crate) use storage::{report as storage_report, CapturePlan, CapturedOutput};
#[path = "span_delegate_response_train.rs"]
mod train;
pub(crate) use train::{fit, Case, Decision};
pub use train::{CausalLmDelegateResponseReport, CausalLmDelegateResponseUpdate};

const SCHEMA: &str = "spiraltorch.span_delegate_hidden_readout.v1";
const SCALE: f64 = 1024.;
const MAX_TICKS: u16 = 16 * 1024;
pub(crate) const MAX_COLUMNS: usize = 32;
pub(crate) const MAX_WIDTH: usize = 4096;
pub(crate) const MAX_PARAMS: usize = 65536;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DelegateFeatures {
    Bias,
    HiddenAffine,
}
impl DelegateFeatures {
    pub fn parse(s: &str) -> CausalLmResult<Self> {
        match s {
            "bias" => Ok(Self::Bias),
            "hidden_affine" => Ok(Self::HiddenAffine),
            _ => Err("expected bias or hidden_affine".into()),
        }
    }
    fn dim(self, width: usize) -> usize {
        if self == Self::Bias {
            1
        } else {
            1 + width
        }
    }
    fn input(self, h: &[f32]) -> CausalLmResult<Vec<f64>> {
        if h.is_empty() || h.iter().any(|v| !v.is_finite()) {
            return Err("invalid delegate hidden state".into());
        }
        if self == Self::Bias {
            return Ok(vec![1.]);
        }
        let norm = libm::sqrt(h.iter().map(|&x| f64::from(x) * f64::from(x)).sum());
        let mut x = Vec::with_capacity(h.len() + 1);
        let a = std::f64::consts::FRAC_1_SQRT_2;
        x.push(if norm == 0. { 1. } else { a });
        x.extend(h.iter().map(|&v| {
            if norm == 0. {
                0.
            } else {
                a * f64::from(v) / norm
            }
        }));
        Ok(x)
    }
}

#[derive(Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Stored {
    schema: String,
    base: String,
    head: String,
    gate: String,
    policy: CausalLmSpanQueryPolicy,
    width: usize,
    vocabulary: usize,
    features: DelegateFeatures,
    ticks: u16,
    rows: Vec<(usize, Vec<i16>)>,
}
struct Ready {
    s: Stored,
    id: String,
    inverse_norm: f64,
}

/// Immutable and scoped to the base, source head, command gate and query policy.
#[derive(Clone)]
pub struct NativeCausalLmSpanDelegateResponse(Arc<Ready>);

/// Bounded full or compact training observations; serving never retains the bank.
pub struct NativeCausalLmSpanDelegateFit {
    pub(crate) head: super::NativeCausalLmBoundRoleArtifact,
    pub(crate) gate: super::span_command::NativeCausalLmSpanCommandGate,
    pub(crate) policy: CausalLmSpanQueryPolicy,
    pub(crate) cases: Vec<Case>,
    pub(crate) capture: CapturePlan,
    pub(crate) decisions: usize,
}

#[derive(Clone, Debug, Serialize)]
pub struct DelegateResponseApplication {
    pub id: String,
    pub applied: bool,
}

fn valid_id(s: &str) -> bool {
    s.len() == 71
        && s.starts_with("sha256:")
        && s.as_bytes()[7..]
            .iter()
            .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(b))
}

impl NativeCausalLmSpanDelegateResponse {
    pub const MAX_JSON_BYTES: usize = 512 * 1024;
    fn admit(s: Stored) -> CausalLmResult<Self> {
        if s.schema != SCHEMA
            || [&s.base, &s.head, &s.gate].iter().any(|s| !valid_id(s))
            || !(1..=MAX_WIDTH).contains(&s.width)
            || !(1..=1 << 22).contains(&s.vocabulary)
            || s.policy.boundary_id >= s.vocabulary
            || !(1..=64).contains(&s.policy.max_query_tokens)
            || !(1..=MAX_TICKS).contains(&s.ticks)
            || !(1..=MAX_COLUMNS).contains(&s.rows.len())
        {
            return Err("invalid delegate response scope, shape, or gain".into());
        }
        let dim = s.features.dim(s.width);
        if dim * s.rows.len() > MAX_PARAMS
            || s.rows.windows(2).any(|w| w[0].0 >= w[1].0)
            || s.rows
                .iter()
                .any(|(id, row)| *id >= s.vocabulary || row.len() != dim || row.contains(&i16::MIN))
        {
            return Err("invalid delegate response support or parameter array".into());
        }
        if !s
            .rows
            .iter()
            .flat_map(|(_, r)| r)
            .any(|&q| q.unsigned_abs() == 32767)
        {
            return Err("noncanonical quantized delegate direction".into());
        }
        let inverse_norm = inverse_norm(&s.rows);
        let raw = serde_json::to_vec(&s)?;
        if raw.len() > Self::MAX_JSON_BYTES {
            return Err("delegate response exceeds recipe budget".into());
        }
        let id = format!("sha256:{:x}", Sha256::digest(&raw));
        Ok(Self(Arc::new(Ready {
            s,
            id,
            inverse_norm,
        })))
    }
    pub fn from_json(raw: &[u8], expected_id: &str) -> CausalLmResult<Self> {
        if raw.len() > Self::MAX_JSON_BYTES
            || !valid_id(expected_id)
            || format!("sha256:{:x}", Sha256::digest(raw)) != expected_id
        {
            return Err("delegate response identity or size mismatch".into());
        }
        let v = Self::admit(serde_json::from_slice(raw)?)?;
        if v.artifact_id() != expected_id {
            return Err("expected canonical delegate response bytes".into());
        }
        Ok(v)
    }
    pub fn artifact_id(&self) -> &str {
        &self.0.id
    }
    pub fn to_json(&self) -> CausalLmResult<String> {
        Ok(serde_json::to_string(&self.0.s)?)
    }
    pub(crate) fn check(
        &self,
        base: &str,
        head: &str,
        gate: &str,
        policy: CausalLmSpanQueryPolicy,
        width: usize,
        vocab: usize,
    ) -> CausalLmResult<()> {
        let s = &self.0.s;
        if s.base != base
            || s.head != head
            || s.gate != gate
            || s.policy != policy
            || s.width != width
            || s.vocabulary != vocab
        {
            return Err(
                "delegate response belongs to another runtime, head, gate, or policy".into(),
            );
        }
        Ok(())
    }
    pub(crate) fn apply(&self, hidden: &[f32], z: &mut [f32]) -> CausalLmResult<()> {
        let s = &self.0.s;
        if hidden.len() != s.width || z.len() != s.vocabulary {
            return Err("delegate response runtime shape mismatch".into());
        }
        let x = s.features.input(hidden)?;
        for (id, row) in &s.rows {
            z[*id] = shifted(z[*id], projection(row, &x, self.0.inverse_norm), s.ticks)?;
        }
        Ok(())
    }
}

fn inverse_norm(rows: &[(usize, Vec<i16>)]) -> f64 {
    // The integer sum is exactly representable at the configured parameter cap.
    1. / libm::sqrt(
        rows.iter()
            .flat_map(|(_, v)| v)
            .map(|&q| f64::from(q) * f64::from(q))
            .sum(),
    )
}
fn projection(row: &[i16], x: &[f64], inv: f64) -> f64 {
    let mut sum = Sum::default();
    for (&q, &f) in row.iter().zip(x) {
        sum.add(f64::from(q) * f)
    }
    sum.value() * inv
}
fn shifted(base: f32, p: f64, t: u16) -> CausalLmResult<f32> {
    let result = (f64::from(base) + (f64::from(t) / SCALE) * p) as f32;
    if !result.is_finite() {
        return Err("nonfinite delegate response logit".into());
    }
    Ok(result)
}
