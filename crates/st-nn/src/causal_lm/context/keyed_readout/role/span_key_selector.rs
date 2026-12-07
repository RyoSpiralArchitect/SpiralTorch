//! Optional three-way omission classifier, tied to one frozen head and inventory grammar.
use super::*;
use std::collections::BTreeMap;

#[path = "span_key_selector_fit.rs"]
mod fit;
pub use fit::{CausalLmSpanKeyFitPlan, CausalLmSpanKeyFitReport};

const SCHEMA: &str = "spiraltorch.span_key_selector.angular_markers.v1";
const MAX_WIDTH: usize = 4096;

#[derive(Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
enum Mode {
    Both,
    PrefixOnly,
    HeaderOnly,
}
impl Mode {
    fn active(self, side: usize) -> bool {
        matches!(
            (self, side),
            (Self::Both, _) | (Self::PrefixOnly, 0) | (Self::HeaderOnly, 1)
        )
    }
}

#[derive(Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Wire {
    schema: String,
    parent_id: String,
    policy: CausalLmSpanInventoryPolicy,
    width: usize,
    mode: Mode,
    min_margin_bits: u32,
    bias_bits: u32,
    weight_bits: Vec<u32>,
    report: fit::StoredFit,
}

/// Scores are unnormalized log odds against a no-omission class fixed at zero.
/// Candidate IDs label the scores but never enter their features.
#[derive(Clone, Debug, Serialize, PartialEq)]
pub struct CausalLmSpanKeyDecision {
    pub selector_id: String,
    pub candidate_ids: [usize; 3],
    pub scores: [f64; 3],
    pub best_gap: f64,
    pub required_gap: f64,
    pub dropped_id: Option<usize>,
}

pub struct NativeCausalLmSpanKeySelector {
    wire: Wire,
    id: String,
    weights: Vec<f32>,
    report: CausalLmSpanKeyFitReport,
}

fn unit(model: &NativeCausalLm, id: usize) -> CausalLmResult<Vec<f32>> {
    let row = model.token.gather_rows(&[id])?;
    let sum = row
        .data()
        .iter()
        .map(|&x| f64::from(x) * f64::from(x))
        .sum::<f64>();
    if !sum.is_finite() {
        return Err("nonfinite span selector embedding".into());
    }
    let len = libm::sqrt(sum);
    Ok(row
        .data()
        .iter()
        .map(|&x| {
            if len == 0. {
                0.
            } else {
                (f64::from(x) / len) as f32
            }
        })
        .collect())
}

struct Table {
    rows: Vec<Vec<f32>>,
    ids: BTreeMap<usize, usize>,
}
impl Table {
    fn new(width: usize) -> Self {
        Self {
            rows: vec![vec![0.; width]],
            ids: BTreeMap::new(),
        }
    }
    fn markers(
        &mut self,
        model: &NativeCausalLm,
        c: &[Shared; 3],
    ) -> CausalLmResult<[[usize; 2]; 3]> {
        let mut m = [[0; 2]; 3];
        for (i, hit) in c.iter().enumerate() {
            for (side, marker) in hit.markers.iter().enumerate() {
                if let Some(id) = marker {
                    m[i][side] = match self.ids.get(id) {
                        Some(&index) => index,
                        None => {
                            let row = unit(model, *id)?;
                            let index = self.rows.len();
                            self.rows.push(row);
                            self.ids.insert(*id, index);
                            index
                        }
                    };
                }
            }
        }
        Ok(m)
    }
}

fn choose(scores: [f64; 3], required: f64) -> (f64, Option<usize>) {
    let mut best = 0;
    for i in 1..3 {
        if scores[i] > scores[best] {
            best = i;
        }
    }
    let rival = (0..3)
        .filter(|&i| i != best)
        .fold(0_f64, |v, i| v.max(scores[i]));
    let gap = scores[best] - rival;
    (gap, (gap >= required).then_some(best))
}

impl NativeCausalLmSpanKeySelector {
    pub const MAX_BYTES: usize = 192 * 1024;
    fn new(wire: Wire) -> CausalLmResult<Self> {
        let w = wire.width;
        let margin = f32::from_bits(wire.min_margin_bits);
        let bias = f32::from_bits(wire.bias_bits);
        let report = wire.report.decode();
        if wire.schema != SCHEMA
            || !valid_id(&wire.parent_id)
            || !(1..=MAX_WIDTH).contains(&w)
            || !(2..=128).contains(&wire.policy.max_prefix_tokens)
            || !(1..=64).contains(&wire.policy.max_query_tokens)
            || !(margin > 0. && margin <= 16.)
            || !(bias.abs() <= 1024.)
            || wire.weight_bits.len() != 2 * w
            || !report.valid()
        {
            return Err("invalid span key selector contract".into());
        }
        let weights: Vec<_> = wire
            .weight_bits
            .iter()
            .copied()
            .map(f32::from_bits)
            .collect();
        if !weights
            .iter()
            .enumerate()
            .all(|(i, v)| v.abs() <= 1024. && (wire.mode.active(i / w) || v.to_bits() == 0))
        {
            return Err("invalid or nonzero disabled span selector weights".into());
        }
        let raw = serde_json::to_vec(&wire)?;
        if raw.len() > Self::MAX_BYTES {
            return Err("span selector exceeds wire budget".into());
        }
        Ok(Self {
            id: format!("sha256:{:x}", Sha256::digest(raw)),
            wire,
            weights,
            report,
        })
    }
    pub fn selector_id(&self) -> &str {
        &self.id
    }
    pub fn parent_id(&self) -> &str {
        &self.wire.parent_id
    }
    pub fn report(&self) -> &CausalLmSpanKeyFitReport {
        &self.report
    }
    pub fn to_json(&self) -> CausalLmResult<String> {
        Ok(serde_json::to_string(&self.wire)?)
    }
    pub fn from_json(raw: &[u8], expected_id: &str) -> CausalLmResult<Self> {
        if raw.len() > Self::MAX_BYTES || !valid_id(expected_id) {
            return Err("invalid span selector size or pin".into());
        }
        let s = Self::new(serde_json::from_slice(raw)?)?;
        if s.id != expected_id {
            return Err("span selector identity mismatch".into());
        }
        Ok(s)
    }
    pub(super) fn admit(
        &self,
        h: &NativeCausalLmBoundRoleArtifact,
        policy: CausalLmSpanInventoryPolicy,
    ) -> CausalLmResult<()> {
        if self.parent_id() != h.artifact_id()
            || self.wire.policy != policy
            || self.wire.width != h.payload.runtime.width
        {
            return Err("span selector parent or grammar mismatch".into());
        }
        Ok(())
    }
    pub(super) fn decide(
        &self,
        model: &NativeCausalLm,
        c: &[Shared; 3],
    ) -> CausalLmResult<CausalLmSpanKeyDecision> {
        let w = self.wire.width;
        let mut table = Table::new(w);
        let m = table.markers(model, c)?;
        let scores = m.map(|row| {
            let mut z = f64::from(f32::from_bits(self.wire.bias_bits));
            for (side, ix) in row.into_iter().enumerate() {
                if self.wire.mode.active(side) {
                    z += self.weights[side * w..(side + 1) * w]
                        .iter()
                        .zip(&table.rows[ix])
                        .map(|(&a, &b)| f64::from(a) * f64::from(b))
                        .sum::<f64>();
                }
            }
            z
        });
        let required_gap = f64::from(f32::from_bits(self.wire.min_margin_bits));
        let (best_gap, drop) = choose(scores, required_gap);
        Ok(CausalLmSpanKeyDecision {
            selector_id: self.id.clone(),
            candidate_ids: c.map(|x| x.id),
            scores,
            best_gap,
            required_gap,
            dropped_id: drop.map(|i| c[i].id),
        })
    }
    /// Admit the parent, grammar, KV budget and horizon before copying foreign IDs.
    pub fn input_count(
        &self,
        h: &NativeCausalLmBoundRoleArtifact,
        inv: &NativeCausalLmSpanInventory,
        n: usize,
        horizon: usize,
    ) -> CausalLmResult<usize> {
        self.admit(h, inv.policy)?;
        h.inventory_query_input_count(inv, n, horizon)
    }
    pub fn query_generator(
        &self,
        h: &NativeCausalLmBoundRoleArtifact,
        inv: &NativeCausalLmSpanInventory,
        ids: &[usize],
        horizon: usize,
    ) -> CausalLmResult<NativeCausalLmSpanQueryGenerator> {
        h.inventory_query_inner(inv, ids, horizon, Some(self))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn neither_a_tie_nor_the_largest_negative_logit_can_override_abstention() {
        assert_eq!(choose([4., 4., 0.], 0.5), (0., None));
        assert_eq!(choose([-1., -2., -3.], 0.5), (-1., None));
        assert_eq!(choose([0., 1., 0.6], 0.5).1, None);
        assert_eq!(choose([0., 1., 0.5], 0.5).1, Some(1));
    }
}
