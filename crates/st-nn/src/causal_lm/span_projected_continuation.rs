//! Learn how to continue a still-supported field. Both directions use the same parent KV history.
use super::*;
use crate::causal_lm::sum::Sum;
use std::collections::BTreeMap;

#[path = "span_continuation_basis.rs"]
pub(crate) mod basis;
pub(crate) use basis::ProgressPartition;

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CausalLmProjectedContinuationMode {
    BoostSuccessor,
    DeferDelimiter,
}
impl CausalLmProjectedContinuationMode {
    pub const ALL: [Self; 2] = [Self::BoostSuccessor, Self::DeferDelimiter];
    pub fn parse(name: &str) -> CausalLmResult<Self> {
        match name {
            "boost_successor" => Ok(Self::BoostSuccessor),
            "defer_delimiter" => Ok(Self::DeferDelimiter),
            _ => Err("unknown projected continuation mode".into()),
        }
    }
    pub(crate) fn index(self) -> usize {
        match self {
            Self::BoostSuccessor => 0,
            Self::DeferDelimiter => 1,
        }
    }
}
use CausalLmProjectedContinuationMode as Mode;

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Recipe {
    schema: String,
    parent_stop: String,
    onset_ticks: u16,
    stop_ticks: u16,
    mode: Mode,
    continuation_ticks: u16,
}
pub(crate) struct BoundContinuation {
    pub(crate) parent: StopRecipe,
    pub(crate) stop_id: String,
    pub(crate) mode: Mode,
    pub(crate) ticks: u16,
}
#[derive(Debug, Serialize)]
pub struct CausalLmProjectedContinuationReport {
    pub schema: &'static str,
    pub mode: Mode,
    pub prompts: usize,
    pub decisions: usize,
    pub moving_positions: usize,
    pub grid_ticks: Vec<u16>,
    pub mean_answer_nll: Vec<f64>,
    pub continuation_ticks: u16,
    pub recipe: String,
    pub artifact_id: String,
}
#[derive(Debug, Serialize)]
pub struct CausalLmProjectedContinuationTrace {
    pub schema: &'static str,
    pub mode: Mode,
    pub eligible: bool,
    pub delimiter: usize,
    /// Positive mass indexed by actual next source token, observed before consuming each teacher ID.
    pub next_columns: Vec<Vec<(usize, f64)>>,
    pub parent_nll: Vec<f64>,
    pub nll: Vec<f64>,
}
pub struct NativeCausalLmProjectedContinuationFit {
    pub(crate) route: NativeCausalLmSpanResponseRoute,
    pub(crate) parent: StopRecipe,
    pub(crate) stop_id: String,
    pub(crate) grid: Vec<u16>,
    pub(crate) cases: BTreeMap<[u8; 32], [Vec<f64>; 2]>,
    pub(crate) decisions: usize,
    pub(crate) moving: usize,
}

impl NativeCausalLmSpanResponseRoute {
    pub const MAX_CONTINUATION_BYTES: usize = 384;
    pub fn projected_continuation_fit(
        &self,
        stop: &[u8],
        id: &str,
        grid: &[u16],
    ) -> CausalLmResult<NativeCausalLmProjectedContinuationFit> {
        let parent = self.restore_stop(stop, id)?;
        if grid.is_empty()
            || grid[0] != 0
            || grid.len() > NativeCausalLmProjectedOnsetFit::MAX_GRID
            || grid.windows(2).any(|p| p[0] >= p[1])
        {
            return Err(
                "continuation grid must strictly increase from zero (at most 16 weights)".into(),
            );
        }
        Ok(NativeCausalLmProjectedContinuationFit {
            route: self.clone(),
            parent,
            stop_id: id.into(),
            grid: grid.to_vec(),
            cases: BTreeMap::new(),
            decisions: 0,
            moving: 0,
        })
    }
    fn continuation_recipe(
        &self,
        onset_ticks: u16,
        stop_ticks: u16,
        mode: Mode,
        continuation_ticks: u16,
    ) -> CausalLmResult<(String, String)> {
        let (_, parent_stop) = self.stop_recipe(onset_ticks, stop_ticks)?;
        let raw = serde_json::to_string(&Recipe {
            schema: "spiraltorch.projected_addressed_continuation.v1".into(),
            parent_stop,
            onset_ticks,
            stop_ticks,
            mode,
            continuation_ticks,
        })?;
        let pin = format!("sha256:{:x}", Sha256::digest(raw.as_bytes()));
        Ok((raw, pin))
    }
    pub(crate) fn restore_continuation(
        &self,
        raw: &[u8],
        id: &str,
    ) -> CausalLmResult<BoundContinuation> {
        if raw.len() > Self::MAX_CONTINUATION_BYTES
            || id.len() != 71
            || format!("sha256:{:x}", Sha256::digest(raw)) != id
        {
            return Err("continuation size or digest mismatch".into());
        }
        let r: Recipe = serde_json::from_slice(raw)?;
        if self
            .continuation_recipe(r.onset_ticks, r.stop_ticks, r.mode, r.continuation_ticks)?
            .0
            .as_bytes()
            != raw
        {
            return Err("wrong parent stop or noncanonical continuation".into());
        }
        let (stop, stop_id) = self.stop_recipe(r.onset_ticks, r.stop_ticks)?;
        let parent = serde_json::from_str(&stop)?;
        Ok(BoundContinuation {
            parent,
            stop_id,
            mode: r.mode,
            ticks: r.continuation_ticks,
        })
    }
}
impl NativeCausalLmProjectedContinuationFit {
    pub fn input_counts(&self, pre: &Prefix, n: usize, k: usize) -> CausalLmResult<()> {
        if self.cases.len() >= 128 || self.decisions.checked_add(k).is_none_or(|d| d > 512) {
            return Err("projected continuation training budget exceeded".into());
        }
        self.route.teacher_counts(pre, n, k)
    }
    pub fn propose(&self, mode: Mode) -> CausalLmResult<CausalLmProjectedContinuationReport> {
        let n = self.cases.len();
        if n == 0 {
            return Err("empty projected continuation fit".into());
        }
        let means: Vec<_> = (0..self.grid.len())
            .map(|i| {
                let mut s = Sum::default();
                for row in self.cases.values() {
                    s.add(row[mode.index()][i]);
                }
                s.mean(n as u64)
            })
            .collect();
        let k = (0..means.len())
            .reduce(|a, b| if means[b] < means[a] { b } else { a })
            .unwrap();
        let ticks = self.grid[k];
        let (recipe, artifact_id) = self.route.continuation_recipe(
            self.parent.onset_ticks,
            self.parent.stop_ticks,
            mode,
            ticks,
        )?;
        Ok(CausalLmProjectedContinuationReport {
            schema: "spiraltorch.projected_addressed_continuation_fit.v1",
            mode,
            prompts: n,
            decisions: self.decisions,
            moving_positions: self.moving,
            grid_ticks: self.grid.clone(),
            mean_answer_nll: means,
            continuation_ticks: ticks,
            recipe,
            artifact_id,
        })
    }
}
