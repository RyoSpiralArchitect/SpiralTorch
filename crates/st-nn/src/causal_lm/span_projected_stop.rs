//! A soft delimiter learned on full answers, bound to the previously fitted onset and route.
use super::*;
use crate::causal_lm::sum::Sum;
use std::collections::BTreeMap;

#[derive(Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct StopRecipe {
    schema: String,
    parent: String,
    pub(crate) onset: String,
    pub(crate) onset_ticks: u16,
    pub(crate) stop_ticks: u16,
}

#[derive(Debug, Serialize)]
pub struct CausalLmProjectedStopTrace {
    pub schema: &'static str,
    pub eligible: bool,
    pub delimiter: usize,
    /// The physical addressed-end mass measured before the teacher target enters KV.
    pub end_mass: Vec<f64>,
    pub parent_nll: Vec<f64>,
    pub nll: Vec<f64>,
}

#[derive(Debug, Serialize)]
pub struct CausalLmProjectedStopFitReport {
    pub schema: &'static str,
    pub prompts: usize,
    pub decisions: usize,
    pub endpoint_positions: usize,
    pub grid_ticks: Vec<u16>,
    pub mean_answer_nll: Vec<f64>,
    pub stop_ticks: u16,
    pub recipe: String,
    pub artifact_id: String,
}

pub struct NativeCausalLmProjectedStopFit {
    pub(crate) route: NativeCausalLmSpanResponseRoute,
    pub(crate) onset_id: String,
    pub(crate) onset_ticks: u16,
    pub(crate) grid: Vec<u16>,
    pub(crate) cases: BTreeMap<[u8; 32], Vec<f64>>,
    pub(crate) decisions: usize,
    pub(crate) endpoint_positions: usize,
}

impl NativeCausalLmSpanResponseRoute {
    pub const MAX_STOP_BYTES: usize = 384;

    pub fn projected_stop_fit(
        &self,
        onset: &[u8],
        id: &str,
        grid: &[u16],
    ) -> CausalLmResult<NativeCausalLmProjectedStopFit> {
        let ticks = self.restore_onset(onset, id)?;
        if grid.is_empty()
            || grid.len() > NativeCausalLmProjectedOnsetFit::MAX_GRID
            || grid[0] != 0
            || grid.windows(2).any(|p| p[0] >= p[1])
        {
            return Err("stop grid must strictly increase from zero (at most 16 weights)".into());
        }
        Ok(NativeCausalLmProjectedStopFit {
            route: self.clone(),
            onset_id: id.into(),
            onset_ticks: ticks,
            grid: grid.to_vec(),
            cases: BTreeMap::new(),
            decisions: 0,
            endpoint_positions: 0,
        })
    }

    pub(super) fn stop_recipe(
        &self,
        onset_ticks: u16,
        stop_ticks: u16,
    ) -> CausalLmResult<(String, String)> {
        let (_, onset) = self.prescription(onset_ticks)?;
        let raw = serde_json::to_string(&StopRecipe {
            schema: "spiraltorch.projected_addressed_stop.v1".into(),
            parent: self.artifact_id().into(),
            onset,
            onset_ticks,
            stop_ticks,
        })?;
        let pin = format!("sha256:{:x}", Sha256::digest(raw.as_bytes()));
        Ok((raw, pin))
    }

    pub(crate) fn restore_stop(&self, raw: &[u8], id: &str) -> CausalLmResult<StopRecipe> {
        if raw.len() > Self::MAX_STOP_BYTES
            || id.len() != 71
            || format!("sha256:{:x}", Sha256::digest(raw)) != id
        {
            return Err("projected stop size or identity mismatch".into());
        }
        let p: StopRecipe = serde_json::from_slice(raw)?;
        if self.stop_recipe(p.onset_ticks, p.stop_ticks)?.0.as_bytes() != raw {
            return Err("wrong parent, onset or noncanonical projected stop".into());
        }
        Ok(p)
    }
}

impl NativeCausalLmProjectedStopFit {
    pub fn input_counts(&self, pre: &Prefix, n: usize, k: usize) -> CausalLmResult<()> {
        if self.cases.len() >= 128 || self.decisions.checked_add(k).is_none_or(|d| d > 512) {
            return Err("projected stop training budget exceeded".into());
        }
        self.route.teacher_counts(pre, n, k)
    }
    pub fn propose(&self) -> CausalLmResult<CausalLmProjectedStopFitReport> {
        let prompts = self.cases.len();
        if prompts == 0 {
            return Err("empty projected stop fit".into());
        }
        let mean: Vec<f64> = (0..self.grid.len())
            .map(|i| {
                let mut s = Sum::default();
                for row in self.cases.values() {
                    s.add(row[i]);
                }
                s.mean(prompts as u64)
            })
            .collect();
        let k = (0..mean.len())
            .reduce(|a, b| if mean[b] < mean[a] { b } else { a })
            .unwrap();
        let stop_ticks = self.grid[k];
        let (recipe, artifact_id) = self.route.stop_recipe(self.onset_ticks, stop_ticks)?;
        Ok(CausalLmProjectedStopFitReport {
            schema: "spiraltorch.projected_addressed_stop_fit.v1",
            prompts,
            decisions: self.decisions,
            endpoint_positions: self.endpoint_positions,
            grid_ticks: self.grid.clone(),
            mean_answer_nll: mean,
            stop_ticks,
            recipe,
            artifact_id,
        })
    }
}
