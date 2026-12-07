//! A portable first-position soft copy strength, learned independently of the source gate.
use super::*;
use crate::causal_lm::sum::Sum;
use std::collections::BTreeMap;

const SCHEMA: &str = "spiraltorch.projected_source_onset.v1";
#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Prescription {
    schema: String,
    parent_route: String,
    extra_ticks: u16,
}

#[derive(Debug, Serialize)]
pub struct CausalLmProjectedOnsetReport {
    pub schema: &'static str,
    pub prompts: usize,
    pub eligible: usize,
    pub grid_ticks: Vec<u16>,
    pub first_token_mean_nll: Vec<f64>,
    pub extra_ticks: u16,
    pub recipe: String,
    pub artifact_id: String,
}

pub struct NativeCausalLmProjectedOnsetFit {
    pub(crate) route: NativeCausalLmSpanResponseRoute,
    pub(crate) grid: Vec<u16>,
    pub(crate) cases: BTreeMap<[u8; 32], (bool, Vec<f64>)>,
}

impl NativeCausalLmSpanResponseRoute {
    pub const MAX_ONSET_BYTES: usize = 256;

    fn check_onset(&self, ticks: u16) -> CausalLmResult<()> {
        let w =
            match self.components().0.span_successor() {
                Some(("addressed_logit", w)) if w > 0. && self.field_tie().is_some() => w,
                _ => return Err(
                    "onset requires a field-tied route with a positive addressed-logit successor"
                        .into(),
                ),
            };
        if f64::from(w) + f64::from(ticks) / 1024. > 64. {
            return Err("onset exceeds the source head coefficient bound".into());
        }
        Ok(())
    }

    pub(crate) fn onset_endpoints(&self) -> Option<[usize; 2]> {
        self.0.recipe.instruction
    }

    pub fn projected_onset_fit(
        &self,
        ticks: &[u16],
    ) -> CausalLmResult<NativeCausalLmProjectedOnsetFit> {
        if ticks.is_empty()
            || ticks.len() > NativeCausalLmProjectedOnsetFit::MAX_GRID
            || ticks[0] != 0
            || ticks.windows(2).any(|p| p[0] >= p[1])
        {
            return Err(
                "onset grid must start at zero and strictly increase (at most 16 weights)".into(),
            );
        }
        self.check_onset(*ticks.last().unwrap())?;
        Ok(NativeCausalLmProjectedOnsetFit {
            route: self.clone(),
            grid: ticks.to_vec(),
            cases: BTreeMap::new(),
        })
    }

    pub(super) fn prescription(&self, extra_ticks: u16) -> CausalLmResult<(String, String)> {
        self.check_onset(extra_ticks)?;
        let raw = serde_json::to_string(&Prescription {
            schema: SCHEMA.into(),
            parent_route: self.artifact_id().into(),
            extra_ticks,
        })?;
        let id = format!("sha256:{:x}", Sha256::digest(raw.as_bytes()));
        Ok((raw, id))
    }

    pub(crate) fn restore_onset(&self, raw: &[u8], id: &str) -> CausalLmResult<u16> {
        if raw.len() > Self::MAX_ONSET_BYTES
            || id.len() != 71
            || format!("sha256:{:x}", Sha256::digest(raw)) != id
        {
            return Err("projected onset size or digest mismatch".into());
        }
        let p: Prescription = serde_json::from_slice(raw)?;
        if self.prescription(p.extra_ticks)?.0.as_bytes() != raw {
            return Err("wrong route or noncanonical projected onset".into());
        }
        Ok(p.extra_ticks)
    }
}

impl NativeCausalLmProjectedOnsetFit {
    pub const MAX_GRID: usize = 16;
    pub const MAX_CASES: usize = 128;

    pub fn input_count(&self, pre: &Prefix, n: usize) -> CausalLmResult<usize> {
        if self.cases.len() >= Self::MAX_CASES {
            return Err("projected onset prompt budget exceeded".into());
        }
        self.route.input_count(pre, n, 1)
    }

    pub fn propose(&self) -> CausalLmResult<CausalLmProjectedOnsetReport> {
        let n = self.cases.len();
        if n == 0 {
            return Err("projected onset fit has no prompts".into());
        }
        let means: Vec<f64> = (0..self.grid.len())
            .map(|i| {
                let mut s = Sum::default();
                for (_, row) in self.cases.values() {
                    s.add(row[i]);
                }
                s.mean(n as u64)
            })
            .collect();
        let best = (0..means.len())
            .reduce(|a, b| if means[b] < means[a] { b } else { a })
            .unwrap();
        let ticks = self.grid[best];
        let (recipe, artifact_id) = self.route.prescription(ticks)?;
        Ok(CausalLmProjectedOnsetReport {
            schema: "spiraltorch.projected_source_onset_fit.v1",
            prompts: n,
            eligible: self.cases.values().filter(|(on, _)| *on).count(),
            grid_ticks: self.grid.clone(),
            first_token_mean_nll: means,
            extra_ticks: ticks,
            recipe,
            artifact_id,
        })
    }
}
