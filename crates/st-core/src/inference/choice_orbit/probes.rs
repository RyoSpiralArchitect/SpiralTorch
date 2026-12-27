// SPDX-License-Identifier: AGPL-3.0-or-later

//! Choose a diverse set of binary observations from predicted responses.
//! A design uses hypotheses, not answers. It is not a posterior or proof
//! that the chosen questions identify the truth.

use super::{precision::sum, MAX_ORBIT_SIZE};
use serde::{Deserialize, Serialize};
use thiserror::Error;

mod ranking;
mod targets;
pub use targets::{ChoiceTargetError, ChoiceTargetPlan, ChoiceTargetRequest};

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "snake_case", try_from = "String")]
pub enum ChoiceProbeGeometry {
    /// Contrast on the tangent at the equal-probability square-root pair.
    #[default]
    Root,
    /// Ordinary differences of probabilities, matched to first order at 1/2.
    Probability,
}

impl TryFrom<String> for ChoiceProbeGeometry {
    type Error = &'static str;

    fn try_from(value: String) -> Result<Self, Self::Error> {
        match value.as_str() {
            "root" => Ok(Self::Root),
            "probability" => Ok(Self::Probability),
            _ => Err("expected root or probability probe geometry"),
        }
    }
}

#[derive(Debug, Error, PartialEq, Eq)]
pub enum ChoiceProbeError {
    #[error("use 1..=64 probe rows and 2..=64 hypotheses of equal width")]
    Shape,
    #[error("expected a finite yes probability in [0,1] at probe {0}, hypothesis {1}")]
    Probability(usize, usize),
    #[error("probe budget must be positive and no larger than the number of rows")]
    Budget,
    #[error("ridge must be finite in 1e-6..=100")]
    Ridge,
}

fn default_ridge() -> f64 {
    0.05
}

super::wire::named_request! {
    #[derive(Debug)]
    pub struct ChoiceProbeRequest {
        /// Entry (i, j) is P(yes to probe i | hypothesis j). No row normalization.
        pub likelihoods: Vec<Vec<f64>>,
        pub budget: usize,
        #[serde(default)]
        pub geometry: ChoiceProbeGeometry,
        #[serde(default = "default_ridge")]
        pub ridge: f64,
    }
}

#[derive(Debug, Serialize)]
pub struct ChoiceProbePlan {
    pub contract_version: &'static str,
    pub semantic_owner: &'static str,
    pub geometry: ChoiceProbeGeometry,
    pub ridge: f64,
    pub hypotheses: usize,
    pub budget: usize,
    /// Original zero-based row IDs. Inert rows never spend the budget.
    pub selected: Vec<usize>,
    /// Increment in regularized log determinant, in selection order.
    pub log_gains: Vec<f64>,
    /// Competitive check IDs and their log gains, in original row order.
    pub near_best: Vec<Vec<ChoiceDesignGain>>,
    pub inert: Vec<usize>,
}

#[derive(Clone, Copy, Debug, Serialize)]
pub struct ChoiceDesignGain {
    pub id: usize,
    /// Same units as the step's reported log gain or target risk decrease.
    pub gain: f64,
}

struct Round {
    selected: ChoiceDesignGain,
    near_best: Vec<ChoiceDesignGain>,
}

// Replicating an identical probe never changes its gain. Avoid building
// or updating exact minors solely to compare a menu of copies.
fn distinct_contenders(rows: &[Vec<f64>], contenders: &[ChoiceDesignGain]) -> bool {
    let first = &rows[contenders[0].id];
    contenders[1..].iter().any(|entry| rows[entry.id] != *first)
}

fn contrast(p: f64, q: f64, geometry: ChoiceProbeGeometry) -> f64 {
    if p == q || geometry == ChoiceProbeGeometry::Probability {
        return p - q;
    }
    // Difference of (sqrt(p) - sqrt(1-p))/sqrt(2). Rationalize before
    // subtracting nearly equal or near-boundary coordinates.
    let a = (p - q) / (p.sqrt() + q.sqrt());
    let b = (p - q) / ((1. - p).sqrt() + (1. - q).sqrt());
    (a + b) * std::f64::consts::FRAC_1_SQRT_2
}

// Keep contrasts in lifted units until the active set is known. Even
// the least positive f64 can then be centered before any squaring.
const LIFT: f64 = f64::from_bits((1023 + 640) << 52);

fn centered(p: &[f64], geometry: ChoiceProbeGeometry) -> Vec<f64> {
    let anchor = p.iter().copied().fold(f64::INFINITY, f64::min);
    let mut row: Vec<_> = p
        .iter()
        .map(|&v| LIFT * contrast(v, anchor, geometry))
        .collect();
    let mean = sum(row.iter().copied()) / row.len() as f64;
    for x in &mut row {
        *x -= mean;
    }
    row
}

// All gains within one round must have the same unit. With ridge in
// [1e-6, 100] and at most 64 columns, these lifted rows have squareable
// whitened norms. Mixed rounds use the ordinary scale; the largest
// remaining contrast then dominates anything lost to underflow.
fn tiny(rows: &[Vec<f64>]) -> bool {
    rows.iter().flatten().all(|v| v.abs() < 2f64.powi(256))
}

fn unlift_square(value: f64) -> f64 {
    value / LIFT / LIFT
}

fn whiten(lower: &[Vec<f64>], row: &[f64]) -> [f64; MAX_ORBIT_SIZE] {
    let mut y = [0.; MAX_ORBIT_SIZE];
    for i in 0..row.len() {
        let residual =
            sum(std::iter::once(row[i])
                .chain(lower[i][..i].iter().zip(&y[..i]).map(|(a, b)| -a * b)));
        y[i] = residual / lower[i][i];
    }
    y
}

fn squared_norm(y: &[f64]) -> f64 {
    sum(y.iter().map(|v| v * v))
}

fn update(lower: &mut [Vec<f64>], mut row: Vec<f64>) {
    // Givens rotations keep L L^T = ridge I + sum x x^T without
    // inverting or repeatedly downdating a nearly singular Gram matrix.
    for i in 0..row.len() {
        let r = lower[i][i].hypot(row[i]);
        let c = lower[i][i] / r;
        let s = row[i] / r;
        lower[i][i] = r;
        for j in i + 1..row.len() {
            let old = lower[j][i];
            lower[j][i] = c * old + s * row[j];
            row[j] = c * row[j] - s * old;
        }
    }
}

struct Design {
    lower: Vec<Vec<f64>>,
    rows: Vec<Vec<f64>>,
    inert: Vec<usize>,
}

impl Design {
    fn new(
        likelihoods: &[Vec<f64>],
        budget: usize,
        geometry: ChoiceProbeGeometry,
        ridge: f64,
    ) -> Result<Self, ChoiceProbeError> {
        let n = likelihoods.len();
        let k = likelihoods.first().map_or(0, Vec::len);
        if !(1..=MAX_ORBIT_SIZE).contains(&n)
            || !(2..=MAX_ORBIT_SIZE).contains(&k)
            || likelihoods.iter().any(|r| r.len() != k)
        {
            return Err(ChoiceProbeError::Shape);
        }
        if !(1..=n).contains(&budget) {
            return Err(ChoiceProbeError::Budget);
        }
        if !(1e-6..=100.).contains(&ridge) {
            return Err(ChoiceProbeError::Ridge);
        }
        let mut inert = Vec::new();
        let mut rows = Vec::with_capacity(n);
        for (i, p) in likelihoods.iter().enumerate() {
            if let Some(j) = p.iter().position(|v| !(0.0..=1.0).contains(v)) {
                return Err(ChoiceProbeError::Probability(i, j));
            }
            if p.iter().all(|&x| x == p[0]) {
                inert.push(i);
                rows.push(Vec::new());
            } else {
                rows.push(centered(p, geometry));
            }
        }
        let mut lower = vec![vec![0.; k]; k];
        for (i, row) in lower.iter_mut().enumerate() {
            row[i] = ridge.sqrt();
        }
        Ok(Self { lower, rows, inert })
    }

    fn best(
        &self,
        score: impl Fn(&[f64], f64) -> f64,
        report: fn(f64) -> f64,
        cutoff: Option<f64>,
    ) -> Option<Round> {
        let mut candidates = Vec::new();
        let mut best = None;
        let mut top = -1.;
        let lifted = cutoff.is_none() && tiny(&self.rows);
        for (i, row) in self.rows.iter().enumerate() {
            if !row.is_empty() {
                let mut y = whiten(&self.lower, row);
                if !lifted {
                    for x in &mut y[..row.len()] {
                        *x /= LIFT;
                    }
                }
                let y = &y[..row.len()];
                let gain = score(y, squared_norm(y));
                let entry = ChoiceDesignGain {
                    id: i,
                    // For a lifted round ln(1+x) rounds to x in original
                    // units. Keep the common scale for the near-best test.
                    gain: if lifted { gain } else { report(gain) },
                };
                candidates.push(entry);
                // Preserve exact greedy selection in the original score
                // units, even if the displayed log gains round to a tie.
                if gain > top {
                    best = Some(entry);
                    top = gain;
                }
            }
        }
        let mut selected = best?;
        // Centering can leave an error measured in *risk* units in
        // an almost orthogonal target cross product. Include these
        // challengers before applying the relative reporting rule.
        let window = selected.gain * 1e-12 + 64. * cutoff.unwrap_or(0.);
        candidates.retain(|candidate| selected.gain - candidate.gain <= window);
        if lifted {
            for entry in candidates.iter_mut().chain(std::iter::once(&mut selected)) {
                entry.gain = unlift_square(entry.gain);
            }
        }
        Some(Round {
            selected,
            near_best: candidates,
        })
    }

    fn take(&mut self, id: usize) {
        let mut row = std::mem::take(&mut self.rows[id]);
        for x in &mut row {
            *x /= LIFT;
        }
        update(&mut self.lower, row);
    }
}

impl ChoiceProbeRequest {
    /// Greedy D-optimal design on centered contrasts, with one vote per
    /// hypothesis. Equal gains prefer the first remaining input row.
    /// Competitive probability gains are compared as dyadics; for square
    /// roots, overlapping precision intervals prefer the earlier row.
    pub fn evaluate(&self) -> Result<ChoiceProbePlan, ChoiceProbeError> {
        let mut design = Design::new(&self.likelihoods, self.budget, self.geometry, self.ridge)?;
        let mut selected = Vec::new();
        let mut log_gains = Vec::new();
        let mut near_best = Vec::new();
        let mut ranking = None;
        for _ in 0..self.budget {
            let Some(mut round) = design.best(|_, score| score, f64::ln_1p, None) else {
                break;
            };
            if distinct_contenders(&self.likelihoods, &round.near_best) {
                let ranking = ranking.get_or_insert_with(|| {
                    ranking::Ranking::new(&self.likelihoods, self.geometry, self.ridge, &[])
                });
                let Some(best) = ranking.resolve(&selected, &mut round.near_best, false) else {
                    break;
                };
                round.selected = best;
            }
            selected.push(round.selected.id);
            log_gains.push(round.selected.gain);
            near_best.push(round.near_best);
            design.take(round.selected.id);
        }
        Ok(ChoiceProbePlan {
            contract_version: "spiraltorch.choice_probe_plan.v1",
            semantic_owner: "st-core::inference::choice_orbit",
            geometry: self.geometry,
            ridge: self.ridge,
            hypotheses: design.lower.len(),
            budget: self.budget,
            selected,
            log_gains,
            near_best,
            inert: design.inert,
        })
    }
}

#[cfg(test)]
mod tests;
