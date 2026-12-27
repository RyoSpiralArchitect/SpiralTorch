// SPDX-License-Identifier: AGPL-3.0-or-later

//! Order-aware readout of alternate presentations of one finite choice set.
//!
//! Slot j in view v names canonical choice orders[v][j]. After transporting each
//! view to that common frame, average its square-root probabilities and project
//! back onto the positive unit sphere. Squaring gives the equal-weight minimizer
//! of mean squared Hellinger distance. Agreement is not correctness.
//!
//! JSON requests require named objects. Deserialize directly from the
//! source to reject duplicate and unknown fields. Operations validate
//! semantic constraints (such as permutations) separately.

use super::zspace_coherence::{
    project_zspace_coherence, summarize_zspace_coherence_distribution,
    ZSpaceCoherenceDiagnosticsInput, ZSpaceCoherenceProjectionError,
    ZSpaceCoherenceProjectionPayload, ZSpaceCoherenceProjectionRequest,
};
use serde::{Deserialize, Serialize};
use thiserror::Error;

mod bounds;
mod decision;
mod orientation;
mod paths;
mod precision;
mod probes;
mod supervision;
mod trace;
mod transport;
mod weave;
pub(super) mod wire;
pub use bounds::{
    ChoiceCellLimit, ChoiceCellQuestion, ChoiceEventBounds, ChoiceEventError, ChoiceEventQuestion,
    ChoiceEventQuestionError, ChoiceEventQuestionReason, ChoiceEventQuestionRequest,
    ChoiceEventRange, ChoiceEventRequest, ChoiceEventSplit, ChoiceEventWitness, ChoiceLimitError,
    ChoiceLimitObstruction, ChoiceLimitedEventBounds, ChoiceLimitedEventRequest,
    ChoiceLimitedEventWitness,
};
pub use decision::{
    ChoiceDecision, ChoiceDecisionCosts, ChoiceDecisionError, ChoiceDecisionReason,
    ChoiceDecisionRequest,
};
pub use orientation::OrientationContrast;
pub use paths::{ChoiceFrontier, ChoicePathError, ChoicePathReport, ChoicePathRequest};
use precision::{sum, variance};
pub use probes::{
    ChoiceDesignGain, ChoiceProbeError, ChoiceProbeGeometry, ChoiceProbePlan, ChoiceProbeRequest,
    ChoiceTargetError, ChoiceTargetPlan, ChoiceTargetRequest,
};
pub use supervision::{ChoiceOrbitPenalty, ChoiceOrbitPenaltyRequest, ChoiceOrbitSupervision};
pub use trace::{
    ChoiceTrace, ChoiceTraceEdit, ChoiceTraceError, ChoiceTraceOutcome, ChoiceTraceOutcomes,
    ChoiceTraceQuery, ChoiceTraceSpec, ChoiceWeightedOutcome,
};
pub use transport::{
    ChoiceTransport, ChoiceTransportEdge, ChoiceTransportError, ChoiceTransportPenalty,
    ChoiceTransportRequest, ChoiceTransportSpec,
};
pub use weave::{ChoiceWeave, ChoiceWeaveError, ChoiceWeaveSpec};
pub use wire::check_choice_integers;

pub const MAX_ORBIT_SIZE: usize = 64;
pub const CHOICE_ORBIT_VERSION: &str = "spiraltorch.choice_orbit.v1";
// Two bounded 64 x 64 matrices plus their row containers and the envelope.
pub const ORBIT_MAX_BYTES: u64 = 256 * 1024;
pub const ORBIT_MAX_NODES: u64 = 8500;
pub const ORBIT_MAX_DEPTH: u32 = 4;

#[derive(Debug, Error)]
pub enum ChoiceOrbitError {
    #[error("choice orbit needs 2..=64 views and 2..=64 choices")]
    Size,
    #[error("a two-orientation orbit needs 3..=32 choices")]
    DihedralSize,
    #[error("canonical target must be an in-range choice ID")]
    Target,
    #[error("consistency and alignment must be finite nonnegative weights within f32 range")]
    Weight,
    #[error("view {0} must map each slot to a different in-range choice")]
    Permutation(usize),
    #[error("expected one score per slot and one row per view")]
    Shape,
    #[error(
        "view {0} must contain finite values; weights need nonnegative entries and positive mass"
    )]
    InvalidRow(usize),
    #[error(transparent)]
    Coherence(#[from] ZSpaceCoherenceProjectionError),
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum ChoiceInput {
    #[default]
    Weights,
    Logits,
}

wire::named_request! {
    #[derive(Debug)]
    pub struct ChoiceOrbitRequest {
        pub rows: Vec<Vec<f64>>,
        /// Omit for all left rotations, starting with the identity.
        pub orders: Option<Vec<Vec<usize>>>,
        #[serde(default)]
        pub input: ChoiceInput,
    }
}

#[derive(Debug, Serialize)]
pub struct ChoiceOrbitReadout {
    pub contract_version: &'static str,
    pub semantic_owner: &'static str,
    pub input: ChoiceInput,
    pub orders: Vec<Vec<usize>>,
    /// True iff each choice occurs equally often in every display slot.
    pub balanced: bool,
    pub probabilities: Vec<f64>,
    pub selected: Option<usize>,
    pub margin: f64,
    pub arithmetic: Vec<f64>,
    pub arithmetic_selected: Option<usize>,
    /// Canonical vote counts iff every weight row has exactly one positive slot.
    /// In this case the readout squares vote counts and cannot change their ranking.
    pub point_mass_votes: Option<Vec<usize>>,
    /// Present only for one full cycle in both directions. Not a correctness check.
    pub orientation: Option<OrientationContrast>,
    /// Mean squared chord distance to the *unprojected* mean root.
    pub dispersion: f64,
    /// d(dispersion)/d(logits), in the original display order. Never an API gradient.
    pub logit_gradient: Option<Vec<Vec<f64>>>,
    pub coherence: ZSpaceCoherenceProjectionPayload,
}

#[derive(Debug, Clone)]
pub struct ChoiceOrbit {
    orders: Vec<Vec<usize>>,
    balanced: bool,
}

impl ChoiceOrbitRequest {
    pub fn evaluate(self) -> Result<ChoiceOrbitReadout, ChoiceOrbitError> {
        let plan = ChoiceOrbit::resolve(self.orders, self.rows.len())?;
        plan.readout(&self.rows, self.input)
    }
}

impl ChoiceOrbit {
    fn resolve(orders: Option<Vec<Vec<usize>>>, views: usize) -> Result<Self, ChoiceOrbitError> {
        match orders {
            Some(orders) => Self::new(orders),
            None => Self::cyclic(views),
        }
    }

    pub fn cyclic(size: usize) -> Result<Self, ChoiceOrbitError> {
        check_size(size)?;
        Self::new(
            (0..size)
                .map(|shift| (0..size).map(|slot| (slot + shift) % size).collect())
                .collect(),
        )
    }

    /// Repeated permutations are allowed, for example as a fixed-order control.
    pub fn new(orders: Vec<Vec<usize>>) -> Result<Self, ChoiceOrbitError> {
        check_size(orders.len())?;
        let width = orders[0].len();
        check_size(width)?;
        let mut counts = vec![vec![0usize; width]; width];
        for (view, order) in orders.iter().enumerate() {
            if order.len() != width {
                return Err(ChoiceOrbitError::Shape);
            }
            let mut seen = [false; MAX_ORBIT_SIZE];
            for (slot, &id) in order.iter().enumerate() {
                if id >= width || seen[id] {
                    return Err(ChoiceOrbitError::Permutation(view));
                }
                seen[id] = true;
                counts[slot][id] += 1;
            }
        }
        let balanced = counts.iter().flatten().all(|&n| n * width == orders.len());
        Ok(Self { orders, balanced })
    }

    pub fn orders(&self) -> &[Vec<usize>] {
        &self.orders
    }

    pub fn readout(
        &self,
        rows: &[Vec<f64>],
        input: ChoiceInput,
    ) -> Result<ChoiceOrbitReadout, ChoiceOrbitError> {
        let roots = self.transport(rows, input)?;
        let mean = average(&roots, |x| x);
        let (probabilities, energy) = project(&mean);
        let (selected, margin) = decide(&probabilities);
        let arithmetic = average(&roots, |x| x * x);
        let views = roots.len() as f64;
        let offsets = self.offsets(rows, input, &roots, &mean);
        let dispersion = variance(&offsets, 1.);
        // Average pairwise root affinity, excluding the diagonal.
        let affinity = (1.0 - dispersion * views / (views - 1.0)).clamp(0.0, 1.0);
        let distribution = summarize_zspace_coherence_distribution(&probabilities)?;
        let coherence = project_zspace_coherence(ZSpaceCoherenceProjectionRequest {
            diagnostics: ZSpaceCoherenceDiagnosticsInput {
                mean_coherence: affinity,
                coherence_entropy: distribution.weight_entropy,
                energy_ratio: energy.clamp(0.0, 1.0),
                // No prior direction or fractional dynamics were observed.
                z_bias: 0.0,
                fractional_order: 0.0,
                normalized_weights: probabilities.clone(),
                preserved_channels: None,
                discarded_channels: None,
                dominant_channel: selected,
            },
            coherence: Vec::new(),
            contour: None,
            config: Default::default(),
            classification_policy: Default::default(),
        })?;
        Ok(ChoiceOrbitReadout {
            contract_version: CHOICE_ORBIT_VERSION,
            semantic_owner: "st-core::inference::choice_orbit",
            input,
            orders: self.orders.clone(),
            balanced: self.balanced,
            probabilities,
            selected,
            margin,
            arithmetic_selected: decide(&arithmetic).0,
            arithmetic,
            point_mass_votes: self.point_mass_votes(rows, input),
            orientation: self.orientation_contrast(rows, input, &roots, &offsets, selected),
            dispersion,
            logit_gradient: (input == ChoiceInput::Logits)
                .then(|| self.agreement_pullback(rows, &roots, 1.)),
            coherence,
        })
    }

    fn point_mass_votes(&self, rows: &[Vec<f64>], input: ChoiceInput) -> Option<Vec<usize>> {
        if input != ChoiceInput::Weights {
            return None;
        }
        let mut votes = vec![0; self.orders[0].len()];
        for (row, order) in rows.iter().zip(&self.orders) {
            let mut positive = row.iter().enumerate().filter(|(_, x)| **x > 0.0);
            let (slot, _) = positive.next()?;
            if positive.next().is_some() {
                return None;
            }
            votes[order[slot]] += 1;
        }
        Some(votes)
    }

    /// Compute the agreement penalty alone, without a pullback or diagnostics.
    pub fn dispersion(&self, logits: &[Vec<f64>]) -> Result<f64, ChoiceOrbitError> {
        let roots = self.transport(logits, ChoiceInput::Logits)?;
        let offsets = self.offsets(logits, ChoiceInput::Logits, &roots, &average(&roots, |x| x));
        Ok(variance(&offsets, 1.))
    }

    /// Label-free addend for a supervised objective; agreement alone admits collapse.
    /// Returns the same value and gradient as readout without building diagnostics.
    pub fn consistency(
        &self,
        logits: &[Vec<f64>],
    ) -> Result<(f64, Vec<Vec<f64>>), ChoiceOrbitError> {
        let roots = self.transport(logits, ChoiceInput::Logits)?;
        let mean = average(&roots, |x| x);
        let offsets = self.offsets(logits, ChoiceInput::Logits, &roots, &mean);
        Ok((
            variance(&offsets, 1.),
            self.agreement_pullback(logits, &roots, 1.),
        ))
    }

    fn transport(
        &self,
        rows: &[Vec<f64>],
        input: ChoiceInput,
    ) -> Result<Vec<Vec<f64>>, ChoiceOrbitError> {
        if rows.len() != self.orders.len() {
            return Err(ChoiceOrbitError::Shape);
        }
        let mut roots = Vec::with_capacity(rows.len());
        for (v, (row, order)) in rows.iter().zip(&self.orders).enumerate() {
            if row.len() != order.len() {
                return Err(ChoiceOrbitError::Shape);
            }
            if row
                .iter()
                .any(|&x| !x.is_finite() || (input == ChoiceInput::Weights && x < 0.0))
            {
                return Err(ChoiceOrbitError::InvalidRow(v));
            }
            let peak = row.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            if input == ChoiceInput::Weights && peak == 0.0 {
                return Err(ChoiceOrbitError::InvalidRow(v));
            }
            // Scale before squaring: neither huge weights nor shifted logits overflow.
            let mut root = vec![0.0; row.len()];
            for (&id, &value) in order.iter().zip(row) {
                root[id] = match input {
                    ChoiceInput::Weights => value.sqrt() / peak.sqrt(),
                    ChoiceInput::Logits => (0.5 * value - 0.5 * peak).exp(),
                };
            }
            let norm = sum(root.iter().map(|x| x * x)).sqrt();
            for x in &mut root {
                *x /= norm;
            }
            roots.push(root);
        }
        Ok(roots)
    }

    // d sqrt(softmax(z)) removes the radial component. The callback gives
    // half the root cotangent before the mean reduction over views.
    fn root_pullback(
        &self,
        logits: &[Vec<f64>],
        roots: &[Vec<f64>],
        cancelled: &std::cell::Cell<bool>,
        half: impl Fn(usize, usize, f64) -> f64,
    ) -> Vec<Vec<f64>> {
        roots
            .iter()
            .zip(&self.orders)
            .zip(logits)
            .enumerate()
            .map(|(view, ((root, order), row))| {
                let product = |i, scale| logit_root_product(root, order, row, i, scale);
                // Select and reduce in canonical rather than display order.
                let p = (0..root.len())
                    .max_by(|&a, &b| root[a].total_cmp(&root[b]))
                    .unwrap();
                // A radial cotangent has zero pullback. Remove the peak's
                // contribution before the dot product, so tied saturated
                // peaks cannot amplify a one-ulp error in the root norm.
                let reference = half(view, p, root[p]);
                let mut centered = [0.; MAX_ORBIT_SIZE];
                for (i, &x) in root.iter().enumerate() {
                    if i != p {
                        centered[i] = half(view, i, x) - reference * (x / root[p]);
                    }
                }
                let radial = sum(root
                    .iter()
                    .enumerate()
                    .map(|(i, _)| product(i, centered[i])));
                let mut gradient = [0.; MAX_ORBIT_SIZE];
                for (id, &x) in root.iter().enumerate() {
                    // Normalize before multiplying by the possibly tiny root.
                    // Otherwise subnormal products round twice.
                    let subtract = radial * x;
                    let residual = centered[id] - subtract;
                    if residual.abs() < centered[id].abs().max(subtract.abs()) * 1e-6 {
                        cancelled.set(true);
                    }
                    gradient[id] = product(id, residual / roots.len() as f64);
                }
                // Adding the same logit shift to a row cannot change the loss.
                // Recover a saturated peak without subtracting nearly equal terms.
                gradient[p] = 0.0;
                gradient[p] = -sum(gradient[..root.len()].iter().copied());
                if gradient[..root.len()]
                    .iter()
                    .any(|g| gradient[p].abs() < g.abs() * 1e-6)
                {
                    cancelled.set(true);
                }
                order.iter().map(|&id| gradient[id]).collect()
            })
            .collect()
    }
}

// A root can underflow even though its product with a loss coefficient is
// representable. Split the exponential and apply the coefficient in between.
fn logit_root_product(root: &[f64], order: &[usize], logits: &[f64], id: usize, scale: f64) -> f64 {
    let x = root[id];
    if x >= f64::MIN_POSITIVE || scale == 0.0 || (x == 0.0 && scale.abs() <= 1.0) {
        return x * scale;
    }
    let slot = order
        .iter()
        .position(|&i| i == id)
        .expect("validated permutation");
    let peak = logits.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let peak_root = root.iter().copied().fold(0.0, f64::max);
    let quarter = (0.25 * logits[slot] - 0.25 * peak).exp();
    (scale * peak_root * quarter) * quarter
}

fn check_size(size: usize) -> Result<(), ChoiceOrbitError> {
    if !(2..=MAX_ORBIT_SIZE).contains(&size) {
        return Err(ChoiceOrbitError::Size);
    }
    Ok(())
}

fn average(roots: &[Vec<f64>], transform: impl Fn(f64) -> f64) -> Vec<f64> {
    // Center each coordinate independently, even if other coordinates differ.
    // A lower anchor keeps all residuals nonnegative and equal entries exact.
    (0..roots[0].len())
        .map(|i| {
            let values = roots.iter().map(|row| transform(row[i]));
            let low = values.clone().fold(f64::INFINITY, f64::min);
            low + sum(values.map(|x| x - low)) / roots.len() as f64
        })
        .collect()
}

fn project(mean: &[f64]) -> (Vec<f64>, f64) {
    let energy = sum(mean.iter().map(|x| x * x));
    (mean.iter().map(|x| x * x / energy).collect(), energy)
}

fn decide(scores: &[f64]) -> (Option<usize>, f64) {
    let mut best = 0;
    let mut second = 0.0_f64;
    for (i, &score) in scores.iter().enumerate().skip(1) {
        if score > scores[best] {
            second = scores[best];
            best = i;
        } else {
            second = second.max(score);
        }
    }
    let margin = scores[best] - second;
    // Do not turn summation roundoff or a tie into a display-order preference.
    ((margin > 64.0 * f64::EPSILON).then_some(best), margin)
}

#[cfg(test)]
mod tests;
