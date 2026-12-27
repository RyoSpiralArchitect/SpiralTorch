// SPDX-License-Identifier: AGPL-3.0-or-later
//! Greedy prediction design for a supplied menu of downstream events.
use super::{
    centered, default_ridge, squared_norm, whiten, ChoiceDesignGain, ChoiceProbeError,
    ChoiceProbeGeometry, Design, MAX_ORBIT_SIZE,
};
use serde::Serialize;
use thiserror::Error;

#[derive(Debug, Error, PartialEq, Eq)]
pub enum ChoiceTargetError {
    #[error(transparent)]
    Probe(#[from] ChoiceProbeError),
    #[error("use 1..=64 target rows with the same hypotheses as the probes")]
    Shape,
    #[error("expected a finite probability in [0,1] at target {0}, hypothesis {1}")]
    Probability(usize, usize),
}

fn probability() -> ChoiceProbeGeometry {
    ChoiceProbeGeometry::Probability
}

super::super::wire::named_request! {
    #[derive(Debug)]
    pub struct ChoiceTargetRequest {
        /// Entry (i, j) is P(yes to probe i | hypothesis j).
        pub likelihoods: Vec<Vec<f64>>,
        /// P(event | hypothesis) in matching column order. Not labels or observations.
        pub targets: Vec<Vec<f64>>,
        pub budget: usize,
        /// Transform probe rows only. Targets always stay on the probability scale.
        #[serde(default = "probability")]
        pub geometry: ChoiceProbeGeometry,
        #[serde(default = "default_ridge")]
        pub ridge: f64,
    }
}

#[derive(Debug, Serialize)]
pub struct ChoiceTargetPlan {
    pub contract_version: &'static str,
    pub semantic_owner: &'static str,
    pub geometry: ChoiceProbeGeometry,
    pub ridge: f64,
    pub hypotheses: usize,
    pub target_count: usize,
    pub budget: usize,
    /// Zero-based row IDs. Can stop early if no resolvable linear gain remains.
    pub selected: Vec<usize>,
    /// Drop in the design criterion at each selected row. Not an accuracy change.
    pub risk_gains: Vec<f64>,
    /// Competitive checks at each step, excluding unresolved noise.
    pub near_best: Vec<Vec<ChoiceDesignGain>>,
    pub risk_before: f64,
    pub risk_after: f64,
    /// Constant probe rows only. Unselected rows need not be constant.
    pub inert: Vec<usize>,
}

fn cross_square(a: &[f64], b: &[f64]) -> f64 {
    let dot = super::sum(a.iter().zip(b).map(|(x, y)| x * y));
    dot * dot
}

impl ChoiceTargetRequest {
    /// Minimize mean t' M^-1 t for centered event rows t by choosing one
    /// binary question at a time, before seeing answers. A fixed heuristic
    /// with equal row weights; does not model noise or nonlinear decoding.
    pub fn evaluate(&self) -> Result<ChoiceTargetPlan, ChoiceTargetError> {
        let mut design = Design::new(&self.likelihoods, self.budget, self.geometry, self.ridge)?;
        let k = design.lower.len();
        let m = self.targets.len();
        if !(1..=MAX_ORBIT_SIZE).contains(&m) || self.targets.iter().any(|r| r.len() != k) {
            return Err(ChoiceTargetError::Shape);
        }
        let mut targets = Vec::with_capacity(m);
        for (i, p) in self.targets.iter().enumerate() {
            if let Some(j) = p.iter().position(|v| !(0.0..=1.0).contains(v)) {
                return Err(ChoiceTargetError::Probability(i, j));
            }
            targets.push(centered(p, probability()));
        }
        // Reduce equal multiplicities before either sum is rounded.
        // Otherwise 3 * risk can round differently from risk just at
        // the gain cutoff, even though the empirical measure is identical.
        let target_count = m;
        let mut groups: Vec<(Vec<f64>, usize)> = Vec::new();
        for row in targets {
            if let Some((_, count)) = groups.iter_mut().find(|(t, _)| t == &row) {
                *count += 1;
            } else {
                groups.push((row, 1));
            }
        }
        let divisor = (1..=m)
            .rev()
            .find(|d| groups.iter().all(|(_, n)| n % d == 0))
            .unwrap_or(1);
        let mut targets: Vec<_> = groups
            .into_iter()
            .flat_map(|(r, n)| std::iter::repeat_n(r, n / divisor))
            .collect();
        let m = targets.len();
        let lifted = super::tiny(&targets);
        if !lifted {
            for x in targets.iter_mut().flatten() {
                *x /= super::LIFT;
            }
        }
        let units = |v| if lifted { super::unlift_square(v) } else { v };
        let mut selected = Vec::new();
        let mut risk_gains = Vec::new();
        let mut near_best = Vec::new();
        let mut ranking = None;
        let mut whitened = Vec::with_capacity(m);
        let mut risk_before = 0.;
        let risk_after = loop {
            whitened.clear();
            whitened.extend(targets.iter().map(|t| whiten(&design.lower, t)));
            let risk = super::sum(whitened.iter().map(|t| squared_norm(&t[..k]))) / m as f64;
            if selected.is_empty() {
                risk_before = risk;
            }
            if selected.len() == self.budget || risk == 0. {
                break risk;
            }
            // Sherman-Morrison decrease: || T M^-1 x ||^2 / (m (1 + x' M^-1 x)).
            // Whiten both sides with L, M = L L', instead of forming an inverse.
            // Orthogonal directions may no longer cancel exactly after the
            // factor updates and triangular solves. Compare in risk units:
            // an absolute floor would also reject well-resolved tiny targets.
            // Both the risk and the drop are means. Replicating the
            // entire target menu cannot change the resolution of a solve.
            let cutoff = risk * (k as f64 * f64::EPSILON);
            let best = design.best(
                |x, norm| {
                    super::sum(whitened.iter().map(|t| cross_square(x, &t[..k])))
                        / (m as f64 * (1. + norm))
                },
                std::convert::identity,
                Some(cutoff),
            );
            let Some(mut round) = best else { break risk };
            // Even a single candidate can cross the cutoff when its
            // centered dot product is small. Never prefilter on that dot.
            if round.selected.gain <= 65. * cutoff
                || super::distinct_contenders(&self.likelihoods, &round.near_best)
            {
                let r = ranking.get_or_insert_with(|| {
                    super::ranking::Ranking::new(
                        &self.likelihoods,
                        self.geometry,
                        self.ridge,
                        &self.targets,
                    )
                });
                let Some(best) = r.resolve(&selected, &mut round.near_best, lifted) else {
                    break risk;
                };
                round.selected = best;
            }
            round
                .near_best
                .retain(|x| round.selected.gain - x.gain <= round.selected.gain * 1e-12);
            selected.push(round.selected.id);
            risk_gains.push(units(round.selected.gain));
            for candidate in &mut round.near_best {
                candidate.gain = units(candidate.gain);
            }
            near_best.push(round.near_best);
            design.take(round.selected.id);
        };
        Ok(ChoiceTargetPlan {
            contract_version: "spiraltorch.choice_target_plan.v1",
            semantic_owner: "st-core::inference::choice_orbit",
            geometry: self.geometry,
            ridge: self.ridge,
            hypotheses: k,
            target_count,
            budget: self.budget,
            selected,
            risk_gains,
            near_best,
            risk_before: units(risk_before),
            risk_after: units(risk_after),
            inert: design.inert,
        })
    }
}
