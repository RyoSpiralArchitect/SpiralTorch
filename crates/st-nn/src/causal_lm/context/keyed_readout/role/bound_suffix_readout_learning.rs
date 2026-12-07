//! A full-batch likelihood step on shared and optional signal-dependent suffix taps.
use super::super::super::margin::{norm, rounded_step};
use super::super::common_bank::role_step_distance;
use super::super::paired_step::validate_role_step_radius;
use super::super::source_plane::dot;
use super::super::suffix_modulation::StoredSuffixModulation;
use super::continuation::raw_score;
use super::*;
use crate::causal_lm::sum::Sum;
use st_tensor::classification::RivalCrossEntropy;
use std::collections::HashSet;
#[path = "bound_suffix_competition.rs"]
mod competition;
#[path = "bound_suffix_credit.rs"]
mod credit;
#[path = "bound_suffix_position_pair.rs"]
mod position_pair;
use competition::CompetitionTotals;
pub use competition::{CausalLmSuffixCompetitionReport, CausalLmSuffixCompetitionScore};
pub use credit::{CausalLmSuffixPositionCredit, CausalLmSuffixViewCredit};
pub use position_pair::NativeCausalLmSuffixPositionPair;

#[derive(Debug, Serialize)]
pub struct CausalLmSuffixModulationReport {
    pub signal: CausalLmSuffixSignal,
    pub before_weights: [f32; 4],
    pub trial_weights: Option<[f32; 4]>,
    pub logp_gradient: [f64; 4],
}
#[derive(Debug, Serialize)]
pub struct CausalLmSuffixReadoutReport {
    pub schema: &'static str,
    pub parent_id: String,
    pub preparation_ids: Vec<String>,
    /// Physical prompt hashes, in left/right pair order. Absent for ordinary CE.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub position_pair_prompt_ids: Option<Vec<String>>,
    pub active_cases: usize,
    pub before_weights: [f32; 4],
    pub trial_weights: Option<[f32; 4]>,
    pub logp_gradient: [f64; 4],
    pub max_distance: f64,
    pub trial_distance: f64,
    pub before_nll: f64,
    pub trial_nll: Option<f64>,
    pub trial_id: Option<String>,
    pub deployed_id: String,
    pub status: CausalLmPairedRoleCommonStatus,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub modulation: Option<CausalLmSuffixModulationReport>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub competition: Option<CausalLmSuffixCompetitionReport>,
}
pub struct CausalLmSuffixReadoutUpdate {
    pub report: CausalLmSuffixReadoutReport,
    pub artifact: Option<NativeCausalLmBoundRoleArtifact>,
}
impl NativeCausalLmBoundRoleArtifact {
    pub fn with_suffix_readout(
        &self,
        mode: CausalLmSuffixReadoutMode,
        scope: CausalLmSourcePlaneScope,
    ) -> CausalLmResult<Self> {
        if self.payload.suffix_readout.is_some() {
            return Err("suffix readout already present".into());
        }
        let mut p = self.payload.clone();
        p.suffix_readout = Some(StoredSuffixReadout {
            mode,
            scope,
            tap_bits: [0; 4],
            modulation: None,
            occurrence_origin: None,
        });
        p.schema = p.schema().to_owned();
        Self::admit(p)
    }
    pub fn without_suffix_readout(&self) -> CausalLmResult<Self> {
        let mut p = self.payload.clone();
        p.suffix_readout.take().ok_or("missing suffix readout")?;
        p.schema = p.schema().to_owned();
        Self::admit(p)
    }
    pub fn suffix_readout_weights(&self) -> Option<[f32; 4]> {
        self.payload
            .suffix_readout
            .map(|r| r.tap_bits.map(f32::from_bits))
    }

    /// Distinguish repeated suffix tokens by their factual value cache. The
    /// current coefficients become a frozen origin, preserving existing logits.
    pub fn with_suffix_occurrence_contrast(&self) -> CausalLmResult<Self> {
        self.attach_suffix_occurrence(false)
    }

    /// Matched negative control. Reverse the assignment of cached rows within
    /// each repeated token when the two observed bound token IDs descend.
    /// The backbone, lexical terms, magnitude for a duplicate pair, and the
    /// zero-at-attachment guarantee are unchanged. No target or caller flag.
    pub fn with_suffix_occurrence_order_control(&self) -> CausalLmResult<Self> {
        self.attach_suffix_occurrence(true)
    }

    fn attach_suffix_occurrence(
        &self,
        reverse_on_descending_binding: bool,
    ) -> CausalLmResult<Self> {
        let mut p = self.payload.clone();
        p.suffix_readout
            .as_mut()
            .ok_or("missing suffix readout")?
            .enable_occurrence(reverse_on_descending_binding)?;
        p.schema = p.schema().to_owned();
        Self::admit(p)
    }
    /// Drop only the contextual correction; keep the current lexical weights.
    pub fn without_suffix_occurrence_contrast(&self) -> CausalLmResult<Self> {
        let mut p = self.payload.clone();
        p.suffix_readout
            .as_mut()
            .and_then(|s| s.occurrence_origin.take())
            .ok_or("missing occurrence contrast")?;
        p.schema = p.schema().to_owned();
        Self::admit(p)
    }

    /// Add four zero-initialized weights. The chosen scalar is read from the prompt,
    /// never supplied by the inference caller. Existing shared taps are preserved.
    pub fn with_suffix_modulation(&self, signal: CausalLmSuffixSignal) -> CausalLmResult<Self> {
        let mut p = self.payload.clone();
        let slot = p.suffix_readout.as_mut().ok_or("missing suffix readout")?;
        if slot.occurrence_origin.is_some() {
            return Err("remove occurrence contrast before changing modulation".into());
        }
        if slot.modulation.is_some() {
            return Err("suffix modulation already present".into());
        }
        slot.modulation = Some(StoredSuffixModulation {
            signal,
            weight_bits: [0; 4],
        });
        p.schema = p.schema().to_owned();
        Self::admit(p)
    }
    /// Remove only the signal-dependent weights, retaining the shared taps.
    pub fn without_suffix_modulation(&self) -> CausalLmResult<Self> {
        let mut p = self.payload.clone();
        if p.suffix_readout
            .is_some_and(|s| s.occurrence_origin.is_some())
        {
            return Err("remove occurrence contrast before changing modulation".into());
        }
        p.suffix_readout
            .as_mut()
            .and_then(|s| s.modulation.take())
            .ok_or("missing suffix modulation")?;
        p.schema = p.schema().to_owned();
        Self::admit(p)
    }
    pub fn suffix_modulation_weights(&self) -> Option<[f32; 4]> {
        self.payload
            .suffix_readout?
            .modulation
            .map(|m| m.weight_bits.map(f32::from_bits))
    }

    /// One bounded proposal in tap space. Inactive rows still count in the mean.
    /// Deploy only after reevaluating the actual f32 candidate on every case.
    pub fn propose_suffix_readout_step(
        &self,
        cases: &[&NativeCausalLmPreparedBoundRoleContinuation],
        max_distance: f64,
    ) -> CausalLmResult<CausalLmSuffixReadoutUpdate> {
        self.propose_suffix_readout_step_with_competition(cases, max_distance, None)
    }

    /// The rival recipe affects supervised gradients and acceptance only. A
    /// returned candidate must improve both full CE and the reselected objective.
    pub fn propose_suffix_readout_step_with_competition(
        &self,
        cases: &[&NativeCausalLmPreparedBoundRoleContinuation],
        max_distance: f64,
        recipe: Option<RivalCrossEntropy>,
    ) -> CausalLmResult<CausalLmSuffixReadoutUpdate> {
        self.suffix_step_inner(cases, max_distance, recipe, None)
    }

    /// Equal-weight CE over each physical example's two position layouts. An
    /// identical control is legal inside a pair, never as a repeated example.
    pub fn propose_suffix_position_pair_step(
        &self,
        pairs: &[&NativeCausalLmSuffixPositionPair],
        max_distance: f64,
    ) -> CausalLmResult<CausalLmSuffixReadoutUpdate> {
        if !(1..=NativeCausalLmSuffixPositionPair::MAX_PAIRS).contains(&pairs.len()) {
            return Err("invalid suffix position pair count".into());
        }
        let mut seen = HashSet::new();
        let mut cases = Vec::with_capacity(2 * pairs.len());
        let mut ids = Vec::with_capacity(pairs.len());
        for pair in pairs {
            if !seen.insert(pair.prompt_id()) {
                return Err("repeated physical prompt in position pair batch".into());
            }
            ids.push(pair.prompt_id().to_owned());
            cases.extend(pair.cases.iter());
        }
        self.suffix_step_inner(&cases, max_distance, None, Some(ids))
    }

    fn admit_suffix_work(&self, count: usize) -> CausalLmResult<()> {
        if !(1..=Self::MAX_SOURCE_RADIUS_CASES).contains(&count)
            || self
                .payload
                .runtime
                .vocabulary
                .checked_mul(count)
                .is_none_or(|n| n > 1 << 22)
        {
            return Err("suffix readout case or vocabulary budget exceeded".into());
        }
        Ok(())
    }

    fn suffix_step_inner(
        &self,
        cases: &[&NativeCausalLmPreparedBoundRoleContinuation],
        max_distance: f64,
        recipe: Option<RivalCrossEntropy>,
        pair_ids: Option<Vec<String>>,
    ) -> CausalLmResult<CausalLmSuffixReadoutUpdate> {
        validate_role_step_radius(max_distance)?;
        if let Some(r) = recipe {
            r.validate(self.payload.runtime.vocabulary)?;
        }
        let slot = self
            .payload
            .suffix_readout
            .ok_or("missing suffix readout")?;
        self.admit_suffix_work(cases.len())?;
        let mut seen = HashSet::new();
        for c in cases {
            let (v, _, t) = c.point(1)?;
            if c.target_count() != 1
                || t.foil_id.is_some()
                || (pair_ids.is_none() && !seen.insert(c.preparation_id()))
            {
                return Err("suffix readout needs distinct single targets without foils".into());
            }
            self.validate_origin(v)?;
        }
        let mut loss = Sum::default();
        let mut pressures = recipe.map(CompetitionTotals::new);
        let mut grads: [Sum; 4] = std::array::from_fn(|_| Sum::default());
        let mut mod_grads: [Sum; 4] = std::array::from_fn(|_| Sum::default());
        let mut active_cases = 0;
        for c in cases {
            let view = credit::pullback(self, c, slot, pressures.as_mut())?;
            loss.add(view.nll);
            if view.active {
                active_cases += 1;
                for (i, g) in view.logp_gradient.into_iter().enumerate() {
                    grads[i].add(g);
                    if let Some(m) = view.modulation_logp_gradient {
                        mod_grads[i].add(m[i]);
                    }
                }
            }
        }
        let n = cases.len() as u64;
        let grad = grads.map(|s| s.mean(n));
        let mod_grad = mod_grads.map(|s| s.mean(n));
        let before = slot.tap_bits.map(f32::from_bits);
        let mut point = before.to_vec();
        let mut direction = grad.to_vec();
        let modulation = slot.modulation.map(|m| {
            let weights = m.weight_bits.map(f32::from_bits);
            point.extend(weights);
            direction.extend(mod_grad);
            CausalLmSuffixModulationReport {
                signal: m.signal,
                before_weights: weights,
                trial_weights: None,
                logp_gradient: mod_grad,
            }
        });
        let slope = norm(direction.iter().copied());
        let before_nll = loss.mean(n);
        if !before_nll.is_finite() || !slope.is_finite() || direction.iter().any(|x| !x.is_finite())
        {
            return Err("nonfinite suffix readout objective".into());
        }
        let mut report = CausalLmSuffixReadoutReport {
            competition: recipe
                .zip(pressures.map(CompetitionTotals::finish).transpose()?)
                .map(|(recipe, before)| CausalLmSuffixCompetitionReport {
                    recipe,
                    before,
                    trial: None,
                }),
            schema: if pair_ids.is_some() {
                "spiraltorch.suffix_readout_step.v4"
            } else if recipe.is_some() {
                "spiraltorch.suffix_readout_step.v3"
            } else if modulation.is_some() {
                "spiraltorch.suffix_readout_step.v2"
            } else {
                "spiraltorch.suffix_readout_step.v1"
            },
            modulation,
            parent_id: self.id.clone(),
            position_pair_prompt_ids: pair_ids,
            preparation_ids: cases
                .iter()
                .map(|c| c.preparation_id().to_owned())
                .collect(),
            active_cases,
            before_weights: before,
            trial_weights: None,
            logp_gradient: grad,
            max_distance,
            trial_distance: 0.,
            before_nll,
            trial_nll: None,
            trial_id: None,
            deployed_id: self.id.clone(),
            status: CausalLmPairedRoleCommonStatus::NoActiveGradient,
        };
        let mut artifact = None;
        if slope > 0. {
            let mut step = rounded_step(&point, &direction, slope, max_distance, max_distance);
            for x in &mut step {
                *x = x.clamp(-StoredSuffixReadout::LIMIT, StoredSuffixReadout::LIMIT);
            }
            let after = std::array::from_fn(|i| step[i]);
            let mod_after = slot.modulation.map(|mut m| {
                let weights = std::array::from_fn(|i| step[i + 4]);
                if let Some(ref mut report) = report.modulation {
                    report.trial_weights = Some(weights);
                }
                m.weight_bits = weights.map(f32::to_bits);
                m
            });
            let distance = role_step_distance(&point, &step);
            report.trial_distance = distance;
            report.trial_weights = Some(after);
            if distance == 0. {
                report.status = CausalLmPairedRoleCommonStatus::RoundedToOrigin;
            } else {
                if distance > max_distance {
                    return Err("rounded suffix step exceeds radius".into());
                }
                let mut p = self.payload.clone();
                p.suffix_readout = Some(StoredSuffixReadout {
                    tap_bits: after.map(f32::to_bits),
                    modulation: mod_after,
                    ..slot
                });
                let trial = Self::admit(p)?;
                let mut sum = Sum::default();
                let mut trial_pressures = recipe.map(CompetitionTotals::new);
                for c in cases {
                    let z = c.decision_logit_tensor(&trial, 1, None)?;
                    let target = c.point(1)?.2.token_id;
                    let nll = raw_score(z.data(), target).nll;
                    sum.add(nll);
                    if let Some(lane) = &mut trial_pressures {
                        lane.observe(z.data(), target, nll, None)?;
                    }
                }
                let loss = sum.mean(n);
                if !loss.is_finite() {
                    return Err("nonfinite suffix readout candidate".into());
                }
                report.trial_nll = Some(loss);
                report.trial_id = Some(trial.id.clone());
                let (before_obj, trial_obj) =
                    if let Some((r, lane)) = report.competition.as_mut().zip(trial_pressures) {
                        let score = lane.finish()?;
                        let values = (r.before.mean_objective_nll, score.mean_objective_nll);
                        r.trial = Some(score);
                        values
                    } else {
                        (before_nll, loss)
                    };
                report.status = competition::decide([before_nll, before_obj], [loss, trial_obj]);
                if report.status == CausalLmPairedRoleCommonStatus::Accepted {
                    report.deployed_id = trial.id.clone();
                    artifact = Some(trial);
                }
            }
        }
        Ok(CausalLmSuffixReadoutUpdate { report, artifact })
    }
}
