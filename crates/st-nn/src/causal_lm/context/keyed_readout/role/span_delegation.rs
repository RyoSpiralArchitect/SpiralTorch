//! Train copying against the supplied answer and delegation against a frozen bypass rollout.
use super::super::super::super::suffix_readout::SuccessorBasis;
use super::*;
#[path = "span_bipolar_direction.rs"]
mod bipolar;
#[path = "span_gain_calibration.rs"]
mod calibration;
pub use bipolar::{BipolarDirectionReport, DelegationDirection, TrainingCoordinateOrder};
pub use calibration::{
    DelegateGainConstraint, DelegateZeroInterval, GainCalibrationDecision,
    GainCalibrationObjective, GainCalibrationReport, GainCalibrationScore, GainCalibrationUpdate,
    ProjectedGainFit,
};
#[path = "span_delegate_reference.rs"]
mod reference;
use reference::{family, strongest_other};
pub use reference::{BypassDecision, BypassReferenceReport, NativeCausalLmSpanBypassReference};

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum DelegationFit {
    BypassGreedyCe,
    BypassMargin,
}
impl DelegationFit {
    pub fn from_name(s: &str) -> CausalLmResult<Self> {
        match s {
            "bypass_greedy_ce" => Ok(Self::BypassGreedyCe),
            "bypass_margin" => Ok(Self::BypassMargin),
            _ => Err("expected bypass_greedy_ce or bypass_margin".into()),
        }
    }
}
#[derive(Clone, Debug, Serialize)]
pub struct DelegationScore {
    pub loss: f64,
    pub copy_ce: f64,
    pub delegate_loss: f64,
    pub delegate_greedy_hits: usize,
    pub delegate_exact_paths: usize,
}
#[derive(Debug, Serialize)]
pub struct DelegationStep {
    pub schema: &'static str,
    pub fit: DelegationFit,
    pub parent_id: String,
    pub deployed_id: String,
    pub family_id: String,
    pub bypass_id: String,
    pub copy_preparations: Vec<String>,
    pub delegate_references: Vec<String>,
    pub decisions: [usize; 2],
    pub before_weights: Vec<f32>,
    /// Actual negative loss gradient, independently of the chosen proposal path.
    pub ascent_gradient: [f64; 2],
    #[serde(skip_serializing_if = "Option::is_none")]
    pub training_bipolar: Option<BipolarDirectionReport>,
    pub before: DelegationScore,
    pub initial_radius: f64,
    pub max_trials: usize,
    pub parent_gradient_passes: usize,
    pub candidate_score_passes: usize,
    pub attempts: Vec<CausalLmSpanRadiusTrial<DelegationScore>>,
    pub status: CausalLmPairedRoleCommonStatus,
}
pub struct DelegationUpdate {
    pub report: DelegationStep,
    pub artifact: Option<NativeCausalLmBoundRoleArtifact>,
}

fn tagged(
    a: &NativeCausalLmBoundRoleArtifact,
    slot: StoredSuffixReadout,
    v: &NativeCausalLmBoundRoleReadout,
) -> CausalLmResult<()> {
    a.validate_origin(v)?;
    if slot
        .successor_trust
        .ok_or("missing source trust")?
        .signal(slot, v, 0)?
        .state
        != "tagged"
    {
        return Err("source delegation requires one physical instruction tag".into());
    }
    Ok(())
}
type Row<'a> = (
    &'a NativeCausalLmPreparedBoundRoleContinuation,
    Option<&'a [BypassDecision]>,
);

fn admit<'a>(
    a: &NativeCausalLmBoundRoleArtifact,
    slot: StoredSuffixReadout,
    family_id: &str,
    copies: &[&'a NativeCausalLmPreparedBoundRoleContinuation],
    refs: &[&'a NativeCausalLmSpanBypassReference],
) -> CausalLmResult<(Vec<Row<'a>>, [usize; 2])> {
    a.admit_suffix_work(
        copies
            .len()
            .checked_add(refs.len())
            .ok_or("span case count overflow")?,
    )?;
    let count = |set: &[&NativeCausalLmPreparedBoundRoleContinuation]| -> CausalLmResult<usize> {
        let n = set
            .iter()
            .try_fold(0usize, |n, c| n.checked_add(c.target_count()))
            .ok_or("span decision count overflow")?;
        a.admit_suffix_work(n)?;
        Ok(n)
    };
    let decisions = [
        count(copies)?,
        count(&refs.iter().map(|r| &r.case).collect::<Vec<_>>())?,
    ];
    let policy = slot
        .value_spans
        .filter(|p| p.follow)
        .ok_or("missing following span policy")?;
    let mut seen = HashSet::new();
    let mut rows = Vec::with_capacity(copies.len() + refs.len());
    for &c in copies {
        let origin = c.point(1)?.0;
        tagged(a, slot, origin)?;
        if !seen.insert(origin.preparation_digests().0) {
            return Err("duplicate delegation prompt".into());
        }
        if !(2..=policy.max_tokens + 1).contains(&c.target_count()) {
            return Err("invalid copy answer length".into());
        }
        let body = (1..c.target_count())
            .map(|d| c.point(d).map(|(_, _, t)| t.token_id))
            .collect::<CausalLmResult<Vec<_>>>()?;
        slot.check_copy_source(origin, &body)?;
        let mut supported = false;
        for d in 1..=c.target_count() {
            let (_, v, t) = c.point(d)?;
            if t.foil_id.is_some() {
                return Err("copy answers do not accept foils".into());
            }
            slot.check_span_target(v, d - 1, t.token_id, d == c.target_count())?;
            if let Some(SuccessorBasis::Logit(cols)) = slot.successor_basis(v, d - 1)? {
                if !cols.iter().any(|&(id, m)| id == t.token_id && m > 0.) {
                    return Err("copy target is not the addressed source".into());
                }
                supported = true;
            }
        }
        if !supported {
            return Err("copy answer has no addressed successor decision".into());
        }
        rows.push((c, None));
    }
    for &reference in refs {
        if reference.receipt.family_id != family_id {
            return Err("delegate reference belongs to a different trust family".into());
        }
        let c = &reference.case;
        let origin = c.point(1)?.0;
        tagged(a, slot, origin)?;
        if !seen.insert(origin.preparation_digests().0) {
            return Err("duplicate delegation prompt".into());
        }
        rows.push((c, Some(reference.receipt.decisions.as_slice())));
    }
    Ok((rows, decisions))
}

fn margin(z: &[f32], target: usize, baseline: f64) -> CausalLmResult<(f64, usize, bool, bool)> {
    let rival = strongest_other(z, target)?;
    let gap = f64::from(z[target]) - f64::from(z[rival]);
    let matches = gap > 0. || (gap == 0. && target < rival);
    let erosion = (baseline - gap).max(0.);
    Ok((erosion, rival, matches, erosion > 0.))
}

fn measure(
    a: &NativeCausalLmBoundRoleArtifact,
    rows: &[Row<'_>],
    sizes: [usize; 2],
    fit: DelegationFit,
    pullback: bool,
) -> CausalLmResult<(DelegationScore, [f64; 2])> {
    let slot = a.payload.suffix_readout.ok_or("missing span readout")?;
    let mut losses = [Sum::default(); 2];
    let mut grads = [[Sum::default(); 2]; 2];
    let (mut hits, mut exact) = (0, 0);
    for &(c, reference) in rows {
        let group = usize::from(reference.is_some());
        let n = c.target_count();
        let mut per = Sum::default();
        let mut all = true;
        for d in 1..=n {
            let (_, v, t) = c.point(d)?;
            let z = c.decision_logit_tensor(a, d, None)?;
            let z = z.data();
            let weight = 1. / n as f64;
            let (loss, g, hit) = if let (Some(r), DelegationFit::BypassMargin) = (reference, fit) {
                let (loss, rival, hit, active) = margin(z, t.token_id, r[d - 1].margin)?;
                let g = if pullback && active {
                    trust_pullback(slot, v, d - 1, weight, |id| {
                        f64::from(u8::from(id == t.token_id)) - f64::from(u8::from(id == rival))
                    })?
                } else {
                    [0.; 2]
                };
                (loss, g, hit)
            } else {
                let raw = raw_score(z, t.token_id);
                let g = if pullback {
                    trust_pullback(slot, v, d - 1, weight, |id| raw.logp_at(z, t.token_id, id))?
                } else {
                    [0.; 2]
                };
                (raw.nll, g, raw.top == t.token_id)
            };
            per.add(loss);
            grads[group][0].add(g[0]);
            grads[group][1].add(g[1]);
            if reference.is_some() {
                hits += usize::from(hit);
                all &= hit;
            }
        }
        losses[group].add(per.mean(n as u64));
        if reference.is_some() {
            exact += usize::from(all);
        }
    }
    let copy_ce = losses[0].mean(sizes[0] as u64);
    let delegate_loss = losses[1].mean(sizes[1] as u64);
    let loss = (copy_ce + delegate_loss) * 0.5;
    let gradient = std::array::from_fn(|i| {
        (grads[0][i].mean(sizes[0] as u64) + grads[1][i].mean(sizes[1] as u64)) * 0.5
    });
    if !loss.is_finite() || gradient.iter().any(|g| !g.is_finite()) {
        return Err("nonfinite delegation objective".into());
    }
    Ok((
        DelegationScore {
            loss,
            copy_ce,
            delegate_loss,
            delegate_greedy_hits: hits,
            delegate_exact_paths: exact,
        },
        gradient,
    ))
}

impl NativeCausalLmBoundRoleArtifact {
    /// Read the physical window of the stored contrast/simplex head without running a prompt.
    pub fn span_successor_trust_window(
        &self,
    ) -> CausalLmResult<crate::causal_lm::simplex_window::CausalLmSpanTrustWindow> {
        let slot = self.payload.suffix_readout.ok_or("missing span readout")?;
        let trust = slot.successor_trust.ok_or("missing source trust")?;
        if !matches!(trust.policy(), ("tag_contrast", "simplex_projection", _, _)) {
            return Err("trust windows require tag_contrast with simplex_projection".into());
        }
        Ok(
            crate::causal_lm::simplex_window::CausalLmSpanTrustWindow::new(
                &self.id,
                trust.weights(),
            ),
        )
    }

    /// Return a separate inference head with the same slope and the closest f32 bias
    /// to -slope * midpoint. This edit is not a loss-accepted training update.
    pub fn with_span_successor_trust_midpoint(&self, midpoint: f64) -> CausalLmResult<Self> {
        let w = self.span_successor_trust_window()?.recentered(midpoint)?;
        let slot = self.payload.suffix_readout.ok_or("missing span readout")?;
        Parameters::Trust.trial(self, slot, &w)
    }

    /// Half the answer-mean copy CE plus half the answer-mean delegate loss. Only
    /// the two trust weights change. Candidate scoring uses the real stored head.
    pub fn propose_span_delegation_step(
        &self,
        copies: &[&NativeCausalLmPreparedBoundRoleContinuation],
        refs: &[&NativeCausalLmSpanBypassReference],
        fit: DelegationFit,
        max_distance: f64,
        max_trials: usize,
    ) -> CausalLmResult<DelegationUpdate> {
        self.propose_span_delegation_step_with_direction(
            copies,
            refs,
            fit,
            max_distance,
            max_trials,
            DelegationDirection::LossGradient,
        )
    }

    /// Choose a training-only search path. Neither the loss gate nor inference changes.
    pub fn propose_span_delegation_step_with_direction(
        &self,
        copies: &[&NativeCausalLmPreparedBoundRoleContinuation],
        refs: &[&NativeCausalLmSpanBypassReference],
        fit: DelegationFit,
        max_distance: f64,
        max_trials: usize,
        direction: DelegationDirection,
    ) -> CausalLmResult<DelegationUpdate> {
        validate_role_step_radius(max_distance)?;
        let mut trace = backtrack::Trace::new(max_trials)?;
        let slot = self.payload.suffix_readout.ok_or("missing span readout")?;
        let family_id = family(self, slot)?;
        let (rows, decisions) = admit(self, slot, &family_id, copies, refs)?;
        let sizes = [copies.len(), refs.len()];
        let w = Parameters::Trust.point(slot)?;
        let training_bipolar = match direction {
            DelegationDirection::LossGradient => None,
            DelegationDirection::TrainingBipolar | DelegationDirection::TrainingOriented => {
                Some(BipolarDirectionReport::from_rows(
                    slot,
                    &rows,
                    &w,
                    max_distance,
                    direction == DelegationDirection::TrainingOriented,
                )?)
            }
        };
        let (before, g) = measure(self, &rows, sizes, fit, true)?;
        let slope = norm(g.into_iter());
        if !slope.is_finite() {
            return Err("nonfinite delegation direction".into());
        }
        let score = |v: &[f32]| {
            let child = Parameters::Trust.trial(self, slot, v)?;
            let (next, _) = measure(&child, &rows, sizes, fit, false)?;
            let status = competition::decide([before.loss; 2], [next.loss; 2]);
            Ok((child.id.clone(), child, next, status))
        };
        let (last, artifact) = if let Some(plan) = &training_bipolar {
            use CausalLmPairedRoleCommonStatus::*;
            let stationary = if !plan.already_at_target {
                RoundedToOrigin
            } else if slope == 0. {
                NoActiveGradient
            } else {
                DirectionUnresolved
            };
            backtrack::select_path(
                &w,
                plan.search_radius,
                Some(&mut trace),
                stationary,
                |r| capped_segment(&w, &plan.target_weights, r),
                score,
            )?
        } else {
            backtrack::select(&w, &g, slope, max_distance, Some(&mut trace), score)?
        };
        let (scores, attempts) = trace.finish();
        let report = DelegationStep {
            schema: if direction == DelegationDirection::TrainingOriented {
                "spiraltorch.span_delegation_step.v3"
            } else if training_bipolar.is_some() {
                "spiraltorch.span_delegation_step.v2"
            } else {
                "spiraltorch.span_delegation_step.v1"
            },
            fit,
            parent_id: self.id.clone(),
            deployed_id: artifact
                .as_ref()
                .map_or_else(|| self.id.clone(), |a| a.id.clone()),
            family_id,
            bypass_id: refs[0].receipt.bypass_id.clone(),
            copy_preparations: copies
                .iter()
                .map(|c| c.preparation_id().to_owned())
                .collect(),
            delegate_references: refs
                .iter()
                .map(|r| r.receipt.reference_id.clone())
                .collect(),
            decisions,
            before_weights: w,
            ascent_gradient: g,
            training_bipolar,
            before,
            initial_radius: max_distance,
            max_trials,
            parent_gradient_passes: 1,
            candidate_score_passes: scores,
            attempts,
            status: last.status,
        };
        Ok(DelegationUpdate { report, artifact })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn margin_is_one_sided_and_deterministic_on_ties() {
        assert_eq!(margin(&[2., 3., 3.], 0, 1.).unwrap(), (2., 1, false, true));
        assert_eq!(margin(&[4., 3., 3.], 0, 1.).unwrap(), (0., 1, true, false));
        assert_eq!(margin(&[5., 3., 3.], 0, 1.).unwrap(), (0., 1, true, false));
        assert_eq!(margin(&[3., 3.], 1, 0.).unwrap(), (0., 0, false, false));
        assert!(strongest_other(&[f32::NAN, 1.], 1).is_err());
        assert!(strongest_other(&[0.], 0).is_err());
    }
}
