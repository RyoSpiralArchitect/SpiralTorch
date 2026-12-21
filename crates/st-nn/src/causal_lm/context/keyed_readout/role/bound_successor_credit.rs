//! A source-only, two-decision update comparing a norm change to a real baseline step.
use super::super::super::margin::norm;
use super::super::paired_step::validate_role_step_radius;
use super::gradient_trials::{transfer_length, trial_from_mean};
use super::*;
use crate::causal_lm::{sum::Sum, CausalLmBoundRoleObjective};
use st_tensor::classification::RivalCrossEntropy;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum CausalLmSuccessorCreditPolicy {
    OriginGuarded,
    BaselineProtected,
}

impl CausalLmSuccessorCreditPolicy {
    pub fn from_name(name: &str) -> CausalLmResult<Self> {
        match name {
            "origin_guarded" => Ok(Self::OriginGuarded),
            "baseline_protected" => Ok(Self::BaselineProtected),
            _ => Err("successor credit policy must be origin_guarded or baseline_protected".into()),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum CausalLmSuccessorCreditChoice {
    Hold,
    Baseline,
    NormOnly,
}

#[derive(Debug, Serialize)]
pub struct CausalLmSuccessorCreditScore {
    pub artifact_id: String,
    pub distance: f64,
    pub first_nll: f64,
    pub second_nll: f64,
    pub mean_nll: f64,
    pub second_objective_nll: f64,
    pub mixed_objective_nll: f64,
}

#[derive(Debug, Serialize)]
pub struct CausalLmSuccessorCreditReport {
    pub schema: &'static str,
    pub preparation_id: String,
    pub competition: RivalCrossEntropy,
    pub role_release: Option<CausalLmBoundRoleRelease>,
    pub max_distance: f64,
    pub policy: CausalLmSuccessorCreditPolicy,
    pub before: CausalLmSuccessorCreditScore,
    pub baseline: Option<CausalLmSuccessorCreditScore>,
    pub norm_trial: Option<CausalLmSuccessorCreditScore>,
    pub baseline_eligible: bool,
    pub norm_eligible: bool,
    pub baseline_protected: bool,
    pub choice: CausalLmSuccessorCreditChoice,
}

pub struct CausalLmSuccessorCreditUpdate {
    pub report: CausalLmSuccessorCreditReport,
    pub artifact: Option<NativeCausalLmBoundRoleArtifact>,
}

pub(super) struct SuccessorCandidates {
    pub(super) report: CausalLmSuccessorCreditReport,
    pub(super) baseline: Option<NativeCausalLmBoundRoleArtifact>,
    pub(super) alternative: Option<NativeCausalLmBoundRoleArtifact>,
}

impl CausalLmSuccessorCreditReport {
    fn select(&mut self) {
        use CausalLmSuccessorCreditChoice::*;
        let o = &self.before;
        let Some(b) = &self.baseline else { return };
        // This is the existing single-training-case admission for CE + second-only rivalry.
        self.baseline_eligible = b.distance > 0.
            && b.mean_nll < o.mean_nll
            && b.second_objective_nll < o.second_objective_nll;
        if !self.baseline_eligible {
            return;
        }
        self.choice = Baseline;
        let Some(t) = &self.norm_trial else { return };
        let near_radius =
            |d: f64| d > 0. && (d - self.max_distance).abs() <= self.max_distance * 1e-4;
        self.norm_eligible = t.artifact_id != b.artifact_id
            && near_radius(b.distance)
            && near_radius(t.distance)
            && (t.distance - b.distance).abs() <= self.max_distance * 1e-4
            && t.mean_nll < o.mean_nll
            && t.second_objective_nll < o.second_objective_nll
            && t.mixed_objective_nll < o.mixed_objective_nll;
        self.baseline_protected = self.norm_eligible
            && t.mean_nll <= b.mean_nll
            && super::loss_guard::protects_successor(
                [b.first_nll, b.second_nll],
                [t.first_nll, t.second_nll],
            );
        if self.norm_eligible
            && (self.policy == CausalLmSuccessorCreditPolicy::OriginGuarded
                || self.baseline_protected)
        {
            self.choice = NormOnly;
        }
    }
}

impl NativeCausalLmPreparedBoundRoleContinuation {
    /// Fit only the external role on these two teacher tokens. The baseline uses full CE
    /// at the first token and the supplied rival mixture at the second. The alternative
    /// changes only the first gradient's length. BaselineProtected compares *measured*
    /// full mean and successor NLL at the two finite endpoints, not linear predictions.
    /// If the baseline itself is inadmissible, neither policy returns an update.
    pub fn propose_successor_credit(
        &self,
        origin: &NativeCausalLmBoundRoleArtifact,
        competition: RivalCrossEntropy,
        policy: CausalLmSuccessorCreditPolicy,
        release: Option<CausalLmBoundRoleRelease>,
        max_distance: f64,
    ) -> CausalLmResult<CausalLmSuccessorCreditUpdate> {
        let SuccessorCandidates {
            report,
            baseline,
            alternative,
        } = self.successor_candidates(origin, competition, policy, release, max_distance)?;
        let artifact = match report.choice {
            CausalLmSuccessorCreditChoice::Hold => None,
            CausalLmSuccessorCreditChoice::Baseline => baseline,
            CausalLmSuccessorCreditChoice::NormOnly => alternative,
        };
        Ok(CausalLmSuccessorCreditUpdate { report, artifact })
    }

    pub(super) fn successor_candidates(
        &self,
        origin: &NativeCausalLmBoundRoleArtifact,
        competition: RivalCrossEntropy,
        policy: CausalLmSuccessorCreditPolicy,
        release: Option<CausalLmBoundRoleRelease>,
        max_distance: f64,
    ) -> CausalLmResult<SuccessorCandidates> {
        validate_role_step_radius(max_distance)?;
        if self.target_count() != 2 {
            return Err("successor credit requires exactly two teacher decisions".into());
        }
        let g = self.decision_gradient_components(origin, competition, release)?;
        let first = &g.decisions[0];
        let second = &g.decisions[1].mixed;
        let nf = norm(first.full.iter().copied());
        let nr = norm(first.mixed.iter().copied());
        if !nf.is_finite() || !nr.is_finite() {
            return Err("non-finite successor credit gradient norm".into());
        }
        let make = |swap: bool| {
            let mean = first
                .full
                .iter()
                .zip(second)
                .map(|(&f, &s)| {
                    let mut v = Sum::default();
                    v.add(if swap { transfer_length(f, nf, nr) } else { f });
                    v.add(s);
                    v.mean(2)
                })
                .collect();
            trial_from_mean(origin, mean, max_distance)
        };
        let baseline = make(false)?;
        let alternative = if nf > 0. && nr > 0. {
            make(true)?
        } else {
            None
        };
        let measure =
            |a: &NativeCausalLmBoundRoleArtifact| -> CausalLmResult<CausalLmSuccessorCreditScore> {
                let [cr, rr] = self.score_passes(
                    a,
                    release,
                    false,
                    [
                        Some(CausalLmBoundRoleObjective::RivalAt {
                            at_decision: 2,
                            competition,
                        }),
                        Some(CausalLmBoundRoleObjective::Rival(competition)),
                    ],
                )?;
                let z = cr.report;
                let (first_nll, second_nll) = (z.steps[0].nll, z.steps[1].nll);
                let cr = z.mean_objective_nll.ok_or("missing second objective")?;
                let rr = rr
                    .report
                    .mean_objective_nll
                    .ok_or("missing mixed objective")?;
                if ![first_nll, second_nll, z.mean_nll, cr, rr]
                    .into_iter()
                    .all(f64::is_finite)
                {
                    return Err("non-finite successor credit score".into());
                }
                Ok(CausalLmSuccessorCreditScore {
                    artifact_id: z.artifact_id,
                    distance: origin.role_distance_to(a)?,
                    first_nll,
                    second_nll,
                    mean_nll: z.mean_nll,
                    second_objective_nll: cr,
                    mixed_objective_nll: rr,
                })
            };
        let mut report = CausalLmSuccessorCreditReport {
            schema: "spiraltorch.successor_credit_step.v1",
            preparation_id: self.preparation_id().to_owned(),
            competition,
            policy,
            role_release: release,
            max_distance,
            before: measure(origin)?,
            baseline: baseline.as_ref().map(measure).transpose()?,
            norm_trial: alternative.as_ref().map(measure).transpose()?,
            choice: CausalLmSuccessorCreditChoice::Hold,
            baseline_eligible: false,
            norm_eligible: false,
            baseline_protected: false,
        };
        report.select();
        Ok(SuccessorCandidates {
            report,
            baseline,
            alternative,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn select(
        policy: CausalLmSuccessorCreditPolicy,
        full: f64,
        second: f64,
        rr: f64,
        distance: f64,
    ) -> CausalLmSuccessorCreditReport {
        let score =
            |id: &str, nll: f64, second: f64, rr: f64, d: f64| CausalLmSuccessorCreditScore {
                artifact_id: id.into(),
                distance: d,
                first_nll: 2. * nll - second,
                second_nll: second,
                mean_nll: nll,
                second_objective_nll: nll,
                mixed_objective_nll: rr,
            };
        let mut r = CausalLmSuccessorCreditReport {
            schema: "test",
            preparation_id: String::new(),
            competition: RivalCrossEntropy {
                rivals: 1,
                mix: 0.5,
            },
            role_release: None,
            max_distance: 1.,
            policy,
            before: score("o", 3., 3., 3., 0.),
            baseline: Some(score("b", 2., 2., 2., 1.)),
            norm_trial: Some(score("n", full, second, rr, distance)),
            baseline_eligible: false,
            norm_eligible: false,
            baseline_protected: false,
            choice: CausalLmSuccessorCreditChoice::Hold,
        };
        r.select();
        r
    }

    #[test]
    fn protecting_the_origin_does_not_imply_beating_the_baseline() {
        use CausalLmSuccessorCreditChoice::*;
        use CausalLmSuccessorCreditPolicy::*;
        assert_eq!(select(OriginGuarded, 2.1, 1.9, 2., 1.).choice, NormOnly);
        assert_eq!(select(BaselineProtected, 2.1, 1.9, 2., 1.).choice, Baseline);
        assert_eq!(select(BaselineProtected, 2., 1.9, 2., 1.).choice, NormOnly);
        assert_eq!(select(BaselineProtected, 1.9, 2., 2., 1.).choice, Baseline);
        assert_eq!(select(OriginGuarded, 1.9, 1.9, 3., 1.).choice, Baseline);
        assert_eq!(select(OriginGuarded, 1.9, 1.9, 2., 0.9).choice, Baseline);
    }
}
