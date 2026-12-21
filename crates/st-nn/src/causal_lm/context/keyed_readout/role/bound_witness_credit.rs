//! Two independent training witnesses can veto, but never manufacture, a source update.
use super::successor_credit::SuccessorCandidates;
use super::*;
use st_tensor::classification::RivalCrossEntropy;

#[derive(Debug, Serialize)]
pub struct CausalLmCreditWitnessScore {
    pub artifact_id: String,
    pub first_nll: f64,
    pub second_nll: f64,
    pub mean_nll: f64,
}

impl CausalLmCreditWitnessScore {
    fn measure(
        prepared: &NativeCausalLmPreparedBoundRoleContinuation,
        artifact: &NativeCausalLmBoundRoleArtifact,
        release: Option<CausalLmBoundRoleRelease>,
    ) -> CausalLmResult<Self> {
        let z = prepared.score(artifact, release)?;
        let first_nll = z.steps[0].nll;
        let second_nll = z.steps[1].nll;
        if ![first_nll, second_nll, z.mean_nll]
            .into_iter()
            .all(f64::is_finite)
        {
            return Err("non-finite credit witness score".into());
        }
        Ok(Self {
            artifact_id: z.artifact_id,
            first_nll,
            second_nll,
            mean_nll: z.mean_nll,
        })
    }

    fn protects(&self, baseline: &Self) -> bool {
        self.mean_nll <= baseline.mean_nll
            && super::loss_guard::protects_successor(
                [baseline.first_nll, baseline.second_nll],
                [self.first_nll, self.second_nll],
            )
    }
}

#[derive(Debug, Serialize)]
pub struct CausalLmCreditWitnessComparison {
    pub baseline: CausalLmCreditWitnessScore,
    pub alternative: CausalLmCreditWitnessScore,
    pub passed: bool,
}

#[derive(Debug, Serialize)]
pub struct CausalLmCreditWitness {
    pub preparation_id: String,
    pub comparison: Option<CausalLmCreditWitnessComparison>,
}

#[derive(Debug, Serialize)]
pub struct CausalLmWitnessCreditReport {
    pub schema: &'static str,
    pub source: CausalLmSuccessorCreditReport,
    pub witnesses: [CausalLmCreditWitness; 2],
    pub choice: CausalLmSuccessorCreditChoice,
}

pub struct CausalLmWitnessCreditUpdate {
    pub report: CausalLmWitnessCreditReport,
    pub artifact: Option<NativeCausalLmBoundRoleArtifact>,
}

impl NativeCausalLmPreparedBoundRoleContinuation {
    /// Only the source differentiates. If either witness loses two-token likelihood or
    /// fails to strictly improve successor likelihood, retain the actual baseline endpoint.
    /// Witness identity is content-bound; choosing distinct *families* is up to the caller.
    pub fn propose_witnessed_successor_credit(
        &self,
        origin: &NativeCausalLmBoundRoleArtifact,
        witnesses: [&Self; 2],
        competition: RivalCrossEntropy,
        release: Option<CausalLmBoundRoleRelease>,
        max_distance: f64,
    ) -> CausalLmResult<CausalLmWitnessCreditUpdate> {
        use CausalLmSuccessorCreditChoice::*;
        if witnesses[0].same_observation(witnesses[1])?
            || witnesses[0].same_observation(self)?
            || witnesses[1].same_observation(self)?
        {
            return Err("credit witnesses and source must be distinct preparations".into());
        }
        for w in witnesses {
            if w.target_count() != 2 {
                return Err("credit witnesses require exactly two teacher decisions".into());
            }
            w.admit_score(origin, release, false)?;
        }
        let SuccessorCandidates {
            report: source,
            baseline,
            alternative,
        } = self.successor_candidates(
            origin,
            competition,
            CausalLmSuccessorCreditPolicy::BaselineProtected,
            release,
            max_distance,
        )?;
        let mut rows = witnesses.map(|w| CausalLmCreditWitness {
            preparation_id: w.preparation_id().to_owned(),
            comparison: None,
        });
        let mut choice = source.choice;
        if source.choice == NormOnly {
            let b = baseline.as_ref().ok_or("missing source baseline")?;
            let n = alternative.as_ref().ok_or("missing source alternative")?;
            // Evaluate both witnesses even on a first veto; do not confuse missing with failed.
            for (w, row) in witnesses.into_iter().zip(&mut rows) {
                let baseline = CausalLmCreditWitnessScore::measure(w, b, release)?;
                let alternative = CausalLmCreditWitnessScore::measure(w, n, release)?;
                let passed = alternative.protects(&baseline);
                if !passed {
                    choice = Baseline;
                }
                row.comparison = Some(CausalLmCreditWitnessComparison {
                    baseline,
                    alternative,
                    passed,
                });
            }
        }
        let artifact = match choice {
            Hold => None,
            Baseline => baseline,
            NormOnly => alternative,
        };
        Ok(CausalLmWitnessCreditUpdate {
            report: CausalLmWitnessCreditReport {
                schema: "spiraltorch.witnessed_successor_credit.v1",
                source,
                witnesses: rows,
                choice,
            },
            artifact,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn total_may_tie_but_successor_must_improve() {
        let at = |mean_nll, second_nll| CausalLmCreditWitnessScore {
            artifact_id: String::new(),
            first_nll: 2. * mean_nll - second_nll,
            mean_nll,
            second_nll,
        };
        let b = at(2., 2.);
        assert!(at(2., 1.9).protects(&b));
        assert!(!at(1.9, 2.).protects(&b));
        assert!(!at(2.1, 1.8).protects(&b));
    }
}
