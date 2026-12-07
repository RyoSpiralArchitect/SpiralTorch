//! Training-only observations. Always reselect rivals on the candidate's actual full rows.
use super::*;
#[derive(Debug, Serialize)]
pub struct CausalLmSuffixCompetitionScore {
    pub mean_objective_nll: f64,
    pub mean_rival_nll: f64,
    pub mean_target_minus_best_rival: f64,
    /// IDs follow the preparation order in the enclosing step report.
    pub strongest_rival_ids: Vec<usize>,
}
#[derive(Debug, Serialize)]
pub struct CausalLmSuffixCompetitionReport {
    pub recipe: RivalCrossEntropy,
    pub before: CausalLmSuffixCompetitionScore,
    pub trial: Option<CausalLmSuffixCompetitionScore>,
}
pub(super) struct CompetitionTotals {
    recipe: RivalCrossEntropy,
    objective: Sum,
    rival: Sum,
    gap: Sum,
    strongest: Vec<usize>,
}
impl CompetitionTotals {
    pub(super) fn new(recipe: RivalCrossEntropy) -> Self {
        Self {
            recipe,
            objective: Sum::default(),
            rival: Sum::default(),
            gap: Sum::default(),
            strongest: Vec::new(),
        }
    }
    pub(super) fn observe(
        &mut self,
        z: &[f32],
        target: usize,
        full: f64,
        seed: Option<&mut Tensor>,
    ) -> CausalLmResult<()> {
        let (nll, s) =
            self.recipe
                .logp_row_with_nll(z, target, full, seed.map(|s| s.data_mut()))?;
        self.objective.add(nll);
        self.rival.add(s.rival_nll);
        self.gap.add(s.target_minus_best_rival);
        self.strongest.push(s.strongest_rival_id);
        Ok(())
    }
    pub(super) fn finish(self) -> CausalLmResult<CausalLmSuffixCompetitionScore> {
        let n = self.strongest.len() as u64;
        if n == 0 {
            return Err("empty suffix competition bank".into());
        }
        let [obj, rival, gap] = [self.objective, self.rival, self.gap].map(|x| x.mean(n));
        if ![obj, rival, gap].into_iter().all(f64::is_finite) {
            return Err("nonfinite suffix competition".into());
        }
        Ok(CausalLmSuffixCompetitionScore {
            mean_objective_nll: obj,
            mean_rival_nll: rival,
            mean_target_minus_best_rival: gap,
            strongest_rival_ids: self.strongest,
        })
    }
}
pub(super) fn decide(before: [f64; 2], trial: [f64; 2]) -> CausalLmPairedRoleCommonStatus {
    if trial[0] > before[0] || trial[1] > before[1] {
        CausalLmPairedRoleCommonStatus::WouldRegress
    } else if trial[0] == before[0] || trial[1] == before[1] {
        CausalLmPairedRoleCommonStatus::NoMeasuredGain
    } else {
        CausalLmPairedRoleCommonStatus::Accepted
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn zero_or_regression_in_either_coordinate_vetoes_the_deployment() {
        use CausalLmPairedRoleCommonStatus::*;
        let b = [2., 1.];
        for (trial, status) in [
            ([1.9, 0.9], Accepted),
            ([2., 0.8], NoMeasuredGain),
            ([1.8, 1.], NoMeasuredGain),
            ([1.8, 1.1], WouldRegress),
            ([2.1, 0.8], WouldRegress),
            ([2., 1.1], WouldRegress),
        ] {
            assert_eq!(decide(b, trial), status);
        }
    }
    #[test]
    fn strongest_word_is_reselected_and_ties_are_stable() {
        let r = RivalCrossEntropy {
            rivals: 1,
            mix: 0.5,
        };
        for (z, expected) in [([0., 1., 1.], 1), ([0., -1., 1.], 2)] {
            let mut a = CompetitionTotals::new(r);
            a.observe(&z, 0, 2., None).unwrap();
            let h = a.finish().unwrap();
            assert_eq!(h.strongest_rival_ids, [expected]);
            assert!((h.mean_objective_nll - (1. + (1. + 1_f64.exp()).ln() / 2.)).abs() < 1e-12);
        }
        let mut g = [1., -1.];
        let before = g;
        assert!(r
            .logp_row_with_nll(&[0., 1.], 0, f64::NAN, Some(&mut g))
            .is_err());
        assert_eq!(g, before);
    }
}
