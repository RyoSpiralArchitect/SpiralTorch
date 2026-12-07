//! Compare probabilities of two complete, mutually exclusive answers, including their terminators.
use super::{CausalLmResult, CausalLmSpanResponseRouteAnswer as Answer, Serialize};
use crate::causal_lm::sum::Sum;

#[derive(Debug, Serialize)]
pub struct CausalLmCompleteChoiceCosts {
    pub ordinary: f64,
    pub source: f64,
    pub response: f64,
}
#[derive(Debug, Serialize)]
pub struct CausalLmCompleteChoiceAnswer {
    pub correct: usize,
    /// Each trajectory is teacher-forced on its own candidate, in the supplied order.
    pub candidates: [Answer; 2],
    pub conditional_nll: CausalLmCompleteChoiceCosts,
}
#[derive(Debug, Serialize)]
pub struct CausalLmCompleteChoicePair {
    pub first: CausalLmCompleteChoiceAnswer,
    pub second: CausalLmCompleteChoiceAnswer,
    pub alignments: [f64; 2],
}
#[derive(Debug, Serialize)]
pub struct CausalLmCompleteChoiceSupervision {
    pub normalization: &'static str,
    pub teacher_paths: usize,
    pub concordant_pairs: usize,
}

fn choice_nll(correct: &[f64], rival: &[f64]) -> CausalLmResult<f64> {
    let mut diff = Sum::default();
    for (sign, row) in [(1., correct), (-1., rival)] {
        if row.is_empty() || row.iter().any(|x| !x.is_finite() || *x < 0.) {
            return Err("invalid complete-choice teacher losses".into());
        }
        for v in row {
            diff.add(sign * v);
        }
    }
    let d = diff.value();
    if !d.is_finite() {
        return Err("nonfinite complete-choice log odds".into());
    }
    Ok(d.max(0.) + libm::log1p(libm::exp(-d.abs())))
}

impl CausalLmCompleteChoiceAnswer {
    pub(crate) fn from_candidates(candidates: [Answer; 2], correct: usize) -> CausalLmResult<Self> {
        let good = candidates.get(correct).ok_or("choice must be 0 or 1")?;
        let bad = &candidates[1 - correct];
        let a = &good.branches.command;
        let b = &bad.branches.command;
        if a.score.is_none()
            || a.score != b.score
            || a.command_id != b.command_id
            || a.gate_id != b.gate_id
            || a.threshold_ticks != b.threshold_ticks
            || a.allow_role != b.allow_role
        {
            return Err("candidate answers changed their shared command decision".into());
        }
        let conditional_nll = CausalLmCompleteChoiceCosts {
            ordinary: choice_nll(&good.branches.base_nll, &bad.branches.base_nll)?,
            source: choice_nll(
                good.branches
                    .role_nll
                    .as_deref()
                    .ok_or("missing correct source teacher")?,
                bad.branches
                    .role_nll
                    .as_deref()
                    .ok_or("missing rival source teacher")?,
            )?,
            response: choice_nll(
                good.response_nll
                    .as_deref()
                    .ok_or("missing correct response teacher")?,
                bad.response_nll
                    .as_deref()
                    .ok_or("missing rival response teacher")?,
            )?,
        };
        Ok(Self {
            correct,
            candidates,
            conditional_nll,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::choice_nll;
    #[test]
    fn scores_complete_sequences_without_exponentiating_large_losses() {
        let l = |a: &[f64], b: &[f64]| choice_nll(a, b).unwrap();
        assert_eq!(l(&[800.], &[800.]), libm::log(2.));
        assert_eq!(l(&[2000.], &[0.]), 2000.);
        assert_eq!(l(&[0.], &[2000.]), 0.);
        assert_eq!(l(&[1., 2., 100.], &[2., 100.]), l(&[1.], &[0.]));
        assert_eq!(l(&[1e20, 2.], &[1e20, 1.]), l(&[2.], &[1.]));
        assert!(l(&[1., 10.], &[2., 1.]) > l(&[1.], &[2.]));
        for x in [f64::NAN, f64::INFINITY, -1.] {
            assert!(choice_nll(&[x], &[0.]).is_err());
        }
        assert!(choice_nll(&[], &[1.]).is_err());
    }
}
