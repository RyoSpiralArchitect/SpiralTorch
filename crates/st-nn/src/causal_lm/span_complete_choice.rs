//! Compare probabilities of two complete, mutually exclusive answers, including their terminators.
use super::{
    CausalLmResult, CausalLmSpanCommandRiskAnswer, CausalLmSpanResponseRouteAnswer as Answer,
    Serialize,
};
use crate::causal_lm::{span_command::SpanCommandDecision, sum::Sum};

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

/// Keep the three terms separate: a rounded full-vocabulary NLL can lose a unit
/// contrast to an unrelated 2^60 logit before the candidates are compared.
#[derive(Clone, Copy, Default)]
pub(crate) struct ChoiceToken {
    pub(crate) target: f32,
    pub(crate) max: f32,
    pub(crate) centered_log_partition: f64,
}
impl ChoiceToken {
    pub(crate) fn nll(self) -> f64 {
        (f64::from(self.max) - f64::from(self.target)) + self.centered_log_partition
    }
}

pub(crate) struct ChoiceTrace {
    pub(crate) command: SpanCommandDecision,
    pub(crate) rows: Vec<[ChoiceToken; 3]>,
}
impl ChoiceTrace {
    fn into_answer(self) -> Answer {
        let [base_nll, role, response] =
            std::array::from_fn(|i| self.rows.iter().map(|row| row[i].nll()).collect());
        Answer {
            branches: CausalLmSpanCommandRiskAnswer {
                command: self.command,
                base_nll,
                role_nll: Some(role),
            },
            response_nll: Some(response),
        }
    }
}

fn difference(sum: &mut Sum, plus: f64, minus: f64) {
    if plus != minus {
        sum.add(plus);
        sum.add(-minus);
    }
}

fn choice_costs(
    correct: &[[ChoiceToken; 3]],
    rival: &[[ChoiceToken; 3]],
    split: usize,
) -> CausalLmResult<CausalLmCompleteChoiceCosts> {
    let a = correct.get(split).ok_or("missing correct fork row")?;
    let b = rival.get(split).ok_or("missing rival fork row")?;
    let mut odds = [Sum::default(); 3];
    for i in 0..3 {
        // The common prefix contributes zero. Only here do the different tokens
        // have the same normalizer: log p(rival) - log p(correct) = z_r - z_c.
        difference(&mut odds[i], b[i].target.into(), a[i].target.into());
    }
    for j in split + 1..correct.len().max(rival.len()) {
        for i in 0..3 {
            // Even a common terminator now has different histories. Retain each
            // row's own max and centered partition; an absent step contributes zero.
            let a = correct.get(j).map(|r| r[i]).unwrap_or_default();
            let b = rival.get(j).map(|r| r[i]).unwrap_or_default();
            difference(&mut odds[i], a.max.into(), b.max.into());
            difference(&mut odds[i], b.target.into(), a.target.into());
            difference(
                &mut odds[i],
                a.centered_log_partition,
                b.centered_log_partition,
            );
        }
    }
    let odds = odds.map(|s| s.value());
    if odds.iter().any(|d| !d.is_finite()) {
        return Err("nonfinite complete-choice log odds".into());
    }
    let [ordinary, source, response] = odds.map(|d| d.max(0.) + libm::log1p(libm::exp(-d.abs())));
    Ok(CausalLmCompleteChoiceCosts {
        ordinary,
        source,
        response,
    })
}

impl CausalLmCompleteChoiceAnswer {
    pub(crate) fn from_traces(
        traces: [ChoiceTrace; 2],
        split: usize,
        correct: usize,
    ) -> CausalLmResult<Self> {
        let good = traces.get(correct).ok_or("choice must be 0 or 1")?;
        let bad = &traces[1 - correct];
        let a = &good.command;
        let b = &bad.command;
        if a.score.is_none()
            || a.score != b.score
            || a.command_id != b.command_id
            || a.gate_id != b.gate_id
            || a.threshold_ticks != b.threshold_ticks
            || a.allow_role != b.allow_role
        {
            return Err("candidate answers changed their shared command decision".into());
        }
        let conditional_nll = choice_costs(&good.rows, &bad.rows, split)?;
        Ok(Self {
            correct,
            candidates: traces.map(ChoiceTrace::into_answer),
            conditional_nll,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    const HUGE: f32 = (1u64 << 60) as f32;

    fn step(row: &[f32], id: usize) -> [ChoiceToken; 3] {
        [ChoiceToken::from_row(row, [id]).unwrap()[0]; 3]
    }

    fn close(got: f64, expected: f64) {
        assert!((got - expected).abs() < 2e-15, "{got} vs {expected}");
    }

    #[test]
    fn unit_fork_contrast_survives_a_2_pow_60_distractor_in_each_expert() {
        let fork = [[HUGE, 0., 1., 0.], [HUGE, 1., 0., 0.], [HUGE, 7., 7., 0.]]
            .map(|row| ChoiceToken::from_row(&row, [1, 2]).unwrap());
        for [x, y] in fork {
            assert_eq!(x.nll(), f64::from(HUGE));
            assert_eq!(x.nll(), y.nll());
        }
        let common = step(&[0., HUGE, 1., 0.], 0);
        // Both tails emit [0, EOS=3]. The same two factors occur in opposite order.
        let first_high = [HUGE, 0., 0., 0.];
        let last_high = [0., 0., 0., HUGE];
        let a = [
            common,
            fork.map(|x| x[0]),
            step(&last_high, 0),
            step(&last_high, 3),
        ];
        let b = [
            common,
            fork.map(|x| x[1]),
            step(&first_high, 0),
            step(&first_high, 3),
        ];
        for (left, right, weights) in [(&a, &b, [1., 1f64.exp()]), (&b, &a, [1f64.exp(), 1.])] {
            let c = choice_costs(left, right, 1).unwrap();
            let [x, y] = weights;
            close(c.ordinary, -(x / (x + y)).ln());
            close(c.source, -(y / (x + y)).ln());
            assert_eq!(c.response, libm::log(2.));
        }
    }

    #[test]
    fn divergent_histories_keep_their_own_eos_partitions_and_targets() {
        let fork = [HUGE, 0., 1., -2.];
        let a = step(&fork, 2);
        let b = step(&fork, 1);
        // Swapping the two logits leaves Z unchanged. The reversed EOS odds
        // exactly offset the fork odds, even though the full NLLs round alike.
        let l = step(&[HUGE, 1., -2., 0.], 3);
        let r = step(&[HUGE, 0., -2., 1.], 3);
        assert_eq!(
            choice_costs(&[a, l], &[b, r], 0).unwrap().ordinary,
            libm::log(2.)
        );
        // At this EOS the left history has *two* dominant logits instead of one.
        // The target terms still cancel the fork; the remaining mass ratio is 1:2.
        let l = step(&[HUGE, HUGE, -2., 0.], 3);
        assert_eq!(l[0].nll(), r[0].nll());
        close(
            choice_costs(&[a, l], &[b, r], 0).unwrap().ordinary,
            3f64.ln(),
        );
    }

    #[test]
    fn unequal_complete_histories_match_independent_probability_products() {
        let fork = [1., -2., 0.5];
        let middle = [0.75, 2., -0.5];
        let eos = [0., -1., 1.5];
        let p = |row: &[f32], id: usize| {
            f64::from(row[id]).exp() / row.iter().map(|&x| f64::from(x).exp()).sum::<f64>()
        };
        // Token 2 terminates: compare [2] to [0, 1, 2].
        let a = [step(&fork, 2)];
        let b = [step(&fork, 0), step(&middle, 1), step(&eos, 2)];
        let (x, y) = (p(&fork, 2), p(&fork, 0) * p(&middle, 1) * p(&eos, 2));
        close(
            choice_costs(&a, &b, 0).unwrap().ordinary,
            -(x / (x + y)).ln(),
        );
        close(
            choice_costs(&b, &a, 0).unwrap().ordinary,
            -(y / (x + y)).ln(),
        );
    }

    #[test]
    fn extreme_odds_are_finite_and_invalid_rows_or_missing_forks_fail() {
        let row = [-1000., 1000., 0.];
        let eos = step(&[0.; 3], 2);
        let (a, b) = ([step(&row, 0), eos], [step(&row, 1), eos]);
        assert_eq!(choice_costs(&a, &b, 0).unwrap().ordinary, 2000.);
        assert_eq!(choice_costs(&b, &a, 0).unwrap().ordinary, 0.);
        assert!(choice_costs(&a, &[], 0).is_err());
        assert!(choice_costs(&a, &b, 2).is_err());
        for x in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            assert!(ChoiceToken::from_row(&[0., x], [0]).is_err());
        }
        assert!(ChoiceToken::from_row(&row, [3]).is_err());
        assert!(ChoiceToken::from_row(&row, []).is_err());
    }
}
