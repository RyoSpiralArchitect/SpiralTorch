// SPDX-License-Identifier: AGPL-3.0-or-later

//! Read deterministic answers against a finite catalogue, separately from
//! the design of the questions. Unknown facts are not negative evidence.

use super::MAX_ORBIT_SIZE;
use serde::Serialize;
use thiserror::Error;

#[derive(Debug, Error, PartialEq, Eq)]
pub enum ChoiceDecisionError {
    #[error("use 1..=64 checks with 2..=64 hypotheses and one outcome per hypothesis")]
    Shape,
    #[error("checks, outcomes and observed answers must use integer bits 0 or 1")]
    Bit,
    #[error("give one answer per selected check, using null for a missing answer")]
    Length,
    #[error("selected must contain distinct zero-based check IDs")]
    Selection,
    #[error("provide positive mistake_cost and hold_cost together or neither")]
    Costs,
}

#[test]
fn decisions_reject_positional_requests() {
    assert!(serde_json::from_str::<ChoiceDecisionRequest>(
        "[[[0,1],[0,1]],[0,1],[0],[1],null,null]"
    )
    .is_err());
}

super::wire::named_request! {
    #[derive(Debug)]
    pub struct ChoiceDecisionRequest {
        /// One row per deterministic check, one column per hypothesis.
        pub checks: Vec<Vec<u8>>,
        pub outcome: Vec<u8>,
        pub selected: Vec<usize>,
        /// Parallel to selected. Omitted observations must be explicitly missing.
        pub answers: Vec<Option<u8>>,
        pub mistake_cost: Option<u32>,
        pub hold_cost: Option<u32>,
    }
}

#[derive(Clone, Copy, Debug, Serialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum ChoiceDecisionReason {
    NoObservations,
    Missing,
    Contradiction,
    Consensus,
    Ambiguous,
    Cost,
    Tie,
    Review,
}

/// Sum, not mean, over compatible columns. A repeated column counts again.
#[derive(Clone, Copy, Debug, Serialize, PartialEq, Eq)]
pub struct ChoiceDecisionCosts {
    pub zero: u64,
    pub one: u64,
    pub hold: u64,
}

#[derive(Debug, Serialize, PartialEq, Eq)]
pub struct ChoiceDecision {
    pub contract_version: &'static str,
    /// None means hold, never "no".
    pub decision: Option<u8>,
    pub reason: ChoiceDecisionReason,
    pub matching: Vec<usize>,
    pub missing: Vec<usize>,
    /// Compatible counts in outcome order [zero, one].
    pub counts: [usize; 2],
    pub costs: Option<ChoiceDecisionCosts>,
}

impl ChoiceDecisionRequest {
    pub fn evaluate(&self) -> Result<ChoiceDecision, ChoiceDecisionError> {
        use ChoiceDecisionError as Error;
        use ChoiceDecisionReason as Reason;

        let n = self.outcome.len();
        if !(2..=MAX_ORBIT_SIZE).contains(&n)
            || !(1..=MAX_ORBIT_SIZE).contains(&self.checks.len())
            || self.checks.iter().any(|row| row.len() != n)
        {
            return Err(Error::Shape);
        }
        if self.selected.len() != self.answers.len() {
            return Err(Error::Length);
        }
        let mut seen = [false; MAX_ORBIT_SIZE];
        let mut missing = Vec::new();
        for (&q, answer) in self.selected.iter().zip(&self.answers) {
            if q >= self.checks.len() || seen[q] {
                return Err(Error::Selection);
            }
            seen[q] = true;
            if answer.is_none() {
                missing.push(q);
            }
        }
        if self
            .checks
            .iter()
            .flatten()
            .chain(&self.outcome)
            .chain(self.answers.iter().flatten())
            .any(|&v| v > 1)
        {
            return Err(Error::Bit);
        }
        let policy = match (self.mistake_cost, self.hold_cost) {
            (None, None) => None,
            (Some(m), Some(h)) if m > 0 && h > 0 => Some((u64::from(m), u64::from(h))),
            _ => return Err(Error::Costs),
        };
        let mut counts = [0; 2];
        let mut matching = Vec::new();
        for (i, &outcome) in self.outcome.iter().enumerate() {
            if self
                .selected
                .iter()
                .zip(&self.answers)
                .all(|(&q, &a)| a.is_none_or(|observed| self.checks[q][i] == observed))
            {
                matching.push(i);
                counts[outcome as usize] += 1;
            }
        }
        // Never allow the cost rule to turn an incomplete or impossible
        // observation into an action. Counts are still useful for inspection.
        let mut costs = None;
        let (decision, reason) = if self.selected.is_empty() {
            (None, Reason::NoObservations)
        } else if matching.is_empty() {
            (None, Reason::Contradiction)
        } else if !missing.is_empty() {
            (None, Reason::Missing)
        } else if let Some((mistake, review)) = policy {
            // At most 64 * u32::MAX; exact even on a JS client.
            let zero = mistake * counts[1] as u64;
            let one = mistake * counts[0] as u64;
            let hold = review * matching.len() as u64;
            costs = Some(ChoiceDecisionCosts { zero, one, hold });
            if zero < one && zero < hold {
                (Some(0), Reason::Cost)
            } else if one < zero && one < hold {
                (Some(1), Reason::Cost)
            } else if hold < zero.min(one) {
                (None, Reason::Review)
            } else {
                (None, Reason::Tie)
            }
        } else if counts[1] == 0 {
            (Some(0), Reason::Consensus)
        } else if counts[0] == 0 {
            (Some(1), Reason::Consensus)
        } else {
            (None, Reason::Ambiguous)
        };
        Ok(ChoiceDecision {
            contract_version: "spiraltorch.choice_decision.v1",
            decision,
            reason,
            matching,
            missing,
            counts,
            costs,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ChoiceDecisionReason as Reason;

    fn example() -> ChoiceDecisionRequest {
        ChoiceDecisionRequest {
            checks: vec![vec![0, 0, 0, 1], vec![0, 0, 1, 1]],
            outcome: vec![0, 0, 1, 1],
            selected: vec![0],
            answers: vec![Some(0)],
            mistake_cost: None,
            hold_cost: None,
        }
    }

    #[test]
    fn absence_cannot_authorize_and_contradiction_is_visible() {
        let mut spec = example();
        assert_eq!(spec.evaluate().unwrap().reason, Reason::Ambiguous);
        spec.selected = vec![1, 0];
        spec.answers = vec![Some(1), None];
        let result = spec.evaluate().unwrap();
        assert_eq!(result.matching, [2, 3]);
        assert_eq!(result.missing, [0]);
        assert_eq!(result.reason, Reason::Missing);
        assert_eq!(result.decision, None);
        spec.answers[1] = Some(0);
        assert_eq!(spec.evaluate().unwrap().decision, Some(1));
        spec.answers = vec![Some(0), Some(1)];
        assert_eq!(spec.evaluate().unwrap().reason, Reason::Contradiction);
        spec.selected.clear();
        spec.answers.clear();
        assert_eq!(spec.evaluate().unwrap().reason, Reason::NoObservations);
    }

    #[test]
    fn ties_including_review_always_hold() {
        let mut spec = example();
        spec.mistake_cost = Some(3);
        spec.hold_cost = Some(1);
        assert_eq!(spec.evaluate().unwrap().reason, Reason::Tie);
        spec.mistake_cost = Some(4);
        assert_eq!(spec.evaluate().unwrap().reason, Reason::Review);
        spec.mistake_cost = Some(2);
        let allowed = spec.evaluate().unwrap();
        assert_eq!(allowed.decision, Some(0));
        assert_eq!(
            allowed.costs.unwrap(),
            ChoiceDecisionCosts {
                zero: 2,
                one: 4,
                hold: 3
            }
        );
        spec.outcome = vec![0; 64];
        spec.checks = vec![vec![0; 64]];
        spec.mistake_cost = Some(u32::MAX);
        assert_eq!(
            spec.evaluate().unwrap().costs.unwrap().one,
            64 * u64::from(u32::MAX)
        );
    }

    #[test]
    fn invalid_rows_and_policies_cannot_be_ignored() {
        let mut r = example();
        r.checks[1][0] = 2;
        assert_eq!(r.evaluate(), Err(ChoiceDecisionError::Bit));
        r.checks.pop();
        r.selected = vec![0, 0];
        r.answers = vec![None, None];
        assert_eq!(r.evaluate(), Err(ChoiceDecisionError::Selection));
        r.selected.pop();
        assert_eq!(r.evaluate(), Err(ChoiceDecisionError::Length));
        r.answers.pop();
        r.hold_cost = Some(1);
        assert_eq!(r.evaluate(), Err(ChoiceDecisionError::Costs));
    }
}
