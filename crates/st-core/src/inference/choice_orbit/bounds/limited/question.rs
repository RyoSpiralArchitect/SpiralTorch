// SPDX-License-Identifier: AGPL-3.0-or-later

//! One exact follow-up question, not a design score over sampled tables.

use super::{inventory_total, CellBounds, ChoiceCellLimit, ChoiceLimitError};
use crate::inference::choice_orbit::MAX_ORBIT_SIZE;
use serde::{Deserialize, Serialize};
use thiserror::Error;

#[derive(Debug, Error, PartialEq, Eq)]
pub enum ChoiceEventQuestionError {
    #[error(transparent)]
    Limits(#[from] ChoiceLimitError),
    #[error("threshold must be between 1 and the total inventory")]
    Threshold,
    #[error("give 1..=64 distinct cell questions")]
    Size,
    #[error("question {0} needs a new in-range (row, column, at_least) with at_least > 0")]
    Question(usize),
}

/// Ask whether the number of pairs at (row, column) reaches at_least.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct ChoiceCellQuestion {
    pub row: usize,
    pub column: usize,
    pub at_least: u32,
}

impl<'de> Deserialize<'de> for ChoiceCellQuestion {
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        #[derive(Deserialize)]
        #[serde(deny_unknown_fields)]
        struct Fields {
            row: usize,
            column: usize,
            at_least: u32,
        }
        let Fields {
            row,
            column,
            at_least,
        } = super::named_fields(d, "a named row, column and at_least count")?;
        Ok(Self {
            row,
            column,
            at_least,
        })
    }
}

#[derive(Debug)]
pub struct ChoiceEventQuestionRequest {
    pub left: Vec<u32>,
    pub right: Vec<u32>,
    pub event: Vec<Vec<bool>>,
    pub limits: Vec<ChoiceCellLimit>,
    /// The decision is whether at least this many pairs are event cells.
    pub threshold: u64,
    pub questions: Vec<ChoiceCellQuestion>,
}

impl<'de> Deserialize<'de> for ChoiceEventQuestionRequest {
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        #[derive(Deserialize)]
        #[serde(deny_unknown_fields)]
        struct Fields {
            left: Vec<u32>,
            right: Vec<u32>,
            event: Vec<Vec<bool>>,
            #[serde(default)]
            limits: Vec<ChoiceCellLimit>,
            threshold: u64,
            questions: Vec<ChoiceCellQuestion>,
        }
        let Fields {
            left,
            right,
            event,
            limits,
            threshold,
            questions,
        } = super::named_fields(d, "an event question request with named fields")?;
        Ok(Self {
            left,
            right,
            event,
            limits,
            threshold,
            questions,
        })
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct ChoiceEventRange {
    pub minimum: u64,
    pub maximum: u64,
    /// None means feasible but ambiguous. Never interpret it as false.
    pub decision: Option<bool>,
}

#[derive(Debug, Serialize)]
pub struct ChoiceEventSplit {
    /// None means this answer contradicts the supplied inventories or limits.
    pub no: Option<ChoiceEventRange>,
    pub yes: Option<ChoiceEventRange>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum ChoiceEventQuestionReason {
    Infeasible,
    AlreadyDecided,
    Ask,
    NoResolvingQuestion,
}

#[derive(Debug, Serialize)]
pub struct ChoiceEventQuestion {
    pub contract_version: &'static str,
    pub semantic_owner: &'static str,
    pub threshold: u64,
    pub before: Option<ChoiceEventRange>,
    /// Parallel to questions, even if the answer is known in advance.
    pub branches: Vec<ChoiceEventSplit>,
    /// All resolving indices in input order. No probability assumptions.
    pub resolving: Vec<usize>,
    /// First resolving index, if any. This is not an observed answer.
    pub selected: Option<usize>,
    pub reason: ChoiceEventQuestionReason,
}

impl ChoiceEventQuestionRequest {
    fn range(&self, cells: CellBounds) -> Option<ChoiceEventRange> {
        let (lo, hi) = cells.solve(&self.left, &self.right, &self.event).ok()?;
        let decision = if lo.count >= self.threshold {
            Some(true)
        } else if hi.count < self.threshold {
            Some(false)
        } else {
            None
        };
        Some(ChoiceEventRange {
            minimum: lo.count,
            maximum: hi.count,
            decision,
        })
    }

    pub fn evaluate(&self) -> Result<ChoiceEventQuestion, ChoiceEventQuestionError> {
        use ChoiceEventQuestionError as Error;
        use ChoiceEventQuestionReason as Reason;

        let total = inventory_total(&self.left, &self.right, &self.event)
            .map_err(ChoiceLimitError::from)?;
        let (n, m) = (self.left.len(), self.right.len());
        let cells = CellBounds::new(n, m, &self.limits)?;
        if !(1..=total).contains(&self.threshold) {
            return Err(Error::Threshold);
        }
        if !(1..=MAX_ORBIT_SIZE).contains(&self.questions.len()) {
            return Err(Error::Size);
        }
        for (k, q) in self.questions.iter().enumerate() {
            if q.row >= n || q.column >= m || q.at_least == 0 || self.questions[..k].contains(q) {
                return Err(Error::Question(k));
            }
        }

        let before = self.range(cells.clone());
        let mut branches = Vec::with_capacity(self.questions.len());
        let mut resolving = Vec::new();
        for (k, q) in self.questions.iter().enumerate() {
            let (i, j, cut) = (q.row, q.column, q.at_least);
            // Intersect, never replace, the original interval. Empty
            // intersections are impossible answers, not zero-count data.
            let lo = cells.lower[i][j];
            let hi = cells.upper[i][j];
            let (no, yes) = if before.is_none() {
                (None, None)
            } else if cut <= lo {
                (None, before.clone())
            } else if cut > hi {
                (before.clone(), None)
            } else {
                let mut below = cells.clone();
                below.upper[i][j] = cut - 1;
                let mut above = cells.clone();
                above.lower[i][j] = cut;
                (self.range(below), self.range(above))
            };
            if let (Some(a), Some(b)) = (
                no.as_ref().and_then(|r| r.decision),
                yes.as_ref().and_then(|r| r.decision),
            ) {
                if a != b {
                    resolving.push(k);
                }
            }
            branches.push(ChoiceEventSplit { no, yes });
        }
        let selected = resolving.first().copied();
        let reason = match &before {
            None => Reason::Infeasible,
            Some(r) if r.decision.is_some() => Reason::AlreadyDecided,
            Some(_) if selected.is_some() => Reason::Ask,
            _ => Reason::NoResolvingQuestion,
        };
        Ok(ChoiceEventQuestion {
            contract_version: "spiraltorch.choice_event_question.v1",
            semantic_owner: "st-core::inference::choice_orbit",
            threshold: self.threshold,
            before,
            branches,
            resolving,
            selected,
            reason,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn named_request_is_required_even_for_direct_rust_readers() {
        let positional =
            r#"[[1,1],[1,1],[[true,false],[false,true]],[],1,[{"row":0,"column":0,"at_least":1}]]"#;
        assert!(serde_json::from_str::<ChoiceEventQuestionRequest>(positional).is_err());
        let named = r#"{"left":[1,1],"right":[1,1],"event":[[true,false],[false,true]],
                         "threshold":1,"questions":[{"row":0,"column":0,"at_least":1}]}"#;
        let decode = |s: &str| serde_json::from_str::<ChoiceEventQuestionRequest>(s);
        assert_eq!(decode(named).unwrap().evaluate().unwrap().selected, Some(0));
        for bad in [
            named.replace(r#""threshold":1"#, r#""threshold":1,"threshold":2"#),
            named.replace(r#""row":0"#, r#""row":0,"row":1"#),
            named.replace(r#""questions""#, r#""chosen":0,"questions""#),
            named.replace(r#"{"row":0,"column":0,"at_least":1}"#, "[0,0,1]"),
        ] {
            assert!(decode(&bad).is_err());
        }
    }

    fn spec() -> ChoiceEventQuestionRequest {
        ChoiceEventQuestionRequest {
            left: vec![3, 2, 2],
            right: vec![2, 3, 2],
            event: (0..3).map(|i| (0..3).map(|j| i != j).collect()).collect(),
            limits: vec![
                ChoiceCellLimit {
                    row: 0,
                    column: 2,
                    lower: None,
                    upper: Some(0),
                },
                ChoiceCellLimit {
                    row: 1,
                    column: 2,
                    lower: Some(1),
                    upper: None,
                },
            ],
            threshold: 5,
            questions: (0..3)
                .map(|i| ChoiceCellQuestion {
                    row: i,
                    column: i,
                    at_least: 1,
                })
                .collect(),
        }
    }

    #[test]
    fn either_answer_must_settle_the_original_decision() {
        let report = spec().evaluate().unwrap();
        assert_eq!(report.reason, ChoiceEventQuestionReason::Ask);
        assert_eq!(report.resolving, [1]);
        assert_eq!(report.selected, Some(1));
        assert_eq!(
            report.before,
            Some(ChoiceEventRange {
                minimum: 3,
                maximum: 7,
                decision: None
            })
        );
        assert_eq!(
            report.branches[1].no,
            Some(ChoiceEventRange {
                minimum: 5,
                maximum: 7,
                decision: Some(true),
            })
        );
        assert_eq!(
            report.branches[1].yes,
            Some(ChoiceEventRange {
                minimum: 3,
                maximum: 4,
                decision: Some(false),
            })
        );
        assert_eq!(report.branches[0].yes.as_ref().unwrap().decision, None);
    }

    #[test]
    fn direct_bounds_and_indirect_contradictions_are_not_vacuous_proofs() {
        let mut r = spec();
        r.questions = vec![
            ChoiceCellQuestion {
                row: 1,
                column: 2,
                at_least: 1,
            },
            ChoiceCellQuestion {
                row: 0,
                column: 2,
                at_least: 1,
            },
            ChoiceCellQuestion {
                row: 1,
                column: 1,
                at_least: 2,
            },
        ];
        let report = r.evaluate().unwrap();
        assert_eq!(
            report.reason,
            ChoiceEventQuestionReason::NoResolvingQuestion
        );
        assert!(report.selected.is_none());
        assert_eq!(report.branches[0].no, None);
        assert_eq!(report.branches[1].yes, None);
        assert_eq!(report.branches[2].yes, None);
        r.threshold = 3;
        let report = r.evaluate().unwrap();
        assert_eq!(report.reason, ChoiceEventQuestionReason::AlreadyDecided);
        assert!(report.selected.is_none());
        r.limits[1].lower = Some(3);
        let report = r.evaluate().unwrap();
        assert_eq!(report.reason, ChoiceEventQuestionReason::Infeasible);
        assert_eq!(report.before, None);
        assert!(report
            .branches
            .iter()
            .all(|b| b.no.is_none() && b.yes.is_none()));
        r.questions[0].at_least = 0;
        assert_eq!(
            r.evaluate().unwrap_err(),
            ChoiceEventQuestionError::Question(0)
        );
    }

    #[test]
    fn multiple_cuts_on_one_cell_and_counts_above_u32() {
        let high = u32::MAX;
        let r = ChoiceEventQuestionRequest {
            left: vec![high, high],
            right: vec![high, high],
            event: vec![vec![true, false], vec![false, true]],
            limits: vec![],
            threshold: 2 * u64::from(high),
            questions: vec![
                ChoiceCellQuestion {
                    row: 0,
                    column: 0,
                    at_least: 1,
                },
                ChoiceCellQuestion {
                    row: 0,
                    column: 0,
                    at_least: high,
                },
                ChoiceCellQuestion {
                    row: 0,
                    column: 1,
                    at_least: 1,
                },
            ],
        };
        let report = r.evaluate().unwrap();
        assert_eq!(report.before.unwrap().maximum, r.threshold);
        assert_eq!(report.resolving, [1, 2]);
        assert_eq!(report.selected, Some(1));
        assert_eq!(
            report.branches[1].no.as_ref().unwrap().maximum,
            r.threshold - 2
        );
    }
}
