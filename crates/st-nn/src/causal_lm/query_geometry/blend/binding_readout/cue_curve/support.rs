// SPDX-License-Identifier: AGPL-3.0-or-later
//! The fit and the read-only support probe share the same eligibility checks.
use super::{feature, CueProjections};
use std::collections::BTreeMap;

pub(super) const MIN_PER_CLASS: usize = 4;

/// Eligibility for an increasing cue curve. The pooled fit only checks
/// direction; the minimum per-class support applies to local fits.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize)]
#[serde(rename_all = "snake_case")]
pub enum QueryCueStatus {
    Eligible,
    NoProjection,
    SparseBoth,
    SparsePositive,
    SparseNegative,
    Flat,
    Inverted,
}

/// Observed rows at one distance from the query. Counts are not unique people.
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize)]
pub struct QueryCueLagSupport {
    pub lag: usize,
    pub positives: usize,
    pub negatives: usize,
    pub status: QueryCueStatus,
}

/// A local fit requires both pooled and local eligibility. Omitted lags
/// were not observed; zero records the rows with no positive projection.
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize)]
pub struct QueryCueSupport {
    pub pooled: QueryCueStatus,
    pub lags: Vec<QueryCueLagSupport>,
}

pub(super) struct CueRows {
    pub(super) points: Vec<(f64, usize)>,
    pub(super) counts: [usize; 2],
    pub(super) status: QueryCueStatus,
}

impl CueRows {
    // All callers have already validated the binary labels and shapes.
    pub(super) fn pooled(scores: &[f32], labels: &[usize]) -> Self {
        Self::prepare(
            None,
            scores
                .iter()
                .zip(labels)
                .map(|(&s, &y)| (feature(s), y))
                .collect(),
        )
    }

    pub(super) fn by_lag(
        projections: &CueProjections,
        labels: &[usize],
    ) -> impl Iterator<Item = (usize, Self)> {
        let mut groups = BTreeMap::<usize, Vec<(f64, usize)>>::new();
        for ((&lag, &score), &label) in projections.lags.iter().zip(&projections.scores).zip(labels)
        {
            groups.entry(lag).or_default().push((feature(score), label));
        }
        groups
            .into_iter()
            .map(|(lag, points)| (lag, Self::prepare(Some(lag), points)))
    }

    fn prepare(lag: Option<usize>, mut points: Vec<(f64, usize)>) -> Self {
        use QueryCueStatus::*;
        points.sort_unstable_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
        let mut counts = [0; 2];
        let mut sum = [0.; 2];
        for &(x, y) in &points {
            counts[y] += 1;
            sum[y] += x;
        }
        let min = if lag.is_some() { MIN_PER_CLASS } else { 1 };
        let status = match (counts[1] < min, counts[0] < min) {
            _ if lag == Some(0) => NoProjection,
            (true, true) => SparseBoth,
            (true, false) => SparsePositive,
            (false, true) => SparseNegative,
            (false, false) => {
                let pos = sum[1] / counts[1] as f64;
                let neg = sum[0] / counts[0] as f64;
                if pos > neg + 1e-11 {
                    Eligible
                } else if neg > pos + 1e-11 {
                    Inverted
                } else {
                    Flat
                }
            }
        };
        Self {
            points,
            counts,
            status,
        }
    }
}

impl QueryCueSupport {
    pub(super) fn analyze(projections: &CueProjections, labels: &[usize]) -> Self {
        let pooled = CueRows::pooled(&projections.scores, labels).status;
        let lags = CueRows::by_lag(projections, labels)
            .map(|(lag, rows)| QueryCueLagSupport {
                lag,
                positives: rows.counts[1],
                negatives: rows.counts[0],
                status: rows.status,
            })
            .collect();
        Self { pooled, lags }
    }
}

#[cfg(test)]
mod tests {
    use super::super::{CueCurve, LagCurves};
    use super::*;

    #[test]
    fn reasons_include_unmatched_and_one_sided_rows_and_predict_both_fits() {
        use QueryCueStatus::*;
        let cases = [
            (0, 0., 0., 4, 4, NoProjection),
            (2, 0.8, 0.3, 0, 8, SparsePositive),
            (3, 0.8, 0.3, 3, 3, SparseBoth),
            (4, 0.8, 0.3, 4, 4, Eligible),
            (5, 0.8, 0.3, 5, 0, SparseNegative),
            (6, 0.2, 0.4, 4, 4, Inverted),
            (7, 0.7, 0.7, 4, 4, Flat),
        ];
        let mut p = CueProjections {
            scores: vec![],
            lags: vec![],
        };
        let mut labels = vec![];
        for (lag, pos, neg, yes, no, _) in cases {
            for (s, n, y) in [(pos, yes, 1), (neg, no, 0)] {
                p.lags.extend(std::iter::repeat_n(lag, n));
                p.scores.extend(std::iter::repeat_n(s, n));
                labels.extend(std::iter::repeat_n(y, n));
            }
        }
        let report = QueryCueSupport::analyze(&p, &labels);
        assert_eq!(report.pooled, Eligible);
        assert_eq!(report.lags.len(), cases.len());
        for (row, (lag, _, _, positives, negatives, status)) in report.lags.iter().zip(cases) {
            assert_eq!(
                row,
                &QueryCueLagSupport {
                    lag,
                    positives,
                    negatives,
                    status
                }
            );
        }
        let pool = CueCurve::fit(&p.scores, &labels).unwrap();
        for anchor in [None, Some(pool)] {
            let curves = LagCurves::fit(&p, &labels, anchor).unwrap();
            assert_eq!(curves.lags().collect::<Vec<_>>(), [4]);
        }
        p.lags.reverse();
        p.scores.reverse();
        labels.reverse();
        assert_eq!(report, QueryCueSupport::analyze(&p, &labels));
    }

    #[test]
    fn local_eligibility_cannot_override_a_reversed_pool() {
        let p = CueProjections {
            scores: [vec![0.55; 4], vec![0.45; 4], vec![0.1; 4], vec![0.9; 4]].concat(),
            lags: [vec![1; 8], vec![2; 8]].concat(),
        };
        let labels = [1, 1, 1, 1, 0, 0, 0, 0].repeat(2);
        let report = QueryCueSupport::analyze(&p, &labels);
        assert_eq!(report.pooled, QueryCueStatus::Inverted);
        assert_eq!(report.lags[0].status, QueryCueStatus::Eligible);
        assert!(CueCurve::fit(&p.scores, &labels).is_err());
    }
}
