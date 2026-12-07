// SPDX-License-Identifier: AGPL-3.0-or-later
use super::{PureResult, RowPartition, TensorError};

/// Raw target and strongest non-target. Rankings break ties by ascending ID;
/// no softmax, sampling, exponentials or vocabulary-sized allocations.
#[derive(Clone, Copy, Debug, PartialEq, serde::Serialize)]
pub struct TargetRivalRank {
    pub target_id: usize,
    pub target_rank: usize,
    pub greedy_id: usize,
    pub strongest_rival_id: usize,
    pub target_logit: f64,
    pub strongest_rival_logit: f64,
    pub target_minus_best_rival: f64,
}

/// One target against every other class in an unmodified f32 logit row.
#[derive(Clone, Copy, Debug, PartialEq, serde::Serialize)]
pub struct TargetClassScore {
    pub vocabulary: usize,
    pub target_id: usize,
    /// One-based; among equal logits, smaller IDs come first.
    pub target_rank: usize,
    pub greedy_id: usize,
    pub strongest_rival_id: usize,
    pub target_logit: f64,
    pub strongest_rival_logit: f64,
    pub target_minus_best_rival: f64,
    /// Unsmoothed, full-vocabulary negative log likelihood, not restricted to two classes.
    pub nll: f64,
}

pub(super) fn rank_visiting_rivals(
    row: &[f32],
    target: usize,
    mut visit: impl FnMut(usize, f32),
) -> usize {
    let gold = row[target];
    let mut rank = 1;
    for (i, &v) in row.iter().enumerate() {
        if i != target {
            rank += usize::from(v > gold || (v == gold && i < target));
            visit(i, v);
        }
    }
    rank
}

impl TargetClassScore {
    /// Allows clients to reject a bad target/shape before copying or computing logits.
    pub fn validate_domain(vocabulary: usize, target_id: usize) -> PureResult<()> {
        if vocabulary < 2 || target_id >= vocabulary {
            return Err(TensorError::InvalidValue {
                label: "target scoring needs at least two classes and an in-vocabulary target",
            });
        }
        Ok(())
    }

    pub fn from_logits(row: &[f32], target_id: usize) -> PureResult<Self> {
        let r = TargetRivalRank::from_logits(row, target_id)?;
        let partition = RowPartition::with_maximum(row, r.greedy_id);
        Ok(Self {
            vocabulary: row.len(),
            target_id,
            target_rank: r.target_rank,
            greedy_id: r.greedy_id,
            strongest_rival_id: r.strongest_rival_id,
            target_logit: r.target_logit,
            strongest_rival_logit: r.strongest_rival_logit,
            target_minus_best_rival: r.target_minus_best_rival,
            nll: (partition.maximum - r.target_logit) + partition.log_partition(),
        })
    }
}

impl TargetRivalRank {
    pub fn from_logits(row: &[f32], target_id: usize) -> PureResult<Self> {
        TargetClassScore::validate_domain(row.len(), target_id)?;
        if let Some(&value) = row.iter().find(|v| !v.is_finite()) {
            return Err(TensorError::NonFiniteValue {
                label: "target score logits",
                value,
            });
        }
        let mut rival = usize::from(target_id == 0);
        let target_rank = rank_visiting_rivals(row, target_id, |i, v| {
            if v > row[rival] {
                rival = i;
            }
        });
        let greedy_id = if target_rank == 1 { target_id } else { rival };
        let target_logit = f64::from(row[target_id]);
        let strongest_rival_logit = f64::from(row[rival]);
        Ok(Self {
            target_id,
            target_rank,
            greedy_id,
            strongest_rival_id: rival,
            target_logit,
            strongest_rival_logit,
            target_minus_best_rival: target_logit - strongest_rival_logit,
        })
    }
}

#[cfg(test)]
mod rival_rank_tests {
    use super::*;

    #[test]
    fn all_targets_obey_id_ties_exclude_the_gold_and_reject_invalid_rows() {
        for row in [&[4., -0., 4., 4.][..], &[0., -0.], &[-f32::MAX, f32::MAX]] {
            let mut order: Vec<usize> = (0..row.len()).collect();
            order.sort_by(|&i, &j| row[j].partial_cmp(&row[i]).unwrap().then(i.cmp(&j)));
            for t in 0..row.len() {
                let r = TargetRivalRank::from_logits(row, t).unwrap();
                let other = *order.iter().find(|&&i| i != t).unwrap();
                assert_eq!(
                    (r.greedy_id, r.strongest_rival_id, r.target_rank),
                    (
                        order[0],
                        other,
                        1 + order.iter().position(|&i| i == t).unwrap()
                    )
                );
                assert_eq!(
                    r.target_minus_best_rival,
                    f64::from(row[t]) - f64::from(row[other])
                );
            }
        }
        for (row, t) in [
            (&[1.][..], 0),
            (&[0., 1.], 2),
            (&[f32::NAN, 0.], 1),
            (&[0., f32::INFINITY], 0),
        ] {
            assert!(TargetRivalRank::from_logits(row, t).is_err());
        }
    }
}
