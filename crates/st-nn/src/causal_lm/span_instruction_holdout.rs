//! Cross-fit on cached teacher costs: a physical record and its two commands are indivisible.
use super::{
    optimum, AnswerCost, CollectedPair, InstructionObjective, NativeCausalLmInstructionPairFit,
    Observation,
};
use crate::causal_lm::span_response_route::{margin, CausalLmInstructionMargin};
use crate::causal_lm::CausalLmResult;
use serde::Serialize;
use std::collections::BTreeMap;
use std::fmt::Write;

#[derive(Debug, Serialize)]
pub struct CausalLmInstructionHeldCost {
    /// In the same endpoint order as add_pair, not sorted by the selected branch.
    pub allow_source: [bool; 2],
    pub costs: [f64; 2],
}

#[derive(Debug, Serialize)]
pub struct CausalLmInstructionFold {
    /// Fingerprint of the physical prefix, both ordered commands and their shared tail, not their answers.
    pub pair_id: String,
    /// Zero-based index among successful pair additions; independent of hash ordering.
    pub collection_index: usize,
    pub stable_ticks: i16,
    /// This interval was constructed without either command from this pair.
    pub training_margin: CausalLmInstructionMargin,
    pub parent: CausalLmInstructionHeldCost,
    pub nearest: CausalLmInstructionHeldCost,
    pub stable: CausalLmInstructionHeldCost,
}

#[derive(Debug, Serialize)]
pub struct CausalLmInstructionPairHoldout {
    pub schema: &'static str,
    pub objective: InstructionObjective,
    pub loss_kind: &'static str,
    pub max_ticks: i16,
    pub training_pairs_per_fold: usize,
    pub folds: Vec<CausalLmInstructionFold>,
    pub parent_mean_cost: f64,
    pub nearest_mean_cost: f64,
    pub stable_mean_cost: f64,
}

fn held(
    pair: &[Observation; 2],
    ticks: i16,
    objective: InstructionObjective,
) -> CausalLmInstructionHeldCost {
    let allow_source = pair.each_ref().map(|x| x.open(ticks));
    let costs = std::array::from_fn(|i| {
        if allow_source[i] {
            pair[i].source
        } else {
            pair[i].closed_cost(objective)
        }
    });
    CausalLmInstructionHeldCost {
        allow_source,
        costs,
    }
}

pub(super) fn omitted_optimum(
    cases: &BTreeMap<[u8; 32], CollectedPair>,
    key: &[u8; 32],
    limit: i16,
    objective: InstructionObjective,
) -> super::Optimum {
    let rows = cases
        .iter()
        .filter(|(k, _)| *k != key)
        .flat_map(|(_, p)| &p.rows);
    optimum(rows, cases.len() - 1, limit, objective)
}

fn cross_fit(
    cases: &BTreeMap<[u8; 32], CollectedPair>,
    limit: i16,
    objective: InstructionObjective,
    request: usize,
    choice: bool,
) -> CausalLmResult<CausalLmInstructionPairHoldout> {
    if cases.len() < 2 {
        return Err("pair holdout needs at least two complete physical pairs".into());
    }
    if request > limit as usize {
        return Err("holdout radius exceeds the fitted tick budget".into());
    }
    let train = cases.len() - 1;
    let mut totals = [
        AnswerCost::default(),
        AnswerCost::default(),
        AnswerCost::default(),
    ];
    let mut folds = Vec::with_capacity(cases.len());
    for (key, record) in cases {
        let pair = &record.rows;
        // Exclude the pair before discovering thresholds, not just before adding losses.
        let opt = omitted_optimum(cases, key, limit, objective);
        let (ticks, certificate) = margin::select(&opt.trial, opt.winner, limit, request as u16);
        let parent = held(pair, 0, objective);
        let nearest = held(pair, opt.winner, objective);
        let stable = held(pair, ticks, objective);
        for (sum, point) in totals.iter_mut().zip([&parent, &nearest, &stable]) {
            for (row, open) in pair.iter().zip(point.allow_source) {
                row.accumulate(sum, open, objective);
            }
        }
        let mut pair_id = String::with_capacity(71);
        pair_id.push_str("sha256:");
        for b in key {
            write!(&mut pair_id, "{b:02x}").expect("write to string");
        }
        folds.push(CausalLmInstructionFold {
            pair_id,
            collection_index: record.index,
            stable_ticks: ticks,
            training_margin: certificate,
            parent,
            nearest,
            stable,
        });
    }
    let [parent_mean_cost, nearest_mean_cost, stable_mean_cost] =
        totals.map(|s| s.answer_mean(2 * cases.len()));
    Ok(CausalLmInstructionPairHoldout {
        schema: "spiraltorch.instruction_pair_holdout.v2",
        objective,
        loss_kind: super::loss_kind(choice),
        max_ticks: limit,
        training_pairs_per_fold: train,
        folds,
        parent_mean_cost,
        nearest_mean_cost,
        stable_mean_cost,
    })
}

impl NativeCausalLmInstructionPairFit {
    /// Leave each complete record out once; learn only on the remaining pairs.
    /// No new teacher forcing, deployment artifact, or choice of radius from held costs.
    pub fn pair_holdout(
        &self,
        objective: InstructionObjective,
        radius_ticks: usize,
    ) -> CausalLmResult<CausalLmInstructionPairHoldout> {
        cross_fit(
            &self.cases,
            self.limit,
            objective,
            radius_ticks,
            self.concordant_choices.is_some(),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cases() -> BTreeMap<[u8; 32], CollectedPair> {
        [0., 3., 7., 9., 3.]
            .into_iter()
            .enumerate()
            .map(|(i, b)| {
                let a = if i == 4 { 0. } else { 1. };
                (
                    [i as u8; 32],
                    CollectedPair {
                        index: 4 - i,
                        lengths: [1, 1],
                        eligible: a != 0.,
                        concordant: None,
                        rows: [
                            Observation {
                                precise: None,
                                score: -b / 1024.,
                                cut: 0.,
                                alignment: a,
                                source: 1.,
                                ordinary: 0.,
                                response: 4.,
                            },
                            Observation {
                                precise: None,
                                score: (b + 1.) / 1024.,
                                cut: 0.,
                                alignment: -a,
                                source: 3.,
                                ordinary: 6.,
                                response: 0.,
                            },
                        ],
                    },
                )
            })
            .collect()
    }

    #[test]
    fn fold_ticks_and_losses_match_exhaustive_refits_without_either_endpoint() {
        let all = cases();
        for obj in [
            InstructionObjective::Response,
            InstructionObjective::Ordinary,
        ] {
            for (cap, radius) in [(0, 0), (12, 0), (12, 2), (12, 12)] {
                let report = cross_fit(&all, cap, obj, radius, false).unwrap();
                let mut sums = [0.; 3];
                for ((key, held), fold) in all.iter().zip(&report.folds) {
                    assert_eq!(fold.collection_index, held.index);
                    let held = &held.rows;
                    let train: Vec<_> = all
                        .iter()
                        .filter(|(k, _)| *k != key)
                        .flat_map(|(_, p)| &p.rows)
                        .collect();
                    let open = |o: &Observation, t: i16| {
                        o.score + (f64::from(t) / 1024.) * o.alignment > o.cut
                    };
                    let pattern = |t| train.iter().map(|x| open(x, t)).collect::<Vec<_>>();
                    let cost = |o: &Observation, t| {
                        if open(o, t) {
                            o.source
                        } else {
                            o.closed_cost(obj)
                        }
                    };
                    let risk = |t| train.iter().map(|x| cost(x, t)).sum::<f64>();
                    let nearest = (-cap..=cap)
                        .min_by(|a, b| {
                            risk(*a)
                                .total_cmp(&risk(*b))
                                .then_with(|| (a.unsigned_abs(), a).cmp(&(b.unsigned_abs(), b)))
                        })
                        .unwrap();
                    let points: Vec<_> = (-cap..=cap)
                        .filter(|t| pattern(*t) == pattern(nearest))
                        .collect();
                    let (lo, hi) = (points[0], *points.last().unwrap());
                    let distance = |t: i16| (t - lo).min(hi - t) as usize;
                    let stable = if nearest == 0 {
                        0
                    } else {
                        *points
                            .iter()
                            .min_by_key(|&&t| {
                                (radius.saturating_sub(distance(t)), t.unsigned_abs(), t)
                            })
                            .unwrap()
                    };
                    assert_eq!(
                        (
                            fold.training_margin.nearest_ticks,
                            fold.stable_ticks,
                            fold.training_margin.decision_interval,
                            usize::from(fold.training_margin.certified_radius_ticks)
                        ),
                        (nearest, stable, [lo, hi], distance(stable))
                    );
                    for (i, (t, v)) in [
                        (0, &fold.parent),
                        (nearest, &fold.nearest),
                        (stable, &fold.stable),
                    ]
                    .into_iter()
                    .enumerate()
                    {
                        assert_eq!(v.allow_source, held.each_ref().map(|o| open(o, t)));
                        assert_eq!(v.costs, held.each_ref().map(|o| cost(o, t)));
                        sums[i] += v.costs.iter().sum::<f64>();
                    }
                }
                assert_eq!(
                    [
                        report.parent_mean_cost,
                        report.nearest_mean_cost,
                        report.stable_mean_cost
                    ],
                    sums.map(|s| s / (2 * all.len()) as f64)
                );
            }
        }
        let report = cross_fit(&all, 12, InstructionObjective::Response, 2, false).unwrap();
        let restrictive = &report.folds[3];
        assert_eq!(
            (
                restrictive.training_margin.nearest_ticks,
                restrictive.stable_ticks
            ),
            (8, 10)
        );
        assert_eq!(
            (
                restrictive.nearest.allow_source,
                restrictive.stable.allow_source
            ),
            ([false, true], [true, false])
        );
        assert!(report.stable_mean_cost < report.nearest_mean_cost);
    }

    #[test]
    fn changing_held_thresholds_and_losses_cannot_change_its_own_fit() {
        let mut all = cases();
        let original = cross_fit(&all, 12, InstructionObjective::Response, 2, false).unwrap();
        for o in &mut all.get_mut(&[3; 32]).unwrap().rows {
            o.score = 1e20;
            o.cut = -3.;
            o.alignment = 0.;
            o.source = 75.;
            o.response = 0.;
        }
        let changed = cross_fit(&all, 12, InstructionObjective::Response, 2, false).unwrap();
        let (a, b) = (&original.folds[3], &changed.folds[3]);
        assert_eq!(
            (
                a.stable_ticks,
                a.training_margin.decision_interval,
                a.training_margin.nearest_ticks
            ),
            (
                b.stable_ticks,
                b.training_margin.decision_interval,
                b.training_margin.nearest_ticks
            )
        );
        assert_ne!(a.nearest.costs, b.nearest.costs);
        assert!(cross_fit(&all, 12, InstructionObjective::Response, 13, false).is_err());
        all.retain(|key, _| *key == [0; 32]);
        assert!(cross_fit(&all, 12, InstructionObjective::Response, 0, false).is_err());
        all.clear();
        assert!(cross_fit(&all, 12, InstructionObjective::Response, 0, false).is_err());
    }
}
