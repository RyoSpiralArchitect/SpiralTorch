// SPDX-License-Identifier: AGPL-3.0-or-later
//! Factor full-vocabulary target CE by membership in two observed token IDs.
use super::{PureResult, RowPartition, TargetClassScore, Tensor, TensorError};

mod outside;
pub use outside::{
    BoundOutsidePool, BoundOutsideRival, BoundOutsideRow, BoundOutsideScore, BoundOutsideSelection,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BoundPairComponent {
    Membership,
    Conditional,
}

#[derive(Clone, Copy, Debug, PartialEq, serde::Serialize)]
pub struct BoundPairScore {
    pub bound_ids: [usize; 2],
    pub target_in_pair: bool,
    /// Negative log probability of the side containing the target.
    pub membership_nll: f64,
    /// Negative log probability of the target conditional on that side.
    pub conditional_nll: f64,
}

/// One vocabulary-row ascent seed. Indexed entries are in increasing original
/// token-ID order; omitted classes have a positive-zero coefficient.
pub enum LogpRowSeed {
    Dense(Tensor),
    Indexed(Vec<(usize, f32)>),
}

impl LogpRowSeed {
    pub fn is_zero(&self) -> bool {
        match self {
            Self::Dense(t) => t.data().iter().all(|&x| x == 0.),
            Self::Indexed(entries) => entries.iter().all(|&(_, x)| x == 0.),
        }
    }
}

impl BoundPairComponent {
    pub fn nll(self, score: BoundPairScore) -> f64 {
        match self {
            Self::Membership => score.membership_nll,
            Self::Conditional => score.conditional_nll,
        }
    }

    /// Optionally overwrite one row with the selected log-probability ascent seed.
    /// Repeated bound IDs represent one class, never two copies of its mass.
    pub fn logp_row(
        self,
        row: &[f32],
        target: usize,
        ids: [usize; 2],
        seed: Option<&mut [f32]>,
    ) -> PureResult<BoundPairScore> {
        let p = PairPartition::new(row, target, ids, seed.as_ref().map(|s| s.len()))?;
        if let Some(seed) = seed {
            p.fill(self, row, seed);
        }
        Ok(p.score)
    }

    /// Return the same score and signed coefficients as `logp_row`. Only
    /// conditional learning *inside* the observed pair has bounded support;
    /// conditional learning outside it differentiates the whole complement.
    pub fn logp_row_gradient(
        self,
        row: &[f32],
        target: usize,
        ids: [usize; 2],
    ) -> PureResult<(BoundPairScore, LogpRowSeed)> {
        let prepared = BoundPairLogpRow::new(row, target, ids)?;
        Ok((prepared.score(), prepared.seed(self)?))
    }
}

/// One validated vocabulary row, partitioned by its observed pair. Different
/// training objectives may consume one seed at a time without rescanning the
/// partition or materializing both dense gradients simultaneously.
pub struct BoundPairLogpRow<'a> {
    row: &'a [f32],
    partition: PairPartition,
}

impl<'a> BoundPairLogpRow<'a> {
    pub fn new(row: &'a [f32], target: usize, ids: [usize; 2]) -> PureResult<Self> {
        Ok(Self {
            row,
            partition: PairPartition::new(row, target, ids, None)?,
        })
    }

    pub fn score(&self) -> BoundPairScore {
        self.partition.score
    }

    pub fn seed(&self, component: BoundPairComponent) -> PureResult<LogpRowSeed> {
        let p = &self.partition;
        let row = self.row;
        if component == BoundPairComponent::Conditional && p.score.target_in_pair {
            let mut ids = p.score.bound_ids;
            ids.sort_unstable();
            let mut entries = Vec::with_capacity(2);
            let [lo, hi] = ids;
            entries.push((lo, p.coefficient(component, lo, row[lo], true)));
            if hi != lo {
                entries.push((hi, p.coefficient(component, hi, row[hi], true)));
            }
            Ok(LogpRowSeed::Indexed(entries))
        } else {
            let mut g = Tensor::zeros(1, row.len())?;
            p.fill(component, row, g.data_mut());
            Ok(LogpRowSeed::Dense(g))
        }
    }
}

struct PairPartition {
    target: usize,
    correct: RowPartition,
    wrong: RowPartition,
    wrong_p: f64,
    score: BoundPairScore,
}

// A row minus at most two known columns is three ordered contiguous ranges.
// Keep the column order: reassociating tail sums changes rounded scores.
fn outside_ranges([a, b]: [usize; 2], width: usize) -> [std::ops::Range<usize>; 3] {
    let (lo, hi) = (a.min(b), a.max(b));
    [0..lo, lo + 1..hi.max(lo + 1), hi + 1..width]
}

impl PairPartition {
    fn new(
        row: &[f32],
        target: usize,
        ids: [usize; 2],
        seed_len: Option<usize>,
    ) -> PureResult<Self> {
        TargetClassScore::validate_domain(row.len(), target)?;
        if ids.iter().any(|&i| i >= row.len()) || seed_len.is_some_and(|n| n != row.len()) {
            return Err(TensorError::InvalidValue {
                label: "bound pair needs in-range IDs and a matching output row",
            });
        }
        if let Some(&z) = row.iter().find(|z| !z.is_finite()) {
            return Err(TensorError::NonFiniteValue {
                label: "bound pair logits",
                value: z,
            });
        }
        let (lo, hi) = (ids[0].min(ids[1]), ids[0].max(ids[1]));
        let (winner, other) = if row[hi] > row[lo] {
            (hi, lo)
        } else {
            (lo, hi)
        };
        let maximum = f64::from(row[winner]);
        let inside = RowPartition {
            maximum,
            maximum_index: winner,
            tail: if lo == hi {
                0.
            } else {
                (f64::from(row[other]) - maximum).exp()
            },
        };
        let mut outside = RowPartition {
            maximum: f64::NEG_INFINITY,
            maximum_index: usize::MAX,
            tail: 0.,
        };
        let spans = outside_ranges(ids, row.len());
        for span in &spans {
            for (i, &z) in row[span.clone()].iter().enumerate() {
                if f64::from(z) > outside.maximum {
                    outside.maximum = f64::from(z);
                    outside.maximum_index = span.start + i;
                }
            }
        }
        let mut accumulate = |part: &[f32]| {
            for &z in part {
                outside.tail += (f64::from(z) - outside.maximum).exp();
            }
        };
        for span in spans {
            let skip = outside.maximum_index;
            if span.contains(&skip) {
                accumulate(&row[span.start..skip]);
                accumulate(&row[skip + 1..span.end]);
            } else {
                accumulate(&row[span]);
            }
        }
        let member = ids.contains(&target);
        let (correct, wrong) = if member {
            (inside, outside)
        } else {
            (outside, inside)
        };
        let (membership_nll, wrong_p) = if wrong.maximum_index == usize::MAX {
            (0., 0.)
        } else {
            let odds = (wrong.maximum - correct.maximum)
                + (wrong.log_partition() - correct.log_partition());
            let e = (-odds.abs()).exp();
            (
                odds.max(0.) + e.ln_1p(),
                if odds >= 0. {
                    1. / (1. + e)
                } else {
                    e / (1. + e)
                },
            )
        };
        let score = BoundPairScore {
            bound_ids: ids,
            target_in_pair: member,
            membership_nll,
            conditional_nll: (correct.maximum - f64::from(row[target])) + correct.log_partition(),
        };
        Ok(Self {
            score,
            target,
            correct,
            wrong,
            wrong_p,
        })
    }

    fn coefficient(
        &self,
        component: BoundPairComponent,
        id: usize,
        z: f32,
        same_side: bool,
    ) -> f32 {
        (match component {
            BoundPairComponent::Membership if same_side => {
                self.wrong_p * self.correct.probability(z)
            }
            BoundPairComponent::Membership => -self.wrong_p * self.wrong.probability(z),
            BoundPairComponent::Conditional if !same_side => 0.,
            BoundPairComponent::Conditional if id != self.target => -self.correct.probability(z),
            BoundPairComponent::Conditional if id == self.correct.maximum_index => {
                self.correct.tail_probability()
            }
            BoundPairComponent::Conditional => 1. - self.correct.probability(z),
        }) as f32
    }

    fn fill(&self, component: BoundPairComponent, row: &[f32], seed: &mut [f32]) {
        let ids = self.score.bound_ids;
        let member = self.score.target_in_pair;
        for span in outside_ranges(ids, row.len()) {
            let start = span.start;
            for (offset, (&z, g)) in row[span.clone()].iter().zip(&mut seed[span]).enumerate() {
                *g = self.coefficient(component, start + offset, z, !member);
            }
        }
        for (j, id) in ids.into_iter().enumerate() {
            if j == 0 || id != ids[0] {
                seed[id] = self.coefficient(component, id, row[id], member);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn contiguous_complement_keeps_scalar_maximum_ties_and_tail_order() {
        let bits = |p: &RowPartition| (p.maximum_index, p.maximum.to_bits(), p.tail.to_bits());
        let mut random = 17u32;
        for n in [2, 3, 5, 17, 193] {
            let row: Vec<f32> = (0..n)
                .map(|i| {
                    random = random.wrapping_mul(1664525).wrapping_add(1013904223);
                    match i % 7 {
                        0 | 1 => 5.,
                        2 => -0.,
                        3 => 0.,
                        _ => (random as i32 % 2048) as f32 / 64.,
                    }
                })
                .collect();
            for a in 0..n {
                for b in [0, a, (a + 1) % n, n - 1] {
                    let ids = [a, b];
                    let mut reference = [(); 2].map(|_| RowPartition {
                        maximum_index: usize::MAX,
                        maximum: f64::NEG_INFINITY,
                        tail: 0.,
                    });
                    for (i, &z) in row.iter().enumerate() {
                        let side = &mut reference[usize::from(ids.contains(&i))];
                        if f64::from(z) > side.maximum {
                            side.maximum = f64::from(z);
                            side.maximum_index = i;
                        }
                    }
                    for (i, &z) in row.iter().enumerate() {
                        let side = &mut reference[usize::from(ids.contains(&i))];
                        if i != side.maximum_index {
                            side.tail += (f64::from(z) - side.maximum).exp();
                        }
                    }
                    for target in [a, (a + 1) % n] {
                        let p = PairPartition::new(&row, target, ids, None).unwrap();
                        let side = usize::from(ids.contains(&target));
                        assert_eq!(bits(&p.correct), bits(&reference[side]));
                        assert_eq!(bits(&p.wrong), bits(&reference[1 - side]));
                    }
                }
            }
        }
    }
    #[test]
    fn reconstructs_full_loss_and_seed_for_both_sides_and_degenerate_sets() {
        for (row, ids) in [
            (vec![0., 2., -1., 2.], [3, 1]),
            (vec![3., -1., 2.], [0, 0]),
            (vec![0., 0.], [1, 0]),
        ] {
            for t in 0..row.len() {
                let mut a = vec![f32::NAN; row.len()];
                let mut b = a.clone();
                let s = BoundPairComponent::Membership
                    .logp_row(&row, t, ids, Some(&mut a))
                    .unwrap();
                assert_eq!(
                    s,
                    BoundPairComponent::Conditional
                        .logp_row(&row, t, ids, Some(&mut b))
                        .unwrap()
                );
                let full = TargetClassScore::from_logits(&row, t).unwrap().nll;
                assert!((s.membership_nll + s.conditional_nll - full).abs() < 1e-12);
                for (factor, seed) in [
                    (BoundPairComponent::Membership, &a),
                    (BoundPairComponent::Conditional, &b),
                ] {
                    for (i, &g) in seed.iter().enumerate() {
                        let score = |change| {
                            let mut test = row.clone();
                            test[i] += change;
                            factor.nll(factor.logp_row(&test, t, ids, None).unwrap())
                        };
                        let d = (score(-1. / 1024.) - score(1. / 1024.)) * 512.;
                        assert!((f64::from(g) - d).abs() < 3e-7);
                        let p = RowPartition::new(&row).probability(row[i]);
                        assert!(
                            (f64::from(a[i]) + f64::from(b[i]) + p - f64::from(u8::from(i == t)))
                                .abs()
                                < 1e-7
                        );
                    }
                }
            }
        }
    }
    #[test]
    fn selected_support_matches_dense_coefficients_including_saturation_and_repeated_ids() {
        for row in [
            [0., 0., 0., 0., 0.],
            [1., -75., -120., 4., 1.],
            [1000., -20., 910., 1000., 0.],
        ] {
            for ids in [[3, 1], [1, 3], [2, 2], [4, 0]] {
                for target in 0..row.len() {
                    for c in [
                        BoundPairComponent::Conditional,
                        BoundPairComponent::Membership,
                    ] {
                        let mut dense = [f32::NAN; 5];
                        let expected = c.logp_row(&row, target, ids, Some(&mut dense)).unwrap();
                        let (score, seed) = c.logp_row_gradient(&row, target, ids).unwrap();
                        assert_eq!(score, expected);
                        assert_eq!(seed.is_zero(), dense.iter().all(|x| *x == 0.));
                        let indexed = c == BoundPairComponent::Conditional && ids.contains(&target);
                        let actual = match seed {
                            LogpRowSeed::Dense(t) => {
                                assert!(!indexed);
                                t.data().to_vec()
                            }
                            LogpRowSeed::Indexed(entries) => {
                                assert!(indexed && entries.windows(2).all(|v| v[0].0 < v[1].0));
                                assert_eq!(entries.len(), if ids[0] == ids[1] { 1 } else { 2 });
                                let mut a = vec![0.; 5];
                                for (i, v) in entries {
                                    assert!(ids.contains(&i));
                                    a[i] = v;
                                }
                                a
                            }
                        };
                        assert_eq!(
                            actual.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                            dense.map(f32::to_bits)
                        );
                    }
                }
            }
        }
        let c = BoundPairComponent::Conditional;
        assert!(c.logp_row_gradient(&[1., 1., f32::NAN], 0, [0, 1]).is_err());
        assert!(c.logp_row_gradient(&[0., 0.], 3, [0, 1]).is_err());
        assert!(c.logp_row_gradient(&[0., 0.], 0, [2, 1]).is_err());
    }

    #[test]
    fn preserves_tiny_tails_and_rejects_bad_rows_before_writing() {
        for (ids, f) in [
            ([0, 0], BoundPairComponent::Membership),
            ([0, 1], BoundPairComponent::Conditional),
        ] {
            let mut g = [0.; 3];
            let s = f
                .logp_row(&[1000., 910., 905.], 0, ids, Some(&mut g))
                .unwrap();
            assert!(f.nll(s) > 0. && f.nll(s) < 1e-38 && g[0] > 0.);
        }
        let f = BoundPairComponent::Membership;
        let mut g = [9.; 3];
        for (z, t, ids) in [
            ([0., 0., f32::NAN], 0, [0, 1]),
            ([0.; 3], 3, [0, 1]),
            ([0.; 3], 1, [0, 3]),
        ] {
            assert!(f.logp_row(&z, t, ids, Some(&mut g)).is_err());
            assert_eq!(g, [9.; 3]);
        }
        assert!(f.logp_row(&[1., 2.], 0, [0, 1], Some(&mut g)).is_err());
    }
}
