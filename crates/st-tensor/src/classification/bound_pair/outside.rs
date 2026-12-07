// SPDX-License-Identifier: AGPL-3.0-or-later
//! Expand only an in-pair target's conditional softmax by one unbound training class.
use super::super::competition::RestrictedRow;
use super::{BoundPairComponent, BoundPairLogpRow, LogpRowSeed, PureResult, TensorError};
use serde::{Deserialize, Serialize};

const MAX_POOL: usize = 16;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BoundOutsidePool {
    ids: [u32; MAX_POOL],
    len: u8,
}

impl BoundOutsidePool {
    pub fn new(ids: &[u32]) -> PureResult<Self> {
        if !(3..=MAX_POOL).contains(&ids.len())
            || ids.iter().enumerate().any(|(i, id)| ids[..i].contains(id))
        {
            return Err(TensorError::InvalidValue {
                label: "outside rival pool needs 3..=16 distinct IDs",
            });
        }
        let mut pool = Self {
            ids: [0; MAX_POOL],
            len: ids.len() as u8,
        };
        pool.ids[..ids.len()].copy_from_slice(ids);
        Ok(pool)
    }

    pub fn ids(&self) -> &[u32] {
        &self.ids[..usize::from(self.len)]
    }
}

impl Serialize for BoundOutsidePool {
    fn serialize<S: serde::Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        self.ids().serialize(s)
    }
}

impl<'de> Deserialize<'de> for BoundOutsidePool {
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        struct PoolVisitor;
        impl<'de> serde::de::Visitor<'de> for PoolVisitor {
            type Value = BoundOutsidePool;
            fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                f.write_str("3..=16 distinct class IDs")
            }
            fn visit_seq<A: serde::de::SeqAccess<'de>>(
                self,
                mut a: A,
            ) -> Result<Self::Value, A::Error> {
                use serde::de::Error;
                let mut ids = [0; MAX_POOL];
                let mut n = 0;
                while let Some(id) = a.next_element::<u32>()? {
                    if n == MAX_POOL {
                        return Err(A::Error::custom("outside rival pool exceeds 16 IDs"));
                    }
                    ids[n] = id;
                    n += 1;
                }
                BoundOutsidePool::new(&ids[..n]).map_err(A::Error::custom)
            }
        }
        d.deserialize_seq(PoolVisitor)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BoundOutsideSelection {
    Hardest,
    FirstEligible,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BoundOutsideRival {
    pub selection: BoundOutsideSelection,
    pub pool: BoundOutsidePool,
}

#[derive(Clone, Debug, Serialize)]
pub struct BoundOutsideScore {
    pub rival_id: usize,
    pub hardest_id: usize,
    /// Widened original f32 values in declared order, so selection is auditable even at ties.
    pub pool_logits: Vec<f64>,
    pub nll: f64,
}

pub struct BoundOutsideRow {
    pub nll: f64,
    /// Absent outside the pair, where ordinary complement-conditional CE is used exactly.
    pub expansion: Option<BoundOutsideScore>,
    pub seed: Option<LogpRowSeed>,
}

impl BoundOutsideRival {
    pub fn validate(&self, vocabulary: usize) -> PureResult<()> {
        if self.pool.ids().iter().any(|&id| id as usize >= vocabulary) {
            return Err(TensorError::InvalidValue {
                label: "outside rival pool ID exceeds vocabulary",
            });
        }
        Ok(())
    }

    pub fn evaluate(
        &self,
        pair: &BoundPairLogpRow<'_>,
        differentiate: bool,
    ) -> PureResult<BoundOutsideRow> {
        let row = pair.row;
        self.validate(row.len())?;
        let score = pair.score();
        if !score.target_in_pair {
            return Ok(BoundOutsideRow {
                nll: score.conditional_nll,
                expansion: None,
                seed: differentiate
                    .then(|| pair.seed(BoundPairComponent::Conditional))
                    .transpose()?,
            });
        }
        let mut eligible = self
            .pool
            .ids()
            .iter()
            .map(|&i| i as usize)
            .filter(|i| !score.bound_ids.contains(i));
        let first = eligible.next().ok_or(TensorError::InvalidValue {
            label: "no unbound rival in pool",
        })?;
        let hardest = eligible.fold(first, |best, i| {
            if row[i] > row[best] || (row[i] == row[best] && i < best) {
                i
            } else {
                best
            }
        });
        let selected = match self.selection {
            BoundOutsideSelection::Hardest => hardest,
            BoundOutsideSelection::FirstEligible => first,
        };
        let target = pair.partition.target;
        let mut rivals = vec![selected];
        if let Some(other) = score.bound_ids.into_iter().find(|&i| i != target) {
            rivals.push(other);
        }
        rivals.sort_unstable();
        let best = rivals
            .iter()
            .map(|&i| f64::from(row[i]))
            .fold(f64::NEG_INFINITY, f64::max);
        let part = RestrictedRow::new(row, target, &rivals, best);
        let seed = if differentiate {
            let mut cols = rivals;
            cols.push(target);
            cols.sort_unstable();
            let entries = cols
                .into_iter()
                .map(|i| Ok((i, part.logp_member_seed(row, target, i)?)))
                .collect::<PureResult<_>>()?;
            Some(LogpRowSeed::Indexed(entries))
        } else {
            None
        };
        let nll = part.loss;
        Ok(BoundOutsideRow {
            nll,
            seed,
            expansion: Some(BoundOutsideScore {
                rival_id: selected,
                hardest_id: hardest,
                pool_logits: self
                    .pool
                    .ids()
                    .iter()
                    .map(|&i| f64::from(row[i as usize]))
                    .collect(),
                nll,
            }),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn recipe(sel: BoundOutsideSelection) -> BoundOutsideRival {
        BoundOutsideRival {
            selection: sel,
            pool: BoundOutsidePool::new(&[5, 4, 3, 0, 2]).unwrap(),
        }
    }
    #[test]
    fn mining_uses_only_eligible_ids_reselects_and_resolves_ties_by_id() {
        let row = [6., 100., 0., 0., 6., 2.];
        let p = BoundPairLogpRow::new(&row, 2, [2, 3]).unwrap();
        let run = |r: BoundOutsideSelection| recipe(r).evaluate(&p, true).unwrap();
        let hard = run(BoundOutsideSelection::Hardest).expansion.unwrap();
        let ordered = run(BoundOutsideSelection::FirstEligible).expansion.unwrap();
        assert_eq!(
            (hard.rival_id, ordered.rival_id, ordered.hardest_id),
            (0, 5, 0)
        );
        assert!(hard.nll > ordered.nll);
        assert_eq!(hard.pool_logits, [2., 6., 0., 6., 0.]);
        let mut changed = row;
        changed[4] = 7.;
        let q = BoundPairLogpRow::new(&changed, 2, [3, 2]).unwrap();
        assert_eq!(
            recipe(BoundOutsideSelection::Hardest)
                .evaluate(&q, false)
                .unwrap()
                .expansion
                .unwrap()
                .rival_id,
            4
        );
        let same = BoundPairLogpRow::new(&row, 2, [2, 2]).unwrap();
        let s = recipe(BoundOutsideSelection::Hardest)
            .evaluate(&same, true)
            .unwrap();
        assert!(matches!(s.seed,Some(LogpRowSeed::Indexed(ref v)) if v.len()==2));
    }
    #[test]
    fn three_way_sparse_ascent_is_negative_loss_derivative_and_retains_small_tails() {
        let row = [-1., 100., 1., 2., 0., 3.];
        let f = recipe(BoundOutsideSelection::Hardest);
        let get = |z: &[f32], grad| {
            f.evaluate(&BoundPairLogpRow::new(z, 2, [3, 2]).unwrap(), grad)
                .unwrap()
        };
        let s = get(&row, true);
        let Some(LogpRowSeed::Indexed(v)) = s.seed else {
            panic!("expected sparse seed");
        };
        assert_eq!(v.iter().map(|x| x.0).collect::<Vec<_>>(), [2, 3, 5]);
        let delta = 1. / 1024.;
        for i in 0..row.len() {
            let mut plus = row;
            plus[i] += delta;
            let mut minus = row;
            minus[i] -= delta;
            let want = (get(&minus, false).nll - get(&plus, false).nll) / (2. * f64::from(delta));
            let got = v.iter().find(|(j, _)| *j == i).map_or(0., |t| t.1);
            assert!((f64::from(got) - want).abs() < 2e-7);
        }
        let z = [0., 4., 1000., 909., 1., 910.];
        let tiny = get(&z, true);
        assert!(tiny.nll > 0. && tiny.nll < 1e-38);
        assert!(matches!(tiny.seed,Some(LogpRowSeed::Indexed(ref v)) if v[0].0==2 && v[0].1>0.));
    }
    #[test]
    fn sparse_ascent_matches_dense_signed_zero_at_underflow() {
        use crate::classification::RivalCrossEntropy;

        let row = [0., 0., -200., -300.];
        let pair = BoundPairLogpRow::new(&row, 0, [0, 1]).unwrap();
        let outside = BoundOutsideRival {
            selection: BoundOutsideSelection::Hardest,
            pool: BoundOutsidePool::new(&[0, 1, 2]).unwrap(),
        };
        let Some(LogpRowSeed::Indexed(entries)) = outside.evaluate(&pair, true).unwrap().seed
        else {
            panic!("expected sparse seed");
        };
        let mut dense = [0.; 4];
        RivalCrossEntropy { rivals: 2, mix: 1. }
            .logp_row(&row, 0, Some(&mut dense))
            .unwrap();
        assert_eq!(dense[2].to_bits(), (-0.0f32).to_bits());
        assert_eq!(entries.iter().map(|e| e.0).collect::<Vec<_>>(), [0, 1, 2]);
        let mut scattered = [0.; 4];
        for (id, value) in entries {
            scattered[id] = value;
        }
        assert_eq!(scattered.map(f32::to_bits), dense.map(f32::to_bits));
    }

    #[test]
    fn outside_target_keeps_the_exact_complement_loss_and_seed() {
        let p = BoundPairLogpRow::new(&[1., 4., 2., 3., 5., 0.], 4, [2, 3]).unwrap();
        let LogpRowSeed::Dense(want) = p.seed(BoundPairComponent::Conditional).unwrap() else {
            panic!()
        };
        for sel in [
            BoundOutsideSelection::Hardest,
            BoundOutsideSelection::FirstEligible,
        ] {
            let a = recipe(sel).evaluate(&p, true).unwrap();
            assert!(a.expansion.is_none());
            assert_eq!(a.nll, p.score().conditional_nll);
            let Some(LogpRowSeed::Dense(actual)) = a.seed else {
                panic!()
            };
            assert!(actual
                .data()
                .iter()
                .zip(want.data())
                .all(|(a, b)| a.to_bits() == b.to_bits()));
        }
        assert!(recipe(BoundOutsideSelection::Hardest).validate(5).is_err());
        for ids in [&[0, 1][..], &[0, 1, 1], &(0..17).collect::<Vec<_>>()] {
            assert!(BoundOutsidePool::new(ids).is_err());
        }
    }
}
