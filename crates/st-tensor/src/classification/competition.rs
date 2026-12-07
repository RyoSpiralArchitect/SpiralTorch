// SPDX-License-Identifier: AGPL-3.0-or-later
//! A convex blend of full-vocabulary CE and CE on the target plus its strongest incorrect classes.
use super::*;

pub const MAX_RIVAL_CLASSES: usize = 32;

#[derive(Clone, Copy, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RivalCrossEntropy {
    pub rivals: usize,
    pub mix: f64,
}

/// Restricted loss and the actual strongest incorrect ID, selected from all classes.
#[derive(Clone, Copy, Debug, serde::Serialize)]
pub struct RivalRowScore {
    pub strongest_rival_id: usize,
    pub target_minus_best_rival: f64,
    pub rival_nll: f64,
}

impl RivalCrossEntropy {
    /// Score the deployed row and (optionally) blend its log-probability ascent
    /// seed. The caller supplies the full CE already measured on this same row.
    /// At zero mix or full support the full CE and seed are preserved bitwise.
    pub fn logp_row_with_nll(
        self,
        row: &[f32],
        target: usize,
        full_nll: f64,
        full_logp_seed: Option<&mut [f32]>,
    ) -> PureResult<(f64, RivalRowScore)> {
        if !full_nll.is_finite() || full_nll < 0. {
            return Err(TensorError::InvalidValue {
                label: "rival blend requires finite nonnegative full CE",
            });
        }
        let score = self.logp_row(row, target, full_logp_seed)?;
        let nll = if self.mix == 0. || self.rivals == row.len() - 1 {
            full_nll
        } else {
            (1. - self.mix) * full_nll + self.mix * score.rival_nll
        };
        Ok((nll, score))
    }

    pub fn validate(self, classes: usize) -> PureResult<()> {
        if self.rivals == 0 || self.rivals > MAX_RIVAL_CLASSES || self.rivals >= classes {
            return Err(TensorError::InvalidValue {
                label: "rivals must be in 1..=32 and smaller than vocabulary",
            });
        }
        if !(0.0..=1.0).contains(&self.mix) {
            return Err(TensorError::InvalidValue {
                label: "competition mix must be in [0,1]",
            });
        }
        Ok(())
    }

    /// Score one row and, if supplied, blend its full log-probability ascent
    /// seed in place. Unlike the batch CE VJP, this seed is not negated or
    /// divided by a batch size. Zero mix and a full rival set preserve its bits.
    pub fn logp_row(
        self,
        row: &[f32],
        target: usize,
        full_logp_seed: Option<&mut [f32]>,
    ) -> PureResult<RivalRowScore> {
        self.validate(row.len())?;
        TargetClassScore::validate_domain(row.len(), target)?;
        if row.iter().any(|x| !x.is_finite())
            || full_logp_seed
                .as_ref()
                .is_some_and(|g| g.len() != row.len() || g.iter().any(|x| !x.is_finite()))
        {
            return Err(TensorError::InvalidValue {
                label: "rival logp needs a finite row and matching finite seed",
            });
        }
        let mut rivals = Vec::with_capacity(self.rivals);
        strongest_rivals(row, target, self.rivals, &mut rivals);
        let best = rivals[0];
        let restricted = RestrictedRow::new(row, target, &rivals, f64::from(row[best]));
        if let Some(seed) = full_logp_seed.filter(|_| self.mix != 0. && self.rivals < row.len() - 1)
        {
            rivals.sort_unstable();
            for (v, ce) in seed
                .iter_mut()
                .zip(restricted.ce_direction(row, target, &rivals))
            {
                *v = checked_f32(
                    (1. - self.mix) * f64::from(*v) - self.mix * ce,
                    "rival_logp_seed",
                )?;
            }
        }
        Ok(RivalRowScore {
            strongest_rival_id: best,
            target_minus_best_rival: restricted.margin,
            rival_nll: restricted.loss,
        })
    }
}

#[derive(Clone, Copy, Debug, serde::Serialize)]
pub struct RivalCrossEntropyReport {
    pub rivals: usize,
    pub mix: f64,
    pub target_tokens: usize,
    pub full_ce: f32,
    pub rival_ce: f64,
    pub loss: f32,
    pub top1_correct: usize,
    pub mean_target_rank: f64,
    pub mean_target_minus_best_rival: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub coverage_guard: Option<RivalCoverageGuardReport>,
}

pub(super) fn strongest_rivals(
    row: &[f32],
    gold: usize,
    count: usize,
    rivals: &mut Vec<usize>,
) -> usize {
    rivals.clear();
    super::target::rank_visiting_rivals(row, gold, |i, z| {
        if rivals.len() == count {
            if z <= row[*rivals.last().unwrap()] {
                return;
            }
            rivals.pop();
        }
        let pos = rivals.partition_point(|&j| row[j] >= z);
        rivals.insert(pos, i);
    })
}

pub(super) struct RestrictedRow {
    pub loss: f64,
    pub margin: f64,
    peak: f64,
    wrong_mass: f64,
    partition: f64,
}

impl RestrictedRow {
    pub fn new(row: &[f32], gold: usize, rivals: &[usize], best: f64) -> Self {
        let target = f64::from(row[gold]);
        let peak = target.max(best);
        let wrong_mass: f64 = rivals
            .iter()
            .map(|&j| (f64::from(row[j]) - peak).exp())
            .sum();
        let partition = (target - peak).exp() + wrong_mass;
        let loss = if target >= best {
            wrong_mass.ln_1p()
        } else {
            (peak - target) + partition.ln()
        };
        Self {
            loss,
            margin: target - best,
            peak,
            wrong_mass,
            partition,
        }
    }

    fn member_direction(&self, row: &[f32], gold: usize, id: usize) -> f64 {
        if id == gold {
            -self.wrong_mass / self.partition
        } else {
            (f64::from(row[id]) - self.peak).exp() / self.partition
        }
    }

    pub(super) fn unit_member_seed(&self, row: &[f32], gold: usize, id: usize) -> PureResult<f32> {
        // Match blend into an initially +0 seed before the final cast, even for -0.
        checked_f32(
            0.0 + self.member_direction(row, gold, id),
            "rival_ce_gradient",
        )
    }

    pub(super) fn logp_member_seed(&self, row: &[f32], gold: usize, id: usize) -> PureResult<f32> {
        checked_f32(
            0.0 - self.member_direction(row, gold, id),
            "rival_logp_seed",
        )
    }

    fn ce_direction<'a>(
        &'a self,
        row: &'a [f32],
        gold: usize,
        sorted: &'a [usize],
    ) -> impl Iterator<Item = f64> + 'a {
        let mut cursor = 0;
        (0..row.len()).map(move |i| {
            if i == gold {
                self.member_direction(row, gold, i)
            } else if sorted.get(cursor) == Some(&i) {
                cursor += 1;
                self.member_direction(row, gold, i)
            } else {
                0.0
            }
        })
    }

    pub fn blend(
        &self,
        row: &[f32],
        gold: usize,
        sorted: &[usize],
        grad: &mut [f32],
        n: usize,
        mix: f64,
    ) -> PureResult<()> {
        for (v, restricted) in grad.iter_mut().zip(self.ce_direction(row, gold, sorted)) {
            *v = checked_f32(
                (1.0 - mix) * f64::from(*v) + mix * restricted / n as f64,
                "rival_ce_gradient",
            )?;
        }
        Ok(())
    }
}

impl Tensor {
    /// Unsmoothed mean CE and its unit-seed logit VJP; -100 labels are ignored.
    /// The rival set is selected from the unfettered row, excluding the target.
    /// At ties the lowest class ID wins; the VJP follows that selected branch.
    pub fn rival_cross_entropy_mean_gradient(
        &self,
        labels: &[i64],
        recipe: RivalCrossEntropy,
    ) -> PureResult<(RivalCrossEntropyReport, Tensor)> {
        let (_, classes) = self.shape();
        recipe.validate(classes)?;
        let ce = CrossEntropyConfig::default();
        let n = validate_labels(self, labels, ce)?;
        let input = finite_row_major(self, "rival_ce_logits")?;
        let full_ce = input.cross_entropy_with_logits(labels, ce)?.data()[0];
        let seed = Tensor::from_vec(1, 1, vec![1.0])?;
        let mut grad = input.cross_entropy_with_logits_backward(labels, ce, &seed)?;
        let mut rivals = Vec::<usize>::with_capacity(recipe.rivals);
        let (mut sum_loss, mut sum_rank, mut sum_margin, mut correct) = (0.0, 0.0, 0.0, 0);
        let change = recipe.mix > 0.0 && recipe.rivals != classes - 1;
        for ((row, grad), &label) in input
            .data()
            .chunks_exact(classes)
            .zip(grad.data_mut().chunks_exact_mut(classes))
            .zip(labels)
        {
            if label == ce.ignore_index {
                continue;
            }
            let gold = label as usize;
            let rank = strongest_rivals(row, gold, recipe.rivals, &mut rivals);
            let restricted = RestrictedRow::new(row, gold, &rivals, f64::from(row[rivals[0]]));
            sum_loss += restricted.loss;
            sum_rank += rank as f64;
            sum_margin += restricted.margin;
            correct += usize::from(rank == 1);
            if change {
                // Walk class IDs once; the rival scratch is bounded independently of vocabulary size.
                rivals.sort_unstable();
                restricted.blend(row, gold, &rivals, grad, n, recipe.mix)?;
            }
        }
        let rival_ce = sum_loss / n as f64;
        let loss = if change {
            checked_f32(
                (1.0 - recipe.mix) * f64::from(full_ce) + recipe.mix * rival_ce,
                "rival_ce_loss",
            )?
        } else {
            full_ce
        };
        let report = RivalCrossEntropyReport {
            rivals: recipe.rivals,
            mix: recipe.mix,
            target_tokens: n,
            full_ce,
            rival_ce,
            loss,
            top1_correct: correct,
            mean_target_rank: sum_rank / n as f64,
            mean_target_minus_best_rival: sum_margin / n as f64,
            coverage_guard: None,
        };
        Ok((report, grad))
    }
}

#[cfg(test)]
mod tests;
