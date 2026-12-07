//! Objective-specific state for one pass. The projection, rank and foil are shared.
use super::*;

pub(super) struct ObjectiveLane {
    pub(super) recipe: Option<CausalLmBoundRoleObjective>,
    pub(super) direction: Option<Vec<Sum>>,
    pub(super) steps: Vec<CausalLmBoundRoleContinuationStep>,
    pub(super) loss: Sum,
}

impl ObjectiveLane {
    pub(super) fn new(
        recipe: Option<CausalLmBoundRoleObjective>,
        steps: usize,
        width: Option<usize>,
    ) -> Self {
        Self {
            recipe,
            direction: width.map(|n| vec![Sum::default(); n]),
            steps: Vec::with_capacity(steps),
            loss: Sum::default(),
        }
    }

    pub(super) fn observe(
        &mut self,
        common: &CausalLmBoundRoleContinuationStep,
        raw: &RawScore,
        logits: &[f32],
        partition: Option<&BoundPairLogpRow<'_>>,
    ) -> CausalLmResult<Option<LogpRowSeed>> {
        let active = self.direction.is_some() && common.role_scale != 0.;
        let mut step = common.clone();
        let seed = match self.recipe.and_then(|r| r.bound_pair_for(step.decision)) {
            Some(bound_pair) => {
                let p = partition.ok_or("missing observed vocabulary partition")?;
                let score = p.score();
                step.bound_pair = Some(score);
                if let Some(CausalLmBoundRoleObjective::OutsideRivalAt { outside_rival, .. }) =
                    self.recipe
                {
                    let row = outside_rival.evaluate(p, active)?;
                    self.loss.add(row.nll);
                    step.outside_rival = row.expansion;
                    row.seed
                } else {
                    self.loss.add(bound_pair.nll(score));
                    active.then(|| p.seed(bound_pair)).transpose()?
                }
            }
            None => {
                let recipe = self.recipe;
                let mut dense = active
                    .then(|| raw.logp_seed(logits, step.target_id))
                    .transpose()?;
                if let Some(r) = recipe.and_then(|r| r.rival_for(step.decision)) {
                    let score =
                        r.logp_row(logits, step.target_id, dense.as_mut().map(|g| g.data_mut()))?;
                    self.loss
                        .add(if r.mix == 0. || r.rivals == logits.len() - 1 {
                            raw.nll
                        } else {
                            (1. - r.mix) * raw.nll + r.mix * score.rival_nll
                        });
                    step.competition = Some(score);
                } else if recipe.is_some() {
                    // Outside a selected position, CE still contributes to both loss and direction.
                    self.loss.add(raw.nll);
                }
                dense.map(LogpRowSeed::Dense)
            }
        };
        self.steps.push(step);
        Ok(seed)
    }
}
