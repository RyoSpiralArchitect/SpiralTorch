//! Freeze a bijection at the common origin, then make two actual guarded steps in order.
use super::*;
use crate::causal_lm::{
    sum::Sum, CausalLmBoundRoleObjective as Objective, CausalLmDoubletAssignment,
    CausalLmDoubletPolicy, CausalLmMatchedOutsideAssignment, CausalLmRoleDoubletPlan,
    CausalLmRoleDoubletReport, CausalLmRoleDoubletStatus as Status, CausalLmRoleDoubletUpdate,
};
use st_tensor::classification::{BoundOutsidePool, BoundOutsideRival, BoundOutsideSelection};

fn assign(rows: [[f64; 2]; 2], ids: [u32; 2], rule: CausalLmDoubletAssignment) -> (f64, [u32; 2]) {
    // The gold logits cancel. Avoid subtracting two already-rounded aggregate margins.
    let mut change = Sum::default();
    for x in [rows[0][1], -rows[0][0], rows[1][0], -rows[1][1]] {
        change.add(x);
    }
    let gain = change.value();
    (
        gain,
        if rule == CausalLmDoubletAssignment::MaxTotalMargin && gain > 0. {
            [ids[1], ids[0]]
        } else {
            ids
        },
    )
}

impl NativeCausalLmPreparedBoundRoleContinuation {
    /// No model mutation. A second-step refusal discards the first candidate, including
    /// when that candidate improved its own training case. No joint monotonicity is implied.
    pub fn propose_role_doublet(
        &self,
        other: &Self,
        origin: &NativeCausalLmBoundRoleArtifact,
        plan: &CausalLmRoleDoubletPlan,
    ) -> CausalLmResult<CausalLmRoleDoubletUpdate> {
        let single = plan.single()?;
        let cases = [self, other];
        if self.training_example_id() == other.training_example_id() {
            return Err("doublet requires distinct prepared examples".into());
        }
        for c in cases {
            origin.validate_origin(c.point(1)?.0)?;
        }
        let (recipes, assignment) = match plan.policy {
            CausalLmDoubletPolicy::Shared { objective } => {
                if let Some(r) = objective {
                    r.validate(origin.payload.runtime.vocabulary)?;
                    for c in cases {
                        r.admit_target_count(c.target_count())?;
                    }
                }
                ([objective; 2], None)
            }
            CausalLmDoubletPolicy::MatchedOutside {
                at_decision,
                rivals,
                assignment,
            } => {
                if rivals[0] == rivals[1]
                    || rivals
                        .iter()
                        .any(|&i| i as usize >= origin.payload.runtime.vocabulary)
                {
                    return Err("matched rivals must be distinct in-vocabulary IDs".into());
                }
                let mut bound = [0; 2];
                let mut targets = [0; 2];
                for (i, c) in cases.iter().enumerate() {
                    let (_, view, t) = c.point(at_decision)?;
                    let mut ids = view.bound_token_ids();
                    ids.sort_unstable();
                    if ids[0] == ids[1]
                        || !ids.contains(&t.token_id)
                        || rivals.iter().any(|&r| ids.contains(&(r as usize)))
                        || (i != 0 && ids != bound)
                    {
                        return Err("matched doublet needs the same distinct bound pair, in-pair golds and unbound rivals".into());
                    }
                    bound = ids;
                    targets[i] = t.token_id;
                }
                let pair = [u32::try_from(bound[0])?, u32::try_from(bound[1])?];
                let mut rows = [[0.; 2]; 2];
                let mut gold = [0.; 2];
                for (i, c) in cases.iter().enumerate() {
                    let row = c.decision_logit_tensor(origin, at_decision, None)?;
                    rows[i] = rivals.map(|r| f64::from(row.data()[r as usize]));
                    gold[i] = f64::from(row.data()[targets[i]]);
                }
                let (gain, assigned) = assign(rows, rivals, assignment);
                let fixed = |id| -> CausalLmResult<_> {
                    Ok(Some(Objective::OutsideRivalAt {
                        at_decision,
                        outside_rival: BoundOutsideRival {
                            selection: BoundOutsideSelection::FirstEligible,
                            pool: BoundOutsidePool::new(&[id, pair[0], pair[1]])?,
                        },
                    }))
                };
                (
                    [fixed(assigned[0])?, fixed(assigned[1])?],
                    Some(CausalLmMatchedOutsideAssignment {
                        at_decision,
                        assignment,
                        bound_ids: bound,
                        targets,
                        rivals,
                        target_logits: gold,
                        rival_logits: rows,
                        swap_gain: gain,
                        assigned,
                    }),
                )
            }
        };
        let first = origin.propose_continuation_nll_with_objective(&[self], &single, recipes[0])?;
        let mut report = CausalLmRoleDoubletReport {
            schema: "spiraltorch.bound_role_doublet.v1",
            origin_artifact_id: origin.artifact_id().to_owned(),
            candidate_artifact_id: None,
            preparations: cases.map(|c| c.preparation_id().to_owned()),
            max_distance: plan.max_distance,
            status: Status::FirstRefused,
            assignment,
            first: first.report,
            second: None,
            intermediate_json: None,
        };
        let Some(mid) = first.artifact else {
            return Ok(CausalLmRoleDoubletUpdate {
                report,
                artifact: None,
            });
        };
        if plan.observe_intermediate {
            report.intermediate_json = Some(mid.to_json()?);
        }
        let last = mid.propose_continuation_nll_with_objective(&[other], &single, recipes[1])?;
        report.second = Some(last.report);
        let artifact = match last.artifact {
            Some(a) if a.artifact_id() != origin.artifact_id() => {
                report.status = Status::Accepted;
                report.candidate_artifact_id = Some(a.artifact_id().to_owned());
                Some(a)
            }
            Some(_) => {
                report.status = Status::ReturnedToOrigin;
                None
            }
            None => {
                report.status = Status::SecondRefused;
                None
            }
        };
        Ok(CausalLmRoleDoubletUpdate { report, artifact })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn assignment_compares_swaps_not_two_independent_argmaxes() {
        use CausalLmDoubletAssignment::*;
        let ids = [8, 2];
        assert_eq!(
            assign([[6., 8.], [100., 101.]], ids, MaxTotalMargin),
            (1., [2, 8])
        );
        assert_eq!(assign([[6., 8.], [100., 101.]], ids, Ordered), (1., ids));
        assert_eq!(
            assign([[1., 3.], [9., 11.]], ids, MaxTotalMargin),
            (0., ids)
        );
        let huge = f64::from(f32::MAX);
        assert_eq!(
            assign([[huge, 1.], [huge, 0.]], ids, MaxTotalMargin),
            (1., [2, 8])
        );
    }
}
