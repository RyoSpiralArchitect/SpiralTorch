//! Compare frozen roles on the same teacher-forced continuation, not on sampled histories.
use super::super::bound_readout_identity::readout_id;
use super::release_learning::snapshot_bound;
use super::*;
use crate::causal_lm::sum::Sum;
use crate::causal_lm::CausalLmBoundRoleObjective;
#[path = "bound_continuation_lane.rs"]
mod lane;
use lane::ObjectiveLane;
#[path = "bound_role_gradient_components.rs"]
mod gradient_components;
pub use gradient_components::{
    CausalLmBoundRoleDecisionGradient, CausalLmBoundRoleGradientComponents,
};
use st_tensor::classification::{
    BoundOutsideRival, BoundOutsideScore, BoundPairComponent, BoundPairLogpRow, BoundPairScore,
    LogpRowSeed, RivalCrossEntropy, RivalRowScore,
};

#[derive(Clone, Copy, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct CausalLmBoundRoleContinuationTarget {
    pub token_id: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub foil_id: Option<usize>,
}

#[derive(Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct CausalLmBoundRoleContinuationPlan {
    pub targets: Vec<CausalLmBoundRoleContinuationTarget>,
}

impl CausalLmBoundRoleContinuationPlan {
    pub const MAX_STEPS: usize = 32;
    pub const MAX_JSON_BYTES: usize = 4096;
    pub const MAX_RELEASE_JSON_BYTES: usize = 512;

    pub fn from_json(json: &[u8]) -> CausalLmResult<Self> {
        if json.len() > Self::MAX_JSON_BYTES {
            return Err("bound role continuation plan exceeds byte budget".into());
        }
        Ok(serde_json::from_slice(json)?)
    }

    pub fn release_from_json(json: &[u8]) -> CausalLmResult<CausalLmBoundRoleRelease> {
        if json.len() > Self::MAX_RELEASE_JSON_BYTES {
            return Err("bound role continuation release exceeds byte budget".into());
        }
        Ok(serde_json::from_slice(json)?)
    }
}

/// Prepared prefix snapshots and targets only, independent of role weights or schedule.
pub struct NativeCausalLmPreparedBoundRoleContinuation {
    snapshots: Vec<NativeCausalLmBoundRoleReadout>,
    targets: Vec<CausalLmBoundRoleContinuationTarget>,
    training_example_id: String,
    preparation_id: String,
}

#[derive(Clone, Debug, Serialize)]
pub struct CausalLmBoundRoleContinuationFoil {
    pub token_id: usize,
    pub logit: f64,
    /// Target logit minus foil logit, positive only if the target strictly wins.
    pub margin: f64,
}

#[derive(Clone, Debug, Serialize)]
pub struct CausalLmBoundRoleContinuationStep {
    pub decision: usize,
    pub evaluated_tokens: usize,
    pub role_scale: f64,
    pub target_id: usize,
    pub target_logit: f64,
    pub greedy_token_id: usize,
    /// Rank under raw logits, with ties broken by ascending token ID.
    pub target_rank: usize,
    /// Full-vocabulary negative log-probability in nats; no sampler filters.
    pub nll: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub competition: Option<RivalRowScore>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub bound_pair: Option<BoundPairScore>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub outside_rival: Option<BoundOutsideScore>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub foil: Option<CausalLmBoundRoleContinuationFoil>,
}

#[derive(Debug, Serialize)]
pub struct CausalLmBoundRoleContinuationReport {
    pub schema: &'static str,
    pub preparation_id: String,
    pub artifact_id: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub role_release: Option<CausalLmBoundRoleRelease>,
    pub mean_nll: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub competition: Option<RivalCrossEntropy>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub competition_decision: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub bound_pair: Option<BoundPairComponent>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub bound_pair_decision: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub outside_rival: Option<BoundOutsideRival>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub mean_objective_nll: Option<f64>,
    pub greedy_hits: usize,
    pub foil_count: usize,
    pub foil_wins: usize,
    pub steps: Vec<CausalLmBoundRoleContinuationStep>,
}

impl NativeCausalLmBoundRoleReadout {
    /// Prepare every prefix before its corresponding target is appended.
    /// A teacher token can trigger a later companion decision, never its own score.
    pub fn prepare_continuation(
        &self,
        plan: &CausalLmBoundRoleContinuationPlan,
    ) -> CausalLmResult<NativeCausalLmPreparedBoundRoleContinuation> {
        let steps = plan.targets.len();
        if !(1..=CausalLmBoundRoleContinuationPlan::MAX_STEPS).contains(&steps) {
            return Err("bound role continuation needs 1..=32 target decisions".into());
        }
        let vocab = self.layout().0.model.config.vocabulary;
        for t in &plan.targets {
            if t.token_id >= vocab || t.foil_id.is_some_and(|id| id >= vocab || id == t.token_id) {
                return Err("bound role continuation has an invalid target or foil".into());
            }
        }
        admit_continuation_snapshots(self, steps)?;
        let (readout, binding) = self.layout();
        let runtime = serde_json::to_vec(&Runtime::of(readout)?)?;
        let mut teacher = Sha256::new();
        teacher.update(b"spiraltorch.bound_role.training_example.v2\0");
        teacher.update((runtime.len() as u64).to_le_bytes());
        teacher.update(runtime);
        teacher.update(readout_id(self)?.as_bytes());
        for position in binding.positions {
            teacher.update((position as u64).to_le_bytes());
        }
        teacher.update((binding.axes.len() as u64).to_le_bytes());
        for &axis in &binding.axes {
            teacher.update((axis as u64).to_le_bytes());
        }
        teacher.update((steps as u64).to_le_bytes());
        for t in &plan.targets {
            teacher.update((t.token_id as u64).to_le_bytes());
        }
        let training_example_id = format!("sha256:{:x}", teacher.finalize());
        let mut hash = Sha256::new();
        hash.update(b"spiraltorch.bound_role.continuation.v3\0");
        hash.update(training_example_id.as_bytes());
        for t in &plan.targets {
            hash.update([u8::from(t.foil_id.is_some())]);
            if let Some(id) = t.foil_id {
                hash.update((id as u64).to_le_bytes());
            }
        }
        let mut snapshots = Vec::with_capacity(steps);
        let mut view = self.clone();
        for (i, t) in plan.targets.iter().enumerate() {
            snapshots.push(view.clone());
            if i + 1 < steps {
                view = view.with_suffix(&[t.token_id])?;
            }
        }
        Ok(NativeCausalLmPreparedBoundRoleContinuation {
            snapshots,
            targets: plan.targets.clone(),
            training_example_id,
            preparation_id: format!("sha256:{:x}", hash.finalize()),
        })
    }
}

pub(super) fn admit_continuation_snapshots(
    view: &NativeCausalLmBoundRoleReadout,
    steps: usize,
) -> CausalLmResult<()> {
    use crate::causal_lm::CausalLmBoundRoleContinuationBudget as Budget;
    let offset = Budget::last_offset(steps)?;
    Budget::retained_upper(snapshot_bound(view, offset)?, steps)?;
    Ok(())
}

pub(super) struct RawScore {
    pub(super) top: usize,
    pub(super) rank: usize,
    pub(super) nll: f64,
    pub(super) centered_log_partition: f64,
    tail: f64,
}

pub(super) fn raw_score(logits: &[f32], target: usize) -> RawScore {
    let mut top = 0;
    let mut rank = 1;
    let target_value = logits[target];
    for (i, &z) in logits.iter().enumerate() {
        if z > logits[top] {
            top = i;
        }
        if z > target_value || (z == target_value && i < target) {
            rank += 1;
        }
    }
    let max = f64::from(logits[top]);
    let mut tail = Sum::default();
    for (i, &z) in logits.iter().enumerate() {
        if i != top {
            tail.add(libm::exp(f64::from(z) - max));
        }
    }
    let tail = tail.value();
    // log1p retains the loss when the winning target is overwhelmingly likely.
    let centered_log_partition = libm::log1p(tail);
    RawScore {
        top,
        rank,
        nll: (max - f64::from(target_value)) + centered_log_partition,
        centered_log_partition,
        tail,
    }
}

impl RawScore {
    /// One log-p derivative without allocating a dense vocabulary seed. Keep a
    /// small winning target's complement rather than subtracting from one.
    pub(super) fn logp_at(&self, logits: &[f32], target: usize, id: usize) -> f64 {
        if id == target {
            -libm::expm1(-self.nll)
        } else {
            -libm::exp(f64::from(logits[id]) - f64::from(logits[self.top])) / (1. + self.tail)
        }
    }
    pub(super) fn logp_seed(&self, logits: &[f32], target: usize) -> CausalLmResult<Tensor> {
        let max = f64::from(logits[self.top]);
        let inv = 1. / (1. + self.tail);
        let mut complement = Sum::default();
        let mut seed = vec![0.; logits.len()];
        for (i, &z) in logits.iter().enumerate() {
            if i != target {
                let p = libm::exp(f64::from(z) - max) * inv;
                complement.add(p);
                seed[i] = -(p as f32);
            }
        }
        // Don't subtract a probability rounded to one.
        seed[target] = complement.value() as f32;
        Ok(Tensor::from_vec(1, logits.len(), seed)?)
    }
}

pub(super) fn logp_role_pullback(
    view: &NativeCausalLmKeyedReadout,
    projection: &super::super::RoleProjection<'_>,
    seed: &LogpRowSeed,
    gain: f32,
    site: CausalLmRoleSite,
) -> CausalLmResult<Vec<f64>> {
    let s = f64::from(view.role_route()?.scale);
    if s == 0. || seed.is_zero() {
        return Ok(vec![0.; view.width()]);
    }
    if site == CausalLmRoleSite::History && gain == 0. {
        return Ok(vec![0.0 * s; view.width()]);
    }
    let head = match seed {
        LogpRowSeed::Dense(g) => view.head_pullback(g)?,
        LogpRowSeed::Indexed(entries) => view.model.vocabulary_head_pullback_indexed(entries)?,
    };
    let routed = |g: &Tensor| g.data().iter().map(|&v| s * f64::from(v)).collect();
    if site == CausalLmRoleSite::Normalized {
        return Ok(routed(&head));
    }
    let residual = view.norm_pullback(&projection.residual, &head)?;
    if site == CausalLmRoleSite::Residual {
        return Ok(routed(&residual));
    }
    let mut g = view.history_pullback(&projection.query, &residual, gain)?;
    g.iter_mut().for_each(|v| *v *= s);
    Ok(g)
}

pub(super) struct ContinuationPass {
    pub(super) report: CausalLmBoundRoleContinuationReport,
    pub(super) mean_logp_gradient: Option<Vec<f64>>,
}

impl NativeCausalLmPreparedBoundRoleContinuation {
    pub(super) fn point(
        &self,
        decision: usize,
    ) -> CausalLmResult<(
        &NativeCausalLmBoundRoleReadout,
        &NativeCausalLmBoundRoleReadout,
        CausalLmBoundRoleContinuationTarget,
    )> {
        let i = decision
            .checked_sub(1)
            .filter(|&i| i < self.targets.len())
            .ok_or("decision outside prepared continuation")?;
        Ok((&self.snapshots[0], &self.snapshots[i], self.targets[i]))
    }
    pub fn preparation_id(&self) -> &str {
        &self.preparation_id
    }

    /// Origin, binding slots/axes and teacher IDs. Optional scoring foils are not training data.
    pub fn training_example_id(&self) -> &str {
        &self.training_example_id
    }

    // Preparation IDs also seal auxiliary traces and cache segmentation.
    // Neither those nor scoring foils supply an independent observation.
    // Reversing the cue does change the effective role, even for the same IDs.
    pub(super) fn same_observation(&self, other: &Self) -> CausalLmResult<bool> {
        let a = &self.snapshots[0];
        let b = &other.snapshots[0];
        Ok(a.layout().1 == b.layout().1
            && a.layout().0.role_route()?.scale == b.layout().0.role_route()?.scale
            && a.preparation_digests().0 == b.preparation_digests().0
            && self
                .targets
                .iter()
                .map(|t| t.token_id)
                .eq(other.targets.iter().map(|t| t.token_id)))
    }

    pub fn first_prompt_token_count(&self) -> usize {
        self.snapshots[0].token_count()
    }

    pub fn target_count(&self) -> usize {
        self.targets.len()
    }

    /// No cache appends, gradients, sampling, or label-dependent weight changes.
    pub fn score(
        &self,
        artifact: &NativeCausalLmBoundRoleArtifact,
        release: Option<CausalLmBoundRoleRelease>,
    ) -> CausalLmResult<CausalLmBoundRoleContinuationReport> {
        self.score_with_competition(artifact, release, None)
    }

    /// Select competitors from each deployed, full-vocabulary row. Scoring
    /// a training objective does not mask tokens or change decoding.
    pub fn score_with_competition(
        &self,
        artifact: &NativeCausalLmBoundRoleArtifact,
        release: Option<CausalLmBoundRoleRelease>,
        competition: Option<RivalCrossEntropy>,
    ) -> CausalLmResult<CausalLmBoundRoleContinuationReport> {
        self.score_with_objective(
            artifact,
            release,
            competition.map(CausalLmBoundRoleObjective::Rival),
        )
    }

    pub fn score_with_objective(
        &self,
        artifact: &NativeCausalLmBoundRoleArtifact,
        release: Option<CausalLmBoundRoleRelease>,
        recipe: Option<CausalLmBoundRoleObjective>,
    ) -> CausalLmResult<CausalLmBoundRoleContinuationReport> {
        Ok(self.score_pass(artifact, release, false, recipe)?.report)
    }

    pub(super) fn admit_score(
        &self,
        artifact: &NativeCausalLmBoundRoleArtifact,
        release: Option<CausalLmBoundRoleRelease>,
        protect_foils: bool,
    ) -> CausalLmResult<()> {
        if let Some(r) = release {
            r.validate(self.target_count())?;
        }
        if protect_foils && !self.targets.iter().any(|t| t.foil_id.is_some()) {
            return Err("bound role NLL foil protection requires an explicit foil".into());
        }
        artifact.validate_origin(&self.snapshots[0])
    }

    pub(super) fn score_pass(
        &self,
        artifact: &NativeCausalLmBoundRoleArtifact,
        release: Option<CausalLmBoundRoleRelease>,
        differentiate: bool,
        recipe: Option<CausalLmBoundRoleObjective>,
    ) -> CausalLmResult<ContinuationPass> {
        let [pass] = self.score_passes(artifact, release, differentiate, [recipe])?;
        Ok(pass)
    }

    pub(super) fn score_passes<const N: usize>(
        &self,
        artifact: &NativeCausalLmBoundRoleArtifact,
        release: Option<CausalLmBoundRoleRelease>,
        differentiate: bool,
        recipes: [Option<CausalLmBoundRoleObjective>; N],
    ) -> CausalLmResult<[ContinuationPass; N]> {
        self.visit_score_passes(artifact, release, differentiate, recipes, |_, _, _, _| {})
    }

    fn visit_score_passes<const N: usize>(
        &self,
        artifact: &NativeCausalLmBoundRoleArtifact,
        release: Option<CausalLmBoundRoleRelease>,
        differentiate: bool,
        recipes: [Option<CausalLmBoundRoleObjective>; N],
        mut visit: impl FnMut(usize, usize, usize, f64),
    ) -> CausalLmResult<[ContinuationPass; N]> {
        for r in recipes.iter().flatten() {
            r.validate(artifact.payload.runtime.vocabulary)?;
            r.admit_target_count(self.target_count())?;
        }
        if let Some(r) = release {
            r.validate(self.target_count())?;
        }
        let cue = artifact.generation_cue(&self.snapshots[0])?;
        let width = differentiate.then(|| artifact.role_parameters().len());
        let mut lanes = recipes.map(|r| ObjectiveLane::new(r, self.target_count(), width));
        let mut sum = Sum::default();
        let (mut greedy_hits, mut foil_count, mut foil_wins) = (0, 0, 0);
        let mut scratch = BoundRoleProjectionScratch::default();
        for (i, (view, target)) in self.snapshots.iter().zip(&self.targets).enumerate() {
            let scale = release.map(|r| r.scale(i));
            let role_scale = f64::from(scale.unwrap_or(1.));
            let (ctx, z) = cue.mixed.at_decision(i).project_at(
                view,
                &cue.shared,
                cue.gain,
                cue.site,
                scale,
                &mut scratch,
            )?;
            let logits = z.data();
            let raw = raw_score(logits, target.token_id);
            let pair = recipes
                .iter()
                .flatten()
                .any(|r| r.bound_pair_for(i + 1).is_some())
                .then(|| BoundPairLogpRow::new(logits, target.token_id, view.bound_token_ids()))
                .transpose()?;
            let target_logit = f64::from(logits[target.token_id]);
            let foil = target.foil_id.map(|token_id| {
                let logit = f64::from(logits[token_id]);
                let margin = target_logit - logit;
                foil_count += 1;
                foil_wins += usize::from(margin > 0.);
                CausalLmBoundRoleContinuationFoil {
                    token_id,
                    logit,
                    margin,
                }
            });
            sum.add(raw.nll);
            greedy_hits += usize::from(raw.top == target.token_id);
            let common = CausalLmBoundRoleContinuationStep {
                decision: i + 1,
                evaluated_tokens: view.token_count(),
                role_scale,
                target_id: target.token_id,
                target_logit,
                greedy_token_id: raw.top,
                target_rank: raw.rank,
                nll: raw.nll,
                competition: None,
                bound_pair: None,
                outside_rival: None,
                foil,
            };
            for (lane_index, lane) in lanes.iter_mut().enumerate() {
                let seed = lane.observe(&common, &raw, logits, pair.as_ref())?;
                if let (Some(gradient), Some(seed)) = (&mut lane.direction, seed) {
                    let dx = logp_role_pullback(view.layout().0, &ctx, &seed, cue.gain, cue.site)?;
                    for (axis, (row, &f)) in gradient
                        .chunks_exact_mut(view.width())
                        .zip(scratch.features_for(view))
                        .enumerate()
                    {
                        let scale = role_scale * f64::from(f);
                        for (k, (g, &v)) in row.iter_mut().zip(&dx).enumerate() {
                            let contribution = scale * v;
                            g.add(contribution);
                            visit(lane_index, i, axis * view.width() + k, contribution);
                        }
                    }
                }
            }
        }
        let n = self.target_count() as u64;
        let mean_nll = sum.mean(n);
        Ok(lanes.map(|lane| {
            let (schema, competition, competition_decision, bound_pair) = match lane.recipe {
                Some(CausalLmBoundRoleObjective::BoundPair { bound_pair }) => (
                    "spiraltorch.bound_role_continuation_pair_score.v1",
                    None,
                    None,
                    Some(bound_pair),
                ),
                Some(CausalLmBoundRoleObjective::BoundPairAt { bound_pair, .. }) => (
                    "spiraltorch.bound_role_continuation_decision_pair_score.v1",
                    None,
                    None,
                    Some(bound_pair),
                ),
                Some(CausalLmBoundRoleObjective::OutsideRivalAt { .. }) => (
                    "spiraltorch.bound_role_continuation_outside_rival_score.v1",
                    None,
                    None,
                    Some(BoundPairComponent::Conditional),
                ),
                Some(CausalLmBoundRoleObjective::Rival(r)) => (
                    "spiraltorch.bound_role_continuation_rival_score.v1",
                    Some(r),
                    None,
                    None,
                ),
                Some(CausalLmBoundRoleObjective::RivalAt {
                    at_decision,
                    competition,
                }) => (
                    "spiraltorch.bound_role_continuation_decision_rival_score.v1",
                    Some(competition),
                    Some(at_decision),
                    None,
                ),
                None => (
                    "spiraltorch.bound_role_continuation_score.v1",
                    None,
                    None,
                    None,
                ),
            };
            ContinuationPass {
                report: CausalLmBoundRoleContinuationReport {
                    schema,
                    preparation_id: self.preparation_id.clone(),
                    artifact_id: artifact.artifact_id().to_owned(),
                    role_release: release,
                    mean_nll,
                    competition,
                    competition_decision,
                    bound_pair,
                    bound_pair_decision: match lane.recipe {
                        Some(
                            CausalLmBoundRoleObjective::BoundPairAt { at_decision, .. }
                            | CausalLmBoundRoleObjective::OutsideRivalAt { at_decision, .. },
                        ) => Some(at_decision),
                        _ => None,
                    },
                    outside_rival: match lane.recipe {
                        Some(CausalLmBoundRoleObjective::OutsideRivalAt {
                            outside_rival, ..
                        }) => Some(outside_rival),
                        _ => None,
                    },
                    mean_objective_nll: lane.recipe.map(|_| lane.loss.mean(n)),
                    greedy_hits,
                    foil_count,
                    foil_wins,
                    steps: lane.steps,
                },
                mean_logp_gradient: lane
                    .direction
                    .map(|g| g.into_iter().map(|v| v.mean(n)).collect()),
            }
        }))
    }
}

#[cfg(test)]
#[path = "decision_rival_tests.rs"]
mod decision_rival_tests;

#[cfg(test)]
mod tests {
    use super::{raw_score, RawScore};

    #[test]
    fn compact_role_gradient_matches_original_dense_chain_for_every_site() {
        use super::*;
        use crate::causal_lm::{
            CausalLmForwardStorage, CausalLmReadoutAccumulator, CausalLmTokenCueRoute,
        };
        let path = "transformer.h.1.mlp";
        let bits = |g: Vec<f64>| g.into_iter().map(f64::to_bits).collect::<Vec<_>>();
        for precision in [
            CausalLmReadoutAccumulator::F32,
            CausalLmReadoutAccumulator::F32WideBackward,
            CausalLmReadoutAccumulator::F64,
        ] {
            let model = crate::causal_lm::tests::load()
                .with_readout_accumulator(precision)
                .with_forward_readout_storage(CausalLmForwardStorage::OriginalPacked)
                .with_keyed_damped_prefix_transport_json(
                    path,
                    br#"{"rotation":"quarter_turn","retention":0.75}"#,
                )
                .unwrap();
            for first in [2, 5] {
                let view = model
                    .prepare_token_routed_readout(
                        path,
                        &[first, 1, 7, 0, 3],
                        1024,
                        CausalLmTokenCueRoute {
                            position: 0,
                            positive_id: 2,
                            negative_id: 5,
                        },
                    )
                    .unwrap();
                let route = f64::from(view.role_route().unwrap().scale);
                for site in [
                    CausalLmRoleSite::History,
                    CausalLmRoleSite::Residual,
                    CausalLmRoleSite::Normalized,
                ] {
                    for gain in [0., 2.] {
                        let (ctx, z) = view
                            .role_project_at(&[0.125; 4], &[-0.25; 4], gain, site)
                            .unwrap();
                        for (target, ids, c) in [
                            (7, [7, 3], BoundPairComponent::Conditional),
                            (3, [3, 7], BoundPairComponent::Conditional),
                            (7, [7, 7], BoundPairComponent::Conditional),
                            (1, [7, 3], BoundPairComponent::Conditional),
                            (7, [7, 3], BoundPairComponent::Membership),
                        ] {
                            let mut dense = Tensor::zeros(1, z.data().len()).unwrap();
                            c.logp_row(z.data(), target, ids, Some(dense.data_mut()))
                                .unwrap();
                            let (_, seed) = c.logp_row_gradient(z.data(), target, ids).unwrap();
                            let expected = if route == 0. || dense.data().iter().all(|x| *x == 0.) {
                                vec![0.; view.width()]
                            } else if site == CausalLmRoleSite::History {
                                let mut g = view
                                    .role_lane_vjp(&ctx.query, &ctx.residual, gain, &dense)
                                    .unwrap();
                                g.iter_mut().for_each(|x| *x *= route);
                                g
                            } else {
                                let g = if site == CausalLmRoleSite::Residual {
                                    view.residual_pullback(&ctx.residual, &dense)
                                } else {
                                    view.head_pullback(&dense)
                                }
                                .unwrap();
                                g.data().iter().map(|&x| route * f64::from(x)).collect()
                            };
                            assert_eq!(
                                bits(logp_role_pullback(&view, &ctx, &seed, gain, site).unwrap()),
                                bits(expected)
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn raw_rank_breaks_ties_by_id_and_keeps_small_nll() {
        let RawScore {
            top,
            rank,
            nll: loss,
            ..
        } = raw_score(&[-0., 0.], 1);
        assert_eq!((top, rank, loss), (0, 2, libm::log(2.)));
        let logits = [1000., 900.];
        let score = raw_score(&logits, 0);
        let sharp = score.nll;
        assert!(sharp > 0. && sharp < 1e-40);
        let seed = score.logp_seed(&logits, 0).unwrap();
        assert!(seed.data()[0] > 0.);
        assert_eq!(seed.data()[0], -seed.data()[1]);
        // Subtracting the rounded probability from one would erase this derivative.
        assert!(score.logp_at(&logits, 0, 0) > 0.);
        for target in [0, 1] {
            let raw = raw_score(&logits, target);
            let full = raw.logp_seed(&logits, target).unwrap();
            for (i, &x) in full.data().iter().enumerate() {
                assert_eq!(raw.logp_at(&logits, target, i) as f32, x);
            }
        }
        let RawScore { top, rank, nll, .. } = raw_score(&logits, 1);
        assert_eq!((top, rank, nll), (0, 2, 100.));
    }
}
