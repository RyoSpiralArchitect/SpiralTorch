//! Reuse one admitted origin across recovery policies and trial radii.
use super::bound_role::{bound_lanes_with_route_policy, guarded_controlled_step, BoundLanes};
use super::common_bank::CommonStepOptions;
use super::common_direction::PreparedSearch;
use super::direction_control::{control, ControlledDirection};
use super::prepared_recovery::NativeCausalLmBoundRoleRecovery;
use super::radius_selection::select_radius;
use super::{
    admit_paired_role_bank, CausalLmBoundRolePair, CausalLmBoundRoleRoutePolicy,
    CausalLmPairedRoleBankCheck, CausalLmPairedRoleControlledStep, CausalLmRoleBacktrackOptions,
    CausalLmRoleDirectionFallback, CausalLmRoleFirstSearch, CausalLmRoleRadiusSelection,
    CausalLmRoleSite, NativeCausalLmBoundRoleArtifact, NativeCausalLmBoundRoleReadout,
};
use crate::causal_lm::CausalLmResult;
use std::sync::Arc;

type OwnedPair = (
    NativeCausalLmBoundRoleReadout,
    NativeCausalLmBoundRoleReadout,
    [usize; 2],
);

/// An immutable role matrix, supervised readouts and their first search.
/// A proposal does not move the origin, even if the measured guard accepts it.
pub struct NativeCausalLmBoundRoleOrigin {
    scorer: Arc<OriginScorer>,
    search: PreparedSearch,
}

pub(super) struct OriginScorer {
    pairs: Vec<OwnedPair>,
    shared: Vec<f32>,
    role: Vec<f32>,
    gain: f32,
    site: CausalLmRoleSite,
    pub(super) route_policy: CausalLmBoundRoleRoutePolicy,
    checks: Vec<CausalLmPairedRoleBankCheck>,
}

/// Prepare the gradients and initial search once. `max_gradient_values`
/// bounds the retained f64 gradient cells, not the referenced readout
/// caches or the additional role and search vectors.
pub fn prepare_paired_bound_role_origin(
    pairs: &[CausalLmBoundRolePair<'_>],
    shared: &[f32],
    role: &[f32],
    gain: f32,
    site: CausalLmRoleSite,
    max_gradient_values: usize,
) -> CausalLmResult<NativeCausalLmBoundRoleOrigin> {
    prepare_paired_bound_role_origin_with_route_policy(
        pairs,
        shared,
        role,
        gain,
        site,
        max_gradient_values,
        CausalLmBoundRoleRoutePolicy::BankWide,
    )
}

/// Like [`prepare_paired_bound_role_origin`], with an explicit route policy.
/// Pair-local routes relax only cross-pair selector equality, not binding
/// coordinates, pair validity, runtime identity or the measured margin guard.
pub fn prepare_paired_bound_role_origin_with_route_policy(
    pairs: &[CausalLmBoundRolePair<'_>],
    shared: &[f32],
    role: &[f32],
    gain: f32,
    site: CausalLmRoleSite,
    max_gradient_values: usize,
    route_policy: CausalLmBoundRoleRoutePolicy,
) -> CausalLmResult<NativeCausalLmBoundRoleOrigin> {
    admit_paired_role_bank(pairs.len(), 0)?;
    NativeCausalLmBoundRoleOrigin::admit_gradient_values(
        pairs.len(),
        pairs[0].first.role_values(),
        max_gradient_values,
    )?;
    let BoundLanes { gradients, checks } =
        bound_lanes_with_route_policy(pairs, shared, role, gain, site, route_policy)?;
    let search = PreparedSearch::new(gradients)?;
    Ok(NativeCausalLmBoundRoleOrigin {
        scorer: Arc::new(OriginScorer {
            pairs: pairs
                .iter()
                .map(|p| (p.first.clone(), p.second.clone(), p.tokens))
                .collect(),
            shared: shared.to_vec(),
            role: role.to_vec(),
            gain,
            site,
            route_policy,
            checks,
        }),
        search,
    })
}

impl NativeCausalLmBoundRoleOrigin {
    pub const DEFAULT_MAX_GRADIENT_VALUES: usize = 1_048_576;

    /// Check the retained gradient budget before extracting foreign parameter rows.
    pub fn admit_gradient_values(
        pairs: usize,
        role_values: usize,
        limit: usize,
    ) -> CausalLmResult<()> {
        admit_paired_role_bank(pairs, 0)?;
        let cells = pairs
            .checked_mul(2)
            .and_then(|n| n.checked_mul(role_values))
            .ok_or("bound role gradient count overflow")?;
        if cells > limit {
            return Err(format!(
                "bound role origin needs {cells} gradient values, limit is {limit}"
            )
            .into());
        }
        Ok(())
    }

    pub fn pair_count(&self) -> usize {
        self.scorer.pairs.len()
    }

    pub fn gradient_values(&self) -> usize {
        2 * self.pair_count() * self.scorer.role.len()
    }

    pub fn role_values(&self) -> usize {
        self.scorer.role_values()
    }

    /// Capture caller-supplied parameters for the bank's admitted application
    /// contract. Freezing does not run a proposal or assert it was accepted.
    pub fn freeze_role(&self, role: &[f32]) -> CausalLmResult<NativeCausalLmBoundRoleArtifact> {
        self.scorer.freeze_role(role)
    }

    pub fn route_policy(&self) -> CausalLmBoundRoleRoutePolicy {
        self.scorer.route_policy
    }

    pub fn first_search(&self) -> CausalLmRoleFirstSearch {
        CausalLmRoleFirstSearch::describe(self.search.first())
    }

    /// Compute only the requested fallback and new trials. The report's first
    /// search is historical; its counters include the work done at preparation.
    pub fn propose(
        &self,
        options: CausalLmRoleBacktrackOptions,
        fallback: CausalLmRoleDirectionFallback,
    ) -> CausalLmResult<CausalLmPairedRoleControlledStep> {
        options.validate()?;
        self.scorer.measure(options, &self.resolve(fallback)?)
    }

    /// Resolve one policy without scoring any candidate. The result shares
    /// the readout bank, but not the origin's normalized gradient storage.
    /// Explicit certificate capture can retain a bounded copy in the report.
    pub fn prepare_recovery(
        &self,
        fallback: CausalLmRoleDirectionFallback,
    ) -> CausalLmResult<NativeCausalLmBoundRoleRecovery> {
        let direction = self.resolve(fallback)?;
        Ok(NativeCausalLmBoundRoleRecovery::new(
            Arc::clone(&self.scorer),
            direction,
        ))
    }

    fn resolve(
        &self,
        fallback: CausalLmRoleDirectionFallback,
    ) -> CausalLmResult<ControlledDirection> {
        fallback.validate()?;
        fallback.admit_capture(self.gradient_values(), self.role_values())?;
        Ok(control(&self.search, fallback))
    }
}

impl OriginScorer {
    pub(super) fn role_values(&self) -> usize {
        self.role.len()
    }

    pub(super) fn freeze_role(
        &self,
        role: &[f32],
    ) -> CausalLmResult<NativeCausalLmBoundRoleArtifact> {
        NativeCausalLmBoundRoleArtifact::freeze(
            self.pairs.iter().map(|(a, _, _)| a),
            &self.shared,
            role,
            self.gain,
            self.site,
        )
    }

    pub(super) fn measure(
        &self,
        options: CausalLmRoleBacktrackOptions,
        direction: &ControlledDirection,
    ) -> CausalLmResult<CausalLmPairedRoleControlledStep> {
        guarded_controlled_step(
            &self.role,
            CommonStepOptions {
                schema: "spiraltorch.paired_bound_role_backtracked_step.v1",
                gain: self.gain,
                site: self.site,
                max_distance: options.max_distance,
            },
            options.max_trials,
            direction,
            self.checks.clone(),
            |i, candidate| self.score(i, candidate),
        )
    }

    pub(super) fn select(
        &self,
        radii: &[f64],
        direction: &ControlledDirection,
    ) -> CausalLmResult<CausalLmRoleRadiusSelection> {
        select_radius(
            &self.role,
            self.site,
            self.gain,
            direction,
            radii,
            &self.checks,
            |i, candidate| self.score(i, candidate),
        )
    }

    fn score(&self, i: usize, candidate: &[f32]) -> CausalLmResult<[[f64; 2]; 2]> {
        let (first, second, tokens) = &self.pairs[i];
        CausalLmBoundRolePair {
            first,
            second,
            tokens: *tokens,
        }
        .margin_logits(&self.shared, candidate, self.gain, self.site)
    }
}
