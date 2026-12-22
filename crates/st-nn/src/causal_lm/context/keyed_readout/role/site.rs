use super::*;

#[path = "backtrack.rs"]
mod backtrack;
#[path = "bound_artifact.rs"]
mod bound_artifact;
#[path = "bound_generation.rs"]
mod bound_generation;
#[path = "bound_prefix.rs"]
mod bound_prefix;
#[path = "bound_readout_identity.rs"]
mod bound_readout_identity;
#[path = "bound_role.rs"]
mod bound_role;
#[path = "bound_role_carrier.rs"]
mod bound_role_carrier;
#[path = "decision_landmarks.rs"]
mod decision_landmarks;
#[path = "source_plane.rs"]
mod source_plane;
#[path = "suffix_readout.rs"]
mod suffix_readout;
pub use bound_artifact::{
    delegation, CausalLmSpanBacktrackReport, CausalLmSpanBacktrackUpdate,
    CausalLmSpanCommandAxisReport, CausalLmSpanCommandAxisUpdate, CausalLmSpanCommandFitAnswer,
    CausalLmSpanCommandFitReport, CausalLmSpanCommandFitUpdate, CausalLmSpanCommandRiskAnswer,
    CausalLmSpanCommandRiskReport, CausalLmSpanCommandRiskUpdate, CausalLmSpanDecisionMarginReport,
    CausalLmSpanEligibilityDecision, CausalLmSpanEligibilityReport, CausalLmSpanFit,
    CausalLmSpanInventoryObservation, CausalLmSpanInventoryPolicy, CausalLmSpanKeyDecision,
    CausalLmSpanKeyFitPlan, CausalLmSpanKeyFitReport, CausalLmSpanKeyResidualPlan,
    CausalLmSpanLoss, CausalLmSpanMarkerCacheReport, CausalLmSpanMarkerWork,
    CausalLmSpanNullResidualReport, CausalLmSpanPolarFrameReport, CausalLmSpanQueryObservation,
    CausalLmSpanQueryPolicy, CausalLmSpanRadiusTrial, CausalLmSpanRankAdmissionDecision,
    CausalLmSpanRankAdmissionReport, CausalLmSpanResidualDecision, CausalLmSpanRivalPlan,
    CausalLmSpanRivalReport, CausalLmSpanRivalRow, CausalLmSpanStep, CausalLmSpanTrustObservation,
    CausalLmSpanUpdate, CausalLmSuffixAddressFit, CausalLmSuffixAddressStepReport,
    CausalLmSuffixCeFloor, CausalLmSuffixCeGate, CausalLmSuffixCeTrackStep,
    CausalLmSuffixCompetitionReport, CausalLmSuffixCompetitionScore, CausalLmSuffixMassGuardReport,
    CausalLmSuffixMassMetric, CausalLmSuffixMassProbe, CausalLmSuffixMassSearch,
    CausalLmSuffixMassSearchReport, CausalLmSuffixMassVisit, CausalLmSuffixModulationReport,
    CausalLmSuffixPairBiasReport, CausalLmSuffixPairBiasScore, CausalLmSuffixPairMarginReport,
    CausalLmSuffixPairMarginScore, CausalLmSuffixPairReduction, CausalLmSuffixPairingControl,
    CausalLmSuffixPairingPreflight, CausalLmSuffixPositionCredit, CausalLmSuffixReadoutReport,
    CausalLmSuffixReadoutUpdate, CausalLmSuffixViewCredit, NativeCausalLmPreparedPolarityQuery,
    NativeCausalLmSpanCommandFit, NativeCausalLmSpanCommandRiskFit, NativeCausalLmSpanFieldReader,
    NativeCausalLmSpanInventory, NativeCausalLmSpanKeySelector, NativeCausalLmSpanQueryGenerator,
    NativeCausalLmSpanTapDeployment, NativeCausalLmSuffixCeTrack, NativeCausalLmSuffixKeySwapPair,
    NativeCausalLmSuffixPositionPair,
};
pub use bound_role_carrier::CausalLmPrefixCueCarrier;
pub use decision_landmarks::{
    CausalLmCenteredDecisionPolicy, CausalLmDecisionBasis, CausalLmDecisionLandmarkPlan,
    CausalLmDecisionScope,
};
pub use source_plane::{CausalLmSourcePlanePolicy, CausalLmSourcePlaneScope};
#[path = "suffix_modulation.rs"]
mod suffix_modulation;
pub use suffix_modulation::CausalLmSuffixSignal;
pub use suffix_readout::{
    CausalLmSuffixKeyValueAssignment, CausalLmSuffixKeyValueInit, CausalLmSuffixReadoutMode,
};
#[path = "bound_role_companion.rs"]
mod bound_role_companion;
#[path = "bound_role_content.rs"]
mod bound_role_content;
#[path = "bound_role_rotation.rs"]
mod bound_role_rotation;
#[path = "bound_role_scoped_projection.rs"]
mod bound_role_scoped_projection;
#[path = "common_bank.rs"]
mod common_bank;
#[path = "common_direction.rs"]
mod common_direction;
#[path = "direction_control.rs"]
mod direction_control;
#[path = "direction_refinement.rs"]
mod direction_refinement;
#[path = "observed_header.rs"]
mod observed_header;
#[path = "paired_bank.rs"]
mod paired_bank;
#[path = "paired_step.rs"]
mod paired_step;
#[path = "prepared_origin.rs"]
mod prepared_origin;
#[path = "prepared_recovery.rs"]
mod prepared_recovery;
#[path = "prompt_history.rs"]
mod prompt_history;
pub use observed_header::CausalLmSuffixBoundKeys;
#[path = "radius_selection.rs"]
mod radius_selection;
#[path = "route_bank.rs"]
mod route_bank;
pub use backtrack::{
    CausalLmPairedRoleBacktrackedStep, CausalLmRoleBacktrackOptions, CausalLmRoleRadiusTrial,
    MAX_ROLE_RADIUS_TRIALS,
};
pub use bound_artifact::NativeCausalLmBoundRoleArtifact;
pub use bound_artifact::{
    CausalLmBoundRoleContentPrecision, CausalLmBoundRoleContentPrecisionArm,
    CausalLmBoundRoleContinuationFoil, CausalLmBoundRoleContinuationPlan,
    CausalLmBoundRoleContinuationReport, CausalLmBoundRoleContinuationStep,
    CausalLmBoundRoleContinuationTarget, CausalLmBoundRoleMatchReport, CausalLmBoundRoleMatchScore,
    CausalLmBoundRoleMatchUpdate, CausalLmBoundRoleNllAlternatives, CausalLmBoundRoleNllCase,
    CausalLmBoundRoleNllCheck, CausalLmBoundRoleNllPlan, CausalLmBoundRoleNllReport,
    CausalLmBoundRoleNllUpdate, CausalLmBoundRoleReleaseBankCase,
    CausalLmBoundRoleReleaseBankCaseReport, CausalLmBoundRoleReleaseBankObservation,
    CausalLmBoundRoleReleaseBankPlan, CausalLmBoundRoleReleaseBankReport,
    CausalLmBoundRoleReleaseBankUpdate, CausalLmBoundRoleReleaseCalibrationReport,
    CausalLmBoundRoleReleaseCalibrationStatus, CausalLmBoundRoleReleaseObservation,
    CausalLmBoundRoleReleasePlan, CausalLmBoundRoleReleaseReport, CausalLmBoundRoleReleaseUpdate,
    NativeCausalLmPreparedBoundRoleContinuation, NativeCausalLmPreparedBoundRoleMatch,
    NativeCausalLmPreparedBoundRoleReleaseBank,
};
pub use bound_artifact::{
    CausalLmBoundRoleDecisionGradient, CausalLmBoundRoleGradientComponents,
    CausalLmBoundRoleGradientTrials, CausalLmDecisionRivalTransition,
};
pub use bound_artifact::{
    CausalLmCenteredPairReport, CausalLmCenteredPairScore, CausalLmCenteredPairUpdate,
    CausalLmCrossedFirstReport, CausalLmCrossedFirstScore, CausalLmCrossedFirstUpdate,
    CausalLmCrossedPlaneFit, CausalLmCrossedPlaneReport, CausalLmCrossedPlaneScore,
    CausalLmCrossedPlaneUpdate, CausalLmDecisionLandmarkReport, CausalLmDecisionLandmarkScore,
    CausalLmDecisionLandmarkUpdate, CausalLmSourcePlaneObjective, CausalLmSourcePlaneReport,
    CausalLmSourcePlaneScore, CausalLmSourcePlaneUpdate, CausalLmSourceRadiusCohortReport,
    CausalLmSourceRadiusCohortUpdate, CausalLmSourceRadiusMember, CausalLmSourceRadiusReport,
    CausalLmSourceRadiusUpdate,
};
pub use bound_artifact::{
    CausalLmCreditWitness, CausalLmCreditWitnessComparison, CausalLmCreditWitnessScore,
    CausalLmSuccessorCreditChoice, CausalLmSuccessorCreditPolicy, CausalLmSuccessorCreditReport,
    CausalLmSuccessorCreditScore, CausalLmSuccessorCreditUpdate, CausalLmWitnessCreditReport,
    CausalLmWitnessCreditUpdate,
};
pub use bound_generation::{
    CausalLmBoundRoleGenerationConfig, CausalLmBoundRoleGenerationStep,
    CausalLmPreparedBoundRoleGenerationInterval, CausalLmPreparedBoundRoleRestore,
    NativeCausalLmBoundRoleGenerator,
};
#[path = "bound_role_release.rs"]
mod bound_role_release;
pub use bound_prefix::{NativeCausalLmBoundRolePrefix, NativeCausalLmPositionedRoleProbe};
pub use bound_role::{
    propose_paired_bound_role_backtracked_step, propose_paired_bound_role_common_step,
    propose_paired_bound_role_controlled_step, propose_paired_bound_role_refined_step,
    CausalLmBoundRolePair, CausalLmPairedRoleControlledStep, CausalLmPairedRoleRefinedStep,
    CausalLmRoleBinding, NativeCausalLmBoundRoleReadout, MAX_BOUND_ROLE_AXES,
    MAX_BOUND_ROLE_VALUES,
};
pub use bound_role_content::{CausalLmBoundRoleContentContrast, CausalLmBoundRoleContentSpace};
pub use bound_role_release::CausalLmBoundRoleRelease;
pub use common_bank::{
    propose_paired_role_common_step, propose_paired_role_common_step_with_route_policy,
    CausalLmPairedRoleCommonStatus, CausalLmPairedRoleCommonStep,
};
pub use direction_control::{CausalLmRoleDirectionFallback, CausalLmRoleFirstSearch};
pub use direction_refinement::{CausalLmRoleHullRefinement, CausalLmRoleRefinementStatus};
pub use paired_bank::{
    admit_paired_role_bank, propose_paired_role_bank_step,
    propose_paired_role_bank_step_with_route_policy, CausalLmPairedRoleBankCheck,
    CausalLmPairedRoleBankStatus, CausalLmPairedRoleBankStep, CausalLmRoleBankPair,
    MAX_PAIRED_ROLE_BANK_PAIRS,
};
pub use paired_step::{
    CausalLmPairedRoleDirection, CausalLmPairedRoleStep, CausalLmPairedRoleStepOptions,
    CausalLmPairedRoleStepStatus,
};
pub use prepared_origin::{
    prepare_paired_bound_role_origin, prepare_paired_bound_role_origin_with_route_policy,
    NativeCausalLmBoundRoleOrigin,
};
pub use prepared_recovery::NativeCausalLmBoundRoleRecovery;
pub use radius_selection::{CausalLmRoleRadiusObjective, CausalLmRoleRadiusSelection};
pub use route_bank::CausalLmBoundRoleRoutePolicy;

/// Where the prefix-derived displacement `s * role` enters the frozen readout.
/// Only the shared cue always goes through the keyed history.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CausalLmRoleSite {
    History,
    Residual,
    Normalized,
}

impl CausalLmRoleSite {
    pub fn from_name(name: &str) -> CausalLmResult<Self> {
        match name {
            "history" => Ok(Self::History),
            "residual" => Ok(Self::Residual),
            "normalized" => Ok(Self::Normalized),
            _ => Err("role site must be history, residual or normalized".into()),
        }
    }
}

/// Derivatives of the raw preferred-minus-alternative logit, not of a probability.
#[derive(Debug, Serialize)]
pub struct CausalLmRoleMarginGradient {
    pub site: CausalLmRoleSite,
    pub tokens: [usize; 2],
    /// Losslessly widened so JSON clients receive the same two f32 values as inference.
    pub logits: [f64; 2],
    pub margin: f64,
    pub shared_gradient: Vec<f64>,
    pub role_gradient: Vec<f64>,
}

fn shift(row: &mut Tensor, d: &[f32], s: f32) -> CausalLmResult<()> {
    if s != 0. && d.iter().any(|&x| x != 0.) {
        for (y, &x) in row.data_mut().iter_mut().zip(d) {
            if x != 0. {
                *y = x.mul_add(s, *y);
                if !y.is_finite() {
                    return Err("nonfinite shifted role readout".into());
                }
            }
        }
    }
    Ok(())
}

struct RoleProjection<'a> {
    query: Cow<'a, [f32]>,
    residual: Tensor,
}

impl NativeCausalLmKeyedReadout {
    fn normalized_role_row(&self, residual: &Tensor) -> CausalLmResult<Tensor> {
        Ok(self
            .model
            .final_norm
            .forward(residual, self.model.config.norm_epsilon)?)
    }

    fn role_project_at<'a>(
        &self,
        b: &'a [f32],
        d: &[f32],
        gain: f32,
        site: CausalLmRoleSite,
    ) -> CausalLmResult<(RoleProjection<'a>, Tensor)> {
        self.role_project_with_post_norm(b, d, gain, site, None)
    }

    fn role_project_with_post_norm<'a>(
        &self,
        b: &'a [f32],
        d: &[f32],
        gain: f32,
        site: CausalLmRoleSite,
        post: Option<(&[f32], f32)>,
    ) -> CausalLmResult<(RoleProjection<'a>, Tensor)> {
        let s = self.role_route()?.scale;
        if site == CausalLmRoleSite::History {
            if post.is_some() {
                return Err("post-norm displacement is not admitted on history roles".into());
            }
            let q = self.role_query(b, d)?;
            let (residual, logits) = self.project(&q, gain)?;
            return Ok((
                RoleProjection {
                    query: Cow::Owned(q),
                    residual,
                },
                logits,
            ));
        }
        if d.len() != self.width() || !d.iter().all(|x| x.is_finite()) {
            return Err("role must be a finite hidden-width vector".into());
        }
        let mut h = self.cued_row(b, gain)?;
        if site == CausalLmRoleSite::Residual {
            shift(&mut h, d, s)?;
        }
        let mut norm = self.normalized_role_row(&h)?;
        if site == CausalLmRoleSite::Normalized {
            shift(&mut norm, d, s)?;
        }
        if let Some((row, strength)) = post {
            shift(&mut norm, row, strength)?;
        }
        Ok((
            RoleProjection {
                query: Cow::Borrowed(b),
                residual: h,
            },
            self.head_logits(&norm)?,
        ))
    }

    /// Label-free inference. The role can query memory, shift the final residual,
    /// or shift the normalized row. Gain scales the history read, never a direct shift.
    pub fn role_cue_logits_at(
        &self,
        shared: &[f32],
        role: &[f32],
        gain: f32,
        site: CausalLmRoleSite,
    ) -> CausalLmResult<Vec<f32>> {
        Ok(self
            .role_project_at(shared, role, gain, site)?
            .1
            .data()
            .to_vec())
    }

    fn role_margin_logits(
        &self,
        shared: &[f32],
        role: &[f32],
        tokens: [usize; 2],
        gain: f32,
        site: CausalLmRoleSite,
    ) -> CausalLmResult<[f64; 2]> {
        let (_, z) = self.role_project_at(shared, role, gain, site)?;
        Ok(tokens.map(|i| f64::from(z.data()[i])))
    }

    fn paired_margin_lane(
        &self,
        shared: &[f32],
        role: &[f32],
        tokens: [usize; 2],
        gain: f32,
        site: CausalLmRoleSite,
    ) -> CausalLmResult<([f64; 2], Vec<f64>)> {
        self.paired_projected_margin_lane(
            self.role_project_at(shared, role, gain, site)?,
            tokens,
            gain,
            site,
        )
    }

    fn paired_projected_margin_lane(
        &self,
        (ctx, z): (RoleProjection<'_>, Tensor),
        tokens: [usize; 2],
        gain: f32,
        site: CausalLmRoleSite,
    ) -> CausalLmResult<([f64; 2], Vec<f64>)> {
        let logits = tokens.map(|i| f64::from(z.data()[i]));
        drop(z);
        let scale = f64::from(self.role_route()?.scale);
        let grad = self.role_only_pullback(&ctx, tokens, gain, scale, site)?;
        if !grad.iter().all(|g| g.is_finite()) {
            return Err("nonfinite paired role gradient".into());
        }
        Ok((logits, grad))
    }

    /// Differentiate a supervised contrast at the chosen forward operating point.
    /// Neither parameters nor the prepared prefix change; reuse the learned vectors in inference.
    pub fn role_cue_margin_gradient_at(
        &self,
        shared: &[f32],
        role: &[f32],
        tokens: [usize; 2],
        gain: f32,
        site: CausalLmRoleSite,
    ) -> CausalLmResult<CausalLmRoleMarginGradient> {
        paired_token_gap::validate(
            self.model.config.vocabulary,
            tokens,
            CausalLmPairedGapObjective::Rank,
        )?;
        let (p, z) = self.role_project_at(shared, role, gain, site)?;
        let logits = tokens.map(|i| f64::from(z.data()[i]));
        drop(z);
        let s = f64::from(self.role_route()?.scale);
        let (shared_gradient, role_gradient) = self.role_site_vjp(&p, tokens, gain, s, site, 1.)?;
        if !shared_gradient
            .iter()
            .chain(&role_gradient)
            .all(|x| x.is_finite())
        {
            return Err("nonfinite role site margin derivative".into());
        }
        Ok(CausalLmRoleMarginGradient {
            site,
            tokens,
            logits,
            margin: logits[0] - logits[1],
            shared_gradient,
            role_gradient,
        })
    }

    fn has_same_role_runtime(&self, other: &Self) -> bool {
        let (a, b) = (&self.model, &other.model);
        self.slot == other.slot
            && a.base_model_identity() == b.base_model_identity()
            && a.lora_artifact_id() == b.lora_artifact_id()
            && a.geometry_artifact_id() == b.geometry_artifact_id()
            && a.readout_accumulator == b.readout_accumulator
            && a.forward_storage == b.forward_storage
            && bound_artifact::CachedRolePack::of(a, self.use_existing_pack)
                == bound_artifact::CachedRolePack::of(b, other.use_existing_pack)
    }

    fn matched_role_scales(&self, other: &Self) -> CausalLmResult<[f64; 2]> {
        let (s, t) = (self.role_route()?, other.role_route()?);
        if s.selector != t.selector || !self.has_same_role_runtime(other) {
            return Err(
                "paired role cues need the same model, site, route and readout arithmetic".into(),
            );
        }
        Ok([s.scale, t.scale].map(f64::from))
    }

    /// Differentiate the paired objective at the same intervention used by
    /// `role_cue_logits_at`. Both prefixes stay frozen; only the external
    /// shared and role vectors receive gradients.
    #[allow(clippy::too_many_arguments)]
    pub fn paired_role_cue_gradient_at(
        &self,
        other: &Self,
        shared: &[f32],
        role: &[f32],
        tokens: [usize; 2],
        gain: f32,
        objective: CausalLmPairedGapObjective,
        site: CausalLmRoleSite,
    ) -> CausalLmResult<CausalLmRoleCueGradient<CausalLmPairedGapReport>> {
        let [s, t] = self.matched_role_scales(other)?;
        paired_token_gap::validate(self.model.config.vocabulary, tokens, objective)?;
        let lane = |r: &Self| -> CausalLmResult<_> {
            let (p, logits) = r.role_project_at(shared, role, gain, site)?;
            Ok((p, tokens.map(|i| logits.data()[i])))
        };
        let (first, z) = lane(self)?;
        let (second, w) = lane(other)?;
        let score = paired_token_gap::selected_score([z, w], tokens, objective)?;
        let [u, w] = paired_token_gap::training_seeds(&score)?;
        let (b1, d1) = self.role_site_vjp(&first, tokens, gain, s, site, u)?;
        let (b2, d2) = other.role_site_vjp(&second, tokens, gain, t, site, w)?;
        CausalLmRoleCueGradient::collect(
            score,
            b1.into_iter()
                .zip(b2)
                .zip(d1.into_iter().zip(d2))
                .map(|((x, y), (u, v))| (x + y, u + v)),
        )
    }

    fn role_only_pullback(
        &self,
        p: &RoleProjection<'_>,
        tokens: [usize; 2],
        gain: f32,
        scale: f64,
        site: CausalLmRoleSite,
    ) -> CausalLmResult<Vec<f64>> {
        if scale == 0. {
            return Ok(vec![0.; self.width()]);
        }
        let mut gradient = match site {
            CausalLmRoleSite::History => {
                self.gap_pullback(&p.query, &p.residual, gain, tokens, 1.)?
            }
            CausalLmRoleSite::Residual | CausalLmRoleSite::Normalized => {
                let head = self.gap_head_pullback(tokens, 1.)?;
                // Stop at the parameter's injection site; the frozen shared cue has no VJP.
                let local = if site == CausalLmRoleSite::Residual {
                    self.norm_pullback(&p.residual, &head)?
                } else {
                    head
                };
                local.data().iter().copied().map(f64::from).collect()
            }
        };
        gradient.iter_mut().for_each(|g| *g *= scale);
        Ok(gradient)
    }

    fn role_site_vjp(
        &self,
        p: &RoleProjection<'_>,
        tokens: [usize; 2],
        gain: f32,
        s: f64,
        site: CausalLmRoleSite,
        seed: f32,
    ) -> CausalLmResult<(Vec<f64>, Vec<f64>)> {
        if site == CausalLmRoleSite::History {
            let db = self.gap_pullback(&p.query, &p.residual, gain, tokens, seed)?;
            let dd = db.iter().map(|&g| s * g).collect();
            return Ok((db, dd));
        }
        let zeros = || vec![0.; self.width()];
        if seed == 0. || (gain == 0. && s == 0.) {
            return Ok((zeros(), zeros()));
        }
        let head = self.gap_head_pullback(tokens, seed)?;
        let routed = |t: &Tensor| t.data().iter().map(|&u| s * f64::from(u)).collect();
        if gain == 0. && site == CausalLmRoleSite::Normalized {
            return Ok((zeros(), routed(&head)));
        }
        let residual = self.norm_pullback(&p.residual, &head)?;
        let db = if gain == 0. {
            zeros()
        } else {
            self.history_pullback(&p.query, &residual, gain)?
        };
        let dd = if s == 0. {
            zeros()
        } else {
            match site {
                CausalLmRoleSite::History => unreachable!(),
                CausalLmRoleSite::Residual => routed(&residual),
                CausalLmRoleSite::Normalized => routed(&head),
            }
        };
        Ok((db, dd))
    }
}
