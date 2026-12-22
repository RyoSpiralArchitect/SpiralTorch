//! A shared history cue plus a route-conditioned displacement.
use super::*;
use crate::causal_lm::paired_token_gap;
mod contrast;
mod margin;
mod site;
pub use contrast::CausalLmNormalizedRoleContrast;
pub use margin::CausalLmRoleMarginProposal;
pub use site::{
    admit_paired_role_bank, prepare_paired_bound_role_origin,
    prepare_paired_bound_role_origin_with_route_policy, propose_paired_bound_role_backtracked_step,
    propose_paired_bound_role_common_step, propose_paired_bound_role_controlled_step,
    propose_paired_bound_role_refined_step, propose_paired_role_bank_step,
    propose_paired_role_bank_step_with_route_policy, propose_paired_role_common_step,
    propose_paired_role_common_step_with_route_policy, CausalLmBoundRoleContentContrast,
    CausalLmBoundRoleContentPrecision, CausalLmBoundRoleContentPrecisionArm,
    CausalLmBoundRoleContentSpace, CausalLmBoundRoleContinuationFoil,
    CausalLmBoundRoleContinuationPlan, CausalLmBoundRoleContinuationReport,
    CausalLmBoundRoleContinuationStep, CausalLmBoundRoleContinuationTarget,
    CausalLmBoundRoleGenerationConfig, CausalLmBoundRoleGenerationStep,
    CausalLmBoundRoleMatchReport, CausalLmBoundRoleMatchScore, CausalLmBoundRoleMatchUpdate,
    CausalLmBoundRoleNllAlternatives, CausalLmBoundRoleNllCase, CausalLmBoundRoleNllCheck,
    CausalLmBoundRoleNllPlan, CausalLmBoundRoleNllReport, CausalLmBoundRoleNllUpdate,
    CausalLmBoundRolePair, CausalLmBoundRoleRelease, CausalLmBoundRoleReleaseBankCase,
    CausalLmBoundRoleReleaseBankCaseReport, CausalLmBoundRoleReleaseBankObservation,
    CausalLmBoundRoleReleaseBankPlan, CausalLmBoundRoleReleaseBankReport,
    CausalLmBoundRoleReleaseBankUpdate, CausalLmBoundRoleReleaseCalibrationReport,
    CausalLmBoundRoleReleaseCalibrationStatus, CausalLmBoundRoleReleaseObservation,
    CausalLmBoundRoleReleasePlan, CausalLmBoundRoleReleaseReport, CausalLmBoundRoleReleaseUpdate,
    CausalLmBoundRoleRoutePolicy, CausalLmCenteredDecisionPolicy, CausalLmCenteredPairReport,
    CausalLmCenteredPairScore, CausalLmCenteredPairUpdate, CausalLmCrossedFirstReport,
    CausalLmCrossedFirstScore, CausalLmCrossedFirstUpdate, CausalLmCrossedPlaneFit,
    CausalLmCrossedPlaneReport, CausalLmCrossedPlaneScore, CausalLmCrossedPlaneUpdate,
    CausalLmDecisionBasis, CausalLmDecisionLandmarkPlan, CausalLmDecisionLandmarkReport,
    CausalLmDecisionLandmarkScore, CausalLmDecisionLandmarkUpdate, CausalLmDecisionScope,
    CausalLmPairedRoleBacktrackedStep, CausalLmPairedRoleBankCheck, CausalLmPairedRoleBankStatus,
    CausalLmPairedRoleBankStep, CausalLmPairedRoleCommonStatus, CausalLmPairedRoleCommonStep,
    CausalLmPairedRoleControlledStep, CausalLmPairedRoleDirection, CausalLmPairedRoleRefinedStep,
    CausalLmPairedRoleStep, CausalLmPairedRoleStepOptions, CausalLmPairedRoleStepStatus,
    CausalLmPrefixCueCarrier, CausalLmPreparedBoundRoleGenerationInterval,
    CausalLmPreparedBoundRoleRestore, CausalLmRoleBacktrackOptions, CausalLmRoleBankPair,
    CausalLmRoleBinding, CausalLmRoleDirectionFallback, CausalLmRoleFirstSearch,
    CausalLmRoleHullRefinement, CausalLmRoleMarginGradient, CausalLmRoleRadiusObjective,
    CausalLmRoleRadiusSelection, CausalLmRoleRadiusTrial, CausalLmRoleRefinementStatus,
    CausalLmRoleSite, CausalLmSourcePlaneObjective, CausalLmSourcePlanePolicy,
    CausalLmSourcePlaneReport, CausalLmSourcePlaneScope, CausalLmSourcePlaneScore,
    CausalLmSourcePlaneUpdate, CausalLmSourceRadiusCohortReport, CausalLmSourceRadiusCohortUpdate,
    CausalLmSourceRadiusMember, CausalLmSourceRadiusReport, CausalLmSourceRadiusUpdate,
    NativeCausalLmBoundRoleArtifact, NativeCausalLmBoundRoleGenerator,
    NativeCausalLmBoundRoleOrigin, NativeCausalLmBoundRolePrefix, NativeCausalLmBoundRoleReadout,
    NativeCausalLmBoundRoleRecovery, NativeCausalLmPositionedRoleProbe,
    NativeCausalLmPreparedBoundRoleContinuation, NativeCausalLmPreparedBoundRoleMatch,
    NativeCausalLmPreparedBoundRoleReleaseBank, NativeCausalLmSuffixPositionPair,
    MAX_BOUND_ROLE_AXES, MAX_BOUND_ROLE_VALUES, MAX_PAIRED_ROLE_BANK_PAIRS, MAX_ROLE_RADIUS_TRIALS,
};
pub use site::{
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
    CausalLmSuffixBoundKeys, CausalLmSuffixCeFloor, CausalLmSuffixCeGate,
    CausalLmSuffixCeTrackStep, CausalLmSuffixCompetitionReport, CausalLmSuffixCompetitionScore,
    CausalLmSuffixKeyValueAssignment, CausalLmSuffixKeyValueInit, CausalLmSuffixMassGuardReport,
    CausalLmSuffixMassMetric, CausalLmSuffixMassProbe, CausalLmSuffixMassSearch,
    CausalLmSuffixMassSearchReport, CausalLmSuffixMassVisit, CausalLmSuffixModulationReport,
    CausalLmSuffixPairBiasReport, CausalLmSuffixPairBiasScore, CausalLmSuffixPairMarginReport,
    CausalLmSuffixPairMarginScore, CausalLmSuffixPairReduction, CausalLmSuffixPairingControl,
    CausalLmSuffixPairingPreflight, CausalLmSuffixPositionCredit, CausalLmSuffixReadoutMode,
    CausalLmSuffixReadoutReport, CausalLmSuffixReadoutUpdate, CausalLmSuffixSignal,
    CausalLmSuffixViewCredit, NativeCausalLmPreparedPolarityQuery, NativeCausalLmSpanCommandFit,
    NativeCausalLmSpanCommandRiskFit, NativeCausalLmSpanFieldReader, NativeCausalLmSpanInventory,
    NativeCausalLmSpanKeySelector, NativeCausalLmSpanQueryGenerator,
    NativeCausalLmSpanTapDeployment, NativeCausalLmSuffixCeTrack, NativeCausalLmSuffixKeySwapPair,
};
pub use site::{
    CausalLmBoundRoleDecisionGradient, CausalLmBoundRoleGradientComponents,
    CausalLmBoundRoleGradientTrials, CausalLmDecisionRivalTransition,
};
pub use site::{
    CausalLmCreditWitness, CausalLmCreditWitnessComparison, CausalLmCreditWitnessScore,
    CausalLmSuccessorCreditChoice, CausalLmSuccessorCreditPolicy, CausalLmSuccessorCreditReport,
    CausalLmSuccessorCreditScore, CausalLmSuccessorCreditUpdate, CausalLmWitnessCreditReport,
    CausalLmWitnessCreditUpdate,
};

#[derive(Debug, Serialize)]
pub struct CausalLmRoleCueGradient<S> {
    pub score: S,
    pub shared_gradient: Vec<f32>,
    pub role_gradient: Vec<f32>,
}

impl<S> CausalLmRoleCueGradient<S> {
    fn collect(score: S, lanes: impl Iterator<Item = (f64, f64)>) -> CausalLmResult<Self> {
        let (shared_gradient, role_gradient): (Vec<_>, Vec<_>) =
            lanes.map(|(b, d)| (b as f32, d as f32)).unzip();
        if !shared_gradient
            .iter()
            .chain(&role_gradient)
            .all(|x| x.is_finite())
        {
            return Err("role cue gradient exceeds finite f32".into());
        }
        Ok(Self {
            score,
            shared_gradient,
            role_gradient,
        })
    }
}

impl NativeCausalLmKeyedReadout {
    fn role_route(&self) -> CausalLmResult<CausalLmPreparedCueRoute> {
        self.route
            .ok_or_else(|| "role cues require a token-routed readout".into())
    }

    fn role_query(&self, shared: &[f32], role: &[f32]) -> CausalLmResult<Vec<f32>> {
        let s = self.role_route()?.scale;
        if shared.len() != self.width() || role.len() != self.width() {
            return Err("both role cue vectors must have hidden width".into());
        }
        let q: Vec<_> = shared
            .iter()
            .zip(role)
            .map(|(&b, &d)| d.mul_add(s, b))
            .collect();
        if !q.iter().all(|x| x.is_finite()) {
            return Err("non-finite shared-plus-role cue".into());
        }
        Ok(q)
    }

    /// Inference from one prefix. The input marker chooses s; no candidate IDs or labels are read.
    pub fn role_cue_logits(
        &self,
        shared: &[f32],
        role: &[f32],
        gain: f32,
    ) -> CausalLmResult<Vec<f32>> {
        let q = self.role_query(shared, role)?;
        Ok(self.project(&q, gain)?.1.data().to_vec())
    }

    fn role_lane_vjp(
        &self,
        q: &[f32],
        h: &Tensor,
        gain: f32,
        seed: &Tensor,
    ) -> CausalLmResult<Vec<f64>> {
        if gain == 0. || seed.data().iter().all(|x| *x == 0.) {
            return Ok(vec![0.; self.width()]);
        }
        let residual = self.residual_pullback(h, seed)?;
        self.history_pullback(q, &residual, gain)
    }

    fn history_pullback(
        &self,
        q: &[f32],
        residual: &Tensor,
        gain: f32,
    ) -> CausalLmResult<Vec<f64>> {
        let mut dx = Vec::with_capacity(self.width());
        self.history()?
            .visit_scaled_cue_vjp(q, residual.data(), f64::from(gain), |v| dx.push(v))?;
        Ok(dx)
    }

    /// Full-vocabulary CE control, differentiated only into the two external vectors.
    pub fn role_cue_nll_gradient(
        &self,
        shared: &[f32],
        role: &[f32],
        target: usize,
        gain: f32,
    ) -> CausalLmResult<CausalLmRoleCueGradient<TargetClassScore>> {
        TargetClassScore::validate_domain(self.model.config.vocabulary, target)?;
        let s = f64::from(self.role_route()?.scale);
        let q = self.role_query(shared, role)?;
        let (h, z) = self.project(&q, gain)?;
        let score = TargetClassScore::from_logits(z.data(), target)?;
        let seed = z.cross_entropy_with_logits_backward(
            &[i64::try_from(target)?],
            Default::default(),
            &Tensor::from_vec(1, 1, vec![1.])?,
        )?;
        let g = self.role_lane_vjp(&q, &h, gain, &seed)?;
        CausalLmRoleCueGradient::collect(score, g.into_iter().map(|x| (x, s * x)))
    }

    fn gap_pullback(
        &self,
        q: &[f32],
        h: &Tensor,
        gain: f32,
        tokens: [usize; 2],
        seed: f32,
    ) -> CausalLmResult<Vec<f64>> {
        if seed == 0. || gain == 0. {
            return Ok(vec![0.; self.width()]);
        }
        let head = self.gap_head_pullback(tokens, seed)?;
        self.history_pullback(q, &self.norm_pullback(h, &head)?, gain)
    }

    // Ordered IDs have already been validated by the public objective.
    fn gap_head_pullback(&self, [a, b]: [usize; 2], seed: f32) -> CausalLmResult<Tensor> {
        let entries = if a < b {
            [(a, seed), (b, -seed)]
        } else {
            [(b, -seed), (a, seed)]
        };
        self.model.vocabulary_head_pullback_indexed(&entries)
    }

    /// Train one shared and one role vector against opposite token choices without decoding again.
    /// Callers supply the matched prefixes; the readouts verify their snapshot, site and input axis,
    /// not that the text differs only by instruction. Each lane keeps its own KV/history.
    pub fn paired_role_cue_gradient(
        &self,
        other: &Self,
        shared: &[f32],
        role: &[f32],
        tokens: [usize; 2],
        gain: f32,
        objective: CausalLmPairedGapObjective,
    ) -> CausalLmResult<CausalLmRoleCueGradient<CausalLmPairedGapReport>> {
        self.paired_role_cue_gradient_at(
            other,
            shared,
            role,
            tokens,
            gain,
            objective,
            CausalLmRoleSite::History,
        )
    }
}
