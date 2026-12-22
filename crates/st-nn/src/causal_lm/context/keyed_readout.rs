use super::*;
use std::borrow::Cow;
mod axis_fit;
pub(in crate::causal_lm) mod expansion;
mod role;
pub use axis_fit::{CausalLmCueAxisCandidate, CausalLmCueAxisFit, CausalLmCueAxisOptions};
pub use role::{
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
    CausalLmNormalizedRoleContrast, CausalLmPairedRoleBacktrackedStep, CausalLmPairedRoleBankCheck,
    CausalLmPairedRoleBankStatus, CausalLmPairedRoleBankStep, CausalLmPairedRoleCommonStatus,
    CausalLmPairedRoleCommonStep, CausalLmPairedRoleControlledStep, CausalLmPairedRoleDirection,
    CausalLmPairedRoleRefinedStep, CausalLmPairedRoleStep, CausalLmPairedRoleStepOptions,
    CausalLmPairedRoleStepStatus, CausalLmPrefixCueCarrier,
    CausalLmPreparedBoundRoleGenerationInterval, CausalLmPreparedBoundRoleRestore,
    CausalLmRoleBacktrackOptions, CausalLmRoleBankPair, CausalLmRoleBinding,
    CausalLmRoleCueGradient, CausalLmRoleDirectionFallback, CausalLmRoleFirstSearch,
    CausalLmRoleHullRefinement, CausalLmRoleMarginGradient, CausalLmRoleMarginProposal,
    CausalLmRoleRadiusObjective, CausalLmRoleRadiusSelection, CausalLmRoleRadiusTrial,
    CausalLmRoleRefinementStatus, CausalLmRoleSite, CausalLmSourcePlaneObjective,
    CausalLmSourcePlanePolicy, CausalLmSourcePlaneReport, CausalLmSourcePlaneScope,
    CausalLmSourcePlaneScore, CausalLmSourcePlaneUpdate, CausalLmSourceRadiusCohortReport,
    CausalLmSourceRadiusCohortUpdate, CausalLmSourceRadiusMember, CausalLmSourceRadiusReport,
    CausalLmSourceRadiusUpdate, NativeCausalLmBoundRoleArtifact, NativeCausalLmBoundRoleGenerator,
    NativeCausalLmBoundRoleOrigin, NativeCausalLmBoundRolePrefix, NativeCausalLmBoundRoleReadout,
    NativeCausalLmBoundRoleRecovery, NativeCausalLmPositionedRoleProbe,
    NativeCausalLmPreparedBoundRoleContinuation, NativeCausalLmPreparedBoundRoleMatch,
    NativeCausalLmPreparedBoundRoleReleaseBank, NativeCausalLmSuffixPositionPair,
    MAX_BOUND_ROLE_AXES, MAX_BOUND_ROLE_VALUES, MAX_PAIRED_ROLE_BANK_PAIRS, MAX_ROLE_RADIUS_TRIALS,
};
pub use role::{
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
pub use role::{
    CausalLmBoundRoleDecisionGradient, CausalLmBoundRoleGradientComponents,
    CausalLmBoundRoleGradientTrials, CausalLmDecisionRivalTransition,
};
pub use role::{
    CausalLmCreditWitness, CausalLmCreditWitnessComparison, CausalLmCreditWitnessScore,
    CausalLmSuccessorCreditChoice, CausalLmSuccessorCreditPolicy, CausalLmSuccessorCreditReport,
    CausalLmSuccessorCreditScore, CausalLmSuccessorCreditUpdate, CausalLmWitnessCreditReport,
    CausalLmWitnessCreditUpdate,
};
mod token_route;
pub use token_route::{CausalLmPreparedCueRoute, CausalLmTokenCueRoute};

/// How a prepared input coordinate scales the cue *before* the nonlinear history read.
#[derive(Clone, Copy, Debug, Default)]
pub enum CausalLmCueResponse {
    #[default]
    Coordinate,
    /// Use only the side of the bisector, with a caller-supplied radius in [0, 1].
    Polarity { radius: f64 },
}

/// An opt-in read head at the final residual. Beyond the normal KV/geometry cache
/// it keeps one terminal hidden row and, for a token route, one frozen multiplier.
pub struct NativeCausalLmKeyedReadout {
    model: NativeCausalLm,
    branch: KvBranch,
    last: Tensor,
    slot: (usize, usize),
    kv_limit: usize,
    use_existing_pack: bool,
    route: Option<CausalLmPreparedCueRoute>,
}

#[derive(Debug, Serialize)]
pub struct CausalLmCueTokenGradient {
    pub score: TargetClassScore,
    pub cue_gradient: Vec<f32>,
}

struct ReadoutAdmission {
    slot: (usize, usize),
    kv_limit: usize,
    ids: usize,
}

impl NativeCausalLm {
    fn keyed_readout_slot(&self, path: &str) -> CausalLmResult<(usize, usize)> {
        let slot = self
            .geometry_history_slot(path)
            .ok_or("invalid decoder geometry site")?;
        if self
            .runtime_at(path)
            .map(|r| r.cache_kind(path))
            .transpose()?
            != Some(GeometryCacheKind::KeyedTransport)
        {
            return Err("keyed readout requires a keyed transport at the selected site".into());
        }
        Ok(slot)
    }

    /// Admit the prompt and all persistent numeric state before extracting caller-owned IDs.
    pub fn keyed_readout_input_count(
        &self,
        path: &str,
        steps: usize,
        cap: usize,
    ) -> CausalLmResult<usize> {
        self.readout_admission(path, steps, cap, None)
            .map(|a| a.ids)
    }

    pub fn token_routed_readout_input_count(
        &self,
        path: &str,
        steps: usize,
        cap: usize,
        route: CausalLmTokenCueRoute,
    ) -> CausalLmResult<usize> {
        self.readout_admission(path, steps, cap, Some(route))
            .map(|a| a.ids)
    }

    fn readout_kv_limit(&self, cap: usize, routed: bool) -> CausalLmResult<usize> {
        if cap > isize::MAX as usize / 4 {
            return Err("unaddressable keyed readout cache budget".into());
        }
        cap.checked_sub(self.config.width)
            .and_then(|v| v.checked_sub(usize::from(routed)))
            .ok_or_else(|| "keyed readout needs a terminal row and its routing state".into())
    }

    fn readout_admission(
        &self,
        path: &str,
        steps: usize,
        cap: usize,
        route: Option<CausalLmTokenCueRoute>,
    ) -> CausalLmResult<ReadoutAdmission> {
        let slot = self.keyed_readout_slot(path)?;
        if let Some(r) = route {
            r.admit(steps, self.config.vocabulary)?;
        }
        let ordinary = self.readout_kv_limit(cap, route.is_some())?;
        Ok(ReadoutAdmission {
            slot,
            kv_limit: ordinary,
            ids: self.context_prefill_count(steps, ordinary)?,
        })
    }

    pub fn prepare_keyed_readout(
        &self,
        path: &str,
        ids: &[usize],
        cap: usize,
    ) -> CausalLmResult<NativeCausalLmKeyedReadout> {
        self.prepare_readout(path, ids, cap, None)
    }

    /// Choose a multiplier for the external cue from a prefix token, never a target.
    pub fn prepare_token_routed_readout(
        &self,
        path: &str,
        ids: &[usize],
        cap: usize,
        route: CausalLmTokenCueRoute,
    ) -> CausalLmResult<NativeCausalLmKeyedReadout> {
        self.prepare_readout(path, ids, cap, Some(route))
    }

    fn prepare_readout(
        &self,
        path: &str,
        ids: &[usize],
        cap: usize,
        selector: Option<CausalLmTokenCueRoute>,
    ) -> CausalLmResult<NativeCausalLmKeyedReadout> {
        let ReadoutAdmission { slot, kv_limit, .. } =
            self.readout_admission(path, ids.len(), cap, selector)?;
        let route = selector.map(|r| r.prepare(self, ids)).transpose()?;
        let (branch, h) =
            NativeCausalLmContext::prefill_hidden(self, ids, kv_limit, LastBlockWork::Full)?;
        NativeCausalLmKeyedReadout::finish(
            self,
            branch,
            h,
            slot,
            kv_limit,
            self.backward_head.get().is_some_and(Result::is_ok),
            route,
        )
    }
}

impl NativeCausalLmKeyedReadout {
    fn finish(
        model: &NativeCausalLm,
        branch: KvBranch,
        hidden: Option<Tensor>,
        slot: (usize, usize),
        kv_limit: usize,
        use_existing_pack: bool,
        route: Option<CausalLmPreparedCueRoute>,
    ) -> CausalLmResult<Self> {
        let h = hidden.ok_or("missing terminal keyed readout row")?;
        let last = if h.shape().0 == 1 {
            h
        } else {
            h.gather_rows(&[h.shape().0 - 1])?
        };
        if !last.data().iter().all(|v| v.is_finite()) {
            return Err("non-finite terminal hidden state".into());
        }
        let prepared = Self {
            model: model.clone(),
            branch,
            last,
            slot,
            kv_limit,
            use_existing_pack,
            route,
        };
        prepared.history()?;
        Ok(prepared)
    }

    fn history(&self) -> CausalLmResult<&KeyedTransportState> {
        match self
            .branch
            .blocks
            .get(self.slot.0)
            .and_then(|b| b.history.get(self.slot.1))
            .and_then(Option::as_ref)
        {
            Some(GeometryHistory::KeyedTransport(state)) => Ok(state),
            _ => Err("missing prepared keyed readout history".into()),
        }
    }
    pub fn width(&self) -> usize {
        self.last.shape().1
    }
    pub fn token_count(&self) -> usize {
        self.branch.steps
    }
    pub fn cache_values(&self) -> usize {
        block_cache_values(&self.branch.blocks) + self.width() + usize::from(self.route.is_some())
    }
    /// None for an ordinary shared cue. Suffix forks inherit the original observation.
    pub fn cue_route(&self) -> Option<CausalLmPreparedCueRoute> {
        self.route
    }

    pub fn cue_multiplier(&self, response: CausalLmCueResponse) -> CausalLmResult<f32> {
        match response {
            CausalLmCueResponse::Coordinate => Ok(self.route.map_or(1., |r| r.scale)),
            CausalLmCueResponse::Polarity { radius } => {
                if !(0.0..=1.0).contains(&radius) {
                    return Err("polarity radius must be finite and in [0, 1]".into());
                }
                let s = self
                    .route
                    .ok_or("polarity requires a token-routed readout")?
                    .scale;
                let r = radius as f32;
                // f32::signum maps signed zeros to +/-1; neither side owns the bisector.
                Ok(if s == 0. || r == 0. {
                    0.
                } else {
                    r.copysign(s)
                })
            }
        }
    }

    fn effective_cue<'a>(&self, cue: &'a [f32], scale: f32) -> CausalLmResult<Cow<'a, [f32]>> {
        if scale == 1. {
            return Ok(Cow::Borrowed(cue));
        }
        if cue.len() != self.width() {
            return Err("cue route requires exactly one hidden-width vector".into());
        }
        Ok(Cow::Owned(cue.iter().map(|&v| v * scale).collect()))
    }
    pub fn suffix_input_count(&self, added: usize) -> CausalLmResult<usize> {
        checked_suffix_end(&self.model, self.token_count(), added, self.kv_limit)?;
        Ok(added)
    }
    pub fn with_suffix(&self, ids: &[usize]) -> CausalLmResult<Self> {
        let (branch, h) = NativeCausalLmContext::suffix_hidden_for(
            &self.model,
            self.kv_limit,
            self.branch.prefix(),
            ids,
            None,
            LastBlockWork::Full,
        )?;
        Self::finish(
            &self.model,
            branch,
            h,
            self.slot,
            self.kv_limit,
            self.use_existing_pack,
            self.route,
        )
    }

    fn cued_row(&self, cue: &[f32], gain: f32) -> CausalLmResult<Tensor> {
        let row = self.history()?.cued_residual(self.last.data(), cue, gain)?;
        Ok(Tensor::from_vec(1, self.width(), row)?)
    }

    fn head_logits(&self, norm: &Tensor) -> CausalLmResult<Tensor> {
        // A first gradient can initialize the optional backward pack. It must not
        // change this already-prepared readout's forward traversal or its forks.
        let pack = if self.use_existing_pack {
            self.model.backward_head.get().and_then(|p| p.as_ref().ok())
        } else {
            None
        };
        let logits = self.model.project_readout_rows(norm, 1, pack)?;
        if logits.data().iter().any(|v| !v.is_finite()) {
            return Err("non-finite keyed readout logits".into());
        }
        Ok(logits)
    }

    fn project(&self, cue: &[f32], gain: f32) -> CausalLmResult<(Tensor, Tensor)> {
        let h = self.cued_row(cue, gain)?;
        let norm = self
            .model
            .final_norm
            .forward(&h, self.model.config.norm_epsilon)?;
        Ok((h, self.head_logits(&norm)?))
    }

    /// Vocabulary logits of h_last + gain*(read(s*cue)-read(0)), after final LN.
    /// The shared readout uses s=1; a routed readout freezes s from the prefix.
    pub fn logits(&self, cue: &[f32], gain: f32) -> CausalLmResult<Vec<f32>> {
        self.logits_with_response(cue, gain, CausalLmCueResponse::Coordinate)
    }

    pub fn logits_with_response(
        &self,
        cue: &[f32],
        gain: f32,
        response: CausalLmCueResponse,
    ) -> CausalLmResult<Vec<f32>> {
        let scale = self.cue_multiplier(response)?;
        Ok(self
            .project(&self.effective_cue(cue, scale)?, gain)?
            .1
            .data()
            .to_vec())
    }

    /// Full-vocabulary next-token NLL; only the external cue is differentiated.
    pub fn token_nll_gradient(
        &self,
        cue: &[f32],
        target: usize,
        gain: f32,
    ) -> CausalLmResult<CausalLmCueTokenGradient> {
        self.token_nll_gradient_with_response(cue, target, gain, CausalLmCueResponse::Coordinate)
    }

    pub fn token_nll_gradient_with_response(
        &self,
        cue: &[f32],
        target: usize,
        gain: f32,
        response: CausalLmCueResponse,
    ) -> CausalLmResult<CausalLmCueTokenGradient> {
        TargetClassScore::validate_domain(self.model.config.vocabulary, target)?;
        let scale = self.cue_multiplier(response)?;
        let cue = self.effective_cue(cue, scale)?;
        let (h, logits) = self.project(&cue, gain)?;
        let score = TargetClassScore::from_logits(logits.data(), target)?;
        let pullback_scale = f64::from(gain) * f64::from(scale);
        let cue_gradient = if pullback_scale == 0. {
            vec![0.; self.width()]
        } else {
            let seed = logits.cross_entropy_with_logits_backward(
                &[i64::try_from(target)?],
                Default::default(),
                &Tensor::from_vec(1, 1, vec![1.])?,
            )?;
            let residual = self.residual_pullback(&h, &seed)?;
            self.history()?
                .scaled_cue_vjp(&cue, residual.data(), pullback_scale)?
        };
        Ok(CausalLmCueTokenGradient {
            score,
            cue_gradient,
        })
    }

    fn residual_pullback(&self, h: &Tensor, seed: &Tensor) -> CausalLmResult<Tensor> {
        let norm = self.head_pullback(seed)?;
        self.norm_pullback(h, &norm)
    }

    fn head_pullback(&self, seed: &Tensor) -> CausalLmResult<Tensor> {
        self.model
            .vocabulary_head_pullback_as(seed, self.model.readout_accumulator.backward_precision())
    }

    fn norm_pullback(&self, h: &Tensor, norm: &Tensor) -> CausalLmResult<Tensor> {
        Ok(h.layer_norm_input_backward(
            &self.model.final_norm.gamma,
            norm,
            self.model.config.norm_epsilon,
        )?)
    }
}
