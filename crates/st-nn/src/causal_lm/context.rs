//! Owned single-sequence KV state. Frozen model and adapters travel with the cache.
//! Updates are built separately and published only after successful execution.
use super::*;
use crate::geometry_runtime::{
    DampedTransportState, GeometryCacheKind, GeometrySequenceDependency, KeyedTransportState,
    TransportState,
};
use st_kernel_contracts::attention::attention_key_lag_reference;

mod chunked;
mod router;
pub use chunked::{CausalLmChunkedPrefillLimits, CausalLmChunkedPrefillPlan};
pub use router::{
    CausalLmRouterSuffix, NativeCausalLmRouterContext, QueryGeometryBlendContext,
    QueryGeometryContext,
};
mod keyed_readout;
pub(super) use keyed_readout::expansion::Partials as AnswerCost;
pub use keyed_readout::{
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
    CausalLmCueAxisCandidate, CausalLmCueAxisFit, CausalLmCueAxisOptions, CausalLmCueResponse,
    CausalLmCueTokenGradient, CausalLmDecisionBasis, CausalLmDecisionLandmarkPlan,
    CausalLmDecisionLandmarkReport, CausalLmDecisionLandmarkScore, CausalLmDecisionLandmarkUpdate,
    CausalLmDecisionScope, CausalLmNormalizedRoleContrast, CausalLmPairedRoleBacktrackedStep,
    CausalLmPairedRoleBankCheck, CausalLmPairedRoleBankStatus, CausalLmPairedRoleBankStep,
    CausalLmPairedRoleCommonStatus, CausalLmPairedRoleCommonStep, CausalLmPairedRoleControlledStep,
    CausalLmPairedRoleDirection, CausalLmPairedRoleRefinedStep, CausalLmPairedRoleStep,
    CausalLmPairedRoleStepOptions, CausalLmPairedRoleStepStatus, CausalLmPrefixCueCarrier,
    CausalLmPreparedBoundRoleGenerationInterval, CausalLmPreparedBoundRoleRestore,
    CausalLmPreparedCueRoute, CausalLmRoleBacktrackOptions, CausalLmRoleBankPair,
    CausalLmRoleBinding, CausalLmRoleCueGradient, CausalLmRoleDirectionFallback,
    CausalLmRoleFirstSearch, CausalLmRoleHullRefinement, CausalLmRoleMarginGradient,
    CausalLmRoleMarginProposal, CausalLmRoleRadiusObjective, CausalLmRoleRadiusSelection,
    CausalLmRoleRadiusTrial, CausalLmRoleRefinementStatus, CausalLmRoleSite,
    CausalLmSourcePlaneObjective, CausalLmSourcePlanePolicy, CausalLmSourcePlaneReport,
    CausalLmSourcePlaneScope, CausalLmSourcePlaneScore, CausalLmSourcePlaneUpdate,
    CausalLmSourceRadiusCohortReport, CausalLmSourceRadiusCohortUpdate, CausalLmSourceRadiusMember,
    CausalLmSourceRadiusReport, CausalLmSourceRadiusUpdate, CausalLmTokenCueRoute,
    NativeCausalLmBoundRoleArtifact, NativeCausalLmBoundRoleGenerator,
    NativeCausalLmBoundRoleOrigin, NativeCausalLmBoundRolePrefix, NativeCausalLmBoundRoleReadout,
    NativeCausalLmBoundRoleRecovery, NativeCausalLmKeyedReadout, NativeCausalLmPositionedRoleProbe,
    NativeCausalLmPreparedBoundRoleContinuation, NativeCausalLmPreparedBoundRoleMatch,
    NativeCausalLmPreparedBoundRoleReleaseBank, NativeCausalLmSuffixPositionPair,
    MAX_BOUND_ROLE_AXES, MAX_BOUND_ROLE_VALUES, MAX_PAIRED_ROLE_BANK_PAIRS, MAX_ROLE_RADIUS_TRIALS,
};
pub use keyed_readout::{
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
pub use keyed_readout::{
    CausalLmBoundRoleDecisionGradient, CausalLmBoundRoleGradientComponents,
    CausalLmBoundRoleGradientTrials, CausalLmDecisionRivalTransition,
};
pub use keyed_readout::{
    CausalLmCreditWitness, CausalLmCreditWitnessComparison, CausalLmCreditWitnessScore,
    CausalLmSuccessorCreditChoice, CausalLmSuccessorCreditPolicy, CausalLmSuccessorCreditReport,
    CausalLmSuccessorCreditScore, CausalLmSuccessorCreditUpdate, CausalLmWitnessCreditReport,
    CausalLmWitnessCreditUpdate,
};

enum LastBlockWork<'a> {
    Full,
    // Full work, with the same routed block during prefill and continuation.
    Routed {
        layer: usize,
        scores: &'a [f32],
    },
    Query {
        layer: usize,
        pass: &'a mut dyn decoder::QueryRoute,
    },
    LastQuery,
    KvOnly,
}

impl LastBlockWork<'_> {
    fn bias(&mut self, index: usize) -> decoder::PairBias<'_> {
        match self {
            Self::Routed { layer, scores } if index == *layer => {
                decoder::PairBias::Fixed(Some(scores))
            }
            Self::Query { layer, pass } if index == *layer => decoder::PairBias::Query(*pass),
            _ => decoder::PairBias::Fixed(None),
        }
    }
}

#[derive(Clone, Debug)]
pub(super) struct InferenceBlockCache {
    pub key: Vec<f32>,
    pub value: Vec<f32>,
    pub history: [Option<GeometryHistory>; 3],
}

#[derive(Clone, Debug)]
pub(super) enum GeometryHistory {
    Replay(Tensor),
    Transport(TransportState),
    DampedTransport(DampedTransportState),
    KeyedTransport(KeyedTransportState),
}

impl GeometryHistory {
    fn cache_values(&self) -> usize {
        match self {
            Self::Replay(t) => t.data().len(),
            Self::Transport(s) => s.cache_values(),
            Self::DampedTransport(s) => s.cache_values(),
            Self::KeyedTransport(s) => s.cache_values(),
        }
    }
}

#[derive(Clone, Copy)]
pub(super) struct KvPrefix<'a> {
    steps: usize,
    blocks: &'a [Arc<InferenceBlockCache>],
}

// A scoring branch needs only K/V and causal geometry history, not a new full
// vocabulary row, copied token history, or a second owner of the model.
pub(super) struct KvBranch {
    steps: usize,
    blocks: Vec<Arc<InferenceBlockCache>>,
}

fn block_cache_values(blocks: &[Arc<InferenceBlockCache>]) -> usize {
    blocks
        .iter()
        .map(|b| {
            b.key.len()
                + b.value.len()
                + b.history
                    .iter()
                    .flatten()
                    .map(GeometryHistory::cache_values)
                    .sum::<usize>()
        })
        .sum()
}

impl KvBranch {
    pub(super) fn prefix(&self) -> KvPrefix<'_> {
        KvPrefix {
            steps: self.steps,
            blocks: &self.blocks,
        }
    }
}

/// Non-serializable acceleration state, never an authority for learned weights.
/// Causal geometry replays its prefix unless its recipe has a compact state.
/// Row-local geometry only evaluates new rows. Old K/V values are not recomputed.
#[derive(Clone, Debug)]
pub struct NativeCausalLmContext {
    model: NativeCausalLm,
    max_cache_values: usize,
    tokens: Vec<usize>,
    blocks: Vec<Arc<InferenceBlockCache>>,
    logits: Tensor,
}

impl NativeCausalLm {
    pub(super) fn runtime_at(
        &self,
        path: &str,
    ) -> Option<&crate::geometry_runtime::NativeGeometryRuntime> {
        self.geometry.as_deref().filter(|r| {
            r.artifact()
                .record()
                .placements
                .iter()
                .any(|p| p.path == path)
        })
    }

    pub(super) fn incremental_geometry(
        &self,
        path: &str,
        rows: Tensor,
        previous: Option<&GeometryHistory>,
        steps: usize,
    ) -> CausalLmResult<(Tensor, Option<GeometryHistory>)> {
        let added = rows.shape().0;
        let Some(runtime) = self.runtime_at(path) else {
            return Ok((rows, None));
        };
        let start = steps
            .checked_sub(added)
            .ok_or("invalid cached geometry suffix")?;
        match runtime.cache_kind(path)? {
            GeometryCacheKind::DecoderValues(_) => {
                Err("cached value gate requires decoder values".into())
            }
            GeometryCacheKind::RowLocal => Ok((
                runtime
                    .forward_sequence(path, rows.data(), [1, added])?
                    .output()
                    .clone(),
                None,
            )),
            GeometryCacheKind::Transport { .. } => {
                let prev = match previous {
                    None => None,
                    Some(GeometryHistory::Transport(s)) => Some(s),
                    _ => return Err("invalid transport history".into()),
                };
                let (out, s) = runtime.extend_transport(path, rows, prev, steps)?;
                Ok((out, Some(GeometryHistory::Transport(s))))
            }
            GeometryCacheKind::DampedTransport => {
                let prev = match previous {
                    None => None,
                    Some(GeometryHistory::DampedTransport(s)) => Some(s),
                    _ => return Err("invalid damped transport history".into()),
                };
                let (out, state) = runtime.extend_damped_transport(path, rows, prev, steps)?;
                Ok((out, Some(GeometryHistory::DampedTransport(state))))
            }
            GeometryCacheKind::KeyedTransport => {
                let prev = match previous {
                    None => None,
                    Some(GeometryHistory::KeyedTransport(s)) => Some(s),
                    _ => return Err("invalid keyed transport history".into()),
                };
                let (out, state) = runtime.extend_keyed_transport(path, rows, prev, steps)?;
                Ok((out, Some(GeometryHistory::KeyedTransport(state))))
            }
            GeometryCacheKind::Replay(_) => {
                let input = match previous {
                    None if start == 0 => rows,
                    Some(GeometryHistory::Replay(t)) if t.shape() == (start, self.config.width) => {
                        let mut v = Vec::new();
                        v.try_reserve_exact(steps * self.config.width)?;
                        v.extend_from_slice(t.data());
                        v.extend_from_slice(rows.data());
                        Tensor::from_vec(steps, self.config.width, v)?
                    }
                    _ => return Err("invalid causal geometry history shape".into()),
                };
                let b = runtime.forward_sequence(path, input.data(), [1, steps])?;
                let out = if start == 0 {
                    b.output().clone()
                } else {
                    b.output()
                        .gather_rows(&(start..steps).collect::<Vec<_>>())?
                };
                Ok((out, Some(GeometryHistory::Replay(input))))
            }
        }
    }

    /// Persistent K/V and geometry payload in f32-sized words, excluding frozen weights,
    /// readout and transient old/new transaction buffers. Checked before copying IDs.
    pub fn context_cache_values(
        &self,
        steps: usize,
        max_cache_values: usize,
    ) -> CausalLmResult<usize> {
        if steps == 0
            || steps > self.config.positions
            || max_cache_values == 0
            || max_cache_values > isize::MAX as usize / 4
        {
            return Err("invalid cached context length or value budget".into());
        }
        let mut n = product(
            &[2 * self.config.layers, steps, self.config.width],
            max_cache_values,
            "KV and geometry cache",
        )?;
        if let Some(runtime) = &self.geometry {
            for p in &runtime.artifact().record().placements {
                let width = self.config.width;
                let words = match runtime.cache_kind(&p.path)? {
                    GeometryCacheKind::RowLocal | GeometryCacheKind::DecoderValues(_) => Some(0),
                    GeometryCacheKind::Replay(_) => steps.checked_mul(width),
                    GeometryCacheKind::Transport { difference } => {
                        (2 + usize::from(difference)).checked_mul(width)
                    }
                    GeometryCacheKind::DampedTransport => DampedTransportState::cache_words(width),
                    GeometryCacheKind::KeyedTransport => KeyedTransportState::cache_words(width),
                };
                n = words
                    .and_then(|v| n.checked_add(v))
                    .filter(|&v| v <= max_cache_values)
                    .ok_or("KV and geometry cache exceeds budget")?;
            }
        }
        Ok(n)
    }

    /// One-query cached work, not the old square full-prefix attention budget.
    /// Sequence geometry retains its own full-prefix admission and work limits.
    pub fn cached_input_count(
        &self,
        steps: usize,
        max_cache_values: usize,
    ) -> CausalLmResult<usize> {
        self.cached_query_count(steps, 1, max_cache_values)
    }

    pub(super) fn cached_query_count(
        &self,
        steps: usize,
        added: usize,
        max_cache_values: usize,
    ) -> CausalLmResult<usize> {
        self.context_cache_values(steps, max_cache_values)?;
        self.input_count([1, added], true)?;
        product(
            &[self.config.layers, self.config.heads, added, steps],
            self.limits.max_attention_pairs,
            "cached attention pairs",
        )?;
        if let Some(runtime) = &self.geometry {
            for placement in &runtime.artifact().record().placements {
                if runtime.sequence_dependency(&placement.path)?
                    == GeometrySequenceDependency::CausalPrefix
                {
                    runtime.sequence_dimensions(&placement.path, [1, steps])?;
                }
            }
        }
        Ok(steps)
    }

    pub fn context_prefill_count(
        &self,
        steps: usize,
        max_cache_values: usize,
    ) -> CausalLmResult<usize> {
        self.context_cache_values(steps, max_cache_values)?;
        self.input_count([1, steps], true)
    }

    fn context_readout(&self, hidden: &Tensor) -> CausalLmResult<Tensor> {
        let normalized = self.final_norm.forward(hidden, self.config.norm_epsilon)?;
        let logits = self.project_readout(&normalized)?;
        if logits.data().iter().any(|v| !v.is_finite()) {
            return Err("cached readout produced non-finite logits".into());
        }
        Ok(logits)
    }
}

fn extend_head_rows(previous: &[f32], suffix: &[f32], heads: usize) -> CausalLmResult<Vec<f32>> {
    let mut values = Vec::new();
    values.try_reserve_exact(previous.len() + suffix.len())?;
    let old_stride = previous.len() / heads;
    let added_stride = suffix.len() / heads;
    for h in 0..heads {
        values.extend_from_slice(&previous[h * old_stride..(h + 1) * old_stride]);
        values.extend_from_slice(&suffix[h * added_stride..(h + 1) * added_stride]);
    }
    Ok(values)
}

fn checked_suffix_end(
    model: &NativeCausalLm,
    start: usize,
    added: usize,
    max_cache_values: usize,
) -> CausalLmResult<usize> {
    let steps = start.checked_add(added).ok_or("context length overflow")?;
    model.cached_query_count(steps, added, max_cache_values)
}

#[cfg(all(test, not(target_arch = "wasm32")))]
#[test]
fn key_substitution_matches_manual_cache_edit_before_any_append() {
    let m = super::tests::load();
    let (heads, d) = (m.config.heads, m.config.width / m.config.heads);
    let x = NativeCausalLmContext::new(m.clone(), vec![4, 8, 2], 4096).unwrap();
    let mut donor = NativeCausalLmContext::new(m, vec![4, 6, 2], 4096).unwrap();
    let mut manual = x.clone();
    let replacement = [17., -23., 41., -53.];
    for (j, &value) in replacement.iter().enumerate() {
        let offset = ((j / d) * 3 + 2) * d + j % d;
        Arc::make_mut(&mut manual.blocks[1]).key[offset] = value;
        Arc::make_mut(&mut donor.blocks[1]).key[offset] = value;
    }
    let actual = x.preview_with_edit(3, Some((1, 2, &replacement))).unwrap();
    let expected = manual.preview(3).unwrap();
    for layer in 0..2 {
        assert_eq!(actual.blocks[layer].key, expected.blocks[layer].key);
        assert_eq!(actual.blocks[layer].value, expected.blocks[layer].value);
    }
    assert_eq!(actual.key_row(1, 2).unwrap(), replacement);
    assert_eq!(actual.key_row(0, 2).unwrap(), x.key_row(0, 2).unwrap());
    assert_ne!(actual.key_row(1, 2).unwrap(), x.key_row(1, 2).unwrap());
    assert_eq!(
        actual.logits_tensor().data(),
        expected.logits_tensor().data()
    );
    assert_eq!(
        x.probe_key_from(&donor, 1, 2, &[3, 1]).unwrap(),
        expected.preview(1).unwrap().logits_tensor().data()
    );
    assert_eq!(heads * d, replacement.len());
}

impl NativeCausalLmContext {
    pub const DEFAULT_MAX_CACHE_VALUES: usize = 16_777_216;

    pub fn new(
        model: NativeCausalLm,
        prompt: Vec<usize>,
        max_cache_values: usize,
    ) -> CausalLmResult<Self> {
        let (branch, hidden) =
            Self::prefill_hidden(&model, &prompt, max_cache_values, LastBlockWork::Full)?;
        Self::finish_prefill(model, prompt, max_cache_values, branch, hidden)
    }

    fn prefill_hidden(
        model: &NativeCausalLm,
        prompt: &[usize],
        max_cache_values: usize,
        mut work: LastBlockWork<'_>,
    ) -> CausalLmResult<(KvBranch, Option<Tensor>)> {
        let steps = prompt.len();
        model.context_prefill_count(steps, max_cache_values)?;
        let shape = [1, steps];
        let mut hidden = model.embed(prompt, shape)?;
        let mut blocks = Vec::with_capacity(model.config.layers);
        for index in 0..model.config.layers {
            let pass = if index + 1 != model.config.layers {
                decoder::BlockPass::Prefill
            } else {
                match work {
                    LastBlockWork::Full
                    | LastBlockWork::Routed { .. }
                    | LastBlockWork::Query { .. } => decoder::BlockPass::Prefill,
                    LastBlockWork::LastQuery => decoder::BlockPass::PrefillLastQuery,
                    LastBlockWork::KvOnly => {
                        blocks.push(Arc::new(model.prefill_last_block_kv(&hidden, steps)?));
                        return Ok((KvBranch { steps, blocks }, None));
                    }
                }
            };
            let result = model.run_block_routed(index, hidden, shape, pass, work.bias(index))?;
            hidden = result.output;
            blocks.push(Arc::new(
                result.inference_cache.ok_or("missing prefill KV state")?,
            ));
        }
        Ok((KvBranch { steps, blocks }, Some(hidden)))
    }

    fn finish_prefill(
        model: NativeCausalLm,
        prompt: Vec<usize>,
        max_cache_values: usize,
        branch: KvBranch,
        hidden: Option<Tensor>,
    ) -> CausalLmResult<Self> {
        let hidden = hidden.ok_or("missing terminal prefill output")?;
        let logits = model.context_readout(&hidden.gather_rows(&[hidden.shape().0 - 1])?)?;
        Ok(Self {
            model,
            max_cache_values,
            tokens: prompt,
            blocks: branch.blocks,
            logits,
        })
    }
    pub fn token_ids(&self) -> &[usize] {
        &self.tokens
    }
    pub fn base_model_identity(&self) -> &str {
        self.model.base_model_identity()
    }
    pub fn geometry_artifact_id(&self) -> Option<&str> {
        self.model.geometry_artifact_id()
    }
    pub fn lora_artifact_id(&self) -> Option<&str> {
        self.model.lora_artifact_id()
    }
    pub fn readout_accumulator(&self) -> CausalLmReadoutAccumulator {
        self.model.readout_accumulator()
    }
    pub fn max_cache_values(&self) -> usize {
        self.max_cache_values
    }
    /// All admitted decoder geometry placements have this hidden width.
    pub fn hidden_width(&self) -> usize {
        self.model.config.width
    }
    pub fn cache_values(&self) -> usize {
        block_cache_values(&self.blocks)
    }
    pub fn logits(&self) -> CausalLmResult<NdTensor> {
        Ok(self
            .logits
            .clone()
            .into_nd()?
            .reshape(&[1, 1, self.model.config.vocabulary])?)
    }
    pub(super) fn logits_tensor(&self) -> &Tensor {
        &self.logits
    }

    /// The already computed host row; borrowing it does not run the decoder or read a device.
    pub fn logit_values(&self) -> &[f32] {
        self.logits.data()
    }

    fn keyed_history(&self, path: &str) -> CausalLmResult<&KeyedTransportState> {
        let (layer, slot) = self
            .model
            .geometry_history_slot(path)
            .ok_or("invalid decoder geometry site")?;
        match self
            .blocks
            .get(layer)
            .and_then(|b| b.history[slot].as_ref())
        {
            Some(GeometryHistory::KeyedTransport(state)) => Ok(state),
            _ => Err("site has no cached keyed prefix transport".into()),
        }
    }

    /// Exact cue and result width. Foreign clients can admit the copy before extracting elements.
    pub fn keyed_prefix_width(&self, path: &str) -> CausalLmResult<usize> {
        Ok(self.keyed_history(path)?.width())
    }

    /// Query the already written geometry memory, before gate/bias/residual, with one
    /// raw hidden-width cue. Does not append a token, run the decoder, age the history,
    /// or change logits. A zero cue reads the ordinary age-weighted rotated mean.
    pub fn read_keyed_prefix(&self, path: &str, cue: &[f32]) -> CausalLmResult<Vec<f32>> {
        Ok(self.keyed_history(path)?.read_prefix(cue)?)
    }

    /// Pull an adjoint of the pre-gate read back to its raw cue. The written
    /// history, decoder, and adapter are constants; no decoder replay or parameter gradients.
    pub fn read_keyed_prefix_cue_vjp(
        &self,
        path: &str,
        cue: &[f32],
        upstream: &[f32],
    ) -> CausalLmResult<Vec<f32>> {
        Ok(self
            .keyed_history(path)?
            .read_prefix_cue_vjp(cue, upstream)?)
    }

    pub(super) fn decoder(&self) -> &NativeCausalLm {
        &self.model
    }

    pub(super) fn kv_prefix(&self) -> KvPrefix<'_> {
        KvPrefix {
            steps: self.tokens.len(),
            blocks: &self.blocks,
        }
    }

    /// Admit suffix work before a client extracts IDs. This is rectangular cached attention,
    /// not full-prefix admission and not a promise that many one-token calls fit as one chunk.
    pub fn suffix_input_count(&self, added: usize) -> CausalLmResult<usize> {
        checked_suffix_end(&self.model, self.tokens.len(), added, self.max_cache_values)?;
        Ok(added)
    }

    /// Fork with a known, nonempty suffix. Only its last position is projected into vocabulary
    /// space. Neither success nor failure changes the source cache or learned parameters.
    pub fn with_suffix(&self, ids: &[usize]) -> CausalLmResult<Self> {
        self.preview_suffix_with_edit(ids, None)
    }

    /// Appending a token does not sample. Failed admission/execution leaves this context untouched.
    pub fn append(&mut self, token: usize) -> CausalLmResult<NdTensor> {
        let next = self.preview(token)?;
        let logits = next.logits()?;
        *self = next;
        Ok(logits)
    }

    pub(super) fn preview(&self, token: usize) -> CausalLmResult<Self> {
        self.preview_with_edit(token, None)
    }

    pub(super) fn key_row(&self, layer: usize, position: usize) -> CausalLmResult<Vec<f32>> {
        let key = &self
            .blocks
            .get(layer)
            .ok_or("key layer outside cached prefix")?
            .key;
        let steps = self.tokens.len();
        if position >= steps {
            return Err("key position outside cached prefix".into());
        }
        let dim = self.model.config.width / self.model.config.heads;
        let mut row = Vec::with_capacity(self.model.config.width);
        for head in key.chunks_exact(steps * dim) {
            row.extend_from_slice(&head[position * dim..(position + 1) * dim]);
        }
        Ok(row)
    }

    // The caller has verified the two projection owners. Only future reads of
    // the specified cached key change. No transplanted cache escapes this call.
    pub(super) fn probe_key_from(
        &self,
        donor: &Self,
        layer: usize,
        position: usize,
        suffix: &[usize],
    ) -> CausalLmResult<Vec<f32>> {
        if self.tokens.len() != donor.tokens.len()
            || position >= self.tokens.len()
            || self.tokens[position] != donor.tokens[position]
            || !(1..=64).contains(&suffix.len())
            || suffix.iter().any(|&t| t >= self.model.config.vocabulary)
        {
            return Err(
                "key substitution requires aligned token, length and admitted suffix".into(),
            );
        }
        self.model.cached_input_count(
            self.tokens
                .len()
                .checked_add(suffix.len())
                .ok_or("prefix length overflow")?,
            self.max_cache_values,
        )?;
        let key = donor.key_row(layer, position)?;
        let mut branch = self.preview_with_edit(suffix[0], Some((layer, position, &key)))?;
        for &token in &suffix[1..] {
            branch = branch.preview(token)?;
        }
        Ok(branch.logits_tensor().data().to_vec())
    }

    fn preview_with_edit(
        &self,
        token: usize,
        edit: Option<(usize, usize, &[f32])>,
    ) -> CausalLmResult<Self> {
        self.preview_suffix_with_edit(&[token], edit)
    }

    fn preview_suffix_with_edit(
        &self,
        suffix: &[usize],
        edit: Option<(usize, usize, &[f32])>,
    ) -> CausalLmResult<Self> {
        let (branch, hidden) = self.suffix_hidden(self.kv_prefix(), suffix, edit)?;
        let last = if suffix.len() == 1 {
            hidden
        } else {
            hidden.gather_rows(&[suffix.len() - 1])?
        };
        self.finish_suffix(suffix, branch.blocks, self.model.context_readout(&last)?)
    }

    /// Decode attention once, then consume every teacher-forced vocabulary row in bounded tiles.
    pub(super) fn visit_scored_suffix(
        &self,
        prefix: KvPrefix<'_>,
        suffix: &[usize],
        tile_rows: usize,
        mut visit: impl FnMut(usize, &Tensor) -> CausalLmResult<()>,
    ) -> CausalLmResult<KvBranch> {
        let (branch, hidden) = self.suffix_hidden(prefix, suffix, None)?;
        for start in (0..suffix.len()).step_by(tile_rows) {
            let n = tile_rows.min(suffix.len() - start);
            let slice;
            let input = if n == suffix.len() {
                &hidden
            } else {
                slice = hidden.gather_rows(&(start..start + n).collect::<Vec<_>>())?;
                &slice
            };
            let rows = self.model.context_readout(input)?;
            if rows.layout() == st_tensor::Layout::RowMajor {
                visit(start, &rows)?;
            } else {
                visit(start, &rows.to_layout(st_tensor::Layout::RowMajor)?)?;
            }
        }
        Ok(branch)
    }

    fn suffix_hidden(
        &self,
        prefix: KvPrefix<'_>,
        suffix: &[usize],
        edit: Option<(usize, usize, &[f32])>,
    ) -> CausalLmResult<(KvBranch, Tensor)> {
        let (branch, hidden) = Self::suffix_hidden_for(
            &self.model,
            self.max_cache_values,
            prefix,
            suffix,
            edit,
            LastBlockWork::Full,
        )?;
        Ok((branch, hidden.ok_or("missing cached suffix output")?))
    }

    fn suffix_hidden_for(
        model: &NativeCausalLm,
        max_cache_values: usize,
        prefix: KvPrefix<'_>,
        suffix: &[usize],
        edit: Option<(usize, usize, &[f32])>,
        work: LastBlockWork<'_>,
    ) -> CausalLmResult<(KvBranch, Option<Tensor>)> {
        Self::suffix_hidden_with_positions(
            model,
            max_cache_values,
            prefix,
            suffix,
            None,
            edit,
            work,
        )
    }

    fn suffix_hidden_with_positions(
        model: &NativeCausalLm,
        max_cache_values: usize,
        prefix: KvPrefix<'_>,
        suffix: &[usize],
        positions: Option<&[usize]>,
        edit: Option<(usize, usize, &[f32])>,
        work: LastBlockWork,
    ) -> CausalLmResult<(KvBranch, Option<Tensor>)> {
        let c = &model.config;
        let added = suffix.len();
        let start = prefix.steps;
        let steps = checked_suffix_end(model, start, added, max_cache_values)?;
        // Only the learned embedding rows change. KV slots, causal masks and geometry
        // history below must always use the number of actual tokens, never these IDs.
        let mut hidden = match positions {
            Some(p) => model.embed_positioned_suffix(suffix, p)?,
            None => model.embed_at(suffix, [1, added], start)?,
        };
        #[cfg(all(test, not(target_arch = "wasm32")))]
        decoder::work_counts::suffix(added);
        let mut work = work;
        let mut blocks = Vec::with_capacity(c.layers);
        for (index, previous) in prefix.blocks.iter().enumerate() {
            let block = &model.blocks[index];
            let norm = block.first_norm.forward(&hidden, c.norm_epsilon)?;
            let [mut query, new_key, new_value] =
                model.split_heads::<3>(&block.qkv.forward(&norm)?, [1, added])?;
            let last = index + 1 == c.layers;
            let mut key = extend_head_rows(&previous.key, &new_key, c.heads)?;
            if let Some((_, pos, row)) = edit.filter(|(layer, _, _)| *layer == index) {
                let dim = c.width / c.heads;
                for (head, replacement) in
                    key.chunks_exact_mut(steps * dim).zip(row.chunks_exact(dim))
                {
                    head[pos * dim..(pos + 1) * dim].copy_from_slice(replacement);
                }
            }
            let value = extend_head_rows(&previous.value, &new_value, c.heads)?;
            if last && matches!(work, LastBlockWork::KvOnly) {
                blocks.push(Arc::new(InferenceBlockCache {
                    key,
                    value,
                    history: [None, None, None],
                }));
                return Ok((KvBranch { steps, blocks }, None));
            }
            let queries = if last && matches!(work, LastBlockWork::LastQuery) {
                decoder::keep_last_query(&mut query, added, c.heads, c.width / c.heads);
                if added > 1 {
                    hidden = hidden.gather_rows(&[added - 1])?;
                }
                1
            } else {
                added
            };
            let shape = [1, queries];
            let spec = model.attention_suffix_spec(index, queries, steps)?;
            #[cfg(all(test, not(target_arch = "wasm32")))]
            decoder::work_counts::cached_attention(queries);
            let lag = model.key_lag_at(index);
            let attended = attention_key_lag_reference(
                spec,
                &query,
                &key,
                &value,
                None,
                work.bias(index).scores(decoder::QueryInput {
                    query: &query,
                    key: &key,
                    value: &value,
                    spec,
                    lag,
                })?,
                lag,
            )?;
            let attention_input = model.merge_heads([attended.as_slice()], shape)?;
            let attention = model.project_attention_output(index, &attention_input)?;
            let path = format!("transformer.h.{index}");
            let (attention, attention_history) = model.incremental_geometry(
                &format!("{path}.attn"),
                attention,
                previous.history[0].as_ref(),
                steps,
            )?;
            let after_attention = attention.add_with_backend(&hidden, TensorUtilBackend::Cpu)?;
            let norm = block
                .second_norm
                .forward(&after_attention, c.norm_epsilon)?;
            #[cfg(all(test, not(target_arch = "wasm32")))]
            decoder::work_counts::cached_mlp(norm.shape().0);
            let mlp = block
                .contract
                .forward(&block.expand.forward(&norm)?.try_into_gelu()?)?;
            let mlp_path = format!("{path}.mlp");
            let (mlp, mlp_history) = if let Some(source) =
                model.mlp_value_source(&mlp_path, &attention_input, &value, shape, steps)?
            {
                let rt = model
                    .runtime_at(&mlp_path)
                    .ok_or("missing cached value gate")?;
                rt.sequence_dimensions(&mlp_path, [1, steps])?;
                (
                    rt.forward_value_read_sequence(&mlp_path, mlp.data(), source.data(), shape)?
                        .output()
                        .clone(),
                    None,
                )
            } else {
                model.incremental_geometry(&mlp_path, mlp, previous.history[1].as_ref(), steps)?
            };
            let output = after_attention.add_with_backend(&mlp, TensorUtilBackend::Cpu)?;
            let (output, block_history) =
                model.incremental_geometry(&path, output, previous.history[2].as_ref(), steps)?;
            hidden = output;
            blocks.push(Arc::new(InferenceBlockCache {
                key,
                value,
                history: [attention_history, mlp_history, block_history],
            }));
        }
        Ok((KvBranch { steps, blocks }, Some(hidden)))
    }

    fn finish_suffix(
        &self,
        suffix: &[usize],
        blocks: Vec<Arc<InferenceBlockCache>>,
        logits: Tensor,
    ) -> CausalLmResult<Self> {
        let mut tokens = Vec::new();
        tokens.try_reserve_exact(self.tokens.len() + suffix.len())?;
        tokens.extend_from_slice(&self.tokens);
        tokens.extend_from_slice(suffix);
        Ok(Self {
            model: self.model.clone(),
            max_cache_values: self.max_cache_values,
            tokens,
            blocks,
            logits,
        })
    }
}
