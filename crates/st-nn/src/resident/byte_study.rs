//! Bounded matched corpus studies with request-bound, all-case resume.
//! Native and browser clients share model math, data order and acceptance gates.
use super::byte_decoder::valid_ce;
#[cfg(feature = "wgpu")]
use crate::resident::{ResidentByteDecoder, ResidentByteDecoderForward, ResidentByteDecoderVjp};
use crate::{
    resident::{
        AttentionInferencePlan, AttentionMask, ByteDecoderCheckpoint, ByteDecoderGeometryPlan,
        ByteDecoderPairMetric, ByteDecoderPlan, ByteLmBatch, InferenceOp, InferencePlan,
        ResidualAttentionPlan, ToposResonatorKernel,
    },
    Tensor,
};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
#[cfg(feature = "wgpu")]
use st_backend_wgpu::{
    resident_tensor::{
        loss::{CrossEntropyScalar, CrossEntropyScalarIssue},
        ResidentTensor,
    },
    runtime::WgpuRuntime,
};
#[cfg(feature = "wgpu")]
use st_kernel_contracts::classification::{ClassReduction, CrossEntropySpec};
use st_tensor::NdLayout;
use std::collections::BTreeSet;
#[cfg(any(feature = "wgpu", all(test, not(target_arch = "wasm32"))))]
use std::ops::AsyncFnMut;

/// Errors retain the underlying model, JSON, GPU or study validation error.
pub type ByteCorpusStudyResult<T> = std::result::Result<T, Box<dyn std::error::Error>>;
type Result<T> = ByteCorpusStudyResult<T>;
#[cfg(feature = "wgpu")]
struct SubmittedStep<'a> {
    model: &'a ResidentByteDecoder,
    tape: &'a ResidentByteDecoderForward,
    gradients: &'a ResidentByteDecoderVjp,
}
#[cfg(feature = "wgpu")]
type UpdateObserverFn = fn(&str, usize, SubmittedStep<'_>) -> Result<()>;
#[cfg(feature = "wgpu")]
type ForwardObserverFn =
    fn(&str, usize, &ResidentByteDecoder, &ResidentByteDecoderForward) -> Result<()>;
/// Input and checkpoint JSON are bounded before deserialization.
pub const BYTE_CORPUS_STUDY_MAX_BYTES: usize = 64 * 1024 * 1024;
const CHECKPOINT_SCHEMA: &str = "spiraltorch.byte_corpus.checkpoint.v1";
mod artifact;
mod boundary;
mod calibration;
mod clipping;
mod comparison;
mod council;
mod embedding_probe;
mod forward_diagnostic;
mod generation;
mod headwise;
mod mixture;
#[cfg(all(test, feature = "wgpu", not(target_arch = "wasm32")))]
mod observer_tests;
mod optimizer;
mod policy;
mod query;
mod selection;
mod serving;
pub use artifact::{
    ByteCorpusInferencePolicy, ByteCorpusModelArtifact, BYTE_CORPUS_MODEL_ARTIFACT_SCHEMA,
};
#[cfg(feature = "wgpu")]
pub use artifact::{ResidentByteInference, ResidentByteInferenceForward};
#[cfg(feature = "wgpu")]
pub use boundary::{ByteCorpusBoundaryObservation, ByteCorpusBoundarySegmentObservation};
pub use calibration::{ByteCorpusBiasCalibration, ByteCorpusPreparedBiasStudy};
pub use council::{ByteCouncil, ByteCouncilConfig, ByteCouncilDecision, ByteCouncilUpdate};
#[cfg(feature = "wgpu")]
pub use embedding_probe::{ByteEmbeddingObservation, ByteEmbeddingViews};
pub use embedding_probe::{ByteEmbeddingProbe, ByteEmbeddingSelection};
pub use forward_diagnostic::BYTE_CORPUS_GEOMETRY_VJP_MAX_BYTES;
#[cfg(feature = "wgpu")]
pub use forward_diagnostic::{
    ByteCorpusFeedVjpReadback, ByteCorpusForwardDiagnosticObservation,
    ByteCorpusGeometryVjpReadback, ByteCorpusResidualSegmentObservation,
};
#[cfg(feature = "wgpu")]
pub use generation::ByteCorpusGeneration;
pub use headwise::ByteCorpusHeadwiseControls;
pub use mixture::ByteCorpusMixtureControls;
use policy::{BiasInitialization, GeometryUpdate};
pub use query::ByteCorpusQueryMixtureControls;
pub use selection::{
    ByteCorpusCheckpointSelection, BYTE_CORPUS_CHECKPOINT_SELECTION_MAX_CANDIDATES,
};
pub use serving::ByteCorpusServingGate;
#[cfg(feature = "wgpu")]
pub use serving::{ResidentByteCandidate, ResidentByteServing};

/// A fixed request: documents, initial models, optimizer/rate and selected windows.
/// v1 pairs ordinary/learned geometry; v2 adds identical-initialization frozen
/// geometry; v3 crosses learned/frozen with Poincare/flat pair distance.
/// v4 adds a prepared, gain-only RMS-matched flat learned/frozen pair.
/// v5 retains those seven arms and adds a matched Fisher-Rao learned/frozen pair.
/// v6 retains v5 and adds every ordered heterogeneous two-head assignment.
/// v7 separately extends v5 with all two/three-metric mixtures, pairing learned
/// routers with fixed routers while both coordinate encoders continue learning.
/// v8 retains v7 and adds zero-initialized contextual projections, trained/frozen,
/// with a frozen zero projection bias and the same trainable shared intercept.
/// v9 binds an explicit optimizer to any unchanged v1-v8 geometry design.
/// v10 also binds an explicit gradient-clipping policy before that optimizer.
/// This is a bounded study protocol, not an arbitrary scheduler.
pub struct ByteCorpusStudy {
    request: Request,
    request_sha256: String,
}

/// All cases at the same accepted update boundary. The full request's exact bytes
/// must match on resume. This identity guard is not a signature or attestation of
/// past computation. Model JSON remains opaque through browser clients.
#[derive(Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ByteCorpusStudyCheckpoint {
    schema: String,
    request_sha256: String,
    completed_updates: u32,
    cases: Vec<CaseCheckpoint>,
}

const DIRECT_F32: &str = ".direct_f32.v1";

/// A completed or partial report and a checkpoint usable by a fresh runtime.
pub struct ByteCorpusStudySegment {
    pub report: Value,
    pub checkpoint: ByteCorpusStudyCheckpoint,
}

#[cfg(feature = "wgpu")]
#[derive(Clone, Copy)]
enum StudyOutput {
    Report,
    ReportWithRejectionContext,
    Checkpoint,
}

/// Owned, single-use preflight for a study advance. No device is acquired.
/// The checked models and histories can outlive the client's checkpoint handle.
#[cfg(any(feature = "wgpu", test))]
pub struct ByteCorpusPreparedAdvance {
    request_sha256: String,
    start: usize,
    stop_after: usize,
    restored: Option<Vec<RestoredCase>>,
    #[cfg(feature = "wgpu")]
    rejection_context: bool,
}

#[cfg(feature = "wgpu")]
impl ByteCorpusPreparedAdvance {
    /// Annotate a validated rejection with the 1-based request case and absolute
    /// update, plus the three CE guards and their prediction's graph guards in
    /// the original map. No data or model values are included. A clear CE guard
    /// with nonzero inputs fails closed. Also locate readback errors, including
    /// the first failed validation batch when available. Only after a verified
    /// rejection, attempt one extra map of the last block's seven guard words
    /// and, when compact, its terminal writer and verifier masks.
    /// Failure of that observation never replaces the original rejection.
    /// By default it is returned directly for callers that downcast it.
    pub fn with_rejection_context(mut self) -> Self {
        self.rejection_context = true;
        self
    }
}

#[cfg(feature = "wgpu")]
#[derive(Debug, thiserror::Error)]
#[error("byte study case {case}, update {update}: {source} ({summary}) {after}")]
struct RejectedStudyUpdate {
    case: usize,
    update: usize,
    summary: st_backend_wgpu::resident_training::parameters::ParameterRejectionSummary,
    after: PostRejectionGuards,
    #[source]
    source: st_backend_wgpu::resident_training::TrainingError,
}

// The receipt has already rejected the update. A subsequent diagnostic read
// must never replace that error, even if the graph can no longer be observed.
#[cfg(feature = "wgpu")]
async fn annotate_rejection(
    case: usize,
    update: usize,
    summary: st_backend_wgpu::resident_training::parameters::ParameterRejectionSummary,
    source: st_backend_wgpu::resident_training::TrainingError,
    observation: impl std::future::Future<
        Output = std::result::Result<GuardObservation, crate::resident::InferenceError>,
    >,
) -> Box<dyn std::error::Error> {
    Box::new(RejectedStudyUpdate {
        case,
        update,
        summary,
        after: observation.await.into(),
        source,
    })
}

#[cfg(feature = "wgpu")]
type GuardObservation = ([u32; 7], Option<[u32; 2]>);

#[cfg(feature = "wgpu")]
#[derive(Debug)]
struct PostRejectionGuards(Option<[u32; 7]>, Option<[u32; 2]>);

#[cfg(feature = "wgpu")]
impl From<std::result::Result<GuardObservation, crate::resident::InferenceError>>
    for PostRejectionGuards
{
    fn from(
        result: std::result::Result<GuardObservation, crate::resident::InferenceError>,
    ) -> Self {
        match result {
            Ok((guards, visits)) => Self(Some(guards), visits),
            Err(_) => Self(None, None),
        }
    }
}

#[cfg(feature = "wgpu")]
impl std::fmt::Display for PostRejectionGuards {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("post_rejection_last_block=")?;
        let Some([x, attention, skip, bound, feed, output, head]) = self.0 else {
            return f.write_str("unavailable");
        };
        write!(f, "[input={x:#x}, attention={attention:#x}, first_add={skip:#x}, feed_input={bound:#x}, feed={feed:#x}, second_add={output:#x}, head_input={head:#x}]")?;
        if let Some([writer, verifier]) = self.1 {
            write!(
                f,
                " second_add_visits=[writer={writer:#x}, verifier={verifier:#x}]"
            )?;
        }
        Ok(())
    }
}

#[cfg(feature = "wgpu")]
#[derive(Debug, thiserror::Error)]
#[error("byte study {location}: {source}")]
struct StudyReadbackError {
    location: String,
    #[source]
    source: Box<dyn std::error::Error>,
}

#[cfg(feature = "wgpu")]
fn readback_error(
    enabled: bool,
    source: Box<dyn std::error::Error>,
    location: impl FnOnce() -> String,
) -> Box<dyn std::error::Error> {
    if enabled {
        Box::new(StudyReadbackError {
            location: location(),
            source,
        })
    } else {
        source
    }
}

#[cfg(feature = "wgpu")]
fn validation_location(
    case: usize,
    revision: u32,
    issue: Option<CrossEntropyScalarIssue>,
) -> String {
    let prefix = format!("case {case}, validation at revision {revision}");
    match issue {
        None => prefix,
        Some(item) => format!(
            "{prefix}, batch {} (scalar_finite={}, scalar_negative={}, ce_guard={:#x}, {})",
            item.index + 1,
            item.scalar_finite,
            item.scalar_negative,
            item.guard,
            item.sources,
        ),
    }
}

#[cfg(any(feature = "wgpu", test))]
struct RestoredCase {
    model: ByteDecoderCheckpoint,
    training: Vec<TrainingPoint>,
    validation: Vec<EvaluationPoint>,
}

#[derive(Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct CaseCheckpoint {
    name: String,
    model_json: String,
    training: Vec<TrainingPoint>,
    validation: Vec<EvaluationPoint>,
}

#[derive(Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct TrainingPoint {
    revision: u32,
    #[serde(deserialize_with = "loss_word")]
    ce: f32,
}

fn loss_word<'de, D: serde::Deserializer<'de>>(d: D) -> std::result::Result<f32, D::Error> {
    if !d.is_human_readable() {
        return f32::deserialize(d);
    }
    // The public checkpoint also supports owned serde_json::Value inputs.
    let raw = Box::<serde_json::value::RawValue>::deserialize(d)?;
    super::portable::float32_word(&raw, "cross entropy")
}

fn loss_words<'de, D: serde::Deserializer<'de>>(d: D) -> std::result::Result<Vec<f32>, D::Error> {
    #[derive(Deserialize)]
    #[serde(transparent)]
    struct Loss(#[serde(deserialize_with = "loss_word")] f32);
    Ok(Vec::<Loss>::deserialize(d)?
        .into_iter()
        .map(|v| v.0)
        .collect())
}

#[cfg(any(feature = "wgpu", test))]
impl TrainingPoint {
    fn from_accepted_update(expected: usize, revision: u64, ce: f32) -> Result<Self> {
        if revision != u64::try_from(expected)? {
            return Err("unexpected training revision".into());
        }
        if !valid_ce(ce) {
            return Err("non-finite or negative training loss".into());
        }
        Ok(Self {
            revision: revision.try_into()?,
            ce,
        })
    }
}

#[cfg(any(feature = "wgpu", all(test, not(target_arch = "wasm32"))))]
#[derive(Clone, Copy)]
struct StudyUpdateOrdinal {
    case: usize,
    update: usize,
}

#[cfg(any(feature = "wgpu", all(test, not(target_arch = "wasm32"))))]
async fn run_accepted_updates<S, B, U>(
    state: &mut S,
    case_index: usize,
    batches: impl Iterator<Item = (usize, B)>,
    mut submit: impl FnMut(&mut S, StudyUpdateOrdinal, B) -> Result<U>,
    mut accept: impl AsyncFnMut(&mut S, StudyUpdateOrdinal, U) -> Result<()>,
) -> Result<()> {
    for (step, batch) in batches {
        // The iterator is enumerated before skipping the restored prefix.
        let at = StudyUpdateOrdinal {
            case: case_index + 1,
            update: step + 1,
        };
        let submitted = submit(state, at, batch)?;
        accept(state, at, submitted).await?;
    }
    Ok(())
}

#[derive(Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct EvaluationPoint {
    revision: u32,
    #[serde(deserialize_with = "loss_words")]
    batch_losses: Vec<f32>,
}

struct EvaluationSummary {
    mean_ce: f64,
    bits_per_byte: f64,
    target_bytes: usize,
}

impl EvaluationPoint {
    // Training, resume and saved-model selection all score the same f32
    // readbacks in batch order. The checked request guarantees a nonempty set.
    fn summary(&self, r: &Request) -> EvaluationSummary {
        let mean_ce = self.batch_losses.iter().map(|&v| f64::from(v)).sum::<f64>()
            / self.batch_losses.len() as f64;
        EvaluationSummary {
            mean_ce,
            bits_per_byte: mean_ce / std::f64::consts::LN_2,
            target_bytes: r.config.batch * r.config.steps * self.batch_losses.len(),
        }
    }

    #[cfg(any(feature = "wgpu", test))]
    fn report(&self, r: &Request) -> Value {
        let score = self.summary(r);
        json!({"revision":self.revision,"batch_losses":self.batch_losses,
            "mean_ce":score.mean_ce,"bits_per_byte":score.bits_per_byte,
            "target_bytes":score.target_bytes})
    }
}

impl ByteCorpusStudyCheckpoint {
    pub fn completed_updates(&self) -> usize {
        self.completed_updates as usize
    }

    pub fn request_sha256(&self) -> &str {
        &self.request_sha256
    }

    pub fn to_json(&self) -> Result<String> {
        let json = serde_json::to_string(self)?;
        if json.len() > BYTE_CORPUS_STUDY_MAX_BYTES {
            return Err("study checkpoint exceeds 64 MiB".into());
        }
        Ok(json)
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Config {
    batch: usize,
    steps: usize,
    width: usize,
    hidden: usize,
    heads: usize,
    blocks: Vec<bool>,
    geometry_cols: usize,
    curvature: f32,
}

#[derive(Clone)]
struct Parameter {
    name: String,
    shape: Vec<usize>,
    values: Vec<f32>,
    differs_from_legacy: bool,
}

impl PartialEq for Parameter {
    fn eq(&self, other: &Self) -> bool {
        self.name == other.name && self.shape == other.shape && self.values == other.values
    }
}

impl<'de> Deserialize<'de> for Parameter {
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> std::result::Result<Self, D::Error> {
        #[derive(Deserialize)]
        #[serde(deny_unknown_fields)]
        struct Wire {
            name: String,
            shape: Vec<usize>,
            #[serde(deserialize_with = "crate::resident::portable::initial_values")]
            values: (Vec<f32>, bool),
        }
        let wire = Wire::deserialize(d)?;
        let (values, differs_from_legacy) = wire.values;
        Ok(Self {
            name: wire.name,
            shape: wire.shape,
            differs_from_legacy,
            values,
        })
    }
}

#[derive(Clone, Deserialize)]
#[serde(deny_unknown_fields)]
struct Case {
    name: String,
    seed: u64,
    geometry: bool,
    #[serde(default, deserialize_with = "policy::explicit_update")]
    geometry_update: Option<GeometryUpdate>,
    #[serde(default, deserialize_with = "policy::explicit_metric")]
    pair_metric: Option<ByteDecoderPairMetric>,
    #[serde(default, deserialize_with = "headwise::explicit_metrics")]
    head_pair_metrics: Option<Vec<Vec<ByteDecoderPairMetric>>>,
    #[serde(default, deserialize_with = "mixture::explicit_mixture")]
    mixture: Option<mixture::MixtureSpec>,
    #[serde(default, deserialize_with = "policy::explicit_initialization")]
    bias_initialization: Option<BiasInitialization>,
    parameters: Vec<Parameter>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Request {
    schema: String,
    #[serde(default, deserialize_with = "optimizer::explicit_design")]
    design_schema: Option<String>,
    #[serde(default, deserialize_with = "optimizer::explicit_optimizer")]
    optimizer: Option<optimizer::Optimizer>,
    #[serde(default, deserialize_with = "clipping::explicit_recipe")]
    gradient_clip: Option<clipping::GradientClip>,
    config: Config,
    train_documents: Vec<Vec<u8>>,
    validation_documents: Vec<Vec<u8>>,
    train_batches: Vec<Vec<(usize, usize)>>,
    validation_batches: Vec<Vec<(usize, usize)>>,
    checkpoint_every: usize,
    rate: f32,
    cases: Vec<Case>,
    #[serde(default, deserialize_with = "calibration::explicit_spec")]
    bias_calibration: Option<calibration::CalibrationSpec>,
    #[serde(default, deserialize_with = "headwise::explicit_spec")]
    headwise_controls: Option<headwise::HeadwiseSpec>,
    #[serde(default, deserialize_with = "mixture::explicit_spec")]
    mixture_controls: Option<mixture::MixtureControlsSpec>,
    #[serde(default, deserialize_with = "query::explicit_spec")]
    query_controls: Option<query::QueryControlsSpec>,
}

fn parse(input: &[u8]) -> Result<Request> {
    if input.len() > BYTE_CORPUS_STUDY_MAX_BYTES {
        return Err("study request exceeds 64 MiB".into());
    }
    let r: Request = serde_json::from_slice(input)?;
    let c = &r.config;
    // Bounds belong to this interactive study runner, not the public model API.
    if !matches!(
        r.schema.as_str(),
        "spiraltorch.byte_corpus.request.v1"
            | "spiraltorch.byte_corpus.request.v2"
            | "spiraltorch.byte_corpus.request.v3"
            | "spiraltorch.byte_corpus.request.v4"
            | "spiraltorch.byte_corpus.request.v5"
            | "spiraltorch.byte_corpus.request.v6"
            | "spiraltorch.byte_corpus.request.v7"
            | "spiraltorch.byte_corpus.request.v8"
            | "spiraltorch.byte_corpus.request.v9"
            | "spiraltorch.byte_corpus.request.v10"
    ) || !(1..=8).contains(&c.batch)
        || !(2..=128).contains(&c.steps)
        || !(2..=128).contains(&c.width)
        || !(2..=256).contains(&c.hidden)
        || c.heads == 0
        || !c.width.is_multiple_of(c.heads)
        || !(1..=4).contains(&c.blocks.len())
        || !(2..=32).contains(&c.geometry_cols)
        || !c.geometry_cols.is_multiple_of(2)
        || !c.curvature.is_finite()
        || c.curvature >= 0.
        || r.rate <= 0.
        || !r.rate.is_finite()
        || !(1..=1024).contains(&r.train_batches.len())
        || !(1..=128).contains(&r.validation_batches.len())
        || !(1..=64).contains(&r.checkpoint_every)
        || !(2..=if r.query_controls() {
            75
        } else if r.mixture_controls() {
            51
        } else if r.headwise_controls() {
            63
        } else if r.fisher_controls() {
            27
        } else if r.calibration_controls() {
            21
        } else {
            16
        })
            .contains(&r.cases.len())
        || !r.cases.len().is_multiple_of(r.arms_per_seed())
    {
        return Err("invalid study configuration".into());
    }
    optimizer::validate_spec(&r)?;
    clipping::validate_spec(&r)?;
    calibration::validate_spec(&r)?;
    headwise::validate_spec(&r)?;
    mixture::validate_spec(&r)?;
    query::validate_spec(&r)?;
    if r.train_documents.is_empty()
        || r.validation_documents.is_empty()
        || r.train_documents
            .iter()
            .any(|d| r.validation_documents.contains(d))
    {
        return Err("training and validation need disjoint, nonempty document sets".into());
    }
    for (docs, batches) in [
        (&r.train_documents, &r.train_batches),
        (&r.validation_documents, &r.validation_batches),
    ] {
        let documents: Vec<_> = docs.iter().map(Vec::as_slice).collect();
        for selections in batches {
            if selections.len() != c.batch {
                return Err("batch selection count differs".into());
            }
            ByteLmBatch::from_documents(&documents, selections, c.steps)?;
        }
    }
    let mut names = BTreeSet::new();
    let mut seeds = BTreeSet::new();
    for case in &r.cases {
        if case.seed > (1u64 << 53) - 1 {
            return Err("seed must be exactly representable in browser JSON".into());
        }
        if !names.insert(&case.name) {
            return Err("duplicate case name".into());
        }
        seeds.insert(case.seed);
        plan(c, case)?;
    }
    for seed in seeds {
        let pair: Vec<_> = r.cases.iter().filter(|c| c.seed == seed).collect();
        r.validate_modes(&pair)?;
        let core = |case: &Case| {
            case.parameters
                .iter()
                .filter(|p| !p.name.starts_with("geometry."))
                .map(|p| {
                    (
                        p.name.clone(),
                        p.shape.clone(),
                        p.values.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                    )
                })
                .collect::<Vec<_>>()
        };
        if pair[1..].iter().any(|case| core(pair[0]) != core(case)) {
            return Err("paired ordinary initial parameters differ".into());
        }
    }
    Ok(r)
}

struct Cursor<'a> {
    entries: std::slice::Iter<'a, Parameter>,
}

impl Cursor<'_> {
    fn values(&mut self, name: &str, shape: &[usize]) -> Result<Vec<f32>> {
        let p = self.entries.next().ok_or("missing model parameter")?;
        let count = shape
            .iter()
            .try_fold(1usize, |n, &v| n.checked_mul(v))
            .ok_or("parameter shape overflow")?;
        if p.name != name
            || p.shape != shape
            || p.values.len() != count
            || p.values.iter().any(|v| !v.is_finite())
        {
            return Err(format!("invalid parameter {name}").into());
        }
        Ok(p.values.clone())
    }
    fn tensor(&mut self, name: &str, shape: &[usize]) -> Result<Tensor> {
        Ok(Tensor::from_vec(
            if shape.len() == 1 { 1 } else { shape[0] },
            *shape.last().ok_or("empty shape")?,
            self.values(name, shape)?,
        )?)
    }
    fn norm(&mut self, prefix: &str, width: usize) -> Result<InferenceOp> {
        Ok(InferenceOp::LayerNorm {
            gain: self.tensor(&format!("{prefix}.gain"), &[width])?,
            bias: self.tensor(&format!("{prefix}.bias"), &[width])?,
            epsilon: 1e-5,
        })
    }
    fn linear(&mut self, prefix: &str, input: usize, output: usize) -> Result<InferenceOp> {
        Ok(InferenceOp::Linear {
            weight: self.tensor(&format!("{prefix}.weight"), &[input, output])?,
            bias: self.tensor(&format!("{prefix}.bias"), &[output])?,
        })
    }
}

fn plan(c: &Config, case: &Case) -> Result<ByteDecoderPlan> {
    let layout = NdLayout::contiguous(&[c.batch, c.steps, c.width])?;
    let mut p = Cursor {
        entries: case.parameters.iter(),
    };
    let token = p.tensor("token_embedding", &[256, c.width])?;
    let position = p.tensor("position_embedding", &[c.steps, c.width])?;
    let geometry = if case.geometry {
        let projection = InferencePlan::from_operations(
            layout.clone(),
            vec![p.linear("geometry.projection", c.width, c.geometry_cols)?],
        )?;
        let decay = p.values("geometry.raw_decay", &[c.geometry_cols / 2])?;
        let phase = p.values("geometry.raw_phase", &[c.geometry_cols / 2])?;
        let gains = (0..c.blocks.len())
            .map(|i| p.values(&format!("geometry.raw_gain.{i}"), &[c.heads]))
            .collect::<Result<Vec<_>>>()?;
        let geometry =
            ByteDecoderGeometryPlan::new(&projection, &decay, &phase, &gains, c.curvature)?;
        Some(if let Some(mix) = &case.mixture {
            let routers = (0..c.blocks.len())
                .map(|i| {
                    p.values(
                        &format!("geometry.mixture_logits.{i}"),
                        &[c.heads, mix.metrics.len()],
                    )
                })
                .collect::<Result<Vec<_>>>()?;
            let geometry = geometry.with_mixture(&mix.metrics, &routers, &mix.scales)?;
            if mix.query_projection.is_some() {
                let input = NdLayout::contiguous(&[c.batch, c.steps, c.geometry_cols])?;
                let projections = (0..c.blocks.len())
                    .map(|i| {
                        Ok(InferencePlan::from_operations(
                            input.clone(),
                            vec![p.linear(
                                &format!("geometry.query_projection.{i}"),
                                c.geometry_cols,
                                c.heads * mix.metrics.len(),
                            )?],
                        )?)
                    })
                    .collect::<Result<Vec<_>>>()?;
                geometry.with_query_projections(&projections)?
            } else {
                geometry
            }
        } else if let Some(metrics) = &case.head_pair_metrics {
            geometry.with_head_pair_metrics(metrics)?
        } else {
            geometry.with_pair_metric(
                case.pair_metric
                    .unwrap_or(ByteDecoderPairMetric::PoincareSquared),
            )
        })
    } else {
        None
    };
    let mut blocks = Vec::new();
    for (i, &topos) in c.blocks.iter().enumerate() {
        let prefix = format!("block.{i}");
        let pre = InferencePlan::from_operations(
            layout.clone(),
            vec![p.norm(&format!("{prefix}.pre"), c.width)?],
        )?;
        let fused = p.values(&format!("{prefix}.qkv.weight"), &[c.width, 3 * c.width])?;
        let bias = p.values(&format!("{prefix}.qkv.bias"), &[3 * c.width])?;
        let mut projections = Vec::new();
        for slot in 0..3 {
            let weight = (0..c.width)
                .flat_map(|row| {
                    fused[row * 3 * c.width + slot * c.width
                        ..row * 3 * c.width + (slot + 1) * c.width]
                        .iter()
                        .copied()
                })
                .collect();
            projections.push((
                Tensor::from_vec(c.width, c.width, weight)?,
                Tensor::from_vec(
                    1,
                    c.width,
                    bias[slot * c.width..(slot + 1) * c.width].to_vec(),
                )?,
            ));
        }
        projections.push((
            p.tensor(&format!("{prefix}.output.weight"), &[c.width, c.width])?,
            p.tensor(&format!("{prefix}.output.bias"), &[c.width])?,
        ));
        let attention = AttentionInferencePlan::from_parameters(
            layout.clone(),
            c.heads,
            AttentionMask::Causal { query_offset: 0 },
            std::array::from_fn(|j| (&projections[j].0, &projections[j].1)),
        )?;
        let mut operations = vec![
            p.norm(&format!("{prefix}.feed"), c.width)?,
            p.linear(&format!("{prefix}.up"), c.width, c.hidden)?,
            InferenceOp::Gelu,
        ];
        if topos {
            operations.push(InferenceOp::ToposResonator {
                gate: p.tensor(&format!("{prefix}.topos_gate"), &[c.hidden])?,
                kernel: ToposResonatorKernel::new(0.2, 0.12, 0.3, 4)?,
                max_volume: c.batch * c.steps * c.hidden,
            });
        }
        operations.push(p.linear(&format!("{prefix}.down"), c.hidden, c.width)?);
        let feed = InferencePlan::from_operations(layout.clone(), operations)?;
        blocks.push(ResidualAttentionPlan::from_plans(&pre, &attention, &feed)?);
    }
    let head = InferencePlan::from_operations(
        layout,
        vec![
            p.norm("head", c.width)?,
            p.linear("head.output", c.width, 256)?,
        ],
    )?;
    if p.entries.next().is_some() {
        return Err("unexpected trailing model parameter".into());
    }
    let ordinary = ByteDecoderPlan::from_plans(&token, &position, &blocks, &head)?;
    Ok(match geometry {
        Some(g) => ordinary.with_causal_geometry(g)?,
        None => ordinary,
    })
}

#[cfg(feature = "wgpu")]
async fn read_case_parameters(
    model: &ResidentByteDecoder,
    case: &Case,
    revision: usize,
) -> Result<Vec<Vec<f32>>> {
    let parameters = model.parameter_snapshot();
    let snapshot = model
        .tensor_device()
        .snapshot_many(&parameters.values().iter().collect::<Vec<_>>())?;
    #[cfg(not(target_arch = "wasm32"))]
    let values = snapshot.read()?;
    #[cfg(target_arch = "wasm32")]
    let values = snapshot.read_async().await?;
    case.check_readback(&values, revision)?;
    Ok(values)
}

#[cfg(feature = "wgpu")]
async fn evaluate(
    model: &mut ResidentByteDecoder,
    r: &Request,
    case: usize,
    rejection_context: bool,
) -> Result<EvaluationPoint> {
    let revision = model.parameter_snapshot().revision().try_into()?;
    let docs: Vec<_> = r.validation_documents.iter().map(Vec::as_slice).collect();
    let mut losses = Vec::new();
    let spec = CrossEntropySpec::new(ClassReduction::Mean, -100, 0.)?;
    for selections in &r.validation_batches {
        let batch = ByteLmBatch::from_documents(&docs, selections, r.config.steps)?;
        let resident = model.prepare_batch(&batch)?;
        let tape = model.forward(&resident)?;
        losses.push(
            tape.next_byte_loss(spec)?
                .into_cross_entropy_scalar()
                .ok_or("validation requires a scalar cross-entropy loss")?,
        );
    }
    let mut issue = None;
    let batch_losses = CrossEntropyScalar::read_batch(&losses, |item| issue = Some(item))
        .await
        .map_err(|source| validation_error(case, revision, rejection_context, source, issue))?;
    Ok(EvaluationPoint {
        revision,
        batch_losses,
    })
}

#[cfg(feature = "wgpu")]
fn validation_error(
    case: usize,
    revision: u32,
    enabled: bool,
    source: st_backend_wgpu::resident_tensor::TensorError,
    issue: Option<CrossEntropyScalarIssue>,
) -> Box<dyn std::error::Error> {
    // The first failing batch need not be the one that determines the
    // collection-wide error. Preserve the latter for typed Rust callers.
    let source: Box<dyn std::error::Error> = if matches!(
        source,
        st_backend_wgpu::resident_tensor::TensorError::Readback
    ) && issue
        .is_some_and(CrossEntropyScalarIssue::negative_only)
    {
        "non-finite or negative validation loss".into()
    } else {
        Box::new(source)
    };
    readback_error(enabled, source, || {
        validation_location(case, revision, issue)
    })
}

#[cfg(any(feature = "wgpu", test))]
impl Case {
    fn check_readback(&self, values: &[Vec<f32>], cursor: usize) -> Result<()> {
        if self.parameters.len() != values.len() {
            return Err("parameter readback count differs from request".into());
        }
        for (parameter, actual) in self.parameters.iter().zip(values) {
            if parameter.values.len() != actual.len() {
                return Err("parameter readback length differs from request".into());
            }
            if (cursor == 0 || self.parameter_frozen(&parameter.name))
                && !policy::same_bits(&parameter.values, actual)
            {
                if cursor == 0 {
                    return Err("compiled parameter order or initial values differ".into());
                }
                return Err("frozen geometry/router changed during the study".into());
            }
        }
        Ok(())
    }
}

#[cfg(any(feature = "wgpu", test))]
#[derive(Clone, Copy)]
enum FinalModel<'a> {
    ReportOnly,
    Save {
        unchanged: Option<&'a ByteDecoderCheckpoint>,
    },
}

#[cfg(any(feature = "wgpu", test))]
impl Request {
    fn checked_final_model(
        &self,
        case: &Case,
        cursor: usize,
        checkpoint: Option<&ByteDecoderCheckpoint>,
        reported: &[Vec<f32>],
        output: FinalModel<'_>,
    ) -> Result<Option<String>> {
        // Report-only SGD needs no second read. AdamW already takes one
        // to report its moments; check it before publishing either result.
        let Some(checkpoint) = checkpoint else {
            return if matches!(output, FinalModel::ReportOnly)
                && self.optimizer().config()?.is_none()
            {
                Ok(None)
            } else {
                Err("missing model checkpoint".into())
            };
        };
        if checkpoint.attempted_revision() != cursor as u64 {
            return Err("captured model revision differs from study cursor".into());
        }
        self.optimizer()
            .validate_model(case, checkpoint, cursor.try_into()?)?;
        let FinalModel::Save { unchanged } = output else {
            checkpoint.check_report_readback(reported)?;
            return Ok(None);
        };
        let json = checkpoint.to_json_matching_readback(reported)?;
        if let Some(previous) = unchanged {
            // Compare canonical models, not the caller's JSON formatting.
            if previous.to_json()? != json {
                return Err("model or optimizer changed without an update".into());
            }
        }
        Ok(Some(json))
    }
}

impl ByteCorpusStudy {
    // Keep the four-field wire layout even for non-self-describing codecs.
    // Only double-rounding-sensitive inputs need to opt out of legacy resume.
    fn checkpoint_schema(&self) -> String {
        let mut schema = self.request.checkpoint_schema().to_owned();
        if self
            .request
            .cases
            .iter()
            .flat_map(|c| &c.parameters)
            .any(|p| p.differs_from_legacy)
        {
            schema.push_str(DIRECT_F32);
        }
        schema
    }

    // Keep ordinary source JSON stable. A Value round trip can put a
    // decimal on the opposite side of an f32 tie; repair only those words.
    fn control_source(&self, input: &[u8]) -> Result<Value> {
        let mut source: Value = serde_json::from_slice(input)?;
        for (case, model) in source
            .get_mut("cases")
            .and_then(Value::as_array_mut)
            .ok_or("missing cases")?
            .iter_mut()
            .zip(&self.request.cases)
        {
            for (record, p) in case
                .get_mut("parameters")
                .and_then(Value::as_array_mut)
                .ok_or("missing parameters")?
                .iter_mut()
                .zip(&model.parameters)
            {
                // Serde also accepts [name, shape, values]. Normalize this
                // legacy spelling before controls access records by name.
                if record.is_array() {
                    let values = record.get_mut(2).ok_or("missing positional values")?.take();
                    *record = json!({"name": p.name, "shape": p.shape, "values": values});
                }
                for (number, &word) in record
                    .get_mut("values")
                    .and_then(Value::as_array_mut)
                    .ok_or("missing values")?
                    .iter_mut()
                    .zip(&p.values)
                {
                    if number.to_string().parse::<f32>()?.to_bits() != word.to_bits() {
                        *number = Value::from(word);
                    }
                }
            }
        }
        Ok(source)
    }

    fn check_controls(&self, output: &str) -> Result<Self> {
        let extended = Self::from_json(output.as_bytes())?;
        if extended.request.cases.len() < self.request.cases.len()
            || self
                .request
                .cases
                .iter()
                .zip(&extended.request.cases)
                .any(|(old, new)| {
                    old.name != new.name
                        || old.parameters.len() != new.parameters.len()
                        || old.parameters.iter().zip(&new.parameters).any(|(a, b)| {
                            a.name != b.name
                                || a.shape != b.shape
                                || !policy::same_bits(&a.values, &b.values)
                        })
                })
        {
            return Err("JSON materialization changed a source model's initial bits".into());
        }
        Ok(extended)
    }

    /// CPU-only preflight. Exact input bytes (including whitespace) define the
    /// identity of a study, so retain the original request alongside checkpoints.
    pub fn from_json(input: &[u8]) -> Result<Self> {
        Ok(Self {
            request: parse(input)?,
            request_sha256: format!("{:x}", Sha256::digest(input)),
        })
    }

    pub fn total_updates(&self) -> usize {
        self.request.train_batches.len()
    }

    /// Geometry design, independent of optimizer/clipping recipes.
    pub fn design_schema(&self) -> &str {
        self.request.design_schema()
    }

    /// Canonical float32 controls. Legacy requests report stateless SGD.
    pub fn optimizer_recipe_json(&self) -> Result<String> {
        Ok(serde_json::to_string(&json!(self.request.optimizer()))?)
    }

    /// Canonical float32 clipping controls. Legacy requests report disabled.
    pub fn gradient_clip_recipe_json(&self) -> Result<String> {
        Ok(serde_json::to_string(&json!(self
            .request
            .gradient_clip_recipe()))?)
    }

    pub fn request_sha256(&self) -> &str {
        &self.request_sha256
    }

    /// Decode and validate every case before the caller requests a GPU.
    pub fn checkpoint_from_json(&self, input: &[u8]) -> Result<ByteCorpusStudyCheckpoint> {
        if input.len() > BYTE_CORPUS_STUDY_MAX_BYTES {
            return Err("study checkpoint exceeds 64 MiB".into());
        }
        let checkpoint: ByteCorpusStudyCheckpoint = serde_json::from_slice(input)?;
        self.checked_models(&checkpoint)?;
        Ok(checkpoint)
    }

    /// Extract one model only after validating the entire request-bound study.
    /// This is CPU-only and preserves topology, learned geometry/router values
    /// and the attempted revision, including at a partial update boundary.
    /// The model alone has no study identity, histories or frozen-rate policy:
    /// retain the request and study checkpoint for provenance and study resume.
    /// Extraction is not a quality gate, promotion decision or training attestation.
    pub fn case_checkpoint(
        &self,
        checkpoint: &ByteCorpusStudyCheckpoint,
        case_name: &str,
    ) -> Result<ByteDecoderCheckpoint> {
        let models = self.checked_models(checkpoint)?;
        checkpoint
            .cases
            .iter()
            .zip(models)
            .find_map(|(case, model)| (case.name == case_name).then_some(model))
            .ok_or_else(|| "unknown study case name".into())
    }

    /// Conservative bound through the final update, including escaped model
    /// JSON, case names and all scalar histories. Numeric text can grow after
    /// training even when the original request used compact literals like 1e-4.
    pub fn checkpoint_size_bound(&self) -> Result<usize> {
        let mut bound = serde_json::to_vec(&ByteCorpusStudyCheckpoint {
            schema: self.checkpoint_schema(),
            request_sha256: self.request_sha256.clone(),
            completed_updates: self.total_updates() as u32,
            cases: self
                .request
                .cases
                .iter()
                .map(|case| CaseCheckpoint {
                    name: case.name.clone(),
                    model_json: String::new(),
                    training: Vec::new(),
                    validation: Vec::new(),
                })
                .collect(),
        })?
        .len();
        let evaluations = (0..=self.total_updates())
            .filter(|&n| self.evaluation_boundary(n))
            .count();
        for case in &self.request.cases {
            let model_bytes = self
                .request
                .initial_checkpoint(case)?
                .escaped_json_size_bound()?;
            let history_bytes = self.total_updates() * 64
                + evaluations * (64 + self.request.validation_batches.len() * 32);
            bound = bound
                .checked_add(model_bytes)
                .and_then(|n| n.checked_add(history_bytes))
                .ok_or("checkpoint size overflow")?;
        }
        Ok(bound)
    }

    fn evaluation_boundary(&self, revision: usize) -> bool {
        revision.is_multiple_of(self.request.checkpoint_every) || revision == self.total_updates()
    }

    // Both checkpoint and report histories must cover the entire claimed
    // interval. Matching a saved prefix alone says nothing about the suffix.
    fn history_matches<'a>(
        &self,
        cursor: usize,
        training: &[TrainingPoint],
        mut validation: impl Iterator<Item = (u32, &'a [f32])>,
    ) -> bool {
        let mut expected = (0..=cursor).filter(|&n| self.evaluation_boundary(n));
        training.len() == cursor
            && training
                .iter()
                .enumerate()
                .all(|(i, point)| point.revision as usize == i + 1 && valid_ce(point.ce))
            && validation.all(|(revision, losses)| {
                expected.next() == Some(revision as usize)
                    && losses.len() == self.request.validation_batches.len()
                    && losses.iter().copied().all(valid_ce)
            })
            && expected.next().is_none()
    }

    fn checked_models(
        &self,
        checkpoint: &ByteCorpusStudyCheckpoint,
    ) -> Result<Vec<ByteDecoderCheckpoint>> {
        let cursor = checkpoint.completed_updates();
        if checkpoint.schema != self.checkpoint_schema()
            || checkpoint.request_sha256 != self.request_sha256
            || cursor > self.total_updates()
            || checkpoint.cases.len() != self.request.cases.len()
        {
            return Err("checkpoint schema, request identity, cursor or case count differs".into());
        }
        checkpoint
            .cases
            .iter()
            .zip(&self.request.cases)
            .map(|(saved, case)| {
                if saved.name != case.name
                    || !self.history_matches(
                        cursor,
                        &saved.training,
                        saved
                            .validation
                            .iter()
                            .map(|p| (p.revision, p.batch_losses.as_slice())),
                    )
                {
                    return Err("checkpoint case identity or history differs".into());
                }
                let model = ByteDecoderCheckpoint::from_json(&saved.model_json)?;
                self.request.optimizer().validate_model(case, &model, checkpoint.completed_updates)?;
                let initial = self.request.initial_checkpoint(case)?;
                if model.attempted_revision() != cursor as u64
                    || model.topology_json()? != initial.topology_json()?
                    || (cursor == 0 && model.to_json()? != initial.to_json()?)
                    || (case.frozen() && !model.geometry_parameters_match(&initial)?)
                    || (case.router_frozen() && !mixture::routers_match(&model, &initial))
                    || !query::frozen_projections_match(case, &model, &initial)?
                {
                    return Err(
                        "checkpoint model revision, optimizer, topology or initial/frozen values differ"
                            .into(),
                    );
                }
                Ok(model)
            })
            .collect()
    }

    /// Validate the absolute stop cursor and optional checkpoint without a GPU.
    pub fn validate_segment(
        &self,
        resume: Option<&ByteCorpusStudyCheckpoint>,
        stop_after: usize,
    ) -> Result<()> {
        self.checked_segment(resume, stop_after).map(drop)
    }

    fn checked_segment(
        &self,
        resume: Option<&ByteCorpusStudyCheckpoint>,
        stop_after: usize,
    ) -> Result<Option<Vec<ByteDecoderCheckpoint>>> {
        if stop_after > self.total_updates()
            || resume.is_some_and(|c| c.completed_updates() > stop_after)
        {
            return Err("stop cursor must lie between saved cursor and total updates".into());
        }
        if self.checkpoint_size_bound()? > BYTE_CORPUS_STUDY_MAX_BYTES {
            return Err("study checkpoint worst-case size exceeds 64 MiB; reduce the study before requesting a GPU".into());
        }
        resume.map(|c| self.checked_models(c)).transpose()
    }

    /// Check all cases before requesting a runtime. Pass the result to
    /// `advance_prepared` instead of decoding every model again after setup.
    #[cfg(any(feature = "wgpu", test))]
    pub fn prepare_advance(
        &self,
        resume: Option<&ByteCorpusStudyCheckpoint>,
        stop_after: usize,
    ) -> Result<ByteCorpusPreparedAdvance> {
        let models = self.checked_segment(resume, stop_after)?;
        let restored = resume.zip(models).map(|(checkpoint, models)| {
            models
                .into_iter()
                .zip(&checkpoint.cases)
                .map(|(model, case)| RestoredCase {
                    model,
                    training: case.training.clone(),
                    validation: case.validation.clone(),
                })
                .collect()
        });
        Ok(ByteCorpusPreparedAdvance {
            request_sha256: self.request_sha256.clone(),
            start: resume.map_or(0, ByteCorpusStudyCheckpoint::completed_updates),
            stop_after,
            restored,
            #[cfg(feature = "wgpu")]
            rejection_context: false,
        })
    }

    #[cfg(any(feature = "wgpu", test))]
    fn check_prepared(&self, prepared: &ByteCorpusPreparedAdvance) -> Result<()> {
        if prepared.request_sha256 != self.request_sha256 {
            return Err("prepared advance belongs to a different study request".into());
        }
        Ok(())
    }

    /// Run without returning a checkpoint, accepting each update before the next forward.
    #[cfg(feature = "wgpu")]
    pub async fn run(&self, runtime: WgpuRuntime) -> Result<Value> {
        self.run_report(runtime, StudyOutput::Report).await
    }

    /// Run without checkpoint capture, annotating validated update rejections
    /// as in [`ByteCorpusPreparedAdvance::with_rejection_context`]. The usual
    /// [`Self::run`] returns the underlying training error directly instead.
    #[cfg(feature = "wgpu")]
    pub async fn run_with_rejection_context(&self, runtime: WgpuRuntime) -> Result<Value> {
        self.run_report(runtime, StudyOutput::ReportWithRejectionContext)
            .await
    }

    #[cfg(feature = "wgpu")]
    async fn run_report(&self, runtime: WgpuRuntime, output: StudyOutput) -> Result<Value> {
        Ok(self
            .execute(
                runtime,
                None,
                self.total_updates(),
                output,
                None::<UpdateObserverFn>,
                None::<ForwardObserverFn>,
            )
            .await?
            .0)
    }

    /// Observe each submitted update before reading its acceptance receipt.
    ///
    /// The callback receives the case name, one-based attempted update, and an
    /// immutable model. Submission is not acceptance: ordinary receipt checks
    /// still apply. Returning an error aborts the observed run.
    ///
    /// A caller can retain `model.checkpoint_snapshot()` and read it only after
    /// this run returns, freezing weights and optimizer state without adding
    /// another per-update CPU wait. Alternatively, retain `model.retain_checkpoint()`
    /// and submit its `snapshot()` copies only after this run returns. The former
    /// adds GPU copies between updates; both change resource lifetimes and host work.
    /// A passing observed run does not establish that `run()` is deterministic.
    /// An ordinary `run()` does not install observers or take observer-requested snapshots.
    #[cfg(feature = "wgpu")]
    pub async fn run_with_update_observer(
        &self,
        runtime: WgpuRuntime,
        mut observer: impl FnMut(&str, usize, &ResidentByteDecoder) -> Result<()>,
    ) -> Result<Value> {
        Ok(self
            .execute(
                runtime,
                None,
                self.total_updates(),
                StudyOutput::Report,
                Some(|name: &str, update, step: SubmittedStep<'_>| {
                    observer(name, update, step.model)
                }),
                None::<ForwardObserverFn>,
            )
            .await?
            .0)
    }

    /// Advance all cases to an absolute cursor. Every update receipt must be
    /// accepted before a new checkpoint is returned. Failure/cancellation drops
    /// these local models, leaving the caller's last checkpoint unchanged.
    /// Pausing does not add evaluations to the request's original schedule.
    #[cfg(feature = "wgpu")]
    pub async fn advance(
        &self,
        runtime: WgpuRuntime,
        resume: Option<&ByteCorpusStudyCheckpoint>,
        stop_after: usize,
    ) -> Result<ByteCorpusStudySegment> {
        let prepared = self.prepare_advance(resume, stop_after)?;
        self.advance_prepared(runtime, prepared).await
    }

    /// Consume exactly the previously checked segment for this request. No
    /// caller-supplied cursor or checkpoint can override the checked inputs.
    #[cfg(feature = "wgpu")]
    pub async fn advance_prepared(
        &self,
        runtime: WgpuRuntime,
        prepared: ByteCorpusPreparedAdvance,
    ) -> Result<ByteCorpusStudySegment> {
        let (report, checkpoint) = self
            .execute_with_training_vjp(
                runtime,
                prepared,
                true,
                None::<UpdateObserverFn>,
                |_, _, model, tape, seed| Ok(model.backward(tape, seed)?),
                |_, _, _| Ok(()),
            )
            .await?;
        Ok(ByteCorpusStudySegment {
            report,
            checkpoint: checkpoint.ok_or("missing captured checkpoint")?,
        })
    }

    #[cfg(feature = "wgpu")]
    fn prepare_execution(
        &self,
        resume: Option<&ByteCorpusStudyCheckpoint>,
        stop_after: usize,
        output: StudyOutput,
    ) -> Result<ByteCorpusPreparedAdvance> {
        // Legacy report-only SGD studies need not fit a checkpoint. Reporting
        // a rejected update must not turn a full run into a segment advance.
        let prepared = if !matches!(output, StudyOutput::Checkpoint)
            && resume.is_none()
            && self.request.optimizer.is_none()
        {
            ByteCorpusPreparedAdvance {
                request_sha256: self.request_sha256.clone(),
                start: 0,
                stop_after,
                restored: None,
                rejection_context: false,
            }
        } else {
            self.prepare_advance(resume, stop_after)?
        };
        Ok(match output {
            StudyOutput::ReportWithRejectionContext => prepared.with_rejection_context(),
            StudyOutput::Report | StudyOutput::Checkpoint => prepared,
        })
    }

    #[cfg(feature = "wgpu")]
    async fn execute<F, G>(
        &self,
        runtime: WgpuRuntime,
        resume: Option<&ByteCorpusStudyCheckpoint>,
        stop_after: usize,
        output: StudyOutput,
        observer: Option<F>,
        mut forward_observer: Option<G>,
    ) -> Result<(Value, Option<ByteCorpusStudyCheckpoint>)>
    where
        F: FnMut(&str, usize, SubmittedStep<'_>) -> Result<()>,
        G: FnMut(&str, usize, &ResidentByteDecoder, &ResidentByteDecoderForward) -> Result<()>,
    {
        let prepared = self.prepare_execution(resume, stop_after, output)?;
        self.execute_with_training_vjp(
            runtime,
            prepared,
            matches!(output, StudyOutput::Checkpoint),
            observer,
            |name, update, model, tape, seed| {
                if let Some(observe) = forward_observer.as_mut() {
                    observe(name, update, model, tape)?;
                }
                Ok(model.backward(tape, seed)?)
            },
            |_, _, _| Ok(()),
        )
        .await
    }

    #[cfg(feature = "wgpu")]
    async fn execute_with_training_vjp<F>(
        &self,
        runtime: WgpuRuntime,
        prepared: ByteCorpusPreparedAdvance,
        capture: bool,
        mut observer: Option<F>,
        mut training_vjp: impl FnMut(
            &str,
            usize,
            &mut ResidentByteDecoder,
            &ResidentByteDecoderForward,
            &ResidentTensor,
        ) -> Result<ResidentByteDecoderVjp>,
        mut after_accept: impl FnMut(&str, &TrainingPoint, SubmittedStep<'_>) -> Result<()>,
    ) -> Result<(Value, Option<ByteCorpusStudyCheckpoint>)>
    where
        F: FnMut(&str, usize, SubmittedStep<'_>) -> Result<()>,
    {
        self.check_prepared(&prepared)?;
        let ByteCorpusPreparedAdvance {
            start,
            stop_after,
            restored,
            rejection_context,
            ..
        } = prepared;
        let mut restored = restored.map(Vec::into_iter);
        if format!("{:?}", runtime.adapter_info().device_type) == "Cpu" {
            return Err("real GPU required for this resident learning study".into());
        }
        let r = &self.request;
        let gradient_clip = r.gradient_clip_recipe().clip()?;
        // This only verifies the frozen initialization on the selected device.
        // Fitting is a separate preparation API; resume never changes gains.
        calibration::verify_initial(r, &runtime)
            .await
            .map_err(|source| {
                readback_error(rejection_context, source, || "initial calibration".into())
            })?;
        let documents: Vec<_> = r.train_documents.iter().map(Vec::as_slice).collect();
        let mut reports = Vec::new();
        let mut saved_cases = Vec::new();
        for (case_index, case) in r.cases.iter().enumerate() {
            let saved = restored
                .as_mut()
                .map(|cases| cases.next().ok_or("missing prepared case"))
                .transpose()?;
            let mut model = match &saved {
                Some(saved) => saved.model.restore_wgpu(runtime.clone())?,
                None => plan(&r.config, case)?.compile_training_wgpu(runtime.clone())?,
            };
            if saved.is_none() {
                if let Some(config) = r.optimizer().config()? {
                    model.enable_adamw(config)?;
                }
            }
            // The request order is the validated model owner order. A single
            // policy drives rates, frozen checkpoint guards and reported counts.
            if model.parameter_layout().len() != case.parameters.len() {
                return Err("compiled parameter count differs".into());
            }
            let rates: Vec<_> = case
                .parameters
                .iter()
                .map(|p| {
                    if case.parameter_frozen(&p.name) {
                        0.
                    } else {
                        r.rate
                    }
                })
                .collect();
            let adamw_steps = r
                .optimizer()
                .config()?
                .map(|_| r.optimizer().steps(case, r.rate))
                .transpose()?;
            let (mut training, mut evaluations, unchanged) = if let Some(saved) = saved {
                let unchanged = (capture && start == stop_after).then_some(saved.model);
                (saved.training, saved.validation, unchanged)
            } else {
                read_case_parameters(&model, case, 0)
                    .await
                    .map_err(|source| {
                        readback_error(rejection_context, source, || {
                            format!("case {}, initial parameters", case_index + 1)
                        })
                    })?;
                (
                    Vec::new(),
                    vec![evaluate(&mut model, r, case_index + 1, rejection_context).await?],
                    None,
                )
            };
            run_accepted_updates(
                &mut model,
                case_index,
                r.train_batches
                    .iter()
                    .enumerate()
                    .take(stop_after)
                    .skip(start),
                |model, at, selections| {
                    let batch =
                        ByteLmBatch::from_documents(&documents, selections, r.config.steps)?;
                    let resident = model.prepare_batch(&batch)?;
                    let tape = model.forward(&resident)?;
                    let head_ce = tape.next_byte_graph_loss(CrossEntropySpec::new(
                        ClassReduction::Mean,
                        -100,
                        0.,
                    )?)?;
                    let gradients = training_vjp(
                        &case.name,
                        at.update,
                        model,
                        &tape,
                        head_ce.loss().prediction_gradient(),
                    )?;
                    let update = match (&adamw_steps, gradient_clip) {
                        (Some(steps), Some(clip)) => {
                            model.adamw_with_steps_clipped(&gradients, steps, clip)?
                        }
                        (None, Some(clip)) => {
                            model.sgd_with_rates_clipped(&gradients, &rates, clip)?
                        }
                        (Some(steps), None) => model.adamw_with_steps(&gradients, steps)?,
                        (None, None) => model.sgd_with_rates(&gradients, &rates)?,
                    };
                    if let Some(observe) = observer.as_mut() {
                        observe(
                            &case.name,
                            at.update,
                            SubmittedStep {
                                model,
                                tape: &tape,
                                gradients: &gradients,
                            },
                        )?;
                    }
                    Ok((update, head_ce, (gradients, tape, resident)))
                },
                async |model, at, (update, head_ce, submitted_values)| {
                    let receipt = if rejection_context {
                        model.snapshot_training_ce(&update, &head_ce)?
                    } else {
                        update.snapshot_with_scalar(head_ce.loss().value())?
                    };
                    let mut evidence = None;
                    let result = receipt
                        .read_observing_rejection(|summary| evidence = Some(summary))
                        .await;
                    let (revision, ce) = match (result, evidence) {
                        (Err(source), Some(summary)) if rejection_context => {
                            let (_, tape, _) = &submitted_values;
                            return Err(annotate_rejection(
                                at.case,
                                at.update,
                                summary,
                                source,
                                model.rejected_residual_guards(tape, summary.attempted_revision),
                            )
                            .await);
                        }
                        (result, _) => result.map_err(|source| {
                            readback_error(rejection_context, Box::new(source), || {
                                format!("case {}, update {} receipt", at.case, at.update)
                            })
                        })?,
                    };
                    let point = TrainingPoint::from_accepted_update(at.update, revision, ce)?;
                    // Evaluation rebinds the graph inputs. Only this interval has
                    // both the accepted scalar and the original training buffers.
                    let (gradients, tape, _) = &submitted_values;
                    after_accept(
                        &case.name,
                        &point,
                        SubmittedStep {
                            model,
                            tape,
                            gradients,
                        },
                    )?;
                    training.push(point);
                    if self.evaluation_boundary(at.update) {
                        evaluations.push(evaluate(model, r, at.case, rejection_context).await?);
                    }
                    // Keep the original forward and VJP resources alive through the readback.
                    drop(submitted_values);
                    Ok(())
                },
            )
            .await?;
            let final_values = read_case_parameters(&model, case, stop_after)
                .await
                .map_err(|source| {
                    readback_error(rejection_context, source, || {
                        format!(
                            "case {}, final parameters at revision {stop_after}",
                            case_index + 1
                        )
                    })
                })?;
            let mut report = json!({"name":case.name,"seed":case.seed,"geometry":case.geometry,
                "parameter_tensors":case.parameters.len(),
                "parameter_scalars":case.parameters.iter().map(|p| p.values.len()).sum::<usize>(),
                "training":training,"validation":evaluations.iter().map(|e| e.report(r)).collect::<Vec<_>>(),
                "final_parameters":final_values});
            if r.controls() {
                report["geometry_update"] = json!(case.geometry_update);
                report["trainable_parameter_scalars"] = json!(case
                    .parameters
                    .iter()
                    .filter(|p| !case.parameter_frozen(&p.name))
                    .map(|p| p.values.len())
                    .sum::<usize>());
            }
            if let Some(mix) = &case.mixture {
                report["mixture"] = json!(mix);
            } else if let Some(metrics) = &case.head_pair_metrics {
                report["head_pair_metrics"] = json!(metrics);
            } else if r.metric_controls() {
                report["pair_metric"] = json!(case.pair_metric);
            }
            if r.calibration_controls() {
                report["bias_initialization"] = json!(case.bias_initialization);
            }
            let checkpoint = if capture || adamw_steps.is_some() {
                let readback = model.checkpoint_snapshot()?;
                #[cfg(not(target_arch = "wasm32"))]
                let checkpoint = readback.read();
                #[cfg(target_arch = "wasm32")]
                let checkpoint = readback.read_async().await;
                Some(checkpoint.map_err(|source| {
                    readback_error(rejection_context, source.into(), || {
                        format!(
                            "case {}, checkpoint at revision {stop_after}",
                            case_index + 1
                        )
                    })
                })?)
            } else {
                None
            };
            let model_json = r
                .checked_final_model(
                    case,
                    stop_after,
                    checkpoint.as_ref(),
                    &final_values,
                    if capture {
                        FinalModel::Save {
                            unchanged: unchanged.as_ref(),
                        }
                    } else {
                        FinalModel::ReportOnly
                    },
                )
                .map_err(|source| {
                    readback_error(rejection_context, source, || {
                        format!(
                            "case {}, final model at revision {stop_after}",
                            case_index + 1
                        )
                    })
                })?;
            if r.optimizer.is_some() {
                report["optimizer_state"] = checkpoint
                    .as_ref()
                    .map(|c| c.adamw_json())
                    .transpose()?
                    .unwrap_or(Value::Null);
            }
            reports.push(report);
            if let Some(model_json) = model_json {
                saved_cases.push(CaseCheckpoint {
                    name: case.name.clone(),
                    model_json,
                    training,
                    validation: evaluations,
                });
            }
        }
        let schema = r.report_schema(stop_after == self.total_updates());
        let mut report = json!({"schema":schema,"engine":"spiraltorch","request_sha256":self.request_sha256,
            "adapter":format!("{:?}",runtime.adapter_info()),"cases":reports,
            "scope":"Document-held-out byte corpus pilot; no language-quality superiority or speed claim"});
        if r.calibration_controls() {
            report["bias_calibration"] = json!(r.bias_calibration);
        }
        if r.optimizer.is_some() {
            report["design_schema"] = json!(r.design_schema());
            report["optimizer"] = json!(r.optimizer());
        }
        if r.gradient_clip.is_some() {
            report["gradient_clip"] = json!(r.gradient_clip_recipe());
        }
        let checkpoint = capture.then(|| ByteCorpusStudyCheckpoint {
            schema: self.checkpoint_schema(),
            request_sha256: self.request_sha256.clone(),
            completed_updates: stop_after as u32,
            cases: saved_cases,
        });
        Ok((report, checkpoint))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(feature = "wgpu")]
    #[test]
    fn negative_validation_loss_keeps_the_study_error_without_losing_its_batch() {
        use st_backend_wgpu::resident_tensor::{loss::CrossEntropyGuardWords, TensorError};
        let issue = CrossEntropyScalarIssue {
            index: 2,
            scalar_finite: true,
            scalar_negative: true,
            guard: 0,
            sources: CrossEntropyGuardWords {
                local: 0,
                prediction: 0,
                target: 0,
            },
        };
        let original = validation_error(5, 3, false, TensorError::Readback, Some(issue));
        assert_eq!(
            original.to_string(),
            "non-finite or negative validation loss"
        );
        let located = validation_error(5, 3, true, TensorError::Readback, Some(issue));
        assert!(located.to_string().starts_with("byte study case 5, validation at revision 3, batch 3 (scalar_finite=true, scalar_negative=true,"));
        assert_eq!(located.source().unwrap().to_string(), original.to_string());
        let mixed = validation_error(5, 3, false, TensorError::NonFinite, Some(issue));
        assert!(matches!(
            mixed.downcast_ref::<TensorError>(),
            Some(TensorError::NonFinite)
        ));
        let located = validation_error(5, 3, true, TensorError::NonFinite, Some(issue));
        assert!(located
            .to_string()
            .contains("batch 3 (scalar_finite=true, scalar_negative=true,"));
        assert!(matches!(
            located.source().unwrap().downcast_ref::<TensorError>(),
            Some(TensorError::NonFinite)
        ));
    }

    #[cfg(feature = "wgpu")]
    #[test]
    fn validation_reports_one_based_batch_and_absolute_revision_only_on_request() {
        use st_backend_wgpu::resident_tensor::{loss::CrossEntropyGuardWords, TensorError};
        let issue = CrossEntropyScalarIssue {
            index: 1,
            scalar_finite: true,
            scalar_negative: false,
            guard: 1 << 31,
            sources: CrossEntropyGuardWords {
                local: 2,
                prediction: 0,
                target: 0,
            },
        };
        let raw = readback_error(false, Box::new(TensorError::NonFinite), || panic!());
        assert!(raw.is::<TensorError>());
        let annotated = readback_error(true, raw, || validation_location(13, 7, Some(issue)));
        assert_eq!(
            annotated.to_string(),
            format!("byte study case 13, validation at revision 7, batch 2 (scalar_finite=true, scalar_negative=false, ce_guard=0x80000000, ce_local=0x2, ce_prediction=0x0, ce_target=0x0): {}", TensorError::NonFinite)
        );
        assert!(matches!(
            annotated.source().unwrap().downcast_ref::<TensorError>(),
            Some(TensorError::NonFinite)
        ));
        assert_eq!(
            validation_location(1, 0, None),
            "case 1, validation at revision 0"
        );
    }

    #[test]
    fn training_point_requires_an_exact_accepted_revision_and_valid_ce() {
        let point = TrainingPoint::from_accepted_update(2, 2, 5.25).unwrap();
        assert_eq!((point.revision, point.ce), (2, 5.25));
        for revision in [0, 1, 3] {
            assert!(TrainingPoint::from_accepted_update(2, revision, 5.25).is_err());
        }
        for ce in [
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::NAN,
            -f32::from_bits(1),
        ] {
            assert!(TrainingPoint::from_accepted_update(2, 2, ce).is_err());
        }
        for ce in [-0.0, 0.0, f32::from_bits(1), f32::MAX] {
            let point = TrainingPoint::from_accepted_update(2, 2, ce).unwrap();
            assert_eq!(point.ce.to_bits(), ce.to_bits());
        }
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn rejected_non_evaluation_update_prevents_the_next_forward() {
        for start in [0, 2] {
            let mut evidence = Vec::new();
            let result = pollster::block_on(run_accepted_updates(
                &mut evidence,
                1,
                [(); 4].into_iter().enumerate().skip(start),
                |evidence, at, ()| {
                    assert_eq!((at.case, at.update), (2, start + 1));
                    evidence.push(("forward", at.update));
                    Ok(at.update)
                },
                async |evidence, at, revision| {
                    assert_eq!((at.case, at.update), (2, start + 1));
                    assert_eq!(revision, at.update);
                    evidence.push(("rejected", revision));
                    Err("rejected update".into())
                },
            ));
            assert!(matches!(result, Err(e) if e.to_string() == "rejected update"));
            assert_eq!(evidence, [("forward", start + 1), ("rejected", start + 1)]);
        }
    }

    pub(super) fn fixture() -> Value {
        let mut p = Vec::new();
        let mut add = |name: &str, shape: &[usize]| {
            p.push(json!({"name":name,"shape":shape,"values":vec![0.1;shape.iter().product()]}));
        };
        add("token_embedding", &[256, 2]);
        add("position_embedding", &[2, 2]);
        add("block.0.pre.gain", &[2]);
        add("block.0.pre.bias", &[2]);
        add("block.0.qkv.weight", &[2, 6]);
        add("block.0.qkv.bias", &[6]);
        add("block.0.output.weight", &[2, 2]);
        add("block.0.output.bias", &[2]);
        add("block.0.feed.gain", &[2]);
        add("block.0.feed.bias", &[2]);
        add("block.0.up.weight", &[2, 2]);
        add("block.0.up.bias", &[2]);
        add("block.0.down.weight", &[2, 2]);
        add("block.0.down.bias", &[2]);
        add("head.gain", &[2]);
        add("head.bias", &[2]);
        add("head.output.weight", &[2, 256]);
        add("head.output.bias", &[256]);
        let mut geometry = p[..2].to_vec();
        geometry.extend([
            json!({"name":"geometry.projection.weight","shape":[2,2],"values":vec![0.1;4]}),
            json!({"name":"geometry.projection.bias","shape":[2],"values":[0.1,0.1]}),
            json!({"name":"geometry.raw_decay","shape":[1],"values":[0.1]}),
            json!({"name":"geometry.raw_phase","shape":[1],"values":[0.1]}),
            json!({"name":"geometry.raw_gain.0","shape":[1],"values":[0.1]}),
        ]);
        geometry.extend_from_slice(&p[2..]);
        json!({"schema":"spiraltorch.byte_corpus.request.v1",
            "config":{"batch":1,"steps":2,"width":2,"hidden":2,"heads":1,
                "blocks":[false],"geometry_cols":2,"curvature":-0.75},
            "train_documents":[[1,2,3,4,5]],"validation_documents":[[7,8,9]],
            "train_batches":[[[0,0]],[[0,2]]],"validation_batches":[[[0,0]]],
            "checkpoint_every":2,"rate":0.05,
            "cases":[{"name":"plain","seed":7,"geometry":false,"parameters":p},
                {"name":"geometry","seed":7,"geometry":true,"parameters":geometry}]})
    }

    pub(super) fn valid(value: &Value) -> bool {
        ByteCorpusStudy::from_json(&serde_json::to_vec(value).unwrap()).is_ok()
    }

    #[test]
    fn ambiguous_study_weights_bind_the_rounding_rule_even_after_updates() {
        let mut request = fixture();
        for case in request["cases"].as_array_mut().unwrap() {
            case["parameters"][0]["values"][0] = json!("TOKEN");
        }
        for (literal, ambiguous) in [
            ("1.0000000596046448", true),
            ("18446745173221179393", true),
            ("340282356779733661637539395458142568447", true),
            ("1.000000059604644775390625", false),
            ("0.1", false),
        ] {
            let text = request.to_string().replace(r#""TOKEN""#, literal);
            let study = ByteCorpusStudy::from_json(text.as_bytes()).unwrap();
            for cursor in [0, 1] {
                let mut cp = saved(&study, cursor);
                let json = cp.to_json().unwrap();
                assert_eq!(json.contains("direct_f32.v1"), ambiguous);
                study.checkpoint_from_json(json.as_bytes()).unwrap();
                for bad in ["null", r#"{"direct_f32.v1":null}"#] {
                    let extra = format!(r#"{{"initial_parameter_rounding":{bad},{}"#, &json[1..]);
                    assert!(study.checkpoint_from_json(extra.as_bytes()).is_err());
                }
                let fields = (
                    &cp.schema,
                    &cp.request_sha256,
                    cp.completed_updates,
                    &cp.cases,
                );
                study
                    .checkpoint_from_json(&serde_json::to_vec(&fields).unwrap())
                    .unwrap();
                let old_layout = bincode::serialize(&fields).unwrap();
                assert_eq!(bincode::serialize(&cp).unwrap(), old_layout);
                let decoded: ByteCorpusStudyCheckpoint = bincode::deserialize(&old_layout).unwrap();
                assert_eq!(decoded.to_json().unwrap(), json);
                cp.schema = if ambiguous {
                    study.request.checkpoint_schema().to_owned()
                } else {
                    format!("{}{DIRECT_F32}", cp.schema)
                };
                assert!(study.checked_models(&cp).is_err());
            }
        }
    }

    #[test]
    fn request_checks_parameter_range_before_compiling_the_plan() {
        let mut request = fixture();
        for case in request["cases"].as_array_mut().unwrap() {
            case["parameters"][0]["values"][0] = json!("TOKEN_WEIGHT");
        }
        let text = request.to_string();
        let parse = |raw: &str| {
            ByteCorpusStudy::from_json(text.replace(r#""TOKEN_WEIGHT""#, raw).as_bytes())
        };
        for raw in ["0", "-0.0e-900", "1e-45", "-1e-45"] {
            assert!(parse(raw).is_ok(), "{raw}");
        }
        for raw in ["1e-50", "-1e-50", "1e-500", "-1e-500"] {
            let error = parse(raw).err().unwrap();
            assert!(
                error
                    .to_string()
                    .contains("model parameter underflows float32"),
                "{raw}: {error}"
            );
        }
    }

    // Synthetic records exercise structural validation, not proof of training.
    pub(super) fn saved(study: &ByteCorpusStudy, cursor: usize) -> ByteCorpusStudyCheckpoint {
        ByteCorpusStudyCheckpoint {
            schema: study.checkpoint_schema(),
            request_sha256: study.request_sha256.clone(),
            completed_updates: cursor as u32,
            cases: study
                .request
                .cases
                .iter()
                .map(|case| {
                    let initial = plan(&study.request.config, case)
                        .unwrap()
                        .initial_checkpoint();
                    let mut record: Value =
                        serde_json::from_str(&initial.to_json().unwrap()).unwrap();
                    record["attempted_revision"] = json!(cursor.to_string());
                    CaseCheckpoint {
                        name: case.name.clone(),
                        model_json: record.to_string(),
                        training: (1..=cursor)
                            .map(|n| TrainingPoint {
                                revision: n as u32,
                                ce: 0.1,
                            })
                            .collect(),
                        validation: (0..=cursor)
                            .filter(|&n| study.evaluation_boundary(n))
                            .map(|n| EvaluationPoint {
                                revision: n as u32,
                                batch_losses: vec![0.1; study.request.validation_batches.len()],
                            })
                            .collect(),
                    }
                })
                .collect(),
        }
    }

    fn study() -> ByteCorpusStudy {
        ByteCorpusStudy::from_json(&serde_json::to_vec(&fixture()).unwrap()).unwrap()
    }

    #[test]
    fn readback_binds_initial_bits_and_each_report_tensor() {
        let mut study = study();
        let case = &mut study.request.cases[0];
        case.parameters[0].values[0] = -0.0;
        let model = plan(&study.request.config, case)
            .unwrap()
            .initial_checkpoint();
        let mut values: Vec<_> = case.parameters.iter().map(|p| p.values.clone()).collect();
        case.check_readback(&values, 0).unwrap();
        assert_eq!(
            model.to_json_matching_readback(&values).unwrap(),
            model.to_json().unwrap()
        );
        values[0][0] = 0.0;
        assert!(case.check_readback(&values, 0).is_err());
        case.check_readback(&values, 1).unwrap();
        assert!(model.to_json_matching_readback(&values).is_err());
        values[0][0] = -0.0;
        values.push(vec![]);
        assert!(model.to_json_matching_readback(&values).is_err());
        values.pop();
        let last = values.pop().unwrap();
        assert!(model.to_json_matching_readback(&values).is_err());
        // Even an unchanged flattened stream must not cross tensor boundaries.
        values.last_mut().unwrap().extend(last);
        values.push(vec![]);
        assert!(case.check_readback(&values, 1).is_err());
        assert!(model.to_json_matching_readback(&values).is_err());
    }

    #[test]
    fn evaluation_summary_keeps_the_sign_of_an_all_negative_zero_batch() {
        let study = ByteCorpusStudy::from_json(fixture().to_string().as_bytes()).unwrap();
        for loss in [0.0_f32, -0.0] {
            let point = EvaluationPoint {
                revision: 0,
                batch_losses: vec![loss; study.request.validation_batches.len()],
            };
            let summary = point.summary(&study.request);
            assert_eq!(summary.mean_ce.to_bits(), f64::from(loss).to_bits());
            assert_eq!(summary.bits_per_byte.to_bits(), f64::from(loss).to_bits());
        }
    }

    #[cfg(feature = "wgpu")]
    #[test]
    fn report_rejection_context_is_opt_in_and_preserves_resume_preflight() {
        let study = study();
        let checkpoint = saved(&study, 1);
        for (output, annotated) in [
            (StudyOutput::Report, false),
            (StudyOutput::ReportWithRejectionContext, true),
            (StudyOutput::Checkpoint, false),
        ] {
            let end = study.total_updates();
            let fresh = study.prepare_execution(None, end, output).unwrap();
            assert_eq!((fresh.start, fresh.stop_after), (0, end));
            assert_eq!(fresh.rejection_context, annotated);
            assert!(fresh.restored.is_none());
            let resumed = study
                .prepare_execution(Some(&checkpoint), end, output)
                .unwrap();
            assert_eq!((resumed.start, resumed.stop_after), (1, end));
            assert_eq!(resumed.rejection_context, annotated);
            assert!(resumed.restored.is_some());
            assert!(study
                .prepare_execution(Some(&checkpoint), 0, output)
                .is_err());
        }
    }

    #[test]
    fn prepared_advance_distinguishes_fresh_from_restored_even_at_zero() {
        let study = study();
        let fresh = study.prepare_advance(None, 0).unwrap();
        assert_eq!((fresh.start, fresh.stop_after), (0, 0));
        assert!(fresh.restored.is_none());
        for cursor in 0..=study.total_updates() {
            let checkpoint = saved(&study, cursor);
            let paused = study.prepare_advance(Some(&checkpoint), cursor).unwrap();
            assert_eq!((paused.start, paused.stop_after), (cursor, cursor));
            let cases = paused.restored.unwrap();
            assert_eq!(cases.len(), checkpoint.cases.len());
            for case in cases {
                assert_eq!(case.training.len(), cursor);
                assert_eq!(case.validation.len(), if cursor == 2 { 2 } else { 1 });
            }
        }
        assert!(study.prepare_advance(Some(&saved(&study, 1)), 0).is_err());
        assert!(study.prepare_advance(None, 3).is_err());
    }

    #[test]
    fn resume_preflights_zero_mid_interval_and_completed_cursors() {
        let study = study();
        for cursor in 0..=2 {
            let checkpoint = saved(&study, cursor);
            let encoded = checkpoint.to_json().unwrap();
            let restored = study.checkpoint_from_json(encoded.as_bytes()).unwrap();
            assert_eq!(restored.to_json().unwrap(), encoded);
            assert_eq!(restored.completed_updates(), cursor);
            assert_eq!(restored.request_sha256(), study.request_sha256());
            assert_eq!(
                restored.cases[0].validation.len(),
                if cursor == 2 { 2 } else { 1 }
            );
            study.validate_segment(Some(&restored), cursor).unwrap();
            study.validate_segment(Some(&restored), 2).unwrap();
        }
        assert!(study.validate_segment(Some(&saved(&study, 1)), 0).is_err());
        assert!(study.validate_segment(None, 3).is_err());
    }

    #[test]
    fn sgd_study_rejects_valid_adamw_model_without_discarding_history() {
        let study = study();
        for index in 0..study.request.cases.len() {
            let mut checkpoint = saved(&study, 1);
            let previous =
                ByteDecoderCheckpoint::from_json(&checkpoint.cases[index].model_json).unwrap();
            let mut record: Value =
                serde_json::from_str(&checkpoint.cases[index].model_json).unwrap();
            record["model_schema"] = record["schema"].clone();
            record["schema"] = json!(crate::resident::BYTE_DECODER_ADAMW_CHECKPOINT_SCHEMA);
            record["update_rule"] = json!("adamw_zero_rate_freeze.v1");
            record["optimizer"] = json!({
                "beta1":0.9, "beta2":0.999, "epsilon":1e-8,
                "slots":study.request.cases[index].parameters.iter().map(|p| json!({
                    "shape":p.shape, "first":vec![0.0;p.values.len()],
                    "second":vec![0.0;p.values.len()], "steps":0
                })).collect::<Vec<_>>()
            });
            let model = ByteDecoderCheckpoint::from_json(&record.to_string()).unwrap();
            assert_eq!(
                model.topology_json().unwrap(),
                previous.topology_json().unwrap()
            );
            assert!(model.adamw_state().is_some());
            checkpoint.cases[index].model_json = model.to_json().unwrap();
            assert!(study.checked_models(&checkpoint).is_err());
            assert!(study
                .checkpoint_from_json(checkpoint.to_json().unwrap().as_bytes())
                .is_err());
            assert!(study.case_checkpoint(&checkpoint, "plain").is_err());
        }
    }

    #[test]
    fn resume_binds_exact_data_order_rate_and_request_bytes() {
        let study = study();
        let checkpoint = saved(&study, 1).to_json().unwrap();
        let mut variants = Vec::new();
        let mut value = fixture();
        value["rate"] = json!(0.04);
        variants.push(value);
        let mut value = fixture();
        value["train_documents"][0][0] = json!(6);
        variants.push(value);
        let mut value = fixture();
        value["train_batches"].as_array_mut().unwrap().reverse();
        variants.push(value);
        let mut value = fixture();
        value["cases"].as_array_mut().unwrap().reverse();
        variants.push(value);
        let mut value = fixture();
        value["checkpoint_every"] = json!(1);
        variants.push(value);
        for variant in variants {
            let changed =
                ByteCorpusStudy::from_json(&serde_json::to_vec(&variant).unwrap()).unwrap();
            assert!(changed.checkpoint_from_json(checkpoint.as_bytes()).is_err());
        }
        let mut whitespace = serde_json::to_vec(&fixture()).unwrap();
        whitespace.push(b'\n');
        assert!(ByteCorpusStudy::from_json(&whitespace)
            .unwrap()
            .checkpoint_from_json(checkpoint.as_bytes())
            .is_err());
    }

    #[test]
    fn case_handoff_preserves_models_at_every_cursor_without_mutating_study() {
        let study = study();
        for cursor in 0..=study.total_updates() {
            let checkpoint = saved(&study, cursor);
            let before = checkpoint.to_json().unwrap();
            for case in &checkpoint.cases {
                let model = study.case_checkpoint(&checkpoint, &case.name).unwrap();
                assert_eq!(model.attempted_revision(), cursor as u64);
                assert_eq!(
                    model.to_json().unwrap(),
                    ByteDecoderCheckpoint::from_json(&case.model_json)
                        .unwrap()
                        .to_json()
                        .unwrap()
                );
            }
            assert_eq!(checkpoint.to_json().unwrap(), before);
            for name in ["", "missing", "Plain", "plain "] {
                assert!(study.case_checkpoint(&checkpoint, name).is_err());
            }
        }
    }

    #[test]
    fn case_handoff_revalidates_foreign_and_unselected_records() {
        let study = study();
        let checkpoint = saved(&study, 1);
        let other = ByteCorpusStudy::from_json(format!("{} ", fixture()).as_bytes()).unwrap();
        assert!(other.case_checkpoint(&checkpoint, "plain").is_err());

        // Public Deserialize is not validation; corruption in an unselected
        // case must not be hidden by extracting the healthy first case.
        let mut raw = serde_json::to_value(&checkpoint).unwrap();
        raw["cases"][1]["model_json"] = json!("{}");
        let unvalidated: ByteCorpusStudyCheckpoint = serde_json::from_value(raw).unwrap();
        assert!(study.case_checkpoint(&unvalidated, "plain").is_err());
        let mut incomplete = checkpoint.clone();
        incomplete.cases[1].training.clear();
        assert!(study.case_checkpoint(&incomplete, "plain").is_err());
        assert!(study.case_checkpoint(&checkpoint, "plain").is_ok());
    }

    #[test]
    fn resume_rejects_inconsistent_case_cursor_and_histories() {
        let study = study();
        let base = saved(&study, 1);
        let mut variants = Vec::new();
        let mut v = base.clone();
        v.schema.push('x');
        variants.push(v);
        let mut v = base.clone();
        v.completed_updates = 3;
        variants.push(v);
        let mut v = base.clone();
        v.completed_updates = 0;
        variants.push(v);
        let mut v = base.clone();
        v.cases.pop();
        variants.push(v);
        let mut v = base.clone();
        v.cases.swap(0, 1);
        variants.push(v);
        let mut v = base.clone();
        v.cases[0].training.clear();
        variants.push(v);
        let mut v = base.clone();
        v.cases[0].training[0].revision = 0;
        variants.push(v);
        let mut v = base.clone();
        v.cases[0].training[0].ce = f32::NAN;
        variants.push(v);
        let mut v = base.clone();
        v.cases[0].validation.clear();
        variants.push(v);
        let mut v = base.clone();
        v.cases[0].validation[0].revision = 1;
        variants.push(v);
        let mut v = base.clone();
        v.cases[0].validation[0].batch_losses.clear();
        variants.push(v);
        let mut v = base.clone();
        v.cases[0].validation[0].batch_losses[0] = f32::INFINITY;
        variants.push(v);
        let mut v = base.clone();
        v.cases[0].validation.push(EvaluationPoint {
            revision: 1,
            batch_losses: vec![0.1],
        });
        variants.push(v);
        for checkpoint in variants {
            assert!(study.checked_models(&checkpoint).is_err());
        }
        let mut unknown = serde_json::to_value(&base).unwrap();
        unknown["cases"][0]["training"][0]["accepted"] = json!(false);
        assert!(study
            .checkpoint_from_json(unknown.to_string().as_bytes())
            .is_err());
    }

    #[test]
    fn resume_rejects_foreign_topology_clock_and_changed_initial_values() {
        let study = study();
        let mut checkpoint = saved(&study, 1);
        let mut model: Value = serde_json::from_str(&checkpoint.cases[1].model_json).unwrap();
        model["model"]["geometry"]["curvature"] = json!(-0.5);
        checkpoint.cases[1].model_json = model.to_string();
        assert!(study.checked_models(&checkpoint).is_err());
        let mut checkpoint = saved(&study, 1);
        let mut model: Value = serde_json::from_str(&checkpoint.cases[0].model_json).unwrap();
        model["attempted_revision"] = json!("2");
        checkpoint.cases[0].model_json = model.to_string();
        assert!(study.checked_models(&checkpoint).is_err());
        let mut checkpoint = saved(&study, 0);
        let mut model: Value = serde_json::from_str(&checkpoint.cases[0].model_json).unwrap();
        model["model"]["token"]["values"][0] = json!(0.2);
        checkpoint.cases[0].model_json = model.to_string();
        assert!(study.checked_models(&checkpoint).is_err());
    }

    #[test]
    fn resume_json_is_bounded_before_decode() {
        assert!(study()
            .checkpoint_from_json(&vec![b' '; BYTE_CORPUS_STUDY_MAX_BYTES + 1])
            .is_err());
    }

    #[test]
    fn compact_large_request_is_rejected_for_resume_before_gpu() {
        let mut parameters = Vec::new();
        let mut add = |name: &str, shape: &[usize]| {
            parameters.push(json!({"name":name,"shape":shape,
                "values":vec![0.0001;shape.iter().product()]}));
        };
        add("token_embedding", &[256, 128]);
        add("position_embedding", &[128, 128]);
        for block in 0..4 {
            let prefix = format!("block.{block}");
            for (name, shape) in [
                ("pre.gain", vec![128]),
                ("pre.bias", vec![128]),
                ("qkv.weight", vec![128, 384]),
                ("qkv.bias", vec![384]),
                ("output.weight", vec![128, 128]),
                ("output.bias", vec![128]),
                ("feed.gain", vec![128]),
                ("feed.bias", vec![128]),
                ("up.weight", vec![128, 256]),
                ("up.bias", vec![256]),
                ("down.weight", vec![256, 128]),
                ("down.bias", vec![128]),
            ] {
                add(&format!("{prefix}.{name}"), &shape);
            }
        }
        add("head.gain", &[128]);
        add("head.bias", &[128]);
        add("head.output.weight", &[128, 256]);
        add("head.output.bias", &[256]);
        let mut geometry = parameters[..2].to_vec();
        for (name, shape) in [
            ("geometry.projection.weight", vec![128, 32]),
            ("geometry.projection.bias", vec![32]),
            ("geometry.raw_decay", vec![16]),
            ("geometry.raw_phase", vec![16]),
            ("geometry.raw_gain.0", vec![1]),
            ("geometry.raw_gain.1", vec![1]),
            ("geometry.raw_gain.2", vec![1]),
            ("geometry.raw_gain.3", vec![1]),
        ] {
            geometry.push(
                json!({"name":name,"values":vec![0.0001;shape.iter().product()],"shape":shape}),
            );
        }
        geometry.extend_from_slice(&parameters[2..]);
        let mut request = fixture();
        request["config"] = json!({"batch":1,"steps":128,"width":128,"hidden":256,
            "heads":1,"blocks":vec![false;4],"geometry_cols":32,"curvature":-0.75});
        request["train_documents"] = json!([vec![1; 129]]);
        request["validation_documents"] = json!([vec![2; 129]]);
        request["train_batches"] = json!([[[0, 0]]]);
        request["cases"] = json!((0..8).flat_map(|seed| [
            json!({"name":format!("plain-{seed}"),"seed":seed,"geometry":false,"parameters":parameters}),
            json!({"name":format!("geometry-{seed}"),"seed":seed,"geometry":true,"parameters":geometry}),
        ]).collect::<Vec<_>>());
        let input = request.to_string().replace("0.0001", "1e-4");
        drop(request);
        assert!(input.len() < BYTE_CORPUS_STUDY_MAX_BYTES);
        let study = ByteCorpusStudy::from_json(input.as_bytes()).unwrap();
        assert!(study.checkpoint_size_bound().unwrap() > BYTE_CORPUS_STUDY_MAX_BYTES);
        let error = study.validate_segment(None, 0).unwrap_err();
        assert!(error.to_string().contains("worst-case size"));
        assert!(study.prepare_advance(None, 0).is_err());
        #[cfg(feature = "wgpu")]
        {
            let end = study.total_updates();
            for output in [StudyOutput::Report, StudyOutput::ReportWithRejectionContext] {
                assert!(study.prepare_execution(None, end, output).is_ok());
            }
            assert!(study
                .prepare_execution(None, end, StudyOutput::Checkpoint)
                .is_err());
        }
    }

    #[test]
    fn checkpoint_budget_covers_extreme_values_and_full_history() {
        let study = study();
        let mut checkpoint = saved(&study, study.total_updates());
        for case in &mut checkpoint.cases {
            for point in &mut case.training {
                point.ce = -f32::MAX;
            }
            for point in &mut case.validation {
                point.batch_losses.fill(f32::from_bits(1));
            }
        }
        assert!(checkpoint.to_json().unwrap().len() < study.checkpoint_size_bound().unwrap());
        assert!(study.checkpoint_size_bound().unwrap() < BYTE_CORPUS_STUDY_MAX_BYTES);
    }

    #[test]
    fn paired_document_study_preflights_without_a_gpu() {
        assert!(valid(&fixture()));
    }

    #[test]
    fn unequal_initial_backbones_and_parameter_shapes_are_rejected() {
        let mut v = fixture();
        v["cases"][1]["parameters"][0]["values"][0] = json!(0.2);
        assert!(!valid(&v));
        let mut v = fixture();
        v["cases"][1]["parameters"][2]["shape"] = json!([4, 1]);
        assert!(!valid(&v));
    }

    #[test]
    fn duplicate_modes_names_and_unknown_fields_are_rejected() {
        let mut v = fixture();
        v["cases"][1] = v["cases"][0].clone();
        v["cases"][1]["name"] = json!("second_plain");
        assert!(!valid(&v));
        let mut v = fixture();
        v["cases"][1]["name"] = json!("plain");
        assert!(!valid(&v));
        let mut v = fixture();
        v["ignore_errors"] = json!(true);
        assert!(!valid(&v));
    }

    #[test]
    fn split_leakage_and_invalid_final_selections_are_rejected() {
        let mut v = fixture();
        v["validation_documents"] = v["train_documents"].clone();
        assert!(!valid(&v));
        let mut v = fixture();
        v["train_batches"][1][0] = json!([0, 4]);
        assert!(!valid(&v));
        let mut v = fixture();
        v["validation_batches"][0] = json!([]);
        assert!(!valid(&v));
    }

    #[test]
    fn invalid_rates_and_unbounded_recipes_are_rejected() {
        for rate in [0., -0.1] {
            let mut v = fixture();
            v["rate"] = json!(rate);
            assert!(!valid(&v));
        }
        let mut v = fixture();
        v["config"]["steps"] = json!(129);
        assert!(!valid(&v));
        let mut v = fixture();
        v["config"]["heads"] = json!(0);
        assert!(!valid(&v));
        let mut v = fixture();
        v["cases"][0]["seed"] = json!(1u64 << 53);
        v["cases"][1]["seed"] = json!(1u64 << 53);
        assert!(!valid(&v));
    }
}
