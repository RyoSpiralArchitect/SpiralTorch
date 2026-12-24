//! Model-independent resident parameters with versioned, all-or-none updates.
//! Values are immutable snapshots; submitting an update never maps a buffer.

use super::*;
pub use crate::resident_tensor::loss::CrossEntropyGuardWords;
use crate::resident_tensor::loss::ResidentLoss;
use crate::resident_tensor::{storage_limit, INVALID_TENSOR_FLAG};

mod adamw;
mod clipping;
mod coverage;
use adamw::AdamWWorkspace;
pub use adamw::{AdamWSlot, AdamWState, ResidentAdamWReadback, ResidentAdamWSnapshot};
use clipping::ClippingKernels;

#[derive(Clone, Debug)]
pub(super) struct ParameterVersion {
    pub(super) workspace: Shared<()>,
    pub(super) revision: u64,
}

impl ParameterVersion {
    pub(super) fn new() -> Self {
        Self {
            workspace: Shared::new(()),
            revision: 0,
        }
    }

    pub(super) fn matches(&self, other: &Self) -> bool {
        self.revision == other.revision && Shared::ptr_eq(&self.workspace, &other.workspace)
    }
}

/// One immutable parameter version. Old snapshots survive updates and owner drop.
/// Entries are independent parameters, not tied-weight aliases.
#[derive(Clone, Debug)]
pub struct ResidentParameterSnapshot {
    version: ParameterVersion,
    values: Vec<ResidentTensor>,
}

impl ResidentParameterSnapshot {
    /// Attempted-update revision, not a count of numerically accepted updates.
    pub fn revision(&self) -> u64 {
        self.version.revision
    }

    pub fn values(&self) -> &[ResidentTensor] {
        &self.values
    }

    /// Bind caller-computed derivatives to the version used to compute them.
    /// This verifies layout/device provenance, not the caller's differentiation.
    /// It does not normalize, scale, accumulate, or read gradient values.
    pub fn bind_gradients(
        &self,
        gradients: Vec<ResidentTensor>,
    ) -> Result<ResidentParameterGradients, TrainingError> {
        if gradients.len() != self.values.len() {
            return Err(TrainingError::ParameterLayout);
        }
        for (parameter, gradient) in self.values.iter().zip(&gradients) {
            gradient.require_context(parameter.device().runtime().context())?;
            if gradient.layout().shape() != parameter.layout().shape() {
                return Err(TrainingError::ParameterLayout);
            }
        }
        Ok(ResidentParameterGradients {
            version: self.version.clone(),
            values: gradients,
        })
    }
}

/// Explicit derivatives associated with one owner's parameter revision.
#[derive(Clone, Debug)]
pub struct ResidentParameterGradients {
    version: ParameterVersion,
    values: Vec<ResidentTensor>,
}

impl ResidentParameterGradients {
    /// Immutable resident derivatives; observing values still requires explicit readback.
    pub fn values(&self) -> &[ResidentTensor] {
        &self.values
    }
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct UpdateParams {
    len: u32,
    groups_x: u32,
    count: u32,
    index: u32,
    rate: f32,
    coverage: u32,
    decision: u32,
    padding: u32,
}

struct UpdateKernels {
    layout: wgpu::BindGroupLayout,
    prepare: wgpu::ComputePipeline,
    decide: wgpu::ComputePipeline,
    commit: wgpu::ComputePipeline,
}

// Bits 12..17 carry SGD/AdamW errors and bit 31 is the upstream guard.
const SGD_REJECTION_FLAGS: u32 = st_kernel_contracts::sgd::SGD_INVALID_GRADIENT
    | st_kernel_contracts::sgd::SGD_INVALID_CHANGE
    | st_kernel_contracts::sgd::SGD_INVALID_CANDIDATE;
pub(super) const ADAMW_REJECTION_FLAGS: u32 = st_kernel_contracts::adamw::ADAMW_INVALID_INPUT
    | st_kernel_contracts::adamw::ADAMW_INVALID_ARITHMETIC
    | st_kernel_contracts::adamw::ADAMW_EXHAUSTED_CLOCK;
// Bits 18..26 are temporary group witnesses, cleared by a complete commit.
const INLINE_SHIFT: u32 = 18;
const INLINE_GROUPS: usize = 9;
const INLINE_MASK: u32 = ((1 << INLINE_GROUPS) - 1) << INLINE_SHIFT;
// Store, group and phase bits exist only inside a parameter transaction receipt.
const STORE_MISMATCH: u32 = 1 << 27;
const EXCESS_GROUPS: u32 = 1 << 28;
const PREPARED: u32 = 1 << 30;
const COMMITTED: u32 = 1 << 29;
const GROUP_SIZE: usize = 256;

const PREPARE_DECISION_WGSL: &str = include_str!("shaders/parameter_transaction.wgsl");
const COMMIT_WGSL: &str = include_str!("shaders/parameter_commit.wgsl");

fn transaction_source(parts: &[&str]) -> String {
    let mut source = parts.join("\n");
    source.push('\n');
    source.push_str(include_str!("shaders/parameter_groups.wgsl"));
    source
        .replace("UPDATE_INLINE_GROUPS", &format!("{INLINE_GROUPS}u"))
        .replace("UPDATE_INLINE_SHIFT", &format!("{INLINE_SHIFT}u"))
        .replace("UPDATE_INLINE_MASK", &format!("{INLINE_MASK}u"))
        .replace("UPDATE_GROUP_SIZE", &format!("{GROUP_SIZE}u"))
        .replace("UPDATE_STORE_MISMATCH", &format!("{STORE_MISMATCH}u"))
        .replace("UPDATE_EXCESS", &format!("{EXCESS_GROUPS}u"))
        .replace("UPDATE_PREPARED", &format!("{PREPARED}u"))
        .replace("UPDATE_COMMITTED", &format!("{COMMITTED}u"))
        .replace("INVALID_TENSOR_FLAG", &format!("{INVALID_TENSOR_FLAG}u"))
}

// Only this prefix (status per tensor and two decision words) is read back.
fn receipt_words(count: usize) -> Result<usize, TrainingError> {
    count.checked_add(2).ok_or(TrainingError::Overflow)
}

// One bitmap word can also signal completion. Only a multiword bitmap
// needs a separate counter. The first nine groups fit in the status itself.
fn reserve_coverage(words: &mut usize, len: usize) -> Result<u32, TrainingError> {
    let groups = len.div_ceil(GROUP_SIZE);
    if groups <= INLINE_GROUPS {
        return Ok(0);
    }
    let start = u32::try_from(*words).map_err(|_| TrainingError::Overflow)?;
    let masks = groups.div_ceil(u32::BITS as usize);
    *words = words
        .checked_add(masks + usize::from(masks > 1))
        .ok_or(TrainingError::Overflow)?;
    Ok(start)
}

// One outstanding commit per tensor. Only the first complete commit for
// each tensor can retire it; bit 31 must survive every possible decrement.
fn pending_commits(count: usize) -> Result<u32, TrainingError> {
    let count = u32::try_from(count).map_err(|_| TrainingError::Overflow)?;
    if count == 0 || count >= INVALID_TENSOR_FLAG {
        return Err(TrainingError::ParameterLayout);
    }
    Ok(count)
}

fn revision_guard(gpu: &wgpu::Device, count: usize) -> Result<Shared<wgpu::Buffer>, TrainingError> {
    Ok(Shared::new(runtime::upload_slice(
        gpu,
        "parameters.pending_commits",
        &[pending_commits(count)?],
        wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
    )?))
}

fn dispatch_update(pass: &mut wgpu::ComputePass<'_>, [x, y, z]: [u32; 3]) {
    pass.dispatch_workgroups(x, y, z);
}

fn check_store_scratch(limits: &wgpu::Limits, words_per_lane: u32) -> Result<(), TrainingError> {
    if limits.max_compute_workgroup_storage_size < GROUP_SIZE as u32 * words_per_lane * 4 {
        return Err(TensorError::Limit("resident candidate workgroup storage").into());
    }
    Ok(())
}

fn source() -> String {
    let body = include_str!("../shaders/resident_parameters.wgsl").replace(
        "SGD_CANDIDATE",
        &st_kernel_contracts::sgd::sgd_candidate_wgsl(),
    );
    transaction_source(&[&body, PREPARE_DECISION_WGSL, COMMIT_WGSL])
}

impl UpdateKernels {
    fn new(device: &wgpu::Device) -> Result<Self, TrainingError> {
        let limits = device.limits();
        check_store_scratch(&limits, 1)?;
        if limits.max_storage_buffers_per_shader_stage < 8
            || limits.max_bindings_per_bind_group < 9
            || limits.max_uniform_buffers_per_shader_stage < 1
        {
            return Err(TensorError::Limit("resident parameter update bindings").into());
        }
        let entries: Vec<_> = (0..9)
            .map(|binding| wgpu::BindGroupLayoutEntry {
                binding,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: if binding == 8 {
                        wgpu::BufferBindingType::Uniform
                    } else {
                        wgpu::BufferBindingType::Storage {
                            read_only: [0, 1, 4, 5].contains(&binding),
                        }
                    },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            })
            .collect();
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("parameters.bindings"),
            entries: &entries,
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("parameters.pipeline_layout"),
            bind_group_layouts: &[&layout],
            push_constant_ranges: &[],
        });
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("parameters.shader"),
            source: wgpu::ShaderSource::Wgsl(source().into()),
        });
        let pipeline = |entry_point| {
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(entry_point),
                layout: Some(&pipeline_layout),
                module: &shader,
                entry_point,
                compilation_options: Default::default(),
            })
        };
        Ok(Self {
            prepare: pipeline("prepare"),
            decide: pipeline("decide"),
            commit: pipeline("commit"),
            layout,
        })
    }
}

/// Owns the current immutable GPU parameter version. A numerical rejection
/// retains every old value, but invalidates old gradient tokens, as graph SGD does.
/// All next values share a guard so queued consumers cannot treat an incomplete
/// commit or a detected bad store as a usable revision. This does not replace
/// checking the update receipt before accepting or saving a revision.
/// SGD is stateless. Explicitly enabling AdamW makes moments and accepted clocks
/// part of this same owner and acceptance decision; SGD then refuses to discard them.
pub struct ResidentParameters {
    current: ResidentParameterSnapshot,
    coverage: coverage::Layout,
    device: TensorDevice,
    kernels: UpdateKernels,
    adamw: Option<AdamWWorkspace>,
    clipping: Option<ClippingKernels>,
}

impl ResidentParameters {
    /// Adopt restored values with a fresh owner identity and an explicit attempted
    /// revision. No old gradient token becomes valid. Model schema and optimizer
    /// compatibility must be validated by the checkpoint loader before this call.
    pub fn from_restored_values(
        values: Vec<ResidentTensor>,
        attempted_revision: u64,
    ) -> Result<Self, TrainingError> {
        let mut owner = Self::new(values)?;
        owner.current.version.revision = attempted_revision;
        Ok(owner)
    }

    /// Adopt nonempty tensors on one device without uploading or reading values.
    pub fn new(values: Vec<ResidentTensor>) -> Result<Self, TrainingError> {
        let first = values.first().ok_or(TrainingError::ParameterLayout)?;
        let device = first.device().clone();
        let context = device.runtime().context();
        for value in &values {
            value.require_context(context)?;
            if value.layout().is_empty() {
                return Err(TrainingError::ParameterLayout);
            }
        }
        let coverage = coverage::Layout::plan(
            values.iter().map(|v| v.layout().len()),
            &context.device().limits(),
        )?;
        let kernels = UpdateKernels::new(context.device())?;
        Ok(Self {
            coverage,
            current: ResidentParameterSnapshot {
                version: ParameterVersion::new(),
                values,
            },
            device,
            kernels,
            adamw: None,
            clipping: None,
        })
    }

    pub fn snapshot(&self) -> ResidentParameterSnapshot {
        self.current.clone()
    }

    /// Check both owner identity and attempted-update revision without reading values.
    pub fn is_current(&self, snapshot: &ResidentParameterSnapshot) -> bool {
        self.current.version.matches(&snapshot.version)
    }

    pub fn tensor_device(&self) -> &TensorDevice {
        &self.device
    }

    /// Validate, enqueue all candidates, decide once, then select every next value.
    /// No host mapping occurs. Only an explicit update readback proves acceptance.
    /// Rate zero still validates all derivatives and retains original value bits.
    pub fn sgd(
        &mut self,
        gradients: &ResidentParameterGradients,
        rate: f32,
    ) -> Result<ResidentParameterUpdate, TrainingError> {
        let rate = SgdStep::new(rate).map_err(|_| TrainingError::LearningRate)?;
        self.sgd_validated(gradients, |_| rate.rate(), dispatch_update)
    }

    /// One rate per parameter tensor, in snapshot order, with one atomic decision.
    /// A zero rate freezes that tensor's bits without detaching differentiation.
    /// Frozen entries still validate their values, gradients and inherited guards.
    /// Invalid rates or a wrong count fail before submission or revision changes.
    /// Rates are caller-owned step inputs, not persistent optimizer state.
    pub fn sgd_with_rates(
        &mut self,
        gradients: &ResidentParameterGradients,
        rates: &[f32],
    ) -> Result<ResidentParameterUpdate, TrainingError> {
        if rates.len() != self.current.values.len() {
            return Err(TrainingError::ParameterLayout);
        }
        let rates = rates
            .iter()
            .map(|&rate| SgdStep::new(rate).map_err(|_| TrainingError::LearningRate))
            .collect::<Result<Vec<_>, _>>()?;
        self.sgd_validated(gradients, |index| rates[index].rate(), dispatch_update)
    }

    fn sgd_validated(
        &mut self,
        gradients: &ResidentParameterGradients,
        rate: impl Fn(usize) -> f32,
        mut dispatch: impl FnMut(&mut wgpu::ComputePass<'_>, [u32; 3]),
    ) -> Result<ResidentParameterUpdate, TrainingError> {
        if self.adamw.is_some() {
            return Err(TrainingError::OptimizerState(
                "SGD cannot discard AdamW history",
            ));
        }
        if !self.current.version.matches(&gradients.version) {
            return Err(TrainingError::ParameterVersion);
        }
        let revision = self
            .current
            .version
            .revision
            .checked_add(1)
            .ok_or(TrainingError::Overflow)?;
        let context = self.device.runtime().context();
        let gpu = context.device();
        let count = self.current.values.len();
        let usage = wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC;
        let flags = self.coverage.allocate(gpu, "parameters.update_flags")?;
        let mut decision = None;
        let guard = revision_guard(gpu, count)?;
        let mut outputs = Vec::with_capacity(count);
        let mut passes = Vec::with_capacity(count);
        let mut encoder = gpu.create_command_encoder(&Default::default());
        for (index, (parameter, gradient)) in self
            .current
            .values
            .iter()
            .zip(&gradients.values)
            .enumerate()
        {
            let parameter = parameter.contiguous_into(&mut encoder)?;
            let gradient = gradient.contiguous_into(&mut encoder)?;
            let len = parameter.layout().len();
            let groups = groups(len, &gpu.limits())?;
            let output = self
                .device
                .allocate_output_with_guard(parameter.layout(), Some(guard.clone()))?;
            let candidate = runtime::empty_buffer::<f32>(gpu, "parameters.candidate", len, usage)?;
            let slot = flags.tensor(index);
            let params = runtime::upload_slice(
                gpu,
                "parameters.update_config",
                &[UpdateParams {
                    len: len as u32,
                    groups_x: groups[0],
                    count: count as u32,
                    index: slot.index,
                    rate: rate(index),
                    coverage: slot.coverage,
                    decision: slot.decision,
                    padding: 0,
                }],
                wgpu::BufferUsages::UNIFORM,
            )?;
            let bind = |status: &wgpu::Buffer| {
                binding(
                    gpu,
                    &self.kernels.layout,
                    &[
                        parameter.values(),
                        gradient.values(),
                        &candidate,
                        output.values(),
                        parameter.flags(),
                        gradient.flags(),
                        output.flags(),
                        status,
                        &params,
                    ],
                )
            };
            if index == 0 && flags.separate_decision() {
                decision = Some(bind(&flags.receipt));
            }
            passes.push((bind(slot.flags), groups));
            outputs.push(output);
        }
        for (binding, groups) in &passes {
            let mut pass = encoder.begin_compute_pass(&Default::default());
            pass.set_pipeline(&self.kernels.prepare);
            pass.set_bind_group(0, binding, &[]);
            dispatch(&mut pass, *groups);
        }
        flags.collect(&mut encoder);
        {
            let mut pass = encoder.begin_compute_pass(&Default::default());
            pass.set_pipeline(&self.kernels.decide);
            pass.set_bind_group(0, decision.as_ref().unwrap_or(&passes[0].0), &[]);
            dispatch(&mut pass, [1, 1, 1]);
        }
        flags.distribute(&mut encoder);
        for (binding, groups) in &passes {
            let mut pass = encoder.begin_compute_pass(&Default::default());
            pass.set_pipeline(&self.kernels.commit);
            pass.set_bind_group(0, binding, &[]);
            dispatch(&mut pass, *groups);
        }
        flags.collect(&mut encoder);
        context.queue().submit(Some(encoder.finish()));
        self.current.values = outputs;
        self.current.version.revision = revision;
        Ok(ResidentParameterUpdate {
            device: self.device.clone(),
            flags: flags.receipt,
            guard,
            submission: ParameterSubmission::sgd(count, revision),
        })
    }
}

// Freeze the host-side constraints with the submitted buffers, not the
// owner's current state when a delayed readback eventually runs.
#[derive(Clone)]
struct ParameterSubmission {
    count: usize,
    revision: u64,
    writer: ParameterWriter,
}

#[derive(Clone)]
enum ParameterWriter {
    Sgd,
    AdamW {
        slots: Option<Shared<[AdamWReceiptRule]>>,
    },
}

#[derive(Clone, Copy, Default)]
struct AdamWReceiptRule {
    frozen: bool,
    single: bool,
}

impl ParameterSubmission {
    fn sgd(count: usize, revision: u64) -> Self {
        Self {
            count,
            revision,
            writer: ParameterWriter::Sgd,
        }
    }

    fn adamw(
        steps: &[st_kernel_contracts::adamw::AdamWStep],
        revision: u64,
        single: impl Fn(usize) -> bool,
    ) -> Self {
        // Avoid allocating slot metadata for the common all-active matrix case.
        let mut rules = None;
        for (i, step) in steps.iter().enumerate() {
            let rule = AdamWReceiptRule {
                frozen: step.rate() == 0.0,
                single: single(i),
            };
            if rule.frozen || rule.single {
                rules.get_or_insert_with(|| vec![AdamWReceiptRule::default(); steps.len()])[i] =
                    rule;
            }
        }
        Self {
            count: steps.len(),
            revision,
            writer: ParameterWriter::AdamW {
                slots: rules.map(Shared::from),
            },
        }
    }

    fn allows(&self, slot: usize, flags: u32) -> bool {
        use st_kernel_contracts::adamw::{
            ADAMW_EXHAUSTED_CLOCK, ADAMW_INVALID_ARITHMETIC, ADAMW_INVALID_INPUT,
        };
        let candidate = flags & !INVALID_TENSOR_FLAG;
        match &self.writer {
            ParameterWriter::Sgd => candidate & !SGD_REJECTION_FLAGS == 0,
            ParameterWriter::AdamW { slots } => {
                let rule = slots.as_ref().map(|slots| slots[slot]).unwrap_or_default();
                // One lane returns at most one candidate bit. The inherited
                // guard is separate and may accompany any candidate result.
                if rule.single && candidate.count_ones() > 1 {
                    return false;
                }
                // Input validation precedes the zero-rate and clock exits.
                if rule.frozen {
                    return candidate & !ADAMW_INVALID_INPUT == 0;
                }
                // The previous accepted clock is at most revision - 1. This
                // is a bound, not a reconstruction of device-resident clocks.
                if candidate & ADAMW_EXHAUSTED_CLOCK != 0 {
                    return self.revision > u64::from(u32::MAX)
                        && candidate & !(ADAMW_EXHAUSTED_CLOCK | ADAMW_INVALID_INPUT) == 0;
                }
                candidate & !(ADAMW_INVALID_ARITHMETIC | ADAMW_INVALID_INPUT) == 0
            }
        }
    }
}

// Receipt: one status per tensor, then the decision's tensor count and
// pre-commit OR. A missing pass or mismatched store is not a numerical rejection:
// its outputs are untrusted, even when all numerical flags are clear.
fn validate_update(bytes: &[u8], submission: &ParameterSubmission) -> Result<(), TrainingError> {
    let count = submission.count;
    let (words, tail) = bytes.as_chunks::<4>();
    if !tail.is_empty() || count == 0 || words.len().checked_sub(2) != Some(count) {
        return Err(TrainingError::InvalidReadback);
    }
    let (statuses, decision) = words.split_at(count);
    let mut all = 0;
    let mut failure = None;
    for (stage, &word) in statuses.iter().enumerate() {
        let status = u32::from_le_bytes(word);
        // A matching vote cannot legitimize an unknown bit, a group witness
        // left behind, or a store fault alongside a numerical rejection.
        let phases = PREPARED | COMMITTED;
        let flags = status & !phases;
        if status & phases != phases || (flags != 0 && !submission.allows(stage, flags)) {
            return Err(TrainingError::InvalidReadback);
        }
        all |= status & !COMMITTED;
        if flags != 0 && failure.is_none() {
            failure = Some(TrainingError::Rejected { stage, flags });
        }
    }
    if u32::from_le_bytes(decision[0]) as usize != count || u32::from_le_bytes(decision[1]) != all {
        return Err(TrainingError::InvalidReadback);
    }
    if let Some(error) = failure {
        return Err(error);
    }
    Ok(())
}

/// Immutable acceptance flags for one submitted update, independent of reuse.
/// An invalid readback is not proof of rollback. Discard the unverified
/// version rather than continuing training or checkpointing its values.
pub struct ResidentParameterUpdate {
    device: TensorDevice,
    flags: Shared<wgpu::Buffer>,
    guard: Shared<wgpu::Buffer>,
    submission: ParameterSubmission,
}

impl ResidentParameterUpdate {
    pub fn revision(&self) -> u64 {
        self.submission.revision
    }

    pub fn snapshot(&self) -> Result<ResidentParameterUpdateReadback, TrainingError> {
        Ok(ResidentParameterUpdateReadback {
            batch: runtime::ReadbackBatch::copy(
                self.device.runtime().context(),
                &[
                    (&self.flags, receipt_words(self.submission.count)?),
                    (&self.guard, 1),
                ],
                "parameters.snapshot",
            )?,
            submission: self.submission.clone(),
        })
    }

    /// Capture this update's flags and one guarded scalar in the same submission.
    /// The caller associates the observation with the update; this does not
    /// prove that the supplied scalar produced its gradients. A rejected update
    /// takes precedence over invalid scalar data, as in separate receipt reads.
    pub fn snapshot_with_scalar(
        &self,
        scalar: &ResidentTensor,
    ) -> Result<ResidentParameterScalarReadback, TrainingError> {
        self.snapshot_scalar(scalar, None, None)
    }

    /// Like [`Self::snapshot_with_scalar`], but also freeze the three words
    /// feeding a cross-entropy loss's guard in the same submission. MSE uses
    /// the ordinary scalar path. The caller still associates loss and update.
    /// A clear CE guard with a nonzero source invalidates an otherwise successful
    /// readback. A verified rejection still takes precedence. To observe both
    /// the summary and its inputs, use
    /// [`ResidentParameterScalarReadback::read_observing_rejection`]. Ordinary
    /// reads return only the original error.
    pub fn snapshot_with_loss(
        &self,
        loss: &ResidentLoss,
    ) -> Result<ResidentParameterScalarReadback, TrainingError> {
        self.snapshot_scalar(loss.value(), loss.ce_guards.as_deref(), None)
    }

    pub(super) fn snapshot_graph_loss(
        &self,
        loss: &ResidentLoss,
        forward: &wgpu::Buffer,
        prediction: &wgpu::Buffer,
    ) -> Result<ResidentParameterScalarReadback, TrainingError> {
        self.snapshot_scalar(
            loss.value(),
            loss.ce_guards.as_deref(),
            Some((forward, prediction)),
        )
    }

    fn snapshot_scalar(
        &self,
        scalar: &ResidentTensor,
        ce: Option<&wgpu::Buffer>,
        graph: Option<(&wgpu::Buffer, &wgpu::Buffer)>,
    ) -> Result<ResidentParameterScalarReadback, TrainingError> {
        let context = self.device.runtime().context();
        scalar.require_context(context)?;
        if scalar.layout().len() != 1 {
            return Err(TensorError::Length.into());
        }
        // Unlike a kernel's fixed guard slot, a readback can take the entire
        // source span without an intermediate reduction or a scalar copy.
        let guard_words = crate::resident_tensor::guard_word_count(scalar.flags().size())?;
        let receipt = (&*self.flags, 0, receipt_words(self.submission.count)?);
        let value = (scalar.values(), scalar.layout().offset(), 1);
        let guard = (scalar.flags(), 0, guard_words);
        let retired = (&*self.guard, 0, 1);
        let (layout, spans): (_, &[_]) = match (ce, graph) {
            (Some(source), _) if guard_words != 1 || source.size() != 12 => {
                return Err(TrainingError::InvalidReadback);
            }
            (Some(source), Some((forward, prediction))) => {
                let count = crate::resident_tensor::guard_word_count(forward.size())?;
                if count < 5 || prediction.size() != 4 {
                    return Err(TrainingError::InvalidReadback);
                }
                (
                    ScalarSnapshotLayout::GraphCrossEntropy(count),
                    &[
                        receipt,
                        value,
                        guard,
                        retired,
                        (source, 0, 3),
                        (forward, 0, count),
                        (prediction, 0, 1),
                    ],
                )
            }
            (Some(source), None) => (
                ScalarSnapshotLayout::CrossEntropy,
                &[receipt, value, guard, retired, (source, 0, 3)],
            ),
            (None, None) => (
                ScalarSnapshotLayout::Scalar(guard_words),
                &[receipt, value, guard, retired],
            ),
            (None, Some(_)) => return Err(TrainingError::InvalidReadback),
        };
        let mut encoder = context.device().create_command_encoder(&Default::default());
        let batch = runtime::ReadbackBatch::encode_spans(
            context,
            spans,
            "parameters.scalar_snapshot",
            &mut encoder,
        )?;
        context.queue().submit(Some(encoder.finish()));
        Ok(ResidentParameterScalarReadback {
            batch,
            layout,
            submission: self.submission.clone(),
        })
    }
}

// The phase bits are recorded before the final tensor retires its outstanding
// commit. A receipt must also observe that retirement, even for an unrelated
// scalar. A rejected update can legitimately retain an invalid upstream guard.
fn validate_retired_update(
    receipt: &[u32],
    submission: &ParameterSubmission,
    guard: &[u32],
) -> Result<(), TrainingError> {
    let &[word] = guard else {
        return Err(TrainingError::InvalidReadback);
    };
    if u32::from_le(word) & !INVALID_TENSOR_FLAG != 0 {
        return Err(TrainingError::InvalidReadback);
    }
    if word != 0 {
        // A retired output can inherit an old parameter guard only if prepare
        // also saw it. A gradient alone can invalidate the vote, not the copy.
        let &vote = receipt.last().ok_or(TrainingError::InvalidReadback)?;
        if u32::from_le(vote) & INVALID_TENSOR_FLAG == 0 {
            return Err(TrainingError::InvalidReadback);
        }
    }
    validate_update(bytemuck::cast_slice(receipt), submission)
}

/// Summary of the saved graph prefix and the independent prediction word.
/// Only forward slots are included; not the VJP or its visit masks.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ForwardGuardSummary {
    pub stages: usize,
    /// Slot zero can also carry a parameter guard.
    pub first_stage: u32,
    /// OR of all subsequent stages, zero for a one-stage graph.
    pub later_stages: u32,
    /// Four trailing slots in graph order, including inherited input at index 1.
    pub tail: [u32; 4],
    pub prediction: u32,
}

impl ForwardGuardSummary {
    fn decode(count: usize, prefix: &[u32], prediction: &[u32]) -> Result<Self, TrainingError> {
        let &[word] = prediction else {
            return Err(TrainingError::InvalidReadback);
        };
        if count < 5 || prefix.len() != count {
            return Err(TrainingError::InvalidReadback);
        }
        let (stages, tail) = prefix.split_at(count - 4);
        Ok(Self {
            stages: stages.len(),
            first_stage: u32::from_le(stages[0]),
            later_stages: u32::from_le(stages[1..].iter().fold(0, |a, b| a | b)),
            tail: std::array::from_fn(|i| u32::from_le(tail[i])),
            prediction: u32::from_le(word),
        })
    }

    fn is_clear(self) -> bool {
        self.first_stage | self.later_stages | self.prediction == 0 && self.tail == [0; 4]
    }
}

/// Observations from a frozen rejection receipt after structural validation.
/// These are reported flags, not independent evidence of the numerical cause.
/// A shared guard can mark several slots; this does not localize the producer
/// of the fault or establish that the scalar seeded the gradients.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct ParameterRejectionSummary {
    pub attempted_revision: u64,
    pub parameter_count: usize,
    /// Number of parameter statuses carrying the inherited invalid bit.
    pub inherited_count: usize,
    /// Union of the remaining rejection bits, excluding protocol bits.
    pub other_flags: u32,
    pub scalar_finite: bool,
    pub scalar_guard_clear: bool,
    pub output_guard_clear: bool,
    /// Present only for cross entropy captured with
    /// [`ResidentParameterUpdate::snapshot_with_loss`] or a graph CE receipt.
    pub cross_entropy: Option<CrossEntropyGuardWords>,
    /// Present only for [`super::graph::ResidentGraphAutograd::snapshot_update_with_ce`].
    pub graph: Option<ForwardGuardSummary>,
}

impl std::fmt::Display for ParameterRejectionSummary {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "attempted_revision={}, inherited_slots={}/{}, other_flags={:#x}, scalar_finite={}, scalar_guard_clear={}, output_guard_clear={}",
            self.attempted_revision, self.inherited_count, self.parameter_count, self.other_flags,
            self.scalar_finite, self.scalar_guard_clear, self.output_guard_clear
        )?;
        if let Some(ce) = self.cross_entropy {
            write!(f, ", {ce}")?;
        }
        if let Some(g) = self.graph {
            write!(f, ", graph_stages={}, graph_first={:#x}, graph_later={:#x}, graph_tail=[{:#x}, {:#x}, {:#x}, {:#x}], graph_prediction={:#x}",
                   g.stages, g.first_stage, g.later_stages, g.tail[0], g.tail[1], g.tail[2], g.tail[3], g.prediction)?;
        }
        Ok(())
    }
}

enum ScalarSnapshotLayout {
    Scalar(usize),
    CrossEntropy,
    GraphCrossEntropy(usize),
}

/// Frozen update acceptance and a finite scalar, with one map when the small
/// combined payload fits a staging buffer. Negative finite scalars are valid.
pub struct ResidentParameterScalarReadback {
    batch: runtime::ReadbackBatch<u32>,
    layout: ScalarSnapshotLayout,
    submission: ParameterSubmission,
}

impl ResidentParameterScalarReadback {
    pub fn staging_buffer_count(&self) -> usize {
        self.batch.staging_buffer_count()
    }

    fn decode(
        words: &[Vec<u32>],
        submission: &ParameterSubmission,
        guard_words: usize,
    ) -> Result<(u64, f32), TrainingError> {
        let expected = submission
            .count
            .checked_add(2)
            .ok_or(TrainingError::InvalidReadback)?;
        if words.len() != 4
            || words[0].len() != expected
            || words[1].len() != 1
            || guard_words == 0
            || words[2].len() != guard_words
        {
            return Err(TrainingError::InvalidReadback);
        }
        validate_retired_update(&words[0], submission, &words[3])?;
        let scalar = f32::from_bits(u32::from_le(words[1][0]));
        if words[2].iter().any(|&word| word != 0) || !scalar.is_finite() {
            return Err(TensorError::NonFinite.into());
        }
        Ok((submission.revision, scalar))
    }

    fn decode_observing_rejection(
        words: &[Vec<u32>],
        submission: &ParameterSubmission,
        layout: ScalarSnapshotLayout,
        inspect: impl FnOnce(ParameterRejectionSummary),
    ) -> Result<(u64, f32), TrainingError> {
        let mut graph = None;
        let (words, guard_words, cross_entropy) = match layout {
            ScalarSnapshotLayout::Scalar(n) => (words, n, None),
            ScalarSnapshotLayout::CrossEntropy | ScalarSnapshotLayout::GraphCrossEntropy(_) => {
                let words = if let ScalarSnapshotLayout::GraphCrossEntropy(count) = layout {
                    let [receipt @ .., prefix, prediction] = words else {
                        return Err(TrainingError::InvalidReadback);
                    };
                    graph = Some(ForwardGuardSummary::decode(count, prefix, prediction)?);
                    receipt
                } else {
                    words
                };
                let Some((source, receipt)) = words.split_last() else {
                    return Err(TrainingError::InvalidReadback);
                };
                let guards =
                    CrossEntropyGuardWords::decode(source).ok_or(TrainingError::InvalidReadback)?;
                (receipt, 1, Some(guards))
            }
        };
        let accepted = Self::decode(words, submission, guard_words).inspect_err(|error| {
            // Only Rejected proves that *all* slots, the vote and retirement
            // were checked. Never index a malformed receipt or infer rollback.
            if matches!(error, TrainingError::Rejected { .. }) {
                let count = submission.count;
                let statuses = &words[0][..count];
                let inherited_count = statuses
                    .iter()
                    .filter(|&&s| u32::from_le(s) & INVALID_TENSOR_FLAG != 0)
                    .count();
                let decision = u32::from_le(words[0][count + 1]);
                inspect(ParameterRejectionSummary {
                    attempted_revision: submission.revision,
                    parameter_count: count,
                    inherited_count,
                    other_flags: decision & !(PREPARED | INVALID_TENSOR_FLAG),
                    scalar_finite: f32::from_bits(u32::from_le(words[1][0])).is_finite(),
                    scalar_guard_clear: words[2].iter().all(|&word| word == 0),
                    output_guard_clear: words[3][0] == 0,
                    cross_entropy,
                    graph,
                });
            }
        })?;
        // A validated rejection above retains its original priority. Never
        // accept a clear summary that contradicts its own frozen inputs.
        if cross_entropy.is_some_and(|ce| !ce.is_clear()) || graph.is_some_and(|g| !g.is_clear()) {
            return Err(TrainingError::InvalidReadback);
        }
        Ok(accepted)
    }

    /// Read once, observing only validated rejections. The original error and
    /// rejection-before-scalar priority are unchanged. Like `read`, the native
    /// path blocks; the browser path awaits the map.
    pub async fn read_observing_rejection(
        self,
        inspect: impl FnOnce(ParameterRejectionSummary),
    ) -> Result<(u64, f32), TrainingError> {
        #[cfg(not(target_arch = "wasm32"))]
        let words = self.batch.read()?;
        #[cfg(target_arch = "wasm32")]
        let words = self.batch.read_async().await?;
        Self::decode_observing_rejection(&words, &self.submission, self.layout, inspect)
    }

    #[cfg(not(target_arch = "wasm32"))]
    pub fn read(self) -> Result<(u64, f32), TrainingError> {
        Self::decode_observing_rejection(&self.batch.read()?, &self.submission, self.layout, |_| {})
    }

    #[cfg(target_arch = "wasm32")]
    pub async fn read_async(self) -> Result<(u64, f32), TrainingError> {
        self.read_observing_rejection(|_| {}).await
    }
}

pub struct ResidentParameterUpdateReadback {
    batch: runtime::ReadbackBatch<u32>,
    submission: ParameterSubmission,
}

impl ResidentParameterUpdateReadback {
    fn decode(words: &[Vec<u32>], submission: &ParameterSubmission) -> Result<u64, TrainingError> {
        let [receipt, guard] = words else {
            return Err(TrainingError::InvalidReadback);
        };
        validate_retired_update(receipt, submission, guard)?;
        Ok(submission.revision)
    }

    /// Returns the attempted revision only after all parameter flags pass.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn read(self) -> Result<u64, TrainingError> {
        Self::decode(&self.batch.read()?, &self.submission)
    }

    #[cfg(target_arch = "wasm32")]
    pub async fn read_async(self) -> Result<u64, TrainingError> {
        Self::decode(&self.batch.read_async().await?, &self.submission)
    }
}

#[cfg(all(test, not(target_arch = "wasm32")))]
mod tests;
