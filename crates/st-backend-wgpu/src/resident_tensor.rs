//! Immutable N-D GPU storage and explicit operations. Views share storage;
//! evaluation stays on the owning queue until an explicit snapshot is read.

use crate::runtime::{self, Shared, WgpuContext, WgpuRuntime, WgpuRuntimeError};
use st_kernel_contracts::{
    elementwise::ElementwiseOp,
    layout::{broadcast_shape, NdLayout, NdLayoutError},
};
use thiserror::Error;

pub mod attention;
pub(crate) mod capture;
pub mod causal_wave;
mod checked_import;
pub mod classification;
mod concatenate;
mod convolution;
pub mod embedding;
pub mod euclidean;
pub mod fisher_rao;
pub(crate) mod guard_capture;
pub mod loss;
pub mod mixture;
pub mod normalization;
mod packed_residual;
mod pass_coverage;
pub mod poincare;
pub mod pointwise;
pub mod profile;
pub mod projective;
mod validity;
pub(crate) mod visit_guard;

/// An upstream tensor failed its finite-value contract. NN flags retain this bit.
pub const INVALID_TENSOR_FLAG: u32 = 0x8000_0000;

#[derive(Debug, Error)]
pub enum TensorError {
    #[error(transparent)]
    Mixture(#[from] st_kernel_contracts::mixture::MixtureError),
    #[error(transparent)]
    Poincare(#[from] st_kernel_contracts::poincare::PoincareError),
    #[error(transparent)]
    Euclidean(#[from] st_kernel_contracts::euclidean::EuclideanBiasError),
    #[error(transparent)]
    FisherRao(#[from] st_kernel_contracts::fisher_rao::FisherRaoError),
    #[error(transparent)]
    Projective(#[from] st_kernel_contracts::projective::ProjectiveError),
    #[error(transparent)]
    CausalWave(#[from] st_kernel_contracts::causal_wave::CausalWaveError),
    #[error(transparent)]
    Indexing(#[from] st_kernel_contracts::indexing::IndexingError),
    #[error(transparent)]
    Attention(#[from] st_kernel_contracts::attention::AttentionError),
    #[error(transparent)]
    LayerNorm(#[from] st_kernel_contracts::normalization::LayerNormError),
    #[error(transparent)]
    Classification(#[from] st_kernel_contracts::classification::ClassificationError),
    #[error(transparent)]
    Pointwise(#[from] st_kernel_contracts::pointwise::PointwiseError),
    #[error(transparent)]
    Layout(#[from] NdLayoutError),
    #[error(transparent)]
    Runtime(#[from] WgpuRuntimeError),
    #[error("tensor data length does not match its shape")]
    Length,
    #[error("tensor contains a non-finite value or inherits a failed operation")]
    NonFinite,
    #[error("tensors must use the same device and queue")]
    DeviceMismatch,
    #[error("operation requires a different number of operands")]
    Operands,
    #[error("loss predictions and targets must have the same logical shape")]
    LossShape,
    #[error("invalid convolution shape: {0}")]
    ConvolutionShape(&'static str),
    #[error("tensor exceeds portable addressing or device limits: {0}")]
    Limit(&'static str),
    #[error("tensor view addresses outside its storage")]
    StorageBounds,
    #[error("external tensor storage requires STORAGE and COPY_SRC usage")]
    StorageUsage,
    #[error("invalid tensor readback")]
    Readback,
}

#[derive(Debug)]
struct Kernels {
    layout: wgpu::BindGroupLayout,
    pipeline: wgpu::ComputePipeline,
    residual_add: std::sync::OnceLock<wgpu::ComputePipeline>,
    readback_stamp: std::sync::OnceLock<runtime::ReadbackStamp>,
    runtime: WgpuRuntime,
    attention: std::sync::OnceLock<attention::AttentionKernels>,
    attention_vjp: std::sync::OnceLock<attention::vjp::AttentionVjpKernels>,
    mse: std::sync::OnceLock<loss::MseKernels>,
    classification: std::sync::OnceLock<classification::ClassificationKernels>,
    normalization: std::sync::OnceLock<Shared<normalization::LayerNormKernels>>,
    checked_import: std::sync::OnceLock<checked_import::CheckedImportKernels>,
    concatenate: std::sync::OnceLock<concatenate::ConcatenateKernels>,
    embedding: std::sync::OnceLock<embedding::EmbeddingKernels>,
    causal_wave: std::sync::OnceLock<causal_wave::CausalWaveKernels>,
    mixture: std::sync::OnceLock<mixture::MixtureKernels>,
    poincare: std::sync::OnceLock<poincare::PoincareKernels>,
    fisher_chart: std::sync::OnceLock<poincare::fisher_chart::FisherChartKernels>,
    guard_capture: std::sync::OnceLock<guard_capture::GuardCapture>,
    convolution: std::sync::OnceLock<convolution::ConvolutionKernels>,
    depthwise_vjp: std::sync::OnceLock<convolution::vjp::DepthwiseVjpKernels>,
    dense_convolution: std::sync::OnceLock<convolution::ConvolutionKernels>,
    dense_vjp: std::sync::OnceLock<convolution::dense_vjp::Conv2dVjpKernels>,
    residual_check: std::sync::OnceLock<ResidualCheck>,
    packed_residual: packed_residual::Cache,
}

/// One reusable elementwise pipeline on an existing WGPU runtime. No device
/// discovery, fallback, or host synchronization occurs during tensor operations.
#[derive(Clone, Debug)]
pub struct TensorDevice(Shared<Kernels>);

fn source() -> String {
    substitute_ops(include_str!("shaders/resident_tensor.wgsl").replace(
        "CHECKED_ELEMENTWISE",
        include_str!("shaders/checked_elementwise.wgsl"),
    ))
}

pub(crate) fn substitute_ops(source: String) -> String {
    // Standalone kernels own one flag word. Graph pointwise kernels substitute
    // their metadata-selected stage slot before this shared expansion.
    let mut source = source
        .replace(
            "ELEMENTWISE_INDICES",
            include_str!("resident_tensor/shaders/elementwise_indices.wgsl"),
        )
        .replace("VISIT_GUARD", visit_guard::WGSL)
        .replace(
            "CHECKED_ROUNDED_ADD",
            include_str!("shaders/rounded_add.wgsl"),
        )
        .replace(
            "CHECKED_DIVIDE",
            include_str!("shaders/checked_divide.wgsl"),
        )
        .replace("CHECKED_FLAG_INDEX", "0u")
        .replace("INVALID_TENSOR_FLAG", &format!("{INVALID_TENSOR_FLAG}u"));
    for (name, op) in [
        ("OP_ADD", ElementwiseOp::Add),
        ("OP_MULTIPLY", ElementwiseOp::Multiply),
        ("OP_SUBTRACT", ElementwiseOp::Subtract),
        ("OP_DIVIDE", ElementwiseOp::Divide),
        ("OP_RELU", ElementwiseOp::Relu),
        ("OP_GELU", ElementwiseOp::Gelu),
    ] {
        source = source.replace(name, &format!("{}u", op as u32));
    }
    source
}

pub(crate) fn storage_limit(elements: usize, limits: &wgpu::Limits) -> Result<(), TensorError> {
    let bytes = runtime::checked_byte_len::<u32>("resident tensor", elements.max(1))?;
    if elements > u32::MAX as usize
        || bytes > limits.max_buffer_size
        || bytes > u64::from(limits.max_storage_buffer_binding_size)
    {
        return Err(TensorError::Limit("storage buffer"));
    }
    Ok(())
}

fn validate_view(
    layout: &NdLayout,
    storage_len: usize,
    limits: &wgpu::Limits,
) -> Result<(), TensorError> {
    if layout.required_storage_len()? > storage_len {
        return Err(TensorError::StorageBounds);
    }
    if layout.len() > u32::MAX as usize
        || layout.offset() > u32::MAX as usize
        || layout
            .shape()
            .iter()
            .chain(layout.strides())
            .any(|&v| v > u32::MAX as usize)
    {
        return Err(TensorError::Limit("layout address"));
    }
    storage_limit(storage_len, limits)?;
    storage_limit(
        layout
            .rank()
            .checked_mul(3)
            .and_then(|n| n.checked_add(9))
            .ok_or(TensorError::Limit("metadata"))?,
        limits,
    )
}

fn grid(len: usize, limits: &wgpu::Limits) -> Result<[u32; 3], TensorError> {
    let groups = (len as u32).div_ceil(256).max(1);
    let x = groups.min(limits.max_compute_workgroups_per_dimension);
    if x == 0 || groups.div_ceil(x) > limits.max_compute_workgroups_per_dimension {
        return Err(TensorError::Limit("dispatch grid"));
    }
    Ok([x, groups.div_ceil(x), groups])
}

// Count live lanes in one workgroup, otherwise one leader per logical group.
// Empty tensors still need lane zero to propagate inherited errors.
fn pending_visits(work: usize, groups: u32) -> u32 {
    debug_assert_eq!(groups, (work as u32).div_ceil(256).max(1));
    if groups == 1 {
        (work as u32).max(1)
    } else {
        // At most ceil(u32::MAX / 256) groups, below the sticky error bit.
        debug_assert!(groups < INVALID_TENSOR_FLAG);
        groups
    }
}

struct Operand<'a> {
    values: &'a wgpu::Buffer,
    flags: &'a wgpu::Buffer,
    layout: &'a NdLayout,
}

impl<'a> From<&'a ResidentTensor> for Operand<'a> {
    fn from(tensor: &'a ResidentTensor) -> Self {
        Self {
            values: tensor.values(),
            flags: tensor.flags(),
            layout: tensor.layout(),
        }
    }
}

fn elementwise_pipeline(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    shader: &str,
    entry_point: &str,
) -> wgpu::ComputePipeline {
    let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("tensor.pipeline_layout"),
        bind_group_layouts: &[layout],
        push_constant_ranges: &[],
    });
    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("tensor.shader"),
        source: wgpu::ShaderSource::Wgsl(shader.into()),
    });
    device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("tensor.elementwise"),
        layout: Some(&pipeline_layout),
        module: &module,
        entry_point,
        compilation_options: Default::default(),
    })
}

fn elementwise_layout(
    device: &wgpu::Device,
    count: u32,
    writable: &[u32],
) -> wgpu::BindGroupLayout {
    let entries: Vec<_> = (0..count)
        .map(|binding| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage {
                    read_only: !writable.contains(&binding),
                },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        })
        .collect();
    device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("tensor.layout"),
        entries: &entries,
    })
}

fn residual_check_source() -> String {
    substitute_ops(include_str!("resident_tensor/shaders/residual_check.wgsl").to_owned())
}

#[derive(Debug)]
struct ResidualCheck {
    layout: wgpu::BindGroupLayout,
    pipeline: wgpu::ComputePipeline,
}

enum ElementwiseKernel {
    Plain(ElementwiseOp),
    Residual,
}

impl TensorDevice {
    pub fn new(runtime: WgpuRuntime) -> Result<Self, TensorError> {
        let device = runtime.context().device();
        let limits = device.limits();
        if limits.max_compute_invocations_per_workgroup < 256
            || limits.max_compute_workgroup_size_x < 256
            || limits.max_storage_buffers_per_shader_stage < 7
            || limits.max_bindings_per_bind_group < 7
            || limits.max_bind_groups < 1
        {
            return Err(TensorError::Limit("elementwise pipeline"));
        }
        let layout = elementwise_layout(device, 7, &[2, 6]);
        let pipeline = elementwise_pipeline(device, &layout, &source(), "main");
        Ok(Self(Shared::new(Kernels {
            layout,
            pipeline,
            residual_add: std::sync::OnceLock::new(),
            readback_stamp: std::sync::OnceLock::new(),
            runtime,
            attention: std::sync::OnceLock::new(),
            attention_vjp: std::sync::OnceLock::new(),
            mse: std::sync::OnceLock::new(),
            classification: std::sync::OnceLock::new(),
            normalization: std::sync::OnceLock::new(),
            checked_import: std::sync::OnceLock::new(),
            concatenate: std::sync::OnceLock::new(),
            embedding: std::sync::OnceLock::new(),
            causal_wave: std::sync::OnceLock::new(),
            mixture: std::sync::OnceLock::new(),
            poincare: std::sync::OnceLock::new(),
            fisher_chart: std::sync::OnceLock::new(),
            guard_capture: std::sync::OnceLock::new(),
            convolution: std::sync::OnceLock::new(),
            depthwise_vjp: std::sync::OnceLock::new(),
            dense_convolution: std::sync::OnceLock::new(),
            dense_vjp: std::sync::OnceLock::new(),
            residual_check: std::sync::OnceLock::new(),
            packed_residual: packed_residual::Cache::default(),
        })))
    }

    pub fn runtime(&self) -> &WgpuRuntime {
        &self.0.runtime
    }

    /// Private graph destination. A caller must encode all values and the guard,
    /// then submit, before exposing this immutable handle outside the backend.
    pub(crate) fn allocate_output(&self, layout: &NdLayout) -> Result<ResidentTensor, TensorError> {
        self.allocate_output_with_guard(layout, None)
    }

    /// Multiple requested VJPs may share one whole-operation validity guard.
    pub(crate) fn allocate_output_with_guard(
        &self,
        layout: &NdLayout,
        guard: Option<Shared<wgpu::Buffer>>,
    ) -> Result<ResidentTensor, TensorError> {
        let layout = NdLayout::contiguous(layout.shape())?;
        let gpu = self.runtime().context().device();
        validate_view(&layout, layout.len(), &gpu.limits())?;
        let usage = wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC;
        let flags = match guard {
            Some(flags) => flags,
            None => Shared::new(runtime::empty_buffer::<u32>(
                gpu,
                "tensor.direct_guard",
                1,
                usage,
            )?),
        };
        Ok(ResidentTensor {
            storage: Shared::new(Storage {
                residual: None,
                values: runtime::empty_buffer::<f32>(
                    gpu,
                    "tensor.direct_output",
                    layout.len().max(1),
                    usage,
                )?,
                flags,
            }),
            layout,
            device: self.clone(),
            validation: None,
        })
    }

    pub fn upload(&self, shape: &[usize], values: &[f32]) -> Result<ResidentTensor, TensorError> {
        let layout = NdLayout::contiguous(shape)?;
        if layout.len() != values.len() {
            return Err(TensorError::Length);
        }
        validate_view(
            &layout,
            values.len(),
            &self.runtime().context().device().limits(),
        )?;
        if !values.iter().all(|v| v.is_finite()) {
            return Err(TensorError::NonFinite);
        }
        let device = self.runtime().context().device();
        let usage = wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC;
        let values = runtime::upload_slice(
            device,
            "tensor.values",
            if values.is_empty() { &[0.] } else { values },
            usage,
        )?;
        let flags = runtime::upload_slice(device, "tensor.flags", &[0u32], usage)?;
        Ok(ResidentTensor {
            storage: Shared::new(Storage {
                residual: None,
                values,
                flags: Shared::new(flags),
            }),
            layout,
            device: self.clone(),
            validation: None,
        })
    }

    /// Take ownership of a completed GPU result on this device, checking its
    /// values on the GPU before any consumer can treat it as a valid tensor.
    pub(crate) fn adopt_checked_values(
        &self,
        source: &WgpuContext,
        shape: &[usize],
        values: wgpu::Buffer,
    ) -> Result<ResidentTensor, TensorError> {
        let context = self.runtime().context();
        let mut encoder = context.device().create_command_encoder(&Default::default());
        let output = self.encode_checked_values(source, shape, values, None, &mut encoder)?;
        context.queue().submit(Some(encoder.finish()));
        Ok(output)
    }

    /// Import a stage in an existing encoder. A later crop or finite value must
    /// not erase a failure elsewhere in the upstream tensor.
    pub(crate) fn encode_checked_values(
        &self,
        source: &WgpuContext,
        shape: &[usize],
        values: wgpu::Buffer,
        upstream: Option<&ResidentTensor>,
        encoder: &mut wgpu::CommandEncoder,
    ) -> Result<ResidentTensor, TensorError> {
        if !self.runtime().context().shares_handles_with(source) {
            return Err(TensorError::DeviceMismatch);
        }
        if let Some(upstream) = upstream {
            upstream.require_context(source)?;
        }
        let layout = NdLayout::contiguous(shape)?;
        let context = self.runtime().context();
        validate_view(&layout, layout.len(), &context.device().limits())?;
        if values.size() != layout.len() as u64 * 4 {
            return Err(TensorError::StorageBounds);
        }
        if !values
            .usage()
            .contains(wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC)
        {
            return Err(TensorError::StorageUsage);
        }
        let flags = runtime::upload_slice(
            context.device(),
            "tensor.checked_import.flags",
            &[0u32],
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        )?;
        if let Some(upstream) = upstream {
            let capture = self
                .0
                .guard_capture
                .get_or_init(|| guard_capture::GuardCapture::new(context.device()));
            let binding = capture.bind(context.device(), upstream.flags(), &flags);
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("tensor.checked_import.inherit"),
                timestamp_writes: None,
            });
            capture.encode_in_pass(&mut pass, &binding);
        }
        self.0
            .checked_import
            .get_or_init(|| checked_import::CheckedImportKernels::new(context.device()))
            .encode(context, encoder, &values, &flags, layout.len())?;
        Ok(ResidentTensor {
            storage: Shared::new(Storage {
                residual: None,
                values,
                flags: Shared::new(flags),
            }),
            layout,
            device: self.clone(),
            validation: None,
        })
    }

    fn execute(
        &self,
        op: ElementwiseOp,
        a: Operand<'_>,
        b: Operand<'_>,
        shape: &[usize],
    ) -> Result<ResidentTensor, TensorError> {
        let context = self.runtime().context();
        let mut encoder = context.device().create_command_encoder(&Default::default());
        let output = self.encode(&mut encoder, op, a, b, shape)?;
        context.queue().submit(Some(encoder.finish()));
        Ok(output)
    }

    fn encode(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        op: ElementwiseOp,
        a: Operand<'_>,
        b: Operand<'_>,
        shape: &[usize],
    ) -> Result<ResidentTensor, TensorError> {
        self.encode_kernel(encoder, ElementwiseKernel::Plain(op), a, b, shape)
    }

    fn encode_kernel(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        kernel: ElementwiseKernel,
        a: Operand<'_>,
        b: Operand<'_>,
        shape: &[usize],
    ) -> Result<ResidentTensor, TensorError> {
        let layout = NdLayout::contiguous(shape)?;
        let context = self.runtime().context();
        let device = context.device();
        let limits = device.limits();
        validate_view(a.layout, (a.values.size() / 4) as usize, &limits)?;
        validate_view(b.layout, (b.values.size() / 4) as usize, &limits)?;
        validate_view(&layout, layout.len(), &limits)?;
        storage_limit((a.flags.size() / 4) as usize, &limits)?;
        storage_limit((b.flags.size() / 4) as usize, &limits)?;
        let [x, y, groups] = grid(layout.len(), &limits)?;
        let (mode, pipeline, verify) = match kernel {
            ElementwiseKernel::Plain(op) => (op as u32, &self.0.pipeline, None),
            ElementwiseKernel::Residual => {
                let writer = self.0.residual_add.get_or_init(|| {
                    elementwise_pipeline(device, &self.0.layout, &source(), "residual_add")
                });
                let check = self.0.residual_check.get_or_init(|| {
                    let layout = elementwise_layout(device, 6, &[5]);
                    let pipeline = elementwise_pipeline(
                        device,
                        &layout,
                        &residual_check_source(),
                        "verify_residual",
                    );
                    ResidualCheck { layout, pipeline }
                });
                (
                    u32::from(a.layout.is_contiguous() && b.layout.is_contiguous()),
                    writer,
                    Some(check),
                )
            }
        };
        let mut meta = vec![
            layout.len() as u32,
            layout.rank() as u32,
            mode,
            x,
            groups,
            a.layout.offset() as u32,
            b.layout.offset() as u32,
            (a.flags.size() / 4) as u32,
            (b.flags.size() / 4) as u32,
        ];
        for values in [shape, a.layout.strides(), b.layout.strides()] {
            meta.extend(values.iter().map(|&v| v as u32));
        }
        let meta = runtime::upload_slice(
            device,
            "tensor.metadata",
            &meta,
            wgpu::BufferUsages::STORAGE,
        )?;
        let usage = wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC;
        let values =
            runtime::empty_buffer::<f32>(device, "tensor.output", layout.len().max(1), usage)?;
        let (guard, producer) = if verify.is_some() {
            let (guard, producer) = visit_guard::VisitGuard::residual_pair(device, layout.len())?;
            (guard, Some(producer))
        } else {
            (
                visit_guard::VisitGuard::new(device, layout.len(), groups)?,
                None,
            )
        };
        let dispatch = |encoder: &mut wgpu::CommandEncoder,
                        label: &'static str,
                        layout: &wgpu::BindGroupLayout,
                        pipeline: &wgpu::ComputePipeline,
                        buffers: &[&wgpu::Buffer]| {
            let entries: Vec<_> = buffers
                .iter()
                .enumerate()
                .map(|(i, buffer)| wgpu::BindGroupEntry {
                    binding: i as u32,
                    resource: buffer.as_entire_binding(),
                })
                .collect();
            let binding = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some(label),
                layout,
                entries: &entries,
            });
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some(label),
                timestamp_writes: None,
            });
            pass.set_pipeline(pipeline);
            pass.set_bind_group(0, &binding, &[]);
            pass.dispatch_workgroups(x, y, 1);
        };
        // A residual verifier must not be able to retire the writer's visits.
        // Only a copy of the verifier's summary is published to consumers.
        dispatch(
            encoder,
            "tensor.elementwise",
            &self.0.layout,
            pipeline,
            &[
                a.values,
                b.values,
                &values,
                &meta,
                a.flags,
                b.flags,
                producer.as_ref().unwrap_or_else(|| guard.binding()),
            ],
        );
        if let (Some(check), Some(producer)) = (verify, &producer) {
            dispatch(
                encoder,
                "tensor.residual.check",
                &check.layout,
                &check.pipeline,
                &[
                    a.values,
                    b.values,
                    &values,
                    &meta,
                    producer,
                    guard.binding(),
                ],
            );
        }
        guard.finish(encoder);
        Ok(self.finish_elementwise(layout, values, guard, producer))
    }

    fn finish_elementwise(
        &self,
        layout: NdLayout,
        values: wgpu::Buffer,
        guard: visit_guard::VisitGuard,
        producer: Option<wgpu::Buffer>,
    ) -> ResidentTensor {
        let (flags, residual_visits) = match producer {
            Some(writer) => guard.into_residual_parts(writer),
            None => (guard.result, None),
        };
        let residual = residual_visits.map(|masks| {
            Box::new(CompactResidual {
                elements: layout.len(),
                masks,
            })
        });
        ResidentTensor {
            storage: Shared::new(Storage {
                values,
                flags,
                residual,
            }),
            layout,
            device: self.clone(),
            validation: None,
        }
    }

    /// Crate-owned bridge: freeze a mutable NN result and all its guards now.
    pub(crate) fn capture(
        &self,
        layout: &NdLayout,
        values: &wgpu::Buffer,
        flags: &wgpu::Buffer,
    ) -> Result<ResidentTensor, TensorError> {
        self.execute(
            ElementwiseOp::Identity,
            Operand {
                values,
                flags,
                layout,
            },
            Operand {
                values,
                flags,
                layout,
            },
            layout.shape(),
        )
    }

    /// Freeze within the caller's submission, retaining every upstream guard.
    #[cfg(all(test, not(target_arch = "wasm32")))]
    pub(crate) fn capture_into(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        layout: &NdLayout,
        values: &wgpu::Buffer,
        flags: &wgpu::Buffer,
    ) -> Result<ResidentTensor, TensorError> {
        self.encode(
            encoder,
            ElementwiseOp::Identity,
            Operand {
                values,
                flags,
                layout,
            },
            Operand {
                values,
                flags,
                layout,
            },
            layout.shape(),
        )
    }

    /// Freeze several logical tensors with one queue submission. Contiguous
    /// views copy their own span; only strided views need a GPU packing pass.
    /// Mapping remains explicit and preserves the input order and guard bits.
    pub fn snapshot_many(
        &self,
        tensors: &[&ResidentTensor],
    ) -> Result<TensorReadbackBatch, TensorError> {
        let context = self.runtime().context();
        for tensor in tensors {
            tensor.require_context(context)?;
        }
        let layouts = tensors
            .iter()
            .map(|tensor| NdLayout::contiguous(tensor.layout.shape()))
            .collect::<Result<Vec<_>, _>>()?;
        let mut encoder = context.device().create_command_encoder(&Default::default());
        let prepared: Vec<_> = tensors
            .iter()
            .map(|tensor| tensor.snapshot_source(&mut encoder))
            .collect::<Result<_, TensorError>>()?;
        let mut spans = Vec::with_capacity(prepared.len() * 2);
        for (tensor, _) in &prepared {
            spans.push((tensor.values(), tensor.layout.offset(), tensor.layout.len()));
        }
        // All-or-error: one copy per effective guard suffices. Views sharing
        // values can have different guards, and vice versa. All remain live
        // in prepared while comparing their addresses.
        let mut seen = std::collections::HashSet::with_capacity(prepared.len());
        let mut guard_words = Vec::with_capacity(prepared.len());
        for (tensor, words) in &prepared {
            let flags = tensor.flags();
            if seen.insert(std::ptr::from_ref(flags)) {
                spans.push((flags, 0, *words));
                guard_words.push(*words);
            }
        }
        let batch = runtime::ReadbackBatch::<u32>::encode_snapshot(
            context,
            &spans,
            "tensor.snapshot_many",
            &mut encoder,
            || self.readback_stamp(),
        )?;
        if !tensors.is_empty() {
            context.queue().submit(Some(encoder.finish()));
        }
        Ok(TensorReadbackBatch {
            batch,
            layouts,
            guard_words,
        })
    }

    fn readback_stamp(&self) -> &runtime::ReadbackStamp {
        self.0
            .readback_stamp
            .get_or_init(|| runtime::ReadbackStamp::new(self.runtime().context().device()))
    }
}

#[derive(Debug)]
struct CompactResidual {
    elements: usize,
    masks: [wgpu::Buffer; 2],
}

#[derive(Debug)]
struct Storage {
    values: wgpu::Buffer,
    flags: Shared<wgpu::Buffer>,
    residual: Option<Box<CompactResidual>>,
}

/// No mutable buffer escapes this handle. Clones and views cannot be invalidated
/// by later operations, source workspace reuse, or host Tensor mutation.
#[derive(Clone, Debug)]
pub struct ResidentTensor {
    storage: Shared<Storage>,
    layout: NdLayout,
    device: TensorDevice,
    // A composed result can share values while retaining a stronger, frozen guard.
    validation: Option<Shared<wgpu::Buffer>>,
}

impl ResidentTensor {
    pub fn layout(&self) -> &NdLayout {
        &self.layout
    }
    pub fn device(&self) -> &TensorDevice {
        &self.device
    }
    pub fn shares_storage_with(&self, other: &Self) -> bool {
        Shared::ptr_eq(&self.storage, &other.storage)
    }

    // A view can share values without covering the full sum or retaining
    // its original validity. Do not attribute a producer mask to that view.
    pub(crate) fn compact_residual_visits(&self) -> Option<&[wgpu::Buffer; 2]> {
        let proof = self.storage.residual.as_ref()?;
        (self.validation.is_none()
            && self.layout.offset() == 0
            && self.layout.is_contiguous()
            && self.layout.len() == proof.elements)
            .then_some(&proof.masks)
    }

    /// Private recycling gate. No other tensor/view (or weak storage owner) can
    /// resurrect this version. Prepared operations must retain their input
    /// tensors until submission; already submitted reads precede reuse on the
    /// same queue. GPU flags are rewritten together with values, never separately.
    pub(crate) fn exclusively_owned(&mut self) -> bool {
        self.validation.is_none()
            && self.storage.residual.is_none()
            && Shared::get_mut(&mut self.storage)
                .is_some_and(|storage| Shared::get_mut(&mut storage.flags).is_some())
    }

    fn view(&self, layout: NdLayout) -> Result<Self, TensorError> {
        validate_view(
            &layout,
            (self.storage.values.size() / 4) as usize,
            &self.device.runtime().context().device().limits(),
        )?;
        Ok(Self {
            layout,
            ..self.clone()
        })
    }
    pub fn reshape(&self, shape: &[usize]) -> Result<Self, TensorError> {
        self.view(self.layout.reshape(shape)?)
    }
    pub fn permute(&self, axes: &[usize]) -> Result<Self, TensorError> {
        self.view(self.layout.permute(axes)?)
    }
    pub fn narrow(&self, axis: usize, start: usize, length: usize) -> Result<Self, TensorError> {
        self.view(self.layout.narrow(axis, start, length)?)
    }
    /// Remove a selected axis as an immutable view, without packing or copying.
    pub fn select(&self, axis: usize, index: usize) -> Result<Self, TensorError> {
        self.view(self.layout.select(axis, index)?)
    }
    pub fn broadcast_to(&self, shape: &[usize]) -> Result<Self, TensorError> {
        self.view(self.layout.broadcast_to(shape)?)
    }

    pub fn apply(&self, op: ElementwiseOp, rhs: Option<&Self>) -> Result<Self, TensorError> {
        let context = self.device.runtime().context();
        let mut encoder = context.device().create_command_encoder(&Default::default());
        let output = self.apply_into(&mut encoder, op, rhs)?;
        context.queue().submit(Some(encoder.finish()));
        Ok(output)
    }

    /// Submit the operation before preparing its terminal snapshot.
    /// Reading remains explicit and uses the same exclusive snapshot lease.
    pub fn apply_snapshot(
        &self,
        op: ElementwiseOp,
        rhs: Option<&Self>,
    ) -> Result<TensorReadback, TensorError> {
        self.apply(op, rhs)?.snapshot()
    }

    pub(crate) fn apply_into(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        op: ElementwiseOp,
        rhs: Option<&Self>,
    ) -> Result<Self, TensorError> {
        if op.is_binary() != rhs.is_some() {
            return Err(TensorError::Operands);
        }
        let rhs = rhs.unwrap_or(self);
        self.require_context(rhs.device.runtime().context())?;
        let shape = broadcast_shape(self.layout.shape(), rhs.layout.shape())?;
        let a = self.layout.broadcast_to(&shape)?;
        let b = rhs.layout.broadcast_to(&shape)?;
        self.device.encode(
            encoder,
            op,
            Operand {
                values: self.values(),
                flags: self.flags(),
                layout: &a,
            },
            Operand {
                values: rhs.values(),
                flags: rhs.flags(),
                layout: &b,
            },
            &shape,
        )
    }

    /// Add equal-shaped residual branches in one submission, without broadcasting.
    ///
    /// Unlike [`Self::add`], a peer lane in a separate read-only verification
    /// pass recomputes each sum. A mismatch invalidates the
    /// output guard; submission alone does not prove numerical acceptance.
    pub fn residual_add(&self, rhs: &Self) -> Result<Self, TensorError> {
        let context = self.device.runtime().context();
        let mut encoder = context.device().create_command_encoder(&Default::default());
        let output = self.residual_add_into(&mut encoder, rhs)?;
        context.queue().submit(Some(encoder.finish()));
        Ok(output)
    }

    /// Exact, one-word-mask joins can use a fixed binding for every operand.
    /// Views and larger joins retain the layout-aware pair of passes.
    pub(crate) fn residual_add_into(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        rhs: &Self,
    ) -> Result<Self, TensorError> {
        self.require_context(rhs.device.runtime().context())?;
        if self.layout.shape() != rhs.layout.shape() {
            return Err(TensorError::Operands);
        }
        if let Some(packed) = packed_residual::Join::new(self, rhs) {
            return packed.encode(encoder);
        }
        self.device.encode_kernel(
            encoder,
            ElementwiseKernel::Residual,
            self.into(),
            rhs.into(),
            self.layout.shape(),
        )
    }

    pub fn add(&self, rhs: &Self) -> Result<Self, TensorError> {
        self.apply(ElementwiseOp::Add, Some(rhs))
    }
    pub fn mul(&self, rhs: &Self) -> Result<Self, TensorError> {
        self.apply(ElementwiseOp::Multiply, Some(rhs))
    }
    pub fn relu(&self) -> Result<Self, TensorError> {
        self.apply(ElementwiseOp::Relu, None)
    }
    pub fn gelu(&self) -> Result<Self, TensorError> {
        self.apply(ElementwiseOp::Gelu, None)
    }

    /// NCHW channel-wise convolution. Weights are [C, KH, KW], bias is [C].
    /// Inputs and output stay on the same queue until an explicit snapshot.
    pub fn depthwise_conv2d(
        &self,
        weights: &Self,
        bias: &Self,
        stride: (usize, usize),
        padding: (usize, usize),
        dilation: (usize, usize),
    ) -> Result<Self, TensorError> {
        convolution::forward(self, weights, bias, stride, padding, dilation)
    }

    /// Return resident `(input, weight, bias)` VJPs for a channel-wise NCHW
    /// convolution. Gradients are sums, with no implicit batch averaging.
    /// The bias value is unnecessary; its gradient has shape `[C]`.
    pub fn depthwise_conv2d_vjp(
        &self,
        weights: &Self,
        upstream: &Self,
        stride: (usize, usize),
        padding: (usize, usize),
        dilation: (usize, usize),
    ) -> Result<[Self; 3], TensorError> {
        convolution::vjp::backward(self, weights, upstream, stride, padding, dilation)
    }

    /// NCHW convolution. Weights are [out_channels, in_channels, KH, KW], bias is [out_channels].
    /// Every input and output remains resident until an explicit snapshot.
    pub fn conv2d(
        &self,
        weights: &Self,
        bias: &Self,
        stride: (usize, usize),
        padding: (usize, usize),
        dilation: (usize, usize),
    ) -> Result<Self, TensorError> {
        convolution::conv2d_forward(self, weights, bias, stride, padding, dilation)
    }

    /// Return resident `(input, weight, bias)` VJPs for dense NCHW convolution.
    /// Gradients are sums, with no implicit batch averaging or host readback.
    pub fn conv2d_vjp(
        &self,
        weights: &Self,
        upstream: &Self,
        stride: (usize, usize),
        padding: (usize, usize),
        dilation: (usize, usize),
    ) -> Result<[Self; 3], TensorError> {
        convolution::dense_vjp::backward(self, weights, upstream, stride, padding, dilation)
    }

    pub fn contiguous(&self) -> Result<Self, TensorError> {
        if self.layout.is_contiguous() && self.layout.offset() == 0 && self.flags().size() == 4 {
            return Ok(self.clone());
        }
        let context = self.device.runtime().context();
        let mut encoder = context.device().create_command_encoder(&Default::default());
        let result = self.contiguous_into(&mut encoder)?;
        context.queue().submit(Some(encoder.finish()));
        Ok(result)
    }

    /// Pack only if needed. Fixed-slot consumers (loss, clipping, convolution)
    /// require both offset-zero values and a single complete validity word.
    pub(crate) fn contiguous_into(
        &self,
        encoder: &mut wgpu::CommandEncoder,
    ) -> Result<Self, TensorError> {
        if self.layout.is_contiguous() && self.layout.offset() == 0 {
            Ok(self.single_guard_into(encoder)?.into_owned())
        } else {
            guard_word_count(self.flags().size())?;
            self.apply_into(encoder, ElementwiseOp::Identity, None)
        }
    }

    /// Preserve even strided views when only the guard needs packing. The
    /// temporary alias is invalid until the reduction runs on this encoder.
    pub(crate) fn single_guard_into(
        &self,
        encoder: &mut wgpu::CommandEncoder,
    ) -> Result<std::borrow::Cow<'_, Self>, TensorError> {
        let flags = self.flags();
        let words = guard_word_count(flags.size())?;
        if words == 1 {
            return Ok(std::borrow::Cow::Borrowed(self));
        }
        let gpu = self.device.runtime().context().device();
        storage_limit(words, &gpu.limits())?;
        let validation = Shared::new(runtime::upload_slice(
            gpu,
            "tensor.reduced_guard",
            &[INVALID_TENSOR_FLAG],
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        )?);
        let capture = self
            .device
            .0
            .guard_capture
            .get_or_init(|| guard_capture::GuardCapture::new(gpu));
        let binding = capture.bind(gpu, flags, &validation);
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("tensor.reduce_guard"),
                timestamp_writes: None,
            });
            capture.encode_in_pass(&mut pass, &binding);
        }
        Ok(std::borrow::Cow::Owned(Self {
            validation: Some(validation),
            ..self.clone()
        }))
    }

    pub(crate) fn require_context(&self, context: &WgpuContext) -> Result<(), TensorError> {
        if !self.device.runtime().context().shares_handles_with(context) {
            return Err(TensorError::DeviceMismatch);
        }
        Ok(())
    }
    pub(crate) fn values(&self) -> &wgpu::Buffer {
        &self.storage.values
    }
    pub(crate) fn flags(&self) -> &wgpu::Buffer {
        self.shared_flags()
    }

    pub(crate) fn shared_flags(&self) -> &Shared<wgpu::Buffer> {
        self.validation.as_ref().unwrap_or(&self.storage.flags)
    }

    fn snapshot_source(
        &self,
        encoder: &mut wgpu::CommandEncoder,
    ) -> Result<(std::borrow::Cow<'_, Self>, usize), TensorError> {
        let words = guard_word_count(self.flags().size())?;
        if self.layout.is_contiguous() {
            return Ok((std::borrow::Cow::Borrowed(self), words));
        }
        // Identity packing consumes every source word and produces its own guard.
        let packed = self.apply_into(encoder, ElementwiseOp::Identity, None)?;
        let words = guard_word_count(packed.flags().size())?;
        Ok((std::borrow::Cow::Owned(packed), words))
    }

    /// Capture logical values and validity now; awaiting does not re-read the source.
    pub fn snapshot(&self) -> Result<TensorReadback, TensorError> {
        self.snapshot_inner(
            #[cfg(all(test, not(target_arch = "wasm32")))]
            None,
        )
    }

    fn snapshot_inner(
        &self,
        #[cfg(all(test, not(target_arch = "wasm32")))] probe: Option<&wgpu::Buffer>,
    ) -> Result<TensorReadback, TensorError> {
        let context = self.device.runtime().context();
        let mut encoder = context.device().create_command_encoder(&Default::default());
        let (packed, guard_words) = self.snapshot_source(&mut encoder)?;
        // Only the projection fixture appends unreduced coverage, after the
        // public flags. The very same stamp and fail-closed decoder cover both.
        #[cfg(all(test, not(target_arch = "wasm32")))]
        let guard_words = match probe {
            Some(buf) => guard_words
                .checked_add(guard_word_count(buf.size())?)
                .ok_or(TensorError::Limit("readback"))?,
            None => guard_words,
        };
        let layout = NdLayout::contiguous(self.layout.shape())?;
        let len = self.layout.len();
        let words = len
            .checked_add(guard_words)
            .ok_or(TensorError::Limit("readback"))?;
        let staging = runtime::StagingChunk::new(
            context.device(),
            "tensor.snapshot",
            runtime::checked_byte_len::<u32>("tensor.snapshot", words)?,
            context.device().limits().max_buffer_size,
            true,
        )?;
        if len > 0 {
            staging.copy_from(
                &mut encoder,
                packed.values(),
                packed.layout.offset() as u64 * 4,
                0,
                len as u64 * 4,
            );
        }
        let flags = packed.flags();
        staging.copy_from(&mut encoder, flags, 0, len as u64 * 4, flags.size());
        #[cfg(all(test, not(target_arch = "wasm32")))]
        if let Some(buf) = probe {
            staging.copy_from(
                &mut encoder,
                buf,
                0,
                len as u64 * 4 + flags.size(),
                buf.size(),
            );
        }
        staging.stamp(&mut encoder, self.device.readback_stamp());
        context.queue().submit(Some(encoder.finish()));
        Ok(TensorReadback {
            staging,
            layout,
            guard_words,
            context: context.clone(),
        })
    }
}

pub(crate) fn guard_word_count(bytes: u64) -> Result<usize, TensorError> {
    if bytes == 0 || !bytes.is_multiple_of(4) {
        return Err(TensorError::StorageBounds);
    }
    usize::try_from(bytes / 4).map_err(|_| TensorError::Limit("snapshot guard"))
}

/// One ordered, all-or-error read of multiple resident tensor snapshots.
pub struct TensorReadbackBatch {
    batch: runtime::ReadbackBatch<u32>,
    layouts: Vec<NdLayout>,
    guard_words: Vec<usize>,
}

impl TensorReadbackBatch {
    pub fn layouts(&self) -> &[NdLayout] {
        &self.layouts
    }

    pub fn staging_buffer_count(&self) -> usize {
        self.batch.staging_buffer_count()
    }

    fn decode(
        words: Vec<Vec<u32>>,
        layouts: &[NdLayout],
        guard_words: &[usize],
    ) -> Result<Vec<Vec<f32>>, TensorError> {
        if layouts.is_empty() != guard_words.is_empty()
            || guard_words.len() > layouts.len()
            || layouts.len().checked_add(guard_words.len()) != Some(words.len())
        {
            return Err(TensorError::Readback);
        }
        for (flags, &expected) in words[layouts.len()..].iter().zip(guard_words) {
            if expected == 0 || flags.len() != expected {
                return Err(TensorError::Readback);
            }
            if flags.iter().any(|&word| word != 0) {
                return Err(TensorError::NonFinite);
            }
        }
        words
            .into_iter()
            .take(layouts.len())
            .zip(layouts)
            .map(|(values, layout)| {
                if values.len() != layout.len() {
                    return Err(TensorError::Readback);
                }
                let values: Vec<_> = values
                    .into_iter()
                    .map(|bits| f32::from_bits(u32::from_le(bits)))
                    .collect();
                if !values.iter().all(|value| value.is_finite()) {
                    return Err(TensorError::NonFinite);
                }
                Ok(values)
            })
            .collect()
    }

    #[cfg(not(target_arch = "wasm32"))]
    pub fn read(self) -> Result<Vec<Vec<f32>>, TensorError> {
        Self::decode(self.batch.read()?, &self.layouts, &self.guard_words)
    }

    #[cfg(target_arch = "wasm32")]
    pub async fn read_async(self) -> Result<Vec<Vec<f32>>, TensorError> {
        Self::decode(
            self.batch.read_async().await?,
            &self.layouts,
            &self.guard_words,
        )
    }
}

pub struct TensorReadback {
    staging: runtime::StagingChunk,
    layout: NdLayout,
    guard_words: usize,
    context: WgpuContext,
}

impl TensorReadback {
    pub fn layout(&self) -> &NdLayout {
        &self.layout
    }
    fn decode(bytes: &[u8], len: usize, guard_words: usize) -> Result<Vec<f32>, TensorError> {
        if guard_words == 0
            || len.checked_add(guard_words).and_then(|n| n.checked_mul(4)) != Some(bytes.len())
        {
            return Err(TensorError::Readback);
        }
        let (values, guards) = bytes.split_at(len * 4);
        if guards.iter().any(|&byte| byte != 0) {
            return Err(TensorError::NonFinite);
        }
        #[allow(clippy::chunks_exact_to_as_chunks)]
        let values: Vec<f32> = values
            .chunks_exact(4)
            .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
            .collect();
        if !values.iter().all(|v| v.is_finite()) {
            return Err(TensorError::NonFinite);
        }
        Ok(values)
    }
    #[cfg(not(target_arch = "wasm32"))]
    pub fn read(self) -> Result<Vec<f32>, TensorError> {
        self.read_inspecting_guards(|_| {})
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn read_inspecting_guards(
        mut self,
        inspect: impl FnOnce(&[u8]),
    ) -> Result<Vec<f32>, TensorError> {
        let bytes = self.staging.read(&self.context, "tensor.snapshot")?;
        let result = Self::decode(&bytes, self.layout.len(), self.guard_words);
        if let Some(guards) = bytes.get(self.layout.len() * 4..) {
            inspect(guards);
        }
        #[cfg(test)]
        if matches!(result, Err(TensorError::NonFinite)) {
            use std::io::Write;
            let (guard, value) = readback_tests::failure_indices(&bytes, self.layout.len());
            let _ = writeln!(
                std::io::stderr().lock(),
                "{} snapshot: first_nonzero_guard={guard:?}, first_nonfinite_value={value:?}",
                std::thread::current().name().unwrap_or("unnamed test")
            );
        }
        result
    }
    #[cfg(target_arch = "wasm32")]
    pub async fn read_async(self) -> Result<Vec<f32>, TensorError> {
        let bytes = self
            .staging
            .read_async(self.context, "tensor.snapshot")
            .await?;
        Self::decode(&bytes, self.layout.len(), self.guard_words)
    }
}

#[cfg(test)]
mod readback_tests;
#[cfg(test)]
mod tests;
#[cfg(all(test, not(target_arch = "wasm32")))]
mod update_guards;
