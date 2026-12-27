//! First-order attention pullbacks with immutable, resident gradient ownership.

use super::*;
use std::sync::OnceLock;

/// Logical input gradients, without implicit averaging or broadcast reduction.
/// All fields share an immutable allocation and one whole-operation guard.
/// Bias gradients are absent exactly when the corresponding input was absent.
#[derive(Clone)]
pub struct ResidentAttentionGradients {
    pub query: ResidentTensor,
    pub key: ResidentTensor,
    pub value: ResidentTensor,
    pub z_bias: Option<ResidentTensor>,
    pub pair_bias: Option<ResidentTensor>,
}

/// Cotangent for a fused self-attention projection. The three blocks within
/// each token are Q, K, V, each flattened in head-major order.
#[derive(Clone)]
pub struct ResidentAttentionQkvGradients {
    pub qkv: ResidentTensor,
    pub z_bias: Option<ResidentTensor>,
    pub pair_bias: Option<ResidentTensor>,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct VjpParams {
    contexts: u32,
    queries: u32,
    keys: u32,
    head_dim: u32,
    scale: f32,
    flags: u32,
    query_offset: u32,
    heads: u32,
    groups_x: u32,
    row_base: u32,
    stats_offset: u32,
    query_offset_out: u32,
    key_offset_out: u32,
    value_offset_out: u32,
    z_offset_out: u32,
    pair_offset_out: u32,
    query: View,
    key: View,
    value: View,
    z_bias: View,
    pair_bias: View,
    upstream: View,
}

const VJP_WORKGROUP_BYTES: u32 = 2560;
const PROJECTION_ORDER: u32 = 1 << 4;

#[derive(Clone, Copy)]
struct PhaseGroups {
    stages: &'static [&'static [usize]],
    stripes: u32,
}

const ONE_BUFFER: PhaseGroups = PhaseGroups {
    stages: &[&[0, 1, 2]],
    stripes: 1,
};
const PER_PHASE: PhaseGroups = PhaseGroups {
    stages: &[&[0], &[1], &[2]],
    stripes: 1,
};
const STRIPED: PhaseGroups = PhaseGroups {
    stripes: 8,
    ..PER_PHASE
};

struct Command {
    indices: &'static [usize],
    row_base: u32,
    grids: [[u32; 2]; 3],
}

impl PhaseGroups {
    fn commands(self, grids: [[u32; 2]; 3]) -> impl Iterator<Item = Command> {
        self.stages.iter().flat_map(move |&indices| {
            let stage = indices[0];
            let [x, y] = grids[stage];
            // For a padded 2-D rectangle, cut only between scan lines. The
            // sole partial line stays at the end of the last command.
            let units = if y == 1 { x } else { y };
            let step = units.div_ceil(self.stripes);
            (0..units).step_by(step as usize).map(move |start| {
                let mut grids = grids;
                let count = step.min(units - start);
                let row_base = if y == 1 {
                    grids[stage] = [count, 1];
                    start
                } else {
                    grids[stage] = [x, count];
                    start * x
                };
                Command {
                    indices,
                    row_base,
                    grids,
                }
            })
        })
    }
}

// One command per phase still left a partially executed query grid on
// virtual Metal. Bound the number of ordered buffers and split independent
// rows only. The reductions within a row and the single queue submit stay intact.
fn command_phases(backend: wgpu::Backend, spec: AttentionSpec) -> PhaseGroups {
    let pairs = spec
        .contexts()
        .saturating_mul(spec.queries())
        .saturating_mul(spec.keys());
    if backend == wgpu::Backend::Metal && pairs > 2048 {
        PhaseGroups {
            stripes: pairs.div_ceil(2048).min(STRIPED.stripes as usize) as u32,
            ..PER_PHASE
        }
    } else {
        ONE_BUFFER
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum VjpWorkgroup {
    Full,
    Narrow,
}

impl VjpWorkgroup {
    fn for_spec(spec: AttentionSpec) -> Self {
        // Only the tiled forward uses an eight-lane score tree. The shifted
        // value dot must also fit: widths 9..=32 still need the full group.
        if key_tile(spec) == 8 && spec.head_dim() <= 8 {
            Self::Narrow
        } else {
            Self::Full
        }
    }

    fn source(self) -> String {
        let lanes = match self {
            Self::Full => "64u",
            Self::Narrow => "8u",
        };
        compose_shader(include_str!("../shaders/attention_backward.wgsl"))
            .replace("VJP_PHYSICAL_LANES", lanes)
    }
}

#[cfg(all(test, not(target_arch = "wasm32")))]
fn shader_source() -> String {
    VjpWorkgroup::Full.source()
}

#[derive(Debug, Default)]
pub(crate) struct AttentionVjpKernels {
    full: OnceLock<VjpProgram>,
    narrow: OnceLock<VjpProgram>,
}

impl AttentionVjpKernels {
    fn slot(&self, group: VjpWorkgroup) -> &OnceLock<VjpProgram> {
        match group {
            VjpWorkgroup::Full => &self.full,
            VjpWorkgroup::Narrow => &self.narrow,
        }
    }

    fn program(&self, gpu: &wgpu::Device, spec: AttentionSpec) -> &VjpProgram {
        let group = VjpWorkgroup::for_spec(spec);
        self.slot(group)
            .get_or_init(|| VjpProgram::from_source(gpu, group.source()))
    }
}

#[derive(Debug)]
struct VjpProgram {
    layout: wgpu::BindGroupLayout,
    pipelines: [wgpu::ComputePipeline; 3],
}

impl VjpProgram {
    fn from_source(gpu: &wgpu::Device, source: String) -> Self {
        let layout = gpu.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("attention.vjp.bindings"),
            entries: &(0..9)
                .map(|binding| wgpu::BindGroupLayoutEntry {
                    binding,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: if binding == 8 {
                            wgpu::BufferBindingType::Uniform
                        } else {
                            wgpu::BufferBindingType::Storage {
                                read_only: binding < 6,
                            }
                        },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                })
                .collect::<Vec<_>>(),
        });
        let pipeline_layout = gpu.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("attention.vjp.layout"),
            bind_group_layouts: &[&layout],
            push_constant_ranges: &[],
        });
        let module = gpu.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("attention.vjp.shader"),
            source: wgpu::ShaderSource::Wgsl(source.into()),
        });
        let pipelines = ["statistics", "query_pullback", "key_value_pullback"].map(|entry_point| {
            gpu.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(entry_point),
                layout: Some(&pipeline_layout),
                module: &module,
                entry_point,
                compilation_options: Default::default(),
            })
        });
        Self { layout, pipelines }
    }
}

struct PackedLayout {
    offsets: [usize; 5],
    lengths: [usize; 5],
    total: usize,
    query_grid: [u32; 2],
    key_grid: [u32; 2],
}

// Both orders use the same allocation, bias offsets, validity and arithmetic.
// Only the statistics and the three projection gradients exchange places.
struct WriteLayout {
    stats: usize,
    qkv: [usize; 3],
    flags: u32,
}

impl PackedLayout {
    fn projection(&self, spec: AttentionSpec) -> Result<([usize; 3], WriteLayout), TensorError> {
        if spec.queries() != spec.keys() {
            return Err(st_kernel_contracts::attention::AttentionError::Shape.into());
        }
        let [batch, sequence, width] = spec.merged_output_shape()?;
        let fused = width
            .checked_mul(3)
            .filter(|&n| u32::try_from(n).is_ok())
            .ok_or(TensorError::Limit("attention QKV width"))?;
        // The checked allocation includes all three equal-length blocks.
        let stats = self.lengths[0] * 3;
        Ok((
            [batch, sequence, fused],
            WriteLayout {
                stats,
                qkv: [0, width, 2 * width],
                flags: PROJECTION_ORDER,
            },
        ))
    }
}

trait VjpOutput: Sized {
    fn views(
        spec: AttentionSpec,
        packed: &PackedLayout,
        output: &ResidentTensor,
        z_bias: Option<ResidentTensor>,
        pair_bias: Option<ResidentTensor>,
    ) -> Result<(Self, WriteLayout), TensorError>;
}

impl VjpOutput for ResidentAttentionGradients {
    fn views(
        spec: AttentionSpec,
        packed: &PackedLayout,
        output: &ResidentTensor,
        z_bias: Option<ResidentTensor>,
        pair_bias: Option<ResidentTensor>,
    ) -> Result<(Self, WriteLayout), TensorError> {
        let [q, k, v, ..] = packed.offsets;
        Ok((
            Self {
                query: packed.view(output, 0, &spec.query_shape())?,
                key: packed.view(output, 1, &spec.key_shape())?,
                value: packed.view(output, 2, &spec.key_shape())?,
                z_bias,
                pair_bias,
            },
            WriteLayout {
                stats: 0,
                qkv: [q, k, v],
                flags: 0,
            },
        ))
    }
}

impl VjpOutput for ResidentAttentionQkvGradients {
    fn views(
        spec: AttentionSpec,
        packed: &PackedLayout,
        output: &ResidentTensor,
        z_bias: Option<ResidentTensor>,
        pair_bias: Option<ResidentTensor>,
    ) -> Result<(Self, WriteLayout), TensorError> {
        let (shape, writes) = packed.projection(spec)?;
        let qkv = output.narrow(0, 0, writes.stats)?.reshape(&shape)?;
        Ok((
            Self {
                qkv,
                z_bias,
                pair_bias,
            },
            writes,
        ))
    }
}

impl PackedLayout {
    // Both grids use the device limit as their pitch whenever y > 1.
    // In a one-line grid the pitch is immaterial.
    fn groups_x(&self) -> u32 {
        self.query_grid[0].max(self.key_grid[0])
    }

    fn view(
        &self,
        output: &ResidentTensor,
        index: usize,
        shape: &[usize],
    ) -> Result<ResidentTensor, TensorError> {
        output
            .narrow(0, self.offsets[index], self.lengths[index])?
            .reshape(shape)
    }

    fn new(
        spec: AttentionSpec,
        z_bias: bool,
        pair_bias: bool,
        limits: &wgpu::Limits,
    ) -> Result<Self, TensorError> {
        let query_grid = preflight(spec, limits)?;
        if limits.max_bindings_per_bind_group < 9
            || limits.max_storage_buffers_per_shader_stage < 8
            || limits.max_uniform_buffer_binding_size < std::mem::size_of::<VjpParams>() as u32
            || limits.max_compute_workgroup_storage_size < VJP_WORKGROUP_BYTES
        {
            return Err(TensorError::Limit("attention VJP pipeline"));
        }
        let rows = spec.contexts() * spec.queries();
        let key_rows = spec.contexts() * spec.keys();
        let lengths = [
            rows * spec.head_dim(),
            key_rows * spec.head_dim(),
            key_rows * spec.head_dim(),
            if z_bias { key_rows } else { 0 },
            if pair_bias { rows * spec.keys() } else { 0 },
        ];
        let mut total = rows
            .checked_mul(14)
            .ok_or(TensorError::Limit("attention VJP allocation"))?;
        let mut offsets = [0; 5];
        for (offset, length) in offsets.iter_mut().zip(lengths) {
            *offset = total;
            total = total
                .checked_add(length)
                .ok_or(TensorError::Limit("attention VJP allocation"))?;
        }
        storage_limit(total, limits)?;
        let key_grid = normalization::groups(key_rows, limits)?;
        Ok(Self {
            offsets,
            lengths,
            total,
            query_grid,
            key_grid,
        })
    }
}

/// Validate the complete gradient allocation and dispatch before creating GPU
/// resources. Scratch is fourteen words per query, not a quadratic probability tape.
pub fn validate_vjp_limits(
    spec: AttentionSpec,
    z_bias: bool,
    pair_bias: bool,
    limits: &wgpu::Limits,
) -> Result<(), TensorError> {
    PackedLayout::new(spec, z_bias, pair_bias, limits).map(|_| ())
}

impl ResidentTensor {
    /// VJP of `scaled_dot_attention`, with upstream shape `[B,H,Q,D]`.
    /// Q/K/V, upstream and optional biases may be strided or broadcast views.
    /// Gradients have the logical input shapes; reducing a broadcast back to its
    /// source remains explicit. Causal future pairs have zero gradient.
    ///
    /// Three logical GPU phases share one queue submission. Metal can encode
    /// independent row ranges separately. There is no host readback, CPU
    /// fallback, float atomics or retained probability
    /// matrix. Extended-exponent accumulation avoids avoidable f32 intermediate
    /// overflow; it is not IEEE f64 or a claim of bitwise oracle equivalence.
    /// Returned immutable views survive subsequent forwards/pullbacks. A failed
    /// inherited input or unrepresentable requested gradient invalidates all
    /// outputs together, including empty outputs, on snapshot or consumption.
    #[allow(clippy::too_many_arguments)]
    pub fn scaled_dot_attention_vjp(
        &self,
        keys: &Self,
        values: &Self,
        upstream: &Self,
        scale: f32,
        mask: AttentionMask,
        z_bias: Option<&Self>,
        pair_bias: Option<&Self>,
    ) -> Result<ResidentAttentionGradients, TensorError> {
        self.vjp_with_dispatch(
            keys,
            values,
            upstream,
            scale,
            mask,
            z_bias,
            pair_bias,
            command_phases,
            |_, pass, grid, _| coverage::issue(pass, grid),
        )
    }

    /// Self-attention VJP written directly as a contiguous, offset-zero
    /// `[batch, sequence, 3 * heads * head_dim]` projection cotangent.
    /// The inputs and optional bias gradients have the same layout contract as
    /// [Self::scaled_dot_attention_vjp], except Q and K lengths must agree.
    /// The returned views share one guard, including for a failed upstream.
    #[allow(clippy::too_many_arguments)]
    pub fn scaled_dot_attention_qkv_vjp(
        &self,
        keys: &Self,
        values: &Self,
        upstream: &Self,
        scale: f32,
        mask: AttentionMask,
        z_bias: Option<&Self>,
        pair_bias: Option<&Self>,
    ) -> Result<ResidentAttentionQkvGradients, TensorError> {
        if self.layout.shape() != keys.layout.shape() {
            return Err(st_kernel_contracts::attention::AttentionError::Shape.into());
        }
        self.vjp_with_dispatch(
            keys,
            values,
            upstream,
            scale,
            mask,
            z_bias,
            pair_bias,
            command_phases,
            |_, pass, grid, _| coverage::issue(pass, grid),
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn vjp_with_dispatch<G: VjpOutput>(
        &self,
        keys: &Self,
        values: &Self,
        upstream: &Self,
        scale: f32,
        mask: AttentionMask,
        z_bias: Option<&Self>,
        pair_bias: Option<&Self>,
        schedule: impl FnOnce(wgpu::Backend, AttentionSpec) -> PhaseGroups,
        mut dispatch: impl FnMut(usize, &mut wgpu::ComputePass<'_>, [u32; 2], u32),
    ) -> Result<G, TensorError> {
        let spec = AttentionSpec::new(
            self.layout.shape(),
            keys.layout.shape(),
            values.layout.shape(),
            scale,
            mask,
        )?;
        spec.validate_bias_shapes(
            z_bias.map(|v| v.layout.shape()),
            pair_bias.map(|v| v.layout.shape()),
        )?;
        if upstream.layout.shape() != spec.query_shape() {
            return Err(TensorError::Attention(
                st_kernel_contracts::attention::AttentionError::Shape,
            ));
        }
        let context = self.device.runtime().context();
        let gpu = context.device();
        let limits = gpu.limits();
        let packed = PackedLayout::new(spec, z_bias.is_some(), pair_bias.is_some(), &limits)?;
        let inputs = [
            Some(self),
            Some(keys),
            Some(values),
            z_bias,
            pair_bias,
            Some(upstream),
        ];
        let mut views = [View::default(); 6];
        for (input, view) in inputs.iter().zip(&mut views) {
            let Some(input) = input else { continue };
            input.require_context(context)?;
            *view = view_descriptor(&input.layout, (input.values().size() / 4) as usize, &limits)?;
        }
        // Statistics and Q own query rows. K/V still own key rows when Q is empty.
        let queries = spec.contexts() * spec.queries();
        let rows = [queries, queries, spec.contexts() * spec.keys()];
        let grids = [packed.query_grid, packed.query_grid, packed.key_grid];
        let mut encoder = gpu.create_command_encoder(&Default::default());
        let (output, coverage) = coverage::guarded_output(
            &self.device,
            &mut encoder,
            &NdLayout::contiguous(&[packed.total])?,
            &inputs,
            &rows,
        )?;
        let (gradients, writes) = G::views(
            spec,
            &packed,
            &output,
            z_bias
                .map(|_| packed.view(&output, 3, &spec.z_bias_shape()))
                .transpose()?,
            pair_bias
                .map(|_| packed.view(&output, 4, &spec.pair_bias_shape()))
                .transpose()?,
        )?;
        let (causal, query_offset) = match mask {
            AttentionMask::None => (0, 0),
            AttentionMask::Causal { query_offset } => (4, query_offset as u32),
        };
        let params = VjpParams {
            contexts: spec.contexts() as u32,
            queries: spec.queries() as u32,
            keys: spec.keys() as u32,
            head_dim: spec.head_dim() as u32,
            scale,
            flags: u32::from(z_bias.is_some())
                | (u32::from(pair_bias.is_some()) << 1)
                | causal
                | (u32::from(key_tile(spec) == 8) << 3)
                | writes.flags,
            query_offset,
            heads: spec.query_shape()[1] as u32,
            groups_x: packed.groups_x(),
            row_base: 0,
            stats_offset: writes.stats as u32,
            query_offset_out: writes.qkv[0] as u32,
            key_offset_out: writes.qkv[1] as u32,
            value_offset_out: writes.qkv[2] as u32,
            z_offset_out: packed.offsets[3] as u32,
            pair_offset_out: packed.offsets[4] as u32,
            query: views[0],
            key: views[1],
            value: views[2],
            z_bias: views[3],
            pair_bias: views[4],
            upstream: views[5],
        };
        let kernels = self
            .device
            .0
            .attention_vjp
            .get_or_init(AttentionVjpKernels::default)
            .program(gpu, spec);
        let dummy = runtime::empty_buffer::<f32>(
            gpu,
            "attention.vjp.no_bias",
            1,
            wgpu::BufferUsages::STORAGE,
        )?;
        let phases = schedule(self.device.runtime().adapter_info().backend, spec);
        let mut prefix = Vec::new();
        for (chunk, command) in phases.commands(grids).enumerate() {
            if chunk != 0 {
                prefix.push(encoder.finish());
                encoder = gpu.create_command_encoder(&Default::default());
            }
            let uniform = runtime::upload_slice(
                gpu,
                "attention.vjp.params",
                &[VjpParams {
                    row_base: command.row_base,
                    ..params
                }],
                wgpu::BufferUsages::UNIFORM,
            )?;
            let buffers = [
                self.values(),
                keys.values(),
                values.values(),
                z_bias.map_or(&dummy, Self::values),
                pair_bias.map_or(&dummy, Self::values),
                upstream.values(),
                output.values(),
                &coverage.flags,
                &uniform,
            ];
            let binding = gpu.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("attention.vjp"),
                layout: &kernels.layout,
                entries: &buffers
                    .into_iter()
                    .enumerate()
                    .map(|(binding, buffer)| wgpu::BindGroupEntry {
                        binding: binding as u32,
                        resource: buffer.as_entire_binding(),
                    })
                    .collect::<Vec<_>>(),
            });
            for &index in command.indices {
                if rows[index] == 0 {
                    continue;
                }
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("attention.vjp"),
                    timestamp_writes: None,
                });
                pass.set_pipeline(&kernels.pipelines[index]);
                pass.set_bind_group(0, &binding, &[]);
                dispatch(index, &mut pass, command.grids[index], command.row_base);
            }
        }
        coverage.finish(&self.device, &mut encoder);
        #[cfg(all(test, not(target_arch = "wasm32")))]
        let submitted = prefix.len() + 1;
        context
            .queue()
            .submit(prefix.into_iter().chain([encoder.finish()]));
        #[cfg(all(test, not(target_arch = "wasm32")))]
        tests::record_submission(submitted);
        Ok(gradients)
    }
}

#[cfg(all(test, not(target_arch = "wasm32")))]
mod reduction;
#[cfg(all(test, not(target_arch = "wasm32")))]
mod tests;
