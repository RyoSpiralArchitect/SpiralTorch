//! Resident headwise softmax mixtures with component and router pullbacks.
use super::*;
use st_kernel_contracts::mixture::{HeadwiseMixtureSpec, MixtureError, QuerywiseMixtureSpec};

mod querywise;
pub use querywise::{ResidentQuerywiseMixture, ResidentQuerywiseMixtureVjp};

#[derive(Clone, Copy, Debug)]
enum MixturePlan {
    Grouped(HeadwiseMixtureSpec),
    Projection(QuerywiseMixtureSpec),
}

impl MixturePlan {
    fn grouped(self) -> HeadwiseMixtureSpec {
        match self {
            Self::Grouped(spec) => spec,
            Self::Projection(spec) => spec.grouped_spec(),
        }
    }

    fn projection_axes(self) -> [u32; 2] {
        match self {
            Self::Grouped(_) => [0, 0],
            Self::Projection(spec) => {
                let [_, heads, queries, _, _] = spec.shape();
                [heads as u32, queries as u32]
            }
        }
    }
}

#[derive(Clone, Debug)]
pub struct ResidentHeadwiseMixture {
    plan: MixturePlan,
    input: ResidentTensor,
    weights: ResidentTensor,
    output: ResidentTensor,
}

#[derive(Clone, Debug)]
pub struct ResidentHeadwiseMixtureVjp {
    components: ResidentTensor,
    logits: ResidentTensor,
}
impl ResidentHeadwiseMixtureVjp {
    pub fn components(&self) -> &ResidentTensor {
        &self.components
    }
    pub fn logits(&self) -> &ResidentTensor {
        &self.logits
    }
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct Params {
    batch: u32,
    heads: u32,
    positions: u32,
    components: u32,
    groups_x: u32,
    groups: u32,
    projection_heads: u32,
    projection_queries: u32,
}

#[derive(Debug)]
pub(super) struct MixtureKernels {
    forward_layout: wgpu::BindGroupLayout,
    backward_layout: wgpu::BindGroupLayout,
    weights: wgpu::ComputePipeline,
    forward: wgpu::ComputePipeline,
    components: wgpu::ComputePipeline,
    logits: wgpu::ComputePipeline,
}

fn source(template: &str) -> String {
    template
        .replace("COMMON", include_str!("shaders/mixture_common.wgsl"))
        .replace("VISIT_GUARD", visit_guard::WGSL)
        .replace("ROUNDED_ADD", include_str!("../shaders/rounded_add.wgsl"))
        .replace("EXACT_ROUTER", include_str!("shaders/mixture_exact.wgsl"))
        .replace("INVALID_TENSOR_FLAG", &format!("{INVALID_TENSOR_FLAG}u"))
}

impl MixtureKernels {
    fn new(gpu: &wgpu::Device) -> Self {
        let layout = |count: u32, writable: u32| {
            gpu.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("mixture.bindings"),
                entries: &(0..=count)
                    .map(|binding| wgpu::BindGroupLayoutEntry {
                        binding,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Buffer {
                            ty: if binding == count {
                                wgpu::BufferBindingType::Uniform
                            } else {
                                wgpu::BufferBindingType::Storage {
                                    read_only: binding < writable,
                                }
                            },
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    })
                    .collect::<Vec<_>>(),
            })
        };
        let forward_layout = layout(5, 2);
        let backward_layout = layout(6, 3);
        let module = |template| {
            gpu.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("mixture.shader"),
                source: wgpu::ShaderSource::Wgsl(source(template).into()),
            })
        };
        let f = module(include_str!("shaders/mixture.wgsl"));
        let b = module(include_str!("shaders/mixture_backward.wgsl"));
        let pipeline = |layout: &wgpu::BindGroupLayout, module: &wgpu::ShaderModule, entry| {
            let layout = gpu.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("mixture.pipeline"),
                bind_group_layouts: &[layout],
                push_constant_ranges: &[],
            });
            gpu.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(entry),
                layout: Some(&layout),
                module,
                entry_point: entry,
                compilation_options: Default::default(),
            })
        };
        Self {
            weights: pipeline(&forward_layout, &f, "weights"),
            forward: pipeline(&forward_layout, &f, "forward"),
            components: pipeline(&backward_layout, &b, "components"),
            logits: pipeline(&backward_layout, &b, "logits"),
            forward_layout,
            backward_layout,
        }
    }
}

fn preflight(spec: HeadwiseMixtureSpec, limits: &wgpu::Limits) -> Result<(), TensorError> {
    if limits.max_storage_buffers_per_shader_stage < 6
        || limits.max_bindings_per_bind_group < 7
        || limits.max_uniform_buffers_per_shader_stage < 1
        || limits.max_uniform_buffer_binding_size < std::mem::size_of::<Params>() as u32
    {
        return Err(TensorError::Limit("mixture bindings"));
    }
    for len in [spec.len(), spec.output_len(), spec.router_len()] {
        storage_limit(len, limits)?;
        grid(len, limits)?;
    }
    Ok(())
}

// The router dispatch owns one invocation per head, not per logit. Use
// its actual work count for both the receipt and the dispatch geometry.
fn pending_output(
    device: &TensorDevice,
    shape: &[usize],
    work: usize,
) -> Result<(ResidentTensor, [u32; 3]), TensorError> {
    let gpu = device.runtime().context().device();
    let grid = grid(work, &gpu.limits())?;
    let flags = Shared::new(runtime::upload_slice(
        gpu,
        "mixture.guard",
        &visit_guard::pending_words(work, grid[2]),
        wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
    )?);
    let output = device.allocate_output_with_guard(&NdLayout::contiguous(shape)?, Some(flags))?;
    Ok((output, grid))
}

fn issue(pass: &mut wgpu::ComputePass<'_>, [x, y, _]: [u32; 3]) {
    pass.dispatch_workgroups(x, y, 1);
}

fn dispatch(
    device: &TensorDevice,
    encoder: &mut wgpu::CommandEncoder,
    (layout, pipeline): (&wgpu::BindGroupLayout, &wgpu::ComputePipeline),
    buffers: &[&wgpu::Buffer],
    plan: MixturePlan,
    (target, grid): (&ResidentTensor, [u32; 3]),
    dispatch_work: impl FnOnce(&mut wgpu::ComputePass<'_>, [u32; 3]),
) -> Result<(), TensorError> {
    let gpu = device.runtime().context().device();
    let [x, _, groups] = grid;
    let [batch, heads, positions, components] = plan.grouped().shape();
    let [projection_heads, projection_queries] = plan.projection_axes();
    let p = Params {
        batch: batch as u32,
        heads: heads as u32,
        positions: positions as u32,
        components: components as u32,
        groups_x: x,
        groups,
        projection_heads,
        projection_queries,
    };
    let uniform = runtime::upload_slice(gpu, "mixture.params", &[p], wgpu::BufferUsages::UNIFORM)?;
    let mut entries: Vec<_> = buffers
        .iter()
        .enumerate()
        .map(|(i, b)| wgpu::BindGroupEntry {
            binding: i as u32,
            resource: b.as_entire_binding(),
        })
        .collect();
    entries.push(wgpu::BindGroupEntry {
        binding: buffers.len() as u32,
        resource: target.flags().as_entire_binding(),
    });
    entries.push(wgpu::BindGroupEntry {
        binding: buffers.len() as u32 + 1,
        resource: uniform.as_entire_binding(),
    });
    let binding = gpu.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("mixture.bind"),
        layout,
        entries: &entries,
    });
    let mut pass = encoder.begin_compute_pass(&Default::default());
    pass.set_pipeline(pipeline);
    pass.set_bind_group(0, &binding, &[]);
    dispatch_work(&mut pass, grid);
    Ok(())
}

impl ResidentTensor {
    /// Mix [B,H,P,K] with softmax router logits [H,K], yielding [B,H,P].
    /// All K components participate; a failed zero-weight component still
    /// invalidates the whole operation. K is portable and bounded to 2..=8.
    pub fn headwise_mixture(&self, logits: &Self) -> Result<ResidentHeadwiseMixture, TensorError> {
        let shape = <[usize; 4]>::try_from(self.layout.shape()).map_err(|_| MixtureError::Shape)?;
        let spec = HeadwiseMixtureSpec::new(shape)?;
        if logits.layout.shape() != [shape[1], shape[3]] {
            return Err(MixtureError::Length.into());
        }
        self.mixture_with_dispatch(logits, MixturePlan::Grouped(spec), issue)
    }

    // Each public entry checks its own axes. Packing in logical order lets
    // [B,H,Q,S,K] use [1,B*H*Q,S,K] without submitting an intermediate view.
    fn mixture_with_dispatch(
        &self,
        logits: &Self,
        plan: MixturePlan,
        mut dispatch_work: impl FnMut(&mut wgpu::ComputePass<'_>, [u32; 3]),
    ) -> Result<ResidentHeadwiseMixture, TensorError> {
        let spec = plan.grouped();
        spec.validate_lengths(self.layout.len(), logits.layout.len())?;
        let [batch, heads, positions, components] = spec.shape();
        let device = &self.device;
        let context = device.runtime().context();
        logits.require_context(context)?;
        preflight(spec, &context.device().limits())?;
        let mut encoder = context.device().create_command_encoder(&Default::default());
        let input = self.contiguous_into(&mut encoder)?;
        let packed_logits = logits.contiguous_into(&mut encoder)?;
        let (output, output_grid) =
            pending_output(device, &[batch, heads, positions], spec.output_len())?;
        let (weights, weights_grid) = pending_output(device, &[heads, components], heads)?;
        let kernels = device
            .0
            .mixture
            .get_or_init(|| MixtureKernels::new(context.device()));
        let buffers = [
            input.values(),
            packed_logits.values(),
            weights.values(),
            output.values(),
        ];
        dispatch(
            device,
            &mut encoder,
            (&kernels.forward_layout, &kernels.weights),
            &buffers,
            plan,
            (&weights, weights_grid),
            &mut dispatch_work,
        )?;
        dispatch(
            device,
            &mut encoder,
            (&kernels.forward_layout, &kernels.forward),
            &buffers,
            plan,
            (&output, output_grid),
            dispatch_work,
        )?;
        // Neither pass reads a validity flag. Join both independent receipts
        // and the original and packed operands before exposing any tape value.
        let family = device.guard_together_into(
            &mut encoder,
            &[&output, &weights, &input, &packed_logits, self, logits],
        )?;
        context.queue().submit(Some(encoder.finish()));
        Ok(ResidentHeadwiseMixture {
            plan,
            input: family[2].clone(),
            weights: family[1].clone(),
            output: family[0].clone(),
        })
    }
}

impl ResidentHeadwiseMixture {
    pub fn output(&self) -> &ResidentTensor {
        &self.output
    }
    pub fn weights(&self) -> &ResidentTensor {
        &self.weights
    }
    pub fn backward(
        &self,
        seed: &ResidentTensor,
    ) -> Result<ResidentHeadwiseMixtureVjp, TensorError> {
        if seed.layout.shape() != self.output.layout.shape() {
            return Err(MixtureError::Length.into());
        }
        self.backward_with_dispatch(seed, issue)
    }

    fn backward_with_dispatch(
        &self,
        seed: &ResidentTensor,
        mut dispatch_work: impl FnMut(&mut wgpu::ComputePass<'_>, [u32; 3]),
    ) -> Result<ResidentHeadwiseMixtureVjp, TensorError> {
        let spec = self.plan.grouped();
        if seed.layout.len() != spec.output_len() {
            return Err(MixtureError::Length.into());
        }
        let device = &self.output.device;
        let context = device.runtime().context();
        seed.require_context(context)?;
        preflight(spec, &context.device().limits())?;
        let mut encoder = context.device().create_command_encoder(&Default::default());
        let packed_seed = seed.contiguous_into(&mut encoder)?;
        let (components, component_grid) = pending_output(device, &spec.shape(), spec.len())?;
        let [_, heads, _, count] = spec.shape();
        let (logits, logits_grid) = pending_output(device, &[heads, count], heads)?;
        let kernels = device
            .0
            .mixture
            .get()
            .expect("forward compiled mixture kernels");
        let buffers = [
            self.input.values(),
            self.weights.values(),
            packed_seed.values(),
            components.values(),
            logits.values(),
        ];
        dispatch(
            device,
            &mut encoder,
            (&kernels.backward_layout, &kernels.components),
            &buffers,
            self.plan,
            (&components, component_grid),
            &mut dispatch_work,
        )?;
        dispatch(
            device,
            &mut encoder,
            (&kernels.backward_layout, &kernels.logits),
            &buffers,
            self.plan,
            (&logits, logits_grid),
            dispatch_work,
        )?;
        let family = device.guard_together_into(
            &mut encoder,
            &[&components, &logits, &packed_seed, seed, &self.output],
        )?;
        context.queue().submit(Some(encoder.finish()));
        Ok(ResidentHeadwiseMixtureVjp {
            components: family[0].clone(),
            logits: family[1].clone(),
        })
    }
}

#[cfg(all(test, not(target_arch = "wasm32")))]
mod tests;
