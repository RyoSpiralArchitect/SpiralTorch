//! Resident headwise softmax mixtures with component and router pullbacks.
use super::pass_coverage::PassCoverage;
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

// Each router invocation owns a whole K-vector. Keep its bits first even
// in the pullback, where the dense kernel runs before the router kernel.
fn guarded_outputs<'a>(
    device: &TensorDevice,
    encoder: &mut wgpu::CommandEncoder,
    inputs: impl Iterator<Item = &'a ResidentTensor> + Clone,
    [heads, count]: [usize; 2],
    dense_shape: &[usize],
) -> Result<(ResidentTensor, ResidentTensor, PassCoverage), TensorError> {
    let dense = NdLayout::contiguous(dense_shape)?;
    let router = NdLayout::contiguous(&[heads, count])?;
    let coverage = PassCoverage::new(device, encoder, inputs, &[heads, dense.len()])?;
    let dense = device.allocate_output_with_guard(&dense, Some(coverage.validity.clone()))?;
    let router = device.allocate_output_with_guard(&router, Some(coverage.validity.clone()))?;
    Ok((dense, router, coverage))
}

fn issue(pass: &mut wgpu::ComputePass<'_>, [x, y, _]: [u32; 3]) {
    pass.dispatch_workgroups(x, y, 1);
}

fn pair_params(plan: MixturePlan, first: [u32; 3], second: [u32; 3]) -> Params {
    // One uniform and binding suffice: any multi-row grid uses the device's
    // full width, and single-row grids never use the stride. Each entry
    // point still rejects lanes beyond its own logical domain.
    let [batch, heads, positions, components] = plan.grouped().shape();
    let [projection_heads, projection_queries] = plan.projection_axes();
    Params {
        batch: batch as u32,
        heads: heads as u32,
        positions: positions as u32,
        components: components as u32,
        groups_x: first[0].max(second[0]),
        groups: first[2].max(second[2]),
        projection_heads,
        projection_queries,
    }
}

fn dispatch_pair(
    device: &TensorDevice,
    encoder: &mut wgpu::CommandEncoder,
    layout: &wgpu::BindGroupLayout,
    buffers: &[&wgpu::Buffer],
    plan: MixturePlan,
    [(first, first_work), (second, second_work)]: [(&wgpu::ComputePipeline, usize); 2],
    mut dispatch_work: impl FnMut(&mut wgpu::ComputePass<'_>, [u32; 3]),
) -> Result<(), TensorError> {
    let gpu = device.runtime().context().device();
    let limits = gpu.limits();
    let first_grid = grid(first_work, &limits)?;
    let second_grid = grid(second_work, &limits)?;
    let p = pair_params(plan, first_grid, second_grid);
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
        resource: uniform.as_entire_binding(),
    });
    let binding = gpu.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("mixture.bind"),
        layout,
        entries: &entries,
    });
    for (pipeline, grid) in [(first, first_grid), (second, second_grid)] {
        let mut pass = encoder.begin_compute_pass(&Default::default());
        pass.set_pipeline(pipeline);
        pass.set_bind_group(0, &binding, &[]);
        dispatch_work(&mut pass, grid);
    }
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
        dispatch_work: impl FnMut(&mut wgpu::ComputePass<'_>, [u32; 3]),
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
        let (output, weights, coverage) = guarded_outputs(
            device,
            &mut encoder,
            [self, logits, &input, &packed_logits].into_iter(),
            [heads, components],
            &[batch, heads, positions],
        )?;
        let kernels = device
            .0
            .mixture
            .get_or_init(|| MixtureKernels::new(context.device()));
        let buffers = [
            input.values(),
            packed_logits.values(),
            weights.values(),
            output.values(),
            &coverage.flags,
        ];
        dispatch_pair(
            device,
            &mut encoder,
            &kernels.forward_layout,
            &buffers,
            plan,
            [
                (&kernels.weights, heads),
                (&kernels.forward, spec.output_len()),
            ],
            dispatch_work,
        )?;
        let input = ResidentTensor {
            validation: Some(coverage.validity.clone()),
            ..input
        };
        coverage.finish(device, &mut encoder);
        context.queue().submit(Some(encoder.finish()));
        Ok(ResidentHeadwiseMixture {
            plan,
            input,
            weights,
            output,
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
        dispatch_work: impl FnMut(&mut wgpu::ComputePass<'_>, [u32; 3]),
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
        let [_, heads, _, count] = spec.shape();
        let (components, logits, coverage) = guarded_outputs(
            device,
            &mut encoder,
            [seed, &packed_seed, &self.output].into_iter(),
            [heads, count],
            &spec.shape(),
        )?;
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
            &coverage.flags,
        ];
        dispatch_pair(
            device,
            &mut encoder,
            &kernels.backward_layout,
            &buffers,
            self.plan,
            [(&kernels.components, spec.len()), (&kernels.logits, heads)],
            dispatch_work,
        )?;
        coverage.finish(device, &mut encoder);
        context.queue().submit(Some(encoder.finish()));
        Ok(ResidentHeadwiseMixtureVjp { components, logits })
    }
}

#[cfg(all(test, not(target_arch = "wasm32")))]
mod tests;
