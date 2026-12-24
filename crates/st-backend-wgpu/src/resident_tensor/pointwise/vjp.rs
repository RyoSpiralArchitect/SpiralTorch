//! Checked reverse-mode pointwise contributions and deterministic unbroadcast.
//! Public plans recompute; serialized graphs may retain private Topos sensitivity.
//! No mutable tape escapes either route.
use super::*;
use crate::runtime::timestamps::PassTimestampCursor;
use st_kernel_contracts::pointwise::BroadcastAdjoint;

#[derive(Debug)]
struct Reduction {
    layout: NdLayout,
    direct: bool,
    source_offset: u64,
    partial_len: usize,
    first: wgpu::Buffer,
    first_grid: [u32; 2],
    second: Option<(wgpu::Buffer, [u32; 2])>,
}

#[derive(Debug)]
pub struct PointwiseVjpPlan {
    forward: PointwisePlan,
    layout: wgpu::BindGroupLayout,
    pipeline: wgpu::ComputePipeline,
    reduction_layout: wgpu::BindGroupLayout,
    reduction_pipeline: wgpu::ComputePipeline,
    reductions: Vec<Reduction>,
    contribution_len: usize,
    capture: Option<ForwardCapture>,
}

#[derive(Debug)]
struct ForwardCapture {
    layout: wgpu::BindGroupLayout,
    pipeline: wgpu::ComputePipeline,
}

/// Private to one execution: public run() calls never share mutable scratch.
/// All scratch elements that are read are overwritten by the preceding dispatch.
pub(crate) struct VjpWorkspace {
    contributions: wgpu::Buffer,
    contribution_binding: Option<wgpu::BindGroup>,
    reductions: Vec<ReductionWorkspace>,
    fixed_outputs: Option<VjpOutputBindings>,
    sensitivity: Option<wgpu::Buffer>,
}

enum ReductionWorkspace {
    Direct,
    Sum {
        partial: Option<Box<PartialReduction>>,
    },
}

struct PartialReduction {
    values: wgpu::Buffer,
    binding: wgpu::BindGroup,
}

/// Only terminal reductions are rebound; contribution and partial scratch stay
/// in the serial workspace, not in each owning graph-gradient version.
pub(crate) struct VjpOutputBindings(Vec<Option<wgpu::BindGroup>>);

fn groups_grid(groups: usize, limits: &wgpu::Limits) -> Result<[u32; 2], TensorError> {
    let groups = u32::try_from(groups.max(1)).map_err(|_| TensorError::Limit("VJP groups"))?;
    let x = groups.min(limits.max_compute_workgroups_per_dimension);
    if x == 0 || groups.div_ceil(x) > limits.max_compute_workgroups_per_dimension {
        return Err(TensorError::Limit("VJP grid"));
    }
    Ok([x, groups.div_ceil(x)])
}

fn buffer_layout(gpu: &wgpu::Device, count: usize, writable: &[usize]) -> wgpu::BindGroupLayout {
    let entries: Vec<_> = (0..count)
        .map(|binding| wgpu::BindGroupLayoutEntry {
            binding: binding as u32,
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
    gpu.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("pointwise.vjp.layout"),
        entries: &entries,
    })
}

fn pipeline(
    gpu: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    source: String,
) -> wgpu::ComputePipeline {
    let module = gpu.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("pointwise.vjp.shader"),
        source: wgpu::ShaderSource::Wgsl(source.into()),
    });
    let layout = gpu.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("pointwise.vjp.pipeline_layout"),
        bind_group_layouts: &[layout],
        push_constant_ranges: &[],
    });
    gpu.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("pointwise.vjp"),
        layout: Some(&layout),
        module: &module,
        entry_point: "main",
        compilation_options: Default::default(),
    })
}

fn reduction_source() -> String {
    substitute_ops(include_str!("../../shaders/pointwise_unbroadcast.wgsl").to_owned())
}

impl PointwiseVjpPlan {
    /// Preparation is opt-in: existing forward-only plans compile no VJP shader.
    pub fn new(forward: PointwisePlan) -> Result<Self, TensorError> {
        Self::prepare(forward, false)
    }

    /// Only the latest graph forward owns this private tape. Inputs/parameters
    /// are fixed until the graph invalidates that forward's opaque identity.
    pub(crate) fn for_graph(forward: PointwisePlan) -> Result<Self, TensorError> {
        let capture = !matches!(forward.program, Program::Chain(_));
        Self::prepare(forward, capture)
    }

    fn prepare(forward: PointwisePlan, capture: bool) -> Result<Self, TensorError> {
        let gpu = forward.device.runtime().context().device();
        let limits = gpu.limits();
        let count = forward.program.input_count();
        let bindings = count + 5 + usize::from(capture);
        if bindings > limits.max_storage_buffers_per_shader_stage as usize
            || bindings > limits.max_bindings_per_bind_group as usize
        {
            return Err(TensorError::Limit("VJP input bindings"));
        }
        let n = forward.layouts[0].len();
        let contribution_len = n
            .checked_mul(count)
            .ok_or(TensorError::Limit("VJP contributions"))?;
        storage_limit(contribution_len, &limits)?;
        let mut reductions = Vec::new();
        for (slot, input) in forward.layouts.iter().enumerate() {
            let map = BroadcastAdjoint::new(forward.layouts[0].shape(), input.shape())?;
            let elements = map.input_layout().len();
            let partials = map.reduction_len().div_ceil(256).max(1);
            let partial_len = elements
                .checked_mul(partials)
                .ok_or(TensorError::Limit("VJP partials"))?;
            storage_limit(partial_len, &limits)?;
            let direct = map.reduction_len() == 1;
            let first_grid = groups_grid(if direct { 0 } else { partial_len }, &limits)?;
            let rank = map.output_layout().rank();
            let mut meta = vec![
                first_grid[0],
                partial_len.max(1) as u32,
                0,
                (slot * n) as u32,
                elements as u32,
                map.reduction_len() as u32,
                partials as u32,
                rank as u32,
            ];
            let mut padded = vec![1usize; rank - input.rank()];
            padded.extend_from_slice(input.shape());
            for values in [
                &padded[..],
                map.reduction_shape(),
                map.output_layout().strides(),
            ] {
                meta.extend(values.iter().map(|&n| n as u32));
            }
            storage_limit(meta.len(), &limits)?;
            let first = runtime::upload_slice(
                gpu,
                "vjp.reduction.first",
                &meta,
                wgpu::BufferUsages::STORAGE,
            )?;
            let second = if partials > 1 {
                let grid = groups_grid(elements, &limits)?;
                meta[0] = grid[0];
                meta[1] = elements.max(1) as u32;
                meta[2] = 1;
                meta[3] = 0;
                Some((
                    runtime::upload_slice(
                        gpu,
                        "vjp.reduction.second",
                        &meta,
                        wgpu::BufferUsages::STORAGE,
                    )?,
                    grid,
                ))
            } else {
                None
            };
            reductions.push(Reduction {
                layout: map.input_layout().clone(),
                direct,
                source_offset: (slot * n) as u64 * 4,
                partial_len,
                first,
                first_grid,
                second,
            });
        }
        let layout = buffer_layout(gpu, bindings, &[count, count + 3]);
        let pipeline = pipeline(
            gpu,
            &layout,
            generated_source_for(
                &forward.program,
                if capture {
                    Evaluation::CapturedVjp
                } else {
                    Evaluation::RecomputedVjp
                },
            ),
        );
        let capture = capture.then(|| {
            let layout = buffer_layout(gpu, count + 5, &[count, count + 3, count + 4]);
            let pipeline = self::pipeline(
                gpu,
                &layout,
                generated_source_for(&forward.program, Evaluation::Capture),
            );
            ForwardCapture { layout, pipeline }
        });
        let reduction_layout = buffer_layout(gpu, 4, &[1, 3]);
        let reduction_pipeline = self::pipeline(gpu, &reduction_layout, reduction_source());
        Ok(Self {
            forward,
            layout,
            pipeline,
            reduction_layout,
            reduction_pipeline,
            reductions,
            contribution_len,
            capture,
        })
    }

    pub fn forward(&self) -> &PointwisePlan {
        &self.forward
    }

    pub fn run(
        &self,
        inputs: &[&ResidentTensor],
        cotangent: &ResidentTensor,
    ) -> Result<Vec<ResidentTensor>, TensorError> {
        if inputs.len() != self.forward.layouts.len() {
            return Err(PointwiseError::Operands.into());
        }
        let device = &self.forward.device;
        let context = device.runtime().context();
        for (input, layout) in inputs.iter().zip(&self.forward.layouts) {
            input.require_context(context)?;
            if input.layout() != layout {
                return Err(PointwiseError::LayoutMismatch.into());
            }
        }
        cotangent.require_context(context)?;
        if cotangent.layout().shape() != self.forward.layouts[0].shape() {
            return Err(PointwiseError::LayoutMismatch.into());
        }
        let gpu = context.device();
        let storage = wgpu::BufferUsages::STORAGE;
        let copy_storage = storage | wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST;
        let flags = runtime::empty_buffer::<u32>(gpu, "vjp.flags", 1, copy_storage)?;
        let inherited = runtime::empty_buffer::<u32>(
            gpu,
            "vjp.inherited",
            inputs.len() + 1,
            storage | wgpu::BufferUsages::COPY_DST,
        )?;
        let mut encoder = gpu.create_command_encoder(&Default::default());
        let cotangent = cotangent.contiguous_into(&mut encoder)?;
        for (i, input) in inputs.iter().copied().chain([&cotangent]).enumerate() {
            let input = input.single_guard_into(&mut encoder)?;
            encoder.copy_buffer_to_buffer(input.flags(), 0, &inherited, i as u64 * 4, 4);
        }
        let mut result = Vec::new();
        for reduction in &self.reductions {
            let values = runtime::empty_buffer::<f32>(
                gpu,
                "vjp.gradient",
                reduction.layout.len().max(1),
                copy_storage,
            )?;
            let result_flags =
                runtime::empty_buffer::<u32>(gpu, "vjp.gradient.flags", 1, copy_storage)?;
            result.push(ResidentTensor {
                storage: Shared::new(Storage {
                    residual: None,
                    values,
                    flags: Shared::new(result_flags),
                }),
                layout: reduction.layout.clone(),
                device: device.clone(),
                validation: None,
            });
        }
        self.encode_into(
            &mut encoder,
            &inputs.iter().map(|t| t.values()).collect::<Vec<_>>(),
            cotangent.values(),
            &result.iter().map(|t| t.values()).collect::<Vec<_>>(),
            &inherited,
            &flags,
        )?;
        // Every returned gradient inherits failures from every input and reduction,
        // including a later broadcast sum overflowing after another slot succeeded.
        for gradient in &result {
            encoder.copy_buffer_to_buffer(&flags, 0, gradient.flags(), 0, 4);
        }
        context.queue().submit(Some(encoder.finish()));
        Ok(result)
    }

    /// Same VJP/reductions as run(), recorded into a private graph workspace.
    /// Callers validate device/layout and clear flags before encoding a step.
    pub(crate) fn encode_into(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        inputs: &[&wgpu::Buffer],
        cotangent: &wgpu::Buffer,
        gradients: &[&wgpu::Buffer],
        inherited: &wgpu::Buffer,
        flags: &wgpu::Buffer,
    ) -> Result<(), TensorError> {
        let workspace =
            self.prepare_into(Some((inputs, cotangent)), Some(gradients), inherited, flags)?;
        // A standalone call has no preceding graph forward. Public new() does
        // not use this route, but keep private captured plans safe to run too.
        if self.capture.is_some() {
            let output = runtime::empty_buffer::<f32>(
                self.forward.device.runtime().context().device(),
                "vjp.capture.output",
                self.forward.layouts[0].len().max(1),
                wgpu::BufferUsages::STORAGE,
            )?;
            let binding = self.bind_forward(&workspace, inputs, &output, inherited, flags);
            let mut pass = encoder.begin_compute_pass(&Default::default());
            self.encode_forward_in_pass(&mut pass, &binding);
        }
        self.encode_prepared(encoder, &workspace, gradients.iter().copied());
        Ok(())
    }

    /// Only fixed-destination callers supply gradients here. Owning graph VJPs
    /// bind the last reduction to their result version via bind_outputs().
    /// Only prebind contributions when both operands and seed are fixed.
    pub(crate) fn prepare_into(
        &self,
        fixed: Option<(&[&wgpu::Buffer], &wgpu::Buffer)>,
        gradients: Option<&[&wgpu::Buffer]>,
        inherited: &wgpu::Buffer,
        flags: &wgpu::Buffer,
    ) -> Result<VjpWorkspace, TensorError> {
        let gpu = self.forward.device.runtime().context().device();
        let contributions = runtime::empty_buffer::<f32>(
            gpu,
            "vjp.contributions",
            self.contribution_len.max(1),
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        )?;
        let sensitivity = self
            .capture
            .as_ref()
            .map(|_| {
                runtime::empty_buffer::<f32>(
                    gpu,
                    "topos.sensitivity",
                    self.forward.layouts[0].len().max(1),
                    wgpu::BufferUsages::STORAGE,
                )
            })
            .transpose()?;
        let contribution_binding = fixed.map(|(inputs, cotangent)| {
            self.bind_contributions(
                inputs,
                &contributions,
                sensitivity.as_ref(),
                inherited,
                flags,
                cotangent,
            )
        });
        let mut reductions = Vec::with_capacity(self.reductions.len());
        for reduction in &self.reductions {
            reductions.push(if reduction.direct {
                ReductionWorkspace::Direct
            } else if reduction.second.is_some() {
                let partials = runtime::empty_buffer::<f32>(
                    gpu,
                    "vjp.partials",
                    reduction.partial_len.max(1),
                    wgpu::BufferUsages::STORAGE,
                )?;
                let first = bind(
                    gpu,
                    &self.reduction_layout,
                    &[&contributions, &partials, &reduction.first, flags],
                );
                ReductionWorkspace::Sum {
                    partial: Some(Box::new(PartialReduction {
                        values: partials,
                        binding: first,
                    })),
                }
            } else {
                ReductionWorkspace::Sum { partial: None }
            });
        }
        let mut workspace = VjpWorkspace {
            contributions,
            contribution_binding,
            reductions,
            fixed_outputs: None,
            sensitivity,
        };
        workspace.fixed_outputs =
            gradients.map(|values| self.bind_outputs(&workspace, values, flags));
        Ok(workspace)
    }

    fn bind_contributions(
        &self,
        inputs: &[&wgpu::Buffer],
        contributions: &wgpu::Buffer,
        sensitivity: Option<&wgpu::Buffer>,
        inherited: &wgpu::Buffer,
        flags: &wgpu::Buffer,
        cotangent: &wgpu::Buffer,
    ) -> wgpu::BindGroup {
        assert_eq!(inputs.len(), self.forward.layouts.len());
        let buffers: Vec<_> = inputs
            .iter()
            .copied()
            .chain([
                contributions,
                &self.forward.metadata,
                inherited,
                flags,
                cotangent,
            ])
            .chain(sensitivity)
            .collect();
        bind(
            self.forward.device.runtime().context().device(),
            &self.layout,
            &buffers,
        )
    }

    /// Reuse the graph's prepared reduction buffers and saved Topos sensitivity.
    pub(crate) fn rebind_inputs(
        &self,
        workspace: &VjpWorkspace,
        inputs: &[&wgpu::Buffer],
        cotangent: &wgpu::Buffer,
        inherited: &wgpu::Buffer,
        flags: &wgpu::Buffer,
    ) -> wgpu::BindGroup {
        self.bind_contributions(
            inputs,
            &workspace.contributions,
            workspace.sensitivity.as_ref(),
            inherited,
            flags,
            cotangent,
        )
    }

    /// Install a graph's persistent upload slot, never a caller's tensor.
    pub(crate) fn bind_fixed_inputs(
        &self,
        workspace: &mut VjpWorkspace,
        inputs: &[&wgpu::Buffer],
        cotangent: &wgpu::Buffer,
        inherited: &wgpu::Buffer,
        flags: &wgpu::Buffer,
    ) {
        debug_assert!(workspace.contribution_binding.is_none());
        workspace.contribution_binding =
            Some(self.rebind_inputs(workspace, inputs, cotangent, inherited, flags));
    }

    pub(crate) fn bind_forward(
        &self,
        workspace: &VjpWorkspace,
        inputs: &[&wgpu::Buffer],
        output: &wgpu::Buffer,
        inherited: &wgpu::Buffer,
        flags: &wgpu::Buffer,
    ) -> wgpu::BindGroup {
        let Some(capture) = &self.capture else {
            return self.forward.bind_into(inputs, output, inherited, flags);
        };
        assert_eq!(inputs.len(), self.forward.layouts.len());
        assert!(flags.size() >= (u64::from(self.forward.flag_slot) + 1) * 4);
        let buffers: Vec<_> = inputs
            .iter()
            .copied()
            .chain([
                output,
                &self.forward.metadata,
                inherited,
                flags,
                workspace.sensitivity.as_ref().expect("prepared Topos tape"),
            ])
            .collect();
        bind(
            self.forward.device.runtime().context().device(),
            &capture.layout,
            &buffers,
        )
    }

    pub(crate) fn encode_forward_in_pass<'a>(
        &'a self,
        pass: &mut wgpu::ComputePass<'a>,
        binding: &'a wgpu::BindGroup,
    ) {
        if let Some(capture) = &self.capture {
            pass.set_pipeline(&capture.pipeline);
            pass.set_bind_group(0, binding, &[]);
            pass.dispatch_workgroups(self.forward.grid[0], self.forward.grid[1], 1);
        } else {
            self.forward.encode_in_pass(pass, binding);
        }
    }

    /// Re-encode the same bindings without allocating buffers or bind groups.
    /// Gradient destinations must be the ones supplied to prepare_into().
    pub(crate) fn encode_prepared<'a>(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        workspace: &VjpWorkspace,
        gradients: impl IntoIterator<Item = &'a wgpu::Buffer>,
    ) {
        self.encode_prepared_with_timestamps(
            encoder,
            workspace,
            gradients,
            &mut Default::default(),
        );
    }

    pub(crate) fn bind_outputs(
        &self,
        workspace: &VjpWorkspace,
        gradients: &[&wgpu::Buffer],
        flags: &wgpu::Buffer,
    ) -> VjpOutputBindings {
        assert_eq!(gradients.len(), self.reductions.len());
        let gpu = self.forward.device.runtime().context().device();
        VjpOutputBindings(
            self.reductions
                .iter()
                .zip(&workspace.reductions)
                .zip(gradients)
                .map(|((reduction, bound), &values)| match bound {
                    ReductionWorkspace::Direct => None,
                    ReductionWorkspace::Sum { partial } => {
                        let (source, metadata) = if let Some(partial) = partial {
                            (&partial.values, &reduction.second.as_ref().unwrap().0)
                        } else {
                            (&workspace.contributions, &reduction.first)
                        };
                        Some(bind(
                            gpu,
                            &self.reduction_layout,
                            &[source, values, metadata, flags],
                        ))
                    }
                })
                .collect(),
        )
    }

    /// All destinations must match bind_outputs(). This reuses the same checked
    /// producers and reduction order as the fixed-workspace path.
    pub(crate) fn encode_prepared_to<'a>(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        workspace: &VjpWorkspace,
        outputs: &VjpOutputBindings,
        contribution: Option<&wgpu::BindGroup>,
        gradients: impl IntoIterator<Item = &'a wgpu::Buffer>,
    ) {
        self.encode_prepared_inner(
            encoder,
            workspace,
            outputs,
            contribution,
            gradients,
            &mut Default::default(),
        );
    }

    pub(crate) fn profile_passes(&self, workspace: &VjpWorkspace) -> Vec<(Option<usize>, usize)> {
        let mut passes = vec![(None, 0)];
        for (slot, reduction) in workspace.reductions.iter().enumerate() {
            if let ReductionWorkspace::Sum { partial } = reduction {
                passes.push((Some(slot), 0));
                if partial.is_some() {
                    passes.push((Some(slot), 1));
                }
            }
        }
        passes
    }

    pub(crate) fn direct_copy_bytes(&self) -> u64 {
        self.reductions
            .iter()
            .filter(|r| r.direct)
            .map(|r| r.layout.len() as u64 * 4)
            .sum()
    }

    pub(crate) fn encode_prepared_with_timestamps<'a>(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        workspace: &VjpWorkspace,
        gradients: impl IntoIterator<Item = &'a wgpu::Buffer>,
        timestamps: &mut PassTimestampCursor<'_>,
    ) {
        let fixed = workspace
            .fixed_outputs
            .as_ref()
            .expect("fixed VJP destinations");
        self.encode_prepared_inner(encoder, workspace, fixed, None, gradients, timestamps);
    }

    fn encode_prepared_inner<'a>(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        workspace: &VjpWorkspace,
        outputs: &VjpOutputBindings,
        contribution: Option<&wgpu::BindGroup>,
        gradients: impl IntoIterator<Item = &'a wgpu::Buffer>,
        timestamps: &mut PassTimestampCursor<'_>,
    ) {
        assert_eq!(outputs.0.len(), self.reductions.len());
        encode_bound_with_timestamps(
            encoder,
            &self.pipeline,
            contribution
                .or(workspace.contribution_binding.as_ref())
                .expect("prepared or supplied VJP seed"),
            [self.forward.grid[0], self.forward.grid[1]],
            timestamps.next(),
        );
        let mut gradients = gradients.into_iter();
        for (slot, (reduction, bound)) in self
            .reductions
            .iter()
            .zip(&workspace.reductions)
            .enumerate()
        {
            let values = gradients.next().expect("validated gradient slot");
            match bound {
                ReductionWorkspace::Direct => {
                    if !reduction.layout.is_empty() {
                        encoder.copy_buffer_to_buffer(
                            &workspace.contributions,
                            reduction.source_offset,
                            values,
                            0,
                            reduction.layout.len() as u64 * 4,
                        );
                    }
                }
                ReductionWorkspace::Sum { partial } => {
                    let terminal = outputs.0[slot].as_ref().expect("bound reduction output");
                    let terminal_grid = if let Some(partial) = partial {
                        encode_bound_with_timestamps(
                            encoder,
                            &self.reduction_pipeline,
                            &partial.binding,
                            reduction.first_grid,
                            timestamps.next(),
                        );
                        reduction.second.as_ref().unwrap().1
                    } else {
                        reduction.first_grid
                    };
                    encode_bound_with_timestamps(
                        encoder,
                        &self.reduction_pipeline,
                        terminal,
                        terminal_grid,
                        timestamps.next(),
                    );
                }
            }
        }
        assert!(gradients.next().is_none(), "validated gradient count");
    }
}

pub(super) fn bind(
    gpu: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    buffers: &[&wgpu::Buffer],
) -> wgpu::BindGroup {
    let entries: Vec<_> = buffers
        .iter()
        .enumerate()
        .map(|(i, b)| wgpu::BindGroupEntry {
            binding: i as u32,
            resource: b.as_entire_binding(),
        })
        .collect();
    gpu.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("vjp.operands"),
        layout,
        entries: &entries,
    })
}

pub(super) fn encode_bound(
    encoder: &mut wgpu::CommandEncoder,
    pipeline: &wgpu::ComputePipeline,
    binding: &wgpu::BindGroup,
    grid: [u32; 2],
) {
    encode_bound_with_timestamps(encoder, pipeline, binding, grid, None);
}

fn encode_bound_with_timestamps(
    encoder: &mut wgpu::CommandEncoder,
    pipeline: &wgpu::ComputePipeline,
    binding: &wgpu::BindGroup,
    grid: [u32; 2],
    timestamp_writes: Option<wgpu::ComputePassTimestampWrites<'_>>,
) {
    let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
        label: Some("pointwise.vjp"),
        timestamp_writes,
    });
    pass.set_pipeline(pipeline);
    pass.set_bind_group(0, binding, &[]);
    pass.dispatch_workgroups(grid[0], grid[1], 1);
}

#[cfg(test)]
mod tests {
    use super::*;
    use st_kernel_contracts::pointwise::PointwiseStep;
    #[test]
    fn vjp_and_unbroadcast_shaders_validate() {
        let chain = PointwiseChain::new(
            3,
            [
                PointwiseStep {
                    op: ElementwiseOp::Add,
                    rhs: Some(0),
                },
                PointwiseStep {
                    op: ElementwiseOp::Multiply,
                    rhs: Some(1),
                },
                PointwiseStep {
                    op: ElementwiseOp::Multiply,
                    rhs: Some(2),
                },
                PointwiseStep {
                    op: ElementwiseOp::Subtract,
                    rhs: Some(1),
                },
                PointwiseStep {
                    op: ElementwiseOp::Divide,
                    rhs: Some(2),
                },
                PointwiseStep {
                    op: ElementwiseOp::Relu,
                    rhs: None,
                },
                PointwiseStep {
                    op: ElementwiseOp::Gelu,
                    rhs: None,
                },
            ]
            .repeat(20),
        )
        .unwrap();
        for source in [
            generated_source(&Program::Chain(chain), true),
            reduction_source(),
        ] {
            let module = naga::front::wgsl::parse_str(&source).unwrap();
            naga::valid::Validator::new(
                naga::valid::ValidationFlags::all(),
                naga::valid::Capabilities::all(),
            )
            .validate(&module)
            .unwrap();
        }
        assert_eq!(
            groups_grid(
                5,
                &wgpu::Limits {
                    max_compute_workgroups_per_dimension: 3,
                    ..Default::default()
                }
            )
            .unwrap(),
            [3, 2]
        );
    }
}
