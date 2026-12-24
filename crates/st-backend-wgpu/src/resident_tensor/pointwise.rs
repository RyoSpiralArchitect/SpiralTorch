//! Reusable shape/layout-specialized chains on the existing tensor device.
//! No pending output is exposed: run submits before returning an immutable tensor.

use super::*;
use st_kernel_contracts::pointwise::{PointwiseChain, PointwiseError, PointwiseExecution};
use st_kernel_contracts::topos_resonator::ToposResonatorKernel;
use std::fmt::Write;

mod inputs;
mod topos;
pub mod vjp;
pub use inputs::PointwiseInputs;

#[derive(Debug)]
pub struct PointwisePlan {
    program: Program,
    layouts: Vec<NdLayout>,
    device: TensorDevice,
    binding_layout: Shared<wgpu::BindGroupLayout>,
    pipeline: Shared<wgpu::ComputePipeline>,
    metadata: wgpu::Buffer,
    grid: [u32; 3],
    flag_slot: u32,
}

#[derive(Clone, Debug)]
enum Program {
    Chain(PointwiseChain),
    Topos(ToposResonatorKernel),
    ToposResidualGuard(ToposResonatorKernel),
}

impl Program {
    fn input_count(&self) -> usize {
        match self {
            Self::Chain(chain) => chain.input_count(),
            Self::Topos(_) | Self::ToposResidualGuard(_) => 2,
        }
    }

    fn validate_layouts(&self, layouts: &[NdLayout]) -> Result<(), PointwiseError> {
        match self {
            Self::Chain(chain) => chain.validate_layouts(layouts),
            Self::Topos(_) | Self::ToposResidualGuard(_) => {
                if layouts.len() != 2 {
                    return Err(PointwiseError::Operands);
                }
                let shape = layouts[0].shape();
                let Some(&cols) = shape.last().filter(|&&cols| cols > 0) else {
                    return Err(PointwiseError::LayoutMismatch);
                };
                let gate = layouts[1].shape();
                if gate != shape && gate != [cols] && gate != [1, cols] {
                    return Err(PointwiseError::LayoutMismatch);
                }
                layouts[1].broadcast_to(shape)?;
                Ok(())
            }
        }
    }
}

fn layout_metadata(
    gpu: &wgpu::Device,
    layouts: &[NdLayout],
    flag_slot: u32,
    seed_visits: bool,
) -> Result<(wgpu::Buffer, [u32; 3]), TensorError> {
    let limits = gpu.limits();
    storage_limit(
        (flag_slot as usize)
            .checked_add(1)
            .ok_or(TensorError::Limit("pointwise guard slot"))?,
        &limits,
    )?;
    let output = NdLayout::contiguous(layouts[0].shape())?;
    validate_view(&output, output.len(), &limits)?;
    let grid = grid(output.len(), &limits)?;
    let mut metadata = vec![output.len() as u32, output.rank() as u32, grid[0], grid[2]];
    metadata.extend(output.shape().iter().map(|&n| n as u32));
    for layout in layouts {
        validate_view(layout, layout.required_storage_len()?, &limits)?;
        let layout = layout.broadcast_to(output.shape())?;
        metadata.push(layout.offset() as u32);
        metadata.extend(layout.strides().iter().map(|&n| n as u32));
    }
    metadata.extend([u32::from(seed_visits), flag_slot]);
    storage_limit(metadata.len(), &limits)?;
    Ok((
        runtime::upload_slice(
            gpu,
            "pointwise.metadata",
            &metadata,
            wgpu::BufferUsages::STORAGE,
        )?,
        grid,
    ))
}

#[cfg(test)]
fn fused_source(chain: &PointwiseChain) -> String {
    generated_source(&Program::Chain(chain.clone()), false)
}

fn generated_source(program: &Program, vjp: bool) -> String {
    generated_source_for(
        program,
        if vjp {
            Evaluation::RecomputedVjp
        } else {
            Evaluation::Forward
        },
    )
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Evaluation {
    Forward,
    RecomputedVjp,
    Capture,
    CapturedVjp,
}

fn generated_source_for(program: &Program, evaluation: Evaluation) -> String {
    let vjp = matches!(
        evaluation,
        Evaluation::RecomputedVjp | Evaluation::CapturedVjp
    );
    let captured = matches!(evaluation, Evaluation::Capture | Evaluation::CapturedVjp);
    assert!(!captured || !matches!(program, Program::Chain(_)));
    let count = program.input_count();
    let mut code = String::new();
    for i in 0..count {
        writeln!(
            code,
            "@group(0) @binding({i}) var<storage, read> input{i}: array<f32>;"
        )
        .unwrap();
    }
    for (binding, declaration) in [
        "var<storage, read_write> out: array<f32>;",
        "var<storage, read> params: array<u32>;",
        "var<storage, read> inherited: array<u32>;",
        "var<storage, read_write> flags: array<atomic<u32>>;",
    ]
    .iter()
    .enumerate()
    {
        writeln!(
            code,
            "@group(0) @binding({}) {declaration}",
            count + binding
        )
        .unwrap();
    }
    code.push_str(include_str!("../shaders/checked_elementwise.wgsl"));
    if vjp {
        writeln!(
            code,
            "@group(0) @binding({}) var<storage, read> cotangent: array<f32>;",
            count + 4
        )
        .unwrap();
        code.push_str(crate::shader_sources::GELU_DERIVATIVE_WGSL);
    }
    if captured {
        writeln!(
            code,
            "@group(0) @binding({}) var<storage, {}> saved_sensitivity: array<f32>;",
            count + if vjp { 5 } else { 4 },
            if vjp { "read" } else { "read_write" },
        )
        .unwrap();
    }
    // params: length, rank, grid-x, group-count, shape,
    // (offset, strides)*inputs, seed visit mode, output flag slot.
    code.push_str(
        r#"
fn address(index: u32, slot: u32) -> u32 {
    let rank = params[1];
    let base = 4u + rank + slot * (rank + 1u);
    var result = params[base];
    var logical = index;
    for (var axis = rank; axis > 0u; axis--) {
        let d = axis - 1u;
        result += (logical % params[4u + d]) * params[base + 1u + d];
        logical /= params[4u + d];
    }
    return result;
}
@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    let group = wid.y * params[2] + wid.x;
    if (group >= params[3]) { return; }
    let i = group * 256u + lane;
    if (i == 0u) {
        var bits = 0u;
        for (var j = 0u; j < arrayLength(&inherited); j++) { bits |= inherited[j]; }
        if (bits != 0u) { atomicOr(&flags[CHECKED_FLAG_INDEX], INVALID_TENSOR_FLAG); }
    }
    if (i >= params[0]) { return; }
    store_element(i);
    // Graph outputs are nonempty. A zero extent must not retire a singleton.
    if (params[arrayLength(&params) - 2u] != 0u) {
        let bit = 1u << (i & 31u);
        let old = atomicAnd(&flags[1u + (i >> 5u)], ~bit);
        if ((old & bit) == 0u) { atomicOr(&flags[0], INVALID_TENSOR_FLAG); }
    }
}

fn store_element(i: u32) {
"#,
    );
    for i in 0..count {
        writeln!(code, "    let value{i} = input{i}[address(i, {i}u)];").unwrap();
    }
    if let Program::Topos(kernel) | Program::ToposResidualGuard(kernel) = program {
        topos::write_body(
            &mut code,
            *kernel,
            evaluation,
            matches!(program, Program::ToposResidualGuard(_)),
        );
        return substitute_ops(
            code.replace("CHECKED_FLAG_INDEX", "params[arrayLength(&params) - 1u]"),
        );
    }
    let Program::Chain(chain) = program else {
        unreachable!()
    };
    code.push_str("    var current = value0;\n");
    for (i, step) in chain.steps().iter().enumerate() {
        if vjp {
            writeln!(code, "    let before{i} = current;").unwrap();
        }
        let rhs = step.rhs.map_or("0.0".to_string(), |i| format!("value{i}"));
        writeln!(
            code,
            "    current = checked_apply({}u, current, {rhs});",
            step.op as u32
        )
        .unwrap();
    }
    if vjp {
        code.push_str("    var delta = cotangent[i]; check(delta);\n");
        for slot in 0..count {
            writeln!(code, "    var grad{slot} = 0.0;").unwrap();
        }
        for (j, step) in chain.steps().iter().enumerate().rev() {
            match step.op {
                ElementwiseOp::Identity => {}
                ElementwiseOp::Add => {
                    let slot = step.rhs.unwrap();
                    writeln!(
                        code,
                        "    grad{slot} = checked_apply(OP_ADD, grad{slot}, delta);"
                    )
                    .unwrap();
                }
                ElementwiseOp::Multiply => {
                    let slot = step.rhs.unwrap();
                    writeln!(
                        code,
                        "    let contribution{j} = checked_apply(OP_MULTIPLY, delta, before{j});"
                    )
                    .unwrap();
                    writeln!(
                        code,
                        "    grad{slot} = checked_apply(OP_ADD, grad{slot}, contribution{j});"
                    )
                    .unwrap();
                    writeln!(
                        code,
                        "    delta = checked_apply(OP_MULTIPLY, delta, value{slot});"
                    )
                    .unwrap();
                }
                ElementwiseOp::Subtract => {
                    let slot = step.rhs.unwrap();
                    writeln!(
                        code,
                        "    let contribution{j} = checked_apply(OP_MULTIPLY, delta, -1.0);"
                    )
                    .unwrap();
                    writeln!(
                        code,
                        "    grad{slot} = checked_apply(OP_ADD, grad{slot}, contribution{j});"
                    )
                    .unwrap();
                }
                ElementwiseOp::Divide => {
                    let slot = step.rhs.unwrap();
                    // Keep the same ordered local partials as the Rust contract.
                    writeln!(
                        code,
                        "    let quotient{j} = checked_apply(OP_DIVIDE, before{j}, value{slot});"
                    )
                    .unwrap();
                    writeln!(
                        code,
                        "    let left{j} = checked_apply(OP_DIVIDE, 1.0, value{slot});"
                    )
                    .unwrap();
                    writeln!(
                        code,
                        "    let right{j} = checked_apply(OP_DIVIDE, -quotient{j}, value{slot});"
                    )
                    .unwrap();
                    writeln!(
                        code,
                        "    let contribution{j} = checked_apply(OP_MULTIPLY, delta, right{j});"
                    )
                    .unwrap();
                    writeln!(
                        code,
                        "    grad{slot} = checked_apply(OP_ADD, grad{slot}, contribution{j});"
                    )
                    .unwrap();
                    writeln!(
                        code,
                        "    delta = checked_apply(OP_MULTIPLY, delta, left{j});"
                    )
                    .unwrap();
                }
                ElementwiseOp::Relu => {
                    writeln!(code,"    delta = checked_apply(OP_MULTIPLY, delta, select(0.0,1.0,before{j}>0.0));").unwrap();
                }
                ElementwiseOp::Gelu => {
                    writeln!(
                        code,
                        "    delta = checked_apply(OP_MULTIPLY, delta, gelu_prime(before{j}));"
                    )
                    .unwrap();
                }
            }
        }
        code.push_str("    grad0 = checked_apply(OP_ADD, grad0, delta);\n");
        for slot in 0..count {
            writeln!(code, "    out[{slot}u * params[0] + i] = grad{slot};").unwrap();
        }
        code.push_str("}\n");
    } else {
        code.push_str("    out[i] = current;\n}\n");
    }
    substitute_ops(code.replace("CHECKED_FLAG_INDEX", "params[arrayLength(&params) - 1u]"))
}

impl PointwisePlan {
    /// Prepare once; later runs may supply new immutable inputs with these exact
    /// layouts on the same device/queue. The plan does not retain input values.
    pub fn new(
        device: TensorDevice,
        chain: PointwiseChain,
        layouts: Vec<NdLayout>,
    ) -> Result<Self, TensorError> {
        Self::new_with_flag_slot(device, chain, layouts, 0)
    }

    /// Graph-private variant: write directly to one word of a shared guard.
    /// Callers retain/clear the whole guard and never expose this plan for run().
    pub(crate) fn new_with_flag_slot(
        device: TensorDevice,
        chain: PointwiseChain,
        layouts: Vec<NdLayout>,
        flag_slot: u32,
    ) -> Result<Self, TensorError> {
        Self::new_program(device, Program::Chain(chain), layouts, flag_slot)
    }

    /// One finite Picard operation over N-D resident input and either an
    /// elementwise gate or a shared last-axis gate. All execution modes use one
    /// dispatch because this is one indivisible operation, not a chain.
    /// This low-level kernel does not substitute for open-topos volume/depth
    /// admission or the st-core semantic audit.
    pub fn topos_resonator(
        device: TensorDevice,
        kernel: ToposResonatorKernel,
        layouts: Vec<NdLayout>,
    ) -> Result<Self, TensorError> {
        Self::new_program(device, Program::Topos(kernel), layouts, 0)
    }

    /// Module graphs also check the next drive used by the host's fixed-point
    /// residual audit. This is not a readback or the complete semantic audit.
    pub(crate) fn topos_graph(
        device: TensorDevice,
        kernel: ToposResonatorKernel,
        layouts: Vec<NdLayout>,
        flag_slot: u32,
    ) -> Result<Self, TensorError> {
        Self::new_program(
            device,
            Program::ToposResidualGuard(kernel),
            layouts,
            flag_slot,
        )
    }

    fn new_program(
        device: TensorDevice,
        program: Program,
        layouts: Vec<NdLayout>,
        flag_slot: u32,
    ) -> Result<Self, TensorError> {
        program.validate_layouts(&layouts)?;
        let gpu = device.runtime().context().device();
        let limits = gpu.limits();
        let bindings = program.input_count() as u32 + 4;
        if bindings > limits.max_storage_buffers_per_shader_stage
            || bindings > limits.max_bindings_per_bind_group
        {
            return Err(TensorError::Limit("pointwise input bindings"));
        }
        let (metadata, grid) = layout_metadata(gpu, &layouts, flag_slot, false)?;
        let entries: Vec<_> = (0..bindings)
            .map(|binding| wgpu::BindGroupLayoutEntry {
                binding,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage {
                        read_only: binding != bindings - 4 && binding != bindings - 1,
                    },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            })
            .collect();
        let binding_layout = gpu.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("pointwise.layout"),
            entries: &entries,
        });
        let pipeline_layout = gpu.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("pointwise.pipeline_layout"),
            bind_group_layouts: &[&binding_layout],
            push_constant_ranges: &[],
        });
        let module = gpu.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("pointwise.shader"),
            source: wgpu::ShaderSource::Wgsl(generated_source(&program, false).into()),
        });
        let pipeline = gpu.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("pointwise.fused"),
            layout: Some(&pipeline_layout),
            module: &module,
            entry_point: "main",
            compilation_options: Default::default(),
        });
        Ok(Self {
            program,
            layouts,
            device,
            binding_layout: Shared::new(binding_layout),
            pipeline: Shared::new(pipeline),
            metadata,
            grid,
            flag_slot,
        })
    }

    /// Graph-private input view: preserve the logical domain, parameter layouts,
    /// program and guard word. Only immutable addressing metadata is replaced;
    /// old plans/bindings remain valid and the GPU pipeline is shared, not rebuilt.
    pub(crate) fn with_input_layout(&self, input: &NdLayout) -> Result<Self, TensorError> {
        if input.shape() != self.layouts[0].shape() {
            return Err(PointwiseError::LayoutMismatch.into());
        }
        let mut layouts = self.layouts.clone();
        layouts[0] = input.clone();
        self.program.validate_layouts(&layouts)?;
        let (metadata, grid) = layout_metadata(
            self.device.runtime().context().device(),
            &layouts,
            self.flag_slot,
            false,
        )?;
        Ok(Self {
            program: self.program.clone(),
            layouts,
            device: self.device.clone(),
            binding_layout: self.binding_layout.clone(),
            pipeline: self.pipeline.clone(),
            metadata,
            grid,
            flag_slot: self.flag_slot,
        })
    }

    pub(crate) fn input_layout(&self) -> &NdLayout {
        &self.layouts[0]
    }

    #[cfg(all(test, not(target_arch = "wasm32")))]
    pub(crate) fn shares_pipeline_with(&self, other: &Self) -> bool {
        Shared::ptr_eq(&self.pipeline, &other.pipeline)
            && Shared::ptr_eq(&self.binding_layout, &other.binding_layout)
    }

    pub fn run(
        &self,
        inputs: &[&ResidentTensor],
        execution: PointwiseExecution,
    ) -> Result<ResidentTensor, TensorError> {
        self.validate_inputs(inputs)?;
        self.run_validated(inputs, execution)
    }

    pub(crate) fn validate_inputs(&self, inputs: &[&ResidentTensor]) -> Result<(), TensorError> {
        if inputs.len() != self.layouts.len() {
            return Err(PointwiseError::Operands.into());
        }
        for (input, layout) in inputs.iter().zip(&self.layouts) {
            input.require_context(self.device.runtime().context())?;
            if input.layout() != layout {
                return Err(PointwiseError::LayoutMismatch.into());
            }
        }
        Ok(())
    }

    pub(crate) fn require_output(
        &self,
        context: &WgpuContext,
        layout: &NdLayout,
    ) -> Result<(), TensorError> {
        if !self.device.runtime().context().shares_handles_with(context) {
            return Err(TensorError::DeviceMismatch);
        }
        if self.layouts[0].shape() != layout.shape() {
            return Err(PointwiseError::LayoutMismatch.into());
        }
        Ok(())
    }

    fn run_validated(
        &self,
        inputs: &[&ResidentTensor],
        execution: PointwiseExecution,
    ) -> Result<ResidentTensor, TensorError> {
        if let (PointwiseExecution::Sequential, Program::Chain(chain)) = (execution, &self.program)
        {
            let mut current = inputs[0].clone();
            for step in chain.steps() {
                current = current.apply(step.op, step.rhs.map(|i| inputs[i]))?;
            }
            return Ok(current);
        }
        let context = self.device.runtime().context();
        let gpu = context.device();
        let mut encoder = gpu.create_command_encoder(&Default::default());
        let output = if let (PointwiseExecution::Batched, Program::Chain(chain)) =
            (execution, &self.program)
        {
            let mut current = inputs[0].clone();
            for step in chain.steps() {
                let rhs = step.rhs.map_or(&current, |i| inputs[i]);
                let rhs_layout = rhs.layout.broadcast_to(self.layouts[0].shape())?;
                current = self.device.encode(
                    &mut encoder,
                    step.op,
                    Operand {
                        values: current.values(),
                        flags: current.flags(),
                        layout: current.layout(),
                    },
                    Operand {
                        values: rhs.values(),
                        flags: rhs.flags(),
                        layout: &rhs_layout,
                    },
                    self.layouts[0].shape(),
                )?;
            }
            current
        } else {
            let layout = NdLayout::contiguous(self.layouts[0].shape())?;
            let usage = wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC;
            let values =
                runtime::empty_buffer::<f32>(gpu, "pointwise.output", layout.len().max(1), usage)?;
            let flags = runtime::empty_buffer::<u32>(gpu, "pointwise.flags", 1, usage)?;
            let inherited = runtime::empty_buffer::<u32>(
                gpu,
                "pointwise.inherited",
                inputs.len(),
                wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            )?;
            for (i, input) in inputs.iter().enumerate() {
                let input = input.single_guard_into(&mut encoder)?;
                encoder.copy_buffer_to_buffer(input.flags(), 0, &inherited, i as u64 * 4, 4);
            }
            self.encode_into(
                &mut encoder,
                &inputs.iter().map(|t| t.values()).collect::<Vec<_>>(),
                &values,
                &inherited,
                &flags,
            );
            ResidentTensor {
                storage: Shared::new(Storage {
                    residual: None,
                    values,
                    flags: Shared::new(flags),
                }),
                layout,
                device: self.device.clone(),
                validation: None,
            }
        };
        context.queue().submit(Some(encoder.finish()));
        Ok(output)
    }

    /// A reused seed must be written once per logical element in this VJP.
    pub(crate) fn encode_seed(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        inputs: &[&wgpu::Buffer],
        output: &wgpu::Buffer,
        inherited: &wgpu::Buffer,
    ) -> Result<Shared<wgpu::Buffer>, TensorError> {
        let gpu = self.device.runtime().context().device();
        let (metadata, _) = layout_metadata(gpu, &self.layouts, 0, true)?;
        let visits = pass_coverage::PassCoverage::new(
            &self.device,
            encoder,
            std::iter::empty(),
            &[self.layouts[0].len().max(1)],
        )?;
        let buffers: Vec<_> = inputs
            .iter()
            .copied()
            .chain([output, &metadata, inherited, &visits.flags])
            .collect();
        let binding = vjp::bind(gpu, &self.binding_layout, &buffers);
        self.encode_bound(encoder, &binding);
        let validity = visits.validity.clone();
        visits.finish(&self.device, encoder);
        Ok(validity)
    }

    /// Internal graph workspace only: the caller owns same-device, exact-layout
    /// buffers and flag initialization. No mutable buffer escapes the public API.
    pub(crate) fn encode_into(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        inputs: &[&wgpu::Buffer],
        output: &wgpu::Buffer,
        inherited: &wgpu::Buffer,
        flags: &wgpu::Buffer,
    ) {
        let binding = self.bind_into(inputs, output, inherited, flags);
        self.encode_bound(encoder, &binding);
    }

    /// Bind a graph's private stable buffers once, not on every training step.
    pub(crate) fn bind_into(
        &self,
        inputs: &[&wgpu::Buffer],
        output: &wgpu::Buffer,
        inherited: &wgpu::Buffer,
        flags: &wgpu::Buffer,
    ) -> wgpu::BindGroup {
        assert_eq!(inputs.len(), self.layouts.len());
        assert!(flags.size() >= (u64::from(self.flag_slot) + 1) * 4);
        let buffers: Vec<_> = inputs
            .iter()
            .copied()
            .chain([output, &self.metadata, inherited, flags])
            .collect();
        vjp::bind(
            self.device.runtime().context().device(),
            &self.binding_layout,
            &buffers,
        )
    }

    pub(crate) fn encode_bound(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        binding: &wgpu::BindGroup,
    ) {
        vjp::encode_bound(
            encoder,
            &self.pipeline,
            binding,
            [self.grid[0], self.grid[1]],
        );
    }

    pub(crate) fn encode_in_pass<'a>(
        &'a self,
        pass: &mut wgpu::ComputePass<'a>,
        binding: &'a wgpu::BindGroup,
    ) {
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, binding, &[]);
        pass.dispatch_workgroups(self.grid[0], self.grid[1], 1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use st_kernel_contracts::pointwise::PointwiseStep;
    #[test]
    #[cfg(not(target_arch = "wasm32"))]
    fn extreme_division_matches_cpu_bits_including_subnormal_rounding() {
        if std::env::var("SPIRALTORCH_RUN_WGPU_RUNTIME_TESTS").as_deref() != Ok("1") {
            return;
        }
        let (runtime, _) =
            runtime::ensure_default_runtime_blocking("pointwise.divide_extremes").unwrap();
        assert_ne!(runtime.adapter_info().device_type, wgpu::DeviceType::Cpu);
        let device = TensorDevice::new(runtime).unwrap();
        let mut left = Vec::new();
        let mut right = Vec::new();
        let mut expected = Vec::new();
        for ea in [0u32, 1, 2, 20, 127, 200, 254] {
            for eb in [0u32, 1, 2, 20, 127, 200, 254] {
                for fa in [0, 1, 0x3fffff, 0x7fffff] {
                    for fb in [0, 1, 0x3fffff, 0x7fffff] {
                        for signs in [0u32, 1, 2, 3] {
                            let a = f32::from_bits((ea << 23) | fa | ((signs & 1) << 31));
                            let b = f32::from_bits((eb << 23) | fb | ((signs >> 1) << 31));
                            let ex = ea as i32 - 127;
                            let ey = eb as i32 - 127;
                            if ex.abs() < 100 && ey.abs() < 100 && (ex - ey).abs() < 100 {
                                continue;
                            }
                            if let Some(value) = ElementwiseOp::Divide.apply(a, b) {
                                left.push(a);
                                right.push(b);
                                expected.push(value.to_bits());
                            }
                        }
                    }
                }
            }
        }
        assert!(expected.len() > 1000);
        let a = device.upload(&[left.len()], &left).unwrap();
        let b = device.upload(&[right.len()], &right).unwrap();
        let actual = a
            .apply(ElementwiseOp::Divide, Some(&b))
            .unwrap()
            .snapshot()
            .unwrap()
            .read()
            .unwrap();
        for (i, (actual, expected)) in actual.iter().zip(expected).enumerate() {
            assert_eq!(actual.to_bits(), expected, "{}/{}", left[i], right[i]);
        }
    }

    #[test]
    #[cfg(not(target_arch = "wasm32"))]
    fn normalize_forward_and_broadcast_vjp_match_checked_cpu_on_gpu() {
        if std::env::var("SPIRALTORCH_RUN_WGPU_RUNTIME_TESTS").as_deref() != Ok("1") {
            return;
        }
        let (runtime, _) = runtime::ensure_default_runtime_blocking("pointwise.normalize").unwrap();
        assert_ne!(runtime.adapter_info().device_type, wgpu::DeviceType::Cpu);
        let device = TensorDevice::new(runtime).unwrap();
        for (a, b) in [
            (1e-40, 1e-40),
            (f32::MAX, f32::MAX),
            (1e-20, 1e20),
            (-0.0, 2.0),
        ] {
            let lhs = device.upload(&[], &[a]).unwrap();
            let rhs = device.upload(&[], &[b]).unwrap();
            let actual = lhs
                .apply(ElementwiseOp::Divide, Some(&rhs))
                .unwrap()
                .snapshot()
                .unwrap()
                .read()
                .unwrap()[0];
            let expected = ElementwiseOp::Divide.apply(a, b).unwrap();
            assert!(
                (actual - expected).abs() <= 1e-6 * expected.abs().max(1e-38),
                "{a}/{b}: {actual} != {expected}"
            );
        }
        let x = device.upload(&[2, 2], &[2., 4., 6., 8.]).unwrap();
        let mean = device.upload(&[2], &[1., 2.]).unwrap();
        let std = device.upload(&[2], &[2., 4.]).unwrap();
        let chain = PointwiseChain::new(
            3,
            vec![
                PointwiseStep::named("subtract", Some(1)).unwrap(),
                PointwiseStep::named("divide", Some(2)).unwrap(),
            ],
        )
        .unwrap();
        let plan = PointwisePlan::new(
            device.clone(),
            chain,
            vec![
                x.layout().clone(),
                mean.layout().clone(),
                std.layout().clone(),
            ],
        )
        .unwrap();
        for policy in [
            PointwiseExecution::Sequential,
            PointwiseExecution::Batched,
            PointwiseExecution::Fused,
        ] {
            assert_eq!(
                plan.run(&[&x, &mean, &std], policy)
                    .unwrap()
                    .snapshot()
                    .unwrap()
                    .read()
                    .unwrap(),
                vec![0.5, 0.5, 2.5, 1.5]
            );
            let zero = device.upload(&[2], &[0., -0.]).unwrap();
            assert!(plan
                .run(&[&x, &mean, &zero], policy)
                .unwrap()
                .snapshot()
                .unwrap()
                .read()
                .is_err());
        }
        let vjp = vjp::PointwiseVjpPlan::new(plan).unwrap();
        let seed = device.upload(&[2, 2], &[1.; 4]).unwrap();
        let gradients = vjp.run(&[&x, &mean, &std], &seed).unwrap();
        for (gradient, expected) in gradients.iter().zip([
            vec![0.5, 0.25, 0.5, 0.25],
            vec![-1., -0.5],
            vec![-1.5, -0.5],
        ]) {
            assert_eq!(gradient.snapshot().unwrap().read().unwrap(), expected);
        }
        let zero_std = device.upload(&[2], &[0., 0.]).unwrap();
        let zero_seed = device.upload(&[2, 2], &[0.; 4]).unwrap();
        for gradient in vjp.run(&[&x, &mean, &zero_std], &zero_seed).unwrap() {
            assert!(gradient.snapshot().unwrap().read().is_err());
        }
    }

    #[test]
    fn generated_fusion_validates_at_program_bounds() {
        for count in [1, 3, 16] {
            let steps = (0..256)
                .map(|i| PointwiseStep {
                    op: ElementwiseOp::Add,
                    rhs: Some(i % count),
                })
                .collect();
            let source = fused_source(&PointwiseChain::new(count, steps).unwrap());
            let store = source.find("store_element(i);").unwrap();
            assert!(source.find("if (i >= params[0])").unwrap() < store);
            assert!(store < source.find("atomicAnd(&flags[").unwrap());
            let module = naga::front::wgsl::parse_str(&source).unwrap();
            naga::valid::Validator::new(
                naga::valid::ValidationFlags::all(),
                naga::valid::Capabilities::all(),
            )
            .validate(&module)
            .unwrap();
        }
    }
}
