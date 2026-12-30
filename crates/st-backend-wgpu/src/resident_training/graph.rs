//! One graph-owned transaction for dense and broadcast pointwise parameters.
//! Uses the same GEMM and pointwise VJP kernels as the specialized public plans.
use super::*;
use crate::resident_tensor::{
    normalization::{self, LayerNormKernels, Params as LayerNormParams},
    pointwise::{
        vjp::{PointwiseVjpPlan, VjpWorkspace},
        PointwisePlan,
    },
    storage_limit,
};
pub use st_kernel_contracts::graph::{
    GraphDefinition, GraphGradientPolicy, GraphParameter, GraphStage, ParameterRole,
};
use st_kernel_contracts::normalization::LayerNormShape;

mod slots;
mod visits;
use slots::TapeSlots;
mod snapshot;
pub use snapshot::{GraphParameterReadback, GraphState, GraphStateReadback};
mod autograd;
pub use autograd::GraphCrossEntropy;
pub use autograd::{
    ForwardValueSource, GraphForward, GraphForwardDiagnostic, GraphForwardDiagnosticReadback,
    GraphGradientAccumulator, GraphGradientBatch, GraphGradients, GraphUpdateReadback,
    NormalizedLinearTraceReadback, ResidentGraphAutograd, ResidentGraphLearner,
    ResidualAttentionGraphs, ResidualAttentionPass, GRAPH_FORWARD_DIAGNOSTIC_MAX_BYTES,
};
mod profile;
use crate::runtime::timestamps::PassTimestampCursor;
pub use profile::{GraphGpuProfile, GraphProfileReadback, ProfiledGraphTraining};

enum Node {
    Linear {
        forward: Pass,
        backward: Vec<Pass>,
        tape: Option<Box<GeluTape>>,
    },
    Pointwise {
        plan: Box<PointwiseVjpPlan>,
        workspace: Box<VjpWorkspace>,
        forward: Option<wgpu::BindGroup>,
        parameters: Vec<usize>,
    },
    LayerNorm(Box<LayerNormNode>),
}

struct LayerNormNode {
    forward: Option<wgpu::BindGroup>,
    backward: Option<LayerNormBackward>,
    centered: wgpu::Buffer,
    row_stats: wgpu::Buffer,
    forward_params: wgpu::Buffer,
    input_params: wgpu::Buffer,
    affine_params: wgpu::Buffer,
    row_grid: [u32; 2],
    col_grid: [u32; 2],
    affine_pipeline: usize,
    gain: usize,
    bias: usize,
    cols: usize,
}

struct LayerNormBackward {
    input: wgpu::BindGroup,
    affine: wgpu::BindGroup,
}

impl LayerNormBackward {
    // Mirrors layer_norm_backward.wgsl. Standalone tensors keep packed dGain/dBias.
    const SPLIT_AFFINE: u32 = 8;
    const DIRECT_VISITS: u32 = 16;

    fn bind(
        gpu: &wgpu::Device,
        kernels: &LayerNormKernels,
        [centered, gain, upstream, stats]: [&wgpu::Buffer; 4],
        [dx, dg, db]: [&wgpu::Buffer; 3],
        unused: &wgpu::Buffer,
        validation: &wgpu::Buffer,
        [input_params, affine_params]: [&wgpu::Buffer; 2],
    ) -> Self {
        let bind = |first, second, params| {
            normalization::bind(
                gpu,
                &kernels.backward_layout,
                [
                    centered, gain, upstream, stats, first, second, validation, params,
                ],
            )
        };
        Self {
            input: bind(dx, unused, input_params),
            affine: bind(dg, db, affine_params),
        }
    }
}

enum ForwardBinding {
    Linear(wgpu::BindGroup),
    Pointwise(wgpu::BindGroup),
    LayerNorm(wgpu::BindGroup),
}

// Rebind owning predictions/VJPs without preparing another tape or kernels.
struct StageResources {
    matrix_layout: wgpu::BindGroupLayout,
    element_layout: wgpu::BindGroupLayout,
    empty_flags: wgpu::Buffer,
    unused_read: wgpu::Buffer,
    unused_out: wgpu::Buffer,
    unused_aux: wgpu::Buffer,
}

#[derive(Clone, Copy)]
enum Preparation {
    Autograd,
    Learner(GraphGradientPolicy),
    MseSgd(GraphGradientPolicy),
}

/// A mutable execution of a validated graph, with immutable terminal snapshots.
/// All gradients are computed before any weight, bias or gain can be committed.
pub struct ResidentGraphTraining {
    definition: GraphDefinition,
    policy: GraphGradientPolicy,
    activations: TapeSlots<wgpu::Buffer>,
    gradients: TapeSlots<wgpu::Buffer>,
    parameters: Vec<wgpu::Buffer>,
    raw_gradients: Vec<wgpu::Buffer>,
    effective_gradients: Vec<wgpu::Buffer>,
    candidates: Vec<wgpu::Buffer>,
    nodes: Vec<Node>,
    layer_norm: Option<Shared<LayerNormKernels>>,
    stage_resources: StageResources,
    loss_passes: Vec<Pass>,
    update_passes: Vec<Pass>,
    target: wgpu::Buffer,
    validation: wgpu::Buffer,
    direct_visits: Option<visits::DirectVisits>,
    pointwise_flags: wgpu::Buffer,
    loss: wgpu::Buffer,
    step_config: wgpu::Buffer,
    loss_pool: runtime::ReadbackPool,
    batch_generation: u64,
    submitted_steps: u64,
    last_step: Option<u64>,
    batch_sources: Option<[ResidentTensor; 2]>,
    device: TensorDevice,
}

fn scalar_source() -> String {
    [
        training_scalar_source(),
        include_str!("../shaders/graph_parameter.wgsl").to_owned(),
    ]
    .concat()
}

fn forward_stages_per_pass(backend: wgpu::Backend, count: usize) -> usize {
    // Browser immediate timings were flat and deferred reads sometimes regressed.
    // Keep its old schedule; native Metal benefits in both observation cadences.
    if backend == wgpu::Backend::Metal {
        count.max(1)
    } else {
        1
    }
}

impl ResidentGraphTraining {
    pub fn new(
        runtime: WgpuRuntime,
        definition: GraphDefinition,
        policy: GraphGradientPolicy,
        tile: MatmulTile,
        kernel: MatmulKernel,
        accumulation: MatmulAccumulation,
    ) -> Result<Self, TrainingError> {
        Self::prepare(
            runtime,
            definition,
            Preparation::MseSgd(policy),
            tile,
            kernel,
            accumulation,
        )
    }

    // Reuse the same kernels; loss and optimizer preparation are independent.
    fn prepare(
        runtime: WgpuRuntime,
        definition: GraphDefinition,
        mode: Preparation,
        tile: MatmulTile,
        kernel: MatmulKernel,
        accumulation: MatmulAccumulation,
    ) -> Result<Self, TrainingError> {
        let training = !matches!(mode, Preparation::Autograd);
        let mse = matches!(mode, Preparation::MseSgd(_));
        let policy = match mode {
            Preparation::Autograd => GraphGradientPolicy::Exact,
            Preparation::Learner(policy) | Preparation::MseSgd(policy) => policy,
        };
        let context = runtime.context();
        let gpu = context.device();
        let limits = gpu.limits();
        let device = TensorDevice::new(runtime.clone())?;
        let count = definition.stages().len();
        // Per-node flags, loss/target, input, pointwise, then one global decision.
        let stages = (count + 2) as u32;
        let rows =
            definition.input_layout().len() / definition.input_layout().shape().last().unwrap();
        if limits.max_storage_buffers_per_shader_stage < 8
            || limits.max_bindings_per_bind_group < 9
            || limits.max_uniform_buffers_per_shader_stage < 2
            || limits.max_compute_workgroup_storage_size < 1024
        {
            return Err(MatmulError::DeviceLimit("graph training bindings/workgroup").into());
        }
        for layout in definition.layouts() {
            storage_limit(layout.len(), &limits)?;
            groups(layout.len(), &limits)?;
        }
        for p in definition.parameters() {
            storage_limit(p.values.len(), &limits)?;
            groups(p.values.len(), &limits)?;
        }
        storage_limit(count + 4, &limits)?;
        let mut pending = Vec::new();
        let mut direct_slots = vec![[0u32; 2]; count];
        for (index, node) in definition.stages().iter().enumerate() {
            if let GraphStage::Linear { weight, .. } = node {
                let shape = &definition.parameters()[*weight].shape;
                let (k, n) = (shape[0], shape[1]);
                for (r, k, n) in [(rows, k, n), (k, rows, n), (rows, n, k)] {
                    MatmulShape::new(r, k, n)?.validate(&limits, tile, kernel)?;
                }
            }
            if let GraphStage::LayerNorm { gain, .. } = node {
                let shape = LayerNormShape::new(
                    definition.layouts()[index].shape(),
                    &definition.parameters()[*gain].shape,
                )
                .map_err(TensorError::from)?;
                normalization::preflight(shape, &limits)?;
                if !mse {
                    direct_slots[index] = [
                        visits::append(&mut pending, shape.rows, count + 4, &limits)?,
                        visits::append(&mut pending, shape.cols, count + 4, &limits)?,
                    ];
                }
            }
        }
        let storage = wgpu::BufferUsages::STORAGE
            | wgpu::BufferUsages::COPY_SRC
            | wgpu::BufferUsages::COPY_DST;
        let empty = |label, len| runtime::empty_buffer::<f32>(gpu, label, len, storage);
        // Joined forwards retain their input. Upload/copy paths lazily install
        // the first fixed binding; prediction versions own the terminal output.
        let activations = TapeSlots::prepare(definition.layouts(), mode, |len| {
            empty("graph.activation", len)
        })?;
        // A VJP version owns dInput and the caller supplies the terminal seed.
        let gradients = TapeSlots::prepare(definition.layouts(), mode, |len| {
            empty("graph.activation_gradient", len)
        })?;
        let parameters = definition
            .parameters()
            .iter()
            .map(|p| runtime::upload_slice(gpu, "graph.parameter", &p.values, storage))
            .collect::<Result<Vec<_>, _>>()?;
        let parameter_buffers = |label| {
            definition
                .parameters()
                .iter()
                .map(|p| empty(label, p.values.len()))
                .collect::<Result<Vec<_>, _>>()
        };
        // Standalone autograd writes dParams into the owning VJP version.
        // Learner still needs raw storage for composition, clipping and updates.
        let raw_gradients = if training {
            parameter_buffers("graph.raw_gradient")?
        } else {
            Vec::new()
        };
        let effective_gradients = if training {
            parameter_buffers("graph.effective_gradient")?
        } else {
            Vec::new()
        };
        let candidates = if training {
            parameter_buffers("graph.candidate")?
        } else {
            Vec::new()
        };
        let target = empty(
            "graph.target",
            if mse {
                definition.output_layout().len()
            } else {
                1
            },
        )?;
        let loss = empty("graph.loss", 1)?;
        let partial_count = if mse {
            definition.output_layout().len().div_ceil(256)
        } else {
            1
        };
        let partials = empty("graph.loss_partials", partial_count)?;
        let validation = runtime::empty_buffer::<u32>(
            gpu,
            "graph.validation",
            count + 4 + pending.len(),
            storage,
        )?;
        let pointwise_flags =
            runtime::empty_buffer::<u32>(gpu, "graph.pointwise.flags", 1, storage)?;
        let empty_flags = runtime::empty_buffer::<u32>(gpu, "graph.empty.flags", 1, storage)?;
        let step_config = runtime::upload_slice(
            gpu,
            "graph.step",
            &[
                0f32,
                if policy == GraphGradientPolicy::ModuleCompatible {
                    1.
                } else {
                    0.
                },
                0.,
                0.,
            ],
            wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        )?;
        let unused_read = empty("graph.unused_read", 1)?;
        let unused_out = empty("graph.unused_out", 1)?;
        let unused_aux = empty("graph.unused_aux", 1)?;
        let matrix_layout = resident_dense::dense_layout(gpu, true);
        let matrix = |kind| -> Result<MatrixPipeline, TrainingError> {
            Ok(MatrixPipeline {
                pipeline: Shared::new(resident_dense::dense_pipeline(
                    gpu,
                    &matrix_layout,
                    training_dense_stage_source(tile.dimensions(), kernel, accumulation, kind)
                        .map_err(TrainingError::Shader)?,
                )),
                kind,
            })
        };
        let mut forward = [None, None];
        let mut dw = None;
        let mut dx = None;
        for node in definition.stages() {
            if let GraphStage::Linear { gelu, .. } = node {
                if forward[usize::from(*gelu)].is_none() {
                    forward[usize::from(*gelu)] =
                        Some(matrix(TrainingMatmulKind::Forward { gelu: *gelu })?);
                }
                if dw.is_none() {
                    dw = Some(matrix(TrainingMatmulKind::WeightGradient)?);
                    dx = Some(matrix(TrainingMatmulKind::InputGradient)?);
                }
            }
        }
        let layer_norm = definition
            .stages()
            .iter()
            .any(|stage| matches!(stage, GraphStage::LayerNorm { .. }))
            .then(|| LayerNormKernels::for_context(context));
        let entries: Vec<_> = (0..9)
            .map(|i| wgpu::BindGroupLayoutEntry {
                binding: i,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: if i >= 7 {
                        wgpu::BufferBindingType::Uniform
                    } else {
                        wgpu::BufferBindingType::Storage { read_only: i < 4 }
                    },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            })
            .collect();
        let element_layout = gpu.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("graph.element.layout"),
            entries: &entries,
        });
        let pipeline_layout = gpu.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("graph.element.pipeline_layout"),
            bind_group_layouts: &[&element_layout],
            push_constant_ranges: &[],
        });
        let module = gpu.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("graph.element.shader"),
            source: wgpu::ShaderSource::Wgsl(scalar_source().into()),
        });
        let pipeline = |entry| {
            Shared::new(
                gpu.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                    label: Some(entry),
                    layout: Some(&pipeline_layout),
                    module: &module,
                    entry_point: entry,
                    compilation_options: Default::default(),
                }),
            )
        };
        let delta_pipeline = forward[1].as_ref().map(|_| pipeline("delta"));
        let bias_pipeline = pipeline("bias_gradient");
        let element = |pipeline: &Shared<wgpu::ComputePipeline>,
                       mut p: Params,
                       ops: Option<[&wgpu::Buffer; 6]>,
                       single: bool|
         -> Result<Pass, TrainingError> {
            let grid = if single {
                [1, 1, 1]
            } else {
                groups(p.len as usize, &limits)?
            };
            p.groups_x = grid[0];
            let uniform = runtime::upload_slice(
                gpu,
                "graph.element.params",
                &[p],
                wgpu::BufferUsages::UNIFORM,
            )?;
            Ok(Pass {
                pipeline: pipeline.clone(),
                binding: ops.map(|ops| {
                    binding(
                        gpu,
                        &element_layout,
                        &[
                            ops[0],
                            ops[1],
                            ops[2],
                            ops[3],
                            ops[4],
                            ops[5],
                            &validation,
                            &uniform,
                            &step_config,
                        ],
                    )
                }),
                groups: grid,
                uniform,
            })
        };
        let params = |stage: usize, cols: usize, len: usize, gelu: bool| Params {
            rows: rows as u32,
            cols: cols as u32,
            len: len as u32,
            stage: stage as u32,
            stages,
            gelu: u32::from(gelu),
            groups_x: 0,
            partials: partial_count as u32,
        };
        let mut nodes = Vec::new();
        for (i, node) in definition.stages().iter().enumerate() {
            let input = activations.get(i);
            let output = activations.get(i + 1);
            let upstream = gradients.get(i + 1);
            nodes.push(match node {
                GraphStage::Linear { weight, bias, gelu } => {
                    let (w, b) = (*weight, *bias);
                    let (k, n) = (
                        definition.parameters()[w].shape[0],
                        definition.parameters()[w].shape[1],
                    );
                    let tape = gelu_tape(gpu, *gelu, rows * n)?;
                    let forward = matrix_pass(
                        gpu,
                        &matrix_layout,
                        forward[usize::from(*gelu)].as_ref().unwrap(),
                        MatrixPass {
                            shape: MatmulShape::new(rows, k, n)?,
                            tile,
                            stage: i as u32,
                            operands: input.zip(output).map(|(input, output)| {
                                [
                                    input,
                                    &parameters[w],
                                    output,
                                    &parameters[b],
                                    &unused_read,
                                    &unused_read,
                                ]
                            }),
                            validation: &validation,
                            tape: tape.as_ref().map_or(&unused_out, |t| &t.preactivation),
                        },
                    )?;
                    let mut backward = Vec::with_capacity(3 + usize::from(*gelu));
                    let delta = if let Some(tape) = &tape {
                        backward.push(element(
                            delta_pipeline.as_ref().expect("GELU pipeline"),
                            params(i, n, rows * n, true),
                            upstream.map(|seed| {
                                [
                                    &tape.preactivation,
                                    seed,
                                    &unused_read,
                                    &unused_read,
                                    &tape.delta,
                                    &unused_aux,
                                ]
                            }),
                            false,
                        )?);
                        Some(&tape.delta)
                    } else {
                        upstream
                    };
                    backward.extend([
                        matrix_pass(
                            gpu,
                            &matrix_layout,
                            dw.as_ref().unwrap(),
                            MatrixPass {
                                shape: MatmulShape::new(k, rows, n)?,
                                tile,
                                stage: i as u32,
                                operands: delta.filter(|_| mse).map(|delta| {
                                    [
                                        &activations[i],
                                        delta,
                                        &raw_gradients[w],
                                        &unused_read,
                                        &unused_read,
                                        &unused_read,
                                    ]
                                }),
                                validation: &validation,
                                tape: &unused_out,
                            },
                        )?,
                        element(
                            &bias_pipeline,
                            params(i, n, n, *gelu),
                            delta.filter(|_| mse).map(|delta| {
                                [
                                    delta,
                                    &unused_read,
                                    &unused_read,
                                    &unused_read,
                                    &raw_gradients[b],
                                    &unused_aux,
                                ]
                            }),
                            false,
                        )?,
                        matrix_pass(
                            gpu,
                            &matrix_layout,
                            dx.as_ref().unwrap(),
                            MatrixPass {
                                shape: MatmulShape::new(rows, n, k)?,
                                tile,
                                stage: i as u32,
                                operands: delta.zip(gradients.get(i)).map(
                                    |(delta, destination)| {
                                        [
                                            delta,
                                            &parameters[w],
                                            destination,
                                            &unused_read,
                                            &unused_read,
                                            &unused_read,
                                        ]
                                    },
                                ),
                                validation: &validation,
                                tape: &unused_out,
                            },
                        )?,
                    ]);
                    Node::Linear {
                        forward,
                        backward,
                        tape,
                    }
                }
                GraphStage::Pointwise { .. } | GraphStage::ToposResonator { .. } => {
                    let ids = node.pointwise_parameters().unwrap();
                    let mut layouts = vec![definition.layouts()[i].clone()];
                    for &id in ids {
                        layouts.push(
                            NdLayout::contiguous(&definition.parameters()[id].shape)
                                .map_err(TensorError::from)?,
                        );
                    }
                    let forward_plan = match node {
                        GraphStage::Pointwise { chain, .. } => {
                            PointwisePlan::new(device.clone(), chain.clone(), layouts)?
                        }
                        GraphStage::ToposResonator { kernel, .. } => {
                            PointwisePlan::topos_graph(device.clone(), *kernel, layouts, 0)?
                        }
                        _ => unreachable!("pointwise stage"),
                    };
                    let plan = Box::new(PointwiseVjpPlan::for_graph(forward_plan)?);
                    let inputs = input.map(|input| {
                        std::iter::once(input)
                            .chain(ids.iter().map(|&id| &parameters[id]))
                            .collect::<Vec<_>>()
                    });
                    let destinations = mse.then(|| {
                        std::iter::once(&gradients[i])
                            .chain(ids.iter().map(|&id| &raw_gradients[id]))
                            .collect::<Vec<_>>()
                    });
                    let workspace = Box::new(plan.prepare_into(
                        inputs.as_deref().zip(upstream),
                        destinations.as_deref(),
                        &empty_flags,
                        &pointwise_flags,
                    )?);
                    let forward = inputs.as_deref().zip(output).map(|(inputs, output)| {
                        plan.bind_forward(
                            &workspace,
                            inputs,
                            output,
                            &empty_flags,
                            &pointwise_flags,
                        )
                    });
                    Node::Pointwise {
                        plan,
                        workspace,
                        forward,
                        parameters: ids.to_vec(),
                    }
                }
                GraphStage::LayerNorm {
                    gain,
                    bias,
                    epsilon,
                } => {
                    let shape = LayerNormShape::new(
                        definition.layouts()[i].shape(),
                        &definition.parameters()[*gain].shape,
                    )
                    .map_err(TensorError::from)?;
                    let row_grid = normalization::groups(shape.rows, &limits)?;
                    let (col_grid, affine_pipeline) =
                        normalization::affine_schedule(shape, &limits)?;
                    let centered = runtime::empty_buffer::<[u32; 4]>(
                        gpu,
                        "graph.layer_norm.centered",
                        definition.layouts()[i].len(),
                        storage,
                    )?;
                    let row_stats = runtime::empty_buffer::<[u32; 8]>(
                        gpu,
                        "graph.layer_norm.row_stats",
                        shape.rows,
                        storage,
                    )?;
                    let make_params =
                        |label, groups_x, mut requested| -> Result<_, TrainingError> {
                            // Direct affine has a separate bias destination. Its packed
                            // beta offset is free to address the completion mask.
                            let beta_offset = if !mse && requested != 0 {
                                let slot = direct_slots[i][usize::from(requested != 1)];
                                requested |= LayerNormBackward::DIRECT_VISITS;
                                slot
                            } else {
                                0
                            };
                            Ok(runtime::upload_slice(
                                gpu,
                                label,
                                &[LayerNormParams {
                                    rows: shape.rows as u32,
                                    cols: shape.cols as u32,
                                    groups_x,
                                    requested,
                                    epsilon: *epsilon,
                                    scale: 1.0,
                                    beta_offset,
                                    flag_slot: i as u32,
                                }],
                                wgpu::BufferUsages::UNIFORM,
                            )?)
                        };
                    let forward_params =
                        make_params("graph.layer_norm.forward.params", row_grid[0], 0)?;
                    let input_params =
                        make_params("graph.layer_norm.input.params", row_grid[0], 1)?;
                    let affine_params = make_params(
                        "graph.layer_norm.affine.params",
                        col_grid[0],
                        2 | 4 | LayerNormBackward::SPLIT_AFFINE,
                    )?;
                    let kernels = layer_norm.as_ref().unwrap();
                    kernels.prepare_graph(shape.cols, Some(affine_pipeline));
                    let forward = input.zip(output).map(|(input, output)| {
                        normalization::bind(
                            gpu,
                            &kernels.forward_layout,
                            [
                                input,
                                &parameters[*gain],
                                &parameters[*bias],
                                &centered,
                                &row_stats,
                                output,
                                &validation,
                                &forward_params,
                            ],
                        )
                    });
                    Node::LayerNorm(Box::new(LayerNormNode {
                        forward,
                        backward: upstream.filter(|_| mse).map(|seed| {
                            LayerNormBackward::bind(
                                gpu,
                                kernels,
                                [&centered, &parameters[*gain], seed, &row_stats],
                                [&gradients[i], &raw_gradients[*gain], &raw_gradients[*bias]],
                                &unused_out,
                                &validation,
                                [&input_params, &affine_params],
                            )
                        }),
                        centered,
                        row_stats,
                        forward_params,
                        input_params,
                        affine_params,
                        row_grid,
                        col_grid,
                        affine_pipeline,
                        gain: *gain,
                        bias: *bias,
                        cols: shape.cols,
                    }))
                }
            });
        }
        let loss_params = params(count, 0, definition.output_layout().len(), false);
        let loss_passes = if mse {
            vec![
                element(
                    &pipeline("mse_partials"),
                    loss_params,
                    Some([
                        &activations[count],
                        &target,
                        &unused_read,
                        &unused_read,
                        &gradients[count],
                        &partials,
                    ]),
                    false,
                )?,
                element(
                    &pipeline("mse_reduce"),
                    loss_params,
                    Some([
                        &partials,
                        &unused_read,
                        &unused_read,
                        &unused_read,
                        &unused_out,
                        &loss,
                    ]),
                    true,
                )?,
            ]
        } else {
            Vec::new()
        };
        let mut update_passes = Vec::new();
        if training {
            let prepare = pipeline("prepare_parameter");
            let commit = pipeline("commit_sgd");
            for (id, p) in definition.parameters().iter().enumerate() {
                let owner = definition.parameter_owners()[id];
                let row_average = definition.module_compatible_row_average(id);
                update_passes.push(element(
                    &prepare,
                    params(owner, 0, p.values.len(), row_average),
                    Some([
                        &parameters[id],
                        &unused_read,
                        &raw_gradients[id],
                        &unused_read,
                        &candidates[id],
                        &effective_gradients[id],
                    ]),
                    false,
                )?);
            }
            update_passes.push(element(
                &pipeline("decide_sgd"),
                loss_params,
                Some([
                    &unused_read,
                    &unused_read,
                    &unused_read,
                    &unused_read,
                    &unused_out,
                    &unused_aux,
                ]),
                true,
            )?);
            for (id, p) in definition.parameters().iter().enumerate() {
                update_passes.push(element(
                    &commit,
                    params(definition.parameter_owners()[id], 0, p.values.len(), false),
                    Some([
                        &candidates[id],
                        &unused_read,
                        &unused_read,
                        &unused_read,
                        &parameters[id],
                        &unused_aux,
                    ]),
                    false,
                )?);
            }
        }
        let loss_pool = runtime::ReadbackPool::new::<u32>(context.clone(), count + 5)?;
        Ok(Self {
            definition,
            policy,
            activations,
            gradients,
            parameters,
            raw_gradients,
            effective_gradients,
            candidates,
            nodes,
            layer_norm,
            stage_resources: StageResources {
                matrix_layout,
                element_layout,
                empty_flags,
                unused_read,
                unused_out,
                unused_aux,
            },
            loss_passes,
            update_passes,
            target,
            validation,
            direct_visits: visits::DirectVisits::new(gpu, &pending)?,
            pointwise_flags,
            loss,
            step_config,
            loss_pool,
            batch_generation: 0,
            submitted_steps: 0,
            last_step: None,
            batch_sources: None,
            device,
        })
    }

    pub fn input_layout(&self) -> &NdLayout {
        self.definition.input_layout()
    }
    pub fn output_layout(&self) -> &NdLayout {
        self.definition.output_layout()
    }
    pub fn gradient_policy(&self) -> GraphGradientPolicy {
        self.policy
    }

    pub fn stage_count(&self) -> usize {
        self.definition.stages().len()
    }

    pub fn parameter_count(&self) -> usize {
        self.definition.parameters().len()
    }
    pub fn submitted_steps(&self) -> u64 {
        self.submitted_steps
    }
    pub fn batch_generation(&self) -> u64 {
        self.batch_generation
    }
    pub fn adapter_info(&self) -> &wgpu::AdapterInfo {
        self.device.runtime().adapter_info()
    }

    pub fn upload_batch(&mut self, input: &[f32], target: &[f32]) -> Result<(), TrainingError> {
        for (label, values, expected) in [
            ("input", input, self.input_layout().len()),
            ("target", target, self.output_layout().len()),
        ] {
            if values.len() != expected {
                return Err(DenseError::InputLength {
                    expected,
                    actual: values.len(),
                }
                .into());
            }
            if values.iter().any(|v| !v.is_finite()) {
                return Err(DenseError::NonFiniteInput(label).into());
            }
        }
        let generation = self
            .batch_generation
            .checked_add(1)
            .ok_or(TrainingError::Overflow)?;
        let queue = self.device.runtime().context().queue();
        queue.write_buffer(&self.activations[0], 0, bytemuck::cast_slice(input));
        queue.write_buffer(&self.target, 0, bytemuck::cast_slice(target));
        self.batch_generation = generation;
        self.last_step = None;
        self.batch_sources = None;
        Ok(())
    }

    pub fn upload_batch_tensors(
        &mut self,
        input: &ResidentTensor,
        target: &ResidentTensor,
    ) -> Result<(), TrainingError> {
        let context = self.device.runtime().context();
        input.require_context(context)?;
        target.require_context(context)?;
        if input.layout().shape() != self.input_layout().shape()
            || target.layout().shape() != self.output_layout().shape()
        {
            return Err(DenseError::InvalidLayout.into());
        }
        let generation = self
            .batch_generation
            .checked_add(1)
            .ok_or(TrainingError::Overflow)?;
        let input = input.contiguous()?;
        let target = target.contiguous()?;
        let mut encoder = context.device().create_command_encoder(&Default::default());
        encoder.copy_buffer_to_buffer(
            input.values(),
            0,
            &self.activations[0],
            0,
            self.input_layout().len() as u64 * 4,
        );
        encoder.copy_buffer_to_buffer(
            target.values(),
            0,
            &self.target,
            0,
            self.output_layout().len() as u64 * 4,
        );
        context.queue().submit(Some(encoder.finish()));
        self.batch_generation = generation;
        self.last_step = None;
        self.batch_sources = Some([input, target]);
        Ok(())
    }

    fn encode_passes(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        passes: &[Pass],
        timestamps: &mut PassTimestampCursor<'_>,
    ) {
        for chunk in passes.chunks(dispatches_per_pass(
            self.adapter_info().backend,
            passes.len(),
        )) {
            let mut compute = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("graph.training"),
                timestamp_writes: timestamps.next(),
            });
            for pass in chunk {
                pass.encode(&mut compute);
            }
        }
    }

    /// One submission, no readback: forward -> MSE -> all VJPs -> prepare/vote/commit.
    /// An enqueued attempt is not an accepted step until a guarded snapshot is read.
    pub fn step(&mut self, rate: f32) -> Result<u64, TrainingError> {
        let attempt = self.next_attempt(rate)?;
        self.write_rate(rate);
        let context = self.device.runtime().context();
        let mut encoder = context.device().create_command_encoder(&Default::default());
        self.encode_step(&mut encoder, &mut Default::default(), false);
        context.queue().submit(Some(encoder.finish()));
        self.mark_step(attempt);
        Ok(attempt)
    }

    fn next_attempt(&self, rate: f32) -> Result<u64, TrainingError> {
        SgdStep::new(rate).map_err(|_| TrainingError::LearningRate)?;
        if self.batch_generation == 0 {
            return Err(TrainingError::MissingBatch);
        }
        self.submitted_steps
            .checked_add(1)
            .ok_or(TrainingError::Overflow)
    }

    fn mark_step(&mut self, attempt: u64) {
        self.submitted_steps = attempt;
        self.last_step = Some(attempt);
    }

    fn write_rate(&self, rate: f32) {
        let context = self.device.runtime().context();
        context
            .queue()
            .write_buffer(&self.step_config, 0, bytemuck::bytes_of(&rate));
    }

    fn encode_step(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        timestamps: &mut PassTimestampCursor<'_>,
        split_layer_norm: bool,
    ) {
        encoder.clear_buffer(&self.validation, 0, None);
        encoder.clear_buffer(&self.pointwise_flags, 0, None);
        let n = self.nodes.len();
        if let Some([input, target]) = &self.batch_sources {
            encoder.copy_buffer_to_buffer(
                input.flags(),
                0,
                &self.validation,
                (n + 1) as u64 * 4,
                4,
            );
            encoder.copy_buffer_to_buffer(target.flags(), 0, &self.validation, n as u64 * 4, 4);
        }
        self.encode_forward(encoder, timestamps);
        self.encode_passes(encoder, &self.loss_passes, timestamps);
        self.encode_backward(encoder, timestamps, split_layer_norm);
        encoder.copy_buffer_to_buffer(
            &self.pointwise_flags,
            0,
            &self.validation,
            (n + 2) as u64 * 4,
            4,
        );
        self.encode_passes(encoder, &self.update_passes, timestamps);
    }

    fn encode_forward(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        timestamps: &mut PassTimestampCursor<'_>,
    ) {
        self.encode_forward_to(encoder, timestamps, None, None);
    }

    fn encode_forward_to(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        timestamps: &mut PassTimestampCursor<'_>,
        first: Option<&ForwardBinding>,
        terminal: Option<&ForwardBinding>,
    ) {
        // Clear only on a new forward, never when replaying a retained VJP.
        if self.layer_norm.is_some() {
            for node in &self.nodes {
                if let Node::LayerNorm(node) = node {
                    encoder.clear_buffer(&node.row_stats, 0, None);
                }
            }
        }
        // Forward has no intervening copies. Keep the loss/VJP/decision phases
        // separate: their copies and prepare/vote/commit ordering are unchanged.
        let width = forward_stages_per_pass(self.adapter_info().backend, self.nodes.len());
        for (chunk, nodes) in self.nodes.chunks(width).enumerate() {
            let mut compute = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("graph.training.forward"),
                timestamp_writes: timestamps.next(),
            });
            for (index, node) in nodes.iter().enumerate() {
                let stage = chunk * width + index;
                let binding = if stage + 1 == self.nodes.len() {
                    terminal
                } else if stage == 0 {
                    first
                } else {
                    None
                };
                match (node, binding) {
                    (Node::Linear { forward, .. }, None) => forward.encode(&mut compute),
                    (Node::Linear { forward, .. }, Some(ForwardBinding::Linear(binding))) => {
                        forward.encode_bound(&mut compute, binding);
                    }
                    (
                        Node::Pointwise {
                            plan,
                            forward: Some(forward),
                            ..
                        },
                        None,
                    )
                    | (Node::Pointwise { plan, .. }, Some(ForwardBinding::Pointwise(forward))) => {
                        plan.encode_forward_in_pass(&mut compute, forward);
                    }
                    (Node::LayerNorm(node), binding) => {
                        let binding = match binding {
                            Some(ForwardBinding::LayerNorm(binding)) => binding,
                            None => node.forward.as_ref().expect("fixed LayerNorm output"),
                            _ => unreachable!("prepared LayerNorm forward binding"),
                        };
                        self.layer_norm.as_ref().unwrap().encode_forward(
                            &mut compute,
                            binding,
                            node.row_grid,
                            node.cols,
                        );
                    }
                    _ => unreachable!("prepared boundary forward binding"),
                }
            }
        }
    }

    fn encode_backward(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        timestamps: &mut PassTimestampCursor<'_>,
        split_layer_norm: bool,
    ) {
        for (i, node) in self.nodes.iter().enumerate().rev() {
            match node {
                Node::Linear { backward, .. } => self.encode_passes(encoder, backward, timestamps),
                Node::Pointwise {
                    plan,
                    parameters,
                    workspace,
                    ..
                } => {
                    let gradients = std::iter::once(&self.gradients[i])
                        .chain(parameters.iter().map(|&id| &self.raw_gradients[id]));
                    plan.encode_prepared_with_timestamps(encoder, workspace, gradients, timestamps);
                }
                Node::LayerNorm(node) => {
                    let kernels = self.layer_norm.as_ref().unwrap();
                    let backward = node
                        .backward
                        .as_ref()
                        .expect("fixed LayerNorm destinations");
                    if split_layer_norm {
                        let mut compute =
                            encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                                label: Some("graph.layer_norm.backward.input.diagnostic"),
                                timestamp_writes: timestamps.next(),
                            });
                        compute.set_pipeline(kernels.input());
                        compute.set_bind_group(0, &backward.input, &[]);
                        compute.dispatch_workgroups(node.row_grid[0], node.row_grid[1], 1);
                        drop(compute);

                        let mut compute =
                            encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                                label: Some("graph.layer_norm.backward.affine.diagnostic"),
                                timestamp_writes: timestamps.next(),
                            });
                        compute.set_pipeline(kernels.affine(node.affine_pipeline));
                        compute.set_bind_group(0, &backward.affine, &[]);
                        compute.dispatch_workgroups(node.col_grid[0], node.col_grid[1], 1);
                    } else {
                        let mut compute =
                            encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                                label: Some("graph.layer_norm.backward"),
                                timestamp_writes: timestamps.next(),
                            });
                        compute.set_pipeline(kernels.input());
                        compute.set_bind_group(0, &backward.input, &[]);
                        compute.dispatch_workgroups(node.row_grid[0], node.row_grid[1], 1);
                        compute.set_pipeline(kernels.affine(node.affine_pipeline));
                        compute.set_bind_group(0, &backward.affine, &[]);
                        compute.dispatch_workgroups(node.col_grid[0], node.col_grid[1], 1);
                    }
                }
            }
        }
    }

    pub fn loss_snapshot(&self) -> Result<StepReadback, TrainingError> {
        let step = self.last_step.ok_or(TrainingError::StaleStep)?;
        Ok(StepReadback {
            raw: readback::capture(
                self.device.runtime().context(),
                &self.loss_pool,
                &[&self.loss, &self.validation],
            )?,
            stages: self.nodes.len() + 2,
            step,
            batch_generation: self.batch_generation,
        })
    }
    pub fn state_snapshot(&self) -> Result<GraphStateReadback, TrainingError> {
        let step = self.last_step.ok_or(TrainingError::StaleStep)?;
        let mut buffers = vec![
            &self.loss,
            &self.validation,
            &self.activations[self.nodes.len()],
            &self.gradients[0],
        ];
        for i in 0..self.parameters.len() {
            buffers.extend([
                &self.parameters[i],
                &self.raw_gradients[i],
                &self.effective_gradients[i],
            ]);
        }
        Ok(GraphStateReadback {
            raw: readback::capture_new(self.device.runtime().context(), &buffers)?,
            definition: self.definition.clone(),
            policy: self.policy,
            step,
            batch_generation: self.batch_generation,
        })
    }
    pub fn parameter_snapshot(&self) -> Result<GraphParameterReadback, TrainingError> {
        let raw = if self.parameters.is_empty() {
            None
        } else {
            Some(readback::capture_new(
                self.device.runtime().context(),
                &self.parameters.iter().collect::<Vec<_>>(),
            )?)
        };
        Ok(GraphParameterReadback {
            raw,
            definition: self.definition.clone(),
        })
    }
    pub fn prediction_tensor(&self) -> Result<ResidentTensor, TrainingError> {
        self.last_step.ok_or(TrainingError::StaleStep)?;
        Ok(self.device.capture(
            self.output_layout(),
            &self.activations[self.nodes.len()],
            &self.validation,
        )?)
    }
    pub fn input_gradient_tensor(&self) -> Result<ResidentTensor, TrainingError> {
        self.last_step.ok_or(TrainingError::StaleStep)?;
        Ok(self
            .device
            .capture(self.input_layout(), &self.gradients[0], &self.validation)?)
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn forward_pass_batching_preserves_browser_and_unmeasured_backends() {
        use super::forward_stages_per_pass;
        for count in [0, 1, 24, 4096] {
            assert_eq!(
                forward_stages_per_pass(wgpu::Backend::Metal, count),
                count.max(1)
            );
            for backend in [
                wgpu::Backend::BrowserWebGpu,
                wgpu::Backend::Empty,
                wgpu::Backend::Vulkan,
                wgpu::Backend::Dx12,
                wgpu::Backend::Gl,
            ] {
                assert_eq!(forward_stages_per_pass(backend, count), 1);
            }
        }
    }

    #[test]
    fn graph_parameter_shader_validates() {
        let module = naga::front::wgsl::parse_str(&super::scalar_source()).unwrap();
        naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::all(),
        )
        .validate(&module)
        .unwrap();
    }
}

#[cfg(all(test, not(target_arch = "wasm32")))]
#[path = "graph/layer_norm_tests.rs"]
mod layer_norm_tests;
