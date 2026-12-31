//! Immutable, device-local LayerNorm programs. Bindings, guard words and tapes
//! belong to their graph or operation, never to this cache.
use super::{guard_capture, source, Shared, WgpuContext};
use std::sync::OnceLock;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum Entry {
    Forward,
    ForwardNarrow,
    Statistics,
    StatisticsNarrow,
    CheckRows,
    Input,
    Affine64,
    Affine128,
    Affine,
    AffineTiled,
}

impl Entry {
    pub(super) fn forward(cols: usize) -> Self {
        if cols <= 32 {
            Self::ForwardNarrow
        } else {
            Self::Forward
        }
    }

    pub(super) fn statistics(cols: usize) -> Self {
        if cols <= 32 {
            Self::StatisticsNarrow
        } else {
            Self::Statistics
        }
    }

    pub(super) fn affine(index: usize) -> Self {
        [
            Self::Affine64,
            Self::Affine128,
            Self::Affine,
            Self::AffineTiled,
        ][index]
    }

    fn shader(self) -> (Direction, &'static str) {
        use Direction::*;
        match self {
            Self::Forward => (Rows, "forward"),
            Self::ForwardNarrow => (Rows, "forward_narrow"),
            Self::Statistics => (Rows, "statistics"),
            Self::StatisticsNarrow => (Rows, "statistics_narrow"),
            Self::CheckRows => (Rows, "check_rows"),
            Self::Input => (Gradients, "backward_input"),
            Self::Affine64 => (Gradients, "backward_affine_64"),
            Self::Affine128 => (Gradients, "backward_affine_128"),
            Self::Affine => (Gradients, "backward_affine"),
            Self::AffineTiled => (Gradients, "backward_affine_tiled"),
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum Direction {
    Rows,
    Gradients,
}

fn graph_entries(cols: usize, affine: Option<usize>) -> impl Iterator<Item = Entry> {
    [Entry::forward(cols), Entry::CheckRows].into_iter().chain(
        affine
            .into_iter()
            .flat_map(|i| [Entry::Input, Entry::affine(i)]),
    )
}

#[derive(Debug)]
struct Program {
    module: wgpu::ShaderModule,
    layout: wgpu::PipelineLayout,
}

pub(crate) type LayerNormCache = Shared<OnceLock<Shared<LayerNormKernels>>>;

#[derive(Debug)]
pub(crate) struct LayerNormKernels {
    pub(crate) forward_layout: wgpu::BindGroupLayout,
    pub(crate) backward_layout: wgpu::BindGroupLayout,
    pipelines: [OnceLock<wgpu::ComputePipeline>; 10],
    programs: [OnceLock<Program>; 2],
    guard: OnceLock<guard_capture::GuardCapture>,
    device: Shared<wgpu::Device>,
}

impl LayerNormKernels {
    pub(crate) fn for_context(context: &WgpuContext) -> Shared<Self> {
        context
            .layer_norm
            .get_or_init(|| Shared::new(Self::new(context.shared_device())))
            .clone()
    }

    fn new(device: Shared<wgpu::Device>) -> Self {
        let layout = |read_only_until| {
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("layer_norm.bindings"),
                entries: &(0..8)
                    .map(|binding| wgpu::BindGroupLayoutEntry {
                        binding,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Buffer {
                            ty: if binding == 7 {
                                wgpu::BufferBindingType::Uniform
                            } else {
                                wgpu::BufferBindingType::Storage {
                                    read_only: binding < read_only_until,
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
        Self {
            forward_layout: layout(3),
            backward_layout: layout(4),
            pipelines: Default::default(),
            programs: Default::default(),
            guard: OnceLock::new(),
            device,
        }
    }

    fn program(&self, direction: Direction) -> &Program {
        self.programs[direction as usize].get_or_init(|| {
            let (bindings, label, template) = match direction {
                Direction::Rows => (
                    &self.forward_layout,
                    "layer_norm.forward",
                    include_str!("../shaders/layer_norm.wgsl"),
                ),
                Direction::Gradients => (
                    &self.backward_layout,
                    "layer_norm.backward",
                    include_str!("../shaders/layer_norm_backward.wgsl"),
                ),
            };
            let layout = self
                .device
                .create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                    label: Some("layer_norm.layout"),
                    bind_group_layouts: &[bindings],
                    push_constant_ranges: &[],
                });
            let module = self
                .device
                .create_shader_module(wgpu::ShaderModuleDescriptor {
                    label: Some(label),
                    source: wgpu::ShaderSource::Wgsl(source(template).into()),
                });
            Program { module, layout }
        })
    }

    pub(super) fn pipeline(&self, entry: Entry) -> &wgpu::ComputePipeline {
        self.pipelines[entry as usize].get_or_init(|| {
            let (direction, entry_point) = entry.shader();
            let program = self.program(direction);
            self.device
                .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                    label: Some(entry_point),
                    layout: Some(&program.layout),
                    module: &program.module,
                    entry_point,
                    compilation_options: Default::default(),
                })
        })
    }

    // Prepare the exact graph footprint before pass encoding or timestamp capture.
    pub(crate) fn prepare_graph(&self, cols: usize, affine: Option<usize>) {
        for entry in graph_entries(cols, affine) {
            self.pipeline(entry);
        }
    }

    pub(crate) fn input(&self) -> &wgpu::ComputePipeline {
        self.pipeline(Entry::Input)
    }

    pub(crate) fn affine(&self, index: usize) -> &wgpu::ComputePipeline {
        self.pipeline(Entry::affine(index))
    }

    pub(super) fn guard(&self) -> &guard_capture::GuardCapture {
        self.guard
            .get_or_init(|| guard_capture::GuardCapture::new(&self.device))
    }
}

#[cfg(all(test, not(target_arch = "wasm32")))]
mod tests {
    use super::*;
    use crate::resident_tensor::normalization::{affine_schedule, LayerNormShape};

    #[test]
    fn graph_preparation_is_shape_specific() {
        use Entry::*;
        assert_eq!(
            graph_entries(32, None).collect::<Vec<_>>(),
            [ForwardNarrow, CheckRows]
        );
        assert_eq!(
            graph_entries(33, None).collect::<Vec<_>>(),
            [Forward, CheckRows]
        );
        assert_eq!(Entry::statistics(32), StatisticsNarrow);
        assert_eq!(Entry::statistics(33), Statistics);
        for (rows, cols, fwd, affine) in [
            (300, 16, ForwardNarrow, Affine),
            (32, 255, Forward, Affine),
            (32, 256, Forward, AffineTiled),
            (33, 16, ForwardNarrow, Affine64),
            (64, 32, ForwardNarrow, Affine64),
            (65, 33, Forward, Affine128),
            (128, 256, Forward, AffineTiled),
            (129, 256, Forward, Affine),
        ] {
            let shape = LayerNormShape::new(&[rows, cols], &[cols]).unwrap();
            let (_, index) = affine_schedule(shape, &wgpu::Limits::default()).unwrap();
            assert_eq!(
                graph_entries(cols, Some(index)).collect::<Vec<_>>(),
                [fwd, CheckRows, Input, affine]
            );
        }
    }

    // Count expanded call sites, not executed operations: include both branches
    // and one copy of each loop body. The caller validates the acyclic WGSL first.
    fn rounding_sites(m: &naga::Module, block: &naga::Block) -> usize {
        use naga::Statement;
        let sites = |b| rounding_sites(m, b);
        block
            .iter()
            .map(|s| match s {
                Statement::Call { function, .. } => {
                    let f = &m.functions[*function];
                    if f.name.as_deref() == Some("rounded_add_bits") {
                        1
                    } else {
                        sites(&f.body)
                    }
                }
                Statement::Block(b) => sites(b),
                Statement::If { accept, reject, .. } => sites(accept) + sites(reject),
                Statement::Loop {
                    body, continuing, ..
                } => sites(body) + sites(continuing),
                Statement::Switch { cases, .. } => cases.iter().map(|c| sites(&c.body)).sum(),
                _ => 0,
            })
            .sum()
    }

    fn validated(text: &str) -> naga::Module {
        let m = naga::front::wgsl::parse_str(text).unwrap();
        naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::empty(),
        )
        .validate(&m)
        .unwrap();
        m
    }

    // The total site count alone also drops if a necessary rounded operation
    // disappears. Check the two three-stage chains independently of that budget.
    fn has_three_stages(m: &naga::Module, name: &str, callee: &str) -> bool {
        use naga::{BinaryOperator, Expression as E, Literal, Statement as S};
        let f = m
            .functions
            .iter()
            .map(|(_, f)| f)
            .find(|f| f.name.as_deref() == Some(name))
            .unwrap();
        let expr = &f.expressions;
        let literal = |id, n| matches!(expr[id], E::Literal(Literal::U32(v)) if v == n);
        f.body.iter().any(|statement| {
            let S::Loop {
                body,
                continuing,
                break_if: None,
            } = statement
            else {
                return false;
            };
            let Some(S::If {
                condition,
                accept,
                reject,
            }) = body.iter().find(|s| !matches!(s, S::Emit(_)))
            else {
                return false;
            };
            if !accept.is_empty() || !matches!(&reject[..], [S::Break]) {
                return false;
            }
            let E::Binary {
                op: BinaryOperator::Less,
                left,
                right,
            } = expr[*condition]
            else {
                return false;
            };
            let E::Load { pointer } = expr[left] else {
                return false;
            };
            let E::LocalVariable(index) = expr[pointer] else {
                return false;
            };
            let zero = f.local_variables[index]
                .init
                .is_some_and(|id| literal(id, 0));
            let step = continuing.iter().any(|s| {
                let S::Store {
                    pointer: dst,
                    value,
                } = s
                else {
                    return false;
                };
                let E::Binary {
                    op: BinaryOperator::Add,
                    left,
                    right,
                } = expr[*value]
                else {
                    return false;
                };
                *dst == pointer
                    && matches!(expr[left], E::Load { pointer: p } if p == pointer)
                    && literal(right, 1)
            });
            let invokes = body.iter().any(|s| match s {
                S::Block(step) => step.iter().any(|s| {
                    matches!(s, S::Call { function, .. }
                    if m.functions[*function].name.as_deref() == Some(callee))
                }),
                _ => false,
            });
            zero && literal(right, 3) && step && invokes
        })
    }

    #[test]
    fn layer_norm_retains_three_rounded_steps_per_chain() {
        let text = source("ROUNDED_ADD\nWIDE_ARITHMETIC");
        let shader = validated(&text);
        for (name, callee, before, after) in [
            (
                "two_sum",
                "rounded_add",
                "rounded_add(lhs, rhs)",
                "lhs + rhs",
            ),
            ("two_sum", "rounded_add", "stage < 3u", "stage < 2u"),
            ("expansion_add", "two_sum", "k < 3u", "k < 2u"),
        ] {
            assert!(has_three_stages(&shader, name, callee), "{name}");
            let mutant = text.replacen(before, after, 1);
            assert_ne!(text, mutant);
            assert!(
                !has_three_stages(&validated(&mutant), name, callee),
                "{after}"
            );
        }
    }

    #[test]
    fn layer_norm_limits_compiler_expansion() {
        for (template, name) in [
            (include_str!("../shaders/layer_norm.wgsl"), "forward_narrow"),
            (
                include_str!("../shaders/layer_norm_backward.wgsl"),
                "backward_input",
            ),
        ] {
            let count = |shader: &naga::Module| {
                let entry = shader.entry_points.iter().find(|e| e.name == name).unwrap();
                rounding_sites(shader, &entry.function.body)
            };
            let baseline = template
                .replace(
                    "ROUNDED_ADD",
                    include_str!("../../shaders/rounded_add.wgsl"),
                )
                .replace("WIDE_ARITHMETIC", include!("../shaders/wide/general.rs"));
            let unrolled = count(&validated(&baseline));
            let compact = count(&validated(&source(template)));
            assert!(
                compact > 0 && compact * 3 < unrolled,
                "{name}: {compact} static rounded additions vs {unrolled} unrolled"
            );
        }
    }

    #[test]
    fn every_cached_entry_resolves_to_the_expected_compute_shader() {
        use Entry::*;
        let all = [
            (Forward, Direction::Rows, "forward"),
            (ForwardNarrow, Direction::Rows, "forward_narrow"),
            (Statistics, Direction::Rows, "statistics"),
            (StatisticsNarrow, Direction::Rows, "statistics_narrow"),
            (CheckRows, Direction::Rows, "check_rows"),
            (Input, Direction::Gradients, "backward_input"),
            (Affine64, Direction::Gradients, "backward_affine_64"),
            (Affine128, Direction::Gradients, "backward_affine_128"),
            (Affine, Direction::Gradients, "backward_affine"),
            (AffineTiled, Direction::Gradients, "backward_affine_tiled"),
        ];
        for (i, &(entry, direction, name)) in all.iter().enumerate() {
            assert_eq!(entry as usize, i);
            assert_eq!(entry.shader(), (direction, name));
        }
        for (direction, template) in [
            (Direction::Rows, include_str!("../shaders/layer_norm.wgsl")),
            (
                Direction::Gradients,
                include_str!("../shaders/layer_norm_backward.wgsl"),
            ),
        ] {
            let shader = validated(&source(template));
            let mut actual = shader
                .entry_points
                .iter()
                .map(|ep| {
                    assert_eq!(ep.stage, naga::ShaderStage::Compute);
                    ep.name.as_str()
                })
                .collect::<Vec<_>>();
            let mut expected = all
                .iter()
                .filter_map(|&(_, d, s)| (d == direction).then_some(s))
                .collect::<Vec<_>>();
            actual.sort_unstable();
            expected.sort_unstable();
            assert_eq!(actual, expected);
        }
    }

    #[test]
    #[ignore = "requires a real WebGPU adapter"]
    fn clones_share_only_the_selected_programs() {
        assert_eq!(
            std::env::var("SPIRALTORCH_RUN_WGPU_RUNTIME_TESTS").as_deref(),
            Ok("1"),
            "set SPIRALTORCH_RUN_WGPU_RUNTIME_TESTS=1 for the explicit GPU cache test"
        );
        let (runtime, _) = crate::runtime::ensure_default_runtime_blocking("norm.cache").unwrap();
        assert!(matches!(
            runtime.adapter_info().device_type,
            wgpu::DeviceType::IntegratedGpu | wgpu::DeviceType::DiscreteGpu
        ));
        let ctx = runtime.context();
        let isolated = WgpuContext::new(ctx.shared_device(), ctx.shared_queue());
        let other = WgpuContext::new(ctx.shared_device(), ctx.shared_queue());
        let cache = LayerNormKernels::for_context(&isolated);
        let clone = LayerNormKernels::for_context(&isolated.clone());
        assert!(Shared::ptr_eq(&cache, &clone));
        assert!(!Shared::ptr_eq(
            &cache,
            &LayerNormKernels::for_context(&other)
        ));
        let count = || {
            cache
                .pipelines
                .iter()
                .filter(|entry| entry.get().is_some())
                .count()
        };
        assert_eq!(count(), 0);
        cache.prepare_graph(16, None);
        assert_eq!(count(), 2);
        assert!(cache.programs[Direction::Gradients as usize]
            .get()
            .is_none());
        clone.prepare_graph(16, Some(2));
        cache.prepare_graph(16, Some(2));
        assert_eq!(count(), 4);
        assert!(cache.guard.get().is_none());
    }
}
