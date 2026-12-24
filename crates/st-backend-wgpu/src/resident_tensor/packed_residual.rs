//! Packed joins with one exact bit per value and a separate sticky error bit.
//! Both passes bind the shape in their types instead of consulting the same
//! transient layout descriptor and runtime array sizes.
use super::*;
use std::sync::OnceLock;

const MAX: usize = u32::BITS as usize - 1;

#[derive(Debug, Default)]
pub(super) struct Cache {
    pairs: [OnceLock<Box<Pair>>; MAX],
    #[cfg(all(test, not(target_arch = "wasm32")))]
    fault: OnceLock<tests::Fault>,
}

impl Cache {
    fn shader(&self, n: usize) -> String {
        #[cfg(all(test, not(target_arch = "wasm32")))]
        if let Some(&fault) = self.fault.get() {
            return tests::inject(n, fault);
        }
        source(n)
    }
}

#[derive(Debug)]
struct Pair {
    write: wgpu::ComputePipeline,
    check: wgpu::ComputePipeline,
}

fn source(n: usize) -> String {
    substitute_ops(
        include_str!("shaders/packed_residual.wgsl").replace("PACKED_WORDS", &format!("{n}u")),
    )
}

impl Pair {
    fn new(gpu: &wgpu::Device, shader: String) -> Self {
        let module = gpu.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("tensor.residual.packed"),
            source: wgpu::ShaderSource::Wgsl(shader.into()),
        });
        let pipeline = |entry_point| {
            gpu.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(entry_point),
                layout: None,
                module: &module,
                entry_point,
                compilation_options: Default::default(),
            })
        };
        Self {
            write: pipeline("write_sum"),
            check: pipeline("check_sum"),
        }
    }
}

fn exact(layout: &NdLayout, bytes: u64, flags: u64) -> bool {
    (1..=MAX).contains(&layout.len())
        && layout.offset() == 0
        && layout.is_contiguous()
        && bytes == layout.len() as u64 * 4
        && flags == 4
}

pub(super) struct Join<'a> {
    a: &'a ResidentTensor,
    b: &'a ResidentTensor,
}

impl<'a> Join<'a> {
    // Caller has already checked equal shapes and the shared context.
    pub(super) fn new(a: &'a ResidentTensor, b: &'a ResidentTensor) -> Option<Self> {
        [a, b]
            .iter()
            .all(|t| exact(t.layout(), t.values().size(), t.flags().size()))
            .then_some(Self { a, b })
    }

    pub(super) fn encode(
        self,
        encoder: &mut wgpu::CommandEncoder,
    ) -> Result<ResidentTensor, TensorError> {
        let Self { a, b } = self;
        let device = a.device();
        let gpu = device.runtime().context().device();
        let layout = NdLayout::contiguous(a.layout().shape())?;
        let n = layout.len();
        let limits = gpu.limits();
        for view in [a.layout(), b.layout(), &layout] {
            validate_view(view, n, &limits)?;
        }
        // This path always fits a single group but still respects the
        // device's dispatch limit, just like the layout-aware path.
        let [x, y, _] = grid(n, &limits)?;
        let values = runtime::empty_buffer::<f32>(
            gpu,
            "tensor.residual.packed.output",
            n,
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        )?;
        let (guard, producer) = visit_guard::VisitGuard::residual_pair(gpu, n)?;
        if !exact(&layout, values.size(), producer.size()) || guard.binding().size() != 4 {
            return Err(TensorError::StorageBounds);
        }
        let cache = &device.0.packed_residual;
        let pair = cache.pairs[n - 1].get_or_init(|| Box::new(Pair::new(gpu, cache.shader(n))));
        let mut dispatch = |pipeline: &wgpu::ComputePipeline, buffers: &[(u32, &wgpu::Buffer)]| {
            let entries: Vec<_> = buffers
                .iter()
                .map(|&(binding, buffer)| wgpu::BindGroupEntry {
                    binding,
                    resource: buffer.as_entire_binding(),
                })
                .collect();
            let group = gpu.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("tensor.residual.packed"),
                layout: &pipeline.get_bind_group_layout(0),
                entries: &entries,
            });
            let mut pass = encoder.begin_compute_pass(&Default::default());
            pass.set_pipeline(pipeline);
            pass.set_bind_group(0, &group, &[]);
            pass.dispatch_workgroups(x, y, 1);
        };
        dispatch(
            &pair.write,
            &[
                (0, a.values()),
                (1, b.values()),
                (2, &values),
                (4, a.flags()),
                (5, b.flags()),
                (6, &producer),
            ],
        );
        dispatch(
            &pair.check,
            &[
                (0, a.values()),
                (1, b.values()),
                (3, &values),
                (4, &producer),
                (6, guard.binding()),
            ],
        );
        guard.finish(encoder);
        Ok(device.finish_elementwise(layout, values, guard, Some(producer)))
    }
}

#[cfg(test)]
pub(super) mod tests;
