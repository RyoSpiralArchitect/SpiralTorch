//! Freeze all checked NN stage flags without copying the result values.
use super::*;

#[derive(Debug)]
pub(crate) struct GuardCapture {
    layout: wgpu::BindGroupLayout,
    pipeline: wgpu::ComputePipeline,
}

impl GuardCapture {
    pub(crate) fn new(gpu: &wgpu::Device) -> Self {
        let entries: Vec<_> = (0..2)
            .map(|binding| wgpu::BindGroupLayoutEntry {
                binding,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage {
                        read_only: binding == 0,
                    },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            })
            .collect();
        let layout = gpu.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("graph.guard_capture.bindings"),
            entries: &entries,
        });
        let pipeline_layout = gpu.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("graph.guard_capture.layout"),
            bind_group_layouts: &[&layout],
            push_constant_ranges: &[],
        });
        let module = gpu.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("graph.guard_capture.shader"),
            source: wgpu::ShaderSource::Wgsl(
                include_str!("../shaders/graph_guard_capture.wgsl")
                    .replace("INVALID_TENSOR_FLAG", &format!("{INVALID_TENSOR_FLAG}u"))
                    .into(),
            ),
        });
        let pipeline = gpu.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("graph.guard_capture.pipeline"),
            layout: Some(&pipeline_layout),
            module: &module,
            entry_point: "main",
            compilation_options: Default::default(),
        });
        Self { layout, pipeline }
    }

    pub(crate) fn bind(
        &self,
        gpu: &wgpu::Device,
        upstream: &wgpu::Buffer,
        destination: &wgpu::Buffer,
    ) -> wgpu::BindGroup {
        self.bind_prefix(gpu, upstream, upstream.size(), destination)
    }

    pub(crate) fn bind_prefix(
        &self,
        gpu: &wgpu::Device,
        upstream: &wgpu::Buffer,
        bytes: u64,
        destination: &wgpu::Buffer,
    ) -> wgpu::BindGroup {
        assert!(bytes > 0 && bytes.is_multiple_of(4) && bytes <= upstream.size());
        gpu.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("graph.guard_capture"),
            layout: &self.layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                        buffer: upstream,
                        offset: 0,
                        size: wgpu::BufferSize::new(bytes),
                    }),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: destination.as_entire_binding(),
                },
            ],
        })
    }

    /// Upstream stages have finished; this output version is not externally
    /// visible yet. atomicStore overwrites a recycled destination's entire guard.
    pub(crate) fn encode_in_pass<'a>(
        &'a self,
        pass: &mut wgpu::ComputePass<'a>,
        binding: &'a wgpu::BindGroup,
    ) {
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, binding, &[]);
        pass.dispatch_workgroups(1, 1, 1);
    }
}
