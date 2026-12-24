//! Class-last resident cross entropy; ordinary Loss semantics, no host labels.
use super::*;
use st_kernel_contracts::classification::{ClassReduction, CrossEntropySpec};

fn classification_shader() -> String {
    format!(
        "{}\n{}\n{}",
        include_str!("../shaders/rounded_add.wgsl"),
        include_str!("shaders/cross_entropy.wgsl"),
        visit_guard::WGSL,
    )
    .replace("INVALID_TENSOR_FLAG", &format!("{INVALID_TENSOR_FLAG}u"))
}

fn guard_shader() -> String {
    include_str!("shaders/cross_entropy_guard.wgsl")
        .replace("INVALID_TENSOR_FLAG", &format!("{INVALID_TENSOR_FLAG}u"))
}

#[derive(Debug)]
pub(super) struct ClassificationKernels {
    layout: wgpu::BindGroupLayout,
    labels: wgpu::ComputePipeline,
    rows: wgpu::ComputePipeline,
    reduce: wgpu::ComputePipeline,
    guard: wgpu::ComputePipeline,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct Params {
    rows: u32,
    classes: u32,
    row_groups_x: u32,
    label_groups_x: u32,
    reduction: u32,
    ignore_enabled: u32,
    ignore: f32,
    smoothing: f32,
    uniform_mass: f32,
    target_adjustment: f32,
    nll_m: f32,
    nll_e: i32,
    uniform_m: f32,
    uniform_e: i32,
    pad0: u32,
    pad1: u32,
}

// Disjoint visits for label groups, individual rows and the optional reduction.
// The mask buffer needs at most rows.max(1) words, covered by storage_limit.
fn pending_validation(rows: u32, reduction: ClassReduction) -> Result<Vec<u32>, TensorError> {
    let visits = rows
        .checked_add(rows.div_ceil(256))
        .and_then(|n| n.checked_add(u32::from(reduction != ClassReduction::None)))
        .ok_or(TensorError::Limit("cross entropy visits"))?;
    Ok(if visits == 0 {
        vec![0] // Empty, unreduced loss has no logical work.
    } else {
        visit_guard::mask_words(visits)
    })
}

struct LossPasses {
    labels: [u32; 2],
    rows: [u32; 2],
    reduce: bool,
    capture: bool,
    #[cfg(test)]
    repeat_labels: bool,
    #[cfg(test)]
    repeat_rows: bool,
}

impl ClassificationKernels {
    fn new(device: &wgpu::Device) -> Self {
        let entries: Vec<_> = (0..8)
            .map(|binding| wgpu::BindGroupLayoutEntry {
                binding,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: if binding == 7 {
                        wgpu::BufferBindingType::Uniform
                    } else {
                        wgpu::BufferBindingType::Storage {
                            read_only: binding < 2,
                        }
                    },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            })
            .collect();
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("loss.ce.bindings"),
            entries: &entries,
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("loss.ce.layout"),
            bind_group_layouts: &[&layout],
            push_constant_ranges: &[],
        });
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("loss.ce.shader"),
            source: wgpu::ShaderSource::Wgsl(classification_shader().into()),
        });
        let pipeline = |entry_point| {
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(entry_point),
                layout: Some(&pipeline_layout),
                module: &module,
                entry_point,
                compilation_options: Default::default(),
            })
        };
        Self {
            labels: pipeline("count_labels"),
            rows: pipeline("classify_rows"),
            reduce: pipeline("reduce_loss"),
            guard: device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("loss.ce.guard"),
                layout: None,
                module: &device.create_shader_module(wgpu::ShaderModuleDescriptor {
                    label: Some("loss.ce.guard"),
                    source: wgpu::ShaderSource::Wgsl(guard_shader().into()),
                }),
                entry_point: "publish",
                compilation_options: Default::default(),
            }),
            layout,
        }
    }
}

impl ResidentTensor {
    /// Integer labels use the same finite f32/i64 transport as ordinary st-nn.
    /// None returns sample axes plus one and uses the ordinary all-ones loss seed.
    /// Value/gradient share a whole-loss guard; invalid GPU labels reject both.
    pub fn cross_entropy_with_logits(
        &self,
        target: &Self,
        spec: CrossEntropySpec,
    ) -> Result<loss::ResidentLoss, TensorError> {
        self.cross_entropy_with_passes(target, spec, |_| {})
    }

    fn cross_entropy_with_passes(
        &self,
        target: &Self,
        spec: CrossEntropySpec,
        adjust: impl FnOnce(&mut LossPasses),
    ) -> Result<loss::ResidentLoss, TensorError> {
        let context = self.device.runtime().context();
        target.require_context(context)?;
        let (rows, classes, output_shape) =
            spec.shapes(self.layout.shape(), target.layout.shape())?;
        let gpu = context.device();
        let limits = gpu.limits();
        if limits.max_bindings_per_bind_group < 8
            || limits.max_uniform_buffers_per_shader_stage < 1
            || limits.max_uniform_buffer_binding_size < 64
            || limits.max_compute_workgroup_storage_size < 2048
        {
            return Err(TensorError::Limit("cross entropy pipeline"));
        }
        storage_limit(rows, &limits)?;
        let label_grid = grid(rows, &limits)?;
        let row_x = (rows.max(1) as u32).min(limits.max_compute_workgroups_per_dimension);
        let row_y = (rows.max(1) as u32).div_ceil(row_x.max(1));
        if row_x == 0 || row_y > limits.max_compute_workgroups_per_dimension {
            return Err(TensorError::Limit("cross entropy rows"));
        }
        let kernels = self
            .device
            .0
            .classification
            .get_or_init(|| ClassificationKernels::new(gpu));
        let mut encoder = gpu.create_command_encoder(&Default::default());
        let prediction = self.contiguous_into(&mut encoder)?;
        let target = target.contiguous_into(&mut encoder)?;
        let usage = wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC;
        // Until the final capture runs, neither a zero loss nor a zero seed
        // can be distinguished from a fresh allocation.
        let pending = runtime::upload_slice(gpu, "loss.ce.guard", &[INVALID_TENSOR_FLAG], usage)?;
        let gradient = self
            .device
            .allocate_output_with_guard(&self.layout, Some(Shared::new(pending)))?;
        let output_layout = NdLayout::contiguous(&output_shape)?;
        let value = ResidentTensor {
            storage: Shared::new(Storage {
                residual: None,
                values: runtime::empty_buffer::<f32>(
                    gpu,
                    "loss.ce.value",
                    output_layout.len().max(1),
                    usage,
                )?,
                flags: gradient.storage.flags.clone(),
            }),
            layout: output_layout,
            device: self.device.clone(),
            validation: None,
        };
        let row_loss = runtime::empty_buffer::<f32>(
            gpu,
            "loss.ce.rows",
            rows.max(1),
            wgpu::BufferUsages::STORAGE,
        )?;
        let active = runtime::empty_buffer::<u32>(
            gpu,
            "loss.ce.active",
            1,
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        )?;
        let flags = runtime::upload_slice(
            gpu,
            "loss.ce.visits",
            &pending_validation(rows as u32, spec.reduction())?,
            usage,
        )?;
        // A missing publication must not look like the normalized invalid
        // bit that a graph prediction can actually supply.
        let validation = runtime::upload_slice(gpu, "loss.ce.validation", &[u32::MAX; 3], usage)?;
        let ignore = spec.ignore_transport();
        let nll = spec.nll_scale();
        let uniform = spec.uniform_scale(classes)?;
        let params = runtime::upload_slice(
            gpu,
            "loss.ce.params",
            &[Params {
                rows: rows as u32,
                classes: classes as u32,
                row_groups_x: row_x,
                label_groups_x: label_grid[0],
                reduction: spec.reduction() as u32,
                ignore_enabled: u32::from(ignore.is_some()),
                ignore: ignore.unwrap_or(0.),
                smoothing: spec.smoothing() as f32,
                uniform_mass: (spec.smoothing() / classes as f64) as f32,
                target_adjustment: (spec.smoothing() * (1. - 1. / classes as f64)) as f32,
                nll_m: nll.mantissa,
                nll_e: nll.exponent,
                uniform_m: uniform.mantissa,
                uniform_e: uniform.exponent,
                pad0: 0,
                pad1: 0,
            }],
            wgpu::BufferUsages::UNIFORM,
        )?;
        let buffers = [
            prediction.values(),
            target.values(),
            gradient.values(),
            &row_loss,
            value.values(),
            &active,
            &flags,
            &params,
        ];
        let entries: Vec<_> = buffers
            .iter()
            .enumerate()
            .map(|(i, buffer)| wgpu::BindGroupEntry {
                binding: i as u32,
                resource: buffer.as_entire_binding(),
            })
            .collect();
        let bind = gpu.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("loss.ce"),
            layout: &kernels.layout,
            entries: &entries,
        });
        encoder.clear_buffer(&active, 0, None);
        let mut passes = LossPasses {
            labels: [label_grid[0], label_grid[1]],
            rows: [row_x, row_y],
            reduce: spec.reduction() != ClassReduction::None,
            capture: true,
            #[cfg(test)]
            repeat_labels: false,
            #[cfg(test)]
            repeat_rows: false,
        };
        adjust(&mut passes);
        for (pipeline, [x, y]) in [
            (&kernels.labels, passes.labels),
            (&kernels.rows, passes.rows),
            (&kernels.reduce, [u32::from(passes.reduce), 1]),
        ] {
            if x == 0 || y == 0 {
                continue;
            }
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("loss.ce"),
                timestamp_writes: None,
            });
            pass.set_pipeline(pipeline);
            pass.set_bind_group(0, &bind, &[]);
            pass.dispatch_workgroups(x, y, 1);
            #[cfg(test)]
            if (passes.repeat_labels && std::ptr::eq(pipeline, &kernels.labels))
                || (passes.repeat_rows && std::ptr::eq(pipeline, &kernels.rows))
            {
                pass.dispatch_workgroups(1, 1, 1);
            }
        }
        if passes.capture {
            // Read the same single-word guards that contiguous_into prepared.
            // One invocation records the three raw words and publishes their
            // decision; no blit of a guard through an intermediate buffer.
            let sources = [
                &flags,
                prediction.flags(),
                target.flags(),
                &validation,
                gradient.flags(),
            ];
            let guard = gpu.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("loss.ce.guard"),
                layout: &kernels.guard.get_bind_group_layout(0),
                entries: &std::array::from_fn::<_, 5, _>(|i| wgpu::BindGroupEntry {
                    binding: i as u32,
                    resource: sources[i].as_entire_binding(),
                }),
            });
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("loss.ce.guard"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&kernels.guard);
            pass.set_bind_group(0, &guard, &[]);
            pass.dispatch_workgroups(1, 1, 1);
        }
        context.queue().submit(Some(encoder.finish()));
        Ok(loss::ResidentLoss {
            value,
            prediction_gradient: gradient,
            ce_guards: Some(Shared::new(validation)),
        })
    }
}

#[cfg(all(test, not(target_arch = "wasm32")))]
mod tests;
