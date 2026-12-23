//! Resident causal metric score bias. Coordinates are not projected or clipped.
use super::pass_coverage::PassCoverage;
use super::*;
use st_kernel_contracts::euclidean::{EuclideanBiasError, EuclideanBiasSpec};
use st_kernel_contracts::fisher_rao::{FisherRaoBiasSpec, FisherRaoError};
use st_kernel_contracts::poincare::{PoincareBiasSpec, PoincareError};
use st_kernel_contracts::projective::{ProjectiveBiasSpec, ProjectiveError};
pub(super) mod fisher_chart;
mod pair_spec;
use pair_spec::PairSpec;

#[derive(Clone, Debug)]
pub struct ResidentPoincareBiasForward {
    spec: PoincareBiasSpec,
    tape: PairForward,
}

#[derive(Clone, Debug)]
pub struct ResidentEuclideanBiasForward {
    spec: EuclideanBiasSpec,
    tape: PairForward,
}

#[derive(Clone, Debug)]
pub struct ResidentFisherRaoBiasForward {
    spec: FisherRaoBiasSpec,
    tape: PairForward,
}

#[derive(Clone, Debug)]
pub struct ResidentProjectiveBiasForward {
    spec: ProjectiveBiasSpec,
    tape: PairForward,
}

#[derive(Clone, Debug)]
struct PairForward {
    spec: PairSpec,
    coordinates: ResidentTensor,
    raw_gain: ResidentTensor,
    cache: ResidentTensor,
    scores: ResidentTensor,
}

#[derive(Clone, Debug)]
pub struct ResidentPairBiasVjp {
    coordinates: ResidentTensor,
    raw_gain: ResidentTensor,
}

pub type ResidentPoincareBiasVjp = ResidentPairBiasVjp;

impl ResidentPairBiasVjp {
    pub fn coordinates(&self) -> &ResidentTensor {
        &self.coordinates
    }
    pub fn raw_gain(&self) -> &ResidentTensor {
        &self.raw_gain
    }
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct Params {
    batch: u32,
    steps: u32,
    cols: u32,
    heads: u32,
    coordinates: u32,
    pairs: u32,
    scores: u32,
    groups_x: u32,
    groups: u32,
    coordinates_offset: u32,
    gain_offset: u32,
    seed_offset: u32,
    curvature_magnitude: f32,
    distance_scale: f32,
    metric_kind: u32,
    root_gradient_offset: u32,
}

fn source() -> String {
    include_str!("shaders/poincare.wgsl")
        .replace("PASS_COVERAGE", include_str!("shaders/pass_coverage.wgsl"))
        .replace("FISHER_MATH", include_str!("shaders/fisher_math.wgsl"))
        .replace("FISHER_PAIR", include_str!("shaders/fisher_pair.wgsl"))
        .replace("ROUNDED_ADD", include_str!("../shaders/rounded_add.wgsl"))
        .replace(
            "WIDE_ARITHMETIC",
            include_str!("shaders/layer_norm_wide.wgsl"),
        )
        .replace("INVALID_TENSOR_FLAG", &format!("{INVALID_TENSOR_FLAG}u"))
}

#[derive(Debug)]
pub(super) struct PoincareKernels {
    layout: wgpu::BindGroupLayout,
    pairs: wgpu::ComputePipeline,
    scores: wgpu::ComputePipeline,
    pair_seeds: wgpu::ComputePipeline,
    coordinates_vjp: wgpu::ComputePipeline,
    fisher_logits_vjp: wgpu::ComputePipeline,
    gain_vjp: wgpu::ComputePipeline,
}

impl PoincareKernels {
    fn new(gpu: &wgpu::Device) -> Self {
        let layout = gpu.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("poincare.layout"),
            entries: &(0..=6)
                .map(|binding| wgpu::BindGroupLayoutEntry {
                    binding,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: if binding == 6 {
                            wgpu::BufferBindingType::Uniform
                        } else {
                            wgpu::BufferBindingType::Storage {
                                read_only: ![2, 4, 5].contains(&binding),
                            }
                        },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                })
                .collect::<Vec<_>>(),
        });
        let module = gpu.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("poincare.shader"),
            source: wgpu::ShaderSource::Wgsl(source().into()),
        });
        let pipeline_layout = gpu.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("poincare.pipeline"),
            bind_group_layouts: &[&layout],
            push_constant_ranges: &[],
        });
        let pipeline = |entry| {
            gpu.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(entry),
                layout: Some(&pipeline_layout),
                module: &module,
                entry_point: entry,
                compilation_options: Default::default(),
            })
        };
        Self {
            pairs: pipeline("prepare_pairs"),
            scores: pipeline("scores"),
            pair_seeds: pipeline("prepare_pair_seeds"),
            coordinates_vjp: pipeline("coordinates_vjp"),
            fisher_logits_vjp: pipeline("fisher_logits_vjp"),
            gain_vjp: pipeline("gain_vjp"),
            layout,
        }
    }
}

fn sizes(spec: impl Into<PairSpec>, limits: &wgpu::Limits) -> Result<(usize, usize), TensorError> {
    let spec = spec.into();
    if limits.max_storage_buffers_per_shader_stage < 6
        || limits.max_bindings_per_bind_group < 7
        || limits.max_uniform_buffers_per_shader_stage < 1
        || limits.max_uniform_buffer_binding_size < std::mem::size_of::<Params>() as u32
    {
        return Err(TensorError::Limit("Poincare bindings"));
    }
    let cache = spec
        .pairs_len()
        .checked_mul(16)
        .ok_or(PoincareError::Overflow)?;
    let mut gradients = spec
        .coordinates_len()
        .checked_add(spec.heads())
        .and_then(|len| spec.pairs_len().checked_mul(4)?.checked_add(len))
        .ok_or(PoincareError::Overflow)?;
    if matches!(spec, PairSpec::FisherRao(_)) {
        // A finite final logit VJP can have unrepresentable f32 root cotangents.
        // Keep far-root and already projected close-logit records separately.
        gradients = spec
            .coordinates_len()
            .checked_mul(8)
            .and_then(|n| gradients.checked_add(n))
            .ok_or(PoincareError::Overflow)?;
    }
    for count in [cache, gradients, spec.scores_len()] {
        storage_limit(count, limits)?;
    }
    for work in [
        spec.pairs_len(),
        spec.scores_len(),
        spec.coordinates_len(),
        spec.heads(),
    ] {
        grid(work, limits)?;
    }
    Ok((cache, gradients))
}

fn preflight(spec: PairSpec, tensors: &[&ResidentTensor]) -> Result<(usize, usize), TensorError> {
    let context = tensors[0].device.runtime().context();
    let limits = context.device().limits();
    for t in tensors {
        t.require_context(context)?;
        validate_view(&t.layout, (t.values().size() / 4) as usize, &limits)?;
    }
    sizes(spec, &limits)
}

fn params(spec: PairSpec) -> Params {
    let [batch, steps, cols] = spec.shape();
    Params {
        batch: batch as u32,
        steps: steps as u32,
        cols: cols as u32,
        heads: spec.heads() as u32,
        coordinates: spec.coordinates_len() as u32,
        pairs: spec.pairs_len() as u32,
        scores: spec.scores_len() as u32,
        groups_x: 0,
        groups: 0,
        coordinates_offset: 0,
        gain_offset: 0,
        seed_offset: 0,
        curvature_magnitude: match spec {
            PairSpec::Poincare(s) => -s.curvature(),
            PairSpec::Euclidean(_) | PairSpec::FisherRao(_) | PairSpec::Projective(_) => 0.,
        },
        distance_scale: match spec {
            PairSpec::Poincare(_) | PairSpec::FisherRao(_) | PairSpec::Projective(_) => 0.,
            PairSpec::Euclidean(s) => s.scale(),
        },
        metric_kind: match spec {
            PairSpec::Poincare(_) => 0,
            PairSpec::Euclidean(_) => 1,
            PairSpec::FisherRao(_) => 2,
            PairSpec::Projective(_) => 3,
        },
        root_gradient_offset: if matches!(spec, PairSpec::FisherRao(_)) {
            (spec.coordinates_len() + spec.heads() + 4 * spec.pairs_len()) as u32
        } else {
            0
        },
    }
}

// The optional Fisher chart and its pullback each own one invocation per
// row, not per coordinate. An absent pass occupies no coverage words.
fn fisher_rows(spec: PairSpec) -> usize {
    match spec {
        PairSpec::FisherRao(s) => s.shape()[0] * s.shape()[1],
        _ => 0,
    }
}

fn issue(pass: &mut wgpu::ComputePass<'_>, [x, y, _]: [u32; 3]) {
    pass.dispatch_workgroups(x, y, 1);
}

fn dispatch_metrics(
    device: &TensorDevice,
    encoder: &mut wgpu::CommandEncoder,
    kernels: &PoincareKernels,
    passes: &[(&wgpu::ComputePipeline, usize)],
    buffers: &[&wgpu::Buffer],
    mut p: Params,
    mut dispatch_work: impl FnMut(&mut wgpu::ComputePass<'_>, [u32; 3]),
) -> Result<(), TensorError> {
    let gpu = device.runtime().context().device();
    let limits = gpu.limits();
    // All multi-row grids use the device's full width. A single-row grid
    // never uses the stride. Each kernel still checks its own live extent.
    let largest = passes.iter().map(|&(_, n)| n).max().unwrap_or(0);
    let [width, _, groups] = grid(largest, &limits)?;
    p.groups_x = width;
    p.groups = groups;
    let uniform = runtime::upload_slice(gpu, "poincare.params", &[p], wgpu::BufferUsages::UNIFORM)?;
    let mut entries: Vec<_> = buffers
        .iter()
        .enumerate()
        .map(|(binding, b)| wgpu::BindGroupEntry {
            binding: binding as u32,
            resource: b.as_entire_binding(),
        })
        .collect();
    entries.push(wgpu::BindGroupEntry {
        binding: 6,
        resource: uniform.as_entire_binding(),
    });
    let group = gpu.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("poincare.bind"),
        layout: &kernels.layout,
        entries: &entries,
    });
    for &(pipeline, work) in passes {
        if work == 0 {
            continue;
        }
        let mut pass = encoder.begin_compute_pass(&Default::default());
        pass.set_pipeline(pipeline);
        pass.set_bind_group(0, &group, &[]);
        dispatch_work(&mut pass, grid(work, &limits)?);
    }
    Ok(())
}

impl ResidentTensor {
    /// Interleaved complex chart `[B,T,2*C]` -> anchored projective chord bias.
    /// Uses `u=(1,z)/sqrt(1+|z|^2)`, not a geodesic distance. The zero chart is
    /// regular; both endpoint VJPs stay resident. Future scores are zero, so
    /// the consumer must still apply a structural causal attention mask.
    pub fn causal_projective_bias(
        &self,
        raw_gain: &Self,
    ) -> Result<ResidentProjectiveBiasForward, TensorError> {
        let shape =
            <[usize; 3]>::try_from(self.layout.shape()).map_err(|_| ProjectiveError::Shape)?;
        if raw_gain.layout.shape().len() != 1 {
            return Err(ProjectiveError::Shape.into());
        }
        let spec = ProjectiveBiasSpec::new(shape, raw_gain.layout.shape()[0])?;
        Ok(ResidentProjectiveBiasForward {
            spec,
            tape: self.causal_pair_bias(raw_gain, spec.into())?,
        })
    }

    /// Rowwise logits -> sqrt(softmax) -> squared categorical Fisher-Rao bias.
    /// Both endpoint and simplex-map derivatives remain resident. Future scores
    /// are zero; the consumer must still apply a structural causal mask.
    pub fn causal_fisher_rao_bias(
        &self,
        raw_gain: &Self,
    ) -> Result<ResidentFisherRaoBiasForward, TensorError> {
        let shape =
            <[usize; 3]>::try_from(self.layout.shape()).map_err(|_| FisherRaoError::Shape)?;
        if raw_gain.layout.shape().len() != 1 {
            return Err(FisherRaoError::Shape.into());
        }
        let spec = FisherRaoBiasSpec::new(shape, raw_gain.layout.shape()[0])?;
        let tape = self.causal_pair_bias(raw_gain, spec.into())?;
        Ok(ResidentFisherRaoBiasForward { spec, tape })
    }

    /// `[B,T,C]` open-ball coordinates and `[H]` gains -> `[B,H,T,T]` bias.
    /// Future bias is zero, not -infinity: still apply a structural causal mask.
    pub fn causal_poincare_bias(
        &self,
        raw_gain: &Self,
        curvature: f32,
    ) -> Result<ResidentPoincareBiasForward, TensorError> {
        let shape =
            <[usize; 3]>::try_from(self.layout.shape()).map_err(|_| PoincareError::Shape)?;
        if raw_gain.layout.shape().len() != 1 {
            return Err(PoincareError::Shape.into());
        }
        let spec = PoincareBiasSpec::new(shape, raw_gain.layout.shape()[0], curvature)?;
        Ok(ResidentPoincareBiasForward {
            spec,
            tape: self.causal_pair_bias(raw_gain, spec.into())?,
        })
    }

    /// `-softplus(raw_gain[h]) * scale * ||x_q - x_k||^2` for k <= q.
    /// Future entries are zero, not a replacement for a causal attention mask.
    pub fn causal_euclidean_bias(
        &self,
        raw_gain: &Self,
        scale: f32,
    ) -> Result<ResidentEuclideanBiasForward, TensorError> {
        let shape =
            <[usize; 3]>::try_from(self.layout.shape()).map_err(|_| EuclideanBiasError::Shape)?;
        if raw_gain.layout.shape().len() != 1 {
            return Err(EuclideanBiasError::Shape.into());
        }
        let spec = EuclideanBiasSpec::new(shape, raw_gain.layout.shape()[0], scale)?;
        Ok(ResidentEuclideanBiasForward {
            spec,
            tape: self.causal_pair_bias(raw_gain, spec.into())?,
        })
    }

    fn causal_pair_bias(
        &self,
        raw_gain: &Self,
        spec: PairSpec,
    ) -> Result<PairForward, TensorError> {
        self.pair_with_dispatch(raw_gain, spec, issue)
    }

    fn pair_with_dispatch(
        &self,
        raw_gain: &Self,
        spec: PairSpec,
        mut dispatch_work: impl FnMut(&mut wgpu::ComputePass<'_>, [u32; 3]),
    ) -> Result<PairForward, TensorError> {
        let (cache_len, _) = preflight(spec, &[self, raw_gain])?;
        let device = &self.device;
        let context = device.runtime().context();
        let mut encoder = context.device().create_command_encoder(&Default::default());
        let packed = self.contiguous_into(&mut encoder)?;
        let gain = raw_gain.contiguous_into(&mut encoder)?;
        let rows = fisher_rows(spec);
        let coverage = PassCoverage::new(
            device,
            &mut encoder,
            [self, raw_gain, &packed, &gain].into_iter(),
            &[rows, spec.pairs_len(), spec.scores_len()],
        )?;
        let coordinates = if rows != 0 {
            fisher_chart::roots_into(&packed, &mut encoder, &coverage, &mut dispatch_work)?
        } else {
            packed
        };
        let kernels = device
            .0
            .poincare
            .get_or_init(|| PoincareKernels::new(context.device()));
        let passes = [
            (&kernels.pairs, spec.pairs_len()),
            (&kernels.scores, spec.scores_len()),
        ];
        let cache = device.allocate_output_with_guard(
            &NdLayout::contiguous(&[cache_len])?,
            Some(coverage.validity.clone()),
        )?;
        let scores = device.allocate_output_with_guard(
            &NdLayout::contiguous(&spec.score_shape())?,
            Some(coverage.validity.clone()),
        )?;
        let mut p = params(spec);
        p.coordinates_offset = coordinates.layout.offset() as u32;
        p.gain_offset = gain.layout.offset() as u32;
        let buffers = [
            coordinates.values(),
            gain.values(),
            cache.values(),
            gain.values(),
            scores.values(),
            &coverage.flags,
        ];
        dispatch_metrics(
            device,
            &mut encoder,
            kernels,
            &passes,
            &buffers,
            p,
            dispatch_work,
        )?;
        let coordinates = ResidentTensor {
            validation: Some(coverage.validity.clone()),
            ..coordinates
        };
        let raw_gain = ResidentTensor {
            validation: Some(coverage.validity.clone()),
            ..gain
        };
        coverage.finish(device, &mut encoder);
        context.queue().submit(Some(encoder.finish()));
        Ok(PairForward {
            spec,
            coordinates,
            raw_gain,
            cache,
            scores,
        })
    }
}

impl ResidentPoincareBiasForward {
    pub fn scores(&self) -> &ResidentTensor {
        &self.tape.scores
    }
    pub fn spec(&self) -> PoincareBiasSpec {
        self.spec
    }
    pub fn backward(&self, seed: &ResidentTensor) -> Result<ResidentPoincareBiasVjp, TensorError> {
        self.tape.backward(seed)
    }
}

impl ResidentEuclideanBiasForward {
    pub fn scores(&self) -> &ResidentTensor {
        &self.tape.scores
    }
    pub fn spec(&self) -> EuclideanBiasSpec {
        self.spec
    }
    pub fn backward(&self, seed: &ResidentTensor) -> Result<ResidentPairBiasVjp, TensorError> {
        self.tape.backward(seed)
    }
}

impl ResidentFisherRaoBiasForward {
    pub fn scores(&self) -> &ResidentTensor {
        &self.tape.scores
    }
    pub fn spec(&self) -> FisherRaoBiasSpec {
        self.spec
    }
    pub fn backward(&self, seed: &ResidentTensor) -> Result<ResidentPairBiasVjp, TensorError> {
        self.tape.backward(seed)
    }
}

impl ResidentProjectiveBiasForward {
    pub fn scores(&self) -> &ResidentTensor {
        &self.tape.scores
    }
    pub fn spec(&self) -> ProjectiveBiasSpec {
        self.spec
    }
    pub fn backward(&self, seed: &ResidentTensor) -> Result<ResidentPairBiasVjp, TensorError> {
        self.tape.backward(seed)
    }
}

impl PairForward {
    fn backward(&self, seed: &ResidentTensor) -> Result<ResidentPairBiasVjp, TensorError> {
        self.backward_with_dispatch(seed, issue)
    }

    fn backward_with_dispatch(
        &self,
        seed: &ResidentTensor,
        dispatch_work: impl FnMut(&mut wgpu::ComputePass<'_>, [u32; 3]),
    ) -> Result<ResidentPairBiasVjp, TensorError> {
        let s = self.spec;
        if seed.layout.shape() != s.score_shape() {
            return Err(match s {
                PairSpec::Poincare(_) => PoincareError::Length.into(),
                PairSpec::Euclidean(_) => EuclideanBiasError::Length.into(),
                PairSpec::FisherRao(_) => FisherRaoError::Length.into(),
                PairSpec::Projective(_) => ProjectiveError::Length.into(),
            });
        }
        let (_, len) = preflight(s, &[&self.scores, seed])?;
        let device = &self.scores.device;
        let context = device.runtime().context();
        let mut encoder = context.device().create_command_encoder(&Default::default());
        let packed_seed = seed.contiguous_into(&mut encoder)?;
        let kernels = device
            .0
            .poincare
            .get()
            .expect("Poincare forward compiled kernels");
        // Each pullback owns its scratch and its receipts, never the tape's.
        let passes = [
            (&kernels.pair_seeds, s.pairs_len()),
            (&kernels.coordinates_vjp, s.coordinates_len()),
            (&kernels.gain_vjp, s.heads()),
            (&kernels.fisher_logits_vjp, fisher_rows(s)),
        ];
        let coverage = PassCoverage::new(
            device,
            &mut encoder,
            [seed, &packed_seed, &self.scores].into_iter(),
            &passes.map(|(_, work)| work),
        )?;
        let packed = device.allocate_output_with_guard(
            &NdLayout::contiguous(&[len])?,
            Some(coverage.validity.clone()),
        )?;
        let mut p = params(s);
        p.coordinates_offset = self.coordinates.layout.offset() as u32;
        p.gain_offset = self.raw_gain.layout.offset() as u32;
        p.seed_offset = packed_seed.layout.offset() as u32;
        let buffers = [
            self.coordinates.values(),
            self.raw_gain.values(),
            self.cache.values(),
            packed_seed.values(),
            packed.values(),
            &coverage.flags,
        ];
        dispatch_metrics(
            device,
            &mut encoder,
            kernels,
            &passes,
            &buffers,
            p,
            dispatch_work,
        )?;
        coverage.finish(device, &mut encoder);
        context.queue().submit(Some(encoder.finish()));
        Ok(ResidentPairBiasVjp {
            coordinates: packed
                .narrow(0, 0, s.coordinates_len())?
                .reshape(&s.shape())?,
            raw_gain: packed.narrow(0, s.coordinates_len(), s.heads())?,
        })
    }
}

#[cfg(all(test, not(target_arch = "wasm32")))]
mod tests;
