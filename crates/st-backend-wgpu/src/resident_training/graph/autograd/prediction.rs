//! Versioned terminal producers, without a prediction-value capture/copy.
use super::*;
use crate::resident_tensor::normalization;
use crate::resident_tensor::{capture::retention_limit, guard_capture::GuardCapture};

struct Version {
    tensor: ResidentTensor,
    forward: Option<ForwardBinding>,
    guard: wgpu::BindGroup,
}

pub(super) struct PredictionOutputs {
    versions: Vec<Version>,
    limit: usize,
    guard: GuardCapture,
    #[cfg(test)]
    allocations: usize,
    #[cfg(test)]
    reuses: usize,
}

impl ResidentGraphAutograd {
    /// Only uploads and explicit copies need a persistent input destination.
    /// Its address remains stable if later forwards switch to borrowed inputs.
    pub(super) fn prepare_input_slot(&mut self) -> Result<(), TrainingError> {
        let g = &mut self.graph;
        if g.activations.input.is_some() {
            return Ok(());
        }
        let input = runtime::empty_buffer::<f32>(
            g.device.runtime().context().device(),
            "graph.activation",
            g.input_layout().len(),
            wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_SRC
                | wgpu::BufferUsages::COPY_DST,
        )?;
        // For one stage, the version already binds both ends together.
        if g.nodes.len() > 1 {
            let binding = PredictionOutputs::bind(g, 0, &input, &g.activations[1]);
            match (&mut g.nodes[0], binding) {
                (Node::Linear { forward, .. }, ForwardBinding::Linear(b)) => {
                    forward.binding = Some(b);
                }
                (Node::LayerNorm(node), ForwardBinding::LayerNorm(b)) => {
                    node.forward = Some(b);
                }
                (
                    Node::Pointwise {
                        forward,
                        plan,
                        workspace,
                        parameters,
                    },
                    ForwardBinding::Pointwise(b),
                ) => {
                    *forward = Some(b);
                    let inputs: Vec<_> = std::iter::once(&input)
                        .chain(parameters.iter().map(|&id| &g.parameters[id]))
                        .collect();
                    plan.bind_fixed_inputs(
                        workspace,
                        &inputs,
                        &g.gradients[1],
                        &g.stage_resources.empty_flags,
                        &g.pointwise_flags,
                    );
                }
                _ => unreachable!("prepared first graph stage"),
            }
        }
        g.activations.input = Some(input);
        Ok(())
    }
}

impl PredictionOutputs {
    pub(super) fn new(g: &ResidentGraphTraining) -> Self {
        Self {
            versions: Vec::new(),
            limit: retention_limit(std::iter::once(g.output_layout().len())),
            guard: GuardCapture::new(g.device.runtime().context().device()),
            #[cfg(test)]
            allocations: 0,
            #[cfg(test)]
            reuses: 0,
        }
    }

    fn allocate(&self, g: &ResidentGraphTraining) -> Result<Version, TrainingError> {
        let tensor = g.device.allocate_output(g.output_layout())?;
        let gpu = g.device.runtime().context().device();
        // The extra masks belong only to backward. Keep the serial forward
        // guard independent of the number of LayerNorm rows and columns.
        let guard = self.guard.bind_prefix(
            gpu,
            &g.validation,
            (g.nodes.len() + 4) as u64 * 4,
            tensor.flags(),
        );
        Ok(Version {
            tensor,
            forward: None,
            guard,
        })
    }

    fn bind(
        g: &ResidentGraphTraining,
        stage: usize,
        input: &wgpu::Buffer,
        output: &wgpu::Buffer,
    ) -> ForwardBinding {
        let gpu = g.device.runtime().context().device();
        let resources = &g.stage_resources;
        match (&g.nodes[stage], &g.definition.stages()[stage]) {
            (Node::Linear { forward, tape, .. }, GraphStage::Linear { weight, bias, .. }) => {
                ForwardBinding::Linear(matrix_binding(
                    gpu,
                    &resources.matrix_layout,
                    [
                        input,
                        &g.parameters[*weight],
                        output,
                        &g.parameters[*bias],
                        &resources.unused_read,
                        &resources.unused_read,
                    ],
                    &forward.uniform,
                    &g.validation,
                    tape.as_ref()
                        .map_or(&resources.unused_out, |t| &t.preactivation),
                ))
            }
            (
                Node::Pointwise {
                    plan,
                    workspace,
                    parameters,
                    ..
                },
                GraphStage::Pointwise { .. } | GraphStage::ToposResonator { .. },
            ) => {
                let inputs: Vec<_> = std::iter::once(input)
                    .chain(parameters.iter().map(|&id| &g.parameters[id]))
                    .collect();
                ForwardBinding::Pointwise(plan.bind_forward(
                    workspace,
                    &inputs,
                    output,
                    &resources.empty_flags,
                    &g.pointwise_flags,
                ))
            }
            (Node::LayerNorm(node), GraphStage::LayerNorm { gain, bias, .. }) => {
                ForwardBinding::LayerNorm(normalization::bind(
                    gpu,
                    &g.layer_norm.as_ref().unwrap().forward_layout,
                    [
                        input,
                        &g.parameters[*gain],
                        &g.parameters[*bias],
                        &node.centered,
                        &node.row_stats,
                        output,
                        &g.validation,
                        &node.forward_params,
                    ],
                ))
            }
            _ => unreachable!("validated graph boundary"),
        }
    }

    /// Retain the returned version until submission. Submitted consumers are
    /// queue-ordered; live tensor/view/weak owners prevent reuse entirely.
    pub(super) fn encode(
        &mut self,
        g: &ResidentGraphTraining,
        encoder: &mut wgpu::CommandEncoder,
        direct: Option<&wgpu::Buffer>,
    ) -> Result<ResidentTensor, TrainingError> {
        let mut version = if let Some(index) = self
            .versions
            .iter_mut()
            .position(|v| v.tensor.exclusively_owned())
        {
            #[cfg(test)]
            {
                self.reuses += 1;
            }
            self.versions.swap_remove(index)
        } else {
            let version = self.allocate(g)?;
            #[cfg(test)]
            {
                self.allocations += 1;
            }
            version
        };
        // Never retain a caller's input in the version pool. In a one-stage
        // projection the same dispatch binds both input and owning destination.
        let last = g.nodes.len() - 1;
        let output = version.tensor.values();
        let first = direct.map(|input| {
            let destination = if last == 0 { output } else { &g.activations[1] };
            Self::bind(g, 0, input, destination)
        });
        let terminal = match (&first, last) {
            (Some(binding), 0) => binding,
            _ => version
                .forward
                .get_or_insert_with(|| Self::bind(g, last, &g.activations[last], output)),
        };
        g.encode_forward_to(
            encoder,
            &mut Default::default(),
            first.as_ref(),
            Some(terminal),
        );
        encoder.copy_buffer_to_buffer(
            &g.pointwise_flags,
            0,
            &g.validation,
            (g.nodes.len() + 2) as u64 * 4,
            4,
        );
        {
            let mut compute = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("graph.autograd.prediction_guard"),
                timestamp_writes: None,
            });
            self.guard.encode_in_pass(&mut compute, &version.guard);
        }
        let tensor = version.tensor.clone();
        if self.versions.len() < self.limit {
            self.versions.push(version);
        }
        Ok(tensor)
    }
}

#[cfg(all(test, not(target_arch = "wasm32")))]
mod tests;
