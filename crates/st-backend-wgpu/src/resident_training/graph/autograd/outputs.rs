//! Owning VJP destinations; shared intermediate scratch never escapes the tape.
use super::*;
use crate::resident_tensor::{
    capture::{allocate_whole_outputs, retention_limit, whole_outputs_exclusively_owned},
    guard_capture::GuardCapture,
    pointwise::vjp::VjpOutputBindings,
};

mod linear;

enum OutputBindings {
    Linear(Option<linear::Bindings>),
    Pointwise(VjpOutputBindings),
    LayerNorm(Option<LayerNormBackward>),
}

#[cfg(all(test, not(target_arch = "wasm32")))]
mod tests;

struct Version {
    tensors: Vec<ResidentTensor>,
    bindings: Vec<OutputBindings>,
    guard: wgpu::BindGroup,
}

pub(super) struct GradientOutputs {
    layouts: Vec<NdLayout>,
    versions: Vec<Version>,
    limit: usize,
    guard: GuardCapture,
    #[cfg(test)]
    allocations: usize,
    #[cfg(test)]
    reuses: usize,
    #[cfg(test)]
    omit_affine: bool,
}

impl GradientOutputs {
    pub(super) fn new(graph: &ResidentGraphTraining) -> Result<Self, TrainingError> {
        let layouts = std::iter::once(Ok(graph.input_layout().clone()))
            .chain(
                graph
                    .definition
                    .parameters()
                    .iter()
                    .map(|p| NdLayout::contiguous(&p.shape)),
            )
            .collect::<Result<Vec<_>, _>>()
            .map_err(TensorError::from)?;
        Ok(Self {
            limit: retention_limit(layouts.iter().map(NdLayout::len)),
            layouts,
            versions: Vec::new(),
            guard: GuardCapture::new(graph.device.runtime().context().device()),
            #[cfg(test)]
            allocations: 0,
            #[cfg(test)]
            reuses: 0,
            #[cfg(test)]
            omit_affine: false,
        })
    }

    fn allocate(&self, g: &ResidentGraphTraining) -> Result<Version, TrainingError> {
        let tensors =
            allocate_whole_outputs(&g.device, &self.layouts, wgpu::BufferUsages::COPY_DST)?;
        let gpu = g.device.runtime().context().device();
        let mut bindings = Vec::with_capacity(g.nodes.len());
        for (i, (node, stage)) in g.nodes.iter().zip(g.definition.stages()).enumerate() {
            bindings.push(match (node, stage) {
                (Node::Linear { .. }, GraphStage::Linear { .. }) => OutputBindings::Linear(None),
                (
                    Node::Pointwise {
                        plan,
                        workspace,
                        parameters,
                        ..
                    },
                    GraphStage::Pointwise { .. } | GraphStage::ToposResonator { .. },
                ) => {
                    let destinations: Vec<_> = std::iter::once(if i == 0 {
                        tensors[0].values()
                    } else {
                        &g.gradients[i]
                    })
                    .chain(parameters.iter().map(|&id| tensors[id + 1].values()))
                    .collect();
                    OutputBindings::Pointwise(plan.bind_outputs(
                        workspace,
                        &destinations,
                        &g.pointwise_flags,
                    ))
                }
                (Node::LayerNorm(_), GraphStage::LayerNorm { .. }) => {
                    OutputBindings::LayerNorm(None)
                }
                _ => unreachable!("validated graph node kinds"),
            });
        }
        let guard = self.guard.bind(gpu, &g.validation, tensors[0].flags());
        Ok(Version {
            tensors,
            bindings,
            guard,
        })
    }

    /// The caller must retain the returned tensors until this encoder is submitted
    /// on the owning queue. No output version is reused while any member or view
    /// is observable. Oversized/busy versions spill without waiting or aliasing.
    pub(super) fn encode(
        &mut self,
        g: &ResidentGraphTraining,
        encoder: &mut wgpu::CommandEncoder,
        input: Option<&wgpu::Buffer>,
        terminal_seed: &wgpu::Buffer,
    ) -> Result<Vec<ResidentTensor>, TrainingError> {
        let mut version = if let Some(index) = self
            .versions
            .iter_mut()
            .position(|v| whole_outputs_exclusively_owned(&mut v.tensors))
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
        if let Some(visits) = &g.direct_visits {
            visits.begin(encoder, &g.validation);
        }
        for (i, (node, outputs)) in g.nodes.iter().zip(&mut version.bindings).enumerate().rev() {
            // Only the endpoints can borrow caller buffers. Neither may enter
            // the version pool, even if a single node consumes both.
            let source = input.filter(|_| i == 0);
            let seed = (i + 1 == g.nodes.len()).then_some(terminal_seed);
            match (node, outputs) {
                (Node::Linear { backward, tape, .. }, OutputBindings::Linear(cached)) => {
                    // GELU alone consumes the seed in its local derivative pass.
                    // The three following passes still read the prepared delta.
                    let gelu_seed = tape.as_deref().zip(seed);
                    let seed = seed.filter(|_| tape.is_none());
                    let temporary;
                    let bindings = if source.is_some() || seed.is_some() {
                        temporary = linear::Bindings::new(g, i, &version.tensors, source, seed);
                        &temporary
                    } else {
                        cached.get_or_insert_with(|| {
                            linear::Bindings::new(g, i, &version.tensors, None, None)
                        })
                    };
                    bindings.encode(g, encoder, backward, gelu_seed);
                }
                (
                    Node::Pointwise {
                        plan,
                        workspace,
                        parameters,
                        ..
                    },
                    OutputBindings::Pointwise(outputs),
                ) => {
                    let destinations = std::iter::once(if i == 0 {
                        version.tensors[0].values()
                    } else {
                        &g.gradients[i]
                    })
                    .chain(
                        parameters
                            .iter()
                            .map(|&id| version.tensors[id + 1].values()),
                    );
                    let contribution = (source.is_some() || seed.is_some()).then(|| {
                        let inputs: Vec<_> =
                            std::iter::once(source.unwrap_or_else(|| &g.activations[i]))
                                .chain(parameters.iter().map(|&id| &g.parameters[id]))
                                .collect();
                        plan.rebind_inputs(
                            workspace,
                            &inputs,
                            seed.unwrap_or_else(|| &g.gradients[i + 1]),
                            &g.stage_resources.empty_flags,
                            &g.pointwise_flags,
                        )
                    });
                    plan.encode_prepared_to(
                        encoder,
                        workspace,
                        outputs,
                        contribution.as_ref(),
                        destinations,
                    );
                }
                (Node::LayerNorm(node), OutputBindings::LayerNorm(cached)) => {
                    let kernels = g.layer_norm.as_ref().unwrap();
                    let bind = |upstream| {
                        LayerNormBackward::bind(
                            g.device.runtime().context().device(),
                            kernels,
                            [
                                &node.centered,
                                &g.parameters[node.gain],
                                upstream,
                                &node.row_stats,
                            ],
                            [
                                if i == 0 {
                                    version.tensors[0].values()
                                } else {
                                    &g.gradients[i]
                                },
                                version.tensors[node.gain + 1].values(),
                                version.tensors[node.bias + 1].values(),
                            ],
                            &g.stage_resources.unused_out,
                            &g.validation,
                            [&node.input_params, &node.affine_params],
                        )
                    };
                    let temporary;
                    let bindings = if let Some(seed) = seed {
                        temporary = bind(seed);
                        &temporary
                    } else {
                        cached.get_or_insert_with(|| bind(&g.gradients[i + 1]))
                    };
                    let mut compute = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                        label: Some("graph.autograd.layer_norm.backward"),
                        timestamp_writes: None,
                    });
                    compute.set_pipeline(&kernels.input);
                    compute.set_bind_group(0, &bindings.input, &[]);
                    compute.dispatch_workgroups(node.row_grid[0], node.row_grid[1], 1);
                    #[cfg(test)]
                    if self.omit_affine {
                        continue;
                    }
                    compute.set_pipeline(&kernels.affine[node.affine_pipeline]);
                    compute.set_bind_group(0, &bindings.affine, &[]);
                    compute.dispatch_workgroups(node.col_grid[0], node.col_grid[1], 1);
                }
                _ => unreachable!("prepared gradient output bindings"),
            }
        }
        // Every dense output and every pointwise contribution/reduction is
        // checked by its producer. Preserve forward and seed failures too, then
        // freeze one whole-VJP guard, without re-reading/copying the values.
        encoder.copy_buffer_to_buffer(
            &g.pointwise_flags,
            0,
            &g.validation,
            (g.nodes.len() + 3) as u64 * 4,
            4,
        );
        {
            let mut compute = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("graph.autograd.guard"),
                timestamp_writes: None,
            });
            self.guard.encode_in_pass(&mut compute, &version.guard);
        }
        let tensors = version.tensors.clone();
        if self.versions.len() < self.limit {
            self.versions.push(version);
        }
        Ok(tensors)
    }
}
