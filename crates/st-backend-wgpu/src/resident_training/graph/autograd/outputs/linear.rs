//! Change the operands, never the prepared VJP's shape, guards or launch grid.
use super::*;

pub(super) struct Bindings {
    weight: wgpu::BindGroup,
    bias: wgpu::BindGroup,
    input: Option<wgpu::BindGroup>,
}

fn element_binding(
    g: &ResidentGraphTraining,
    pass: &Pass,
    a: &wgpu::Buffer,
    b: &wgpu::Buffer,
    out: &wgpu::Buffer,
) -> wgpu::BindGroup {
    let r = &g.stage_resources;
    binding(
        g.device.runtime().context().device(),
        &r.element_layout,
        &[
            a,
            b,
            &r.unused_read,
            &r.unused_read,
            out,
            &r.unused_aux,
            &g.validation,
            &pass.uniform,
            &g.step_config,
        ],
    )
}

impl Bindings {
    pub(super) fn new(
        g: &ResidentGraphTraining,
        i: usize,
        tensors: &[ResidentTensor],
        source: Option<&wgpu::Buffer>,
        direct: Option<&wgpu::Buffer>,
    ) -> Self {
        let Node::Linear { backward, tape, .. } = &g.nodes[i] else {
            unreachable!("prepared linear node")
        };
        let delta = match (direct, tape) {
            (Some(seed), None) => seed,
            (None, None) => &g.gradients[i + 1],
            (None, Some(tape)) => &tape.delta,
            (Some(_), Some(_)) => unreachable!("GELU requires the local derivative"),
        };
        let GraphStage::Linear { weight, bias, .. } = g.definition.stages()[i] else {
            unreachable!("prepared linear stage")
        };
        let [dw, db, dx] = backward.last_chunk::<3>().expect("linear VJP passes");
        let gpu = g.device.runtime().context().device();
        let r = &g.stage_resources;
        let matrix = |pass: &Pass, a, b, out| {
            matrix_binding(
                gpu,
                &r.matrix_layout,
                [a, b, out, &r.unused_read, &r.unused_read, &r.unused_read],
                &pass.uniform,
                &g.validation,
                &r.unused_out,
            )
        };
        Self {
            weight: matrix(
                dw,
                source.unwrap_or_else(|| &g.activations[i]),
                delta,
                tensors[weight + 1].values(),
            ),
            bias: element_binding(g, db, delta, &r.unused_read, tensors[bias + 1].values()),
            // A terminal Linear can itself follow another stage. In that case
            // dX still writes intermediate scratch, but must read the new seed.
            input: if i == 0 {
                Some(matrix(
                    dx,
                    delta,
                    &g.parameters[weight],
                    tensors[0].values(),
                ))
            } else if direct.is_some() {
                Some(matrix(dx, delta, &g.parameters[weight], &g.gradients[i]))
            } else {
                None
            },
        }
    }

    pub(super) fn encode(
        &self,
        g: &ResidentGraphTraining,
        encoder: &mut wgpu::CommandEncoder,
        backward: &[Pass],
        gelu_seed: Option<(&GeluTape, &wgpu::Buffer)>,
    ) {
        // Both schedules end in dW, db, dX. Only GELU prepends delta.
        let [_, _, dx] = backward.last_chunk::<3>().expect("linear VJP passes");
        let input = self.input.as_ref().unwrap_or_else(|| dx.fixed_binding());
        let rebound = gelu_seed.map(|(tape, seed)| {
            element_binding(g, &backward[0], &tape.preactivation, seed, &tape.delta)
        });
        let bindings: &[&wgpu::BindGroup] = match backward {
            [_, _, _] => &[&self.weight, &self.bias, input],
            [delta, _, _, _] => &[
                rebound.as_ref().unwrap_or_else(|| delta.fixed_binding()),
                &self.weight,
                &self.bias,
                input,
            ],
            _ => unreachable!("prepared linear VJP passes"),
        };
        let size = dispatches_per_pass(g.adapter_info().backend, backward.len());
        for (passes, groups) in backward.chunks(size).zip(bindings.chunks(size)) {
            let mut compute = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("graph.autograd.backward"),
                timestamp_writes: None,
            });
            for (pass, group) in passes.iter().zip(groups) {
                pass.encode_bound(&mut compute, group);
            }
        }
    }
}
