//! Checked pointwise seeds written directly to the private graph tape.
use super::*;
use crate::resident_tensor::pointwise::PointwisePlan;

impl ResidentGraphAutograd {
    // Only generated seeds need storage. The queue consumes each seed in
    // the same submission that writes it, before the next use of this buffer.
    pub(super) fn pointwise_seed(&mut self) -> Result<Shared<wgpu::Buffer>, TrainingError> {
        if let Some(seed) = &self.cotangent_scratch {
            return Ok(seed.clone());
        }
        let seed = Shared::new(runtime::empty_buffer::<f32>(
            self.graph.device.runtime().context().device(),
            "graph.cotangent.values",
            self.output_layout().len(),
            wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_SRC
                | wgpu::BufferUsages::COPY_DST,
        )?);
        self.cotangent_scratch = Some(seed.clone());
        Ok(seed)
    }

    /// Evaluate a fused pointwise cotangent and the graph's exact VJP in one
    /// submission, without materializing/copying an intermediate seed tensor.
    ///
    /// This evaluates the plan as a seed, not as an objective to differentiate.
    /// Inputs must match the prepared layouts and owning device/queue; the seed
    /// shape must equal the graph output. Strides, offsets and broadcasts retain
    /// the ordinary pointwise contract. Host validation errors preserve the tape.
    /// GPU seed/forward failures guard every returned gradient, as in backward().
    pub fn backward_pointwise(
        &mut self,
        forward: &GraphForward,
        plan: &PointwisePlan,
        inputs: &[&ResidentTensor],
    ) -> Result<GraphGradients, TrainingError> {
        let submission = self.check_backward(forward)?;
        let context = self.graph.device.runtime().context();
        plan.require_output(context, self.output_layout())?;
        plan.validate_inputs(inputs)?;
        if self
            .cotangent_inherited
            .as_ref()
            .is_none_or(|buffer| buffer.size() < inputs.len() as u64 * 4)
        {
            self.cotangent_inherited = Some(runtime::empty_buffer::<u32>(
                context.device(),
                "graph.cotangent.inherited",
                inputs.len(),
                wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            )?);
        }
        let seed = self.pointwise_seed()?;
        let g = &self.graph;
        let inherited = self.cotangent_inherited.as_ref().unwrap();
        let mut encoder = self.begin_backward();
        // A later plan may use fewer slots. Never inherit an older seed failure.
        encoder.clear_buffer(inherited, 0, None);
        for (i, input) in inputs.iter().enumerate() {
            let input = input.single_guard_into(&mut encoder)?;
            encoder.copy_buffer_to_buffer(input.flags(), 0, inherited, i as u64 * 4, 4);
        }
        let validity = plan.encode_seed(
            &mut encoder,
            &inputs.iter().map(|t| t.values()).collect::<Vec<_>>(),
            &seed,
            inherited,
        )?;
        encoder.copy_buffer_to_buffer(&validity, 0, &g.validation, g.nodes.len() as u64 * 4, 4);
        self.submit_backward(forward, submission, encoder, &seed)
    }
}

#[cfg(all(test, not(target_arch = "wasm32")))]
mod tests;
