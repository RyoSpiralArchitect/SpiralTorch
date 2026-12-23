//! Compose whole-operation validity without copying or changing tensor values.
use super::*;

impl TensorDevice {
    /// Return zero-copy aliases whose validity is the conjunction of all inputs.
    /// Shapes may differ. Existing handles retain their original validity, while
    /// every returned view inherits any failure in the group. Flags are frozen
    /// on the owning queue; no value copy, host readback or arithmetic is added.
    pub fn guard_together(
        &self,
        tensors: &[&ResidentTensor],
    ) -> Result<Vec<ResidentTensor>, TensorError> {
        let context = self.runtime().context();
        if tensors.is_empty() {
            return Ok(Vec::new());
        }
        if let [tensor] = tensors {
            tensor.require_context(context)?;
            if guard_word_count(tensor.flags().size())? == 1 {
                return Ok(vec![(*tensor).clone()]);
            }
        }
        let mut encoder = context.device().create_command_encoder(&Default::default());
        let group = self.guard_together_into(&mut encoder, tensors)?;
        context.queue().submit(Some(encoder.finish()));
        Ok(group)
    }

    /// Append the join after its producers. A dropped encoder must not expose
    /// the zero-initialized values as a successfully checked tensor family.
    pub(super) fn guard_together_into(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        tensors: &[&ResidentTensor],
    ) -> Result<Vec<ResidentTensor>, TensorError> {
        let context = self.runtime().context();
        let mut words = 0usize;
        for tensor in tensors {
            tensor.require_context(context)?;
            words = words
                .checked_add(guard_word_count(tensor.flags().size())?)
                .ok_or(TensorError::Limit("group guard"))?;
        }
        if tensors.is_empty() {
            return Ok(Vec::new());
        }
        let gpu = context.device();
        storage_limit(words, &gpu.limits())?;
        // Each copy must replace its own sentinel and the reduction must
        // replace the final one. Initialize both outside the command buffer.
        let inherited = runtime::upload_slice(
            gpu,
            "tensor.group.inherited",
            &vec![INVALID_TENSOR_FLAG; words],
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        )?;
        let validation = Shared::new(runtime::upload_slice(
            gpu,
            "tensor.group.validity",
            &[INVALID_TENSOR_FLAG],
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        )?);
        let capture = self
            .0
            .guard_capture
            .get_or_init(|| guard_capture::GuardCapture::new(gpu));
        let binding = capture.bind(gpu, &inherited, &validation);
        let mut offset = 0;
        for tensor in tensors {
            let flags = tensor.flags();
            encoder.copy_buffer_to_buffer(flags, 0, &inherited, offset, flags.size());
            offset += flags.size();
        }
        {
            let mut pass = encoder.begin_compute_pass(&Default::default());
            capture.encode_in_pass(&mut pass, &binding);
        }
        Ok(tensors
            .iter()
            .map(|tensor| ResidentTensor {
                validation: Some(validation.clone()),
                ..(*tensor).clone()
            })
            .collect())
    }
}

#[cfg(all(test, not(target_arch = "wasm32")))]
mod tests;
