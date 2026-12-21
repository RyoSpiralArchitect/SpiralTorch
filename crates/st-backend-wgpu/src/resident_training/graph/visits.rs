//! Re-armable completion masks for direct LayerNorm gradients.
use super::*;

// The original graph guard words stay at the front for stage diagnostics.
// Append only masks, returning an absolute word offset into graph.validation.
pub(super) fn append(
    pending: &mut Vec<u32>,
    count: usize,
    graph_words: usize,
    limits: &wgpu::Limits,
) -> Result<u32, TensorError> {
    let start = pending.len();
    let end = start
        .checked_add(count.div_ceil(32))
        .ok_or(TensorError::Limit("graph visits"))?;
    storage_limit(
        end.checked_add(graph_words)
            .ok_or(TensorError::Limit("graph visits"))?,
        limits,
    )?;
    pending.resize(end, u32::MAX);
    if !count.is_multiple_of(32) {
        pending[end - 1] = (1u32 << (count % 32)) - 1;
    }
    Ok((graph_words + start) as u32)
}

pub(super) struct DirectVisits {
    initial: wgpu::Buffer,
}

impl DirectVisits {
    pub(super) fn new(gpu: &wgpu::Device, pending: &[u32]) -> Result<Option<Self>, TrainingError> {
        if pending.is_empty() {
            return Ok(None);
        }
        let initial = runtime::upload_slice(
            gpu,
            "graph.vjp.pending",
            pending,
            wgpu::BufferUsages::COPY_SRC,
        )?;
        Ok(Some(Self { initial }))
    }

    pub(super) fn begin(&self, encoder: &mut wgpu::CommandEncoder, validation: &wgpu::Buffer) {
        encoder.copy_buffer_to_buffer(
            &self.initial,
            0,
            validation,
            validation.size() - self.initial.size(),
            self.initial.size(),
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn direct_gradient_masks_separate_rows_columns_and_inherited_flags() {
        let limits = wgpu::Limits::default();
        let mut pending = Vec::new();
        assert_eq!(append(&mut pending, 4, 5, &limits).unwrap(), 5);
        assert_eq!(append(&mut pending, 33, 5, &limits).unwrap(), 6);
        assert_eq!(pending, [15, u32::MAX, 1]);
        let small = wgpu::Limits {
            max_storage_buffer_binding_size: 32,
            ..limits
        };
        assert!(append(&mut pending, 1, 5, &small).is_err());
        assert_eq!(pending, [15, u32::MAX, 1]);
    }
}
