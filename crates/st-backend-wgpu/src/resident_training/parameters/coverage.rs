//! Keep a single decision across all tensors even if their visit masks, in
//! aggregate, would not fit in the storage binding used for that decision.
use super::*;

pub(super) struct Layout {
    pub(super) words: usize,
    slots: Vec<Slot>,
    spills: Vec<(usize, usize)>,
}

struct Slot {
    coverage: u32,
    spill: Option<usize>,
}

impl Layout {
    pub(super) fn plan(
        lengths: impl ExactSizeIterator<Item = usize>,
        limits: &wgpu::Limits,
    ) -> Result<Self, TrainingError> {
        let mut words = receipt_words(lengths.len())?;
        storage_limit(words, limits)?;
        let mut slots = Vec::with_capacity(lengths.len());
        let mut spills = Vec::new();
        for (index, len) in lengths.enumerate() {
            let mut end = words;
            let coverage = reserve_coverage(&mut end, len)?;
            if end == words || storage_limit(end, limits).is_ok() {
                slots.push(Slot {
                    coverage,
                    spill: None,
                });
                words = end;
            } else {
                // A local status, two global decision words, then this tensor's masks.
                let mut local = receipt_words(1)?;
                let coverage = reserve_coverage(&mut local, len)?;
                storage_limit(local, limits)?;
                slots.push(Slot {
                    coverage,
                    spill: Some(spills.len()),
                });
                spills.push((index, local));
            }
        }
        Ok(Self {
            words,
            slots,
            spills,
        })
    }

    pub(super) fn allocate(
        &self,
        gpu: &wgpu::Device,
        label: &str,
    ) -> Result<Buffers<'_>, TrainingError> {
        let mut usage = wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC;
        if !self.spills.is_empty() {
            usage |= wgpu::BufferUsages::COPY_DST;
        }
        let receipt = Shared::new(runtime::empty_buffer::<u32>(gpu, label, self.words, usage)?);
        let mut local = Vec::with_capacity(self.spills.len());
        for &(_, words) in &self.spills {
            local.push(runtime::empty_buffer::<u32>(
                gpu,
                "parameters.coverage",
                words,
                usage,
            )?);
        }
        Ok(Buffers {
            layout: self,
            receipt,
            local,
        })
    }
}

pub(super) struct Buffers<'a> {
    layout: &'a Layout,
    pub(super) receipt: Shared<wgpu::Buffer>,
    local: Vec<wgpu::Buffer>,
}

pub(super) struct Binding<'a> {
    pub(super) flags: &'a wgpu::Buffer,
    pub(super) index: u32,
    pub(super) decision: u32,
    pub(super) coverage: u32,
}

impl Buffers<'_> {
    pub(super) fn tensor(&self, index: usize) -> Binding<'_> {
        let slot = &self.layout.slots[index];
        let (flags, index, decision) = match slot.spill {
            None => (&*self.receipt, index as u32, self.layout.slots.len() as u32),
            Some(i) => (&self.local[i], 0, 1),
        };
        Binding {
            flags,
            index,
            decision,
            coverage: slot.coverage,
        }
    }

    // Normally the first prepare binding also addresses the whole receipt.
    // If even its masks did not fit, bind the same inputs with the global flags.
    pub(super) fn separate_decision(&self) -> bool {
        self.layout.slots[0].spill.is_some()
    }

    pub(super) fn collect(&self, encoder: &mut wgpu::CommandEncoder) {
        for (&(index, _), local) in self.layout.spills.iter().zip(&self.local) {
            encoder.copy_buffer_to_buffer(local, 0, &self.receipt, index as u64 * 4, 4);
        }
    }

    pub(super) fn distribute(&self, encoder: &mut wgpu::CommandEncoder) {
        for local in &self.local {
            encoder.copy_buffer_to_buffer(
                &self.receipt,
                self.layout.slots.len() as u64 * 4,
                local,
                4,
                8,
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn inline_and_external_masks_share_one_receipt() {
        let lengths = [257, 513, 7937, 8193, 1];
        let plan = Layout::plan(lengths.into_iter(), &wgpu::Limits::default()).unwrap();
        assert_eq!(plan.words, 11);
        assert!(plan.spills.is_empty());
        let offsets: Vec<_> = plan.slots.iter().map(|slot| slot.coverage).collect();
        assert_eq!(offsets, [0, 0, 7, 8, 0]);
    }

    #[test]
    fn coverage_preserves_small_binding_parameter_capacity() {
        let limits = wgpu::Limits {
            max_storage_buffer_binding_size: 16 * 1024,
            ..Default::default()
        };
        let plan = Layout::plan(std::iter::repeat_n(2305, 2048), &limits).unwrap();
        assert_eq!(plan.words, 4096);
        assert_eq!(plan.spills, [(2046, 4), (2047, 4)]);
        assert_eq!(plan.slots[2045].coverage, 4095);
        assert_eq!(plan.slots[2046].coverage, 3);
        assert_eq!(plan.slots[2047].spill, Some(1));
        let full = Layout::plan(std::iter::repeat_n(2305, 4094), &limits).unwrap();
        assert_eq!(full.spills.len(), 4094);
        assert_eq!(full.spills[0], (0, 4));
        assert!(Layout::plan(std::iter::repeat_n(1, 4095), &limits).is_err());
    }
}
