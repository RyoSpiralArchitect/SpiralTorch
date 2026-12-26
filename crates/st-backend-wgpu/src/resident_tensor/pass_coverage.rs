//! Per-pass completion and inherited validity, reduced to one public guard.
use super::*;

// Word zero accumulates errors. Each pass owns whole words, with one set
// bit per logical visit. Inherited flags follow, initially invalid.
fn initial_flags(
    visits: &[usize],
    inherited: usize,
    limits: &wgpu::Limits,
) -> Result<Vec<u32>, TensorError> {
    let prefix = visits.iter().try_fold(1usize, |words, &count| {
        u32::try_from(count).map_err(|_| TensorError::Limit("pass coverage visits"))?;
        words
            .checked_add(count.div_ceil(32))
            .ok_or(TensorError::Limit("pass coverage size"))
    })?;
    let words = prefix
        .checked_add(inherited)
        .ok_or(TensorError::Limit("pass coverage size"))?;
    storage_limit(words, limits)?;
    let mut initial = Vec::with_capacity(words);
    initial.push(0);
    for &count in visits {
        initial.resize(initial.len() + count / 32, u32::MAX);
        let tail = count % 32;
        if tail != 0 {
            initial.push(u32::MAX >> (32 - tail));
        }
    }
    debug_assert_eq!(initial.len(), prefix);
    initial.resize(words, INVALID_TENSOR_FLAG);
    Ok(initial)
}

pub(super) struct PassCoverage {
    pub(super) flags: wgpu::Buffer,
    pub(super) validity: Shared<wgpu::Buffer>,
}

fn initial_publication() -> u32 {
    #[cfg(all(test, not(target_arch = "wasm32")))]
    if probe::active() {
        return probe::UNPUBLISHED;
    }
    INVALID_TENSOR_FLAG
}

impl PassCoverage {
    /// Encode after any input packing. Bind only flags to the producer;
    /// validity must be overwritten by the final reduction, never by a producer.
    pub(super) fn new<'a>(
        device: &TensorDevice,
        encoder: &mut wgpu::CommandEncoder,
        inputs: impl Iterator<Item = &'a ResidentTensor> + Clone,
        visits: &[usize],
    ) -> Result<Self, TensorError> {
        let context = device.runtime().context();
        let gpu = context.device();
        let inherited = inputs.clone().try_fold(0usize, |total, tensor| {
            tensor.require_context(context)?;
            let bytes = tensor.flags().size();
            if bytes == 0 || !bytes.is_multiple_of(4) {
                return Err(TensorError::StorageBounds);
            }
            usize::try_from(bytes / 4)
                .ok()
                .and_then(|n| total.checked_add(n))
                .ok_or(TensorError::Limit("pass coverage size"))
        })?;
        let initial = initial_flags(visits, inherited, &gpu.limits())?;
        let mut offset = (initial.len() - inherited) as u64 * 4;
        let usage = wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST;
        #[cfg(all(test, not(target_arch = "wasm32")))]
        let usage = if probe::active() {
            usage | wgpu::BufferUsages::COPY_SRC
        } else {
            usage
        };
        let flags = runtime::upload_slice(gpu, "tensor.pass_coverage", &initial, usage)?;
        let result = runtime::upload_slice(
            gpu,
            "tensor.pass_validity",
            &[initial_publication()],
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        )?;
        for input in inputs {
            let bytes = input.flags().size();
            encoder.copy_buffer_to_buffer(input.flags(), 0, &flags, offset, bytes);
            offset += bytes;
        }
        Ok(Self {
            flags,
            validity: Shared::new(result),
        })
    }

    pub(super) fn finish(self, device: &TensorDevice, encoder: &mut wgpu::CommandEncoder) {
        self.finish_with_descriptor(device, encoder, &Default::default());
    }

    pub(super) fn finish_with_descriptor(
        self,
        device: &TensorDevice,
        encoder: &mut wgpu::CommandEncoder,
        descriptor: &wgpu::ComputePassDescriptor<'_>,
    ) {
        let gpu = device.runtime().context().device();
        let capture = device
            .0
            .guard_capture
            .get_or_init(|| guard_capture::GuardCapture::new(gpu));
        let binding = capture.bind(gpu, &self.flags, &self.validity);
        let mut pass = encoder.begin_compute_pass(descriptor);
        capture.encode_in_pass(&mut pass, &binding);
        #[cfg(all(test, not(target_arch = "wasm32")))]
        if probe::active() {
            drop(pass);
            probe::retain(self.flags);
        }
    }
}

#[cfg(all(test, not(target_arch = "wasm32")))]
pub(super) mod probe;

#[cfg(all(test, not(target_arch = "wasm32")))]
mod tests {
    use super::*;

    #[test]
    fn pending_publication_cannot_pass_as_a_completed_rejection() {
        let rejects = INVALID_TENSOR_FLAG;
        let (actual, _) = probe::observe_for_test(initial_publication);
        assert_ne!(actual, 0);
        assert_ne!(actual, rejects);
        assert_eq!(actual & rejects, rejects);
    }

    #[test]
    fn projection_hits_each_of_the_384_pending_rows_once() {
        let mut flags = initial_flags(&[128; 3], 4, &wgpu::Limits::default()).unwrap();
        assert_eq!(flags.len(), 17);
        for stage in 0..3 {
            for row in 0..128 {
                let word = &mut flags[1 + stage * 4 + row / 32];
                let bit = 1u32 << (row % 32);
                assert_ne!(*word & bit, 0);
                *word &= !bit;
            }
        }
        assert_eq!(&flags[..13], &[0; 13]);
        assert_eq!(&flags[13..], &[INVALID_TENSOR_FLAG; 4]);
    }

    #[test]
    fn only_logical_visits_are_pending_and_input_words_start_invalid() {
        let limits = wgpu::Limits::default();
        let masks = |rows: &[usize]| initial_flags(rows, 2, &limits).unwrap();
        let all = u32::MAX;
        let bad = INVALID_TENSOR_FLAG;
        assert_eq!(masks(&[0]), [0, bad, bad]);
        assert_eq!(masks(&[1]), [0, 1, bad, bad]);
        assert_eq!(masks(&[31]), [0, 0x7fff_ffff, bad, bad]);
        assert_eq!(masks(&[32]), [0, all, bad, bad]);
        assert_eq!(masks(&[0, 0, 33]), [0, all, 1, bad, bad]);
        assert_eq!(
            masks(&[33, 33, 65]),
            [0, all, 1, all, 1, all, all, 1, bad, bad]
        );
        let wide = masks(&[65_537]);
        assert!(wide[1..2049].iter().all(|&word| word == all));
        assert_eq!(&wide[2049..], &[1, bad, bad]);
    }

    #[test]
    fn checks_the_entire_flag_binding_before_allocating() {
        let limits = wgpu::Limits {
            max_storage_buffer_binding_size: 5 * 4,
            ..Default::default()
        };
        assert!(initial_flags(&[33], 2, &limits).is_ok());
        assert!(initial_flags(&[33], 3, &limits).is_err());
        assert!(initial_flags(&[65], 2, &limits).is_err());
        assert!(initial_flags(&[1], usize::MAX, &limits).is_err());
        if let Some(overflow) = (u32::MAX as usize).checked_add(1) {
            assert!(initial_flags(&[overflow], 0, &wgpu::Limits::default()).is_err());
        }
    }
}
