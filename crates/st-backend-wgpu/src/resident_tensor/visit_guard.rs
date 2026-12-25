//! Exact logical visits, exposed to downstream consumers as one guard word.
use super::*;

pub(crate) const WGSL: &str = include_str!("shaders/visit_guard.wgsl");

// Word zero holds the summary and sticky error bit. Up to 31 visits
// fit directly; otherwise count outstanding 32-bit masks.
pub(super) fn pending_words(len: usize, groups: u32) -> Vec<u32> {
    if groups > 1 {
        return mask_words(pending_visits(len, groups));
    }
    per_element_words(len)
}

fn per_element_words(len: usize) -> Vec<u32> {
    if len == 0 {
        // Keep the empty witness distinct from a singleton truncated to zero.
        return vec![1 << 1];
    }
    mask_words(len as u32)
}

pub(super) fn mask_words(visits: u32) -> Vec<u32> {
    debug_assert!(visits > 0);
    if visits < u32::BITS {
        return vec![(1u32 << visits) - 1];
    }
    let masks = visits.div_ceil(u32::BITS);
    debug_assert!(masks < INVALID_TENSOR_FLAG);
    let mut words = vec![u32::MAX; masks as usize + 1];
    words[0] = masks;
    if !visits.is_multiple_of(u32::BITS) {
        *words.last_mut().unwrap() = (1u32 << (visits % u32::BITS)) - 1;
    }
    words
}

pub(crate) struct VisitGuard {
    pub(crate) result: Shared<wgpu::Buffer>,
    coverage: Option<wgpu::Buffer>,
}

#[derive(Clone, Copy)]
enum Publication {
    DirectIfSingle,
    AfterPass,
}

impl VisitGuard {
    // Both phases must cover every sum, not just each workgroup leader.
    // They share the initial host mask, never the mutable GPU words.
    pub(super) fn residual_pair(
        gpu: &wgpu::Device,
        len: usize,
    ) -> Result<(Self, wgpu::Buffer), TensorError> {
        let initial = per_element_words(len);
        let writer = runtime::upload_slice(
            gpu,
            "tensor.residual.writer",
            &initial,
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        )?;
        // Even a single workgroup can be the last dispatch in the encoder.
        // Keep its mutable verification mask out of downstream bindings.
        Ok((
            Self::from_words(gpu, initial, Publication::AfterPass)?,
            writer,
        ))
    }

    pub(super) fn new(gpu: &wgpu::Device, len: usize, groups: u32) -> Result<Self, TensorError> {
        Self::from_words(gpu, pending_words(len, groups), Publication::DirectIfSingle)
    }

    // For composite kernels, the caller assigns a distinct visit to each
    // logical group in each phase, independent of dispatch padding.
    pub(crate) fn for_groups(gpu: &wgpu::Device, visits: u32) -> Result<Self, TensorError> {
        Self::from_words(gpu, mask_words(visits), Publication::DirectIfSingle)
    }

    fn from_words(
        gpu: &wgpu::Device,
        words: Vec<u32>,
        publication: Publication,
    ) -> Result<Self, TensorError> {
        let usage = wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC;
        let pending = runtime::upload_slice(gpu, "tensor.visits", &words, usage)?;
        // An abandoned encoder must not expose a zero-initialized success.
        let (result, coverage) =
            if words.len() == 1 && matches!(publication, Publication::DirectIfSingle) {
                (pending, None)
            } else {
                let result = runtime::upload_slice(
                    gpu,
                    "tensor.validity",
                    &[INVALID_TENSOR_FLAG],
                    usage | wgpu::BufferUsages::COPY_DST,
                )?;
                (result, Some(pending))
            };
        Ok(Self {
            result: Shared::new(result),
            coverage,
        })
    }

    pub(crate) fn binding(&self) -> &wgpu::Buffer {
        self.coverage.as_ref().unwrap_or(&self.result)
    }

    // Keep only complete single-word phase masks, never a multiword prefix.
    pub(super) fn into_residual_parts(
        self,
        writer: wgpu::Buffer,
    ) -> (Shared<wgpu::Buffer>, Option<[wgpu::Buffer; 2]>) {
        let masks = self
            .coverage
            .filter(|verify| verify.size() == 4 && writer.size() == 4)
            .map(|verify| [writer, verify]);
        (self.result, masks)
    }

    pub(crate) fn finish(&self, encoder: &mut wgpu::CommandEncoder) {
        if let Some(flags) = &self.coverage {
            // The producer pass is over. Publish only its summary, never the
            // scratch masks, without a reduction dispatch or a CPU readback.
            encoder.copy_buffer_to_buffer(flags, 0, &self.result, 0, 4);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn residual_masks_keep_non_leader_visits_across_workgroups() {
        assert_eq!(per_element_words(0), [2]);
        assert_eq!(per_element_words(1), [1]);
        for len in [16usize, 31, 32, 255, 256, 257, 258, 513, 7937] {
            let raw = per_element_words(len);
            let masks = if len < 32 {
                raw.as_slice()
            } else {
                assert_eq!(raw[0] as usize, len.div_ceil(32));
                &raw[1..]
            };
            assert_eq!(
                masks.iter().map(|x| x.count_ones() as usize).sum::<usize>(),
                len
            );
            assert!((0..len).all(|i| masks[i / 32] & (1 << (i % 32)) != 0));
        }
    }

    #[test]
    fn visit_masks_cover_only_logical_work_and_reserve_error_bits() {
        for len in [
            0usize, 1, 30, 31, 32, 33, 62, 63, 64, 65, 255, 256, 257, 513, 7936, 7937, 8192, 8193,
            16385,
        ] {
            let groups = len.div_ceil(256).max(1);
            let expected = if groups == 1 { len.max(1) } else { groups };
            let words = pending_words(len, groups as u32);
            assert_eq!(words[0] & INVALID_TENSOR_FLAG, 0);
            let masks = if expected < 32 {
                &words[..]
            } else {
                assert_eq!(words[0] as usize, expected.div_ceil(32));
                &words[1..]
            };
            assert_eq!(masks.len(), expected.div_ceil(32));
            for (index, &word) in masks.iter().enumerate() {
                for bit in 0..32 {
                    let pending = if len == 0 {
                        bit == 1
                    } else {
                        index * 32 + bit < expected
                    };
                    assert_eq!(word & (1 << bit) != 0, pending);
                }
            }
        }
    }

    // Keep every value write intact. Exercise missing, duplicate, and
    // substituted visits independently of numerical validation.
    fn faulty_visits() -> String {
        let call = "finish_visit(group, lane, params[4], params[0]);";
        let shader = source();
        assert!(shader.contains(call));
        shader.replacen(
            call,
            r#"
            let n = params[0];
            if (!(n == 33u && lane == 32u) && !(n == 8193u && group == 32u)) {
                finish_visit(group, lane, params[4], n);
            }
            if (i == 0u && (n == 32u || n == 8193u)) {
                finish_visit(group, lane, params[4], n);
            }
            "#,
            1,
        )
    }

    fn shortened() -> String {
        let shader = source();
        assert!(shader.contains("params[0]"));
        shader.replace("params[0]", "(params[0] - 1u)")
    }

    #[test]
    fn visit_fault_shader_validates_without_a_device() {
        for shader in [faulty_visits(), shortened()] {
            let module = naga::front::wgsl::parse_str(&shader).unwrap();
            naga::valid::Validator::new(
                naga::valid::ValidationFlags::all(),
                naga::valid::Capabilities::empty(),
            )
            .validate(&module)
            .unwrap();
        }
    }

    #[test]
    #[cfg(not(target_arch = "wasm32"))]
    fn truncated_tensor_length_cannot_retire_all_visits_on_real_gpu() {
        let Some(runtime) = runtime::resident_test_runtime("tensor.extent") else {
            return;
        };
        let mut device = TensorDevice::new(runtime).unwrap();
        let kernels = Shared::get_mut(&mut device.0).unwrap();
        let gpu = kernels.runtime.context().device();
        let shader = shortened();
        kernels.pipeline = elementwise_pipeline(gpu, &kernels.layout, &shader, "main");
        kernels
            .residual_add
            .set(elementwise_pipeline(
                gpu,
                &kernels.layout,
                &shader,
                "residual_add",
            ))
            .unwrap();
        for n in [1, 33, 257, 513, 8193, 8194] {
            let x = device.upload(&[n], &vec![1.; n]).unwrap();
            // A view forces the layout descriptor shortened by this test.
            let rhs = device
                .upload(&[n + 1], &vec![1.; n + 1])
                .unwrap()
                .narrow(0, 1, n)
                .unwrap();
            assert!(packed_residual::Join::new(&x, &rhs).is_none());
            for y in [x.add(&x).unwrap(), x.residual_add(&rhs).unwrap()] {
                assert!(matches!(
                    y.snapshot().unwrap().read(),
                    Err(TensorError::NonFinite)
                ));
            }
        }
    }

    #[test]
    #[cfg(not(target_arch = "wasm32"))]
    fn visit_publication_rejects_incomplete_and_duplicate_masks_on_real_gpu() {
        let Some(runtime) = runtime::resident_test_runtime("tensor.visits") else {
            return;
        };
        let mut device = TensorDevice::new(runtime).unwrap();
        let kernels = Shared::get_mut(&mut device.0).unwrap();
        kernels.pipeline = elementwise_pipeline(
            kernels.runtime.context().device(),
            &kernels.layout,
            &faulty_visits(),
            "main",
        );
        for n in [31, 32, 33, 64, 65, 7936, 7937, 8193, 16385] {
            let x = device.upload(&[n], &vec![1.; n]).unwrap();
            let gpu = device.runtime().context().device();
            let mut abandoned = gpu.create_command_encoder(&Default::default());
            let missing = x
                .apply_into(&mut abandoned, ElementwiseOp::Identity, None)
                .unwrap();
            drop(abandoned);
            assert!(matches!(
                missing.snapshot().unwrap().read(),
                Err(TensorError::NonFinite)
            ));
            let y = x.apply(ElementwiseOp::Identity, None).unwrap();
            assert_eq!(y.flags().size(), 4);
            let read = y.snapshot().unwrap().read();
            if matches!(n, 32 | 33 | 8193) {
                assert!(matches!(read, Err(TensorError::NonFinite)));
                let scalar = y.narrow(0, 0, 1).unwrap();
                assert!(matches!(
                    scalar.add(&scalar).unwrap().snapshot().unwrap().read(),
                    Err(TensorError::NonFinite)
                ));
            } else {
                assert_eq!(read.unwrap(), vec![1.; n]);
            }
        }
    }
}
