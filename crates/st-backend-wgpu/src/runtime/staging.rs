//! Fresh staging maps for device snapshots. A zero value and a zero guard can
//! both be correct, so an entirely blank map must not be its own success proof.
use super::*;

const TAG: &[u8; 4] = b"STrb";
pub(super) const WORD: u64 = TAG.len() as u64;

/// Immutable, device-local copy source. Never writable by a tensor shader.
#[derive(Debug)]
pub(crate) struct ReadbackStamp(wgpu::Buffer);

impl ReadbackStamp {
    pub(crate) fn new(device: &wgpu::Device) -> Self {
        Self(
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("tensor.readback.stamp"),
                contents: TAG,
                usage: wgpu::BufferUsages::COPY_SRC,
            }),
        )
    }
}

/// A logical chunk still holds up to the device limit. At that exact
/// boundary the last payload word lives in a second, independently marked
/// map, so adding a stamp never displaces a previously legal tensor.
fn map_sizes(
    bytes: u64,
    limit: u64,
    stamped: bool,
    label: &str,
) -> Result<(u64, Option<u64>), WgpuRuntimeError> {
    let available = limit.min(isize::MAX as u64);
    if bytes == 0 {
        return Err(WgpuRuntimeError::ZeroSizedBuffer {
            resource: label.into(),
        });
    }
    if !bytes.is_multiple_of(WORD) {
        return Err(WgpuRuntimeError::UnalignedReadback {
            resource: label.into(),
            bytes,
        });
    }
    if bytes > available || (stamped && available < WORD * 2) {
        return Err(WgpuRuntimeError::DeviceLimit {
            resource: label.into(),
            required: if stamped { bytes.max(WORD * 2) } else { bytes },
            available,
        });
    }
    Ok(if !stamped {
        (bytes, None)
    } else if bytes <= available - WORD {
        (bytes + WORD, None)
    } else {
        (bytes, Some(WORD * 2))
    })
}

pub(crate) struct StagingChunk {
    first: ReadbackLease,
    tail: Option<ReadbackLease>,
    stamped: bool,
}

impl StagingChunk {
    pub(crate) fn new(
        device: &wgpu::Device,
        label: &str,
        bytes: u64,
        limit: u64,
        stamped: bool,
    ) -> Result<Self, WgpuRuntimeError> {
        let (first, tail) = map_sizes(
            bytes,
            limit.min(device.limits().max_buffer_size),
            stamped,
            label,
        )?;
        let allocate = |size| {
            ReadbackLease::unpooled(device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }))
        };
        Ok(Self {
            first: allocate(first),
            tail: tail.map(allocate),
            stamped,
        })
    }

    pub(crate) fn buffer(&self) -> &wgpu::Buffer {
        self.first.buffer()
    }

    pub(crate) fn maps(&self) -> usize {
        1 + usize::from(self.tail.is_some())
    }

    pub(crate) fn copy_from(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        source: &wgpu::Buffer,
        start: u64,
        offset: u64,
        bytes: u64,
    ) {
        let capacity = self.buffer().size() - if self.stamped { WORD } else { 0 };
        let here = bytes.min(capacity.saturating_sub(offset));
        if here > 0 {
            encoder.copy_buffer_to_buffer(source, start, self.buffer(), offset, here);
        }
        if here != bytes {
            // Callers preflight each span. Only its last aligned word can spill.
            let tail = self.tail.as_ref().expect("checked staging span");
            debug_assert_eq!((offset + here, bytes - here), (capacity, WORD));
            encoder.copy_buffer_to_buffer(source, start + here, tail.buffer(), 0, WORD);
        }
    }

    /// Issue on the same encoder after payload copies. This detects a blank
    /// staging map, not partial computation or corruption of individual values.
    pub(crate) fn stamp(&self, encoder: &mut wgpu::CommandEncoder, marker: &ReadbackStamp) {
        debug_assert!(self.stamped);
        for lease in std::iter::once(&self.first).chain(&self.tail) {
            let buffer = lease.buffer();
            encoder.copy_buffer_to_buffer(&marker.0, 0, buffer, buffer.size() - WORD, WORD);
        }
    }

    #[cfg(not(target_arch = "wasm32"))]
    pub(crate) fn read(
        &mut self,
        context: &WgpuContext,
        label: &str,
    ) -> Result<Vec<u8>, WgpuRuntimeError> {
        let mut bytes = self.first.read(context, READBACK_TIMEOUT, label)?;
        if self.stamped {
            strip_stamp(&mut bytes, label, 0)?;
        }
        if let Some(tail) = self.tail.as_mut() {
            let mut last = tail.read(context, READBACK_TIMEOUT, label)?;
            strip_stamp(&mut last, label, 1)?;
            bytes.extend_from_slice(&last);
        }
        Ok(bytes)
    }

    #[cfg(target_arch = "wasm32")]
    pub(crate) async fn read_async(
        self,
        context: WgpuContext,
        label: &str,
    ) -> Result<Vec<u8>, WgpuRuntimeError> {
        let mut bytes = self.first.read_async(context.clone(), label).await?;
        if self.stamped {
            strip_stamp(&mut bytes, label, 0)?;
        }
        if let Some(tail) = self.tail {
            let mut last = tail.read_async(context, label).await?;
            strip_stamp(&mut last, label, 1)?;
            bytes.extend_from_slice(&last);
        }
        Ok(bytes)
    }
}

fn strip_stamp(bytes: &mut Vec<u8>, label: &str, part: usize) -> Result<(), WgpuRuntimeError> {
    if bytes.len() < 2 * TAG.len()
        || !bytes.len().is_multiple_of(TAG.len())
        || !bytes.ends_with(TAG)
    {
        return Err(WgpuRuntimeError::Map {
            resource: label.into(),
            message: format!("missing tensor readback stamp in staging part {part}"),
        });
    }
    bytes.truncate(bytes.len() - TAG.len());
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn blank_maps_are_not_valid_zero_tensors() {
        for part in 0..=1 {
            for mut raw in [
                vec![],
                vec![0; 8],
                TAG.to_vec(),
                b"xxxxSTrX".to_vec(),
                b"12345STrb".to_vec(),
            ] {
                assert!(matches!(
                    strip_stamp(&mut raw, "snapshot", part),
                    Err(WgpuRuntimeError::Map { .. })
                ));
            }
            for value in [0u32, 0x8000_0000, 0xffff_ffff, u32::from_le_bytes(*TAG)] {
                let expected = value.to_le_bytes();
                let mut raw = expected.to_vec();
                raw.extend_from_slice(TAG);
                strip_stamp(&mut raw, "snapshot", part).unwrap();
                assert_eq!(raw, expected);
            }
        }
    }

    #[test]
    fn reserve_one_stamp_per_map_without_reducing_payload_limit() {
        for limit in 8..=64 {
            for bytes in (4..=limit).step_by(4) {
                assert_eq!(
                    map_sizes(bytes, limit, false, "raw").unwrap(),
                    (bytes, None)
                );
                let (head, tail) = map_sizes(bytes, limit, true, "checked").unwrap();
                assert!(head <= limit && head >= 8);
                assert_eq!(tail, (bytes + 4 > limit).then_some(8));
                assert_eq!(head - 4 + tail.map_or(0, |n| n - 4), bytes);
            }
        }
        for (size, limit) in [(0, 16), (2, 16), (4, 4), (12, 8), (u64::MAX - 3, u64::MAX)] {
            assert!(map_sizes(size, limit, true, "checked").is_err());
        }
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn blank_spilled_guard_cannot_be_accepted_when_enabled() {
        if std::env::var("SPIRALTORCH_RUN_WGPU_RUNTIME_TESTS").as_deref() != Ok("1") {
            return;
        }
        let (runtime, _) = ensure_default_runtime_blocking("snapshot.spill.guard").unwrap();
        assert_ne!(runtime.adapter_info().device_type, wgpu::DeviceType::Cpu);
        let context = runtime.context();
        let device = context.device();
        let buffer = upload_slice(device, "zero", &[0u32], wgpu::BufferUsages::COPY_SRC).unwrap();
        let mut chunk = StagingChunk::new(device, "snapshot", 8, 8, true).unwrap();
        let mut encoder = device.create_command_encoder(&Default::default());
        chunk.copy_from(&mut encoder, &buffer, 0, 0, 4);
        chunk.copy_from(&mut encoder, &buffer, 0, 4, 4);
        chunk.stamp(&mut encoder, &ReadbackStamp::new(device));
        encoder.clear_buffer(chunk.tail.as_ref().unwrap().buffer(), 0, None);
        context.queue().submit(Some(encoder.finish()));
        assert!(
            matches!(chunk.read(context, "snapshot"), Err(WgpuRuntimeError::Map { message, .. }) if message.contains("staging part 1"))
        );
    }
}
