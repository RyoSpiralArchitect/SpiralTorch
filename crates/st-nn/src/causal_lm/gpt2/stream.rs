//! Read and hash the admitted archive in physical byte order. Each projection
//! is packed before reading the next tensor; the whole input is never copied.
use super::*;
use crate::weights::{
    decode_f32_chunk, f32_word_bytes, staged_header_len, staged_index, WeightLoadLimits,
};
use safetensors::tensor::TensorInfo;
use std::future::Future;
use std::ops::Range;

const PAYLOAD_BYTES: usize = 1 << 20;
const CHUNK_VALUES: usize = PAYLOAD_BYTES / 4;

#[cfg(test)]
#[path = "stream_packing_tests.rs"]
mod packing_tests;

struct Reader<F, Observe> {
    read: F,
    observe: Observe,
    progress: CausalLmGpt2ImportProgress,
    digest: Sha256,
}

impl<F, Fut, Observe> Reader<F, Observe>
where
    F: FnMut(Range<usize>) -> Fut,
    Fut: Future<Output = CausalLmResult<Vec<u8>>>,
    Observe: FnMut(CausalLmGpt2ImportProgress) -> CausalLmResult<()>,
{
    fn report(&mut self) -> CausalLmResult<()> {
        (self.observe)(self.progress)
    }

    async fn take(&mut self, count: usize) -> CausalLmResult<Vec<u8>> {
        let offset = self.progress.bytes_read;
        let end = offset
            .checked_add(count)
            .filter(|&n| n <= self.progress.total_bytes)
            .ok_or("staged safetensors read exceeds file size")?;
        let bytes = (self.read)(offset..end).await?;
        if bytes.len() != count {
            return Err("staged safetensors read returned a wrong byte count".into());
        }
        self.digest.update(&bytes);
        self.progress.bytes_read = end;
        self.report()?;
        Ok(bytes)
    }

    async fn f32(
        &mut self,
        name: &str,
        dtype: Dtype,
        word_bytes: usize,
        first: usize,
        chunk: &mut [f32],
    ) -> CausalLmResult<()> {
        debug_assert!(chunk.len() * word_bytes <= PAYLOAD_BYTES);
        let raw = self.take(chunk.len() * word_bytes).await?;
        Ok(decode_f32_chunk(name, dtype, &raw, first, chunk)?)
    }

    async fn mask(
        &mut self,
        name: &str,
        info: &TensorInfo,
        positions: usize,
    ) -> CausalLmResult<()> {
        let count: usize = info.shape.iter().product();
        if matches!(info.dtype, Dtype::BOOL | Dtype::U8) {
            for first in (0..count).step_by(PAYLOAD_BYTES) {
                let bytes = self.take((count - first).min(PAYLOAD_BYTES)).await?;
                if !bytes
                    .iter()
                    .enumerate()
                    .all(|(i, &v)| v == mask_word(first + i, positions))
                {
                    return Err(bad_mask(name).into());
                }
            }
        } else {
            let word_bytes = f32_word_bytes(info.dtype)?;
            let mut scratch = zeroed(count.min(CHUNK_VALUES))?;
            for first in (0..count).step_by(CHUNK_VALUES) {
                let values = &mut scratch[..(count - first).min(CHUNK_VALUES)];
                self.f32(name, info.dtype, word_bytes, first, values)
                    .await?;
                if !values
                    .iter()
                    .enumerate()
                    .all(|(i, &v)| v == f32::from(mask_word(first + i, positions)))
                {
                    return Err(bad_mask(name).into());
                }
            }
        }
        Ok(())
    }

    async fn tensor(
        &mut self,
        name: &str,
        info: &TensorInfo,
        spec: &TensorSpec,
    ) -> CausalLmResult<Prepared> {
        let word_bytes = f32_word_bytes(info.dtype)?;
        let (rows, cols) = match spec.shape.as_slice() {
            &[n] => (1, n),
            &[rows, cols] => (rows, cols),
            _ => return Err("invalid admitted GPT-2 tensor rank".into()),
        };
        if matches!(spec.storage, Storage::Rows | Storage::PackedTranspose) {
            let mut tensor = Tensor::zeros(rows, cols)?;
            for (i, chunk) in tensor.data_mut().chunks_mut(CHUNK_VALUES).enumerate() {
                self.f32(name, info.dtype, word_bytes, i * CHUNK_VALUES, chunk)
                    .await?;
            }
            return if matches!(spec.storage, Storage::Rows) {
                Ok(Prepared::Rows(tensor))
            } else {
                Ok(Prepared::Packed(PackedB::from_tensor_transpose(
                    &tensor,
                    Tile::col_major(),
                )?))
            };
        }
        // Fill final column-major storage as windows arrive. Packing the transpose of
        // this uniquely owned row-major tensor shares its buffer rather than copying it.
        let mut transposed = Tensor::zeros(cols, rows)?;
        let target = transposed.data_mut();
        let count = target.len();
        let mut window = zeroed(count.min(CHUNK_VALUES))?;
        for first in (0..count).step_by(CHUNK_VALUES) {
            let values = &mut window[..(count - first).min(CHUNK_VALUES)];
            self.f32(name, info.dtype, word_bytes, first, values)
                .await?;
            for (i, &value) in values.iter().enumerate() {
                let flat = first + i;
                target[(flat % cols) * rows + flat / cols] = value;
            }
        }
        Ok(Prepared::Packed(PackedB::from_tensor_transpose(
            &transposed,
            Tile::col_major(),
        )?))
    }
}

fn zeroed(count: usize) -> CausalLmResult<Vec<f32>> {
    let mut values = Vec::new();
    values
        .try_reserve_exact(count)
        .map_err(|e| WeightLoadError::Allocation(e.to_string()))?;
    values.resize(count, 0.);
    Ok(values)
}

enum Prepared {
    Rows(Tensor),
    Packed(PackedB),
}

#[derive(Default)]
struct PreparedWeights(BTreeMap<String, Prepared>);

impl WeightSource for PreparedWeights {
    fn matrix(&mut self, name: &str, rows: usize, cols: usize) -> CausalLmResult<Tensor> {
        match self.0.remove(name) {
            Some(Prepared::Rows(t)) if t.shape() == (rows, cols) => Ok(t),
            _ => Err(format!("invalid admitted row storage: {name}").into()),
        }
    }

    fn packed(&mut self, name: &str, input: usize, output: usize) -> CausalLmResult<PackedB> {
        match self.0.remove(name) {
            Some(Prepared::Packed(t)) if (t.inner(), t.cols()) == (input, output) => Ok(t),
            _ => Err(format!("invalid admitted projection storage: {name}").into()),
        }
    }

    fn separate_head(&mut self, vocab: usize, width: usize) -> CausalLmResult<PackedB> {
        self.packed("lm_head.weight", width, vocab)
    }
}

pub(in crate::causal_lm) async fn load<F, Fut, Observe>(
    (c, lag): (CausalLmConfig, Option<CausalLmKeyLag>),
    file_len: usize,
    limits: CausalLmLimits,
    archive_limits: WeightLoadLimits,
    read: F,
    observe: Observe,
    expected_archive_id: Option<&str>,
) -> CausalLmResult<NativeCausalLm>
where
    F: FnMut(Range<usize>) -> Fut,
    Fut: Future<Output = CausalLmResult<Vec<u8>>>,
    Observe: FnMut(CausalLmGpt2ImportProgress) -> CausalLmResult<()>,
{
    archive_limits.validate()?;
    if !(8..=archive_limits.max_file_bytes).contains(&file_len) {
        return Err("invalid staged safetensors file size".into());
    }
    let mut reader = Reader {
        read,
        observe,
        progress: CausalLmGpt2ImportProgress {
            phase: CausalLmGpt2ImportPhase::Header,
            bytes_read: 0,
            total_bytes: file_len,
            tensors_prepared: 0,
            total_tensors: None,
        },
        digest: Sha256::new(),
    };
    reader.report()?;
    let prefix = reader.take(8).await?;
    let header_len = staged_header_len(prefix.as_slice().try_into()?, file_len, archive_limits)?;
    let header = reader.take(header_len).await?;
    let data_start = reader.progress.bytes_read;
    let index = staged_index(&header, file_len - data_start, archive_limits)?;
    drop(header);
    let admission = admit(c, lag, &index, limits)?;
    let names = index.offset_keys();
    for name in &names {
        let info = index.info(name).ok_or("missing staged tensor")?;
        let raw_mask =
            admission.masks.contains(name) && matches!(info.dtype, Dtype::BOOL | Dtype::U8);
        if !raw_mask && info.shape.iter().product::<usize>() > archive_limits.max_tensor_elements {
            return Err(WeightLoadError::Limit("tensor exceeds element budget").into());
        }
    }
    let mut prepared = PreparedWeights::default();
    reader.progress.phase = CausalLmGpt2ImportPhase::Tensors;
    reader.progress.total_tensors = Some(names.len());
    reader.report()?;
    for name in names {
        let info = index.info(&name).ok_or("missing staged tensor")?;
        if data_start.checked_add(info.data_offsets.0) != Some(reader.progress.bytes_read) {
            return Err("staged safetensors tensor order changed".into());
        }
        if admission.masks.contains(&name) {
            reader.mask(&name, info, admission.c.positions).await?;
        } else {
            let spec = admission
                .expected
                .get(&name)
                .ok_or("missing admitted tensor spec")?;
            let value = reader.tensor(&name, info, spec).await?;
            prepared.0.insert(name, value);
        }
        reader.progress.tensors_prepared += 1;
        reader.report()?;
    }
    if reader.progress.bytes_read != file_len {
        return Err("staged safetensors did not consume the entire file".into());
    }
    let archive_id = format!("sha256:{:x}", std::mem::take(&mut reader.digest).finalize());
    if expected_archive_id.is_some_and(|expected| expected != archive_id.as_str()) {
        return Err("GPT-2 archive digest differs from pinned archive identity".into());
    }
    reader.progress.phase = CausalLmGpt2ImportPhase::Assembly;
    reader.report()?;
    let result = assemble(admission, &mut prepared, limits, archive_id)?;
    if !prepared.0.is_empty() {
        return Err("staged GPT-2 weights left unconsumed".into());
    }
    reader.progress.phase = CausalLmGpt2ImportPhase::Ready;
    reader.report()?;
    Ok(result)
}
