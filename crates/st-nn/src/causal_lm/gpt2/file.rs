//! Native regular-file adapter for the same bounded importer used by WASM.
use super::*;
use crate::weights::{open_regular_weight_file, WeightLoadLimits};
use std::future::{ready, Future};
use std::io::Read;
use std::path::Path;
use std::task::{Context, Poll, Waker};

impl NativeCausalLm {
    /// Import a regular GPT-2 safetensors file by ranges, including a separate
    /// output table when the config declares untied embeddings. The required pin is
    /// `sha256:<64 lowercase hex>` over the archive bytes, not the base model ID.
    /// The ready event and model publication both require an exact pin match.
    pub fn from_gpt2_file_observed(
        config: &[u8],
        path: impl AsRef<Path>,
        expected_archive_id: &str,
        limits: CausalLmLimits,
        archive_limits: WeightLoadLimits,
        observe: impl FnMut(CausalLmGpt2ImportProgress) -> CausalLmResult<()>,
    ) -> CausalLmResult<Self> {
        if !expected_archive_id
            .strip_prefix("sha256:")
            .is_some_and(|digest| {
                digest.len() == 64
                    && digest
                        .bytes()
                        .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
            })
        {
            return Err(
                "expected GPT-2 archive ID must be sha256 plus 64 lowercase hex digits".into(),
            );
        }
        let (mut file, file_len) = open_regular_weight_file(path.as_ref(), archive_limits)?;
        let mut offset = 0;
        let read = |range: std::ops::Range<usize>| {
            let result = (|| {
                if range.start != offset || range.end > file_len {
                    return Err("nonsequential GPT-2 file read".into());
                }
                let mut bytes = Vec::new();
                bytes
                    .try_reserve_exact(range.len())
                    .map_err(|e| WeightLoadError::Allocation(e.to_string()))?;
                bytes.resize(range.len(), 0);
                file.read_exact(&mut bytes)?;
                offset = range.end;
                if offset == file_len && file.metadata()?.len() != file_len as u64 {
                    return Err("GPT-2 file length changed during import".into());
                }
                Ok(bytes)
            })();
            ready(result)
        };
        let mut future = std::pin::pin!(load_stream(
            super::config(config, limits)?,
            file_len,
            limits,
            archive_limits,
            read,
            observe,
            Some(expected_archive_id),
        ));
        // Every file read has completed before returning its ready future.
        match future
            .as_mut()
            .poll(&mut Context::from_waker(Waker::noop()))
        {
            Poll::Ready(model) => model,
            Poll::Pending => Err("synchronous GPT-2 file import unexpectedly suspended".into()),
        }
    }
}
