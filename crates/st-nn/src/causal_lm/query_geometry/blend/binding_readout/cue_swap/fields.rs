// SPDX-License-Identifier: AGPL-3.0-or-later
//! Schema constraint shared by route fitting, prediction and restore.
use super::{CausalLmResult, QueryBindingReadout};
use std::sync::Arc;

#[derive(Clone, Debug)]
pub(super) struct RouteFields(Arc<[usize]>);

impl QueryBindingReadout {
    /// Maximum number of explicitly eligible offsets, not a limit on record length.
    pub const MAX_CUE_ROUTE_FIELDS: usize = 64;
}

impl RouteFields {
    pub(super) const MAX_BYTES: usize = 4 * (1 + QueryBindingReadout::MAX_CUE_ROUTE_FIELDS);

    fn check_count(count: usize, span: usize) -> CausalLmResult<()> {
        if !(2..=QueryBindingReadout::MAX_CUE_ROUTE_FIELDS.min(span)).contains(&count) {
            return Err("cue route needs 2..64 fields within the record span".into());
        }
        Ok(())
    }

    pub(super) fn checked(offsets: &[usize], span: usize) -> CausalLmResult<Self> {
        Self::check_count(offsets.len(), span)?;
        if offsets
            .iter()
            .any(|&v| v >= span || u32::try_from(v).is_err())
            || offsets.windows(2).any(|p| p[0] >= p[1])
        {
            return Err("expected strictly increasing in-record cue field offsets".into());
        }
        Ok(Self(Arc::from(offsets)))
    }

    pub(super) fn offsets(&self) -> &[usize] {
        &self.0
    }

    pub(super) fn encode(&self, bytes: &mut Vec<u8>) {
        bytes.extend_from_slice(&(self.0.len() as u32).to_le_bytes());
        for &offset in self.offsets() {
            bytes.extend_from_slice(&(offset as u32).to_le_bytes());
        }
    }

    pub(super) fn decode(bytes: &[u8], span: usize) -> CausalLmResult<(Self, &[u8])> {
        let (size, bytes) = bytes
            .split_first_chunk::<4>()
            .ok_or("missing cue field count")?;
        let n = u32::from_le_bytes(*size) as usize;
        Self::check_count(n, span)?;
        let (fields, rest) = bytes
            .split_at_checked(4 * n)
            .ok_or("truncated cue fields")?;
        let offsets: Vec<_> = fields
            .as_chunks::<4>()
            .0
            .iter()
            .map(|w| u32::from_le_bytes(*w) as usize)
            .collect();
        Ok((Self::checked(&offsets, span)?, rest))
    }
}
