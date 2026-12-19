// SPDX-License-Identifier: AGPL-3.0-or-later
//! A single QKV owner, two policy-only gate records, then LE selector rows.
use super::super::checkpoint::digest;
use super::*;

const FORMATS: [(&[u8; 8], Selector); 6] = [
    (b"STQBLD01", Selector::Radial),
    (b"STQBLD02", Selector::Tilt),
    (b"STQBLD03", Selector::RadialTilt),
    (b"STQBLD04", Selector::RadialMagnitude),
    (b"STQBLD05", Selector::RadialInteraction),
    (b"STQBLD06", Selector::RadialSquare),
];
const HEADER: usize = 8 + 3 * 4;
// Same three lengths as the legacy header, then one little-endian u32.
const AXIS: &[u8; 8] = b"STQBLD07";
// One head-major vector, of decoder width in total, before the policy records.
const DIRECTIONS: &[u8; 8] = b"STQBLD08";
const ALIGNED: [(&[u8; 8], QueryValueAlignment); 8] = [
    (b"STQBLD09", QueryValueAlignment::Signed),
    (b"STQBLD10", QueryValueAlignment::Magnitude),
    (b"STQBLD11", QueryValueAlignment::Additive),
    (b"STQBLD12", QueryValueAlignment::Amplitude),
    (b"STQBLD13", QueryValueAlignment::Competition),
    (b"STQBLD14", QueryValueAlignment::Square),
    (b"STQBLD15", QueryValueAlignment::RadialOdd),
    (b"STQBLD16", QueryValueAlignment::RadialEven),
];

impl QueryGeometryBlend {
    pub const MAX_CHECKPOINT_BYTES: usize =
        HEADER + 4 + 3 * QueryGeometryRouter::MAX_CHECKPOINT_BYTES + 4 * MAX_VALUES;

    pub fn checkpoint(&self) -> CausalLmResult<(Vec<u8>, String)> {
        let [a, b, c] = &self.experts;
        let parts = [a.checkpoint_bytes()?, b.policy_bytes()?, c.policy_bytes()?];
        let mut bytes = Vec::with_capacity(
            HEADER + parts.iter().map(Vec::len).sum::<usize>() + 4 * self.parameters.len(),
        );
        let magic = if let Selector::Aligned(_, mode) = self.selector {
            ALIGNED
                .into_iter()
                .find(|&(_, m)| m == mode)
                .ok_or("unknown value alignment")?
                .0
        } else if self.query_directions().is_some() {
            DIRECTIONS
        } else if self.query_axis().is_some() {
            AXIS
        } else {
            FORMATS
                .into_iter()
                .find(|(_, s)| s == &self.selector)
                .ok_or("unknown selector")?
                .0
        };
        bytes.extend_from_slice(magic);
        for part in &parts {
            bytes.extend_from_slice(&u32::try_from(part.len())?.to_le_bytes());
        }
        if let Some(axis) = self.query_axis() {
            bytes.extend_from_slice(&u32::try_from(axis)?.to_le_bytes());
        }
        if let Some(directions) = self.query_directions() {
            for v in directions {
                bytes.extend_from_slice(&v.to_le_bytes());
            }
        }
        for part in parts {
            bytes.extend_from_slice(&part);
        }
        for &v in self.parameters() {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        let pin = digest(&bytes);
        Ok((bytes, pin))
    }
}

impl NativeCausalLm {
    /// Requires a trusted digest of the entire ordered blend. Do not infer
    /// ownership from a hash supplied alongside untrusted bytes.
    pub fn restore_query_blend(
        &self,
        bytes: &[u8],
        expected_id: &str,
    ) -> CausalLmResult<QueryGeometryBlend> {
        if !(HEADER..=QueryGeometryBlend::MAX_CHECKPOINT_BYTES).contains(&bytes.len())
            || expected_id.len() != 71
            || digest(bytes) != expected_id
        {
            return Err("invalid query blend header, size or digest".into());
        }
        let mut data = &bytes[HEADER..];
        let alignment = ALIGNED
            .into_iter()
            .find(|&(magic, _)| bytes.starts_with(magic));
        let selector = if bytes.starts_with(DIRECTIONS) || alignment.is_some() {
            let n = self
                .config
                .width
                .checked_mul(4)
                .ok_or("selector width overflow")?;
            let (values, rest) = data.split_at_checked(n).ok_or("missing query directions")?;
            data = rest;
            let directions: Vec<_> = values
                .chunks_exact(4)
                .map(|w| f32::from_le_bytes([w[0], w[1], w[2], w[3]]))
                .collect();
            match alignment {
                Some((_, mode)) => Selector::Aligned(directions.into(), mode),
                None => Selector::Directions(directions.into()),
            }
        } else if bytes.starts_with(AXIS) {
            let (word, rest) = data.split_at_checked(4).ok_or("missing selector axis")?;
            data = rest;
            Selector::QueryAxis(u32::from_le_bytes(word.try_into()?) as usize)
        } else {
            FORMATS
                .into_iter()
                .find(|&(magic, _)| bytes.starts_with(magic))
                .ok_or("unknown query blend format")?
                .1
        };
        let mut parts = [&[][..]; 3];
        for (part, word) in parts.iter_mut().zip(bytes[8..HEADER].chunks_exact(4)) {
            let n = u32::from_le_bytes(word.try_into()?) as usize;
            if n > data.len() || n > QueryGeometryRouter::MAX_CHECKPOINT_BYTES {
                return Err("invalid query blend gate size".into());
            }
            (*part, data) = data.split_at(n);
        }
        let first = self.decode_query_geometry(parts[0])?;
        if data.len() != 4 * first.selector_count(&selector)? {
            return Err("invalid query blend selector length".into());
        }
        let second = first.model.decode_query_policy(parts[1], false)?;
        let third = first.model.decode_query_policy(parts[2], false)?;
        let params = data
            .chunks_exact(4)
            .map(|w| f32::from_le_bytes([w[0], w[1], w[2], w[3]]))
            .collect();
        first.bind_selector(&second, &third, params, selector)
    }
}
