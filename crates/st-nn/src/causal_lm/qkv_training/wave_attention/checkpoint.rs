// SPDX-License-Identifier: AGPL-3.0-or-later
use super::*;

const MAGIC: &[u8; 4] = b"SWV1";
const PREFIX: usize = 12;

impl NativeCausalLmWaveAttention {
    pub const MAX_CHECKPOINT_BYTES: usize = PREFIX
        + CausalLmWaveConfig::MAX_JSON_BYTES
        + 4 * field::MAX_COEFFICIENTS
        + NativeCausalLmQkvAdamW::MAX_CHECKPOINT_BYTES;

    /// One external digest covers the sorted dictionary, clocks, raw f32
    /// coefficient bits and a complete source-bound QKV AdamW checkpoint.
    pub fn checkpoint(&self) -> CausalLmResult<(Vec<u8>, String)> {
        let config = serde_json::to_vec(&self.config)?;
        let (qkv, _) = self.qkv.checkpoint()?;
        let mut bytes =
            Vec::with_capacity(PREFIX + config.len() + 4 * self.coefficients().len() + qkv.len());
        bytes.extend_from_slice(MAGIC);
        bytes.extend_from_slice(&(config.len() as u32).to_le_bytes());
        bytes.extend_from_slice(&self.geometry_steps.to_le_bytes());
        bytes.extend_from_slice(&config);
        for x in self.coefficients() {
            bytes.extend_from_slice(&x.to_le_bytes());
        }
        bytes.extend_from_slice(&qkv);
        let pin = format!("sha256:{:x}", Sha256::digest(&bytes));
        Ok((bytes, pin))
    }

    pub fn restore(base: &NativeCausalLm, bytes: &[u8], pin: &str) -> CausalLmResult<Self> {
        if !(PREFIX..=Self::MAX_CHECKPOINT_BYTES).contains(&bytes.len())
            || !bytes.starts_with(MAGIC)
            || format!("sha256:{:x}", Sha256::digest(bytes)) != pin
        {
            return Err("wave checkpoint version, size or digest mismatch".into());
        }
        let n = u32::from_le_bytes(bytes[4..8].try_into()?) as usize;
        let steps = u32::from_le_bytes(bytes[8..12].try_into()?);
        let count = product(
            &[base.config.heads, 3],
            field::MAX_COEFFICIENTS,
            "wave weights",
        )?;
        if n > CausalLmWaveConfig::MAX_JSON_BYTES || bytes.len() < PREFIX + n + 4 * count {
            return Err("invalid wave checkpoint length".into());
        }
        let (json, tail) = bytes[PREFIX..].split_at(n);
        let (raw, inner) = tail.split_at(4 * count);
        let mut config = CausalLmWaveConfig::from_json(std::str::from_utf8(json)?)?;
        config.validate(base.config.vocabulary)?;
        if serde_json::to_vec(&config)? != json {
            return Err("noncanonical wave configuration".into());
        }
        let coefficients = raw
            .chunks_exact(4)
            .map(|x| f32::from_le_bytes([x[0], x[1], x[2], x[3]]))
            .collect();
        let weights = Tensor::from_vec(base.config.heads, 3, coefficients)?;
        config.check_weights(&weights)?;
        let qkv = NativeCausalLmQkvAdamW::restore_inner(
            base,
            inner,
            &format!("sha256:{:x}", Sha256::digest(inner)),
            true,
        )?;
        Ok(Self {
            qkv,
            config,
            weights,
            geometry_steps: steps,
        })
    }
}
