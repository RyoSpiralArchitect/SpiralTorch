// SPDX-License-Identifier: AGPL-3.0-or-later
use super::super::checkpoint::digest;
use super::*;
use st_kernel_contracts::adamw::AdamWState;

// Fixed LE header: magic, embedded byte count, beta1/beta2/eps,
// gate/QKV accepted clocks, total accepted steps.
const MAGIC: &[u8; 8] = b"STQADW01";
const HEADER: usize = 40;

impl QueryGeometryAdamW {
    pub const MAX_CHECKPOINT_BYTES: usize = HEADER + 3 * QueryGeometryRouter::MAX_CHECKPOINT_BYTES;

    /// Store the entire router and its two moment pairs under one pin.
    /// The next batch, rates and decays remain caller-owned.
    pub fn checkpoint(&self) -> CausalLmResult<(Vec<u8>, String)> {
        let model = self.router.checkpoint_bytes()?;
        let n = self.gate.first.len() + self.qkv.first.len();
        let mut bytes = Vec::with_capacity(HEADER + model.len() + 8 * n);
        bytes.extend_from_slice(MAGIC);
        bytes.extend_from_slice(&u32::try_from(model.len())?.to_le_bytes());
        for v in [
            self.config.beta1(),
            self.config.beta2(),
            self.config.epsilon(),
        ] {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        for count in self.steps() {
            bytes.extend_from_slice(&count.to_le_bytes());
        }
        bytes.extend_from_slice(&self.revision.to_le_bytes());
        bytes.extend_from_slice(&model);
        for slot in [&self.gate, &self.qkv] {
            for &v in slot.first.iter().chain(&slot.second) {
                bytes.extend_from_slice(&v.to_le_bytes());
            }
        }
        let id = digest(&bytes);
        Ok((bytes, id))
    }
}

impl NativeCausalLm {
    /// Load an optimizer with a new router identity. Recompute the loss
    /// from that router rather than submitting a pre-restore gradient.
    pub fn restore_query_adamw(
        &self,
        bytes: &[u8],
        expected_id: &str,
    ) -> CausalLmResult<QueryGeometryAdamW> {
        if !(HEADER..=QueryGeometryAdamW::MAX_CHECKPOINT_BYTES).contains(&bytes.len())
            || !bytes.starts_with(MAGIC)
            || expected_id.len() != 71
            || digest(bytes) != expected_id
        {
            return Err("query AdamW checkpoint format, size or digest mismatch".into());
        }
        let word =
            |i: usize| u32::from_le_bytes([bytes[i], bytes[i + 1], bytes[i + 2], bytes[i + 3]]);
        let size = word(8) as usize;
        if size > bytes.len() - HEADER || size > QueryGeometryRouter::MAX_CHECKPOINT_BYTES {
            return Err("invalid query AdamW embedded size".into());
        }
        let [b1, b2, eps] = [word(12), word(16), word(20)].map(f32::from_bits);
        let config = AdamWConfig::new(b1, b2, eps)?;
        let counts = [word(24), word(28)];
        let revision = u64::from_le_bytes(bytes[32..HEADER].try_into()?);
        if revision > counts.iter().map(|&v| u64::from(v)).sum::<u64>() {
            return Err("inconsistent query AdamW revision".into());
        }
        let (model, data) = bytes[HEADER..].split_at(size);
        let router = self.decode_query_geometry(model)?;
        let sizes = [router.parameters().len(), router.qkv_weights()?.len()];
        if data.len() != 8 * (sizes[0] + sizes[1]) {
            return Err("wrong query AdamW moment payload length".into());
        }
        let shapes = shapes(&router);
        let mut values = data
            .chunks_exact(4)
            .map(|v| f32::from_le_bytes([v[0], v[1], v[2], v[3]]));
        let slots = (0..2)
            .map(|i| AdamWSlot {
                shape: shapes[i].clone(),
                first: values.by_ref().take(sizes[i]).collect(),
                second: values.by_ref().take(sizes[i]).collect(),
                steps: counts[i],
            })
            .collect();
        let state = AdamWState { config, slots };
        state.validate(&shapes, revision)?;
        let [gate, qkv]: [AdamWSlot; 2] = state
            .slots
            .try_into()
            .map_err(|_| "expected two query AdamW slots")?;
        Ok(QueryGeometryAdamW {
            router,
            config,
            gate: Arc::new(gate),
            qkv: Arc::new(qkv),
            revision,
        })
    }
}
