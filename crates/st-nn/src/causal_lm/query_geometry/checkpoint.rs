// SPDX-License-Identifier: AGPL-3.0-or-later
//! Model state only. Retain the base and the expected digest separately.
use super::*;
use sha2::{Digest, Sha256};

const SCHEMA: &str = "spiraltorch.query_geometry_qkv.v1";
const MAX_HEADER: usize = 4096;

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Header {
    schema: String,
    base: String,
    lora: Option<String>,
    geometry: Option<String>,
    readout: CausalLmReadoutAccumulator,
    width: usize,
    heads: usize,
    layer: usize,
    energy: bool,
    basis: String,
    // Avoid decimal conversion of configuration floats across targets.
    controls: [u32; 4],
    #[serde(default, skip_serializing_if = "Option::is_none")]
    self_bias: Option<u32>,
}

pub(super) fn digest(bytes: &[u8]) -> String {
    format!("sha256:{:x}", Sha256::digest(bytes))
}

impl QueryGeometryRouter {
    pub const MAX_CHECKPOINT_BYTES: usize =
        4 + MAX_HEADER + 4 * (MAX_VALUES + super::super::qkv_training::MAX_VALUES);

    /// Pin the gate and the routed layer's packed QKV weights together.
    /// No optimizer, gradients, token cursor, or KV cache is included.
    pub fn checkpoint(&self) -> CausalLmResult<(Vec<u8>, String)> {
        let bytes = self.checkpoint_bytes()?;
        let pin = digest(&bytes);
        Ok((bytes, pin))
    }

    pub(super) fn checkpoint_bytes(&self) -> CausalLmResult<Vec<u8>> {
        let weights = self.qkv_weights()?;
        let mut bytes = self.policy_bytes()?;
        bytes.reserve_exact(4 * weights.len());
        for &v in weights {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        Ok(bytes)
    }

    pub(super) fn policy_bytes(&self) -> CausalLmResult<Vec<u8>> {
        let m = &self.model;
        let c = self.config;
        let header = serde_json::to_vec(&Header {
            schema: SCHEMA.into(),
            base: m.base_id.clone(),
            lora: m.lora_artifact_id().map(str::to_owned),
            geometry: m.geometry_artifact_id().map(str::to_owned),
            readout: m.readout_accumulator,
            width: m.config.width,
            heads: m.config.heads,
            layer: c.layer,
            energy: self.uses_innovation_energy(),
            basis: self.score_basis().key(),
            controls: [c.curvature, c.radius, c.raw_gain, c.decay].map(f32::to_bits),
            self_bias: (self.self_bias != 0.).then(|| self.self_bias.to_bits()),
        })?;
        if header.len() > MAX_HEADER {
            return Err("query geometry checkpoint header exceeds limit".into());
        }
        let mut bytes = Vec::with_capacity(4 + header.len() + 4 * self.parameters.len());
        bytes.extend_from_slice(&(header.len() as u32).to_le_bytes());
        bytes.extend_from_slice(&header);
        for &v in self.parameters.iter() {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        Ok(bytes)
    }
}

impl NativeCausalLm {
    /// Restore a new router on a matching source, without changing the model.
    /// The pin must come from a trusted channel; hashing is not authentication.
    pub fn restore_query_geometry(
        &self,
        bytes: &[u8],
        expected_id: &str,
    ) -> CausalLmResult<QueryGeometryRouter> {
        if !(4..=QueryGeometryRouter::MAX_CHECKPOINT_BYTES).contains(&bytes.len())
            || expected_id.len() != 71
            || digest(bytes) != expected_id
        {
            return Err("query geometry checkpoint size or digest mismatch".into());
        }
        self.decode_query_geometry(bytes)
    }

    // Both containers verify the digest of their entire payload before decoding.
    pub(super) fn decode_query_geometry(
        &self,
        bytes: &[u8],
    ) -> CausalLmResult<QueryGeometryRouter> {
        self.decode_query_policy(bytes, true)
    }

    pub(super) fn decode_query_policy(
        &self,
        bytes: &[u8],
        packed_qkv: bool,
    ) -> CausalLmResult<QueryGeometryRouter> {
        if !(4..=QueryGeometryRouter::MAX_CHECKPOINT_BYTES).contains(&bytes.len()) {
            return Err("invalid embedded query geometry size".into());
        }
        let n = u32::from_le_bytes(bytes[..4].try_into()?) as usize;
        if n > MAX_HEADER || n > bytes.len() - 4 {
            return Err("invalid query geometry header size".into());
        }
        let raw = &bytes[4..4 + n];
        let h: Header = serde_json::from_slice(raw)?;
        if h.schema != SCHEMA
            || h.base != self.base_id
            || h.lora.as_deref() != self.lora_artifact_id()
            || h.geometry.as_deref() != self.geometry_artifact_id()
            || h.readout != self.readout_accumulator
            || h.width != self.config.width
            || h.heads != self.config.heads
            || serde_json::to_vec(&h)? != raw
        {
            return Err("query geometry checkpoint owner or schema mismatch".into());
        }
        let [curvature, radius, raw_gain, decay] = h.controls.map(f32::from_bits);
        let cfg = QueryGeometryConfig {
            layer: h.layer,
            curvature,
            radius,
            raw_gain,
            decay,
        };
        let features = if h.energy {
            Features::Energy
        } else {
            Features::Components
        };
        let basis: Source = h.basis.parse()?;
        let params = self.gate_count(cfg, features)?;
        let weights = if packed_qkv {
            NativeCausalLmQkvAdamW::size(self, cfg.layer)?
        } else {
            0
        };
        let data = &bytes[4 + n..];
        if data.len() != 4 * (params + weights) {
            return Err("wrong query geometry checkpoint payload length".into());
        }
        let decode = |raw: &[u8]| -> CausalLmResult<Vec<f32>> {
            raw.chunks_exact(4)
                .map(|x| {
                    let v = f32::from_le_bytes(x.try_into()?);
                    if !v.is_finite() {
                        return Err("nonfinite query geometry checkpoint value".into());
                    }
                    Ok(v)
                })
                .collect()
        };
        let (params, weights) = data.split_at(4 * params);
        let mut router = self
            .gate(cfg, decode(params)?, features)?
            .with_score_basis(basis)?;
        if let Some(bits) = h.self_bias {
            let bias = f32::from_bits(bits);
            if bias == 0. {
                return Err("zero query self bias must be omitted".into());
            }
            router = router.with_self_bias(f64::from(bias))?;
        }
        if packed_qkv {
            NativeCausalLmQkvAdamW::install_projection(
                Arc::make_mut(&mut router.model),
                cfg.layer,
                decode(weights)?,
            )?;
        }
        Ok(router)
    }
}
