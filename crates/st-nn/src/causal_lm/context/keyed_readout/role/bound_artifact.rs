//! Durable inference parameters for compatible prepared bound-role readouts.
use super::*;
use crate::causal_lm::readout_policy::TrainingHeadPack;
use serde::Deserialize;
use sha2::{Digest, Sha256};

const SCHEMA: &str = "spiraltorch.bound_role_artifact.v1";

#[derive(Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub(super) enum CachedRolePack {
    Panels,
    Transpose,
}

impl CachedRolePack {
    pub(super) fn of(m: &NativeCausalLm, captured: bool) -> Option<Self> {
        m.keyed_cached_pack(captured).map(|p| match p {
            TrainingHeadPack::Panels(_) => Self::Panels,
            TrainingHeadPack::Transpose(_) => Self::Transpose,
        })
    }
}

#[derive(PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Runtime {
    base_model_identity: String,
    geometry_artifact_id: String,
    lora_artifact_id: Option<String>,
    slot: (usize, usize),
    width: usize,
    vocabulary: usize,
    context: usize,
    readout_accumulator: CausalLmReadoutAccumulator,
    forward_storage: String,
    use_existing_pack: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pack_kind: Option<CachedRolePack>,
    host_attention_exp: String,
    host_gelu_tanh: String,
}

impl Runtime {
    // A v1 writer could record a warm training cache without its layout. Only
    // f64 forward is independent of both possible layouts. Keep the wire
    // fields unchanged so the pinned artifact and its checkpoints stay valid.
    fn legacy_f64_pack(&self) -> bool {
        self.use_existing_pack
            && self.pack_kind.is_none()
            && self.readout_accumulator.forward_precision() == CausalLmHeadPrecision::F64
    }

    fn admits_pack(&self, storage: CausalLmForwardStorage) -> bool {
        match (self.use_existing_pack, self.pack_kind) {
            (false, None) => true,
            (true, _) if storage == CausalLmForwardStorage::OriginalPacked => false,
            (true, None) => self.legacy_f64_pack(),
            (true, Some(kind)) => {
                self.readout_accumulator.forward_precision() == CausalLmHeadPrecision::F32
                    && (kind == CachedRolePack::Panels
                        || storage == CausalLmForwardStorage::PreferCachedTranspose)
            }
            _ => false,
        }
    }

    fn matches_current(&self, mut current: Self) -> bool {
        if self.legacy_f64_pack() {
            current.use_existing_pack = true;
        }
        *self == current
    }

    fn of(r: &NativeCausalLmKeyedReadout) -> CausalLmResult<Self> {
        let m = &r.model;
        let pack_kind = CachedRolePack::of(m, r.use_existing_pack);
        Ok(Self {
            base_model_identity: m.base_model_identity().to_owned(),
            geometry_artifact_id: m
                .geometry_artifact_id()
                .ok_or("missing keyed geometry")?
                .to_owned(),
            lora_artifact_id: m.lora_artifact_id().map(str::to_owned),
            slot: r.slot,
            width: m.config.width,
            vocabulary: m.config.vocabulary,
            context: m.config.positions,
            readout_accumulator: m.readout_accumulator,
            forward_storage: m.forward_storage.as_str().to_owned(),
            use_existing_pack: pack_kind.is_some(),
            pack_kind,
            host_attention_exp: m.host_attention_exp().to_owned(),
            host_gelu_tanh: m.host_gelu_tanh().to_owned(),
        })
    }
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Payload {
    schema: String,
    runtime: Runtime,
    binding: CausalLmRoleBinding,
    routes: Vec<CausalLmTokenCueRoute>,
    site: CausalLmRoleSite,
    gain_bits: u32,
    shared_bits: Vec<u32>,
    role_bits: Vec<u32>,
}

fn route_key(r: &CausalLmTokenCueRoute) -> (usize, usize, usize) {
    (r.position, r.positive_id, r.negative_id)
}

fn valid_id(id: &str) -> bool {
    id.strip_prefix("sha256:").is_some_and(|s| {
        s.len() == 64
            && s.bytes()
                .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
    })
}

/// A bound matrix and its application contract, not a certificate of training
/// or of a margin guarantee on new inputs. The caller pins the artifact ID.
pub struct NativeCausalLmBoundRoleArtifact {
    payload: Payload,
    id: String,
    shared: Vec<f32>,
    role: Vec<f32>,
}

pub(super) struct BoundRoleGenerationCue {
    pub(super) shared: Vec<f32>,
    pub(super) mixed: Vec<f32>,
    pub(super) gain: f32,
    pub(super) site: CausalLmRoleSite,
}

impl NativeCausalLmBoundRoleArtifact {
    pub const MAX_PAYLOAD_BYTES: usize = 1024 * 1024;
    pub const MAX_READOUTS: usize = 2 * MAX_PAIRED_ROLE_BANK_PAIRS;

    pub fn admit_readout_count(count: usize) -> CausalLmResult<()> {
        if !(1..=Self::MAX_READOUTS).contains(&count) {
            return Err(format!(
                "bound role artifact needs 1..={} prepared readouts",
                Self::MAX_READOUTS
            )
            .into());
        }
        Ok(())
    }

    /// Wrap existing role parameters without preparing a training origin,
    /// reading target IDs, running gradients or evaluating the vocabulary.
    /// Every readout must have the same runtime and binding; their distinct
    /// selectors become the allowed routes, up to one training bank's limit.
    pub fn from_readouts(
        readouts: &[&NativeCausalLmBoundRoleReadout],
        shared: &[f32],
        role: &[f32],
        gain: f32,
        site: CausalLmRoleSite,
    ) -> CausalLmResult<Self> {
        Self::admit_readout_count(readouts.len())?;
        Self::freeze(readouts.iter().copied(), shared, role, gain, site)
    }

    pub(super) fn freeze<'a>(
        mut readouts: impl Iterator<Item = &'a NativeCausalLmBoundRoleReadout>,
        shared: &[f32],
        role: &[f32],
        gain: f32,
        site: CausalLmRoleSite,
    ) -> CausalLmResult<Self> {
        let first = readouts
            .next()
            .ok_or("bound role artifact needs a readout")?;
        let (r, binding) = first.layout();
        let runtime = Runtime::of(r)?;
        let mut routes = vec![r.role_route()?.selector];
        for readout in readouts {
            let (next, b) = readout.layout();
            if Runtime::of(next)? != runtime || b != binding {
                return Err("bound role artifact needs one runtime and binding".into());
            }
            routes.push(next.role_route()?.selector);
        }
        routes.sort_unstable_by_key(route_key);
        routes.dedup();
        if shared.len() != runtime.width || role.len() != first.role_values() {
            return Err("invalid bound role artifact matrix or shared cue length".into());
        }
        Self::admit(Payload {
            schema: SCHEMA.to_owned(),
            runtime,
            binding: binding.clone(),
            routes,
            site,
            gain_bits: gain.to_bits(),
            shared_bits: shared.iter().map(|v| v.to_bits()).collect(),
            role_bits: role.iter().map(|v| v.to_bits()).collect(),
        })
    }

    fn admit(payload: Payload) -> CausalLmResult<Self> {
        let r = &payload.runtime;
        let storage: CausalLmForwardStorage = r.forward_storage.parse()?;
        if payload.schema != SCHEMA
            || r.width == 0
            || !valid_id(&r.base_model_identity)
            || !valid_id(&r.geometry_artifact_id)
            || r.lora_artifact_id
                .as_deref()
                .is_some_and(|id| !valid_id(id))
            || !r.admits_pack(storage)
        {
            return Err("invalid bound role artifact runtime".into());
        }
        payload.binding.validate(r.context, r.width)?;
        if !(1..=MAX_PAIRED_ROLE_BANK_PAIRS).contains(&payload.routes.len())
            || payload
                .routes
                .windows(2)
                .any(|q| route_key(&q[0]) >= route_key(&q[1]))
        {
            return Err("invalid bound role artifact route set".into());
        }
        for &q in &payload.routes {
            q.admit(r.context, r.vocabulary)?;
        }
        if payload.shared_bits.len() != r.width
            || payload.role_bits.len() != r.width * payload.binding.axes.len()
            || !f32::from_bits(payload.gain_bits).is_finite()
            || payload
                .shared_bits
                .iter()
                .chain(&payload.role_bits)
                .any(|&v| !f32::from_bits(v).is_finite())
        {
            return Err("invalid bound role artifact values".into());
        }
        let canonical = serde_json::to_vec(&payload)?;
        if canonical.len() > Self::MAX_PAYLOAD_BYTES {
            return Err("bound role artifact exceeds byte budget".into());
        }
        let id = format!("sha256:{:x}", Sha256::digest(&canonical));
        let shared = payload
            .shared_bits
            .iter()
            .copied()
            .map(f32::from_bits)
            .collect();
        let role = payload
            .role_bits
            .iter()
            .copied()
            .map(f32::from_bits)
            .collect();
        Ok(Self {
            payload,
            id,
            shared,
            role,
        })
    }

    /// Verify a caller-pinned ID over the canonical payload, not over arbitrary
    /// JSON formatting. Binary32 words (including signed zero) are exact.
    pub fn from_json(json: &[u8], expected_id: &str) -> CausalLmResult<Self> {
        if json.len() > Self::MAX_PAYLOAD_BYTES || !valid_id(expected_id) {
            return Err("invalid bound role artifact size or expected ID".into());
        }
        let artifact = Self::admit(serde_json::from_slice(json)?)?;
        if artifact.id != expected_id {
            return Err("bound role artifact ID mismatch".into());
        }
        Ok(artifact)
    }

    pub fn to_json(&self) -> CausalLmResult<String> {
        Ok(serde_json::to_string(&self.payload)?)
    }

    pub fn artifact_id(&self) -> &str {
        &self.id
    }

    pub fn role_parameters(&self) -> &[f32] {
        &self.role
    }

    pub(super) fn validate_readout(
        &self,
        readout: &NativeCausalLmBoundRoleReadout,
    ) -> CausalLmResult<()> {
        let (r, binding) = readout.layout();
        let key = route_key(&r.role_route()?.selector);
        if !self.payload.runtime.matches_current(Runtime::of(r)?)
            || binding != &self.payload.binding
            || self
                .payload
                .routes
                .binary_search_by_key(&key, route_key)
                .is_err()
        {
            return Err("bound role artifact readout runtime, binding or route mismatch".into());
        }
        Ok(())
    }

    pub(super) fn generation_cue(
        &self,
        readout: &NativeCausalLmBoundRoleReadout,
    ) -> CausalLmResult<BoundRoleGenerationCue> {
        self.validate_readout(readout)?;
        Ok(BoundRoleGenerationCue {
            shared: self.shared.clone(),
            mixed: readout.mix(&self.role)?,
            gain: f32::from_bits(self.payload.gain_bits),
            site: self.payload.site,
        })
    }

    /// Apply the frozen values only on the admitted runtime, coordinates and
    /// selector set. The observed marker and features still come from the input.
    pub fn role_logits(
        &self,
        readout: &NativeCausalLmBoundRoleReadout,
    ) -> CausalLmResult<Vec<f32>> {
        self.validate_readout(readout)?;
        readout.role_logits(
            &self.shared,
            &self.role,
            f32::from_bits(self.payload.gain_bits),
            self.payload.site,
        )
    }
}
