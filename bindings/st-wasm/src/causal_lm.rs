//! Bounded host-memory access to the st-nn decoder. JS never proposes or selects weights.
use crate::geometry_artifact::GeometryAdapterArtifact;
use crate::utils::{bounded_json_string_from_js, js_error, js_u32};
use js_sys::{Float32Array, JsString, Uint32Array, Uint8Array};
use serde::Deserialize;
use st_nn::causal_lm::{
    CausalLmChunkedPrefillLimits, CausalLmChunkedPrefillPlan, CausalLmDeclaredSetStep,
    CausalLmForwardStorage, CausalLmLimits, CausalLmReadoutAccumulator, DeclaredRivalRow,
    NativeCausalLm as Decoder, NativeCausalLmContext as CoreContext, MAX_DECLARED_RIVAL_IDS,
    MAX_LINE_MENU_CANDIDATES, MAX_LINE_MENU_TARGETS,
};
use st_nn::weights::{SafeTensorArchive, WeightLoadLimits};
use wasm_bindgen::prelude::*;

const FILE_BYTES: usize = 64 << 20;
const PARAMETERS: usize = 8 << 20;
const WINDOW_IDS: usize = 65_536;
const CACHE_VALUES: usize = 1 << 20;
const MAX_CHUNK_STEPS: usize = 64;
const TOTAL_CHUNK_ATTENTION_PAIRS: usize = 1 << 23;
const TOTAL_CHUNK_GEOMETRY_WORK: usize = 1 << 23;
const CHUNK_KV_PREFIX_COPY_VALUES: usize = 1 << 25;
const GPT2_LIMITS: CausalLmLimits = CausalLmLimits {
    max_parameter_elements: PARAMETERS,
    max_activation_elements: 1 << 20,
    max_attention_pairs: 1 << 20,
    max_logit_elements: 1 << 20,
    max_training_checkpoint_elements: 1 << 20,
};

#[wasm_bindgen(inline_js = r#"
const proto = Object.getPrototypeOf(Uint8Array.prototype);
const getter = (p, k) => Function.prototype.call.bind(Object.getOwnPropertyDescriptor(p, k).get);
const brand = getter(proto, Symbol.toStringTag), length = getter(proto, 'length');
const offset = getter(proto, 'byteOffset');
const buffer = getter(proto, 'buffer'), ordinary = getter(ArrayBuffer.prototype, 'byteLength');
const wasmBuffer = getter(WebAssembly.Memory.prototype, 'buffer');
const resizable = Object.getOwnPropertyDescriptor(ArrayBuffer.prototype, 'resizable')
    && getter(ArrayBuffer.prototype, 'resizable');
const Bytes = Uint8Array, Words = Uint32Array, copy = Function.prototype.call.bind(Bytes.prototype.set);
const Floats = Float32Array;
export function causalLmArchiveSnapshot(value, maximum) {
    if (brand(value) !== 'Uint8Array') throw new TypeError('weights must be a Uint8Array');
    ordinary(buffer(value)); // A concurrently writable SharedArrayBuffer is not a snapshot.
    const n = length(value);
    if (n < 8 || n > maximum) throw new RangeError('safetensors archive byte budget');
    const result = new Bytes(n);
    copy(result, value);
    return result;
}
export function causalLmIdCount(value, minimum, maximum) {
    if (brand(value) !== 'Uint32Array') throw new TypeError('token IDs must be a Uint32Array');
    ordinary(buffer(value));
    const n = length(value);
    if (n < minimum || n > maximum) throw new RangeError('invalid cached token count');
    return n;
}
export function causalLmIdSnapshot(value, admitted) {
    if (length(value) !== admitted) throw new RangeError('token count changed after admission');
    const result = new Words(admitted);
    copy(result, value);
    return result;
}
const Signed = Int32Array;
export function causalLmLabelSnapshot(value, admitted) {
    if (brand(value) !== 'Int32Array') throw new TypeError('labels must be an Int32Array');
    ordinary(buffer(value));
    if (length(value) !== admitted) throw new RangeError('label count differs from window');
    const result = new Signed(admitted);
    copy(result, value);
    return result;
}
export function causalLmStableIds(value, admitted, memory) {
    const backing = buffer(value);
    // Model admission and hashing may grow linear memory. Fixed host arrays can
    // wait for successful admission; aliases and resizable views cannot.
    // Expose only the intrinsic range, never caller-provided view properties.
    return backing === wasmBuffer(memory) || (resizable && resizable(backing))
        ? causalLmIdSnapshot(value, admitted) : new Words(backing, offset(value), admitted);
}
export function causalLmMenuSnapshot(prompt, n, choices, k) {
    if (length(prompt) !== n || length(choices) !== k)
        throw new RangeError('token count changed after admission');
    const result = new Words(n + k);
    copy(result, prompt);
    copy(result, choices, n);
    return result;
}
export function causalLmCueSnapshot(value, width) {
    if (brand(value) !== 'Float32Array') throw new TypeError('keyed prefix vector must be a Float32Array');
    ordinary(buffer(value));
    if (length(value) !== width) throw new RangeError('keyed prefix vector must have exactly the placement width');
    const result = new Floats(width);
    copy(result, value);
    return result;
}
export function causalLmPositionPairSnapshot(ids, left, right, n) {
    if (length(ids) !== n || length(left) !== n || length(right) !== n)
        throw new RangeError('suffix position count changed after admission');
    const result = new Words(3 * n);
    copy(result, ids);
    copy(result, left, n);
    copy(result, right, 2 * n);
    return result;
}
"#)]
extern "C" {
    #[wasm_bindgen(catch, js_name = causalLmArchiveSnapshot)]
    fn archive_snapshot(value: &JsValue, maximum: usize) -> Result<Uint8Array, JsValue>;
    #[wasm_bindgen(catch, js_name = causalLmIdCount)]
    fn id_count_between(
        value: &Uint32Array,
        minimum: usize,
        maximum: usize,
    ) -> Result<usize, JsValue>;
    #[wasm_bindgen(catch, js_name = causalLmIdSnapshot)]
    fn id_snapshot(value: &Uint32Array, admitted: usize) -> Result<Uint32Array, JsValue>;
    #[wasm_bindgen(catch, js_name = causalLmLabelSnapshot)]
    fn label_snapshot(value: &JsValue, admitted: usize) -> Result<js_sys::Int32Array, JsValue>;
    #[wasm_bindgen(catch, js_name = causalLmStableIds)]
    fn stable_ids(
        value: &Uint32Array,
        admitted: usize,
        memory: &JsValue,
    ) -> Result<Uint32Array, JsValue>;
    #[wasm_bindgen(catch, js_name = causalLmMenuSnapshot)]
    fn menu_snapshot(
        prompt: &Uint32Array,
        n: usize,
        choices: &Uint32Array,
        k: usize,
    ) -> Result<Uint32Array, JsValue>;
    #[wasm_bindgen(catch, js_name = causalLmCueSnapshot)]
    fn cue_snapshot(value: &Float32Array, width: usize) -> Result<Float32Array, JsValue>;
    #[wasm_bindgen(catch, js_name = causalLmPositionPairSnapshot)]
    fn position_pair_snapshot(
        ids: &Uint32Array,
        left: &Uint32Array,
        right: &Uint32Array,
        n: usize,
    ) -> Result<Uint32Array, JsValue>;
}

fn id_count(value: &Uint32Array, maximum: usize) -> Result<usize, JsValue> {
    id_count_between(value, 1, maximum)
}

fn admitted_ids(ids: &Uint32Array, admitted: usize) -> Result<Vec<usize>, JsValue> {
    Ok(snapshot_ids(id_snapshot(ids, admitted)?))
}

fn snapshot_ids(ids: Uint32Array) -> Vec<usize> {
    ids.to_vec().into_iter().map(|id| id as usize).collect()
}

fn menu_inputs(
    prompt: &Uint32Array,
    choices: &Uint32Array,
) -> Result<(usize, usize, Uint32Array), JsValue> {
    let n = id_count(prompt, WINDOW_IDS)?;
    let k = id_count(choices, MAX_LINE_MENU_CANDIDATES)?;
    // Both inputs may alias module memory. Take one bounded JS snapshot before
    // model-specific admission can allocate; only copy into Rust if it succeeds.
    Ok((n, k, menu_snapshot(prompt, n, choices, k)?))
}

fn geometry_site(path: &JsString) -> Result<String, JsValue> {
    bounded_json_string_from_js(
        path,
        Decoder::MAX_GEOMETRY_SITE_BYTES as u64,
        "geometry site",
    )
}

fn cache_value_limit(value: &JsValue) -> Result<usize, JsValue> {
    cache_value_limit_with_max(value, CACHE_VALUES)
}

fn cache_value_limit_with_max(value: &JsValue, maximum: usize) -> Result<usize, JsValue> {
    let budget = js_u32(value, "cache value limit")? as usize;
    if !(1..=maximum).contains(&budget) {
        return Err(js_error("invalid WASM cache value limit"));
    }
    Ok(budget)
}

fn chunked_limits(value: &JsValue) -> Result<CausalLmChunkedPrefillLimits, JsValue> {
    let steps = if value.is_undefined() {
        MAX_CHUNK_STEPS
    } else {
        js_u32(value, "chunk step limit")? as usize
    };
    if !(1..=MAX_CHUNK_STEPS).contains(&steps) {
        return Err(js_error("invalid WASM chunk step limit"));
    }
    Ok(CausalLmChunkedPrefillLimits {
        max_chunk_steps: steps,
        max_total_attention_pairs: TOTAL_CHUNK_ATTENTION_PAIRS,
        max_total_geometry_work: TOTAL_CHUNK_GEOMETRY_WORK,
        max_kv_prefix_copy_values: CHUNK_KV_PREFIX_COPY_VALUES,
    })
}

#[path = "causal_lm_lines.rs"]
mod lines;
pub use lines::{CausalLmLineGradients, CausalLmLineRayStep, CausalLmUnitPairStep};
#[path = "causal_lm_line_session.rs"]
mod line_session;
pub use line_session::{CausalLmLineCheckpoint, NativeCausalLmLineTrainingSession};
#[cfg(feature = "wasm-gpt2-blob-import")]
#[path = "causal_lm_blob_import.rs"]
mod blob_import;
#[cfg(feature = "wasm-gpt2-blob-import")]
pub use blob_import::CausalLmGpt2BlobImport;

fn tile_limit(value: &JsValue) -> Result<Option<usize>, JsValue> {
    if value.is_undefined() {
        Ok(None)
    } else {
        Ok(Some(js_u32(value, "readout tile budget")? as usize))
    }
}

// Call after admitting the length vector (including its sum).
fn packed_lines(content: &Uint32Array, lens: Vec<usize>) -> Result<Vec<Vec<usize>>, JsValue> {
    let n = id_count(content, MAX_LINE_MENU_TARGETS)?;
    if n != lens.iter().sum::<usize>() {
        return Err(JsValue::from_str(
            "packed content does not match candidate lengths",
        ));
    }
    let flat = admitted_ids(content, n)?;
    let mut remaining = flat.as_slice();
    Ok(lens
        .into_iter()
        .map(|len| {
            let (line, tail) = remaining.split_at(len);
            remaining = tail;
            line.to_vec()
        })
        .collect())
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct BatchWire {
    shape: [usize; 2],
    ids: Vec<usize>,
    labels: Option<Vec<i64>>,
    #[serde(default)]
    contrasts: Vec<(usize, usize, Vec<usize>)>,
}

/// Unshifted [batch,time] IDs, optional labels (-100 ignores) and sorted [position,target,rivals].
#[wasm_bindgen]
pub struct CausalLmDeclaredBatch {
    shape: [usize; 2],
    ids: Vec<usize>,
    labels: Option<Vec<i64>>,
    rows: Vec<DeclaredRivalRow>,
}

#[wasm_bindgen]
impl CausalLmDeclaredBatch {
    #[wasm_bindgen(js_name = fromJson)]
    pub fn from_json(value: &JsString) -> Result<Self, JsValue> {
        let text = bounded_json_string_from_js(value, 1 << 20, "causal batch")?;
        let v: BatchWire = serde_json::from_str(&text).map_err(js_error)?;
        let [b, t] = v.shape;
        let count = b.checked_mul(t).filter(|&n| n <= WINDOW_IDS);
        if b == 0
            || t < 2
            || count != Some(v.ids.len())
            || v.labels.as_ref().is_some_and(|x| Some(x.len()) != count)
        {
            return Err(js_error("invalid causal batch shape or window length"));
        }
        if v.contrasts.len() > v.ids.len()
            || v.contrasts.iter().map(|r| r.2.len()).sum::<usize>() > MAX_DECLARED_RIVAL_IDS
        {
            return Err(js_error("causal batch exceeds declared rival budget"));
        }
        Ok(Self {
            shape: v.shape,
            ids: v.ids,
            labels: v.labels,
            rows: v
                .contrasts
                .into_iter()
                .map(|(position, target, rivals)| DeclaredRivalRow {
                    position,
                    target,
                    rivals,
                })
                .collect(),
        })
    }
}

#[wasm_bindgen]
pub struct NativeCausalLm {
    model: Decoder,
    max_chunked_cache_values: usize,
}

#[path = "causal_lm/bound_role.rs"]
mod bound_role;
#[path = "causal_lm/wave_attention.rs"]
mod wave_attention;
pub use wave_attention::{
    CausalLmWaveAtlas, CausalLmWaveGradient, NativeCausalLmWaveAttention, NativeCausalLmWaveContext,
};
#[path = "causal_lm/lm_router.rs"]
mod lm_router;
pub use lm_router::{CausalLmRouterLoss, ProjectedQueryContext};
#[path = "causal_lm/metric_encoder.rs"]
mod metric_encoder;
pub use metric_encoder::{MetricEncoder, MetricEncoderContext, MetricEncoderLoss};
#[path = "causal_lm/query_geometry.rs"]
mod query_geometry;
pub use query_geometry::{
    QueryBindingCalibration, QueryBindingReadout, QueryBindingTransport, QueryFrameAlignment,
    QueryGeometryAdamW, QueryGeometryBlend, QueryGeometryBlendContext, QueryGeometryBlendLoss,
    QueryGeometryCalibration, QueryGeometryCheckpoint, QueryGeometryContext, QueryGeometryLoss,
    QueryGeometryRead, QueryGeometryRouter, QueryGeometryStability, QueryPairRows,
};
#[path = "causal_lm/keyed_readout.rs"]
mod keyed_readout;
pub use bound_role::{
    CausalLmBoundRoleGenerationCheckpoint, NativeCausalLmBoundRoleArtifact,
    NativeCausalLmBoundRoleGenerator, NativeCausalLmBoundRoleNllCases,
    NativeCausalLmBoundRolePrefix, NativeCausalLmBoundRoleReadout,
    NativeCausalLmBoundRoleReleasePairs, NativeCausalLmBoundRoleReleaseUpdate,
    NativeCausalLmInstructionPairFit, NativeCausalLmPositionedRoleProbe,
    NativeCausalLmPreparedBoundRoleContinuation, NativeCausalLmPreparedBoundRoleReleaseBank,
    NativeCausalLmSourceRadiusCases, NativeCausalLmSourceRadiusCohort,
    NativeCausalLmSourceRadiusCohortUpdate, NativeCausalLmSpanCommandGate,
    NativeCausalLmSpanDelegateFit, NativeCausalLmSpanDelegateResponse,
    NativeCausalLmSpanDelegateUpdate, NativeCausalLmSpanFieldReader,
    NativeCausalLmSpanResponseRoute, NativeCausalLmSpanResponseRouteFit,
    NativeCausalLmSpanResponseRouteUpdate,
};
pub use keyed_readout::{NativeCausalLmKeyedReadout, NativeCausalLmPairedRoleBank};

#[wasm_bindgen]
impl NativeCausalLm {
    /// One in-memory, bounded GPT-2-format safetensors archive. No network, GPU or model code.
    #[wasm_bindgen(js_name = fromGpt2)]
    pub fn from_gpt2(config: &JsString, weights: &JsValue) -> Result<Self, JsValue> {
        let config = bounded_json_string_from_js(config, 131_072, "GPT-2 config")?;
        let bytes = archive_snapshot(weights, FILE_BYTES)?.to_vec();
        let archive = SafeTensorArchive::from_owned_bytes(
            bytes,
            WeightLoadLimits {
                max_file_bytes: FILE_BYTES,
                max_header_bytes: 1 << 20,
                max_tensors: 4096,
                max_tensor_elements: PARAMETERS,
                ..Default::default()
            },
        )
        .map_err(js_error)?;
        Decoder::from_gpt2_json(config.as_bytes(), &archive, GPT2_LIMITS)
            .map(|model| Self {
                model,
                max_chunked_cache_values: CACHE_VALUES,
            })
            .map_err(js_error)
    }

    #[wasm_bindgen(getter, js_name = baseModelIdentity)]
    pub fn base_model_identity(&self) -> String {
        self.model.base_model_identity().to_owned()
    }

    #[wasm_bindgen(getter, js_name = hostAttentionExp)]
    pub fn host_attention_exp(&self) -> String {
        self.model.host_attention_exp().to_owned()
    }

    #[wasm_bindgen(getter, js_name = hostGeluTanh)]
    pub fn host_gelu_tanh(&self) -> String {
        self.model.host_gelu_tanh().to_owned()
    }

    #[wasm_bindgen(getter, js_name = readoutAccumulator)]
    pub fn readout_accumulator(&self) -> String {
        self.model.readout_accumulator().as_str().to_owned()
    }

    #[wasm_bindgen(js_name = withReadoutAccumulator)]
    pub fn with_readout_accumulator(&self, policy: &JsString) -> Result<Self, JsValue> {
        let name = bounded_json_string_from_js(policy, 32, "readout accumulator")?;
        let policy = name
            .parse::<CausalLmReadoutAccumulator>()
            .map_err(js_error)?;
        Ok(self.with_model(self.model.with_readout_accumulator(policy)))
    }

    #[wasm_bindgen(getter, js_name = forwardReadoutStorage)]
    pub fn forward_readout_storage(&self) -> String {
        self.model.forward_readout_storage().as_str().to_owned()
    }

    #[wasm_bindgen(getter, js_name = readoutPanelBytes)]
    pub fn readout_panel_bytes(&self) -> usize {
        self.model.readout_panel_bytes()
    }

    #[wasm_bindgen(getter, js_name = readoutPanelLaneKernel)]
    pub fn readout_panel_lane_kernel(&self) -> String {
        self.model.readout_panel_lane_kernel().to_owned()
    }

    #[wasm_bindgen(getter, js_name = preparedReadoutPanelBytes)]
    pub fn prepared_readout_panel_bytes(&self) -> usize {
        self.model.prepared_readout_panel_bytes()
    }

    /// Prepare optional f32 readout storage, enforcing the payload budget before allocation.
    #[wasm_bindgen(js_name = withPreparedReadoutPanels)]
    pub fn with_prepared_readout_panels(
        &self,
        #[wasm_bindgen(unchecked_param_type = "number")] max_panel_bytes: &JsValue,
    ) -> Result<Self, JsValue> {
        let limit = js_u32(max_panel_bytes, "readout panel bytes")? as usize;
        self.model
            .with_prepared_readout_panels(limit)
            .map(|model| self.with_model(model))
            .map_err(js_error)
    }

    #[wasm_bindgen(js_name = withForwardReadoutStorage)]
    pub fn with_forward_readout_storage(&self, storage: &JsString) -> Result<Self, JsValue> {
        let name = bounded_json_string_from_js(storage, 32, "forward readout storage")?;
        let storage = name.parse::<CausalLmForwardStorage>().map_err(js_error)?;
        Ok(self.with_model(self.model.with_forward_readout_storage(storage)))
    }

    #[wasm_bindgen(js_name = withGeometry)]
    pub fn with_geometry(&self, artifact: &GeometryAdapterArtifact) -> Result<Self, JsValue> {
        self.model
            .with_geometry(artifact.inner.clone())
            .map(|model| self.with_model(model))
            .map_err(js_error)
    }

    #[wasm_bindgen(js_name = withLora)]
    pub fn with_lora(
        &self,
        #[wasm_bindgen(unchecked_param_type = "number")] layer: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "number")] rank: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "number")] alpha: &JsValue,
    ) -> Result<NativeCausalLm, JsValue> {
        let alpha = alpha
            .as_f64()
            .ok_or_else(|| js_error("alpha must be numeric"))? as f32;
        self.model
            .with_lora(
                js_u32(layer, "LoRA layer")? as usize,
                js_u32(rank, "LoRA rank")? as usize,
                alpha,
            )
            .map(|model| self.with_model(model))
            .map_err(js_error)
    }

    #[wasm_bindgen(getter, js_name = loraArtifactId)]
    pub fn lora_artifact_id(&self) -> Option<String> {
        self.model.lora_artifact_id().map(str::to_owned)
    }

    #[wasm_bindgen(js_name = freezeLora)]
    pub fn freeze_lora(&self) -> Result<Self, JsValue> {
        self.model
            .freeze_lora()
            .map(|model| self.with_model(model))
            .map_err(js_error)
    }

    #[wasm_bindgen(getter, js_name = frozenLoraArtifactId)]
    pub fn frozen_lora_artifact_id(&self) -> Option<String> {
        self.model.frozen_lora_artifact_id().map(str::to_owned)
    }

    #[wasm_bindgen(js_name = frozenLoraJson)]
    pub fn frozen_lora_json(&self) -> Result<String, JsValue> {
        self.model.frozen_lora_to_json().map_err(js_error)
    }

    #[wasm_bindgen(js_name = withSingleGeometryAt)]
    pub fn with_single_geometry_at(&self, path: &JsString) -> Result<Self, JsValue> {
        let path = bounded_json_string_from_js(
            path,
            Decoder::MAX_GEOMETRY_SITE_BYTES as u64,
            "geometry site",
        )?;
        self.model
            .with_single_geometry_at(&path)
            .map(|model| self.with_model(model))
            .map_err(js_error)
    }

    #[wasm_bindgen(js_name = withDampedPrefixTransport)]
    pub fn with_damped_prefix_transport(
        &self,
        path: &JsString,
        options_json: Option<JsString>,
    ) -> Result<Self, JsValue> {
        self.attach_damped(path, options_json, false)
    }

    #[wasm_bindgen(js_name = withKeyedDampedPrefixTransport)]
    pub fn with_keyed_damped_prefix_transport(
        &self,
        path: &JsString,
        options_json: Option<JsString>,
    ) -> Result<Self, JsValue> {
        self.attach_damped(path, options_json, true)
    }

    #[wasm_bindgen(js_name = dampedPrefixTransportRetention)]
    pub fn damped_prefix_transport_retention(&self, path: &JsString) -> Result<f64, JsValue> {
        let path = bounded_json_string_from_js(
            path,
            Decoder::MAX_GEOMETRY_SITE_BYTES as u64,
            "geometry site",
        )?;
        self.model
            .damped_prefix_transport_retention(&path)
            .map_err(js_error)
    }

    #[wasm_bindgen(js_name = loraJson)]
    pub fn lora_json(&self) -> Result<String, JsValue> {
        self.model.lora_to_json().map_err(js_error)
    }

    #[wasm_bindgen(js_name = withLoraJson)]
    pub fn with_lora_json(
        &self,
        payload: &JsString,
        expected_id: &JsString,
    ) -> Result<NativeCausalLm, JsValue> {
        let id = bounded_json_string_from_js(expected_id, 71, "expected LoRA ID")?;
        let raw = bounded_json_string_from_js(
            payload,
            Decoder::MAX_LORA_ARTIFACT_BYTES as u64,
            "LoRA artifact",
        )?;
        self.model
            .with_lora_json_pinned(&raw, &id)
            .map(|model| self.with_model(model))
            .map_err(js_error)
    }

    #[wasm_bindgen(js_name = geometryArtifact)]
    pub fn geometry_artifact(&self) -> Option<GeometryAdapterArtifact> {
        self.model
            .geometry_artifact()
            .cloned()
            .map(|inner| GeometryAdapterArtifact { inner })
    }

    /// Final-position vocabulary logits for one nonempty prompt, without appending a target.
    #[wasm_bindgen(js_name = nextLogits)]
    pub fn next_logits(&self, prompt: &JsString) -> Result<Vec<f32>, JsValue> {
        let prompt = bounded_json_string_from_js(prompt, 1 << 20, "causal prompt")?;
        let ids: Vec<usize> = serde_json::from_str(&prompt).map_err(js_error)?;
        if ids.len() > WINDOW_IDS {
            return Err(js_error("causal prompt exceeds token budget"));
        }
        self.model
            .next_token_logits(&ids)
            .map(|row| row.data().to_vec())
            .map_err(js_error)
    }

    /// Own the model snapshot and its native K/V state, including causal geometry history.
    pub fn prefill(
        &self,
        prompt: &Uint32Array,
        #[wasm_bindgen(unchecked_param_type = "number")] max_cache_values: &JsValue,
    ) -> Result<NativeCausalLmContext, JsValue> {
        let budget = cache_value_limit(max_cache_values)?;
        let count = self
            .model
            .context_prefill_count(id_count(prompt, WINDOW_IDS)?, budget)
            .map_err(js_error)?;
        CoreContext::new(self.model.clone(), admitted_ids(prompt, count)?, budget)
            .map(|inner| NativeCausalLmContext { inner })
            .map_err(js_error)
    }

    /// Inspect the same admission and chunk schedule used by both chunked entry points.
    #[wasm_bindgen(js_name = planChunkedPrefillJson)]
    pub fn plan_chunked_prefill_json(
        &self,
        #[wasm_bindgen(unchecked_param_type = "number")] prompt_tokens: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "number")] max_cache_values: &JsValue,
        #[wasm_bindgen(unchecked_optional_param_type = "number")] max_chunk_steps: &JsValue,
    ) -> Result<String, JsValue> {
        let count = js_u32(prompt_tokens, "prompt token count")? as usize;
        let plan = self.admit_chunked_plan(
            count,
            cache_value_limit_with_max(max_cache_values, self.max_chunked_cache_values)?,
            chunked_limits(max_chunk_steps)?,
        )?;
        Ok(serde_json::json!({
            "schema": "spiraltorch.native_causal_lm.chunked_prefill_plan.v1",
            "chunk_steps": plan.chunk_steps,
            "chunks": plan.chunks,
            "attention_pairs": plan.attention_pairs,
            "geometry_prefix_work": plan.geometry_prefix_work,
            "kv_prefix_copy_values": plan.kv_prefix_copy_values,
        })
        .to_string())
    }

    /// Process a known prompt in bounded chunks and keep K/V and geometry history.
    #[wasm_bindgen(js_name = prefillChunked)]
    pub fn prefill_chunked(
        &self,
        prompt: &Uint32Array,
        #[wasm_bindgen(unchecked_param_type = "number")] max_cache_values: &JsValue,
        #[wasm_bindgen(unchecked_optional_param_type = "number")] max_chunk_steps: &JsValue,
    ) -> Result<NativeCausalLmContext, JsValue> {
        self.chunked_prefill(prompt, max_cache_values, max_chunk_steps, false)
    }

    /// Opt in to omitting unused final-block outputs without dropping K/V.
    /// A final-block geometry placement retains the full chunk schedule.
    #[wasm_bindgen(js_name = prefillChunkedLastOutput)]
    pub fn prefill_chunked_last_output(
        &self,
        prompt: &Uint32Array,
        #[wasm_bindgen(unchecked_param_type = "number")] max_cache_values: &JsValue,
        #[wasm_bindgen(unchecked_optional_param_type = "number")] max_chunk_steps: &JsValue,
    ) -> Result<NativeCausalLmContext, JsValue> {
        self.chunked_prefill(prompt, max_cache_values, max_chunk_steps, true)
    }

    #[wasm_bindgen(js_name = declaredSetNllJson)]
    pub fn declared_set_nll_json(&self, b: &CausalLmDeclaredBatch) -> Result<String, JsValue> {
        let scores = self
            .model
            .declared_set_nll(&b.ids, b.shape, b.labels.as_deref(), &b.rows)
            .map_err(js_error)?;
        serde_json::to_string(&scores).map_err(js_error)
    }

    #[wasm_bindgen(js_name = stepDeclaredSetGeometryAtDistance)]
    pub fn step_declared_set_geometry_at_distance(
        &self,
        b: &CausalLmDeclaredBatch,
        distance: &JsValue,
    ) -> Result<CausalLmDeclaredStep, JsValue> {
        let distance = distance
            .as_f64()
            .ok_or_else(|| js_error("distance must be a number"))?;
        let (model, report) = self
            .model
            .step_declared_set_geometry_at_distance(
                &b.ids,
                b.shape,
                b.labels.as_deref(),
                &b.rows,
                distance,
            )
            .map_err(js_error)?;
        Ok(CausalLmDeclaredStep {
            model: self.with_model(model),
            report,
        })
    }
}

impl NativeCausalLm {
    fn with_model(&self, model: Decoder) -> Self {
        Self {
            model,
            max_chunked_cache_values: self.max_chunked_cache_values,
        }
    }

    fn attach_damped(
        &self,
        path: &JsString,
        options: Option<JsString>,
        keyed: bool,
    ) -> Result<Self, JsValue> {
        let path = bounded_json_string_from_js(
            path,
            Decoder::MAX_GEOMETRY_SITE_BYTES as u64,
            "geometry site",
        )?;
        let options = options
            .as_ref()
            .map(|s| {
                bounded_json_string_from_js(
                    s,
                    Decoder::MAX_DAMPED_OPTIONS_BYTES as u64,
                    "damped transport options",
                )
            })
            .transpose()?;
        let json = options.as_deref().unwrap_or("{}").as_bytes();
        let model = if keyed {
            self.model
                .with_keyed_damped_prefix_transport_json(&path, json)
        } else {
            self.model.with_damped_prefix_transport_json(&path, json)
        };
        model.map(|model| self.with_model(model)).map_err(js_error)
    }

    fn admit_chunked_plan(
        &self,
        count: usize,
        budget: usize,
        limits: CausalLmChunkedPrefillLimits,
    ) -> Result<CausalLmChunkedPrefillPlan, JsValue> {
        if !(1..=WINDOW_IDS).contains(&count) {
            return Err(js_error("invalid cached token count"));
        }
        self.model
            .context_chunked_prefill_plan(count, budget, limits)
            .map_err(js_error)
    }

    fn chunked_prefill(
        &self,
        prompt: &Uint32Array,
        max_cache_values: &JsValue,
        max_chunk_steps: &JsValue,
        last_output: bool,
    ) -> Result<NativeCausalLmContext, JsValue> {
        let budget = cache_value_limit_with_max(max_cache_values, self.max_chunked_cache_values)?;
        let limits = chunked_limits(max_chunk_steps)?;
        let count = id_count(prompt, WINDOW_IDS)?;
        self.admit_chunked_plan(count, budget, limits)?;
        let ids = admitted_ids(prompt, count)?;
        let new_context = if last_output {
            CoreContext::new_chunked_prefill_last_output
        } else {
            CoreContext::new_chunked_prefill
        };
        new_context(self.model.clone(), ids, budget, limits)
            .map(|inner| NativeCausalLmContext { inner })
            .map_err(js_error)
    }
}

#[wasm_bindgen]
pub struct NativeCausalLmContext {
    inner: CoreContext,
}

#[wasm_bindgen]
impl NativeCausalLmContext {
    /// Score a sorted menu of packed content IDs and lengths, plus one separate stop per line.
    #[wasm_bindgen(js_name = scoreLinesJson)]
    pub fn score_lines_json(
        &self,
        content: &Uint32Array,
        lengths: &Uint32Array,
        #[wasm_bindgen(unchecked_param_type = "number")] stop_id: &JsValue,
        #[wasm_bindgen(unchecked_optional_param_type = "number")] max_tile_values: &JsValue,
    ) -> Result<String, JsValue> {
        let stop = js_u32(stop_id, "stop ID")? as usize;
        let cap = tile_limit(max_tile_values)?;
        self.inner.line_readout_tile_rows(cap).map_err(js_error)?;
        let lens = admitted_ids(lengths, id_count(lengths, MAX_LINE_MENU_CANDIDATES)?)?;
        self.inner
            .admit_line_lengths(&lens, stop)
            .map_err(js_error)?;
        let lines = packed_lines(content, lens)?;
        let r = self
            .inner
            .score_lines_with_tile_limit(&lines, stop, cap)
            .map_err(js_error)?;
        serde_json::to_string(&r).map_err(js_error)
    }

    /// Fork the prefix. No JS KV, hidden re-prefill or intermediate vocabulary readouts.
    #[wasm_bindgen(js_name = withSuffix)]
    pub fn with_suffix(&self, suffix: &Uint32Array) -> Result<Self, JsValue> {
        let count = self
            .inner
            .suffix_input_count(id_count(suffix, WINDOW_IDS)?)
            .map_err(js_error)?;
        self.inner
            .with_suffix(&admitted_ids(suffix, count)?)
            .map(|inner| Self { inner })
            .map_err(js_error)
    }

    #[wasm_bindgen(js_name = nextLogits)]
    pub fn next_logits(&self) -> Vec<f32> {
        self.inner.logit_values().to_vec()
    }

    #[wasm_bindgen(js_name = keyedPrefixWidth)]
    pub fn keyed_prefix_width(&self, path: &JsString) -> Result<usize, JsValue> {
        let path = geometry_site(path)?;
        self.inner.keyed_prefix_width(&path).map_err(js_error)
    }

    /// Content-only query at the cached time coordinate, without writing to the prefix.
    #[wasm_bindgen(js_name = readKeyedPrefix)]
    pub fn read_keyed_prefix(
        &self,
        path: &JsString,
        cue: &Float32Array,
    ) -> Result<Vec<f32>, JsValue> {
        let q = cue_snapshot(cue, self.inner.hidden_width())?;
        let path = geometry_site(path)?;
        self.inner
            .read_keyed_prefix(&path, &q.to_vec())
            .map_err(js_error)
    }

    /// Cue-only pullback at the existing cache position. No decoder or parameter update.
    #[wasm_bindgen(js_name = readKeyedPrefixCueVjp)]
    pub fn read_keyed_prefix_cue_vjp(
        &self,
        path: &JsString,
        cue: &Float32Array,
        upstream: &Float32Array,
    ) -> Result<Vec<f32>, JsValue> {
        // Even copying the site string can grow linear memory and detach a JS input view.
        let width = self.inner.hidden_width();
        let q = cue_snapshot(cue, width)?;
        let dy = cue_snapshot(upstream, width)?;
        let path = geometry_site(path)?;
        self.inner
            .read_keyed_prefix_cue_vjp(&path, &q.to_vec(), &dy.to_vec())
            .map_err(js_error)
    }

    #[wasm_bindgen(getter, js_name = cacheValues)]
    pub fn cache_values(&self) -> usize {
        self.inner.cache_values()
    }

    #[wasm_bindgen(getter, js_name = tokenCount)]
    pub fn token_count(&self) -> usize {
        self.inner.token_ids().len()
    }

    #[wasm_bindgen(getter, js_name = geometryArtifactId)]
    pub fn geometry_artifact_id(&self) -> Option<String> {
        self.inner.geometry_artifact_id().map(str::to_owned)
    }
}

#[wasm_bindgen]
pub struct CausalLmDeclaredStep {
    model: NativeCausalLm,
    report: CausalLmDeclaredSetStep,
}

#[wasm_bindgen]
impl CausalLmDeclaredStep {
    #[wasm_bindgen(js_name = reportJson)]
    pub fn report_json(&self) -> Result<String, JsValue> {
        serde_json::to_string(&self.report).map_err(js_error)
    }

    /// Consumes the step, not the origin. On a finite rejection this returns the unchanged model.
    #[wasm_bindgen(js_name = intoModel)]
    pub fn into_model(self) -> NativeCausalLm {
        self.model
    }
}
