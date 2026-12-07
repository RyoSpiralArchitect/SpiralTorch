//! Bound-role inference transport. Rust owns the role, cache, policy, RNG, and checkpoint bytes.
use super::{
    admitted_ids, cache_value_limit, cue_snapshot, geometry_site, id_count, id_count_between,
    id_snapshot, keyed_readout, snapshot_ids, NativeCausalLm, WINDOW_IDS,
};
use crate::utils::{bounded_json_string_from_js, js_error, js_u32};
use js_sys::{Float32Array, JsString, Uint32Array};
use serde::de::DeserializeOwned;
use st_core::inference::token_decoding::MAX_HISTORY;
use st_nn::causal_lm::{
    CausalLmBoundRoleGenerationConfig as GenerationConfig, CausalLmRoleBinding,
    CausalLmTokenCueRoute, NativeCausalLmBoundRoleArtifact as Artifact,
    NativeCausalLmBoundRoleGenerator as Generator, NativeCausalLmBoundRolePrefix as Prefix,
    NativeCausalLmBoundRoleReadout as Readout,
};
use wasm_bindgen::prelude::*;

fn small_json<T: DeserializeOwned>(value: &JsString, label: &str) -> Result<T, JsValue> {
    let text = bounded_json_string_from_js(value, 512, label)?;
    serde_json::from_str(&text).map_err(js_error)
}

fn prompt_snapshot(prompt: &Uint32Array, cap: usize) -> Result<(usize, Uint32Array), JsValue> {
    let n = id_count(prompt, WINDOW_IDS.min(cap))?;
    Ok((n, id_snapshot(prompt, n)?))
}

#[wasm_bindgen]
pub struct NativeCausalLmBoundRolePrefix(Prefix);

#[wasm_bindgen]
pub struct NativeCausalLmBoundRoleReadout(Readout);

#[wasm_bindgen]
pub struct NativeCausalLmBoundRoleArtifact(Artifact);

#[wasm_bindgen]
pub struct NativeCausalLmBoundRoleGenerator(Generator);

#[wasm_bindgen]
pub struct CausalLmBoundRoleGenerationCheckpoint {
    payload: String,
    id: String,
}

#[wasm_bindgen]
impl NativeCausalLm {
    #[wasm_bindgen(js_name = prepareBoundRolePrefix)]
    pub fn prepare_bound_role_prefix(
        &self,
        path: &JsString,
        prompt: &Uint32Array,
        #[wasm_bindgen(unchecked_param_type = "number")] max_cache_values: &JsValue,
        binding_json: &JsString,
    ) -> Result<NativeCausalLmBoundRolePrefix, JsValue> {
        let cap = cache_value_limit(max_cache_values)?;
        let (n, prompt) = prompt_snapshot(prompt, cap)?;
        let path = geometry_site(path)?;
        let binding = small_json::<CausalLmRoleBinding>(binding_json, "role binding")?;
        self.model
            .bound_role_prefix_input_count(&path, n, cap, &binding)
            .map_err(js_error)?;
        self.model
            .prepare_bound_role_prefix(&path, &snapshot_ids(prompt), cap, binding)
            .map(NativeCausalLmBoundRolePrefix)
            .map_err(js_error)
    }

    #[wasm_bindgen(js_name = prepareBoundRoleReadout)]
    pub fn prepare_bound_role_readout(
        &self,
        path: &JsString,
        prompt: &Uint32Array,
        #[wasm_bindgen(unchecked_param_type = "number")] max_cache_values: &JsValue,
        route_json: &JsString,
        binding_json: &JsString,
    ) -> Result<NativeCausalLmBoundRoleReadout, JsValue> {
        let cap = cache_value_limit(max_cache_values)?;
        let (n, prompt) = prompt_snapshot(prompt, cap)?;
        let path = geometry_site(path)?;
        let binding = small_json::<CausalLmRoleBinding>(binding_json, "role binding")?;
        let route = small_json::<CausalLmTokenCueRoute>(route_json, "token cue route")?;
        self.model
            .bound_role_readout_input_count(&path, n, cap, route, &binding)
            .map_err(js_error)?;
        self.model
            .prepare_bound_role_readout(&path, &snapshot_ids(prompt), cap, route, binding)
            .map(NativeCausalLmBoundRoleReadout)
            .map_err(js_error)
    }
}

#[wasm_bindgen]
impl NativeCausalLmBoundRolePrefix {
    #[wasm_bindgen(getter, js_name = tokenCount)]
    pub fn token_count(&self) -> usize {
        self.0.token_count()
    }

    #[wasm_bindgen(getter, js_name = cacheValues)]
    pub fn cache_values(&self) -> usize {
        self.0.cache_values()
    }

    #[wasm_bindgen(getter)]
    pub fn features(&self) -> Vec<f32> {
        self.0.features().to_vec()
    }

    #[wasm_bindgen(js_name = bindSuffix)]
    pub fn bind_suffix(
        &self,
        suffix: &Uint32Array,
        route_json: &JsString,
    ) -> Result<NativeCausalLmBoundRoleReadout, JsValue> {
        let n = id_count(suffix, WINDOW_IDS)?;
        let suffix = id_snapshot(suffix, n)?;
        let route = small_json::<CausalLmTokenCueRoute>(route_json, "token cue route")?;
        self.0.suffix_input_count(n, route).map_err(js_error)?;
        self.0
            .bind_suffix(&snapshot_ids(suffix), route)
            .map(NativeCausalLmBoundRoleReadout)
            .map_err(js_error)
    }
}

#[wasm_bindgen]
impl NativeCausalLmBoundRoleReadout {
    #[wasm_bindgen(getter, js_name = tokenCount)]
    pub fn token_count(&self) -> usize {
        self.0.token_count()
    }

    #[wasm_bindgen(getter)]
    pub fn width(&self) -> usize {
        self.0.width()
    }

    #[wasm_bindgen(getter, js_name = roleValues)]
    pub fn role_values(&self) -> usize {
        self.0.role_values()
    }

    #[wasm_bindgen(getter, js_name = cacheValues)]
    pub fn cache_values(&self) -> usize {
        self.0.cache_values()
    }

    #[wasm_bindgen(getter)]
    pub fn features(&self) -> Vec<f32> {
        self.0.features().to_vec()
    }

    #[wasm_bindgen(js_name = withSuffix)]
    pub fn with_suffix(&self, suffix: &Uint32Array) -> Result<Self, JsValue> {
        let n = id_count(suffix, WINDOW_IDS)?;
        self.0.suffix_input_count(n).map_err(js_error)?;
        self.0
            .with_suffix(&admitted_ids(suffix, n)?)
            .map(Self)
            .map_err(js_error)
    }
}

#[wasm_bindgen]
impl NativeCausalLmBoundRoleArtifact {
    /// Freeze one route locally. Pinned multi-route artifacts from Rust/Python
    /// can also be loaded unchanged with fromJson.
    #[wasm_bindgen(js_name = fromReadout)]
    pub fn from_readout(
        readout: &NativeCausalLmBoundRoleReadout,
        shared: &Float32Array,
        role: &Float32Array,
        #[wasm_bindgen(unchecked_param_type = "number")] gain: &JsValue,
        site: &JsString,
    ) -> Result<Self, JsValue> {
        let gain = keyed_readout::gain_value(gain)?;
        // Snapshot both arrays before site parsing or Rust allocation grows WASM memory.
        let shared = cue_snapshot(shared, readout.0.width())?;
        let role = cue_snapshot(role, readout.0.role_values())?;
        let site = keyed_readout::role_site(site)?;
        Artifact::from_readouts(&[&readout.0], &shared.to_vec(), &role.to_vec(), gain, site)
            .map(Self)
            .map_err(js_error)
    }

    #[wasm_bindgen(js_name = fromJson)]
    pub fn from_json(payload: &JsString, expected_id: &JsString) -> Result<Self, JsValue> {
        let pin = bounded_json_string_from_js(expected_id, 71, "bound role pin")?;
        let text = bounded_json_string_from_js(
            payload,
            Artifact::MAX_PAYLOAD_BYTES as u64,
            "bound role artifact",
        )?;
        Artifact::from_json(text.as_bytes(), &pin)
            .map(Self)
            .map_err(js_error)
    }

    #[wasm_bindgen(js_name = toJson)]
    pub fn to_json(&self) -> Result<String, JsValue> {
        self.0.to_json().map_err(js_error)
    }

    #[wasm_bindgen(getter, js_name = artifactId)]
    pub fn artifact_id(&self) -> String {
        self.0.artifact_id().to_owned()
    }

    #[wasm_bindgen(getter, js_name = roleParameters)]
    pub fn role_parameters(&self) -> Vec<f32> {
        self.0.role_parameters().to_vec()
    }

    #[wasm_bindgen(js_name = roleLogits)]
    pub fn role_logits(
        &self,
        readout: &NativeCausalLmBoundRoleReadout,
    ) -> Result<Vec<f32>, JsValue> {
        self.0.role_logits(&readout.0).map_err(js_error)
    }

    #[wasm_bindgen(js_name = greedyGenerator)]
    pub fn greedy_generator(
        &self,
        readout: &NativeCausalLmBoundRoleReadout,
        #[wasm_bindgen(unchecked_param_type = "number")] max_new_tokens: &JsValue,
        eos_ids: Option<Uint32Array>,
    ) -> Result<NativeCausalLmBoundRoleGenerator, JsValue> {
        let max = js_u32(max_new_tokens, "new token limit")? as usize;
        Generator::validate_length(max).map_err(js_error)?;
        let eos = match eos_ids {
            Some(ids) => {
                let n = id_count_between(&ids, 0, Generator::MAX_EOS_IDS)?;
                admitted_ids(&ids, n)?
            }
            None => Vec::new(),
        };
        self.0
            .greedy_generator(&readout.0, max, &eos)
            .map(NativeCausalLmBoundRoleGenerator)
            .map_err(js_error)
    }

    pub fn generator(
        &self,
        readout: &NativeCausalLmBoundRoleReadout,
        prompt: &Uint32Array,
        config_json: &JsString,
    ) -> Result<NativeCausalLmBoundRoleGenerator, JsValue> {
        let (n, prompt) = prompt_snapshot(prompt, MAX_HISTORY)?;
        let text = bounded_json_string_from_js(
            config_json,
            GenerationConfig::MAX_JSON_BYTES as u64,
            "bound role generation config",
        )?;
        let config = GenerationConfig::from_json(text.as_bytes()).map_err(js_error)?;
        self.0
            .generator_input_count(&readout.0, n, &config)
            .map_err(js_error)?;
        self.0
            .generator(&readout.0, snapshot_ids(prompt), config)
            .map(NativeCausalLmBoundRoleGenerator)
            .map_err(js_error)
    }

    #[wasm_bindgen(js_name = restoreGenerator)]
    pub fn restore_generator(
        &self,
        readout: &NativeCausalLmBoundRoleReadout,
        payload: &JsString,
        expected_id: &JsString,
        prompt: Option<Uint32Array>,
    ) -> Result<NativeCausalLmBoundRoleGenerator, JsValue> {
        let prompt = prompt
            .map(|ids| {
                let n = id_count_between(&ids, 0, MAX_HISTORY)?;
                Ok::<_, JsValue>((n, id_snapshot(&ids, n)?))
            })
            .transpose()?;
        let pin = bounded_json_string_from_js(expected_id, 71, "bound role checkpoint pin")?;
        let text = bounded_json_string_from_js(
            payload,
            Generator::MAX_CHECKPOINT_BYTES as u64,
            "bound role generation checkpoint",
        )?;
        let prepared = self
            .0
            .prepare_generator_restore(&readout.0, text.as_bytes(), &pin)
            .map_err(js_error)?;
        if prompt.as_ref().map_or(0, |(n, _)| *n) != prepared.prompt_input_count() {
            return Err(js_error(
                "bound role restore prompt length differs from checkpoint mode",
            ));
        }
        let ids = prompt.map_or_else(Vec::new, |(_, ids)| snapshot_ids(ids));
        prepared
            .restore(ids)
            .map(NativeCausalLmBoundRoleGenerator)
            .map_err(js_error)
    }
}

fn word_ids(ids: &[usize]) -> Vec<u32> {
    // Core token IDs are admitted below the token decoding vocabulary limit.
    ids.iter().map(|&id| id as u32).collect()
}

#[wasm_bindgen]
impl NativeCausalLmBoundRoleGenerator {
    #[wasm_bindgen(getter, js_name = artifactId)]
    pub fn artifact_id(&self) -> String {
        self.0.artifact_id().to_owned()
    }

    #[wasm_bindgen(getter, js_name = generatedIds)]
    pub fn generated_ids(&self) -> Vec<u32> {
        word_ids(self.0.generated_ids())
    }

    #[wasm_bindgen(getter, js_name = evaluatedTokenCount)]
    pub fn evaluated_token_count(&self) -> usize {
        self.0.evaluated_token_count()
    }

    #[wasm_bindgen(getter, js_name = cacheValues)]
    pub fn cache_values(&self) -> usize {
        self.0.cache_values()
    }

    #[wasm_bindgen(getter, js_name = finishReason)]
    pub fn finish_reason(&self) -> Option<String> {
        self.0.finish_reason().map(str::to_owned)
    }

    #[wasm_bindgen(getter)]
    pub fn finished(&self) -> bool {
        self.0.finished()
    }

    #[wasm_bindgen(js_name = stepJson)]
    pub fn step_json(&mut self) -> Result<Option<String>, JsValue> {
        self.0
            .step()
            .map_err(js_error)?
            .map(|row| serde_json::to_string(&row).map_err(js_error))
            .transpose()
    }

    #[wasm_bindgen(js_name = stepTokenId)]
    pub fn step_token_id(&mut self) -> Result<Option<u32>, JsValue> {
        self.0
            .step_token_id()
            .map(|id| id.map(|i| i as u32))
            .map_err(js_error)
    }

    #[wasm_bindgen(js_name = advanceIds)]
    pub fn advance_ids(
        &mut self,
        #[wasm_bindgen(unchecked_param_type = "number")] count: &JsValue,
    ) -> Result<Vec<u32>, JsValue> {
        let count = js_u32(count, "new token count")? as usize;
        self.0
            .advance_ids(count)
            .map(|ids| word_ids(&ids))
            .map_err(js_error)
    }

    /// Share the frozen cache and start an independent cursor without replay.
    pub fn fork(&self) -> Self {
        Self(self.0.clone())
    }

    /// Prepare an in-memory checkpoint. The browser owns its durable storage.
    pub fn checkpoint(&self) -> Result<CausalLmBoundRoleGenerationCheckpoint, JsValue> {
        self.0
            .checkpoint_with_id()
            .map(|(payload, id)| CausalLmBoundRoleGenerationCheckpoint { payload, id })
            .map_err(js_error)
    }
}

#[wasm_bindgen]
impl CausalLmBoundRoleGenerationCheckpoint {
    #[wasm_bindgen(getter)]
    pub fn payload(&self) -> String {
        self.payload.clone()
    }

    #[wasm_bindgen(getter)]
    pub fn id(&self) -> String {
        self.id.clone()
    }
}
