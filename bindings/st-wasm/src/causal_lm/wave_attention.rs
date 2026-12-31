// SPDX-License-Identifier: AGPL-3.0-or-later
//! Bounded JS transport only. The model, field and both optimizers live in st-nn.
use super::*;
use st_nn::causal_lm::{
    CausalLmWaveConfig as Config, CausalLmWaveGradient as Gradient, CausalLmWaveGuard,
    CausalLmWavePair, NativeCausalLmQkvAdamW, NativeCausalLmWaveAttention as Wave,
};
use st_nn::geometry_runtime::AdamWConfig;

#[wasm_bindgen]
pub struct NativeCausalLmWaveAttention(Wave);
#[wasm_bindgen]
pub struct NativeCausalLmWaveContext(st_nn::causal_lm::NativeCausalLmWaveContext);

#[wasm_bindgen]
impl NativeCausalLmWaveContext {
    #[wasm_bindgen(getter, js_name=servingId)]
    pub fn serving_id(&self) -> String {
        self.0.serving_id().to_owned()
    }

    #[wasm_bindgen(getter, js_name=geometrySteps)]
    pub fn geometry_steps(&self) -> u32 {
        self.0.geometry_steps()
    }

    #[wasm_bindgen(getter, js_name=qkvSteps)]
    pub fn qkv_steps(&self) -> u32 {
        self.0.qkv_steps()
    }

    #[wasm_bindgen(getter, js_name=tokenIds)]
    pub fn token_ids(&self) -> Vec<u32> {
        self.0.token_ids().iter().map(|&id| id as u32).collect()
    }

    #[wasm_bindgen(getter, js_name=cacheValues)]
    pub fn cache_values(&self) -> usize {
        self.0.cache_values()
    }

    #[wasm_bindgen(getter, js_name=maxCacheValues)]
    pub fn max_cache_values(&self) -> usize {
        self.0.max_cache_values()
    }

    #[wasm_bindgen(js_name=nextLogits)]
    pub fn next_logits(&self) -> Vec<f32> {
        self.0.logit_values().to_vec()
    }

    #[wasm_bindgen(js_name=withSuffix)]
    pub fn with_suffix(&self, ids: &Uint32Array) -> Result<Self, JsValue> {
        let (ids, n) = query_geometry::pinned(ids)?;
        self.0.suffix_input_count(n).map_err(js_error)?;
        self.0
            .with_suffix(&snapshot_ids(ids))
            .map(Self)
            .map_err(js_error)
    }

    /// The prefix and its deployed geometry are fixed across all arms.
    #[wasm_bindgen(js_name=probeSuffixAtlas)]
    pub fn probe_suffix_atlas(
        &self,
        ids: &Uint32Array,
        #[wasm_bindgen(unchecked_param_type = "number")] target: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "number")] alternative: &JsValue,
    ) -> Result<CausalLmWaveAtlas, JsValue> {
        let target = js_u32(target, "target")? as usize;
        let alternative = js_u32(alternative, "alternative")? as usize;
        let (pinned, n) = query_geometry::pinned(ids)?;
        self.0
            .suffix_atlas_input_count(n, target, alternative)
            .map_err(js_error)?;
        self.0
            .probe_suffix_atlas(&snapshot_ids(pinned), target, alternative)
            .map(CausalLmWaveAtlas)
            .map_err(js_error)
    }

    pub fn append(
        &mut self,
        #[wasm_bindgen(unchecked_param_type = "number")] token_id: &JsValue,
    ) -> Result<(), JsValue> {
        let id = js_u32(token_id, "token ID")?;
        self.0.append(id as usize).map(|_| ()).map_err(js_error)
    }
}

// Separate optional parameters cannot express that the two bounds travel together.
#[wasm_bindgen(typescript_custom_section)]
const GUARDED_INDEXED_STEP: &str = r#"
export interface NativeCausalLmWaveAttention {
    stepGuardedIndexedJson(...args: [ids: Uint32Array, target: number, alternative: number,
        controlIds: Uint32Array, controlTarget: number, controlAlternative: number,
        heads: Uint32Array, geometryRate: number, minGain: number, maxMarginDrop: number,
        maxFisherRao: number,
        ...bounds: [rowStart?: undefined, rowEnd?: undefined] | [rowStart: number, rowEnd: number]]): string;
}
"#;

#[wasm_bindgen]
pub struct CausalLmWaveGradient(Gradient, Vec<u32>, Vec<f32>);

impl From<Gradient> for CausalLmWaveGradient {
    fn from(g: Gradient) -> Self {
        Self(g, Vec::new(), Vec::new())
    }
}

#[wasm_bindgen]
pub struct CausalLmWaveAtlas(st_nn::causal_lm::CausalLmWaveAtlas);

#[wasm_bindgen]
impl CausalLmWaveAtlas {
    #[wasm_bindgen(js_name=reportJson)]
    pub fn report_json(&self) -> Result<String, JsValue> {
        serde_json::to_string(&self.0).map_err(js_error)
    }

    #[wasm_bindgen(js_name=frameJson)]
    pub fn frame_json(
        &self,
        #[wasm_bindgen(unchecked_param_type = "number")] timestamp: &JsValue,
    ) -> Result<String, JsValue> {
        self.0.frame_json(number(timestamp)?).map_err(js_error)
    }
}

fn number(x: &JsValue) -> Result<f64, JsValue> {
    x.as_f64()
        .filter(|x| x.is_finite())
        .ok_or_else(|| js_error("expected finite wave control"))
}

fn init(config: &JsString, coefficients: &JsValue) -> Result<(Config, Option<Vec<f32>>), JsValue> {
    let weights = if coefficients.is_null() || coefficients.is_undefined() {
        None
    } else {
        Some(crate::query_mixture::stable_bounded(
            coefficients,
            Wave::MAX_COEFFICIENTS,
            &wasm_bindgen::memory(),
        )?)
    };
    let json = bounded_json_string_from_js(config, Config::MAX_JSON_BYTES as u64, "wave config")?;
    let config = Config::from_json(&json).map_err(js_error)?;
    Ok((config, weights.map(|v| v.to_vec())))
}

#[wasm_bindgen]
impl NativeCausalLm {
    /// Start a fresh native QKV AdamW optimizer. Omit coefficients for exact zero bias.
    #[wasm_bindgen(js_name=waveAttention)]
    pub fn wave_attention(
        &self,
        #[wasm_bindgen(unchecked_param_type = "number")] layer: &JsValue,
        config: &JsString,
        #[wasm_bindgen(unchecked_optional_param_type = "Float32Array | null")]
        coefficients: &JsValue,
    ) -> Result<NativeCausalLmWaveAttention, JsValue> {
        let layer = js_u32(layer, "layer")? as usize;
        let (cfg, weights) = init(config, coefficients)?;
        let qkv = NativeCausalLmQkvAdamW::new(&self.model, layer, AdamWConfig::default())
            .map_err(js_error)?;
        Wave::new(qkv, cfg, weights)
            .map(NativeCausalLmWaveAttention)
            .map_err(js_error)
    }

    /// Keep a native QKV checkpoint's existing moments, clip and update clock.
    #[wasm_bindgen(js_name=waveAttentionFromQkv)]
    pub fn wave_attention_from_qkv(
        &self,
        #[wasm_bindgen(unchecked_param_type = "Uint8Array")] payload: &JsValue,
        expected_id: &JsString,
        config: &JsString,
        #[wasm_bindgen(unchecked_optional_param_type = "Float32Array | null")]
        coefficients: &JsValue,
    ) -> Result<NativeCausalLmWaveAttention, JsValue> {
        let bytes = archive_snapshot(payload, NativeCausalLmQkvAdamW::MAX_CHECKPOINT_BYTES)?;
        let (cfg, weights) = init(config, coefficients)?;
        let pin = bounded_json_string_from_js(expected_id, 71, "QKV checkpoint ID")?;
        let qkv = NativeCausalLmQkvAdamW::restore(&self.model, &bytes.to_vec(), &pin)
            .map_err(js_error)?;
        Wave::new(qkv, cfg, weights)
            .map(NativeCausalLmWaveAttention)
            .map_err(js_error)
    }

    #[wasm_bindgen(js_name=restoreWaveAttention)]
    pub fn restore_wave_attention(
        &self,
        #[wasm_bindgen(unchecked_param_type = "Uint8Array")] payload: &JsValue,
        expected_id: &JsString,
    ) -> Result<NativeCausalLmWaveAttention, JsValue> {
        let bytes = archive_snapshot(payload, Wave::MAX_CHECKPOINT_BYTES)?;
        let pin = bounded_json_string_from_js(expected_id, 71, "wave checkpoint ID")?;
        Wave::restore(&self.model, &bytes.to_vec(), &pin)
            .map(NativeCausalLmWaveAttention)
            .map_err(js_error)
    }
}

struct Window {
    ids: Vec<usize>,
    shape: [usize; 2],
    labels: Option<Vec<i64>>,
}

impl NativeCausalLmWaveAttention {
    fn pair(
        &self,
        ids: &Uint32Array,
        target: &JsValue,
        alternative: &JsValue,
        atlas: bool,
    ) -> Result<(Vec<usize>, usize, usize), JsValue> {
        let target = js_u32(target, "target")? as usize;
        let alternative = js_u32(alternative, "alternative")? as usize;
        let (pinned, n) = query_geometry::pinned(ids)?;
        if atlas {
            self.0.atlas_input_count(n, target, alternative)
        } else {
            self.0.indexed_input_count(n, target, alternative)
        }
        .map_err(js_error)?;
        Ok((snapshot_ids(pinned), target, alternative))
    }

    fn window(
        &self,
        ids: &Uint32Array,
        b: &JsValue,
        t: &JsValue,
        labels: &JsValue,
    ) -> Result<Window, JsValue> {
        let shape = query_geometry::dimensions(b, t)?;
        let n = id_count(ids, WINDOW_IDS)?;
        let has_labels = !labels.is_null();
        // Pin both arrays before allocations can grow module memory and
        // detach one of two aliased input views.
        let ids = id_snapshot(ids, n)?;
        let labels = has_labels.then(|| label_snapshot(labels, n)).transpose()?;
        let count = self
            .0
            .loss_input_count(shape, has_labels)
            .map_err(js_error)?;
        if count != n {
            return Err(js_error("wave window length mismatch"));
        }
        Ok(Window {
            ids: snapshot_ids(ids),
            shape,
            labels: labels.map(|x| x.to_vec().into_iter().map(i64::from).collect()),
        })
    }
}

#[wasm_bindgen]
impl NativeCausalLmWaveAttention {
    #[wasm_bindgen(getter)]
    pub fn coefficients(&self) -> Vec<f32> {
        self.0.coefficients().to_vec()
    }

    #[wasm_bindgen(getter, js_name=servingId)]
    pub fn serving_id(&self) -> String {
        self.0.serving_id()
    }

    pub fn prefill(
        &self,
        prompt: &Uint32Array,
        #[wasm_bindgen(unchecked_param_type = "number")] max_cache_values: &JsValue,
    ) -> Result<NativeCausalLmWaveContext, JsValue> {
        let budget = cache_value_limit(max_cache_values)?;
        let (ids, n) = query_geometry::pinned(prompt)?;
        self.0.prefill_input_count(n, budget).map_err(js_error)?;
        self.0
            .prefill(snapshot_ids(ids), budget)
            .map(NativeCausalLmWaveContext)
            .map_err(js_error)
    }
    #[wasm_bindgen(getter,js_name=geometrySteps)]
    pub fn geometry_steps(&self) -> u32 {
        self.0.geometry_steps()
    }
    #[wasm_bindgen(getter,js_name=qkvSteps)]
    pub fn qkv_steps(&self) -> u32 {
        self.0.qkv().steps()
    }

    #[wasm_bindgen(js_name=configJson)]
    pub fn config_json(&self) -> Result<String, JsValue> {
        serde_json::to_string(self.0.config()).map_err(js_error)
    }

    pub fn logits(
        &self,
        ids: &Uint32Array,
        #[wasm_bindgen(unchecked_param_type = "number")] b: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "number")] t: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "boolean")] last_only: &JsValue,
    ) -> Result<Vec<f32>, JsValue> {
        let shape = query_geometry::dimensions(b, t)?;
        let last = last_only
            .as_bool()
            .ok_or_else(|| js_error("lastOnly must be boolean"))?;
        let (ids, count) = query_geometry::pinned(ids)?;
        if self.0.input_count(shape, last).map_err(js_error)? != count {
            return Err(js_error("wave input length mismatch"));
        }
        let logits = self
            .0
            .logits(&snapshot_ids(ids), shape, last)
            .map_err(js_error)?;
        Ok(logits.data().to_vec())
    }

    pub fn gradients(
        &self,
        ids: &Uint32Array,
        #[wasm_bindgen(unchecked_param_type = "number")] b: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "number")] t: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "Int32Array | null")] labels: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "number")] label_smoothing: &JsValue,
    ) -> Result<CausalLmWaveGradient, JsValue> {
        let eps = number(label_smoothing)?;
        let w = self.window(ids, b, t, labels)?;
        self.0
            .gradients(&w.ids, w.shape, w.labels.as_deref(), eps)
            .map(CausalLmWaveGradient::from)
            .map_err(js_error)
    }

    #[allow(clippy::too_many_arguments)]
    #[wasm_bindgen(js_name=stepWindowsJson)]
    pub fn step_windows_json(
        &mut self,
        ids: &Uint32Array,
        #[wasm_bindgen(unchecked_param_type = "number")] b: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "number")] t: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "Int32Array | null")] labels: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "number")] label_smoothing: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "number")] geometry_rate: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "number")] qkv_rate: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "number")] weight_decay: &JsValue,
    ) -> Result<String, JsValue> {
        let eps = number(label_smoothing)?;
        let (rate, step) = Wave::checked_controls(
            number(geometry_rate)?,
            number(qkv_rate)?,
            number(weight_decay)?,
        )
        .map_err(js_error)?;
        let w = self.window(ids, b, t, labels)?;
        let report = self
            .0
            .step_windows(&w.ids, w.shape, w.labels.as_deref(), eps, rate, step)
            .map_err(js_error)?;
        serde_json::to_string(&report).map_err(js_error)
    }

    #[wasm_bindgen(js_name=probeAtlas)]
    pub fn probe_atlas(
        &self,
        ids: &Uint32Array,
        #[wasm_bindgen(unchecked_param_type = "number")] target: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "number")] alternative: &JsValue,
    ) -> Result<CausalLmWaveAtlas, JsValue> {
        let (ids, target, alternative) = self.pair(ids, target, alternative, true)?;
        self.0
            .probe_atlas(&ids, target, alternative)
            .map(CausalLmWaveAtlas)
            .map_err(js_error)
    }

    #[wasm_bindgen(js_name=indexedGradients)]
    pub fn indexed_gradients(
        &self,
        ids: &Uint32Array,
        #[wasm_bindgen(unchecked_param_type = "number")] target: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "number")] alternative: &JsValue,
    ) -> Result<CausalLmWaveGradient, JsValue> {
        let (ids, target, alternative) = self.pair(ids, target, alternative, false)?;
        self.0
            .indexed_gradients(&ids, target, alternative)
            .map(CausalLmWaveGradient::from)
            .map_err(js_error)
    }

    /// One global derivative and all consecutive spans, at fixed weights.
    #[wasm_bindgen(js_name=indexedPartitionGradients)]
    pub fn indexed_partition_gradients(
        &self,
        ids: &Uint32Array,
        #[wasm_bindgen(unchecked_param_type = "number")] target: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "number")] alternative: &JsValue,
        row_ends: &Uint32Array,
    ) -> Result<CausalLmWaveGradient, JsValue> {
        let (ids, n) = query_geometry::pinned(ids)?;
        let count = id_count(row_ends, n)?;
        let ends = stable_ids(row_ends, count, &wasm_bindgen::memory())?;
        let target = js_u32(target, "target")? as usize;
        let alternative = js_u32(alternative, "alternative")? as usize;
        self.0
            .indexed_input_count(n, target, alternative)
            .map_err(js_error)?;
        let g = self
            .0
            .indexed_partition_gradients(
                &snapshot_ids(ids),
                target,
                alternative,
                &snapshot_ids(ends),
            )
            .map_err(js_error)?;
        Ok(CausalLmWaveGradient(
            g.full,
            g.row_ends.into_iter().map(|end| end as u32).collect(),
            g.span_geometry,
        ))
    }

    /// Only the geometry gradient is restricted to the given query rows.
    #[wasm_bindgen(js_name=indexedRowGradients)]
    pub fn indexed_row_gradients(
        &self,
        ids: &Uint32Array,
        #[wasm_bindgen(unchecked_param_type = "number")] target: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "number")] alternative: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "number")] row_start: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "number")] row_end: &JsValue,
    ) -> Result<CausalLmWaveGradient, JsValue> {
        let (ids, target, alternative) = self.pair(ids, target, alternative, false)?;
        let rows = js_u32(row_start, "row start")? as usize..js_u32(row_end, "row end")? as usize;
        self.0
            .indexed_row_gradients(&ids, target, alternative, rows)
            .map(CausalLmWaveGradient::from)
            .map_err(js_error)
    }

    #[wasm_bindgen(js_name=stepIndexedJson)]
    pub fn step_indexed_json(
        &mut self,
        ids: &Uint32Array,
        #[wasm_bindgen(unchecked_param_type = "number")] target: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "number")] alternative: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "number")] geometry_rate: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "number")] qkv_rate: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "number")] weight_decay: &JsValue,
    ) -> Result<String, JsValue> {
        let (rate, step) = Wave::checked_controls(
            number(geometry_rate)?,
            number(qkv_rate)?,
            number(weight_decay)?,
        )
        .map_err(js_error)?;
        let (ids, target, alternative) = self.pair(ids, target, alternative, false)?;
        let report = self
            .0
            .step_indexed(&ids, target, alternative, rate, step)
            .map_err(js_error)?;
        serde_json::to_string(&report).map_err(js_error)
    }

    #[allow(clippy::too_many_arguments)]
    #[wasm_bindgen(js_name=stepGuardedIndexedJson, skip_typescript)]
    pub fn step_guarded_indexed_json(
        &mut self,
        ids: &Uint32Array,
        target: &JsValue,
        alternative: &JsValue,
        control_ids: &Uint32Array,
        control_target: &JsValue,
        control_alternative: &JsValue,
        heads: &Uint32Array,
        geometry_rate: &JsValue,
        min_gain: &JsValue,
        max_margin_drop: &JsValue,
        max_fisher_rao: &JsValue,
        row_start: &JsValue,
        row_end: &JsValue,
    ) -> Result<String, JsValue> {
        // Pin all three views before a Rust allocation can grow Wasm memory.
        let (ids, n) = query_geometry::pinned(ids)?;
        let (other, m) = query_geometry::pinned(control_ids)?;
        let h = id_count(heads, self.0.head_count())?;
        let heads = stable_ids(heads, h, &wasm_bindgen::memory())?;
        let target = js_u32(target, "target")? as usize;
        let alternative = js_u32(alternative, "alternative")? as usize;
        let control_target = js_u32(control_target, "control target")? as usize;
        let control_alternative = js_u32(control_alternative, "control alternative")? as usize;
        self.0
            .indexed_input_count(n, target, alternative)
            .map_err(js_error)?;
        self.0.input_count([1, m], true).map_err(js_error)?;
        let heads = snapshot_ids(heads);
        let policy = CausalLmWaveGuard::checked(
            &heads,
            number(geometry_rate)?,
            number(min_gain)?,
            number(max_margin_drop)?,
            number(max_fisher_rao)?,
        )
        .map_err(js_error)?;
        let ids = snapshot_ids(ids);
        let other = snapshot_ids(other);
        let edit = CausalLmWavePair {
            ids: &ids,
            target,
            alternative,
        };
        let control = CausalLmWavePair {
            ids: &other,
            target: control_target,
            alternative: control_alternative,
        };
        let bound = |v: &JsValue| {
            if v.is_undefined() {
                Ok(None)
            } else {
                js_u32(v, "query row").map(|x| Some(x as usize))
            }
        };
        let rows =
            Wave::checked_credit_rows(n, bound(row_start)?, bound(row_end)?).map_err(js_error)?;
        let value = if let Some(rows) = rows {
            let report = self
                .0
                .step_guarded_indexed_rows(edit, control, policy, rows)
                .map_err(js_error)?;
            serde_json::to_string(&report)
        } else {
            let report = self
                .0
                .step_guarded_indexed(edit, control, policy)
                .map_err(js_error)?;
            serde_json::to_string(&report)
        };
        value.map_err(js_error)
    }

    pub fn checkpoint(&self) -> Result<QueryGeometryCheckpoint, JsValue> {
        let (bytes, pin) = self.0.checkpoint().map_err(js_error)?;
        Ok(QueryGeometryCheckpoint { bytes, pin })
    }
}

#[wasm_bindgen]
impl CausalLmWaveGradient {
    /// Null in the JSON string for ordinary full-vocabulary CE.
    #[wasm_bindgen(js_name=contrastJson)]
    pub fn contrast_json(&self) -> Result<String, JsValue> {
        serde_json::to_string(&self.0.contrast).map_err(js_error)
    }
    #[wasm_bindgen(getter,js_name=objectiveLoss)]
    pub fn objective_loss(&self) -> f32 {
        self.0.objective_loss
    }
    #[wasm_bindgen(getter,js_name=targetTokens)]
    pub fn target_tokens(&self) -> usize {
        self.0.target_tokens
    }
    #[wasm_bindgen(getter,js_name=atlasVolume)]
    pub fn atlas_volume(&self) -> usize {
        self.0.atlas_volume
    }
    #[wasm_bindgen(getter,js_name=geometryGradient)]
    pub fn geometry_gradient(&self) -> Vec<f32> {
        self.0.geometry.data().to_vec()
    }
    #[wasm_bindgen(getter,js_name=rowEnds)]
    pub fn row_ends(&self) -> Vec<u32> {
        self.1.clone()
    }
    #[wasm_bindgen(getter,js_name=spanGeometryGradients)]
    pub fn span_geometry_gradients(&self) -> Vec<f32> {
        self.2.clone()
    }
    #[wasm_bindgen(getter,js_name=qkvGradient)]
    pub fn qkv_gradient(&self) -> Vec<f32> {
        self.0.qkv.data().to_vec()
    }
    #[wasm_bindgen(getter,js_name=qkvShape)]
    pub fn qkv_shape(&self) -> Vec<u32> {
        let (rows, cols) = self.0.qkv.shape();
        vec![rows as u32, cols as u32]
    }
}
