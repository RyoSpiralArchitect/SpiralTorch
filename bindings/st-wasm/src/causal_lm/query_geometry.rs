// SPDX-License-Identifier: AGPL-3.0-or-later
use super::*;
use st_nn::causal_lm as core_lm;
#[path = "query_geometry/blend.rs"]
mod blend;
pub use blend::{
    QueryBindingCalibration, QueryBindingReadout, QueryBindingTransport, QueryFrameAlignment,
    QueryGeometryBlend, QueryGeometryBlendContext, QueryGeometryBlendLoss,
    QueryGeometryCalibration, QueryGeometryStability, QueryPairRows,
};

#[wasm_bindgen]
pub struct QueryGeometryRouter(pub(super) core_lm::QueryGeometryRouter);
#[wasm_bindgen]
pub struct QueryGeometryRead(pub(super) core_lm::QueryGeometryRead);
#[wasm_bindgen]
pub struct QueryGeometryLoss(core_lm::QueryGeometryLoss);
#[wasm_bindgen]
pub struct QueryGeometryContext(core_lm::QueryGeometryContext);
#[wasm_bindgen]
pub struct QueryGeometryAdamW(core_lm::QueryGeometryAdamW);

#[wasm_bindgen]
pub struct QueryGeometryCheckpoint {
    pub(super) bytes: Vec<u8>,
    pub(super) pin: String,
}

#[wasm_bindgen]
impl QueryGeometryCheckpoint {
    /// A host copy, independent of the checkpoint handle.
    #[wasm_bindgen(getter)]
    pub fn payload(&self) -> Uint8Array {
        Uint8Array::from(self.bytes.as_slice())
    }

    #[wasm_bindgen(getter)]
    pub fn id(&self) -> String {
        self.pin.clone()
    }
}

fn number(v: &JsValue) -> Result<f64, JsValue> {
    v.as_f64()
        .ok_or_else(|| js_error("expected a numeric gate control"))
}

pub(super) fn dimensions(batch: &JsValue, steps: &JsValue) -> Result<[usize; 2], JsValue> {
    Ok([
        js_u32(batch, "batch")? as usize,
        js_u32(steps, "steps")? as usize,
    ])
}

fn profiles(energies: &JsValue) -> Result<Vec<f32>, JsValue> {
    let values = crate::query_mixture::stable_bounded(
        energies,
        core_lm::QueryGeometryRouter::MAX_BATCH_PROFILES,
        &wasm_bindgen::memory(),
    )?;
    Ok(values.to_vec())
}

pub(super) fn pinned(ids: &Uint32Array) -> Result<(Uint32Array, usize), JsValue> {
    let n = id_count(ids, WINDOW_IDS)?;
    Ok((stable_ids(ids, n, &wasm_bindgen::memory())?, n))
}

#[wasm_bindgen]
impl NativeCausalLm {
    #[wasm_bindgen(js_name=restoreQueryAdamW)]
    pub fn restore_query_adamw(
        &self,
        #[wasm_bindgen(unchecked_param_type = "Uint8Array")] payload: &JsValue,
        expected_id: &JsString,
    ) -> Result<QueryGeometryAdamW, JsValue> {
        let raw = archive_snapshot(payload, core_lm::QueryGeometryAdamW::MAX_CHECKPOINT_BYTES)?;
        let pin = bounded_json_string_from_js(expected_id, 71, "query AdamW checkpoint ID")?;
        self.model
            .restore_query_adamw(&raw.to_vec(), &pin)
            .map(QueryGeometryAdamW)
            .map_err(js_error)
    }

    #[wasm_bindgen(js_name=restoreQueryGeometry)]
    pub fn restore_query_geometry(
        &self,
        #[wasm_bindgen(unchecked_param_type = "Uint8Array")] payload: &JsValue,
        expected_id: &JsString,
    ) -> Result<QueryGeometryRouter, JsValue> {
        // Snapshot the byte range before copying the ID can grow linear memory.
        let raw = archive_snapshot(payload, core_lm::QueryGeometryRouter::MAX_CHECKPOINT_BYTES)?;
        let pin = bounded_json_string_from_js(expected_id, 71, "query geometry checkpoint ID")?;
        self.model
            .restore_query_geometry(&raw.to_vec(), &pin)
            .map(QueryGeometryRouter)
            .map_err(js_error)
    }

    /// Flat parameters [heads,1+headDim], intercept first.
    #[wasm_bindgen(js_name=queryGeometry)]
    pub fn query_geometry(
        &self,
        #[wasm_bindgen(unchecked_param_type = "number")] layer: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "Float32Array")] parameters: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "number")] curvature: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "number")] radius: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "number")] raw_gain: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "number")] decay: &JsValue,
    ) -> Result<QueryGeometryRouter, JsValue> {
        self.bind_gate(
            layer,
            parameters,
            [curvature, radius, raw_gain, decay],
            false,
        )
    }

    /// Flat [heads,2] intercept and innovation-energy slope pairs.
    #[wasm_bindgen(js_name=queryEnergy)]
    pub fn query_energy(
        &self,
        #[wasm_bindgen(unchecked_param_type = "number")] layer: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "Float32Array")] parameters: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "number")] curvature: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "number")] radius: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "number")] raw_gain: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "number")] decay: &JsValue,
    ) -> Result<QueryGeometryRouter, JsValue> {
        self.bind_gate(
            layer,
            parameters,
            [curvature, radius, raw_gain, decay],
            true,
        )
    }
}

impl NativeCausalLm {
    fn bind_gate(
        &self,
        layer: &JsValue,
        parameters: &JsValue,
        [curvature, radius, raw_gain, decay]: [&JsValue; 4],
        energy: bool,
    ) -> Result<QueryGeometryRouter, JsValue> {
        let cfg = core_lm::QueryGeometryConfig::from_f64(
            js_u32(layer, "layer")? as usize,
            number(curvature)?,
            number(radius)?,
            number(raw_gain)?,
            number(decay)?,
        )
        .map_err(js_error)?;
        let n = if energy {
            self.model.query_energy_parameter_count(cfg)
        } else {
            self.model.query_geometry_parameter_count(cfg)
        }
        .map_err(js_error)?;
        let values = crate::query_mixture::stable_bounded(parameters, n, &wasm_bindgen::memory())?;
        if values.length() as usize != n {
            return Err(js_error("wrong query gate parameter count"));
        }
        if energy {
            self.model.query_energy(cfg, values.to_vec())
        } else {
            self.model.query_geometry(cfg, values.to_vec())
        }
        .map(QueryGeometryRouter)
        .map_err(js_error)
    }
}

impl QueryGeometryRouter {
    fn training_loss(
        &self,
        windows: &Uint32Array,
        batch: &JsValue,
        window_length: &JsValue,
        labels: &JsValue,
        joint: bool,
    ) -> Result<QueryGeometryLoss, JsValue> {
        let shape = dimensions(batch, window_length)?;
        let (windows, n) = pinned(windows)?;
        let labeled = !labels.is_null() && !labels.is_undefined();
        let labels = labeled.then(|| label_snapshot(labels, n)).transpose()?;
        let count = if joint {
            self.0.qkv_loss_input_count(shape, labeled)
        } else {
            self.0.loss_input_count(shape, labeled)
        };
        if count.map_err(js_error)? != n {
            return Err(js_error("wrong query window length"));
        }
        let ids = snapshot_ids(windows);
        let labels = labels.map(|v| v.to_vec().into_iter().map(i64::from).collect::<Vec<_>>());
        if joint {
            self.0.qkv_loss_gradients(&ids, shape, labels.as_deref())
        } else {
            self.0.loss_gradients(&ids, shape, labels.as_deref())
        }
        .map(QueryGeometryLoss)
        .map_err(js_error)
    }
}

#[wasm_bindgen]
impl QueryGeometryAdamW {
    pub fn router(&self) -> QueryGeometryRouter {
        QueryGeometryRouter(self.0.router().clone())
    }
    #[wasm_bindgen(getter)]
    pub fn steps(&self) -> Vec<u32> {
        self.0.steps().to_vec()
    }
    #[wasm_bindgen(getter)]
    pub fn revision(&self) -> f64 {
        // At most the sum of two u32 clocks.
        self.0.revision() as f64
    }
    #[wasm_bindgen(getter)]
    pub fn config(&self) -> Vec<f32> {
        let c = self.0.config();
        vec![c.beta1(), c.beta2(), c.epsilon()]
    }
    pub fn step(
        &self,
        loss: &QueryGeometryLoss,
        #[wasm_bindgen(unchecked_param_type = "number")] gate_rate: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "number")] qkv_rate: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "number")] gate_decay: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "number")] qkv_decay: &JsValue,
    ) -> Result<QueryGeometryAdamW, JsValue> {
        self.0
            .step_from_f64(
                &loss.0,
                number(gate_rate)?,
                number(qkv_rate)?,
                number(gate_decay)?,
                number(qkv_decay)?,
            )
            .map(QueryGeometryAdamW)
            .map_err(js_error)
    }
    pub fn checkpoint(&self) -> Result<QueryGeometryCheckpoint, JsValue> {
        let (bytes, pin) = self.0.checkpoint().map_err(js_error)?;
        Ok(QueryGeometryCheckpoint { bytes, pin })
    }
}

#[wasm_bindgen]
impl QueryGeometryRouter {
    pub fn adamw(
        &self,
        #[wasm_bindgen(unchecked_param_type = "number")] beta1: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "number")] beta2: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "number")] epsilon: &JsValue,
    ) -> Result<QueryGeometryAdamW, JsValue> {
        self.0
            .adamw_from_f64(number(beta1)?, number(beta2)?, number(epsilon)?)
            .map(QueryGeometryAdamW)
            .map_err(js_error)
    }

    pub fn checkpoint(&self) -> Result<QueryGeometryCheckpoint, JsValue> {
        let (bytes, pin) = self.0.checkpoint().map_err(js_error)?;
        Ok(QueryGeometryCheckpoint { bytes, pin })
    }

    #[wasm_bindgen(getter,js_name=qkvWeights)]
    pub fn qkv_weights(&self) -> Result<Vec<f32>, JsValue> {
        self.0.qkv_weights().map(<[f32]>::to_vec).map_err(js_error)
    }
    #[wasm_bindgen(js_name=qkvLossGradients)]
    pub fn qkv_loss_gradients(
        &self,
        windows: &Uint32Array,
        #[wasm_bindgen(unchecked_param_type = "number")] batch: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "number")] window_length: &JsValue,
        #[wasm_bindgen(unchecked_optional_param_type = "Int32Array | null")] labels: &JsValue,
    ) -> Result<QueryGeometryLoss, JsValue> {
        self.training_loss(windows, batch, window_length, labels, true)
    }
    /// Stable score key. Save separately from the innovation feature kind.
    #[wasm_bindgen(getter, js_name = scoreBasis)]
    pub fn score_basis(&self) -> String {
        self.0.score_basis().key()
    }

    /// Select metric, axis:<index>, energy, signed_cosine, signed_tangent, signed_poincare,
    /// odd_poincare or odd_past. The latter leaves the self QK score unbiased.
    #[wasm_bindgen(js_name = withScoreBasis)]
    pub fn with_score_basis(&self, basis: &JsString) -> Result<QueryGeometryRouter, JsValue> {
        let key = bounded_json_string_from_js(
            basis,
            core_lm::QueryScoreBasis::MAX_KEY_BYTES as u64,
            "score basis",
        )?;
        self.0
            .with_score_basis(key.parse().map_err(js_error)?)
            .map(QueryGeometryRouter)
            .map_err(js_error)
    }

    #[wasm_bindgen(getter, js_name = usesInnovationEnergy)]
    pub fn uses_innovation_energy(&self) -> bool {
        self.0.uses_innovation_energy()
    }

    #[wasm_bindgen(getter, js_name = usesSourceEnergy)]
    pub fn uses_source_energy(&self) -> bool {
        self.0.uses_source_energy()
    }

    #[wasm_bindgen(js_name = withSignedSourceEnergy)]
    pub fn with_signed_source_energy(&self) -> QueryGeometryRouter {
        Self(self.0.with_signed_source_energy())
    }

    /// Head-local axis, or undefined outside axis mode.
    #[wasm_bindgen(getter, js_name = sourceAxis)]
    pub fn source_axis(&self) -> Option<u32> {
        self.0.source_axis().map(|i| i as u32)
    }

    /// Replace distances by [-gain*u, +gain*u] on one bounded source Q component.
    #[wasm_bindgen(js_name = withSignedSourceAxis)]
    pub fn with_signed_source_axis(
        &self,
        #[wasm_bindgen(unchecked_param_type = "number")] axis: &JsValue,
    ) -> Result<QueryGeometryRouter, JsValue> {
        self.0
            .with_signed_source_axis(js_u32(axis, "axis")? as usize)
            .map(QueryGeometryRouter)
            .map_err(js_error)
    }

    #[wasm_bindgen(getter)]
    pub fn parameters(&self) -> Vec<f32> {
        self.0.parameters().to_vec()
    }

    #[wasm_bindgen(getter, js_name = rawGain)]
    pub fn raw_gain(&self) -> f32 {
        self.0.config().raw_gain
    }

    #[wasm_bindgen(getter, js_name = selfBias)]
    pub fn self_bias(&self) -> f32 {
        self.0.self_bias()
    }

    #[wasm_bindgen(js_name = withSelfBias)]
    pub fn with_self_bias(
        &self,
        #[wasm_bindgen(unchecked_param_type = "number")] bias: &JsValue,
    ) -> Result<QueryGeometryRouter, JsValue> {
        self.0
            .with_self_bias(number(bias)?)
            .map(QueryGeometryRouter)
            .map_err(js_error)
    }

    #[wasm_bindgen(js_name = withRawGain)]
    pub fn with_raw_gain(
        &self,
        #[wasm_bindgen(unchecked_param_type = "number")] raw_gain: &JsValue,
    ) -> Result<QueryGeometryRouter, JsValue> {
        self.0
            .with_raw_gain(number(raw_gain)?)
            .map(QueryGeometryRouter)
            .map_err(js_error)
    }

    /// Last-query innovation energy per unpadded prompt. Exclude answer tokens.
    #[wasm_bindgen(js_name = prefixEnergy)]
    pub fn prefix_energy(
        &self,
        ids: &Uint32Array,
        #[wasm_bindgen(unchecked_param_type = "number")] batch: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "number")] steps: &JsValue,
    ) -> Result<Vec<f32>, JsValue> {
        let shape = dimensions(batch, steps)?;
        let (ids, n) = pinned(ids)?;
        if self.0.prefix_energy_count(shape).map_err(js_error)? != n {
            return Err(js_error("wrong prefix energy input length"));
        }
        self.0
            .prefix_energy(&snapshot_ids(ids), shape)
            .map_err(js_error)
    }

    /// Flat [batch, heads, features] at the last position, before pooling.
    #[wasm_bindgen(js_name = prefixFeatures)]
    pub fn prefix_features(
        &self,
        ids: &Uint32Array,
        #[wasm_bindgen(unchecked_param_type = "number")] batch: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "number")] steps: &JsValue,
    ) -> Result<Vec<f32>, JsValue> {
        let shape = dimensions(batch, steps)?;
        let expected = self
            .0
            .prefix_features_input_count(shape)
            .map_err(js_error)?;
        if id_count(ids, WINDOW_IDS)? != expected {
            return Err(js_error("wrong prefix feature input length"));
        }
        let input = stable_ids(ids, expected, &wasm_bindgen::memory())?;
        self.0
            .prefix_features(&snapshot_ids(input), shape)
            .map_err(js_error)
    }

    /// Mean final-query features by head from unpadded training prompts.
    #[wasm_bindgen(js_name = prefixPivot)]
    pub fn prefix_pivot(
        &self,
        ids: &Uint32Array,
        #[wasm_bindgen(unchecked_param_type = "number")] batch: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "number")] steps: &JsValue,
    ) -> Result<Vec<f64>, JsValue> {
        let shape = dimensions(batch, steps)?;
        let (ids, n) = pinned(ids)?;
        if self.0.prefix_energy_count(shape).map_err(js_error)? != n {
            return Err(js_error("wrong pivot prompt length"));
        }
        self.0
            .prefix_pivot(&snapshot_ids(ids), shape)
            .map_err(js_error)
    }

    #[wasm_bindgen(js_name = pivotLogits)]
    pub fn pivot_logits(
        &self,
        #[wasm_bindgen(unchecked_param_type = "Float64Array")] pivot: &JsValue,
    ) -> Result<Vec<f64>, JsValue> {
        let p = crate::query_mixture::pivot_values(pivot, self.0.pivot_len())?;
        self.0.pivot_logits(&p.to_vec()).map_err(js_error)
    }

    /// Return input-relative indices; no model pass or label input.
    #[wasm_bindgen(js_name = energyBatchOrder)]
    pub fn energy_batch_order(
        #[wasm_bindgen(unchecked_param_type = "Float32Array")] energies: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "number")] batch_size: &JsValue,
    ) -> Result<Vec<u32>, JsValue> {
        let size = js_u32(batch_size, "batch size")? as usize;
        let order = core_lm::QueryGeometryRouter::energy_batch_order(&profiles(energies)?, size)
            .map_err(js_error)?;
        Ok(order.into_iter().map(|i| i as u32).collect())
    }

    /// Per-row rank bins excluding the tail; empty when no stratification applies.
    #[wasm_bindgen(js_name = energyStrata)]
    pub fn energy_strata(
        #[wasm_bindgen(unchecked_param_type = "Float32Array")] energies: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "number")] batch_size: &JsValue,
    ) -> Result<Vec<u32>, JsValue> {
        let size = js_u32(batch_size, "batch size")? as usize;
        let bins = core_lm::QueryGeometryRouter::energy_strata(&profiles(energies)?, size)
            .map_err(js_error)?;
        Ok(bins.into_iter().map(|i| i as u32).collect())
    }

    pub fn forward(
        &self,
        ids: &Uint32Array,
        #[wasm_bindgen(unchecked_param_type = "number")] batch: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "number")] steps: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "boolean")] last_only: &JsValue,
    ) -> Result<QueryGeometryRead, JsValue> {
        let shape = dimensions(batch, steps)?;
        let last = last_only
            .as_bool()
            .ok_or_else(|| js_error("expected boolean lastOnly"))?;
        let (ids, n) = pinned(ids)?;
        if self.0.input_count(shape, last).map_err(js_error)? != n {
            return Err(js_error("wrong query input length"));
        }
        self.0
            .forward(&snapshot_ids(ids), shape, last)
            .map(QueryGeometryRead)
            .map_err(js_error)
    }

    #[wasm_bindgen(js_name=lossGradients)]
    pub fn loss_gradients(
        &self,
        windows: &Uint32Array,
        #[wasm_bindgen(unchecked_param_type = "number")] batch: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "number")] window_length: &JsValue,
        #[wasm_bindgen(unchecked_optional_param_type = "Int32Array | null")] labels: &JsValue,
    ) -> Result<QueryGeometryLoss, JsValue> {
        self.training_loss(windows, batch, window_length, labels, false)
    }

    /// Adjacent rows end in distinct answers. Mix CE with weakest-lane binary CE.
    #[wasm_bindgen(js_name = pairedLossGradients)]
    pub fn paired_loss_gradients(
        &self,
        windows: &Uint32Array,
        #[wasm_bindgen(unchecked_param_type = "number")] batch: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "number")] window_length: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "number")] pair_mix: &JsValue,
    ) -> Result<QueryGeometryLoss, JsValue> {
        let shape = dimensions(batch, window_length)?;
        let mix = number(pair_mix)?;
        let count = self
            .0
            .paired_loss_input_count(shape, mix)
            .map_err(js_error)?;
        let (windows, n) = pinned(windows)?;
        if n != count {
            return Err(js_error("wrong paired query window length"));
        }
        self.0
            .paired_loss_gradients(&snapshot_ids(windows), shape, mix)
            .map(QueryGeometryLoss)
            .map_err(js_error)
    }

    pub fn prefill(
        &self,
        prompt: &Uint32Array,
        #[wasm_bindgen(unchecked_param_type = "number")] max_cache_values: &JsValue,
    ) -> Result<QueryGeometryContext, JsValue> {
        let budget = cache_value_limit(max_cache_values)?;
        let (prompt, n) = pinned(prompt)?;
        self.0.prefill_count(n, budget).map_err(js_error)?;
        self.0
            .prefill(snapshot_ids(prompt), budget)
            .map(QueryGeometryContext)
            .map_err(js_error)
    }
}

#[wasm_bindgen]
impl QueryGeometryRead {
    #[wasm_bindgen(getter)]
    pub fn logits(&self) -> Vec<f32> {
        self.0.logits.data().to_vec()
    }
    #[wasm_bindgen(getter)]
    pub fn weights(&self) -> Vec<f32> {
        self.0.weights.clone()
    }
}

#[wasm_bindgen]
impl QueryGeometryLoss {
    #[wasm_bindgen(getter,js_name=qkvGradients)]
    pub fn qkv_gradients(&self) -> Option<Vec<f32>> {
        self.0.qkv_gradients()
    }
    #[wasm_bindgen(js_name=sgdJoint)]
    pub fn sgd_joint(
        &self,
        #[wasm_bindgen(unchecked_param_type = "number")] gate_rate: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "number")] qkv_rate: &JsValue,
    ) -> Result<QueryGeometryRouter, JsValue> {
        self.0
            .sgd_joint(number(gate_rate)?, number(qkv_rate)?)
            .map(QueryGeometryRouter)
            .map_err(js_error)
    }

    /// Return the token-weighted loss of two batches from the same gate snapshot.
    pub fn merge(&self, other: &QueryGeometryLoss) -> Result<QueryGeometryLoss, JsValue> {
        self.0
            .merge(&other.0)
            .map(QueryGeometryLoss)
            .map_err(js_error)
    }

    #[wasm_bindgen(getter)]
    pub fn loss(&self) -> f32 {
        self.0.loss
    }
    #[wasm_bindgen(getter,js_name=targetTokens)]
    pub fn target_tokens(&self) -> usize {
        self.0.target_tokens
    }
    #[wasm_bindgen(getter)]
    pub fn gradients(&self) -> Vec<f32> {
        self.0.gradients().to_vec()
    }
    /// Per-head feature means on rows with a non-ignored shifted target.
    #[wasm_bindgen(getter, js_name = featureCenters)]
    pub fn feature_centers(&self) -> Vec<f32> {
        self.0.feature_centers().to_vec()
    }
    /// Population covariance trace per head on the active shifted queries.
    #[wasm_bindgen(getter,js_name=featureVariances)]
    pub fn feature_variances(&self) -> Vec<f64> {
        self.0.feature_variances().to_vec()
    }
    #[wasm_bindgen(getter, js_name = rawGainGradient)]
    pub fn raw_gain_gradient(&self) -> f64 {
        self.0.raw_gain_gradient()
    }
    #[wasm_bindgen(getter, js_name = selfBiasGradient)]
    pub fn self_bias_gradient(&self) -> f64 {
        self.0.self_bias_gradient()
    }
    #[wasm_bindgen(js_name = stepWithGainAndSelfAtDistance)]
    pub fn step_with_gain_and_self_at_distance(
        &self,
        #[wasm_bindgen(unchecked_param_type = "number")] distance: &JsValue,
    ) -> Result<QueryGeometryRouter, JsValue> {
        self.0
            .step_with_gain_and_self_at_distance(number(distance)?)
            .map(QueryGeometryRouter)
            .map_err(js_error)
    }
    #[wasm_bindgen(js_name = stepWithGainAtDistance)]
    pub fn step_with_gain_at_distance(
        &self,
        #[wasm_bindgen(unchecked_param_type = "number")] distance: &JsValue,
    ) -> Result<QueryGeometryRouter, JsValue> {
        self.0
            .step_with_gain_at_distance(number(distance)?)
            .map(QueryGeometryRouter)
            .map_err(js_error)
    }
    /// Reserve gainShare of squared distance for the raw gain. QKV stays frozen.
    #[wasm_bindgen(js_name = stepSplitGainAtDistance)]
    pub fn step_split_gain_at_distance(
        &self,
        #[wasm_bindgen(unchecked_param_type = "number")] distance: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "number")] gain_share: &JsValue,
    ) -> Result<QueryGeometryRouter, JsValue> {
        self.0
            .step_split_gain_at_distance(number(distance)?, number(gain_share)?)
            .map(QueryGeometryRouter)
            .map_err(js_error)
    }
    #[wasm_bindgen(js_name=stepAtDistance)]
    pub fn step_at_distance(
        &self,
        #[wasm_bindgen(unchecked_param_type = "number")] distance: &JsValue,
    ) -> Result<QueryGeometryRouter, JsValue> {
        self.0
            .step_at_distance(number(distance)?)
            .map(QueryGeometryRouter)
            .map_err(js_error)
    }
    #[wasm_bindgen(js_name=stepCenteredAtDistance)]
    pub fn step_centered_at_distance(
        &self,
        #[wasm_bindgen(unchecked_param_type = "number")] distance: &JsValue,
    ) -> Result<QueryGeometryRouter, JsValue> {
        self.0
            .step_centered_at_distance(number(distance)?)
            .map(QueryGeometryRouter)
            .map_err(js_error)
    }
    #[wasm_bindgen(js_name=stepVarianceAtDistance)]
    pub fn step_variance_at_distance(
        &self,
        #[wasm_bindgen(unchecked_param_type = "number")] distance: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "number")] damping: &JsValue,
        #[wasm_bindgen(unchecked_optional_param_type = "number | null")]
        reference_variance: &JsValue,
    ) -> Result<QueryGeometryRouter, JsValue> {
        let reference = if reference_variance.is_null() || reference_variance.is_undefined() {
            None
        } else {
            Some(number(reference_variance)?)
        };
        self.0
            .step_variance_at_distance(number(distance)?, number(damping)?, reference)
            .map(QueryGeometryRouter)
            .map_err(js_error)
    }
    /// Scale motion at a fixed log-odds pivot before global normalization.
    #[wasm_bindgen(js_name=stepPivotAtDistance)]
    pub fn step_pivot_at_distance(
        &self,
        #[wasm_bindgen(unchecked_param_type = "number")] distance: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "Float64Array")] pivot: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "number")] mobility: &JsValue,
    ) -> Result<QueryGeometryRouter, JsValue> {
        let p = crate::query_mixture::pivot_values(pivot, self.0.feature_centers().len())?;
        self.0
            .step_pivot_at_distance(number(distance)?, &p.to_vec(), number(mobility)?)
            .map(QueryGeometryRouter)
            .map_err(js_error)
    }
    /// Update in centered coordinates, returning ordinary gate parameters.
    #[wasm_bindgen(js_name = sgdCentered)]
    pub fn sgd_centered(
        &self,
        #[wasm_bindgen(unchecked_param_type = "number")] rate: &JsValue,
    ) -> Result<QueryGeometryRouter, JsValue> {
        self.0
            .sgd_centered(number(rate)?)
            .map(QueryGeometryRouter)
            .map_err(js_error)
    }
    /// Keep all slopes frozen. Zero slopes give a learned static mixture.
    #[wasm_bindgen(js_name=sgdIntercepts)]
    pub fn sgd_intercepts(
        &self,
        #[wasm_bindgen(unchecked_param_type = "number")] rate: &JsValue,
    ) -> Result<QueryGeometryRouter, JsValue> {
        self.0
            .sgd_intercepts(number(rate)?)
            .map(QueryGeometryRouter)
            .map_err(js_error)
    }
    pub fn sgd(
        &self,
        #[wasm_bindgen(unchecked_param_type = "number")] rate: &JsValue,
    ) -> Result<QueryGeometryRouter, JsValue> {
        self.0
            .sgd(number(rate)?)
            .map(QueryGeometryRouter)
            .map_err(js_error)
    }
}

#[wasm_bindgen]
impl QueryGeometryContext {
    #[wasm_bindgen(getter,js_name=tokenCount)]
    pub fn token_count(&self) -> usize {
        self.0.token_ids().len()
    }
    #[wasm_bindgen(getter,js_name=cacheValues)]
    pub fn cache_values(&self) -> usize {
        self.0.cache_values()
    }
    #[wasm_bindgen(getter,js_name=lastWeights)]
    pub fn last_weights(&self) -> Vec<f32> {
        self.0.last_weights().to_vec()
    }
    #[wasm_bindgen(js_name=nextLogits)]
    pub fn next_logits(&self) -> Vec<f32> {
        self.0.logit_values().to_vec()
    }
    #[wasm_bindgen(js_name=withSuffix)]
    pub fn with_suffix(&self, ids: &Uint32Array) -> Result<QueryGeometryContext, JsValue> {
        let (ids, n) = pinned(ids)?;
        self.0.suffix_input_count(n).map_err(js_error)?;
        self.0
            .with_suffix(&snapshot_ids(ids))
            .map(Self)
            .map_err(js_error)
    }
}
