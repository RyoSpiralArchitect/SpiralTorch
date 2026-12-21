// SPDX-License-Identifier: AGPL-3.0-or-later
use super::query_geometry::{dimensions, pinned};
use super::*;
use crate::query_mixture::stable;
use st_nn::causal_lm as lm;

#[path = "metric_encoder/product.rs"]
mod product;

#[wasm_bindgen]
pub struct MetricEncoder(lm::MetricEncoder);
#[wasm_bindgen]
pub struct MetricEncoderLoss(lm::MetricEncoderLoss);
#[wasm_bindgen]
pub struct MetricEncoderContext(lm::MetricEncoderContext);

fn number(v: &JsValue) -> Result<f64, JsValue> {
    v.as_f64()
        .ok_or_else(|| js_error("expected a numeric encoder control"))
}

#[wasm_bindgen]
impl NativeCausalLm {
    /// Flat parameters [dimension,1+width], intercept first, plus one raw gain per head.
    #[wasm_bindgen(js_name=metricEncoder)]
    pub fn metric_encoder(
        &self,
        #[wasm_bindgen(unchecked_param_type = "number")] layer: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "number")] dimension: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "Float32Array")] parameters: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "Float32Array")] raw_gain: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "number")] curvature: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "number")] radius: &JsValue,
    ) -> Result<MetricEncoder, JsValue> {
        let config = lm::MetricEncoderConfig::from_f64(
            js_u32(layer, "layer")? as usize,
            js_u32(dimension, "dimension")? as usize,
            number(curvature)?,
            number(radius)?,
        )
        .map_err(js_error)?;
        let n = self
            .model
            .metric_encoder_parameter_count(config)
            .map_err(js_error)?;
        // Both views may alias this same growable WebAssembly memory.
        let memory = wasm_bindgen::memory();
        let p = stable(parameters, n, &memory)?;
        let g = stable(raw_gain, self.model.config().heads, &memory)?;
        self.model
            .metric_encoder(config, p.to_vec(), g.to_vec())
            .map(MetricEncoder)
            .map_err(js_error)
    }
}

#[wasm_bindgen]
impl MetricEncoder {
    /// Select only this factor's product distance. Standalone reads are unchanged.
    #[wasm_bindgen(js_name=withProductMetric)]
    pub fn with_product_metric(
        &self,
        #[wasm_bindgen(unchecked_param_type = "'poincare' | 'fisher_rao' | 'complex_projective'")]
        metric: &JsString,
    ) -> Result<MetricEncoder, JsValue> {
        let key = bounded_json_string_from_js(
            metric,
            lm::ProductMetric::MAX_KEY_BYTES as u64,
            "product metric",
        )?;
        self.0
            .with_product_metric(key.parse().map_err(js_error)?)
            .map(Self)
            .map_err(js_error)
    }

    #[wasm_bindgen(getter, js_name=productMetric, unchecked_return_type = "'poincare' | 'fisher_rao' | 'complex_projective'")]
    pub fn product_metric(&self) -> String {
        self.0.product_metric().key().to_owned()
    }

    /// Rotate real axes from two complex components, in radians.
    #[wasm_bindgen(js_name=rotatedProjectivePlane)]
    pub fn rotated_projective_plane(
        &self,
        #[wasm_bindgen(unchecked_param_type = "number")] a: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "number")] b: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "number")] angle: &JsValue,
    ) -> Result<MetricEncoder, JsValue> {
        self.0
            .rotated_projective_plane(
                js_u32(a, "a")? as usize,
                js_u32(b, "b")? as usize,
                number(angle)?,
            )
            .map(Self)
            .map_err(js_error)
    }

    /// Two curved scores, mixed by this encoder's policy on its local decoder.
    pub fn product(&self, right: &MetricEncoder) -> Result<product::MetricProduct, JsValue> {
        self.0
            .product(&right.0)
            .map(product::MetricProduct)
            .map_err(js_error)
    }

    /// Only change the coordinate inputs, not the decoder or its query policy.
    #[wasm_bindgen(js_name=withChartSource)]
    pub fn with_chart_source(
        &self,
        #[wasm_bindgen(unchecked_param_type = "'combined' | 'token' | 'position'")]
        source: &JsString,
    ) -> Result<MetricEncoder, JsValue> {
        let key = bounded_json_string_from_js(
            source,
            lm::CausalEmbeddingSource::MAX_KEY_BYTES as u64,
            "chart source",
        )?;
        Ok(Self(
            self.0.with_chart_source(key.parse().map_err(js_error)?),
        ))
    }

    #[wasm_bindgen(getter, js_name=chartSource, unchecked_return_type = "'combined' | 'token' | 'position'")]
    pub fn chart_source(&self) -> String {
        self.0.chart_source().key().to_owned()
    }

    /// Hide these IDs from this chart's token term, not from Q or the decoder.
    #[wasm_bindgen(js_name=withMaskedChartTokens)]
    pub fn with_masked_chart_tokens(&self, ids: &Uint32Array) -> Result<Self, JsValue> {
        let n = id_count_between(ids, 0, self.0.chart_token_mask_limit())?;
        self.0
            .with_masked_chart_tokens(admitted_ids(ids, n)?)
            .map(Self)
            .map_err(js_error)
    }

    #[wasm_bindgen(getter, js_name=maskedChartTokens)]
    pub fn masked_chart_tokens(&self) -> Vec<u32> {
        self.0
            .masked_chart_tokens()
            .iter()
            .map(|&id| id as u32)
            .collect()
    }

    /// Transfer only the Q innovation policy, not the decoder or pair scores.
    #[wasm_bindgen(js_name=withQueryPolicy)]
    pub fn with_query_policy(
        &self,
        router: &QueryGeometryRouter,
    ) -> Result<MetricEncoder, JsValue> {
        self.0
            .with_query_policy(&router.0)
            .map(Self)
            .map_err(js_error)
    }

    #[wasm_bindgen(js_name=withoutQueryPolicy)]
    pub fn without_query_policy(&self) -> MetricEncoder {
        Self(self.0.without_query_policy())
    }

    #[wasm_bindgen(getter,js_name=policyParameters)]
    pub fn policy_parameters(&self) -> Option<Vec<f32>> {
        self.0.policy_parameters().map(<[f32]>::to_vec)
    }
    #[wasm_bindgen(getter,js_name=policyDecay)]
    pub fn policy_decay(&self) -> Option<f32> {
        self.0.policy_decay()
    }
    #[wasm_bindgen(getter,js_name=policyUsesEnergy)]
    pub fn policy_uses_energy(&self) -> Option<bool> {
        self.0.policy_uses_energy()
    }

    #[wasm_bindgen(getter)]
    pub fn parameters(&self) -> Vec<f32> {
        self.0.parameters().to_vec()
    }
    #[wasm_bindgen(getter,js_name=rawGain)]
    pub fn raw_gain(&self) -> Vec<f32> {
        self.0.raw_gain().to_vec()
    }
    #[wasm_bindgen(getter)]
    pub fn curvature(&self) -> f32 {
        self.0.config().curvature
    }
    #[wasm_bindgen(getter)]
    pub fn radius(&self) -> f64 {
        self.0.config().radius_f64()
    }
    #[wasm_bindgen(getter)]
    pub fn layer(&self) -> usize {
        self.0.config().layer
    }
    #[wasm_bindgen(getter)]
    pub fn dimension(&self) -> usize {
        self.0.config().dimension
    }

    pub fn coordinates(
        &self,
        ids: &Uint32Array,
        #[wasm_bindgen(unchecked_param_type = "number")] batch: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "number")] steps: &JsValue,
    ) -> Result<Vec<f32>, JsValue> {
        let shape = dimensions(batch, steps)?;
        let (ids, n) = pinned(ids)?;
        if self.0.coordinate_input_count(shape).map_err(js_error)? != n {
            return Err(js_error("wrong coordinate input length"));
        }
        self.0
            .coordinates(&snapshot_ids(ids), shape)
            .map_err(js_error)
    }

    pub fn forward(
        &self,
        ids: &Uint32Array,
        #[wasm_bindgen(unchecked_param_type = "number")] batch: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "number")] steps: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "boolean")] last_only: &JsValue,
    ) -> Result<QueryGeometryRead, JsValue> {
        let (ids, shape, last) = self.admit_read(ids, batch, steps, last_only)?;
        self.0
            .forward(&ids, shape, last)
            .map(QueryGeometryRead)
            .map_err(js_error)
    }

    pub fn logits(
        &self,
        ids: &Uint32Array,
        #[wasm_bindgen(unchecked_param_type = "number")] batch: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "number")] steps: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "boolean")] last_only: &JsValue,
    ) -> Result<Vec<f32>, JsValue> {
        let (ids, shape, last) = self.admit_read(ids, batch, steps, last_only)?;
        self.0
            .logits(&ids, shape, last)
            .map(|t| t.data().to_vec())
            .map_err(js_error)
    }

    fn admit_read(
        &self,
        ids: &Uint32Array,
        batch: &JsValue,
        steps: &JsValue,
        last_only: &JsValue,
    ) -> Result<(Vec<usize>, [usize; 2], bool), JsValue> {
        let shape = dimensions(batch, steps)?;
        let last = last_only
            .as_bool()
            .ok_or_else(|| js_error("expected boolean lastOnly"))?;
        let (ids, n) = pinned(ids)?;
        if self.0.input_count(shape, last).map_err(js_error)? != n {
            return Err(js_error("wrong encoder input length"));
        }
        Ok((snapshot_ids(ids), shape, last))
    }

    #[wasm_bindgen(js_name=lossGradients)]
    pub fn loss_gradients(
        &self,
        windows: &Uint32Array,
        #[wasm_bindgen(unchecked_param_type = "number")] batch: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "number")] window_length: &JsValue,
        #[wasm_bindgen(unchecked_optional_param_type = "Int32Array | null")] labels: &JsValue,
    ) -> Result<MetricEncoderLoss, JsValue> {
        let shape = dimensions(batch, window_length)?;
        let (windows, n) = pinned(windows)?;
        let labeled = !labels.is_null() && !labels.is_undefined();
        let labels = labeled.then(|| label_snapshot(labels, n)).transpose()?;
        if self.0.loss_input_count(shape, labeled).map_err(js_error)? != n {
            return Err(js_error("wrong encoder window length"));
        }
        let labels = labels.map(|v| v.to_vec().into_iter().map(i64::from).collect::<Vec<_>>());
        self.0
            .loss_gradients(&snapshot_ids(windows), shape, labels.as_deref())
            .map(MetricEncoderLoss)
            .map_err(js_error)
    }

    pub fn prefill(
        &self,
        prompt: &Uint32Array,
        #[wasm_bindgen(unchecked_param_type = "number")] max_cache_values: &JsValue,
    ) -> Result<MetricEncoderContext, JsValue> {
        let budget = cache_value_limit(max_cache_values)?;
        let (prompt, n) = pinned(prompt)?;
        self.0.prefill_count(n, budget).map_err(js_error)?;
        self.0
            .prefill(snapshot_ids(prompt), budget)
            .map(MetricEncoderContext)
            .map_err(js_error)
    }
}

#[wasm_bindgen]
impl MetricEncoderLoss {
    #[wasm_bindgen(js_name=projectiveTangentGradients)]
    pub fn projective_tangent_gradients(&self) -> Result<Vec<f32>, JsValue> {
        self.0.projective_tangent_gradients().map_err(js_error)
    }

    #[wasm_bindgen(js_name=sgdProjectiveTangent)]
    pub fn sgd_projective_tangent(
        &self,
        #[wasm_bindgen(unchecked_param_type = "number")] rate: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "number")] max_norm: &JsValue,
    ) -> Result<MetricEncoder, JsValue> {
        self.0
            .sgd_projective_tangent(number(rate)?, number(max_norm)?)
            .map(MetricEncoder)
            .map_err(js_error)
    }

    #[wasm_bindgen(js_name=projectivePlaneGradient)]
    pub fn projective_plane_gradient(
        &self,
        #[wasm_bindgen(unchecked_param_type = "number")] a: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "number")] b: &JsValue,
    ) -> Result<f32, JsValue> {
        self.0
            .projective_plane_gradient(js_u32(a, "a")? as usize, js_u32(b, "b")? as usize)
            .map_err(js_error)
    }

    #[wasm_bindgen(js_name=sgdProjectivePlane)]
    pub fn sgd_projective_plane(
        &self,
        #[wasm_bindgen(unchecked_param_type = "number")] a: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "number")] b: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "number")] rate: &JsValue,
    ) -> Result<MetricEncoder, JsValue> {
        self.0
            .sgd_projective_plane(
                js_u32(a, "a")? as usize,
                js_u32(b, "b")? as usize,
                number(rate)?,
            )
            .map(MetricEncoder)
            .map_err(js_error)
    }

    #[wasm_bindgen(getter,js_name=policyGradients)]
    pub fn policy_gradients(&self) -> Option<Vec<f32>> {
        self.0.policy_gradients().map(<[f32]>::to_vec)
    }

    /// Train only the gate. Zero rates freeze parameters without resetting them.
    #[wasm_bindgen(js_name=sgdPolicy)]
    pub fn sgd_policy(
        &self,
        #[wasm_bindgen(unchecked_param_type = "number")] intercept_rate: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "number")] slope_rate: &JsValue,
    ) -> Result<MetricEncoder, JsValue> {
        self.0
            .sgd_policy(number(intercept_rate)?, number(slope_rate)?)
            .map(MetricEncoder)
            .map_err(js_error)
    }

    #[wasm_bindgen(js_name=sgdJoint)]
    pub fn sgd_joint(
        &self,
        #[wasm_bindgen(unchecked_param_type = "number")] parameter_rate: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "number")] gain_rate: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "number")] curvature_rate: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "number")] policy_rate: &JsValue,
    ) -> Result<MetricEncoder, JsValue> {
        self.0
            .sgd_joint(
                number(parameter_rate)?,
                number(gain_rate)?,
                number(curvature_rate)?,
                number(policy_rate)?,
            )
            .map(MetricEncoder)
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
    #[wasm_bindgen(getter,js_name=rawGainGradients)]
    pub fn raw_gain_gradients(&self) -> Vec<f32> {
        self.0.raw_gain_gradients().to_vec()
    }
    #[wasm_bindgen(getter,js_name=curvatureGradient)]
    pub fn curvature_gradient(&self) -> f32 {
        self.0.curvature_gradient()
    }

    pub fn sgd(
        &self,
        #[wasm_bindgen(unchecked_param_type = "number")] parameter_rate: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "number")] gain_rate: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "number")] curvature_rate: &JsValue,
    ) -> Result<MetricEncoder, JsValue> {
        self.0
            .sgd(
                number(parameter_rate)?,
                number(gain_rate)?,
                number(curvature_rate)?,
            )
            .map(MetricEncoder)
            .map_err(js_error)
    }
}

#[wasm_bindgen]
impl MetricEncoderContext {
    #[wasm_bindgen(getter,js_name=lastWeights)]
    pub fn last_weights(&self) -> Vec<f32> {
        self.0.last_weights().to_vec()
    }

    #[wasm_bindgen(getter,js_name=tokenCount)]
    pub fn token_count(&self) -> usize {
        self.0.token_ids().len()
    }
    #[wasm_bindgen(getter,js_name=cacheValues)]
    pub fn cache_values(&self) -> usize {
        self.0.cache_values()
    }
    #[wasm_bindgen(js_name=nextLogits)]
    pub fn next_logits(&self) -> Vec<f32> {
        self.0.logit_values().to_vec()
    }
    #[wasm_bindgen(js_name=withSuffix)]
    pub fn with_suffix(&self, ids: &Uint32Array) -> Result<MetricEncoderContext, JsValue> {
        let (ids, n) = pinned(ids)?;
        self.0.suffix_input_count(n).map_err(js_error)?;
        self.0
            .with_suffix(&snapshot_ids(ids))
            .map(Self)
            .map_err(js_error)
    }
}
