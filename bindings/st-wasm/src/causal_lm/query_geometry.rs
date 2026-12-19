// SPDX-License-Identifier: AGPL-3.0-or-later
use super::*;
use st_nn::causal_lm as core_lm;

#[wasm_bindgen]
pub struct QueryGeometryRouter(core_lm::QueryGeometryRouter);
#[wasm_bindgen]
pub struct QueryGeometryRead(core_lm::QueryGeometryRead);
#[wasm_bindgen]
pub struct QueryGeometryLoss(core_lm::QueryGeometryLoss);
#[wasm_bindgen]
pub struct QueryGeometryContext(core_lm::QueryGeometryContext);

fn number(v: &JsValue) -> Result<f64, JsValue> {
    v.as_f64()
        .ok_or_else(|| js_error("expected a numeric gate control"))
}

fn dimensions(batch: &JsValue, steps: &JsValue) -> Result<[usize; 2], JsValue> {
    Ok([
        js_u32(batch, "batch")? as usize,
        js_u32(steps, "steps")? as usize,
    ])
}

fn pinned(ids: &Uint32Array) -> Result<(Uint32Array, usize), JsValue> {
    let n = id_count(ids, WINDOW_IDS)?;
    Ok((stable_ids(ids, n, &wasm_bindgen::memory())?, n))
}

#[wasm_bindgen]
impl NativeCausalLm {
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
        let cfg = core_lm::QueryGeometryConfig::from_f64(
            js_u32(layer, "layer")? as usize,
            number(curvature)?,
            number(radius)?,
            number(raw_gain)?,
            number(decay)?,
        )
        .map_err(js_error)?;
        let n = self
            .model
            .query_geometry_parameter_count(cfg)
            .map_err(js_error)?;
        let values = crate::query_mixture::stable_bounded(parameters, n, &wasm_bindgen::memory())?;
        if values.length() as usize != n {
            return Err(js_error("wrong query gate parameter count"));
        }
        self.model
            .query_geometry(cfg, values.to_vec())
            .map(QueryGeometryRouter)
            .map_err(js_error)
    }
}

#[wasm_bindgen]
impl QueryGeometryRouter {
    #[wasm_bindgen(getter)]
    pub fn parameters(&self) -> Vec<f32> {
        self.0.parameters().to_vec()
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
        let shape = dimensions(batch, window_length)?;
        let (windows, n) = pinned(windows)?;
        let labeled = !labels.is_null() && !labels.is_undefined();
        let labels = labeled.then(|| label_snapshot(labels, n)).transpose()?;
        if self.0.loss_input_count(shape, labeled).map_err(js_error)? != n {
            return Err(js_error("wrong query window length"));
        }
        let ids = snapshot_ids(windows);
        let labels = labels.map(|v| v.to_vec().into_iter().map(i64::from).collect::<Vec<_>>());
        self.0
            .loss_gradients(&ids, shape, labels.as_deref())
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
