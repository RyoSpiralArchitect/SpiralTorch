// SPDX-License-Identifier: AGPL-3.0-or-later
use super::*;
use crate::query_mixture::{ProjectedQueryGradients, ProjectedQueryMixture};
use st_nn::causal_lm::NativeCausalLmRouterContext;

#[wasm_bindgen]
pub struct ProjectedQueryContext {
    inner: NativeCausalLmRouterContext,
}

impl ProjectedQueryContext {
    fn extend(
        &self,
        ids: &Uint32Array,
        features: &JsValue,
        projection: &JsValue,
        metric: bool,
    ) -> Result<Self, JsValue> {
        use crate::query_mixture::stable_bounded;
        use st_nn::query_mixture::MAX_VALUES;
        // Geometry admission can itself allocate. Pin aliased inputs first.
        let n = id_count(ids, WINDOW_IDS)?;
        let mem = wasm_bindgen::memory();
        let ids = stable_ids(ids, n, &mem)?;
        let values = stable_bounded(features, MAX_VALUES, &mem)?;
        let logits = stable_bounded(projection, MAX_VALUES, &mem)?;
        let plan = if metric {
            self.inner.metric_suffix(n)
        } else {
            self.inner.score_suffix(n)
        }
        .map_err(js_error)?;
        if values.length() as usize != plan.feature_len()
            || logits.length() as usize != plan.projection_len()
        {
            return Err(js_error("invalid router suffix shape"));
        }
        plan.forward(&snapshot_ids(ids), &values.to_vec(), logits.to_vec())
            .map(|inner| Self { inner })
            .map_err(js_error)
    }
}

#[wasm_bindgen]
impl ProjectedQueryContext {
    #[wasm_bindgen(getter, js_name = tokenCount)]
    pub fn token_count(&self) -> usize {
        self.inner.token_ids().len()
    }

    #[wasm_bindgen(getter, js_name = cacheValues)]
    pub fn cache_values(&self) -> usize {
        self.inner.cache_values()
    }

    #[wasm_bindgen(getter, js_name = lastWeights)]
    pub fn last_weights(&self) -> Vec<f32> {
        self.inner.last_weights().to_vec()
    }

    #[wasm_bindgen(js_name = nextLogits)]
    pub fn next_logits(&self) -> Vec<f32> {
        self.inner.logit_values().to_vec()
    }

    #[wasm_bindgen(js_name = withMetricSuffix)]
    pub fn with_metric_suffix(
        &self,
        ids: &Uint32Array,
        #[wasm_bindgen(unchecked_param_type = "Float32Array")] coordinates: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "Float32Array")] projection: &JsValue,
    ) -> Result<Self, JsValue> {
        self.extend(ids, coordinates, projection, true)
    }

    #[wasm_bindgen(js_name = withScoreSuffix)]
    pub fn with_score_suffix(
        &self,
        ids: &Uint32Array,
        #[wasm_bindgen(unchecked_param_type = "Float32Array")] components: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "Float32Array")] projection: &JsValue,
    ) -> Result<Self, JsValue> {
        self.extend(ids, components, projection, false)
    }
}

#[wasm_bindgen]
pub struct CausalLmRouterLoss {
    result: st_nn::causal_lm::CausalLmRouterLoss,
}

#[wasm_bindgen]
impl CausalLmRouterLoss {
    #[wasm_bindgen(getter)]
    pub fn loss(&self) -> f32 {
        self.result.loss
    }

    #[wasm_bindgen(getter, js_name = targetTokens)]
    pub fn target_tokens(&self) -> usize {
        self.result.target_tokens
    }

    /// Consume the loss handle without cloning the pair gradients.
    #[wasm_bindgen(js_name = intoGradients)]
    pub fn into_gradients(self) -> ProjectedQueryGradients {
        ProjectedQueryGradients {
            inner: self.result.gradients,
        }
    }
}

fn check_ids(ids: &Uint32Array, count: usize) -> Result<(), JsValue> {
    if count > WINDOW_IDS {
        return Err(js_error("router token budget exceeded"));
    }
    id_count_between(ids, count, count)?;
    Ok(())
}

#[wasm_bindgen]
impl NativeCausalLm {
    #[wasm_bindgen(js_name = routerPrefill)]
    pub fn router_prefill(
        &self,
        #[wasm_bindgen(unchecked_param_type = "number")] layer: &JsValue,
        router: &ProjectedQueryMixture,
        prompt: &Uint32Array,
        #[wasm_bindgen(unchecked_param_type = "number")] max_cache_values: &JsValue,
    ) -> Result<ProjectedQueryContext, JsValue> {
        let layer = js_u32(layer, "layer")? as usize;
        let budget = cache_value_limit(max_cache_values)?;
        let n = id_count(prompt, WINDOW_IDS)?;
        let prompt = stable_ids(prompt, n, &wasm_bindgen::memory())?;
        let count = NativeCausalLmRouterContext::prefill_input_count(
            &self.model,
            layer,
            &router.inner,
            budget,
        )
        .map_err(js_error)?;
        if n != count {
            return Err(js_error("prompt length differs from router time axis"));
        }
        NativeCausalLmRouterContext::new(
            &self.model,
            layer,
            &router.inner,
            snapshot_ids(prompt),
            budget,
        )
        .map(|inner| ProjectedQueryContext { inner })
        .map_err(js_error)
    }

    #[wasm_bindgen(js_name = routerLogits)]
    pub fn router_logits(
        &self,
        #[wasm_bindgen(unchecked_param_type = "number")] layer: &JsValue,
        router: &ProjectedQueryMixture,
        ids: &Uint32Array,
        #[wasm_bindgen(unchecked_param_type = "boolean")] last_only: &JsValue,
    ) -> Result<Vec<f32>, JsValue> {
        let last = last_only
            .as_bool()
            .ok_or_else(|| js_error("expected boolean lastOnly"))?;
        let plan = self
            .model
            .router(js_u32(layer, "layer")? as usize, &router.inner)
            .map_err(js_error)?;
        let n = plan.input_count(last).map_err(js_error)?;
        check_ids(ids, n)?;
        let input = admitted_ids(ids, n)?;
        Ok(plan.logits(&input, last).map_err(js_error)?.data().to_vec())
    }

    #[wasm_bindgen(js_name = routerLossGradients)]
    pub fn router_loss_gradients(
        &self,
        #[wasm_bindgen(unchecked_param_type = "number")] layer: &JsValue,
        router: &ProjectedQueryMixture,
        windows: &Uint32Array,
        #[wasm_bindgen(unchecked_optional_param_type = "Int32Array | null")] labels: &JsValue,
    ) -> Result<CausalLmRouterLoss, JsValue> {
        let plan = self
            .model
            .router(js_u32(layer, "layer")? as usize, &router.inner)
            .map_err(js_error)?;
        let labeled = !labels.is_null() && !labels.is_undefined();
        let n = plan.loss_input_count(labeled).map_err(js_error)?;
        check_ids(windows, n)?;
        // Snapshot both JS views before the first Rust allocation can grow memory.
        let windows = id_snapshot(windows, n)?;
        let labels = labeled.then(|| label_snapshot(labels, n)).transpose()?;
        let ids = snapshot_ids(windows);
        let labels = labels.map(|v| v.to_vec().into_iter().map(i64::from).collect::<Vec<_>>());
        Ok(CausalLmRouterLoss {
            result: plan
                .loss_gradients(&ids, labels.as_deref())
                .map_err(js_error)?,
        })
    }
}
