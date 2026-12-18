// SPDX-License-Identifier: AGPL-3.0-or-later
use super::*;

#[wasm_bindgen]
pub struct MetricProduct(pub(super) lm::MetricProduct);
#[wasm_bindgen]
pub struct MetricProductContext(lm::MetricProductContext);

#[wasm_bindgen]
pub struct ProjectivePlaneProbe(lm::ProjectivePlaneProbe);

#[wasm_bindgen]
pub struct ProjectivePlaneChoice(lm::ProjectivePlaneChoice);

#[wasm_bindgen]
pub struct ProjectiveTangentStep(lm::ProjectiveTangentStep);

#[wasm_bindgen]
impl ProjectiveTangentStep {
    /// Each access returns a new handle, owned independently of the step.
    #[wasm_bindgen(getter)]
    pub fn encoder(&self) -> MetricEncoder {
        MetricEncoder(self.0.encoder.clone())
    }
    #[wasm_bindgen(getter, js_name=targetTokens)]
    pub fn target_tokens(&self) -> usize {
        self.0.target_tokens
    }
    #[wasm_bindgen(getter, js_name=gradientNorm)]
    pub fn gradient_norm(&self) -> f64 {
        self.0.gradient_norm
    }
    #[wasm_bindgen(getter, js_name=forwardPasses)]
    pub fn forward_passes(&self) -> usize {
        self.0.forward_passes()
    }
    #[wasm_bindgen(getter, js_name=backwardPasses)]
    pub fn backward_passes(&self) -> usize {
        self.0.backward_passes()
    }
    #[wasm_bindgen(getter)]
    pub fn lengths(&self) -> Vec<f64> {
        self.0.lengths.clone()
    }
    #[wasm_bindgen(getter)]
    pub fn losses(&self) -> Vec<f32> {
        self.0.losses.clone()
    }
    #[wasm_bindgen(getter)]
    pub fn selected(&self) -> usize {
        self.0.selected
    }
}

#[wasm_bindgen]
impl ProjectivePlaneChoice {
    #[wasm_bindgen(getter)]
    pub fn axes(&self) -> Vec<u32> {
        self.0.axes.map(|v| v as u32).to_vec()
    }
    #[wasm_bindgen(getter, js_name=initialGradient)]
    pub fn initial_gradient(&self) -> f32 {
        self.0.initial_gradient
    }
    #[wasm_bindgen(getter)]
    pub fn candidates(&self) -> usize {
        self.0.candidates
    }
    /// Free this handle separately when present.
    #[wasm_bindgen(getter)]
    pub fn probe(&self) -> Option<ProjectivePlaneProbe> {
        self.0.probe.clone().map(ProjectivePlaneProbe)
    }
}

#[wasm_bindgen]
impl ProjectivePlaneProbe {
    /// Each access returns a new handle. Free it separately from the probe.
    #[wasm_bindgen(getter)]
    pub fn encoder(&self) -> MetricEncoder {
        MetricEncoder(self.0.encoder.clone())
    }
    #[wasm_bindgen(getter)]
    pub fn losses(&self) -> Vec<f32> {
        self.0.losses.to_vec()
    }
    #[wasm_bindgen(getter, js_name=targetTokens)]
    pub fn target_tokens(&self) -> usize {
        self.0.target_tokens
    }
    #[wasm_bindgen(getter, js_name=angularCurvature)]
    pub fn angular_curvature(&self) -> f64 {
        self.0.angular_curvature
    }
    #[wasm_bindgen(getter)]
    pub fn angle(&self) -> f64 {
        self.0.angle
    }
}

#[wasm_bindgen]
impl MetricProduct {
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

    /// Left and right partials of one CE. Free both independently.
    #[wasm_bindgen(js_name=lossGradients, unchecked_return_type="[MetricEncoderLoss, MetricEncoderLoss]")]
    pub fn loss_gradients(
        &self,
        windows: &Uint32Array,
        #[wasm_bindgen(unchecked_param_type = "number")] batch: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "number")] window_length: &JsValue,
        #[wasm_bindgen(unchecked_optional_param_type = "Int32Array | null")] labels: &JsValue,
    ) -> Result<js_sys::Array, JsValue> {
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
            .map(|(a, b)| {
                js_sys::Array::of2(&MetricEncoderLoss(a).into(), &MetricEncoderLoss(b).into())
            })
            .map_err(js_error)
    }

    /// Three forward scores, no gradients. Factor 0 is left, 1 is right.
    #[wasm_bindgen(js_name=probeProjectivePlane)]
    #[allow(clippy::too_many_arguments)]
    pub fn probe_projective_plane(
        &self,
        windows: &Uint32Array,
        #[wasm_bindgen(unchecked_param_type = "number")] batch: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "number")] window_length: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "number")] factor: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "number")] a: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "number")] b: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "number")] radius: &JsValue,
        #[wasm_bindgen(unchecked_optional_param_type = "Int32Array | null")] labels: &JsValue,
    ) -> Result<ProjectivePlaneProbe, JsValue> {
        let shape = dimensions(batch, window_length)?;
        let factor = js_u32(factor, "factor")? as usize;
        let axes = [js_u32(a, "a")? as usize, js_u32(b, "b")? as usize];
        let radius = number(radius)?;
        let (windows, n) = pinned(windows)?;
        let labeled = !labels.is_null() && !labels.is_undefined();
        let labels = labeled.then(|| label_snapshot(labels, n)).transpose()?;
        if self
            .0
            .plane_probe_input_count(shape, labeled, factor, axes, radius)
            .map_err(js_error)?
            != n
        {
            return Err(js_error("wrong encoder window length"));
        }
        let labels = labels.map(|v| v.to_vec().into_iter().map(i64::from).collect::<Vec<_>>());
        self.0
            .probe_projective_plane(
                &snapshot_ids(windows),
                shape,
                labels.as_deref(),
                factor,
                axes,
                radius,
            )
            .map(ProjectivePlaneProbe)
            .map_err(js_error)
    }

    /// Return owned partials and either null or an owned trial. A turn is
    /// already reflected in both partials. Free each non-null handle.
    #[wasm_bindgen(js_name=adaptiveProjectiveGradients, unchecked_return_type="[MetricEncoderLoss, MetricEncoderLoss, ProjectivePlaneProbe | null]")]
    #[allow(clippy::too_many_arguments)]
    pub fn adaptive_projective_gradients(
        &self,
        windows: &Uint32Array,
        #[wasm_bindgen(unchecked_param_type = "number")] batch: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "number")] window_length: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "number")] factor: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "number")] a: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "number")] b: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "number")] radius: &JsValue,
        #[wasm_bindgen(unchecked_optional_param_type = "Int32Array | null")] labels: &JsValue,
    ) -> Result<js_sys::Array, JsValue> {
        let shape = dimensions(batch, window_length)?;
        let factor = js_u32(factor, "factor")? as usize;
        let axes = [js_u32(a, "a")? as usize, js_u32(b, "b")? as usize];
        let radius = number(radius)?;
        let (windows, n) = pinned(windows)?;
        let labeled = !labels.is_null() && !labels.is_undefined();
        let labels = labeled.then(|| label_snapshot(labels, n)).transpose()?;
        if self
            .0
            .plane_probe_input_count(shape, labeled, factor, axes, radius)
            .map_err(js_error)?
            != n
        {
            return Err(js_error("wrong encoder window length"));
        }
        self.0.loss_input_count(shape, labeled).map_err(js_error)?;
        let labels = labels.map(|v| v.to_vec().into_iter().map(i64::from).collect::<Vec<_>>());
        self.0
            .adaptive_projective_gradients(
                &snapshot_ids(windows),
                shape,
                labels.as_deref(),
                factor,
                axes,
                radius,
            )
            .map(|(a, b, probe)| {
                let trial = probe.map_or(JsValue::NULL, |x| ProjectivePlaneProbe(x).into());
                js_sys::Array::of3(
                    &MetricEncoderLoss(a).into(),
                    &MetricEncoderLoss(b).into(),
                    &trial,
                )
            })
            .map_err(js_error)
    }

    /// Return owned partials at the chosen orientation and the selection.
    #[wasm_bindgen(js_name=selectProjectiveGradients, unchecked_return_type="[MetricEncoderLoss, MetricEncoderLoss, ProjectivePlaneChoice]")]
    #[allow(clippy::too_many_arguments)]
    pub fn select_projective_gradients(
        &self,
        windows: &Uint32Array,
        #[wasm_bindgen(unchecked_param_type = "number")] batch: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "number")] window_length: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "number")] factor: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "number")] radius: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "number")] max_planes: &JsValue,
        #[wasm_bindgen(unchecked_optional_param_type = "Int32Array | null")] labels: &JsValue,
    ) -> Result<js_sys::Array, JsValue> {
        let shape = dimensions(batch, window_length)?;
        let factor = js_u32(factor, "factor")? as usize;
        let radius = number(radius)?;
        let limit = js_u32(max_planes, "maxPlanes")? as usize;
        let (windows, n) = pinned(windows)?;
        let labeled = !labels.is_null() && !labels.is_undefined();
        let labels = labeled.then(|| label_snapshot(labels, n)).transpose()?;
        if self
            .0
            .plane_selection_input_count(shape, labeled, factor, radius, limit)
            .map_err(js_error)?
            != n
        {
            return Err(js_error("wrong encoder window length"));
        }
        let labels = labels.map(|v| v.to_vec().into_iter().map(i64::from).collect::<Vec<_>>());
        self.0
            .select_projective_gradients(
                &snapshot_ids(windows),
                shape,
                labels.as_deref(),
                factor,
                radius,
                limit,
            )
            .map(|(a, b, choice)| {
                js_sys::Array::of3(
                    &MetricEncoderLoss(a).into(),
                    &MetricEncoderLoss(b).into(),
                    &ProjectivePlaneChoice(choice).into(),
                )
            })
            .map_err(js_error)
    }

    /// The two owned partials include the selected rotation, not a policy update.
    #[wasm_bindgen(js_name=searchProjectiveTangent, unchecked_return_type="[MetricEncoderLoss, MetricEncoderLoss, ProjectiveTangentStep]")]
    pub fn search_projective_tangent(
        &self,
        windows: &Uint32Array,
        #[wasm_bindgen(unchecked_param_type = "number")] batch: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "number")] window_length: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "number")] factor: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "number")] radius: &JsValue,
        #[wasm_bindgen(unchecked_optional_param_type = "Int32Array | null")] labels: &JsValue,
    ) -> Result<js_sys::Array, JsValue> {
        let shape = dimensions(batch, window_length)?;
        let factor = js_u32(factor, "factor")? as usize;
        let radius = number(radius)?;
        let labeled = !labels.is_null() && !labels.is_undefined();
        let expected = self
            .0
            .tangent_search_input_count(shape, labeled, factor, radius)
            .map_err(js_error)?;
        let (windows, n) = pinned(windows)?;
        if expected != n {
            return Err(js_error("wrong encoder window length"));
        }
        let labels = labeled.then(|| label_snapshot(labels, n)).transpose()?;
        let labels = labels.map(|v| v.to_vec().into_iter().map(i64::from).collect::<Vec<_>>());
        self.0
            .search_projective_tangent(
                &snapshot_ids(windows),
                shape,
                labels.as_deref(),
                factor,
                radius,
            )
            .map(|(a, b, step)| {
                js_sys::Array::of3(
                    &MetricEncoderLoss(a).into(),
                    &MetricEncoderLoss(b).into(),
                    &ProjectiveTangentStep(step).into(),
                )
            })
            .map_err(js_error)
    }

    pub fn prefill(
        &self,
        prompt: &Uint32Array,
        #[wasm_bindgen(unchecked_param_type = "number")] max_cache_values: &JsValue,
    ) -> Result<MetricProductContext, JsValue> {
        let budget = cache_value_limit(max_cache_values)?;
        let (prompt, n) = pinned(prompt)?;
        self.0.prefill_count(n, budget).map_err(js_error)?;
        self.0
            .prefill(snapshot_ids(prompt), budget)
            .map(MetricProductContext)
            .map_err(js_error)
    }
}
#[wasm_bindgen]
impl MetricProductContext {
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
    pub fn with_suffix(&self, ids: &Uint32Array) -> Result<MetricProductContext, JsValue> {
        let (ids, n) = pinned(ids)?;
        self.0.suffix_input_count(n).map_err(js_error)?;
        self.0
            .with_suffix(&snapshot_ids(ids))
            .map(Self)
            .map_err(js_error)
    }
}
