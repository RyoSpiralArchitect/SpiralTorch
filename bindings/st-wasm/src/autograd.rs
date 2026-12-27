use st_tensor::{
    AutogradBackwardReport, AutogradTensor as RustAutogradTensor, CrossEntropyConfig, Tensor,
    AUTOGRAD_CONTRACT_VERSION, AUTOGRAD_SEMANTIC_OWNER,
};

#[cfg(target_arch = "wasm32")]
use js_sys::Number;
#[cfg(target_arch = "wasm32")]
use serde::Serialize;
#[cfg(target_arch = "wasm32")]
use serde_json::Value;
#[cfg(target_arch = "wasm32")]
use st_tensor::AutogradSgd as RustAutogradSgd;
#[cfg(target_arch = "wasm32")]
use wasm_bindgen::prelude::*;

#[cfg(target_arch = "wasm32")]
use crate::utils::{js_error, js_i32, js_row_indices, js_u32};

#[derive(Clone)]
struct AutogradTransport {
    inner: RustAutogradTensor,
}

impl AutogradTransport {
    fn new(
        rows: usize,
        cols: usize,
        values: Vec<f32>,
        requires_grad: bool,
    ) -> Result<Self, String> {
        let value = Tensor::from_vec(rows, cols, values).map_err(|error| error.to_string())?;
        let inner = RustAutogradTensor::from_tensor(value, requires_grad)
            .map_err(|error| error.to_string())?;
        Ok(Self { inner })
    }

    fn from_inner(inner: RustAutogradTensor) -> Self {
        Self { inner }
    }

    fn backward(&self) -> Result<AutogradBackwardReport, String> {
        self.inner.backward().map_err(|error| error.to_string())
    }

    fn cross_entropy_with_logits(
        &self,
        labels: Vec<i32>,
        reduction: Option<String>,
        ignore_index: Option<i32>,
        label_smoothing: Option<f64>,
    ) -> Result<Self, String> {
        let config = CrossEntropyConfig {
            reduction: reduction
                .as_deref()
                .unwrap_or("mean")
                .parse()
                .map_err(|error: st_tensor::TensorError| error.to_string())?,
            ignore_index: i64::from(ignore_index.unwrap_or(-100)),
            label_smoothing: label_smoothing.unwrap_or(0.0),
        };
        let labels: Vec<i64> = labels.into_iter().map(i64::from).collect();
        self.inner
            .cross_entropy_with_logits(&labels, config)
            .map(Self::from_inner)
            .map_err(|error| error.to_string())
    }

    fn backward_with_values(&self, values: Vec<f32>) -> Result<AutogradBackwardReport, String> {
        let (rows, cols) = self.inner.shape();
        let seed = Tensor::from_vec(rows, cols, values).map_err(|error| error.to_string())?;
        self.inner
            .backward_with_grad(&seed)
            .map_err(|error| error.to_string())
    }

    fn vector_jacobian_product(&self, input: &Self, values: Vec<f32>) -> Result<Tensor, String> {
        let (rows, cols) = self.inner.shape();
        let seed = Tensor::from_vec(rows, cols, values).map_err(|error| error.to_string())?;
        self.inner
            .vector_jacobian_product(&input.inner, &seed)
            .map_err(|error| error.to_string())
    }
}

/// Returns the native semantic contract version exposed by the browser client.
#[cfg_attr(
    target_arch = "wasm32",
    wasm_bindgen(js_name = autogradContractVersion)
)]
pub fn autograd_contract_version() -> String {
    AUTOGRAD_CONTRACT_VERSION.to_owned()
}

/// Returns the crate that owns reverse-mode semantics.
#[cfg_attr(
    target_arch = "wasm32",
    wasm_bindgen(js_name = autogradSemanticOwner)
)]
pub fn autograd_semantic_owner() -> String {
    AUTOGRAD_SEMANTIC_OWNER.to_owned()
}

#[cfg(target_arch = "wasm32")]
fn to_json_compatible_js(value: &Value) -> Result<JsValue, JsValue> {
    value
        .serialize(&serde_wasm_bindgen::Serializer::json_compatible())
        .map_err(js_error)
}

/// Browser handle over the same immutable graph used by native Rust and Python.
#[cfg(target_arch = "wasm32")]
#[wasm_bindgen]
pub struct AutogradTensor {
    transport: AutogradTransport,
}

#[cfg(target_arch = "wasm32")]
impl AutogradTensor {
    pub(crate) fn trace_weighted(
        &self,
        table: &st_core::inference::choice_orbit::ChoiceTraceOutcomes,
    ) -> Result<Vec<st_core::inference::choice_orbit::ChoiceWeightedOutcome>, JsValue> {
        table
            .weighted(&self.transport.inner)
            .map_err(|e| js_sys::Error::new(&e.to_string()).into())
    }

    pub(crate) fn trace_readout(
        &self,
        table: &st_core::inference::choice_orbit::ChoiceTraceOutcomes,
    ) -> Result<Self, JsValue> {
        table
            .readout(&self.transport.inner)
            .map(AutogradTransport::from_inner)
            .map(|transport| Self { transport })
            .map_err(|e| js_sys::Error::new(&e.to_string()).into())
    }
}

/// A persistent chain of row-guarded patches. All returned handles are owned.
#[cfg(target_arch = "wasm32")]
#[wasm_bindgen]
pub struct ChoiceLedger {
    ledger: st_tensor::ChoiceLedger,
}

#[cfg(target_arch = "wasm32")]
#[wasm_bindgen]
impl ChoiceLedger {
    #[wasm_bindgen(constructor)]
    pub fn new(state: &AutogradTensor, spec: &JsValue) -> Result<ChoiceLedger, JsValue> {
        let config = crate::choice_orbit::ledger_spec(spec)?;
        st_tensor::ChoiceLedger::new(&state.transport.inner, config.write_mask)
            .map(|ledger| Self { ledger })
            .map_err(js_error)
    }

    pub fn advance(
        &self,
        routes: &AutogradTensor,
        spec: &JsValue,
    ) -> Result<ChoiceLedger, JsValue> {
        let event = crate::choice_orbit::trace_request(spec)?;
        self.ledger
            .advance_event(&routes.transport.inner, event)
            .map(|ledger| Self { ledger })
            .map_err(js_error)
    }

    pub fn state(&self) -> AutogradTensor {
        AutogradTensor {
            transport: AutogradTransport::from_inner(self.ledger.state().clone()),
        }
    }

    #[wasm_bindgen(js_name=writeMask)]
    pub fn write_mask(&self) -> Result<JsValue, JsValue> {
        to_json_compatible_js(&serde_json::json!(self.ledger.write_mask()))
    }

    #[wasm_bindgen(js_name=routeHistory)]
    pub fn route_history(&self) -> Result<JsValue, JsValue> {
        to_json_compatible_js(&serde_json::json!(self.ledger.route_history()))
    }

    pub fn detach(&self) -> Result<ChoiceLedger, JsValue> {
        self.ledger
            .detach()
            .map(|ledger| Self { ledger })
            .map_err(js_error)
    }

    pub fn restrict(&self, spec: &JsValue) -> Result<ChoiceLedger, JsValue> {
        let config = crate::choice_orbit::ledger_spec(spec)?;
        self.ledger
            .restrict(config.write_mask)
            .map(|ledger| Self { ledger })
            .map_err(js_error)
    }

    pub fn snapshot(&self, axes: &JsValue) -> Result<JsValue, JsValue> {
        let data = self
            .ledger
            .snapshot(crate::choice_orbit::trace_request(axes)?)
            .map_err(js_error)?;
        crate::utils::json_to_js_value(&serde_json::to_string(&data).map_err(js_error)?)
    }

    #[wasm_bindgen(js_name=fromSnapshot)]
    pub fn from_snapshot(
        data: &JsValue,
        axes: &JsValue,
        spec: &JsValue,
    ) -> Result<ChoiceLedger, JsValue> {
        let config = crate::choice_orbit::ledger_spec(spec)?;
        st_tensor::ChoiceLedger::from_snapshot(
            crate::choice_orbit::trace_request(data)?,
            &crate::choice_orbit::trace_request(axes)?,
            &config.write_mask,
        )
        .map(|ledger| Self { ledger })
        .map_err(js_error)
    }
}

/// Frozen RHS whose source graph and packed storage are both owned by Rust.
#[cfg(target_arch = "wasm32")]
#[wasm_bindgen]
pub struct AutogradPackedRhs {
    inner: st_tensor::AutogradPackedRhs,
}

#[cfg(target_arch = "wasm32")]
#[wasm_bindgen]
impl AutogradPackedRhs {
    #[wasm_bindgen(js_name = sourceId)]
    pub fn source_id(&self) -> String {
        self.inner.source_id().to_string()
    }

    pub fn rows(&self) -> usize {
        self.inner.shape().0
    }

    pub fn cols(&self) -> usize {
        self.inner.shape().1
    }

    #[wasm_bindgen(js_name = requiresGrad)]
    pub fn requires_grad(&self) -> bool {
        self.inner.requires_grad()
    }
}

#[cfg(target_arch = "wasm32")]
#[wasm_bindgen]
impl AutogradTensor {
    #[wasm_bindgen(constructor)]
    pub fn new(
        rows: Number,
        cols: Number,
        values: Vec<f32>,
        requires_grad: bool,
    ) -> Result<AutogradTensor, JsValue> {
        let rows = js_u32(rows.as_ref(), "autograd rows")? as usize;
        let cols = js_u32(cols.as_ref(), "autograd cols")? as usize;
        AutogradTransport::new(rows, cols, values, requires_grad)
            .map(|transport| Self { transport })
            .map_err(js_error)
    }

    #[wasm_bindgen(js_name = id)]
    pub fn id_string(&self) -> String {
        self.transport.inner.id().to_string()
    }

    #[wasm_bindgen(js_name = rows)]
    pub fn rows(&self) -> usize {
        self.transport.inner.shape().0
    }

    #[wasm_bindgen(js_name = cols)]
    pub fn cols(&self) -> usize {
        self.transport.inner.shape().1
    }

    #[wasm_bindgen(js_name = requiresGrad)]
    pub fn requires_grad(&self) -> bool {
        self.transport.inner.requires_grad()
    }

    #[wasm_bindgen(js_name = operationName)]
    pub fn operation_name(&self) -> String {
        self.transport.inner.operation_name().to_owned()
    }

    #[wasm_bindgen(js_name = values)]
    pub fn values(&self) -> Vec<f32> {
        self.transport.inner.value().data().to_vec()
    }

    #[wasm_bindgen(js_name = hasGradient)]
    pub fn has_gradient(&self) -> bool {
        self.transport.inner.grad().is_some()
    }

    #[wasm_bindgen(js_name = gradientValues)]
    pub fn gradient_values(&self) -> Result<Vec<f32>, JsValue> {
        self.transport
            .inner
            .grad()
            .map(|gradient| gradient.data().to_vec())
            .ok_or_else(|| js_error("autograd gradient is not available"))
    }

    pub fn detach(&self) -> Result<AutogradTensor, JsValue> {
        self.transport
            .inner
            .detach()
            .map(AutogradTransport::from_inner)
            .map(|transport| Self { transport })
            .map_err(js_error)
    }

    #[wasm_bindgen(js_name = zeroGrad)]
    pub fn zero_grad(&self) {
        self.transport.inner.zero_grad();
    }

    #[wasm_bindgen(js_name = zeroGradGraph)]
    pub fn zero_grad_graph(&self) {
        self.transport.inner.zero_grad_graph();
    }

    pub fn add(&self, rhs: &AutogradTensor) -> Result<AutogradTensor, JsValue> {
        self.transport
            .inner
            .add(&rhs.transport.inner)
            .map(AutogradTransport::from_inner)
            .map(|transport| Self { transport })
            .map_err(js_error)
    }

    pub fn sub(&self, rhs: &AutogradTensor) -> Result<AutogradTensor, JsValue> {
        self.transport
            .inner
            .sub(&rhs.transport.inner)
            .map(AutogradTransport::from_inner)
            .map(|transport| Self { transport })
            .map_err(js_error)
    }

    #[wasm_bindgen(js_name = addRow)]
    pub fn add_row(&self, bias: &AutogradTensor) -> Result<AutogradTensor, JsValue> {
        self.transport
            .inner
            .add_row(&bias.transport.inner)
            .map(AutogradTransport::from_inner)
            .map(|transport| Self { transport })
            .map_err(js_error)
    }

    #[wasm_bindgen(js_name = gatherRows)]
    pub fn gather_rows(&self, indices: JsValue) -> Result<AutogradTensor, JsValue> {
        let indices = js_row_indices(&indices)?;
        self.transport
            .inner
            .gather_rows(&indices)
            .map(AutogradTransport::from_inner)
            .map(|transport| Self { transport })
            .map_err(js_error)
    }

    #[wasm_bindgen(js_name = scatterAddRows)]
    pub fn scatter_add_rows(
        &self,
        indices: JsValue,
        output_rows: Number,
    ) -> Result<AutogradTensor, JsValue> {
        let indices = js_row_indices(&indices)?;
        let output_rows = js_u32(output_rows.as_ref(), "scatter output_rows")? as usize;
        self.transport
            .inner
            .scatter_add_rows(&indices, output_rows)
            .map(AutogradTransport::from_inner)
            .map(|transport| Self { transport })
            .map_err(js_error)
    }

    pub fn relu(&self) -> Result<AutogradTensor, JsValue> {
        self.transport
            .inner
            .relu()
            .map(AutogradTransport::from_inner)
            .map(|transport| Self { transport })
            .map_err(js_error)
    }

    pub fn gelu(&self) -> Result<AutogradTensor, JsValue> {
        self.transport
            .inner
            .gelu()
            .map(AutogradTransport::from_inner)
            .map(|transport| Self { transport })
            .map_err(js_error)
    }

    #[wasm_bindgen(js_name = rowSoftmax)]
    pub fn row_softmax(&self) -> Result<AutogradTensor, JsValue> {
        self.transport
            .inner
            .row_softmax()
            .map(AutogradTransport::from_inner)
            .map(|transport| Self { transport })
            .map_err(js_error)
    }

    /// Step a trainable probability leaf and return a fresh one.
    #[wasm_bindgen(js_name = choiceMirrorStep)]
    pub fn choice_mirror_step(
        &self,
        learning_rate: &JsValue,
        geometry: Option<String>,
    ) -> Result<AutogradTensor, JsValue> {
        let rate = learning_rate
            .as_f64()
            .ok_or_else(|| js_error("learning rate must be a number"))? as f32;
        let chart = st_tensor::ChoiceMirrorGeometry::parse(geometry.as_deref().unwrap_or("root"))
            .map_err(js_error)?;
        self.transport
            .inner
            .choice_mirror_step(rate, chart)
            .map(AutogradTransport::from_inner)
            .map(|transport| Self { transport })
            .map_err(js_error)
    }

    #[wasm_bindgen(js_name = rowEntmax15)]
    pub fn row_entmax15(&self) -> Result<AutogradTensor, JsValue> {
        self.transport
            .inner
            .row_entmax15()
            .map(AutogradTransport::from_inner)
            .map(|transport| Self { transport })
            .map_err(js_error)
    }

    /// Three rows of key weights; one row of six route weights in
    /// lexicographic order. Returns an address-to-address transfer matrix.
    #[wasm_bindgen(js_name = choiceRelay)]
    pub fn choice_relay(&self, routes: &AutogradTensor) -> Result<AutogradTensor, JsValue> {
        self.transport
            .inner
            .choice_relay(&routes.transport.inner)
            .map(AutogradTransport::from_inner)
            .map(|transport| Self { transport })
            .map_err(js_error)
    }

    #[wasm_bindgen(js_name = rowLogSoftmax)]
    pub fn row_log_softmax(&self) -> Result<AutogradTensor, JsValue> {
        self.transport
            .inner
            .row_log_softmax()
            .map(AutogradTransport::from_inner)
            .map(|transport| Self { transport })
            .map_err(js_error)
    }

    /// Affine row LayerNorm; omitted epsilon defaults to 1e-5.
    #[wasm_bindgen(js_name = layerNormAffine)]
    pub fn layer_norm_affine(
        &self,
        gamma: &AutogradTensor,
        beta: &AutogradTensor,
        epsilon: Option<f32>,
    ) -> Result<AutogradTensor, JsValue> {
        self.transport
            .inner
            .layer_norm_affine(
                &gamma.transport.inner,
                &beta.transport.inner,
                epsilon.unwrap_or(1e-5),
            )
            .map(AutogradTransport::from_inner)
            .map(|transport| Self { transport })
            .map_err(js_error)
    }

    /// Four rows in AB/left, AB/right, BA/left, BA/right order. No model call.
    #[wasm_bindgen(js_name = crossedRoleContrast)]
    pub fn crossed_role_contrast(
        &self,
        first_id: &JsValue,
        second_id: &JsValue,
    ) -> Result<JsValue, JsValue> {
        let ids = [
            js_u32(first_id, "first token ID")? as usize,
            js_u32(second_id, "second token ID")? as usize,
        ];
        self.transport
            .inner
            .value()
            .crossed_role_contrast(ids)
            .map_err(js_error)?
            .serialize(&serde_wasm_bindgen::Serializer::json_compatible())
            .map_err(js_error)
    }

    /// Differentiable interaction loss. Compose with full CE for vocabulary supervision.
    #[wasm_bindgen(js_name = crossedRoleLoss)]
    pub fn crossed_role_loss(
        &self,
        first_id: &JsValue,
        second_id: &JsValue,
    ) -> Result<AutogradTensor, JsValue> {
        let ids = [
            js_u32(first_id, "first token ID")? as usize,
            js_u32(second_id, "second token ID")? as usize,
        ];
        self.transport
            .inner
            .crossed_role_loss(ids)
            .map(AutogradTransport::from_inner)
            .map(|transport| Self { transport })
            .map_err(js_error)
    }

    /// Simultaneous candidate edits. Routes contain per-row or shared logits.
    #[wasm_bindgen(js_name = choicePatch)]
    pub fn choice_patch(
        &self,
        routes: &AutogradTensor,
        plan: &JsValue,
    ) -> Result<AutogradTensor, JsValue> {
        let plan = crate::choice_orbit::patch_plan(plan)?;
        self.transport
            .inner
            .choice_patch(&routes.transport.inner, &plan)
            .map(AutogradTransport::from_inner)
            .map(|transport| Self { transport })
            .map_err(js_error)
    }

    /// Mixture of joint laws with fixed marginals. Call on probability rows.
    #[wasm_bindgen(js_name = choiceWeave)]
    pub fn choice_weave(&self, plan: &JsValue) -> Result<AutogradTensor, JsValue> {
        crate::choice_orbit::weave_plan(plan)?
            .joint(&self.transport.inner)
            .map(AutogradTransport::from_inner)
            .map(|transport| Self { transport })
            .map_err(js_error)
    }

    /// One local trajectory. The plan carries only transitions and both weights.
    #[wasm_bindgen(js_name = choiceTransportLoss)]
    pub fn choice_transport_loss(&self, plan: &JsValue) -> Result<AutogradTensor, JsValue> {
        crate::choice_orbit::transport_plan(plan)?
            .autograd_loss(&self.transport.inner)
            .map(AutogradTransport::from_inner)
            .map(|transport| Self { transport })
            .map_err(js_error)
    }

    /// Integer-label logits loss. Optional arguments default to mean, -100 and zero smoothing.
    #[wasm_bindgen(js_name = crossEntropyWithLogits)]
    pub fn cross_entropy_with_logits(
        &self,
        labels: Vec<i32>,
        reduction: Option<String>,
        ignore_index: Option<Number>,
        label_smoothing: Option<f64>,
    ) -> Result<AutogradTensor, JsValue> {
        let ignore_index = ignore_index
            .map(|value| js_i32(value.as_ref(), "autograd ignore_index"))
            .transpose()?;
        self.transport
            .cross_entropy_with_logits(labels, reduction, ignore_index, label_smoothing)
            .map(|transport| Self { transport })
            .map_err(js_error)
    }

    pub fn hadamard(&self, rhs: &AutogradTensor) -> Result<AutogradTensor, JsValue> {
        self.transport
            .inner
            .hadamard(&rhs.transport.inner)
            .map(AutogradTransport::from_inner)
            .map(|transport| Self { transport })
            .map_err(js_error)
    }

    pub fn matmul(&self, rhs: &AutogradTensor) -> Result<AutogradTensor, JsValue> {
        self.transport
            .inner
            .matmul(&rhs.transport.inner)
            .map(AutogradTransport::from_inner)
            .map(|transport| Self { transport })
            .map_err(js_error)
    }

    #[wasm_bindgen(js_name = prepackRhs)]
    pub fn prepack_rhs(&self) -> Result<AutogradPackedRhs, JsValue> {
        self.transport
            .inner
            .prepack_rhs()
            .map(|inner| AutogradPackedRhs { inner })
            .map_err(js_error)
    }

    #[wasm_bindgen(js_name = matmulPrepacked)]
    pub fn matmul_prepacked(&self, rhs: &AutogradPackedRhs) -> Result<AutogradTensor, JsValue> {
        self.transport
            .inner
            .matmul_prepacked(&rhs.inner)
            .map(AutogradTransport::from_inner)
            .map(|transport| Self { transport })
            .map_err(js_error)
    }

    pub fn scale(&self, factor: f32) -> Result<AutogradTensor, JsValue> {
        self.transport
            .inner
            .scale(factor)
            .map(AutogradTransport::from_inner)
            .map(|transport| Self { transport })
            .map_err(js_error)
    }

    pub fn transpose(&self) -> Result<AutogradTensor, JsValue> {
        self.transport
            .inner
            .transpose()
            .map(AutogradTransport::from_inner)
            .map(|transport| Self { transport })
            .map_err(js_error)
    }

    pub fn sum(&self) -> Result<AutogradTensor, JsValue> {
        self.transport
            .inner
            .sum()
            .map(AutogradTransport::from_inner)
            .map(|transport| Self { transport })
            .map_err(js_error)
    }

    pub fn mean(&self) -> Result<AutogradTensor, JsValue> {
        self.transport
            .inner
            .mean()
            .map(AutogradTransport::from_inner)
            .map(|transport| Self { transport })
            .map_err(js_error)
    }

    pub fn dot(&self, rhs: &AutogradTensor) -> Result<AutogradTensor, JsValue> {
        self.transport
            .inner
            .dot(&rhs.transport.inner)
            .map(AutogradTransport::from_inner)
            .map(|transport| Self { transport })
            .map_err(js_error)
    }

    #[wasm_bindgen(js_name = meanSquaredError)]
    pub fn mean_squared_error(&self, target: &AutogradTensor) -> Result<AutogradTensor, JsValue> {
        self.transport
            .inner
            .mean_squared_error(&target.transport.inner)
            .map(AutogradTransport::from_inner)
            .map(|transport| Self { transport })
            .map_err(js_error)
    }

    pub fn item(&self) -> Result<f32, JsValue> {
        self.transport.inner.item_f32().map_err(js_error)
    }

    pub fn backward(&self) -> Result<JsValue, JsValue> {
        let report = self.transport.backward().map_err(js_error)?;
        to_json_compatible_js(&report.contract_payload())
    }

    #[wasm_bindgen(js_name = backwardWithGrad)]
    pub fn backward_with_grad(&self, values: Vec<f32>) -> Result<JsValue, JsValue> {
        let report = self
            .transport
            .backward_with_values(values)
            .map_err(js_error)?;
        to_json_compatible_js(&report.contract_payload())
    }

    #[wasm_bindgen(js_name = vectorJacobianProduct)]
    pub fn vector_jacobian_product(
        &self,
        input: &AutogradTensor,
        values: Vec<f32>,
    ) -> Result<Vec<f32>, JsValue> {
        self.transport
            .vector_jacobian_product(&input.transport, values)
            .map(|gradient| gradient.data().to_vec())
            .map_err(js_error)
    }

    #[wasm_bindgen(js_name = graphSummary)]
    pub fn graph_summary(&self) -> Result<JsValue, JsValue> {
        to_json_compatible_js(&self.transport.inner.graph_summary().contract_payload())
    }
}

/// Plain CPU SGD with fresh immutable parameter handles after every step.
#[cfg(target_arch = "wasm32")]
#[wasm_bindgen]
pub struct AutogradSgd {
    inner: RustAutogradSgd,
}

#[cfg(target_arch = "wasm32")]
#[wasm_bindgen]
impl AutogradSgd {
    #[wasm_bindgen(constructor)]
    pub fn new(learning_rate: f32) -> Result<AutogradSgd, JsValue> {
        RustAutogradSgd::new(Vec::new(), learning_rate)
            .map(|inner| Self { inner })
            .map_err(js_error)
    }

    #[wasm_bindgen(js_name = addParameter)]
    pub fn add_parameter(&mut self, parameter: &AutogradTensor) -> Result<usize, JsValue> {
        self.inner
            .add_parameter(&parameter.transport.inner)
            .map_err(js_error)
    }

    #[wasm_bindgen(js_name = parameterCount)]
    pub fn parameter_count(&self) -> usize {
        self.inner.parameters().len()
    }

    pub fn parameter(&self, index: Number) -> Result<AutogradTensor, JsValue> {
        let index = js_u32(index.as_ref(), "autograd SGD parameter index")?;
        self.inner
            .parameter(index as usize)
            .map(AutogradTransport::from_inner)
            .map(|transport| AutogradTensor { transport })
            .map_err(js_error)
    }

    #[wasm_bindgen(js_name = learningRate)]
    pub fn learning_rate(&self) -> f32 {
        self.inner.learning_rate()
    }

    #[wasm_bindgen(js_name = setLearningRate)]
    pub fn set_learning_rate(&mut self, learning_rate: f32) -> Result<(), JsValue> {
        self.inner
            .set_learning_rate(learning_rate)
            .map_err(js_error)
    }

    #[wasm_bindgen(js_name = zeroGrad)]
    pub fn zero_grad(&self) {
        self.inner.zero_grad();
    }

    pub fn step(&mut self) -> Result<(), JsValue> {
        self.inner.step().map_err(js_error)
    }

    /// Step once and return fresh parameter handles in registration order.
    #[wasm_bindgen(js_name = stepAndParameters)]
    pub fn step_and_parameters(&mut self) -> Result<Vec<AutogradTensor>, JsValue> {
        let next = self.inner.step_and_parameters().map_err(js_error)?;
        Ok(next
            .into_iter()
            .map(AutogradTransport::from_inner)
            .map(|transport| AutogradTensor { transport })
            .collect())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn classification_transport_uses_core_defaults_and_validation() {
        let input = AutogradTransport::new(3, 2, vec![0.0; 6], true).unwrap();
        let output = input
            .cross_entropy_with_logits(vec![0, -100, 1], None, None, Some(0.2))
            .unwrap();
        output.backward().unwrap();
        let expected = [-0.2, 0.2, 0.0, 0.0, 0.2, -0.2];
        for (&actual, expected) in input.inner.grad().unwrap().data().iter().zip(expected) {
            assert!((actual - expected).abs() < 1e-7);
        }
        assert!(input
            .cross_entropy_with_logits(vec![0, 0, 0], Some("avg".into()), None, None)
            .is_err());
        assert!(input
            .cross_entropy_with_logits(vec![0, 0, 0], None, None, Some(f64::NAN))
            .is_err());
        assert!(input
            .cross_entropy_with_logits(vec![-100; 3], None, None, None)
            .is_err());
    }

    #[test]
    fn wasm_transport_delegates_branching_gradients_to_rust() {
        let x = AutogradTransport::new(1, 3, vec![1.0, 2.0, -1.0], true).unwrap();
        let squared = x.inner.hadamard(&x.inner).unwrap();
        let linear = x.inner.scale(3.0).unwrap();
        let loss = AutogradTransport::from_inner(squared.add(&linear).unwrap().sum().unwrap());

        let receipt = loss.backward().unwrap().contract_payload();

        assert_eq!(x.inner.grad().unwrap().data(), &[5.0, 7.0, 1.0]);
        assert_eq!(receipt["contract_version"], AUTOGRAD_CONTRACT_VERSION);
        assert_eq!(receipt["semantic_owner"], AUTOGRAD_SEMANTIC_OWNER);
        assert_eq!(receipt["leaf_gradient_count"], 1);
    }

    #[test]
    fn wasm_transport_requires_explicit_seed_for_vector_vjp() {
        let x = AutogradTransport::new(1, 2, vec![2.0, 3.0], true).unwrap();
        let y = AutogradTransport::from_inner(x.inner.scale(4.0).unwrap());

        let error = y.backward().unwrap_err();
        assert!(error.contains("explicit output gradient"));

        y.backward_with_values(vec![0.5, -1.0]).unwrap();
        assert_eq!(x.inner.grad().unwrap().data(), &[2.0, -4.0]);
    }

    #[test]
    fn wasm_transport_vjp_is_side_effect_free_and_disconnect_safe() {
        let x = AutogradTransport::new(1, 2, vec![2.0, -3.0], true).unwrap();
        let output = AutogradTransport::from_inner(x.inner.hadamard(&x.inner).unwrap());
        let disconnected = AutogradTransport::new(1, 2, vec![4.0, 5.0], true).unwrap();

        let gradient = output.vector_jacobian_product(&x, vec![0.5, -2.0]).unwrap();
        let disconnected_gradient = output
            .vector_jacobian_product(&disconnected, vec![1.0, 1.0])
            .unwrap();

        assert_eq!(gradient.data(), &[2.0, 12.0]);
        assert_eq!(disconnected_gradient.data(), &[0.0, 0.0]);
        assert!(x.inner.grad().is_none());
    }

    #[test]
    fn wasm_metadata_identifies_the_single_semantic_owner() {
        let x = AutogradTransport::new(1, 1, vec![2.0], true).unwrap();
        let summary = x.inner.graph_summary().contract_payload();

        assert_eq!(autograd_contract_version(), "spiraltorch.autograd.v1");
        assert_eq!(autograd_semantic_owner(), "st-tensor");
        assert_eq!(summary["contract_version"], AUTOGRAD_CONTRACT_VERSION);
        assert_eq!(summary["semantic_owner"], AUTOGRAD_SEMANTIC_OWNER);
    }

    #[test]
    fn wasm_transport_nonlinear_graph_uses_rust_vjp_and_bias_sum() {
        let x = AutogradTransport::new(2, 3, vec![0.0; 6], true).unwrap();
        let bias = AutogradTransport::new(1, 3, vec![0.0; 3], true).unwrap();
        let output = AutogradTransport::from_inner(
            x.inner
                .add_row(&bias.inner)
                .unwrap()
                .gelu()
                .unwrap()
                .row_softmax()
                .unwrap(),
        );
        let seed = vec![1.0, 0.0, 0.0, 1.0, 0.0, 0.0];
        let vjp = output.vector_jacobian_product(&x, seed.clone()).unwrap();
        assert!(x.inner.grad().is_none());
        output.backward_with_values(seed).unwrap();
        assert_eq!(x.inner.grad().unwrap(), vjp);
        assert!((bias.inner.grad().unwrap().data()[0] - 2.0 / 9.0).abs() < 1e-6);
    }
}
