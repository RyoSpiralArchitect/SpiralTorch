// SPDX-License-Identifier: AGPL-3.0-or-later
use crate::utils::{js_error, js_u32};
use js_sys::{Float32Array, Reflect};
use st_nn::query_mixture::{
    bounded_spec, CausalRead, CausalReadGradients, MetricPairPlan, ProjectedRouter, RouterGradients,
};
use wasm_bindgen::prelude::*;

// Validate intrinsic slots and pin all aliased views before the first Vec
// allocation. Growing wasm memory detaches *all* old views at once.
#[wasm_bindgen(inline_js = r#"
const proto = Object.getPrototypeOf(Float32Array.prototype);
const getter = (p, k) => Function.prototype.call.bind(Object.getOwnPropertyDescriptor(p, k).get);
const brand = getter(proto, Symbol.toStringTag), length = getter(proto, 'length');
const offset = getter(proto, 'byteOffset'), buffer = getter(proto, 'buffer');
const wasmBuffer = getter(WebAssembly.Memory.prototype, 'buffer');
const ordinary = getter(ArrayBuffer.prototype, 'byteLength');
const resizable = Object.getOwnPropertyDescriptor(ArrayBuffer.prototype, 'resizable')
    && getter(ArrayBuffer.prototype, 'resizable');
const Floats = Float32Array, copy = Function.prototype.call.bind(Floats.prototype.set);
const Doubles = Float64Array;
export function queryRouterPivot(view, n) {
    if (brand(view) !== 'Float64Array') throw new TypeError('expected a Float64Array pivot');
    if (length(view) !== n) throw new RangeError('pivot length differs from gate feature count');
    ordinary(buffer(view));
    // Snapshot before allocating in WASM, including views onto its own memory.
    const snapshot = new Doubles(n);
    copy(snapshot, view);
    return snapshot;
}
export function queryRouterAxes(shape, rank) {
    if (!Array.isArray(shape) && brand(shape) !== 'Uint32Array')
        throw new TypeError('expected Array or Uint32Array shape');
    if ((Array.isArray(shape) ? shape.length : length(shape)) !== rank)
        throw new RangeError('wrong number of router shape axes');
}
export function queryRouterFloats(view, n, memory) {
    if (brand(view) !== 'Float32Array') throw new TypeError('expected a Float32Array');
    if (length(view) !== n) throw new RangeError('float32 array length differs from shape');
    const backing = buffer(view);
    ordinary(backing);
    if (backing === wasmBuffer(memory) || (resizable && resizable(backing))) {
        const snapshot = new Floats(n);
        copy(snapshot, view);
        return snapshot;
    }
    return new Floats(backing, offset(view), n);
}
export function queryRouterBoundedFloats(view, max, memory) {
    const n = length(view);
    if (!n || n > max) throw new RangeError('invalid router suffix length');
    return queryRouterFloats(view, n, memory);
}
"#)]
extern "C" {
    #[wasm_bindgen(catch, js_name = queryRouterPivot)]
    pub(crate) fn pivot_values(value: &JsValue, n: usize) -> Result<js_sys::Float64Array, JsValue>;
    #[wasm_bindgen(catch, js_name = queryRouterAxes)]
    fn check_axes(value: &JsValue, rank: usize) -> Result<(), JsValue>;
    #[wasm_bindgen(catch, js_name = queryRouterFloats)]
    pub(crate) fn stable(
        value: &JsValue,
        n: usize,
        memory: &JsValue,
    ) -> Result<Float32Array, JsValue>;
    #[wasm_bindgen(catch, js_name = queryRouterBoundedFloats)]
    pub(crate) fn stable_bounded(
        value: &JsValue,
        max: usize,
        memory: &JsValue,
    ) -> Result<Float32Array, JsValue>;
}

fn stable_table(
    value: &JsValue,
    width: usize,
    memory: &JsValue,
) -> Result<Option<Float32Array>, JsValue> {
    if value.is_null() || value.is_undefined() {
        Ok(None)
    } else {
        stable(value, width, memory).map(Some)
    }
}

/// Mix flat [B,H,Q,S,K] scores with [B,Q,H*K] logits plus an optional [H,K] table.
#[wasm_bindgen]
pub struct ProjectedQueryMixture {
    pub(crate) inner: ProjectedRouter,
}

#[wasm_bindgen]
pub struct ProjectedQueryGradients {
    pub(crate) inner: RouterGradients,
}

#[wasm_bindgen]
pub struct ProjectedQueryAttention {
    inner: CausalRead,
}

#[wasm_bindgen]
pub struct ProjectedQueryAttentionGradients {
    inner: CausalReadGradients,
}

impl ProjectedQueryMixture {
    /// Preserve the three-argument Rust API; JavaScript has an optional fourth argument.
    pub fn new(shape: JsValue, components: JsValue, projection: JsValue) -> Result<Self, JsValue> {
        Self::with_shared_logits(shape, components, projection, JsValue::UNDEFINED)
    }
}

fn axes<const N: usize>(shape: &JsValue) -> Result<[usize; N], JsValue> {
    check_axes(shape, N)?;
    let mut result = [0; N];
    for (i, axis) in result.iter_mut().enumerate() {
        *axis = js_u32(&Reflect::get_u32(shape, i as u32)?, "shape axis")? as usize;
    }
    Ok(result)
}

#[wasm_bindgen]
impl ProjectedQueryMixture {
    #[wasm_bindgen(constructor)]
    pub fn with_shared_logits(
        #[wasm_bindgen(
            unchecked_param_type = "readonly [number, number, number, number, number] | Uint32Array"
        )]
        shape: JsValue,
        #[wasm_bindgen(unchecked_param_type = "Float32Array")] components: JsValue,
        #[wasm_bindgen(unchecked_param_type = "Float32Array")] projection: JsValue,
        #[wasm_bindgen(unchecked_optional_param_type = "Float32Array | null")]
        shared_logits: JsValue,
    ) -> Result<Self, JsValue> {
        let spec = bounded_spec(axes(&shape)?).map_err(js_error)?;
        let memory = wasm_bindgen::memory();
        let components = stable(&components, spec.len(), &memory)?;
        let projection = stable(&projection, spec.router_len(), &memory)?;
        let table = stable_table(&shared_logits, spec.projection_shape()[2], &memory)?;
        Ok(Self {
            inner: ProjectedRouter::new(
                spec,
                &components.to_vec(),
                projection.to_vec(),
                table.map(|t| t.to_vec()),
            )
            .map_err(js_error)?,
        })
    }

    /// [B,H,T,D] dimensions; share [B,T,D] coordinates between both metrics.
    pub fn from_metric_pair(
        #[wasm_bindgen(
            unchecked_param_type = "readonly [number, number, number, number] | Uint32Array"
        )]
        shape: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "Float32Array")] coordinates: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "Float32Array")] raw_gain: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "number")] curvature: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "Float32Array")] projection: &JsValue,
        #[wasm_bindgen(unchecked_optional_param_type = "Float32Array | null")]
        shared_logits: &JsValue,
    ) -> Result<Self, JsValue> {
        let dims = axes(shape)?;
        let curvature = curvature
            .as_f64()
            .ok_or_else(|| js_error("expected numeric curvature"))?;
        let plan = MetricPairPlan::new(dims, curvature as f32).map_err(js_error)?;
        let memory = wasm_bindgen::memory();
        let coordinates = stable(coordinates, plan.coordinates_len(), &memory)?;
        let gains = stable(raw_gain, dims[1], &memory)?;
        let projection = stable(projection, plan.spec().router_len(), &memory)?;
        let table = stable_table(shared_logits, plan.spec().projection_shape()[2], &memory)?;
        Ok(Self {
            inner: plan
                .project(
                    &coordinates.to_vec(),
                    &gains.to_vec(),
                    projection.to_vec(),
                    table.map(|t| t.to_vec()),
                )
                .map_err(js_error)?,
        })
    }

    #[wasm_bindgen(getter, unchecked_return_type = "'rust_f32_cpu'")]
    pub fn execution_backend(&self) -> String {
        "rust_f32_cpu".into()
    }

    #[wasm_bindgen(getter)]
    pub fn shape(&self) -> Vec<u32> {
        self.inner
            .mixture()
            .spec()
            .shape()
            .map(|n| n as u32)
            .to_vec()
    }

    #[wasm_bindgen(getter)]
    pub fn projection_shape(&self) -> Vec<u32> {
        self.inner
            .mixture()
            .spec()
            .projection_shape()
            .map(|n| n as u32)
            .to_vec()
    }

    #[wasm_bindgen(getter)]
    pub fn output(&self) -> Vec<f32> {
        self.inner.mixture().output().to_vec()
    }

    #[wasm_bindgen(getter)]
    pub fn weights(&self) -> Vec<f32> {
        self.inner.mixture().weights().to_vec()
    }

    pub fn backward(
        &self,
        #[wasm_bindgen(unchecked_param_type = "Float32Array")] seed: JsValue,
    ) -> Result<ProjectedQueryGradients, JsValue> {
        let seed = stable(
            &seed,
            self.inner.mixture().spec().output_len(),
            &wasm_bindgen::memory(),
        )?
        .to_vec();
        Ok(ProjectedQueryGradients {
            inner: self.inner.backward(&seed).map_err(js_error)?,
        })
    }

    /// Read Q/K/V with the mixture as a causal attention pair bias.
    pub fn causal_attention(
        &self,
        #[wasm_bindgen(unchecked_param_type = "Float32Array")] query: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "Float32Array")] key: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "Float32Array")] value: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "number")] head_dim: &JsValue,
        #[wasm_bindgen(unchecked_optional_param_type = "number | null")] query_offset: &JsValue,
        #[wasm_bindgen(unchecked_optional_param_type = "number | null")] key_lag: &JsValue,
    ) -> Result<ProjectedQueryAttention, JsValue> {
        let optional = |v: &JsValue, name| {
            if v.is_null() || v.is_undefined() {
                Ok(0)
            } else {
                js_u32(v, name)
            }
        };
        let plan = self
            .inner
            .causal_plan(
                js_u32(head_dim, "head_dim")? as usize,
                optional(query_offset, "query_offset")? as usize,
                optional(key_lag, "key_lag")? as usize,
            )
            .map_err(js_error)?;
        let memory = wasm_bindgen::memory();
        let q = stable(query, plan.query_len(), &memory)?;
        let k = stable(key, plan.key_value_len(), &memory)?;
        let v = stable(value, plan.key_value_len(), &memory)?;
        Ok(ProjectedQueryAttention {
            inner: plan
                .forward(q.to_vec(), k.to_vec(), v.to_vec())
                .map_err(js_error)?,
        })
    }
}

#[wasm_bindgen]
impl ProjectedQueryAttention {
    #[wasm_bindgen(getter)]
    pub fn output(&self) -> Vec<f32> {
        self.inner.output().to_vec()
    }

    /// Direct Q/K/V and router derivatives treating routing features as independent.
    pub fn backward(
        &self,
        #[wasm_bindgen(unchecked_param_type = "Float32Array")] seed: &JsValue,
    ) -> Result<ProjectedQueryAttentionGradients, JsValue> {
        let seed = stable(seed, self.inner.output().len(), &wasm_bindgen::memory())?.to_vec();
        Ok(ProjectedQueryAttentionGradients {
            inner: self.inner.backward(&seed).map_err(js_error)?,
        })
    }

    /// Seed the read output [B,H,Q,D]; no gradients for the frozen Q/K/V.
    pub fn backward_router(
        &self,
        #[wasm_bindgen(unchecked_param_type = "Float32Array")] seed: &JsValue,
    ) -> Result<ProjectedQueryGradients, JsValue> {
        let seed = stable(seed, self.inner.output().len(), &wasm_bindgen::memory())?.to_vec();
        Ok(ProjectedQueryGradients {
            inner: self.inner.backward_router(&seed).map_err(js_error)?,
        })
    }
}

#[wasm_bindgen]
impl ProjectedQueryAttentionGradients {
    #[wasm_bindgen(getter)]
    pub fn query(&self) -> Vec<f32> {
        self.inner.query.clone()
    }

    #[wasm_bindgen(getter)]
    pub fn key(&self) -> Vec<f32> {
        self.inner.key.clone()
    }

    #[wasm_bindgen(getter)]
    pub fn value(&self) -> Vec<f32> {
        self.inner.value.clone()
    }

    /// Consumes this result. Copy any needed Q/K/V gradients first.
    #[wasm_bindgen(js_name = intoRouter)]
    pub fn into_router(self) -> ProjectedQueryGradients {
        ProjectedQueryGradients {
            inner: self.inner.router,
        }
    }
}

#[wasm_bindgen]
pub struct MetricPairParameters {
    inner: st_nn::query_mixture::MetricPairParameters,
}

#[wasm_bindgen]
impl MetricPairParameters {
    #[wasm_bindgen(getter)]
    pub fn coordinates(&self) -> Vec<f32> {
        self.inner.coordinates.clone()
    }

    #[wasm_bindgen(getter)]
    pub fn raw_gain(&self) -> Vec<f32> {
        self.inner.raw_gain.clone()
    }

    #[wasm_bindgen(getter)]
    pub fn curvature(&self) -> f32 {
        self.inner.curvature
    }
}

#[wasm_bindgen]
pub struct MetricPairGradients {
    inner: st_nn::query_mixture::MetricPairGradients,
}

#[wasm_bindgen]
impl MetricPairGradients {
    #[wasm_bindgen(getter)]
    pub fn coordinates(&self) -> Vec<f32> {
        self.inner.coordinates().to_vec()
    }

    #[wasm_bindgen(getter)]
    pub fn raw_gain(&self) -> Vec<f32> {
        self.inner.raw_gain().to_vec()
    }

    #[wasm_bindgen(getter)]
    pub fn curvature(&self) -> f32 {
        self.inner.curvature()
    }

    /// Validate a new metric without modifying the saved inputs or KV history.
    pub fn sgd(
        &self,
        #[wasm_bindgen(unchecked_param_type = "number")] coordinate_rate: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "number")] gain_rate: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "number")] curvature_rate: &JsValue,
    ) -> Result<MetricPairParameters, JsValue> {
        let rate = |v: &JsValue| {
            v.as_f64()
                .ok_or_else(|| js_error("expected a numeric learning rate"))
        };
        let inner = self
            .inner
            .sgd(
                rate(coordinate_rate)?,
                rate(gain_rate)?,
                rate(curvature_rate)?,
            )
            .map_err(js_error)?;
        Ok(MetricPairParameters { inner })
    }
}

#[wasm_bindgen]
impl ProjectedQueryGradients {
    /// Differentiate the inputs of from_metric_pair; reject raw score tapes.
    pub fn metric_gradients(&self) -> Result<MetricPairGradients, JsValue> {
        let inner = self.inner.metric_gradients().map_err(js_error)?;
        Ok(MetricPairGradients { inner })
    }

    #[wasm_bindgen(getter)]
    pub fn components(&self) -> Vec<f32> {
        self.inner.components().to_vec()
    }

    #[wasm_bindgen(getter)]
    pub fn projection(&self) -> Vec<f32> {
        self.inner.projection().to_vec()
    }

    /// Reduce over batches and queries for a shared [H,K] offset (zero if omitted).
    pub fn sum_for_shared_logits(&self) -> Result<Vec<f32>, JsValue> {
        self.inner.sum_for_shared_logits().map_err(js_error)
    }

    /// Propose an SGD table from the saved logits without changing the tape.
    pub fn sgd_shared_logits(
        &self,
        #[wasm_bindgen(unchecked_param_type = "number")] learning_rate: &JsValue,
    ) -> Result<Vec<f32>, JsValue> {
        let rate = learning_rate
            .as_f64()
            .ok_or_else(|| js_error("expected a numeric learning rate"))?;
        self.inner.sgd_shared_logits(rate).map_err(js_error)
    }
}
