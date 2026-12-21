//! One immutable attention-output LoRA adapter. Frozen GPT-2 arithmetic, loss
//! preparation and decoder pullback are shared with native geometry learning.
use super::*;
use crate::layers::lora_linear::{low_rank_forward, low_rank_parameter_vjp};
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use sha2::{Digest, Sha256};
use st_tensor::Tile;

const MAX_LORA_JSON_BYTES: usize = 16 * 1024 * 1024;

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct LoraRecord {
    schema: String,
    base_model_identity: String,
    layer: usize,
    width: usize,
    rank: usize,
    alpha: f32,
    a: Vec<f32>,
    b: Vec<f32>,
}

#[derive(Clone, Debug)]
pub(super) struct NativeLoraAdapter {
    record: LoraRecord,
    id: String,
    a: PackedB,
    backward_a: TransposeCache,
    b: PackedB,
    b_transpose: PackedB,
    zero_delta: bool,
}

impl NativeLoraAdapter {
    pub(super) fn factor_values(&self) -> [(&'static str, &[f32]); 2] {
        [("a", &self.record.a), ("b", &self.record.b)]
    }

    pub(super) fn parameter_count(&self) -> usize {
        self.record.a.len() + self.record.b.len()
    }

    pub(super) fn admit_ray<'g>(
        &self,
        grads: &'g std::collections::BTreeMap<String, Vec<f32>>,
    ) -> CausalLmResult<[&'g [f32]; 2]> {
        let a = grads.get("a").ok_or("missing LoRA A gradient")?;
        let b = grads.get("b").ok_or("missing LoRA B gradient")?;
        if grads.len() != 2
            || a.len() != self.record.a.len()
            || b.len() != self.record.b.len()
            || a.iter().chain(b).any(|x| !x.is_finite())
        {
            return Err("invalid LoRA gradient shape or values".into());
        }
        Ok([a, b])
    }

    pub(super) fn project_ray(
        &self,
        model: &NativeCausalLm,
        gradients: [&[f32]; 2],
        ray: &crate::geometry_artifact::ParameterRay,
        motion: &mut crate::geometry_artifact::RayMotion,
    ) -> CausalLmResult<Self> {
        let mut r = self.record.clone();
        for (weights, g) in [&mut r.a, &mut r.b].into_iter().zip(gradients) {
            for (at, &x) in weights.iter_mut().zip(g) {
                ray.apply(at, f64::from(x), motion)?;
            }
        }
        Self::create(r, model)
    }

    pub(super) fn same_training_layout(&self, other: &Self) -> bool {
        let (a, b) = (&self.record, &other.record);
        a.layer == b.layer
            && a.width == b.width
            && a.rank == b.rank
            && a.alpha.to_bits() == b.alpha.to_bits()
    }

    fn create(record: LoraRecord, model: &NativeCausalLm) -> CausalLmResult<Self> {
        if record.schema != "spiraltorch.native_lora.attention_output.v1"
            || record.base_model_identity != model.base_id
            || record.layer >= model.config.layers
            || record.width != model.config.width
            || record.rank == 0
            || record.rank > record.width
            || !record.alpha.is_finite()
            || record.alpha <= 0.
        {
            return Err("invalid native LoRA configuration or base identity".into());
        }
        let count = product(
            &[2, record.width, record.rank],
            model.limits.max_parameter_elements,
            "LoRA parameters",
        )? / 2;
        if record.a.len() != count
            || record.b.len() != count
            || record.a.iter().chain(&record.b).any(|v| !v.is_finite())
        {
            return Err("invalid native LoRA tensor shape or nonfinite value".into());
        }
        let bytes = serde_json::to_vec(&record)?;
        if bytes.len() > MAX_LORA_JSON_BYTES {
            return Err("native LoRA artifact exceeds byte budget".into());
        }
        let mut hash = Sha256::new();
        hash.update(b"spiraltorch.native_lora.v1\0");
        hash.update(&bytes);
        let a = Tensor::from_vec(record.width, record.rank, record.a.clone())?;
        let b = Tensor::from_vec(record.rank, record.width, record.b.clone())?;
        Ok(Self {
            id: format!("sha256:{:x}", hash.finalize()),
            a: PackedB::from_tensor(&a, Tile::col_major())?,
            backward_a: Default::default(),
            b: PackedB::from_tensor(&b, Tile::col_major())?,
            b_transpose: PackedB::from_tensor_transpose(&b, Tile::col_major())?,
            zero_delta: record.b.iter().all(|&v| v == 0.),
            record,
        })
    }

    pub(super) fn layer(&self) -> usize {
        self.record.layer
    }

    pub(super) fn path(&self) -> String {
        format!("transformer.h.{}.attn.c_proj", self.record.layer)
    }

    /// The frozen adapter still contributes to the input adjoint below its output.
    pub(super) fn add_input_vjp(&self, upstream: &Tensor, base: Tensor) -> CausalLmResult<Tensor> {
        if self.zero_delta {
            return Ok(base);
        }
        let hidden = upstream
            .matmul_prepacked_with_backend(&self.b_transpose, MatmulBackend::CpuSimd)?
            .scale_with_backend(
                self.record.alpha / self.record.rank as f32,
                TensorUtilBackend::Cpu,
            )?;
        let extra = learning::frozen_pullback(
            &self.a,
            &self.backward_a,
            &hidden,
            CausalLmHeadPrecision::F32,
        )?;
        Ok(base.add_with_backend(&extra, TensorUtilBackend::Cpu)?)
    }

    pub(super) fn vjp_parameters(
        &self,
        input: &Tensor,
        upstream: &Tensor,
    ) -> CausalLmResult<(Tensor, Tensor)> {
        Ok(low_rank_parameter_vjp(
            input,
            upstream,
            &self.a,
            &self.b_transpose,
            self.record.alpha / self.record.rank as f32,
            MatmulBackend::CpuSimd,
            MatmulBackend::CpuSimd,
            |_| TensorUtilBackend::Cpu,
        )?)
    }
}

/// Sealed language-loss gradients for exactly one immutable adapter snapshot.
#[derive(Debug)]
pub struct NativeCausalLmLoraGradients {
    base_id: String,
    adapter_id: String,
    readout_accumulator: CausalLmReadoutAccumulator,
    loss: f32,
    target_tokens: usize,
    shape: [usize; 2],
    a: Vec<f32>,
    b: Vec<f32>,
}

impl NativeCausalLmLoraGradients {
    pub fn loss(&self) -> f32 {
        self.loss
    }
    pub fn target_tokens(&self) -> usize {
        self.target_tokens
    }
    pub fn window_shape(&self) -> [usize; 2] {
        self.shape
    }
    pub fn base_model_identity(&self) -> &str {
        &self.base_id
    }
    pub fn lora_artifact_id(&self) -> &str {
        &self.adapter_id
    }
    pub fn a(&self) -> &[f32] {
        &self.a
    }
    pub fn b(&self) -> &[f32] {
        &self.b
    }
}

impl NativeCausalLm {
    pub const MAX_LORA_ARTIFACT_BYTES: usize = MAX_LORA_JSON_BYTES;

    /// Promote the current attention-output LoRA to immutable base state. Keep
    /// its original two matmuls and scaled addition, including their f32 rounding.
    /// Replaying the pinned LoRA on the same parent base derives the same identity.
    pub fn freeze_lora(&self) -> CausalLmResult<Self> {
        let adapter = self
            .lora
            .as_ref()
            .ok_or("freezing requires an active native LoRA")?;
        let mut hash = Sha256::new();
        hash.update(b"spiraltorch.native_causal_lm.frozen_lora.v1\0");
        hash.update(self.base_id.as_bytes());
        hash.update(adapter.id.as_bytes());
        let mut model = self.clone();
        model.base_id = format!("sha256:{:x}", hash.finalize());
        model.frozen_lora = model.lora.take();
        if let Some(geometry) = self.geometry_artifact() {
            // Only rebind an already-admitted artifact on this exact source.
            let mut record = geometry.record().clone();
            record.base_model_identity.clone_from(&model.base_id);
            model = model.with_geometry(GeometryAdapterArtifact::create(record)?)?;
        }
        Ok(model)
    }

    pub fn frozen_lora_artifact_id(&self) -> Option<&str> {
        self.frozen_lora.as_ref().map(|a| a.id.as_str())
    }

    /// Export the original adapter bound to its parent base, not a trainable
    /// adapter on the derived base. Its typed ID is frozen_lora_artifact_id().
    pub fn frozen_lora_to_json(&self) -> CausalLmResult<String> {
        let adapter = self
            .frozen_lora
            .as_ref()
            .ok_or("native LM has no frozen LoRA")?;
        Ok(serde_json::to_string(&adapter.record)?)
    }

    pub(super) fn output_lora_at(&self, layer: usize) -> Option<&NativeLoraAdapter> {
        self.lora
            .as_deref()
            .or(self.frozen_lora.as_deref())
            .filter(|a| a.layer() == layer)
    }
    /// Initialize one attention output adapter. A is deterministic and B is zero.
    /// An attached geometry must be the same layer's single attention output site.
    pub fn with_lora(&self, layer: usize, rank: usize, alpha: f32) -> CausalLmResult<Self> {
        if self.lora.is_some() || self.frozen_lora.is_some() {
            return Err(
                "native LoRA initialization requires a model without an existing LoRA adapter"
                    .into(),
            );
        }
        if layer >= self.config.layers
            || rank == 0
            || rank > self.config.width
            || !alpha.is_finite()
            || alpha <= 0.
        {
            return Err("invalid native LoRA layer, rank or alpha".into());
        }
        let count = product(
            &[2, self.config.width, rank],
            self.limits.max_parameter_elements,
            "LoRA parameters",
        )? / 2;
        if count > MAX_LORA_JSON_BYTES / 32 {
            return Err("native LoRA initialization exceeds artifact budget".into());
        }
        // A fixed seeded stream is reproducible without restricting A to a
        // rank-two row/column pattern. B remains zero for exact base behavior.
        let mut rng = ChaCha8Rng::seed_from_u64(0x5354_4c4f_5241_0001);
        let record = LoraRecord {
            schema: "spiraltorch.native_lora.attention_output.v1".into(),
            base_model_identity: self.base_id.clone(),
            layer,
            width: self.config.width,
            rank,
            alpha,
            a: (0..count)
                .map(|_| rng.gen_range(-0.01f32..0.01f32))
                .collect(),
            b: vec![0.; count],
        };
        let mut next = self.clone();
        next.lora = Some(Arc::new(NativeLoraAdapter::create(record, self)?));
        next.validate_adaptation_placement()?;
        Ok(next)
    }

    pub fn lora_artifact_id(&self) -> Option<&str> {
        self.lora.as_ref().map(|adapter| adapter.id.as_str())
    }

    /// Adapter-only JSON; base tensors, token cursor, learning-rate schedule
    /// and readout arithmetic policy are not embedded. Reconstruct the same
    /// policy, windows and schedule for exact continuation. Stateless SGD has
    /// no hidden optimizer moments.
    pub fn lora_to_json(&self) -> CausalLmResult<String> {
        Ok(serde_json::to_string(
            &self
                .lora
                .as_ref()
                .ok_or("native LM has no LoRA adapter")?
                .record,
        )?)
    }

    /// Restore or replace an adapter, checking the frozen checkpoint identity.
    pub fn with_lora_json(&self, json: &str) -> CausalLmResult<Self> {
        if self.frozen_lora.is_some() {
            return Err("a frozen-LoRA base does not admit a second LoRA".into());
        }
        if json.len() > MAX_LORA_JSON_BYTES {
            return Err("native LoRA artifact exceeds byte budget".into());
        }
        let record = serde_json::from_str(json)?;
        let mut next = self.clone();
        next.lora = Some(Arc::new(NativeLoraAdapter::create(record, self)?));
        next.validate_adaptation_placement()?;
        Ok(next)
    }

    /// Attach only the expected canonical adapter to this frozen base.
    pub fn with_lora_json_pinned(&self, json: &str, expected_id: &str) -> CausalLmResult<Self> {
        if !crate::geometry_artifact::is_sha256_id(expected_id) {
            return Err("invalid native LoRA artifact pin".into());
        }
        let model = self.with_lora_json(json)?;
        if model.lora_artifact_id() != Some(expected_id) {
            return Err("native LoRA artifact pin mismatch".into());
        }
        Ok(model)
    }

    pub(super) fn project_attention_output(
        &self,
        index: usize,
        input: &Tensor,
    ) -> CausalLmResult<Tensor> {
        let output = self.blocks[index].output.forward(input)?;
        self.add_attention_lora(index, input, output)
    }

    /// Apply just the linear map. A value contrast is a displacement, not a
    /// second decoder activation; adding and subtracting a large bias loses it.
    pub(super) fn project_attention_displacement(
        &self,
        index: usize,
        input: &Tensor,
    ) -> CausalLmResult<Tensor> {
        let output = input.matmul_prepacked_with_backend(
            &self.blocks[index].output.weight,
            MatmulBackend::CpuSimd,
        )?;
        self.add_attention_lora(index, input, output)
    }

    fn add_attention_lora(
        &self,
        index: usize,
        input: &Tensor,
        mut output: Tensor,
    ) -> CausalLmResult<Tensor> {
        if let Some(adapter) = self.output_lora_at(index).filter(|a| !a.zero_delta) {
            let delta = low_rank_forward(input, &adapter.a, &adapter.b, MatmulBackend::CpuSimd)?;
            output.add_scaled_with_backend(
                &delta,
                adapter.record.alpha / adapter.record.rank as f32,
                TensorUtilBackend::Cpu,
            )?;
        }
        Ok(output)
    }

    /// Bound checkpoints before clients copy token IDs.
    pub fn lora_gradient_input_count(&self, shape: [usize; 2]) -> CausalLmResult<usize> {
        self.lora_labeled_input_count(shape, false)
    }

    pub fn lora_labeled_input_count(
        &self,
        shape: [usize; 2],
        has_labels: bool,
    ) -> CausalLmResult<usize> {
        if self.geometry.is_some() {
            return Err("use adaptation_loss_gradients for a composed model".into());
        }
        self.lora_pullback_input_count(shape, has_labels)
    }

    pub(super) fn lora_pullback_input_count(
        &self,
        shape: [usize; 2],
        has_labels: bool,
    ) -> CausalLmResult<usize> {
        let adapter = self.lora.as_ref().ok_or("native LM has no LoRA adapter")?;
        let count = self.loss_objective_input_count(shape, has_labels)?;
        product(
            &[
                self.config.layers - adapter.record.layer + 1,
                shape[0],
                shape[1] - 1,
                self.config.width,
            ],
            self.limits.max_training_checkpoint_elements,
            "LoRA training checkpoints",
        )?;
        Ok(count)
    }

    /// Mean next-token CE through the existing native decoder.
    pub fn lora_loss_gradients(
        &self,
        windows: &[usize],
        window_shape: [usize; 2],
    ) -> CausalLmResult<NativeCausalLmLoraGradients> {
        self.lora_loss_gradients_with_labels(windows, window_shape, None)
    }

    pub fn lora_loss_gradients_with_labels(
        &self,
        windows: &[usize],
        window_shape: [usize; 2],
        labels: Option<&[i64]>,
    ) -> CausalLmResult<NativeCausalLmLoraGradients> {
        self.lora_labeled_input_count(window_shape, labels.is_some())?;
        let adapter = self.lora.as_ref().unwrap();
        let grads = self.adaptation_loss_gradients_with_labels(
            windows,
            window_shape,
            labels,
            Some(CausalLmAdaptationMode::Lora),
        )?;
        let (loss, target_tokens) = (grads.loss(), grads.target_tokens());
        let mut values = grads
            .into_parameters()
            .remove(&adapter.path())
            .ok_or("missing LoRA loss gradient")?;
        Ok(NativeCausalLmLoraGradients {
            base_id: self.base_id.clone(),
            adapter_id: adapter.id.clone(),
            readout_accumulator: self.readout_accumulator,
            loss,
            target_tokens,
            shape: window_shape,
            a: values.remove("a").ok_or("missing LoRA A gradient")?,
            b: values.remove("b").ok_or("missing LoRA B gradient")?,
        })
    }

    /// Atomic stateless SGD: returns a new model; original base and adapter stay
    /// unchanged. A stale gradient or different readout policy is rejected.
    pub fn step_lora_sgd(
        &self,
        gradients: &NativeCausalLmLoraGradients,
        learning_rate: f32,
    ) -> CausalLmResult<Self> {
        if self.geometry.is_some() {
            return Err("use step_adaptation_sgd for a composed model".into());
        }
        let adapter = self.lora.as_ref().ok_or("native LM has no LoRA adapter")?;
        if gradients.base_id != self.base_id
            || gradients.adapter_id != adapter.id
            || gradients.readout_accumulator != self.readout_accumulator
            || !learning_rate.is_finite()
            || learning_rate <= 0.
        {
            return Err("invalid LoRA SGD learning rate or gradient owner".into());
        }
        self.with_lora_parameter_step(&gradients.a, &gradients.b, learning_rate)
    }

    pub(super) fn with_lora_parameter_step(
        &self,
        a: &[f32],
        b: &[f32],
        learning_rate: f32,
    ) -> CausalLmResult<Self> {
        let adapter = self.lora.as_ref().ok_or("native LM has no LoRA adapter")?;
        let mut record = adapter.record.clone();
        for (values, gradient) in [(&mut record.a, a), (&mut record.b, b)] {
            if values.len() != gradient.len() {
                return Err("LoRA gradient shape differs".into());
            }
            for (value, &delta) in values.iter_mut().zip(gradient) {
                *value -= learning_rate * delta;
                if !value.is_finite() {
                    return Err("nonfinite LoRA SGD update".into());
                }
            }
        }
        let mut next = self.clone();
        next.lora = Some(Arc::new(NativeLoraAdapter::create(record, self)?));
        next.validate_adaptation_placement()?;
        Ok(next)
    }
}
