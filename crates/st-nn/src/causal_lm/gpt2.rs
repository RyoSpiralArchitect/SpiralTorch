//! Checkpoint naming/orientation belongs here, not in the generic decoder loop.
use super::*;
use crate::weights::WeightLoadError;
use safetensors::{tensor::Metadata, Dtype};
use serde::Deserialize;
use sha2::{Digest, Sha256};
use st_tensor::Tile;
use std::collections::{BTreeMap, BTreeSet};

#[cfg(not(target_arch = "wasm32"))]
mod file;
mod import_progress;
mod stream;
pub use import_progress::{CausalLmGpt2ImportPhase, CausalLmGpt2ImportProgress};
pub(super) use stream::load as load_stream;

fn yes() -> bool {
    true
}
fn epsilon() -> f32 {
    1e-5
}
fn activation() -> String {
    "gelu_new".into()
}

#[derive(Deserialize)]
struct Gpt2Config {
    model_type: String,
    #[serde(default)]
    spiraltorch_key_lag: Option<CausalLmKeyLag>,
    vocab_size: usize,
    n_positions: usize,
    n_embd: usize,
    n_head: usize,
    n_layer: usize,
    n_inner: Option<usize>,
    #[serde(default = "epsilon")]
    layer_norm_epsilon: f32,
    #[serde(default = "activation")]
    activation_function: String,
    #[serde(default = "yes")]
    scale_attn_weights: bool,
    #[serde(default)]
    scale_attn_by_inverse_layer_idx: bool,
    #[serde(default = "yes")]
    tie_word_embeddings: bool,
    #[serde(default)]
    add_cross_attention: bool,
    #[serde(default)]
    reorder_and_upcast_attn: bool,
    #[serde(default)]
    pruned_heads: BTreeMap<String, Vec<usize>>,
}

pub(super) fn config(
    bytes: &[u8],
    limits: CausalLmLimits,
) -> CausalLmResult<(CausalLmConfig, Option<CausalLmKeyLag>)> {
    limits.validate()?;
    if bytes.len() > 131_072 {
        return Err("GPT-2 config exceeds byte budget".into());
    }
    let value: Gpt2Config = serde_json::from_slice(bytes)?;
    let lag = match (value.model_type.as_str(), value.spiraltorch_key_lag) {
        ("gpt2", None) => None,
        (CausalLmKeyLag::MODEL_TYPE, Some(p)) => {
            p.validate(value.n_layer, value.n_positions)?;
            Some(p)
        }
        _ => return Err("unsupported GPT-2 model type or inconsistent key-lag policy".into()),
    };
    if value.activation_function != "gelu_new"
        || value.add_cross_attention
        || value.reorder_and_upcast_attn
        || value.pruned_heads.values().any(|heads| !heads.is_empty())
    {
        return Err(
            "unsupported GPT-2 architecture, activation, pruned heads or attention mode".into(),
        );
    }
    let intermediate = value
        .n_inner
        .unwrap_or(value.n_embd.checked_mul(4).ok_or("MLP width overflow")?);
    if [
        value.vocab_size,
        value.n_positions,
        value.n_embd,
        value.n_head,
        value.n_layer,
        intermediate,
    ]
    .contains(&0)
        || !value.n_embd.is_multiple_of(value.n_head)
        || value.n_layer > 1024
        || !value.layer_norm_epsilon.is_finite()
        || value.layer_norm_epsilon <= 0.
    {
        return Err("invalid native causal LM dimensions or normalization epsilon".into());
    }
    product(
        &[value.n_embd, 3],
        limits.max_parameter_elements,
        "QKV width",
    )?;
    product(
        &[value.vocab_size, value.n_embd],
        limits.max_parameter_elements,
        "token table",
    )?;
    product(
        &[value.n_positions, value.n_embd],
        limits.max_parameter_elements,
        "position table",
    )?;
    product(
        &[value.n_embd, intermediate],
        limits.max_parameter_elements,
        "MLP parameters",
    )?;
    Ok((
        CausalLmConfig {
            vocabulary: value.vocab_size,
            positions: value.n_positions,
            width: value.n_embd,
            heads: value.n_head,
            layers: value.n_layer,
            intermediate,
            norm_epsilon: value.layer_norm_epsilon,
            scale_attention: value.scale_attn_weights,
            inverse_layer_scale: value.scale_attn_by_inverse_layer_idx,
            tied_head: value.tie_word_embeddings,
        },
        lag,
    ))
}

trait WeightSource {
    fn matrix(&mut self, name: &str, rows: usize, cols: usize) -> CausalLmResult<Tensor>;

    fn packed(&mut self, name: &str, input: usize, output: usize) -> CausalLmResult<PackedB> {
        let weight = self.matrix(name, input, output)?;
        Ok(PackedB::from_tensor(&weight, Tile::col_major())?)
    }

    fn separate_head(&mut self, vocab: usize, width: usize) -> CausalLmResult<PackedB> {
        let weight = self.matrix("lm_head.weight", vocab, width)?;
        Ok(PackedB::from_tensor_transpose(&weight, Tile::col_major())?)
    }
}

impl WeightSource for &SafeTensorArchive {
    fn matrix(&mut self, name: &str, rows: usize, cols: usize) -> CausalLmResult<Tensor> {
        Ok(Tensor::from_vec(rows, cols, self.f32_values(name)?)?)
    }
}

fn norm(weights: &mut impl WeightSource, prefix: &str, width: usize) -> CausalLmResult<Norm> {
    Ok(Norm {
        gamma: weights.matrix(&format!("{prefix}.weight"), 1, width)?,
        beta: weights.matrix(&format!("{prefix}.bias"), 1, width)?,
    })
}

fn dense(
    weights: &mut impl WeightSource,
    prefix: &str,
    input: usize,
    output: usize,
) -> CausalLmResult<Dense> {
    Ok(Dense {
        weight: weights.packed(&format!("{prefix}.weight"), input, output)?,
        backward_weight: Arc::new(OnceLock::new()),
        bias: weights.matrix(&format!("{prefix}.bias"), 1, output)?,
    })
}

fn mask_word(index: usize, positions: usize) -> u8 {
    u8::from(index % positions <= index / positions)
}

fn bad_mask(name: &str) -> String {
    format!("legacy attention mask is not the canonical causal triangle: {name}")
}

fn legacy_mask(weights: &SafeTensorArchive, name: &str, positions: usize) -> CausalLmResult<()> {
    let info = weights.info(name)?;
    let valid = if matches!(info.dtype.as_str(), "BOOL" | "U8") {
        weights
            .tensor_bytes(name)?
            .iter()
            .enumerate()
            .all(|(i, &v)| v == mask_word(i, positions))
    } else if matches!(info.dtype.as_str(), "F32" | "F16" | "BF16") {
        weights
            .f32_values(name)?
            .iter()
            .enumerate()
            .all(|(i, &v)| v == f32::from(mask_word(i, positions)))
    } else {
        false
    };
    if !valid {
        return Err(bad_mask(name).into());
    }
    Ok(())
}

enum Storage {
    Rows,
    Packed,
    PackedTranspose,
}

struct TensorSpec {
    shape: Vec<usize>,
    storage: Storage,
}

impl TensorSpec {
    fn plain(shape: Vec<usize>) -> Self {
        Self {
            shape,
            storage: Storage::Rows,
        }
    }

    fn projection(input: usize, output: usize) -> Self {
        Self {
            shape: vec![input, output],
            storage: Storage::Packed,
        }
    }
}

struct Admission {
    c: CausalLmConfig,
    lag: Option<CausalLmKeyLag>,
    prefix: &'static str,
    expected: BTreeMap<String, TensorSpec>,
    masks: BTreeSet<String>,
}

fn f32_storage(dtype: Dtype) -> bool {
    matches!(dtype, Dtype::F32 | Dtype::F16 | Dtype::BF16)
}

fn admit(
    c: CausalLmConfig,
    lag: Option<CausalLmKeyLag>,
    index: &Metadata,
    limits: CausalLmLimits,
) -> CausalLmResult<Admission> {
    let names: BTreeSet<_> = index.offset_keys().into_iter().collect();
    let prefix = match (
        names.contains("wte.weight"),
        names.contains("transformer.wte.weight"),
    ) {
        (true, false) => "",
        (false, true) => "transformer.",
        _ => return Err("expected exactly one GPT-2 checkpoint naming convention".into()),
    };
    let mut expected = BTreeMap::from([
        (
            format!("{prefix}wte.weight"),
            TensorSpec::plain(vec![c.vocabulary, c.width]),
        ),
        (
            format!("{prefix}wpe.weight"),
            TensorSpec::plain(vec![c.positions, c.width]),
        ),
        (
            format!("{prefix}ln_f.weight"),
            TensorSpec::plain(vec![c.width]),
        ),
        (
            format!("{prefix}ln_f.bias"),
            TensorSpec::plain(vec![c.width]),
        ),
    ]);
    for index in 0..c.layers {
        let p = format!("{prefix}h.{index}");
        for n in ["ln_1", "ln_2"] {
            for suffix in ["weight", "bias"] {
                expected.insert(
                    format!("{p}.{n}.{suffix}"),
                    TensorSpec::plain(vec![c.width]),
                );
            }
        }
        for (n, input, output) in [
            ("attn.c_attn", c.width, c.width * 3),
            ("attn.c_proj", c.width, c.width),
            ("mlp.c_fc", c.width, c.intermediate),
            ("mlp.c_proj", c.intermediate, c.width),
        ] {
            expected.insert(
                format!("{p}.{n}.weight"),
                TensorSpec::projection(input, output),
            );
            expected.insert(format!("{p}.{n}.bias"), TensorSpec::plain(vec![output]));
        }
    }
    if !c.tied_head || names.contains("lm_head.weight") {
        // A tied duplicate must stay in row order for the equality check. An
        // independent head can be packed and its decoded rows released immediately.
        expected.insert(
            "lm_head.weight".into(),
            TensorSpec {
                shape: vec![c.vocabulary, c.width],
                storage: if c.tied_head {
                    Storage::Rows
                } else {
                    Storage::PackedTranspose
                },
            },
        );
    }
    let mut total = 0usize;
    for (name, spec) in &expected {
        let info = index
            .info(name)
            .ok_or_else(|| WeightLoadError::Missing(name.clone()))?;
        if info.shape != spec.shape || !f32_storage(info.dtype) {
            return Err(format!("invalid GPT-2 weight shape or dtype: {name}").into());
        }
        total = total
            .checked_add(info.shape.iter().product())
            .filter(|&n| n <= limits.max_parameter_elements)
            .ok_or("native causal LM parameters exceed budget")?;
    }
    // Legacy persistent masks are redundant only after their values are checked.
    // Other extras (including unimported LoRA weights) are never silently dropped.
    let mut masks = BTreeSet::new();
    for name in names.into_iter().filter(|n| !expected.contains_key(n)) {
        if !(0..c.layers).any(|i| name == format!("{prefix}h.{i}.attn.bias")) {
            return Err(format!("unconsumed GPT-2 checkpoint tensor: {name}").into());
        }
        let info = index
            .info(&name)
            .ok_or_else(|| WeightLoadError::Missing(name.clone()))?;
        if info.shape != [1, 1, c.positions, c.positions] {
            return Err(format!("legacy attention mask has wrong shape: {name}").into());
        }
        if !f32_storage(info.dtype) && !matches!(info.dtype, Dtype::BOOL | Dtype::U8) {
            return Err(bad_mask(&name).into());
        }
        masks.insert(name);
    }
    Ok(Admission {
        c,
        lag,
        prefix,
        expected,
        masks,
    })
}

fn assemble(
    admission: Admission,
    weights: &mut impl WeightSource,
    limits: CausalLmLimits,
    archive_id: String,
) -> CausalLmResult<NativeCausalLm> {
    let Admission {
        c,
        lag,
        prefix,
        expected,
        ..
    } = admission;
    let token = weights.matrix(&format!("{prefix}wte.weight"), c.vocabulary, c.width)?;
    let position = weights.matrix(&format!("{prefix}wpe.weight"), c.positions, c.width)?;
    let head = if c.tied_head {
        if expected.contains_key("lm_head.weight")
            && weights
                .matrix("lm_head.weight", c.vocabulary, c.width)?
                .data()
                != token.data()
        {
            return Err("tied lm_head.weight differs from token embedding".into());
        }
        PackedB::from_tensor_transpose(&token, Tile::col_major())?
    } else {
        weights.separate_head(c.vocabulary, c.width)?
    };
    let mut blocks = Vec::with_capacity(c.layers);
    for index in 0..c.layers {
        let p = format!("{prefix}h.{index}");
        blocks.push(DecoderBlock {
            first_norm: norm(weights, &format!("{p}.ln_1"), c.width)?,
            qkv: dense(weights, &format!("{p}.attn.c_attn"), c.width, c.width * 3)?,
            output: dense(weights, &format!("{p}.attn.c_proj"), c.width, c.width)?,
            second_norm: norm(weights, &format!("{p}.ln_2"), c.width)?,
            expand: dense(weights, &format!("{p}.mlp.c_fc"), c.width, c.intermediate)?,
            contract: dense(weights, &format!("{p}.mlp.c_proj"), c.intermediate, c.width)?,
        });
    }
    let final_norm = norm(weights, &format!("{prefix}ln_f"), c.width)?;
    let mut identity = Sha256::new();
    identity.update(b"spiraltorch.native_causal_lm.gpt2.f32.v1\0");
    identity.update(serde_json::to_vec(&c)?);
    identity.update(archive_id);
    let model = NativeCausalLm {
        config: c,
        key_lag: None,
        limits,
        base_id: format!("sha256:{:x}", identity.finalize()),
        token,
        position,
        blocks,
        final_norm,
        head,
        forward_panels: None,
        backward_head: Arc::new(OnceLock::new()),
        geometry: None,
        lora: None,
        frozen_lora: None,
        readout_accumulator: CausalLmReadoutAccumulator::F32,
        forward_storage: CausalLmForwardStorage::Auto,
    };
    match lag {
        Some(p) => model.with_key_lag(p),
        None => Ok(model),
    }
}

pub(super) fn load(
    bytes: &[u8],
    mut weights: &SafeTensorArchive,
    limits: CausalLmLimits,
) -> CausalLmResult<NativeCausalLm> {
    let (c, lag) = config(bytes, limits)?;
    let admission = admit(c, lag, weights.index(), limits)?;
    for name in &admission.masks {
        legacy_mask(weights, name, admission.c.positions)?;
    }
    let archive_id = weights.content_id();
    assemble(admission, &mut weights, limits, archive_id)
}
