//! Native generation with explicit full-prefix or owned KV execution, never a foreign fallback.
use super::checkpoint as files;
use super::{
    CausalLmReadoutAccumulator, CausalLmResult, NativeCausalLm, NativeCausalLmContext,
    NativeCausalLmTrainer,
};
use rand::{RngCore, SeedableRng};
use rand_chacha::ChaCha20Rng;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use st_core::inference::token_decoding::{
    greedy_token_id_f32, prepare_token_candidates_f32, sample_token_id_f32, TokenDecision,
    TokenDecodingConfig, TokenSelection, MAX_HISTORY,
};
use std::path::Path;

const SCHEMA: &str = "spiraltorch.native_causal_lm_generation.v1";
pub(super) const RNG: &str = "rand_chacha_0_3_chacha20_seed_u64_top53.v1";
pub(super) const MAX_NEW_TOKENS: usize = 1024;
pub(super) const MAX_EOS_IDS: usize = 256;

pub(super) fn validate_eos_ids(ids: &[usize], vocabulary: usize) -> CausalLmResult<()> {
    if ids.len() > MAX_EOS_IDS
        || ids
            .iter()
            .enumerate()
            .any(|(i, id)| *id >= vocabulary || ids[..i].contains(id))
    {
        return Err("EOS IDs must be unique, in vocabulary, and at most 256".into());
    }
    Ok(())
}

/// A staged generation interval. Dropping it leaves the cursor and filesystem unchanged.
pub struct CausalLmPreparedGenerationInterval<'a>(
    files::PreparedCheckpoint<'a, NativeCausalLmGenerator, CausalLmGenerationStep, String>,
);

impl CausalLmPreparedGenerationInterval<'_> {
    pub fn reports(&self) -> &[CausalLmGenerationStep] {
        self.0.reports()
    }

    pub fn checkpoint_id(&self) -> &str {
        self.0.checkpoint_id()
    }

    /// Publish without clobbering the destination, then commit the staged cursor.
    pub fn publish(self) -> CausalLmResult<(Vec<CausalLmGenerationStep>, String)> {
        self.0.publish()
    }
}

#[derive(Clone, Debug, Default, Deserialize, Serialize, PartialEq, Eq)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum CausalLmGenerationExecution {
    #[default]
    FullPrefix,
    KvCache {
        max_values: usize,
    },
}

impl CausalLmGenerationExecution {
    fn is_full_prefix(&self) -> bool {
        *self == Self::FullPrefix
    }
}

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct CausalLmGenerationConfig {
    pub max_new_tokens: usize,
    #[serde(default)]
    pub eos_token_ids: Vec<usize>,
    #[serde(default)]
    pub seed: u64,
    #[serde(default)]
    pub decoding: TokenDecodingConfig,
    // Preserve byte serialization of the already-issued full-prefix v1 checkpoints.
    #[serde(
        default,
        skip_serializing_if = "CausalLmGenerationExecution::is_full_prefix"
    )]
    pub execution: CausalLmGenerationExecution,
}

impl CausalLmGenerationConfig {
    pub const MAX_JSON_BYTES: usize = 65_536;

    pub fn from_json(bytes: &[u8]) -> CausalLmResult<Self> {
        if bytes.len() > Self::MAX_JSON_BYTES {
            return Err("generation config exceeds byte budget".into());
        }
        Ok(serde_json::from_slice(bytes)?)
    }

    /// Validate the largest prefix actually evaluated, before extracting foreign IDs.
    pub fn validate(&self, model: &NativeCausalLm, prompt_length: usize) -> CausalLmResult<()> {
        if prompt_length == 0 || self.max_new_tokens == 0 || self.max_new_tokens > MAX_NEW_TOKENS {
            return Err("generation requires a nonempty prompt and 1..=1024 new tokens".into());
        }
        let total = prompt_length
            .checked_add(self.max_new_tokens)
            .filter(|&n| n <= MAX_HISTORY)
            .ok_or("generation token count exceeds budget")?;
        match self.execution {
            CausalLmGenerationExecution::FullPrefix => {
                model.input_count([1, total - 1], true)?;
            }
            CausalLmGenerationExecution::KvCache { max_values } => {
                model.context_prefill_count(prompt_length, max_values)?;
                model.cached_input_count(total - 1, max_values)?;
            }
        }
        self.decoding.validate(model.config.vocabulary, total - 1)?;
        validate_eos_ids(&self.eos_token_ids, model.config.vocabulary)
    }
}

#[derive(Clone, Debug, Serialize, PartialEq)]
pub struct CausalLmGenerationStep {
    pub step: usize,
    #[serde(flatten)]
    pub decision: TokenDecision,
    pub finish_reason: Option<&'static str>,
}

#[derive(Clone, Debug)]
pub struct NativeCausalLmGenerator {
    model: NativeCausalLm,
    projection_id: Option<String>,
    config: CausalLmGenerationConfig,
    prompt_length: usize,
    tokens: Vec<usize>,
    cache: Option<NativeCausalLmContext>,
}

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Checkpoint {
    schema: String,
    rng: String,
    base_model_identity: String,
    geometry_artifact_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    lora_artifact_id: Option<String>,
    config: CausalLmGenerationConfig,
    prompt_length: usize,
    tokens: Vec<usize>,
    #[serde(default, skip_serializing_if = "CausalLmReadoutAccumulator::is_f32")]
    readout_accumulator: CausalLmReadoutAccumulator,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    projection_id: Option<String>,
}

fn identity(bytes: &[u8]) -> String {
    format!("sha256:{:x}", Sha256::digest(bytes))
}

impl NativeCausalLm {
    /// Restore an owner-validated model for inference, WITHOUT verifying corpus identity
    /// or training completion. Use NativeCausalLmTrainer::from_json to resume learning.
    pub fn from_training_checkpoint(
        base: NativeCausalLm,
        bytes: &[u8],
        expected_id: &str,
    ) -> CausalLmResult<Self> {
        Ok(NativeCausalLmTrainer::prepare_restore(base, bytes, expected_id)?.into_model())
    }

    /// Select one recorded training boundary for inference. The corpus itself
    /// is not supplied or checked; use trainer restore to verify documents.
    pub fn from_training_checkpoint_at(
        base: NativeCausalLm,
        bytes: &[u8],
        expected_id: &str,
        update: u64,
        recorded_data_id: &str,
        post_geometry_id: &str,
    ) -> CausalLmResult<Self> {
        NativeCausalLmTrainer::prepare_restore(base, bytes, expected_id)?.into_model_at(
            update,
            recorded_data_id,
            post_geometry_id,
        )
    }
}

impl NativeCausalLmGenerator {
    pub const MAX_CHECKPOINT_BYTES: usize = 1_048_576;

    pub fn new(
        model: NativeCausalLm,
        prompt: Vec<usize>,
        config: CausalLmGenerationConfig,
    ) -> CausalLmResult<Self> {
        Self::new_owned(model, prompt, config, None)
    }

    pub(super) fn new_owned(
        model: NativeCausalLm,
        prompt: Vec<usize>,
        config: CausalLmGenerationConfig,
        projection_id: Option<String>,
    ) -> CausalLmResult<Self> {
        config.validate(&model, prompt.len())?;
        if prompt.iter().any(|&id| id >= model.config.vocabulary) {
            return Err("generation prompt contains an out-of-vocabulary token".into());
        }
        Ok(Self {
            model,
            projection_id,
            config,
            prompt_length: prompt.len(),
            tokens: prompt,
            cache: None,
        })
    }
    pub fn config(&self) -> &CausalLmGenerationConfig {
        &self.config
    }
    /// Present only for a trained projection snapshot, not an ordinary base model.
    pub fn projection_id(&self) -> Option<&str> {
        self.projection_id.as_deref()
    }
    pub fn token_ids(&self) -> &[usize] {
        &self.tokens
    }
    pub fn generated_ids(&self) -> &[usize] {
        &self.tokens[self.prompt_length..]
    }
    pub fn finish_reason(&self) -> Option<&'static str> {
        if self
            .generated_ids()
            .last()
            .is_some_and(|id| self.config.eos_token_ids.contains(id))
        {
            Some("eos")
        } else if self.generated_ids().len() == self.config.max_new_tokens {
            Some("length")
        } else {
            None
        }
    }
    pub fn finished(&self) -> bool {
        self.finish_reason().is_some()
    }

    pub fn step(&mut self) -> CausalLmResult<Option<CausalLmGenerationStep>> {
        let decision = self.advance_one(|s, logits| {
            let decision = s.reported_decision(logits)?;
            Ok((decision.token_id, decision))
        })?;
        Ok(decision.map(|decision| CausalLmGenerationStep {
            step: self.generated_ids().len(),
            decision,
            finish_reason: self.finish_reason(),
        }))
    }

    /// Same cursor and policy as step(), without constructing an unused telemetry report.
    pub fn step_token_id(&mut self) -> CausalLmResult<Option<usize>> {
        self.advance_one(|s, logits| {
            let id = token_id_f32(
                logits,
                &s.tokens,
                &s.config.decoding,
                s.config.seed,
                s.generated_ids().len(),
            )?;
            Ok((id, id))
        })
    }

    /// Return up to count newly generated IDs. Commit the whole chunk or none on failure.
    pub fn advance_ids(&mut self, count: usize) -> CausalLmResult<Vec<usize>> {
        if !(1..=MAX_NEW_TOKENS).contains(&count) {
            return Err("generation chunk must request 1..=1024 tokens".into());
        }
        if self.finished() {
            return Ok(Vec::new());
        }
        let mut candidate = self.clone();
        let mut ids =
            Vec::with_capacity(count.min(self.config.max_new_tokens - self.generated_ids().len()));
        for _ in 0..count {
            let Some(id) = candidate.step_token_id()? else {
                break;
            };
            ids.push(id);
        }
        *self = candidate;
        Ok(ids)
    }

    fn advance_one<T>(
        &mut self,
        select: impl FnOnce(&Self, &[f32]) -> CausalLmResult<(usize, T)>,
    ) -> CausalLmResult<Option<T>> {
        if self.finished() {
            return Ok(None);
        }
        let next_cache = match self.config.execution {
            CausalLmGenerationExecution::FullPrefix => None,
            CausalLmGenerationExecution::KvCache { max_values } => {
                Some(if let Some(cache) = &self.cache {
                    if cache.token_ids() != &self.tokens[..self.tokens.len() - 1] {
                        return Err("cached generation cursor differs from token history".into());
                    }
                    cache.preview(*self.tokens.last().unwrap())?
                } else {
                    // Restore follows the original prefill + incremental chronology,
                    // not a numerically different full-prefix re-prefill of all history.
                    let mut cache = NativeCausalLmContext::new(
                        self.model.clone(),
                        self.tokens[..self.prompt_length].to_vec(),
                        max_values,
                    )?;
                    for &token in &self.tokens[self.prompt_length..] {
                        cache = cache.preview(token)?;
                    }
                    cache
                })
            }
        };
        let logits = match &next_cache {
            Some(cache) => cache.logits_tensor().clone(),
            None => self
                .model
                .logits(&self.tokens, [1, self.tokens.len()], true)?,
        };
        let (id, output) = select(self, logits.data())?;
        self.tokens.try_reserve(1)?;
        self.tokens.push(id);
        self.cache = next_cache;
        Ok(Some(output))
    }

    fn reported_decision(&self, logits: &[f32]) -> CausalLmResult<TokenDecision> {
        Ok(token_decision_f32(
            logits,
            &self.tokens,
            &self.config.decoding,
            self.config.seed,
            self.generated_ids().len(),
        )?
        .0)
    }

    pub fn to_json(&self) -> CausalLmResult<String> {
        let json = serde_json::to_string(&Checkpoint {
            schema: SCHEMA.into(),
            rng: RNG.into(),
            base_model_identity: self.model.base_id.clone(),
            geometry_artifact_id: self.model.geometry_artifact_id().map(str::to_owned),
            lora_artifact_id: self.model.lora_artifact_id().map(str::to_owned),
            config: self.config.clone(),
            prompt_length: self.prompt_length,
            tokens: self.tokens.clone(),
            readout_accumulator: self.model.readout_accumulator,
            projection_id: self.projection_id.clone(),
        })?;
        if json.len() > Self::MAX_CHECKPOINT_BYTES {
            return Err("generation checkpoint exceeds byte budget".into());
        }
        Ok(json)
    }
    pub fn checkpoint_id(&self) -> CausalLmResult<String> {
        Ok(self.checkpoint_with_id()?.1)
    }

    pub fn checkpoint_with_id(&self) -> CausalLmResult<(String, String)> {
        let json = self.to_json()?;
        let pin = identity(json.as_bytes());
        Ok((json, pin))
    }

    /// Save the current generation state without overwriting any existing name.
    pub fn save_checkpoint_new(&self, path: impl AsRef<Path>) -> CausalLmResult<String> {
        self.prepare_checkpoint_save(path)?.publish()
    }

    pub fn prepare_checkpoint_save(
        &self,
        path: impl AsRef<Path>,
    ) -> CausalLmResult<files::CausalLmPreparedCheckpointFile<String>> {
        files::CausalLmPreparedCheckpointFile::stage(path.as_ref(), || self.checkpoint_with_id())
    }

    /// Generate up to an absolute cursor, stopping early at EOS. The live
    /// cursor and cache advance only after the checkpoint has been published
    /// successfully. On post-publication I/O errors, the new file may exist.
    pub fn advance_to_checkpoint_new(
        &mut self,
        stop: usize,
        path: impl AsRef<Path>,
    ) -> CausalLmResult<(Vec<CausalLmGenerationStep>, String)> {
        self.prepare_checkpoint_interval(stop, path)?.publish()
    }

    #[cfg(test)]
    pub(super) fn advance_to_checkpoint_with(
        &mut self,
        stop: usize,
        path: &Path,
        publish: impl FnOnce(
            &st_core::runtime::AtomicNewDestination,
            (String, String),
        ) -> CausalLmResult<String>,
    ) -> CausalLmResult<(Vec<CausalLmGenerationStep>, String)> {
        self.prepare_checkpoint_interval(stop, path)?
            .0
            .publish_with(publish)
    }

    /// Stage generation and its checkpoint for bindings that need to prepare return values.
    pub fn prepare_checkpoint_interval(
        &mut self,
        stop: usize,
        path: impl AsRef<Path>,
    ) -> CausalLmResult<CausalLmPreparedGenerationInterval<'_>> {
        let count = stop
            .checked_sub(self.generated_ids().len())
            .filter(|_| stop <= self.config.max_new_tokens)
            .ok_or("generation boundary must be between the current cursor and sealed end")?;
        files::PreparedCheckpoint::stage(self, path.as_ref(), |live| {
            if count == 0 || live.finished() {
                return Ok((None, Vec::new(), live.checkpoint_with_id()?));
            }
            let mut next = live.clone();
            let mut reports = Vec::with_capacity(count);
            for _ in 0..count {
                let Some(report) = next.step()? else {
                    break;
                };
                reports.push(report);
            }
            let snapshot = next.checkpoint_with_id()?;
            Ok((Some(next), reports, snapshot))
        })
        .map(CausalLmPreparedGenerationInterval)
    }
    pub fn from_json(
        model: NativeCausalLm,
        bytes: &[u8],
        expected_id: &str,
    ) -> CausalLmResult<Self> {
        Self::from_json_owned(model, bytes, expected_id, None)
    }

    pub(super) fn from_json_owned(
        model: NativeCausalLm,
        bytes: &[u8],
        expected_id: &str,
        projection_id: Option<String>,
    ) -> CausalLmResult<Self> {
        if bytes.len() > Self::MAX_CHECKPOINT_BYTES {
            return Err("generation checkpoint exceeds byte budget".into());
        }
        if identity(bytes) != expected_id {
            return Err("generation checkpoint differs from pinned identity".into());
        }
        let saved: Checkpoint = serde_json::from_slice(bytes)?;
        if saved.schema != SCHEMA
            || saved.rng != RNG
            || saved.base_model_identity != model.base_id
            || saved.geometry_artifact_id.as_deref() != model.geometry_artifact_id()
            || saved.lora_artifact_id.as_deref() != model.lora_artifact_id()
            || saved.readout_accumulator != model.readout_accumulator
            || saved.projection_id != projection_id
        {
            return Err(
                "generation schema, RNG, base, geometry, LoRA, readout or projection owner mismatch"
                    .into(),
            );
        }
        saved.config.validate(&model, saved.prompt_length)?;
        if saved.tokens.len() < saved.prompt_length
            || saved.tokens.len() - saved.prompt_length > saved.config.max_new_tokens
            || saved.tokens.iter().any(|&id| id >= model.config.vocabulary)
        {
            return Err("invalid generation checkpoint token history".into());
        }
        let generated = &saved.tokens[saved.prompt_length..];
        if generated
            .iter()
            .take(generated.len().saturating_sub(1))
            .any(|id| saved.config.eos_token_ids.contains(id))
        {
            return Err("generation checkpoint continued after EOS".into());
        }
        Ok(Self {
            model,
            projection_id,
            config: saved.config,
            prompt_length: saved.prompt_length,
            tokens: saved.tokens,
            cache: None,
        })
    }
}

fn sampling_uniform(seed: u64, decision_index: usize) -> f64 {
    // One u64 (two ChaCha words) per accepted sampled token, including after restore.
    let mut rng = ChaCha20Rng::seed_from_u64(seed);
    rng.set_word_pos(decision_index as u128 * 2);
    (rng.next_u64() >> 11) as f64 / 9_007_199_254_740_992.0
}

pub(super) fn token_id_f32(
    logits: &[f32],
    history: &[usize],
    config: &TokenDecodingConfig,
    seed: u64,
    decision_index: usize,
) -> CausalLmResult<usize> {
    match config.selection {
        TokenSelection::Greedy => greedy_token_id_f32(logits, history, config),
        TokenSelection::Sample => sample_token_id_f32(
            logits,
            history,
            config,
            sampling_uniform(seed, decision_index),
        ),
    }
}

pub(super) fn token_decision_f32(
    logits: &[f32],
    history: &[usize],
    config: &TokenDecodingConfig,
    seed: u64,
    decision_index: usize,
) -> CausalLmResult<(TokenDecision, Option<f64>)> {
    let candidates = prepare_token_candidates_f32(logits, history, config)?;
    match config.selection {
        TokenSelection::Greedy => Ok((candidates.greedy(), None)),
        TokenSelection::Sample => {
            let uniform = sampling_uniform(seed, decision_index);
            Ok((candidates.sample(uniform)?, Some(uniform)))
        }
    }
}
