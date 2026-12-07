//! Pinned bound-role generation state. Restoring replays only the evaluated KV suffix.
use super::*;
use crate::causal_lm::{checkpoint as files, generation::RNG};
use sha2::{Digest, Sha256};
use std::path::Path;

fn checkpoint_schema(decoding: Option<&BoundRoleDecoding>) -> &'static str {
    if decoding.is_some_and(|p| p.role_release.is_some()) {
        "spiraltorch.bound_role_generation.v2"
    } else {
        "spiraltorch.bound_role_generation.v1"
    }
}

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Checkpoint {
    schema: String,
    rng: String,
    artifact_id: String,
    origin_id: String,
    frontier_id: String,
    max_new_tokens: usize,
    eos_token_ids: Vec<usize>,
    decoding: Option<BoundRoleDecoding>,
    generated_ids: Vec<usize>,
}

fn checkpoint_id(bytes: &[u8]) -> String {
    format!("sha256:{:x}", Sha256::digest(bytes))
}

/// Validated checkpoint and origin. Only configured decoding needs the prompt IDs.
pub struct CausalLmPreparedBoundRoleRestore {
    cursor: NativeCausalLmBoundRoleGenerator,
    generated: Vec<usize>,
    frontier_id: String,
}

impl CausalLmPreparedBoundRoleRestore {
    pub fn prompt_input_count(&self) -> usize {
        if self.cursor.decoding.is_some() {
            self.cursor.evaluated_token_count()
        } else {
            0
        }
    }

    /// Rebuild the evaluated suffix one query at a time. The last emitted token
    /// is pending, including at length or EOS stops. No past logits are scored.
    pub fn restore(
        self,
        mut prompt_ids: Vec<usize>,
    ) -> CausalLmResult<NativeCausalLmBoundRoleGenerator> {
        if prompt_ids.len() != self.prompt_input_count() {
            return Err("bound role restore prompt length differs from checkpoint mode".into());
        }
        let Self {
            mut cursor,
            generated,
            frontier_id,
        } = self;
        if cursor.decoding.is_some() && !cursor.readout.matches_history(&prompt_ids) {
            return Err("bound role restore prompt IDs differ from cached input".into());
        }
        prompt_ids.try_reserve(cursor.max_new_tokens)?;
        let evaluated = generated.len().saturating_sub(1);
        for &id in &generated[..evaluated] {
            cursor.readout = cursor.readout.with_suffix(&[id])?;
        }
        if readout_id(&cursor.readout)? != frontier_id {
            return Err("bound role checkpoint restored frontier differs".into());
        }
        cursor.prompt_length = prompt_ids.len();
        prompt_ids.extend(generated);
        cursor.tokens = prompt_ids;
        Ok(cursor)
    }
}

impl NativeCausalLmBoundRoleArtifact {
    /// Check the byte pin, artifact, origin, policy and budgets before admitting a restore.
    pub fn prepare_generator_restore(
        &self,
        readout: &NativeCausalLmBoundRoleReadout,
        bytes: &[u8],
        expected_id: &str,
    ) -> CausalLmResult<CausalLmPreparedBoundRoleRestore> {
        if bytes.len() > NativeCausalLmBoundRoleGenerator::MAX_CHECKPOINT_BYTES {
            return Err("bound role generation checkpoint exceeds byte budget".into());
        }
        if checkpoint_id(bytes) != expected_id {
            return Err("bound role generation checkpoint differs from pinned identity".into());
        }
        let saved: Checkpoint = serde_json::from_slice(bytes)?;
        let decoding = saved.decoding.as_ref();
        if saved.schema != checkpoint_schema(decoding)
            || saved.rng != RNG
            || saved.artifact_id != self.artifact_id()
        {
            return Err("bound role checkpoint schema, RNG or artifact differs".into());
        }
        admit(
            readout,
            saved.max_new_tokens,
            &saved.eos_token_ids,
            decoding.map_or(&TokenDecodingConfig::default(), |p| &p.config),
            decoding.and_then(|p| p.role_release).map(Into::into),
        )?;
        let vocab = readout.layout().0.model.config.vocabulary;
        if saved.generated_ids.len() > saved.max_new_tokens
            || saved.generated_ids.iter().any(|&id| id >= vocab)
        {
            return Err("invalid bound role checkpoint token history".into());
        }
        if saved.generated_ids[..saved.generated_ids.len().saturating_sub(1)]
            .iter()
            .any(|id| saved.eos_token_ids.contains(id))
        {
            return Err("bound role checkpoint continued after EOS".into());
        }
        let cursor = self.start_cursor(
            readout,
            saved.max_new_tokens,
            saved.eos_token_ids,
            Vec::new(),
            saved.decoding.map(Arc::new),
        )?;
        if cursor.origin_id != saved.origin_id {
            return Err("bound role checkpoint origin differs from prepared readout".into());
        }
        Ok(CausalLmPreparedBoundRoleRestore {
            cursor,
            generated: saved.generated_ids,
            frontier_id: saved.frontier_id,
        })
    }

    /// Resume from the original prepared readout, with the exact prompt for
    /// configured decoding or an empty vector for the fast greedy cursor.
    pub fn restore_generator(
        &self,
        readout: &NativeCausalLmBoundRoleReadout,
        bytes: &[u8],
        expected_id: &str,
        prompt_ids: Vec<usize>,
    ) -> CausalLmResult<NativeCausalLmBoundRoleGenerator> {
        self.prepare_generator_restore(readout, bytes, expected_id)?
            .restore(prompt_ids)
    }
}

/// A staged generation interval. Only publication advances the live cursor.
pub struct CausalLmPreparedBoundRoleGenerationInterval<'a>(
    files::PreparedCheckpoint<
        'a,
        NativeCausalLmBoundRoleGenerator,
        CausalLmBoundRoleGenerationStep,
        String,
    >,
);

impl CausalLmPreparedBoundRoleGenerationInterval<'_> {
    pub fn reports(&self) -> &[CausalLmBoundRoleGenerationStep] {
        self.0.reports()
    }

    pub fn checkpoint_id(&self) -> &str {
        self.0.checkpoint_id()
    }

    /// Publish without overwriting. On a post-installation I/O error, the new
    /// file can exist, but the live cursor has not committed.
    pub fn publish(self) -> CausalLmResult<(Vec<CausalLmBoundRoleGenerationStep>, String)> {
        self.0.publish()
    }
}

impl NativeCausalLmBoundRoleGenerator {
    pub const MAX_CHECKPOINT_BYTES: usize = 65_536;

    /// Serialize the bounded transcript and runtime binding, not prompt IDs or KV.
    pub fn checkpoint_with_id(&self) -> CausalLmResult<(String, String)> {
        let json = serde_json::to_string(&Checkpoint {
            schema: checkpoint_schema(self.decoding.as_deref()).into(),
            rng: RNG.into(),
            artifact_id: self.artifact_id.clone(),
            origin_id: self.origin_id.clone(),
            frontier_id: readout_id(&self.readout)?,
            max_new_tokens: self.max_new_tokens,
            eos_token_ids: self.eos_ids.clone(),
            decoding: self.decoding.as_deref().cloned(),
            generated_ids: self.generated_ids().to_vec(),
        })?;
        if json.len() > Self::MAX_CHECKPOINT_BYTES {
            return Err("bound role generation checkpoint exceeds byte budget".into());
        }
        let pin = checkpoint_id(json.as_bytes());
        Ok((json, pin))
    }

    pub fn prepare_checkpoint_save(
        &self,
        path: impl AsRef<Path>,
    ) -> CausalLmResult<files::CausalLmPreparedCheckpointFile<String>> {
        files::CausalLmPreparedCheckpointFile::stage(path.as_ref(), || self.checkpoint_with_id())
    }

    pub fn save_checkpoint_new(&self, path: impl AsRef<Path>) -> CausalLmResult<String> {
        self.prepare_checkpoint_save(path)?.publish()
    }

    /// Generate to an absolute decision boundary (or EOS) and commit only
    /// after successful no-clobber checkpoint publication.
    pub fn advance_to_checkpoint_new(
        &mut self,
        stop: usize,
        path: impl AsRef<Path>,
    ) -> CausalLmResult<(Vec<CausalLmBoundRoleGenerationStep>, String)> {
        self.prepare_checkpoint_interval(stop, path)?.publish()
    }

    pub fn prepare_checkpoint_interval(
        &mut self,
        stop: usize,
        path: impl AsRef<Path>,
    ) -> CausalLmResult<CausalLmPreparedBoundRoleGenerationInterval<'_>> {
        let count = stop
            .checked_sub(self.generated_ids().len())
            .filter(|_| stop <= self.max_new_tokens)
            .ok_or("bound role generation boundary must be between the cursor and sealed end")?;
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
        .map(CausalLmPreparedBoundRoleGenerationInterval)
    }
}
