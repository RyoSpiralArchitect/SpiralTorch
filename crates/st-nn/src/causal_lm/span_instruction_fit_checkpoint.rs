//! A portable accumulator, not a serving recipe or a snapshot of model weights.
use super::*;

// A v1 key sealed only the first prompt. The second endpoint and the structural
// boundary cannot be recovered from that hash; never import it as a v2 pair.
const SCHEMA: &str = "spiraltorch.instruction_pair_fit_checkpoint.v3";
const ROUNDED_SCHEMA: &str = "spiraltorch.instruction_pair_fit_checkpoint.v2";
const SINGLE_QUERY_SCHEMA: &str = "spiraltorch.instruction_pair_fit_checkpoint.v1";

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Checkpoint {
    schema: String,
    configuration: String,
    pairs: Vec<Pair>,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Pair {
    // Ordered physical pair digest, not a single prompt or an answer digest.
    query_digest: [u8; 32],
    answer_lengths: [u8; 2],
    eligible: bool,
    choice_concordant: Option<bool>,
    // Per command: score, source cost, ordinary cost, response cost.
    rows: [[[u32; 2]; 4]; 2],
    #[serde(default, skip_serializing_if = "Option::is_none")]
    corrections: Option<[[Vec<[u32; 2]>; 3]; 2]>,
}

// Two JSON-safe integers preserve signed zero and every finite bit across clients.
fn words(x: f64) -> [u32; 2] {
    let n = x.to_bits();
    [(n >> 32) as u32, n as u32]
}

fn number([hi, lo]: [u32; 2]) -> f64 {
    f64::from_bits(u64::from(hi) << 32 | u64::from(lo))
}

fn id(bytes: &[u8]) -> String {
    format!("sha256:{:x}", Sha256::digest(bytes))
}

fn validate([score, source, ordinary, response]: [f64; 4]) -> CausalLmResult<()> {
    // Even the largest legal f32 logit gap summed over 32 tokens fits here.
    if !score.is_finite()
        || [source, ordinary, response]
            .iter()
            .any(|x| !(0. ..=2_f64.powi(140)).contains(x))
    {
        return Err("invalid score or cost in instruction pair checkpoint".into());
    }
    Ok(())
}

fn encode_pair(digest: [u8; 32], p: &CollectedPair) -> CausalLmResult<Pair> {
    let rows = p
        .rows
        .each_ref()
        .map(|r| [r.score, r.source, r.ordinary, r.response]);
    for row in rows {
        validate(row)?;
    }
    Ok(Pair {
        query_digest: digest,
        answer_lengths: p.lengths,
        eligible: p.eligible,
        choice_concordant: p.concordant,
        rows: rows.map(|r| r.map(words)),
        corrections: if p.concordant.is_none() {
            let mut terms = std::array::from_fn(|_| std::array::from_fn(|_| Vec::new()));
            for (i, row) in p.rows.iter().enumerate() {
                let costs = row
                    .precise
                    .as_ref()
                    .ok_or("missing absolute answer costs")?;
                for (j, cost) in costs.iter().enumerate() {
                    terms[i][j] = cost
                        .corrections(rows[i][j + 1])
                        .into_iter()
                        .map(words)
                        .collect();
                }
            }
            Some(terms)
        } else {
            None
        },
    })
}

impl NativeCausalLmInstructionPairFit {
    pub const MAX_CHECKPOINT_BYTES: usize = 64 * 1024;

    // The configuration ID has fixed length. Serialize just the new record and
    // count its separating comma before committing any counters or observations.
    pub(super) fn appended_size(
        &self,
        digest: [u8; 32],
        p: &CollectedPair,
    ) -> CausalLmResult<usize> {
        let previous = if self.cases.is_empty() {
            self.checkpoint_with_id()?.0.len()
        } else {
            self.encoded_bytes + 1
        };
        let size = previous + serde_json::to_vec(&encode_pair(digest, p)?)?.len();
        if size > Self::MAX_CHECKPOINT_BYTES {
            return Err("instruction pair checkpoint exceeds byte bound".into());
        }
        Ok(size)
    }

    pub(in crate::causal_lm) fn checkpoint_configuration_id(
        &self,
        schema: &str,
    ) -> CausalLmResult<String> {
        // The head identity covers the base, geometry, adapters and numerical runtime mode.
        Ok(id(&serde_json::to_vec(&(
            schema,
            self.head.artifact_id(),
            self.parent.gate_id(),
            self.response.artifact_id(),
            self.policy,
            self.axis.ends,
            self.axis.endpoints.map(words),
            self.limit,
            &self.field_tie,
        ))?))
    }

    /// Checkpoint the training observations in collection order. Treat them as private
    /// training data even though they contain neither prompt tokens nor vocabulary rows.
    pub fn checkpoint_with_id(&self) -> CausalLmResult<(String, String)> {
        self.checkpoint_prefix(self.cases.len())
    }

    // Use the canonical training wire format to check append-only lineage, including
    // the configuration, physical order, supervision kind and exact cost bits.
    pub(super) fn checkpoint_prefix(&self, n: usize) -> CausalLmResult<(String, String)> {
        if n > self.cases.len() {
            return Err("instruction training history is shorter than its snapshot".into());
        }
        let mut ordered: Vec<_> = self.cases.iter().collect();
        ordered.sort_unstable_by_key(|(_, p)| p.index);
        let mut pairs = Vec::with_capacity(n);
        for (digest, p) in ordered.into_iter().take(n) {
            pairs.push(encode_pair(*digest, p)?);
        }
        let raw = serde_json::to_string(&Checkpoint {
            schema: SCHEMA.into(),
            configuration: self.checkpoint_configuration_id(SCHEMA)?,
            pairs,
        })?;
        if raw.len() > Self::MAX_CHECKPOINT_BYTES {
            return Err("instruction pair checkpoint exceeds byte bound".into());
        }
        let pin = id(raw.as_bytes());
        Ok((raw, pin))
    }

    /// Restore only into an empty, identically configured collector. The expected ID
    /// is supplied independently by the caller. No teacher forward is replayed.
    /// Empty v1 collectors are compatible; nonempty v1 observations cannot prove
    /// both physical prompts and must be recollected from their original inputs.
    /// v2 complete choices retain their original scalar costs. Nonempty v2
    /// absolute-answer banks must be recollected, not silently upgraded from rounded means.
    pub fn restore_checkpoint(&mut self, raw: &[u8], expected_id: &str) -> CausalLmResult<()> {
        if !self.cases.is_empty() {
            return Err("instruction fit is not empty".into());
        }
        if raw.len() > Self::MAX_CHECKPOINT_BYTES
            || expected_id.len() != 71
            || id(raw) != expected_id
        {
            return Err("instruction pair checkpoint size or ID mismatch".into());
        }
        let packet: Checkpoint = serde_json::from_slice(raw)?;
        if !matches!(
            packet.schema.as_str(),
            SCHEMA | ROUNDED_SCHEMA | SINGLE_QUERY_SCHEMA
        ) || packet.configuration != self.checkpoint_configuration_id(&packet.schema)?
            || packet.pairs.len() > 64
            || serde_json::to_vec(&packet)? != raw
        {
            return Err(
                "instruction pair checkpoint configuration or canonical encoding mismatch".into(),
            );
        }
        if packet.schema == SINGLE_QUERY_SCHEMA && !packet.pairs.is_empty() {
            return Err("legacy single-query checkpoint cannot identify both ordered prompts; rebuild the collector from the original observations".into());
        }
        let mut staged = Self {
            head: self.head.clone(),
            parent: self.parent.clone(),
            response: self.response.clone(),
            policy: self.policy,
            axis: self.axis.clone(),
            field_tie: self.field_tie.clone(),
            limit: self.limit,
            cases: BTreeMap::new(),
            tie_pairs: 0,
            decisions: 0,
            encoded_bytes: 0,
            concordant_choices: None,
        };
        let cut = f64::from(self.parent.threshold_ticks().unwrap_or(0)) / TICK_SCALE;
        for pair in packet.pairs {
            if packet.schema == ROUNDED_SCHEMA
                && (pair.choice_concordant.is_none() || pair.corrections.is_some())
            {
                return Err("rounded v2 absolute-answer costs cannot recover exact branch differences; rebuild the collector from the original observations".into());
            }
            let rows = pair.rows.map(|r| r.map(number));
            for row in rows {
                validate(row)?;
            }
            let mut precise = [None, None];
            if let Some(terms) = &pair.corrections {
                for (i, per_command) in terms.iter().enumerate() {
                    let mut costs = std::array::from_fn(|_| AnswerCost::default());
                    for (j, branch) in per_command.iter().enumerate() {
                        let parts: Vec<_> = branch.iter().copied().map(number).collect();
                        costs[j] = AnswerCost::from_corrections(rows[i][j + 1], &parts)
                            .ok_or("invalid instruction cost correction")?;
                    }
                    precise[i] = Some(costs);
                }
            }
            let rows = std::array::from_fn(|i| {
                let [score, source, ordinary, response] = rows[i];
                Observation {
                    precise: precise[i].take(),
                    score,
                    source,
                    ordinary,
                    response,
                    cut,
                    alignment: if pair.eligible {
                        self.axis.endpoints[i]
                    } else {
                        0.
                    },
                }
            });
            staged.record_pair(
                pair.query_digest,
                rows,
                pair.answer_lengths.map(usize::from),
                pair.eligible,
                pair.choice_concordant,
            )?;
        }
        *self = staged;
        Ok(())
    }
}
