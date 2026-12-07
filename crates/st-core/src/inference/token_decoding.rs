//! Bounded token selection shared by native clients, without a framework or RNG owner.
//! Raw-logit top-k precedes control; nucleus filtering follows control. Ties use token ID.

use super::generation_control::{
    decoding_probabilities, zspace_entropy, CandidateRepression, CandidateScope,
    ResolvedZSpaceGenerationControlConfig, ZSpaceGenerationControlConfig,
    ZSPACE_GENERATION_CONTROL_CONTRACT_VERSION,
};
use serde::{Deserialize, Serialize};
#[path = "token_shortlist.rs"]
mod shortlist;
use shortlist::{best_id, raw_shortlist, raw_top_k};

pub type DecodingResult<T> = Result<T, Box<dyn std::error::Error + Send + Sync>>;
pub const MAX_VOCABULARY: usize = 1_048_576;
pub const MAX_HISTORY: usize = 16_384;
// One prefix-table pass, one history pass (at most two comparisons per token each),
// then one indexed lookup per candidate. Keep the existing work ceiling as a static guard.
const _: () = assert!(4 * MAX_HISTORY + MAX_VOCABULARY <= 16_777_216);

#[derive(Clone, Copy, Debug, Default, Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum TokenSelection {
    #[default]
    Greedy,
    Sample,
}

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum TokenDistribution {
    Softmax {
        temperature: f64,
    },
    #[serde(rename = "zspace")]
    ZSpace {
        config: ZSpaceGenerationControlConfig,
    },
}

impl Default for TokenDistribution {
    fn default() -> Self {
        Self::Softmax { temperature: 1.0 }
    }
}

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
#[serde(default, deny_unknown_fields)]
pub struct TokenDecodingConfig {
    pub selection: TokenSelection,
    pub distribution: TokenDistribution,
    pub top_k: Option<usize>,
    pub top_p: f64,
}

impl Default for TokenDecodingConfig {
    fn default() -> Self {
        Self {
            selection: TokenSelection::Greedy,
            distribution: TokenDistribution::default(),
            top_k: None,
            top_p: 1.0,
        }
    }
}

impl TokenDecodingConfig {
    /// Admission before a client copies history or computes logits.
    pub fn validate(&self, vocabulary: usize, history_length: usize) -> DecodingResult<()> {
        if vocabulary == 0 || vocabulary > MAX_VOCABULARY || history_length > MAX_HISTORY {
            return Err("token decoding vocabulary or history exceeds budget".into());
        }
        let candidates = self.top_k.unwrap_or(vocabulary);
        if candidates == 0 || candidates > vocabulary {
            return Err("top_k must be in 1..=vocabulary or null".into());
        }
        if !self.top_p.is_finite() || self.top_p <= 0.0 || self.top_p > 1.0 {
            return Err("top_p must be finite in (0, 1]".into());
        }
        match &self.distribution {
            TokenDistribution::Softmax { temperature } => {
                if !temperature.is_finite() || *temperature <= 0.0 {
                    return Err("temperature must be finite and positive".into());
                }
            }
            TokenDistribution::ZSpace { config } => {
                config.resolve()?;
            }
        }
        Ok(())
    }
}

#[derive(Clone, Debug, Serialize, PartialEq)]
pub struct TokenDecision {
    pub token_id: usize,
    /// Probability under the final filtered distribution, not a greedy likelihood.
    pub probability: f64,
    pub entropy: f64,
    pub control_entropy: f64,
    pub effective_temperature: f64,
    pub raw_top_token: usize,
    pub controlled_top_token: usize,
    pub pre_nucleus_candidates: usize,
    pub candidates: usize,
    pub zspace_contract: Option<&'static str>,
}

#[derive(Clone, Debug)]
pub struct TokenCandidates {
    // Private to preserve the validated, sorted and normalized distribution.
    ids: Box<[usize]>,
    probabilities: Box<[f64]>,
    report: TokenDecision,
}

impl TokenCandidates {
    pub fn token_ids(&self) -> &[usize] {
        &self.ids
    }
    pub fn probabilities(&self) -> &[f64] {
        &self.probabilities
    }
    pub fn greedy(&self) -> TokenDecision {
        self.decision(0)
    }
    /// Uniform belongs to the caller's sealed RNG policy. Zero-mass tokens are never selected.
    pub fn sample(&self, uniform: f64) -> DecodingResult<TokenDecision> {
        Ok(self.decision(sample_index(&self.probabilities, uniform)?))
    }
    fn decision(&self, index: usize) -> TokenDecision {
        let mut report = self.report.clone();
        report.token_id = self.ids[index];
        report.probability = self.probabilities[index];
        report
    }
}

fn sample_index(probabilities: &[f64], uniform: f64) -> DecodingResult<usize> {
    if !uniform.is_finite() || !(0.0..1.0).contains(&uniform) {
        return Err("sampling uniform must be finite in [0, 1)".into());
    }
    let mut cumulative = 0.0;
    for (i, &probability) in probabilities.iter().enumerate() {
        cumulative += probability;
        if uniform < cumulative {
            return Ok(i);
        }
    }
    Ok(probabilities.len() - 1)
}

fn validate_inputs<T: Into<f64> + Copy>(
    logits: &[T],
    history: &[usize],
    config: &TokenDecodingConfig,
) -> DecodingResult<()> {
    config.validate(logits.len(), history.len())?;
    if logits.iter().any(|&v| !v.into().is_finite()) || history.iter().any(|&id| id >= logits.len())
    {
        return Err("token decoding requires finite logits and in-vocabulary history".into());
    }
    Ok(())
}

/// Select only the ID. Ordinary greedy softmax keeps its raw maximum for every
/// admitted temperature/top-k/top-p. Controlled greedy uses the same candidate
/// penalties as sampling. Ambiguous numeric cases retain the exact full-projection errors.
pub fn greedy_token_id_f32(
    logits: &[f32],
    history: &[usize],
    config: &TokenDecodingConfig,
) -> DecodingResult<usize> {
    if config.selection != TokenSelection::Greedy {
        return Err("greedy token ID requires greedy selection".into());
    }
    validate_inputs(logits, history, config)?;
    let TokenDistribution::ZSpace { config: control } = &config.distribution else {
        return Ok(best_id(logits));
    };
    if let Some(id) = controlled_greedy(
        logits,
        history,
        &control.resolve()?,
        config.top_k.unwrap_or(logits.len()),
    ) {
        return Ok(id);
    }
    Ok(prepare_token_candidates_f32(logits, history, config)?
        .greedy()
        .token_id)
}

fn controlled_greedy(
    logits: &[f32],
    history: &[usize],
    config: &ResolvedZSpaceGenerationControlConfig,
    k: usize,
) -> Option<usize> {
    let scale = config.softmax_config().greedy_scale_ceiling(k)?;
    let history = control_history(history, config);
    let only = (k == 1).then(|| best_id(logits));
    let scope = only.map_or(CandidateScope::Many, |id| CandidateScope::One(id as u64));
    let transform = CandidateRepression::new(&history, config, scope);
    let mut best = None;
    let mut largest_abs = 0.0_f64;
    let mut consider = |id: usize| {
        let (adjusted, _, _) = transform.adjust(id as u64, f64::from(logits[id])).ok()?;
        if best.is_none_or(|(v, i)| adjusted > v || (adjusted == v && id < i)) {
            best = Some((adjusted, id));
        }
        largest_abs = largest_abs.max(adjusted.abs());
        Some(())
    };
    if let Some(id) = only {
        consider(id)?;
    } else if k == logits.len() {
        for id in 0..logits.len() {
            consider(id)?;
        }
    } else {
        for id in raw_shortlist(logits, k) {
            consider(id)?;
        }
    }
    // At any certified scale the best adjusted score has maximal scaled score,
    // hence weight exp(0)=1 and positive mass. Every valid nucleus retains it.
    // With at most MAX_VOCABULARY weights in [0,1], neither sum can overflow.
    if (largest_abs * scale).is_finite() {
        best.map(|(_, id)| id)
    } else {
        None
    }
}

fn control_history(history: &[usize], config: &ResolvedZSpaceGenerationControlConfig) -> Vec<u64> {
    let tail = config.repression_window.max(config.ngram_window);
    history[history.len().saturating_sub(tail)..]
        .iter()
        .map(|&id| id as u64)
        .collect()
}

/// Sample the exact filtered distribution without constructing a diagnostic report.
/// The caller owns the uniform: supplying it never advances a second RNG here.
pub fn sample_token_id_f32(
    logits: &[f32],
    history: &[usize],
    config: &TokenDecodingConfig,
    uniform: f64,
) -> DecodingResult<usize> {
    if config.selection != TokenSelection::Sample {
        return Err("sampled token ID requires sample selection".into());
    }
    let pool = prepare_filtered(logits, history, config, |_| Ok(()))?;
    Ok(pool.ids[sample_index(&pool.probabilities, uniform)?])
}

/// Native model logits need not be copied into a vocabulary-sized f64 vector.
/// Probability arithmetic still uses f64 and the same ranked reduction order.
pub fn prepare_token_candidates_f32(
    logits: &[f32],
    history: &[usize],
    config: &TokenDecodingConfig,
) -> DecodingResult<TokenCandidates> {
    prepare(logits, history, config)
}

pub fn prepare_token_candidates(
    logits: &[f64],
    history: &[usize],
    config: &TokenDecodingConfig,
) -> DecodingResult<TokenCandidates> {
    prepare(logits, history, config)
}

fn prepare<T: Into<f64> + Copy + PartialOrd>(
    logits: &[T],
    history: &[usize],
    config: &TokenDecodingConfig,
) -> DecodingResult<TokenCandidates> {
    let pool = prepare_filtered(logits, history, config, |p| Ok(zspace_entropy(p)?))?;
    let report = TokenDecision {
        token_id: pool.ids[0],
        probability: pool.probabilities[0],
        entropy: zspace_entropy(&pool.probabilities)?,
        control_entropy: pool.observation,
        effective_temperature: pool.effective_temperature,
        raw_top_token: pool.raw_top_token,
        controlled_top_token: pool.controlled_top_token,
        pre_nucleus_candidates: pool.pre_nucleus_candidates,
        candidates: pool.ids.len(),
        zspace_contract: pool.zspace_contract,
    };
    Ok(TokenCandidates {
        ids: pool.ids.into_boxed_slice(),
        probabilities: pool.probabilities.into_boxed_slice(),
        report,
    })
}

struct Filtered<O> {
    ids: Vec<usize>,
    probabilities: Vec<f64>,
    observation: O,
    effective_temperature: f64,
    raw_top_token: usize,
    controlled_top_token: usize,
    pre_nucleus_candidates: usize,
    zspace_contract: Option<&'static str>,
}

fn prepare_filtered<T: Into<f64> + Copy + PartialOrd, O>(
    logits: &[T],
    history: &[usize],
    config: &TokenDecodingConfig,
    observe: impl FnOnce(&[f64]) -> DecodingResult<O>,
) -> DecodingResult<Filtered<O>> {
    validate_inputs(logits, history, config)?;
    let mut ids = raw_top_k(logits, config.top_k.unwrap_or(logits.len()));
    let raw_top_token = ids[0];
    let (adjusted, mut probabilities, effective_temperature, zspace_contract) =
        match &config.distribution {
            TokenDistribution::Softmax { temperature } => {
                let maximum = logits[raw_top_token].into();
                let mut weights: Vec<_> = ids
                    .iter()
                    .map(|&id| {
                        let v = logits[id].into();
                        let delta = v - maximum;
                        let scaled = if delta.is_infinite() && *temperature >= 1.0 {
                            v / temperature - maximum / temperature
                        } else {
                            delta / temperature
                        };
                        scaled.exp()
                    })
                    .collect();
                let total: f64 = weights.iter().sum();
                for value in &mut weights {
                    *value /= total;
                }
                (None, weights, *temperature, None)
            }
            TokenDistribution::ZSpace { config } => {
                let resolved = config.resolve()?;
                let history = control_history(history, &resolved);
                let scope = CandidateScope::from_ids(ids.iter().map(|&id| id as u64));
                let transform = CandidateRepression::new(&history, &resolved, scope);
                let adjusted = ids
                    .iter()
                    .map(|&id| transform.adjust(id as u64, logits[id].into()).map(|x| x.0))
                    .collect::<Result<Vec<_>, _>>()?;
                let (probabilities, temperature) =
                    decoding_probabilities(&adjusted, resolved.softmax_config())?;
                (
                    Some(adjusted),
                    probabilities,
                    temperature,
                    Some(ZSPACE_GENERATION_CONTROL_CONTRACT_VERSION),
                )
            }
        };
    if probabilities.iter().any(|p| !p.is_finite() || *p < 0.0) {
        return Err("token distribution produced invalid probabilities".into());
    }
    // Reports measure this before adjusted ranking. ID-only selection does not observe it.
    let observation = observe(&probabilities)?;
    let pre_nucleus_candidates = ids.len();
    if let Some(adjusted) = adjusted {
        let mut order: Vec<_> = (0..ids.len()).collect();
        order.sort_unstable_by(|&a, &b| {
            adjusted[b]
                .partial_cmp(&adjusted[a])
                .unwrap()
                .then(ids[a].cmp(&ids[b]))
        });
        ids = order.iter().map(|&i| ids[i]).collect();
        probabilities = order.iter().map(|&i| probabilities[i]).collect();
    }
    let controlled_top_token = ids[0];
    let mut kept = 0;
    let mut mass = 0.0;
    for i in 0..ids.len() {
        if probabilities[i] == 0.0 {
            continue;
        }
        mass += probabilities[i];
        ids[kept] = ids[i];
        probabilities[kept] = probabilities[i];
        kept += 1;
        if config.top_p < 1.0 && mass >= config.top_p {
            break;
        }
    }
    if !mass.is_finite() || mass <= 0.0 {
        return Err("token distribution has no positive finite mass".into());
    }
    ids.truncate(kept);
    probabilities.truncate(kept);
    for p in &mut probabilities {
        *p /= mass;
    }
    Ok(Filtered {
        ids,
        probabilities,
        observation,
        effective_temperature,
        raw_top_token,
        controlled_top_token,
        pre_nucleus_candidates,
        zspace_contract,
    })
}

#[cfg(test)]
#[path = "token_decoding_tests.rs"]
mod tests;

#[cfg(test)]
#[path = "controlled_greedy_tests.rs"]
mod controlled_greedy_tests;
