//! Store only the declared output columns and the partition of the original, full vocabulary.
//! The declaration is a training storage choice, never a decoding mask or a source of labels.
use super::{Case, CausalLmResult, Sum, MAX_COLUMNS};
use crate::causal_lm::Tensor;
use serde::Serialize;
use std::sync::Arc;

const DEFAULT_SCORES: usize = crate::causal_lm::NativeCausalLmSpanCommandFit::DEFAULT_VOCAB_SCORES;
const MAX_COMPACT_SCORES: usize = 1 << 25;

#[cfg(test)]
#[path = "span_delegate_storage_tests.rs"]
mod tests;

#[derive(Default)]
pub(crate) enum CapturePlan {
    #[default]
    Dense,
    Declared {
        ids: Arc<[usize]>,
        max_scores: usize,
    },
}
impl CapturePlan {
    pub(crate) fn declared(
        raw: &[usize],
        vocab: usize,
        budget: Option<usize>,
    ) -> CausalLmResult<Self> {
        let limit = budget.unwrap_or(DEFAULT_SCORES);
        if !(1..=MAX_COLUMNS).contains(&raw.len())
            || !(1..=DEFAULT_SCORES).contains(&vocab)
            || !(vocab..=MAX_COMPACT_SCORES).contains(&limit)
            || raw.iter().any(|&id| id >= vocab)
        {
            return Err(
                "invalid delegate output declaration or full-vocabulary work budget".into(),
            );
        }
        let mut ids = raw.to_vec();
        ids.sort_unstable();
        if ids.windows(2).any(|v| v[0] == v[1]) {
            return Err("duplicate declared output column".into());
        }
        Ok(Self::Declared {
            ids: ids.into(),
            max_scores: limit,
        })
    }
    pub(crate) fn max_scores(&self) -> usize {
        match self {
            Self::Dense => DEFAULT_SCORES,
            Self::Declared { max_scores, .. } => *max_scores,
        }
    }
    pub(crate) fn check_targets(&self, targets: &[usize]) -> CausalLmResult<()> {
        if let Self::Declared { ids, .. } = self {
            if targets.iter().any(|t| ids.binary_search(t).is_err()) {
                return Err("training target is outside the declared output support".into());
            }
        }
        Ok(())
    }
    pub(crate) fn check_collection(&self, cases: &[Case], targets: &[usize]) -> CausalLmResult<()> {
        self.check_targets(targets)?;
        // The bank is shared by Bias and HiddenAffine. Only the proposal
        // knows the feature width and therefore the parameter count.
        let count = cases
            .iter()
            .flat_map(|c| c.decisions.iter().map(|d| d.target))
            .chain(targets.iter().copied())
            .collect::<std::collections::BTreeSet<_>>()
            .len();
        if count > MAX_COLUMNS {
            return Err("delegate response support exceeds training bounds".into());
        }
        Ok(())
    }
    pub(crate) fn capture(&self, row: Tensor) -> CausalLmResult<CapturedOutput> {
        match self {
            Self::Dense => Ok(CapturedOutput::Dense(row)),
            Self::Declared { ids, .. } => {
                let z = row.data();
                let normalizer = FullPartition::from_row(z)?;
                let columns = ids
                    .iter()
                    .map(|&id| z.get(id).copied().ok_or("bad declared logit shape"))
                    .collect::<Result<Box<[_]>, _>>()?;
                Ok(CapturedOutput::Compact {
                    vocab: z.len(),
                    ids: Arc::clone(ids),
                    columns,
                    normalizer,
                })
            }
        }
    }
}

#[derive(Clone, Copy)]
pub(crate) struct FullPartition {
    high: f64,
    total: f64,
}
impl FullPartition {
    fn from_row(z: &[f32]) -> CausalLmResult<Self> {
        if z.is_empty() || z.iter().any(|v| !v.is_finite()) {
            return Err("invalid frozen base logits".into());
        }
        let high = f64::from(z.iter().copied().fold(f32::NEG_INFINITY, f32::max));
        let mut den = Sum::default();
        for &v in z {
            den.add(libm::exp(f64::from(v) - high))
        }
        Ok(Self {
            high,
            total: den.value(),
        })
    }
    pub(crate) fn mass(&self, z: f32) -> f64 {
        libm::exp(f64::from(z) - self.high) / self.total
    }
    #[cfg(test)]
    pub(crate) fn nll(&self, z: f32) -> f64 {
        self.terms(z, 0.).into_iter().sum()
    }
    pub(crate) fn terms(&self, z: f32, log_mass_change: f64) -> [f64; 4] {
        [
            self.high,
            -f64::from(z),
            libm::log(self.total),
            log_mass_change,
        ]
    }
}

pub(crate) enum CapturedOutput {
    Dense(Tensor),
    Compact {
        vocab: usize,
        ids: Arc<[usize]>,
        columns: Box<[f32]>,
        normalizer: FullPartition,
    },
}
impl From<Tensor> for CapturedOutput {
    fn from(row: Tensor) -> Self {
        Self::Dense(row)
    }
}
impl CapturedOutput {
    pub(crate) fn vocabulary(&self) -> usize {
        match self {
            Self::Dense(t) => t.data().len(),
            Self::Compact { vocab, .. } => *vocab,
        }
    }
    pub(crate) fn project(&self, support: &[usize]) -> CausalLmResult<(Vec<f32>, FullPartition)> {
        match self {
            Self::Dense(t) => {
                let row = t.data();
                let p = FullPartition::from_row(row)?;
                let v = support
                    .iter()
                    .map(|&id| row.get(id).copied().ok_or("bad output support"))
                    .collect::<Result<_, _>>()?;
                Ok((v, p))
            }
            Self::Compact {
                ids,
                columns,
                normalizer,
                ..
            } => {
                let v = support
                    .iter()
                    .map(|id| {
                        ids.binary_search(id)
                            .map(|i| columns[i])
                            .map_err(|_| "missing declared logit")
                    })
                    .collect::<Result<_, _>>()?;
                Ok((v, *normalizer))
            }
        }
    }
}

#[derive(Debug, Serialize)]
pub struct CausalLmDelegateStorageReport {
    pub schema: &'static str,
    pub capture: &'static str,
    pub declared_output_ids: Option<Vec<usize>>,
    pub answers: usize,
    pub decisions: usize,
    pub vocabulary: usize,
    pub full_vocab_scores: usize,
    pub max_vocab_scores: usize,
    pub hidden_f32: usize,
    pub logits_f32: usize,
    pub normalizer_f64: usize,
    pub retained_numeric_bytes: usize,
}
pub(crate) fn report(
    cases: &[Case],
    vocab: usize,
    plan: &CapturePlan,
) -> CausalLmDelegateStorageReport {
    let (mut dec, mut hidden, mut logits, mut norms) = (0, 0, 0, 0);
    for d in cases.iter().flat_map(|c| &c.decisions) {
        dec += 1;
        hidden += d.hidden.len();
        match &d.logits {
            CapturedOutput::Dense(z) => logits += z.data().len(),
            CapturedOutput::Compact { columns, .. } => {
                logits += columns.len();
                norms += 2;
            }
        }
    }
    let (capture, ids) = match plan {
        CapturePlan::Dense => ("full_rows", None),
        CapturePlan::Declared { ids, .. } => ("declared_columns", Some(ids.to_vec())),
    };
    CausalLmDelegateStorageReport {
        schema: "spiraltorch.delegate_response_storage.v1",
        capture,
        declared_output_ids: ids,
        answers: cases.len(),
        decisions: dec,
        vocabulary: vocab,
        full_vocab_scores: vocab * dec,
        max_vocab_scores: plan.max_scores(),
        hidden_f32: hidden,
        logits_f32: logits,
        normalizer_f64: norms,
        retained_numeric_bytes: 4 * (hidden + logits) + 8 * norms,
    }
}
