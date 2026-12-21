// SPDX-License-Identifier: AGPL-3.0-or-later
use super::*;
use crate::causal_lm::query_geometry::{QueryHistory, QueryPass};
use crate::causal_lm::QueryScoreBasis;

/// Tokens are the only append input. Neither the frozen gate nor its history
/// can be switched independently of the K/V that they produced.
#[derive(Clone, Debug)]
pub struct QueryGeometryContext {
    inner: NativeCausalLmContext,
    gate: QueryGeometryRouter,
    history: Arc<QueryHistory>,
    last: Vec<f32>,
}

impl QueryGeometryRouter {
    fn fixed_values(&self) -> usize {
        // Four scalars, optional signed source, optional energy gate flag,
        // parameters and [H,2] last probabilities. Preserve legacy budgets.
        4 + usize::from(self.score_basis() != QueryScoreBasis::Metric)
            + usize::from(self.self_bias() != 0.)
            + usize::from(self.uses_innovation_energy())
            + self.parameters().len()
            + 2 * self.model.config.heads
    }

    fn admit(&self, added: usize, steps: usize, budget: usize) -> CausalLmResult<()> {
        self.spec([1, added], steps)?;
        let history = product(
            &[steps, self.model.config.heads, self.source_width()],
            MAX_VALUES,
            "query geometry history",
        )?;
        let words = history + self.model.config.width + self.fixed_values();
        admit_capacity(&self.model, steps, words, budget)
    }

    pub fn prefill_count(&self, count: usize, budget: usize) -> CausalLmResult<usize> {
        self.model.context_prefill_count(count, budget)?;
        self.admit(count, count, budget)?;
        Ok(count)
    }

    pub fn prefill(
        &self,
        prompt: Vec<usize>,
        budget: usize,
    ) -> CausalLmResult<QueryGeometryContext> {
        let n = self.prefill_count(prompt.len(), budget)?;
        let mut pass = QueryPass::new(self, [1, n], None, false)?;
        let (branch, hidden) = NativeCausalLmContext::prefill_hidden(
            &self.model,
            &prompt,
            budget,
            LastBlockWork::Query {
                layer: self.config.layer,
                pass: &mut pass,
            },
        )?;
        let inner = NativeCausalLmContext::finish_prefill(
            (*self.model).clone(),
            prompt,
            budget,
            branch,
            hidden,
        )?;
        QueryGeometryContext::finish(inner, self, pass)
    }
}

impl QueryGeometryContext {
    fn finish(
        inner: NativeCausalLmContext,
        gate: &QueryGeometryRouter,
        pass: QueryPass,
    ) -> CausalLmResult<Self> {
        let last = last_weights(pass.tape()?.mixture());
        Ok(Self {
            inner,
            gate: gate.clone(),
            history: Arc::new(pass.next),
            last,
        })
    }

    pub fn token_ids(&self) -> &[usize] {
        self.inner.token_ids()
    }
    pub fn last_weights(&self) -> &[f32] {
        &self.last
    }
    pub fn logit_values(&self) -> &[f32] {
        self.inner.logit_values()
    }
    pub fn cache_values(&self) -> usize {
        self.inner.cache_values() + self.history.values() + self.gate.fixed_values()
    }

    pub fn suffix_input_count(&self, added: usize) -> CausalLmResult<usize> {
        let budget = self.inner.max_cache_values;
        let steps = checked_suffix_end(&self.inner.model, self.token_ids().len(), added, budget)?;
        self.gate.admit(added, steps, budget)?;
        Ok(added)
    }

    pub fn with_suffix(&self, ids: &[usize]) -> CausalLmResult<Self> {
        let n = self.suffix_input_count(ids.len())?;
        let mut pass = QueryPass::new(&self.gate, [1, n], Some(self.history.clone()), false)?;
        let inner = self.inner.routed_suffix(
            ids,
            LastBlockWork::Query {
                layer: self.gate.config.layer,
                pass: &mut pass,
            },
        )?;
        Self::finish(inner, &self.gate, pass)
    }
}
