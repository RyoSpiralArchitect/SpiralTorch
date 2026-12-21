// SPDX-License-Identifier: AGPL-3.0-or-later
use super::*;
use crate::causal_lm::query_geometry::{QueryHistory, QueryPass};

impl NativeCausalLmRouterContext {
    /// Caller has admitted the combined KV, chart and policy budget.
    pub(in crate::causal_lm) fn prefill_encoded(
        gate: &QueryGeometryRouter,
        prompt: Vec<usize>,
        budget: usize,
        metric: MetricHistory,
    ) -> CausalLmResult<(Self, Arc<QueryHistory>)> {
        let pass = QueryPass::encoded(gate, [1, prompt.len()], None, false, metric)?;
        Self::prefill_gate(gate, prompt, budget, pass)
    }

    pub(in crate::causal_lm) fn prefill_gate(
        gate: &QueryGeometryRouter,
        prompt: Vec<usize>,
        budget: usize,
        mut pass: QueryPass,
    ) -> CausalLmResult<(Self, Arc<QueryHistory>)> {
        let model = &gate.model;
        let layer = gate.config.layer;
        let (branch, hidden) = NativeCausalLmContext::prefill_hidden(
            model,
            &prompt,
            budget,
            LastBlockWork::Query {
                layer,
                pass: &mut pass,
            },
        )?;
        let inner = NativeCausalLmContext::finish_prefill(
            (**model).clone(),
            prompt,
            budget,
            branch,
            hidden,
        )?;
        Ok((
            Self::from_routed(inner, layer, pass.tape()?),
            Arc::new(pass.next),
        ))
    }
}

impl CausalLmRouterSuffix<'_> {
    pub(in crate::causal_lm) fn append_encoded(
        self,
        gate: &QueryGeometryRouter,
        previous: &Arc<QueryHistory>,
        ids: &[usize],
        coordinates: &[f32],
    ) -> CausalLmResult<(NativeCausalLmRouterContext, Arc<QueryHistory>)> {
        let parent = self.parent;
        let [_, _, added, steps, _] = self.spec.shape();
        if ids.len() != added || coordinates.len() != self.feature_len() {
            return Err("metric policy suffix length mismatch".into());
        }
        let mut metric = parent.metric.clone().ok_or("missing encoded prefix")?;
        let mut joined = Vec::with_capacity(steps * metric.width);
        joined.extend_from_slice(&metric.coordinates);
        joined.extend_from_slice(coordinates);
        metric.coordinates = Arc::new(joined);
        let pass = QueryPass::encoded(gate, [1, added], Some(previous.clone()), false, metric)?;
        self.append_gate(ids, pass)
    }

    pub(in crate::causal_lm) fn append_gate(
        self,
        ids: &[usize],
        mut pass: QueryPass,
    ) -> CausalLmResult<(NativeCausalLmRouterContext, Arc<QueryHistory>)> {
        let parent = self.parent;
        let layer = parent.layer;
        let inner = parent.inner.routed_suffix(
            ids,
            LastBlockWork::Query {
                layer,
                pass: &mut pass,
            },
        )?;
        Ok((
            NativeCausalLmRouterContext::from_routed(inner, layer, pass.tape()?),
            Arc::new(pass.next),
        ))
    }
}
