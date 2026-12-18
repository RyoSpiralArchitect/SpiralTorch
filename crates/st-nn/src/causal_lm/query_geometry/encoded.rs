// SPDX-License-Identifier: AGPL-3.0-or-later
//! Policy-only transfer: replay the same Q innovation gate, but replace both
//! pair scores with the encoder's shared embedding coordinates.
use super::*;
use crate::query_mixture::{MetricHistory, MetricPairPlan};
use st_kernel_contracts::poincare::metric_pair_rows;

impl QueryGeometryRouter {
    /// Replace the learned rows without copying or changing the decoder.
    pub(in crate::causal_lm) fn with_policy_rows(&self, rows: Vec<f32>) -> CausalLmResult<Self> {
        if rows.len() != self.parameters.len() || !rows.iter().all(|v| v.is_finite()) {
            return Err("invalid restored query policy".into());
        }
        Ok(Self {
            parameters: Arc::new(rows),
            ..self.clone()
        })
    }

    pub(in crate::causal_lm) fn policy_for(
        &self,
        model: &Arc<NativeCausalLm>,
        layer: usize,
    ) -> CausalLmResult<Self> {
        let c = &model.config;
        if self.config.layer != layer
            || self.model.config.heads != c.heads
            || self.model.config.width != c.width
        {
            return Err("query policy requires the same layer, heads and decoder width".into());
        }
        // Keep a valid gate snapshot, but rebind it to the local decoder.
        // The encoded pass reads only the feature mode, decay and affine
        // rows. The donor's score controls never enter either metric.
        Ok(Self {
            model: model.clone(),
            self_bias: 0.,
            ..self.clone()
        })
    }

    pub(in crate::causal_lm) fn policy_cache_values(&self) -> usize {
        // Four stored scalars, parameters, and the previous mean per head.
        self.parameters.len() + 4 + self.model.config.width
    }
}

impl QueryPass {
    fn gate_only(
        gate: &QueryGeometryRouter,
        shape: [usize; 2],
        previous: Option<Arc<QueryHistory>>,
        train: bool,
    ) -> CausalLmResult<Self> {
        if let Some(old) = &previous {
            if shape[0] != 1
                || train
                || !old.sources.is_empty()
                || old.mean.len() != gate.model.config.width
            {
                return Err("invalid cached metric policy history".into());
            }
        }
        Self::new(gate, shape, previous, train)
    }

    pub(in crate::causal_lm) fn encoded(
        gate: &QueryGeometryRouter,
        shape: [usize; 2],
        previous: Option<Arc<QueryHistory>>,
        train: bool,
        metric: MetricHistory,
    ) -> CausalLmResult<Self> {
        let mut pass = Self::gate_only(gate, shape, previous, train)?;
        let [b, h, _, s, _] = pass.spec.shape();
        if metric.raw_gain.len() != h
            || metric.width == 0
            || product(
                &[b, s, metric.width],
                MAX_VALUES,
                "metric policy coordinates",
            )? != metric.coordinates.len()
        {
            return Err("invalid metric policy coordinates or gains".into());
        }
        pass.encoded = Some(EncodedScores::Metric(metric));
        Ok(pass)
    }

    pub(in crate::causal_lm) fn product_scores(
        gate: &QueryGeometryRouter,
        shape: [usize; 2],
        previous: Option<Arc<QueryHistory>>,
        train: bool,
        scores: Vec<f32>,
    ) -> CausalLmResult<Self> {
        let mut pass = Self::gate_only(gate, shape, previous, train)?;
        if scores.len() != pass.spec.len() {
            return Err("invalid metric product scores".into());
        }
        pass.encoded = Some(EncodedScores::Product(scores));
        Ok(pass)
    }

    pub(super) fn encoded_tape(
        spec: QuerywiseMixtureSpec,
        metric: MetricHistory,
        logits: Vec<f32>,
    ) -> CausalLmResult<ProjectedRouter> {
        let [b, h, q, s, _] = spec.shape();
        if q == s {
            let plan = MetricPairPlan::new([b, h, s, metric.width], metric.curvature)?;
            return Ok(plan.project_history(metric, logits)?);
        }
        // Append: only Q*S rows of scores. The earlier keys already have
        // their coordinates; the per-head Q source history is not needed.
        let mut pairs = vec![0.; spec.len()];
        metric_pair_rows(
            [b, s, metric.width],
            q,
            metric.curvature,
            &metric.coordinates,
            &metric.raw_gain,
            &mut pairs,
        )?;
        let mut router = ProjectedRouter::new(spec, &pairs, logits, None)?;
        router.metric = Some(metric);
        Ok(router)
    }

    pub(in crate::causal_lm) fn policy_gradients(&self, seed: &[f32]) -> CausalLmResult<Vec<f32>> {
        Ok(self.pullback(seed)?.gradients)
    }
}
