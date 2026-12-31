// SPDX-License-Identifier: AGPL-3.0-or-later
//! KV context for a single frozen score router. There is deliberately no
//! conversion to a plain context: later blocks' cached K/V already depend on it.
use super::*;
use crate::query_mixture::{
    bounded_spec, check_read_budget, projected_mixture, MetricHistory, ProjectedRouter,
    QuerywiseMixtureForward, QuerywiseMixtureSpec, MAX_VALUES,
};
use st_kernel_contracts::poincare::metric_pair_rows;

mod blend;
mod encoded;
mod query;
pub use blend::QueryGeometryBlendContext;
pub use query::QueryGeometryContext;

impl NativeCausalLmContext {
    // Both routes borrow a fixed score tape for exactly this operation.
    // The calling context owns whatever is needed to score the next suffix.
    pub(in crate::causal_lm) fn prefill_with_pair_scores(
        model: &NativeCausalLm,
        prompt: Vec<usize>,
        max_cache_values: usize,
        layer: usize,
        scores: &[f32],
    ) -> CausalLmResult<Self> {
        let (branch, hidden) = Self::prefill_hidden(
            model,
            &prompt,
            max_cache_values,
            LastBlockWork::Routed { layer, scores },
        )?;
        Self::finish_prefill(model.clone(), prompt, max_cache_values, branch, hidden)
    }

    pub(in crate::causal_lm) fn suffix_with_pair_scores(
        &self,
        ids: &[usize],
        layer: usize,
        scores: &[f32],
    ) -> CausalLmResult<Self> {
        self.routed_suffix(ids, LastBlockWork::Routed { layer, scores })
    }

    fn routed_suffix(&self, ids: &[usize], work: LastBlockWork<'_>) -> CausalLmResult<Self> {
        let (branch, hidden) = Self::suffix_hidden_for(
            &self.model,
            self.max_cache_values,
            self.kv_prefix(),
            ids,
            None,
            work,
        )?;
        let hidden = hidden.ok_or("missing routed suffix output")?;
        let last = if ids.len() == 1 {
            hidden
        } else {
            hidden.gather_rows(&[ids.len() - 1])?
        };
        self.finish_suffix(ids, branch.blocks, self.model.context_readout(&last)?)
    }
}

#[derive(Clone, Debug)]
pub struct NativeCausalLmRouterContext {
    inner: NativeCausalLmContext,
    layer: usize,
    components: usize,
    table: Option<Arc<Vec<f32>>>,
    metric: Option<MetricHistory>,
    last_weights: Vec<f32>,
}

/// Validated dimensions for one immutable fork. Only new queries are routed.
pub struct CausalLmRouterSuffix<'a> {
    parent: &'a NativeCausalLmRouterContext,
    spec: QuerywiseMixtureSpec,
}

fn last_weights(mix: &QuerywiseMixtureForward) -> Vec<f32> {
    last_weights_from(mix.spec(), mix.weights())
}

fn last_weights_from(spec: QuerywiseMixtureSpec, weights: &[f32]) -> Vec<f32> {
    let [_, heads, queries, _, k] = spec.shape();
    let mut last = Vec::with_capacity(heads * k);
    for head in weights.chunks_exact(queries * k) {
        last.extend_from_slice(&head[head.len() - k..]);
    }
    last
}

// Persistent f32 payload, excluding frozen model weights, tokens, logits,
// scalar shape metadata and transient old/new transaction buffers.
fn route_words(
    steps: usize,
    width: usize,
    table: bool,
    metric: Option<&MetricHistory>,
) -> CausalLmResult<usize> {
    let fixed = width * (1 + usize::from(table));
    if let Some(m) = metric {
        let coordinates = product(&[steps, m.width], MAX_VALUES, "cached router coordinates")?;
        Ok(fixed + coordinates + m.raw_gain.len() + 1)
    } else {
        Ok(fixed)
    }
}

fn admit_capacity(
    model: &NativeCausalLm,
    steps: usize,
    route: usize,
    budget: usize,
) -> CausalLmResult<()> {
    let used = model.context_cache_values(steps, budget)?;
    if route > budget - used {
        return Err("KV and router history exceed cache budget".into());
    }
    Ok(())
}

impl NativeCausalLmRouterContext {
    pub(in crate::causal_lm) fn model(&self) -> &NativeCausalLm {
        &self.inner.model
    }

    /// Admit before copying prompt IDs. The score tape is borrowed, never
    /// retained; only the compact shared state and last weights survive.
    pub fn prefill_input_count(
        model: &NativeCausalLm,
        layer: usize,
        router: &ProjectedRouter,
        max_cache_values: usize,
    ) -> CausalLmResult<usize> {
        let spec = router.mixture().spec();
        if spec.shape()[0] != 1 {
            return Err("a router cache requires exactly one sequence".into());
        }
        let steps = model.router(layer, router)?.input_count(true)?;
        let words = route_words(
            steps,
            spec.projection_shape()[2],
            router.table.is_some(),
            router.metric.as_ref(),
        )?;
        admit_capacity(model, steps, words, max_cache_values)?;
        Ok(steps)
    }

    pub fn new(
        model: &NativeCausalLm,
        layer: usize,
        router: &ProjectedRouter,
        prompt: Vec<usize>,
        max_cache_values: usize,
    ) -> CausalLmResult<Self> {
        let steps = Self::prefill_input_count(model, layer, router, max_cache_values)?;
        if prompt.len() != steps {
            return Err("prompt length differs from router time axis".into());
        }
        let mix = router.mixture();
        let inner = NativeCausalLmContext::prefill_with_pair_scores(
            model,
            prompt,
            max_cache_values,
            layer,
            mix.output(),
        )?;
        Ok(Self::from_routed(inner, layer, router))
    }

    fn from_routed(inner: NativeCausalLmContext, layer: usize, router: &ProjectedRouter) -> Self {
        let mix = router.mixture();
        Self {
            inner,
            layer,
            components: mix.spec().shape()[4],
            table: router.table.clone(),
            metric: router.metric.clone(),
            last_weights: last_weights(mix),
        }
    }

    pub fn logit_values(&self) -> &[f32] {
        self.inner.logit_values()
    }

    /// Mixture probabilities `[H,K]` at the most recent query, not attention
    /// weights over the key slots.
    pub fn last_weights(&self) -> &[f32] {
        &self.last_weights
    }

    pub fn token_ids(&self) -> &[usize] {
        self.inner.token_ids()
    }

    pub fn cache_values(&self) -> usize {
        self.inner.cache_values()
            + self.last_weights.len()
            + self.table.as_ref().map_or(0, |t| t.len())
            + self
                .metric
                .as_ref()
                .map_or(0, |m| m.coordinates.len() + m.raw_gain.len() + 1)
    }

    /// The prefix fixes the layer, metric, gain and shared logits. Only
    /// `[Q,D]` coordinates and `[Q,H*2]` unshifted projection logits are new.
    pub fn metric_suffix(&self, added: usize) -> CausalLmResult<CausalLmRouterSuffix<'_>> {
        if self.metric.is_none() {
            return Err("metric suffix requires a metric-pair prefix".into());
        }
        self.plan(added)
    }

    /// For externally supplied scores the caller provides `[H,Q,S,K]` and
    /// `[Q,H*K]`. S includes the prefix. Component order is caller-owned.
    pub fn score_suffix(&self, added: usize) -> CausalLmResult<CausalLmRouterSuffix<'_>> {
        if self.metric.is_some() {
            return Err("use a metric suffix with a metric-pair prefix".into());
        }
        self.plan(added)
    }

    fn plan(&self, added: usize) -> CausalLmResult<CausalLmRouterSuffix<'_>> {
        let m = &self.inner.model;
        let steps = checked_suffix_end(
            m,
            self.inner.tokens.len(),
            added,
            self.inner.max_cache_values,
        )?;
        let heads = m.config.heads;
        let spec = bounded_spec([1, heads, added, steps, self.components])?;
        check_read_budget(spec, m.config.width / heads)?;
        let words = route_words(
            steps,
            self.last_weights.len(),
            self.table.is_some(),
            self.metric.as_ref(),
        )?;
        admit_capacity(m, steps, words, self.inner.max_cache_values)?;
        if let Some(metric) = &self.metric {
            // Work is Q*S*D, not S*S*D. Head expansion is covered by spec.
            if added * steps > 16 * MAX_VALUES / metric.width {
                return Err("cached metric pair work exceeds budget".into());
            }
        }
        Ok(CausalLmRouterSuffix { parent: self, spec })
    }
}

impl CausalLmRouterSuffix<'_> {
    pub fn feature_len(&self) -> usize {
        match &self.parent.metric {
            Some(m) => self.spec.shape()[2] * m.width,
            None => self.spec.len(),
        }
    }

    pub fn projection_len(&self) -> usize {
        self.spec.router_len()
    }

    /// A failed fork leaves the parent and all other branches untouched.
    pub fn forward(
        self,
        ids: &[usize],
        features: &[f32],
        projection: Vec<f32>,
    ) -> CausalLmResult<NativeCausalLmRouterContext> {
        let parent = self.parent;
        let cache = &parent.inner;
        let [_, _, added, steps, _] = self.spec.shape();
        if ids.len() != added
            || features.len() != self.feature_len()
            || projection.len() != self.projection_len()
            || ids.iter().any(|&id| id >= cache.model.config.vocabulary)
        {
            return Err("invalid router suffix inputs".into());
        }
        let mut metric = parent.metric.clone();
        let pairs;
        let components = match &mut metric {
            Some(m) => {
                let mut coords = Vec::with_capacity(steps * m.width);
                coords.extend_from_slice(&m.coordinates);
                coords.extend_from_slice(features);
                let mut scores = vec![0.; self.spec.len()];
                metric_pair_rows(
                    [1, steps, m.width],
                    added,
                    m.curvature,
                    &coords,
                    &m.raw_gain,
                    &mut scores,
                )?;
                m.coordinates = Arc::new(coords);
                pairs = scores;
                &pairs[..]
            }
            None => features,
        };
        let mix = projected_mixture(
            self.spec,
            components,
            projection,
            parent.table.as_ref().map(|v| v.as_slice()),
        )?;
        let inner = cache.suffix_with_pair_scores(ids, parent.layer, mix.output())?;
        Ok(NativeCausalLmRouterContext {
            inner,
            layer: parent.layer,
            components: parent.components,
            table: parent.table.clone(),
            metric,
            last_weights: last_weights(&mix),
        })
    }
}
