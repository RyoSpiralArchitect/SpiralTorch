// SPDX-License-Identifier: AGPL-3.0-or-later
use super::{
    projected_mixture, sum_for_shared_logits, MixtureError, QuerywiseMixtureForward,
    QuerywiseMixtureSpec, QuerywiseProjectionVjp, MAX_VALUES,
};
use st_kernel_contracts::{
    attention::{attention_key_lag_reference, AttentionError, AttentionMask, AttentionSpec},
    sgd::{SgdError, SgdStep},
};
use std::sync::Arc;
use thiserror::Error;

#[cfg(test)]
mod tests;

#[derive(Debug, Error)]
pub enum RouterError {
    #[error(transparent)]
    Mixture(#[from] MixtureError),
    #[error(transparent)]
    Attention(#[from] AttentionError),
    #[error(transparent)]
    Sgd(#[from] SgdError),
    #[error("causal router exceeds the input or attention work budget")]
    Budget,
    #[error("nonzero learning rate is too small for f32")]
    RateUnderflow,
}

/// Immutable router snapshot. A gradient retains the table and optional
/// metric inputs, not the (much larger) mixture tape.
#[derive(Clone, Debug)]
pub struct ProjectedRouter {
    mix: Arc<QuerywiseMixtureForward>,
    pub(crate) table: Option<Arc<Vec<f32>>>,
    pub(crate) metric: Option<super::MetricHistory>,
}

pub(crate) fn check_read_budget(
    spec: QuerywiseMixtureSpec,
    head_dim: usize,
) -> Result<(), RouterError> {
    let [b, h, q, s, _] = spec.shape();
    if head_dim == 0 {
        return Err(AttentionError::Shape.into());
    }
    // All axes are positive and bounded by the validated mixture product.
    if spec.len() > MAX_VALUES
        || b * h * q.max(s) > MAX_VALUES / head_dim
        || spec.output_len() > (16 * MAX_VALUES) / head_dim
    {
        return Err(RouterError::Budget);
    }
    Ok(())
}

impl ProjectedRouter {
    pub fn new(
        spec: QuerywiseMixtureSpec,
        components: &[f32],
        projection: Vec<f32>,
        shared_logits: Option<Vec<f32>>,
    ) -> Result<Self, MixtureError> {
        let mix = projected_mixture(spec, components, projection, shared_logits.as_deref())?;
        Ok(Self {
            mix: Arc::new(mix),
            table: shared_logits.map(Arc::new),
            metric: None,
        })
    }

    pub(crate) fn with_self_bias(
        spec: QuerywiseMixtureSpec,
        components: &[f32],
        projection: &[f32],
        bias: f32,
    ) -> Result<Self, MixtureError> {
        let mix = QuerywiseMixtureForward::from_projection_with_self_bias(
            spec, components, projection, bias,
        )?;
        Ok(Self {
            mix: Arc::new(mix),
            table: None,
            metric: None,
        })
    }

    pub fn mixture(&self) -> &QuerywiseMixtureForward {
        &self.mix
    }

    /// Pull back a seed on the mixed scores, before any attention operation.
    pub fn backward(&self, seed: &[f32]) -> Result<RouterGradients, MixtureError> {
        Ok(self.gradients(self.mix.backward_projection(seed)?))
    }

    pub(crate) fn gradients(&self, local: QuerywiseProjectionVjp) -> RouterGradients {
        RouterGradients {
            spec: self.mix.spec(),
            table: self.table.clone(),
            metric: self.metric.clone(),
            local,
        }
    }

    /// Validate `[B,H,Q,D]` and `[B,H,S,D]` sizes before copying client buffers.
    /// The caller supplies causal features; masking cannot undo future leakage
    /// in the construction of the scores, projection or Q/K/V.
    pub fn causal_plan(
        &self,
        head_dim: usize,
        query_offset: usize,
        key_lag: usize,
    ) -> Result<CausalReadPlan, RouterError> {
        let spec = self.mix.spec();
        let [b, h, q, s, _] = spec.shape();
        if head_dim == 0 {
            return Err(AttentionError::Shape.into());
        }
        let key = [b, h, s, head_dim];
        let attention = AttentionSpec::new(
            &[b, h, q, head_dim],
            &key,
            &key,
            (head_dim as f32).sqrt().recip(),
            AttentionMask::Causal { query_offset },
        )?;
        check_read_budget(spec, head_dim)?;
        Ok(CausalReadPlan {
            router: self.clone(),
            attention,
            key_lag,
        })
    }
}

#[derive(Debug)]
pub struct RouterGradients {
    spec: QuerywiseMixtureSpec,
    table: Option<Arc<Vec<f32>>>,
    metric: Option<super::MetricHistory>,
    local: QuerywiseProjectionVjp,
}

pub(crate) fn checked_step(rate: f64) -> Result<SgdStep, RouterError> {
    let step = SgdStep::new(rate as f32)?;
    if rate != 0. && step.rate() == 0. {
        return Err(RouterError::RateUnderflow);
    }
    Ok(step)
}

impl RouterGradients {
    /// Continue the score VJP through the exact metric snapshot. Raw
    /// components have no such provenance, even if they have two channels.
    pub fn metric_gradients(
        &self,
    ) -> Result<super::MetricPairGradients, super::MetricPairLearningError> {
        super::MetricPairGradients::new(self.spec, self.metric.as_ref(), self.components())
    }

    pub fn components(&self) -> &[f32] {
        &self.local.input
    }

    pub fn projection(&self) -> &[f32] {
        &self.local.projection
    }

    pub fn sum_for_shared_logits(&self) -> Result<Vec<f32>, MixtureError> {
        sum_for_shared_logits(self.spec, self.projection())
    }

    /// Propose, never commit, a plain SGD step from this gradient's snapshot.
    /// No implicit averaging. A zero rate validates the sum but retains even
    /// the sign of a saved zero. The returned `[H,K]` table can seed another mix.
    pub fn sgd_shared_logits(&self, learning_rate: f64) -> Result<Vec<f32>, RouterError> {
        let step = checked_step(learning_rate)?;
        let mut next = self.sum_for_shared_logits()?;
        for (i, value) in next.iter_mut().enumerate() {
            let initial = self.table.as_ref().map_or(0., |t| t[i]);
            *value = if step.rate() == 0. {
                initial
            } else {
                step.candidate(initial, *value)?
            };
        }
        Ok(next)
    }
}

#[derive(Debug)]
pub struct CausalReadPlan {
    router: ProjectedRouter,
    attention: AttentionSpec,
    key_lag: usize,
}

impl CausalReadPlan {
    pub fn query_len(&self) -> usize {
        self.attention.query_shape().iter().product()
    }

    pub fn key_value_len(&self) -> usize {
        self.attention.key_shape().iter().product()
    }

    /// Add the mixture as a pair bias after QK scaling. Values and bias
    /// stay at the original slot even when the key comes from an earlier one.
    pub fn forward(
        self,
        query: Vec<f32>,
        key: Vec<f32>,
        value: Vec<f32>,
    ) -> Result<CausalRead, AttentionError> {
        let output = attention_key_lag_reference(
            self.attention,
            &query,
            &key,
            &value,
            None,
            Some(self.router.mix.output()),
            self.key_lag,
        )?;
        Ok(CausalRead {
            plan: self,
            query,
            key,
            value,
            output,
        })
    }
}

/// Derivatives with respect to the independent inputs of a causal read.
#[derive(Debug)]
pub struct CausalReadGradients {
    pub query: Vec<f32>,
    pub key: Vec<f32>,
    pub value: Vec<f32>,
    pub router: RouterGradients,
}

/// Immutable attention tape. Seeds are on the read values, not pair scores.
#[derive(Debug)]
pub struct CausalRead {
    plan: CausalReadPlan,
    query: Vec<f32>,
    key: Vec<f32>,
    value: Vec<f32>,
    output: Vec<f32>,
}

impl CausalRead {
    pub fn output(&self) -> &[f32] {
        &self.output
    }

    /// Direct Q/K/V plus router gradients in one traversal. If the caller
    /// derived routing features from Q/K/V, it must chain those paths separately.
    pub fn backward(&self, seed: &[f32]) -> Result<CausalReadGradients, RouterError> {
        let router = &self.plan.router;
        let (local, direct) = router.mix.backward_attention_joint(
            self.plan.attention,
            &self.query,
            &self.key,
            &self.value,
            seed,
            self.plan.key_lag,
        )?;
        Ok(CausalReadGradients {
            query: direct.query,
            key: direct.key,
            value: direct.value,
            router: router.gradients(local),
        })
    }

    /// For frozen Q/K/V, avoid allocating or narrowing their derivatives.
    pub fn backward_router(&self, seed: &[f32]) -> Result<RouterGradients, RouterError> {
        let router = &self.plan.router;
        let local = router.mix.backward_attention(
            self.plan.attention,
            &self.query,
            &self.key,
            &self.value,
            seed,
            self.plan.key_lag,
        )?;
        Ok(router.gradients(local))
    }
}
