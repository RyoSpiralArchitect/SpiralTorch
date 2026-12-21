// SPDX-License-Identifier: AGPL-3.0-or-later
use super::*;
use crate::query_mixture::MetricHistory;
use query_geometry::QueryPass;

impl MetricEncoder {
    /// Transfer the gate parameters, feature mode and mean decay from a
    /// compatible router. Scores, decoder, QKV and adapters stay local.
    /// No history crosses from the donor, even after joint QKV training.
    pub fn with_query_policy(&self, donor: &QueryGeometryRouter) -> CausalLmResult<Self> {
        let policy = donor.policy_for(&self.model, self.config.layer)?;
        let limit = MAX_VALUES.min(self.model.limits.max_parameter_elements);
        if self.parameters.len()
            + self.raw_gain.len()
            + 1
            + policy.parameters().len()
            + self.masked_chart_tokens().len()
            > limit
        {
            return Err("combined encoder and policy exceed parameter budget".into());
        }
        let mut next = self.clone();
        next.policy = Some(policy);
        Ok(next)
    }

    /// The same learned coordinates with fixed equal mixing, for ablation.
    pub fn without_query_policy(&self) -> Self {
        let mut next = self.clone();
        next.policy = None;
        next
    }

    pub fn policy_parameters(&self) -> Option<&[f32]> {
        self.policy.as_ref().map(QueryGeometryRouter::parameters)
    }

    pub fn policy_decay(&self) -> Option<f32> {
        self.policy.as_ref().map(|g| g.config().decay)
    }

    pub fn policy_uses_energy(&self) -> Option<bool> {
        self.policy
            .as_ref()
            .map(QueryGeometryRouter::uses_innovation_energy)
    }

    pub(super) fn encoder_cache_values(&self) -> usize {
        self.parameters.len()
            + 1
            + self.masked_chart_tokens().len()
            + self
                .policy
                .as_ref()
                .map_or(0, QueryGeometryRouter::policy_cache_values)
    }

    pub(super) fn encoded_metric(&self, features: &Tensor) -> CausalLmResult<MetricHistory> {
        let coordinates = self
            .config
            .spec(self.model.config.width)?
            .encode(features.data(), &self.parameters)?;
        Ok(MetricHistory {
            coordinates: Arc::new(coordinates),
            raw_gain: self.raw_gain.as_slice().into(),
            curvature: self.config.curvature,
            width: self.config.dimension,
        })
    }

    pub(super) fn read(
        &self,
        ids: &[usize],
        shape: [usize; 2],
        last_only: bool,
    ) -> CausalLmResult<(Tensor, ProjectedRouter)> {
        self.input_count(shape, last_only)?;
        let layer = self.config.layer;
        let features = self.features(ids, shape)?;
        if let Some(policy) = &self.policy {
            let mut pass =
                QueryPass::encoded(policy, shape, None, false, self.encoded_metric(&features)?)?;
            let hidden = self.model.routed_hidden(
                shape,
                layer,
                ids,
                decoder::PairBias::Query(&mut pass),
                None,
            )?;
            let logits = self.model.logits_from_hidden(hidden, shape, last_only)?;
            Ok((logits, pass.tape()?.clone()))
        } else {
            let router = self.project(shape, &features)?;
            let logits = self.model.router(layer, &router)?.logits(ids, last_only)?;
            Ok((logits, router))
        }
    }

    /// Read logits and all `[batch,heads,time,2]` probabilities in one pass.
    /// The last-only flag limits the vocabulary projection, not the history.
    pub fn forward(
        &self,
        ids: &[usize],
        shape: [usize; 2],
        last_only: bool,
    ) -> CausalLmResult<QueryGeometryRead> {
        let (logits, router) = self.read(ids, shape, last_only)?;
        Ok(QueryGeometryRead {
            logits,
            weights: router.mixture().weights().to_vec(),
        })
    }

    pub(super) fn routed_loss(
        &self,
        prepared: PreparedCausalWindow,
        features: &Tensor,
    ) -> CausalLmResult<(CausalLmRouterLoss, Option<Vec<f32>>)> {
        let layer = self.config.layer;
        let shape = prepared.shape;
        let Some(policy) = &self.policy else {
            let router = self.project(shape, features)?;
            let result = self.model.router(layer, &router)?.loss_prepared(prepared)?;
            return Ok((result, None));
        };
        let mut pass =
            QueryPass::encoded(policy, shape, None, true, self.encoded_metric(features)?)?;
        let mut saved = Vec::with_capacity(self.model.config.layers - layer);
        let hidden = self.model.routed_hidden(
            shape,
            layer,
            &prepared.input,
            decoder::PairBias::Query(&mut pass),
            Some(&mut saved),
        )?;
        let result = self
            .model
            .router(layer, pass.tape()?)?
            .finish_loss(prepared, saved, hidden)?;
        let policy_gradients = pass.policy_gradients(result.gradients.projection())?;
        Ok((result, Some(policy_gradients)))
    }
}

impl MetricEncoderLoss {
    /// Gradients in the donor's intercept-first layout. None for fixed mixing.
    pub fn policy_gradients(&self) -> Option<&[f32]> {
        self.policy_gradients.as_deref()
    }

    /// Train only the attached gate, leaving the chart and decoder fixed.
    /// A zero rate freezes the corresponding entries, it does not reset them.
    /// For an input-independent control, start with zero slopes and freeze them.
    pub fn sgd_policy(
        &self,
        intercept_rate: f64,
        slope_rate: f64,
    ) -> CausalLmResult<MetricEncoder> {
        self.with_policy_step(self.encoder.clone(), intercept_rate, slope_rate)
    }

    fn with_policy_step(
        &self,
        mut next: MetricEncoder,
        intercept_rate: f64,
        slope_rate: f64,
    ) -> CausalLmResult<MetricEncoder> {
        let policy = next
            .policy
            .as_ref()
            .ok_or("metric SGD requires a query policy")?;
        let gradient = self.policy_gradients().ok_or("missing policy gradients")?;
        next.policy = Some(policy.stepped_policy(
            gradient,
            checked_step(intercept_rate)?,
            checked_step(slope_rate)?,
        )?);
        Ok(next)
    }

    /// One immutable proposal from a single masked loss. The four rates
    /// independently control chart, gains, signed curvature and policy.
    pub fn sgd_joint(
        &self,
        parameter_rate: f64,
        gain_rate: f64,
        curvature_rate: f64,
        policy_rate: f64,
    ) -> CausalLmResult<MetricEncoder> {
        let next = self.sgd(parameter_rate, gain_rate, curvature_rate)?;
        self.with_policy_step(next, policy_rate, policy_rate)
    }
}
