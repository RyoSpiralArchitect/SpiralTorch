// SPDX-License-Identifier: AGPL-3.0-or-later
//! Per-window routing inside the native decoder, without mutating model identity.
use super::*;
use crate::query_mixture::{ProjectedRouter, RouterGradients};

/// An immutable, full-context attention intervention at one decoder block.
/// The caller must construct features causally: masking slots cannot remove
/// future information already encoded in visible scores or query projections.
pub struct CausalLmRouter<'a> {
    model: &'a NativeCausalLm,
    router: &'a ProjectedRouter,
    layer: usize,
    shape: [usize; 2],
}

#[derive(Debug)]
pub struct CausalLmRouterLoss {
    pub loss: f32,
    pub target_tokens: usize,
    pub gradients: RouterGradients,
}

impl NativeCausalLm {
    pub(super) fn router_checkpoints(
        &self,
        layer: usize,
        [b, t]: [usize; 2],
        extra: usize,
    ) -> CausalLmResult<()> {
        // Block inputs, final normalization input and optional per-query gate features.
        product(
            &[
                self.config.layers - layer + 1 + extra,
                b,
                t,
                self.config.width,
            ],
            self.limits.max_training_checkpoint_elements,
            "router training checkpoints",
        )?;
        Ok(())
    }

    pub(super) fn routed_hidden(
        &self,
        shape: [usize; 2],
        layer: usize,
        ids: &[usize],
        bias: decoder::PairBias<'_>,
        checkpoints: Option<&mut Vec<Tensor>>,
    ) -> CausalLmResult<Tensor> {
        let hidden = self.forward_blocks(self.embed(ids, shape)?, shape, 0..layer)?;
        self.routed_suffix(shape, layer, hidden, bias, checkpoints)
    }

    /// Begin at the input of the routed block. Earlier blocks see no pair bias.
    pub(super) fn routed_suffix(
        &self,
        shape: [usize; 2],
        layer: usize,
        mut hidden: Tensor,
        bias: decoder::PairBias<'_>,
        mut checkpoints: Option<&mut Vec<Tensor>>,
    ) -> CausalLmResult<Tensor> {
        let mut route = Some(bias);
        for index in layer..self.config.layers {
            if let Some(saved) = &mut checkpoints {
                saved.push(hidden.clone());
            }
            let bias = route.take().unwrap_or(decoder::PairBias::Fixed(None));
            hidden = self
                .run_block_routed(index, hidden, shape, decoder::BlockPass::Forward, bias)?
                .output;
        }
        Ok(hidden)
    }

    /// Keep the exact projected rows for a subsequent router pullback.
    pub(super) fn routed_primal(
        &self,
        prepared: &PreparedCausalWindow,
        checkpoints: Vec<Tensor>,
        hidden: Tensor,
    ) -> CausalLmResult<learning::TrainingPrimal> {
        let hidden_rows = hidden.shape().0;
        let selected = match &prepared.selected_rows {
            Some(indices) => hidden.gather_rows(indices)?,
            None => hidden,
        };
        let normalized = self
            .final_norm
            .forward(&selected, self.config.norm_epsilon)?;
        let logits = self.project_readout(&normalized)?;
        Ok(learning::TrainingPrimal {
            checkpoints,
            hidden_rows,
            selected,
            logits,
        })
    }

    /// Bind `[B,H,T,T,K]` scores to this model's own scaling, mask and key lag.
    /// No score offsets are installed on the base model or its serving caches.
    pub fn router<'a>(
        &'a self,
        layer: usize,
        router: &'a ProjectedRouter,
    ) -> CausalLmResult<CausalLmRouter<'a>> {
        let [batch, heads, queries, keys, _] = router.mixture().spec().shape();
        if layer >= self.config.layers || heads != self.config.heads || queries != keys {
            return Err("router needs a model layer and [B,model_heads,T,T,K] scores".into());
        }
        let shape = [batch, queries];
        self.context_input_count(shape)?;
        router.causal_plan(self.config.width / heads, 0, self.key_lag_at(layer))?;
        Ok(CausalLmRouter {
            model: self,
            router,
            layer,
            shape,
        })
    }
}

impl CausalLmRouter<'_> {
    pub fn input_count(&self, last_only: bool) -> CausalLmResult<usize> {
        self.model.input_count(self.shape, last_only)
    }

    fn window_shape(&self) -> [usize; 2] {
        // The component count (at least two) already bounds T+1.
        [self.shape[0], self.shape[1] + 1]
    }

    /// Check the shifted window and replay budget before copying client IDs.
    pub fn loss_input_count(&self, has_labels: bool) -> CausalLmResult<usize> {
        let m = self.model;
        let count = m.loss_objective_input_count(self.window_shape(), has_labels)?;
        m.router_checkpoints(self.layer, self.shape, 0)?;
        Ok(count)
    }

    fn hidden(
        &self,
        ids: &[usize],
        checkpoints: Option<&mut Vec<Tensor>>,
    ) -> CausalLmResult<Tensor> {
        self.model.routed_hidden(
            self.shape,
            self.layer,
            ids,
            decoder::PairBias::Fixed(Some(self.router.mixture().output())),
            checkpoints,
        )
    }

    /// Read `[B*T,V]` or `[B,V]` logits from a flat `[B,T]` context.
    pub fn logits(&self, ids: &[usize], last_only: bool) -> CausalLmResult<Tensor> {
        self.input_count(last_only)?;
        self.model
            .logits_from_hidden(self.hidden(ids, None)?, self.shape, last_only)
    }

    /// Mean next-token CE for `[B,T+1]` windows. The final token in each row
    /// is a target only. Optional labels are unshifted; -100 skips loss only.
    /// Base weights and attached adapters remain frozen.
    pub fn loss_gradients(
        &self,
        windows: &[usize],
        labels: Option<&[i64]>,
    ) -> CausalLmResult<CausalLmRouterLoss> {
        self.loss_input_count(labels.is_some())?;
        let m = self.model;
        let prepared =
            m.prepare_objective(windows, self.window_shape(), labels, Default::default())?;
        self.loss_prepared(prepared)
    }

    pub(super) fn loss_prepared(
        &self,
        prepared: PreparedCausalWindow,
    ) -> CausalLmResult<CausalLmRouterLoss> {
        if prepared.shape != self.shape {
            return Err("router and prepared input dimensions differ".into());
        }
        let mut checkpoints = Vec::with_capacity(self.model.config.layers - self.layer);
        let hidden = self.hidden(&prepared.input, Some(&mut checkpoints))?;
        self.finish_loss(prepared, checkpoints, hidden)
    }

    pub(super) fn finish_loss(
        &self,
        prepared: PreparedCausalWindow,
        checkpoints: Vec<Tensor>,
        hidden: Tensor,
    ) -> CausalLmResult<CausalLmRouterLoss> {
        self.finish_routed_loss(prepared, checkpoints, hidden, None)
    }

    pub(super) fn finish_routed_loss(
        &self,
        prepared: PreparedCausalWindow,
        checkpoints: Vec<Tensor>,
        hidden: Tensor,
        query: Option<query_geometry::QueryTarget<'_>>,
    ) -> CausalLmResult<CausalLmRouterLoss> {
        let primal = self.model.routed_primal(&prepared, checkpoints, hidden)?;
        self.finish_primal(&prepared, primal, query)
    }

    pub(super) fn finish_primal(
        &self,
        prepared: &PreparedCausalWindow,
        primal: learning::TrainingPrimal,
        query: Option<query_geometry::QueryTarget<'_>>,
    ) -> CausalLmResult<CausalLmRouterLoss> {
        self.finish_primal_with(prepared, primal, query, |logits| {
            learning::ordinary_loss_seed(
                logits,
                &prepared.labels,
                prepared.objective.kernel_config(),
            )
        })
    }

    /// Alternate selected-logit objectives reuse the same vocabulary and
    /// decoder pullback. The seed must cover exactly the selected rows.
    pub(super) fn finish_primal_with(
        &self,
        prepared: &PreparedCausalWindow,
        primal: learning::TrainingPrimal,
        query: Option<query_geometry::QueryTarget<'_>>,
        objective: impl FnOnce(&Tensor) -> CausalLmResult<(f32, Tensor)>,
    ) -> CausalLmResult<CausalLmRouterLoss> {
        let m = self.model;
        let learning::TrainingPrimal {
            checkpoints,
            hidden_rows: rows,
            selected,
            logits,
        } = primal;
        let (loss, d_normalized) = {
            let (loss, seed) = objective(&logits)?;
            if seed.shape() != logits.shape() {
                return Err("wrong router objective seed shape".into());
            }
            if !loss.is_finite() {
                return Err("nonfinite router training loss".into());
            }
            drop(logits);
            (loss, m.vocabulary_head_pullback(&seed)?)
        };
        let mut gradients = None;
        m.decoder_parameter_pullback(
            checkpoints,
            rows,
            selected,
            self.shape,
            prepared.selected_rows.as_deref(),
            d_normalized,
            self.layer,
            learning::DecoderTarget::Router(self.router, &mut gradients, query),
            None,
        )?;
        Ok(CausalLmRouterLoss {
            loss,
            target_tokens: prepared.target_tokens,
            gradients: gradients.ok_or("unreached attention router derivative")?,
        })
    }
}
