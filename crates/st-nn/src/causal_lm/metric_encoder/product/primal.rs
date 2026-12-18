// SPDX-License-Identifier: AGPL-3.0-or-later
//! Search-local invariants. Scores can be fixed; their adjoints cannot.
use super::*;

struct Column {
    encoder: MetricEncoder,
    features: Tensor,
    coords: Vec<f32>,
    tape: FactorTape,
}

impl Column {
    fn new(
        encoder: MetricEncoder,
        features: Tensor,
        spec: QuerywiseMixtureSpec,
    ) -> CausalLmResult<Self> {
        let coords = encoder
            .config
            .spec(encoder.model.config.width)?
            .encode(features.data(), &encoder.parameters)?;
        let tape = encoder.product_scores(spec, &coords, true)?;
        Ok(Self {
            encoder,
            features,
            coords,
            tape,
        })
    }

    fn with_parameters(
        self,
        parameters: Arc<Vec<f32>>,
        spec: QuerywiseMixtureSpec,
    ) -> CausalLmResult<Self> {
        let Self {
            mut encoder,
            features,
            coords,
            tape,
        } = self;
        // Never keep two score tapes for a moving factor.
        drop((coords, tape));
        encoder.parameters = parameters;
        Self::new(encoder, features, spec)
    }
}

/// A point on a fixed masked batch. Changing a single parameter matrix
/// cannot invalidate either input lookup or the blocks preceding the gate.
pub(super) struct ProductWindow<'a> {
    prepared: &'a PreparedCausalWindow,
    spec: QuerywiseMixtureSpec,
    prefix: Tensor,
    columns: [Column; 2],
}

pub(super) struct ProductPrimal<'a> {
    window: &'a ProductWindow<'a>,
    pass: QueryPass,
    readout: learning::TrainingPrimal,
}

impl MetricProduct {
    pub(super) fn training_window<'a>(
        &self,
        prepared: &'a PreparedCausalWindow,
    ) -> CausalLmResult<ProductWindow<'a>> {
        let m = &self.left.model;
        let shape = prepared.shape;
        let spec = self.admit(shape, shape[1])?;
        let column =
            |e: &MetricEncoder| Column::new(e.clone(), e.features(&prepared.input, shape)?, spec);
        let columns = [column(&self.left)?, column(&self.right)?];
        let prefix = m.forward_blocks(
            m.embed(&prepared.input, shape)?,
            shape,
            0..self.left.config.layer,
        )?;
        Ok(ProductWindow {
            prepared,
            spec,
            prefix,
            columns,
        })
    }
}

impl ProductWindow<'_> {
    /// Consume the old point, so no outstanding trial can observe a new chart.
    pub(super) fn replacing_parameters(
        mut self,
        factor: usize,
        parameters: Arc<Vec<f32>>,
    ) -> CausalLmResult<Self> {
        let [left, right] = self.columns;
        self.columns = match factor {
            0 => [left.with_parameters(parameters, self.spec)?, right],
            1 => [left, right.with_parameters(parameters, self.spec)?],
            _ => return Err("expected product factor 0 (left) or 1 (right)".into()),
        };
        Ok(self)
    }

    pub(super) fn primal(&self) -> CausalLmResult<ProductPrimal<'_>> {
        let [left, right] = &self.columns;
        let m = &left.encoder.model;
        let shape = self.prepared.shape;
        let gate = left
            .encoder
            .policy
            .as_ref()
            .expect("checked on construction");
        let scores = left.tape.interleave(&right.tape);
        let mut pass = QueryPass::product_scores(gate, shape, None, true, scores)?;
        let layer = left.encoder.config.layer;
        let mut saved = Vec::with_capacity(m.config.layers - layer);
        let hidden = m.routed_suffix(
            shape,
            layer,
            self.prefix.clone(),
            decoder::PairBias::Query(&mut pass),
            Some(&mut saved),
        )?;
        Ok(ProductPrimal {
            window: self,
            pass,
            readout: m.routed_primal(self.prepared, saved, hidden)?,
        })
    }
}

impl ProductPrimal<'_> {
    pub(super) fn loss(&self) -> CausalLmResult<f32> {
        let loss = self
            .readout
            .logits
            .cross_entropy_with_logits(
                &self.window.prepared.labels,
                self.window.prepared.objective.kernel_config(),
            )?
            .data()[0];
        if !loss.is_finite() {
            return Err("nonfinite projective probe loss".into());
        }
        Ok(loss)
    }

    /// Consume the tape once. Recheck CE while seeding the derivative, but
    /// do not repeat the decoder, final normalization or vocabulary projection.
    pub(super) fn backward(self) -> CausalLmResult<(MetricEncoderLoss, MetricEncoderLoss)> {
        let Self {
            window,
            pass,
            readout,
        } = self;
        let [left, right] = &window.columns;
        let result = left
            .encoder
            .model
            .router(left.encoder.config.layer, pass.tape()?)?
            .finish_primal(window.prepared, readout, None)?;
        let policy = pass.policy_gradients(result.gradients.projection())?;
        let mut scratch = vec![0.; window.spec.len() / 2];
        let mut partial = |i: usize, column: &Column, gate: Option<Vec<f32>>| {
            let metric = column.encoder.product_pullback(
                window.prepared.shape,
                &column.coords,
                i,
                result.gradients.components(),
                &mut scratch,
                &column.tape,
            )?;
            column
                .encoder
                .product_vjp(&column.features, metric, &result, gate)
        };
        Ok((partial(0, left, Some(policy))?, partial(1, right, None)?))
    }
}
