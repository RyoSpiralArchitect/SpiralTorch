// SPDX-License-Identifier: AGPL-3.0-or-later
//! Search-local invariants. Scores can be fixed; their adjoints cannot.
use super::*;
use st_kernel_contracts::sgd::SgdStep;

pub(super) struct Branch {
    pub(super) gate: QueryGeometryRouter,
    pub(super) parameters: Arc<Vec<f32>>,
}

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
        train: bool,
    ) -> CausalLmResult<Self> {
        let coords = encoder
            .config
            .spec(encoder.model.config.width)?
            .encode(features.data(), &encoder.parameters)?;
        let tape = encoder.product_scores(spec, &coords, train)?;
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
        train: bool,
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
        Self::new(encoder, features, spec, train)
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
        self.product_window(prepared, true)
    }

    pub(super) fn product_window<'a>(
        &self,
        prepared: &'a PreparedCausalWindow,
        train: bool,
    ) -> CausalLmResult<ProductWindow<'a>> {
        let m = &self.left.model;
        let shape = prepared.shape;
        let spec = self.admit(shape, shape[1])?;
        let column = |e: &MetricEncoder| {
            Column::new(e.clone(), e.features(&prepared.input, shape)?, spec, train)
        };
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
    pub(super) fn target_tokens(&self) -> usize {
        self.prepared.target_tokens
    }

    pub(super) fn set_policy(&mut self, policy: &QueryGeometryRouter) {
        self.columns[0].encoder.policy = Some(policy.clone());
    }

    /// Only the query policy changes within a branch. Every branch starts
    /// from the same donor, even when the moving distance is on the left.
    pub(super) fn fit_policy(
        &mut self,
        initial: &QueryGeometryRouter,
        steps: usize,
        rates: [SgdStep; 2],
    ) -> CausalLmResult<(QueryGeometryRouter, Vec<f32>)> {
        let mut policy = initial.clone();
        self.set_policy(&policy);
        let mut trace = Vec::with_capacity(steps + 1);
        for _ in 0..steps {
            let (loss, next) = self.primal()?.policy_step(rates)?;
            trace.push(loss);
            policy = next;
            self.set_policy(&policy);
        }
        trace.push(self.trial_loss()?);
        Ok((policy, trace))
    }

    /// Consume the old point, so no outstanding trial can observe a new chart.
    pub(super) fn replacing_parameters(
        self,
        factor: usize,
        parameters: Arc<Vec<f32>>,
    ) -> CausalLmResult<Self> {
        self.replace_column(factor, |c, spec| c.with_parameters(parameters, spec, true))
    }

    pub(super) fn trial_parameters(
        self,
        factor: usize,
        parameters: Arc<Vec<f32>>,
    ) -> CausalLmResult<Self> {
        self.replace_column(factor, |c, spec| c.with_parameters(parameters, spec, false))
    }

    /// A metric switch changes the distance, not the underlying chart.
    pub(super) fn replacing_metric(
        self,
        factor: usize,
        metric: ProductMetric,
        train: bool,
    ) -> CausalLmResult<Self> {
        self.switch_branch(factor, metric, train, None)
    }

    fn switch_branch(
        mut self,
        factor: usize,
        metric: ProductMetric,
        train: bool,
        branch: Option<&Branch>,
    ) -> CausalLmResult<Self> {
        if let Some(b) = branch {
            self.set_policy(&b.gate);
        }
        self.replace_column(factor, |column, spec| {
            let Column {
                encoder,
                features,
                coords,
                tape,
            } = column;
            drop(tape);
            let mut encoder = encoder.with_product_metric(metric)?;
            if let Some(b) = branch {
                if !Arc::ptr_eq(&encoder.parameters, &b.parameters) {
                    // A change of chart invalidates coordinates, not features.
                    drop(coords);
                    encoder.parameters = b.parameters.clone();
                    return Column::new(encoder, features, spec, train);
                }
            }
            let tape = encoder.product_scores(spec, &coords, train)?;
            Ok(Column {
                encoder,
                features,
                coords,
                tape,
            })
        })
    }

    fn replace_column(
        mut self,
        factor: usize,
        update: impl FnOnce(Column, QuerywiseMixtureSpec) -> CausalLmResult<Column>,
    ) -> CausalLmResult<Self> {
        let [left, right] = self.columns;
        self.columns = match factor {
            0 => [update(left, self.spec)?, right],
            1 => [left, update(right, self.spec)?],
            _ => return Err("expected product factor 0 (left) or 1 (right)".into()),
        };
        Ok(self)
    }

    fn routed(&self, saved: Option<&mut Vec<Tensor>>) -> CausalLmResult<(Tensor, QueryPass)> {
        let [left, right] = &self.columns;
        let m = &left.encoder.model;
        let shape = self.prepared.shape;
        let gate = left
            .encoder
            .policy
            .as_ref()
            .expect("checked on construction");
        let scores = left.tape.interleave(&right.tape);
        let mut pass = QueryPass::product_scores(gate, shape, None, saved.is_some(), scores)?;
        let hidden = m.routed_suffix(
            shape,
            left.encoder.config.layer,
            self.prefix.clone(),
            decoder::PairBias::Query(&mut pass),
            saved,
        )?;
        Ok((hidden, pass))
    }

    /// Score the incumbent first, retaining only the last candidate's tape.
    /// If it loses, replay just the winner. Policy-only callers never need
    /// either chart's adjoint.
    pub(super) fn pick_metric<T>(
        mut self,
        factor: usize,
        metrics: &[ProductMetric],
        train_chart: bool,
        branches: Option<&[Branch]>,
        choose: impl FnOnce(&[f32]) -> usize,
        consume: impl FnOnce(ProductPrimal<'_>) -> CausalLmResult<T>,
    ) -> CausalLmResult<(Vec<f32>, usize, T)> {
        let last = metrics.len() - 1;
        let mut losses = Vec::with_capacity(metrics.len());
        if let Some(branches) = branches {
            debug_assert_eq!(branches.len(), metrics.len());
            debug_assert!(Arc::ptr_eq(
                &self.columns[factor].encoder.parameters,
                &branches[0].parameters
            ));
            self.set_policy(&branches[0].gate);
        }
        for &metric in &metrics[1..] {
            losses.push(self.trial_loss()?);
            self = self.switch_branch(
                factor,
                metric,
                train_chart && losses.len() == last,
                branches.map(|b| &b[losses.len()]),
            )?;
        }
        let trial = self.primal()?;
        losses.push(trial.loss()?);
        let selected = choose(&losses);
        let result = if selected == last {
            consume(trial)?
        } else {
            drop(trial);
            self = self.switch_branch(
                factor,
                metrics[selected],
                train_chart,
                branches.map(|b| &b[selected]),
            )?;
            consume(self.primal()?)?
        };
        Ok((losses, selected, result))
    }

    /// Probe a candidate without holding a backward tape during the readout.
    pub(super) fn trial_loss(&self) -> CausalLmResult<f32> {
        let (hidden, _) = self.routed(None)?;
        let (_, loss) = self.columns[0]
            .encoder
            .model
            .causal_readout(hidden, self.prepared)?;
        if !loss.is_finite() {
            return Err("nonfinite projective probe loss".into());
        }
        Ok(loss)
    }

    pub(super) fn primal(&self) -> CausalLmResult<ProductPrimal<'_>> {
        let left = &self.columns[0].encoder;
        let m = &left.model;
        let mut saved = Vec::with_capacity(m.config.layers - left.config.layer);
        let (hidden, pass) = self.routed(Some(&mut saved))?;
        Ok(ProductPrimal {
            window: self,
            pass,
            readout: m.routed_primal(self.prepared, saved, hidden)?,
        })
    }

    fn metric_gradient(
        &self,
        factor: usize,
        result: &CausalLmRouterLoss,
        scratch: &mut [f32],
    ) -> CausalLmResult<MetricPairVjp> {
        let column = &self.columns[factor];
        column.encoder.product_pullback(
            self.prepared.shape,
            &column.coords,
            factor,
            result.gradients.components(),
            scratch,
            &column.tape,
        )
    }

    fn partial(
        &self,
        factor: usize,
        result: &CausalLmRouterLoss,
        policy: Option<Vec<f32>>,
        scratch: &mut [f32],
    ) -> CausalLmResult<MetricEncoderLoss> {
        let column = &self.columns[factor];
        let metric = self.metric_gradient(factor, result, scratch)?;
        column
            .encoder
            .product_vjp(&column.features, metric, result, policy)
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

    pub(super) fn policy_step(
        self,
        rates: [SgdStep; 2],
    ) -> CausalLmResult<(f32, QueryGeometryRouter)> {
        let gate = self.window.columns[0]
            .encoder
            .policy
            .as_ref()
            .expect("checked on construction");
        let (loss, gradient) = self.router_backward()?;
        Ok((
            loss.loss,
            gate.stepped_policy(&gradient, rates[0], rates[1])?,
        ))
    }

    /// Consume the tape once. Recheck CE while seeding the derivative, but
    /// do not repeat the decoder, final normalization or vocabulary projection.
    fn router_backward(self) -> CausalLmResult<(CausalLmRouterLoss, Vec<f32>)> {
        let Self {
            window,
            pass,
            readout,
        } = self;
        let result = window.columns[0]
            .encoder
            .model
            .router(window.columns[0].encoder.config.layer, pass.tape()?)?
            .finish_primal(window.prepared, readout, None)?;
        let policy = pass.policy_gradients(result.gradients.projection())?;
        Ok((result, policy))
    }

    /// Pull back one selected-logit objective only to the moving chart.
    pub(super) fn factor_gradients(
        self,
        factor: usize,
        per_prompt: bool,
        objective: impl FnOnce(&Tensor) -> CausalLmResult<(f32, Tensor)>,
    ) -> CausalLmResult<Vec<Vec<f32>>> {
        let Self {
            window,
            pass,
            readout,
        } = self;
        if factor >= window.columns.len() {
            return Err("invalid product gradient factor".into());
        }
        let left = &window.columns[0].encoder;
        let result = left
            .model
            .router(left.config.layer, pass.tape()?)?
            .finish_primal_with(window.prepared, readout, None, objective)?;
        let mut scratch = vec![0.; window.spec.len() / 2];
        if !per_prompt {
            return Ok(vec![
                window
                    .partial(factor, &result, None, &mut scratch)?
                    .gradients,
            ]);
        }
        // The decoder and pair metric never couple batch rows. Split before
        // the chart VJP, the first sum over rows for the shared parameters.
        let metric = window.metric_gradient(factor, &result, &mut scratch)?;
        let column = &window.columns[factor];
        let chart = &column.encoder;
        let [batch, length] = window.prepared.shape;
        let width = chart.model.config.width;
        let spec = chart.config.spec(width)?;
        let inputs = column.features.data().chunks_exact(length * width);
        let seeds = metric
            .coordinates
            .chunks_exact(length * chart.config.dimension);
        if inputs.len() != batch
            || seeds.len() != batch
            || !inputs.remainder().is_empty()
            || !seeds.remainder().is_empty()
        {
            return Err("wrong per-prompt chart gradient shape".into());
        }
        inputs
            .zip(seeds)
            .map(|(x, seed)| Ok(spec.backward(x, chart.parameters(), seed)?.parameters))
            .collect()
    }

    pub(super) fn backward(self) -> CausalLmResult<(MetricEncoderLoss, MetricEncoderLoss)> {
        let window = self.window;
        let (result, policy) = self.router_backward()?;
        let mut scratch = vec![0.; window.spec.len() / 2];
        Ok((
            window.partial(0, &result, Some(policy), &mut scratch)?,
            window.partial(1, &result, None, &mut scratch)?,
        ))
    }
}
