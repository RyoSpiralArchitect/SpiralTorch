// SPDX-License-Identifier: AGPL-3.0-or-later
//! Learn an innovation gate on the decoder's actual Q rows. The frozen
//! projection precedes this layer's attention, so its Q never depends on
//! the parameters of this single gate. No second model pass is needed.
use super::*;
use crate::query_mixture::{
    bounded_spec, check_read_budget, ProjectedRouter, QuerywiseMixtureSpec, MAX_VALUES,
};
use st_kernel_contracts::{poincare::metric_pair_rows, sgd::SgdStep};

#[derive(Clone, Copy, Debug)]
pub struct QueryGeometryConfig {
    pub layer: usize,
    pub curvature: f32,
    /// Fraction of the open ball radius, in (0, 0.99].
    pub radius: f32,
    pub raw_gain: f32,
    /// Retained weight of the previous mean, in [0,1).
    pub decay: f32,
}

impl QueryGeometryConfig {
    /// Reject out-of-domain controls before conversion, including tiny negative
    /// decay values that would otherwise round to an apparently valid -0.
    pub fn from_f64(
        layer: usize,
        curvature: f64,
        radius: f64,
        raw_gain: f64,
        decay: f64,
    ) -> CausalLmResult<Self> {
        if !(0.0..1.0).contains(&decay)
            || !(radius > 0. && radius <= 0.99)
            || (decay != 0. && decay as f32 == 0.)
        {
            return Err("invalid query geometry radius or decay".into());
        }
        let cfg = Self {
            layer,
            curvature: curvature as f32,
            radius: radius as f32,
            raw_gain: raw_gain as f32,
            decay: decay as f32,
        };
        cfg.validate()?;
        Ok(cfg)
    }

    fn validate(&self) -> CausalLmResult<()> {
        if !self.curvature.is_finite()
            || self.curvature >= 0.
            || !(self.radius > 0. && self.radius <= 0.99)
            || !self.raw_gain.is_finite()
            || !(0.0..1.0).contains(&self.decay)
        {
            return Err("invalid query geometry configuration".into());
        }
        Ok(())
    }
}

/// Per-head `[intercept, slopes...]` for log odds of Poincare vs tangent.
#[derive(Clone, Debug)]
pub struct QueryGeometryRouter {
    pub(super) model: Arc<NativeCausalLm>,
    pub(super) config: QueryGeometryConfig,
    parameters: Arc<Vec<f32>>,
}

#[derive(Debug)]
pub struct QueryGeometryRead {
    pub logits: Tensor,
    /// `[B,H,T,2]`, including all positions even on last-only reads.
    pub weights: Vec<f32>,
}

#[derive(Debug)]
pub struct QueryGeometryLoss {
    pub loss: f32,
    pub target_tokens: usize,
    gradients: Vec<f32>,
    router: QueryGeometryRouter,
}

impl QueryGeometryLoss {
    pub fn gradients(&self) -> &[f32] {
        &self.gradients
    }

    /// A new immutable snapshot; existing branches keep their original gate.
    pub fn sgd(&self, rate: f64) -> CausalLmResult<QueryGeometryRouter> {
        let step = SgdStep::new(rate as f32)?;
        if rate != 0. && step.rate() == 0. {
            return Err("query geometry rate underflows f32".into());
        }
        let mut result = self.router.clone();
        if rate != 0. {
            let next = result
                .parameters
                .iter()
                .zip(&self.gradients)
                .map(|(&p, &g)| step.candidate(p, g))
                .collect::<Result<Vec<_>, _>>()?;
            result.parameters = Arc::new(next);
        }
        Ok(result)
    }
}

impl NativeCausalLm {
    /// Validate scalars and size before clients copy `[H,1+D]` parameters.
    pub fn query_geometry_parameter_count(
        &self,
        cfg: QueryGeometryConfig,
    ) -> CausalLmResult<usize> {
        cfg.validate()?;
        if cfg.layer >= self.config.layers {
            return Err("invalid query geometry layer".into());
        }
        product(
            &[self.config.heads, self.config.width / self.config.heads + 1],
            MAX_VALUES.min(self.limits.max_parameter_elements),
            "query gate parameters",
        )
    }

    pub fn query_geometry(
        &self,
        config: QueryGeometryConfig,
        parameters: Vec<f32>,
    ) -> CausalLmResult<QueryGeometryRouter> {
        if parameters.len() != self.query_geometry_parameter_count(config)?
            || !parameters.iter().all(|x| x.is_finite())
        {
            return Err("expected finite [H,1+D] query gate parameters".into());
        }
        Ok(QueryGeometryRouter {
            model: Arc::new(self.clone()),
            config,
            parameters: Arc::new(parameters),
        })
    }
}

impl QueryGeometryRouter {
    pub fn parameters(&self) -> &[f32] {
        &self.parameters
    }
    pub fn config(&self) -> QueryGeometryConfig {
        self.config
    }

    pub(super) fn spec(
        &self,
        [batch, queries]: [usize; 2],
        steps: usize,
    ) -> CausalLmResult<QuerywiseMixtureSpec> {
        let c = &self.model.config;
        let spec = bounded_spec([batch, c.heads, queries, steps, 2])?;
        check_read_budget(spec, c.width / c.heads)?;
        Ok(spec)
    }

    pub fn input_count(&self, shape: [usize; 2], last_only: bool) -> CausalLmResult<usize> {
        self.spec(shape, shape[1])?;
        self.model.input_count(shape, last_only)
    }

    pub fn forward(
        &self,
        ids: &[usize],
        shape: [usize; 2],
        last_only: bool,
    ) -> CausalLmResult<QueryGeometryRead> {
        self.input_count(shape, last_only)?;
        let mut pass = QueryPass::new(self, shape, None, false)?;
        let hidden = self.model.routed_hidden(
            shape,
            self.config.layer,
            ids,
            decoder::PairBias::Query(&mut pass),
            None,
        )?;
        let weights = pass.tape()?.mixture().weights().to_vec();
        drop(pass);
        let logits = self.model.logits_from_hidden(hidden, shape, last_only)?;
        Ok(QueryGeometryRead { logits, weights })
    }

    pub fn loss_input_count(&self, windows: [usize; 2], has_labels: bool) -> CausalLmResult<usize> {
        let count = self.model.loss_objective_input_count(windows, has_labels)?;
        let shape = [windows[0], windows[1] - 1];
        // The quadratic router tape has its own cap in spec(). The
        // checkpoint budget covers replay states plus one innovation.
        self.spec(shape, shape[1])?;
        self.model.router_checkpoints(self.config.layer, shape, 1)?;
        Ok(count)
    }

    /// Mean shifted CE, with optional unshifted labels (-100 ignores a target).
    /// Only shared gate parameters receive gradients. No optimizer state changes.
    pub fn loss_gradients(
        &self,
        ids: &[usize],
        windows: [usize; 2],
        labels: Option<&[i64]>,
    ) -> CausalLmResult<QueryGeometryLoss> {
        self.loss_input_count(windows, labels.is_some())?;
        let prepared = self
            .model
            .prepare_objective(ids, windows, labels, Default::default())?;
        let shape = prepared.shape;
        let mut pass = QueryPass::new(self, shape, None, true)?;
        let mut saved = Vec::with_capacity(self.model.config.layers - self.config.layer);
        let hidden = self.model.routed_hidden(
            shape,
            self.config.layer,
            &prepared.input,
            decoder::PairBias::Query(&mut pass),
            Some(&mut saved),
        )?;
        let route = self.model.router(self.config.layer, pass.tape()?)?;
        let result = route.finish_loss(prepared, saved, hidden)?;
        let gradients = pass.pullback(result.gradients.projection())?;
        Ok(QueryGeometryLoss {
            loss: result.loss,
            target_tokens: result.target_tokens,
            gradients,
            router: self.clone(),
        })
    }
}

// [B,H,S,D] ball coordinates and [B,H,D] mean of bounded queries.
#[derive(Clone, Debug, Default)]
pub(super) struct QueryHistory {
    coordinates: Vec<f32>,
    mean: Vec<f32>,
    steps: usize,
}

impl QueryHistory {
    pub(super) fn values(&self) -> usize {
        self.coordinates.len() + self.mean.len()
    }
}

pub(super) struct QueryPass {
    gate: QueryGeometryRouter,
    spec: QuerywiseMixtureSpec,
    previous: Option<Arc<QueryHistory>>,
    pub(super) next: QueryHistory,
    innovations: Option<Vec<f32>>,
    tape: Option<ProjectedRouter>,
}

impl QueryPass {
    pub(super) fn new(
        gate: &QueryGeometryRouter,
        shape: [usize; 2],
        previous: Option<Arc<QueryHistory>>,
        train: bool,
    ) -> CausalLmResult<Self> {
        let start = previous.as_ref().map_or(0, |p| p.steps);
        let steps = start
            .checked_add(shape[1])
            .ok_or("query positions overflow")?;
        Ok(Self {
            gate: gate.clone(),
            spec: gate.spec(shape, steps)?,
            previous,
            next: QueryHistory::default(),
            innovations: train.then(Vec::new),
            tape: None,
        })
    }

    pub(super) fn tape(&self) -> CausalLmResult<&ProjectedRouter> {
        self.tape
            .as_ref()
            .ok_or_else(|| "decoder did not reach query geometry layer".into())
    }

    pub(super) fn route(&mut self, query: &[f32]) -> CausalLmResult<&[f32]> {
        let [b, h, q, s, _] = self.spec.shape();
        let d = self.gate.model.config.width / h;
        let cfg = self.gate.config;
        if self.tape.is_some()
            || query.len() != b * h * q * d
            || query.iter().any(|v| !v.is_finite())
        {
            return Err("invalid native query input".into());
        }
        let radius = f64::from(cfg.radius) / (-f64::from(cfg.curvature)).sqrt();
        let mut logits = vec![0.; self.spec.router_len()];
        let mut coordinates = Vec::with_capacity(b * h * s * d);
        let mut means = vec![0.; b * h * d];
        let start = s - q;
        if let Some(old) = &self.previous {
            means.copy_from_slice(&old.mean);
        }
        if let Some(features) = &mut self.innovations {
            features.reserve_exact(query.len());
        }
        for (group, rows) in query.chunks_exact(q * d).enumerate() {
            let head = group % h;
            let params = &self.gate.parameters[head * (d + 1)..(head + 1) * (d + 1)];
            let mean = &mut means[group * d..(group + 1) * d];
            if let Some(old) = &self.previous {
                coordinates.extend_from_slice(
                    &old.coordinates[group * start * d..(group + 1) * start * d],
                );
            }
            for (i, row) in rows.chunks_exact(d).enumerate() {
                let norm = (1. + row.iter().map(|&v| f64::from(v).powi(2)).sum::<f64>()).sqrt();
                let mut score = f64::from(params[0]);
                for (j, &value) in row.iter().enumerate() {
                    let u = (f64::from(value) / norm) as f32;
                    coordinates.push((radius * f64::from(u)) as f32);
                    // Seed each sequence with its own first Q. Read before updating.
                    let delta = if start + i == 0 { 0. } else { u - mean[j] };
                    mean[j] = u - cfg.decay * delta;
                    score += f64::from(delta) * f64::from(params[j + 1]);
                    if let Some(features) = &mut self.innovations {
                        features.push(delta);
                    }
                }
                logits[((group / h * q + i) * h + head) * 2] = score as f32;
            }
        }
        // Treat heads as separate sequences: each uses its own Q coordinates.
        let mut pairs = vec![0.; self.spec.len()];
        metric_pair_rows(
            [b * h, s, d],
            q,
            cfg.curvature,
            &coordinates,
            &[cfg.raw_gain],
            &mut pairs,
        )?;
        self.tape = Some(ProjectedRouter::new(self.spec, &pairs, logits, None)?);
        if self.innovations.is_none() {
            self.next = QueryHistory {
                coordinates,
                mean: means,
                steps: s,
            };
        }
        Ok(self.tape()?.mixture().output())
    }

    fn pullback(&self, projection: &[f32]) -> CausalLmResult<Vec<f32>> {
        let [_, h, q, _, _] = self.spec.shape();
        let d = self.gate.model.config.width / h;
        let features = self
            .innovations
            .as_ref()
            .ok_or("missing query gate features")?;
        let mut sum = vec![0f64; self.gate.parameters.len()];
        // Projection gradients are [B,Q,H*2], innovations are [B,H,Q,D].
        for (group, rows) in features.chunks_exact(q * d).enumerate() {
            let head = group % h;
            let grad = &mut sum[head * (d + 1)..(head + 1) * (d + 1)];
            for (i, row) in rows.chunks_exact(d).enumerate() {
                let seed = f64::from(projection[((group / h * q + i) * h + head) * 2]);
                grad[0] += seed;
                for (g, &x) in grad[1..].iter_mut().zip(row) {
                    *g += seed * f64::from(x);
                }
            }
        }
        let result: Vec<f32> = sum.into_iter().map(|v| v as f32).collect();
        if result.iter().any(|x| !x.is_finite()) {
            return Err("query gate gradient overflow".into());
        }
        Ok(result)
    }
}
