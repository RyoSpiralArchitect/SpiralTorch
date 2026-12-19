// SPDX-License-Identifier: AGPL-3.0-or-later
//! Opt-in pullback through the routing features, pair geometry and decoder QKV.
use super::*;
use crate::query_mixture::RouterGradients;
use st_kernel_contracts::{
    cosine::signed_cosine_vjp,
    poincare::{metric_channel_vjp, MetricChannels},
    signed_source::{bounded_row_vjp, signed_source_vjp},
};

impl QueryGeometryRouter {
    /// As for QKV AdamW, bound the packed `[3*width,width]` matrix and
    /// the contraction work before copying client windows.
    pub fn qkv_loss_input_count(
        &self,
        windows: [usize; 2],
        labeled: bool,
    ) -> CausalLmResult<usize> {
        let n = self.loss_input_count(windows, labeled)?;
        NativeCausalLmQkvAdamW::size(&self.model, self.config.layer)?;
        let [batch, t] = windows;
        let w = self.model.config.width;
        product(&[batch, t - 1, 3, w, w], 1 << 30, "query QKV gradient work")?;
        // Retain sources and final running means in addition to innovations.
        self.model
            .router_checkpoints(self.config.layer, [batch, t - 1], 3)?;
        Ok(n)
    }

    /// Fused output-major Q, K, V weight rows. Not the HF Conv1D orientation.
    pub fn qkv_weights(&self) -> CausalLmResult<&[f32]> {
        NativeCausalLmQkvAdamW::size(&self.model, self.config.layer)?;
        Ok(self.model.blocks[self.config.layer].qkv.weight.as_slice())
    }

    /// Differentiate the same masked mean CE as loss_gradients, also
    /// including the routed layer's QKV matrix. Biases stay frozen.
    pub fn qkv_loss_gradients(
        &self,
        ids: &[usize],
        windows: [usize; 2],
        labels: Option<&[i64]>,
    ) -> CausalLmResult<QueryGeometryLoss> {
        self.training_loss(ids, windows, labels, true)
    }
}

impl QueryGeometryLoss {
    /// Output-major `[3*width,width]`, absent for gate-only training.
    pub fn qkv_gradients(&self) -> Option<Vec<f32>> {
        self.qkv
            .as_ref()
            .map(|values| values.iter().map(|&v| v as f32).collect())
    }

    /// Atomic immutable SGD. A zero rate freezes the corresponding block.
    /// The returned gate owns the updated projection, including for prefill.
    pub fn sgd_joint(&self, gate_rate: f64, qkv_rate: f64) -> CausalLmResult<QueryGeometryRouter> {
        let gradient = self.qkv.as_ref().ok_or("joint SGD requires a QKV loss")?;
        let step = SgdStep::new(qkv_rate as f32)?;
        if qkv_rate != 0. && step.rate() == 0. {
            return Err("QKV rate underflows f32".into());
        }
        let mut next = self.sgd(gate_rate)?;
        if step.rate() != 0. {
            let weights = self.router.qkv_weights()?;
            let updated = weights
                .iter()
                .zip(gradient)
                .map(|(&v, &g)| step.candidate(v, g as f32))
                .collect::<Result<Vec<_>, _>>()?;
            NativeCausalLmQkvAdamW::install_projection(
                Arc::make_mut(&mut next.model),
                next.config.layer,
                updated,
            )?;
        }
        Ok(next)
    }
}

// The signed bases have opposite component derivatives. Contract their
// difference before multiplying by ds, not after two f32 roundings.
fn component_seed(source: Source, weights: &[f32], ds: f64) -> [f64; 2] {
    let (a, b) = (f64::from(weights[0]), f64::from(weights[1]));
    match source {
        Source::Metric => [a * ds, b * ds],
        _ => [(a - b) * ds, 0.],
    }
}

#[test]
fn signed_contraction_preserves_one_ulp_weight_gap() {
    let seed = component_seed(Source::Axis(0), &[0.5, 0.5 - 2f32.powi(-25)], 1.25);
    assert_eq!(
        signed_source_vjp([1, 1], 2f32.powi(25), &seed).unwrap(),
        [-1.25]
    );
}

impl QueryPass {
    // The mixture's component adjoints already include the causal mask.
    // Each Q is both a read and a potential source for every later row.
    fn source_vjp(&self, mut scores: Vec<f64>) -> CausalLmResult<Vec<f64>> {
        if self.tape()?.metric.is_some() {
            return Err("encoded coordinates are not decoder query sources".into());
        }
        let [b, h, t, _, _] = self.spec.shape();
        if scores.len() != self.spec.output_len() {
            return Err("expected full attention score gradient".into());
        }
        let weights = self.tape()?.mixture().weights();
        // Expand backwards to reuse the score buffer for the two channels.
        let n = scores.len();
        scores.resize(self.spec.len(), 0.);
        for i in (0..n).rev() {
            let row = 2 * (i / t);
            let pair = component_seed(self.gate.source, &weights[row..row + 2], scores[i]);
            scores[2 * i..2 * i + 2].copy_from_slice(&pair);
        }
        let seed = scores.as_slice();
        let d = self.gate.model.config.width / h;
        let shape = [b * h, t, d];
        let x = &self.next.sources;
        let cfg = self.gate.config;
        let channels = match self.gate.source {
            Source::Axis(_) | Source::Energy => {
                return Ok(signed_source_vjp([b * h, t], cfg.raw_gain, seed)?)
            }
            Source::SignedCosine => return Ok(signed_cosine_vjp(shape, x, cfg.raw_gain, seed)?),
            Source::Metric => MetricChannels::Attractive,
            Source::SignedTangent => MetricChannels::SignedTangent,
            Source::SignedPoincare => MetricChannels::SignedPoincare,
        };
        Ok(metric_channel_vjp(
            channels,
            shape,
            cfg.curvature,
            x,
            cfg.raw_gain,
            seed,
        )?)
    }

    /// Add both indirect paths to attention's ordinary query derivative.
    pub(in crate::causal_lm) fn add_query_vjp(
        &self,
        queries: &[f32],
        adjoint: &RouterGradients,
        scores: Vec<f64>,
        output: &mut [f32],
    ) -> CausalLmResult<()> {
        let [b, h, t, s, _] = self.spec.shape();
        let d = self.gate.model.config.width / h;
        if t != s
            || self.next.steps != t
            || queries.len() != b * h * t * d
            || output.len() != queries.len()
        {
            return Err("expected an uncached full query tape".into());
        }
        let source = self.source_vjp(scores)?;
        let cfg = self.gate.config;
        let radius = f64::from(cfg.radius) / (-f64::from(cfg.curvature)).sqrt();
        let width = self.gate.feature_width();
        let mut deltas = vec![0.; t * d];
        let mut mean = vec![0.; d];
        let mut future = vec![0.; d];
        let mut bounded_grad = vec![0.; d];
        for (group, rows) in queries.chunks_exact(t * d).enumerate() {
            let head = group % h;
            let slopes = &self.gate.parameters[head * (width + 1) + 1..(head + 1) * (width + 1)];
            let energy = self.gate.uses_innovation_energy();
            // Recover vector innovations even if the gate tape holds only their energy.
            if energy {
                for (i, q) in rows.chunks_exact(d).enumerate() {
                    visit_innovation(q, &mut mean, i == 0, cfg.decay, |j, _, delta| {
                        deltas[i * d + j] = delta
                    });
                }
            }
            future.fill(0.);
            for i in (0..t).rev() {
                let n = group * t + i;
                let row = &rows[i * d..(i + 1) * d];
                let p = ((group / h * t + i) * h + head) * 2;
                let seed = f64::from(adjoint.projection()[p]);
                let norm = (1. + row.iter().map(|&v| f64::from(v).powi(2)).sum::<f64>()).sqrt();
                let bounded = |v: f32| f64::from((f64::from(v) / norm) as f32);
                let active = self.gate.uses_source_energy()
                    && row.iter().map(|&x| bounded(x).powi(2)).sum::<f64>() <= 1.;
                for j in 0..d {
                    // delta_i = u_i - m_{i-1}; m_i = u_i - decay * delta_i.
                    // At the first token m_0=u_0 and delta_0 is identically zero.
                    let mut g = future[j];
                    if i != 0 {
                        let slope = if energy {
                            2. * f64::from(deltas[i * d + j]) * f64::from(slopes[0])
                        } else {
                            f64::from(slopes[j])
                        };
                        let delta = seed * slope - f64::from(cfg.decay) * future[j];
                        g += delta;
                        future[j] = -delta;
                    }
                    bounded_grad[j] = g + match self.gate.source {
                        Source::Axis(k) if k == j => source[n],
                        Source::Energy if active => 2. * bounded(row[j]) * source[n],
                        Source::Axis(_) | Source::Energy | Source::SignedCosine => 0.,
                        _ => radius * source[n * d + j],
                    };
                }
                // Cosine alone scores the raw rows.
                bounded_row_vjp(row, &mut bounded_grad)?;
                for (j, &g) in bounded_grad.iter().enumerate() {
                    let k = n * d + j;
                    let direct = if self.gate.source == Source::SignedCosine {
                        source[k]
                    } else {
                        0.
                    };
                    let total = f64::from(output[k]) + direct + g;
                    output[k] = total as f32;
                    if !output[k].is_finite() {
                        return Err("nonfinite joint query gradient".into());
                    }
                }
            }
        }
        Ok(())
    }
}
