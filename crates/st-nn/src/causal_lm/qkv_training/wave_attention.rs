// SPDX-License-Identifier: AGPL-3.0-or-later
//! Train one causal score bias and the existing QKV projection from one loss.
//! The text dictionary, Z frame and encoder are frozen, never the attention
//! probabilities. Only the three coefficients per head live in the chart.
use super::*;
use crate::causal_lm::context::AnswerCost as LogitSum;
use st_tensor::{AmegaHypergrad, LanguageWaveEncoder, OpenCartesianTopos, ToposAtlas};

mod atlas;
mod checkpoint;
mod credit;
use credit::QueryCredit;
pub use credit::{CausalLmWavePartitionGradient, CausalLmWaveRowDecision};
mod field;
mod guard;
pub use guard::{CausalLmWaveDecision, CausalLmWaveGuard, CausalLmWavePair};
mod indexed;
mod prefix;
pub use atlas::{CausalLmWaveArm, CausalLmWaveAtlas};
pub use prefix::NativeCausalLmWaveContext;
#[cfg(all(test, not(target_arch = "wasm32")))]
mod tests;

pub use field::{CausalLmWaveConfig, CausalLmWaveSymbol};

#[derive(Clone, Debug)]
pub struct NativeCausalLmWaveAttention {
    qkv: NativeCausalLmQkvAdamW,
    config: CausalLmWaveConfig,
    weights: Tensor,
    geometry_steps: u32,
}

#[derive(Debug)]
pub struct CausalLmWaveGradient {
    /// Present only for binary CE between the specified vocabulary columns.
    pub contrast: Option<CausalLmTokenContrast>,
    pub objective_loss: f32,
    pub target_tokens: usize,
    /// Row-major [heads, 3]: wave affinity, Z-index affinity, interaction.
    pub geometry: Tensor,
    /// Same packed Q/K/V derivative as NativeCausalLmQkvAdamW.
    pub qkv: Tensor,
    /// Number of chart, coefficient, feature and bias elements visited; not peak memory.
    pub atlas_volume: usize,
}

#[derive(Clone, Debug, Serialize)]
pub struct CausalLmWaveStep {
    /// Pre-update logits for an indexed objective. Otherwise full-vocabulary CE.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub contrast: Option<CausalLmTokenContrast>,
    pub geometry_steps: u32,
    pub qkv_steps: u32,
    pub window_shape: [usize; 2],
    pub target_tokens: usize,
    pub objective_loss: f32,
    pub label_smoothing: f64,
    pub atlas_volume: usize,
    /// Raw derivatives, before either optimizer acts.
    pub geometry_gradient: Vec<f32>,
    pub qkv_gradient_l2: [f64; 3],
    pub qkv_gradient_clip: Option<CausalLmQkvGradientClip>,
}

impl NativeCausalLmWaveAttention {
    pub const MAX_COEFFICIENTS: usize = field::MAX_COEFFICIENTS;

    /// Validate client controls before narrowing. A nonzero request must
    /// never silently turn into the exact zero that freezes an optimizer.
    pub fn checked_controls(
        geometry_rate: f64,
        qkv_rate: f64,
        weight_decay: f64,
    ) -> CausalLmResult<(f32, AdamWStep)> {
        fn control(x: f64) -> CausalLmResult<f32> {
            let v = x as f32;
            if x < 0. || !v.is_finite() || (x != 0. && v == 0.) {
                return Err(
                    "wave controls must be nonnegative and representable at f32 scale".into(),
                );
            }
            Ok(v)
        }
        Ok((
            control(geometry_rate)?,
            AdamWStep::new(control(qkv_rate)?, control(weight_decay)?)?,
        ))
    }

    /// Start from any admitted QKV state, preserving its moments and clock.
    /// No initial coefficients means exactly zero added to every visible score.
    pub fn new(
        qkv: NativeCausalLmQkvAdamW,
        mut config: CausalLmWaveConfig,
        coefficients: Option<Vec<f32>>,
    ) -> CausalLmResult<Self> {
        let c = &qkv.model.config;
        config.validate(c.vocabulary)?;
        let n = product(&[c.heads, 3], field::MAX_COEFFICIENTS, "wave weights")?;
        if coefficients.as_ref().is_some_and(|x| x.len() != n) {
            return Err("wave coefficient count must equal heads * 3".into());
        }
        let weights = Tensor::from_vec(c.heads, 3, coefficients.unwrap_or_else(|| vec![0.; n]))?;
        config.check_weights(&weights)?;
        Ok(Self {
            qkv,
            config,
            weights,
            geometry_steps: 0,
        })
    }

    pub fn coefficients(&self) -> &[f32] {
        self.weights.data()
    }

    pub fn geometry_steps(&self) -> u32 {
        self.geometry_steps
    }

    pub fn qkv(&self) -> &NativeCausalLmQkvAdamW {
        &self.qkv
    }

    pub fn config(&self) -> &CausalLmWaveConfig {
        &self.config
    }

    pub fn input_count(&self, shape: [usize; 2], last_only: bool) -> CausalLmResult<usize> {
        let n = self.qkv.model.input_count(shape, last_only)?;
        self.admit_field(shape)?;
        Ok(n)
    }

    pub fn loss_input_count(&self, shape: [usize; 2], labels: bool) -> CausalLmResult<usize> {
        let n = self.qkv.loss_input_count(shape, labels)?;
        let context = [shape[0], shape[1] - 1];
        self.qkv
            .model
            .router_checkpoints(self.qkv.layer, context, 0)?;
        self.admit_field(context)?;
        Ok(n)
    }

    /// Full-context inference. A plain QKV cache has no wave history and
    /// must not be used as if it represented this model.
    pub fn logits(
        &self,
        ids: &[usize],
        shape: [usize; 2],
        last_only: bool,
    ) -> CausalLmResult<Tensor> {
        let n = self.input_count(shape, last_only)?;
        if ids.len() != n {
            return Err("wrong wave input length".into());
        }
        let m = &self.qkv.model;
        let (bias, _) = self.config.field_rows(&self.weights, ids, shape, 0, None)?;
        let hidden = m.routed_hidden(
            shape,
            self.qkv.layer,
            ids,
            decoder::PairBias::Fixed(Some(bias.data())),
            None,
        )?;
        m.logits_from_hidden(hidden, shape, last_only)
    }

    /// Shift exactly once. Label masks select loss rows, not text or history.
    pub fn gradients(
        &self,
        windows: &[usize],
        shape: [usize; 2],
        labels: Option<&[i64]>,
        label_smoothing: f64,
    ) -> CausalLmResult<CausalLmWaveGradient> {
        self.loss_input_count(shape, labels.is_some())?;
        let objective = CausalLmObjective {
            label_smoothing,
            ..Default::default()
        };
        objective.validate()?;
        let m = &self.qkv.model;
        let prepared = m.prepare_objective(windows, shape, labels, objective)?;
        self.pullback(prepared, None, QueryCredit::All)
    }

    fn pullback(
        &self,
        prepared: objective::PreparedCausalWindow,
        pair: Option<[usize; 2]>,
        credit: QueryCredit<'_>,
    ) -> CausalLmResult<CausalLmWaveGradient> {
        let m = &self.qkv.model;
        let mut field = self.field(&prepared.input, prepared.shape)?;
        let partition = match credit {
            QueryCredit::All => None,
            QueryCredit::Span(rows) => {
                field.restrict_credit(rows)?;
                None
            }
            QueryCredit::Partition(ends, spans) => Some((ends, spans)),
        };
        let bias = field.bias.data();
        let mut saved = Vec::new();
        let hidden = m.routed_hidden(
            prepared.shape,
            self.qkv.layer,
            &prepared.input,
            decoder::PairBias::Fixed(Some(bias)),
            Some(&mut saved),
        )?;
        let primal = m.routed_primal(&prepared, saved, hidden)?;
        let (loss, d_normalized, contrast) = if let Some(pair) = pair {
            let (loss, upstream, contrast) =
                self.indexed_loss(&primal.logits, prepared.shape[1], pair)?;
            (loss, upstream, Some(contrast))
        } else {
            let (loss, seed) = learning::ordinary_loss_seed(
                &primal.logits,
                &prepared.labels,
                prepared.objective.kernel_config(),
            )?;
            drop(primal.logits);
            (loss, m.vocabulary_head_pullback(&seed)?, None)
        };
        let mut weight = None;
        let mut geometry = None;
        m.decoder_parameter_pullback(
            primal.checkpoints,
            primal.hidden_rows,
            primal.selected,
            prepared.shape,
            prepared.selected_rows.as_deref(),
            d_normalized,
            self.qkv.layer,
            learning::DecoderTarget::WaveQkv {
                bias,
                features: field.features.data(),
                partition,
                geometry: &mut geometry,
                weight: &mut weight,
            },
            None,
        )?;
        let qkv = weight.ok_or("unreached wave QKV derivative")?;
        self.qkv.validate_derivative(loss, &qkv)?;
        let geometry = Tensor::from_vec(
            self.weights.shape().0,
            3,
            geometry.ok_or("unreached wave score derivative")?,
        )?;
        Ok(CausalLmWaveGradient {
            contrast,
            objective_loss: loss,
            target_tokens: prepared.target_tokens,
            geometry,
            qkv,
            atlas_volume: field.volume,
        })
    }

    /// A zero rate freezes that optimizer, including its clock. AmegaHypergrad
    /// uses a fresh neutral tape per accepted step, without extra momentum.
    pub fn step_windows(
        &mut self,
        windows: &[usize],
        shape: [usize; 2],
        labels: Option<&[i64]>,
        label_smoothing: f64,
        geometry_rate: f32,
        qkv_step: AdamWStep,
    ) -> CausalLmResult<CausalLmWaveStep> {
        Self::validate_rate(geometry_rate)?;
        let g = self.gradients(windows, shape, labels, label_smoothing)?;
        self.commit_gradient(g, shape, label_smoothing, geometry_rate, qkv_step)
    }

    fn validate_rate(geometry_rate: f32) -> CausalLmResult<()> {
        if !geometry_rate.is_finite() || geometry_rate < 0. {
            return Err("invalid wave geometry rate".into());
        }
        Ok(())
    }

    // Never clone AdamW moments or the dictionary to try a geometric step.
    // The compact tape has exactly one row per selected head, in order.
    fn geometry_proposal(
        &self,
        gradient: &Tensor,
        rate: f32,
        heads: Option<&[usize]>,
    ) -> CausalLmResult<(u32, Tensor)> {
        let clock = self
            .geometry_steps
            .checked_add(1)
            .ok_or("wave geometry clock exhausted")?;
        let mut next = self.weights.clone();
        let mut tape = AmegaHypergrad::with_topos(
            self.config.curvature,
            rate,
            heads.map_or(self.weights.shape().0, |ids| ids.len()),
            3,
            self.config.guard()?,
        )?;
        if let Some(heads) = heads {
            let mut rows = self.weights.gather_rows(heads)?;
            tape.accumulate_vjp(&gradient.gather_rows(heads)?)?;
            tape.apply_projected(&mut rows)?;
            for (&head, row) in heads.iter().zip(rows.data().chunks_exact(3)) {
                next.data_mut()[head * 3..head * 3 + 3].copy_from_slice(row);
            }
        } else {
            tape.accumulate_vjp(gradient)?;
            tape.apply_projected(&mut next)?;
        }
        self.config.check_weights(&next)?;
        Ok((clock, next))
    }

    fn commit_gradient(
        &mut self,
        g: CausalLmWaveGradient,
        shape: [usize; 2],
        label_smoothing: f64,
        geometry_rate: f32,
        qkv_step: AdamWStep,
    ) -> CausalLmResult<CausalLmWaveStep> {
        let proposal = if geometry_rate > 0. {
            Some(self.geometry_proposal(&g.geometry, geometry_rate, None)?)
        } else {
            None
        };
        // AdamW constructs its entire candidate before committing. Keep this
        // as the last fallible operation so neither optimizer can advance alone.
        let (qkv_steps, qkv_gradient_l2, qkv_gradient_clip) =
            self.qkv.apply_gradient(g.qkv, qkv_step)?;
        if let Some((clock, next)) = proposal {
            self.geometry_steps = clock;
            self.weights = next;
        }
        Ok(CausalLmWaveStep {
            contrast: g.contrast,
            geometry_steps: self.geometry_steps,
            qkv_steps,
            window_shape: shape,
            target_tokens: g.target_tokens,
            objective_loss: g.objective_loss,
            label_smoothing,
            atlas_volume: g.atlas_volume,
            geometry_gradient: g.geometry.data().to_vec(),
            qkv_gradient_l2,
            qkv_gradient_clip,
        })
    }
}
