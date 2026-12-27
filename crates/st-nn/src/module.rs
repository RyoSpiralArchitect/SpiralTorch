// SPDX-License-Identifier: AGPL-3.0-or-later
// © 2025 Ryo ∴ SpiralArchitect (kishkavsesvit@icloud.com)
// Part of SpiralTorch — Licensed under AGPL-3.0-or-later.
// Unauthorized derivative works or closed redistribution prohibited under AGPL §13.

// ============================================================================
//  SpiralReality Proprietary
//  Copyright (c) 2025 SpiralReality. All Rights Reserved.
//
//  NOTICE: This file contains confidential and proprietary information of
//  SpiralReality. ANY USE, COPYING, MODIFICATION, DISTRIBUTION, DISPLAY,
//  OR DISCLOSURE OF THIS FILE, IN WHOLE OR IN PART, IS STRICTLY PROHIBITED
//  WITHOUT THE PRIOR WRITTEN CONSENT OF SPIRALREALITY.
//
//  NO LICENSE IS GRANTED OR IMPLIED BY THIS FILE. THIS SOFTWARE IS PROVIDED
//  "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT
//  NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR
//  PURPOSE AND NON-INFRINGEMENT. IN NO EVENT SHALL SPIRALREALITY OR ITS
//  SUPPLIERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN
//  AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN
//  CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
// ============================================================================

use crate::execution::current_tensor_util_backend_for_values;
use crate::gnn::RoundtableBandSignal;
use crate::optim::LocalLearningRateAdapter;
use crate::schedule::GradientBands;
use st_core::backend::device_caps::DeviceCaps;
use st_core::ops::zspace_round::RoundtableBand;
use st_core::ops::zspace_round::SpectralFeatureSample;
use st_core::runtime::trainer_optimizer::TrainerParameterOptimizerState;
#[cfg(feature = "psychoid")]
use st_core::telemetry::psychoid::PsychoidSample;
use st_tensor::{
    topos::OpenCartesianTopos, AmegaHypergrad, AmegaRealgrad, ComplexTensor, LanguageWaveEncoder,
    Layout, PackedB, PureResult, Tensor, TensorContentStamp, TensorError, Tile,
};
use std::cell::RefCell;
use std::collections::HashMap;

/// Trainable parameter that can either rely on the hypergrad tape or fall back
/// to standard Euclidean accumulation.
pub struct Parameter {
    name: String,
    value: Tensor,
    gradient: Option<Tensor>,
    hypergrad: Option<AmegaHypergrad>,
    realgrad: Option<AmegaRealgrad>,
    packed_matmul: RefCell<Option<ParameterPack>>,
    packed_matmul_transpose: RefCell<Option<ParameterPack>>,
    finite_stamp: RefCell<Option<TensorContentStamp>>,
}

struct ParameterPack {
    pack: PackedB,
    stamp: TensorContentStamp,
}

pub(crate) struct PreparedParameterOptimizerState {
    gradient: Option<Tensor>,
    hypergrad: Option<AmegaHypergrad>,
    realgrad: Option<AmegaRealgrad>,
}

impl core::fmt::Debug for Parameter {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        let (rows, cols) = self.value.shape();
        write!(
            f,
            "Parameter(name={},shape=({},{}),has_grad={},has_hypergrad={},has_realgrad={})",
            self.name,
            rows,
            cols,
            self.gradient.is_some(),
            self.hypergrad.is_some(),
            self.realgrad.is_some()
        )
    }
}

impl Parameter {
    /// Creates a new parameter with the provided tensor value.
    pub fn new(name: impl Into<String>, value: Tensor) -> Self {
        Self {
            name: name.into(),
            value,
            gradient: None,
            hypergrad: None,
            realgrad: None,
            packed_matmul: RefCell::new(None),
            packed_matmul_transpose: RefCell::new(None),
            finite_stamp: RefCell::new(None),
        }
    }

    /// Returns the identifier assigned to the parameter.
    pub fn name(&self) -> &str {
        &self.name
    }

    /// Overrides the parameter name.
    pub fn rename(&mut self, name: impl Into<String>) {
        self.name = name.into();
    }

    /// Provides an immutable view into the underlying tensor value.
    pub fn value(&self) -> &Tensor {
        &self.value
    }

    /// Provides a mutable view into the underlying tensor value.
    pub fn value_mut(&mut self) -> &mut Tensor {
        self.invalidate_value_caches();
        &mut self.value
    }

    /// Returns the currently cached Euclidean gradient when no hypergrad tape is active.
    pub fn gradient(&self) -> Option<&Tensor> {
        self.gradient.as_ref()
    }

    #[cfg(test)]
    pub(crate) fn optimizer_checkpoint_state(&self) -> TrainerParameterOptimizerState {
        self.try_optimizer_checkpoint_state().unwrap()
    }

    pub(crate) fn try_optimizer_checkpoint_state(
        &self,
    ) -> PureResult<TrainerParameterOptimizerState> {
        let (rows, cols) = self.value.shape();
        Ok(TrainerParameterOptimizerState {
            name: self.name.clone(),
            rows,
            cols,
            value_fingerprint: parameter_value_fingerprint(&self.name, &self.value)?,
            euclidean_gradient: self
                .gradient
                .as_ref()
                .map(|gradient| {
                    gradient
                        .to_layout(Layout::RowMajor)
                        .map(|g| g.data().to_vec())
                })
                .transpose()?,
            hypergrad: self.hypergrad.as_ref().map(AmegaHypergrad::checkpoint),
            realgrad: self.realgrad.as_ref().map(AmegaRealgrad::checkpoint),
        })
    }

    pub(crate) fn prepare_optimizer_checkpoint_restore(
        &self,
        state: &TrainerParameterOptimizerState,
    ) -> PureResult<PreparedParameterOptimizerState> {
        if state.name != self.name {
            return Err(TensorError::Generic(format!(
                "optimizer checkpoint parameter mismatch: expected {}, got {}",
                self.name, state.name
            )));
        }
        if (state.rows, state.cols) != self.value.shape() {
            return Err(TensorError::ShapeMismatch {
                left: self.value.shape(),
                right: (state.rows, state.cols),
            });
        }
        let actual_fingerprint = parameter_value_fingerprint(&self.name, &self.value)?;
        // v0.4.33 identified the storage slice. Its identity is ambiguous
        // even in the absence of both pending gradients and optimizer tapes.
        if actual_fingerprint != state.value_fingerprint
            && !(actual_fingerprint.strip_prefix("row-v1:")
                == Some(state.value_fingerprint.as_str())
                && crate::io::layout_invariant(self.value.data(), state.rows, state.cols))
        {
            return Err(TensorError::Generic(format!(
                "optimizer checkpoint value fingerprint mismatch for {}: expected {}, got {}",
                self.name, state.value_fingerprint, actual_fingerprint
            )));
        }
        let gradient = state
            .euclidean_gradient
            .as_ref()
            .map(|values| Tensor::from_vec(state.rows, state.cols, values.clone()))
            .transpose()?;
        let hypergrad = state
            .hypergrad
            .clone()
            .map(AmegaHypergrad::from_checkpoint)
            .transpose()?;
        let realgrad = state
            .realgrad
            .clone()
            .map(AmegaRealgrad::from_checkpoint)
            .transpose()?;
        Ok(PreparedParameterOptimizerState {
            gradient,
            hypergrad,
            realgrad,
        })
    }

    pub(crate) fn commit_optimizer_checkpoint_restore(
        &mut self,
        state: PreparedParameterOptimizerState,
    ) {
        self.gradient = state.gradient;
        self.hypergrad = state.hypergrad;
        self.realgrad = state.realgrad;
        self.invalidate_value_caches();
    }

    /// Attaches a hypergrad tape to the parameter.
    pub fn attach_hypergrad(&mut self, curvature: f32, learning_rate: f32) -> PureResult<()> {
        let (rows, cols) = self.value.shape();
        let tape = AmegaHypergrad::new(curvature, learning_rate, rows, cols)?;
        self.hypergrad = Some(tape);
        self.gradient = None;
        Ok(())
    }

    /// Attaches a hypergrad tape using a caller-supplied topos.
    pub fn attach_hypergrad_with_topos(
        &mut self,
        curvature: f32,
        learning_rate: f32,
        topos: OpenCartesianTopos,
    ) -> PureResult<()> {
        let (rows, cols) = self.value.shape();
        let tape = AmegaHypergrad::with_topos(curvature, learning_rate, rows, cols, topos)?;
        self.hypergrad = Some(tape);
        self.gradient = None;
        Ok(())
    }

    /// Provides direct access to the hypergrad tape when attached.
    pub fn hypergrad(&self) -> Option<&AmegaHypergrad> {
        self.hypergrad.as_ref()
    }

    /// Provides mutable access to the hypergrad tape when attached.
    pub fn hypergrad_mut(&mut self) -> Option<&mut AmegaHypergrad> {
        self.hypergrad.as_mut()
    }

    /// Attaches an Euclidean realgrad tape to the parameter.
    pub fn attach_realgrad(&mut self, learning_rate: f32) -> PureResult<()> {
        let (rows, cols) = self.value.shape();
        let tape = AmegaRealgrad::new(learning_rate, rows, cols)?;
        self.realgrad = Some(tape);
        if self.hypergrad.is_none() {
            self.gradient = None;
        }
        Ok(())
    }

    /// Provides direct access to the realgrad tape when attached.
    pub fn realgrad(&self) -> Option<&AmegaRealgrad> {
        self.realgrad.as_ref()
    }

    /// Provides mutable access to the realgrad tape when attached.
    pub fn realgrad_mut(&mut self) -> Option<&mut AmegaRealgrad> {
        self.realgrad.as_mut()
    }

    fn assert_shape(&self, tensor: &Tensor) -> PureResult<()> {
        if self.value.shape() != tensor.shape() {
            return Err(TensorError::ShapeMismatch {
                left: self.value.shape(),
                right: tensor.shape(),
            });
        }
        Ok(())
    }

    fn validate_fallback_lr(fallback_lr: f32) -> PureResult<()> {
        if fallback_lr <= 0.0 || !fallback_lr.is_finite() {
            return Err(TensorError::NonPositiveLearningRate { rate: fallback_lr });
        }
        Ok(())
    }

    fn validate_synchronized_accumulator(values: &[f32]) -> PureResult<()> {
        for value in values.iter().copied() {
            if !value.is_finite() {
                return Err(TensorError::NonFiniteValue {
                    label: "synchronized_accumulator",
                    value,
                });
            }
        }
        Ok(())
    }

    fn validate_scaled_accumulator(values: &[f32], factor: f32) -> PureResult<()> {
        for value in values.iter().copied() {
            let scaled = value * factor;
            if !scaled.is_finite() {
                return Err(TensorError::NonFiniteValue {
                    label: "scaled_accumulator",
                    value: scaled,
                });
            }
        }
        Ok(())
    }

    fn validate_fallback_update(
        value: &Tensor,
        gradient: &Tensor,
        fallback_lr: f32,
    ) -> PureResult<()> {
        if value.shape() != gradient.shape() {
            return Err(TensorError::ShapeMismatch {
                left: value.shape(),
                right: gradient.shape(),
            });
        }
        for (&weight, &grad) in value.data().iter().zip(gradient.data().iter()) {
            let delta = fallback_lr * grad;
            if !delta.is_finite() {
                return Err(TensorError::NonFiniteValue {
                    label: "parameter_delta",
                    value: delta,
                });
            }
            let next = weight - delta;
            if !next.is_finite() {
                return Err(TensorError::NonFiniteValue {
                    label: "parameter_update",
                    value: next,
                });
            }
        }
        Ok(())
    }

    fn synchronize_accumulator_buffer<F>(
        gradient: &mut [f32],
        synchronize: &mut F,
    ) -> PureResult<()>
    where
        F: FnMut(&mut [f32]) -> PureResult<()>,
    {
        let mut synchronized = gradient.to_vec();
        synchronize(&mut synchronized)?;
        Self::validate_synchronized_accumulator(&synchronized)?;
        gradient.copy_from_slice(&synchronized);
        Ok(())
    }

    /// Accumulates a Euclidean gradient update. When a hypergrad tape is
    /// attached the value is streamed through the tape, otherwise a local
    /// gradient buffer is maintained.
    pub fn accumulate_euclidean(&mut self, update: &Tensor) -> PureResult<()> {
        self.assert_shape(update)?;
        if let Some(tape) = self.hypergrad.as_mut() {
            let backend = current_tensor_util_backend_for_values(update.data().len());
            tape.accumulate_wave_with_backend(update, backend)?;
        }
        if let Some(tape) = self.realgrad.as_mut() {
            tape.accumulate_wave(update)?;
        }
        if self.hypergrad.is_none() && self.realgrad.is_none() {
            match self.gradient.as_mut() {
                Some(existing) => {
                    let backend = current_tensor_util_backend_for_values(existing.data().len());
                    existing.add_scaled_with_backend(update, 1.0, backend)?;
                }
                None => {
                    self.gradient = Some(update.clone());
                }
            }
        }
        Ok(())
    }

    /// Accumulates logical row-major derivatives and aligns optimizer storage.
    pub(crate) fn accumulate_euclidean_row_major(&mut self, update: &Tensor) -> PureResult<()> {
        let update = update.to_layout(Layout::RowMajor)?;
        if self.value.layout() == Layout::RowMajor
            && self
                .gradient
                .as_ref()
                .is_none_or(|g| g.layout() == Layout::RowMajor)
        {
            return self.accumulate_euclidean(&update);
        }
        let value = self.value.to_layout(Layout::RowMajor)?;
        let gradient = self
            .gradient
            .as_ref()
            .map(|g| g.to_layout(Layout::RowMajor))
            .transpose()?;
        // Tape accumulators use logical row-major coordinates. Stage the
        // Tensor-backed accumulator too, restoring it if accumulation fails.
        let previous_gradient = std::mem::replace(&mut self.gradient, gradient);
        if let Err(error) = self.accumulate_euclidean(&update) {
            self.gradient = previous_gradient;
            return Err(error);
        }
        self.value = value;
        self.invalidate_value_caches();
        Ok(())
    }

    /// Streams a complex wave through the attached hypergrad tape or caches an
    /// Euclidean equivalent when no tape is present.
    pub fn accumulate_complex_wave(&mut self, wave: &ComplexTensor) -> PureResult<()> {
        let tensor = wave.to_tensor()?;
        self.assert_shape(&tensor)?;
        if let Some(tape) = self.hypergrad.as_mut() {
            tape.accumulate_complex_wave(wave)
        } else {
            Ok(())
        }
        .and_then(|_| {
            if let Some(tape) = self.realgrad.as_mut() {
                tape.accumulate_complex_wave(wave)?;
            }
            if self.hypergrad.is_none() && self.realgrad.is_none() {
                match self.gradient.as_mut() {
                    Some(existing) => {
                        let backend = current_tensor_util_backend_for_values(existing.data().len());
                        existing.add_scaled_with_backend(&tensor, 1.0, backend)?;
                    }
                    None => {
                        self.gradient = Some(tensor);
                    }
                }
            }
            Ok(())
        })
    }

    /// Absorbs free-form text directly into the parameter's accumulator by
    /// delegating to the hypergrad tape or caching the encoded tensor.
    pub fn absorb_text(&mut self, encoder: &LanguageWaveEncoder, text: &str) -> PureResult<()> {
        let tensor = encoder.encode_z_space(text)?;
        self.assert_shape(&tensor)?;
        if let Some(tape) = self.hypergrad.as_mut() {
            tape.absorb_text(encoder, text)
        } else {
            Ok(())
        }
        .and_then(|_| {
            if let Some(tape) = self.realgrad.as_mut() {
                tape.absorb_text(encoder, text)?;
            }
            if self.hypergrad.is_none() && self.realgrad.is_none() {
                match self.gradient.as_mut() {
                    Some(existing) => {
                        let backend = current_tensor_util_backend_for_values(existing.data().len());
                        existing.add_scaled_with_backend(&tensor, 1.0, backend)?;
                    }
                    None => {
                        self.gradient = Some(tensor);
                    }
                }
            }
            Ok(())
        })
    }

    /// Clears the cached gradient or resets the hypergrad tape accumulator.
    pub fn zero_gradient(&mut self) {
        if let Some(tape) = self.hypergrad.as_mut() {
            tape.reset();
        }
        if let Some(tape) = self.realgrad.as_mut() {
            tape.reset();
        }
        if let Some(grad) = self.gradient.as_mut() {
            for value in grad.data_mut() {
                *value = 0.0;
            }
        }
    }

    /// Apply both tapes in order if attached, or use the fallback rate when
    /// neither is present. Atomicity is per parameter, not per module.
    pub fn apply_step(&mut self, fallback_lr: f32) -> PureResult<()> {
        Self::validate_fallback_lr(fallback_lr)?;
        self.invalidate_value_caches();
        let len = self.value.data().len();
        let backend = || current_tensor_util_backend_for_values(len);
        match (&mut self.hypergrad, &mut self.realgrad) {
            (Some(hyper), Some(real)) => st_tensor::apply_amegagrad_step_with_backend(
                hyper,
                real,
                &mut self.value,
                backend(),
            ),
            (Some(hyper), None) => hyper.apply_with_backend(&mut self.value, backend()),
            (None, Some(real)) => real.apply_with_backend(&mut self.value, backend()),
            (None, None) => {
                if let Some(grad) = self.gradient.as_mut() {
                    let aligned = grad.to_layout(self.value.layout())?;
                    Self::validate_fallback_update(&self.value, &aligned, fallback_lr)?;
                    self.value
                        .add_scaled_with_backend(&aligned, -fallback_lr, backend())?;
                    grad.data_mut().fill(0.0);
                }
                Ok(())
            }
        }
    }

    /// Applies the accumulated update using the provided adapter to modulate the
    /// effective learning rate.
    pub fn apply_step_with_adapter(
        &mut self,
        fallback_lr: f32,
        adapter: Option<&mut dyn LocalLearningRateAdapter>,
    ) -> PureResult<()> {
        Self::validate_fallback_lr(fallback_lr)?;
        if let Some(adapter) = adapter {
            if let Some(features) = self.primary_gradient_features(adapter.sheet_hint().max(1))? {
                return adapter.try_step(&self.name.clone(), &features, &mut |raw| {
                    if raw.is_finite() && raw > 0.0 && (raw - 1.0).abs() > f32::EPSILON {
                        self.apply_scaled_step(fallback_lr, raw)
                    } else {
                        self.apply_step(fallback_lr)
                    }
                });
            }
        }
        self.apply_step(fallback_lr)
    }

    fn apply_scaled_step(&mut self, fallback_lr: f32, factor: f32) -> PureResult<()> {
        // Only a non-neutral adapter pre-mutates the accumulated gradients.
        // Keep those buffers, not full tapes or momentum, for a failed step.
        let hyper = self.hypergrad.as_ref().map(|t| t.gradient().to_vec());
        let real = self.realgrad.as_ref().map(|t| t.gradient().to_vec());
        let fallback = self.gradient.clone();
        let result = self
            .scale_accumulators_with_backend_policy(factor)
            .and_then(|_| self.apply_step(fallback_lr));
        if result.is_err() {
            if let (Some(tape), Some(before)) = (&mut self.hypergrad, hyper) {
                tape.gradient_mut().copy_from_slice(&before);
            }
            if let (Some(tape), Some(before)) = (&mut self.realgrad, real) {
                tape.gradient_mut().copy_from_slice(&before);
            }
            self.gradient = fallback;
        }
        result
    }

    fn primary_gradient_features(&self, hint: usize) -> PureResult<Option<SpectralFeatureSample>> {
        let sample = |data: &[f32]| SpectralFeatureSample::from_slice(data, hint);
        for data in [
            self.hypergrad.as_ref().map(|tape| tape.gradient()),
            self.realgrad.as_ref().map(|tape| tape.gradient()),
        ]
        .into_iter()
        .flatten()
        {
            if !data.is_empty() {
                return Ok(sample(data));
            }
        }
        // Spin depends on adjacent entries. Use the same logical neighbors
        // before synchronization, after synchronization and after restore.
        match &self.gradient {
            Some(g) if g.layout() == Layout::RowMajor => Ok(sample(g.data())),
            Some(g) => Ok(sample(g.to_layout(Layout::RowMajor)?.data())),
            None => Ok(None),
        }
    }

    /// Scales any accumulated gradient or hypergradient buffers by the provided factor.
    pub fn scale_accumulators(&mut self, factor: f32) {
        if !factor.is_finite() {
            return;
        }
        if let Some(tape) = self.hypergrad.as_ref() {
            if Self::validate_scaled_accumulator(tape.gradient(), factor).is_err() {
                return;
            }
        }
        if let Some(tape) = self.realgrad.as_ref() {
            if Self::validate_scaled_accumulator(tape.gradient(), factor).is_err() {
                return;
            }
        }
        if let Some(grad) = self.gradient.as_ref() {
            if Self::validate_scaled_accumulator(grad.data(), factor).is_err() {
                return;
            }
        }
        if let Some(tape) = self.hypergrad.as_mut() {
            for grad in tape.gradient_mut() {
                *grad *= factor;
            }
        }
        if let Some(tape) = self.realgrad.as_mut() {
            for grad in tape.gradient_mut() {
                *grad *= factor;
            }
        }
        if let Some(grad) = self.gradient.as_mut() {
            for value in grad.storage_mut() {
                *value *= factor;
            }
        }
    }

    /// Scales accumulator buffers while routing tensor-backed gradients through backend policy.
    pub fn scale_accumulators_with_backend_policy(&mut self, factor: f32) -> PureResult<()> {
        if !factor.is_finite() {
            return Ok(());
        }
        if let Some(tape) = self.hypergrad.as_ref() {
            Self::validate_scaled_accumulator(tape.gradient(), factor)?;
        }
        if let Some(tape) = self.realgrad.as_ref() {
            Self::validate_scaled_accumulator(tape.gradient(), factor)?;
        }
        if let Some(grad) = self.gradient.as_ref() {
            Self::validate_scaled_accumulator(grad.data(), factor)?;
        }
        if let Some(tape) = self.hypergrad.as_mut() {
            let backend = current_tensor_util_backend_for_values(tape.gradient().len());
            tape.scale_gradient_with_backend(factor, backend)?;
        }
        if let Some(tape) = self.realgrad.as_mut() {
            let backend = current_tensor_util_backend_for_values(tape.gradient().len());
            tape.scale_gradient_with_backend(factor, backend)?;
        }
        if let Some(grad) = self.gradient.as_mut() {
            let backend = current_tensor_util_backend_for_values(grad.data().len());
            *grad = grad.scale_with_backend(factor, backend)?;
        }
        Ok(())
    }

    /// Exposes accumulated gradient buffers to a synchronization callback.
    ///
    /// Hypergrad and realgrad tapes are synchronized independently when present.
    /// The Euclidean fallback buffer is synchronized only when no tape is active,
    /// matching the update path used by [`Self::apply_step`]. All ranks
    /// exchange logical rows, regardless of local tensor storage.
    pub fn synchronize_accumulators_with<F>(&mut self, mut synchronize: F) -> PureResult<usize>
    where
        F: FnMut(&mut [f32]) -> PureResult<()>,
    {
        let mut synchronized = 0usize;
        if let Some(tape) = self.hypergrad.as_mut() {
            let gradient = tape.gradient_mut();
            if !gradient.is_empty() {
                Self::synchronize_accumulator_buffer(gradient, &mut synchronize)?;
                synchronized += 1;
            }
        }
        if let Some(tape) = self.realgrad.as_mut() {
            let gradient = tape.gradient_mut();
            if !gradient.is_empty() {
                Self::synchronize_accumulator_buffer(gradient, &mut synchronize)?;
                synchronized += 1;
            }
        }
        if self.hypergrad.is_none() && self.realgrad.is_none() {
            if let Some(grad) = self.gradient.as_mut() {
                if !grad.data().is_empty() {
                    if grad.layout() == Layout::RowMajor {
                        Self::synchronize_accumulator_buffer(grad.data_mut(), &mut synchronize)?;
                    } else {
                        let mut ordered = grad.to_layout(Layout::RowMajor)?;
                        synchronize(ordered.data_mut())?;
                        Self::validate_synchronized_accumulator(ordered.data())?;
                        *grad = ordered.to_layout(grad.layout())?;
                    }
                    synchronized += 1;
                }
            }
        }
        Ok(synchronized)
    }

    /// Returns the squared L2 norm of any accumulated gradients.
    pub fn accumulators_norm_sq(&self) -> f64 {
        let mut total = 0.0;
        if let Some(tape) = self.hypergrad.as_ref() {
            total += tape
                .gradient()
                .iter()
                .map(|&value| {
                    let v = value as f64;
                    v * v
                })
                .sum::<f64>();
        }
        if let Some(tape) = self.realgrad.as_ref() {
            total += tape
                .gradient()
                .iter()
                .map(|&value| {
                    let v = value as f64;
                    v * v
                })
                .sum::<f64>();
        }
        if self.hypergrad.is_none() && self.realgrad.is_none() {
            if let Some(grad) = self.gradient.as_ref() {
                // A restored parameter is in logical row order. The same
                // reduction order must decide whether to clip before saving.
                let Ok(grad) = grad.to_layout(Layout::RowMajor) else {
                    return f64::NAN;
                };
                total += grad
                    .data()
                    .iter()
                    .map(|&value| {
                        let v = value as f64;
                        v * v
                    })
                    .sum::<f64>();
            }
        }
        total
    }

    /// Validates a learning-rate scale against every attached tape without
    /// mutating the parameter.
    pub fn validate_learning_rate_scale(&self, factor: f32) -> PureResult<()> {
        if factor <= 0.0 || !factor.is_finite() {
            return Err(TensorError::NonPositiveLearningRate { rate: factor });
        }
        if let Some(tape) = self.hypergrad.as_ref() {
            let next = tape.learning_rate() * factor;
            if next <= 0.0 || !next.is_finite() {
                return Err(TensorError::NonPositiveLearningRate { rate: next });
            }
        }
        if let Some(tape) = self.realgrad.as_ref() {
            let next = tape.learning_rate() * factor;
            if next <= 0.0 || !next.is_finite() {
                return Err(TensorError::NonPositiveLearningRate { rate: next });
            }
        }
        Ok(())
    }

    /// Scales attached tape learning rates after validating the complete local
    /// update. Unlike [`Self::scale_learning_rate`], failures are explicit.
    pub fn try_scale_learning_rate(&mut self, factor: f32) -> PureResult<()> {
        self.validate_learning_rate_scale(factor)?;
        if let Some(tape) = self.hypergrad.as_mut() {
            tape.scale_learning_rate(factor);
        }
        if let Some(tape) = self.realgrad.as_mut() {
            tape.scale_learning_rate(factor);
        }
        Ok(())
    }

    /// Scales attached tape learning rates when the requested update is valid.
    /// Prefer [`Self::try_scale_learning_rate`] at optimizer boundaries.
    pub fn scale_learning_rate(&mut self, factor: f32) {
        let _ = self.try_scale_learning_rate(factor);
    }

    pub(crate) fn row_major_value(&self) -> PureResult<std::borrow::Cow<'_, Tensor>> {
        if self.value.layout() == Layout::RowMajor {
            Ok(std::borrow::Cow::Borrowed(self.value()))
        } else {
            Ok(std::borrow::Cow::Owned(
                self.value.to_layout(Layout::RowMajor)?,
            ))
        }
    }

    // Both packers understand column-major storage. Only materialize
    // stripes on a cache miss, keeping the original stamp and layout.
    fn pack_input(&self) -> PureResult<std::borrow::Cow<'_, Tensor>> {
        if matches!(self.value.layout(), Layout::Chimera { .. }) {
            self.row_major_value()
        } else {
            Ok(std::borrow::Cow::Borrowed(self.value()))
        }
    }

    /// Ensures a prepacked representation of the parameter is available for matmul.
    pub fn ensure_matmul_pack(&self) -> PureResult<PackedB> {
        // A caller may still read raw slices in its VJP. Keep the packer's
        // layout restrictions even if another path has populated the cache.
        if matches!(self.value.layout(), Layout::Chimera { .. }) {
            return PackedB::from_tensor(self.value(), Tile::col_major());
        }
        self.ensure_logical_matmul_pack()
    }

    pub(crate) fn ensure_logical_matmul_pack(&self) -> PureResult<PackedB> {
        if let Some(existing) = self.packed_matmul.borrow().as_ref() {
            if existing.stamp.matches(self.value()) {
                return Ok(existing.pack.clone());
            }
        }
        let pack = PackedB::from_tensor(self.pack_input()?.as_ref(), Tile::col_major())?;
        *self.packed_matmul.borrow_mut() = self.value.content_stamp().map(|stamp| ParameterPack {
            pack: pack.clone(),
            stamp,
        });
        Ok(pack)
    }

    /// Ensures a prepacked representation of the parameter transpose is available for matmul.
    pub fn ensure_matmul_transpose_pack(&self) -> PureResult<PackedB> {
        if matches!(self.value.layout(), Layout::Chimera { .. }) {
            return PackedB::from_tensor_transpose(self.value(), Tile::col_major());
        }
        self.ensure_logical_matmul_transpose_pack()
    }

    pub(crate) fn ensure_logical_matmul_transpose_pack(&self) -> PureResult<PackedB> {
        if let Some(existing) = self.packed_matmul_transpose.borrow().as_ref() {
            if existing.stamp.matches(self.value()) {
                return Ok(existing.pack.clone());
            }
        }
        let pack = PackedB::from_tensor_transpose(self.pack_input()?.as_ref(), Tile::col_major())?;
        *self.packed_matmul_transpose.borrow_mut() =
            self.value.content_stamp().map(|stamp| ParameterPack {
                pack: pack.clone(),
                stamp,
            });
        Ok(pack)
    }

    pub(crate) fn validate_finite(&self, label: &'static str) -> PureResult<()> {
        let mut cached = self.finite_stamp.borrow_mut();
        if cached
            .as_ref()
            .is_some_and(|stamp| stamp.matches(&self.value))
        {
            return Ok(());
        }
        *cached = None;
        if let Some(&value) = self.value.data().iter().find(|value| !value.is_finite()) {
            return Err(TensorError::NonFiniteValue { label, value });
        }
        *cached = self.value.content_stamp();
        Ok(())
    }

    fn invalidate_value_caches(&self) {
        self.packed_matmul.borrow_mut().take();
        self.packed_matmul_transpose.borrow_mut().take();
        self.finite_stamp.borrow_mut().take();
    }

    /// Replace a parameter, preserving the incoming tensor's explicit layout.
    pub fn load_value(&mut self, value: &Tensor) -> PureResult<()> {
        self.assert_shape(value)?;
        *self.value_mut() = value.clone();
        Ok(())
    }

    // A state dictionary represents logical coordinates, like a weights
    // file. Unlike load_value, it is not a request to change storage order.
    pub(crate) fn restore_state_value(&mut self, value: &Tensor) -> PureResult<()> {
        self.assert_shape(value)?;
        let logical = value.to_layout(Layout::RowMajor)?;
        *self.value_mut() = logical;
        Ok(())
    }

    // Bias and gain kernels consume slices in logical order. In particular
    // even a single row can have physically permuted stripes.
    pub(crate) fn logical_row(&self) -> PureResult<std::borrow::Cow<'_, [f32]>> {
        debug_assert_eq!(self.value.shape().0, 1);
        match self.value.layout() {
            Layout::RowMajor | Layout::ColMajor => {
                Ok(std::borrow::Cow::Borrowed(self.value.data()))
            }
            _ => Ok(std::borrow::Cow::Owned(
                self.value.to_layout(Layout::RowMajor)?.data().to_vec(),
            )),
        }
    }

    /// Commit an entirely prevalidated resident handoff, including pack invalidation.
    pub(crate) fn commit_resident_value(&mut self, value: Tensor, reset_optimizer: bool) {
        *self.value_mut() = value;
        if reset_optimizer {
            self.gradient = None;
            self.hypergrad = None;
            self.realgrad = None;
        }
    }
}

fn parameter_value_fingerprint(name: &str, value: &Tensor) -> PureResult<String> {
    const FNV_OFFSET: u64 = 0xcbf29ce484222325;
    const FNV_PRIME: u64 = 0x100000001b3;

    let mut hash = FNV_OFFSET;
    let mut write = |bytes: &[u8]| {
        for &byte in bytes {
            hash ^= u64::from(byte);
            hash = hash.wrapping_mul(FNV_PRIME);
        }
    };
    write(name.as_bytes());
    let (rows, cols) = value.shape();
    write(&(rows as u64).to_le_bytes());
    write(&(cols as u64).to_le_bytes());
    for scalar in value.to_layout(Layout::RowMajor)?.data() {
        write(&scalar.to_bits().to_le_bytes());
    }
    Ok(format!("row-v1:{hash:016x}"))
}

pub(crate) fn validate_state_parameters<M: Module + ?Sized>(
    module: &M,
    state: &HashMap<String, Tensor>,
) -> PureResult<()> {
    module.visit_parameters(&mut |param| {
        let value = state
            .get(param.name())
            .ok_or_else(|| TensorError::MissingParameter {
                name: param.name().to_string(),
            })?;
        param.assert_shape(value)
    })
}

/// High-level module trait inspired by PyTorch's `nn.Module` but expressed in
/// pure Rust so it can be used from WebGPU, HIP, or CPU flows alike.
pub trait Module {
    /// An explicit GPU-input/GPU-output forward on the original Module. Unknown
    /// modules reject instead of reading back or running their CPU implementation.
    #[cfg(feature = "wgpu")]
    fn forward_resident(
        &self,
        _input: &st_backend_wgpu::resident_tensor::ResidentTensor,
    ) -> Result<st_backend_wgpu::resident_tensor::ResidentTensor, crate::resident::InferenceError>
    {
        Err(crate::resident::InferenceError::UnsupportedModule(
            std::any::type_name::<Self>(),
        ))
    }

    /// Explicit terminal forward. Implementations submit ordinary GPU execution
    /// first, then capture the output; reading the returned snapshot is explicit.
    /// Unknown modules reject rather than emulate this through hidden readback.
    #[cfg(feature = "wgpu")]
    fn forward_resident_snapshot(
        &self,
        _input: &st_backend_wgpu::resident_tensor::ResidentTensor,
    ) -> Result<st_backend_wgpu::resident_tensor::TensorReadback, crate::resident::InferenceError>
    {
        Err(crate::resident::InferenceError::UnsupportedModule(
            std::any::type_name::<Self>(),
        ))
    }

    #[cfg(feature = "wgpu")]
    fn resident_forward_stats(&self) -> Option<crate::resident::ResidentForwardStats> {
        None
    }

    #[cfg(feature = "wgpu")]
    fn clear_resident_forward_cache(&self) {}

    /// Explicit parameter ownership in inference-lowering slot order. Every
    /// parameter must appear once, with its graph role and a unique name. The
    /// immutable/mutable visitors must expose these same actual parameters.
    /// Opt in explicitly; inference support alone never guesses this mapping.
    fn resident_parameter_bindings(
        &self,
    ) -> Result<Vec<crate::resident::ResidentParameterBinding<'_>>, crate::resident::InferenceError>
    {
        Err(crate::resident::InferenceError::UnsupportedModule(
            std::any::type_name::<Self>(),
        ))
    }

    /// Explicit inference descriptors. Plans freeze their values; descriptors
    /// may share live parameters. Unknown modules never silently run on CPU.
    fn inference_ops(
        &self,
    ) -> Result<Vec<crate::resident::InferenceOp>, crate::resident::InferenceError> {
        Err(crate::resident::InferenceError::UnsupportedModule(
            std::any::type_name::<Self>(),
        ))
    }

    /// Append the same descriptors as `inference_ops`, without a temporary
    /// vector per child. Optional companion optimization, not a second lowering.
    /// Implementations must leave the existing prefix intact, including on error.
    /// Callers discard the appended suffix on error. The default preserves
    /// existing custom modules that implement only `inference_ops`.
    fn append_inference_ops(
        &self,
        operations: &mut Vec<crate::resident::InferenceOp>,
    ) -> Result<(), crate::resident::InferenceError> {
        operations.extend(self.inference_ops()?);
        Ok(())
    }

    /// Runs a forward pass.
    fn forward(&self, input: &Tensor) -> PureResult<Tensor>;

    /// Runs the same host forward while transferring ownership of the input.
    ///
    /// Implementations may reuse unaliased storage, but must preserve `forward`
    /// semantics, backend policy and any retained or externally shared values.
    /// Keep activations needed by backward alive before transferring ownership.
    /// The default preserves existing modules without requiring an override.
    fn forward_owned(&self, input: Tensor) -> PureResult<Tensor> {
        self.forward(&input)
    }

    /// Forward without retaining a container's backward activations. This is
    /// not evaluation mode; individual layers may still retain their own state.
    /// Containers override this to propagate the request to nested children.
    fn forward_untracked_owned(&self, input: Tensor) -> PureResult<Tensor> {
        self.forward_owned(input)
    }

    /// Propagates a gradient backwards. Implementations should populate the
    /// relevant parameter accumulators before returning the gradient with
    /// respect to `input`.
    fn backward(&mut self, input: &Tensor, grad_output: &Tensor) -> PureResult<Tensor>;

    /// Pull back without consuming the latest forward state. Containers and
    /// band schedules use this for multiple cotangents of the same prediction.
    /// The caller must keep input, parameters and layer state unchanged.
    /// Modules whose ordinary backward consumes a cache must override this;
    /// the default is suitable for stateless or already reusable pullbacks.
    fn backward_retained(&mut self, input: &Tensor, grad_output: &Tensor) -> PureResult<Tensor> {
        self.backward(input, grad_output)
    }

    /// Visits immutable parameters.
    fn visit_parameters(
        &self,
        visitor: &mut dyn FnMut(&Parameter) -> PureResult<()>,
    ) -> PureResult<()>;

    /// Visits mutable parameters.
    ///
    /// Implementations must expose the same parameter names as
    /// [`Self::visit_parameters`] and must not perform fallible work after a
    /// successful visitor call. Trainer checkpoint restore relies on this
    /// stable traversal contract to commit a fully prevalidated state.
    fn visit_parameters_mut(
        &mut self,
        visitor: &mut dyn FnMut(&mut Parameter) -> PureResult<()>,
    ) -> PureResult<()>;

    /// Propagates an Above/Here/Beneath gradient schedule through the module.
    fn backward_bands(&mut self, input: &Tensor, bands: &GradientBands) -> PureResult<Tensor> {
        let (rows, cols) = input.shape();
        let mut total = Tensor::zeros(rows, cols)?;
        for (band, grad) in bands.iter_labeled() {
            let backend = current_tensor_util_backend_for_values(grad.data().len());
            if grad.squared_l2_norm_with_backend(backend)? == 0.0 {
                continue;
            }
            self.begin_backward_band_pass(band, grad)?;
            let result = self.backward_retained(input, grad);
            self.end_backward_band_pass(band)?;
            let contribution = result?;
            let backend = current_tensor_util_backend_for_values(total.data().len());
            total.add_scaled_with_backend(&contribution, 1.0, backend)?;
        }
        Ok(total)
    }

    /// Announces the start of a band-specific backward replay.
    fn begin_backward_band_pass(
        &mut self,
        _band: RoundtableBand,
        _gradient: &Tensor,
    ) -> PureResult<()> {
        Ok(())
    }

    /// Announces the end of a band-specific backward replay.
    fn end_backward_band_pass(&mut self, _band: RoundtableBand) -> PureResult<()> {
        Ok(())
    }

    /// Applies the latest roundtable band signal before a backward pass.
    fn apply_roundtable_band(&mut self, _signal: &RoundtableBandSignal) -> PureResult<()> {
        Ok(())
    }

    /// Clears any previously applied roundtable directives.
    fn clear_roundtable_band(&mut self) -> PureResult<()> {
        Ok(())
    }

    /// Optional hook that allows modules to infuse raw text into their state.
    ///
    /// Layers that support Z-space resonance (e.g. wave gates) can override this
    /// and translate the provided string into parameter updates via
    /// [`Parameter::absorb_text`].
    ///
    /// The default implementation is a no-op so callers can broadcast a single
    /// infusion signal through composite modules (such as
    /// [`crate::layers::sequential::Sequential`])
    /// without needing per-layer feature checks.
    fn infuse_text(&mut self, _text: &str) -> PureResult<()> {
        Ok(())
    }

    /// Enables or disables training mode.
    ///
    /// The default implementation is a no-op so stateless layers (or layers
    /// without distinct training/evaluation behaviour) don't need to implement
    /// it. Stateful layers such as dropout or batch normalisation should
    /// override it to toggle their internal mode.
    fn set_training(&mut self, _training: bool) -> PureResult<()> {
        Ok(())
    }

    /// Convenience helper that switches the module into training mode.
    fn train(&mut self) -> PureResult<()> {
        self.set_training(true)
    }

    /// Convenience helper that switches the module into evaluation mode.
    fn eval(&mut self) -> PureResult<()> {
        self.set_training(false)
    }

    /// Attaches a hypergrad tape to every parameter.
    fn attach_hypergrad(&mut self, curvature: f32, learning_rate: f32) -> PureResult<()> {
        self.visit_parameters_mut(&mut |param| param.attach_hypergrad(curvature, learning_rate))
    }

    /// Attaches a hypergrad tape using a shared topos.
    fn attach_hypergrad_with_topos(
        &mut self,
        curvature: f32,
        learning_rate: f32,
        topos: OpenCartesianTopos,
    ) -> PureResult<()> {
        self.visit_parameters_mut(&mut |param| {
            param.attach_hypergrad_with_topos(curvature, learning_rate, topos.clone())
        })
    }

    /// Attaches a realgrad tape to every parameter.
    fn attach_realgrad(&mut self, learning_rate: f32) -> PureResult<()> {
        self.visit_parameters_mut(&mut |param| param.attach_realgrad(learning_rate))
    }

    /// Applies every parameter update.
    fn apply_step(&mut self, fallback_lr: f32) -> PureResult<()> {
        self.visit_parameters_mut(&mut |param| param.apply_step(fallback_lr))
    }

    /// Applies every parameter update while routing the gradients through the provided adapter.
    fn apply_step_with_adapter(
        &mut self,
        fallback_lr: f32,
        adapter: Option<&mut dyn LocalLearningRateAdapter>,
    ) -> PureResult<()> {
        if let Some(adapter) = adapter {
            let adapter_ref = adapter;
            self.visit_parameters_mut(&mut |param| {
                param.apply_step_with_adapter(fallback_lr, Some(&mut *adapter_ref))
            })
        } else {
            self.apply_step(fallback_lr)
        }
    }

    /// Scales optimizer rates without changing parameter values. Cache-owning
    /// modules whose mutable visitor invalidates forward state should override
    /// this optimizer-only operation, prevalidating every rate before mutation.
    fn scale_learning_rates(&mut self, factor: f32) -> PureResult<()> {
        crate::optim::validate_module_learning_rate_scale(self, factor)?;
        self.visit_parameters_mut(&mut |parameter| parameter.try_scale_learning_rate(factor))
    }

    /// Clears accumulators without changing parameter values or forward state.
    /// Containers with cache-owning children should delegate to their children
    /// rather than use a mutable parameter visitor that invalidates captures.
    fn zero_accumulators(&mut self) -> PureResult<()> {
        self.visit_parameters_mut(&mut |param| {
            param.zero_gradient();
            Ok(())
        })
    }

    /// Optional hook that surfaces activation drift telemetry for ψ metering.
    ///
    /// Implementations may override this to provide a smoothed scalar that
    /// captures how far their activations drifted during the most recent step.
    /// Returning `None` indicates that the module does not contribute drift
    /// telemetry, allowing the ψ meter to fall back to zero for that component.
    fn psi_probe(&self) -> Option<f32> {
        None
    }

    #[cfg(feature = "psychoid")]
    fn psychoid_sample(&self, _input: &Tensor, _output: &Tensor) -> Option<PsychoidSample> {
        None
    }

    /// Allows modules to describe the device they expect to run on. The default
    /// implementation simply returns `None` which indicates the module is agnostic.
    fn preferred_device(&self) -> Option<DeviceCaps> {
        None
    }

    /// Captures a copy of every parameter tensor keyed by its canonical name.
    fn state_dict(&self) -> PureResult<HashMap<String, Tensor>> {
        let mut state = HashMap::new();
        self.visit_parameters(&mut |param| {
            state.insert(param.name().to_string(), param.value().clone());
            Ok(())
        })?;
        Ok(state)
    }

    /// Validate without invalidating a forward pass or changing any parameter.
    /// Modules with custom restore rules should check their buffers here too,
    /// so a container can validate every child before loading the first one.
    fn validate_state_dict(&self, state: &HashMap<String, Tensor>) -> PureResult<()> {
        validate_state_parameters(self, state)
    }

    /// Restores parameters from a state dictionary produced by [`Module::state_dict`].
    fn load_state_dict(&mut self, state: &HashMap<String, Tensor>) -> PureResult<()> {
        self.validate_state_dict(state)?;
        self.visit_parameters_mut(&mut |param| {
            let Some(value) = state.get(param.name()) else {
                return Err(TensorError::MissingParameter {
                    name: param.name().to_string(),
                });
            };
            param.restore_state_value(value)
        })
    }
}

#[cfg(test)]
mod content_stamp_tests;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parameter_absorbs_waves_without_hypergrad() {
        let encoder = LanguageWaveEncoder::new(-1.1, 0.6).unwrap();
        let wave = encoder.encode_wave("flux").unwrap();
        let tensor = wave.to_tensor().unwrap();
        let mut param = Parameter::new("gate", Tensor::zeros(1, tensor.shape().1).unwrap());
        param.accumulate_complex_wave(&wave).unwrap();
        assert!(param.gradient().is_some());
        param.absorb_text(&encoder, "flux").unwrap();
        assert!(param.gradient().unwrap().squared_l2_norm() > 0.0);
    }

    #[test]
    fn parameter_streams_wave_through_hypergrad() {
        let encoder = LanguageWaveEncoder::new(-0.95, 0.8).unwrap();
        let wave = encoder.encode_wave("spiral").unwrap();
        let tensor = wave.to_tensor().unwrap();
        let mut param = Parameter::new("gate", Tensor::zeros(1, tensor.shape().1).unwrap());
        param.attach_hypergrad(encoder.curvature(), 0.05).unwrap();
        param.accumulate_complex_wave(&wave).unwrap();
        param.absorb_text(&encoder, "spiral").unwrap();
        assert!(param.hypergrad().is_some());
        param.apply_step(0.01).unwrap();
    }

    #[test]
    fn parameter_streams_wave_through_realgrad() {
        let encoder = LanguageWaveEncoder::new(-0.9, 0.7).unwrap();
        let wave = encoder.encode_wave("realgrad").unwrap();
        let tensor = wave.to_tensor().unwrap();
        let mut param = Parameter::new("gate", Tensor::zeros(1, tensor.shape().1).unwrap());
        param.attach_realgrad(0.02).unwrap();
        param.accumulate_complex_wave(&wave).unwrap();
        param.absorb_text(&encoder, "realgrad").unwrap();
        assert!(param.realgrad().is_some());
        param.apply_step(0.05).unwrap();
    }

    struct FixedAdapter {
        factor: f32,
    }

    impl LocalLearningRateAdapter for FixedAdapter {
        fn scale_factor(&mut self, _: &str, _: &SpectralFeatureSample) -> f32 {
            self.factor
        }
    }

    #[test]
    fn parameter_pair_rejects_last_tape_failure_without_partial_commit() {
        use st_tensor::topos::{
            ToposOptimizerStateControl, TOPOS_OPTIMIZER_GRADIENT_BIAS_BASIS_DIM,
        };
        for adapted in [false, true] {
            let mut p = Parameter::new("weight", Tensor::from_vec(1, 2, vec![0.4, -0.3]).unwrap());
            p.attach_hypergrad(-1.0, 0.1).unwrap();
            let control = ToposOptimizerStateControl::new(
                0.0,
                [0.0; TOPOS_OPTIMIZER_GRADIENT_BIAS_BASIS_DIM],
                1.0,
                0.5,
            )
            .unwrap();
            let h = p.hypergrad_mut().unwrap();
            h.configure_optimizer_state(control);
            h.gradient_mut().fill(0.125);
            p.apply_step(0.01).unwrap();
            assert_ne!(p.hypergrad().unwrap().optimizer_momentum(), &[0.0, 0.0]);
            p.attach_realgrad(f32::MAX).unwrap();
            p.hypergrad_mut()
                .unwrap()
                .gradient_mut()
                .copy_from_slice(&[0.2, 0.6]);
            p.realgrad_mut()
                .unwrap()
                .gradient_mut()
                .copy_from_slice(&[if adapted { 0.75 } else { 2.0 }, -0.25]);
            let before = p.optimizer_checkpoint_state();
            let original = p.value().clone();
            let mut adapter = FixedAdapter { factor: 2.0 };
            let result = if adapted {
                p.apply_step_with_adapter(0.01, Some(&mut adapter))
            } else {
                p.apply_step(0.01)
            };
            assert!(matches!(
                result,
                Err(TensorError::NonFiniteValue {
                    label: "realgrad_delta",
                    ..
                })
            ));
            assert_eq!(p.value(), &original);
            assert_eq!(p.optimizer_checkpoint_state(), before);
            if adapted {
                // This was an overflow only at the doubled scale.
                p.apply_step(0.01).unwrap();
            }
        }
    }

    #[test]
    fn layout_gate_in_memory_bias_matches_serialized_weights() {
        let mut layer = crate::layers::linear::Linear::new("x", 2, 4).unwrap();
        let mut state = layer.state_dict().unwrap();
        let logical = vec![1., 2., 3., 4.];
        let bias = Tensor::from_vec(1, 4, logical.clone())
            .unwrap()
            .to_layout(Layout::Chimera {
                stripes: 2,
                tile: 2,
            })
            .unwrap();
        assert_ne!(bias.data(), logical);
        state.insert("x::bias".into(), bias);
        let input = Tensor::zeros(1, 2).unwrap();
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("weights.json");
        crate::io::save_state_dict_json(&state, &path).unwrap();
        let loaded = crate::io::load_state_dict_json(&path).unwrap();
        layer.load_state_dict(&loaded).unwrap();
        assert_eq!(layer.forward(&input).unwrap().data(), logical);
        let mut layer = crate::layers::linear::Linear::new("x", 2, 4).unwrap();
        layer.load_state_dict(&state).unwrap();
        assert_eq!(layer.forward(&input).unwrap().data(), logical);
    }

    fn striped(values: &[f32]) -> Tensor {
        Tensor::from_vec(1, 4, values.to_vec())
            .unwrap()
            .to_layout(Layout::Chimera {
                stripes: 2,
                tile: 2,
            })
            .unwrap()
    }

    #[test]
    fn layout_gate_restore_over_preexisting_striped_bias() {
        let mut layer = crate::layers::linear::Linear::new("x", 2, 4).unwrap();
        let input = Tensor::zeros(1, 2).unwrap();
        let mut state = layer.state_dict().unwrap();
        layer
            .visit_parameters_mut(&mut |p| {
                if p.name() == "x::bias" {
                    *p.value_mut() = striped(&[4., 3., 2., 1.]);
                }
                Ok(())
            })
            .unwrap();
        state.insert(
            "x::bias".into(),
            Tensor::from_vec(1, 4, vec![1., 2., 3., 4.]).unwrap(),
        );
        layer.load_state_dict(&state).unwrap();
        assert_eq!(layer.forward(&input).unwrap().data(), &[1., 2., 3., 4.]);
        layer
            .visit_parameters_mut(&mut |p| {
                if p.name() == "x::bias" {
                    *p.value_mut() = striped(&[4., 3., 2., 1.]);
                }
                Ok(())
            })
            .unwrap();
        assert_eq!(layer.forward(&input).unwrap().data(), &[4., 3., 2., 1.]);
    }

    #[test]
    fn layout_gate_restore_scaler_with_striped_baseline() {
        let mut layer =
            crate::layers::scaler::Scaler::from_gain("x", striped(&[4., 3., 2., 1.])).unwrap();
        let ones = Tensor::from_vec(1, 4, vec![1.; 4]).unwrap();
        let state = HashMap::from([(
            "x::gain".to_string(),
            Tensor::from_vec(1, 4, vec![1., 2., 3., 4.]).unwrap(),
        )]);
        layer.load_state_dict(&state).unwrap();
        assert_eq!(layer.forward(&ones).unwrap().data(), &[1., 2., 3., 4.]);
        let layer =
            crate::layers::scaler::Scaler::from_gain("x", striped(&[4., 3., 2., 1.])).unwrap();
        assert_eq!(layer.forward(&ones).unwrap().data(), &[4., 3., 2., 1.]);
    }

    #[test]
    fn layout_gate_restore_striped_lora_base() {
        let mut layer = crate::layers::lora_linear::LoraLinear::new("x", 2, 4, 1, 2.).unwrap();
        let weight = Tensor::from_vec(2, 4, vec![1., 2., 3., 4., 5., 6., 7., 8.])
            .unwrap()
            .to_layout(Layout::Chimera {
                stripes: 2,
                tile: 2,
            })
            .unwrap();
        let state = HashMap::from([
            ("x::weight".to_string(), weight),
            ("x::bias".to_string(), striped(&[1., 2., 3., 4.])),
        ]);
        layer.load_base_state_dict(&state).unwrap();
        assert_eq!(
            layer.forward(&Tensor::zeros(1, 2).unwrap()).unwrap().data(),
            &[1., 2., 3., 4.]
        );
        let input = Tensor::from_vec(1, 2, vec![0., 1.]).unwrap();
        assert_eq!(layer.forward(&input).unwrap().data(), &[6., 8., 10., 12.]);
    }

    #[test]
    fn layout_gate_direct_striped_scaler_same_values_no_drift() {
        let values = [1., 2., 3., 4.];
        let mut layer = crate::layers::scaler::Scaler::from_gain(
            "x",
            Tensor::from_vec(1, 4, values.to_vec()).unwrap(),
        )
        .unwrap();
        layer
            .visit_parameters_mut(&mut |p| p.load_value(&striped(&values)))
            .unwrap();
        assert_eq!(layer.psi_components().unwrap().unwrap().data(), &[0.; 4]);
        assert_eq!(layer.psi_probe(), Some(0.));
    }

    #[test]
    fn layout_gate_direct_striped_linear_packs() {
        let mut layer = crate::layers::linear::Linear::new("x", 2, 4).unwrap();
        let layout = Layout::Chimera {
            stripes: 2,
            tile: 2,
        };
        let weight = Tensor::from_vec(2, 4, vec![1., 2., 3., 4., 5., 6., 7., 8.])
            .unwrap()
            .to_layout(layout)
            .unwrap();
        let input = Tensor::from_vec(1, 2, vec![0., 1.]).unwrap();
        let seed = Tensor::from_vec(1, 4, vec![0., 1., 0., 0.]).unwrap();
        layer.forward(&input).unwrap();
        layer.backward(&input, &seed).unwrap();
        layer
            .visit_parameters_mut(&mut |p| {
                if p.name() == "x::weight" {
                    p.load_value(&weight)?;
                } else {
                    p.load_value(&striped(&[1., 2., 3., 4.]))?;
                }
                Ok(())
            })
            .unwrap();
        let expected = [1., 2., 3., 4., 5., 6., 7., 8.];
        {
            let p = layer.weight();
            p.ensure_logical_matmul_pack().unwrap();
            p.ensure_logical_matmul_transpose_pack().unwrap();
            // Hold the read borrows: a second call must not rebuild either pack.
            let normal = p.packed_matmul.borrow();
            let transpose = p.packed_matmul_transpose.borrow();
            assert!(normal.as_ref().unwrap().stamp.matches(p.value()));
            assert!(transpose.as_ref().unwrap().stamp.matches(p.value()));
            p.ensure_logical_matmul_pack().unwrap();
            p.ensure_logical_matmul_transpose_pack().unwrap();
            assert!(p.ensure_matmul_pack().is_err());
            assert!(p.ensure_matmul_transpose_pack().is_err());
            assert_eq!(p.value().layout(), layout);
        }
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("model");
        let state = layer.state_dict().unwrap();
        crate::io::save_state_dict_bincode(&state, &path).unwrap();
        assert_eq!(
            crate::io::load_state_dict_bincode(&path).unwrap()["x::weight"].data(),
            expected
        );
        crate::io::save_state_dict_json(&state, &path).unwrap();
        assert_eq!(
            crate::io::load_state_dict_json(&path).unwrap()["x::weight"].data(),
            expected
        );
        for before in [layout, Layout::RowMajor] {
            assert_eq!(layer.forward(&input).unwrap().data(), &[6., 8., 10., 12.]);
            assert_eq!(layer.weight().value().layout(), before);
            assert_eq!(layer.backward(&input, &seed).unwrap().data(), &[2., 6.]);
            assert_eq!(layer.weight().value().layout(), Layout::RowMajor);
        }
        // Linear accumulates gradients in logical order after the VJP.
        assert_eq!(layer.weight().value().layout(), Layout::RowMajor);
        assert_eq!(layer.weight().value().data(), expected);
    }

    #[test]
    fn layout_gate_direct_striped_conv1d_logical_pullback() {
        use crate::layers::conv::Conv1d;
        let mut layer = Conv1d::new("x", 1, 1, 4, 1, 0, 1).unwrap();
        let logical = [1., 2., 3., 4.];
        layer
            .visit_parameters_mut(&mut |p| {
                if p.name() == "x::weight" {
                    p.load_value(&striped(&logical))?;
                }
                Ok(())
            })
            .unwrap();
        let input = Tensor::from_vec(1, 4, vec![0., 1., 0., 0.]).unwrap();
        let seed = Tensor::from_vec(1, 1, vec![1.]).unwrap();
        assert_eq!(layer.forward(&input).unwrap().data(), &[2.]);
        assert_eq!(layer.backward(&input, &seed).unwrap().data(), logical);
        layer.apply_step(0.5).unwrap();
        assert_eq!(layer.forward(&input).unwrap().data(), &[1.]);
    }

    #[test]
    fn layout_gate_direct_striped_conv1d_bias() {
        use crate::layers::conv::Conv1d;
        let mut layer = Conv1d::new("x", 1, 4, 1, 1, 0, 1).unwrap();
        let logical = [1., 2., 3., 4.];
        layer
            .visit_parameters_mut(&mut |p| {
                if p.name() == "x::bias" {
                    p.load_value(&striped(&logical))?;
                }
                Ok(())
            })
            .unwrap();
        assert_eq!(
            layer.forward(&Tensor::zeros(1, 1).unwrap()).unwrap().data(),
            logical
        );
    }

    #[test]
    fn layout_gate_direct_striped_general_packs_remain_strict() {
        let p = Parameter::new("x", striped(&[1., 2., 3., 4.]));
        assert!(p.ensure_matmul_pack().is_err());
        assert!(p.ensure_matmul_transpose_pack().is_err());
    }

    fn check_direct_normalization(layer: &mut dyn Module) {
        layer
            .visit_parameters_mut(&mut |p| {
                if p.name().ends_with("beta") {
                    p.load_value(&striped(&[1., 2., 3., 4.]))?;
                } else if p.name().ends_with("gamma") {
                    p.load_value(&striped(&[4., 3., 2., 1.]))?;
                }
                Ok(())
            })
            .unwrap();
        let state = layer.state_dict().unwrap();
        let input =
            Tensor::from_vec(3, 4, vec![1., 2., 3., 4., 0., 1., 0., 1., -2., 1., 4., 0.]).unwrap();
        // Distinct column sums make a swap of the two middle bias gradients visible.
        let seed =
            Tensor::from_vec(3, 4, vec![1., 0., 3., 0., 0., 2., 0., 4., 0., 0., 0., 0.]).unwrap();
        fn update(layer: &mut dyn Module) -> Vec<(String, Vec<f32>, Vec<f32>)> {
            let mut rows = Vec::new();
            layer
                .visit_parameters_mut(&mut |p| {
                    let grad = p
                        .gradient()
                        .unwrap()
                        .to_layout(Layout::RowMajor)?
                        .data()
                        .to_vec();
                    p.apply_step(0.125)?;
                    rows.push((
                        p.name().to_owned(),
                        grad,
                        p.value().to_layout(Layout::RowMajor)?.data().to_vec(),
                    ));
                    p.zero_gradient();
                    Ok(())
                })
                .unwrap();
            assert_eq!(rows.len(), 2);
            rows
        }
        let out = layer.forward(&input).unwrap();
        let dx = layer.backward(&input, &seed).unwrap();
        let direct = update(layer);
        layer.load_state_dict(&state).unwrap();
        let restored = layer.forward(&input).unwrap();
        let restored_dx = layer.backward(&input, &seed).unwrap();
        assert_eq!(direct, update(layer));
        assert_eq!(out.data(), restored.data());
        assert_eq!(dx.data(), restored_dx.data());
    }

    #[test]
    fn layout_gate_direct_striped_batch_norm() {
        use crate::layers::normalization::BatchNorm1d;
        check_direct_normalization(&mut BatchNorm1d::new("x", 4, 0.2, 1e-5).unwrap());
    }

    #[test]
    fn layout_gate_direct_striped_zspace_batch_norm() {
        use crate::layers::normalization::ZSpaceBatchNorm1d;
        check_direct_normalization(&mut ZSpaceBatchNorm1d::new("x", 4, -1., 0.2, 1e-5).unwrap());
    }

    #[test]
    fn layout_gate_direct_striped_layer_norm() {
        use crate::layers::normalization::LayerNorm;
        check_direct_normalization(&mut LayerNorm::new("x", 4, -1., 1e-5).unwrap());
    }

    #[test]
    fn layout_gate_direct_striped_zspace_layer_norm() {
        use crate::layers::normalization::ZSpaceLayerNorm;
        check_direct_normalization(&mut ZSpaceLayerNorm::new("x", 4, -1., 1e-5).unwrap());
    }

    #[test]
    fn layout_gate_restore_striped_running_buffers() {
        use crate::layers::normalization::{BatchNorm1d, ZSpaceBatchNorm1d};
        let mut standard = BatchNorm1d::new("x", 4, 0.2, 1e-5).unwrap();
        let mut geometric = ZSpaceBatchNorm1d::new("x", 4, -1., 0.2, 1e-5).unwrap();
        for layer in [&mut standard as &mut dyn Module, &mut geometric] {
            let mut state = layer.state_dict().unwrap();
            state.insert("x::running_mean".to_string(), striped(&[1., 2., 3., 4.]));
            state.insert("x::running_var".to_string(), striped(&[5., 6., 7., 8.]));
            layer.load_state_dict(&state).unwrap();
            let restored = layer.state_dict().unwrap();
            assert_eq!(restored["x::running_mean"].data(), &[1., 2., 3., 4.]);
            assert_eq!(restored["x::running_var"].data(), &[5., 6., 7., 8.]);
        }
    }

    #[test]
    fn layout_gate_bad_late_shape_does_not_mutate_linear() {
        let mut layer = crate::layers::linear::Linear::new("x", 2, 2).unwrap();
        let before = layer.state_dict().unwrap();
        let mut incoming = before.clone();
        incoming.insert(
            "x::weight".into(),
            Tensor::from_vec(2, 2, vec![23.; 4]).unwrap(),
        );
        incoming.insert("x::bias".into(), Tensor::zeros(2, 1).unwrap());
        assert!(layer.load_state_dict(&incoming).is_err());
        let after = layer.state_dict().unwrap();
        for (name, tensor) in before {
            assert_eq!(tensor.data(), after[&name].data(), "{name}");
        }
    }

    #[test]
    fn layout_gate_preflight_visits_late_buffers_before_an_earlier_layer() {
        use crate::layers::{
            linear::Linear,
            normalization::{BatchNorm1d, ZSpaceBatchNorm1d},
            sequential::Sequential,
        };
        let mut seq = Sequential::new();
        seq.push(Linear::new("x", 2, 2).unwrap());
        seq.push(BatchNorm1d::new("bn", 2, 0.2, 1e-5).unwrap());
        seq.push(ZSpaceBatchNorm1d::new("z", 2, -1.0, 0.2, 1e-5).unwrap());
        let before = seq.state_dict().unwrap();
        for key in ["z::beta", "bn::running_var", "z::projector_gain"] {
            let mut incoming = before.clone();
            incoming.insert(
                "x::weight".into(),
                Tensor::from_vec(2, 2, vec![23.; 4]).unwrap(),
            );
            assert!(incoming.remove(key).is_some());
            if key != "z::beta" {
                incoming.insert(key.into(), Tensor::from_vec(1, 1, vec![2.]).unwrap());
            }
            assert!(seq.load_state_dict(&incoming).is_err(), "{key}");
            let after = seq.state_dict().unwrap();
            for (name, tensor) in &before {
                assert_eq!(tensor.data(), after[name].data(), "{key}: {name}");
            }
        }
    }

    #[test]
    fn layout_gate_default_scaling_preserves_column_updates() {
        let w = Tensor::zeros(2, 2)
            .unwrap()
            .to_layout(Layout::ColMajor)
            .unwrap();
        let g = Tensor::from_vec(2, 2, vec![0., 1., 0., 0.])
            .unwrap()
            .to_layout(Layout::ColMajor)
            .unwrap();
        let mut p = Parameter::new("x", w);
        p.accumulate_euclidean(&g).unwrap();
        p.scale_accumulators(2.);
        p.apply_step(1.).unwrap();
        assert_eq!(
            p.value().to_layout(Layout::RowMajor).unwrap().data(),
            &[0., -2., 0., 0.]
        );
    }

    #[test]
    fn layout_gate_chimera_gradient_cannot_be_guessed_in_a_vector() {
        let value = Tensor::zeros(1, 4).unwrap();
        let mut p = Parameter::new("x", value);
        p.accumulate_euclidean(&Tensor::from_vec(1, 4, vec![1., 2., 3., 4.]).unwrap())
            .unwrap();
        let mut encoded = serde_json::to_value(p.optimizer_checkpoint_state()).unwrap();
        encoded
            .as_object_mut()
            .unwrap()
            .remove("euclidean_coordinates");
        encoded["euclidean_gradient"] = serde_json::json!([1., 3., 2., 4.]);
        assert!(serde_json::from_value::<TrainerParameterOptimizerState>(encoded.clone()).is_err());
        encoded["euclidean_coordinates"] = serde_json::json!({"chimera":{"stripes":2,"tile":2}});
        let p = serde_json::from_value::<TrainerParameterOptimizerState>(encoded).unwrap();
        assert_eq!(p.euclidean_gradient.unwrap(), [1., 2., 3., 4.]);
    }

    #[test]
    fn layout_gate_positional_topology_reserves_an_absent_plan() {
        let t = st_core::runtime::trainer_optimizer::TrainerExecutionTopology {
            backend: "cpu".into(),
            subgroup: false,
            lane_width: 1,
            max_workgroup: 1,
            shared_mem_per_workgroup: None,
            accelerator_fallback: "allowed".into(),
            tensor_util_wgpu_min_values: 4,
            runtime_execution_plan_output_sha256: None,
            training_device_enabled: false,
            training_rank: 0,
            training_world_size: 1,
            external_state_required: vec![],
        };
        assert!(!serde_json::to_string(&t)
            .unwrap()
            .contains("runtime_execution_plan_output_sha256"));
        let bytes = bincode::serialize(&t).unwrap();
        assert_eq!(
            bincode::deserialize::<st_core::runtime::trainer_optimizer::TrainerExecutionTopology>(
                &bytes
            )
            .unwrap(),
            t
        );
    }

    #[test]
    fn layout_gate_binary_zero_matrix_cannot_certify_legacy_accumulations() {
        let old = AmegaRealgrad::new(0.1, 2, 2).unwrap().checkpoint();
        let raw = bincode::serialize(&(
            old.learning_rate,
            old.rows,
            old.cols,
            &old.gradient,
            &old.optimizer_state,
            &old.optimizer_momentum,
        ))
        .unwrap();
        assert!(bincode::deserialize::<st_tensor::AmegaRealgradCheckpoint>(&raw).is_err());
        assert_eq!(
            bincode::deserialize::<st_tensor::AmegaRealgradCheckpoint>(
                &bincode::serialize(&old).unwrap()
            )
            .unwrap(),
            old
        );
    }

    #[test]
    fn layout_gate_binary_realgrad_preserves_unmarked_vector() {
        let mut tape = AmegaRealgrad::new(0.1, 1, 2).unwrap();
        tape.gradient_mut()[1] = 2.;
        let old = tape.checkpoint();
        let bytes = bincode::serialize(&(
            old.learning_rate,
            old.rows,
            old.cols,
            &old.gradient,
            &old.optimizer_state,
            &old.optimizer_momentum,
        ))
        .unwrap();
        assert_eq!(
            bincode::deserialize::<st_tensor::AmegaRealgradCheckpoint>(&bytes).unwrap(),
            old
        );
    }

    #[test]
    fn layout_gate_binary_hypergrad_preserves_unmarked_vector() {
        let old = AmegaHypergrad::new(-1., 0.1, 1, 2).unwrap().checkpoint();
        let bytes = bincode::serialize(&(
            old.curvature,
            old.learning_rate,
            old.rows,
            old.cols,
            &old.gradient,
            &old.topos,
            &old.optimizer_state,
            &old.optimizer_momentum,
        ))
        .unwrap();
        assert_eq!(
            bincode::deserialize::<st_tensor::AmegaHypergradCheckpoint>(&bytes).unwrap(),
            old
        );
    }

    #[test]
    fn layout_gate_legacy_parameter_binary_does_not_consume_the_next_record() {
        let p = Parameter::new("x", Tensor::zeros(1, 2).unwrap());
        let saved = p.optimizer_checkpoint_state();
        // The previous positional form ended at realgrad.
        let old = (
            &saved.name,
            saved.rows,
            saved.cols,
            &saved.value_fingerprint,
            &saved.euclidean_gradient,
            &saved.hypergrad,
            &saved.realgrad,
        );
        let bytes = bincode::serialize(&(old, 0x10203000u32)).unwrap();
        let (p, next): (TrainerParameterOptimizerState, u32) =
            bincode::deserialize(&bytes).unwrap();
        assert_eq!(p, saved);
        assert_eq!(next, 0x10203000);
    }

    #[test]
    fn regression_fallback_scale_keeps_storage_coordinates() {
        let w = Tensor::zeros(2, 2)
            .unwrap()
            .to_layout(Layout::ColMajor)
            .unwrap();
        let g = Tensor::from_vec(2, 2, vec![0., 1., 0., 0.])
            .unwrap()
            .to_layout(Layout::ColMajor)
            .unwrap();
        let mut p = Parameter::new("x", w);
        p.accumulate_euclidean(&g).unwrap();
        p.scale_accumulators_with_backend_policy(2.).unwrap();
        p.apply_step(1.).unwrap();
        assert_eq!(
            p.value().to_layout(Layout::RowMajor).unwrap().data(),
            &[0., -2., 0., 0.]
        );
    }

    #[test]
    fn layout_gate_gradient_wire_rejects_ambiguous_euclidean_buffers() {
        let x = Tensor::from_vec(2, 2, vec![0., 1., 0., 0.]).unwrap();
        let mut p = Parameter::new("x", x.clone());
        p.accumulate_euclidean(&x).unwrap();
        let mut encoded = serde_json::to_value(p.optimizer_checkpoint_state()).unwrap();
        encoded
            .as_object_mut()
            .unwrap()
            .remove("euclidean_coordinates");
        let decode = |w: &serde_json::Value| {
            serde_json::from_value::<TrainerParameterOptimizerState>(w.clone())
        };
        assert!(decode(&encoded).is_err());
        encoded["euclidean_coordinates"] = "row_major".into();
        assert_eq!(decode(&encoded).unwrap(), p.optimizer_checkpoint_state());
        encoded["euclidean_coordinates"] = "column_major".into();
        assert_eq!(
            decode(&encoded).unwrap().euclidean_gradient.unwrap(),
            [0., 0., 1., 0.]
        );
        encoded["euclidean_gradient"] = serde_json::json!([1., 0.]);
        assert!(decode(&encoded).is_err());
    }

    #[test]
    fn layout_gate_gradient_wire_rejects_ambiguous_hypergrad_buffers() {
        for field in ["gradient", "optimizer_momentum"] {
            let tape = AmegaHypergrad::new(-1., 0.1, 2, 2).unwrap();
            let mut encoded = serde_json::to_value(tape.checkpoint()).unwrap();
            encoded.as_object_mut().unwrap().remove("coordinates");
            encoded[field] = serde_json::json!([0., 1., 0., 0.]);
            assert!(
                serde_json::from_value::<st_tensor::AmegaHypergradCheckpoint>(encoded).is_err()
            );
        }
        let tape = AmegaHypergrad::new(-1., 0.1, 2, 3).unwrap();
        let mut encoded = serde_json::to_value(tape.checkpoint()).unwrap();
        encoded["gradient"] = serde_json::json!([0., 0., 1., 0., 0., 0.]);
        encoded["optimizer_momentum"] = serde_json::json!([1., 2., 3., 4., 5., 6.]);
        encoded["coordinates"] = "column_major".into();
        let restored: st_tensor::AmegaHypergradCheckpoint =
            serde_json::from_value(encoded).unwrap();
        assert_eq!(restored.gradient, [0., 1., 0., 0., 0., 0.]);
        assert_eq!(restored.optimizer_momentum, [1., 3., 5., 2., 4., 6.]);
        let wire = serde_json::to_string(&restored).unwrap();
        assert_eq!(
            serde_json::from_str::<st_tensor::AmegaHypergradCheckpoint>(&wire).unwrap(),
            restored
        );
    }

    #[test]
    fn layout_gate_pre_coordinate_fingerprint_allows_invariant_weights() {
        let p = Parameter::new(
            "x",
            Tensor::from_vec(1, 8, vec![0., 1., 1., 2., 1., 2., 2., 3.]).unwrap(),
        );
        let mut state = p.optimizer_checkpoint_state();
        state.value_fingerprint = state
            .value_fingerprint
            .strip_prefix("row-v1:")
            .unwrap()
            .to_string();
        assert!(p.prepare_optimizer_checkpoint_restore(&state).is_ok());
    }

    #[test]
    fn layout_gate_pre_coordinate_fingerprint_cannot_resume_a_transpose() {
        let w = Tensor::from_vec(2, 2, vec![0., 1., 0., 0.])
            .unwrap()
            .to_layout(Layout::ColMajor)
            .unwrap();
        let wrong = Parameter::new("x", Tensor::from_vec(2, 2, w.data().to_vec()).unwrap());
        let mut old = wrong.optimizer_checkpoint_state();
        // v0.4.33 fingerprinted the storage slice without a layout tag.
        assert_eq!(old.value_fingerprint, "row-v1:cd6a3f33e5ce2b16");
        old.value_fingerprint = "cd6a3f33e5ce2b16".into();
        assert!(wrong.prepare_optimizer_checkpoint_restore(&old).is_err());
    }

    #[test]
    fn layout_gate_weight_fingerprint_depends_on_logical_values() {
        let x = Tensor::from_vec(2, 2, vec![0., 1., 0., 0.]).unwrap();
        let w = x.to_layout(Layout::ColMajor).unwrap();
        let p = Parameter::new("x", w);
        let snapshot = p.optimizer_checkpoint_state();
        assert!(Parameter::new("x", x.clone())
            .prepare_optimizer_checkpoint_restore(&snapshot)
            .is_ok());
        assert!(Parameter::new("x", x.transpose())
            .prepare_optimizer_checkpoint_restore(&snapshot)
            .is_err());
    }

    #[test]
    fn layout_gate_restore_preserves_clip_at_norm_floor() {
        let a = 2f32.powi(-50);
        let h = 2f32.powi(-23);
        let grad = Tensor::from_vec(
            3,
            5,
            vec![0., 0., 0., 0., h, a, a, a, a, 0., a, a, a, a, 0.],
        )
        .unwrap();
        let mut p = Parameter::new("x", Tensor::zeros(3, 5).unwrap());
        p.accumulate_euclidean(&grad.to_layout(Layout::ColMajor).unwrap())
            .unwrap();
        let saved = p.optimizer_checkpoint_state();
        let mut resumed = Parameter::new("x", Tensor::zeros(3, 5).unwrap());
        let pending = resumed
            .prepare_optimizer_checkpoint_restore(&saved)
            .unwrap();
        resumed.commit_optimizer_checkpoint_restore(pending);
        let clip = st_kernel_contracts::gradient_clip::GlobalNormClip::new(2f32.powi(-30)).unwrap();
        let before = p.accumulators_norm_sq();
        let after = resumed.accumulators_norm_sq();
        assert_eq!(
            clip.factors(before).unwrap().as_slice(),
            clip.factors(after).unwrap().as_slice()
        );
        assert_eq!(before, after);
    }

    fn resume_column_weight(binary: bool) {
        let x = Tensor::from_vec(2, 2, vec![0., 1., 0., 0.])
            .unwrap()
            .to_layout(Layout::ColMajor)
            .unwrap();
        let mut p = Parameter::new("x", x.clone());
        p.accumulate_euclidean(&x).unwrap();
        let saved = p.optimizer_checkpoint_state();
        let saved = if binary {
            bincode::deserialize(&bincode::serialize(&saved).unwrap()).unwrap()
        } else {
            serde_json::from_str(&serde_json::to_string(&saved).unwrap()).unwrap()
        };
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("model");
        let state = std::collections::HashMap::from([("x".to_string(), x)]);
        let mut loaded = if binary {
            crate::io::save_state_dict_bincode(&state, &path).unwrap();
            crate::io::load_state_dict_bincode(&path).unwrap()
        } else {
            crate::io::save_state_dict_json(&state, &path).unwrap();
            crate::io::load_state_dict_json(&path).unwrap()
        };
        let mut resumed = Parameter::new("x", loaded.remove("x").unwrap());
        let pending = resumed
            .prepare_optimizer_checkpoint_restore(&saved)
            .unwrap();
        resumed.commit_optimizer_checkpoint_restore(pending);
        p.apply_step(1.).unwrap();
        resumed.apply_step(1.).unwrap();
        assert_eq!(p.value().data(), &[0.; 4]);
        assert_eq!(resumed.value().data(), &[0.; 4]);
    }

    #[test]
    fn layout_gate_json_and_optimizer_resume_same_update() {
        resume_column_weight(false);
    }

    #[test]
    fn layout_gate_bincode_and_optimizer_resume_same_update() {
        resume_column_weight(true);
    }

    #[test]
    fn regression_fallback_checkpoint_restores_the_same_next_step() {
        let w = Tensor::zeros(2, 3).unwrap();
        let g = Tensor::from_vec(2, 3, vec![0., 1., 0., 0., 0., 0.])
            .unwrap()
            .to_layout(Layout::ColMajor)
            .unwrap();
        let mut p = Parameter::new("x", w.clone());
        p.accumulate_euclidean(&g).unwrap();
        let mut resumed = Parameter::new("x", w);
        let saved = p.optimizer_checkpoint_state();
        let state = resumed
            .prepare_optimizer_checkpoint_restore(&saved)
            .unwrap();
        resumed.commit_optimizer_checkpoint_restore(state);
        p.apply_step(1.).unwrap();
        resumed.apply_step(1.).unwrap();
        assert_eq!(resumed.value().data(), p.value().data());
        assert_eq!(p.value().data(), &[0., -1., 0., 0., 0., 0.]);
    }

    #[test]
    fn regression_fallback_sync_exchanges_logical_rows_only() {
        let g = Tensor::from_vec(2, 2, vec![0., 1., 0., 0.]).unwrap();
        let mut p = Parameter::new("x", Tensor::zeros(2, 2).unwrap());
        p.accumulate_euclidean(&g.to_layout(Layout::ColMajor).unwrap())
            .unwrap();
        let count = p
            .synchronize_accumulators_with(|other| {
                for (dst, &value) in other.iter_mut().zip(g.data()) {
                    *dst = 0.5 * (*dst + value);
                }
                Ok(())
            })
            .unwrap();
        assert_eq!(count, 1);
        p.apply_step(1.).unwrap();
        assert_eq!(p.value().data(), &[0., -1., 0., 0.]);
    }

    #[test]
    fn regression_failed_column_major_sync_preserves_buffer_and_layout() {
        let g = Tensor::from_vec(2, 3, vec![1., 2., 3., 4., 5., 6.])
            .unwrap()
            .to_layout(Layout::ColMajor)
            .unwrap();
        let mut p = Parameter::new("x", Tensor::zeros(2, 3).unwrap());
        p.accumulate_euclidean(&g).unwrap();
        for error in [true, false] {
            let result = p.synchronize_accumulators_with(|values| {
                assert_eq!(values, &[1., 2., 3., 4., 5., 6.]);
                if error {
                    values[0] = 123.;
                    return Err(TensorError::NonPositiveLearningRate { rate: -1. });
                }
                values[0] = f32::NAN;
                Ok(())
            });
            if error {
                assert!(matches!(
                    result,
                    Err(TensorError::NonPositiveLearningRate { .. })
                ));
            } else {
                assert!(matches!(
                    result,
                    Err(TensorError::NonFiniteValue {
                        label: "synchronized_accumulator",
                        ..
                    })
                ));
            }
            let saved = p.gradient.as_ref().unwrap();
            assert_eq!(saved.layout(), Layout::ColMajor);
            assert_eq!(saved.data(), g.data());
        }
    }

    #[test]
    fn regression_fallback_step_combines_logical_coordinates_across_layouts() {
        let delta = Tensor::from_vec(2, 2, vec![0., 1., 0., 0.]).unwrap();
        for layout in [Layout::RowMajor, Layout::ColMajor] {
            let weight = Tensor::zeros(2, 2).unwrap().to_layout(layout).unwrap();
            let mut parameter = Parameter::new("weight", weight);
            parameter
                .accumulate_euclidean(&delta.to_layout(Layout::ColMajor).unwrap())
                .unwrap();
            parameter.accumulate_euclidean(&delta).unwrap();
            parameter.apply_step(1.).unwrap();
            let w = parameter.value().to_layout(Layout::RowMajor).unwrap();
            assert_eq!(w.data(), &[0., -2., 0., 0.]);
        }
    }

    #[test]
    fn regression_paired_tapes_agree_on_logical_coordinates() {
        let update = Tensor::from_vec(2, 2, vec![0., 1., 0., 0.]).unwrap();
        for weight_layout in [Layout::RowMajor, Layout::ColMajor] {
            for input_layout in [Layout::ColMajor, Layout::RowMajor] {
                let value = Tensor::zeros(2, 2)
                    .unwrap()
                    .to_layout(weight_layout)
                    .unwrap();
                let mut p = Parameter::new("weight", value);
                p.attach_hypergrad(-1., 0.1).unwrap();
                p.attach_realgrad(0.05).unwrap();
                p.accumulate_euclidean(&update.to_layout(input_layout).unwrap())
                    .unwrap();
                assert_eq!(p.hypergrad().unwrap().gradient(), &[0., 0.5, 0., 0.]);
                assert_eq!(p.realgrad().unwrap().gradient(), update.data());
                p.apply_step(0.01).unwrap();
                let result = p.value().to_layout(Layout::RowMajor).unwrap();
                assert!(result.data()[1] < -0.05);
                assert_eq!(result.data()[2], 0.);
            }
        }
    }

    #[test]
    fn regression_failed_parameter_step_preserves_spectral_state() {
        let mut p = Parameter::new("weight", Tensor::zeros(1, 4).unwrap());
        p.attach_hypergrad(-1., 0.1).unwrap();
        p.attach_realgrad(f32::MAX).unwrap();
        p.hypergrad_mut()
            .unwrap()
            .gradient_mut()
            .copy_from_slice(&[0.2, 0.6, 0.3, -0.2]);
        p.realgrad_mut().unwrap().gradient_mut().fill(100.);
        let mut adapter = crate::optim::SpectralLrAdapter::default();
        let before = adapter.state();
        let weights = p.value().clone();
        let pending = p.optimizer_checkpoint_state();
        assert!(p.apply_step_with_adapter(0.01, Some(&mut adapter)).is_err());
        assert_eq!(p.value(), &weights);
        assert_eq!(p.optimizer_checkpoint_state(), pending);
        assert_eq!(adapter.state(), before);
    }

    #[test]
    fn parameter_pair_matches_explicit_hyper_then_real() {
        let value = Tensor::from_vec(1, 2, vec![0.4, -0.3]).unwrap();
        let mut p = Parameter::new("weight", value.clone());
        p.attach_hypergrad(-1.0, 0.1).unwrap();
        p.attach_realgrad(0.05).unwrap();
        p.hypergrad_mut().unwrap().gradient_mut().fill(0.25);
        p.realgrad_mut().unwrap().gradient_mut().fill(-0.25);
        let mut expected = value;
        let mut h = AmegaHypergrad::from_checkpoint(p.hypergrad().unwrap().checkpoint()).unwrap();
        let mut r = AmegaRealgrad::from_checkpoint(p.realgrad().unwrap().checkpoint()).unwrap();
        h.apply(&mut expected).unwrap();
        r.apply(&mut expected).unwrap();
        p.apply_step(0.01).unwrap();
        assert_eq!(p.value(), &expected);
        assert_eq!(p.hypergrad().unwrap().checkpoint(), h.checkpoint());
        assert_eq!(p.realgrad().unwrap().checkpoint(), r.checkpoint());
    }

    #[test]
    fn parameter_respects_local_lr_adapter() {
        let mut param = Parameter::new("weight", Tensor::zeros(1, 2).unwrap());
        let update = Tensor::from_vec(1, 2, vec![0.5, -0.25]).unwrap();
        param.accumulate_euclidean(&update).unwrap();
        let mut adapter = FixedAdapter { factor: 2.0 };
        param
            .apply_step_with_adapter(0.1, Some(&mut adapter))
            .unwrap();
        let values = param.value().data();
        assert!((values[0] + 0.1 * 0.5 * 2.0).abs() < 1e-6);
        assert!((values[1] - 0.1 * 0.25 * 2.0).abs() < 1e-6);
    }

    #[test]
    fn parameter_rejects_invalid_fallback_lr_without_mutating_accumulators() {
        let mut param = Parameter::new("weight", Tensor::zeros(1, 2).unwrap());
        let update = Tensor::from_vec(1, 2, vec![0.5, -0.25]).unwrap();
        param.accumulate_euclidean(&update).unwrap();
        let value_before = param.value().clone();
        let grad_before = param.gradient().unwrap().clone();

        let err = param.apply_step(f32::NAN).unwrap_err();
        assert!(matches!(
            err,
            TensorError::NonPositiveLearningRate { rate } if rate.is_nan()
        ));
        assert_eq!(*param.value(), value_before);
        assert_eq!(*param.gradient().unwrap(), grad_before);

        let mut adapter = FixedAdapter { factor: 2.0 };
        let err = param
            .apply_step_with_adapter(-0.1, Some(&mut adapter))
            .unwrap_err();
        assert!(matches!(
            err,
            TensorError::NonPositiveLearningRate { rate } if (rate + 0.1).abs() < f32::EPSILON
        ));
        assert_eq!(*param.value(), value_before);
        assert_eq!(*param.gradient().unwrap(), grad_before);
    }

    #[test]
    fn parameter_rejects_overflowing_fallback_delta_without_mutating_accumulators() {
        let mut param = Parameter::new("weight", Tensor::zeros(1, 1).unwrap());
        let update = Tensor::from_vec(1, 1, vec![2.0]).unwrap();
        param.accumulate_euclidean(&update).unwrap();
        let value_before = param.value().clone();
        let grad_before = param.gradient().unwrap().clone();

        let err = param.apply_step(f32::MAX).unwrap_err();

        assert!(matches!(
            err,
            TensorError::NonFiniteValue {
                label: "parameter_delta",
                value,
            } if value.is_infinite()
        ));
        assert_eq!(*param.value(), value_before);
        assert_eq!(*param.gradient().unwrap(), grad_before);
    }

    #[test]
    fn parameter_rejects_overflowing_fallback_update_without_mutating_accumulators() {
        let mut param = Parameter::new("weight", Tensor::from_vec(1, 1, vec![f32::MAX]).unwrap());
        let update = Tensor::from_vec(1, 1, vec![-0.5]).unwrap();
        param.accumulate_euclidean(&update).unwrap();
        let value_before = param.value().clone();
        let grad_before = param.gradient().unwrap().clone();

        let err = param.apply_step(f32::MAX).unwrap_err();

        assert!(matches!(
            err,
            TensorError::NonFiniteValue {
                label: "parameter_update",
                value,
            } if value.is_infinite()
        ));
        assert_eq!(*param.value(), value_before);
        assert_eq!(*param.gradient().unwrap(), grad_before);
    }

    #[test]
    fn parameter_rejects_overflowing_adapter_scale_without_mutating_accumulators() {
        let mut param = Parameter::new("weight", Tensor::zeros(1, 1).unwrap());
        let update = Tensor::from_vec(1, 1, vec![2.0]).unwrap();
        param.accumulate_euclidean(&update).unwrap();
        let value_before = param.value().clone();
        let grad_before = param.gradient().unwrap().clone();
        let mut adapter = FixedAdapter { factor: f32::MAX };

        let err = param
            .apply_step_with_adapter(0.1, Some(&mut adapter))
            .unwrap_err();

        assert!(matches!(
            err,
            TensorError::NonFiniteValue {
                label: "scaled_accumulator",
                value,
            } if value.is_infinite()
        ));
        assert_eq!(*param.value(), value_before);
        assert_eq!(*param.gradient().unwrap(), grad_before);
    }

    #[test]
    fn parameter_legacy_scale_accumulators_skips_overflow_without_mutating_buffer() {
        let mut param = Parameter::new("weight", Tensor::zeros(1, 1).unwrap());
        let update = Tensor::from_vec(1, 1, vec![2.0]).unwrap();
        param.accumulate_euclidean(&update).unwrap();
        let grad_before = param.gradient().unwrap().clone();

        param.scale_accumulators(f32::MAX);

        assert_eq!(*param.gradient().unwrap(), grad_before);
    }

    #[test]
    fn parameter_synchronizes_euclidean_accumulator_buffer() {
        let mut param = Parameter::new("weight", Tensor::zeros(1, 2).unwrap());
        let update = Tensor::from_vec(1, 2, vec![0.5, -0.25]).unwrap();
        param.accumulate_euclidean(&update).unwrap();

        let buffers = param
            .synchronize_accumulators_with(|gradient| {
                for value in gradient {
                    *value *= 2.0;
                }
                Ok(())
            })
            .unwrap();

        assert_eq!(buffers, 1);
        assert_eq!(param.gradient().unwrap().data(), &[1.0, -0.5]);
    }

    #[test]
    fn row_major_accumulation_aligns_existing_gradient_and_parameter() {
        let _policy = crate::execution::push_backend_policy(
            crate::execution::BackendPolicy::from_device_caps(DeviceCaps::cpu()),
        );
        let values = Tensor::from_vec(2, 2, vec![0.1, 0.2, 0.3, 0.4]).unwrap();
        let gradient = Tensor::from_vec(2, 2, vec![1.0, 2.0, 3.0, 4.0]).unwrap();
        let mut parameter = Parameter::new("gate", values.to_layout(Layout::ColMajor).unwrap());
        parameter
            .accumulate_euclidean(&gradient.to_layout(Layout::ColMajor).unwrap())
            .unwrap();
        parameter.accumulate_euclidean_row_major(&gradient).unwrap();
        assert_eq!(parameter.value().layout(), Layout::RowMajor);
        assert_eq!(parameter.gradient().unwrap().layout(), Layout::RowMajor);
        assert_eq!(parameter.gradient().unwrap().data(), &[2.0, 4.0, 6.0, 8.0]);
        parameter.apply_step(0.01).unwrap();
        for (actual, expected) in parameter
            .value()
            .data()
            .iter()
            .zip([0.08_f32, 0.16, 0.24, 0.32])
        {
            assert!((actual - expected).abs() < 1e-7);
        }
    }

    #[test]
    fn row_major_accumulation_failure_preserves_existing_storage() {
        let _policy = crate::execution::push_backend_policy(
            crate::execution::BackendPolicy::from_device_caps(DeviceCaps::cpu()),
        );
        let value = Tensor::from_vec(2, 2, vec![0.1, 0.2, 0.3, 0.4])
            .unwrap()
            .to_layout(Layout::ColMajor)
            .unwrap();
        let gradient = Tensor::from_fn(2, 2, |_, _| f32::MAX)
            .unwrap()
            .to_layout(Layout::ColMajor)
            .unwrap();
        let mut parameter = Parameter::new("gate", value.clone());
        parameter.accumulate_euclidean(&gradient).unwrap();
        assert!(parameter.accumulate_euclidean_row_major(&gradient).is_err());
        assert_eq!(parameter.value().layout(), Layout::ColMajor);
        assert_eq!(parameter.value().data(), value.data());
        assert_eq!(parameter.gradient().unwrap().layout(), Layout::ColMajor);
        assert_eq!(parameter.gradient().unwrap().data(), gradient.data());
    }

    #[test]
    fn parameter_rejects_non_finite_synchronized_accumulator_without_mutating_buffer() {
        let mut param = Parameter::new("weight", Tensor::zeros(1, 2).unwrap());
        let update = Tensor::from_vec(1, 2, vec![0.5, -0.25]).unwrap();
        param.accumulate_euclidean(&update).unwrap();
        let grad_before = param.gradient().unwrap().clone();

        let err = param
            .synchronize_accumulators_with(|gradient| {
                gradient[0] = f32::INFINITY;
                Ok(())
            })
            .unwrap_err();

        assert!(matches!(
            err,
            TensorError::NonFiniteValue {
                label: "synchronized_accumulator",
                value,
            } if value.is_infinite()
        ));
        assert_eq!(*param.gradient().unwrap(), grad_before);
    }

    #[test]
    fn parameter_synchronizes_hypergrad_and_realgrad_buffers() {
        let mut param = Parameter::new("weight", Tensor::zeros(1, 2).unwrap());
        param.attach_hypergrad(-1.0, 0.1).unwrap();
        param.attach_realgrad(0.1).unwrap();

        let mut calls = 0usize;
        let buffers = param
            .synchronize_accumulators_with(|gradient| {
                calls += 1;
                for value in gradient {
                    *value = calls as f32;
                }
                Ok(())
            })
            .unwrap();

        assert_eq!(buffers, 2);
        assert_eq!(calls, 2);
        assert_eq!(param.hypergrad().unwrap().gradient(), &[1.0, 1.0]);
        assert_eq!(param.realgrad().unwrap().gradient(), &[2.0, 2.0]);
        assert!(param.gradient().is_none());
    }
}
