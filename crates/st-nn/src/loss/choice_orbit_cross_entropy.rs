// SPDX-License-Identifier: AGPL-3.0-or-later

use super::{
    checked_loss_value, emit_loss_backend_meta_with_backend, CrossEntropyWithLogits, Loss,
};
use crate::{PureResult, Tensor};
use st_core::inference::choice_orbit::{ChoiceOrbit, ChoiceOrbitSupervision};
use st_tensor::{class_indices_from_tensor, Layout, TensorError, TensorUtilBackend};

/// Mean class-last CE plus a mean choice-orbit penalty on host tensors.
///
/// Stack one complete set of V presentations per example: logits (B*V, C),
/// displayed class indices (B*V, 1). Each contiguous group must be one example
/// in plan order. Shuffle groups, never rows. The labels must map to the same
/// canonical ID in each group; they are not example IDs and cannot detect all
/// accidental mixing. No ignored rows, no resident implementation.
/// With both weights zero, forward and standalone backward preserve native
/// CE behavior; backward does not require the scalar loss to fit in f32.
#[derive(Clone, Debug)]
pub struct ChoiceOrbitCrossEntropy {
    objective: ChoiceOrbitSupervision,
}

impl ChoiceOrbitCrossEntropy {
    pub fn new(size: usize, consistency: f64, alignment: f64) -> PureResult<Self> {
        let plan = ChoiceOrbit::cyclic(size).map_err(|_| TensorError::InvalidValue {
            label: "cyclic choice loss needs 2..=64 choices",
        })?;
        Self::with_plan(plan, consistency, alignment)
    }

    pub fn with_plan(plan: ChoiceOrbit, consistency: f64, alignment: f64) -> PureResult<Self> {
        let objective =
            ChoiceOrbitSupervision::new(plan, consistency, alignment).map_err(|_| {
                TensorError::InvalidValue {
                    label: "choice loss weights must be nonnegative and finite within f32 range",
                }
            })?;
        Ok(Self { objective })
    }

    pub fn objective(&self) -> &ChoiceOrbitSupervision {
        &self.objective
    }

    fn targets(&self, prediction: &Tensor, target: &Tensor) -> PureResult<Vec<usize>> {
        let orders = self.objective.plan().orders();
        let (rows, cols) = prediction.shape();
        if target.shape() != (rows, 1) {
            return Err(TensorError::ShapeMismatch {
                left: target.shape(),
                right: (rows, 1),
            });
        }
        if cols != orders[0].len() {
            return Err(TensorError::ShapeMismatch {
                left: prediction.shape(),
                right: (rows, orders[0].len()),
            });
        }
        if rows == 0 || !rows.is_multiple_of(orders.len()) {
            return Err(TensorError::InvalidValue {
                label: "expected complete choice orbits",
            });
        }
        let labels = class_indices_from_tensor(target)?;
        let mut canonical = Vec::with_capacity(rows / orders.len());
        for group in labels.chunks_exact(orders.len()) {
            let mut first = None;
            for (order, &label) in orders.iter().zip(group) {
                let id = usize::try_from(label)
                    .ok()
                    .and_then(|i| order.get(i))
                    .copied()
                    .ok_or(TensorError::InvalidValue {
                        label: "choice targets must be in-range display slots",
                    })?;
                if first.replace(id).is_some_and(|prior| prior != id) {
                    return Err(TensorError::InvalidValue {
                        label: "choice targets disagree after transport to canonical IDs",
                    });
                }
            }
            canonical.push(first.expect("a validated plan has at least two views"));
        }
        Ok(canonical)
    }

    fn evaluate(&self, prediction: &Tensor, target: &Tensor, backward: bool) -> PureResult<Tensor> {
        let targets = self.targets(prediction, target)?;
        // Reuse the host CE kernel, including its strict backend guard and
        // small-tail arithmetic. Its backward tensor is row-major.
        let mut base = CrossEntropyWithLogits::default();
        let enabled = self.objective.consistency() != 0.0 || self.objective.alignment() != 0.0;
        let (mut output, ce) = if backward {
            (base.backward(prediction, target)?, 0.0)
        } else if enabled {
            CrossEntropyWithLogits::default_mean_wide(prediction, target)?
        } else {
            (base.forward(prediction, target)?, 0.0)
        };
        let batch = targets.len() as f64;
        if enabled {
            let input = prediction.to_layout(Layout::RowMajor)?;
            let width = input.shape().1;
            let block = width * self.objective.plan().orders().len();
            let mut penalty = 0.0;
            let invalid = |_| TensorError::InvalidValue {
                label: "invalid choice orbit logits or target",
            };
            for (i, (values, id)) in input.data().chunks_exact(block).zip(targets).enumerate() {
                let logits: Vec<Vec<_>> = values
                    .chunks_exact(width)
                    .map(|r| r.iter().copied().map(f64::from).collect())
                    .collect();
                if backward {
                    let mut result = self.objective.evaluate(&logits, id).map_err(invalid)?;
                    let dst = &mut output.data_mut()[i * block..(i + 1) * block];
                    // Cancellation against CE is invisible to either objective
                    // by itself. Re-project the complete orbit before writing
                    // even one slot, keeping the host CE tensor unchanged.
                    if dst
                        .iter()
                        .zip(result.logit_gradient.iter().flatten())
                        .any(|(&g, &add)| {
                            let term = add / batch;
                            (f64::from(g) + term).abs() < term.abs() * 1e-6
                        })
                    {
                        result = self
                            .objective
                            .evaluate_precise(&logits, id)
                            .map_err(invalid)?;
                    }
                    penalty += result.penalty;
                    for (g, add) in dst
                        .iter_mut()
                        .zip(result.logit_gradient.into_iter().flatten())
                    {
                        *g = checked_loss_value(
                            "choice_orbit_gradient",
                            (f64::from(*g) + add / batch) as f32,
                        )?;
                    }
                } else {
                    penalty += self.objective.value(&logits, id).map_err(invalid)?;
                }
            }
            let addition = penalty / batch;
            if backward {
                // Standalone VJPs must reject an unrepresentable objective too.
                // Mean CE <= 2*max_abs(logit) + ln(C), with C <= 64. Only
                // recompute it if we cannot rule out overflow by a wide margin.
                let guard = f32::MAX / 4.0;
                if addition >= f64::from(guard) || input.data().iter().any(|x| x.abs() >= guard) {
                    let (_, wide) = CrossEntropyWithLogits::default_mean_wide(prediction, target)?;
                    checked_loss_value("choice_orbit_loss", (wide + addition) as f32)?;
                }
            } else {
                let loss = ce + addition;
                output.data_mut()[0] = checked_loss_value("choice_orbit_loss", loss as f32)?;
            }
        }
        let route = crate::execution::current_tensor_util_route(prediction.len());
        let fallback = matches!(route.requested_backend, TensorUtilBackend::GpuWgpu)
            .then_some("choice orbit loss is a host Tensor operation");
        emit_loss_backend_meta_with_backend(
            if backward {
                "choice_orbit_loss_backward"
            } else {
                "choice_orbit_loss_forward"
            },
            prediction,
            output.shape(),
            "mean",
            "cpu",
            route.requested_backend_label(),
            "classification.choice_orbit_cpu",
            fallback,
        );
        Ok(output)
    }
}

impl Loss for ChoiceOrbitCrossEntropy {
    fn forward(&mut self, prediction: &Tensor, target: &Tensor) -> PureResult<Tensor> {
        self.evaluate(prediction, target, false)
    }

    fn backward(&mut self, prediction: &Tensor, target: &Tensor) -> PureResult<Tensor> {
        self.evaluate(prediction, target, true)
    }
}

#[cfg(test)]
mod tests;
