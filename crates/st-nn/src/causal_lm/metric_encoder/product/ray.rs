// SPDX-License-Identifier: AGPL-3.0-or-later
//! Search a single horizontal descent ray using the masked training objective.
use super::*;
use st_kernel_contracts::projective::ProjectiveTangent;

/// Measured proposals at a fixed policy. Index zero is always the original
/// chart, followed by at most two trials from that same origin. Only the
/// chosen nonzero trial gets a backward pass.
#[derive(Clone, Debug)]
pub struct ProjectiveTangentStep {
    pub encoder: MetricEncoder,
    pub target_tokens: usize,
    /// Euclidean norm of the horizontal derivatives before the step.
    pub gradient_norm: f64,
    pub lengths: Vec<f64>,
    pub losses: Vec<f32>,
    /// Index into both lengths and losses; zero means no step.
    pub selected: usize,
}

// Fit L(t) - L(0) = -g*t + k*t^2/2 from the slope and the boundary.
// Skip an interior trial unless the model predicts a resolved improvement
// over BOTH measured points. This model never authorizes an update by itself.
fn interior(center: f32, edge: f32, norm: f64, radius: f64) -> Option<f64> {
    let delta = f64::from(edge) - f64::from(center);
    let linear = norm * radius;
    let quadratic = delta + linear;
    if quadratic <= 0.5 * linear {
        return None;
    }
    let t = radius * (0.5 * linear / quadratic);
    (delta.min(0.) + 0.5 * norm * t > bend::resolution(center)).then_some(t)
}

impl ProjectiveTangentStep {
    fn needs_replay(&self) -> bool {
        self.selected != 0 && self.selected < self.lengths.len().saturating_sub(1)
    }

    /// Logical forwards through the routed suffix and head, including
    /// the origin and replay of an earlier winner. The prefix runs once.
    pub fn forward_passes(&self) -> usize {
        self.lengths.len() + usize::from(self.needs_replay())
    }

    /// Backward sweeps, including the origin. Rejected trials need none.
    pub fn backward_passes(&self) -> usize {
        1 + usize::from(self.selected != 0)
    }

    fn record(&mut self, length: f64, loss: f32, encoder: MetricEncoder) {
        let drop = f64::from(self.losses[0]) - f64::from(loss);
        if drop > bend::resolution(self.losses[0]) && loss < self.losses[self.selected] {
            self.selected = self.losses.len();
            self.encoder = encoder;
        }
        self.lengths.push(length);
        self.losses.push(loss);
    }
}

impl MetricProduct {
    /// Check the factor, tangent shape and backward budget before copying tokens.
    pub fn tangent_search_input_count(
        &self,
        windows: [usize; 2],
        labels: bool,
        factor: usize,
        radius: f64,
    ) -> CausalLmResult<usize> {
        if !(0.001..=1.).contains(&radius) {
            return Err("expected a tangent search radius in [0.001, 1] radians".into());
        }
        let chart = self.factor(factor)?;
        chart.projective_plane(1, 2)?;
        ProjectiveTangent::new([chart.config.dimension, 1 + self.left.model.config.width])?;
        self.loss_input_count(windows, labels)
    }

    /// Take at most one normalized horizontal step on factor 0 or 1. Return
    /// both partials AT the selected chart, not at the start of the search.
    /// No policy step is taken. A stationary point requires a separate escape.
    pub fn search_projective_tangent(
        &self,
        ids: &[usize],
        windows: [usize; 2],
        labels: Option<&[i64]>,
        factor: usize,
        radius: f64,
    ) -> CausalLmResult<(MetricEncoderLoss, MetricEncoderLoss, ProjectiveTangentStep)> {
        self.tangent_search_input_count(windows, labels.is_some(), factor, radius)?;
        let prepared =
            self.left
                .model
                .prepare_objective(ids, windows, labels, Default::default())?;
        let mut window = self.training_window(&prepared)?;
        let (a, b) = window.primal()?.backward()?;
        let partial = if factor == 0 { &a } else { &b };
        let gradient = partial.projective_tangent_gradients()?;
        let norm = gradient
            .iter()
            .map(|&g| f64::from(g).powi(2))
            .sum::<f64>()
            .sqrt();
        let original = self.factor(factor)?;
        let mut step = ProjectiveTangentStep {
            encoder: original.clone(),
            target_tokens: partial.target_tokens,
            gradient_norm: norm,
            lengths: vec![0.],
            losses: vec![partial.loss],
            selected: 0,
        };
        if norm * radius <= bend::resolution(partial.loss) {
            return Ok((a, b, step));
        }
        let tangent =
            ProjectiveTangent::new([original.config.dimension, self.left.model.config.width + 1])?;
        let mut length = radius;
        let (a, b) = loop {
            let encoder = MetricEncoder {
                parameters: Arc::new(tangent.descent(&original.parameters, &gradient, length)?),
                ..original.clone()
            };
            window = window.replacing_parameters(factor, encoder.parameters.clone())?;
            let trial = window.primal()?;
            let loss = trial.loss()?;
            step.record(length, loss, encoder);
            if step.lengths.len() == 2 {
                if let Some(t) = interior(partial.loss, loss, norm, radius) {
                    // Release this tape before allocating another. No extra
                    // checkpoint budget, even if the boundary ultimately wins.
                    length = t;
                    continue;
                }
            }
            if step.selected == 0 {
                return Ok((a, b, step));
            }
            drop((a, b));
            if !step.needs_replay() {
                break trial.backward()?;
            }
            drop(trial);
            window = window.replacing_parameters(factor, step.encoder.parameters.clone())?;
            break window.primal()?.backward()?;
        };
        if a.loss != step.losses[step.selected] || a.target_tokens != step.target_tokens {
            return Err("tangent trial and training objective disagree".into());
        }
        Ok((a, b, step))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn predicts_only_resolved_interior_minima() {
        // 1 - t + 2t^2 has its minimum at 1/4, despite the uphill endpoint.
        assert_eq!(interior(1., 2., 1., 1.), Some(0.25));
        assert_eq!(interior(1., 1., 1., 1.), Some(0.5));
        assert_eq!(interior(1., 0.5, 1., 1.), None);
        assert_eq!(interior(1., 0.2, 1., 1.), None);
        assert_eq!(interior(1., 1., 1e-6, 1.), None);
        assert_eq!(interior(1., 2., 0., 1.), None);
    }
}
