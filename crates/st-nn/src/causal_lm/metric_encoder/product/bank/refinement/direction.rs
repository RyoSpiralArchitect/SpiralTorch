// SPDX-License-Identifier: AGPL-3.0-or-later
//! Signed first-order control for a ranked chart update.
use super::*;

/// Negative raw gap (mean, or unit seeds for independent rows).
/// Split a tied maximum equally; never pick a
/// runner-up according to vocabulary order. Winner IDs are stop-gradient.
pub(super) fn negative_gap(
    logits: &Tensor,
    winners: &[(usize, f64)],
    per_prompt: bool,
) -> CausalLmResult<(f64, Tensor)> {
    let (n, vocab) = logits.shape();
    if n == 0 || winners.len() != n || vocab < 2 {
        return Err("wrong ranked pullback shape".into());
    }
    let mut seed = vec![0.; logits.data().len()];
    let weight = if per_prompt { 1. } else { 1. / n as f32 };
    let mut sum = 0.;
    for ((row, grad), &(winner, _)) in logits
        .data()
        .chunks_exact(vocab)
        .zip(seed.chunks_exact_mut(vocab))
        .zip(winners)
    {
        if winner >= vocab || row.iter().any(|v| !v.is_finite()) {
            return Err("invalid ranked pullback logits".into());
        }
        let rival = row[..winner]
            .iter()
            .chain(&row[winner + 1..])
            .copied()
            .fold(f32::NEG_INFINITY, f32::max);
        if row[winner] <= rival {
            return Err("incumbent changed during ranked pullback".into());
        }
        sum += f64::from(rival) - f64::from(row[winner]);
        let share = weight / row.iter().filter(|&&v| v == rival).count() as f32;
        for (z, g) in row.iter().zip(grad.iter_mut()) {
            if *z == rival {
                *g = share;
            }
        }
        grad[winner] = -weight;
    }
    let loss = if per_prompt { sum } else { sum / n as f64 };
    Ok((loss, Tensor::from_vec(n, vocab, seed)?))
}

pub(super) struct Reference {
    pub scope: rank::Scope,
    pub rows: Vec<Slopes>,
}

pub(super) struct Path {
    pub slopes: Slopes,
    pub steering: Option<(rank::Scope, cone::Report)>,
}

impl Path {
    pub(super) fn build(
        mut training: Slopes,
        mut references: Vec<Reference>,
        strength: f64,
    ) -> CausalLmResult<Vec<Self>> {
        let mut paths = Vec::with_capacity(references.len().max(1));
        // The last (usually only) direction takes ownership of the original.
        let last = references.pop();
        for r in references {
            let mut slopes = training.clone();
            let report = cone::steer(&mut slopes, r.rows, strength)?;
            paths.push(Self {
                slopes,
                steering: Some((r.scope, report)),
            });
        }
        let steering = match last {
            Some(r) => Some((r.scope, cone::steer(&mut training, r.rows, strength)?)),
            None => None,
        };
        paths.push(Self {
            slopes: training,
            steering,
        });
        Ok(paths)
    }

    pub(super) fn parameters(
        &self,
        chart: &MetricEncoder,
        gradient: &[f32],
        radius: f64,
    ) -> Vec<f32> {
        let width = chart.model.config.width + 1;
        let mut params = chart.parameters().to_vec();
        for (i, (row, grad)) in params
            .chunks_exact_mut(width)
            .zip(gradient.chunks_exact(width))
            .enumerate()
        {
            for (j, (value, &g)) in row[1..].iter_mut().zip(&grad[1..]).enumerate() {
                let direction = if self.slopes.values.is_empty() {
                    f64::from(g)
                } else {
                    self.slopes.values[i * (width - 1) + j]
                };
                *value = (f64::from(*value) - radius * (direction / self.slopes.norm)) as f32;
            }
        }
        params
    }
}

#[derive(Clone)]
pub(super) struct Slopes {
    pub norm: f64,
    // Empty when the ordinary unprojected path can read the original gradient.
    pub values: Vec<f64>,
}

fn norm(values: &[f64]) -> f64 {
    values.iter().map(|x| x * x).sum::<f64>().sqrt()
}

impl Slopes {
    pub(super) fn allowed(
        gradient: &[f32],
        stride: usize,
        basis: &[Vec<f64>],
        materialize: bool,
    ) -> CausalLmResult<Self> {
        let slopes = gradient.chunks_exact(stride).flat_map(|row| &row[1..]);
        let raw = slopes
            .clone()
            .map(|&x| f64::from(x).powi(2))
            .sum::<f64>()
            .sqrt();
        if !raw.is_finite() {
            return Err("nonfinite chart refinement gradient".into());
        }
        if basis.is_empty() && !materialize {
            return Ok(Self {
                norm: raw,
                values: Vec::new(),
            });
        }
        let mut values: Vec<f64> = slopes.copied().map(f64::from).collect();
        if !basis.is_empty() {
            for z in values.chunks_exact_mut(stride - 1) {
                let (residual, _) = alignment::complement(z.to_vec(), basis);
                z.copy_from_slice(&residual);
            }
        }
        let mut out = Self { norm: raw, values };
        out.refresh(raw)?;
        Ok(out)
    }

    pub(super) fn refresh(&mut self, scale: f64) -> CausalLmResult<()> {
        self.norm = norm(&self.values);
        if !self.norm.is_finite() {
            return Err("nonfinite chart step direction".into());
        }
        // Never amplify projection or cancellation noise to the requested radius.
        if self.norm <= 8. * f64::from(f32::EPSILON) * scale {
            self.norm = 0.;
        }
        Ok(())
    }

    /// The reference gradient is for *negative* gap. Descent on training
    /// hurts that objective only for a negative inner product.
    pub(super) fn steer(&mut self, reference: &Self, strength: f64) -> CausalLmResult<Option<f64>> {
        if self.values.len() != reference.values.len() {
            return Err("incompatible reference and training slope shapes".into());
        }
        if self.norm == 0. || reference.norm == 0. {
            return Ok(None);
        }
        let dot = self
            .values
            .iter()
            .zip(&reference.values)
            .map(|(x, y)| x * y)
            .sum::<f64>();
        let cosine = (dot / (self.norm * reference.norm)).clamp(-1., 1.);
        if dot < 0. {
            let coefficient = strength * dot / reference.norm.powi(2);
            for (g, h) in self.values.iter_mut().zip(&reference.values) {
                *g -= coefficient * h;
            }
            self.refresh(self.norm)?;
        }
        Ok(Some(cosine))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn finite_per_prompt_seeds_do_not_require_the_gap_sum_to_fit_in_f32() {
        let z = Tensor::from_vec(2, 2, vec![2e38, 0., 0., 2e38]).unwrap();
        let (sum, rows) = negative_gap(&z, &[(0, 2e38), (1, 2e38)], true).unwrap();
        assert!(sum.is_finite() && sum < -f64::from(f32::MAX));
        assert_eq!(rows.data(), &[-1., 1., 1., -1.]);
    }

    #[test]
    fn mean_gap_seed_masks_unselected_logits_and_splits_tied_rivals() {
        let z = Tensor::from_vec(2, 4, vec![2., 4., 1., 2., -2., 3., 1., 7.]).unwrap();
        let winners = [(1, 2.), (3, 4.)];
        let (loss, seed) = negative_gap(&z, &winners, false).unwrap();
        let (sum, rows) = negative_gap(&z, &winners, true).unwrap();
        assert_eq!(sum, 2. * loss);
        assert!(rows
            .data()
            .iter()
            .zip(seed.data())
            .all(|(x, y)| *x == 2. * y));
        assert_eq!(loss, -3.);
        assert_eq!(seed.data(), &[0.25, -0.5, 0., 0.25, 0., 0.5, 0., -0.5]);
        assert!(negative_gap(&z, &[(0, 1.), (3, 4.)], true).is_err());
        assert!(negative_gap(&z, &[(1, 2.)], false).is_err());
        let tie = Tensor::from_vec(1, 2, vec![2., 2.]).unwrap();
        assert!(negative_gap(&tie, &[(0, 1.)], false).is_err());
    }

    #[test]
    fn steer_only_conflicts_in_the_allowed_subspace() {
        let anchors = vec![vec![0., 0., 1.]];
        let allowed = |x, y| Slopes::allowed(&[500., x, y, 100.], 4, &anchors, true).unwrap();
        let reference = allowed(-2., 0.);
        let mut g = allowed(3., 4.);
        assert_eq!(g.steer(&reference, 0.5).unwrap(), Some(-0.6));
        assert_eq!(g.values, [1.5, 4., 0.]);
        g.steer(&reference, 1.).unwrap();
        assert_eq!(g.values, [0., 4., 0.]);
        let mut aligned = allowed(-3., 4.);
        assert_eq!(aligned.steer(&reference, 1.).unwrap(), Some(0.6));
        assert_eq!(aligned.values, [-3., 4., 0.]);
        let mut opposite = allowed(2., 0.);
        opposite.steer(&reference, 1.).unwrap();
        assert_eq!(opposite.norm, 0.);
        assert_eq!(opposite.steer(&reference, 1.).unwrap(), None);
        assert_eq!(aligned.steer(&allowed(0., 0.), 1.).unwrap(), None);
    }
}
