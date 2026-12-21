// SPDX-License-Identifier: AGPL-3.0-or-later
//! Supervise selector log odds with the frozen experts' relative costs.
use super::*;
mod log_risk;

impl QueryGeometryBlend {
    /// Four rows per block: opposed questions A0,A1 and matched B0,B1.
    /// Both questions must retain their respective answers across the change.
    pub fn expert_contrast_input_count(
        &self,
        shape: [usize; 2],
        pair_mix: f64,
        contrast_mix: f64,
    ) -> CausalLmResult<usize> {
        let [rows, width] = shape;
        if !(4..=4096).contains(&rows)
            || !rows.is_multiple_of(4)
            || width < 2
            || !(0.0..=1.0).contains(&pair_mix)
            || !(0.0..=1.0).contains(&contrast_mix)
        {
            return Err(
                "expert teaching needs 1..=1024 four-row blocks, a prefix and mixes in [0,1]"
                    .into(),
            );
        }
        self.expert_window_count(shape)
    }

    /// Fit logit i minus logit j to risk j minus risk i, optionally fitting
    /// the change in that gap across matched pairs. Three frozen forwards;
    /// no gradient through the decoder, expert costs, or top-1 decisions.
    pub fn expert_contrast_gradients(
        &self,
        windows: &[usize],
        shape: [usize; 2],
        pair_mix: f64,
        contrast_mix: f64,
    ) -> CausalLmResult<QueryGeometryBlendLoss> {
        self.fit_expert_gaps(windows, shape, pair_mix, contrast_mix, |a, b| b - a)
    }

    fn fit_expert_gaps(
        &self,
        windows: &[usize],
        shape: [usize; 2],
        pair_mix: f64,
        contrast_mix: f64,
        gap: impl Fn(f64, f64) -> f64,
    ) -> CausalLmResult<QueryGeometryBlendLoss> {
        let n = self.expert_contrast_input_count(shape, pair_mix, contrast_mix)?;
        let width = shape[1];
        if windows.len() != n
            || windows.chunks_exact(4 * width).any(|block| {
                block[width - 1] != block[3 * width - 1]
                    || block[2 * width - 1] != block[4 * width - 1]
            })
        {
            return Err("expected matched answer IDs in rows A0,A1,B0,B1".into());
        }
        let (features, risks) = self.expert_observations(windows, shape, pair_mix)?;
        self.teach(&features, risks, contrast_mix, gap)
    }

    fn teach(
        &self,
        features: &[f32],
        risks: Vec<f64>,
        mix: f64,
        gap: impl Fn(f64, f64) -> f64,
    ) -> CausalLmResult<QueryGeometryBlendLoss> {
        let heads = self.experts[0].model.config.heads;
        let stride = self.selector.stride();
        let width = heads * (stride - 1);
        let rows = features.len() / width;
        let unit = 1. / (rows * heads * 3) as f64;
        let moments = gram::FeatureMoments::collect(features, heads, stride, rows, None)?;

        let mut fit = GapFit {
            loss: sum::Sum::default(),
            gradient: vec![sum::Sum::default(); self.parameters.len()],
            errors: vec![0.; self.parameters.len()],
        };
        for (block, cost) in features.chunks_exact(4 * width).zip(risks.chunks_exact(6)) {
            for h in 0..heads {
                let input = |row: usize| {
                    let i = row * width + h * (stride - 1);
                    let mut x = [0.; MAX_STRIDE];
                    x[0] = 1.;
                    for (dst, &v) in x[1..stride].iter_mut().zip(&block[i..]) {
                        *dst = f64::from(v);
                    }
                    x
                };
                for cue in 0..2 {
                    let a = input(cue);
                    let b = input(cue + 2);
                    // Subtract features before applying parameters: the intercept
                    // and every unchanged feature have exactly zero contrast VJP.
                    let delta: [f64; MAX_STRIDE] = std::array::from_fn(|i| a[i] - b[i]);
                    for (i, j) in [(0, 1), (0, 2), (1, 2)] {
                        let target_a = gap(cost[i], cost[j]);
                        let target_b = gap(cost[3 + i], cost[3 + j]);
                        let left = (h * 3 + i) * stride;
                        let right = (h * 3 + j) * stride;
                        for (x, target, weight) in [
                            (a, target_a, unit * (1. - mix)),
                            (b, target_b, unit * (1. - mix)),
                            (delta, target_a - target_b, 2. * unit * mix),
                        ] {
                            if weight != 0. {
                                fit.add(
                                    &self.parameters,
                                    [left, right],
                                    &x[..stride],
                                    target,
                                    weight,
                                );
                            }
                        }
                    }
                }
            }
        }
        let loss = fit.loss.value() as f32;
        let sums: Vec<_> = fit.gradient.iter().map(sum::Sum::value).collect();
        let gradients: Vec<_> = sums.iter().map(|&g| g as f32).collect();
        if !loss.is_finite() || !gradients.iter().all(|v| v.is_finite()) {
            return Err("nonfinite expert teaching objective".into());
        }
        Ok(QueryGeometryBlendLoss {
            loss,
            target_tokens: rows,
            blend: self.clone(),
            moments,
            expert_pair_risks: Some(risks),
            pullback: GatePullback {
                gradients,
                gradient_sums: sums,
                sum_errors: fit.errors,
            },
        })
    }
}

struct GapFit {
    loss: sum::Sum,
    gradient: Vec<sum::Sum>,
    errors: Vec<f64>,
}

impl GapFit {
    fn add(&mut self, p: &[f32], [i, j]: [usize; 2], x: &[f64], target: f64, weight: f64) {
        let mut gap = sum::Sum::default();
        gap.add(-target);
        let mut scale = target.abs();
        for (k, &v) in x.iter().enumerate() {
            let term = (f64::from(p[i + k]) - f64::from(p[j + k])) * v;
            gap.add(term);
            scale += term.abs();
        }
        let residual = gap.value();
        self.loss.add(0.5 * weight * residual * residual);
        for (k, &v) in x.iter().enumerate() {
            let g = weight * residual * v;
            self.gradient[i + k].add(g);
            self.gradient[j + k].add(-g);
            // Bound cancellation in the small dot product and compensated
            // reduction, treating the observed f64 costs as fixed targets.
            let error = 32. * f64::EPSILON * weight * scale * v.abs();
            self.errors[i + k] += error;
            self.errors[j + k] += error;
        }
    }
}
