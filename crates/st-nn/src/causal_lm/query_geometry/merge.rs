// SPDX-License-Identifier: AGPL-3.0-or-later
//! Token-weighted accumulation without retaining a decoder tape.
use super::*;

impl QueryGeometryLoss {
    pub(super) fn validate_for(&self, gate: &QueryGeometryRouter) -> CausalLmResult<()> {
        if !Arc::ptr_eq(&gate.model, &self.router.model)
            || !Arc::ptr_eq(&gate.parameters, &self.router.parameters)
            || gate.source != self.router.source
            || gate.self_bias != self.router.self_bias
            || gate.config.raw_gain.to_bits() != self.router.config.raw_gain.to_bits()
        {
            return Err("query losses require the same gate snapshot and score basis".into());
        }
        if self.reduction.1 == 0
            || self.target_tokens != self.reduction.1
            || self.loss != self.reduction.0 as f32
        {
            return Err("query loss summary was modified".into());
        }
        Ok(())
    }

    /// Combine two mean losses from the same gate snapshot (or a clone).
    /// Weight by active shifted targets, not windows or microbatch count.
    /// Repeated inputs count repeatedly. Floating point reductions need not
    /// be bitwise identical to a single dense call. Apply the optimizer once
    /// to the combined loss, never between the two forward passes.
    pub fn merge(&self, other: &Self) -> CausalLmResult<Self> {
        let gate = &self.router;
        self.validate_for(gate)?;
        other.validate_for(gate)?;
        // Use one count limit on both native and wasm32.
        let count = self
            .target_tokens
            .checked_add(other.target_tokens)
            .filter(|&n| n <= u32::MAX as usize)
            .ok_or("too many accumulated query targets")?;
        // Scale by integer counts before dividing. Separately rounded
        // weights can leave a spurious ray when the numerator is zero.
        let n = self.target_tokens as f64;
        let m = other.target_tokens as f64;
        let mean = |x: f64, y: f64| (n * x + m * y) / count as f64;
        let between = (n / count as f64) * (m / count as f64);
        let loss = mean(self.reduction.0, other.reduction.0);
        let gain = self.gain.merge(other.gain, mean)?;
        let self_bias = self.self_bias.merge(other.self_bias, mean)?;
        let qkv = match (&self.qkv, &other.qkv) {
            (None, None) => None,
            (Some(left), Some(right)) if left.len() == right.len() => {
                Some(left.iter().zip(right).map(|(&x, &y)| mean(x, y)).collect())
            }
            _ => return Err("cannot merge gate-only and joint QKV losses".into()),
        };

        let width = gate.feature_width();
        let mut precise_centers = Vec::with_capacity(self.precise_centers.len());
        let mut variances = Vec::with_capacity(self.variances.len());
        for (h, (left, right)) in self
            .precise_centers
            .chunks_exact(width)
            .zip(other.precise_centers.chunks_exact(width))
            .enumerate()
        {
            // Covariance trace includes dispersion between batch means.
            let mut separation = 0.;
            for (&x, &y) in left.iter().zip(right) {
                precise_centers.push(mean(x, y));
                separation += (x - y).powi(2);
            }
            variances.push(mean(self.variances[h], other.variances[h]) + between * separation);
        }

        let mut gradient_sums = Vec::with_capacity(self.gradient_sums.len());
        let mut sum_errors = Vec::with_capacity(self.sum_errors.len());
        for (j, (&x, &y)) in self
            .gradient_sums
            .iter()
            .zip(&other.gradient_sums)
            .enumerate()
        {
            gradient_sums.push(mean(x, y));
            // Keep both prior error bounds plus division, multiply and add
            // roundoff. A locked pivot must not amplify cancellation noise.
            let old = mean(self.sum_errors[j], other.sum_errors[j]);
            sum_errors.push(old + 8. * f64::EPSILON * (old + mean(x.abs(), y.abs())));
        }
        let gradients: Vec<_> = gradient_sums.iter().map(|&x| x as f32).collect();
        let centers: Vec<_> = precise_centers.iter().map(|&x| x as f32).collect();
        if !(loss as f32).is_finite()
            || gradients.iter().chain(&centers).any(|x| !x.is_finite())
            || variances.iter().chain(&sum_errors).any(|x| !x.is_finite())
        {
            return Err("nonfinite accumulated query loss".into());
        }
        Ok(Self {
            loss: loss as f32,
            target_tokens: count,
            reduction: (loss, count),
            gain,
            self_bias,
            qkv,
            gradients,
            centers,
            variances,
            precise_centers,
            gradient_sums,
            sum_errors,
            router: gate.clone(),
        })
    }
}
