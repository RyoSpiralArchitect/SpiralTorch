//! Label-free auxiliary term on training pairs. Only the base CE sees their targets.
use super::key_swap::PairSpec;
use super::*;

#[derive(Debug, Serialize)]
pub struct CausalLmSuffixPairBiasScore {
    /// Each gap is expressed in the left pair's actual token-ID orientation.
    pub common_gaps: Vec<f64>,
    pub mean_abs_gap: f64,
    pub mean_penalty: f64,
    pub objective: f64,
}
#[derive(Debug, Serialize)]
pub struct CausalLmSuffixPairBiasReport {
    pub strength: f64,
    pub right_order: Vec<usize>,
    pub value_ids: Vec<[usize; 2]>,
    /// Positive derivative of mean penalty, excluding strength. The outer
    /// report's logp_gradient still contains the ordinary unmodified CE credit.
    pub penalty_gradient: Vec<f64>,
    pub direction: Vec<f64>,
    pub before: CausalLmSuffixPairBiasScore,
    pub trial: Option<CausalLmSuffixPairBiasScore>,
}

struct Row {
    gap: f64,
    jac: [f64; 8],
}
pub(super) struct BiasRows<'a> {
    spec: &'a PairSpec,
    rows: Vec<Row>,
}
fn penalty(b: f64) -> (f64, f64) {
    // Algebraically hypot(1,b)-1, without cancellation at small b. All b are
    // differences of finite f32 logits, so b*b fits in f64.
    let den = b.mul_add(b, 1.).sqrt();
    (b * (b / (den + 1.)), b / den)
}
impl<'a> BiasRows<'a> {
    pub(super) fn new(spec: &'a PairSpec) -> Self {
        Self {
            spec,
            rows: Vec::with_capacity(2 * spec.order.len()),
        }
    }
    fn values(&self) -> [usize; 2] {
        self.spec.values[self.rows.len() / 2]
    }
    pub(super) fn observe(
        &mut self,
        v: &NativeCausalLmBoundRoleReadout,
        slot: StoredSuffixReadout,
        axes: &[Vec<f64>; 4],
        z: &[f32],
    ) -> CausalLmResult<()> {
        let ids = self.values();
        let [u, w] = v.layout().0.output_weight_rows(ids)?;
        let mut jac = [0.; 8];
        let signal = slot.modulation.map(|m| m.signal.value(v)).transpose()?;
        for (i, axis) in axes.iter().enumerate() {
            jac[i] = dot(
                axis,
                u.iter().zip(w).map(|(&x, &y)| f64::from(x) - f64::from(y)),
            );
            if let Some(s) = signal {
                jac[i + 4] = s * jac[i];
            }
        }
        self.push(z, jac)
    }
    pub(super) fn candidate(&mut self, z: &[f32]) -> CausalLmResult<()> {
        self.push(z, [0.; 8])
    }
    fn push(&mut self, z: &[f32], jac: [f64; 8]) -> CausalLmResult<()> {
        let [a, b] = self.values();
        let gap = f64::from(z[a]) - f64::from(z[b]);
        if !gap.is_finite() || jac.iter().any(|x| !x.is_finite()) {
            return Err("nonfinite paired suffix gap or derivative".into());
        }
        self.rows.push(Row { gap, jac });
        Ok(())
    }
    pub(super) fn finish(
        self,
        nll: f64,
    ) -> CausalLmResult<(CausalLmSuffixPairBiasScore, [f64; 8])> {
        let n = self.spec.order.len();
        if self.rows.len() != 2 * n || n == 0 {
            return Err("incomplete pair observations".into());
        }
        let mut grads: [Sum; 8] = std::array::from_fn(|_| Sum::default());
        let mut loss = Sum::default();
        let mut absolute = Sum::default();
        let mut gaps = Vec::with_capacity(n);
        for (i, &j) in self.spec.order.iter().enumerate() {
            let left = &self.rows[2 * i];
            let right = &self.rows[2 * j + 1];
            let sign = self.spec.signs[i];
            let b = 0.5 * (left.gap + sign * right.gap);
            let (h, dh) = penalty(b);
            loss.add(h);
            absolute.add(b.abs());
            gaps.push(b);
            for (k, g) in grads.iter_mut().enumerate() {
                g.add(0.5 * dh * (left.jac[k] + sign * right.jac[k]));
            }
        }
        let mean_penalty = loss.mean(n as u64);
        let objective = nll + self.spec.strength * mean_penalty;
        let grad = grads.map(|s| s.mean(n as u64));
        if !objective.is_finite() || grad.iter().any(|x| !x.is_finite()) {
            return Err("nonfinite paired suffix objective".into());
        }
        Ok((
            CausalLmSuffixPairBiasScore {
                common_gaps: gaps,
                mean_abs_gap: absolute.mean(n as u64),
                mean_penalty,
                objective,
            },
            grad,
        ))
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn penalty_and_derivative_are_even_and_odd_and_do_not_lose_tiny_biases() {
        for b in [0., 1e-12, 0.75, 1e30] {
            let (v, d) = penalty(b);
            let (w, e) = penalty(-b);
            assert_eq!(v, w);
            assert_eq!(d, -e);
            assert!(d.abs() <= 1.);
            assert_eq!(v > 0., b > 0.);
        }
        let e = 1e-5;
        let b = 0.75;
        assert!(((penalty(b + e).0 - penalty(b - e).0) / (2. * e) - penalty(b).1).abs() < 1e-9);
    }
}
