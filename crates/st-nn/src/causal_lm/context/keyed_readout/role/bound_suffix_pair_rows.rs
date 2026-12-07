//! One forward/VJP observation shared by all suffix key-swap objectives.
use super::key_swap::PairSpec;
use super::*;

pub(super) struct Row {
    pub(super) gap: f64,
    pub(super) jac: [f64; 8],
}
pub(super) struct PairRows<'a> {
    pub(super) spec: &'a PairSpec,
    pub(super) rows: Vec<Row>,
}
impl<'a> PairRows<'a> {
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
    pub(super) fn count(&self) -> CausalLmResult<usize> {
        let n = self.spec.order.len();
        if n == 0 || self.rows.len() != 2 * n {
            return Err("incomplete pair observations".into());
        }
        Ok(n)
    }
}
