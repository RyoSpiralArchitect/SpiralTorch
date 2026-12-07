//! A small spherical dictionary of causal states; its trainable rows live at the readout.
use super::*;
use crate::causal_lm::sum::Sum;
use serde::Deserialize;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CausalLmDecisionBasis {
    Angular,
    Uniform,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CausalLmDecisionScope {
    Selected,
    All,
    Muted,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CausalLmDecisionLandmarkPlan {
    /// One-based prediction, relative to the beginning of the continuation.
    pub decision: usize,
    pub sharpness: f32,
    pub basis: CausalLmDecisionBasis,
    pub scope: CausalLmDecisionScope,
}

impl CausalLmDecisionLandmarkPlan {
    pub const MAX_LANDMARKS: usize = 8;
    pub const MAX_JSON_BYTES: usize = 512;
    pub fn from_json(bytes: &[u8]) -> CausalLmResult<Self> {
        if bytes.len() > Self::MAX_JSON_BYTES {
            return Err("landmark plan exceeds JSON limit".into());
        }
        let plan: Self = serde_json::from_slice(bytes)?;
        plan.validate()?;
        Ok(plan)
    }
    fn validate(self) -> CausalLmResult<()> {
        if !(1..=CausalLmBoundRoleContinuationPlan::MAX_STEPS).contains(&self.decision)
            || !(0.0..=64.).contains(&self.sharpness)
        {
            return Err("landmarks need decision 1..=32 and finite sharpness in [0,64]".into());
        }
        Ok(())
    }
}

#[derive(Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct StoredLandmarks {
    pub(super) decision: usize,
    sharpness_bits: u32,
    pub(super) basis: CausalLmDecisionBasis,
    pub(super) scope: CausalLmDecisionScope,
    center_bits: Vec<u32>,
    axes_bits: Vec<u32>,
    pub(super) row_bits: Vec<u32>,
}

fn total(xs: impl IntoIterator<Item = f64>) -> f64 {
    let mut sum = Sum::default();
    for v in xs {
        sum.add(v);
    }
    sum.value()
}

impl StoredLandmarks {
    pub(super) fn fit(rows: &[&[f32]], plan: CausalLmDecisionLandmarkPlan) -> CausalLmResult<Self> {
        plan.validate()?;
        let n = rows.len();
        if !(2..=CausalLmDecisionLandmarkPlan::MAX_LANDMARKS).contains(&n) {
            return Err("need 2..=8 landmark states".into());
        }
        let width = rows[0].len();
        let count = width
            .checked_mul(n)
            .filter(|&v| v > 0 && v <= MAX_BOUND_ROLE_VALUES / 2)
            .ok_or("landmark dictionary exceeds parameter budget")?;
        if rows
            .iter()
            .any(|r| r.len() != width || r.iter().any(|x| !x.is_finite()))
        {
            return Err("invalid causal landmark state".into());
        }
        let center_bits = (0..width)
            .map(|j| ((total(rows.iter().map(|r| f64::from(r[j]))) / n as f64) as f32).to_bits())
            .collect::<Vec<_>>();
        let mut axes_bits = Vec::with_capacity(count);
        for row in rows {
            let diff = row
                .iter()
                .zip(&center_bits)
                .map(|(&x, &c)| f64::from(x) - f64::from(f32::from_bits(c)));
            let length = total(diff.clone().map(|x| x * x)).sqrt();
            if length == 0. || !length.is_finite() {
                return Err("landmark equals its center".into());
            }
            axes_bits.extend(diff.map(|x| ((x / length) as f32).to_bits()));
        }
        let ret = Self {
            decision: plan.decision,
            sharpness_bits: plan.sharpness.to_bits(),
            basis: plan.basis,
            scope: plan.scope,
            center_bits,
            axes_bits,
            row_bits: vec![0; count],
        };
        ret.validate(width)?;
        Ok(ret)
    }
    pub(super) fn validate(&self, width: usize) -> CausalLmResult<()> {
        CausalLmDecisionLandmarkPlan {
            decision: self.decision,
            sharpness: f32::from_bits(self.sharpness_bits),
            basis: self.basis,
            scope: self.scope,
        }
        .validate()?;
        let count = self.row_bits.len();
        if width == 0
            || self.center_bits.len() != width
            || self.axes_bits.len() != count
            || count > MAX_BOUND_ROLE_VALUES / 2
            || !count.is_multiple_of(width)
            || !(2..=CausalLmDecisionLandmarkPlan::MAX_LANDMARKS).contains(&(count / width))
            || self
                .center_bits
                .iter()
                .chain(&self.row_bits)
                .any(|&v| !f32::from_bits(v).is_finite())
        {
            return Err("invalid decision landmark dimensions or values".into());
        }
        for (i, axis) in self.axes_bits.chunks_exact(width).enumerate() {
            let norm = total(axis.iter().map(|&w| f64::from(f32::from_bits(w)).powi(2)));
            if !norm.is_finite()
                || (norm - 1.).abs() > 1e-6
                || self.axes_bits[..i * width].chunks_exact(width).any(|prev| {
                    prev.iter()
                        .zip(axis)
                        .all(|(&a, &b)| f32::from_bits(a) == f32::from_bits(b))
                })
            {
                return Err(
                    "decision landmark directions must be finite, distinct unit vectors".into(),
                );
            }
        }
        Ok(())
    }
    pub(super) fn active(&self, completed: usize) -> bool {
        match self.scope {
            CausalLmDecisionScope::All => true,
            CausalLmDecisionScope::Muted => false,
            CausalLmDecisionScope::Selected => completed == self.decision - 1,
        }
    }
    pub(super) fn weights(&self, row: &[f32]) -> CausalLmResult<Vec<f32>> {
        let width = self.center_bits.len();
        let n = self.row_bits.len() / width;
        if row.len() != width || row.iter().any(|x| !x.is_finite()) {
            return Err("invalid live landmark state".into());
        }
        let uniform = || vec![1. / n as f32; n];
        if self.basis == CausalLmDecisionBasis::Uniform || f32::from_bits(self.sharpness_bits) == 0.
        {
            return Ok(uniform());
        }
        let delta = row
            .iter()
            .zip(&self.center_bits)
            .map(|(&x, &c)| f64::from(x) - f64::from(f32::from_bits(c)))
            .collect::<Vec<_>>();
        let length = total(delta.iter().map(|x| x * x)).sqrt();
        if length == 0. {
            return Ok(uniform());
        }
        let beta = f64::from(f32::from_bits(self.sharpness_bits));
        let logits = self
            .axes_bits
            .chunks_exact(width)
            .map(|axis| {
                let dot = total(
                    axis.iter()
                        .zip(&delta)
                        .map(|(&a, &x)| f64::from(f32::from_bits(a)) * x),
                );
                beta * (dot / length).clamp(-1., 1.)
            })
            .collect::<Vec<_>>();
        let max = logits.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let mass = logits
            .iter()
            .map(|&x| libm::exp(x - max))
            .collect::<Vec<_>>();
        let z = total(mass.iter().copied());
        Ok(mass.iter().map(|x| (x / z) as f32).collect())
    }
    pub(super) fn displacement(
        &self,
        row: &[f32],
        completed: usize,
        scale: f32,
    ) -> CausalLmResult<Option<Vec<f32>>> {
        if !self.active(completed)
            || scale == 0.
            || self.row_bits.iter().all(|&b| f32::from_bits(b) == 0.)
        {
            return Ok(None);
        }
        let w = self.weights(row)?;
        let width = row.len();
        let mut out = Vec::with_capacity(width);
        for j in 0..width {
            let v = total(w.iter().enumerate().map(|(i, &x)| {
                f64::from(x) * f64::from(f32::from_bits(self.row_bits[i * width + j]))
            })) as f32;
            if !v.is_finite() {
                return Err("nonfinite decision landmark displacement".into());
            }
            out.push(v);
        }
        Ok(Some(out))
    }
}
