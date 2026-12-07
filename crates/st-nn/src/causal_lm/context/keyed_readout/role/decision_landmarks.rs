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

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CausalLmCenteredDecisionPolicy {
    Active,
    Muted,
    Reversed,
}

impl CausalLmCenteredDecisionPolicy {
    pub fn from_name(name: &str) -> CausalLmResult<Self> {
        match name {
            "active" => Ok(Self::Active),
            "muted" => Ok(Self::Muted),
            "reversed" => Ok(Self::Reversed),
            _ => Err("centered policy must be active, muted or reversed".into()),
        }
    }
    fn sign(self) -> f64 {
        match self {
            Self::Active => 1.,
            Self::Muted => 0.,
            Self::Reversed => -1.,
        }
    }
}

#[derive(Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct StoredDecisionContrast {
    pub(super) policy: CausalLmCenteredDecisionPolicy,
    pub(super) coefficient_bits: Vec<u32>,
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
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(super) centered: Option<StoredDecisionContrast>,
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
            centered: None,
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
        if let Some(contrast) = &self.centered {
            if self.scope != CausalLmDecisionScope::Selected
                || self.basis != CausalLmDecisionBasis::Uniform
                || !self
                    .row_bits
                    .chunks_exact(width)
                    .all(|w| w == &self.row_bits[..width])
                || contrast.coefficient_bits.len() != count - width
                || count * 2 + contrast.coefficient_bits.len() > MAX_BOUND_ROLE_VALUES
                || contrast
                    .coefficient_bits
                    .iter()
                    .any(|&w| !f32::from_bits(w).is_finite())
            {
                return Err("centered decisions require tied selected uniform rows and finite K-1 contrast rows within budget".into());
            }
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
        self.weights_for(row, self.basis)
    }
    fn weights_for(&self, row: &[f32], basis: CausalLmDecisionBasis) -> CausalLmResult<Vec<f32>> {
        let width = self.center_bits.len();
        let n = self.row_bits.len() / width;
        if row.len() != width || row.iter().any(|x| !x.is_finite()) {
            return Err("invalid live landmark state".into());
        }
        let uniform = || vec![1. / n as f32; n];
        if basis == CausalLmDecisionBasis::Uniform || f32::from_bits(self.sharpness_bits) == 0. {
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
    pub(super) fn install_centered(&mut self) -> CausalLmResult<()> {
        if self.centered.is_some() {
            return Err("decision already has a centered residual".into());
        }
        let width = self.center_bits.len();
        self.centered = Some(StoredDecisionContrast {
            policy: CausalLmCenteredDecisionPolicy::Active,
            coefficient_bits: vec![0; self.row_bits.len() - width],
        });
        self.validate(width)
    }
    /// Orthonormal Helmert coordinates of angular assignments. Differences first
    /// make the common mode exactly zero, including for non-power-of-two K.
    pub(super) fn contrast_features(&self, row: &[f32]) -> CausalLmResult<Vec<f32>> {
        let gain = self
            .centered
            .as_ref()
            .ok_or("missing centered decision residual")?
            .policy
            .sign();
        let w = self.weights_for(row, CausalLmDecisionBasis::Angular)?;
        Ok((1..w.len())
            .map(|n| {
                let diff = total(w[..n].iter().map(|&x| f64::from(x) - f64::from(w[n])));
                (gain * diff / ((n * (n + 1)) as f64).sqrt()) as f32
            })
            .collect())
    }
    pub(super) fn displacement(
        &self,
        row: &[f32],
        completed: usize,
        scale: f32,
    ) -> CausalLmResult<Option<Vec<f32>>> {
        if !self.active(completed) || scale == 0. {
            return Ok(None);
        }
        let contrast = self.centered.as_ref().filter(|c| {
            c.policy != CausalLmCenteredDecisionPolicy::Muted
                && c.coefficient_bits.iter().any(|&b| f32::from_bits(b) != 0.)
        });
        let zero_common = self.row_bits.iter().all(|&b| f32::from_bits(b) == 0.);
        if contrast.is_none() && zero_common {
            return Ok(None);
        }
        let features = contrast.map(|_| self.contrast_features(row)).transpose()?;
        let w = self.weights(row)?;
        let width = row.len();
        let mut out = Vec::with_capacity(width);
        for j in 0..width {
            let common = total(w.iter().enumerate().map(|(i, &x)| {
                f64::from(x) * f64::from(f32::from_bits(self.row_bits[i * width + j]))
            })) as f32;
            let v = if let (Some(c), Some(phi)) = (contrast, &features) {
                let residual = total(phi.iter().enumerate().map(|(i, &x)| {
                    f64::from(x) * f64::from(f32::from_bits(c.coefficient_bits[i * width + j]))
                }));
                if residual == 0. {
                    common
                } else {
                    (f64::from(common) + residual) as f32
                }
            } else {
                common
            };
            if !v.is_finite() {
                return Err("nonfinite decision landmark displacement".into());
            }
            out.push(v);
        }
        // An exactly cancelled centered shift must not select a different
        // projection implementation than the zero common artifact.
        Ok((!zero_common || out.iter().any(|&v| v != 0.)).then_some(out))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn plan() -> CausalLmDecisionLandmarkPlan {
        CausalLmDecisionLandmarkPlan {
            decision: 2,
            sharpness: 4.,
            basis: CausalLmDecisionBasis::Angular,
            scope: CausalLmDecisionScope::Selected,
        }
    }

    #[test]
    fn helmert_frame_is_orthonormal_and_uniform_input_is_exactly_in_its_nullspace() {
        let mut d = StoredLandmarks::fit(
            &[&[1., 0.], &[0., 1.], &[-1., -1.]],
            CausalLmDecisionLandmarkPlan {
                basis: CausalLmDecisionBasis::Uniform,
                ..plan()
            },
        )
        .unwrap();
        d.install_centered().unwrap();
        assert_eq!(d.contrast_features(&[0., 0.]).unwrap(), [0., 0.]);
        d.centered.as_mut().unwrap().coefficient_bits[0] = 1f32.to_bits();
        assert!(d.displacement(&[0., 0.], 1, 1.).unwrap().is_none());
        let x = [1., -0.25];
        let w = d.weights_for(&x, CausalLmDecisionBasis::Angular).unwrap();
        let mu = total(w.iter().copied().map(f64::from)) / 3.;
        let expected = total(w.iter().map(|&x| (f64::from(x) - mu).powi(2)));
        let got = total(
            d.contrast_features(&x)
                .unwrap()
                .iter()
                .map(|&x| f64::from(x).powi(2)),
        );
        assert!((expected - got).abs() < 1e-7);
        d.row_bits[2] = 1f32.to_bits();
        assert!(d.validate(2).is_err());
    }
    #[test]
    fn centered_dictionary_weights_and_scopes_have_explicit_limits() {
        let mut d = StoredLandmarks::fit(&[&[3., 9.], &[1., 9.]], plan()).unwrap();
        assert_eq!(d.weights(&[2., 9.]).unwrap(), vec![0.5, 0.5]);
        let lo = d.weights(&[1., 9.]).unwrap();
        let hi = d.weights(&[3., 9.]).unwrap();
        assert_eq!(lo, [hi[1], hi[0]]);
        assert!(lo[1] > 0.99);
        assert!(d.displacement(&[3., 9.], 1, 1.).unwrap().is_none());
        d.row_bits = [1.0f32, 0., 0., 1.].map(f32::to_bits).to_vec();
        assert!(d.displacement(&[3., 9.], 0, 1.).unwrap().is_none());
        assert!(d.displacement(&[3., 9.], 1, 0.).unwrap().is_none());
        assert_eq!(d.displacement(&[3., 9.], 1, 1.).unwrap().unwrap(), hi);
        d.basis = CausalLmDecisionBasis::Uniform;
        assert_eq!(d.weights(&[3., 9.]).unwrap(), [0.5, 0.5]);
        assert!(d.weights(&[f32::INFINITY, 2.]).is_err());
        assert!(d.weights(&[2.]).is_err());
    }

    #[test]
    fn malformed_landmark_plans_and_nonunit_or_repeated_axes_are_rejected() {
        for text in [
            r#"{"decision":0,"sharpness":3,"basis":"angular","scope":"all"}"#,
            r#"{"decision":2,"sharpness":65,"basis":"angular","scope":"all"}"#,
            r#"{"decision":2,"sharpness":4,"basis":"angular","scope":"previous"}"#,
            r#"{"decision":2,"sharpness":4,"basis":"angular","scope":"all","target_id":2}"#,
        ] {
            assert!(CausalLmDecisionLandmarkPlan::from_json(text.as_bytes()).is_err());
        }
        assert!(CausalLmDecisionLandmarkPlan::from_json(&vec![b' '; 513]).is_err());
        assert!(StoredLandmarks::fit(&[&[1.], &[1.]], plan()).is_err());
        assert!(StoredLandmarks::fit(&[&[1.], &[3.], &[9.]], plan()).is_err());
        let d = StoredLandmarks::fit(&[&[-1.], &[1.]], plan()).unwrap();
        for bad in [0f32, 1., f32::NEG_INFINITY, f32::NAN] {
            let mut altered = d.clone();
            altered.axes_bits[0] = bad.to_bits();
            assert!(altered.validate(1).is_err());
        }
        let mut bad = d;
        bad.row_bits[0] = f32::NAN.to_bits();
        assert!(bad.validate(1).is_err());
        assert!(bad.validate(0).is_err());
    }
}
