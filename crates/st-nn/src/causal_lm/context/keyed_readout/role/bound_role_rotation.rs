//! Rotate pairs of bound features in a plane measured from the current causal prefix.
use super::*;
use crate::causal_lm::sum::Sum;
use serde::Deserialize;

#[derive(Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub(super) enum Mode {
    Contextual,
    Static,
}

impl Mode {
    pub(super) fn parse(name: &str) -> CausalLmResult<Self> {
        match name {
            "contextual" => Ok(Self::Contextual),
            "static" => Ok(Self::Static),
            _ => Err("prefix rotation mode must be contextual or static".into()),
        }
    }
}

// Split f64 words so a JSON round-trip through JavaScript cannot truncate them.
fn words(x: f64) -> [u32; 2] {
    [(x.to_bits() >> 32) as u32, x.to_bits() as u32]
}
fn value([hi, lo]: [u32; 2]) -> f64 {
    f64::from_bits((u64::from(hi) << 32) | u64::from(lo))
}

#[derive(Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Frame {
    pub(super) mode: Mode,
    axis_bits: Vec<u32>,
    center: [u32; 2],
    half_span: [u32; 2],
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(super) cue_carrier: Option<CausalLmPrefixCueCarrier>,
}

impl Frame {
    pub(super) fn fit(
        low: &NativeCausalLmBoundRoleReadout,
        high: &NativeCausalLmBoundRoleReadout,
        mode: Mode,
    ) -> CausalLmResult<Self> {
        let a = low.layout().0.last.data();
        let b = high.layout().0.last.data();
        if a.len() != b.len() || !low.features().len().is_multiple_of(2) {
            return Err(
                "prefix rotation requires paired features and matching anchor widths".into(),
            );
        }
        let mut sum = Sum::default();
        let delta: Vec<_> = a
            .iter()
            .zip(b)
            .map(|(&x, &y)| f64::from(y) - f64::from(x))
            .collect();
        for &v in &delta {
            sum.add(v * v);
        }
        let length = sum.value().sqrt();
        if !length.is_finite() || length <= 0. {
            return Err("prefix rotation anchors need distinct finite residuals".into());
        }
        let axis_bits: Vec<_> = delta
            .iter()
            .map(|v| ((v / length) as f32).to_bits())
            .collect();
        let mut center = Sum::default();
        let mut span = Sum::default();
        for ((&w, &x), &y) in axis_bits.iter().zip(a).zip(b) {
            let half_w = 0.5 * f64::from(f32::from_bits(w));
            center.add(half_w * (f64::from(y) + f64::from(x)));
            span.add(half_w * (f64::from(y) - f64::from(x)));
        }
        let frame = Self {
            mode,
            axis_bits,
            center: words(center.value()),
            half_span: words(span.value()),
            cue_carrier: None,
        };
        frame.validate(a.len())?;
        for (row, sign) in [(a, -1.), (b, 1.)] {
            let (cos, sin) = frame.angle(row)?;
            if (cos - std::f64::consts::FRAC_1_SQRT_2).abs() > 1e-6
                || (sin - sign * cos).abs() > 1e-6
            {
                return Err("prefix rotation anchors are numerically unresolved".into());
            }
        }
        Ok(frame)
    }

    pub(super) fn validate(&self, width: usize) -> CausalLmResult<()> {
        let center = value(self.center);
        let span = value(self.half_span);
        let limit = 2. * f64::from(f32::MAX) * (width as f64).sqrt();
        let mut norm = Sum::default();
        for &w in &self.axis_bits {
            let w = f64::from(f32::from_bits(w));
            norm.add(w * w);
        }
        if self.axis_bits.len() != width
            || !norm.value().is_finite()
            || (norm.value() - 1.).abs() > 1e-6
            || !center.is_finite()
            || center.abs() > limit
            || !(span > 0. && span <= limit)
        {
            return Err("invalid prefix rotation frame".into());
        }
        Ok(())
    }

    fn angle(&self, row: &[f32]) -> CausalLmResult<(f64, f64)> {
        let mut x = Sum::default();
        x.add(-value(self.center));
        for (&w, &r) in self.axis_bits.iter().zip(row) {
            x.add(f64::from(f32::from_bits(w)) * f64::from(r));
        }
        let x = x.value();
        let span = value(self.half_span);
        // Scale first, including for subnormal spans in an imported frame.
        let scale = x.abs().max(span);
        let (a, b) = (span / scale, x / scale);
        let h = (a * a + b * b).sqrt();
        if row.len() != self.axis_bits.len() || !h.is_finite() || h <= 0. {
            return Err("invalid causal residual for prefix rotation".into());
        }
        Ok((a / h, b / h))
    }

    pub(super) fn features(
        &self,
        view: &NativeCausalLmBoundRoleReadout,
        out: &mut Vec<f32>,
    ) -> CausalLmResult<(f64, f64)> {
        out.clear();
        if self.mode == Mode::Static {
            out.extend_from_slice(view.features());
            if self.cue_carrier.is_some() {
                out.extend([0.; 2]);
            }
            return Ok((1., 0.));
        }
        let (c, s) = self.angle(view.layout().0.last.data())?;
        for pair in view.features().chunks_exact(2) {
            let (x, y) = (f64::from(pair[0]), f64::from(pair[1]));
            out.extend([(c * x - s * y) as f32, (s * x + c * y) as f32]);
        }
        if let Some(carrier) = self.cue_carrier {
            out.extend(carrier.features(c, s, view.layout().0.role_route()?.scale));
        }
        Ok((c, s))
    }
}

#[derive(Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct StoredRotation {
    pub(super) frame: Frame,
    pub(super) frozen_role_bits: Vec<u32>,
}

impl StoredRotation {
    pub(super) fn validate(&self, width: usize, axes: usize) -> CausalLmResult<()> {
        if axes < 2
            || !axes.is_multiple_of(2)
            || width.checked_mul(axes) != Some(self.frozen_role_bits.len())
            || self
                .frozen_role_bits
                .iter()
                .any(|&w| !f32::from_bits(w).is_finite())
        {
            return Err("invalid frozen prefix rotation matrix or feature pairs".into());
        }
        self.frame.validate(width)
    }

    pub(super) fn prior(&self, view: &NativeCausalLmBoundRoleReadout) -> CausalLmResult<Vec<f32>> {
        view.mix(
            &self
                .frozen_role_bits
                .iter()
                .copied()
                .map(f32::from_bits)
                .collect::<Vec<_>>(),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wire_rejects_invalid_axes_scales_and_frozen_matrices() {
        let frame = Frame {
            mode: Mode::Contextual,
            axis_bits: vec![1f32.to_bits(), 0],
            center: words(0.),
            half_span: words(1.),
            cue_carrier: None,
        };
        assert!(frame.validate(2).is_ok());
        for span in [0., -1., f64::NAN, f64::INFINITY, f64::MAX] {
            assert!(Frame {
                half_span: words(span),
                ..frame.clone()
            }
            .validate(2)
            .is_err());
        }
        for axis in [0., 2., f32::NAN] {
            assert!(Frame {
                axis_bits: vec![axis.to_bits(), 0],
                ..frame.clone()
            }
            .validate(2)
            .is_err());
        }
        assert!(Frame {
            center: words(f64::NAN),
            ..frame.clone()
        }
        .validate(2)
        .is_err());
        let mut stored = StoredRotation {
            frame,
            frozen_role_bits: vec![0; 4],
        };
        assert!(stored.validate(2, 2).is_ok());
        assert!(stored.validate(1, 4).is_err());
        stored.frozen_role_bits = vec![0; 6];
        assert!(stored.validate(2, 3).is_err());
        stored.frozen_role_bits = vec![f32::INFINITY.to_bits(); 4];
        assert!(stored.validate(2, 2).is_err());
    }
}
