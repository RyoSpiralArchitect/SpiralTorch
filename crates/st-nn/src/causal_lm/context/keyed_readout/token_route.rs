use super::*;

/// Read a known prefix position relative to two fixed input-token embeddings.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CausalLmTokenCueRoute {
    pub position: usize,
    pub positive_id: usize,
    pub negative_id: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize)]
pub struct CausalLmPreparedCueRoute {
    #[serde(flatten)]
    pub selector: CausalLmTokenCueRoute,
    pub observed_id: usize,
    #[serde(serialize_with = "serialize_scale")]
    pub scale: f32,
}

// Clients may immediately multiply the reported scale as a Python/JS number.
// A shortest f32 decimal need not denote the same value when read as f64.
fn serialize_scale<S: serde::Serializer>(v: &f32, serializer: S) -> Result<S::Ok, S::Error> {
    serializer.serialize_f64(f64::from(*v))
}

impl CausalLmTokenCueRoute {
    pub(super) fn admit(self, steps: usize, vocab: usize) -> CausalLmResult<()> {
        if self.position >= steps || self.positive_id >= vocab || self.negative_id >= vocab {
            return Err("cue route position or anchor outside the prompt or vocabulary".into());
        }
        if self.positive_id == self.negative_id {
            return Err("cue route requires two distinct anchor embeddings".into());
        }
        Ok(())
    }

    pub(super) fn prepare(
        self,
        model: &NativeCausalLm,
        ids: &[usize],
    ) -> CausalLmResult<CausalLmPreparedCueRoute> {
        self.prepare_observed(model, ids[self.position])
    }

    pub(super) fn prepare_observed(
        self,
        model: &NativeCausalLm,
        observed_id: usize,
    ) -> CausalLmResult<CausalLmPreparedCueRoute> {
        let rows = model
            .token
            .gather_rows(&[observed_id, self.positive_id, self.negative_id])?;
        let (observed, anchors) = rows.data().split_at(model.config.width);
        let (positive, negative) = anchors.split_at(model.config.width);
        let scale = contrast(observed, positive, negative)?;
        Ok(CausalLmPreparedCueRoute {
            selector: self,
            observed_id,
            scale,
        })
    }
}

use super::expansion::Partials;

pub(super) fn contrast(x: &[f32], a: &[f32], b: &[f32]) -> CausalLmResult<f32> {
    let (mut n, mut d) = (Partials::default(), Partials::default());
    for ((&x, &a), &b) in x.iter().zip(a).zip(b) {
        if a == b {
            continue;
        }
        let (x, a, b) = (f64::from(x), f64::from(a), f64::from(b));
        for term in [2. * x * a, -2. * x * b, b * b, -a * a] {
            n.add(term);
        }
        for term in [a * a, -2. * a * b, b * b] {
            d.add(term);
        }
    }
    if d.leading() <= 0. {
        return Err("cue route requires two distinct anchor embeddings".into());
    }
    Ok(n.unit_ratio(&d))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn round_the_exact_ratio_once_at_subnormal_and_normal_midpoints() {
        let both = |a: [f32; 3], x: [f32; 3], bits: u32| {
            let b = a.map(|v| -v);
            assert_eq!(contrast(&x, &a, &b).unwrap().to_bits(), bits);
            assert_eq!(contrast(&x, &b, &a).unwrap().to_bits(), bits | (1 << 31));
        };
        let a = [2f32.powi(75), 1., 0.];
        for (tiny, bits) in [(2f32.powi(-60), 1), (0., 0), (-2f32.powi(-60), 0)] {
            both(a, [2f32.powi(-75), tiny, 0.], bits);
        }
        let tiny = 2f32.powi(-40);
        for low in [0.5f32.to_bits(), 0.5f32.to_bits() + 1] {
            let (l, h) = (f32::from_bits(low), f32::from_bits(low + 1));
            both([1., 1., 0.], [l, h, 0.], low + (low & 1));
            both([1., 1., tiny], [l, h, 0.], low);
            both([1., 1., tiny], [l, h, tiny], low + 1);
        }
    }
    #[test]
    fn reported_scale_is_the_actual_multiplier_even_in_a_binary64_client() {
        let r = CausalLmPreparedCueRoute {
            selector: CausalLmTokenCueRoute {
                position: 2,
                positive_id: 3,
                negative_id: 5,
            },
            observed_id: 9,
            scale: -0.7319108,
        };
        let wire = serde_json::to_string(&r).unwrap();
        let report: serde_json::Value = serde_json::from_str(&wire).unwrap();
        assert_eq!(report["scale"].as_f64().unwrap(), f64::from(r.scale));
    }
    #[test]
    fn bisector_preserves_small_projections_and_rejects_coincident_anchors() {
        assert!(contrast(&[1., 2.], &[0., 1.], &[-0., 1.]).is_err());
        let a = 2.0f32.powi(100);
        assert_eq!(contrast(&[a / 2.], &[a], &[1.]).unwrap(), -1. / a);
        assert_eq!(contrast(&[1.], &[a], &[-a]).unwrap(), 1. / a);
        let a = [1., 2., 3.];
        let b = [-1., 2., 3.];
        for (value, expected) in [(-4., -1.), (-0.5, -0.5), (0., 0.), (0.25, 0.25), (2., 1.)] {
            assert_eq!(contrast(&[value, 1e30, -1e30], &a, &b).unwrap(), expected);
            assert_eq!(contrast(&[value, 1e30, -1e30], &b, &a).unwrap(), -expected);
        }
    }
}
