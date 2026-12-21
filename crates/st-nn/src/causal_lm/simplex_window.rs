//! Coordinate window of an eligible, marked continuous simplex source gate.
use super::CausalLmResult;
use serde::Serialize;

const EDGE: f64 = 2.;
pub(super) fn value_and_derivative(z: f64) -> (f64, f64) {
    // First component of proj_simplex([z/4,-z/4]); use the inactive derivative at either kink.
    if z <= -EDGE {
        (0., 0.)
    } else if z >= EDGE {
        (1., 0.)
    } else {
        (0.5 + 0.25 * z, 0.25)
    }
}

#[derive(Clone, Debug, Serialize)]
pub struct CausalLmSpanTrustWindow {
    pub schema: &'static str,
    pub artifact_id: String,
    /// Stored bias and slope, promoted exactly from f32.
    pub weights: [f64; 2],
    pub orientation: &'static str,
    /// Unclipped coordinates at the zero-gain knee, half gain, and one-gain knee.
    /// Flat gates have no unique crossing, including flat gates at exactly half gain.
    pub zero_knee: Option<f64>,
    pub midpoint: Option<f64>,
    pub one_knee: Option<f64>,
    /// Actual gains at the ends of the normalized [-1,1] coordinate domain.
    pub endpoint_gains: [f64; 2],
}

impl CausalLmSpanTrustWindow {
    pub(super) fn new(id: &str, weights: [f32; 2]) -> Self {
        let [a, b] = weights.map(f64::from);
        let loc = |z: f64| {
            if b == 0. {
                None
            } else {
                let x = (z - a) / b;
                Some(if x == 0. { 0. } else { x })
            }
        };
        Self {
            schema: "spiraltorch.span_simplex_trust_window.v1",
            artifact_id: id.to_owned(),
            weights: [a, b],
            orientation: if b > 0. {
                "increasing"
            } else if b < 0. {
                "decreasing"
            } else {
                "flat"
            },
            zero_knee: loc(-EDGE),
            midpoint: loc(0.),
            one_knee: loc(EDGE),
            endpoint_gains: [value_and_derivative(a - b).0, value_and_derivative(a + b).0],
        }
    }
    pub(super) fn recentered(&self, x: f64) -> CausalLmResult<[f32; 2]> {
        if !(-1. ..=1.).contains(&x) {
            return Err("midpoint must be a finite normalized coordinate".into());
        }
        let b = self.weights[1];
        if b == 0. {
            return Err("a flat gate has no unique midpoint".into());
        }
        let a = (-x * b) as f32;
        Ok([if a == 0. { 0. } else { a }, b as f32])
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn knees_are_ordered_by_gain_not_coordinate_and_are_not_clipped() {
        for (w, z, m, o, ends) in [
            ([-4., 8.], 0.25, 0.5, 0.75, [0., 1.]),
            ([4., -8.], 0.75, 0.5, 0.25, [1., 0.]),
            ([4., 1.], -6., -4., -2., [1., 1.]),
        ] {
            let r = CausalLmSpanTrustWindow::new("x", w);
            assert_eq!(
                [r.zero_knee, r.midpoint, r.one_knee],
                [Some(z), Some(m), Some(o)]
            );
            assert_eq!(r.endpoint_gains, ends);
            let shifted = CausalLmSpanTrustWindow::new("y", r.recentered(0.).unwrap());
            assert_eq!(shifted.midpoint.unwrap().to_bits(), 0);
            assert_eq!(shifted.weights[1], r.weights[1]);
            for x in [f64::NAN, f64::INFINITY, -1.01, 2.] {
                assert!(r.recentered(x).is_err());
            }
        }
    }
    #[test]
    fn actual_window_uses_rounded_stored_bias_and_handles_subnormal_or_flat_slopes() {
        for a in [-4., 0., 1., 4.] {
            let r = CausalLmSpanTrustWindow::new("f", [a, 0.]);
            assert_eq!([r.zero_knee, r.midpoint, r.one_knee], [None; 3]);
            assert_eq!(r.endpoint_gains, [value_and_derivative(f64::from(a)).0; 2]);
            assert!(r.recentered(0.).is_err());
        }
        let r = CausalLmSpanTrustWindow::new("r", [0., 7.]);
        let shifted = CausalLmSpanTrustWindow::new("s", r.recentered(0.1).unwrap());
        assert_ne!(shifted.midpoint, Some(0.1));
        assert!((shifted.midpoint.unwrap() - 0.1).abs() < 1e-7);
        let tiny = CausalLmSpanTrustWindow::new("t", [64., f32::from_bits(1)]);
        assert!(tiny.midpoint.unwrap().is_finite() && tiny.midpoint.unwrap() < -1.);
    }
}
