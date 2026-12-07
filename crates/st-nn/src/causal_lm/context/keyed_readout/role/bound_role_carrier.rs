//! A cue-only subspace alongside the lexical binding; both go through the same readout.
use super::*;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CausalLmPrefixCueCarrier {
    /// Keep both parameter rows but apply neither.
    Muted,
    /// After the outer route multiplier r, the chord changes sign with r.
    RouteOdd,
    /// Apply r inside the carrier as well: the effective multiplier is r squared.
    RouteEven,
}

impl CausalLmPrefixCueCarrier {
    pub fn from_name(name: &str) -> CausalLmResult<Self> {
        match name {
            "muted" => Ok(Self::Muted),
            "route_odd" => Ok(Self::RouteOdd),
            "route_even" => Ok(Self::RouteEven),
            _ => Err("cue carrier must be muted, route_odd or route_even".into()),
        }
    }

    pub(super) fn features(self, c: f64, s: f64, route: f32) -> [f32; 2] {
        let gain = match self {
            Self::Muted => 0.,
            Self::RouteOdd => 1.,
            Self::RouteEven => f64::from(route),
        };
        if gain == 0. || s == 0. {
            return [0.; 2];
        }
        // c - 1 without subtracting nearly equal numbers near the identity.
        [(-gain * s * s / (1. + c)) as f32, (gain * s) as f32]
    }
}

#[cfg(test)]
mod tests {
    use super::CausalLmPrefixCueCarrier::*;

    #[test]
    fn chord_is_centered_and_effective_parity_holds_for_fractional_routes() {
        for m in [Muted, RouteOdd, RouteEven] {
            assert_eq!(m.features(1., 0., -1.).map(f32::to_bits), [0; 2]);
        }
        let (c, s) = (0.8, 0.6);
        for r in [0., 0.125, 0.75, 1.] {
            for (m, parity) in [(RouteOdd, -1.), (RouteEven, 1.)] {
                let pos = m.features(c, s, r).map(|v| v * r);
                let neg = m.features(c, s, -r).map(|v| v * -r);
                assert_eq!(neg, pos.map(|v| parity * v));
                let gain = if m == RouteOdd { r } else { r * r };
                assert!((pos[0] + 0.2 * gain).abs() < 1e-7);
                assert!((pos[1] - 0.6 * gain).abs() < 1e-7);
            }
        }
        assert!(RouteOdd.features(1., 1e-10, 1.)[0] < 0.);
    }
}
