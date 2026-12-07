//! Map signed trust evidence onto [copy, bypass]. Both links are neutral at zero
//! and have slope 1/4 there, so the initial gradient is comparable.
use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Default, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub(super) enum Transfer {
    #[default]
    Sigmoid,
    SimplexProjection,
}
impl Transfer {
    pub(super) fn parse(name: &str) -> Option<Self> {
        match name {
            "sigmoid" => Some(Self::Sigmoid),
            "simplex_projection" => Some(Self::SimplexProjection),
            _ => None,
        }
    }
    pub(super) fn name(self) -> &'static str {
        match self {
            Self::Sigmoid => "sigmoid",
            Self::SimplexProjection => "simplex_projection",
        }
    }
    pub(super) fn is_sigmoid(&self) -> bool {
        *self == Self::Sigmoid
    }
    pub(super) fn value_and_derivative(self, z: f64) -> (f64, f64) {
        match self {
            Self::Sigmoid => {
                let r = libm::exp(-z.abs());
                let inv = 1. / (1. + r);
                (if z >= 0. { inv } else { r * inv }, r * inv * inv)
            }
            Self::SimplexProjection => {
                // First component of proj_simplex([z/4, -z/4]). At either kink
                // choose the inactive derivative; never use a straight-through gradient.
                if z <= -2. {
                    (0., 0.)
                } else if z >= 2. {
                    (1., 0.)
                } else {
                    (0.5 + 0.25 * z, 0.25)
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::Transfer::*;
    #[test]
    fn finite_support_and_pullback_match_the_declared_link() {
        for link in [Sigmoid, SimplexProjection] {
            assert_eq!(link.value_and_derivative(0.), (0.5, 0.25));
            for x in [-3., -1.99, -1., 0., 1., 1.99, 3.] {
                let h = 1e-5;
                let diff = (link.value_and_derivative(x + h).0
                    - link.value_and_derivative(x - h).0)
                    / (2. * h);
                assert!((diff - link.value_and_derivative(x).1).abs() < 1e-9);
            }
        }
        for x in [2., 4., 128.] {
            assert_eq!(SimplexProjection.value_and_derivative(-x), (0., 0.));
            assert_eq!(SimplexProjection.value_and_derivative(x), (1., 0.));
            assert!(Sigmoid.value_and_derivative(-x).0 > 0.);
        }
    }
}
