//! Counterfactual modifier features at a shared carrier and at the candidate's governor.
use super::*;

#[derive(Clone, Copy, Default, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub(super) enum Basis {
    #[default]
    Governed,
    FixedCarrier,
    GovernorInteraction,
    PolarizedCarrier,
    PolarizedGoverned,
}
impl Basis {
    pub(super) fn legacy(&self) -> bool {
        *self == Self::Governed
    }
    pub(super) fn parse(name: &str) -> CausalLmResult<Self> {
        match name {
            "governed" => Ok(Self::Governed),
            "fixed_carrier" => Ok(Self::FixedCarrier),
            "governor_interaction" => Ok(Self::GovernorInteraction),
            "polarized_carrier" => Ok(Self::PolarizedCarrier),
            "polarized_governed" => Ok(Self::PolarizedGoverned),
            _ => Err("unknown scope modifier basis".into()),
        }
    }
    pub(super) fn feature(self) -> Feature {
        match self {
            Self::Governed => Feature::LocalScopeEffect,
            Self::FixedCarrier => Feature::LocalModifierCarrier,
            Self::GovernorInteraction => Feature::LocalGovernorInteraction,
            Self::PolarizedCarrier => Feature::LocalPolarizedCarrier,
            Self::PolarizedGoverned => Feature::LocalPolarizedGoverned,
        }
    }
}

pub(super) fn carrier(phrase: &[usize], mask: usize) -> Vec<usize> {
    let mut k = phrase.to_vec();
    *k.last_mut().expect("scope phrase ends at a governor") = mask;
    k
}

pub(super) fn interaction(
    g: &[f32],
    g0: &[f32],
    c: &[f32],
    c0: &[f32],
) -> CausalLmResult<Vec<f32>> {
    if [g0, c, c0].iter().any(|v| v.len() != g.len()) {
        return Err("scope contrast width mismatch".into());
    }
    // Contrast raw states before normalization; unit differences do not cancel additive effects.
    context_features::unit_from(g.len(), |i| {
        (f64::from(g[i]) - f64::from(g0[i])) - (f64::from(c[i]) - f64::from(c0[i]))
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn factorial_contrast_cancels_additive_terms_and_preserves_joint_direction() {
        let base = [1., -2.];
        let governor = [4., 7.];
        let modifier = [9., 1.];
        assert_eq!(
            interaction(&[12., 10.], &governor, &modifier, &base).unwrap(),
            [0., 0.]
        );
        assert_eq!(
            interaction(&[15., 6.], &governor, &modifier, &base).unwrap(),
            [0.6, -0.8]
        );
        assert_eq!(
            interaction(&governor, &governor, &base, &base).unwrap(),
            [0., 0.]
        );
        assert!(interaction(&[f32::NAN], &[0.], &[0.], &[0.]).is_err());
        assert!(interaction(&[1.], &[], &[0.], &[0.]).is_err());
    }
}
