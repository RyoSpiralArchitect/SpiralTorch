//! Two dense, first-decision directions derived solely from observed source tokens.
use super::super::margin::norm;
use super::*;
use crate::causal_lm::sum::Sum;

/// Whether this plane also acts on non-anchor embeddings along the continuous cue route.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CausalLmSourcePlaneScope {
    #[default]
    Continuous,
    CueAnchors,
    CueAnchorsRepeatTail,
    CueAnchorsDistinctTail,
}
impl CausalLmSourcePlaneScope {
    pub fn from_name(name: &str) -> CausalLmResult<Self> {
        match name {
            "continuous" => Ok(Self::Continuous),
            "cue_anchors" => Ok(Self::CueAnchors),
            "cue_anchors_repeat_tail" => Ok(Self::CueAnchorsRepeatTail),
            "cue_anchors_distinct_tail" => Ok(Self::CueAnchorsDistinctTail),
            _ => Err("unknown source-plane scope (expected continuous, cue_anchors, cue_anchors_repeat_tail or cue_anchors_distinct_tail)".into()),
        }
    }
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Continuous => "continuous",
            Self::CueAnchors => "cue_anchors",
            Self::CueAnchorsRepeatTail => "cue_anchors_repeat_tail",
            Self::CueAnchorsDistinctTail => "cue_anchors_distinct_tail",
        }
    }
    fn is_continuous(&self) -> bool {
        *self == Self::Continuous
    }
    pub(super) fn required_tail(self) -> Option<bool> {
        match self {
            Self::CueAnchorsRepeatTail => Some(true),
            Self::CueAnchorsDistinctTail => Some(false),
            _ => None,
        }
    }
    pub(super) fn anchor(route: CausalLmPreparedCueRoute) -> bool {
        route.observed_id == route.selector.positive_id
            || route.observed_id == route.selector.negative_id
    }
    pub(super) fn accepts(self, route: CausalLmPreparedCueRoute, tail: Option<bool>) -> bool {
        self == Self::Continuous
            || (Self::anchor(route) && self.required_tail().is_none_or(|r| tail == Some(r)))
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CausalLmSourcePlanePolicy {
    Joint,
    Common,
    Routed,
    Muted,
    Reversed,
}

impl CausalLmSourcePlanePolicy {
    pub fn from_name(s: &str) -> CausalLmResult<Self> {
        match s {
            "joint" => Ok(Self::Joint),
            "common" => Ok(Self::Common),
            "routed" => Ok(Self::Routed),
            "muted" => Ok(Self::Muted),
            "reversed" => Ok(Self::Reversed),
            _ => Err("unknown source-plane policy".into()),
        }
    }
    fn multipliers(self, route: f32) -> [f64; 2] {
        let s = f64::from(route);
        match self {
            Self::Joint => [1., s],
            Self::Common => [1., 0.],
            Self::Routed => [0., s],
            Self::Muted => [0., 0.],
            Self::Reversed => [1., -s],
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct StoredSourcePlane {
    pub(super) policy: CausalLmSourcePlanePolicy,
    pub(super) gain_bits: [u32; 2],
    #[serde(
        default,
        skip_serializing_if = "CausalLmSourcePlaneScope::is_continuous"
    )]
    pub(super) scope: CausalLmSourcePlaneScope,
}

pub(super) fn dot(a: &[f64], b: impl Iterator<Item = f64>) -> f64 {
    let mut sum = Sum::default();
    for (x, y) in a.iter().zip(b) {
        sum.add(x * y);
    }
    sum.value()
}

impl StoredSourcePlane {
    pub(super) const MAX_GAIN: f32 = 64.;
    pub(super) fn validate(self) -> CausalLmResult<()> {
        if !self
            .gain_bits
            .map(f32::from_bits)
            .iter()
            .all(|x| x.abs() <= Self::MAX_GAIN)
        {
            return Err("source-plane gains must be finite and within [-64,64]".into());
        }
        Ok(())
    }
    pub(super) fn axes(self, v: &NativeCausalLmBoundRoleReadout) -> CausalLmResult<[Vec<f64>; 2]> {
        let (keyed, _) = v.layout();
        let [i, j] = v.bound_token_ids();
        let rows = [keyed.output_weight_row(i)?, keyed.output_weight_row(j)?];
        let mut axes = source_axes(rows)?;
        for (axis, k) in axes
            .iter_mut()
            .zip(self.policy.multipliers(keyed.role_route()?.scale))
        {
            for x in axis {
                *x *= k;
            }
        }
        Ok(axes)
    }
    pub(super) fn displacement(
        self,
        v: &NativeCausalLmBoundRoleReadout,
    ) -> CausalLmResult<Option<Vec<f32>>> {
        let gains = self.gain_bits.map(f32::from_bits);
        if self.policy == CausalLmSourcePlanePolicy::Muted || gains == [0.; 2] {
            return Ok(None);
        }
        let route = v.layout().0.role_route()?;
        if !self
            .scope
            .accepts(route, v.post_cue_tail_repeated(route.selector.position))
        {
            return Ok(None);
        }
        let [a, b] = self.axes(v)?;
        let shift: Vec<_> = a
            .iter()
            .zip(b)
            .map(|(x, y)| (x * f64::from(gains[0]) + y * f64::from(gains[1])) as f32)
            .collect();
        Ok(shift.iter().any(|&x| x != 0.).then_some(shift))
    }
}

fn source_axes([a, b]: [&[f32]; 2]) -> CausalLmResult<[Vec<f64>; 2]> {
    if a.is_empty() || a.len() != b.len() || a.iter().chain(b).any(|x| !x.is_finite()) {
        return Err("invalid source vocabulary rows".into());
    }
    let mut selection: Vec<_> = a
        .iter()
        .zip(b)
        .map(|(&x, &y)| f64::from(x) - f64::from(y))
        .collect();
    let n = norm(selection.iter().copied());
    if n > 0. {
        for x in &mut selection {
            *x /= n;
        }
    }
    let mut common: Vec<_> = a
        .iter()
        .zip(b)
        .map(|(&x, &y)| (f64::from(x) + f64::from(y)) * 0.5)
        .collect();
    let original = norm(common.iter().copied());
    // Removing the head-row difference makes the common axis leave the two
    // observed logits' mutual margin alone, even when the head-row norms differ.
    let leak = dot(&common, selection.iter().copied());
    for (x, u) in common.iter_mut().zip(&selection) {
        *x -= leak * u;
    }
    let n = norm(common.iter().copied());
    if n <= original * 1e-12 {
        common.fill(0.);
    } else {
        for x in &mut common {
            *x /= n;
        }
    }
    Ok([common, selection])
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn axes_split_average_and_order_even_for_unequal_norms_and_degeneracy() {
        let a = [3., 0., 1.];
        let b = [1., 4., 2.];
        let [m, d] = source_axes([&a, &b]).unwrap();
        let [same, opposite] = source_axes([&b, &a]).unwrap();
        assert_eq!(same, m);
        assert_eq!(opposite, d.iter().map(|x| -x).collect::<Vec<_>>());
        assert!(dot(&m, d.iter().copied()).abs() < 1e-14);
        assert!((norm(m.iter().copied()) - 1.).abs() < 1e-14);
        assert!((norm(d.iter().copied()) - 1.).abs() < 1e-14);
        let [common, none] = source_axes([&a, &a]).unwrap();
        assert_eq!(none, [0.; 3]);
        assert!((norm(common.iter().copied()) - 1.).abs() < 1e-14);
        let [m, d] = source_axes([&[1., 2.], &[2., 4.]]).unwrap();
        assert_eq!(m, [0.; 2]);
        assert!(d[0] < 0.);
        assert_eq!(source_axes([&[0.], &[0.]]).unwrap(), [vec![0.], vec![0.]]);
        assert!(source_axes([&[f32::NAN], &[0.]]).is_err());
    }
}
