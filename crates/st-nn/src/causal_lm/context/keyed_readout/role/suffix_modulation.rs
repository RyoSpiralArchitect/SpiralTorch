//! A bounded, label-free scalar that modulates each learned suffix coefficient.
use super::*;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CausalLmSuffixSignal {
    /// Signed position of the observed cue embedding between the two anchors.
    Cue,
    /// Matched control: keep an observed sign, but do not use the cue to select it.
    BoundOrder,
}
impl CausalLmSuffixSignal {
    pub fn from_name(s: &str) -> CausalLmResult<Self> {
        match s {
            "cue" => Ok(Self::Cue),
            "bound_order" => Ok(Self::BoundOrder),
            _ => Err("suffix modulation signal must be cue or bound_order".into()),
        }
    }
    pub(super) fn value(self, view: &NativeCausalLmBoundRoleReadout) -> CausalLmResult<f64> {
        Ok(match self {
            Self::Cue => f64::from(view.layout().0.role_route()?.scale),
            Self::BoundOrder => {
                let [a, b] = view.bound_token_ids();
                match a.cmp(&b) {
                    std::cmp::Ordering::Less => 1.,
                    std::cmp::Ordering::Equal => 0.,
                    std::cmp::Ordering::Greater => -1.,
                }
            }
        })
    }
}
#[derive(Clone, Copy, Eq, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct StoredSuffixModulation {
    pub(super) signal: CausalLmSuffixSignal,
    pub(super) weight_bits: [u32; 4],
}
