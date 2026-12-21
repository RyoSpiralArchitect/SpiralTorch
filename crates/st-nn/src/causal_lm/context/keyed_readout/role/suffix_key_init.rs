//! Select lexical coefficients before the key/value geometry takes its immutable origin.
use super::*;

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum CausalLmSuffixKeyValueInit {
    /// Preserve the legacy attachment bit for bit.
    #[default]
    Keep,
    /// Keep position taps and clear any signal-dependent taps.
    SharedOnly,
    /// Keep the existing modulation and clear the four position taps.
    SignalOnly,
    /// Clear all existing taps without adding or removing a modulation channel.
    Zero,
}

impl CausalLmSuffixKeyValueInit {
    pub fn from_name(name: &str) -> CausalLmResult<Self> {
        match name {
            "keep" => Ok(Self::Keep),
            "shared_only" => Ok(Self::SharedOnly),
            "signal_only" => Ok(Self::SignalOnly),
            "zero" => Ok(Self::Zero),
            _ => Err(
                "key/value initialization must be keep, shared_only, signal_only or zero".into(),
            ),
        }
    }
    pub(super) fn select(self, slot: &mut StoredSuffixReadout) -> CausalLmResult<()> {
        if self == Self::SignalOnly && slot.modulation.is_none() {
            return Err("signal_only initialization requires an existing suffix modulation".into());
        }
        if matches!(self, Self::Zero | Self::SignalOnly) {
            slot.tap_bits = [0; 4];
        }
        if matches!(self, Self::Zero | Self::SharedOnly) {
            if let Some(m) = &mut slot.modulation {
                m.weight_bits = [0; 4];
            }
        }
        Ok(())
    }
}
