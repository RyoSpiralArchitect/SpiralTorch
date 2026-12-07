//! An inference intervention on a calibrated selector, not a second support fit.
use super::*;

#[derive(Clone, Copy, Deserialize, Serialize, PartialEq, Eq, PartialOrd, Ord)]
#[serde(deny_unknown_fields)]
struct Key {
    field: Field,
    governor: usize,
}
#[derive(Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Polarity {
    source_selector_id: String,
    reverse: Vec<Key>,
}

impl Polarity {
    fn check_routes(&self, parent: &Stored) -> CausalLmResult<()> {
        let fit = parent
            .factored
            .as_ref()
            .ok_or("polarity control needs a signed carrier fit")?;
        if !parent.uses_carrier()
            || !valid_id(&self.source_selector_id)
            || !(1..=MAX_UNITS).contains(&self.reverse.len())
            || !self.reverse.windows(2).all(|p| p[0] < p[1])
            || !self
                .reverse
                .iter()
                .all(|k| fit.contains(k.field, k.governor))
        {
            return Err("invalid, repeated or unregistered polarity route".into());
        }
        Ok(())
    }
    pub(super) fn validate(&self, parent: &Stored, wire: &Wire) -> CausalLmResult<()> {
        self.check_routes(parent)?;
        let mut source = wire.clone();
        source
            .support
            .as_mut()
            .ok_or("missing polarity support")?
            .polarity_control = None;
        source.schema = source.admission_schema().into();
        let pin = format!("sha256:{:x}", Sha256::digest(serde_json::to_vec(&source)?));
        if self.source_selector_id != pin {
            return Err("polarity control is not bound to its original fitted selector".into());
        }
        Ok(())
    }
    pub(super) fn apply(&self, field: Field, governor: usize, delta: f64) -> f64 {
        if delta != 0. && self.reverse.binary_search(&Key { field, governor }).is_ok() {
            -delta
        } else {
            delta
        }
    }
}

impl NativeCausalLmSpanKeySelector {
    pub const MAX_POLARITY_CONTROL_BYTES: usize = 4096;

    /// Derive a selector with the exact opposite correction on the named routes.
    /// No model, calibration examples, or decoder pass is required. Direction, amplitude,
    /// admission thresholds and all unlisted routes are inherited from the pinned source.
    pub fn with_governor_polarity_control(&self, request: &[u8]) -> CausalLmResult<Self> {
        if request.len() > Self::MAX_POLARITY_CONTROL_BYTES {
            return Err("polarity control request exceeds budget".into());
        }
        let mut control: Polarity = serde_json::from_slice(request)?;
        let support = self
            .wire
            .support
            .as_ref()
            .ok_or("polarity control needs fitted support")?;
        if support.polarity_control.is_some() || control.source_selector_id != self.id {
            return Err(
                "derive a polarity control directly from its pinned fitted selector".into(),
            );
        }
        control.reverse.sort_unstable();
        control.check_routes(support)?;
        let mut wire = self.wire.clone();
        wire.support.as_mut().unwrap().polarity_control = Some(control);
        wire.schema = wire.admission_schema().into();
        Self::new(wire)
    }

    pub fn polarity_source_selector_id(&self) -> Option<&str> {
        self.wire
            .support
            .as_ref()?
            .polarity_control
            .as_ref()
            .map(|v| v.source_selector_id.as_str())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn only_named_field_and_governor_change_and_zero_keeps_its_bits() {
        let c = Polarity {
            source_selector_id: String::new(),
            reverse: vec![Key {
                field: Field::Header,
                governor: 7,
            }],
        };
        for v in [2.5, -2.5, f64::from_bits(1)] {
            assert_eq!(c.apply(Field::Header, 7, v).to_bits(), (-v).to_bits());
            assert_eq!(c.apply(Field::Prefix, 7, v).to_bits(), v.to_bits());
            assert_eq!(c.apply(Field::Header, 8, v).to_bits(), v.to_bits());
        }
        for v in [0.0, -0.0] {
            assert_eq!(c.apply(Field::Header, 7, v).to_bits(), v.to_bits());
        }
    }
}
