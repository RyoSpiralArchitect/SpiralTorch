//! A two-coordinate delimiter residual. No target, generated length oracle or vocabulary mask.
use super::*;

#[derive(Clone, Copy, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
enum PhaseMode {
    AddressedEndpoint,
    LengthProgress,
}

#[derive(Clone, Copy, Eq, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(in super::super) struct StopPhase {
    mode: PhaseMode,
    weight_bits: [u32; 2],
}

impl StopPhase {
    pub(in super::super) fn zero(name: &str) -> CausalLmResult<Self> {
        let mode = match name {
            "addressed_endpoint" => PhaseMode::AddressedEndpoint,
            "length_progress" => PhaseMode::LengthProgress,
            _ => return Err("unknown span stop phase".into()),
        };
        Ok(Self {
            mode,
            weight_bits: [0; 2],
        })
    }
    pub(in super::super) fn name(self) -> &'static str {
        match self.mode {
            PhaseMode::AddressedEndpoint => "addressed_endpoint",
            PhaseMode::LengthProgress => "length_progress",
        }
    }
    pub(in super::super) fn weights(self) -> [f32; 2] {
        self.weight_bits.map(f32::from_bits)
    }
    pub(in super::super) fn set_weights(&mut self, weights: [f32; 2]) {
        self.weight_bits = weights.map(f32::to_bits);
    }
    pub(super) fn validate(self, slot: StoredSuffixReadout) -> CausalLmResult<()> {
        if !slot.value_spans.is_some_and(|p| p.prefix_keys && p.follow)
            || !slot.uses_observed_keys()
            || !slot.span_layout_valid()
            || !self
                .weights()
                .iter()
                .all(|w| w.abs() <= StoredSuffixReadout::LIMIT)
        {
            return Err("stop phase requires a following observed prefix-key span and two finite bounded weights".into());
        }
        Ok(())
    }
    fn endpoint(
        left: bool,
        right: bool,
        address: impl FnOnce() -> CausalLmResult<f64>,
    ) -> CausalLmResult<f64> {
        match (left, right) {
            (false, false) => Ok(0.),
            (true, true) => Ok(1.),
            (true, false) => Ok((1. + address()?) * 0.5),
            (false, true) => Ok((1. - address()?) * 0.5),
        }
    }
    pub(super) fn at(
        self,
        slot: StoredSuffixReadout,
        view: &NativeCausalLmBoundRoleReadout,
        completed: usize,
        ids: [usize; 4],
        before: Option<usize>,
    ) -> CausalLmResult<Option<f64>> {
        let Some(keys) = before.and_then(|n| view.bound_keys_before(n)) else {
            return Ok(None);
        };
        let policy = slot.value_spans.ok_or("missing span phase policy")?;
        let p = match self.mode {
            PhaseMode::LengthProgress => completed as f64 / policy.max_tokens as f64,
            PhaseMode::AddressedEndpoint => Self::endpoint(
                ids[0] == policy.delimiter,
                ids[2] == policy.delimiter,
                || {
                    slot.occurrence_origin
                        .and_then(|o| o.key_value)
                        .ok_or("missing phase key address")?
                        .address(view, keys)
                },
            )?,
        };
        Ok(Some(p))
    }
}

impl StoredSuffixReadout {
    pub(in super::super) fn stop_basis(
        self,
        view: &NativeCausalLmBoundRoleReadout,
        completed: usize,
    ) -> CausalLmResult<Option<(f64, Vec<f64>)>> {
        let phase = self.stop_phase.ok_or("span has no stop phase")?;
        let Some(frame) = self.lexical_axes(view, completed)? else {
            return Ok(None);
        };
        let p = phase.at(self, view, completed, frame.ids, frame.header_before)?;
        let [_, axis, _, _] = frame.axes;
        Ok(p.map(|p| (p, axis)))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn common_phases_need_no_address_and_mixed_endpoints_use_opposite_key_mass() {
        for x in [true, false] {
            assert_eq!(
                StopPhase::endpoint(x, x, || panic!()).unwrap(),
                if x { 1. } else { 0. }
            );
        }
        for (s, w) in [(-1., 0.), (0., 0.5), (0.25, 0.625), (1., 1.)] {
            assert_eq!(StopPhase::endpoint(true, false, || Ok(s)).unwrap(), w);
            assert_eq!(StopPhase::endpoint(false, true, || Ok(s)).unwrap(), 1. - w);
        }
        assert!(StopPhase::endpoint(true, false, || Err("unavailable address".into())).is_err());
    }
}
