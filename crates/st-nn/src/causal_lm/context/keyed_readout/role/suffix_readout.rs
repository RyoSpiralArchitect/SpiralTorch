//! Four trainable coefficients on observed vocabulary rows; no target IDs at inference.
use super::super::margin::norm;
use super::suffix_modulation::StoredSuffixModulation;
use super::*;
#[path = "suffix_occurrence.rs"]
mod occurrence;
use occurrence::contrasts;
#[path = "suffix_key_value.rs"]
mod key_value;
pub use key_value::CausalLmSuffixKeyValueAssignment;
#[path = "suffix_key_init.rs"]
mod key_init;
pub use key_init::CausalLmSuffixKeyValueInit;
use key_value::KeyValueLayout;

#[derive(Clone, Copy, Eq, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct SuffixOccurrenceOrigin {
    pub(super) shared_bits: [u32; 4],
    pub(super) signal_bits: Option<[u32; 4]>,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub(super) reverse_on_descending_binding: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(super) key_value: Option<KeyValueLayout>,
}
impl SuffixOccurrenceOrigin {
    fn corrections(
        self,
        view: &NativeCausalLmBoundRoleReadout,
        ids: [usize; 4],
        axes: &[Vec<f64>; 4],
    ) -> CausalLmResult<Vec<(usize, usize, Vec<f64>)>> {
        match self.key_value {
            Some(layout) => layout.correction(view, ids, axes),
            None => contrasts(view, self.reverse_on_descending_binding, ids, axes),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CausalLmSuffixReadoutMode {
    /// Oldest to newest, preserving duplicate observations.
    Position,
    /// Same rows sorted by ID: a position-blind control within the same gate.
    IdRank,
}
impl CausalLmSuffixReadoutMode {
    pub fn from_name(s: &str) -> CausalLmResult<Self> {
        match s {
            "position" => Ok(Self::Position),
            "id_rank" => Ok(Self::IdRank),
            _ => Err("suffix readout mode must be position or id_rank".into()),
        }
    }
}
#[derive(Clone, Copy, Eq, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct StoredSuffixReadout {
    pub(super) mode: CausalLmSuffixReadoutMode,
    pub(super) scope: CausalLmSourcePlaneScope,
    pub(super) tap_bits: [u32; 4],
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(super) modulation: Option<StoredSuffixModulation>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(super) occurrence_origin: Option<SuffixOccurrenceOrigin>,
}
impl StoredSuffixReadout {
    pub(super) const LIMIT: f32 = 64.;
    pub(super) fn validate(self) -> CausalLmResult<()> {
        if let Some(o) = self.occurrence_origin {
            if let Some(layout) = o.key_value {
                layout.validate()?;
                if o.reverse_on_descending_binding {
                    return Err(
                        "key/value assignment cannot also reorder cached occurrences".into(),
                    );
                }
            }
            if self.mode != CausalLmSuffixReadoutMode::Position
                || o.signal_bits.is_some() != self.modulation.is_some()
                || !o
                    .shared_bits
                    .into_iter()
                    .chain(o.signal_bits.into_iter().flatten())
                    .all(|b| f32::from_bits(b).abs() <= Self::LIMIT)
            {
                return Err("invalid chronological suffix occurrence origin".into());
            }
        }
        if self
            .tap_bits
            .into_iter()
            .chain(self.modulation.into_iter().flat_map(|m| m.weight_bits))
            .all(|b| f32::from_bits(b).abs() <= Self::LIMIT)
        {
            Ok(())
        } else {
            Err("suffix weights must be finite and within [-64,64]".into())
        }
    }
    fn lexical_axes(
        self,
        view: &NativeCausalLmBoundRoleReadout,
    ) -> CausalLmResult<Option<([usize; 4], [Vec<f64>; 4])>> {
        let keyed = view.layout().0;
        let route = keyed.role_route()?;
        let Some(mut ids) = view.post_cue_window(route.selector.position) else {
            return Ok(None);
        };
        if !self
            .scope
            .accepts(route, view.post_cue_tail_repeated(route.selector.position))
        {
            return Ok(None);
        }
        if self.mode == CausalLmSuffixReadoutMode::IdRank {
            ids.sort_unstable();
        }
        let mut axes = std::array::from_fn(|_| Vec::new());
        for (axis, id) in axes.iter_mut().zip(ids) {
            let row = keyed.output_weight_row(id)?;
            if row.len() != keyed.width() || row.iter().any(|x| !x.is_finite()) {
                return Err("invalid suffix vocabulary row".into());
            }
            let len = norm(row.iter().copied().map(f64::from));
            axis.extend(
                row.iter()
                    .map(|&x| if len == 0. { 0. } else { f64::from(x) / len }),
            );
        }
        Ok(Some((ids, axes)))
    }
    pub(super) fn enable_occurrence(
        &mut self,
        reverse_on_descending_binding: bool,
    ) -> CausalLmResult<()> {
        if self.mode != CausalLmSuffixReadoutMode::Position || self.occurrence_origin.is_some() {
            return Err(
                "occurrence contrast requires a chronological suffix without an origin".into(),
            );
        }
        self.occurrence_origin = Some(SuffixOccurrenceOrigin {
            shared_bits: self.tap_bits,
            signal_bits: self.modulation.map(|m| m.weight_bits),
            reverse_on_descending_binding,
            key_value: None,
        });
        Ok(())
    }
    pub(super) fn enable_key_value(
        &mut self,
        key_offsets: [usize; 2],
        value_slots: [usize; 2],
        assignment: CausalLmSuffixKeyValueAssignment,
        init: CausalLmSuffixKeyValueInit,
    ) -> CausalLmResult<()> {
        let layout = KeyValueLayout {
            key_offsets,
            value_slots,
            assignment,
        };
        layout.validate()?;
        let mut next = *self;
        init.select(&mut next)?;
        next.enable_occurrence(false)?;
        next.occurrence_origin.as_mut().unwrap().key_value = Some(layout);
        *self = next;
        Ok(())
    }
    pub(super) fn witnesses_for(
        key_offsets: [usize; 2],
        value_slots: [usize; 2],
    ) -> CausalLmResult<[usize; 2]> {
        let l = KeyValueLayout {
            key_offsets,
            value_slots,
            assignment: CausalLmSuffixKeyValueAssignment::Aligned,
        };
        l.validate()?;
        Ok(l.witnesses())
    }
    pub(super) fn has_key_layout(self, keys: [usize; 2], values: [usize; 2]) -> bool {
        self.occurrence_origin
            .and_then(|o| o.key_value)
            .is_some_and(|l| l.key_offsets == keys && l.value_slots == values)
    }

    pub(super) fn address_witnesses(self) -> CausalLmResult<[usize; 2]> {
        self.occurrence_origin
            .and_then(|o| o.key_value)
            .map(|l| l.witnesses())
            .ok_or_else(|| "address-gradient fitting requires a two-key suffix readout".into())
    }
    pub(super) fn check_address_wire(
        self,
        v: &NativeCausalLmBoundRoleReadout,
    ) -> CausalLmResult<()> {
        let layout = self
            .occurrence_origin
            .and_then(|o| o.key_value)
            .ok_or("address-gradient fitting requires a two-key suffix readout")?;
        let route = v.layout().0.role_route()?;
        let cue = route.selector.position;
        let [i, j] = layout.witnesses();
        if !self.scope.accepts(route, v.post_cue_tail_repeated(cue))
            || !layout.keys_precede_tail(cue, v.token_count())
            || v.declared_keys(layout.key_offsets).is_none()
            || !v.post_cue_window(cue).is_some_and(|ids| ids[i] == ids[j])
        {
            return Err(
                "address-gradient fitting needs active, observed keys and matching witness slots"
                    .into(),
            );
        }
        Ok(())
    }

    pub(super) fn axes(
        self,
        view: &NativeCausalLmBoundRoleReadout,
    ) -> CausalLmResult<Option<[Vec<f64>; 4]>> {
        let Some((ids, mut axes)) = self.lexical_axes(view)? else {
            return Ok(None);
        };
        if let Some(origin) = self.occurrence_origin {
            for (i, j, q) in origin.corrections(view, ids, &axes)? {
                for (k, x) in q.into_iter().enumerate() {
                    axes[i][k] += x;
                    axes[j][k] -= x;
                }
            }
        }
        Ok(Some(axes))
    }
    pub(super) fn displacement(
        self,
        view: &NativeCausalLmBoundRoleReadout,
    ) -> CausalLmResult<Option<Vec<f32>>> {
        let base = self.tap_bits.map(f32::from_bits);
        let modulation = self
            .modulation
            .filter(|m| m.weight_bits.map(f32::from_bits) != [0.; 4]);
        let changed = self.occurrence_origin.filter(|o| {
            o.shared_bits != self.tap_bits
                || o.signal_bits != self.modulation.map(|m| m.weight_bits)
        });
        if base == [0.; 4] && modulation.is_none() && changed.is_none() {
            return Ok(None);
        }
        let Some((ids, axes)) = self.lexical_axes(view)? else {
            return Ok(None);
        };
        let mut weights = base.map(f64::from);
        if let Some(m) = modulation {
            let s = m.signal.value(view)?;
            for (w, b) in weights.iter_mut().zip(m.weight_bits) {
                *w += s * f64::from(f32::from_bits(b));
            }
        }
        let mut row = vec![0_f64; axes[0].len()];
        for (axis, w) in axes.iter().zip(weights) {
            for (x, a) in row.iter_mut().zip(axis) {
                *x += a * w;
            }
        }
        if let Some(o) = changed {
            let mut dw: [f64; 4] = std::array::from_fn(|i| {
                f64::from(base[i]) - f64::from(f32::from_bits(o.shared_bits[i]))
            });
            if let Some((m, bits)) = self.modulation.zip(o.signal_bits) {
                if m.weight_bits != bits {
                    let s = m.signal.value(view)?;
                    for i in 0..4 {
                        dw[i] += s
                            * (f64::from(f32::from_bits(m.weight_bits[i]))
                                - f64::from(f32::from_bits(bits[i])));
                    }
                }
            }
            if (0..4).any(|i| (i + 1..4).any(|j| ids[i] == ids[j] && dw[i] != dw[j])) {
                for (i, j, q) in o.corrections(view, ids, &axes)? {
                    let w = dw[i] - dw[j];
                    for (x, k) in row.iter_mut().zip(q) {
                        *x += w * k;
                    }
                }
            }
        }
        let row: Vec<f32> = row.into_iter().map(|x| x as f32).collect();
        Ok(row.iter().any(|&x| x != 0.).then_some(row))
    }
}
