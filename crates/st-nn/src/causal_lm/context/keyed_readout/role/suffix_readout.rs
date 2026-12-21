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
#[path = "observed_value_spans.rs"]
mod value_spans;
pub(super) use value_spans::ValueSpans;
#[path = "span_stop_phase.rs"]
mod stop_phase;
pub(super) use stop_phase::StopPhase;
#[path = "span_successor.rs"]
mod successor;
pub(super) use successor::{Successor, SuccessorBasis};
#[path = "span_source_trust.rs"]
mod source_trust;
pub(super) use source_trust::SourceTrust;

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
        header_before: Option<usize>,
    ) -> CausalLmResult<Vec<(usize, usize, Vec<f64>)>> {
        match self.key_value {
            Some(layout) => layout.correction(view, ids, axes, header_before),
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
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(super) value_spans: Option<ValueSpans>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(super) stop_phase: Option<StopPhase>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(super) successor: Option<Successor>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(super) successor_trust: Option<SourceTrust>,
}
struct LexicalFrame {
    ids: [usize; 4],
    axes: [Vec<f64>; 4],
    header_before: Option<usize>,
}
impl StoredSuffixReadout {
    pub(super) const LIMIT: f32 = 64.;
    pub(super) fn span_layout_valid(self) -> bool {
        self.mode == CausalLmSuffixReadoutMode::Position
            && match self.occurrence_origin {
                None => true,
                Some(o) => matches!(
                    o.key_value,
                    Some(KeyValueLayout::Observed {
                        value_slots: [0, 2],
                        ..
                    })
                ),
            }
    }
    pub(super) fn applies_at(self, completed: usize) -> bool {
        completed == 0
            || self
                .value_spans
                .is_some_and(|p| p.follow && completed <= p.max_tokens)
    }
    pub(super) fn validate(self) -> CausalLmResult<()> {
        if let Some(s) = self.successor {
            s.validate(self)?;
        }
        if let Some(phase) = self.stop_phase {
            phase.validate(self)?;
        }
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
    fn lexical_column(
        self,
        view: &NativeCausalLmBoundRoleReadout,
        completed: usize,
    ) -> CausalLmResult<Option<([usize; 4], Option<usize>)>> {
        let keyed = view.layout().0;
        let route = keyed.role_route()?;
        let cue = route.selector.position;
        let (mut ids, header_before, repeat) = if let Some(policy) = self.value_spans {
            let Some((ids, before)) = view
                .post_cue_recent(cue)
                .and_then(|r| policy.column_from(r, completed, view.span_field_start))
            else {
                return Ok(None);
            };
            // A valid source ends in a nonempty value followed by its delimiter.
            (ids, Some(before), Some(false))
        } else {
            let Some(ids) = view.post_cue_window(cue) else {
                return Ok(None);
            };
            (ids, None, view.post_cue_tail_repeated(cue))
        };
        if !self.scope.accepts(route, repeat) {
            return Ok(None);
        }
        if self.mode == CausalLmSuffixReadoutMode::IdRank {
            ids.sort_unstable();
        }
        Ok(Some((ids, header_before)))
    }

    fn unit_axis(view: &NativeCausalLmBoundRoleReadout, id: usize) -> CausalLmResult<Vec<f64>> {
        let keyed = view.layout().0;
        let row = keyed.output_weight_row(id)?;
        if row.len() != keyed.width() || row.iter().any(|x| !x.is_finite()) {
            return Err("invalid suffix vocabulary row".into());
        }
        let len = norm(row.iter().copied().map(f64::from));
        Ok(row
            .iter()
            .map(|&x| if len == 0. { 0. } else { f64::from(x) / len })
            .collect())
    }

    fn lexical_axes(
        self,
        view: &NativeCausalLmBoundRoleReadout,
        completed: usize,
    ) -> CausalLmResult<Option<LexicalFrame>> {
        let Some((ids, header_before)) = self.lexical_column(view, completed)? else {
            return Ok(None);
        };
        let mut axes = std::array::from_fn(|_| Vec::new());
        for (axis, id) in axes.iter_mut().zip(ids) {
            *axis = Self::unit_axis(view, id)?;
        }
        Ok(Some(LexicalFrame {
            ids,
            axes,
            header_before,
        }))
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
        self.enable_layout(
            KeyValueLayout::Fixed {
                key_offsets,
                value_slots,
                assignment,
            },
            init,
        )
    }
    pub(super) fn enable_observed_keys(
        &mut self,
        value_slots: [usize; 2],
        assignment: CausalLmSuffixKeyValueAssignment,
        init: CausalLmSuffixKeyValueInit,
    ) -> CausalLmResult<()> {
        self.enable_layout(KeyValueLayout::observed(value_slots, assignment), init)
    }
    fn enable_layout(
        &mut self,
        layout: KeyValueLayout,
        init: CausalLmSuffixKeyValueInit,
    ) -> CausalLmResult<()> {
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
        let l = KeyValueLayout::Fixed {
            key_offsets,
            value_slots,
            assignment: CausalLmSuffixKeyValueAssignment::Aligned,
        };
        l.validate()?;
        Ok(l.witnesses())
    }
    pub(super) fn uses_observed_keys(self) -> bool {
        matches!(
            self.occurrence_origin.and_then(|o| o.key_value),
            Some(KeyValueLayout::Observed { .. })
        )
    }
    pub(super) fn observe_existing_keys(&mut self) -> CausalLmResult<()> {
        let layout = self
            .occurrence_origin
            .as_mut()
            .and_then(|o| o.key_value.as_mut())
            .ok_or("changing the key source requires an existing key/value readout")?;
        *layout = KeyValueLayout::observed(layout.slots(), layout.assignment());
        Ok(())
    }
    pub(super) fn matches_pair_layout(
        self,
        view: &NativeCausalLmBoundRoleReadout,
        keys: [usize; 2],
        values: [usize; 2],
    ) -> CausalLmResult<bool> {
        let Some(layout) = self.occurrence_origin.and_then(|o| o.key_value) else {
            return Ok(false);
        };
        Ok(
            layout.slots() == values
                && layout.locate(view)?.is_some_and(|(found, _)| found == keys),
        )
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
            || layout.locate(v)?.is_none()
            || !v.post_cue_window(cue).is_some_and(|ids| ids[i] == ids[j])
        {
            return Err(
                "address-gradient fitting needs active, observed keys and matching witness slots"
                    .into(),
            );
        }
        Ok(())
    }

    pub(super) fn check_span_target(
        self,
        view: &NativeCausalLmBoundRoleReadout,
        completed: usize,
        id: usize,
        last: bool,
    ) -> CausalLmResult<()> {
        let policy = self.value_spans.ok_or("missing value spans")?;
        let cue = view.layout().0.role_route()?;
        let column = view
            .post_cue_recent(cue.selector.position)
            .and_then(|r| policy.column(r, completed));
        if !policy.follow
            || !self.scope.accepts(cue, Some(false))
            || (id == policy.delimiter) != last
            || !column.is_some_and(|(ids, before)| {
                (id == ids[0] || id == ids[2])
                    && (!self.uses_observed_keys() || view.bound_keys_before(before).is_some())
            })
        {
            return Err("span training requires an entire observed value and its final delimiter with an active readout".into());
        }
        Ok(())
    }

    pub(super) fn axes_at(
        self,
        view: &NativeCausalLmBoundRoleReadout,
        completed: usize,
    ) -> CausalLmResult<Option<[Vec<f64>; 4]>> {
        let Some(LexicalFrame {
            ids,
            mut axes,
            header_before,
        }) = self.lexical_axes(view, completed)?
        else {
            return Ok(None);
        };
        if let Some(origin) = self.occurrence_origin {
            for (i, j, q) in origin.corrections(view, ids, &axes, header_before)? {
                for (k, x) in q.into_iter().enumerate() {
                    axes[i][k] += x;
                    axes[j][k] -= x;
                }
            }
        }
        Ok(Some(axes))
    }
    pub(super) fn displacement_at(
        self,
        view: &NativeCausalLmBoundRoleReadout,
        completed: usize,
    ) -> CausalLmResult<Option<Vec<f32>>> {
        let base = self.tap_bits.map(f32::from_bits);
        let modulation = self
            .modulation
            .filter(|m| m.weight_bits.map(f32::from_bits) != [0.; 4]);
        let changed = self.occurrence_origin.filter(|o| {
            o.shared_bits != self.tap_bits
                || o.signal_bits != self.modulation.map(|m| m.weight_bits)
        });
        let phase = self.stop_phase.filter(|p| p.weights() != [0.; 2]);
        if base == [0.; 4] && modulation.is_none() && changed.is_none() && phase.is_none() {
            return Ok(None);
        }
        let Some(LexicalFrame {
            ids,
            axes,
            header_before,
        }) = self.lexical_axes(view, completed)?
        else {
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
                for (i, j, q) in o.corrections(view, ids, &axes, header_before)? {
                    let w = dw[i] - dw[j];
                    for (x, k) in row.iter_mut().zip(q) {
                        *x += w * k;
                    }
                }
            }
        }
        if let Some(phase) = phase {
            if let Some(p) = phase.at(self, view, completed, ids, header_before)? {
                let [open, end] = phase.weights().map(f64::from);
                let w = (1. - p) * open + p * end;
                for (x, a) in row.iter_mut().zip(&axes[1]) {
                    *x += w * a;
                }
            }
        }
        let row: Vec<f32> = row.into_iter().map(|x| x as f32).collect();
        Ok(row.iter().any(|&x| x != 0.).then_some(row))
    }
}
