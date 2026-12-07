//! Four trainable coefficients on observed vocabulary rows; no target IDs at inference.
use super::super::margin::norm;
use super::suffix_modulation::StoredSuffixModulation;
use super::*;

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
}
impl StoredSuffixReadout {
    pub(super) const LIMIT: f32 = 64.;
    pub(super) fn validate(self) -> CausalLmResult<()> {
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
    pub(super) fn axes(
        self,
        view: &NativeCausalLmBoundRoleReadout,
    ) -> CausalLmResult<Option<[Vec<f64>; 4]>> {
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
        if base == [0.; 4] && modulation.is_none() {
            return Ok(None);
        }
        let Some(axes) = self.axes(view)? else {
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
        let row: Vec<f32> = row.into_iter().map(|x| x as f32).collect();
        Ok(row.iter().any(|&x| x != 0.).then_some(row))
    }
}
