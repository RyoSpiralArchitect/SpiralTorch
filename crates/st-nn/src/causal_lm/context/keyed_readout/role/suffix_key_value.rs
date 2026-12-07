//! A two-key content address drives a centered mixture of two observed value rows.
use super::*;
use crate::causal_lm::context::keyed_readout::token_route::contrast;

fn coordinate(q: &[f32], a: &[f32], b: &[f32]) -> CausalLmResult<f64> {
    if q.len() != a.len()
        || a.len() != b.len()
        || q.is_empty()
        || q.iter().chain(a).chain(b).any(|x| !x.is_finite())
    {
        return Err("invalid observed key/value addressing embeddings".into());
    }
    if a == b {
        Ok(0.)
    } else {
        Ok(f64::from(contrast(q, a, b)?))
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CausalLmSuffixKeyValueAssignment {
    Aligned,
    /// Swap the two value assignments on descending observed bound token IDs only.
    BoundOrderControl,
}
impl CausalLmSuffixKeyValueAssignment {
    pub fn from_name(name: &str) -> CausalLmResult<Self> {
        match name {
            "aligned" => Ok(Self::Aligned),
            "bound_order_control" => Ok(Self::BoundOrderControl),
            _ => Err("key/value assignment must be aligned or bound_order_control".into()),
        }
    }
}

#[derive(Clone, Copy, Eq, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(in super::super) struct KeyValueLayout {
    pub(in super::super) key_offsets: [usize; 2],
    pub(in super::super) value_slots: [usize; 2],
    pub(in super::super) assignment: CausalLmSuffixKeyValueAssignment,
}
impl KeyValueLayout {
    pub(super) fn validate(self) -> CausalLmResult<()> {
        let [a, b] = self.key_offsets;
        if a == 0
            || b <= a
            || b > super::super::prompt_history::DeclaredKeyHeader::CAPACITY
            || self.value_slots[0] == self.value_slots[1]
            || self.value_slots.iter().any(|v| *v >= 4)
        {
            return Err("expected two increasing cue-relative key offsets in 1..=8 and two distinct value slots in 0..4".into());
        }
        Ok(())
    }
    pub(super) fn witnesses(self) -> [usize; 2] {
        let mut other = (0..4).filter(|i| !self.value_slots.contains(i));
        [other.next().unwrap(), other.next().unwrap()]
    }

    pub(super) fn keys_precede_tail(self, cue: usize, end: usize) -> bool {
        cue.checked_add(self.key_offsets[1])
            .is_some_and(|p| p < end.saturating_sub(4))
    }

    pub(super) fn correction(
        self,
        view: &NativeCausalLmBoundRoleReadout,
        ids: [usize; 4],
        axes: &[Vec<f64>; 4],
    ) -> CausalLmResult<Vec<(usize, usize, Vec<f64>)>> {
        let [v0, v1] = self.value_slots;
        let [g0, g1] = self.witnesses();
        if ids[g0] != ids[g1] {
            return Ok(Vec::new());
        }
        let keyed = view.layout().0;
        let route = keyed.role_route()?;
        // Declarations must be observed strictly before the four physical value/witness slots.
        if !self.keys_precede_tail(route.selector.position, view.token_count()) {
            return Ok(Vec::new());
        }
        let [k0, k1] = view
            .declared_keys(self.key_offsets)
            .ok_or("missing observed key declarations")?;
        let rows = keyed
            .model
            .token
            .gather_rows(&[route.observed_id, k0, k1])?;
        let width = keyed.width();
        let (q, keys) = rows.data().split_at(width);
        let (a, b) = keys.split_at(width);
        // Equal embeddings (even from different IDs) are an ambiguous, uniform address.
        let mut s = coordinate(q, a, b)?;
        let [left, right] = view.bound_token_ids();
        if self.assignment == CausalLmSuffixKeyValueAssignment::BoundOrderControl && left > right {
            s = -s;
        }
        if s == 0. {
            return Ok(Vec::new());
        }
        // p0=(1+s)/2. Subtract the uniform mixture, leaving only the addressed component.
        let delta = axes[v0]
            .iter()
            .zip(&axes[v1])
            .map(|(a, b)| 0.5 * s * (a - b))
            .collect();
        Ok(vec![(g0, g1, delta)])
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn continuous_address_interpolates_without_token_identity_and_clamps() {
        for (q, expected) in [(1., 1.), (0.25, 0.25), (0., 0.), (-0.5, -0.5), (-3., -1.)] {
            let s = coordinate(&[q, 2.], &[1., 2.], &[-1., 2.]).unwrap();
            assert_eq!(s, expected);
            assert_eq!(coordinate(&[q, 2.], &[-1., 2.], &[1., 2.]).unwrap(), -s);
        }
        assert_eq!(coordinate(&[1.], &[0.], &[0.]).unwrap(), 0.);
        assert!(coordinate(&[f32::NAN], &[0.], &[0.]).is_err());
    }
}
