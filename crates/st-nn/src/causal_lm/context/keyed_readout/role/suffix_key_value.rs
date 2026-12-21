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
#[serde(rename_all = "snake_case")]
pub(in super::super) enum BoundKeySource {
    UniqueBoundHeader,
}

#[derive(Clone, Copy, Eq, PartialEq, Serialize, Deserialize)]
#[serde(untagged, deny_unknown_fields)]
pub(in super::super) enum KeyValueLayout {
    // Keep the exact field order and encoding of existing v18 artifacts.
    Fixed {
        key_offsets: [usize; 2],
        value_slots: [usize; 2],
        assignment: CausalLmSuffixKeyValueAssignment,
    },
    Observed {
        key_source: BoundKeySource,
        value_slots: [usize; 2],
        assignment: CausalLmSuffixKeyValueAssignment,
    },
}
pub(super) fn embedding_coordinate(
    view: &NativeCausalLmBoundRoleReadout,
    query: usize,
    [a, b]: [usize; 2],
) -> CausalLmResult<f64> {
    let keyed = view.layout().0;
    let rows = keyed.model.token.gather_rows(&[query, a, b])?;
    let (q, keys) = rows.data().split_at(keyed.width());
    let (a, b) = keys.split_at(keyed.width());
    coordinate(q, a, b)
}

impl KeyValueLayout {
    pub(super) fn slots(self) -> [usize; 2] {
        match self {
            Self::Fixed { value_slots, .. } | Self::Observed { value_slots, .. } => value_slots,
        }
    }
    pub(super) fn assignment(self) -> CausalLmSuffixKeyValueAssignment {
        match self {
            Self::Fixed { assignment, .. } | Self::Observed { assignment, .. } => assignment,
        }
    }
    pub(super) fn observed(
        value_slots: [usize; 2],
        assignment: CausalLmSuffixKeyValueAssignment,
    ) -> Self {
        Self::Observed {
            key_source: BoundKeySource::UniqueBoundHeader,
            value_slots,
            assignment,
        }
    }
    pub(super) fn validate(self) -> CausalLmResult<()> {
        let invalid_keys = matches!(self, Self::Fixed { key_offsets: [a,b],.. }
            if a == 0 || b <= a || b > super::super::prompt_history::DeclaredKeyHeader::CAPACITY);
        let [a, b] = self.slots();
        if invalid_keys || a == b || a >= 4 || b >= 4 {
            return Err("expected two increasing cue-relative key offsets in 1..=8 and two distinct value slots in 0..4".into());
        }
        Ok(())
    }
    pub(super) fn witnesses(self) -> [usize; 2] {
        let mut other = (0..4).filter(|i| !self.slots().contains(i));
        [other.next().unwrap(), other.next().unwrap()]
    }

    pub(super) fn locate(
        self,
        view: &NativeCausalLmBoundRoleReadout,
    ) -> CausalLmResult<Option<([usize; 2], [usize; 2])>> {
        match self {
            Self::Observed { .. } => Ok(view.observed_suffix_bound_keys()?.located()),
            Self::Fixed { key_offsets, .. } => {
                let cue = view.layout().0.role_route()?.selector.position;
                if !cue
                    .checked_add(key_offsets[1])
                    .is_some_and(|p| p < view.token_count().saturating_sub(4))
                {
                    return Ok(None);
                }
                let ids = view
                    .declared_keys(key_offsets)
                    .ok_or("missing observed key declarations")?;
                Ok(Some((key_offsets, ids)))
            }
        }
    }

    pub(super) fn address(
        self,
        view: &NativeCausalLmBoundRoleReadout,
        [k0, k1]: [usize; 2],
    ) -> CausalLmResult<f64> {
        let query = view.layout().0.role_route()?.observed_id;
        let mut s = embedding_coordinate(view, query, [k0, k1])?;
        let [left, right] = view.bound_token_ids();
        if self.assignment() == CausalLmSuffixKeyValueAssignment::BoundOrderControl && left > right
        {
            s = -s;
        }
        Ok(s)
    }

    pub(super) fn correction(
        self,
        view: &NativeCausalLmBoundRoleReadout,
        ids: [usize; 4],
        axes: &[Vec<f64>; 4],
        header_before: Option<usize>,
    ) -> CausalLmResult<Vec<(usize, usize, Vec<f64>)>> {
        let [v0, v1] = self.slots();
        let [g0, g1] = self.witnesses();
        if ids[g0] != ids[g1] {
            return Ok(Vec::new());
        }
        // In span mode a generated key-looking ID must never become a declaration.
        let keys = match header_before {
            Some(before) => view.bound_keys_before(before),
            None => self.locate(view)?.map(|(_, ids)| ids),
        };
        let Some([k0, k1]) = keys else {
            return Ok(Vec::new());
        };
        let s = self.address(view, [k0, k1])?;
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
