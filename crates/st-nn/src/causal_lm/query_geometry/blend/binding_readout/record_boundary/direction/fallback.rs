// SPDX-License-Identifier: AGPL-3.0-or-later
//! Missing coverage is not the same as a reference veto.
use super::{CausalLmResult, Direction, Mode, QueryBindingReadout};

const MAGIC: &[u8; 8] = b"STQBRO23";

impl Direction {
    pub(in super::super::super) const MAX_FALLBACK_BYTES: usize = MAGIC.len() + Self::MAX_BYTES;

    fn covers(&self, anchor: usize) -> bool {
        let (pairs, triples) = self.mode.sections(&self.ids);
        pairs
            .as_chunks::<2>()
            .0
            .binary_search_by_key(&anchor, |p| p[0])
            .is_ok()
            || triples
                .as_chunks::<3>()
                .0
                .binary_search_by_key(&anchor, |t| t[0])
                .is_ok()
    }

    pub(super) fn route<'a>(&'a self, anchor: usize, fallback: Option<&'a Self>) -> &'a Self {
        match fallback {
            Some(field) if !self.covers(anchor) => field,
            _ => self,
        }
    }

    pub(in super::super::super) fn check_fallback(&self, field: &Self) -> CausalLmResult<()> {
        if !matches!(
            self.mode,
            Mode::Fused | Mode::Consensus | Mode::Mixed { .. }
        ) {
            return Err("query fallback requires fused references".into());
        }
        let Mode::QueryField { anchors, .. } = field.mode else {
            return Err("query fallback requires a fitted query field".into());
        };
        let (keys, labels) = field.ids.split_at(anchors);
        // Only deployment keys may be shared. In particular a support
        // contrast must not be a primary alias or a primary anchor.
        let mut used = self.ids.to_vec();
        used.sort_unstable();
        if labels.iter().any(|id| used.binary_search(id).is_ok())
            || keys
                .iter()
                .any(|id| used.binary_search(id).is_ok() && !self.covers(*id))
        {
            return Err("query fallback overlaps reference roles".into());
        }
        if keys.iter().all(|&id| self.covers(id)) {
            return Err("query fallback adds no deployment keys".into());
        }
        Ok(())
    }

    pub(in super::super::super) fn encode_fallback(&self, out: &mut Vec<u8>) {
        out.extend_from_slice(MAGIC);
        self.encode(out);
    }

    // One explicit wrapper, then one field and one primary on the same
    // parent. Do not recurse into nested wrappers from untrusted input.
    pub(in super::super::super) fn decode_fallback(
        bytes: &[u8],
    ) -> CausalLmResult<(Option<Self>, &[u8])> {
        let Some(tail) = bytes.strip_prefix(MAGIC) else {
            return Ok((None, bytes));
        };
        let (field, rest) = Self::decode(tail)?;
        if !matches!(
            field.as_ref().map(|d| d.mode),
            Some(Mode::QueryField { .. })
        ) {
            return Err("expected query field after fallback header".into());
        }
        Ok((field, rest))
    }
}

impl QueryBindingReadout {
    pub(super) fn field_direction(&self) -> Option<&Direction> {
        self.query_fallback.as_ref().or(self.direction.as_ref())
    }

    /// The field's own gain if it is the secondary reader. The primary
    /// keeps its original gain, even when the two gains differ.
    pub fn record_query_fallback_gain(&self) -> Option<f32> {
        self.query_fallback.as_ref().map(|d| d.gain)
    }

    /// Use a separately fitted query field only at anchors absent from the
    /// fused reference table. Never override an explicit disagreement or
    /// add two corrections. Both readers must share the exact frozen parent.
    pub fn with_record_query_fallback(&self, field: &Self) -> CausalLmResult<Self> {
        if self.query_fallback.is_some() || field.query_fallback.is_some() {
            return Err("cannot stack query fallbacks".into());
        }
        let primary = self
            .direction
            .as_ref()
            .ok_or("query fallback requires fused references")?;
        let secondary = field
            .direction
            .as_ref()
            .ok_or("query fallback requires a fitted query field")?;
        primary.check_fallback(secondary)?;
        let mut result = self.clone();
        let mut other = field.clone();
        result.direction = None;
        other.direction = None;
        if result.checkpoint()?.1 != other.checkpoint()?.1 {
            return Err("query fallback requires the same frozen parent".into());
        }
        result.direction = Some(primary.clone());
        result.query_fallback = Some(secondary.clone());
        Ok(result)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::causal_lm::QueryFieldRule;

    fn primary() -> Direction {
        Direction {
            ids: vec![1, 2, 4, 5, 6].into(),
            mode: Mode::Mixed { pairs: 1 },
            gain: 1.5,
            field: None,
        }
    }

    fn field(keys: &[usize]) -> Direction {
        Direction {
            ids: [keys, &[10, 11, 12, 13, 14, 15, 16, 17, 18]]
                .concat()
                .into(),
            mode: Mode::QueryField {
                anchors: keys.len(),
                rule: QueryFieldRule::Parallel,
                max_turn: 0.008,
            },
            gain: 0.75,
            field: None,
        }
    }

    #[test]
    fn route_by_presence_not_strength_or_sign() -> CausalLmResult<()> {
        let p = primary();
        let f = field(&[1, 3, 4]);
        p.check_fallback(&f)?;
        for id in [1, 4] {
            assert!(std::ptr::eq(p.route(id, Some(&f)), &p));
        }
        assert_eq!(p.route(3, Some(&f)).gain, 0.75);
        assert_eq!(p.route(3, None).gain, 1.5);
        Ok(())
    }

    #[test]
    fn incompatible_or_redundant_fields_are_rejected() {
        let mut p = primary();
        let f = field(&[1, 3]);
        assert!(p.check_fallback(&p).is_err());
        assert!(p.check_fallback(&field(&[1, 4])).is_err());
        assert!(p.check_fallback(&field(&[2, 3])).is_err());
        assert!(f.check_fallback(&f).is_err());
        p.mode = Mode::Additive;
        p.ids = vec![1, 2].into();
        assert!(p.check_fallback(&f).is_err());
        p.mode = Mode::Fused;
        p.ids = vec![1, 10].into();
        assert!(p.check_fallback(&f).is_err());
    }

    #[test]
    fn wrapper_is_bounded_and_legacy_prefixes_are_untouched() -> CausalLmResult<()> {
        let p = primary();
        let f = field(&[1, 3]);
        let mut payload = vec![];
        f.encode_fallback(&mut payload);
        for n in MAGIC.len()..payload.len() {
            assert!(Direction::decode_fallback(&payload[..n]).is_err());
        }
        let mut old = vec![];
        p.encode(&mut old);
        let (none, rest) = Direction::decode_fallback(&old)?;
        assert!(none.is_none() && rest == old);
        for bad in [&old, &payload] {
            assert!(Direction::decode_fallback(&[MAGIC.as_slice(), bad].concat()).is_err());
        }
        payload.extend(&old);
        let (decoded, tail) = Direction::decode_fallback(&payload)?;
        let decoded = decoded.unwrap();
        assert_eq!(tail, old);
        assert_eq!(
            (decoded.ids, decoded.mode, decoded.gain),
            (f.ids, f.mode, f.gain)
        );
        Ok(())
    }
}
