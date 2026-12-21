// SPDX-License-Identifier: AGPL-3.0-or-later
//! Two views of the same facts, one item prediction in the original order.
use super::{CausalLmResult, CueProjections, CueScope, QueryBindingReadout};

mod fields;
mod route;
use fields::RouteFields;

const MAGIC: &[u8; 8] = b"STQBRO08";
const ROUTE_MAGIC: &[u8; 8] = b"STQBRO10";
const FIELDS_MAGIC: &[u8; 8] = b"STQBRO17";

#[derive(Clone, Debug)]
enum Rule {
    Prefix,
    Site(usize),
    Route(usize, Option<RouteFields>),
}
const SITE_MAGIC: &[u8; 8] = b"STQBRO09";

#[derive(Clone, Debug)]
pub(super) struct CueSwap {
    start: usize,
    span: usize,
    rule: Rule,
}

impl CueSwap {
    pub(super) const MAX_BYTES: usize = FIELDS_MAGIC.len() + 12 + RouteFields::MAX_BYTES;

    fn checked(start: usize, span: usize, rule: Rule, positions: usize) -> CausalLmResult<Self> {
        // Leave at least one slot for the question, including on wasm32.
        if span == 0 || span > positions.saturating_sub(1).saturating_sub(start) / 2 {
            return Err("cue swap needs two nonempty blocks before the question".into());
        }
        match rule {
            Rule::Site(offset) if offset >= span => {
                return Err("cue swap site must lie inside each block".into())
            }
            Rule::Route(index, _) if span < 2 || index >= route::WEIGHTS.len() => {
                return Err("invalid cue route span or weight".into())
            }
            _ => {}
        }
        Ok(Self { start, span, rule })
    }

    fn end(&self) -> usize {
        self.start + 2 * self.span
    }

    pub(super) fn encode(&self, bytes: &mut Vec<u8>) -> CausalLmResult<()> {
        let (magic, value) = match self.rule {
            Rule::Prefix => (MAGIC, None),
            Rule::Site(i) => (SITE_MAGIC, Some(i)),
            Rule::Route(i, None) => (ROUTE_MAGIC, Some(i)),
            Rule::Route(i, Some(_)) => (FIELDS_MAGIC, Some(i)),
        };
        bytes.extend_from_slice(magic);
        bytes.extend_from_slice(&u32::try_from(self.start)?.to_le_bytes());
        bytes.extend_from_slice(&u32::try_from(self.span)?.to_le_bytes());
        if let Some(value) = value {
            bytes.extend_from_slice(&u32::try_from(value)?.to_le_bytes());
        }
        if let Rule::Route(_, Some(fields)) = &self.rule {
            fields.encode(bytes);
        }
        Ok(())
    }

    pub(super) fn decode(bytes: &[u8], positions: usize) -> CausalLmResult<(Option<Self>, &[u8])> {
        let (rest, size) = if let Some(rest) = bytes.strip_prefix(FIELDS_MAGIC) {
            (rest, 12)
        } else if let Some(rest) = bytes.strip_prefix(ROUTE_MAGIC) {
            (rest, 12)
        } else if let Some(rest) = bytes.strip_prefix(SITE_MAGIC) {
            (rest, 12)
        } else if let Some(rest) = bytes.strip_prefix(MAGIC) {
            (rest, 8)
        } else {
            return Ok((None, bytes));
        };
        let (header, mut body) = rest.split_at_checked(size).ok_or("truncated cue swap")?;
        let words = header.as_chunks::<4>().0;
        let start = u32::from_le_bytes(words[0]) as usize;
        let span = u32::from_le_bytes(words[1]) as usize;
        let rule = match words.get(2).map(|w| u32::from_le_bytes(*w) as usize) {
            None => Rule::Prefix,
            Some(i) if bytes.starts_with(ROUTE_MAGIC) => Rule::Route(i, None),
            Some(i) if bytes.starts_with(FIELDS_MAGIC) => {
                let (fields, tail) = RouteFields::decode(body, span)?;
                body = tail;
                Rule::Route(i, Some(fields))
            }
            Some(i) => Rule::Site(i),
        };
        Ok((Some(Self::checked(start, span, rule, positions)?), body))
    }
}

impl QueryBindingReadout {
    /// Average raw strict-prefix matches across both orders of two adjacent,
    /// interchangeable facts of equal length. Fit the cue and mass on this
    /// reader. Never use for a sequence whose order changes its meaning.
    pub fn with_cue_swap(&self, start: usize, span: usize) -> CausalLmResult<Self> {
        self.configure_swap(start, span, Rule::Prefix)
    }

    /// As in [Self::with_cue_swap], but only the same zero-based offset in
    /// each block can witness the cue. Does not mask attention or item routing.
    pub fn with_cue_swap_site(
        &self,
        start: usize,
        span: usize,
        offset: usize,
    ) -> CausalLmResult<Self> {
        self.configure_swap(start, span, Rule::Site(offset))
    }

    fn configure_swap(&self, start: usize, span: usize, rule: Rule) -> CausalLmResult<Self> {
        if self.cue_swap.is_some() || self.has_cue_calibration() || self.item_mass_gain != 0. {
            return Err("configure cue swap once, before cue and mass calibration".into());
        }
        let positions = self.blend.experts[0].model.config.positions;
        let swap = CueSwap::checked(start, span, rule, positions)?;
        let mut reader = self.clone();
        reader.cue_swap = Some(swap);
        Ok(reader)
    }

    /// Zero-based first block start and tokens per block, when enabled.
    pub fn cue_swap(&self) -> Option<[usize; 2]> {
        self.cue_swap.as_ref().map(|s| [s.start, s.span])
    }

    /// Absolute token positions, only for a fixed-site reader.
    pub fn cue_sites(&self) -> Option<[usize; 2]> {
        let swap = self.cue_swap.as_ref()?;
        let Rule::Site(offset) = swap.rule else {
            return None;
        };
        let first = swap.start + offset;
        Some([first, first + swap.span])
    }

    pub(super) fn cue_scope(&self) -> CueScope {
        if let Some(CueSwap {
            start,
            span,
            rule: Rule::Route(..),
        }) = &self.cue_swap
        {
            CueScope::Fields {
                start: *start,
                span: *span,
            }
        } else {
            self.cue_sites().map_or(CueScope::Prefix, CueScope::Sites)
        }
    }

    pub(super) fn check_cue_swap(&self, cue: usize) -> CausalLmResult<()> {
        if self.cue_swap.as_ref().is_some_and(|s| s.end() > cue) {
            return Err("cue swap must lie entirely in the strict prefix".into());
        }
        Ok(())
    }

    pub(super) fn cue_projections(
        &self,
        ids: &[usize],
        shape: [usize; 2],
        cue: usize,
    ) -> CausalLmResult<CueProjections> {
        self.check_cue_swap(cue)?;
        let mut primary = self
            .blend
            .cue_batch(ids, shape, &self.pairs, cue, self.cue_scope())?
            .projections;
        self.pool_cue_swap(ids, shape, cue, &mut primary)?;
        Ok(primary)
    }

    // Only the original order goes through the vocabulary head. The swapped
    // order must re-encode Q, not permute already contextualized coordinates.
    pub(super) fn pool_cue_swap(
        &self,
        ids: &[usize],
        shape: [usize; 2],
        cue: usize,
        primary: &mut CueProjections,
    ) -> CausalLmResult<()> {
        let Some(swap) = &self.cue_swap else {
            return Ok(());
        };
        self.pool_fields(ids, shape, cue, primary, swap)?;
        if let Some(weight) = self.cue_route_weight() {
            let lexical = swap.lexical(self, ids, shape, cue);
            *primary = swap.select(primary, &lexical, weight);
        }
        Ok(())
    }

    fn pool_fields(
        &self,
        ids: &[usize],
        shape: [usize; 2],
        cue: usize,
        primary: &mut CueProjections,
        swap: &CueSwap,
    ) -> CausalLmResult<()> {
        let mut swapped = ids.to_vec();
        for row in swapped.chunks_exact_mut(shape[1]) {
            row[swap.start..swap.end()].rotate_left(swap.span);
        }
        let second = self
            .blend
            .cue_batch(&swapped, shape, &self.pairs, cue, self.cue_scope())?;
        pool(primary, second.projections);
        Ok(())
    }
}

fn pool(primary: &mut CueProjections, other: CueProjections) {
    for ((a, lag), (b, other_lag)) in primary
        .scores
        .iter_mut()
        .zip(&mut primary.lags)
        .zip(other.scores.into_iter().zip(other.lags))
    {
        // No evidence in either view vetoes only the extra lift.
        *lag = (*lag).min(other_lag);
        *a = if *lag == 0 { 0. } else { (*a + b) * 0.5 };
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn explicit_fields_are_bounded_by_count_not_bit_position() {
        let fields = RouteFields::checked(&[0, 68], 69).unwrap();
        let swap = CueSwap::checked(1, 69, Rule::Route(2, Some(fields)), 140).unwrap();
        let mut bytes = vec![];
        swap.encode(&mut bytes).unwrap();
        for end in 8..bytes.len() {
            assert!(CueSwap::decode(&bytes[..end], 140).is_err());
        }
        let (loaded, rest) = CueSwap::decode(&bytes, 140).unwrap();
        assert!(rest.is_empty());
        let mut encoded = vec![];
        loaded.unwrap().encode(&mut encoded).unwrap();
        assert_eq!(bytes, encoded);
        for (at, value) in [
            (16, 7u32),
            (20, 0),
            (20, 1),
            (20, 65),
            (20, u32::MAX),
            (24, 68),
            (28, 69),
        ] {
            let mut bad = bytes.clone();
            bad[at..at + 4].copy_from_slice(&value.to_le_bytes());
            assert!(CueSwap::decode(&bad, 140).is_err());
        }
        assert!(RouteFields::checked(&(0..64).collect::<Vec<_>>(), 64).is_ok());
        assert!(RouteFields::checked(&(0..65).collect::<Vec<_>>(), 65).is_err());
    }

    #[test]
    fn both_views_must_match_and_pooling_is_symmetric() {
        let a = || CueProjections {
            scores: vec![0., 0.6, 0.25],
            lags: vec![0, 3, 5],
        };
        let b = || CueProjections {
            scores: vec![1., 0., 0.75],
            lags: vec![1, 0, 2],
        };
        let mut forward = a();
        let mut reverse = b();
        pool(&mut forward, b());
        pool(&mut reverse, a());
        assert_eq!(forward.scores, [0., 0., 0.5]);
        assert_eq!(forward.lags, [0, 0, 2]);
        assert_eq!(forward.scores, reverse.scores);
        assert_eq!(forward.lags, reverse.lags);
    }
}
