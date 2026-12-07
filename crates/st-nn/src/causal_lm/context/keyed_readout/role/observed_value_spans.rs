//! Map two delimited source values onto chronological readout taps at a causal decision.
use super::super::prompt_history::{BoundRolePromptHistory, DeclaredKeyHeader};
use super::*;

#[derive(Clone, Copy, Eq, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(in super::super) struct ValueSpans {
    pub(in super::super) start: usize,
    pub(in super::super) delimiter: usize,
    pub(in super::super) max_tokens: usize,
    pub(in super::super) follow: bool,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub(in super::super) prefix_keys: bool,
}

impl ValueSpans {
    pub(in super::super) fn valid(self, vocab: usize) -> bool {
        self.start != self.delimiter
            && self.start < vocab
            && self.delimiter < vocab
            && (1..=BoundRolePromptHistory::MAX_VALUE_TOKENS).contains(&self.max_tokens)
    }

    /// `recent` is exactly the physical post-cue sequence, including only the
    /// actually generated prefix. No target, answer length or candidate mask is supplied.
    pub(in super::super) fn column(
        self,
        recent: &[usize],
        completed: usize,
    ) -> Option<([usize; 4], usize)> {
        self.column_from(recent, completed, 0)
    }

    pub(in super::super) fn column_from(
        self,
        recent: &[usize],
        completed: usize,
        skip: usize,
    ) -> Option<([usize; 4], usize)> {
        if completed > self.max_tokens || (!self.follow && completed != 0) {
            return None;
        }
        let (source, emitted) = recent.split_at(recent.len().checked_sub(completed)?);
        let (before, [left, right]) = self.source_values(source)?;
        let left = left.get(skip..).filter(|v| !v.is_empty())?;
        let right = right.get(skip..).filter(|v| !v.is_empty())?;
        let next = |v: &[usize]| {
            v.starts_with(emitted)
                .then(|| v.get(completed).copied().unwrap_or(self.delimiter))
        };
        let (l, r) = (next(left), next(right));
        // A contradicted alternative cannot reappear after a generated fork.
        Some(([l.or(r)?, self.delimiter, r.or(l)?, self.delimiter], before))
    }

    pub(in super::super) fn source_values(
        self,
        source: &[usize],
    ) -> Option<(usize, [&[usize]; 2])> {
        let before = source.iter().position(|&x| x == self.start)?;
        if before > DeclaredKeyHeader::CAPACITY {
            return None;
        }
        let values = source[before + 1..].strip_suffix(&[self.delimiter])?;
        let cut = values.iter().position(|&id| id == self.delimiter)?;
        let (left, right) = (&values[..cut], &values[cut + 1..]);
        if [left, right].iter().any(|v| {
            v.is_empty()
                || v.len() > self.max_tokens
                || v.contains(&self.start)
                || v.contains(&self.delimiter)
        }) {
            return None;
        }
        Some((before, [left, right]))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    const P: ValueSpans = ValueSpans {
        start: 90,
        delimiter: 91,
        max_tokens: 3,
        follow: true,
        prefix_keys: false,
    };
    #[test]
    fn projected_fields_follow_only_the_emitted_tail_of_a_complete_value() {
        let raw = [8, 7, 90, 12, 21, 22, 91, 13, 23, 91];
        let at = |seen: &[usize]| P.column_from(&[&raw[..], seen].concat(), seen.len(), 1);
        assert_eq!(P.column(&raw, 0), Some(([12, 91, 13, 91], 2)));
        assert_eq!(at(&[]), Some(([21, 91, 23, 91], 2)));
        assert_eq!(at(&[21]), Some(([22, 91, 22, 91], 2)));
        assert_eq!(at(&[21, 22]), Some(([91; 4], 2)));
        assert_eq!(at(&[23]), Some(([91; 4], 2)));
        assert!(at(&[12]).is_none() && at(&[23, 22]).is_none());
        assert!(P.column_from(&raw, 0, 2).is_none());
    }
    #[test]
    fn diverging_or_ended_values_are_not_reintroduced_by_a_generated_fork() {
        let src = [8, 7, 90, 11, 21, 91, 11, 21, 31, 91];
        let at = |emitted: &[usize]| P.column(&[src.as_slice(), emitted].concat(), emitted.len());
        assert_eq!(at(&[]), Some(([11, 91, 11, 91], 2)));
        assert_eq!(at(&[11]), Some(([21, 91, 21, 91], 2)));
        assert_eq!(at(&[11, 21]), Some(([91, 91, 31, 91], 2)));
        assert_eq!(at(&[11, 21, 31]), Some(([91; 4], 2)));
        assert_eq!(at(&[11, 21, 91]), None);
        assert_eq!(at(&[11, 99]), None);
        assert!(ValueSpans { follow: false, ..P }
            .column(&[src.as_slice(), &[11]].concat(), 1)
            .is_none());
        assert_eq!(
            P.column(&[90, 6, 7, 91, 6, 8, 91, 6, 8], 2),
            Some(([91; 4], 0))
        );
    }
    #[test]
    fn ambiguous_empty_oversized_or_unterminated_values_and_counterfeit_history_abstain() {
        for ids in [
            &[1, 2, 91, 3, 91][..],
            &[90, 91, 3, 91],
            &[90, 2, 91, 91],
            &[90, 2, 91, 3],
            &[90, 2, 91, 3, 91, 4, 91],
            &[90, 2, 90, 3, 91, 4, 91],
            &[90, 2, 2, 2, 2, 91, 3, 91],
            &[1, 1, 1, 1, 1, 1, 1, 1, 1, 90, 2, 91, 3, 91],
        ] {
            assert!(P.column(ids, 0).is_none());
        }
        assert!(P.column(&[], 1).is_none());
        assert!(!ValueSpans {
            delimiter: P.start,
            ..P
        }
        .valid(100));
        assert!(!ValueSpans { max_tokens: 9, ..P }.valid(100));
        assert!(!P.valid(91));
    }
    #[test]
    fn maximum_column_fits_the_bounded_history_and_forks_do_not_alias() {
        let policy = ValueSpans { max_tokens: 8, ..P };
        let mut src = vec![8; 8];
        src.push(90);
        src.extend([3; 8]);
        src.push(91);
        src.extend([4; 8]);
        src.push(91);
        let h = BoundRolePromptHistory::new(&[55; 80]).with_suffix(&src);
        let left = h.with_suffix(&[3; 8]);
        let right = h.with_suffix(&[4; 8]);
        for branch in [left, right] {
            assert_eq!(
                policy.column(branch.recent(35).unwrap(), 8),
                Some(([91; 4], 8))
            );
            assert!(branch.recent(36).is_none());
        }
        assert_eq!(
            policy.column(h.recent(27).unwrap(), 0),
            Some(([3, 91, 4, 91], 8))
        );
    }
}
