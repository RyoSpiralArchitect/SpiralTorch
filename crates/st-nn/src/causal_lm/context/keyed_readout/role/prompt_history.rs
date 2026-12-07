//! Seal the actual token sequence without retaining an extra prompt or changing a fork.
use sha2::{Digest, Sha256};

/// Bounded token-ID metadata, not extra KV rows. The cue itself is already
/// sealed in the route. Appending to a fork never overwrites its early keys.
#[derive(Clone, Copy, Default)]
pub(super) struct DeclaredKeyHeader {
    ids: [usize; Self::CAPACITY],
    len: usize,
}
impl DeclaredKeyHeader {
    pub(super) const CAPACITY: usize = 8;
    pub(super) fn observed(&self) -> &[usize] {
        &self.ids[..self.len]
    }
    pub(super) fn appended(mut self, suffix: &[usize]) -> Self {
        let n = suffix.len().min(Self::CAPACITY - self.len);
        self.ids[self.len..self.len + n].copy_from_slice(&suffix[..n]);
        self.len += n;
        self
    }
    pub(super) fn get(self, offsets: [usize; 2]) -> Option<[usize; 2]> {
        let at = |k: usize| self.ids[..self.len].get(k.checked_sub(1)?).copied();
        Some([at(offsets[0])?, at(offsets[1])?])
    }
}

#[cfg(test)]
mod declared_key_tests {
    use super::*;
    #[test]
    fn a_fork_only_captures_keys_once_and_never_reads_unseen_offsets() {
        let seed = DeclaredKeyHeader::default().appended(&[10, 11]);
        assert_eq!(seed.get([1, 3]), None);
        let a = seed.appended(&[12, 13, 14, 15, 16, 17, 18]).appended(&[55]);
        let b = seed.appended(&[33]);
        assert_eq!(a.get([1, 8]), Some([10, 17]));
        assert_eq!(b.get([2, 3]), Some([11, 33]));
        assert_eq!(a.get([0, 1]), None);
        assert_eq!(a.get([1, 9]), None);
        assert_eq!(seed.get([1, 3]), None);
    }
}

#[derive(Clone)]
pub(super) struct BoundRolePromptHistory {
    ids: Sha256,
    segments: Sha256,
    last: Option<usize>,
    repeated: bool,
    recent: [usize; Self::RECENT],
}

#[cfg(test)]
mod field_history_tests {
    use super::*;

    #[test]
    fn marker_must_be_contiguous_and_wholly_inside_the_last_32_physical_ids() {
        let history = BoundRolePromptHistory::new(&[8; 5])
            .with_suffix(&[2, 3])
            .with_suffix(&[7; 30]);
        assert!(history.has_field_marker(37, &[2, 3]));
        assert!(!history.has_field_marker(37, &[8, 2]));
        assert!(!history.with_suffix(&[5]).has_field_marker(38, &[2, 3]));
        assert!(!BoundRolePromptHistory::new(&[1, 2]).has_field_marker(2, &[0, 1]));
    }
}

impl BoundRolePromptHistory {
    pub(super) const MAX_VALUE_TOKENS: usize = 8;
    // Header + marker + two values and their delimiters + emitted prefix.
    const RECENT: usize = DeclaredKeyHeader::CAPACITY + 3 + 3 * Self::MAX_VALUE_TOKENS;
    pub(super) fn new(ids: &[usize]) -> Self {
        let mut history = Self {
            ids: Sha256::new(),
            segments: Sha256::new(),
            last: None,
            repeated: false,
            recent: [0; Self::RECENT],
        };
        history
            .ids
            .update(b"spiraltorch.bound_role.prompt_ids.u64le.v1\0");
        history
            .segments
            .update(b"spiraltorch.bound_role.cache_segments.u64le.v1\0");
        history.with_suffix(ids)
    }

    pub(super) fn with_suffix(&self, ids: &[usize]) -> Self {
        let mut h = self.clone();
        h.segments.update((ids.len() as u64).to_le_bytes());
        for &id in ids {
            h.ids.update((id as u64).to_le_bytes());
        }
        if let Some((&last, prior)) = ids.split_last() {
            h.repeated = prior.last().copied().or(self.last) == Some(last);
            h.last = Some(last);
        }
        let n = ids.len().min(Self::RECENT);
        h.recent.copy_within(n.., 0);
        h.recent[Self::RECENT - n..].copy_from_slice(&ids[ids.len() - n..]);
        h
    }

    pub(super) fn tail(&self) -> [usize; 4] {
        self.recent[Self::RECENT - 4..].try_into().unwrap()
    }

    pub(super) fn recent(&self, count: usize) -> Option<&[usize]> {
        Some(&self.recent[Self::RECENT.checked_sub(count)?..])
    }

    pub(super) fn has_field_marker(&self, steps: usize, marker: &[usize]) -> bool {
        const { assert!(BoundRolePromptHistory::RECENT >= 32) };
        !marker.is_empty()
            && self
                .recent(steps.min(32))
                .is_some_and(|ids| ids.windows(marker.len()).any(|win| win == marker))
    }

    pub(super) fn seal_suffix_positions(&mut self, start: usize, positions: &[usize]) {
        if positions.iter().copied().eq(start..start + positions.len()) {
            return;
        }
        // This sentinel cannot be an admitted physical segment length. Ordinary
        // coordinates keep their old identity, even when explicitly supplied.
        self.segments.update(u64::MAX.to_le_bytes());
        self.segments.update(b"suffix_position_ids.u64le.v1\0");
        self.segments.update((positions.len() as u64).to_le_bytes());
        for &p in positions {
            self.segments.update((p as u64).to_le_bytes());
        }
    }

    pub(super) fn terminal_repeat(&self) -> bool {
        self.repeated
    }

    pub(super) fn matches(&self, ids: &[usize]) -> bool {
        self.ids.clone().finalize() == Self::new(ids).ids.finalize()
    }

    pub(super) fn preparation_digests(&self) -> ([u8; 32], [u8; 32]) {
        (
            self.ids.clone().finalize().into(),
            self.segments.clone().finalize().into(),
        )
    }
}
