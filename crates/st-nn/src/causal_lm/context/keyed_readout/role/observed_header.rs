//! Locate the two observed prefix keys without storing the prompt or guessing a declaration.
use super::prompt_history::DeclaredKeyHeader;
use serde::Serialize;

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize)]
#[serde(tag = "status", rename_all = "snake_case")]
pub enum CausalLmSuffixBoundKeys {
    Unique {
        inspected: usize,
        offsets: [usize; 2],
        ids: [usize; 2],
    },
    Missing {
        inspected: usize,
    },
    Ambiguous {
        inspected: usize,
    },
    IdenticalBoundIds {
        inspected: usize,
    },
}

impl CausalLmSuffixBoundKeys {
    pub fn located(self) -> Option<([usize; 2], [usize; 2])> {
        match self {
            Self::Unique { offsets, ids, .. } => Some((offsets, ids)),
            _ => None,
        }
    }

    /// A replay may retain only the first eight IDs. Never use any of the four
    /// terminal value/witness slots to infer missing declarations.
    pub(super) fn resolve(header: &[usize], post_cue_len: usize, bound: [usize; 2]) -> Self {
        Self::resolve_before(header, post_cue_len.saturating_sub(4), bound)
    }

    pub(super) fn resolve_before(header: &[usize], before: usize, bound: [usize; 2]) -> Self {
        let inspected = header.len().min(DeclaredKeyHeader::CAPACITY).min(before);
        if bound[0] == bound[1] {
            return Self::IdenticalBoundIds { inspected };
        }
        let mut offsets = [0; 2];
        for (i, &id) in header[..inspected].iter().enumerate() {
            if let Some(k) = bound.iter().position(|&b| b == id) {
                if offsets[k] != 0 {
                    return Self::Ambiguous { inspected };
                }
                offsets[k] = i + 1;
            }
        }
        if offsets.contains(&0) {
            return Self::Missing { inspected };
        }
        let mut ids = bound;
        if offsets[0] > offsets[1] {
            offsets.swap(0, 1);
            ids.swap(0, 1);
        }
        Self::Unique {
            inspected,
            offsets,
            ids,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::CausalLmSuffixBoundKeys as K;
    #[test]
    fn only_unique_pre_tail_prefix_keys_in_the_bounded_header_count() {
        let read = |header: &[usize], len| K::resolve(header, len, [11, 22]);
        assert_eq!(
            read(&[9, 22, 0, 11, 22, 0, 11, 0], 8).located(),
            Some(([2, 4], [22, 11]))
        );
        assert_eq!(read(&[9, 22, 0, 11], 7), K::Missing { inspected: 3 });
        assert_eq!(read(&[11, 22, 11], 7), K::Ambiguous { inspected: 3 });
        assert_eq!(read(&[11, 22], 3), K::Missing { inspected: 0 });
        assert_eq!(
            K::resolve(&[11, 11], 6, [11, 11]),
            K::IdenticalBoundIds { inspected: 2 }
        );
        assert_eq!(
            read(&[11, 0, 0, 0, 0, 0, 0, 0, 22], 13),
            K::Missing { inspected: 8 }
        );
        assert_eq!(
            read(&[11, 0, 0, 0, 0, 0, 0, 22, 11], 13).located(),
            Some(([1, 8], [11, 22]))
        );
    }
}
