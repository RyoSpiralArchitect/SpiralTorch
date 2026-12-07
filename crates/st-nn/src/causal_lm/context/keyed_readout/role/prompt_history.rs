//! Seal the actual token sequence without retaining an extra prompt or changing a fork.
use sha2::{Digest, Sha256};

#[derive(Clone)]
pub(super) struct BoundRolePromptHistory {
    ids: Sha256,
    segments: Sha256,
    last: Option<usize>,
    repeated: bool,
}

impl BoundRolePromptHistory {
    pub(super) fn new(ids: &[usize]) -> Self {
        let mut history = Self {
            ids: Sha256::new(),
            segments: Sha256::new(),
            last: None,
            repeated: false,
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
        h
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
