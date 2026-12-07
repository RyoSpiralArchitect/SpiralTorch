use super::{
    CausalLmBoundRoleContinuationPlan, CausalLmBoundRoleReleasePlan, CausalLmResult, NativeCausalLm,
};
use serde::Serialize;

/// Shape-only contract for one bound prefix, one suffix and a teacher-forced answer.
/// Counts persistent f32-sized words, not bytes, transient workspace or process memory.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize)]
pub struct CausalLmBoundRoleContinuationBudget {
    /// Smallest max_cache_values for the prefix and every branch needed by this answer.
    pub required_cache_values: usize,
    /// Runtime guard: all snapshots charged at the size of the longest one.
    pub retained_snapshot_upper_values: usize,
    pub snapshot_limit_values: usize,
    /// The final target is scored but never appended to the snapshot.
    pub last_snapshot_tokens: usize,
    pub decisions: usize,
}

impl CausalLmBoundRoleContinuationBudget {
    pub(super) fn last_offset(decisions: usize) -> CausalLmResult<usize> {
        if !(1..=CausalLmBoundRoleContinuationPlan::MAX_STEPS).contains(&decisions) {
            return Err("invalid continuation snapshot count".into());
        }
        Ok(decisions - 1)
    }

    pub(super) fn snapshot_words(
        model: &NativeCausalLm,
        start: usize,
        extra_tokens: usize,
        kv_limit: usize,
        axes: usize,
    ) -> CausalLmResult<(usize, usize)> {
        let end = start
            .checked_add(extra_tokens)
            .ok_or("role release prefix length overflow")?;
        if extra_tokens != 0 {
            model.cached_query_count(end, 1, kv_limit)?;
        }
        let words = model
            .context_cache_values(end, kv_limit)?
            .checked_add(model.config.width)
            .and_then(|n| n.checked_add(axes))
            .and_then(|n| n.checked_add(1))
            .ok_or("bound role snapshot size overflow")?;
        Ok((end, words))
    }

    pub(super) fn retained_upper(words: usize, decisions: usize) -> CausalLmResult<usize> {
        words
            .checked_mul(decisions)
            .filter(|&n| n <= CausalLmBoundRoleReleasePlan::MAX_SNAPSHOT_VALUES)
            .ok_or_else(|| "bound role continuation exceeds retained prefix budget".into())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn retained_budget_rejects_excess_without_changing_the_branch_limit() {
        let half = CausalLmBoundRoleReleasePlan::MAX_SNAPSHOT_VALUES / 2;
        assert_eq!(
            CausalLmBoundRoleContinuationBudget::retained_upper(half, 2).unwrap(),
            2 * half
        );
        assert!(CausalLmBoundRoleContinuationBudget::retained_upper(half + 1, 2).is_err());
        assert!(CausalLmBoundRoleContinuationBudget::retained_upper(usize::MAX, 2).is_err());
    }
}
