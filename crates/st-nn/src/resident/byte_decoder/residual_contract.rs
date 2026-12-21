/// Limit for all seven raw value/guard pairs together, not peak host memory.
pub const BYTE_DECODER_RESIDUAL_EDGE_MAX_BYTES: usize = 1024 * 1024;

pub(super) const SITES: [&str; 7] = [
    "block_input",
    "projected_attention",
    "first_add_output",
    "feed_bound_input",
    "feed_output",
    "second_add_output",
    "successor_bound_input",
];

pub(crate) fn residual_edge_bytes(shape: &[usize], limit: usize) -> Result<usize, &'static str> {
    if shape.len() != 3 || shape.contains(&0) {
        return Err("residual diagnostic requires nonempty batch, time and width");
    }
    if !(1..=BYTE_DECODER_RESIDUAL_EDGE_MAX_BYTES).contains(&limit) {
        return Err("residual diagnostic byte limit must be in 1..=1 MiB");
    }
    shape
        .iter()
        .try_fold(1usize, |n, d| n.checked_mul(*d))
        .and_then(|n| n.checked_add(1))
        .and_then(|n| n.checked_mul(SITES.len() * 4))
        .filter(|bytes| *bytes <= limit)
        .ok_or("residual diagnostic value/guard spans exceed byte limit")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn counts_raw_values_and_independent_guard_words() {
        assert_eq!(residual_edge_bytes(&[1, 4, 4], 476), Ok(476));
        assert!(residual_edge_bytes(&[1, 4, 4], 475).is_err());
        assert_eq!(
            SITES
                .iter()
                .copied()
                .collect::<std::collections::BTreeSet<_>>()
                .len(),
            7
        );
    }

    #[test]
    fn rejects_bad_shapes_overflow_and_unbounded_budgets() {
        for shape in [&[][..], &[2, 3], &[1, 0, 2], &[usize::MAX, 2, 4]] {
            assert!(residual_edge_bytes(shape, 1024).is_err());
        }
        for limit in [0, BYTE_DECODER_RESIDUAL_EDGE_MAX_BYTES + 1, usize::MAX] {
            assert!(residual_edge_bytes(&[1, 1, 1], limit).is_err());
        }
    }
}
