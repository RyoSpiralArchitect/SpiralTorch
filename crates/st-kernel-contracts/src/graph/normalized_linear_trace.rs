//! Staging layout of an explicitly observed LayerNorm -> Linear(GELU) VJP.
pub const MAX_BYTES: usize = 1024 * 1024;
pub const BEFORE: [&str; 8] = [
    "feed_bound_input",
    "normalized_input",
    "norm_gain",
    "norm_bias",
    "up_weight",
    "up_bias",
    "preactivation",
    "forward_guards",
];
pub const AFTER: [&str; 6] = [
    "incoming_cotangent",
    "affine_delta",
    "weight_gradient",
    "bias_gradient",
    "backward_guards",
    "graph_vjp_guard",
];

#[derive(Clone, Debug)]
pub struct TraceLayout {
    pub input: [usize; 3],
    pub hidden: usize,
    pub stages: usize,
    pub before: [usize; 8],
    pub after: [usize; 6],
    pub bytes: usize,
}

impl TraceLayout {
    /// Reserve both phases before submitting any copy. Sizes count raw u32 words,
    /// including all stage guards, not the serialized JSON or host memory.
    pub fn new(input: [usize; 3], hidden: usize, stages: usize, limit: usize) -> Option<Self> {
        let [batch, time, width] = input;
        if input.contains(&0) || hidden == 0 || stages < 3 || !(1..=MAX_BYTES).contains(&limit) {
            return None;
        }
        let rows = batch.checked_mul(time)?;
        let x = rows.checked_mul(width)?;
        let y = rows.checked_mul(hidden)?;
        let matrix = width.checked_mul(hidden)?;
        let guards = stages.checked_add(4)?;
        let before = [x, x, width, width, matrix, hidden, y, guards];
        let after = [y, y, matrix, hidden, guards, 1];
        let bytes = before
            .iter()
            .chain(&after)
            .try_fold(0usize, |n, &len| n.checked_add(len))?
            .checked_mul(4)?;
        (bytes <= limit).then_some(Self {
            input,
            hidden,
            stages,
            before,
            after,
            bytes,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn both_phases_and_all_guards_fit_exactly() {
        let l = TraceLayout::new([1, 4, 4], 8, 3, 924).unwrap();
        assert_eq!(l.before, [16, 16, 4, 4, 32, 8, 32, 7]);
        assert_eq!(l.after, [32, 32, 32, 8, 7, 1]);
        assert_eq!(l.bytes, 924);
        assert!(TraceLayout::new([1, 4, 4], 8, 3, 923).is_none());
        assert_eq!(TraceLayout::new([1, 4, 4], 8, 4, 932).unwrap().bytes, 932);
    }

    #[test]
    fn rejects_empty_or_overflowing_spans_and_excess_budget() {
        for (shape, hidden, stages, limit) in [
            ([1, 0, 4], 8, 3, MAX_BYTES),
            ([1, 4, 4], 0, 3, MAX_BYTES),
            ([1, 4, 4], 8, 2, MAX_BYTES),
            ([usize::MAX, 4, 4], 8, 3, MAX_BYTES),
            ([1, 1, 2], usize::MAX, 3, MAX_BYTES),
            ([1, 1, 1], 1, usize::MAX, MAX_BYTES),
            ([1, 1, 1], 1, 3, 0),
            ([1, 1, 1], 1, 3, MAX_BYTES + 1),
        ] {
            assert!(TraceLayout::new(shape, hidden, stages, limit).is_none());
        }
    }
}
