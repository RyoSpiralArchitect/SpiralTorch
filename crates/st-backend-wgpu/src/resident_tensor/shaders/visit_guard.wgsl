// These kernels own exact-sized outputs, with a one-word minimum. Never
// retire witnesses against a truncated length, even in a partial last group.
fn visit_extent(len: u32, groups: u32, words: u32) -> bool {
    return max(1u, len) == words && groups == 1u + (words - 1u) / 256u;
}

// Match pending_words. A single group covers every live lane (lane zero
// for an empty tensor); otherwise each logical group has one witness.
fn finish_visit(group: u32, lane: u32, groups: u32, len: u32) {
    if (group >= groups) { return; }
    var visit = group;
    if (groups == 1u) {
        if (lane >= max(1u, len)) { return; }
        // Empty and singleton buffers both occupy one physical word.
        visit = select(lane, 1u, len == 0u);
    } else if (lane != 0u) {
        return;
    }
    retire_visit(visit);
}

fn retire_visit(visit: u32) {
    let counted = arrayLength(&flags) > 1u;
    if (!counted && visit >= 31u) {
        // A malformed dispatch must never clear the direct error bit.
        atomicOr(&flags[0], INVALID_TENSOR_FLAG);
        return;
    }
    let slot = select(0u, 1u, counted) + visit / 32u;
    let bit = 1u << (visit % 32u);
    let previous = atomicAnd(&flags[slot], ~bit);
    if ((previous & bit) == 0u) {
        atomicOr(&flags[0], INVALID_TENSOR_FLAG);
    } else if (counted && previous == bit) {
        // Only the last distinct visit can retire this mask. At most one
        // decrement per mask, so no borrow can clear the sticky error bit.
        atomicSub(&flags[0], 1u);
    }
}
