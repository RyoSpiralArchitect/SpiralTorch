// One leader per logical workgroup. Pass boundaries, not the atomics, order
// candidate writes, the decision and the commit. This does not verify stores.
// Return the completed phase once, zero while pending, or an excess error.
fn record_phase(phase: u32, group: u32) -> u32 {
    // Don't certify a truncated uniform using its own shorter group count.
    // Unlike the input views, the candidate allocation is exact.
    if (p.len != candidate_len()) {
        atomicOr(&flags[p.index], UPDATE_EXCESS);
        return UPDATE_EXCESS;
    }
    if (p.len > UPDATE_GROUP_SIZE) {
        let groups = (p.len - 1u) / UPDATE_GROUP_SIZE + 1u;
        let in_status = groups <= UPDATE_INLINE_GROUPS;
        let wide = groups > 32u;
        let start = select(p.coverage, p.index, in_status);
        let slot = start + select(0u, 1u, wide) + group / 32u;
        let shift = select(0u, UPDATE_INLINE_SHIFT, in_status);
        let bit = 1u << (shift + group % 32u);
        var previous_bits = 0u;
        if (phase == UPDATE_PREPARED) {
            previous_bits = atomicOr(&flags[slot], bit);
        } else {
            previous_bits = atomicAnd(&flags[slot], ~bit);
        }
        if (((previous_bits & bit) != 0u) == (phase == UPDATE_PREPARED)) {
            atomicOr(&flags[p.index], UPDATE_EXCESS);
            return UPDATE_EXCESS;
        }
        if (wide) {
            // Keep the prepare count across the decision; commits continue from it.
            let expected_visits = select(groups, 2u * groups, phase == UPDATE_COMMITTED);
            let visits = atomicAdd(&flags[p.coverage], 1u) + 1u;
            if (visits < expected_visits) { return 0u; }
            if (visits > expected_visits) {
                atomicOr(&flags[p.index], UPDATE_EXCESS);
                return UPDATE_EXCESS;
            }
        } else {
            // Only the last distinct visit can finish the phase, even when
            // numerical flags are concurrently recorded in the same word.
            let mask = (0xffffffffu >> (32u - groups)) << shift;
            let expected = select(bit, mask ^ bit, phase == UPDATE_PREPARED);
            if ((previous_bits & mask) != expected) { return 0u; }
        }
    }
    let previous = atomicOr(&flags[p.index], phase);
    if ((previous & phase) != 0u) {
        atomicOr(&flags[p.index], UPDATE_EXCESS);
        return UPDATE_EXCESS;
    }
    return phase;
}
