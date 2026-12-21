// One workgroup owns one logical row. Ignore padding in each entry point.
// A pass boundary orders the writes; the leader only records row coverage.
fn finish_row(stage: u32, row: u32, lane: u32) {
    if (lane == 0u) {
        // Only the K/V pass can have a different length, and it is last.
        // The host bounds query rows by the storage binding's f32 capacity.
        let query_words = (params.contexts * params.queries + 31u) >> 5u;
        let slot = 1u + stage * query_words + (row >> 5u);
        let bit = 1u << (row & 31u);
        let previous = atomicAnd(&flags[slot], ~bit);
        if ((previous & bit) == 0u) {
            atomicOr(&flags[0], 1u);
        }
    }
}
