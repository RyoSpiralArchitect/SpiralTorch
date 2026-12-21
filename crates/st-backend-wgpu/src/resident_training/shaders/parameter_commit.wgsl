fn accept_candidate() -> bool {
    // No decision leaves a zero word. Only a complete, error-free reduction
    // carries exactly the prepared bit.
    return atomicLoad(&flags[p.decision]) == p.count &&
        atomicLoad(&flags[p.decision + 1u]) == UPDATE_PREPARED && p.rate != 0.0;
}

// A missing decision is not a numerical rejection. Normalize inherited
// guards to the high bit; the low bits count pending tensors, not errors.
fn inherit_output_guard() {
    var inherited = 0u;
    for (var j = 0u; j < arrayLength(&old_flags); j++) { inherited |= old_flags[j]; }
    let vote = atomicLoad(&flags[p.decision + 1u]);
    if (inherited != 0u || atomicLoad(&flags[p.decision]) != p.count ||
        (vote & (UPDATE_PREPARED | UPDATE_COMMITTED | UPDATE_EXCESS | UPDATE_STORE_MISMATCH)) != UPDATE_PREPARED) {
        atomicOr(&output_flags[0], INVALID_TENSOR_FLAG);
    }
}

fn record_commit(group: u32) {
    let result = record_phase(UPDATE_COMMITTED, group);
    if (result == UPDATE_COMMITTED) {
        atomicSub(&output_flags[0], 1u);
    } else if (result == UPDATE_EXCESS) {
        atomicOr(&output_flags[0], INVALID_TENSOR_FLAG);
    }
}

fn invalidate_commit() {
    atomicOr(&flags[p.index], UPDATE_STORE_MISMATCH);
    atomicOr(&output_flags[0], INVALID_TENSOR_FLAG);
}
