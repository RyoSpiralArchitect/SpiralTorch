fn record_inherited(inherited: u32) {
    if (inherited != 0u) { atomicOr(&flags[p.index], INVALID_TENSOR_FLAG); }
}

@compute @workgroup_size(1)
fn decide() {
    var all = 0u;
    for (var i = 0u; i < p.count; i++) {
        let status = atomicLoad(&flags[i]);
        if ((status & (UPDATE_PREPARED | UPDATE_EXCESS)) != UPDATE_PREPARED) { return; }
        // Prepare leaves its group witnesses for commit to consume.
        all |= status & ~UPDATE_INLINE_MASK;
    }
    atomicStore(&flags[p.count], p.count);
    atomicStore(&flags[p.count + 1u], all);
}
