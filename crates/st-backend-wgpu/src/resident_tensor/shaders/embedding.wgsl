struct Params {
    cols: u32, tokens: u32, rows: u32, len: u32,
    groups_x: u32, groups: u32, input_offset: u32, flag_words: u32,
};
// Transport f32 bits, including signed zero and subnormals, without arithmetic.
@group(0) @binding(0) var<storage, read> input: array<u32>;
// IDs, then V+1 CSR offsets, then token positions in stable input order.
@group(0) @binding(1) var<storage, read> indices: array<u32>;
@group(0) @binding(2) var<storage, read_write> output: array<u32>;
@group(0) @binding(3) var<storage, read> input_flags: array<u32>;
@group(0) @binding(4) var<storage, read_write> flags: array<atomic<u32>>;
@group(0) @binding(5) var<uniform> params: Params;
// The immutable row check on a wide gather, or the prediction on pullback.
@group(0) @binding(6) var<storage, read> inherited_flags: array<u32>;

ROUNDED_ADD

fn inherit(index: u32) {
    if (index != 0u) { return; }
    var failed = 0u;
    for (var flag = 0u; flag < params.flag_words; flag++) { failed |= input_flags[flag]; }
    if (failed != 0u) { atomicOr(&flags[0], INVALID_TENSOR_FLAG); }
}

VISIT_GUARD

// Check the reverse plan once per token, not per channel. Strict order by
// (row, token) makes these in-range positions a permutation, even for ties.
fn matches_plan(slot: u32) -> bool {
    let positions = params.tokens + params.rows + 1u;
    let token = indices[positions + slot];
    if (token >= params.tokens) { return false; }
    let row = indices[token];
    if (row >= params.rows) { return false; }
    let start = indices[params.tokens + row];
    let end = indices[params.tokens + row + 1u];
    if (start > slot || slot >= end || end > params.tokens) { return false; }
    if (slot == 0u) { return true; }
    let prev = indices[positions + slot - 1u];
    if (prev >= params.tokens) { return false; }
    let prev_row = indices[prev];
    if (prev_row == row) { return prev < token && start < slot; }
    if (prev_row >= row) { return false; }
    return start == slot && indices[params.tokens + prev_row + 1u] == slot;
}

fn lookup(i: u32) -> u32 {
    let row = indices[i / params.cols];
    if (row >= params.rows) {
        atomicOr(&flags[0], INVALID_TENSOR_FLAG);
        return 0u;
    }
    return input[params.input_offset + row * params.cols + i % params.cols];
}

fn check_row(row: u32) {
    let first = indices[params.tokens + row];
    let last = indices[params.tokens + row + 1u];
    if (first > last || last > params.tokens ||
        (row == 0u && first != 0u) ||
        (row + 1u == params.rows && last != params.tokens)) {
        atomicOr(&flags[0], INVALID_TENSOR_FLAG);
    }
}

@compute @workgroup_size(256)
fn validate_boundaries(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    let group = wid.y * params.groups_x + wid.x;
    if (group >= params.groups || params.len == 0u ||
        params.groups != 1u + (params.len - 1u) / 256u ||
        params.tokens * 2u + params.rows + 1u != arrayLength(&indices)) { return; }
    // Ordinarily one comparison per lane; stride only on a capped grid.
    for (var row = group * 256u + lane; row < params.rows; row += params.groups * 256u) {
        check_row(row);
    }
    finish_visit(group, lane, params.groups, params.len);
}

@compute @workgroup_size(256)
fn gather(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    let group = wid.y * params.groups_x + wid.x;
    let live = group < params.groups && visit_extent(params.len, params.groups, arrayLength(&output));
    let i = group * 256u + lane;
    if (live) {
        inherit(i);
        if (params.rows <= 256u) {
            if (i < params.rows) { check_row(i); }
        } else if (i == 0u && inherited_flags[0] != 0u) {
            atomicOr(&flags[0], INVALID_TENSOR_FLAG);
        }
    }
    if (live && i < params.len) {
        output[i] = lookup(i);
        // Keep this a separate branch: Naga 0.20 can lower an RHS call
        // in a logical expression before testing the slot bound.
        if (i < params.tokens) {
            if (!matches_plan(i)) {
                atomicOr(&flags[0], INVALID_TENSOR_FLAG);
            }
        }
    }
    // Keep padding and odd tails at the barrier: the final live word can
    // have an inactive writer as its reader. Coverage alone cannot check it.
    storageBarrier();
    let peer = i ^ 1u;
    if (live && peer < params.len) {
        let stored = output[peer];
        if (stored != lookup(peer) || (stored & 0x7f800000u) == 0x7f800000u) {
            atomicOr(&flags[0], INVALID_TENSOR_FLAG);
        }
    }
    if (live) { finish_visit(group, lane, params.groups, params.len); }
}

fn pullback_at(i: u32) -> u32 {
    let row = i / params.cols;
    let col = i % params.cols;
    let start = indices[params.tokens + row];
    let end = indices[params.tokens + row + 1u];
    // The pullback may already be queued when a bad plan is detected.
    if (start > end || end > params.tokens) {
        atomicOr(&flags[0], INVALID_TENSOR_FLAG);
        return 0u;
    }
    var bits = 0u;
    for (var slot = start; slot < end; slot++) {
        let token = indices[params.tokens + params.rows + 1u + slot];
        if (token >= params.tokens) {
            atomicOr(&flags[0], INVALID_TENSOR_FLAG);
            return 0u;
        }
        if (col == 0u) {
            if (indices[token] != row) {
                atomicOr(&flags[0], INVALID_TENSOR_FLAG);
                return 0u;
            }
        }
        bits = rounded_add_bits(bits, input[params.input_offset + token * params.cols + col]);
        if ((bits & 0x7f800000u) == 0x7f800000u) {
            atomicOr(&flags[0], INVALID_TENSOR_FLAG);
            bits = 0u;
        }
    }
    return bits;
}

// Complement the exact token-order sum: two unwritten (zero-initialized)
// words must not compare equal, even for an empty row or a cancellation.
var<workgroup> expected_gradient: array<u32, 256>;

@compute @workgroup_size(256)
fn pullback(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    let group = wid.y * params.groups_x + wid.x;
    let live = group < params.groups && visit_extent(params.len, params.groups, arrayLength(&output));
    let i = group * 256u + lane;
    if (live) { inherit(i); }
    if (live && i == 0u) {
        var failed = 0u;
        for (var j = 0u; j < arrayLength(&inherited_flags); j++) { failed |= inherited_flags[j]; }
        if (failed != 0u) { atomicOr(&flags[0], INVALID_TENSOR_FLAG); }
    }
    if (live && i < params.len) {
        let bits = pullback_at(i);
        expected_gradient[lane] = ~bits;
        output[i] = bits;
    }
    // Inactive tail lanes still check their live neighbors.
    workgroupBarrier();
    storageBarrier();
    let peer = i ^ 1u;
    if (live && peer < params.len) {
        if (output[peer] != ~expected_gradient[lane ^ 1u]) {
            atomicOr(&flags[0], INVALID_TENSOR_FLAG);
        }
    }
    if (live) { finish_visit(group, lane, params.groups, params.len); }
}
