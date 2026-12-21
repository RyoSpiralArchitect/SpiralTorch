// Layout metadata and operation ids are supplied by the Rust semantic core.
@group(0) @binding(0) var<storage, read> a: array<f32>;
@group(0) @binding(1) var<storage, read> b: array<f32>;
@group(0) @binding(2) var<storage, read_write> out: array<f32>;
@group(0) @binding(3) var<storage, read> params: array<u32>;
@group(0) @binding(4) var<storage, read> a_flags: array<u32>;
@group(0) @binding(5) var<storage, read> b_flags: array<u32>;
@group(0) @binding(6) var<storage, read_write> flags: array<atomic<u32>>;

CHECKED_ELEMENTWISE

fn operand_indices(i: u32) -> vec2<u32> {
    let rank = params[1];
    var logical = i;
    var ai = params[5];
    var bi = params[6];
    for (var axis = rank; axis > 0u; axis--) {
        let d = axis - 1u;
        let coordinate = logical % params[9u + d];
        logical /= params[9u + d];
        ai += coordinate * params[9u + rank + d];
        bi += coordinate * params[9u + 2u * rank + d];
    }
    return vec2<u32>(ai, bi);
}

fn inherit_flags() {
    var inherited = 0u;
    for (var j = 0u; j < params[7]; j++) { inherited |= a_flags[j]; }
    for (var j = 0u; j < params[8]; j++) { inherited |= b_flags[j]; }
    if (inherited != 0u) { atomicOr(&flags[0], INVALID_TENSOR_FLAG); }
}

VISIT_GUARD

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    let group = wid.y * params[3] + wid.x;
    if (group >= params[4] || !visit_extent(params[0], params[4], arrayLength(&out))) { return; }
    let i = group * 256u + lane;
    if (i == 0u) { inherit_flags(); }
    if (i < params[0]) {
        let at = operand_indices(i);
        out[i] = checked_apply(params[2], a[at.x], b[at.y]);
    }
    finish_visit(group, lane, params[4], params[0]);
}

fn residual_indices(i: u32) -> vec2<u32> {
    if (params[2] == 1u) { return vec2<u32>(params[5] + i, params[6] + i); }
    return operand_indices(i);
}

@compute @workgroup_size(256)
fn residual_add(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    let group = wid.y * params[3] + wid.x;
    let live = group < params[4] && visit_extent(params[0], params[4], arrayLength(&out));
    let i = group * 256u + lane;
    if (live && i == 0u) { inherit_flags(); }
    if (live && i < params[0]) {
        let at = residual_indices(i);
        out[i] = checked_apply(OP_ADD, a[at.x], b[at.y]);
    }
    // Every lane participates, even in a padded group. A tail with one
    // live word relies on its inactive neighbor to check the actual store.
    storageBarrier();
    let peer = i ^ 1u;
    if (live && peer < params[0]) {
        let at = residual_indices(peer);
        let stored = out[peer];
        check(stored);
        if (stored != a[at.x] + b[at.y]) {
            atomicOr(&flags[0], INVALID_TENSOR_FLAG);
        }
    }
    if (live) { finish_visit(group, lane, params[4], params[0]); }
}
