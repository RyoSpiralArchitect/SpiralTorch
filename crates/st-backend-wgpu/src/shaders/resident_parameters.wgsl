SGD_CANDIDATE

struct Params {
    len: u32,
    groups_x: u32,
    count: u32,
    index: u32,
    rate: f32,
    coverage: u32,
    decision: u32,
    padding2: u32,
};
@group(0) @binding(0) var<storage, read> old: array<u32>;
@group(0) @binding(1) var<storage, read> gradients: array<u32>;
@group(0) @binding(2) var<storage, read_write> candidates: array<u32>;
@group(0) @binding(3) var<storage, read_write> output: array<u32>;
@group(0) @binding(4) var<storage, read> old_flags: array<u32>;
@group(0) @binding(5) var<storage, read> gradient_flags: array<u32>;
@group(0) @binding(6) var<storage, read_write> output_flags: array<atomic<u32>>;
@group(0) @binding(7) var<storage, read_write> flags: array<atomic<u32>>;
@group(0) @binding(8) var<uniform> p: Params;

fn candidate_len() -> u32 {
    return arrayLength(&candidates);
}

fn index(wid: vec3<u32>, lane: u32) -> u32 {
    return (wid.y * p.groups_x + wid.x) * 256u + lane;
}

// Complement the witness so two unwritten zero words cannot agree.
var<workgroup> expected: array<u32, UPDATE_GROUP_SIZE>;

@compute @workgroup_size(256)
fn prepare(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    let i = index(wid, lane);
    if (i == 0u) {
        var inherited = 0u;
        for (var j = 0u; j < arrayLength(&old_flags); j++) { inherited |= old_flags[j]; }
        for (var j = 0u; j < arrayLength(&gradient_flags); j++) { inherited |= gradient_flags[j]; }
        record_inherited(inherited);
    }
    if (i < p.len) {
        let candidate = sgd_candidate(bitcast<f32>(old[i]), bitcast<f32>(gradients[i]), p.rate, 4096u);
        expected[lane] = ~bitcast<u32>(candidate.value);
        candidates[i] = bitcast<u32>(candidate.value);
        if (candidate.flags != 0u) { atomicOr(&flags[p.index], candidate.flags); }
    }
    workgroupBarrier();
    storageBarrier();
    let peer = i ^ 1u;
    if (peer < p.len) {
        if (candidates[peer] != ~expected[lane ^ 1u]) {
            atomicOr(&flags[p.index], UPDATE_STORE_MISMATCH);
        }
    }
    if (i < p.len && lane == 0u) { record_phase(UPDATE_PREPARED, i / UPDATE_GROUP_SIZE); }
}

@compute @workgroup_size(256)
fn commit(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    let i = index(wid, lane);
    let accepted = accept_candidate();
    if (i == 0u) { inherit_output_guard(); }
    if (i < p.len) {
        // Copy integer bits so frozen and rejected updates preserve signed zero.
        output[i] = select(old[i], candidates[i], accepted);
    }
    storageBarrier();
    let peer = i ^ 1u;
    if (peer < p.len) {
        if (output[peer] != select(old[peer], candidates[peer], accepted)) {
            invalidate_commit();
        }
    }
    if (i < p.len && lane == 0u) { record_commit(i / UPDATE_GROUP_SIZE); }
}
