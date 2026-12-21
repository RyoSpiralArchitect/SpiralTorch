@group(0) @binding(0) var<storage, read> old: array<u32>;
@group(0) @binding(1) var<storage, read> gradients: array<u32>;
@group(0) @binding(2) var<storage, read> state: array<u32>;
@group(0) @binding(3) var<storage, read_write> candidates: array<u32>;
@group(0) @binding(4) var<storage, read> old_flags: array<u32>;
@group(0) @binding(5) var<storage, read> gradient_flags: array<u32>;
@group(0) @binding(6) var<storage, read_write> flags: array<atomic<u32>>;
@group(0) @binding(7) var<uniform> p: Params;

// Keep the exact rounded words locally; recomputing AdamW in another
// invocation would duplicate the arithmetic and could round differently.
// Complement each witness so two unwritten zero words cannot agree.
struct CandidateWords { value: u32, first: u32, second: u32, steps: u32 };
var<workgroup> expected: array<CandidateWords, UPDATE_GROUP_SIZE>;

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
        let c = adamw_candidate(bitcast<f32>(old[i]), bitcast<f32>(gradients[i]),
            bitcast<f32>(state[i]), bitcast<f32>(state[p.len + i]), state[2u*p.len],
            p.rate, p.decay, p.beta1, p.beta2, p.epsilon);
        expected[lane] = CandidateWords(~bitcast<u32>(c.value), ~bitcast<u32>(c.first),
            ~bitcast<u32>(c.second), ~c.steps);
        candidates[i] = bitcast<u32>(c.value);
        candidates[p.len + i] = bitcast<u32>(c.first);
        candidates[2u*p.len + i] = bitcast<u32>(c.second);
        if (i == 0u) { candidates[3u*p.len] = c.steps; }
        if (c.flags != 0u) { atomicOr(&flags[p.index], c.flags); }
    }
    // The partner for an odd tail is inactive as a writer, not as a reader.
    workgroupBarrier();
    storageBarrier();
    let peer = i ^ 1u;
    if (peer < p.len) {
        let words = expected[lane ^ 1u];
        if (candidates[peer] != ~words.value ||
            candidates[p.len + peer] != ~words.first ||
            candidates[2u*p.len + peer] != ~words.second) {
            atomicOr(&flags[p.index], UPDATE_STORE_MISMATCH);
        }
        if (peer == 0u) {
            if (candidates[3u*p.len] != ~words.steps) {
                atomicOr(&flags[p.index], UPDATE_STORE_MISMATCH);
            }
        }
    }
    if (i < p.len && lane == 0u) { record_phase(UPDATE_PREPARED, i / UPDATE_GROUP_SIZE); }
}
