// A distinct pass: the sum and the producer's visit receipt are now read-only.
@group(0) @binding(0) var<storage, read> a: array<f32>;
@group(0) @binding(1) var<storage, read> b: array<f32>;
@group(0) @binding(2) var<storage, read> stored: array<f32>;
@group(0) @binding(3) var<storage, read> params: array<u32>;
@group(0) @binding(4) var<storage, read> producer: array<u32>;
@group(0) @binding(5) var<storage, read_write> flags: array<atomic<u32>>;

ELEMENTWISE_INDICES
VISIT_GUARD

@compute @workgroup_size(256)
fn verify_residual(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    let group = wid.y * params[3] + wid.x;
    if (!visit_extent(params[0], params[4], arrayLength(&stored))) {
        // Keep a malformed extent distinct from a pass with no visible visits.
        if (group == 0u && lane == 0u) { atomicOr(&flags[0], INVALID_TENSOR_FLAG); }
        return;
    }
    if (group >= params[4]) { return; }
    // Keep a different lane for the cross-check, even for an odd tail.
    let peer = lane ^ 1u;
    let i = group * 256u + peer;
    if (i == 0u && producer[0] != 0u) {
        atomicOr(&flags[0], INVALID_TENSOR_FLAG);
    }
    if (i < params[0]) {
        let at = residual_indices(i);
        let value = stored[i];
        if ((bitcast<u32>(value) & 0x7f800000u) == 0x7f800000u || value != a[at.x] + b[at.y]) {
            atomicOr(&flags[0], INVALID_TENSOR_FLAG);
        }
    }
    finish_residual_visit(i, params[0]);
}
