// Exact storage spans: no layout upload or runtime-sized array in either pass.
const N: u32 = PACKED_WORDS;
@group(0) @binding(0) var<storage, read> a: array<f32, N>;
@group(0) @binding(1) var<storage, read> b: array<f32, N>;
@group(0) @binding(2) var<storage, read_write> out: array<f32, N>;
@group(0) @binding(3) var<storage, read> stored: array<f32, N>;
// Left input validity in the writer; the writer's completed mask in the verifier.
@group(0) @binding(4) var<storage, read> upstream: u32;
@group(0) @binding(5) var<storage, read> right: u32;
@group(0) @binding(6) var<storage, read_write> flags: atomic<u32>;

fn invalid(value: f32) -> bool {
    return (bitcast<u32>(value) & 0x7f800000u) == 0x7f800000u;
}

fn retire(i: u32) {
    let bit = 1u << i;
    if ((atomicAnd(&flags, ~bit) & bit) == 0u) {
        atomicOr(&flags, INVALID_TENSOR_FLAG);
    }
}

@compute @workgroup_size(32)
fn write_sum(@builtin(local_invocation_index) i: u32) {
    if (i >= N) { return; }
    if (i == 0u && (upstream | right) != 0u) { atomicOr(&flags, INVALID_TENSOR_FLAG); }
    let x = a[i];
    let y = b[i];
    let value = x + y;
    if (invalid(x) || invalid(y) || invalid(value)) { atomicOr(&flags, INVALID_TENSOR_FLAG); }
    out[i] = value;
    retire(i);
}

@compute @workgroup_size(32)
fn check_sum(@builtin(local_invocation_index) lane: u32) {
    let i = lane ^ 1u;
    if (i >= N) { return; }
    if (i == 0u && upstream != 0u) { atomicOr(&flags, INVALID_TENSOR_FLAG); }
    let value = stored[i];
    if (invalid(value) || value != a[i] + b[i]) { atomicOr(&flags, INVALID_TENSOR_FLAG); }
    retire(i);
}
