// Only the first word summarizes CE work. The rest of the visits buffer
// contains the local work masks, not independent upstream guards.
@group(0) @binding(0) var<storage, read> visits: u32;
@group(0) @binding(1) var<storage, read> logits_guard: u32;
@group(0) @binding(2) var<storage, read> labels_guard: u32;
@group(0) @binding(3) var<storage, read_write> evidence: array<u32, 3>;
@group(0) @binding(4) var<storage, read_write> published: u32;

@compute @workgroup_size(1)
fn publish() {
    let a = visits;
    let b = logits_guard;
    let c = labels_guard;
    evidence[0] = a;
    evidence[1] = b;
    evidence[2] = c;
    published = select(0u, INVALID_TENSOR_FLAG, (a | b | c) != 0u);
}
