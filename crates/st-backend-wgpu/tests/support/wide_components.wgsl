// Compare the raw intermediate words, including signed zero and the exponent.
@group(0) @binding(0) var<storage, read> input: array<u32>;
@group(0) @binding(1) var<storage, read_write> output: array<u32>;

fn store_wide(base: u32, x: Wide) {
    output[base] = bitcast<u32>(x.hi);
    output[base + 1u] = bitcast<u32>(x.lo);
    output[base + 2u] = bitcast<u32>(x.exponent);
    output[base + 3u] = bitcast<u32>(x.tail);
}

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= arrayLength(&input) / 6u) { return; }
    let p = id.x * 6u;
    let q = id.x * 16u;
    let a = bitcast<f32>(input[p]);
    let b = bitcast<f32>(input[p + 1u]);
    let c = bitcast<f32>(input[p + 2u]);
    let d = bitcast<f32>(input[p + 3u]);
    let x = bitcast<f32>(input[p + 4u]);
    let exponent = bitcast<i32>(input[p + 5u]);
    let s = two_sum(a, b);
    let value = vec4<f32>(a, b, c, d);
    let v = expansion_add(value, x);
    output[q] = bitcast<u32>(s.x);
    output[q + 1u] = bitcast<u32>(s.y);
    store_wide(q + 2u, wide_normalize(a, b, c, exponent));
    output[q + 6u] = bitcast<u32>(v.x);
    output[q + 7u] = bitcast<u32>(v.y);
    output[q + 8u] = bitcast<u32>(v.z);
    output[q + 9u] = bitcast<u32>(v.w);
    store_wide(q + 10u, wide_from_expansion(value, exponent));
    output[q + 14u] = id.x + 1u;
    output[q + 15u] = input[p + 4u] ^ 0x5a5a5a5au;
}
