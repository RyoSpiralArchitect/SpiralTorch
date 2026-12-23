ROUNDED_ADD
WIDE_ARITHMETIC
ATTENTION_EXPONENTIAL

struct View {
    strides: vec4<u32>,
    offset: u32,
    padding0: u32,
    padding1: u32,
    padding2: u32,
};
struct Params {
    contexts: u32,
    queries: u32,
    keys: u32,
    head_dim: u32,
    scale: f32,
    flags: u32,
    query_offset: u32,
    groups_x: u32,
    heads: u32,
    padding0: u32,
    padding1: u32,
    padding2: u32,
    query: View,
    key: View,
    value: View,
    z_bias: View,
    pair_bias: View,
};
override KEY_TILE: u32 = 1u;
override MERGED_HEADS: u32 = 0u;

@group(0) @binding(0) var<storage, read> queries: array<f32>;
@group(0) @binding(1) var<storage, read> keys: array<f32>;
@group(0) @binding(2) var<storage, read> values: array<f32>;
@group(0) @binding(3) var<storage, read> z_bias: array<f32>;
@group(0) @binding(4) var<storage, read> pair_bias: array<f32>;
@group(0) @binding(5) var<storage, read_write> output: array<f32>;
@group(0) @binding(6) var<storage, read_write> flags: array<atomic<u32>>;
@group(0) @binding(7) var<uniform> params: Params;

var<workgroup> shared_q: array<f32, 256>;
var<workgroup> partials: array<f32, 64>;
var<workgroup> running_max: f32;
var<workgroup> running_sum: WideSum;
var<workgroup> weight: array<Wide, 8>;

fn checked(x: f32) -> f32 {
    if ((bitcast<u32>(x) & 0x7f800000u) == 0x7f800000u) {
        atomicOr(&flags[0], 0x80000000u);
        return 0.0;
    }
    return x;
}

ATTENTION_COVERAGE
@compute @workgroup_size(64)
fn forward(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    let row = group.y * params.groups_x + group.x;
    if (row >= params.contexts * params.queries) { return; }
    var batch: u32;
    var head: u32;
    var query: u32;
    // Dispatch rows in physical output order for each specialization.
    if (MERGED_HEADS != 0u) {
        let batch_query = row / params.heads;
        head = row % params.heads;
        batch = batch_query / params.queries;
        query = batch_query % params.queries;
    } else {
        let context = row / params.queries;
        query = row % params.queries;
        batch = context / params.heads;
        head = context % params.heads;
    }
    let query_base = params.query.offset + batch * params.query.strides.x + head * params.query.strides.y + query * params.query.strides.z;
    let key_base = params.key.offset + batch * params.key.strides.x + head * params.key.strides.y;
    let value_base = params.value.offset + batch * params.value.strides.x + head * params.value.strides.y;
    let z_base = params.z_bias.offset + batch * params.z_bias.strides.x + head * params.z_bias.strides.y;
    let pair_base = params.pair_bias.offset + batch * params.pair_bias.strides.x + head * params.pair_bias.strides.y + query * params.pair_bias.strides.z;
    let d = params.head_dim;
    for (var i = lane; i < d; i += 64u) {
        shared_q[i] = queries[query_base + i * params.query.strides.w];
    }
    // Each lane owns at most four dimensions; no cross-lane value reduction.
    var accum: array<WideSum, 4>;
    for (var i = 0u; i < 4u; i += 1u) { accum[i] = wide_sum_zero(); }
    if (lane == 0u) {
        running_max = bitcast<f32>(0xff7fffffu);
        running_sum = wide_sum_zero();
    }
    workgroupBarrier();
    var visible = params.keys;
    if ((params.flags & 4u) != 0u) { visible = params.query_offset + query + 1u; }
    // Specialized to one 64-lane or eight 8-lane dot products.
    // Both passes retain the selected QK dot tree. VJP uses this same final
    // maximum and exponential rather than an online-rescaled approximation.
    let dot_lanes = 64u / KEY_TILE;
    let key_slot = lane / dot_lanes;
    let dot_lane = lane % dot_lanes;
    for (var phase = 0u; phase < 2u; phase += 1u) {
      for (var first = 0u; first < visible; first += KEY_TILE) {
        let k = first + key_slot;
        var dot = 0.0;
        if (k < visible) {
            let key_row = key_base + k * params.key.strides.z;
            for (var i = dot_lane; i < d; i += dot_lanes) {
                dot = checked(dot + checked(shared_q[i] * keys[key_row + i * params.key.strides.w]));
            }
        }
        partials[lane] = dot;
        workgroupBarrier();
        for (var stride = dot_lanes / 2u; stride > 0u; stride >>= 1u) {
            if (dot_lane < stride) { partials[lane] = checked(partials[lane] + partials[lane + stride]); }
            workgroupBarrier();
        }
        if (lane == 0u) {
            for (var slot = 0u; slot < min(KEY_TILE, visible - first); slot += 1u) {
                let key_index = first + slot;
                var score = checked(partials[slot * dot_lanes] * params.scale);
                if ((params.flags & 1u) != 0u) { score = checked(score + z_bias[z_base + key_index * params.z_bias.strides.w]); }
                if ((params.flags & 2u) != 0u) { score = checked(score + pair_bias[pair_base + key_index * params.pair_bias.strides.w]); }
                if (phase == 0u) { running_max = max(running_max, score); }
                else {
                    weight[slot] = score_weight(score, running_max);
                    running_sum = wide_sum_add(running_sum, weight[slot]);
                }
            }
        }
        workgroupBarrier();
        if (phase != 0u) {
          for (var i = lane; i < d; i += 64u) {
            for (var slot = 0u; slot < min(KEY_TILE, visible - first); slot += 1u) {
                let value_row = value_base + (first + slot) * params.value.strides.z;
                accum[i / 64u] = wide_sum_add(accum[i / 64u], wide_mul(parts(values[value_row + i * params.value.strides.w]), weight[slot]));
            }
          }
        }
        workgroupBarrier();
      }
    }
    for (var i = lane; i < d; i += 64u) {
        output[row * d + i] = checked(wide_float(wide_div(wide_sum_value(accum[i / 64u]), wide_sum_value(running_sum))));
    }
    finish_row(0u, row, lane);
}
