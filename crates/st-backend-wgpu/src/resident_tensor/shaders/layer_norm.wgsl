ROUNDED_ADD
WIDE_ARITHMETIC

struct Params {
    rows: u32, cols: u32, groups_x: u32, requested: u32,
    epsilon: f32, scale: f32, beta_offset: u32, flag_slot: u32,
};

@group(0) @binding(0) var<storage, read> input: array<f32>;
@group(0) @binding(1) var<storage, read> gamma: array<f32>;
@group(0) @binding(2) var<storage, read> beta: array<f32>;
@group(0) @binding(3) var<storage, read_write> centered_values: array<Wide>;
@group(0) @binding(4) var<storage, read_write> row_stats: array<LayerNormRow>;
@group(0) @binding(5) var<storage, read_write> output: array<f32>;
@group(0) @binding(6) var<storage, read_write> flags: array<atomic<u32>>;
@group(0) @binding(7) var<uniform> params: Params;

var<workgroup> sums: array<Wide, 256>;
var<workgroup> row_mean: Wide;
var<workgroup> row_inverse: Wide;

fn checked(value: f32) -> f32 {
    if ((bitcast<u32>(value) & 0x7f800000u) == 0x7f800000u) {
        atomicOr(&flags[params.flag_slot], 1u);
        return 0.0;
    }
    return value;
}

fn reduce(lane: u32, lanes: u32) {
    workgroupBarrier();
    for (var stride = lanes >> 1u; stride > 0u; stride >>= 1u) {
        if (lane < stride) { sums[lane] = wide_add(sums[lane], sums[lane + stride]); }
        workgroupBarrier();
    }
}

fn compute_row(group: vec3<u32>, lane: u32, emit_value: bool, lanes: u32) {
    let row = group.y * params.groups_x + group.x;
    if (row >= params.rows) { return; }
    let base = row * params.cols;
    let origin = parts(input[base]);
    var sum = parts(0.0);
    for (var col = lane; col < params.cols; col += lanes) {
        sum = wide_add(sum, wide_sub(parts(input[base + col]), origin));
    }
    sums[lane] = sum;
    reduce(lane, lanes);
    if (lane == 0u) { row_mean = wide_div(sums[0], parts(f32(params.cols))); }
    workgroupBarrier();
    sum = parts(0.0);
    for (var col = lane; col < params.cols; col += lanes) {
        let centered = wide_sub(wide_sub(parts(input[base + col]), origin), row_mean);
        sum = wide_add(sum, wide_mul(centered, centered));
        centered_values[base + col] = centered;
    }
    // All lanes consumed the first reduction before reusing its scratch.
    workgroupBarrier();
    sums[lane] = sum;
    reduce(lane, lanes);
    if (lane == 0u) {
        let square_sum = wide_add(sums[0], wide_mul(parts(params.epsilon), parts(f32(params.cols))));
        let denominator = wide_sqrt(wide_div(square_sum, parts(f32(params.cols))));
        if (denominator.hi == 0.0) { atomicOr(&flags[params.flag_slot], 1u); }
        row_inverse = wide_div(parts(1.0), denominator);
    }
    workgroupBarrier();
    if (emit_value) {
        storageBarrier();
        for (var col = lane; col < params.cols; col += lanes) {
            let centered = centered_values[base + col];
            // Forward retains the existing f32 affine contract. Backward
            // consumes the unrounded, extended-range centered tape instead.
            // Decode the rounded f32 bits again: a subnormal normalized value
            // can have a normal affine product, but hardware multiplication
            // may flush that operand to zero.
            let normed = wide_mul(centered, row_inverse);
            let product = wide_float(wide_mul(parts(wide_float(normed)), parts(gamma[col])));
            output[base + col] = checked(rounded_add(product, beta[col]));
        }
    }
    // Publish only after all lanes have finished the centered tape and, when
    // requested, the affine stores. Keep variance separate for cancellation in dx.
    storageBarrier();
    if (lane == 0u) {
        row_stats[row] = LayerNormRow(row_inverse, sums[0]);
    }
}

// A valid inverse has a nonzero Wide significand even if its f32 conversion
// would underflow. Zero affine output, on the other hand, can be legitimate.
@compute @workgroup_size(256)
fn check_rows(@builtin(global_invocation_id) id: vec3<u32>,
              @builtin(num_workgroups) groups: vec3<u32>) {
    for (var row = id.x; row < params.rows; row += 256u * groups.x) {
        if (row_stats[row].inverse_std.hi == 0.0) {
            atomicOr(&flags[params.flag_slot], 1u);
            return;
        }
    }
}

@compute @workgroup_size(256)
fn forward(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    compute_row(group, lane, true, 256u);
}

@compute @workgroup_size(256)
fn statistics(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    compute_row(group, lane, false, 256u);
}

// Narrow rows keep the Wide math and reduction order while avoiding 224 idle lanes.
@compute @workgroup_size(32)
fn forward_narrow(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    compute_row(group, lane, true, 32u);
}

@compute @workgroup_size(32)
fn statistics_narrow(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    compute_row(group, lane, false, 32u);
}
