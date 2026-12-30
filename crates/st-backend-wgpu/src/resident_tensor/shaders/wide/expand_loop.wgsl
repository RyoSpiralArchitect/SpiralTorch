fn expansion_add(accumulator: vec4<f32>, value: f32) -> vec4<f32> {
    if (value == 0.0) { return accumulator; }
    if (all(accumulator == vec4<f32>(0.0))) { return vec4<f32>(value, 0.0, 0.0, 0.0); }
    var carry = value;
    var head = vec3<f32>(0.0);
    for (var k = 0u; k < 3u; k += 1u) {
        let merged = two_sum(accumulator[k], carry);
        head[k] = merged.x;
        carry = merged.y;
    }
    return vec4<f32>(head, rounded_add(accumulator.w, carry));
}

fn wide_from_expansion(value: vec4<f32>, exponent: i32) -> Wide {
    var reduced = vec3<f32>(value.x, value.y, 0.0);
    if (value.z != 0.0 || value.w != 0.0) {
        let low = two_sum(value.z, value.w);
        let middle = two_sum(value.y, low.x);
        let high = two_sum(value.x, middle.x);
        let rest = two_sum(high.y, rounded_add(middle.y, low.y));
        reduced = vec3<f32>(high.x, rest.x, rest.y);
    }
    return wide_normalize(reduced.x, reduced.y, reduced.z, exponent);
}
