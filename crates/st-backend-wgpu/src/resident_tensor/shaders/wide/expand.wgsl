fn expansion_add(accumulator: vec4<f32>, value: f32) -> vec4<f32> {
    if (value == 0.0) { return accumulator; }
    if (all(accumulator == vec4<f32>(0.0))) { return vec4<f32>(value, 0.0, 0.0, 0.0); }
    let a = two_sum(accumulator.x, value);
    let b = two_sum(accumulator.y, a.y);
    let c = two_sum(accumulator.z, b.y);
    return vec4<f32>(a.x, b.x, c.x, rounded_add(accumulator.w, c.y));
}

fn wide_from_expansion(value: vec4<f32>, exponent: i32) -> Wide {
    if (value.z == 0.0 && value.w == 0.0) {
        return wide_normalize(value.x, value.y, 0.0, exponent);
    }
    let low = two_sum(value.z, value.w);
    let middle = two_sum(value.y, low.x);
    let high = two_sum(value.x, middle.x);
    let rest = two_sum(high.y, rounded_add(middle.y, low.y));
    return wide_normalize(high.x, rest.x, rest.y, exponent);
}
