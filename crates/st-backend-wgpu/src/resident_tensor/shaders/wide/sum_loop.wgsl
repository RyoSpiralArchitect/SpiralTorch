fn two_sum(a: f32, b: f32) -> vec2<f32> {
    let ma = bitcast<u32>(a) & 0x7fffffffu;
    let mb = bitcast<u32>(b) & 0x7fffffffu;
    if (ma == 0u) { return vec2<f32>(b, 0.0); }
    if (mb == 0u) { return vec2<f32>(a, 0.0); }
    // Ordered FastTwoSum is error-free for our finite significands and uses
    // three integer-rounded additions instead of six. Sorting is essential.
    let large = select(b, a, ma >= mb);
    let small = select(a, b, ma >= mb);
    // The dependency chain is unchanged: s=a+b, v=s-a, e=b-v.
    var lhs = large;
    var rhs = small;
    var sum = 0.0;
    var last = 0.0;
    for (var stage = 0u; stage < 3u; stage += 1u) {
        last = rounded_add(lhs, rhs);
        if (stage == 0u) {
            sum = last;
            lhs = last;
            rhs = -large;
        } else if (stage == 1u) {
            lhs = small;
            rhs = -last;
        }
    }
    return vec2<f32>(sum, last);
}

fn wide_normalize(hi: f32, lo: f32, tail: f32, exponent: i32) -> Wide {
    if (lo == 0.0 && tail == 0.0) {
        var leading = parts(hi);
        leading.exponent += exponent;
        return leading;
    }
    var low = vec2<f32>(lo, 0.0);
    if (tail != 0.0) { low = two_sum(lo, tail); }
    let high = two_sum(hi, low.x);
    if (tail == 0.0) {
        let leading = parts(high.x);
        if (leading.hi == 0.0) { return leading; }
        return Wide(leading.hi, align(high.y, -leading.exponent), exponent + leading.exponent, 0.0);
    }
    let rest = two_sum(high.y, low.y);
    let carry = two_sum(high.x, rest.x);
    let trailing = two_sum(carry.y, rest.y);
    let leading = parts(carry.x);
    if (leading.hi == 0.0) { return leading; }
    return Wide(leading.hi, align(trailing.x, -leading.exponent),
                exponent + leading.exponent, align(trailing.y, -leading.exponent));
}
