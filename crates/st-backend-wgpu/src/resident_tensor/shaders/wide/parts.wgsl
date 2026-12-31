// Private three-component significand with an extended binary exponent. This is
// not IEEE f64: it preserves cancellation and exponent range for LayerNorm,
// without requiring optional shader-f64 or flushing subnormal input bits.
struct Wide {
    hi: f32,
    lo: f32,
    exponent: i32,
    tail: f32,
};

struct LayerNormRow {
    inverse_std: Wide,
    square_sum: Wide,
};

fn parts(value: f32) -> Wide {
    let bits = bitcast<u32>(value);
    let magnitude = bits & 0x7fffffffu;
    if (magnitude == 0u) { return Wide(0.0, 0.0, 0, 0.0); }
    let encoded = magnitude >> 23u;
    let fraction = magnitude & 0x7fffffu;
    let sign = select(1.0, -1.0, (bits >> 31u) != 0u);
    if (encoded == 0u) {
        let shift = 32u - countLeadingZeros(fraction);
        return Wide(sign * ldexp(f32(fraction), -i32(shift)), 0.0, i32(shift) - 149, 0.0);
    }
    return Wide(sign * bitcast<f32>(0x3f000000u | fraction), 0.0, i32(encoded) - 126, 0.0);
}
