fn product_parts(a: f32, b: f32, exponent: i32, base_exp: i32) -> vec2<f32> {
    if (a == 0.0 || b == 0.0) { return vec2<f32>(0.0); }
    let pa = parts(a);
    let pb = parts(b);
    let product = significand_product(pa.hi, pb.hi);
    let shift = pa.exponent + pb.exponent + exponent - base_exp;
    return vec2<f32>(align(product.x, shift), align(product.y, shift));
}

fn wide_difference_of_products(a: Wide, b: Wide, c: Wide, d: Wide) -> Wide {
    let ab = wide_mul(a, b);
    let cd = wide_mul(c, d);
    let difference = wide_sub(ab, cd);
    if (ab.hi == 0.0 || cd.hi == 0.0) { return difference; }
    let base_exp = max(a.exponent + b.exponent, c.exponent + d.exponent);
    // Three-component products retain about 72 significand bits. Recompute the
    // difference before rounding when cancellation would consume >44 bits.
    if (difference.hi != 0.0 && difference.exponent >= base_exp - 44) { return difference; }
    var expansion = vec4<f32>(0.0);
    let av = vec3<f32>(a.hi, a.lo, a.tail);
    let bv = vec3<f32>(b.hi, b.lo, b.tail);
    let cv = vec3<f32>(c.hi, c.lo, c.tail);
    let dv = vec3<f32>(d.hi, d.lo, d.tail);
    for (var i = 0u; i < 3u; i += 1u) {
        for (var j = 0u; j < 3u; j += 1u) {
            let p = product_parts(av[i], bv[j], a.exponent + b.exponent, base_exp);
            let q = product_parts(cv[i], dv[j], c.exponent + d.exponent, base_exp);
            expansion = expansion_add(expansion, p.x);
            expansion = expansion_add(expansion, -q.x);
            expansion = expansion_add(expansion, p.y);
            expansion = expansion_add(expansion, -q.y);
        }
    }
    return wide_from_expansion(expansion, base_exp);
}

fn wide_sqrt(a: Wide) -> Wide {
    if (a.hi == 0.0) { return a; }
    let odd = (a.exponent & 1) != 0;
    var root = parts(sqrt(a.hi * select(1.0, 2.0, odd)));
    root.exponent += a.exponent >> 1;
    for (var refinement = 0u; refinement < 2u; refinement += 1u) {
        var twice = root;
        twice.exponent += 1;
        root = wide_add(root, wide_div(wide_sub(a, wide_mul(root, root)), twice));
    }
    return root;
}

fn wide_float(a: Wide) -> f32 {
    let bits = bitcast<u32>(a.hi);
    if ((bits & 0x7fffffffu) == 0u) { return 0.0; }
    let sign = bits & 0x80000000u;
    let fraction = bits & 0x7fffffu;
    // Bound before adding the f32 exponent bias. A normalized significand
    // outside this range cannot reach a finite nonzero f32 by its low terms.
    if (a.exponent > 129) { return bitcast<f32>(sign | 0x7f800000u); }
    if (a.exponent < -149) { return bitcast<f32>(sign); }
    let encoded = 126 + a.exponent;
    if (encoded == 255 && fraction != 0u) { return bitcast<f32>(sign | 0x7f800000u); }
    let correction = two_sum(a.lo, a.tail);
    let correction_bits = bitcast<u32>(correction.x);
    let magnitude = correction_bits & 0x7fffffffu;
    let grows = (correction_bits & 0x80000000u) == sign;
    if (encoded > 0) {
        var result = sign | (u32(encoded) << 23u) | fraction;
        if (magnitude == 0u || (encoded == 255 && grows)) { return bitcast<f32>(result); }
        // One adjacent-f32 step suffices for normalized Wide components. Below
        // a power of two the gap is halved, except at the subnormal boundary.
        let half = select(0x33000000u, 0x32800000u, !grows && fraction == 0u && encoded > 1);
        let tail = bitcast<u32>(correction.y);
        let tail_zero = (tail & 0x7fffffffu) == 0u;
        let past_half = magnitude > half || (magnitude == half &&
            ((!tail_zero && ((tail ^ correction_bits) & 0x80000000u) == 0u) ||
             (tail_zero && (result & 1u) != 0u)));
        if (past_half) {
            if (grows) { result += 1u; } else { result -= 1u; }
        }
        return bitcast<f32>(result);
    }
    let distance = 1 - encoded;
    let significand = fraction | 0x800000u;
    var rounded = significand >> u32(distance);
    let remainder = significand & ((1u << u32(distance)) - 1u);
    let half = 1u << u32(distance - 1);
    // Inspect the retained sign bits: multiplying a subnormal tail by +/-1
    // can flush the very term that must break this midpoint tie on the GPU.
    if (remainder > half || (remainder == half &&
        ((magnitude != 0u && grows) || (magnitude == 0u && (rounded & 1u) != 0u)))) {
        rounded += 1u;
    }
    return bitcast<f32>(sign | rounded);
}
