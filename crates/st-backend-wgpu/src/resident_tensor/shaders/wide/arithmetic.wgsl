fn align(value: f32, exponent: i32) -> f32 {
    if (exponent < -120) { return 0.0; }
    return ldexp(value, exponent);
}

fn wide_add(a: Wide, b: Wide) -> Wide {
    if (a.hi == 0.0) { return b; }
    if (b.hi == 0.0) { return a; }
    let exponent = max(a.exponent, b.exponent);
    let av = vec3<f32>(a.hi, a.lo, a.tail);
    let bv = vec3<f32>(b.hi, b.lo, b.tail);
    var expansion = vec4<f32>(0.0);
    for (var i = 0u; i < 3u; i += 1u) {
        expansion = expansion_add(expansion, align(av[i], a.exponent - exponent));
        expansion = expansion_add(expansion, align(bv[i], b.exponent - exponent));
    }
    return wide_from_expansion(expansion, exponent);
}

fn wide_neg(a: Wide) -> Wide { return Wide(-a.hi, -a.lo, a.exponent, -a.tail); }
fn wide_sub(a: Wide, b: Wide) -> Wide { return wide_add(a, wide_neg(b)); }

// Retain a separate exponent for terms outside one Wide significand's range.
// A later cancellation can make such a term the entire finite result.
struct WideSum { value: Wide, correction: Wide };
fn wide_sum_zero() -> WideSum { return WideSum(parts(0.0), parts(0.0)); }
fn wide_sum_add(s: WideSum, x: Wide) -> WideSum {
    let total = wide_add(s.value, x);
    var a = s.value; var b = x;
    if (a.hi < 0.0) { a = wide_neg(a); }
    if (b.hi < 0.0) { b = wide_neg(b); }
    var lost = parts(0.0);
    if (wide_sub(a, b).hi >= 0.0) { lost = wide_add(wide_sub(s.value, total), x); }
    else { lost = wide_add(wide_sub(x, total), s.value); }
    return WideSum(total, wide_add(s.correction, lost));
}
fn wide_sum_value(s: WideSum) -> Wide { return wide_add(s.value, s.correction); }

fn significand_product(a: f32, b: f32) -> vec2<f32> {
    // Exact 24 x 24 significand product in base 4096. Integer arithmetic also
    // prevents fast-math contraction from deleting a floating FMA residual.
    let ma = (bitcast<u32>(a) & 0x7fffffu) | 0x800000u;
    let mb = (bitcast<u32>(b) & 0x7fffffu) | 0x800000u;
    let low = (ma & 4095u) * (mb & 4095u);
    let middle = (ma >> 12u) * (mb & 4095u) + (ma & 4095u) * (mb >> 12u) + (low >> 12u);
    let high = (ma >> 12u) * (mb >> 12u) + (middle >> 12u);
    let tail = (low & 4095u) | ((middle & 4095u) << 12u);
    let sign = select(1.0, -1.0, (a < 0.0) != (b < 0.0));
    let h = sign * ldexp(f32(high), -24);
    return vec2<f32>(h, sign * ldexp(f32(tail), -48));
}

fn wide_mul(a: Wide, b: Wide) -> Wide {
    if (a.hi == 0.0 || b.hi == 0.0) { return parts(0.0); }
    var expansion = vec4<f32>(0.0);
    let av = vec3<f32>(a.hi, a.lo, a.tail);
    let bv = vec3<f32>(b.hi, b.lo, b.tail);
    for (var i = 0u; i < 3u; i += 1u) {
        if (av[i] == 0.0) { continue; }
        for (var j = 0u; j < 3u; j += 1u) {
            if (bv[j] == 0.0) { continue; }
            let product = product_parts(av[i], bv[j], 0, 0);
            expansion = expansion_add(expansion, product.x);
            expansion = expansion_add(expansion, product.y);
        }
    }
    return wide_from_expansion(expansion, a.exponent + b.exponent);
}

fn wide_div(a: Wide, b: Wide) -> Wide {
    if (a.hi == 0.0 || b.hi == 0.0) { return parts(0.0); }
    var quotient = parts(a.hi / b.hi);
    quotient.exponent += a.exponent - b.exponent;
    for (var refinement = 0u; refinement < 2u; refinement += 1u) {
        let remainder = wide_sub(a, wide_mul(quotient, b));
        var correction = parts(remainder.hi / b.hi);
        correction.exponent += remainder.exponent - b.exponent;
        var low = parts(remainder.lo / b.hi);
        low.exponent += remainder.exponent - b.exponent;
        var tail = parts(remainder.tail / b.hi);
        tail.exponent += remainder.exponent - b.exponent;
        quotient = wide_add(quotient, wide_add(correction, wide_add(low, tail)));
    }
    return quotient;
}
