fn operand_indices(i: u32) -> vec2<u32> {
    let rank = params[1];
    var logical = i;
    var ai = params[5];
    var bi = params[6];
    for (var axis = rank; axis > 0u; axis--) {
        let d = axis - 1u;
        let coordinate = logical % params[9u + d];
        logical /= params[9u + d];
        ai += coordinate * params[9u + rank + d];
        bi += coordinate * params[9u + 2u * rank + d];
    }
    return vec2<u32>(ai, bi);
}

fn residual_indices(i: u32) -> vec2<u32> {
    if (params[2] == 1u) { return vec2<u32>(params[5] + i, params[6] + i); }
    return operand_indices(i);
}

// Unlike generic elementwise dispatches, both residual passes have
// one bit per logical element, even across a workgroup boundary.
fn finish_residual_visit(i: u32, len: u32) {
    if (i < max(1u, len)) {
        retire_visit(select(i, 1u, len == 0u));
    }
}
