struct Params {
    batch:u32, heads:u32, positions:u32, components:u32,
    groups_x:u32, groups:u32, projection_heads:u32, projection_queries:u32,
};
// Weights and component rows stay [B,H,Q]. Only decoder logits and
// their pullback use the projection's contiguous [B,Q,H] storage.
fn router_row(group:u32)->u32 {
    if (params.projection_heads==0u) { return group; }
    let bh=group/params.projection_queries;
    let q=group%params.projection_queries;
    let b=bh/params.projection_heads;
    let h=bh%params.projection_heads;
    return (b*params.projection_queries+q)*params.projection_heads+h;
}
ROUNDED_ADD
fn checked(v:f32)->f32 {
    if ((bitcast<u32>(v)&0x7f800000u)==0x7f800000u) {
        atomicOr(&flags[0],INVALID_TENSOR_FLAG); return 0.0;
    }
    return v;
}
fn sum(a:f32,b:f32)->f32 { return checked(rounded_add(a,b)); }
fn product(a:f32,b:f32)->f32 { return checked(a*b); }
fn invocation(wid:vec3<u32>,lane:u32)->u32 {
    let group=wid.y*params.groups_x+wid.x;
    if (group>=params.groups) { return 0xffffffffu; }
    return group*256u+lane;
}

VISIT_GUARD
// Only live lanes reach this point. Match pending_words for each pass.
fn finish_mixture(wid:vec3<u32>,lane:u32) {
    if (params.groups==1u) { retire_visit(lane); }
    else if (lane==0u) { retire_visit(wid.y*params.groups_x+wid.x); }
}
