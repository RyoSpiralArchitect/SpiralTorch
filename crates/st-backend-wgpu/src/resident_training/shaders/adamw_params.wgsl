struct Params {
    len: u32, groups_x: u32, count: u32, index: u32,
    rate: f32, decay: f32, beta1: f32, beta2: f32,
    epsilon: f32, coverage: u32, decision: u32, padding2: u32,
};
// The owner allocates three exact-length vectors and a single clock.
fn candidate_len() -> u32 {
    return (arrayLength(&candidates) - 1u) / 3u;
}

fn index(wid: vec3<u32>, lane: u32) -> u32 {
    return (wid.y * p.groups_x + wid.x) * 256u + lane;
}
