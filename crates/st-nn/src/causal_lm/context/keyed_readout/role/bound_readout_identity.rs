use super::*;
use sha2::{Digest, Sha256};

pub(super) fn readout_id(readout: &NativeCausalLmBoundRoleReadout) -> CausalLmResult<String> {
    let (view, _) = readout.layout();
    let route = view.role_route()?;
    let CausalLmTokenCueRoute {
        position,
        positive_id,
        negative_id,
    } = route.selector;
    let mut h = Sha256::new();
    h.update(b"spiraltorch.bound_role.readout_frontier.v1\0");
    let (ids, segments) = readout.preparation_digests();
    h.update(ids);
    h.update(segments);
    if let Some(boundary) = readout.span_boundary {
        h.update(b"observed_query_boundary.v1\0");
        h.update((boundary as u64).to_le_bytes());
    }
    for id in [position, positive_id, negative_id, route.observed_id] {
        h.update((id as u64).to_le_bytes());
    }
    h.update(route.scale.to_bits().to_le_bytes());
    for row in [readout.features(), view.last.data()] {
        h.update((row.len() as u64).to_le_bytes());
        for v in row {
            h.update(v.to_bits().to_le_bytes());
        }
    }
    if let Some(trace) = readout.companion {
        trace.seal(&mut h);
    }
    Ok(format!("sha256:{:x}", h.finalize()))
}
