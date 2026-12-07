use super::super::{Result, Value};
use st_backend_wgpu::resident_training::graph::GraphForwardDiagnostic;
use st_nn::resident::ByteDecoderGraphDiagnostic;

#[path = "first_residual.rs"]
mod first_residual;

pub(super) fn report(snapshot: &ByteDecoderGraphDiagnostic, ordinary: &Value) -> Result<String> {
    let graph = |name| {
        snapshot
            .graphs
            .iter()
            .find(|g| g.name == name)
            .ok_or_else(|| format!("missing diagnostic graph {name}"))
    };
    let pre = graph("block.0.pre")?;
    let qkv = graph("block.0.attention.qkv")?;
    let output = graph("block.0.attention.output")?;
    let feed = graph("block.0.feed_forward")?;
    let g = &output.diagnostic;
    let [weight, bias] = g.parameter_bits.as_slice() else {
        return Err("expected one attention output linear".into());
    };
    let [w_slot, b_slot] = output.model_slots.as_slice() else {
        return Err("expected weight and bias model slots".into());
    };
    let params = &ordinary["parameters"];
    let ref_w = serde_json::from_value(params[*w_slot]["values"].clone())?;
    let ref_b = serde_json::from_value(params[*b_slot]["values"].clone())?;
    let stats = first_residual::compare(
        row::<4>(&pre.diagnostic, false)?,
        row::<12>(&qkv.diagnostic, true)?[8..].try_into()?,
        row::<4>(g, false)?,
        row::<4>(g, true)?,
        row::<4>(&feed.diagnostic, false)?,
        (weight.as_slice().try_into()?, bias.as_slice().try_into()?),
        (&ref_w, &ref_b),
    )?;
    Ok(format!(
        "{stats}; captured_bytes={} submitted_forward={} parameter_revision={}",
        snapshot.captured_bytes, snapshot.submitted_forward, snapshot.parameter_revision
    ))
}

// The graph's final entry is the owning prediction; terminal arena scratch is unused.
fn row<const N: usize>(g: &GraphForwardDiagnostic, terminal: bool) -> Result<&[u32; N]> {
    let mut entries = g.activation_shapes.iter().zip(&g.activation_bits);
    let (shape, bits) = if terminal {
        entries.next_back()
    } else {
        entries.next()
    }
    .ok_or("missing graph activation")?;
    if shape.as_slice() != [2, 4, N]
        || bits.len() != 2 * 4 * N
        || g.activation_shapes.len() != g.activation_bits.len()
    {
        return Err("unexpected first-token activation shape".into());
    }
    Ok(bits
        .get(..N)
        .ok_or("missing first-token lanes")?
        .try_into()?)
}
