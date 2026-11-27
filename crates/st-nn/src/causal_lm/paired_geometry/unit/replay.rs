use super::{Moments, Sum, UnitMean};
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::{collections::HashMap, fs, path::PathBuf};

#[test]
#[ignore = "requires the original saved training-gradient buffers; no model is loaded"]
fn replay_saved_cue_gradient_pairs() {
    let dir =
        PathBuf::from(std::env::var_os("ST_CUE_RUN").expect("set ST_CUE_RUN to the original run"));
    let journal = fs::read(dir.join("events.jsonl")).unwrap();
    let raw = fs::read(dir.join("gradients.f32le")).unwrap();
    assert_eq!(
        format!("{:x}", Sha256::digest(&journal)),
        "f4fabb6e80b7ed89d3210cc443bdb90c4f8a375f89dd9ca87780eb6426293e38"
    );
    assert_eq!(
        format!("{:x}", Sha256::digest(&raw)),
        "5788e840bf84a16a30064bf329a99aa5d62f4ea3368f4ee78e34d2ce902aefb6"
    );
    assert_eq!(raw.len(), 72 * 1537 * 4);
    let mut chunks = raw.chunks_exact(1537 * 4);
    let mut grads = HashMap::new();
    let (mut pairs, mut compared) = (0, 0);
    let (mut max_abs, mut max_rel) = (0f64, 0f64);
    for line in std::str::from_utf8(&journal).unwrap().lines() {
        let e: Value = serde_json::from_str(line).unwrap();
        match e["kind"].as_str().unwrap() {
            "gradient" => {
                let chunk = chunks.next().unwrap();
                assert_eq!(
                    format!("{:x}", Sha256::digest(chunk)),
                    e["raw_sha256"].as_str().unwrap()
                );
                let x: Vec<_> = chunk[..1536 * 4]
                    .chunks_exact(4)
                    .map(|v| f32::from_le_bytes(v.try_into().unwrap()))
                    .collect();
                let mut sum = Sum::default();
                for &v in &x {
                    sum.add(f64::from(v).powi(2));
                }
                assert!(grads
                    .insert(
                        e["key"].as_str().unwrap().to_owned(),
                        (x, sum.value().sqrt())
                    )
                    .is_none());
            }
            "pair" => {
                let (a, n) = &grads[e["left"].as_str().unwrap()];
                let (b, m) = &grads[e["right"].as_str().unwrap()];
                let center = UnitMean::new([*n, *m], a.iter().copied().zip(b.iter().copied()));
                let report = &e["report"];
                let blocks = report["parameters"]
                    .as_object()
                    .unwrap()
                    .values()
                    .next()
                    .unwrap();
                let mut total = Moments::default();
                let mut compare = |x: f64, r: &Value| {
                    let reference = r["mean_unit_l2"].as_f64().unwrap();
                    assert!(reference > 0. && x.is_finite());
                    let d = (x - reference).abs();
                    max_abs = max_abs.max(d);
                    max_rel = max_rel.max(d / reference);
                    compared += 1;
                };
                for (k, name) in ["bias", "gate"].iter().enumerate() {
                    let mut moment = Moments::default();
                    for j in k * 768..(k + 1) * 768 {
                        moment.push(center.coordinates(a[j], b[j]));
                    }
                    total.merge(&moment);
                    compare(moment.finish().mean_unit_l2, &blocks[*name]);
                }
                compare(total.finish().mean_unit_l2, &report["total"]);
                pairs += 1;
            }
            _ => {}
        }
    }
    assert_eq!((grads.len(), pairs, compared), (72, 84, 252));
    assert!(chunks.next().is_none());
    eprintln!("saved movement lengths: {compared}, max absolute change {max_abs:e}, max relative change {max_rel:e}");
    assert!(max_abs < 3e-15 && max_rel < 1e-8);
}
