//! Explicit, offline attribution on the pinned manufactured 50,257-token fixture only.
use super::*;
use crate::causal_lm::{
    CausalLmForwardStorage, CausalLmReadoutAccumulator, CausalLmRoleSite, NativeCausalLm,
};
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::{fs, path::PathBuf, time::Instant};

#[test]
#[ignore = "requires a SHA-pinned synthetic width fixture, not a pretrained model"]
fn split_the_explicit_panel_cursor() -> CausalLmResult<()> {
    let dir = PathBuf::from(std::env::var("ST_PANEL_FIXTURE")?);
    let bytes = fs::read(dir.join("spec.json"))?;
    assert_eq!(
        format!("{:x}", Sha256::digest(&bytes)),
        std::env::var("ST_PANEL_SPEC_SHA256")?
    );
    let s: Value = serde_json::from_slice(&bytes)?;
    assert_eq!(s["schema"], "spiraltorch.manufactured_panel_width.v1");
    let fr = &s["role"];
    let path = fr["path"].as_str().unwrap();
    let m = NativeCausalLm::from_gpt2_file_observed(
        &serde_json::to_vec(&s["model"])?,
        dir.join("weights.safetensors"),
        &format!("sha256:{}", s["weight_sha256"].as_str().unwrap()),
        Default::default(),
        Default::default(),
        |_| Ok(()),
    )?
    .with_keyed_damped_prefix_transport_json(path, s["geometry"].as_str().unwrap().as_bytes())?;
    let p = m.with_prepared_readout_panels(m.readout_panel_bytes())?;
    assert!(m.backward_head.get().is_none());
    let ids: Vec<usize> = serde_json::from_value(s["case"]["prompt"].clone())?;
    let cfg: CausalLmBoundRoleGenerationConfig =
        serde_json::from_value(s["case"]["config"].clone())?;
    assert_eq!(
        (ids.len(), cfg.max_new_tokens, cfg.decoding.top_k),
        (65, 4, Some(64))
    );
    let make = |model: &NativeCausalLm| -> CausalLmResult<_> {
        let v = model.prepare_bound_role_readout(
            path,
            &ids,
            serde_json::from_value(s["cap"].clone())?,
            serde_json::from_value(fr["route"].clone())?,
            serde_json::from_value(fr["binding"].clone())?,
        )?;
        let vec32 = |k: &str| serde_json::from_value::<Vec<f32>>(fr[k].clone());
        let a = NativeCausalLmBoundRoleArtifact::from_readouts(
            &[&v],
            &vec32("shared")?,
            &vec32("role")?,
            serde_json::from_value(fr["gain"].clone())?,
            CausalLmRoleSite::from_name(fr["site"].as_str().unwrap())?,
        )?;
        a.generator(&v, ids.clone(), cfg.clone())
    };
    let cursors = [make(&m)?, make(&p)?];
    let mut reference = cursors[0].clone();
    let wanted = reference.advance_ids(4)?;
    let terminal = reference.checkpoint_with_id()?;
    let mut rows = Vec::new();
    for (n, &layout) in [0, 1, 0, 1, 1, 0, 1, 0, 0, 1, 0, 1, 1, 0]
        .iter()
        .enumerate()
    {
        let mut g = cursors[layout].clone();
        let mut ns = [0u128; 3];
        for (step, want) in wanted.iter().enumerate() {
            let t0 = Instant::now();
            let v = g.next_readout()?;
            let t1 = Instant::now();
            let z = g.role_logits(&v, step, None)?;
            let t2 = Instant::now();
            let id = token_id_f32(z.data(), &g.tokens, &cfg.decoding, cfg.seed, step)?;
            let t3 = Instant::now();
            ns[0] += (t1 - t0).as_nanos();
            ns[1] += (t2 - t1).as_nanos();
            ns[2] += (t3 - t2).as_nanos();
            assert_eq!(id, *want);
            if n < 2 {
                let mut h = Sha256::new();
                for x in z.data() {
                    h.update(x.to_le_bytes());
                }
                let pin = format!("{:x}", h.finalize());
                if n == 0 {
                    rows.push(pin);
                } else {
                    assert_eq!(pin, rows[step]);
                }
            }
            g.tokens.push(id);
            g.readout = v;
        }
        assert!(g.finished());
        assert_eq!(g.checkpoint_with_id()?, terminal);
        if n >= 2 {
            println!("PANEL_PHASE {layout} {} {} {}", ns[0], ns[1], ns[2]);
        }
    }
    println!("PANEL_ROWS {} {}", rows.join(" "), terminal.1);
    assert!(m.backward_head.get().is_none());
    Ok(())
}

#[test]
#[ignore = "requires the pinned manufactured rows; run with portable attention and GELU"]
fn split_the_manufactured_top64_cursor() -> CausalLmResult<()> {
    let dir = PathBuf::from(std::env::var("ST_SYNTHETIC_SHORTLIST_FIXTURE")?);
    let load = |name: &str, pin: &str| -> CausalLmResult<Value> {
        let bytes = fs::read(dir.join(name))?;
        assert_eq!(format!("{:x}", Sha256::digest(&bytes)), pin);
        Ok(serde_json::from_slice(&bytes)?)
    };
    let spec = load(
        "input/spec.json",
        "69a84e4e6fb993eb68fe006b23167b89e2f94e768ef06327fb14f0c10bd724e0",
    )?;
    let rows = load(
        "parent-rows/rows.json",
        "8d6ca61f0b8a38a7264782e3e2c1177a0654cae92a200231abf4af361590e84c",
    )?;
    let fr = &spec["role"];
    let path = fr["path"].as_str().unwrap();
    let m = NativeCausalLm::from_gpt2_file_observed(
        &serde_json::to_vec(&spec["model"])?,
        dir.join("input/weights.safetensors"),
        &format!("sha256:{}", spec["weight_sha256"].as_str().unwrap()),
        Default::default(),
        Default::default(),
        |_| Ok(()),
    )?
    .with_readout_accumulator(CausalLmReadoutAccumulator::F32)
    .with_forward_readout_storage(CausalLmForwardStorage::OriginalPacked)
    .with_keyed_damped_prefix_transport_json(path, spec["geometry"].as_str().unwrap().as_bytes())?;
    for name in ["sample-64", "sample-tight64"] {
        let case = &spec["cases"][name];
        let prompt: Vec<usize> = serde_json::from_value(case["prompt"].clone())?;
        let cfg: CausalLmBoundRoleGenerationConfig =
            serde_json::from_value(case["config"].clone())?;
        assert!(cfg.role_release.is_none() && cfg.decoding.top_k == Some(64));
        let v = m.prepare_bound_role_readout(
            path,
            &prompt,
            serde_json::from_value(spec["cap"].clone())?,
            serde_json::from_value(fr["route"].clone())?,
            serde_json::from_value(fr["binding"].clone())?,
        )?;
        let vec32 = |key: &str| serde_json::from_value::<Vec<f32>>(fr[key].clone());
        let a = NativeCausalLmBoundRoleArtifact::from_readouts(
            &[&v],
            &vec32("shared")?,
            &vec32("role")?,
            serde_json::from_value(fr["gain"].clone())?,
            CausalLmRoleSite::from_name(fr["site"].as_str().unwrap())?,
        )?;
        let cursor = a.generator(&v, prompt.clone(), cfg.clone())?;
        let mut ordinary = cursor.clone();
        let wanted = ordinary.advance_ids(4)?;
        let checkpoint = ordinary.checkpoint_with_id()?;
        let refs: Vec<_> = rows
            .as_array()
            .unwrap()
            .iter()
            .filter(|r| r["case"] == name)
            .collect();
        assert_eq!(refs.len(), 4);
        for round in 0..=8 {
            let mut g = cursor.clone();
            let mut sums = [0u128; 3];
            for (step, reference) in refs.iter().enumerate() {
                let t = Instant::now();
                let next = g.next_readout()?;
                let t1 = Instant::now();
                let scores = g.role_logits(&next, step, None)?;
                let t2 = Instant::now();
                let id = token_id_f32(scores.data(), &g.tokens, &cfg.decoding, cfg.seed, step)?;
                let t3 = Instant::now();
                sums[0] += (t1 - t).as_nanos();
                sums[1] += (t2 - t1).as_nanos();
                sums[2] += (t3 - t2).as_nanos();
                assert_eq!(id, wanted[step]);
                if round == 0 {
                    assert_eq!(reference["step"], step);
                    assert_eq!(reference["decision"]["token_id"], id);
                    assert_eq!(reference["history"], serde_json::to_value(&g.tokens)?);
                    let pin = reference["row"].as_str().unwrap();
                    let raw = fs::read(dir.join("parent-rows").join(format!("{pin}.f32le")))?;
                    assert_eq!(format!("{:x}", Sha256::digest(&raw)), pin);
                    assert_eq!(raw.len(), scores.data().len() * 4);
                    assert!(scores
                        .data()
                        .iter()
                        .zip(raw.chunks_exact(4))
                        .all(|(z, b)| z.to_le_bytes() == b));
                }
                g.tokens.try_reserve(1)?;
                g.tokens.push(id);
                g.readout = next;
            }
            assert!(g.finished());
            assert_eq!(g.checkpoint_with_id()?, checkpoint);
            if round != 0 {
                println!(
                    "SHORTLIST_PHASE {name} {round} {} {} {}",
                    sums[0], sums[1], sums[2]
                );
            }
        }
    }
    Ok(())
}
