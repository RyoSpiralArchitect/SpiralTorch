// SPDX-License-Identifier: AGPL-3.0-or-later
//! Exploratory calibration using training-group risks, not test-time labels.
use super::*;
use serde::Deserialize;
use sha2::{Digest, Sha256};
use std::io::Read;

const LIMIT: u64 = 4 * 1024 * 1024;

fn pinned_bytes(reader: impl Read, expected: &str) -> CausalLmResult<Vec<u8>> {
    let mut bytes = Vec::new();
    reader.take(LIMIT + 1).read_to_end(&mut bytes)?;
    if bytes.len() as u64 > LIMIT || format!("{:x}", Sha256::digest(&bytes)) != expected {
        return Err("expected a trusted blend SHA-256 and at most 4 MiB".into());
    }
    Ok(bytes)
}

#[test]
fn pin_rejects_replaced_experts_and_trailing_bytes() {
    let input = br#"{"experts":[1,2]}"#;
    let pin = format!("{:x}", Sha256::digest(input));
    assert_eq!(pinned_bytes(&input[..], &pin).unwrap(), input);
    assert!(pinned_bytes(&br#"{"experts":[2,1]}"#[..], &pin).is_err());
    let mut padded = input.to_vec();
    padded.resize(LIMIT as usize, b' ');
    let limit_pin = format!("{:x}", Sha256::digest(&padded));
    assert!(pinned_bytes(&padded[..], &limit_pin).is_ok());
    padded.push(b'!');
    assert!(pinned_bytes(&padded[..], &limit_pin).is_err());
    let full_pin = format!("{:x}", Sha256::digest(&padded));
    assert!(pinned_bytes(&padded[..], &full_pin).is_err());
}

const READOUT: [f32; 3] = [0.70, 1.00, 1.18];
const CONDITIONS: [&str; 6] = [
    "best_single",
    "static",
    "dynamic",
    "switch",
    "swapped",
    "matched",
];

// Deserialize just the fit records. In particular, do not consume previous
// probe logits or metrics as calibration inputs.
#[derive(Deserialize)]
struct Source {
    plan: Value,
    trials: [Fit; 3],
}

#[derive(Deserialize)]
struct Fit {
    seed: u64,
    experts: [Parameters<[f32; WIDTH + 1]>; 3],
    #[serde(rename = "static")]
    fixed: Parameters<[f32; 6]>,
    dynamic: Parameters<[f32; 6]>,
}

#[derive(Deserialize)]
struct Parameters<T> {
    parameters: T,
}

fn best(loss: &[[f64; 3]]) -> (usize, f64) {
    (0..3)
        .map(|i| (i, loss.iter().map(|row| row[i]).sum::<f64>()))
        .min_by(|a, b| a.1.total_cmp(&b.1))
        .unwrap()
}

fn fit(loss: &[[f64; 3]; 3]) -> (usize, usize, usize, usize) {
    let (single, mut cost) = best(loss);
    let mut choice = (single, 0, single, single);
    for split in 1..loss.len() {
        let (left, a) = best(&loss[..split]);
        let (right, b) = best(&loss[split..]);
        if left != right && a + b < cost {
            choice = (single, split, left, right);
            cost = a + b;
        }
    }
    choice
}

// Remove common offsets before comparing norms: softmax cannot see them.
fn center(mut p: [f32; 6]) -> [f32; 6] {
    for i in 0..2 {
        let mean = (p[i] + p[i + 2] + p[i + 4]) / 3.;
        for j in [i, i + 2, i + 4] {
            p[j] -= mean;
        }
    }
    p
}

fn norm(p: [f32; 6]) -> f64 {
    p.iter().map(|&x| f64::from(x).powi(2)).sum::<f64>().sqrt()
}

fn coefficients(split: usize, left: usize, right: usize) -> [f32; 6] {
    let mut p = [-6., 0., -6., 0., -6., 0.];
    if split == 0 {
        p[left * 2] = 6.;
    } else {
        let x = FIT.map(|r| (r * r - 1.) / (r * r + 1.));
        let (a, b) = (x[split - 1], x[split]);
        let slope = 9f32.ln() / (b - a);
        for (i, w) in [(left, -slope), (right, slope)] {
            p[2 * i] = -w * (a + b) * 0.5;
            p[2 * i + 1] = w;
        }
    }
    center(p)
}

fn gates(model: &NativeCausalLm, source: &Fit) -> CausalLmResult<Experts> {
    let [a, b, c] = [0, 1, 2].map(|i| {
        let cfg = calibrated(BASES[i])?;
        model
            .query_geometry(cfg, source.experts[i].parameters.to_vec())?
            .with_score_basis(BASES[i])
    });
    Ok([a?, b?, c?])
}

pub fn report(pin: Option<&str>) -> CausalLmResult<Value> {
    let (train, test) = fixture::rows();
    let models = FIT
        .into_iter()
        .chain(READOUT)
        .map(fixture::radial_decoder)
        .collect::<CausalLmResult<Vec<_>>>()?;
    let (calibration, probes) = models.split_at(FIT.len());
    let base = super::report(false)?;
    let mut out = json!({"plan":{
        "schema":"st.query_switch_control.v1","source":base["plan"],
        "probe_q":READOUT,"arms":CONDITIONS,
        "archives":models.iter().map(|m|&m.2).collect::<Vec<_>>(),
        "criterion":"lower pooled NLL and no fewer strict both_top1 pairs per order vs best_single; assess matched separately",
        "fit":"minimize summed train NLL, no split or one split in ascending Q; prefer no split on ties",
        "odds":9,"unused_logit":-6,"gradient_updates":0,
        "train_predictions":3*3*calibration.len()*train.len(),
        "test_predictions":3*CONDITIONS.len()*probes.len()*test.len()
    }});
    let Some(pin) = pin else {
        return Ok(out);
    };
    let input = pinned_bytes(std::io::stdin().lock(), pin)?;
    let source: Source = serde_json::from_slice(&input)?;
    out["source_sha256"] = json!(pin);
    let canonical: Value = serde_json::from_slice(&serde_json::to_vec(&base["plan"])?)?;
    if source.plan != canonical || source.trials.each_ref().map(|t| t.seed) != [17, 41, 97] {
        return Err("expected the matching --blend-run output on stdin".into());
    }
    let mut trials = Vec::new();
    for t in source.trials {
        let mut losses = [[0.; 3]; 3];
        for (group, (model, _, _)) in calibration.iter().enumerate() {
            for (i, g) in gates(model, &t)?.iter().enumerate() {
                let predictions = score::predictions(model, Some(g), &train)?;
                losses[group][i] =
                    predictions.iter().map(|p| p.nll).sum::<f64>() / train.len() as f64;
            }
        }
        let (single, split, left, right) = fit(&losses);
        let direct = coefficients(split, left, right);
        let swapped = coefficients(split, right, left);
        let scale = norm(center(t.dynamic.parameters)) / norm(direct);
        let matched = direct.map(|v| (f64::from(v) * scale) as f32);
        let params = [
            t.fixed.parameters,
            t.dynamic.parameters,
            direct,
            swapped,
            matched,
        ];
        let mut reads = Vec::new();
        for (model, _, _) in probes {
            let g = gates(model, &t)?;
            let mut arms = vec![evaluate_pairs(model, &g[single], &test)?];
            for p in &params {
                let blend = g[0].blend(&g[1], &g[2], p.to_vec())?;
                arms.push(measure_blend(&blend, &test)?);
            }
            reads.push(arms);
        }
        trials.push(json!({"seed":t.seed,"train_nll":losses,"single":single,
            "split":split,"left":left,"right":right,"selector_parameters":params,"reads":reads}));
    }
    out["trials"] = json!(trials);
    Ok(out)
}

#[test]
fn calibration_prefers_no_split_on_ties_and_swaps_only_the_assignment() {
    assert_eq!(fit(&[[1.; 3]; 3]), (0, 0, 0, 0));
    let losses = [[0., 1., 2.], [0., 1., 2.], [1., 0., 2.]];
    assert_eq!(fit(&losses), (0, 2, 0, 1));
    let p = coefficients(2, 0, 1);
    let rev = coefficients(2, 1, 0);
    for (i, q) in FIT.into_iter().enumerate() {
        let x = (q * q - 1.) / (q * q + 1.);
        let diff = |v: [f32; 6]| v[0] - v[2] + (v[1] - v[3]) * x;
        assert_eq!(diff(p) > 0., i < 2);
        assert!((diff(p) + diff(rev)).abs() < 1e-6);
        if i > 0 {
            assert!((diff(p).abs() - 9f32.ln()).abs() < 1e-5);
        }
    }
    assert!((norm(p) - norm(rev)).abs() < 1e-6);
}
