// SPDX-License-Identifier: AGPL-3.0-or-later
//! One decoder, three disjoint sets of item combinations and read tokens.
use super::*;
use fixture::{ASSIGNMENT_Q, ASSIGNMENT_VOCAB as V, KEY_OFFSETS, READ};

const SINGLE: [&str; 3] = ["axis", "tangent", "poincare"];
const BLENDS: [&str; 8] = [
    "uniform",
    "static",
    "dynamic",
    "calibrated",
    "swapped",
    "stable",
    "stable_swapped",
    "constant_best",
];
const CAL_RADII: usize = 6;
const CAL_MIX: f64 = 1.;

fn rows(distance: usize, reads: std::ops::Range<usize>) -> Vec<Row> {
    let mut out = Vec::new();
    for r in reads {
        for i in 0..6 {
            for j in i + 1..6 {
                if (j - i).min(6 - (j - i)) != distance {
                    continue;
                }
                for (a, b) in [(i, j), (j, i)] {
                    for (left, right) in [(6 + a, 12 + b), (12 + b, 6 + a)] {
                        out.push([fixture::INNER, left, right, READ + r, a]);
                        out.push([fixture::OUTER, left, right, READ + r, b]);
                    }
                }
            }
        }
    }
    out
}

type Snapshot = (Vec<u8>, String);

struct Trial {
    seed: u64,
    best: usize,
    evidence: Value,
    singles: [Snapshot; 3],
    blends: [Snapshot; 8],
}

fn train_order(
    model: &NativeCausalLm,
    train: &[Row],
    calibration: &[Row],
    order: &Order,
) -> CausalLmResult<Trial> {
    let (experts, history) = fit_experts(model, train, order, BATCH)?;
    let bank = std::slice::from_ref(&experts);
    let (fixed, fixed_losses) = fit_selector(bank, train, order, true)?;
    let (dynamic, dynamic_losses) = fit_selector(bank, train, order, false)?;
    let [a, b, c] = &experts;
    let bind = |p| a.blend(b, c, p);
    let uniform = bind(vec![0.; a.blend_parameter_count()?])?;
    let ids: Vec<_> = calibration.iter().flatten().copied().collect();
    let fit = uniform.calibrate_pairs(&ids, [calibration.len(), 5], CAL_MIX)?;
    // One contiguous block contains every item assignment at one read radius.
    let support = fit.block_stability(calibration.len() / (2 * CAL_RADII))?;
    let best = fit.best_expert();
    let mut fallback = vec![-6., 0., -6., 0., -6., 0.];
    fallback[best * 2] = 6.;
    let policies = [
        uniform,
        bind(fixed)?,
        bind(dynamic)?,
        fit.selector(false),
        fit.selector(true),
        support.selector(false),
        support.selector(true),
        bind(fallback)?,
    ];
    let mut parameters = serde_json::Map::new();
    for (name, gate) in BLENDS.into_iter().zip(&policies) {
        parameters.insert(name.into(), json!(gate.parameters()));
    }
    let evidence = json!({
        "experts":history, "static_losses":fixed_losses, "dynamic_losses":dynamic_losses,
        "parameters":parameters,"features":fit.features(),"risks":fit.risks(),
        "choices":fit.choices(),"blocks":support.blocks(),"agreements":support.agreements(),
        "stable_choices":support.choices(),
    });
    let mut snapshots = Vec::new();
    for policy in &policies {
        snapshots.push(policy.checkpoint()?);
    }
    Ok(Trial {
        seed: order.seed,
        best,
        evidence,
        singles: [a.checkpoint()?, b.checkpoint()?, c.checkpoint()?],
        blends: snapshots
            .try_into()
            .map_err(|_| "incomplete selector checkpoints")?,
    })
}

fn single_read(
    model: &NativeCausalLm,
    gate: Option<&QueryGeometryRouter>,
    test: &[Row],
) -> CausalLmResult<Value> {
    let p = score::predictions_for::<V, 5>(model, gate, test)?;
    Ok(pair_summary(p, test))
}

impl Trial {
    fn evaluate(self, model: &NativeCausalLm, test: &[Row]) -> CausalLmResult<Value> {
        let mut reads = serde_json::Map::new();
        let mut pins = serde_json::Map::new();
        for (arm, (bytes, id)) in SINGLE.into_iter().zip(self.singles) {
            let gate = model.restore_query_geometry(&bytes, &id)?;
            reads.insert(arm.into(), single_read(model, Some(&gate), test)?);
            pins.insert(arm.into(), id.into());
        }
        for (arm, (bytes, id)) in BLENDS.into_iter().zip(self.blends) {
            let gate = model.restore_query_blend(&bytes, &id)?;
            reads.insert(arm.into(), measure_blend_for::<V>(&gate, test)?);
            pins.insert(arm.into(), id.into());
        }
        let count = |arm: &str| reads[arm]["both_pair"].as_i64().expect("pair count");
        let delta = |arm: &str| count("stable") - count(arm);
        Ok(json!({
            "seed":self.seed,"fit":self.evidence,"checkpoint_ids":pins,
            "best_single":SINGLE[self.best],
            "stable_minus":{
                "axis":delta("axis"),"best_single":delta(SINGLE[self.best]),
                "dynamic":delta("dynamic"),"calibrated":delta("calibrated"),
                "stable_swapped":delta("stable_swapped"),"constant_best":delta("constant_best"),
            },
            "reads":reads
        }))
    }
}

pub fn report(run: bool) -> CausalLmResult<Value> {
    let (model, config_json, archive) = fixture::assignment_decoder()?;
    let train = rows(1, 0..3);
    let cal = rows(2, 3..3 + CAL_RADII);
    let test = rows(3, 3 + CAL_RADII..ASSIGNMENT_Q.len());
    let orders = orders(train.len());
    let cfg = config(DECAY);
    let gains = BASES
        .into_iter()
        .map(|b| calibrated(b).map(|c| c.raw_gain))
        .collect::<CausalLmResult<Vec<_>>>()?;
    let mut out = json!({"plan":{
        "schema":"st.query_assignment.v1","config":config_json,"archive_sha256":archive,
        "read_token_base":READ,"q":ASSIGNMENT_Q,"symbol_key_offsets":KEY_OFFSETS,
        "train":train,"calibration":cal,"test":test,"orders":orders,
        "basis":BASES.map(|b|b.key()),"raw_gain":gains,"layer":cfg.layer,
        "curvature":cfg.curvature,"radius":cfg.radius,"decay":cfg.decay,
        "training_mix":PAIR,"calibration_mix":CAL_MIX,"step":STEP,"batch":BATCH,
        "initial":"zeros","pairs_per_block":cal.len()/(2*CAL_RADII),
        "singles":SINGLE,"blends":BLENDS,"base_reads":test.len(),
        "updates":orders.len()*(SINGLE.len()+2)*train.len()/BATCH,
        "calibration_predictions":orders.len()*SINGLE.len()*cal.len(),
        "predictions":(1+orders.len()*(SINGLE.len()+BLENDS.len()))*test.len(),
        "primary":"stable strictly improves both_pair over calibrated in every order; ties fail",
        "controls":"compare best single, dynamic, swapped stable and constant best separately"
    }});
    if run {
        // Freeze all policies before reading any test logits. The base is evaluated once.
        let trials = orders
            .iter()
            .map(|o| train_order(&model, &train, &cal, o))
            .collect::<CausalLmResult<Vec<_>>>()?;
        out["ordinary"] = single_read(&model, None, &test)?;
        let results = trials
            .into_iter()
            .map(|t| t.evaluate(&model, &test))
            .collect::<CausalLmResult<Vec<_>>>()?;
        out["primary_pass"] = json!(results.iter().all(|r| r["stable_minus"]["calibrated"]
            .as_i64()
            .is_some_and(|x| x > 0)));
        out["trials"] = json!(results);
    }
    Ok(out)
}

#[test]
fn key_tilt_resolves_source_strength_at_a_fixed_read_query() -> CausalLmResult<()> {
    let (model, _, _) = fixture::assignment_decoder()?;
    let [a, b, c] = bind(&model, None)?;
    // log(w0 / w1) reads out the feature itself. No fitting or answer tokens.
    let base = a.blend(&b, &c, vec![0., 1., 0., 0., 0., 0.])?;
    let index = ASSIGNMENT_Q.iter().position(|&q| q == 1.26).unwrap();
    let examples = rows(2, index..index + 1);
    let ids: Vec<_> = examples
        .iter()
        .flat_map(|x| x[..4].iter().copied())
        .collect();
    let read = |policy: &QueryGeometryBlend| -> CausalLmResult<Vec<f32>> {
        let output = policy.forward(&ids, [examples.len(), 4], true)?;
        Ok(output
            .weights
            .chunks_exact(12)
            .map(|w| (w[9] / w[10]).ln())
            .collect())
    };
    let radial = read(&base)?;
    assert!(radial.iter().all(|&x| x == radial[0]));
    let tilted = read(&base.with_key_tilt())?;
    let mut counts = [0; 2];
    for (pair, features) in examples.chunks_exact(2).zip(tilted.chunks_exact(2)) {
        let stronger_outer = KEY_OFFSETS[pair[1][4]] > KEY_OFFSETS[pair[0][4]];
        counts[usize::from(stronger_outer)] += 1;
        // The two role cues have the same radius and key. Changing only
        // the question must not manufacture a source-strength difference.
        assert_eq!(features[0], features[1]);
        assert!(features[0].abs() > 1e-4);
        assert_eq!(features[0] > 0., stronger_outer);
    }
    assert_eq!(counts, [12, 12]);
    // Each assignment is presented in both source orders.
    for layout in tilted.chunks_exact(4) {
        assert!((layout[0] - layout[2]).abs() < 1e-6);
    }
    Ok(())
}

#[test]
fn plan_keeps_assignments_and_radii_separate() -> CausalLmResult<()> {
    use std::collections::BTreeSet;
    let plan = report(false)?;
    assert!(plan.get("trials").is_none() && plan.get("ordinary").is_none());
    let p = &plan["plan"];
    assert_eq!(p["updates"], 540);
    assert_eq!(p["calibration_predictions"], 2592);
    assert_eq!(p["predictions"], 2448);
    assert_eq!(p["pairs_per_block"], 24);
    let mut seen = BTreeSet::new();
    let mut radii = BTreeSet::new();
    for (name, n, per_radius) in [
        ("train", 144, 48),
        ("calibration", 288, 48),
        ("test", 72, 24),
    ] {
        let rows: Vec<Row> = serde_json::from_value(p[name].clone())?;
        assert_eq!(rows.len(), n);
        let mut combinations = BTreeSet::new();
        for block in rows.chunks_exact(per_radius) {
            let read = block[0][3];
            assert!(radii.insert(ASSIGNMENT_Q[read - READ].to_bits()));
            let mut observed = BTreeSet::new();
            for pair in block.chunks_exact(2) {
                let [cue, x, y, r, a] = pair[0];
                let b = pair[1][4];
                assert_eq!((r, cue), (read, fixture::INNER));
                assert_eq!(pair[1], [fixture::OUTER, x, y, r, b]);
                assert!(a < 6 && b < 6 && a != b);
                assert!((x, y) == (6 + a, 12 + b) || (x, y) == (12 + b, 6 + a));
                assert!(observed.insert((x, y)));
                combinations.insert((a.min(b), a.max(b)));
            }
        }
        assert_eq!(combinations.len(), per_radius / 8);
        assert!(seen.is_disjoint(&combinations));
        seen.extend(combinations);
    }
    assert_eq!((radii.len(), seen.len()), (12, 15));
    Ok(())
}
