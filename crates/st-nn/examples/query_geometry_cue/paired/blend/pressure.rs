// SPDX-License-Identifier: AGPL-3.0-or-later
//! Can a learned selector compensate for an item-independent key advantage?
pub(crate) mod adapter;
pub(crate) mod compass;
pub(crate) mod expert_gain;
pub(crate) mod gram;
pub(crate) mod key_margin;
pub(crate) mod log_risk;
pub(crate) mod payload;
pub(crate) mod quadratic;
pub(crate) mod selection;
pub(crate) mod teaching;

use super::*;
use fixture::{
    pressure_token, PRESSURE_CUE, PRESSURE_LEVELS, PRESSURE_Q, PRESSURE_READ, PRESSURE_VOCAB as V,
};

const N: usize = 16;
const RMS_DAMPING: f64 = 1. / 256.;
const SINGLES: [&str; 3] = ["axis", "tangent", "poincare"];

#[derive(Clone, Copy, PartialEq, Eq)]
enum Update {
    Plain,
    Rms,
    SlopeRms,
    Continue,
    KeyOnly,
}

fn selector_arm(arm: &str) -> (&str, Update) {
    if let Some(basis) = arm.strip_suffix("_key_only") {
        (basis, Update::KeyOnly)
    } else if let Some(basis) = arm.strip_suffix("_continue") {
        (basis, Update::Continue)
    } else if let Some(basis) = arm.strip_suffix("_slope_rms") {
        (basis, Update::SlopeRms)
    } else if let Some(basis) = arm.strip_suffix("_rms") {
        (basis, Update::Rms)
    } else {
        (arm, Update::Plain)
    }
}

struct Study {
    schema: &'static str,
    distance: usize,
    controls: &'static [&'static str],
    candidate: &'static str,
}

impl Study {
    fn selectors(&self) -> impl Iterator<Item = &'static str> {
        self.controls.iter().copied().chain([self.candidate])
    }

    fn trace_steps(&self) -> bool {
        selector_arm(self.candidate).1 != Update::Plain
    }
}

fn rows(distance: usize, reads: std::ops::Range<usize>) -> Vec<Row> {
    let mut out = vec![];
    for r in reads {
        for level in 1..=PRESSURE_LEVELS {
            for a in 0usize..6 {
                for b in 0usize..6 {
                    let d = a.abs_diff(b);
                    if d.min(6 - d) != distance {
                        continue;
                    }
                    // Low three row bits: slot order, stronger role, cue.
                    for swap in [false, true] {
                        for outer_strong in [false, true] {
                            let inner = pressure_token(a, false, level, !outer_strong);
                            let outer = pressure_token(b, true, level, outer_strong);
                            let (x, y) = if swap { (outer, inner) } else { (inner, outer) };
                            out.push([PRESSURE_CUE, x, y, PRESSURE_READ + r, a]);
                            out.push([PRESSURE_CUE + 1, x, y, PRESSURE_READ + r, b]);
                        }
                    }
                }
            }
        }
    }
    out
}

// Transpose slot order and stronger role. Conditioned on read, pressure,
// assignment and cue, each stronger role gets each donor sign equally often.
fn donor(i: usize) -> usize {
    (i & !6) | ((i & 4) >> 1) | ((i & 2) << 1)
}

type Snapshot = (Vec<u8>, String);

struct Trial {
    seed: u64,
    experts: Vec<Snapshot>,
    selectors: Vec<Snapshot>,
    fit: Value,
}

fn train(
    model: &NativeCausalLm,
    data: &[Row],
    order: &Order,
    study: &Study,
) -> CausalLmResult<Trial> {
    let (experts, history) = fit_experts(model, data, order, N)?;
    let [a, b, c] = &experts;
    let zero = a.blend(b, c, vec![0.; a.blend_parameter_count()?])?;
    let mut fits = serde_json::Map::new();
    let mut selectors: Vec<Snapshot> = vec![];
    for arm in study.selectors() {
        let (basis, update) = selector_arm(arm);
        let parent = if matches!(update, Update::Continue | Update::KeyOnly) {
            Some(adapter::restore_anchor(model, &selectors)?)
        } else {
            None
        };
        let start = parent.as_ref().unwrap_or(&zero);
        let mut policy = match basis {
            "key_tilt" => start.with_key_tilt(),
            "signed" | "magnitude" => start.with_key_residual(&[0.; 3], basis == "magnitude")?,
            "static" | "radial" => start.clone(),
            _ => return Err("unknown pressure selector".into()),
        };
        let initial = parent.as_ref().map(|_| policy.parameters().to_vec());
        let mut losses = vec![];
        let mut steps = vec![];
        for indices in order.indices.chunks_exact(N) {
            let (ids, _) = batch(data, indices);
            let loss = policy.paired_loss_gradients(&ids, [N, 5], PAIR)?;
            losses.push(loss.loss);
            policy = match update {
                Update::Rms => loss.step_rms_at_distance(STEP, RMS_DAMPING)?,
                Update::SlopeRms => loss.step_slope_rms_at_distance(STEP, RMS_DAMPING)?,
                Update::Plain | Update::Continue => loss.step_at_distance(STEP, arm == "static")?,
                Update::KeyOnly => {
                    let next = loss.step_key_residual_at_distance(STEP)?;
                    adapter::check_frozen(&next, start)?;
                    next
                }
            };
            if study.trace_steps() {
                let mut record = json!({
                    "mean_squares":loss.feature_mean_squares(),
                    "gradient":loss.gradients(),
                    "after":policy.parameters()
                });
                if update == Update::SlopeRms {
                    // Same pre-step weights and gradient, not the diverging plain trajectory.
                    let plain = loss.step_at_distance(STEP, false)?;
                    if plain
                        .parameters()
                        .iter()
                        .zip(policy.parameters())
                        .step_by(3)
                        .any(|(a, b)| a.to_bits() != b.to_bits())
                    {
                        return Err("slope update changed an intercept".into());
                    }
                    record["same_loss_plain"] = json!(plain.parameters());
                }
                steps.push(record);
            }
        }
        let mut fit = json!({"losses":losses,"parameters":policy.parameters()});
        if let Some(initial) = initial {
            fit["initial"] = json!(initial);
            fit["parent_id"] = json!(selectors[0].1);
        }
        if study.trace_steps() {
            fit["steps"] = Value::Array(steps);
        }
        fits.insert(arm.into(), fit);
        selectors.push(policy.checkpoint()?);
    }
    Ok(Trial {
        seed: order.seed,
        experts: experts
            .iter()
            .map(QueryGeometryRouter::checkpoint)
            .collect::<CausalLmResult<_>>()?,
        selectors,
        fit: json!({"experts":history,"selectors":fits}),
    })
}

// In this single-layer decoder only the final query affects the final logits.
// Constant log-weights therefore isolate a routing intervention at that read.
// This is an offline control, never a deployment API.
fn replay(
    policy: &QueryGeometryBlend,
    original: &BlendRead,
    test: &[Row],
    permute: bool,
) -> CausalLmResult<BlendRead> {
    let [a, b, c] = policy.experts();
    let source = |i| if permute { donor(i) } else { i };
    let read = read_blend::<V>(test, |i, prompt| {
        let weights = original.weights[source(i)];
        let params = weights.into_iter().flat_map(|w| [w.ln(), 0.]).collect();
        a.blend(b, c, params)?.forward(prompt, [1, 4], true)
    })?;
    for (i, w) in read.weights.iter().enumerate() {
        if w.iter()
            .zip(original.weights[source(i)])
            .any(|(&x, y)| (x - y).abs() > 1e-6)
        {
            return Err("donor weights changed during replay".into());
        }
        if !permute {
            let expected = &original.predictions[i];
            let got = &read.predictions[i];
            let wins = |p: &score::Prediction| p.logits[test[i][4]] > p.logits[test[i ^ 1][4]];
            if got
                .logits
                .iter()
                .zip(&expected.logits)
                .any(|(x, y)| (x - y).abs() > 1e-5)
                || wins(got) != wins(expected)
                || (got.margin > 0.) != (expected.margin > 0.)
            {
                return Err("identity replay changed the read".into());
            }
        }
    }
    Ok(read)
}

impl Trial {
    fn evaluate(
        self,
        model: &NativeCausalLm,
        test: &[Row],
        study: &Study,
    ) -> CausalLmResult<Value> {
        let mut reads = serde_json::Map::new();
        let mut pins = serde_json::Map::new();
        for (arm, (bytes, id)) in SINGLES.into_iter().zip(self.experts) {
            let gate = model.restore_query_geometry(&bytes, &id)?;
            let p = score::predictions_for::<V, 5>(model, Some(&gate), test)?;
            reads.insert(arm.into(), pair_summary(p, test));
            pins.insert(arm.into(), id.into());
        }
        for (arm, (bytes, id)) in study.selectors().zip(self.selectors) {
            let gate = model.restore_query_blend(&bytes, &id)?;
            let expected = match selector_arm(arm).0 {
                "static" => "radial",
                "signed" => "radial_key_tilt",
                "magnitude" => "radial_key_magnitude",
                other => other,
            };
            if gate.feature_kind() != expected {
                return Err("selector feature changed on restore".into());
            }
            if selector_arm(arm).1 == Update::KeyOnly {
                let (_, radial_id) = gate.without_key_residual()?.checkpoint()?;
                if pins["radial"] != radial_id {
                    return Err("key-only checkpoint lost its radial parent".into());
                }
            }
            for (name, expert) in SINGLES.into_iter().zip(gate.experts()) {
                if pins[name] != expert.checkpoint()?.1 {
                    return Err("selector expert changed on restore".into());
                }
            }
            let actual = read_blend::<V>(test, |_, prompt| gate.forward(prompt, [1, 4], true))?;
            if arm == study.candidate {
                for (name, permute) in [("identity", false), ("permuted", true)] {
                    reads.insert(
                        name.into(),
                        replay(&gate, &actual, test, permute)?.summary(test),
                    );
                }
            }
            reads.insert(arm.into(), actual.summary(test));
            pins.insert(arm.into(), id.into());
        }
        let count = |arm: &str| reads[arm]["both_pair"].as_u64().expect("pair count");
        let beats = |arm| count(study.candidate) > count(arm);
        Ok(json!({
            "seed":self.seed,"fit":self.fit,"checkpoint_ids":pins,
            "beats_controls":study.controls.iter().copied().all(beats) && beats("permuted"),
            "beats_singles":SINGLES.into_iter().all(beats),
            "reads":reads
        }))
    }
}

pub fn report(run: bool) -> CausalLmResult<Value> {
    compare(
        run,
        Study {
            schema: "st.query_key_pressure.v1",
            distance: 3,
            controls: &["static", "radial"],
            candidate: "key_tilt",
        },
    )
}

pub fn residual_report(run: bool) -> CausalLmResult<Value> {
    compare(
        run,
        Study {
            schema: "st.query_key_residual.v1",
            distance: 2,
            controls: &["radial", "magnitude"],
            candidate: "signed",
        },
    )
}

pub fn rms_report(run: bool) -> CausalLmResult<Value> {
    compare(
        run,
        Study {
            schema: "st.query_selector_rms.v1",
            distance: 2,
            controls: &[
                "radial",
                "magnitude",
                "signed",
                "radial_rms",
                "magnitude_rms",
            ],
            candidate: "signed_rms",
        },
    )
}

pub fn slope_report(run: bool) -> CausalLmResult<Value> {
    compare(
        run,
        Study {
            schema: "st.query_selector_slope.v1",
            distance: 2,
            controls: &[
                "radial",
                "magnitude",
                "signed",
                "radial_rms",
                "magnitude_rms",
                "signed_rms",
                "magnitude_slope_rms",
            ],
            candidate: "signed_slope_rms",
        },
    )
}

fn compare(run: bool, study: Study) -> CausalLmResult<Value> {
    let (model, config_json, archive) = fixture::pressure_decoder()?;
    let train_rows = rows(1, 0..2);
    let test = rows(study.distance, 2..PRESSURE_Q.len());
    let selectors: Vec<_> = study.selectors().collect();
    let candidate = study.candidate;
    let controls = study.controls.join(", ");
    let orders = orders(train_rows.len());
    let cfg = config(DECAY);
    let mut out = json!({"plan":{
        "schema":study.schema,"config":config_json,"archive_sha256":archive,
        "cue_base":PRESSURE_CUE,"read_base":PRESSURE_READ,"q":PRESSURE_Q,
        "key_base":32,"max_pressure":PRESSURE_LEVELS,"train":train_rows,"test":test,
        "donors":(0..test.len()).map(donor).collect::<Vec<_>>(),
        "orders":orders,"batch":N,"pair_mix":PAIR,"step":STEP,"initial":"zeros",
        "basis":BASES.map(|b|b.key()),"layer":cfg.layer,"decay":cfg.decay,
        "radius":cfg.radius,"curvature":cfg.curvature,
        "raw_gain":BASES.into_iter().map(|b|calibrated(b).map(|c|c.raw_gain)).collect::<CausalLmResult<Vec<_>>>()?,
        "singles":SINGLES,"selectors":selectors,"replays":["identity","permuted"],
        "updates":orders.len()*(SINGLES.len()+selectors.len())*train_rows.len()/N,
        "predictions":(1+orders.len()*(SINGLES.len()+selectors.len()+2))*test.len(),
        "primary":format!("{candidate} strictly beats {controls} and permuted on both_pair in every order"),
        "secondary":format!("{candidate} strictly beats all three singles on both_pair in every order"),
        "identity":"logits within 1e-5, weights within 1e-6, unchanged strict wins per row"
    }});
    if selector_arm(candidate).1 == Update::KeyOnly {
        adapter::describe(&mut out["plan"]);
    } else if study.trace_steps() {
        out["plan"]["rms_damping"] = json!(RMS_DAMPING);
        let using = |update| {
            study
                .selectors()
                .filter(|s| selector_arm(s).1 == update)
                .collect::<Vec<_>>()
        };
        out["plan"]["rms_selectors"] = json!(using(Update::Rms));
        if selector_arm(candidate).1 == Update::SlopeRms {
            out["plan"]["slope_rms_selectors"] = json!(using(Update::SlopeRms));
        }
    }
    if run {
        let trials = orders
            .iter()
            .map(|o| train(&model, &train_rows, o, &study))
            .collect::<CausalLmResult<Vec<_>>>()?;
        let ordinary = score::predictions_for::<V, 5>(&model, None, &test)?;
        out["ordinary"] = pair_summary(ordinary, &test);
        let results = trials
            .into_iter()
            .map(|t| t.evaluate(&model, &test, &study))
            .collect::<CausalLmResult<Vec<_>>>()?;
        out["primary_pass"] = json!(results.iter().all(|t| t["beats_controls"] == true));
        out["beats_singles"] = json!(results.iter().all(|t| t["beats_singles"] == true));
        out["trials"] = json!(results);
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeSet;

    #[test]
    fn slope_plan_preserves_rms_controls_and_adds_only_dual_arms() -> CausalLmResult<()> {
        let old = rms_report(false)?;
        let new = slope_report(false)?;
        assert!(new.get("ordinary").is_none() && new.get("trials").is_none());
        let p = &new["plan"];
        for key in [
            "archive_sha256",
            "train",
            "test",
            "donors",
            "orders",
            "step",
            "batch",
            "pair_mix",
            "rms_damping",
            "rms_selectors",
        ] {
            assert_eq!(p[key], old["plan"][key]);
        }
        assert_eq!(p["updates"], 1584);
        assert_eq!(p["predictions"], 46080);
        assert_eq!(
            p["slope_rms_selectors"],
            json!(["magnitude_slope_rms", "signed_slope_rms"])
        );
        let expected = old["plan"]["selectors"]
            .as_array()
            .unwrap()
            .iter()
            .chain(p["slope_rms_selectors"].as_array().unwrap())
            .collect::<Vec<_>>();
        assert_eq!(p["selectors"], json!(expected));
        Ok(())
    }

    #[test]
    fn rms_pairs_each_selector_with_the_same_raw_training_problem() -> CausalLmResult<()> {
        let old = residual_report(false)?;
        let rms = rms_report(false)?;
        assert!(rms.get("ordinary").is_none() && rms.get("trials").is_none());
        let p = &rms["plan"];
        for key in [
            "archive_sha256",
            "train",
            "test",
            "donors",
            "orders",
            "step",
            "batch",
            "pair_mix",
        ] {
            assert_eq!(p[key], old["plan"][key]);
        }
        assert_eq!(p["updates"], 1296);
        assert_eq!(p["predictions"], 39168);
        assert_eq!(p["rms_damping"], 1. / 256.);
        assert_eq!(
            p["rms_selectors"],
            json!(["radial_rms", "magnitude_rms", "signed_rms"])
        );
        for i in 0..3 {
            assert_eq!(p["selectors"][i], old["plan"]["selectors"][i]);
            assert_eq!(p["selectors"][3 + i], p["rms_selectors"][i]);
        }
        Ok(())
    }

    #[test]
    fn disjoint_crossed_pairs_and_fixed_budget() -> CausalLmResult<()> {
        let plan = report(false)?;
        let residual = residual_report(false)?;
        for key in [
            "archive_sha256",
            "train",
            "orders",
            "step",
            "batch",
            "pair_mix",
        ] {
            assert_eq!(plan["plan"][key], residual["plan"][key]);
        }
        assert_eq!(
            residual["plan"]["selectors"],
            json!(["radial", "magnitude", "signed"])
        );
        check_plan(plan, 576, 3)?;
        check_plan(residual, 1152, 2)
    }

    fn check_plan(plan: Value, size: usize, distance: usize) -> CausalLmResult<()> {
        assert!(plan.get("ordinary").is_none() && plan.get("trials").is_none());
        let p = &plan["plan"];
        assert_eq!(p["updates"], 864);
        assert_eq!(p["predictions"], 25 * size);
        let donors: Vec<usize> = serde_json::from_value(p["donors"].clone())?;
        assert_eq!(donors, (0..size).map(donor).collect::<Vec<_>>());
        assert_eq!(
            donors.iter().copied().collect::<BTreeSet<_>>(),
            (0..size).collect()
        );
        let mut edges = BTreeSet::new();
        let mut radii = BTreeSet::new();
        for (split, count, dist) in [("train", 768, 1), ("test", size, distance)] {
            let data: Vec<Row> = serde_json::from_value(p[split].clone())?;
            assert_eq!(data.len(), count);
            assert_eq!(
                data.iter().map(|r| &r[..4]).collect::<BTreeSet<_>>().len(),
                count
            );
            let mut here = BTreeSet::new();
            let mut reads = BTreeSet::new();
            for block in data.chunks_exact(8) {
                let [a, b] = [block[0][4], block[1][4]];
                let d = a.abs_diff(b);
                assert_eq!(d.min(6 - d), dist);
                here.insert((a.min(b), a.max(b)));
                reads.insert(block[0][3]);
                let level = (block[0][1] - 6) / 24 + 1;
                let mut exposure = [[0; 2]; 2];
                for (i, pair) in block.chunks_exact(2).enumerate() {
                    let s = i % 2 == 1;
                    let mut slots = [
                        pressure_token(a, false, level, !s),
                        pressure_token(b, true, level, s),
                    ];
                    if i >= 2 {
                        slots.reverse();
                    }
                    for j in 0..2 {
                        assert_eq!(
                            pair[j],
                            [PRESSURE_CUE + j, slots[0], slots[1], block[0][3], [a, b][j]]
                        );
                        let src = donor(2 * i + j);
                        assert_eq!(src % 2, j);
                        assert_eq!(donor(src), 2 * i + j);
                    }
                    exposure[i % 2][donor(2 * i) / 2 % 2] += 1;
                }
                assert_eq!(exposure, [[1; 2]; 2]);
            }
            assert!(edges.is_disjoint(&here) && radii.is_disjoint(&reads));
            edges.extend(here);
            radii.extend(reads);
        }
        Ok(())
    }

    #[test]
    fn identity_replays_the_last_query_and_permutation_changes_weights() -> CausalLmResult<()> {
        let (model, _, _) = fixture::pressure_decoder()?;
        let [a, b, c] = bind(&model, None)?;
        let policy = a
            .blend(&b, &c, vec![0., 3., 0., -3., 0., 0.])?
            .with_key_tilt();
        let data = rows(1, 0..1);
        let cases = &data[..8];
        let read = read_blend::<V>(cases, |_, prompt| policy.forward(prompt, [1, 4], true))?;
        replay(&policy, &read, cases, false)?;
        let changed = replay(&policy, &read, cases, true)?;
        assert!((changed.weights[2][0] - read.weights[2][0]).abs() > 1e-3);
        Ok(())
    }
}
