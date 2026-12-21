// SPDX-License-Identifier: AGPL-3.0-or-later
//! Compare selector objectives on the same matched key-pressure blocks.
use super::*;
use std::io::Read;

const ARMS: [(&str, Option<f64>); 3] = [
    ("language", None),
    ("expert", Some(0.)),
    ("crossed", Some(0.5)),
];

// Keep the shuffled order of inner-strong pairs and attach each one's
// outer-strong counterpart immediately after it, including in the control.
fn block_orders(len: usize) -> Vec<Order> {
    orders(len)
        .into_iter()
        .map(|order| Order {
            seed: order.seed,
            indices: order
                .indices
                .into_iter()
                .filter(|i| i % 4 == 0)
                .flat_map(|i| i..i + 4)
                .collect(),
        })
        .collect()
}

pub fn plan() -> CausalLmResult<Value> {
    let source = adapter::report(false)?;
    let train = rows(1, 0..2).len();
    let test = rows(adapter::study().distance, 2..PRESSURE_Q.len()).len();
    let orders = block_orders(train);
    let per_arm = train * orders.len();
    Ok(json!({"plan":{
        "schema":"st.query_expert_teaching.v1", "source_plan":source["plan"],
        "initial":"radial with zero signed key residual", "orders":orders,
        "arms":ARMS,"batch":N,"pair_mix":PAIR,"step":STEP,
        "updates":per_arm * ARMS.len() / N, "predictions":test * orders.len() * ARMS.len() * 2,
        "language_training_rows":per_arm, "individual_teacher_rows":per_arm * 2 * SINGLES.len(),
        "primary":"selected crossed strictly beats both selected language and selected expert on both_pair in every order"
    }}))
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Direction {
    Plain,
    Diagonal,
    Gram,
}

fn fit(
    start: &QueryGeometryBlend,
    data: &[Row],
    order: &Order,
    contrast: Option<f64>,
    direction: Direction,
    log_offset: Option<f64>,
) -> CausalLmResult<(Snapshot, Value)> {
    if !order.indices.len().is_multiple_of(N) {
        return Err("partial teaching batch".into());
    }
    let mut gate = start.clone();
    let mut steps = vec![];
    for chunk in order.indices.chunks_exact(N) {
        let (ids, _) = batch(data, chunk);
        let loss = match (contrast, log_offset) {
            (None, None) => gate.paired_loss_gradients(&ids, [N, 5], PAIR)?,
            (Some(c), None) => gate.expert_contrast_gradients(&ids, [N, 5], PAIR, c)?,
            (Some(c), Some(eps)) => gate.expert_log_risk_gradients(&ids, [N, 5], PAIR, c, eps)?,
            (None, Some(_)) => return Err("relative risk requires expert teaching".into()),
        };
        gate = match direction {
            Direction::Plain => loss.step_at_distance(STEP, false)?,
            Direction::Diagonal => loss.step_rms_at_distance(STEP, RMS_DAMPING)?,
            Direction::Gram => loss.step_gram_at_distance(STEP, RMS_DAMPING)?,
        };
        let mut step = json!({"loss":loss.loss, "gradient":loss.gradients(),
            "risks":loss.expert_pair_risks(), "mean_squares":loss.feature_mean_squares(),
            "after":gate.parameters()});
        if direction != Direction::Plain {
            step["gram"] = json!(loss.feature_gram());
        }
        steps.push(step);
    }
    let snapshot = gate.checkpoint()?;
    let record = json!({"initial":start.parameters(),"steps":steps,"checkpoint_id":snapshot.1});
    Ok((snapshot, record))
}

pub fn run(reader: impl Read) -> CausalLmResult<Value> {
    compare_arms(reader, plan()?, &ARMS, |_, gate| Ok(gate.clone()))
}

pub(super) fn compare_arms(
    reader: impl Read,
    out: Value,
    objectives: &[(&str, Option<f64>)],
    branch: impl Fn(&str, &QueryGeometryBlend) -> CausalLmResult<QueryGeometryBlend>,
) -> CausalLmResult<Value> {
    compare_steps(reader, out, objectives, branch, |_| Ok(Direction::Plain))
}

pub(super) fn compare_steps(
    reader: impl Read,
    out: Value,
    objectives: &[(&str, Option<f64>)],
    branch: impl Fn(&str, &QueryGeometryBlend) -> CausalLmResult<QueryGeometryBlend>,
    direction: impl Fn(&str) -> CausalLmResult<Direction>,
) -> CausalLmResult<Value> {
    compare_targets(reader, out, objectives, branch, |arm| {
        Ok((direction(arm)?, None))
    })
}

pub(super) fn compare_targets(
    reader: impl Read,
    mut out: Value,
    objectives: &[(&str, Option<f64>)],
    branch: impl Fn(&str, &QueryGeometryBlend) -> CausalLmResult<QueryGeometryBlend>,
    rule: impl Fn(&str) -> CausalLmResult<(Direction, Option<f64>)>,
) -> CausalLmResult<Value> {
    let restored = selection::restore(reader)?;
    let train = rows(1, 0..2);
    let mut saved = Vec::new();
    for (trial, order) in restored.into_iter().zip(block_orders(train.len())) {
        let Some(("radial", anchor)) = trial.policies.first() else {
            return Err("expected radial anchor".into());
        };
        let start = anchor.with_key_residual(&[0.; 3], false)?;
        let mut arms = Vec::new();
        for &(arm, contrast) in objectives {
            let gate = branch(arm, &start)?;
            let (direction, offset) = rule(arm)?;
            let (snapshot, record) = fit(&gate, &train, &order, contrast, direction, offset)?;
            arms.push((arm, snapshot, record));
        }
        saved.push((trial.seed, trial.checkpoint_ids, arms));
    }

    // Finish all training before a single test prediction. Restore the exact
    // same trained policy for both reads and check every frozen expert.
    let (model, _, _) = fixture::pressure_decoder()?;
    let test = rows(adapter::study().distance, 2..PRESSURE_Q.len());
    let mut trials = Vec::new();
    for (seed, ids, saved_arms) in saved {
        let mut arms = serde_json::Map::new();
        for (arm, (bytes, id), mut record) in saved_arms {
            let gate = model.restore_query_blend(&bytes, &id)?;
            for (name, expert) in SINGLES.into_iter().zip(gate.experts()) {
                if ids[name] != expert.checkpoint()?.1 {
                    return Err("teaching changed an expert".into());
                }
            }
            record["soft"] =
                read_blend::<V>(&test, |_, prompt| gate.forward(prompt, [1, 4], true))?
                    .summary(&test);
            record["selected"] =
                read_blend::<V>(&test, |_, prompt| gate.forward_top1(prompt, [1, 4], true))?
                    .summary(&test);
            arms.insert(arm.into(), record);
        }
        trials.push(json!({"seed":seed, "checkpoint_ids":ids, "arms":arms}));
    }
    out["trials"] = Value::Array(trials);
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn matched_orders_cover_the_same_rows_and_opposite_key_roles() -> CausalLmResult<()> {
        let p = plan()?;
        let train = rows(1, 0..2);
        assert!(p.get("trials").is_none());
        assert_eq!(p["plan"]["source_plan"]["train"], json!(train));
        assert_eq!(p["plan"]["updates"], 432);
        assert_eq!(p["plan"]["predictions"], 20736);
        for mut order in block_orders(train.len()) {
            for ids in order.indices.chunks_exact(4) {
                for cue in 0..2 {
                    let a = train[ids[cue]];
                    let b = train[ids[cue + 2]];
                    assert_eq!(a[0], PRESSURE_CUE + cue);
                    assert_eq!(a[0], b[0]);
                    assert_eq!(a[3..], b[3..]);
                    assert_eq!(a[1].abs_diff(b[1]), 12);
                    assert_eq!(a[2].abs_diff(b[2]), 12);
                    assert_ne!(a[1] > b[1], a[2] > b[2]);
                }
            }
            order.indices.sort_unstable();
            assert!(order.indices.into_iter().eq(0..train.len()));
        }
        Ok(())
    }
}
