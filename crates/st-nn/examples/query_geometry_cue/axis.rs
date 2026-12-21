// SPDX-License-Identifier: AGPL-3.0-or-later
//! Same history, matched training, different source score basis. Only
//! positive gaps are used here, never the original four-token prompts.
use super::*;
use fixture::READ;

fn spaced<const N: usize>(rows: &[Row]) -> Vec<[usize; N]> {
    assert!(N > 5);
    rows.iter()
        .map(|&[cue, a, b, read, answer]| {
            let mut out = [READ; N];
            out[0] = cue;
            out[N - 4..].copy_from_slice(&[a, b, read, answer]);
            out
        })
        .collect()
}

#[derive(Serialize)]
struct Gap {
    retained: Evaluation,
    previous_only: Evaluation,
    min_retained_margin: f64,
    retention_nll_gain: f64,
    passed: bool,
}

fn compare<const N: usize>(
    model: &NativeCausalLm,
    trained: &QueryGeometryRouter,
    short: &QueryGeometryRouter,
    rows: &[[usize; N]],
) -> CausalLmResult<Gap> {
    assert_eq!(trained.parameters(), short.parameters());
    assert_eq!(trained.source_axis(), short.source_axis());
    let retained = evaluate(model, Some(trained), rows)?;
    let previous_only = evaluate(model, Some(short), rows)?;
    let passed = retained.complete_pairs >= 10
        && retained.min_inner_advantage().is_some_and(|v| v > 0.)
        && previous_only.complete_pairs == 0
        && previous_only.max_cue_logit_delta == 0.;
    Ok(Gap {
        min_retained_margin: retained.min_margin(),
        retention_nll_gain: previous_only.mean_nll - retained.mean_nll,
        retained,
        previous_only,
        passed,
    })
}

fn gate(
    model: &NativeCausalLm,
    params: Vec<f32>,
    decay: f32,
    axis: Option<usize>,
) -> CausalLmResult<QueryGeometryRouter> {
    let router = model.query_geometry(config(decay), params)?;
    match axis {
        None => Ok(router),
        Some(i) => router.with_signed_source_axis(i),
    }
}

pub fn report(score: bool) -> CausalLmResult<serde_json::Value> {
    let (model, data) = fixture::build_with_seeds([29, 53, 83])?;
    let train = spaced::<6>(&data.train);
    let primary = spaced::<6>(&data.test);
    let transfer = spaced::<8>(&data.test);
    let initial = vec![0.; WIDTH + 1];
    let cfg = config(DECAY);
    let mut out = json!({"plan":{
        "config":data.config, "archive_sha256":data.archive_sha256,
        "train":train,"gap_1":primary,"gap_3":transfer,"orders":data.orders,
        "batch":BATCH,"epochs":1,"rate":RATE,"layer":cfg.layer,
        "decay":DECAY,"short_decay":0,"raw_gain":cfg.raw_gain,
        "curvature":cfg.curvature,"radius":cfg.radius,
        "initial_parameters":initial, "source_axes":[null,0],
        "updates":144,"predictions":576
    }});
    if !score {
        return Ok(out);
    }

    let mut arms = Vec::new();
    for axis in [None, Some(0)] {
        let mut orders = Vec::new();
        let mut passed = [true; 2];
        for order in &data.orders {
            let start = gate(&model, initial.clone(), DECAY, axis)?;
            let (trained, losses) = fit(start, &train, order, false)?;
            let short = gate(&model, trained.parameters().to_vec(), 0., axis)?;
            let a = compare(&model, &trained, &short, &primary)?;
            let b = compare(&model, &trained, &short, &transfer)?;
            passed[0] &= a.passed;
            passed[1] &= b.passed;
            orders.push(json!({
                "seed":order.seed,"train_losses":losses,
                "parameters":trained.parameters(),"gap_1":a,"gap_3":b
            }));
        }
        arms.push(json!({
            "source_axis":axis,"orders":orders,
            "primary_passed":passed[0],"transfer_passed":passed[1]
        }));
    }
    out["arms"] = serde_json::Value::Array(arms);
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn changing_the_gap_preserves_cues_and_shifts_only_answer_labels() {
        let rows = [[18, 6, 13, 20, 0], [19, 6, 13, 20, 1]];
        let train = spaced::<6>(&rows);
        assert_eq!(train[0], [18, 20, 6, 13, 20, 0]);
        let (ids, labels) = batch(&train, &[1, 0]);
        assert_eq!(ids, [19, 20, 6, 13, 20, 1, 18, 20, 6, 13, 20, 0]);
        assert_eq!(
            labels,
            [-100, -100, -100, -100, -100, 1, -100, -100, -100, -100, -100, 0]
        );
        let transfer = spaced::<8>(&rows);
        assert_eq!(transfer[1], [19, 20, 20, 20, 6, 13, 20, 1]);
    }
}
