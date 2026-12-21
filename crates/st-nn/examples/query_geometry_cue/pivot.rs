// SPDX-License-Identifier: AGPL-3.0-or-later
//! Separate the calibration point from its mobility, at equal gate travel.
use super::*;
use balance::{Comparison, Fit, BASES, INIT, KEEP};
use fixture::{METRIC_VOCAB, PIVOT_VOCAB};
use st_nn::causal_lm::QueryScoreBasis as Basis;

const DISTANCE: f64 = 1. / 32.;
const SLOW: f64 = 1. / 40.;
const SEEDS: [u64; 3] = [71, 109, 157];
const POLICIES: [&str; 2] = ["shuffle", "profile"];

#[derive(Clone, Copy, Serialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
enum Rule {
    BatchFree,
    BatchSlow,
    PivotFree,
    PivotSlow,
    PivotLocked,
}
const RULES: [Rule; 5] = [
    Rule::BatchFree,
    Rule::BatchSlow,
    Rule::PivotFree,
    Rule::PivotSlow,
    Rule::PivotLocked,
];

#[derive(Serialize)]
struct Run {
    policy: &'static str,
    rule: Rule,
    #[serde(flatten)]
    fit: Fit,
    pivot_logits: Vec<f64>,
    slope_reversals: usize,
    endpoint_l2: f64,
    positive_ray_endpoint_gap: f64,
    positive_ray_path_matches: usize,
}

fn train_gate(
    data: &Comparison<'_, PIVOT_VOCAB>,
    order: &Order,
    policy: &'static str,
    basis: Basis,
    rule: Rule,
    pivot: &[f64],
) -> CausalLmResult<Run> {
    let mut pivot_logits = Vec::new();
    let mut slope_reversals = 0;
    let mut previous = 0.;
    let mut endpoint_l2 = 0.;
    // Null trajectory: always take the positive slope direction. Neither
    // the loss nor its gradients enter this counterfactual parameter path.
    let dw = DISTANCE / pivot[0].hypot(1.);
    let increment = [-pivot[0] * dw, dw];
    let mut ray = INIT;
    let mut positive_ray_path_matches = 0;
    let mut positive_ray_endpoint_gap = 0.;
    let fit = data.compare_with(order, basis, true, |_, gate, loss| {
        let next = match rule {
            Rule::BatchFree => loss.step_centered_at_distance(DISTANCE)?,
            // The common multiplier 1/SLOW cancels under global normalization.
            Rule::BatchSlow => loss.step_variance_at_distance(DISTANCE, SLOW, Some(0.))?,
            Rule::PivotFree => loss.step_pivot_at_distance(DISTANCE, pivot, 1.)?,
            Rule::PivotSlow => loss.step_pivot_at_distance(DISTANCE, pivot, SLOW)?,
            Rule::PivotLocked => loss.step_pivot_at_distance(DISTANCE, pivot, 0.)?,
        };
        pivot_logits.push(next.pivot_logits(pivot)?[0]);
        let p = next.parameters();
        for (v, d) in ray.iter_mut().zip(increment) {
            *v = (f64::from(*v) + d) as f32;
        }
        positive_ray_path_matches += usize::from(p == ray);
        positive_ray_endpoint_gap =
            (f64::from(p[0]) - f64::from(ray[0])).hypot(f64::from(p[1]) - f64::from(ray[1]));
        let delta = f64::from(p[1]) - f64::from(gate.parameters()[1]);
        if delta != 0. {
            slope_reversals += usize::from(previous * delta < 0.);
            previous = delta;
        }
        endpoint_l2 = f64::from(p[0]).hypot(f64::from(p[1]));
        Ok(next)
    })?;
    Ok(Run {
        policy,
        rule,
        fit,
        pivot_logits,
        slope_reversals,
        endpoint_l2,
        positive_ray_endpoint_gap,
        positive_ray_path_matches,
    })
}

fn contrast(a: [f64; 3], b: [f64; 3]) -> serde_json::Value {
    let worst = |x: [f64; 3]| x.into_iter().fold(f64::INFINITY, f64::min);
    let paired = [0, 1, 2].map(|i| a[i] - b[i]);
    json!({"difference_of_minima":worst(a)-worst(b),"paired":paired})
}

fn summarize(fits: &[Run]) -> Vec<serde_json::Value> {
    let mut out = Vec::new();
    for policy in POLICIES {
        for basis in BASES.map(Basis::key) {
            let mut arms = Vec::new();
            let [bf, bs, pf, ps, lock] = RULES.map(|rule| {
                let runs: Vec<_> = fits
                    .iter()
                    .filter(|r| r.policy == policy && r.fit.basis == basis && r.rule == rule)
                    .collect();
                assert!(runs.iter().map(|r| r.fit.seed).eq(SEEDS));
                let margins = [0, 1, 2].map(|i| {
                    let f = &runs[i].fit;
                    f.original.min_margin.min(f.transfer.min_margin)
                });
                let peak = runs
                    .iter()
                    .flat_map(|r| &r.pivot_logits)
                    .map(|v| v.abs())
                    .fold(0., f64::max);
                let group: Vec<_> = runs.iter().map(|r| &r.fit).collect();
                arms.push(json!({"rule":rule,"margins":margins,
                    "behavior_pass":group.iter().all(|f|f.behavior_pass),
                    "threshold_spread":balance::spread(&group),"peak_abs_pivot_logit":peak}));
                margins
            });
            let min = |a: [f64; 3]| a.into_iter().fold(f64::INFINITY, f64::min);
            out.push(
                json!({"policy":policy,"basis":basis,"seeds":SEEDS,"arms":arms,
                "locked_minus_batch_slow":contrast(lock,bs),
                "locked_minus_pivot_slow":contrast(lock,ps),
                "pivot_minus_batch_slow":contrast(ps,bs),
                "pivot_minus_batch_free":contrast(pf,bf),
                "lock_pass":min(lock)>min(bs) && min(lock)>min(ps)}),
            );
        }
    }
    out
}

pub fn report(run: bool) -> CausalLmResult<serde_json::Value> {
    let (model, arch, digest) = fixture::pivot_decoder(false)?;
    let (other, arch2, changed) = fixture::pivot_decoder(true)?;
    assert_eq!(arch, arch2);
    assert_ne!(digest, changed);
    let (train, test) = fixture::rows();
    let train = balance::trials_for(&train, METRIC_VOCAB..PIVOT_VOCAB);
    let test = balance::trials_for(&test, METRIC_VOCAB..PIVOT_VOCAB);
    let schedules = SEEDS.map(|seed| Order {
        seed,
        indices: strata::permute(train.len(), seed),
    });
    let gate = angle::bind(&model, BASES[0], KEEP, &INIT)?;
    let cfg = gate.config();
    let fits_count = SEEDS.len() * POLICIES.len() * BASES.len() * RULES.len();
    let mut out = json!({"plan":{
        "config":arch,"archive_sha256":[digest,changed],"train":train,"test":test,
        "schedules":schedules,"policies":POLICIES,"rules":RULES,"batch":BATCH,
        "distance":DISTANCE,"slow":SLOW,"epochs":1,"decay":KEEP,"short_decay":0,
        "layer":cfg.layer,"curvature":cfg.curvature,"radius":cfg.radius,"raw_gain":cfg.raw_gain,
        "innovation_energy":true,"bases":BASES.map(Basis::key),"initial_parameters":INIT,
        "updates":fits_count*(train.len()/BATCH),"predictions":(3*fits_count+2)*test.len(),
        "profiles":train.len(),"profile_chunk":strata::CHUNK,"pivot_rows":train.len()
    }});
    if !run {
        return Ok(out);
    }
    let prompts: Vec<_> = train
        .iter()
        .map(|&[a, x, y, b, r, _]| [a, x, y, b, r])
        .collect();
    let profiles = strata::profile(&gate, &prompts, &schedules[0].indices)?;
    let pivot = gate.prefix_pivot(prompts.as_flattened(), [prompts.len(), 5])?;
    let mean = profiles.iter().map(|&x| f64::from(x)).sum::<f64>() / profiles.len() as f64;
    if pivot != [mean] {
        return Err("prefix pivot disagrees with the chunked one-head profiles".into());
    }
    out["pivot"] = json!(pivot);
    out["profiles"] = json!(profiles);
    let mut realized = Vec::new();
    for shuffle in schedules {
        let values: Vec<_> = shuffle.indices.iter().map(|&i| profiles[i]).collect();
        let priority = QueryGeometryRouter::energy_batch_order(&values, BATCH)?;
        let profile = Order {
            seed: shuffle.seed,
            indices: priority.into_iter().map(|i| shuffle.indices[i]).collect(),
        };
        realized.extend(POLICIES.into_iter().zip([shuffle, profile]));
    }
    out["realized"] = json!(realized);
    let data = Comparison::<PIVOT_VOCAB> {
        model: &model,
        other: &other,
        train: &train,
        test: &test,
    };
    out["ordinary"] = data.ordinary()?;
    let mut fits = Vec::with_capacity(fits_count);
    for (policy, order) in realized {
        for basis in BASES {
            for rule in RULES {
                match train_gate(&data, &order, policy, basis, rule, &pivot) {
                    Ok(r) => fits.push(r),
                    Err(e) => {
                        out["failure"] = json!({"seed":order.seed,"policy":policy,
                            "basis":basis.key(),"rule":rule,"error":e.to_string()});
                        out["status"] = json!("incomplete");
                        out["summary"] = serde_json::Value::Null;
                        out["fits"] = serde_json::to_value(fits)?;
                        return Ok(out);
                    }
                }
            }
        }
    }
    out["status"] = json!("complete");
    out["summary"] = json!(summarize(&fits));
    out["fits"] = serde_json::to_value(fits)?;
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn paired_and_worst_case_are_not_interchangeable() {
        let c = contrast([2., 3., 4.], [5., 6., 1.]);
        assert_eq!(c["difference_of_minima"], 1.);
        assert_eq!(c["paired"], json!([-3., -3., 3.]));
    }

    #[test]
    fn plan_keeps_calibration_out_of_evaluation() -> CausalLmResult<()> {
        let out = report(false)?;
        let plan = &out["plan"];
        assert_eq!(plan["pivot_rows"], 768);
        assert_eq!(plan["updates"], 11520);
        assert_eq!(plan["predictions"], 34944);
        assert!(out.get("pivot").is_none());
        assert!(out.get("fits").is_none());
        Ok(())
    }
}
