// SPDX-License-Identifier: AGPL-3.0-or-later
//! Does local feature variance help beyond a generic change of slope gain?
use super::*;
use balance::{Comparison, Fit, BASES, INIT, KEEP};
use fixture::{METRIC_VOCAB, TILT_VOCAB};
use st_nn::causal_lm::QueryScoreBasis as Basis;

const DISTANCE: f64 = 1. / 32.;
const DAMPING: f64 = 1. / 64.;
const POLICIES: [&str; 2] = ["shuffle", "profile"];
const SEEDS: [u64; 3] = [61, 103, 149];

#[derive(Clone, Copy, Serialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
enum Rule {
    Plain,
    Centered,
    Fixed,
    Rotated,
    Local,
}
const RULES: [Rule; 5] = [
    Rule::Plain,
    Rule::Centered,
    Rule::Fixed,
    Rule::Rotated,
    Rule::Local,
];

#[derive(Serialize)]
struct Schedule {
    policy: &'static str,
    #[serde(flatten)]
    order: Order,
    variances: Vec<f64>,
    fixed_variance: f64,
}

impl Schedule {
    fn new(policy: &'static str, order: Order, profiles: &[f32]) -> CausalLmResult<Self> {
        let variances: Vec<_> = order
            .indices
            .chunks_exact(BATCH)
            .map(|rows| {
                let values = rows.iter().map(|&i| f64::from(profiles[i]));
                let mean = values.clone().sum::<f64>() / BATCH as f64;
                values.map(|x| (x - mean).powi(2)).sum::<f64>() / BATCH as f64
            })
            .collect();
        let n = variances.len();
        if order.indices.len() != profiles.len()
            || n * BATCH != profiles.len()
            || n % 2 != 0
            || !variances
                .iter()
                .zip(variances.iter().skip(n / 2))
                .any(|(a, b)| (a - b).abs() > 1e-6)
        {
            return Err("rotation needs distinct halves of complete batches".into());
        }
        // Match the average multiplier, not the average denominator.
        let mean_gain = variances.iter().map(|&v| 1. / (v + DAMPING)).sum::<f64>() / n as f64;
        Ok(Self {
            policy,
            order,
            variances,
            fixed_variance: mean_gain.recip() - DAMPING,
        })
    }

    fn reference(&self, rule: Rule, i: usize) -> Option<f64> {
        let n = self.variances.len();
        match rule {
            Rule::Fixed => Some(self.fixed_variance),
            Rule::Rotated => Some(self.variances[(i + n / 2) % n]),
            _ => None,
        }
    }
}

#[derive(Serialize)]
struct Motion {
    variance: f64,
    distance: f64,
    gradient_dot_step: f64,
}

#[derive(Serialize)]
struct Run {
    policy: &'static str,
    rule: Rule,
    #[serde(flatten)]
    fit: Fit,
    motion: Vec<Motion>,
    endpoint_l2: f64,
}

fn train_gate(
    comparison: &Comparison<'_, METRIC_VOCAB>,
    schedule: &Schedule,
    basis: Basis,
    rule: Rule,
) -> CausalLmResult<Run> {
    let mut motion = Vec::new();
    let mut endpoint_l2 = 0.;
    let fit = comparison.compare_with(
        &schedule.order,
        basis,
        rule != Rule::Plain,
        |i, gate, loss| {
            let variance = loss.feature_variances()[0];
            if !variance.is_finite() || (variance - schedule.variances[i]).abs() > 1e-6 {
                return Err(
                    "active feature dispersion differs from frozen training profiles".into(),
                );
            }
            let next = match rule {
                Rule::Plain => loss.step_at_distance(DISTANCE)?,
                Rule::Centered => loss.step_centered_at_distance(DISTANCE)?,
                _ => {
                    loss.step_variance_at_distance(DISTANCE, DAMPING, schedule.reference(rule, i))?
                }
            };
            let p = next.parameters();
            let delta = |i: usize| f64::from(p[i]) - f64::from(gate.parameters()[i]);
            let gradient_dot_step = loss
                .gradients()
                .iter()
                .enumerate()
                .map(|(i, &g)| f64::from(g) * delta(i))
                .sum();
            motion.push(Motion {
                variance,
                distance: delta(0).hypot(delta(1)),
                gradient_dot_step,
            });
            endpoint_l2 = f64::from(p[0]).hypot(f64::from(p[1]));
            Ok(next)
        },
    )?;
    Ok(Run {
        policy: schedule.policy,
        rule,
        fit,
        motion,
        endpoint_l2,
    })
}

fn paired(local: &[f64; 3], control: &[f64; 3]) -> [f64; 3] {
    std::array::from_fn(|i| local[i] - control[i])
}

fn summary(runs: &[Run]) -> Vec<serde_json::Value> {
    let mut out = Vec::new();
    for policy in POLICIES {
        for basis in BASES.map(Basis::key) {
            let mut worst = [0.; 5];
            let mut by_seed = [[0.; 3]; 5];
            let mut arms = Vec::new();
            for (i, rule) in RULES.into_iter().enumerate() {
                let fits: Vec<_> = runs
                    .iter()
                    .filter(|r| r.rule == rule && r.policy == policy && r.fit.basis == basis)
                    .map(|r| &r.fit)
                    .collect();
                assert!(fits.iter().map(|f| f.seed).eq(SEEDS));
                let margins: Vec<_> = fits
                    .iter()
                    .map(|f| f.original.min_margin.min(f.transfer.min_margin))
                    .collect();
                by_seed[i].copy_from_slice(&margins);
                worst[i] = margins.iter().copied().fold(f64::INFINITY, f64::min);
                arms.push(json!({"rule":rule,"margins":margins,"worst_margin":worst[i],
                    "behavior_pass":fits.iter().all(|f|f.behavior_pass),"threshold_spread":balance::spread(&fits)}));
            }
            let [_, centered, fixed, rotated, local] = worst;
            let [_, _, fixed_seeds, rotated_seeds, local_seeds] = by_seed;
            out.push(json!({"policy":policy,"basis":basis,"arms":arms,
                "seeds": SEEDS,
                "paired_local_minus_fixed":paired(&local_seeds,&fixed_seeds),
                "paired_local_minus_rotated":paired(&local_seeds,&rotated_seeds),
                "local_minus_centered":local-centered,"local_minus_fixed":local-fixed,
                "local_minus_rotated":local-rotated,"timing_pass":local>fixed && local>rotated}));
        }
    }
    out
}

pub fn report(run: bool) -> CausalLmResult<serde_json::Value> {
    let (model, arch, digest) = fixture::metric_decoder(false)?;
    let (other, arch2, changed) = fixture::metric_decoder(true)?;
    assert_eq!(arch, arch2);
    assert_ne!(digest, changed);
    let (train, test) = fixture::rows();
    let train = balance::trials_for(&train, TILT_VOCAB..METRIC_VOCAB);
    let test = balance::trials_for(&test, TILT_VOCAB..METRIC_VOCAB);
    let schedules = SEEDS.map(|seed| Order {
        seed,
        indices: strata::permute(train.len(), seed),
    });
    let gate = angle::bind(&model, BASES[0], KEEP, &INIT)?;
    let cfg = gate.config();
    let mut out = json!({"plan":{
        "config":arch,"archive_sha256":[digest,changed],"train":train,"test":test,
        "schedules":schedules,"policies":POLICIES,"rules":RULES,"batch":BATCH,
        "distance":DISTANCE,"damping":DAMPING,"rotation":train.len()/BATCH/2,
        "epochs":1,"decay":KEEP,"short_decay":0,"layer":cfg.layer,
        "curvature":cfg.curvature,"radius":cfg.radius,"raw_gain":cfg.raw_gain,
        "innovation_energy":true,"bases":BASES.map(Basis::key),"initial_parameters":INIT,
        "updates":11520,"predictions":34944,"profiles":train.len(),"profile_chunk":strata::CHUNK
    }});
    if !run {
        return Ok(out);
    }
    let prompts: Vec<_> = train
        .iter()
        .map(|&[a, x, y, b, r, _]| [a, x, y, b, r])
        .collect();
    let profiles = strata::profile(&gate, &prompts, &schedules[0].indices)?;
    let mut realized = Vec::new();
    for shuffle in schedules {
        let values: Vec<_> = shuffle.indices.iter().map(|&i| profiles[i]).collect();
        let priority = QueryGeometryRouter::energy_batch_order(&values, BATCH)?;
        let profile = Order {
            seed: shuffle.seed,
            indices: priority.into_iter().map(|i| shuffle.indices[i]).collect(),
        };
        for (policy, order) in POLICIES.into_iter().zip([shuffle, profile]) {
            realized.push(Schedule::new(policy, order, &profiles)?);
        }
    }
    let comparison = Comparison::<METRIC_VOCAB> {
        model: &model,
        other: &other,
        train: &train,
        test: &test,
    };
    out["ordinary"] = comparison.ordinary()?;
    out["profiles"] = serde_json::to_value(profiles)?;
    out["realized"] = serde_json::to_value(&realized)?;
    run_fits(out, &realized, |s, basis, rule| {
        train_gate(&comparison, s, basis, rule)
    })
}

fn run_fits(
    mut out: serde_json::Value,
    realized: &[Schedule],
    mut run: impl FnMut(&Schedule, Basis, Rule) -> CausalLmResult<Run>,
) -> CausalLmResult<serde_json::Value> {
    let mut fits = Vec::new();
    for s in realized {
        for basis in BASES {
            for rule in RULES {
                match run(s, basis, rule) {
                    Ok(fit) => fits.push(fit),
                    Err(error) => {
                        out["failure"] = json!({"seed":s.order.seed,"policy":s.policy,
                            "basis":basis.key(),"rule":rule,"error":error.to_string()});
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
    out["summary"] = serde_json::to_value(summary(&fits))?;
    out["fits"] = serde_json::to_value(fits)?;
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn better_minimum_can_hide_two_paired_losses() {
        let local = [2., 3., 4.];
        let fixed = [5., 6., 1.];
        assert_eq!(paired(&local, &fixed), [-3., -3., 3.]);
    }

    #[test]
    fn rejected_update_stops_and_never_claims_a_summary() -> CausalLmResult<()> {
        let schedule = Schedule::new(
            "shuffle",
            Order {
                seed: SEEDS[0],
                indices: (0..8).collect(),
            },
            &[1., 1., 1., 1., 1., 2., 2., 1.],
        )?;
        let mut calls = 0;
        let out = run_fits(json!({"plan":42}), &[schedule], |_, _, _| {
            calls += 1;
            Err("step 2 update: rejected".into())
        })?;
        assert_eq!(calls, 1);
        assert_eq!(out["plan"], 42);
        assert_eq!(out["status"], "incomplete");
        assert_eq!(out["fits"], json!([]));
        assert_eq!(
            out["failure"],
            json!({"seed":61,"policy":"shuffle",
            "basis":BASES[0].key(),"rule":"plain","error":"step 2 update: rejected"})
        );
        assert!(out["summary"].is_null());
        Ok(())
    }

    #[test]
    fn rotation_and_fixed_control_preserve_mean_multiplier() -> CausalLmResult<()> {
        let order = || Order {
            seed: 0,
            indices: (0..16).collect(),
        };
        let values = [
            1., 1., 1., 1., 1., 2., 2., 1., 1., 1., 3., 3., 4., 0., 4., 0.,
        ];
        let plan = Schedule::new("shuffle", order(), &values)?;
        assert_eq!(plan.variances, [0., 0.25, 1., 4.]);
        assert_eq!(
            [0, 1, 2, 3].map(|i| plan.reference(Rule::Rotated, i).unwrap()),
            [1., 4., 0., 0.25]
        );
        assert_eq!(plan.reference(Rule::Local, 1), None);
        let mean = plan
            .variances
            .iter()
            .map(|v| 1. / (DAMPING + v))
            .sum::<f64>()
            / 4.;
        assert!((mean - 1. / (DAMPING + plan.fixed_variance)).abs() < 1e-12);
        assert!(Schedule::new("shuffle", order(), &[0.; 16]).is_err());
        Ok(())
    }
}
