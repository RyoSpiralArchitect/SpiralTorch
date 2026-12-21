// SPDX-License-Identifier: AGPL-3.0-or-later
//! Read the saved relative-risk experiment without refitting any parameters.
use super::*;
use serde::Deserialize;
use st_nn::causal_lm::QueryBlendMode;
use std::collections::BTreeMap;
use std::io::Read;

pub(super) const RETAIN: f64 = 0.5;
const LIMIT: u64 = 32 * 1024 * 1024;

#[derive(Deserialize)]
struct Report {
    plan: Value,
    trials: [Trial; 3],
}

#[derive(Deserialize)]
struct Trial {
    seed: u64,
    checkpoint_ids: BTreeMap<String, String>,
    arms: BTreeMap<String, Fit>,
}

// Intentionally do not deserialize any predictions, answers or gradients
// from the fitting records. The test prompts come from the local fixture.
#[derive(Deserialize)]
struct Fit {
    steps: Vec<Step>,
    checkpoint_id: String,
}

#[derive(Deserialize)]
struct Step {
    after: Vec<f32>,
}

pub fn plan() -> CausalLmResult<Value> {
    let source = log_risk::plan()?;
    let p = &source["plan"];
    let predictions = p["predictions"].as_u64().ok_or("missing source count")? / 2;
    Ok(json!({"plan":{
        "schema":"st.query_key_margin.v1", "source_plan":p,
        "retain":RETAIN, "updates":0, "predictions":predictions,
        "primary":"log_interaction: match selected solved pairs without losing any soft wins in every order; every recovered midpoint query must remain mixed"
    }}))
}

fn restore(
    radial: &QueryGeometryBlend,
    arm: &str,
    fit: &Fit,
) -> CausalLmResult<QueryGeometryBlend> {
    if fit.steps.len() != 48 {
        return Err("expected 48 completed selector steps".into());
    }
    let gate = rebind(radial.experts(), arm, &fit.steps[47].after)?;
    if gate.checkpoint()?.1 != fit.checkpoint_id {
        return Err("relative-risk checkpoint mismatch".into());
    }
    Ok(gate)
}

pub(super) fn rebind(
    [a, b, c]: &Experts,
    arm: &str,
    p: &[f32],
) -> CausalLmResult<QueryGeometryBlend> {
    let stride = match arm {
        "log_additive_rms" => 3,
        "log_square_rms"
        | "crossed_interaction"
        | "crossed_rms"
        | "log_interaction"
        | "log_rms" => 4,
        _ => return Err("unknown relative-risk arm".into()),
    };
    if p.len() != 3 * stride {
        return Err("invalid relative-risk selector width".into());
    }
    let base = p.chunks_exact(stride).flat_map(|x| [x[0], x[1]]).collect();
    let col = |j: usize| p.chunks_exact(stride).map(|x| x[j]).collect::<Vec<_>>();
    let mut gate = a.blend(b, c, base)?.with_key_residual(&col(2), false)?;
    if stride == 4 {
        gate = gate.with_quadratic_residual(&col(3), arm == "log_square_rms")?;
    }
    Ok(gate)
}

pub(super) struct Frozen {
    pub seed: u64,
    pub ids: BTreeMap<String, String>,
    pub policies: Vec<(String, QueryGeometryBlend, String)>,
}

pub(super) fn restore_all(adapter: impl Read, fit: impl Read) -> CausalLmResult<Vec<Frozen>> {
    let source = selection::restore(adapter)?;
    let mut bytes = Vec::new();
    fit.take(LIMIT + 1).read_to_end(&mut bytes)?;
    if bytes.len() as u64 > LIMIT {
        return Err("relative-risk input exceeds 32 MiB".into());
    }
    let report: Report = serde_json::from_slice(&bytes)?;
    let out = plan()?;
    let expected: Value =
        serde_json::from_slice(&serde_json::to_vec(&out["plan"]["source_plan"])?)?;
    if report.plan != expected {
        return Err("expected matching log-risk plan".into());
    }
    let arms = expected["arms"].as_array().ok_or("missing source arms")?;
    let mut restored = Vec::new();
    for (old, trial) in source.into_iter().zip(report.trials) {
        if old.seed != trial.seed
            || old.checkpoint_ids != trial.checkpoint_ids
            || trial.arms.len() != arms.len()
        {
            return Err("incompatible relative-risk trial".into());
        }
        let Some(("radial", anchor)) = old.policies.first() else {
            return Err("missing radial anchor".into());
        };
        let mut policies = Vec::new();
        for arm in arms {
            let name = arm[0].as_str().ok_or("missing arm name")?;
            let fit = trial.arms.get(name).ok_or("missing selector fit")?;
            policies.push((
                name.to_owned(),
                restore(anchor, name, fit)?,
                fit.checkpoint_id.clone(),
            ));
        }
        restored.push(Frozen {
            seed: trial.seed,
            ids: trial.checkpoint_ids,
            policies,
        });
    }
    Ok(restored)
}

pub fn run(adapter: impl Read, fit: impl Read) -> CausalLmResult<Value> {
    let restored = restore_all(adapter, fit)?;
    let mut out = plan()?;
    // Validate all model identities before the first decoder read.
    let mode = QueryBlendMode::key_margin(RETAIN)?;
    let test = rows(adapter::study().distance, 2..PRESSURE_Q.len());
    let mut trials = Vec::new();
    for Frozen {
        seed,
        ids,
        policies,
    } in restored
    {
        let mut results = serde_json::Map::new();
        for (name, gate, id) in policies {
            let read = read_blend::<V>(&test, |_, prompt| {
                gate.forward_with_mode(prompt, [1, 4], true, mode)
            })?;
            results.insert(name, json!({"checkpoint_id":id,"read":read.summary(&test)}));
        }
        trials.push(json!({"seed":seed,"checkpoint_ids":ids,"arms":results}));
    }
    out["trials"] = Value::Array(trials);
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn replay_is_inference_only_and_binds_the_exact_final_selector() -> CausalLmResult<()> {
        let p = plan()?;
        assert!(p.get("trials").is_none());
        assert_eq!(p["plan"]["updates"], 0);
        assert_eq!(p["plan"]["predictions"], 20736);
        let (m, _, _) = fixture::pressure_decoder()?;
        let [a, b, c] = bind(&m, None)?;
        let base = a.blend(&b, &c, vec![0.1, -0.2, 0.3, 0.4, -0.5, 0.6])?;
        let dual = base.with_key_residual(&[1., 2., 3.], false)?;
        for (name, gate) in [
            ("log_additive_rms", dual.clone()),
            (
                "log_interaction",
                dual.with_quadratic_residual(&[2., 3., 1.], false)?,
            ),
            (
                "log_square_rms",
                dual.with_quadratic_residual(&[2., 3., 1.], true)?,
            ),
        ] {
            let mut fit = Fit {
                steps: (0..48)
                    .map(|_| Step {
                        after: gate.parameters().to_vec(),
                    })
                    .collect(),
                checkpoint_id: gate.checkpoint()?.1,
            };
            assert_eq!(
                restore(&base, name, &fit)?.checkpoint()?,
                gate.checkpoint()?
            );
            assert!(restore(&base, "unknown", &fit).is_err());
            fit.steps[47].after[0] += 0.125;
            assert!(restore(&base, name, &fit).is_err());
            fit.steps[47].after.pop();
            assert!(restore(&base, name, &fit).is_err());
            fit.steps.pop();
            assert!(restore(&base, name, &fit).is_err());
        }
        Ok(())
    }
}
