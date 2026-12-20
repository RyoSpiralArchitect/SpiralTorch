// SPDX-License-Identifier: AGPL-3.0-or-later
//! Evaluate top-1 inference from a previous --adapter-run, without retraining.
use super::*;
use serde::Deserialize;
use std::collections::BTreeMap;
use std::io::Read;

const LIMIT: u64 = 32 * 1024 * 1024;

#[derive(Deserialize)]
struct Report {
    plan: Value,
    trials: [Source; 3],
}

#[derive(Deserialize)]
struct Source {
    seed: u64,
    checkpoint_ids: BTreeMap<String, String>,
    fit: Fit,
}

#[derive(Deserialize)]
struct Fit {
    experts: [Parameters; 3],
    selectors: BTreeMap<String, Parameters>,
}

#[derive(Deserialize)]
struct Parameters {
    parameters: Vec<f32>,
}

pub fn plan() -> CausalLmResult<Value> {
    let source = adapter::report(false)?;
    let prior = &source["plan"];
    let rows = prior["test"]
        .as_array()
        .ok_or("missing pressure rows")?
        .len();
    let predictions = rows * adapter::study().selectors().count() * 3;
    Ok(json!({"plan":{
        "schema":"st.query_expert_selection.v1", "source_plan":prior,
        "updates":0, "predictions":predictions,
        "routing":"unique greatest stored weight per head and query; preserve mixture on ties"
    }}))
}

fn selector(experts: &Experts, name: &str, values: &[f32]) -> CausalLmResult<QueryGeometryBlend> {
    let [a, b, c] = experts;
    match selector_arm(name).0 {
        "radial" => a.blend(b, c, values.to_vec()),
        basis @ ("signed" | "magnitude") if values.len() == 9 => {
            let radial = values.chunks_exact(3).flat_map(|p| [p[0], p[1]]).collect();
            let slopes = [values[2], values[5], values[8]];
            a.blend(b, c, radial)?
                .with_key_residual(&slopes, basis == "magnitude")
        }
        _ => Err("invalid pressure selector".into()),
    }
}

impl Source {
    fn check(&self, name: &str, id: &str) -> CausalLmResult<()> {
        if self.checkpoint_ids.get(name).map(String::as_str) != Some(id) {
            return Err(format!("checkpoint mismatch: {} {name}", self.seed).into());
        }
        Ok(())
    }

    fn restore(
        &self,
        model: &NativeCausalLm,
    ) -> CausalLmResult<Vec<(&'static str, QueryGeometryBlend)>> {
        let study = adapter::study();
        let count = study.selectors().count();
        if self.fit.selectors.len() != count || self.checkpoint_ids.len() != count + SINGLES.len() {
            return Err("wrong number of pressure policies".into());
        }
        let [a, b, c] = [0, 1, 2].map(|i| -> CausalLmResult<_> {
            let policy = model
                .query_geometry(
                    calibrated(BASES[i])?,
                    self.fit.experts[i].parameters.clone(),
                )?
                .with_score_basis(BASES[i])?;
            self.check(SINGLES[i], &policy.checkpoint()?.1)?;
            Ok(policy)
        });
        let experts = [a?, b?, c?];
        study
            .selectors()
            .map(|name| {
                let p = self
                    .fit
                    .selectors
                    .get(name)
                    .ok_or("missing pressure selector")?;
                let gate = selector(&experts, name, &p.parameters)?;
                self.check(name, &gate.checkpoint()?.1)?;
                Ok((name, gate))
            })
            .collect()
    }
}

pub(super) struct FrozenOrder {
    pub seed: u64,
    pub checkpoint_ids: BTreeMap<String, String>,
    pub policies: Vec<(&'static str, QueryGeometryBlend)>,
}

pub(super) fn restore(reader: impl Read) -> CausalLmResult<Vec<FrozenOrder>> {
    let mut bytes = vec![];
    reader.take(LIMIT + 1).read_to_end(&mut bytes)?;
    if bytes.len() as u64 > LIMIT {
        return Err("adapter input exceeds 32 MiB".into());
    }
    // Only the saved fit, IDs and plan enter this run. Ignore prior predictions.
    let report: Report = serde_json::from_slice(&bytes)?;
    let out = plan()?;
    // Compare both plans after the same JSON float round trip.
    let expected: Value =
        serde_json::from_slice(&serde_json::to_vec(&out["plan"]["source_plan"])?)?;
    if report.plan != expected {
        return Err("expected the matching --adapter-run plan".into());
    }
    let (model, _, _) = fixture::pressure_decoder()?;
    // Validate every order and all checkpoint IDs before the first read.
    let mut restored = Vec::new();
    for (i, trial) in report.trials.into_iter().enumerate() {
        if expected["orders"][i]["seed"] != trial.seed {
            return Err("unexpected training order".into());
        }
        restored.push(FrozenOrder {
            seed: trial.seed,
            policies: trial.restore(&model)?,
            checkpoint_ids: trial.checkpoint_ids,
        });
    }
    Ok(restored)
}

pub fn replay(reader: impl Read) -> CausalLmResult<Value> {
    let restored = restore(reader)?;
    let mut out = plan()?;
    let test = rows(adapter::study().distance, 2..PRESSURE_Q.len());
    let mut results = Vec::new();
    for trial in restored {
        let mut reads = serde_json::Map::new();
        for (arm, gate) in trial.policies {
            let read = read_blend::<V>(&test, |_, prompt| gate.forward_top1(prompt, [1, 4], true))?;
            reads.insert(arm.into(), read.summary(&test));
        }
        results
            .push(json!({"seed":trial.seed,"checkpoint_ids":trial.checkpoint_ids,"reads":reads}));
    }
    out["trials"] = Value::Array(results);
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn replay_does_not_count_source_updates_again() -> CausalLmResult<()> {
        let p = plan()?;
        assert_eq!(p["plan"]["source_plan"], adapter::report(false)?["plan"]);
        assert_eq!(p["plan"]["updates"], 0);
        assert_eq!(p["plan"]["predictions"], 17280);
        assert!(p.get("trials").is_none());
        assert!(replay(&b"{}"[..]).is_err());
        Ok(())
    }

    #[test]
    fn restored_selection_requires_all_original_digests() -> CausalLmResult<()> {
        let (m, _, _) = fixture::pressure_decoder()?;
        let experts = bind(&m, None)?;
        let mut ids = BTreeMap::new();
        for (name, gate) in SINGLES.into_iter().zip(&experts) {
            ids.insert(name.to_owned(), gate.checkpoint()?.1);
        }
        let mut selectors = BTreeMap::new();
        for name in adapter::study().selectors() {
            let [a, b, c] = &experts;
            let radial = a.blend(b, c, vec![0.1, 0., 0., -0.1, 0., 0.])?;
            let gate = if name.starts_with("radial") {
                radial
            } else {
                radial.with_key_residual(&[1., 2., 3.], name.starts_with("magnitude"))?
            };
            ids.insert(name.to_owned(), gate.checkpoint()?.1);
            selectors.insert(
                name.to_owned(),
                Parameters {
                    parameters: gate.parameters().to_vec(),
                },
            );
        }
        let mut trial = Source {
            seed: 17,
            checkpoint_ids: ids,
            fit: Fit {
                experts: experts.map(|g| Parameters {
                    parameters: g.parameters().to_vec(),
                }),
                selectors,
            },
        };
        assert_eq!(trial.restore(&m)?.len(), 5);
        let params = &mut trial
            .fit
            .selectors
            .get_mut("signed_continue")
            .unwrap()
            .parameters;
        params[2] = -1.;
        assert!(trial.restore(&m).is_err());
        trial
            .fit
            .selectors
            .get_mut("signed_continue")
            .unwrap()
            .parameters[2] = 1.;
        trial.fit.experts[2].parameters[0] = 1.;
        assert!(trial.restore(&m).is_err());
        Ok(())
    }
}
