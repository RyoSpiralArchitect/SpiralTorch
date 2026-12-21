// SPDX-License-Identifier: AGPL-3.0-or-later
//! Can learned expert amplitude improve a frozen selector's decisions?
use super::*;
use st_nn::causal_lm::QueryBlendMode;
use std::io::Read;

const SELECTOR: &str = "log_interaction";
const BRANCHES: [&str; 4] = ["joint", "transplant", "reset", "fixed_endpoint"];

pub fn plan() -> CausalLmResult<Value> {
    let source = key_margin::plan()?;
    let train = rows(1, 0..2);
    let test = rows(adapter::study().distance, 2..PRESSURE_Q.len());
    let count = orders(train.len()).len();
    Ok(json!({"plan":{
        "schema":"st.query_expert_gain.v1", "source_plan":source["plan"],
        "selector":SELECTOR, "retain":key_margin::RETAIN,
        "arms":BRANCHES, "step":STEP, "pair_mix":PAIR, "batch":N,
        "updates":count * SINGLES.len() * 2 * (train.len()/N),
        "predictions":count * BRANCHES.len() * (SINGLES.len()+1) * test.len(),
        "primary":"joint: strictly more both_pair than the saved key-margin selector, no losses and lower NLL per order",
        "control":"joint vs transplant and fixed_endpoint separately; same decision rule",
        "reference":"use the prior key-margin and adapter outputs offline, never in the new fits"
    }}))
}

#[derive(Clone, Copy)]
pub(super) enum GainStep {
    Fixed,
    Joint,
    JointWithSelf,
    Split(f64),
}

pub(super) fn fit(
    mut gate: QueryGeometryRouter,
    data: &[Row],
    order: &Order,
    step: GainStep,
) -> CausalLmResult<(QueryGeometryRouter, Value)> {
    let initial = gate.config().raw_gain;
    let mut trace = Vec::new();
    for indices in order.indices.chunks_exact(N) {
        let (ids, _) = batch(data, indices);
        let loss = gate.paired_loss_gradients(&ids, [N, 5], PAIR)?;
        gate = match step {
            GainStep::Fixed => loss.step_at_distance(STEP)?,
            GainStep::Joint => loss.step_with_gain_at_distance(STEP)?,
            GainStep::JointWithSelf => loss.step_with_gain_and_self_at_distance(STEP)?,
            // At a neutral gate the signed channels cancel exactly. Use one
            // scheduled gate-only step, never a fallback for failed updates.
            GainStep::Split(_) if trace.is_empty() => loss.step_at_distance(STEP)?,
            GainStep::Split(share) => loss.step_split_gain_at_distance(STEP, share)?,
        };
        let mut record = json!({
            "loss":loss.loss, "gradient":loss.gradients(), "gain_gradient":loss.raw_gain_gradient(),
            "parameters":gate.parameters(), "raw_gain":gate.config().raw_gain
        });
        if matches!(step, GainStep::JointWithSelf) {
            record["self_gradient"] = json!(loss.self_bias_gradient());
            record["self_bias"] = json!(gate.self_bias());
        }
        trace.push(record);
    }
    Ok((gate, json!({"initial_raw_gain":initial,"steps":trace})))
}

struct Fitted {
    seed: u64,
    parent: String,
    parameters: Vec<f32>,
    experts: Vec<[QueryGeometryRouter; 4]>,
    history: Value,
}

fn train_order(
    model: &NativeCausalLm,
    data: &[Row],
    order: &Order,
    frozen: key_margin::Frozen,
) -> CausalLmResult<Fitted> {
    let (_, selector, parent) = frozen
        .policies
        .into_iter()
        .find(|(name, _, _)| name == SELECTOR)
        .ok_or("missing fixed selector")?;
    if order.seed != frozen.seed
        || order.indices.len() != data.len()
        || !data.len().is_multiple_of(N)
    {
        return Err("wrong expert gain order".into());
    }
    let mut history = serde_json::Map::new();
    let mut experts = Vec::new();
    for ((name, old), start) in SINGLES
        .into_iter()
        .zip(selector.experts())
        .zip(bind(model, None)?)
    {
        if old.score_basis() != start.score_basis()
            || old.config().raw_gain != start.config().raw_gain
        {
            return Err("wrong expert gain anchor".into());
        }
        let (joint, steps) = fit(start.clone(), data, order, GainStep::Joint)?;
        let gain = f64::from(joint.config().raw_gain);
        // Keep the learned endpoint, but remove the joint training path.
        let (fixed, control) = fit(start.with_raw_gain(gain)?, data, order, GainStep::Fixed)?;
        let transplant = old.with_raw_gain(gain)?;
        let reset = joint.with_raw_gain(f64::from(start.config().raw_gain))?;
        experts.push([joint, transplant, reset, fixed]);
        history.insert(
            name.to_owned(),
            json!({
                "parent":frozen.ids[name], "joint":steps, "fixed_endpoint":control
            }),
        );
    }
    Ok(Fitted {
        seed: order.seed,
        parent,
        parameters: selector.parameters().to_vec(),
        experts,
        history: Value::Object(history),
    })
}

impl Fitted {
    fn evaluate(self, model: &NativeCausalLm, test: &[Row]) -> CausalLmResult<Value> {
        let mode = QueryBlendMode::key_margin(key_margin::RETAIN)?;
        let mut arms = serde_json::Map::new();
        for (i, name) in BRANCHES.into_iter().enumerate() {
            let experts = std::array::from_fn(|j| self.experts[j][i].clone());
            let policy = key_margin::rebind(&experts, SELECTOR, &self.parameters)?;
            let (bytes, id) = policy.checkpoint()?;
            let restored = model.restore_query_blend(&bytes, &id)?;
            if self.parameters != restored.parameters() {
                return Err("expert substitution changed selector".into());
            }
            let mut singles = serde_json::Map::new();
            for ((basis, expert), original) in
                SINGLES.into_iter().zip(restored.experts()).zip(&experts)
            {
                let pin = original.checkpoint()?.1;
                if expert.checkpoint()?.1 != pin {
                    return Err("expert substitution changed checkpoint".into());
                }
                let predicted = score::predictions_for::<V, 5>(model, Some(expert), test)?;
                singles.insert(
                    basis.to_owned(),
                    json!({"checkpoint_id":pin,"read":pair_summary(predicted,test)}),
                );
            }
            let read = read_blend::<V>(test, |_, prompt| {
                restored.forward_with_mode(prompt, [1, 4], true, mode)
            })?;
            arms.insert(
                name.to_owned(),
                json!({"checkpoint_id":id,"singles":singles,"read":read.summary(test)}),
            );
        }
        Ok(
            json!({"seed":self.seed,"parent":self.parent,"parameters":self.parameters,"fit":self.history,"arms":arms}),
        )
    }
}

pub fn run(adapter: impl Read, fit: impl Read) -> CausalLmResult<Value> {
    let source = key_margin::restore_all(adapter, fit)?;
    let (model, _, _) = fixture::pressure_decoder()?;
    let train = rows(1, 0..2);
    let schedule = orders(train.len());
    if source.len() != schedule.len() {
        return Err("incomplete expert gain source".into());
    }
    let mut out = plan()?;
    let fitted = source
        .into_iter()
        .zip(schedule)
        .map(|(old, order)| train_order(&model, &train, &order, old))
        .collect::<CausalLmResult<Vec<_>>>()?;
    let test = rows(adapter::study().distance, 2..PRESSURE_Q.len());
    out["trials"] = Value::Array(
        fitted
            .into_iter()
            .map(|one| one.evaluate(&model, &test))
            .collect::<CausalLmResult<_>>()?,
    );
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn gain_plan_counts_only_new_runs_and_rejects_missing_sources() -> CausalLmResult<()> {
        let p = plan()?;
        assert_eq!(p["plan"]["updates"], 864);
        assert_eq!(p["plan"]["predictions"], 55296);
        assert_eq!(p["plan"]["source_plan"], key_margin::plan()?["plan"]);
        assert!(run(&b"{}"[..], &b"{}"[..]).is_err());
        Ok(())
    }
}
