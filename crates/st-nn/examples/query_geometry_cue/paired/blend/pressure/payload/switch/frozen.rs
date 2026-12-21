// SPDX-License-Identifier: AGPL-3.0-or-later
//! Learn three radial slopes without refitting the projection or its parent.
use super::*;
use serde::Deserialize;
use sha2::{Digest, Sha256};
use std::io::Read;

mod cross;
mod mass;
pub(crate) mod metrics;

const LIMIT: u64 = 32 * 1024 * 1024;
const BATCH: usize = 2 * BATCH_ROWS;

// Skip the source traces and predictions. Fit only on locally constructed rows.
#[derive(Deserialize)]
struct Source {
    plan: Value,
    trials: [Saved; 15],
}

#[derive(Deserialize)]
struct Saved {
    seed: u64,
    arm: String,
    id: String,
    checkpoint: Vec<u8>,
}

fn read_pinned<T: serde::de::DeserializeOwned>(
    reader: impl Read,
    sha256: &str,
) -> CausalLmResult<T> {
    let mut bytes = Vec::new();
    reader.take(LIMIT + 1).read_to_end(&mut bytes)?;
    if bytes.len() as u64 > LIMIT || format!("{:x}", Sha256::digest(&bytes)) != sha256 {
        return Err("expected a trusted report SHA-256 and at most 32 MiB".into());
    }
    Ok(serde_json::from_slice(&bytes)?)
}

fn restore(
    model: &NativeCausalLm,
    parent: &Saved,
    anchor: &QueryGeometryBlend,
) -> CausalLmResult<QueryGeometryBlend> {
    let blend = model.restore_query_blend(&parent.checkpoint, &parent.id)?;
    if blend.feature_kind() != "query_value_amplitude" || blend.checkpoint()?.1 != parent.id {
        return Err("expected a canonical amplitude parent".into());
    }
    for (expert, expected) in blend.experts().iter().zip(anchor.experts()) {
        if expert.checkpoint()?.1 != expected.checkpoint()?.1 {
            return Err("the parent changed a fixed expert".into());
        }
    }
    Ok(blend)
}

fn fit(
    parent: &QueryGeometryBlend,
    train: &[Row],
    order: &Order,
    magnitude_only: bool,
) -> CausalLmResult<Trial> {
    let mut policy = parent.with_amplitude_interaction(magnitude_only)?;
    let mut trace = Vec::new();
    for indices in order.indices.chunks_exact(BATCH) {
        let (ids, _) = batch(train, indices);
        let loss = policy.paired_loss_gradients(&ids, [BATCH, 5], PAIR)?;
        policy = loss.step_amplitude_interaction_at_distance(STEP)?;
        trace.push(
            json!({"loss":loss.loss,"gradients":loss.gradients(),"parameters":policy.parameters()}),
        );
    }
    if policy.without_amplitude_interaction()?.checkpoint()? != parent.checkpoint()? {
        return Err("interaction update changed the frozen parent".into());
    }
    let arm = if magnitude_only {
        "radial_even"
    } else {
        "radial_odd"
    };
    Ok((order.seed, arm, trace, policy.checkpoint()?))
}

pub(crate) fn report(reader: impl Read, sha256: &str, run: bool) -> CausalLmResult<Value> {
    compare(reader, sha256, run, Experiment::Frozen)
}

pub(crate) enum Experiment {
    Frozen,
    Mass,
    Cross,
}

pub(crate) fn compare(
    reader: impl Read,
    sha256: &str,
    run: bool,
    experiment: Experiment,
) -> CausalLmResult<Value> {
    let prior: Source = read_pinned(reader, sha256)?;
    let mut result = alignment::parity(false)?;
    let plan = &mut result["plan"];
    // Normalize both plans through the same JSON parser, then use only local rows.
    if prior.plan != serde_json::from_slice::<Value>(&serde_json::to_vec(plan)?)? {
        return Err("expected the matching --compass-parity-run plan".into());
    }
    let archive = decoder::switch_frame(decoder::SwitchFrame::FixedProjection)?;
    let (model, _, _) = fixture::load_decoder(SWITCH_VOCAB, archive)?;
    let anchor = experts(&model, vec![0.; 6])?;
    let orders: [Order; 3] = serde_json::from_value(plan["orders"].clone())?;
    let mut parents = Vec::new();
    let mut ids = Vec::new();
    for (order, group) in orders.iter().zip(prior.trials.chunks_exact(5)) {
        for (i, saved) in group.iter().enumerate() {
            if saved.seed != order.seed || plan["arms"][i] != saved.arm {
                return Err("wrong parity seed or arm order".into());
            }
        }
        let parent = restore(&model, &group[0], &anchor)?;
        if parents
            .iter()
            .any(|p: &QueryGeometryBlend| p.query_directions() != parent.query_directions())
        {
            return Err("inconsistent projected directions".into());
        }
        ids.push(group[0].id.clone());
        parents.push(parent);
    }

    let train: Vec<Row> = serde_json::from_value(plan["train"].clone())?;
    let conflict: Vec<Row> = serde_json::from_value(plan["conflict"].clone())?;
    let agree: Vec<Row> = serde_json::from_value(plan["agree"].clone())?;
    let fields = plan.as_object_mut().unwrap();
    fields.remove("ablations");
    fields.remove("fit_indices");
    plan["schema"] = json!("st.query_compass_frozen.v1");
    plan["source_sha256"] = json!(sha256);
    plan["parent_ids"] = json!(ids);
    plan["arms"] = json!(alignment::PARITY_FITS);
    plan["direction_fit_predictions"] = json!(0);
    plan["updates"] = json!(2 * orders.len() * (train.len() / BATCH));
    plan["predictions"] = json!(3 * orders.len() * (conflict.len() + agree.len()));
    plan["primary"] = json!("In each order vs frozen amplitude and radial_even, radial_odd must lower q=1.2 conflict past NLL, not increase high-q current or overall conflict NLL and not lose complete quartets on either split.");
    if let Experiment::Cross = experiment {
        let maps = cross::Maps::calibrate(&anchor, &train)?;
        maps.describe(plan);
        if run {
            result["groups"] = maps.run(&model, &orders, &parents, &train, &conflict, &agree)?;
        }
    } else if let Experiment::Mass = experiment {
        let pairs = mass::discover(&anchor, &train)?;
        mass::describe(plan, &pairs);
        if run {
            result["trials"] =
                mass::run(&model, &orders, &parents, &train, &conflict, &agree, &pairs)?;
        }
    } else if run {
        let mut trained = Vec::new();
        for (order, parent) in orders.iter().zip(&parents) {
            trained.push((order.seed, "amplitude", vec![], parent.checkpoint()?));
            trained.push(fit(parent, &train, order, true)?);
            trained.push(fit(parent, &train, order, false)?);
        }
        result["trials"] = read_trials(&model, &conflict, &agree, trained)?;
    }
    Ok(result)
}

#[cfg(test)]
mod tests {
    use super::*;
    use st_nn::causal_lm::QueryValueAlignment;

    #[test]
    fn controlled_matching_requires_informative_source_switches() -> CausalLmResult<()> {
        let archive = decoder::switch_frame(decoder::SwitchFrame::FixedProjection)?;
        let (model, _, _) = fixture::load_decoder(SWITCH_VOCAB, archive)?;
        let anchor = experts(&model, vec![0.; 6])?;
        let base = samples(1, 0..2);
        let mut rows = expand(&base, false);
        assert!(mass::discover(&anchor, &rows).is_err());
        let conflicts = expand(&base, true);
        rows.extend_from_slice(&conflicts[..32 * 8]);
        assert_eq!(mass::discover(&anchor, &rows)?, mass::PAIRS);
        rows.pop();
        assert!(mass::discover(&anchor, &rows).is_err());
        Ok(())
    }

    #[test]
    fn verify_all_parents_before_fitting() -> CausalLmResult<()> {
        let archive = decoder::switch_frame(decoder::SwitchFrame::FixedProjection)?;
        let (model, _, _) = fixture::load_decoder(SWITCH_VOCAB, archive)?;
        let mut direction = [0.; WIDTH];
        direction[3] = 1.;
        let (bytes, id) = experts(&model, vec![0.; 6])?
            .with_query_directions(&direction)?
            .with_value_alignment(QueryValueAlignment::Amplitude)?
            .checkpoint()?;
        let mut input = alignment::parity(false)?;
        let mut trials = Vec::new();
        for order in input["plan"]["orders"].as_array().unwrap() {
            for arm in input["plan"]["arms"].as_array().unwrap() {
                trials.push(json!({"seed":order["seed"],"arm":arm,"id":id,"checkpoint":bytes}));
            }
        }
        input["trials"] = json!(trials);
        let check = |v: &Value| {
            let bytes = serde_json::to_vec(v)?;
            let pin = format!("{:x}", Sha256::digest(&bytes));
            report(bytes.as_slice(), &pin, false)
        };
        assert!(report(serde_json::to_vec(&input)?.as_slice(), "wrong", false).is_err());
        let plan = check(&input)?;
        assert_eq!(plan["plan"]["updates"], 384);
        assert_eq!(plan["plan"]["predictions"], 55296);
        assert_eq!(plan["plan"]["direction_fit_predictions"], 0);
        assert!(plan.get("trials").is_none());
        let raw = serde_json::to_vec(&input)?;
        let pin = format!("{:x}", Sha256::digest(&raw));
        let mass = compare(raw.as_slice(), &pin, false, Experiment::Mass)?;
        assert_eq!(mass["plan"]["updates"], 576);
        assert_eq!(mass["plan"]["predictions"], 92160);
        assert_eq!(mass["plan"]["vocabulary_pairs"], json!(mass::PAIRS));
        assert_eq!(mass["plan"]["parent_ids"], plan["plan"]["parent_ids"]);
        assert!(mass.get("trials").is_none());
        let cross = compare(raw.as_slice(), &pin, false, Experiment::Cross)?;
        assert_eq!(cross["plan"]["updates"], 384);
        assert_eq!(cross["plan"]["predictions"], 129024);
        assert_eq!(cross["plan"]["maps"]["controlled"], json!(mass::PAIRS));
        assert_eq!(
            cross["plan"]["maps"]["coverage"],
            json!([0, 2, 1, 3, 4, 6, 5, 7])
        );
        assert!(cross.get("groups").is_none());
        input["trials"][10]["id"] = json!("wrong");
        assert!(check(&input).is_err());
        input["trials"][10]["id"] = json!(id);
        input["trials"][10]["seed"] = json!(17);
        assert!(check(&input).is_err());
        input["trials"][10]["seed"] = json!(97);
        input["plan"]["train"][0][4] = json!(100);
        assert!(check(&input).is_err());
        Ok(())
    }
}
