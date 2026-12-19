// SPDX-License-Identifier: AGPL-3.0-or-later
//! Separate the effect of preserving pair mass at readout from its training VJP.
use super::*;

// Scoring oracle only; neither fitting nor readout uses these IDs.
pub(super) const PAIRS: [usize; ANSWERS] = [0, 4, 1, 5, 2, 6, 3, 7];
pub(super) const NAMES: [&str; 5] = [
    "amplitude",
    "radial_odd",
    "read_odd",
    "mass_even",
    "mass_odd",
];
pub(super) const DISTANCE: f64 = 1. / 64.;

pub(super) fn quartets(train: &[Row]) -> CausalLmResult<Vec<usize>> {
    if train.len() % 8 != 0 {
        return Err("expected complete matched training octets".into());
    }
    // expand() interleaves two cues within [off-A, on-A, off-B, on-B].
    // Recover each intervention design without changing the SGD schedule.
    let mut ids = Vec::with_capacity(train.len() * 5);
    for octet in train.chunks_exact(8) {
        for cue in 0..2 {
            for row in octet[cue..].iter().step_by(2) {
                ids.extend_from_slice(row);
            }
        }
    }
    Ok(ids)
}

pub(super) fn discover(
    anchor: &QueryGeometryBlend,
    train: &[Row],
) -> CausalLmResult<[usize; ANSWERS]> {
    let ids = quartets(train)?;
    anchor
        .discover_controlled_mass_pairs(&ids, [train.len(), 5], 8)?
        .try_into()
        .map_err(|_| "training contrasts did not identify a full answer matching".into())
}

pub(super) fn describe(plan: &mut Value, pairs: &[usize; ANSWERS]) {
    plan["schema"] = json!("st.query_compass_mass.v1");
    plan["step"] = json!(DISTANCE);
    plan["arms"] = json!(NAMES);
    plan["vocabulary_pairs"] = json!(pairs);
    plan["updates"] = json!(3 * 3 * 64);
    plan["reference_training_rows"] = json!(3 * 8192);
    plan["predictions"] = json!(5 * 3 * 6144);
    plan["decoder_predictions"] = json!(4 * 3 * 6144);
    plan["primary"]=json!("In every order vs amplitude: mass_odd lowers high-q current source-bit and overall conflict NLL, no worse high-q current symbol, high-q past or agreement NLL (1e-6 slack), no lost quartets. Against read_odd and mass_even require lower high-q current source-bit and lower overall conflict NLL in every order.");
}

fn fit(
    parent: &QueryGeometryBlend,
    train: &[Row],
    order: &Order,
    pairs: &[usize; ANSWERS],
) -> CausalLmResult<Vec<Trial>> {
    let mut trials = fit_branches(
        parent,
        train,
        order,
        NAMES[0],
        &[
            ("radial_odd", false, None),
            ("mass_even", true, Some(pairs)),
            ("mass_odd", false, Some(pairs)),
        ],
    )?;
    // Same ordinary checkpoint, second readout only.
    trials.insert(2, (order.seed, "read_odd", vec![], trials[1].3.clone()));
    Ok(trials)
}

type Branch<'a> = (&'static str, bool, Option<&'a [usize; ANSWERS]>);

pub(super) fn fit_branches(
    parent: &QueryGeometryBlend,
    train: &[Row],
    order: &Order,
    parent_name: &'static str,
    specs: &[Branch<'_>],
) -> CausalLmResult<Vec<Trial>> {
    let mut branches = Vec::new();
    for &(name, magnitude_only, pairs) in specs {
        branches.push((
            name,
            parent.with_amplitude_interaction(magnitude_only)?,
            pairs,
            vec![],
        ));
    }
    for indices in order.indices.chunks_exact(BATCH) {
        let (ids, _) = batch(train, indices);
        let prompts: Vec<_> = ids
            .chunks_exact(5)
            .flat_map(|w| w[..4].iter().copied())
            .collect();
        let reference = parent.forward(&prompts, [BATCH, 4], true)?.logits;
        for (_, policy, pairs, trace) in &mut branches {
            let loss = if let Some(pairs) = *pairs {
                policy.paired_mass_loss_gradients(
                    &ids,
                    [BATCH, 5],
                    PAIR,
                    reference.data(),
                    pairs,
                )?
            } else {
                policy.paired_loss_gradients(&ids, [BATCH, 5], PAIR)?
            };
            *policy = loss.step_amplitude_interaction_at_distance(DISTANCE)?;
            trace.push(json!({"loss":loss.loss,"gradients":loss.gradients(),"parameters":policy.parameters()}));
        }
    }
    let pin = parent.checkpoint()?;
    let mut trials = vec![(order.seed, parent_name, vec![], pin.clone())];
    for (name, policy, _, trace) in branches {
        if policy.without_amplitude_interaction()?.checkpoint()? != pin {
            return Err("mass fit changed the parent".into());
        }
        trials.push((order.seed, name, trace, policy.checkpoint()?));
    }
    Ok(trials)
}

fn read(
    policies: &[QueryGeometryBlend],
    rows: &[Row],
    pairs: &[usize; ANSWERS],
) -> CausalLmResult<Vec<Value>> {
    // Retain the uncompressed logits for the reference and ordinary odd read.
    // The read-only control must not repeat the ordinary forward pass.
    let raw = |p: &QueryGeometryBlend| {
        read_blend::<SWITCH_VOCAB>(rows, |_, prompt| p.forward(prompt, [1, 4], true))
    };
    let parent = raw(&policies[0])?;
    let ordinary = raw(&policies[1])?;
    let compose = |reads: &BlendRead| -> CausalLmResult<Value> {
        let mut predictions = Vec::with_capacity(rows.len());
        for ((a, b), row) in parent.predictions.iter().zip(&reads.predictions).zip(rows) {
            let to_f32 =
                |p: &score::Prediction| p.logits.iter().map(|&v| v as f32).collect::<Vec<_>>();
            let logits = policies[0].pair_mass_logits(&to_f32(a), &to_f32(b), pairs)?;
            predictions.push(score::predict::<SWITCH_VOCAB>(
                &logits, row[4], None, false,
            )?);
        }
        summarize(
            BlendRead {
                predictions,
                weights: reads.weights.clone(),
            },
            rows,
        )
    };
    let read_only = compose(&ordinary)?;
    let even = compose(&raw(&policies[3])?)?;
    let odd = compose(&raw(&policies[4])?)?;
    Ok(vec![
        summarize(parent, rows)?,
        summarize(ordinary, rows)?,
        read_only,
        even,
        odd,
    ])
}

pub(super) fn run(
    model: &NativeCausalLm,
    orders: &[Order],
    parents: &[QueryGeometryBlend],
    train: &[Row],
    conflict: &[Row],
    agree: &[Row],
    pairs: &[usize; ANSWERS],
) -> CausalLmResult<Value> {
    let mut fits = Vec::new();
    for (order, parent) in orders.iter().zip(parents) {
        fits.push(fit(parent, train, order, pairs)?);
    }
    let mut trials = Vec::new();
    for group in fits {
        let policies = group
            .iter()
            .map(|(_, _, _, (ck, id))| model.restore_query_blend(ck, id))
            .collect::<CausalLmResult<Vec<_>>>()?;
        let a = read(&policies, conflict, pairs)?;
        let b = read(&policies, agree, pairs)?;
        for (((seed, arm, trace, (checkpoint, id)), conflict), agree) in
            group.into_iter().zip(a).zip(b)
        {
            trials.push(json!({"seed":seed,"arm":arm,"trace":trace,"checkpoint":checkpoint,"id":id,"conflict":conflict,"agree":agree}));
        }
    }
    Ok(Value::Array(trials))
}
