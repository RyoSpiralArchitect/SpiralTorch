// SPDX-License-Identifier: AGPL-3.0-or-later
//! Keep the symbol rule fixed. Can one selector switch the source of a bit?
use super::*;
use decoder::{READ, SWITCH_VOCAB};

pub(crate) mod alignment;
pub(crate) mod discovery;
pub(crate) mod frozen;

#[cfg(test)]
mod tests;

const SELECTORS: [&str; 4] = ["static", "radial", "nuisance", "instruction"];
const BATCH_ROWS: usize = N * 4;
const BIAS: f64 = 5.;

fn expand(rows: &[Row], conflict: bool) -> Vec<Row> {
    // Preserve cue pairs, then instruction quartets, then matched nuisance octets.
    let mut out = Vec::with_capacity(rows.len() * 4);
    for pair in rows.chunks_exact(2) {
        for nuisance in 0..2 {
            for current in 0..2 {
                for &[cue, a, b, read, answer] in pair {
                    let bank = answer / SYMBOLS;
                    let other = bank ^ usize::from(conflict);
                    let index = (read - READ) % PRESSURE_Q.len();
                    let token =
                        READ + ((current * 2 + nuisance) * 2 + other) * PRESSURE_Q.len() + index;
                    let source = if current == 1 { other } else { bank };
                    out.push([cue, a, b, token, source * SYMBOLS + answer % SYMBOLS]);
                }
            }
        }
    }
    out
}

fn schedule(count: usize) -> Vec<Order> {
    let mut schedule = orders(count);
    for order in &mut schedule {
        order.indices = order
            .indices
            .chunks_exact(2)
            .flat_map(|p| 4 * p[0]..4 * p[0] + 8)
            .collect();
    }
    schedule
}

fn experts(model: &NativeCausalLm, parameters: Vec<f32>) -> CausalLmResult<QueryGeometryBlend> {
    let mut p = vec![0.; WIDTH + 1];
    p[2] = -3.;
    let gate = model
        .query_geometry(config(DECAY), p)?
        .with_score_basis(Basis::OddPoincarePast)?;
    gate.with_self_bias(-BIAS)?
        .blend(&gate, &gate.with_self_bias(BIAS)?, parameters)
}

fn evaluate(blend: &QueryGeometryBlend, rows: &[Row]) -> CausalLmResult<Value> {
    let reads = read_blend::<SWITCH_VOCAB>(rows, |_, prompt| blend.forward(prompt, [1, 4], true))?;
    summarize(reads, rows)
}

fn summarize(mut reads: BlendRead, rows: &[Row]) -> CausalLmResult<Value> {
    for p in &mut reads.predictions {
        if p.logits[ANSWERS..].iter().any(|&v| v != 0.) {
            return Err("unexpected non-answer logit".into());
        }
        p.logits.truncate(ANSWERS);
    }
    let complete = reads
        .predictions
        .chunks_exact(4)
        .filter(|group| group.iter().all(|p| p.margin > 0.))
        .count();
    let correct = reads.predictions.iter().filter(|p| p.margin > 0.).count();
    let mut result = reads.summary(rows);
    result["complete_quartets"] = json!(complete);
    result["correct"] = json!(correct);
    Ok(result)
}

pub(crate) fn report(run: bool) -> CausalLmResult<Value> {
    compare(run, Study::Axis)
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Study {
    Axis,
    Discovery,
    Alignment,
    Competition,
    Proxy,
    Parity,
}

fn compare(run: bool, study: Study) -> CausalLmResult<Value> {
    let rotated = study != Study::Axis;
    let base = samples(1, 0..2);
    let mut orders = schedule(base.len());
    let mut train = expand(&base, true);
    let balanced = matches!(
        study,
        Study::Alignment | Study::Competition | Study::Proxy | Study::Parity
    );
    let batch_rows = if balanced {
        alignment::balance(&base, &mut train, &mut orders);
        BATCH_ROWS * 2
    } else {
        BATCH_ROWS
    };
    let probes = samples(2, 2..PRESSURE_Q.len());
    let conflict = expand(&probes, true);
    let agree = expand(&probes, false);
    let archive = match study {
        Study::Axis => decoder::switch_archive()?,
        Study::Proxy | Study::Parity => {
            decoder::switch_frame(decoder::SwitchFrame::FixedProjection)?
        }
        _ => decoder::switch_frame(decoder::SwitchFrame::Rotated)?,
    };
    let (model, config_json, sha256) = fixture::load_decoder(SWITCH_VOCAB, archive.clone())?;
    let start = experts(&model, vec![0.; 6])?;
    let arms: &[&str] = match study {
        Study::Axis => &SELECTORS,
        Study::Discovery => &discovery::ARMS,
        Study::Alignment => &alignment::ARMS,
        Study::Competition => &alignment::COMPETITION,
        Study::Proxy => &alignment::PROXY_FITS,
        Study::Parity => &alignment::PARITY_FITS,
    };
    let fits = arms.len() * orders.len();
    let evaluated = fits
        + orders.len()
            * match study {
                Study::Proxy => 1,
                Study::Parity => alignment::ABLATIONS.len(),
                _ => 0,
            };
    if !train.len().is_multiple_of(batch_rows) {
        return Err("partial switch batch".into());
    }
    let mut result = json!({"plan":{
        "schema":"st.query_compass_switch.v1","archive":archive,"config":config_json,"sha256":sha256,
        "train":train,"conflict":conflict,"agree":agree,"orders":orders,"arms":arms,
        "self_bias":[-BIAS,0.,BIAS],"batch":batch_rows,"step":STEP,"pair_mix":PAIR,
        "updates":fits * (train.len()/batch_rows),
        "predictions":evaluated * (conflict.len()+agree.len()),
        "primary":"On conflict, strictly more complete top-1 quartets AND lower full NLL than every control in every order. Agreement is secondary."
    }});
    if rotated {
        discovery::describe(&mut result["plan"], &start)?;
    }
    if balanced {
        alignment::describe(&mut result["plan"], study);
    }
    if !run {
        return Ok(result);
    }
    let selectors = match study {
        Study::Alignment | Study::Competition | Study::Proxy | Study::Parity => {
            alignment::fit(&start, &train, arms)?
        }
        Study::Discovery => discovery::fit(&start, &train)?,
        Study::Axis => vec![
            start.clone(),
            start.clone(),
            start.with_query_axis(4)?,
            start.with_query_axis(3)?,
        ],
    };
    assert_eq!(selectors.len(), arms.len());
    let mut trained = Vec::new();
    for order in &orders {
        for (&arm, initial) in arms.iter().zip(&selectors) {
            let mut blend = initial.clone();
            let mut trace = vec![];
            for indices in order.indices.chunks_exact(batch_rows) {
                let (ids, _) = batch(&train, indices);
                let loss = blend.paired_loss_gradients(&ids, [batch_rows, 5], PAIR)?;
                blend = loss.step_at_distance(STEP, arm == "static")?;
                trace.push(json!({"loss":loss.loss,"gradients":loss.gradients(),"parameters":blend.parameters()}));
            }
            trained.push((order.seed, arm, trace, blend.checkpoint()?));
            if study == Study::Proxy && arm == "amplitude" {
                let [offset, slope] = alignment::PROXY_MAP;
                let mapped = blend.with_amplitude_proxy(offset, slope)?;
                trained.push((order.seed, "proxy", vec![], mapped.checkpoint()?));
            }
            if let Some(name) = alignment::ablation(study, arm) {
                let reduced = blend.without_amplitude_interaction()?;
                trained.push((order.seed, name, vec![], reduced.checkpoint()?));
            }
        }
    }
    result["trials"] = read_trials(&model, &conflict, &agree, trained)?;
    Ok(result)
}

type Trial = (u64, &'static str, Vec<Value>, (Vec<u8>, String));

fn read_trials(
    model: &NativeCausalLm,
    conflict: &[Row],
    agree: &[Row],
    trained: Vec<Trial>,
) -> CausalLmResult<Value> {
    let mut trials = Vec::new();
    for (seed, arm, trace, (checkpoint, id)) in trained {
        let blend = model.restore_query_blend(&checkpoint, &id)?;
        let switched = evaluate(&blend, conflict)?;
        let agreement = evaluate(&blend, agree)?;
        trials.push(
            json!({"seed":seed,"arm":arm,"trace":trace,"checkpoint":checkpoint,
            "id":id,"conflict":switched,"agree":agreement}),
        );
    }
    Ok(Value::Array(trials))
}
