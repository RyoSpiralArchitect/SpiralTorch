// SPDX-License-Identifier: AGPL-3.0-or-later
//! Refresh the gradient, not the data: same complete batch on every step.
#[cfg(test)]
mod tests;

use super::*;
use balance::{BASES, KEEP};
use fixture::{DIRECTION_VOCAB, OBLIQUE_AXES, OBLIQUE_VOCAB, PIVOT_VOCAB};
use st_nn::causal_lm::{QueryGeometryLoss, QueryScoreBasis as Basis};

const TASKS: [[i8; 3]; 4] = [[1, 1, -1], [1, -1, 1], [-1, 1, -1], [-1, -1, 1]];
const CHUNKS: [usize; 4] = [19, 31, 41, 53];
const STEPS: usize = 32;
const DISTANCE: f64 = 0.25;
const TOLERANCE: f64 = 2e-5;
const FLOOR: f64 = 0.05;

#[derive(Serialize)]
struct Example {
    prompt: [usize; 4],
    answers: [usize; 4],
}

fn examples(test: bool) -> Vec<Example> {
    let mut out = Vec::new();
    for i in [0, 2, 4] {
        let j = (i + if test { 3 } else { 1 }) % 6;
        for (x, y) in [(6 + i, 12 + j), (12 + j, 6 + i)] {
            for k in 0..4 {
                for cue in 0..6 {
                    let answers = TASKS.map(|signs| {
                        if (signs[cue / 2] > 0) == (cue % 2 == k % 2) {
                            i
                        } else {
                            j
                        }
                    });
                    out.push(Example {
                        prompt: [DIRECTION_VOCAB + cue, x, y, PIVOT_VOCAB + k],
                        answers,
                    });
                }
            }
        }
    }
    out
}

fn rows(data: &[Example], task: usize) -> Vec<Row> {
    data.iter()
        .map(|e| {
            let [a, b, c, d] = e.prompt;
            [a, b, c, d, e.answers[task]]
        })
        .collect()
}

fn bind(
    model: &NativeCausalLm,
    basis: Basis,
    parameters: &[f32],
) -> CausalLmResult<QueryGeometryRouter> {
    model
        .query_geometry(
            QueryGeometryConfig {
                radius: 0.5,
                ..config(KEEP)
            },
            parameters.to_vec(),
        )?
        .with_score_basis(basis)
}

fn norm(parameters: &[f32]) -> f64 {
    parameters
        .iter()
        .map(|&x| f64::from(x).powi(2))
        .sum::<f64>()
        .sqrt()
}

fn difference<T: Copy + Into<f64>>(a: &[T], b: &[T]) -> f64 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b)
        .map(|(&x, &y)| (x.into() - y.into()).abs())
        .fold(0., f64::max)
}

fn loss(gate: &QueryGeometryRouter, data: &[Row]) -> CausalLmResult<QueryGeometryLoss> {
    let order: Vec<_> = (0..data.len()).collect();
    let (ids, labels) = batch(data, &order);
    let result = gate.loss_gradients(&ids, [data.len(), 5], Some(&labels))?;
    if result.target_tokens != data.len() {
        return Err("expected exactly one shifted answer per row".into());
    }
    Ok(result)
}

fn merged(gate: &QueryGeometryRouter, data: &[Row]) -> CausalLmResult<QueryGeometryLoss> {
    let mut parts = None::<QueryGeometryLoss>;
    let mut at = 0;
    for n in CHUNKS {
        let chunk = data.get(at..at + n).ok_or("short training split")?;
        let next = loss(gate, chunk)?;
        parts = Some(match parts {
            None => next,
            Some(prev) => prev.merge(&next)?,
        });
        at += n;
    }
    if at != data.len() {
        return Err("unprocessed training examples".into());
    }
    parts.ok_or_else(|| "no training examples".into())
}

#[derive(Serialize)]
struct Step {
    loss: f32,
    gradients: Vec<f32>,
    parameters: Vec<f32>,
    pivot_logit: f64,
    // Loss, gradient, center, trace and proposed parameter max differences.
    dense_errors: [f64; 5],
}

fn step(
    gate: &QueryGeometryRouter,
    data: &[Row],
    pivot: &[f64],
) -> CausalLmResult<(QueryGeometryLoss, QueryGeometryRouter, Step)> {
    let joint = merged(gate, data)?;
    let dense = loss(gate, data)?;
    let next = joint.step_pivot_at_distance(DISTANCE, pivot, 0.)?;
    let reference = dense.step_pivot_at_distance(DISTANCE, pivot, 0.)?;
    let dense_errors = [
        (f64::from(joint.loss) - f64::from(dense.loss)).abs(),
        difference(joint.gradients(), dense.gradients()),
        difference(joint.feature_centers(), dense.feature_centers()),
        difference(joint.feature_variances(), dense.feature_variances()),
        difference(next.parameters(), reference.parameters()),
    ];
    let pivot_logit = next.pivot_logits(pivot)?[0];
    if dense_errors
        .iter()
        .any(|&x| !x.is_finite() || x > TOLERANCE)
        || pivot_logit.abs() > 1e-4
    {
        return Err(format!("dense errors {dense_errors:?}, locked logit {pivot_logit}").into());
    }
    let record = Step {
        loss: joint.loss,
        gradients: joint.gradients().to_vec(),
        parameters: next.parameters().to_vec(),
        pivot_logit,
        dense_errors,
    };
    Ok((joint, next, record))
}

#[derive(Serialize)]
struct Read {
    hits: usize,
    min_margin: f64,
    max_hard_margin: f64,
    mean_nll: f64,
    predictions: Vec<score::Prediction>,
}

fn evaluate(
    model: &NativeCausalLm,
    gate: &QueryGeometryRouter,
    data: &[Row],
    hard: usize,
) -> CausalLmResult<Read> {
    let predictions = score::predictions_for::<OBLIQUE_VOCAB, 5>(model, Some(gate), data)?;
    let max_hard_margin = predictions
        .iter()
        .zip(data)
        .filter(|(_, row)| (row[0] - DIRECTION_VOCAB) / 2 == hard)
        .map(|(p, _)| p.margin)
        .fold(f64::NEG_INFINITY, f64::max);
    Ok(Read {
        hits: predictions.iter().filter(|p| p.margin > 0.).count(),
        min_margin: predictions
            .iter()
            .map(|p| p.margin)
            .fold(f64::INFINITY, f64::min),
        max_hard_margin,
        mean_nll: predictions.iter().map(|p| p.nll).sum::<f64>() / data.len() as f64,
        predictions,
    })
}

#[derive(Serialize)]
struct Endpoint {
    parameters: Vec<f32>,
    pivot_logit: f64,
    original: Read,
    transfer: Read,
}

fn passes(current: &Read, travel: &Read, radial: &Read) -> bool {
    let n = current.predictions.len();
    current.hits == n
        && current.min_margin >= FLOOR
        && [travel, radial]
            .into_iter()
            .all(|r| r.hits * 3 <= n * 2 && r.max_hard_margin < 0.)
}

struct Experiment<'a> {
    model: &'a NativeCausalLm,
    other: &'a NativeCausalLm,
    train: &'a [Example],
    test: &'a [Example],
    pivot: &'a [f64],
}

impl Experiment<'_> {
    fn fit(&self, basis: Basis, task: usize) -> CausalLmResult<serde_json::Value> {
        let train = rows(self.train, task);
        let test = rows(self.test, task);
        let mut gate = bind(self.model, basis, &[0.; WIDTH + 1])?;
        let mut steps = Vec::with_capacity(STEPS);
        let mut initial = None;
        for n in 1..=STEPS {
            let (joint, next, record) =
                step(&gate, &train, self.pivot).map_err(|e| format!("step {n}: {e}"))?;
            if n == 1 {
                initial = Some(joint);
            }
            steps.push(record);
            gate = next;
        }
        // The initial loss owns the zero-start gate, not the refreshed one.
        let first = initial.ok_or("expected at least one update")?;
        let radial = first.step_pivot_at_distance(norm(gate.parameters()), self.pivot, 0.)?;
        let travel = first.step_pivot_at_distance(STEPS as f64 * DISTANCE, self.pivot, 0.)?;
        let cos = gate
            .parameters()
            .iter()
            .zip(travel.parameters())
            .map(|(&x, &y)| f64::from(x) * f64::from(y))
            .sum::<f64>()
            / (norm(gate.parameters()) * norm(travel.parameters()));
        // The odd sign out has a wrong projection on the initial gradient.
        let hard = if TASKS[task][1] == TASKS[task][0] {
            2
        } else {
            1
        };
        let read = |g: &QueryGeometryRouter| -> CausalLmResult<Endpoint> {
            let tilted = bind(self.other, basis, g.parameters())?;
            Ok(Endpoint {
                parameters: g.parameters().to_vec(),
                pivot_logit: g.pivot_logits(self.pivot)?[0],
                original: evaluate(self.model, g, &test, hard)?,
                transfer: evaluate(self.other, &tilted, &test, hard)?,
            })
        };
        let refreshed = read(&gate)?;
        let travel = read(&travel)?;
        let radial = read(&radial)?;
        Ok(json!({
            "basis":basis.key(),"task":task,"hard_axis":hard,"steps":steps,
            "direction_cosine":cos,"refreshed":refreshed,"travel":travel,"radial":radial,
            "original_pass":passes(&refreshed.original,&travel.original,&radial.original),
            "transfer_pass":passes(&refreshed.transfer,&travel.transfer,&radial.transfer)
        }))
    }
}

pub fn report(run: bool) -> CausalLmResult<serde_json::Value> {
    let (model, config, digest) = fixture::oblique_decoder(false)?;
    let (other, config2, changed) = fixture::oblique_decoder(true)?;
    assert_eq!(config, config2);
    assert_ne!(digest, changed);
    let train = examples(false);
    let test = examples(true);
    let zero = [0.; WIDTH + 1];
    let gate = bind(&model, BASES[0], &zero)?;
    let cfg = gate.config();
    let n = BASES.len() * TASKS.len();
    let mut out = json!({"plan":{
        "config":config,"archive_sha256":[digest,changed],"tasks":TASKS,"axes":OBLIQUE_AXES,
        "train":train,"test":test,"chunks":CHUNKS,"steps":STEPS,"distance":DISTANCE,
        "bases":BASES.map(Basis::key),"mobility":0,"initial_parameters":zero,
        "curvature":cfg.curvature,"layer":cfg.layer,"radius":cfg.radius,"decay":cfg.decay,
        "raw_gain":cfg.raw_gain,"updates":n*STEPS,"loss_calls":n*STEPS*(CHUNKS.len()+1),
        "training_rows":n*STEPS*train.len()*2,"predictions":n*test.len()*6,
        "dense_tolerance":TOLERANCE,"margin_floor":FLOOR
    }});
    if !run {
        return Ok(out);
    }
    let prompts: Vec<_> = train.iter().flat_map(|e| e.prompt).collect();
    let pivot = gate.prefix_pivot(&prompts, [train.len(), 4])?;
    out["pivot"] = json!(pivot);
    let experiment = Experiment {
        model: &model,
        other: &other,
        train: &train,
        test: &test,
        pivot: &pivot,
    };
    out["fits"] = json!([]);
    for basis in BASES {
        for task in 0..TASKS.len() {
            match experiment.fit(basis, task) {
                Ok(fit) => out["fits"].as_array_mut().unwrap().push(fit),
                Err(error) => {
                    out["status"] = json!("incomplete");
                    out["failure"] =
                        json!({"basis":basis.key(),"task":task,"error":error.to_string()});
                    return Ok(out);
                }
            }
        }
    }
    out["status"] = json!("complete");
    Ok(out)
}
