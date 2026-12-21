// SPDX-License-Identifier: AGPL-3.0-or-later
//! Do identical prompts learn different two-axis rules from the answers alone?
mod measure;
#[cfg(test)]
mod tests;

use super::*;
use balance::{BASES, KEEP};
use fixture::{DIRECTION_CUES, DIRECTION_VOCAB, PIVOT_VOCAB};
use measure::{evaluate, Frames, Read};
use rand::{seq::SliceRandom, SeedableRng};
use rand_chacha::ChaCha8Rng;
use st_nn::causal_lm::QueryScoreBasis as Basis;

const TASKS: [[i8; 2]; 4] = [[1, 1], [1, -1], [-1, 1], [-1, -1]];
const SEEDS: [u64; 3] = [83, 127, 173];
const DISTANCE: f64 = 1. / 32.;
type Parameters = [f32; WIDTH + 1];
const ZERO: Parameters = [0.; WIDTH + 1];

#[derive(Serialize)]
struct Example {
    prompt: [usize; 4],
    answers: [usize; 4],
}

fn examples(rows: &[Row]) -> Vec<Example> {
    let mut result = Vec::new();
    for pair in rows.chunks_exact(2) {
        let [_, x, y, _, a] = pair[0];
        let b = pair[1][4];
        for r in 0..4 {
            for (k, cue) in DIRECTION_CUES.into_iter().enumerate() {
                let same_sign = r % 2 == k % 2;
                let answers = TASKS.map(|s| if (s[k / 2] == 1) == same_sign { a } else { b });
                result.push(Example {
                    prompt: [cue, x, y, PIVOT_VOCAB + r],
                    answers,
                });
            }
        }
    }
    result
}

#[derive(Serialize)]
struct Schedule {
    seed: u64,
    order: Vec<usize>,
    permuted_labels: Vec<usize>,
}

impl Schedule {
    fn new(n: usize, seed: u64) -> Self {
        let mut rng = ChaCha8Rng::seed_from_u64(seed + 10000);
        let mut permuted_labels: Vec<_> = (0..n).collect();
        for group in permuted_labels.chunks_exact_mut(DIRECTION_CUES.len()) {
            group.shuffle(&mut rng);
        }
        Self {
            seed,
            order: strata::permute(n, seed),
            permuted_labels,
        }
    }
}

#[derive(Serialize, Clone, Copy, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
enum Supervision {
    Aligned,
    Permuted,
}

fn windows(train: &[Example], schedule: &Schedule, task: usize, kind: Supervision) -> Vec<Row> {
    train
        .iter()
        .enumerate()
        .map(|(i, e)| {
            let source = match kind {
                Supervision::Aligned => i,
                Supervision::Permuted => schedule.permuted_labels[i],
            };
            let [cue, x, y, r] = e.prompt;
            [cue, x, y, r, train[source].answers[task]]
        })
        .collect()
}

fn bind(
    model: &NativeCausalLm,
    basis: Basis,
    decay: f32,
    p: &Parameters,
) -> CausalLmResult<QueryGeometryRouter> {
    model
        .query_geometry(
            QueryGeometryConfig {
                radius: 0.5,
                ..config(decay)
            },
            p.to_vec(),
        )?
        .with_score_basis(basis)
}

struct Experiment<'a> {
    model: &'a NativeCausalLm,
    other: &'a NativeCausalLm,
    train: &'a [Example],
    test: &'a [Example],
    pivot: &'a [f64],
}

#[derive(Serialize)]
struct Step {
    loss: f32,
    gradients: Parameters,
    parameters: Parameters,
    pivot_logit: f64,
}

#[derive(Serialize)]
struct Fit {
    task: usize,
    supervision: Supervision,
    steps: Vec<Step>,
    full: Frames,
    short: Read,
    first_only: Option<Frames>,
    correct_signs: bool,
}

impl Experiment<'_> {
    fn fit(
        &self,
        schedule: &Schedule,
        basis: Basis,
        task: usize,
        kind: Supervision,
    ) -> CausalLmResult<Fit> {
        let rows = windows(self.train, schedule, task, kind);
        let mut gate = bind(self.model, basis, KEEP, &ZERO)?;
        let mut steps = Vec::new();
        for (i, group) in schedule.order.chunks_exact(BATCH).enumerate() {
            let (ids, labels) = batch(&rows, group);
            let step = i + 1;
            let loss = gate
                .loss_gradients(&ids, [BATCH, 5], Some(&labels))
                .map_err(|e| format!("step {step} loss: {e}"))?;
            if loss.target_tokens != BATCH || !loss.loss.is_finite() {
                return Err(format!("step {step}: expected four scored answers").into());
            }
            gate = loss
                .step_pivot_at_distance(DISTANCE, self.pivot, 0.)
                .map_err(|e| format!("step {step} pivot: {e}"))?;
            let pivot_logit = gate.pivot_logits(self.pivot)?[0];
            if pivot_logit.abs() > 1e-4 {
                return Err(format!("step {step}: locked log odds drift").into());
            }
            steps.push(Step {
                loss: loss.loss,
                gradients: loss.gradients().try_into()?,
                parameters: gate.parameters().try_into()?,
                pivot_logit,
            });
        }
        let endpoint = &steps.last().ok_or("empty order")?.parameters;
        let full = self.frames(basis, endpoint, task)?;
        let short = evaluate(
            self.model,
            Some(&bind(self.model, basis, 0., endpoint)?),
            self.test,
            task,
        )?;
        let first_only = if kind == Supervision::Aligned {
            let first = steps[0].parameters.map(|v| v * steps.len() as f32);
            Some(self.frames(basis, &first, task)?)
        } else {
            None
        };
        // The innovation subtracts the retained cue; the desired slope has opposite sign.
        let correct_signs = [1, 4]
            .into_iter()
            .zip(TASKS[task])
            .all(|(j, sign)| endpoint[j + 1] * f32::from(sign) < 0.);
        Ok(Fit {
            task,
            supervision: kind,
            steps,
            full,
            short,
            first_only,
            correct_signs,
        })
    }
}

pub fn report(run: bool) -> CausalLmResult<serde_json::Value> {
    let (model, config, digest) = fixture::direction_decoder(false)?;
    let (other, config2, changed) = fixture::direction_decoder(true)?;
    assert_eq!(config, config2);
    assert_ne!(digest, changed);
    let (train, test) = fixture::rows();
    let (train, test) = (examples(&train), examples(&test));
    let schedules = SEEDS.map(|seed| Schedule::new(train.len(), seed));
    let gate = bind(&model, BASES[0], KEEP, &ZERO)?;
    let cfg = gate.config();
    let mut fixed = ZERO;
    fixed[2] = (-6. / 2f64.sqrt()) as f32;
    fixed[5] = fixed[2];
    let n = SEEDS.len() * BASES.len() * TASKS.len();
    let mut out = json!({"plan":{
        "config":config,"archive_sha256":[digest,changed],"tasks":TASKS,
        "train":train,"test":test,"schedules":schedules,"batch":BATCH,
        "distance":DISTANCE,"epochs":1,"decay":KEEP,"short_decay":0,"mobility":0,
        "layer":cfg.layer,"radius":cfg.radius,"raw_gain":cfg.raw_gain,"curvature":cfg.curvature,
        "bases":BASES.map(Basis::key),"initial_parameters":ZERO,"fixed":fixed,
        "updates":n*2*(train.len()/BATCH),"predictions":(n*8+2*BASES.len()+2)*test.len(),
        "margin_floor":0.05,"label_gain":0.20,"first_gain":0.10
    }});
    if !run {
        return Ok(out);
    }
    let prompts: Vec<_> = train.iter().flat_map(|e| e.prompt).collect();
    let shape = [train.len(), 4];
    let features = gate.prefix_features(&prompts, shape)?;
    let pivot = gate.prefix_pivot(&prompts, shape)?;
    check_features(&features, &pivot, train.len())?;
    out["features"] = json!(features);
    out["pivot"] = json!(pivot);
    let experiment = Experiment {
        model: &model,
        other: &other,
        train: &train,
        test: &test,
        pivot: &pivot,
    };
    experiment.run(&mut out, &schedules, &fixed)?;
    Ok(out)
}

fn check_features(features: &[f32], pivot: &[f64], rows: usize) -> CausalLmResult<()> {
    if features.len() != rows * WIDTH || pivot.len() != WIDTH || rows % 4 != 0 || rows == 0 {
        return Err("wrong component matrix shape".into());
    }
    let mut sums = [0.; WIDTH];
    for quartet in features.chunks_exact(4 * WIDTH) {
        for (k, row) in quartet.chunks_exact(WIDTH).enumerate() {
            for (j, &x) in row.iter().enumerate() {
                sums[j] += f64::from(x);
                if [1, 4].contains(&j) {
                    let sign = if k % 2 == 0 { -1. } else { 1. };
                    let want = if [1, 4][k / 2] == j {
                        sign * KEEP * KEEP * std::f32::consts::FRAC_1_SQRT_2
                    } else {
                        0.
                    };
                    if (x - want).abs() > 1e-5 {
                        return Err("unexpected retained cue coordinate".into());
                    }
                } else if x != quartet[j] {
                    return Err("cue affected an unrelated feature".into());
                }
            }
        }
    }
    if sums
        .iter()
        .zip(pivot)
        .any(|(&x, &mu)| x / rows as f64 != mu)
    {
        return Err("feature mean does not match the training pivot".into());
    }
    Ok(())
}
