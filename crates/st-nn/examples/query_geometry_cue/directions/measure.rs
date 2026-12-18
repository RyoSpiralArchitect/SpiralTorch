// SPDX-License-Identifier: AGPL-3.0-or-later
//! Reuse each prediction across labels; never pass a task ID to the decoder.
use super::*;

#[derive(Serialize)]
struct Stats {
    hits: usize,
    complete: usize,
    min_margin: f64,
    mean_nll: f64,
}

#[derive(Serialize)]
pub(super) struct Read {
    by_task: [Stats; 4],
    max_quartet_logit_span: f64,
    predictions: Vec<score::Prediction>,
}

fn quartet_span(group: [&[f64]; 4]) -> f64 {
    (0..group[0].len())
        .map(|j| {
            let values = group.map(|row| row[j]);
            values.into_iter().fold(f64::NEG_INFINITY, f64::max)
                - values.into_iter().fold(f64::INFINITY, f64::min)
        })
        .fold(0., f64::max)
}

pub(super) fn evaluate(
    model: &NativeCausalLm,
    gate: Option<&QueryGeometryRouter>,
    test: &[Example],
    task: usize,
) -> CausalLmResult<Read> {
    let rows: Vec<Row> = test
        .iter()
        .map(|e| {
            let [a, b, c, d] = e.prompt;
            [a, b, c, d, e.answers[task]]
        })
        .collect();
    let predictions = score::predictions_for::<DIRECTION_VOCAB, 5>(model, gate, &rows)?;
    if predictions.is_empty() || predictions.len() % 4 != 0 {
        return Err("expected complete cue quartets".into());
    }
    let max_quartet_logit_span = predictions
        .chunks_exact(4)
        .map(|part| quartet_span(std::array::from_fn(|i| part[i].logits.as_slice())))
        .fold(0., f64::max);
    let by_task = std::array::from_fn(|i| {
        let mut nll = 0.;
        let margins: Vec<_> = test
            .iter()
            .zip(&predictions)
            .map(|(e, o)| {
                let target = e.answers[i];
                // Reuse the normalizer of the stored prediction.
                nll += o.nll + o.logits[e.answers[task]] - o.logits[target];
                let other = o
                    .logits
                    .iter()
                    .enumerate()
                    .filter_map(|(j, &v)| (j != target).then_some(v))
                    .fold(f64::NEG_INFINITY, f64::max);
                o.logits[target] - other
            })
            .collect();
        Stats {
            hits: margins.iter().filter(|&&v| v > 0.).count(),
            complete: margins
                .chunks_exact(4)
                .filter(|chunk| chunk.iter().all(|&v| v > 0.))
                .count(),
            min_margin: margins.into_iter().fold(f64::INFINITY, f64::min),
            mean_nll: nll / test.len() as f64,
        }
    });
    Ok(Read {
        by_task,
        max_quartet_logit_span,
        predictions,
    })
}

#[derive(Serialize)]
pub(super) struct Frames {
    original: Read,
    transfer: Read,
}

impl Frames {
    fn at(&self, transfer: bool) -> &Read {
        if transfer {
            &self.transfer
        } else {
            &self.original
        }
    }
}

fn summary(fits: &[Fit], fixed: &Frames, n: usize) -> serde_json::Value {
    let mut out = serde_json::Map::new();
    for transfer in [false, true] {
        let name = if transfer { "transfer" } else { "original" };
        let hits = |r: &Fit| r.full.at(transfer).by_task[r.task].hits;
        let aligned: Vec<_> = fits
            .iter()
            .filter(|f| f.supervision == Supervision::Aligned)
            .collect();
        let permuted: Vec<_> = fits
            .iter()
            .filter(|f| f.supervision == Supervision::Permuted)
            .collect();
        for group in [&aligned, &permuted] {
            assert!(group.iter().map(|f| f.task).eq(0..TASKS.len()));
        }
        let total = TASKS.len() * n;
        let matched: usize = aligned.iter().map(|f| hits(f)).sum();
        let sham: usize = permuted.iter().map(|f| hits(f)).sum();
        let first: usize = aligned
            .iter()
            .map(|f| f.first_only.as_ref().unwrap().at(transfer).by_task[f.task].hits)
            .sum();
        let blind: usize = fixed.at(transfer).by_task.iter().map(|s| s.hits).sum();
        let behavior = aligned.iter().all(|f| {
            hits(f) == n
                && f.full.at(transfer).by_task[f.task].min_margin >= 0.05
                && f.correct_signs
                && f.short.by_task[f.task].complete == 0
                && f.short.max_quartet_logit_span == 0.
        });
        // Integer comparisons make the inclusive gain cutoffs exact.
        out.insert(
            name.to_owned(),
            json!({
                "total":total,"aligned":matched,"permuted":sham,"fixed":blind,"first_only":first,
                "behavior_pass":behavior,
                "label_gain_pass":5*matched>=5*sham.max(blind)+total,
                "first_gain_pass":10*matched>=10*first+total,
            }),
        );
    }
    serde_json::Value::Object(out)
}

// Commit each control frame before attempting the next one.
fn record_control(
    out: &mut serde_json::Value,
    control: &str,
    basis: Option<&str>,
    frame: &str,
    result: CausalLmResult<Read>,
) -> CausalLmResult<Option<Read>> {
    match result {
        Ok(read) => {
            let target = match basis {
                Some(key) => &mut out[control][key],
                None => &mut out[control],
            };
            target[frame] = serde_json::to_value(&read)?;
            Ok(Some(read))
        }
        Err(error) => {
            out["status"] = json!("incomplete");
            out["failure"] = json!({"control":control,"basis":basis,"frame":frame,
                "error":error.to_string()});
            Ok(None)
        }
    }
}

#[cfg(test)]
#[test]
fn a_failed_control_preserves_prior_frames_and_blocks() {
    let mut out = json!({"blocks":[{"seed":83}],"fixed":{"second":{"original":true}}});
    let result = record_control(
        &mut out,
        "fixed",
        Some("second"),
        "transfer",
        Err("synthetic control failure".into()),
    )
    .unwrap();
    assert!(result.is_none());
    assert_eq!(out["status"], "incomplete");
    assert_eq!(out["failure"]["frame"], "transfer");
    assert_eq!(out["failure"]["basis"], "second");
    assert_eq!(out["blocks"][0]["seed"], 83);
    assert_eq!(out["fixed"]["second"]["original"], true);
}

#[cfg(test)]
#[test]
fn span_checks_every_logit_not_just_the_winner_or_first_row() {
    let first = [3., 0.];
    assert_eq!(quartet_span([&first; 4]), 0.);
    assert_eq!(quartet_span([&first, &[3., -1.], &[3., 2.], &first]), 3.);
}

impl Experiment<'_> {
    pub(super) fn frames(
        &self,
        basis: Basis,
        params: &Parameters,
        task: usize,
    ) -> CausalLmResult<Frames> {
        Ok(Frames {
            original: evaluate(
                self.model,
                Some(&bind(self.model, basis, KEEP, params)?),
                self.test,
                task,
            )?,
            transfer: evaluate(
                self.other,
                Some(&bind(self.other, basis, KEEP, params)?),
                self.test,
                task,
            )?,
        })
    }

    pub(super) fn run(
        &self,
        out: &mut serde_json::Value,
        schedules: &[Schedule],
        fixed: &Parameters,
    ) -> CausalLmResult<()> {
        out["ordinary"] = json!({});
        out["fixed"] = json!({});
        out["blocks"] = json!([]);
        for (frame, model) in [("original", self.model), ("transfer", self.other)] {
            if record_control(
                out,
                "ordinary",
                None,
                frame,
                evaluate(model, None, self.test, 0),
            )?
            .is_none()
            {
                return Ok(());
            }
        }
        for basis in BASES {
            let key = basis.key();
            out["fixed"][&key] = json!({});
            let mut control = |frame, model: &NativeCausalLm| {
                let read = bind(model, basis, KEEP, fixed)
                    .and_then(|gate| evaluate(model, Some(&gate), self.test, 0));
                record_control(out, "fixed", Some(&key), frame, read)
            };
            let Some(original) = control("original", self.model)? else {
                return Ok(());
            };
            let Some(transfer) = control("transfer", self.other)? else {
                return Ok(());
            };
            let blind = Frames { original, transfer };
            for schedule in schedules {
                let mut fits = Vec::new();
                for supervision in [Supervision::Aligned, Supervision::Permuted] {
                    for task in 0..TASKS.len() {
                        match self.fit(schedule, basis, task, supervision) {
                            Ok(f) => fits.push(f),
                            Err(error) => {
                                out["status"] = json!("incomplete");
                                out["failure"] = json!({"basis":key,"seed":schedule.seed,
                                    "supervision":supervision,"task":task,"error":error.to_string()});
                                out["partial_fits"] = serde_json::to_value(fits)?;
                                return Ok(());
                            }
                        }
                    }
                }
                let summary = summary(&fits, &blind, self.test.len());
                out["blocks"].as_array_mut().unwrap().push(json!({
                    "basis":key,"seed":schedule.seed,"summary":summary,"fits":fits
                }));
            }
        }
        out["status"] = json!("complete");
        Ok(())
    }
}
