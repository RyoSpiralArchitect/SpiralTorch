//! One negative full-softmax gradient direction, fitted on the frozen base rows.
//! Gain trials reuse sparse masses and score the exact rounded columns used by inference.
use super::*;
use crate::causal_lm::context::AnswerCost;
#[cfg(test)]
use crate::causal_lm::Tensor;
use std::collections::BTreeSet;

pub(crate) struct Decision {
    pub target: usize,
    pub hidden: Vec<f32>,
    pub logits: CapturedOutput,
}
pub(crate) struct Case {
    pub prompt: [u8; 32],
    pub decisions: Vec<Decision>,
}

#[derive(Debug, Serialize)]
pub struct CausalLmDelegateResponseReport {
    pub schema: &'static str,
    pub head_id: String,
    pub gate_id: String,
    pub features: DelegateFeatures,
    pub answers: usize,
    pub decisions: usize,
    pub support: Vec<usize>,
    pub candidates: usize,
    pub max_gain: f64,
    pub l2: f64,
    pub ticks: u16,
    pub gain: f64,
    pub before_mean_nll: f64,
    pub deployed_mean_nll: f64,
    pub regularized_loss: f64,
    /// Differences are computed before rounding the two absolute means.
    pub mean_nll_change: f64,
    pub regularized_loss_change: f64,
    pub deployed_id: Option<String>,
    pub status: &'static str,
}
pub struct CausalLmDelegateResponseUpdate {
    pub report: CausalLmDelegateResponseReport,
    pub response: Option<NativeCausalLmSpanDelegateResponse>,
}

struct Sample {
    partition: storage::FullPartition,
    x: Vec<f64>,
    mass: Vec<f64>,
    base: Vec<f32>,
    label: usize,
    tokens: usize,
}
struct Line {
    s: Sample,
    d: Vec<f64>,
}
const L2: f64 = 1. / 32.;

fn sample(
    v: &Decision,
    tokens: usize,
    ids: &[usize],
    mode: DelegateFeatures,
) -> CausalLmResult<Sample> {
    let (base, partition) = v.logits.project(ids)?;
    let mass = base.iter().map(|&z| partition.mass(z)).collect();
    let label = ids
        .binary_search(&v.target)
        .map_err(|_| "unknown training target")?;
    Ok(Sample {
        partition,
        x: mode.input(&v.hidden)?,
        mass,
        base,
        label,
        tokens,
    })
}

fn trial(l: &Line, t: u16) -> CausalLmResult<[f64; 4]> {
    let mut den = Sum::default();
    let mut label = l.s.base[l.s.label];
    for (i, (&p, &z)) in l.s.mass.iter().zip(&l.s.base).enumerate() {
        let next = shifted(z, l.d[i], t)?;
        let change = f64::from(next) - f64::from(z);
        den.add(p * libm::expm1(change));
        if i == l.s.label {
            label = next;
        }
    }
    let log_mass_change = libm::log1p(den.value());
    if !log_mass_change.is_finite() {
        return Err("invalid full-vocabulary response trial".into());
    }
    Ok(l.s.partition.terms(label, log_mass_change))
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn fit(
    cases: &[Case],
    base: &str,
    head: &str,
    gate: &str,
    policy: CausalLmSpanQueryPolicy,
    width: usize,
    vocab: usize,
    mode: DelegateFeatures,
    max_gain: f64,
) -> CausalLmResult<CausalLmDelegateResponseUpdate> {
    if cases.is_empty() || !(0. ..=16.).contains(&max_gain) || !(1..=MAX_WIDTH).contains(&width) {
        return Err(
            "expected delegate examples, supported hidden width and a finite gain in [0,16]".into(),
        );
    }
    let ids: Vec<_> = cases
        .iter()
        .flat_map(|c| c.decisions.iter().map(|d| d.target))
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect();
    let dim = mode.dim(width);
    if ids.is_empty()
        || ids.len() > MAX_COLUMNS
        || ids.len() * dim > MAX_PARAMS
        || ids.iter().any(|&i| i >= vocab)
    {
        return Err("delegate response support exceeds limits".into());
    }
    let mut grad = vec![vec![Sum::default(); dim]; ids.len()];
    let mut samples = vec![];
    let mut initial = AnswerCost::default();
    for c in cases {
        if !(1..=crate::causal_lm::NativeCausalLmSpanCommandFit::MAX_ANSWER)
            .contains(&c.decisions.len())
        {
            return Err("invalid delegate answer length".into());
        }
        let weight = 1. / (cases.len() as f64 * c.decisions.len() as f64);
        for d in &c.decisions {
            if d.hidden.len() != width || d.logits.vocabulary() != vocab {
                return Err("bad retained delegate shape".into());
            }
            let s = sample(d, c.decisions.len(), &ids, mode)?;
            for (i, g) in grad.iter_mut().enumerate() {
                let coef = weight * (f64::from((i == s.label) as u8) - s.mass[i]);
                for (out, &x) in g.iter_mut().zip(&s.x) {
                    out.add(coef * x)
                }
            }
            initial.add_token(s.tokens, s.partition.terms(s.base[s.label], 0.));
            samples.push(s);
        }
    }
    let count = cases.len();
    let decisions = samples.len();
    let peak = grad
        .iter()
        .flatten()
        .map(|v| v.value().abs())
        .fold(0., f64::max);
    if !peak.is_finite() {
        return Err("nonfinite response gradient".into());
    }
    let mut packed = vec![];
    let (mut best, mut deployed) = (initial.clone(), initial.clone());
    let (mut winner, mut trials) = (0u16, 1usize);
    let limit = (max_gain * SCALE).floor() as u16;
    if limit > 0 && peak > 0. {
        for (&id, g) in ids.iter().zip(&grad) {
            packed.push((
                id,
                g.iter()
                    .map(|v| libm::round(v.value() / peak * 32767.) as i16)
                    .collect::<Vec<_>>(),
            ));
        }
        let inv = inverse_norm(&packed);
        let lines: Vec<_> = samples
            .into_iter()
            .map(|s| Line {
                d: packed
                    .iter()
                    .map(|(_, r)| projection(r, &s.x, inv))
                    .collect(),
                s,
            })
            .collect();
        let mut prev = 0;
        for i in 1..=64 {
            let t = (u32::from(limit) * i / 64) as u16;
            if t == prev {
                continue;
            }
            prev = t;
            trials += 1;
            let mut absolute = AnswerCost::default();
            for l in &lines {
                absolute.add_token(l.s.tokens, trial(l, t)?);
            }
            // Use one unrounded objective for admission, reporting and signed changes.
            let g = f64::from(t) / SCALE;
            let mut penalized = absolute.clone();
            penalized.add_mean_penalty(count, 0.5 * L2 * g * g);
            if penalized.compare(&best).is_lt() {
                best = penalized;
                deployed = absolute;
                winner = t
            }
        }
    }
    let response = if winner == 0 {
        None
    } else {
        Some(NativeCausalLmSpanDelegateResponse::admit(Stored {
            schema: SCHEMA.into(),
            base: base.into(),
            head: head.into(),
            gate: gate.into(),
            policy,
            width,
            vocabulary: vocab,
            features: mode,
            ticks: winner,
            rows: packed,
        })?)
    };
    let gain = f64::from(winner) / SCALE;
    Ok(CausalLmDelegateResponseUpdate {
        report: CausalLmDelegateResponseReport {
            schema: "spiraltorch.delegate_response_fit.v1",
            head_id: head.into(),
            gate_id: gate.into(),
            features: mode,
            answers: cases.len(),
            decisions,
            support: ids,
            candidates: trials,
            max_gain,
            l2: L2,
            ticks: winner,
            gain,
            before_mean_nll: initial.answer_mean(count),
            deployed_mean_nll: deployed.answer_mean(count),
            regularized_loss: best.answer_mean(count),
            mean_nll_change: deployed.difference(&initial).answer_mean(count),
            regularized_loss_change: best.difference(&initial).answer_mean(count),
            deployed_id: response.as_ref().map(|a| a.artifact_id().into()),
            status: if winner != 0 {
                "accepted"
            } else if limit == 0 {
                "zero_budget"
            } else {
                "kept_base"
            },
        },
        response,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    fn nll(z: &[f32], y: usize) -> f64 {
        let h = f64::from(z.iter().copied().fold(f32::NEG_INFINITY, f32::max));
        (h - f64::from(z[y])) + libm::log(z.iter().map(|&v| libm::exp(f64::from(v) - h)).sum())
    }
    #[test]
    fn sparse_trial_matches_rounded_dense_full_vocab_including_unseen_competitors() {
        let z = vec![-2.1, 3.2, 0.01234567, -0.75, 8.9];
        let d = Decision {
            hidden: vec![1., -2.],
            target: 2,
            logits: Tensor::from_vec(1, 5, z.clone()).unwrap().into(),
        };
        let s = sample(&d, 2, &[0, 2, 3], DelegateFeatures::HiddenAffine).unwrap();
        let l = Line {
            s,
            d: vec![-0.35, 0.52, -0.12],
        };
        for t in [1, 37, 1024, 8897, 16384] {
            let mut a = z.clone();
            for (j, id) in [0, 2, 3].into_iter().enumerate() {
                a[id] = (f64::from(a[id]) + f64::from(t) * l.d[j] / 1024.) as f32;
            }
            let deployed: f64 = trial(&l, t).unwrap().into_iter().sum();
            assert!((deployed - nll(&a, 2)).abs() < 2e-12);
        }
    }
    #[test]
    fn no_gain_without_data_or_with_zero_budget() {
        let policy = CausalLmSpanQueryPolicy {
            boundary_id: 0,
            max_query_tokens: 2,
        };
        assert!(fit(&[], "b", "h", "g", policy, 2, 3, DelegateFeatures::Bias, 1.).is_err());
        let c = Case {
            prompt: [0; 32],
            decisions: vec![Decision {
                target: 1,
                hidden: vec![0., 0.],
                logits: Tensor::from_vec(1, 3, vec![0.; 3]).unwrap().into(),
            }],
        };
        let r = fit(
            &[c],
            "b",
            "h",
            "g",
            policy,
            2,
            3,
            DelegateFeatures::HiddenAffine,
            0.,
        )
        .unwrap();
        assert!(r.response.is_none());
        assert_eq!(r.report.status, "zero_budget");
        assert_eq!(r.report.candidates, 1);
    }
}
