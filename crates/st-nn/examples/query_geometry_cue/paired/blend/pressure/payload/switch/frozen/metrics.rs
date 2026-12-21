// SPDX-License-Identifier: AGPL-3.0-or-later
//! Rescore a trusted frozen report without loading the decoder or fitting a model.
use super::*;
use serde::Serialize;

#[derive(Deserialize)]
struct Report {
    plan: Plan,
    trials: Vec<Output>,
}

#[derive(Deserialize)]
struct Plan {
    schema: String,
    conflict: Vec<Row>,
    agree: Vec<Row>,
    parent_ids: [String; 3],
    vocabulary_pairs: Option<[usize; ANSWERS]>,
}

#[derive(Deserialize)]
struct Output {
    seed: u64,
    arm: String,
    id: String,
    conflict: Packed,
    agree: Packed,
}

#[derive(Deserialize)]
struct Packed {
    logits: Vec<[f64; ANSWERS]>,
}

#[derive(Default, Clone, Copy, Serialize)]
struct Costs {
    nll: f64,
    answer_set: f64,
    symbol: f64,
    source_bit: f64,
}

fn softplus(x: f64) -> f64 {
    x.max(0.) + (-x.abs()).exp().ln_1p()
}

// P(answer) = P(in answer set) P(symbol | set) P(bit | symbol).
// The omitted vocabulary logits are all zero, not minus infinity.
fn costs(logits: &[f64; ANSWERS], target: usize) -> Costs {
    let best = logits.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let log_z = logits.iter().map(|x| (x - best).exp()).sum::<f64>().ln();
    let other = logits[target ^ SYMBOLS];
    let pair_best = logits[target].max(other);
    let pair_log_z = softplus(-(logits[target] - other).abs());
    let answer_set = softplus(((SWITCH_VOCAB - ANSWERS) as f64).ln() - best - log_z);
    let symbol = (best - pair_best) + (log_z - pair_log_z);
    let source_bit = softplus(other - logits[target]);
    Costs {
        nll: answer_set + symbol + source_bit,
        answer_set,
        symbol,
        source_bit,
    }
}

#[derive(Default, Serialize)]
struct Summary {
    nll: f64,
    correct: usize,
    complete_quartets: usize,
    #[serde(skip)]
    complete_mask: Vec<bool>,
    high_past: Costs,
    high_current: Costs,
}

impl Packed {
    fn summarize(&self, rows: &[Row]) -> CausalLmResult<Summary> {
        summarize_logits(&self.logits, rows)
    }
}

fn summarize_logits(logits: &[[f64; ANSWERS]], rows: &[Row]) -> CausalLmResult<Summary> {
    if logits.len() != rows.len() {
        return Err("incomplete frozen read".into());
    }
    let mut out = Summary::default();
    let mut counts = [0; 2];
    let mut complete = true;
    for (i, (l, row)) in logits.iter().zip(rows).enumerate() {
        if !l
            .iter()
            .all(|v| v.is_finite() && v.abs() <= f64::from(f32::MAX))
        {
            return Err("invalid frozen logits".into());
        }
        let target = row[4];
        let hit = l[target] > 0.
            && l.iter()
                .enumerate()
                .all(|(j, &x)| j == target || x < l[target]);
        out.correct += usize::from(hit);
        complete &= hit;
        if i % 4 == 3 {
            out.complete_quartets += usize::from(complete);
            out.complete_mask.push(complete);
            complete = true;
        }
        let c = costs(l, target);
        out.nll += c.nll;
        let code = row[3] - READ;
        if PRESSURE_Q[code % PRESSURE_Q.len()] == 1.2 {
            let current = code / (4 * PRESSURE_Q.len());
            counts[current] += 1;
            let total = if current == 0 {
                &mut out.high_past
            } else {
                &mut out.high_current
            };
            total.nll += c.nll;
            total.answer_set += c.answer_set;
            total.symbol += c.symbol;
            total.source_bit += c.source_bit;
        }
    }
    if counts != [512, 512] {
        return Err("unexpected high-radius group sizes".into());
    }
    out.nll /= rows.len() as f64;
    for c in [&mut out.high_past, &mut out.high_current] {
        c.nll /= 512.;
        c.answer_set /= 512.;
        c.symbol /= 512.;
        c.source_bit /= 512.;
    }
    Ok(out)
}

#[derive(Serialize)]
pub(super) struct Scores {
    seed: u64,
    arm: String,
    conflict: Summary,
    agree: Summary,
}

impl Scores {
    fn keeps_quartets(&self, control: &Self) -> bool {
        [
            (&self.conflict, &control.conflict),
            (&self.agree, &control.agree),
        ]
        .into_iter()
        .all(|(trial, base)| {
            trial.complete_mask.len() == base.complete_mask.len()
                && trial
                    .complete_mask
                    .iter()
                    .zip(&base.complete_mask)
                    .all(|(&now, &was)| !was || now)
        })
    }

    pub(super) fn from_logits(
        seed: u64,
        arm: &str,
        conflict: &[[f64; ANSWERS]],
        agreement: &[[f64; ANSWERS]],
        conflict_rows: &[Row],
        agreement_rows: &[Row],
    ) -> CausalLmResult<Self> {
        Ok(Self {
            seed,
            arm: arm.into(),
            conflict: summarize_logits(conflict, conflict_rows)?,
            agree: summarize_logits(agreement, agreement_rows)?,
        })
    }

    pub(super) fn improves_without_drops(&self, control: &Self) -> bool {
        self.improves_source(control) && self.keeps_quartets(control)
    }

    fn improves_source(&self, control: &Self) -> bool {
        self.conflict.high_current.source_bit < control.conflict.high_current.source_bit
            && self.conflict.nll < control.conflict.nll
    }

    pub(super) fn preserves_parent(&self, control: &Self) -> bool {
        const EPS: f64 = 1e-6;
        self.improves_without_drops(control)
            && self.conflict.high_current.symbol <= control.conflict.high_current.symbol + EPS
            && self.conflict.high_past.nll <= control.conflict.high_past.nll + EPS
            && self.agree.nll <= control.agree.nll + EPS
    }

    fn passes(&self, control: &Self) -> bool {
        self.conflict.high_past.nll < control.conflict.high_past.nll
            && self.conflict.high_current.nll <= control.conflict.high_current.nll
            && self.conflict.nll <= control.conflict.nll
            && self.keeps_quartets(control)
    }
}

pub(crate) fn score(reader: impl Read, sha256: &str) -> CausalLmResult<Value> {
    let Report { plan, trials } = read_pinned(reader, sha256)?;
    let probes = samples(2, 2..PRESSURE_Q.len());
    let mass = plan.schema == "st.query_compass_mass.v1";
    let arms: &[&str] = if mass {
        &mass::NAMES
    } else {
        &alignment::PARITY_FITS
    };
    let n = arms.len();
    if !(mass || plan.schema == "st.query_compass_frozen.v1")
        || trials.len() != 3 * n
        || plan.vocabulary_pairs != mass.then_some(mass::PAIRS)
        || plan.conflict != expand(&probes, true)
        || plan.agree != expand(&probes, false)
    {
        return Err("expected the frozen probes in canonical order".into());
    }
    if mass && trials.chunks_exact(n).any(|g| g[1].id != g[2].id) {
        return Err("read-only arm must reuse the ordinary checkpoint".into());
    }
    let mut scores = Vec::new();
    for (i, t) in trials.into_iter().enumerate() {
        if t.seed != [17, 41, 97][i / n]
            || t.arm != arms[i % n]
            || (i % n == 0 && t.id != plan.parent_ids[i / n])
        {
            return Err("unexpected frozen arm, seed or parent".into());
        }
        scores.push(Scores {
            seed: t.seed,
            arm: t.arm,
            conflict: t.conflict.summarize(&plan.conflict)?,
            agree: t.agree.summarize(&plan.agree)?,
        });
    }
    let mut contrasts = Vec::new();
    let mut passed = 0;
    let controls: &[usize] = if mass { &[0, 2, 3] } else { &[0, 1] };
    for group in scores.chunks_exact(n) {
        for &i in controls {
            let control = &group[i];
            let candidate = &group[n - 1];
            let ok = if !mass {
                candidate.passes(control)
            } else if i == 0 {
                candidate.preserves_parent(control)
            } else {
                candidate.improves_source(control)
            };
            passed += usize::from(ok);
            contrasts.push(json!({"seed":control.seed,"control":control.arm,"passed":ok}));
        }
    }
    let schema = if mass {
        "st.query_compass_mass_score.v1"
    } else {
        "st.query_compass_frozen_score.v1"
    };
    Ok(json!({"schema":schema,"source_sha256":sha256,
        "scores":scores,"contrasts":contrasts,"passed":passed,"primary":passed==contrasts.len()}))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn equal_totals_do_not_hide_a_dropped_quartet() {
        let scores = |mask: [bool; 2]| Scores {
            seed: 1,
            arm: String::new(),
            conflict: Summary {
                complete_quartets: mask.iter().filter(|&&b| b).count(),
                complete_mask: mask.to_vec(),
                ..Summary::default()
            },
            agree: Summary::default(),
        };
        let base = scores([true, false]);
        assert!(!scores([false, true]).keeps_quartets(&base));
        assert!(scores([true, true]).keeps_quartets(&base));
    }

    #[test]
    fn packed_costs_include_non_answers_and_split_symbol_from_bit() {
        let mut l = [0.; ANSWERS];
        let c = costs(&l, 1);
        assert!((c.nll - (SWITCH_VOCAB as f64).ln()).abs() < 1e-12);
        assert!((c.symbol - 4f64.ln()).abs() < 1e-12);
        assert!((c.source_bit - 2f64.ln()).abs() < 1e-12);
        l[1 ^ SYMBOLS] = 1000.;
        let c = costs(&l, 1);
        assert_eq!((c.answer_set, c.symbol, c.source_bit), (0., 0., 1000.));
        l.fill(-1000.);
        l[2] = 1000.;
        let c = costs(&l, 1);
        assert_eq!(c.nll, 2000.);
        assert!(c.symbol > 1999. && c.source_bit < 1.);
    }

    #[test]
    fn tied_outputs_are_not_strict_and_missing_reads_fail() -> CausalLmResult<()> {
        let rows = expand(&samples(2, 2..PRESSURE_Q.len()), true);
        let mut packed = Packed {
            logits: vec![[0.; ANSWERS]; rows.len()],
        };
        let summary = packed.summarize(&rows)?;
        assert_eq!((summary.correct, summary.complete_quartets), (0, 0));
        packed.logits.pop();
        assert!(packed.summarize(&rows).is_err());
        Ok(())
    }
}
