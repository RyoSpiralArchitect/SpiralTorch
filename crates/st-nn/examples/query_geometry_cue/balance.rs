// SPDX-License-Identifier: AGPL-3.0-or-later
//! Matched batch composition vs feature-centered optimization.
use super::*;
use angle::bind;
use fixture::{ANGLE_VOCAB, BALANCE_VOCAB};
use frame::Scores;
use st_nn::causal_lm::{QueryGeometryLoss, QueryScoreBasis as Basis};

type Trial = [usize; 6];
pub(super) const BASES: [Basis; 2] = [Basis::SignedCosine, Basis::SignedPoincare];
pub(super) const KEEP: f32 = 0.65;
pub(super) const STEP: f64 = 0.125;
pub(super) const INIT: [f32; 2] = [0.; 2];

fn trials(rows: &[Row]) -> Vec<Trial> {
    trials_for(rows, ANGLE_VOCAB..BALANCE_VOCAB)
}

pub(super) fn trials_for(rows: &[Row], reads: std::ops::Range<usize>) -> Vec<Trial> {
    let mut result = Vec::new();
    // One block per ordered role assignment, including both slot orders.
    for block in rows.chunks_exact(4) {
        let [plus, x, y, _, i] = block[0];
        let [minus, _, _, _, j] = block[1];
        for read in reads.clone().step_by(2) {
            for (a, b) in [(x, y), (y, x)] {
                for sign in 0..2 {
                    for (first, last) in
                        [(plus, plus), (plus, minus), (minus, minus), (minus, plus)]
                    {
                        let target = if (first == last) == (sign == 0) { i } else { j };
                        result.push([first, a, b, last, read + sign, target]);
                    }
                }
            }
        }
    }
    result
}

fn cross(grouped: &Order) -> Order {
    // Within a 16-row block: bits 0,1 are cue index, 2,3 are orientation.
    // Reverse the two cue bits before XOR. Using the low bit to flip
    // reference sign would cancel cue disagreement and collapse targets.
    let indices = grouped
        .indices
        .iter()
        .map(|&i| i ^ ((i & 1) << 3) ^ ((i & 2) << 1))
        .collect();
    Order {
        seed: grouped.seed,
        indices,
    }
}

pub(super) fn measure<const V: usize>(
    model: &NativeCausalLm,
    gate: Option<&QueryGeometryRouter>,
    test: &[Trial],
) -> CausalLmResult<Scores> {
    let predictions = score::predictions_for::<V, 6>(model, gate, test)?;
    Ok(frame::summarize(test, predictions))
}

#[derive(Serialize)]
struct Update {
    loss: f32,
    center: f32,
    gradients: [f32; 2],
    parameters: [f32; 2],
}

#[derive(Serialize)]
pub(super) struct Fit {
    pub(super) seed: u64,
    pub(super) basis: String,
    pub(super) centered: bool,
    steps: Vec<Update>,
    travel: f64,
    pub(super) threshold: Option<f64>,
    pub(super) original: Scores,
    pub(super) transfer: Scores,
    short: Scores,
    pub(super) behavior_pass: bool,
}

pub(super) struct Comparison<'a, const V: usize> {
    pub model: &'a NativeCausalLm,
    pub other: &'a NativeCausalLm,
    pub train: &'a [Trial],
    pub test: &'a [Trial],
}

impl<const V: usize> Comparison<'_, V> {
    pub(super) fn ordinary(&self) -> CausalLmResult<serde_json::Value> {
        Ok(json!({"original":measure::<V>(self.model,None,self.test)?,
            "transfer":measure::<V>(self.other,None,self.test)?}))
    }

    pub(super) fn compare(
        &self,
        order: &Order,
        basis: Basis,
        centered: bool,
    ) -> CausalLmResult<Fit> {
        self.compare_with(order, basis, centered, |_, _, loss| {
            if centered {
                loss.sgd_centered(STEP)
            } else {
                loss.sgd(STEP)
            }
        })
    }

    pub(super) fn compare_with(
        &self,
        order: &Order,
        basis: Basis,
        centered: bool,
        update: impl FnMut(
            usize,
            &QueryGeometryRouter,
            &QueryGeometryLoss,
        ) -> CausalLmResult<QueryGeometryRouter>,
    ) -> CausalLmResult<Fit> {
        let gate = bind(self.model, basis, KEEP, &INIT)?;
        let (trained, steps, travel) = fit(gate, self.train, order, update)?;
        let params = trained.parameters();
        let threshold = (params[1] > 0.).then(|| -f64::from(params[0]) / f64::from(params[1]));
        let original = measure::<V>(self.model, Some(&trained), self.test)?;
        let transfer = measure::<V>(
            self.other,
            Some(&bind(self.other, basis, KEEP, params)?),
            self.test,
        )?;
        let short = measure::<V>(
            self.model,
            Some(&bind(self.model, basis, 0., params)?),
            self.test,
        )?;
        let behavior_pass =
            original.answers_pass && transfer.answers_pass && short.complete_groups == 0;
        Ok(Fit {
            seed: order.seed,
            basis: basis.key(),
            centered,
            steps,
            travel,
            threshold,
            original,
            transfer,
            short,
            behavior_pass,
        })
    }
}

fn fit(
    mut gate: QueryGeometryRouter,
    rows: &[Trial],
    order: &Order,
    mut update: impl FnMut(
        usize,
        &QueryGeometryRouter,
        &QueryGeometryLoss,
    ) -> CausalLmResult<QueryGeometryRouter>,
) -> CausalLmResult<(QueryGeometryRouter, Vec<Update>, f64)> {
    let mut steps = Vec::new();
    let mut travel = 0.;
    for group in order.indices.chunks_exact(BATCH) {
        let (ids, labels) = batch(rows, group);
        let step = steps.len() + 1;
        let loss = gate
            .loss_gradients(&ids, [BATCH, 6], Some(&labels))
            .map_err(|err| format!("step {step} loss: {err}"))?;
        if loss.target_tokens != BATCH || !loss.loss.is_finite() {
            return Err(format!("step {step}: expected one finite answer loss per row").into());
        }
        let next = update(steps.len(), &gate, &loss)
            .map_err(|err| format!("step {step} update: {err}"))?;
        let delta = |i: usize| f64::from(next.parameters()[i]) - f64::from(gate.parameters()[i]);
        travel += delta(0).hypot(delta(1));
        steps.push(Update {
            loss: loss.loss,
            center: loss.feature_centers()[0],
            gradients: loss.gradients().try_into()?,
            parameters: next.parameters().try_into()?,
        });
        gate = next;
    }
    Ok((gate, steps, travel))
}

#[derive(Serialize)]
struct Balanced {
    crossed: bool,
    #[serde(flatten)]
    fit: Fit,
}

pub(super) fn spread(runs: &[&Fit]) -> Option<f64> {
    assert_eq!(runs.len(), 3);
    let mut limits = (f64::INFINITY, f64::NEG_INFINITY);
    for run in runs {
        let t = run.threshold?;
        limits = (limits.0.min(t), limits.1.max(t));
    }
    Some(limits.1 - limits.0)
}

fn summarize(fits: &[Balanced]) -> Vec<serde_json::Value> {
    let mut out = Vec::new();
    for basis in BASES.map(Basis::key) {
        for crossed in [false, true] {
            for centered in [false, true] {
                let runs: Vec<_> = fits
                    .iter()
                    .filter(|f| f.crossed == crossed)
                    .map(|f| &f.fit)
                    .filter(|f| f.basis == basis && f.centered == centered)
                    .collect();
                let spread = spread(&runs);
                let worst = runs
                    .iter()
                    .map(|f| f.original.min_margin.min(f.transfer.min_margin))
                    .fold(f64::INFINITY, f64::min);
                out.push(json!({"basis":basis,"crossed":crossed,"centered":centered,"threshold_spread":spread,
                    "worst_margin":worst,"behavior_pass":runs.iter().all(|f|f.behavior_pass)}));
            }
        }
    }
    out
}

pub fn report(run: bool) -> CausalLmResult<serde_json::Value> {
    let (model, arch, digest) = fixture::balance_decoder(false)?;
    let (other, arch2, changed) = fixture::balance_decoder(true)?;
    assert_eq!(arch, arch2);
    assert_ne!(digest, changed);
    let (train, test) = fixture::rows();
    let (train, test) = (trials(&train), trials(&test));
    let orders = [37, 71, 109].map(|seed| {
        let grouped = frame::order(train.len(), seed);
        let crossed = cross(&grouped);
        [grouped, crossed]
    });
    let init = INIT;
    let cfg = bind(&model, BASES[0], KEEP, &init)?.config();
    let mut out = json!({"plan":{
        "config":arch,"archive_sha256":[digest,changed],"train":train,"test":test,
        "orders":orders,"crossed":[false,true],"centered":[false,true],"batch":BATCH,
        "rate":STEP,"epochs":1,"decay":KEEP,"short_decay":0,"layer":cfg.layer,
        "curvature":cfg.curvature,"radius":cfg.radius,"raw_gain":cfg.raw_gain,
        "innovation_energy":true,"bases":BASES.map(Basis::key),"initial_parameters":init,
        "updates":4608,"predictions":14208
    }});
    if !run {
        return Ok(out);
    }
    let comparison = Comparison::<BALANCE_VOCAB> {
        model: &model,
        other: &other,
        train: &train,
        test: &test,
    };
    out["ordinary"] = comparison.ordinary()?;
    let mut fits = Vec::new();
    for pair in &orders {
        for basis in BASES {
            for (i, order) in pair.iter().enumerate() {
                for centered in [false, true] {
                    fits.push(Balanced {
                        crossed: i == 1,
                        fit: comparison.compare(order, basis, centered)?,
                    });
                }
            }
        }
    }
    out["summary"] = serde_json::to_value(summarize(&fits))?;
    out["fits"] = serde_json::to_value(fits)?;
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeSet;

    #[test]
    fn crossed_batches_are_complete_permutations_with_all_four_preferences() {
        let (train, test) = fixture::rows();
        for (split, size, held) in [(train, 768, false), (test, 192, true)] {
            let rows = trials(&split);
            assert_eq!(rows.len(), size);
            assert_eq!(rows.iter().collect::<BTreeSet<_>>().len(), size);
            for &[a, x, y, b, r, t] in &rows {
                let (i, j) = (x.min(y) % 6, x.max(y) % 6);
                assert_eq!(i.abs_diff(j) == 3, held);
                assert!((23..=26).contains(&r));
                assert_eq!(t, if (a == b) == (r % 2 == 1) { i } else { j });
            }
            for seed in [37, 71, 109] {
                let grouped = frame::order(size, seed);
                let crossed = cross(&grouped);
                assert_eq!(cross(&crossed).indices, grouped.indices);
                let mut perm = crossed.indices.clone();
                perm.sort_unstable();
                assert_eq!(perm, (0..size).collect::<Vec<_>>());
                for batch in crossed.indices.chunks_exact(4) {
                    let mut cells = BTreeSet::new();
                    let mut directions = BTreeSet::new();
                    let mut cues = BTreeSet::new();
                    let (mut low_role, mut first_slot) = (0, 0);
                    for &index in batch {
                        assert_eq!(batch[0] / 16, index / 16);
                        let [a, x, y, b, r, t] = rows[index];
                        low_role += usize::from(t == x.min(y) % 6);
                        first_slot += usize::from(t == x % 6);
                        cells.insert((a == b, (x < y) == (r % 2 == 1)));
                        directions.insert((x < y, r % 2));
                        cues.insert((a, b));
                    }
                    assert_eq!((cells.len(), directions.len(), cues.len()), (4, 4, 4));
                    assert_eq!((low_role, first_slot), (2, 2));
                }
            }
        }
    }
}
