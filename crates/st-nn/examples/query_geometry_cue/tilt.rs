// SPDX-License-Identifier: AGPL-3.0-or-later
//! Separate rank balance and answer-slot balance on a tilted read.
use super::*;
use balance::{trials_for, Comparison, BASES, INIT, KEEP, STEP};
use fixture::{STRATA_VOCAB, TILT_VOCAB};
use st_nn::causal_lm::QueryScoreBasis as Basis;
use strata::Run;

type Prompt = [usize; 5];
const POLICIES: [&str; 7] = [
    "shuffle", "profile", "cells", "neither", "slot", "rank", "both",
];

fn nearer_first([_, x, y, _, r]: Prompt) -> bool {
    (x < y) == (r % 2 == 1)
}

fn cell(p: Prompt) -> usize {
    2 * usize::from(p[0] == p[3]) + usize::from(nearer_first(p))
}

// The read tilt splits equal-cue quartiles by first cue x reference,
// instead of candidate position. Different cues keep their old ordering.
fn expected_bin(p: Prompt) -> usize {
    if p[0] != p[3] {
        cell(p)
    } else {
        2 + usize::from((p[0] == fixture::INNER) != (p[4] % 2 == 1))
    }
}

fn balanced_cells(prompts: &[Prompt]) -> Vec<usize> {
    let mut cells: [Vec<_>; 4] = Default::default();
    for (i, &p) in prompts.iter().enumerate() {
        cells[cell(p)].push(i);
    }
    let mut order = Vec::new();
    for i in 0..prompts.len() / 4 {
        let mut group = cells.each_ref().map(|c| c[i]);
        group.sort_unstable();
        order.extend(group);
    }
    order
}

// Positions relative to the same shuffle. The first two queues are
// common; the other four are indexed by (upper quartile bit, near slot).
fn factorial(prompts: &[Prompt], bins: &[usize]) -> [Vec<usize>; 4] {
    let mut lower: [Vec<_>; 2] = Default::default();
    let mut upper: [Vec<_>; 4] = Default::default();
    for (i, (&p, &q)) in prompts.iter().zip(bins).enumerate() {
        if q < 2 {
            lower[q].push(i);
        } else {
            upper[2 * (q - 2) + usize::from(nearer_first(p))].push(i);
        }
    }
    let n = prompts.len();
    assert_eq!(n % 16, 0);
    assert!(lower.iter().all(|v| v.len() == n / 4));
    assert!(upper.iter().all(|v| v.len() == n / 8));
    let mut out: [Vec<usize>; 4] = Default::default();
    for block in 0..n / 16 {
        let k = block * 2;
        let mut queues = [0, 1, 2, 3];
        queues.sort_unstable_by_key(|&j| upper[j][k]);
        for (step, j) in queues.into_iter().enumerate() {
            let i = block * 4 + step;
            let anchor = upper[j][k];
            for (mask, order) in out.iter_mut().enumerate() {
                // Only this fourth member changes between interventions.
                let partner = upper[j ^ mask][k + 1];
                let mut batch = [lower[0][i], lower[1][i], anchor, partner];
                batch.sort_unstable();
                order.extend(batch);
            }
        }
    }
    out
}

#[derive(Serialize)]
struct Planned {
    policy: &'static str,
    #[serde(flatten)]
    order: Order,
    balanced_slots: usize,
    balanced_ranks: usize,
    max_center_deviation: f64,
}

fn plan(shuffle: &Order, prompts: &[Prompt], profiles: &[f32]) -> CausalLmResult<Vec<Planned>> {
    let n = prompts.len();
    let values: Vec<_> = shuffle.indices.iter().map(|&i| profiles[i]).collect();
    let profile = QueryGeometryRouter::energy_batch_order(&values, BATCH)?;
    let bins = QueryGeometryRouter::energy_strata(&values, BATCH)?;
    let rows: Vec<_> = shuffle.indices.iter().map(|&i| prompts[i]).collect();
    if bins.len() != n || bins.iter().zip(&rows).any(|(&q, &p)| q != expected_bin(p)) {
        return Err("tilted quartile prediction failed".into());
    }
    for q in 1..4 {
        let extremum = |bin, initial, op: fn(f32, f32) -> f32| {
            values
                .iter()
                .zip(&bins)
                .filter_map(|(&v, &b)| (b == bin).then_some(v))
                .fold(initial, op)
        };
        if extremum(q - 1, f32::NEG_INFINITY, f32::max) >= extremum(q, f32::INFINITY, f32::min) {
            return Err("overlapping tilted rank bands".into());
        }
    }
    let cells = balanced_cells(&rows);
    let [neither, slot, rank, both] = factorial(&rows, &bins);
    let orders = [(0..n).collect(), profile, cells, neither, slot, rank, both];
    let mut plans = Vec::new();
    for (k, relative) in orders.into_iter().enumerate() {
        let mut perm = relative.clone();
        perm.sort_unstable();
        assert!(perm.into_iter().eq(0..n));
        let mut balanced_slots = 0;
        let mut balanced_ranks = 0;
        for batch in relative.chunks_exact(BATCH) {
            let first = batch
                .iter()
                .filter(|&&i| matches!(cell(rows[i]), 0 | 3))
                .count();
            let ranks = batch.iter().fold(0usize, |bits, &i| bits | (1 << bins[i]));
            balanced_slots += usize::from(first == 2);
            balanced_ranks += usize::from(ranks == 15);
        }
        if k >= 3 {
            let mask = k - 3;
            assert_eq!(balanced_slots, if mask & 1 != 0 { n / 4 } else { 0 });
            assert_eq!(balanced_ranks, if mask & 2 != 0 { n / 4 } else { 0 });
        }
        let order = Order {
            seed: shuffle.seed,
            indices: relative.iter().map(|&i| shuffle.indices[i]).collect(),
        };
        plans.push(Planned {
            policy: POLICIES[k],
            balanced_slots,
            balanced_ranks,
            max_center_deviation: strata::max_deviation(&order, profiles),
            order,
        });
    }
    if plans[1].balanced_slots == n / 4 || plans[2].balanced_ranks == n / 4 {
        return Err("profile and explicit cells did not separate".into());
    }
    Ok(plans)
}

// Each arm has its own worst seed. Do not minimize the paired differences.
fn contrasts(margins: [[f64; 3]; 7]) -> serde_json::Value {
    let [_, profile, cells, neither, slot, rank, both] =
        margins.map(|v| v.into_iter().fold(f64::INFINITY, f64::min));
    json!({
        "rank_given_slot": both-slot, "slot_given_rank": both-rank,
        "rank_only": rank-neither, "slot_only": slot-neither,
        "interaction": (both-slot)-(rank-neither), "profile_minus_cells": profile-cells
    })
}

fn summary(fits: &[Run]) -> Vec<serde_json::Value> {
    let mut output = Vec::new();
    for basis in BASES.map(Basis::key) {
        for centered in [false, true] {
            let mut all_margins = [[0.; 3]; 7];
            let mut policies = serde_json::Map::new();
            for (i, policy) in POLICIES.into_iter().enumerate() {
                let runs: Vec<_> = fits
                    .iter()
                    .filter(|r| {
                        r.policy == policy && r.fit.basis == basis && r.fit.centered == centered
                    })
                    .map(|r| &r.fit)
                    .collect();
                let margins: Vec<_> = runs
                    .iter()
                    .map(|r| r.original.min_margin.min(r.transfer.min_margin))
                    .collect();
                all_margins[i] = margins.as_slice().try_into().expect("three schedules");
                policies.insert(
                    policy.into(),
                    json!({
                        "margins": margins,
                        "worst_margin": margins.iter().copied().fold(f64::INFINITY, f64::min),
                        "threshold_spread": balance::spread(&runs),
                        "behavior_pass": runs.iter().all(|r|r.behavior_pass)
                    }),
                );
            }
            let mut row = contrasts(all_margins);
            row["basis"] = json!(basis);
            row["centered"] = json!(centered);
            row["policies"] = policies.into();
            output.push(row);
        }
    }
    output
}

pub fn report(run: bool) -> CausalLmResult<serde_json::Value> {
    let (model, arch, digest) = fixture::tilt_decoder(false)?;
    let (other, arch2, changed) = fixture::tilt_decoder(true)?;
    assert_eq!(arch, arch2);
    assert_ne!(digest, changed);
    let (train, test) = fixture::rows();
    let train = trials_for(&train, STRATA_VOCAB..TILT_VOCAB);
    let test = trials_for(&test, STRATA_VOCAB..TILT_VOCAB);
    let schedules = [53, 89, 131].map(|seed| Order {
        seed,
        indices: strata::permute(train.len(), seed),
    });
    let gate = angle::bind(&model, BASES[0], KEEP, &INIT)?;
    let cfg = gate.config();
    let mut out = json!({"plan":{
        "config":arch,"archive_sha256":[digest,changed],"train":train,"test":test,
        "schedules":schedules,"policies":POLICIES,"centered":[false,true],"batch":BATCH,
        "rate":STEP,"epochs":1,"decay":KEEP,"short_decay":0,"layer":cfg.layer,
        "curvature":cfg.curvature,"radius":cfg.radius,"raw_gain":cfg.raw_gain,
        "innovation_energy":true,"bases":BASES.map(Basis::key),"initial_parameters":INIT,
        "updates":16128,"predictions":48768,"profiles":train.len(),"profile_chunk":strata::CHUNK
    }});
    if !run {
        return Ok(out);
    }
    let prompts: Vec<_> = train
        .iter()
        .map(|&[a, x, y, b, r, _]| [a, x, y, b, r])
        .collect();
    let profiles = strata::profile(&gate, &prompts, &schedules[0].indices)?;
    let mut realized = Vec::new();
    for shuffle in &schedules {
        realized.extend(plan(shuffle, &prompts, &profiles)?);
    }
    let comparison = Comparison::<TILT_VOCAB> {
        model: &model,
        other: &other,
        train: &train,
        test: &test,
    };
    out["ordinary"] = comparison.ordinary()?;
    let mut fits = Vec::new();
    for planned in &realized {
        for basis in BASES {
            for centered in [false, true] {
                fits.push(Run {
                    policy: planned.policy,
                    fit: comparison.compare(&planned.order, basis, centered)?,
                });
            }
        }
    }
    out["profiles"] = serde_json::to_value(profiles)?;
    out["realized"] = serde_json::to_value(realized)?;
    out["summary"] = serde_json::to_value(summary(&fits))?;
    out["fits"] = serde_json::to_value(fits)?;
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeSet;

    #[test]
    fn contrasts_allow_different_worst_seeds() {
        let mut arms = [[0.; 3]; 7];
        arms[3] = [-2., 0., 0.];
        arms[4] = [3., -1., 2.];
        arms[5] = [2., 0., 3.];
        arms[6] = [1., 4., 2.];
        let result = contrasts(arms);
        assert_eq!(result["rank_given_slot"], 2.);
        assert_eq!(result["slot_given_rank"], 1.);
        assert_eq!(result["interaction"], 0.);
    }

    #[test]
    fn projected_prefixes_recover_the_predicted_quartiles() -> CausalLmResult<()> {
        // Same symbol in both roles: absent from both experimental splits.
        let (model, _, _) = fixture::tilt_decoder(false)?;
        let gate = angle::bind(&model, BASES[0], KEEP, &INIT)?;
        let mut prompts = Vec::new();
        for r in STRATA_VOCAB..TILT_VOCAB {
            for (x, y) in [(6, 12), (12, 6)] {
                for (a, b) in [(18, 18), (19, 18), (18, 19), (19, 19)] {
                    prompts.push([a, x, y, b, r]);
                }
            }
        }
        let scores = strata::profile(&gate, &prompts, &(0..prompts.len()).collect::<Vec<_>>())?;
        assert_eq!(
            QueryGeometryRouter::energy_strata(&scores, BATCH)?,
            prompts.into_iter().map(expected_bin).collect::<Vec<_>>()
        );
        Ok(())
    }

    #[test]
    fn paired_swaps_keep_three_members_and_all_block_examples() -> CausalLmResult<()> {
        let rows = trials_for(&fixture::rows().0, STRATA_VOCAB..TILT_VOCAB);
        let prompts: Vec<_> = rows
            .iter()
            .map(|&[a, x, y, b, r, t]| {
                let p = [a, x, y, b, r];
                assert_eq!(matches!(cell(p), 0 | 3), t == x % 6);
                p
            })
            .collect();
        let scores: Vec<_> = prompts.iter().map(|&p| expected_bin(p) as f32).collect();
        for seed in [53, 89, 131] {
            let shuffle = Order {
                seed,
                indices: strata::permute(rows.len(), seed),
            };
            assert!(plan(&shuffle, &prompts, &vec![0.; rows.len()]).is_err());
            let plans = plan(&shuffle, &prompts, &scores)?;
            assert_eq!(plans[1].balanced_ranks, 192);
            assert_eq!(plans[2].balanced_slots, 192);
            let members = |arm: usize, start: usize, width: usize| -> BTreeSet<usize> {
                plans[arm].order.indices[start..start + width]
                    .iter()
                    .copied()
                    .collect()
            };
            for start in (0..rows.len()).step_by(16) {
                for i in 3..7 {
                    assert_eq!(members(i, start, 16), members(3, start, 16));
                    for j in i + 1..7 {
                        for pos in (start..start + 16).step_by(4) {
                            assert_eq!(
                                members(i, pos, 4).intersection(&members(j, pos, 4)).count(),
                                3
                            );
                        }
                    }
                }
            }
        }
        Ok(())
    }
}
