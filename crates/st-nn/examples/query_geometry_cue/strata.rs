// SPDX-License-Identifier: AGPL-3.0-or-later
//! Target-free batch stratification with a permuted-profile control.
use super::*;
use balance::{trials_for, Comparison, Fit, BASES, INIT, KEEP, STEP};
use fixture::{BALANCE_VOCAB, STRATA_VOCAB};
use rand::{seq::SliceRandom, SeedableRng};
use rand_chacha::ChaCha8Rng;
use st_nn::causal_lm::QueryScoreBasis as Basis;

const POLICIES: [&str; 3] = ["shuffled", "matched", "sham"];
pub(super) const CHUNK: usize = 32;

#[derive(Serialize)]
struct Schedule {
    seed: u64,
    shuffle: Vec<usize>,
    sham: Vec<usize>,
}

pub(super) fn permute(n: usize, seed: u64) -> Vec<usize> {
    let mut ids: Vec<_> = (0..n).collect();
    ids.shuffle(&mut ChaCha8Rng::seed_from_u64(seed));
    ids
}

fn schedule(seed: u64, n: usize) -> Schedule {
    Schedule {
        seed,
        shuffle: permute(n, seed),
        sham: permute(n, seed + 10000),
    }
}

pub(super) fn profile(
    gate: &QueryGeometryRouter,
    prompts: &[[usize; 5]],
    order: &[usize],
) -> CausalLmResult<Vec<f32>> {
    let mut energies = vec![0.; prompts.len()];
    for group in order.chunks(CHUNK) {
        let ids: Vec<_> = group.iter().flat_map(|&i| prompts[i]).collect();
        let values = gate.prefix_energy(&ids, [group.len(), 5])?;
        assert_eq!(values.len(), group.len());
        for (&i, x) in group.iter().zip(values) {
            energies[i] = x;
        }
    }
    Ok(energies)
}

fn orders(s: &Schedule, profiles: &[f32]) -> CausalLmResult<[Order; 3]> {
    let aligned: Vec<_> = s.shuffle.iter().map(|&i| profiles[i]).collect();
    // Permute the signal, not the shuffled examples or their targets.
    let sham: Vec<_> = s.sham.iter().map(|&i| aligned[i]).collect();
    let stratify = |values: &[f32]| -> CausalLmResult<Order> {
        let priority = QueryGeometryRouter::energy_batch_order(values, BATCH)?;
        Ok(Order {
            seed: s.seed,
            indices: priority.into_iter().map(|i| s.shuffle[i]).collect(),
        })
    };
    Ok([
        Order {
            seed: s.seed,
            indices: s.shuffle.clone(),
        },
        stratify(&aligned)?,
        stratify(&sham)?,
    ])
}

pub(super) fn max_deviation(order: &Order, profiles: &[f32]) -> f64 {
    let mean = profiles.iter().map(|&x| f64::from(x)).sum::<f64>() / profiles.len() as f64;
    order
        .indices
        .chunks_exact(BATCH)
        .map(|group| {
            let sum = group.iter().map(|&i| f64::from(profiles[i])).sum::<f64>();
            (sum / BATCH as f64 - mean).abs()
        })
        .fold(0., f64::max)
}

#[derive(Serialize)]
pub(super) struct Run {
    pub(super) policy: &'static str,
    #[serde(flatten)]
    pub(super) fit: Fit,
}

fn stability(spreads: [Option<f64>; 3]) -> Option<bool> {
    match spreads {
        [Some(base), Some(matched), Some(sham)] => Some(matched < base && matched < sham),
        _ => None,
    }
}

fn summarize(fits: &[Run]) -> Vec<serde_json::Value> {
    let mut summaries = Vec::new();
    for basis in BASES.map(Basis::key) {
        for centered in [false, true] {
            let arms = POLICIES.map(|policy| {
                fits.iter()
                    .filter(|r| {
                        r.policy == policy && r.fit.basis == basis && r.fit.centered == centered
                    })
                    .map(|r| &r.fit)
                    .collect::<Vec<_>>()
            });
            let spreads = arms.each_ref().map(|a| balance::spread(a));
            let stable = stability(spreads);
            let mut policies = serde_json::Map::new();
            for ((policy, arm), spread) in POLICIES.into_iter().zip(arms).zip(spreads) {
                let worst = arm
                    .iter()
                    .map(|f| f.original.min_margin.min(f.transfer.min_margin))
                    .fold(f64::INFINITY, f64::min);
                policies.insert(
                    policy.into(),
                    json!({"threshold_spread":spread,"worst_margin":worst,
                    "behavior_pass":arm.iter().all(|f|f.behavior_pass)}),
                );
            }
            summaries.push(json!({"basis":basis,"centered":centered,"stability_pass":stable,"policies":policies}));
        }
    }
    summaries
}

pub fn report(run: bool) -> CausalLmResult<serde_json::Value> {
    let (model, arch, digest) = fixture::strata_decoder(false)?;
    let (other, arch2, changed) = fixture::strata_decoder(true)?;
    assert_eq!(arch, arch2);
    assert_ne!(digest, changed);
    let (train, test) = fixture::rows();
    let reads = BALANCE_VOCAB..STRATA_VOCAB;
    let train = trials_for(&train, reads.clone());
    let test = trials_for(&test, reads);
    let schedules = [43, 83, 127].map(|seed| schedule(seed, train.len()));
    let gate = angle::bind(&model, BASES[0], KEEP, &INIT)?;
    let cfg = gate.config();
    let mut out = json!({"plan":{
        "config":arch,"archive_sha256":[digest,changed],"train":train,"test":test,
        "schedules":schedules,"policies":POLICIES,"centered":[false,true],"batch":BATCH,
        "rate":STEP,"epochs":1,"decay":KEEP,"short_decay":0,"layer":cfg.layer,
        "curvature":cfg.curvature,"radius":cfg.radius,"raw_gain":cfg.raw_gain,
        "innovation_energy":true,"bases":BASES.map(Basis::key),"initial_parameters":INIT,
        "updates":10368,"predictions":31680,"profiles":train.len(),"profile_chunk":CHUNK
    }});
    if !run {
        return Ok(out);
    }
    let prompts: Vec<_> = train
        .iter()
        .map(|&[a, x, y, b, r, _]| [a, x, y, b, r])
        .collect();
    let profiles = profile(&gate, &prompts, &schedules[0].shuffle)?;
    let comparison = Comparison::<STRATA_VOCAB> {
        model: &model,
        other: &other,
        train: &train,
        test: &test,
    };
    out["ordinary"] = comparison.ordinary()?;
    let mut fits = Vec::new();
    let mut realized = Vec::new();
    for s in &schedules {
        for (policy, order) in POLICIES.into_iter().zip(orders(s, &profiles)?) {
            realized.push(
                json!({"seed":order.seed,"policy":policy,"indices":order.indices,
                "max_center_deviation":max_deviation(&order,&profiles)}),
            );
            for basis in BASES {
                for centered in [false, true] {
                    fits.push(Run {
                        policy,
                        fit: comparison.compare(&order, basis, centered)?,
                    });
                }
            }
        }
    }
    out["profiles"] = serde_json::to_value(profiles)?;
    out["realized"] = serde_json::to_value(realized)?;
    out["summary"] = serde_json::to_value(summarize(&fits))?;
    out["fits"] = serde_json::to_value(fits)?;
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeSet;

    #[test]
    fn equal_profiles_keep_input_priority_and_sham_reassigns_only_values() -> CausalLmResult<()> {
        let s = Schedule {
            seed: 1,
            shuffle: vec![4, 1, 7, 0, 2, 6, 5, 3],
            sham: vec![1, 3, 4, 0, 5, 6, 7, 2],
        };
        let [base, matched, sham] = orders(&s, &[0., 0., 1., 1., 2., 2., 3., 3.])?;
        assert_eq!(base.indices, s.shuffle);
        assert_eq!(matched.indices, [4, 1, 7, 2, 0, 6, 5, 3]);
        assert_eq!(sham.indices, [4, 7, 0, 2, 1, 6, 5, 3]);
        Ok(())
    }

    #[test]
    fn stability_requires_two_strict_comparisons_and_all_thresholds() {
        let (a, b) = (Some(0.25), Some(0.5));
        assert_eq!(stability([b, a, b]), Some(true));
        for values in [[a, a, b], [b, a, a], [b, b, a]] {
            assert_eq!(stability(values), Some(false));
        }
        for values in [[None, a, b], [b, None, b], [b, a, None]] {
            assert_eq!(stability(values), None);
        }
    }

    #[test]
    fn schedules_preserve_examples_and_never_cross_splits() -> CausalLmResult<()> {
        let (train, test) = fixture::rows();
        for (split, n, held) in [(train, 1152, false), (test, 288, true)] {
            let rows = trials_for(&split, BALANCE_VOCAB..STRATA_VOCAB);
            assert_eq!(rows.len(), n);
            assert_eq!(rows.iter().collect::<BTreeSet<_>>().len(), n);
            for [a, x, y, b, r, t] in rows {
                let (i, j) = (x.min(y) % 6, x.max(y) % 6);
                assert_eq!(i.abs_diff(j) == 3, held);
                assert!((27..=32).contains(&r));
                assert_eq!(t, if (a == b) == (r % 2 == 1) { i } else { j });
            }
        }
        let n = 1152;
        let ids: Vec<_> = (0..n).collect();
        let values: Vec<_> = ids.iter().map(|&i| i as f32).collect();
        for seed in [43, 83, 127] {
            let s = schedule(seed, n);
            assert_eq!(s.sham, schedule(seed + 10000, n).shuffle);
            let [base, matched, sham] = orders(&s, &values)?;
            assert_eq!(base.indices, s.shuffle);
            assert_ne!(matched.indices, sham.indices);
            for batch in matched.indices.chunks_exact(BATCH) {
                assert_eq!(
                    batch
                        .iter()
                        .map(|i| i / (n / BATCH))
                        .collect::<BTreeSet<_>>()
                        .len(),
                    BATCH
                );
            }
            for mut order in [base, matched, sham] {
                order.indices.sort_unstable();
                assert_eq!(order.indices, ids);
            }
        }
        Ok(())
    }
}
