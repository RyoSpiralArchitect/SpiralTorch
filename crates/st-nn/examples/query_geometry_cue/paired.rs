// SPDX-License-Identifier: AGPL-3.0-or-later
//! A controlled crossover: change only the read Q projection after training.
pub(super) mod blend;

use super::*;
use rand::{seq::SliceRandom, SeedableRng};
use rand_chacha::ChaCha8Rng;
use st_kernel_contracts::{
    poincare::{metric_channel_rows, MetricChannels},
    signed_source::signed_source_rows,
};
use st_nn::causal_lm::QueryScoreBasis as Basis;

const READS: [f32; 3] = [0.65, 0.9, 1.2];
const BASES: [Basis; 3] = [Basis::Axis(0), Basis::SignedTangent, Basis::SignedPoincare];
const MIXES: [f64; 2] = [0., 0.5];
const STEP: f64 = 0.125;

// Candidate keys are equal. Match channel-zero inner minus outer scores
// in magnitude on the training decoder, not after changing the read Q.
fn gap(basis: Basis, read: f32, raw: f32) -> CausalLmResult<f64> {
    channel_gap(basis, [0.25, 2.5, read], raw)
}

fn channel_gap(basis: Basis, q: [f32; 3], raw: f32) -> CausalLmResult<f64> {
    let bounded = q.map(|q| (f64::from(q) / (1. + f64::from(q).powi(2)).sqrt()) as f32);
    let mut scores = [0.; 6];
    let cfg = config(DECAY);
    match basis {
        Basis::Axis(0) => signed_source_rows([1, 3], 1, &bounded, raw, &mut scores)?,
        Basis::SignedCosine => st_kernel_contracts::cosine::signed_cosine_rows(
            [1, 3, 1],
            1,
            &bounded,
            raw,
            &mut scores,
        )?,
        Basis::SignedTangent
        | Basis::SignedPoincare
        | Basis::OddPoincare
        | Basis::OddPoincarePast => {
            let channels = match basis {
                Basis::SignedTangent => MetricChannels::SignedTangent,
                Basis::OddPoincare => MetricChannels::OddPoincare,
                Basis::OddPoincarePast => MetricChannels::OddPoincarePast,
                _ => MetricChannels::SignedPoincare,
            };
            metric_channel_rows(
                channels,
                [1, 3, 1],
                1,
                cfg.curvature,
                &bounded.map(|u| cfg.radius * u),
                &[raw],
                &mut scores,
            )?;
        }
        _ => return Err("unsupported radial control".into()),
    }
    Ok(f64::from(scores[0]) - f64::from(scores[2]))
}

fn calibrated(basis: Basis) -> CausalLmResult<QueryGeometryConfig> {
    let gain = std::f64::consts::LN_2 / gap(basis, READS[1], 0.)?.abs();
    let raw_gain = gain.exp_m1().ln() as f32;
    if (gap(basis, READS[1], raw_gain)?.abs() - 1.).abs() > 2e-6 {
        return Err("unmatched paired training scores".into());
    }
    Ok(QueryGeometryConfig {
        raw_gain,
        ..config(DECAY)
    })
}

fn orders(count: usize) -> Vec<Order> {
    [17, 41, 97]
        .into_iter()
        .map(|seed| {
            let mut pairs: Vec<_> = (0..count / 2).collect();
            pairs.shuffle(&mut ChaCha8Rng::seed_from_u64(seed));
            Order {
                seed,
                indices: pairs.into_iter().flat_map(|i| [2 * i, 2 * i + 1]).collect(),
            }
        })
        .collect()
}

fn evaluate_pairs(
    model: &NativeCausalLm,
    gate: &QueryGeometryRouter,
    test: &[Row],
) -> CausalLmResult<serde_json::Value> {
    let predictions = score::predictions(model, Some(gate), test)?;
    Ok(pair_summary(predictions, test))
}

fn pair_summary(predictions: Vec<score::Prediction>, test: &[Row]) -> serde_json::Value {
    assert_eq!(predictions.len(), test.len());
    assert_eq!(test.len() % 2, 0);
    let mut margins = Vec::new();
    let mut both_top1 = 0;
    for (p, r) in predictions.chunks_exact(2).zip(test.chunks_exact(2)) {
        let [a, b] = [r[0][4], r[1][4]];
        margins.push([
            p[0].logits[a] - p[0].logits[b],
            p[1].logits[b] - p[1].logits[a],
        ]);
        both_top1 += usize::from(p.iter().all(|v| v.margin > 0.));
    }
    let n = margins.len() as f64;
    json!({
        "both_pair":margins.iter().filter(|[a,b]| a.min(*b)>0.).count(),
        "both_top1":both_top1,
        "worst_mean":margins.iter().map(|[a,b]|a.min(*b)).sum::<f64>()/n,
        "nll":predictions.iter().map(|p|p.nll).sum::<f64>()/(2.*n),
        "margins":margins,
        "logits":predictions.into_iter().map(|p|p.logits).collect::<Vec<_>>(),
    })
}

pub fn report(run: bool) -> CausalLmResult<serde_json::Value> {
    let (train, test) = fixture::rows();
    let orders = orders(train.len());
    let models = READS
        .map(fixture::radial_decoder)
        .into_iter()
        .collect::<CausalLmResult<Vec<_>>>()?;
    let mut controls = vec![];
    let mut trials = vec![];
    for basis in BASES {
        let cfg = calibrated(basis)?;
        let gaps = READS
            .map(|q| gap(basis, q, cfg.raw_gain))
            .into_iter()
            .collect::<CausalLmResult<Vec<_>>>()?;
        controls
            .push(json!({"basis":basis.key(),"raw_gain":cfg.raw_gain,"channel_zero_gaps":gaps}));
        if !run {
            continue;
        }
        for mix in MIXES {
            for order in &orders {
                let bind = |i: usize, params: Vec<f32>| {
                    models[i]
                        .0
                        .query_geometry(cfg, params)?
                        .with_score_basis(basis)
                };
                let mut gate = bind(1, vec![0.; WIDTH + 1])?;
                let mut losses = vec![];
                for indices in order.indices.chunks_exact(BATCH) {
                    let (ids, _) = batch(&train, indices);
                    let loss = gate.paired_loss_gradients(&ids, [BATCH, 5], mix)?;
                    losses.push(loss.loss);
                    gate = loss.step_at_distance(STEP)?;
                }
                let mut reads = vec![];
                for (i, (model, _, _)) in models.iter().enumerate() {
                    let transferred = bind(i, gate.parameters().to_vec())?;
                    reads.push(evaluate_pairs(model, &transferred, &test)?);
                }
                trials.push(json!({"basis":basis.key(),"pair_mix":mix,"seed":order.seed,
                    "parameters":gate.parameters(),"losses":losses,"reads":reads}));
            }
        }
    }
    let cfg = config(DECAY);
    let fits = BASES.len() * MIXES.len() * orders.len();
    let mut out = json!({"plan":{
        "schema":"st.paired_radial_control.v1","read_q":READS,"train_index":1,
        "archives":models.iter().map(|m| &m.2).collect::<Vec<_>>(),"config":models[1].1,
        "train":train,"test":test,"orders":orders,"batch":BATCH,"pair_mix":MIXES,"step":STEP,
        "decay":DECAY,"curvature":cfg.curvature,"radius":cfg.radius,"initial":vec![0.;WIDTH+1],
        "controls":controls,"updates":fits*train.len()/BATCH,"predictions":fits*READS.len()*test.len(),
    }});
    if run {
        out["trials"] = json!(trials);
    }
    Ok(out)
}

#[test]
fn paired_plan_keeps_pairs_intact_and_straddles_both_boundaries() -> CausalLmResult<()> {
    let (train, _) = fixture::rows();
    for order in orders(train.len()) {
        let mut sorted = order.indices.clone();
        sorted.sort_unstable();
        assert_eq!(sorted, (0..train.len()).collect::<Vec<_>>());
        for pair in order.indices.chunks_exact(2) {
            assert_eq!(pair[0] % 2, 0);
            assert_eq!(pair[1], pair[0] + 1);
        }
    }
    for (basis, expected) in BASES.into_iter().zip([[1, 1, 1], [1, -1, -1], [1, 1, -1]]) {
        let cfg = calibrated(basis)?;
        for (q, sign) in READS.into_iter().zip(expected) {
            assert!(gap(basis, q, cfg.raw_gain)? * f64::from(sign) > 0.);
        }
    }
    assert_eq!(
        fixture::decoder(false)?.2,
        fixture::radial_decoder(READS[1])?.2
    );
    Ok(())
}
