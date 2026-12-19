// SPDX-License-Identifier: AGPL-3.0-or-later
//! Equal-radius control: change the preferred angle, not the source norm.
use super::*;
use fixture::ANGLE_VOCAB;
use frame::Scores;
use st_nn::causal_lm::QueryScoreBasis as Basis;

const KEEP: f32 = 0.65;
const STEP: f64 = 0.125;
const TOL: f64 = 1e-4;
const BASES: [Basis; 5] = [
    Basis::Metric,
    Basis::Energy,
    Basis::SignedCosine,
    Basis::SignedTangent,
    Basis::SignedPoincare,
];
type Trial = [usize; 6];

fn trials(rows: &[Row]) -> Vec<Trial> {
    let mut out = Vec::with_capacity(4 * rows.len());
    for pair in rows.chunks_exact(2) {
        let [plus, x, y, _, i] = pair[0];
        let [minus, _, _, _, j] = pair[1];
        for read in [21, 22] {
            for (a, b) in [(plus, plus), (plus, minus), (minus, minus), (minus, plus)] {
                let target = if (a == b) == (read == 21) { i } else { j };
                out.push([a, x, y, b, read, target]);
            }
        }
    }
    out
}

pub(super) fn bind(
    model: &NativeCausalLm,
    basis: Basis,
    decay: f32,
    params: &[f32],
) -> CausalLmResult<QueryGeometryRouter> {
    let cfg = QueryGeometryConfig {
        radius: 0.5,
        ..config(decay)
    };
    model
        .query_energy(cfg, params.to_vec())?
        .with_score_basis(basis)
}

fn measure(
    model: &NativeCausalLm,
    gate: Option<&QueryGeometryRouter>,
    test: &[Trial],
) -> CausalLmResult<Scores> {
    let p = score::predictions_for::<ANGLE_VOCAB, 6>(model, gate, test)?;
    Ok(frame::summarize(test, p))
}

#[derive(Serialize)]
struct Fit {
    seed: u64,
    basis: String,
    parameters: Vec<f32>,
    losses: Vec<f32>,
    original: Scores,
    transfer: Scores,
    short: Scores,
    behavior_pass: bool,
}

fn max_gap(a: &[f32], b: &[f32]) -> f64 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b)
        .map(|(&x, &y)| (f64::from(x) - f64::from(y)).abs())
        .fold(0., f64::max)
}

fn agreement(fits: &[Fit]) -> serde_json::Value {
    let find = |basis: Basis| fits.iter().find(|f| f.basis == basis.key()).unwrap();
    let (a, b) = (find(Basis::SignedCosine), find(Basis::SignedTangent));
    assert_eq!(a.seed, b.seed);
    let losses = max_gap(&a.losses, &b.losses);
    let parameters = max_gap(&a.parameters, &b.parameters);
    let mut logits = 0f64;
    let mut probabilities = 0f64;
    for (x, y) in [
        (&a.original, &b.original),
        (&a.transfer, &b.transfer),
        (&a.short, &b.short),
    ] {
        let delta = frame::change(x, y);
        logits = logits.max(delta.max_logit);
        probabilities = probabilities.max(delta.max_probability.unwrap());
    }
    let passed = [losses, parameters, logits, probabilities]
        .iter()
        .all(|&gap| gap <= TOL);
    json!({"seed":a.seed, "max_loss":losses, "max_parameter":parameters, "max_logit":logits,
         "max_probability":probabilities, "passed":passed})
}

pub fn report(run: bool) -> CausalLmResult<serde_json::Value> {
    let (model, arch, digest) = fixture::angle_decoder(false)?;
    let (other, arch2, changed) = fixture::angle_decoder(true)?;
    assert_eq!(arch, arch2);
    assert_ne!(digest, changed);
    let (train, test) = fixture::rows();
    let (train, test) = (trials(&train), trials(&test));
    let orders = [31, 59, 103].map(|seed| frame::order(train.len(), seed));
    let init = [0.; 2];
    let cfg = bind(&model, Basis::Metric, KEEP, &init)?.config();
    let mut out = json!({"plan":{
        "config":arch, "archive_sha256":[digest,changed],"train":train,"test":test,
        "orders":orders,"batch":BATCH,"rate":STEP,"epochs":1,"decay":KEEP,"short_decay":0,
        "layer":cfg.layer,"curvature":cfg.curvature,"radius":cfg.radius,"raw_gain":cfg.raw_gain,
        "innovation_energy":true,"bases":BASES.map(Basis::key),"initial_parameters":init,
        "updates":1440,"predictions":4512,"agreement_tolerance":TOL
    }});
    if !run {
        return Ok(out);
    }
    out["ordinary"] =
        json!({"original":measure(&model,None,&test)?,"transfer":measure(&other,None,&test)?});
    let mut fits = Vec::new();
    for order in &orders {
        for basis in BASES {
            let first = bind(&model, basis, KEEP, &init)?;
            let (trained, losses) = fit_at_rate(first, &train, order, false, STEP)?;
            let params = trained.parameters();
            let original = measure(&model, Some(&trained), &test)?;
            let transfer = measure(&other, Some(&bind(&other, basis, KEEP, params)?), &test)?;
            let short = measure(&model, Some(&bind(&model, basis, 0., params)?), &test)?;
            let behavior_pass =
                original.answers_pass && transfer.answers_pass && short.complete_groups == 0;
            fits.push(Fit {
                seed: order.seed,
                basis: basis.key(),
                parameters: params.to_vec(),
                losses,
                original,
                transfer,
                short,
                behavior_pass,
            });
        }
    }
    out["agreement"] = fits.chunks_exact(BASES.len()).map(agreement).collect();
    out["fits"] = serde_json::to_value(fits)?;
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reference_flips_target_and_only_unseen_pairs_are_held_out() {
        let (train, test) = fixture::rows();
        for (split, held, size) in [(train, false, 384), (test, true, 96)] {
            let rows = trials(&split);
            assert_eq!(rows.len(), size);
            for group in rows.chunks_exact(8) {
                for i in 0..4 {
                    let [a, x, y, b, r, t] = group[i];
                    assert_eq!(r, 21);
                    assert_eq!(x.abs_diff(y) % 6 == 3, held);
                    let (near, far) = (x.min(y) % 6, x.max(y) % 6);
                    assert_eq!(t, if a == b { near } else { far });
                    assert_eq!(
                        group[i + 4],
                        [a, x, y, b, 22, if a == b { far } else { near }]
                    );
                }
            }
        }
    }
}
