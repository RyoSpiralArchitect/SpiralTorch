// SPDX-License-Identifier: AGPL-3.0-or-later
//! A relative-cue control: two signs determine the answer jointly.
//! Separate frame stability from correctness in this one manufactured model.
use super::*;
use rand::{seq::SliceRandom, SeedableRng};
use rand_chacha::ChaCha8Rng;
use score::{predictions, Prediction};

type Trial = [usize; 6];
const KEEP: f32 = 0.65;
const TOL: f64 = 1e-5;

fn relative(rows: &[Row]) -> Vec<Trial> {
    let mut out = Vec::with_capacity(2 * rows.len());
    for pair in rows.chunks_exact(2) {
        let [plus, a, b, read, inner] = pair[0];
        let [minus, _, _, _, outer] = pair[1];
        for (first, last) in [(plus, plus), (plus, minus), (minus, minus), (minus, plus)] {
            let target = if first == last { inner } else { outer };
            out.push([first, a, b, last, read, target]);
        }
    }
    out
}

pub(super) fn order(n: usize, seed: u64) -> Order {
    let mut groups: Vec<_> = (0..n).step_by(BATCH).collect();
    groups.shuffle(&mut ChaCha8Rng::seed_from_u64(seed));
    let indices = groups.into_iter().flat_map(|i| i..i + BATCH).collect();
    Order { seed, indices }
}

#[derive(Clone, Copy, Serialize)]
#[serde(rename_all = "snake_case")]
enum Basis {
    Metric,
    Axis,
    Radial,
}

impl Basis {
    fn bind(
        self,
        model: &NativeCausalLm,
        energy: bool,
        decay: f32,
        params: Vec<f32>,
    ) -> CausalLmResult<QueryGeometryRouter> {
        let gate = if energy {
            model.query_energy(config(decay), params)?
        } else {
            model.query_geometry(config(decay), params)?
        };
        match self {
            Self::Metric => Ok(gate),
            Self::Axis => gate.with_signed_source_axis(0),
            Self::Radial => Ok(gate.with_signed_source_energy()),
        }
    }
}

#[derive(Serialize)]
pub(super) struct Scores {
    unique: usize,
    pub(super) complete_groups: usize,
    pub(super) min_margin: f64,
    mean_nll: f64,
    pub(super) answers_pass: bool,
    max_first_cue_change: f64,
    predictions: Vec<Prediction>,
}

fn measure(
    model: &NativeCausalLm,
    gate: Option<&QueryGeometryRouter>,
    test: &[Trial],
) -> CausalLmResult<Scores> {
    let p = predictions(model, gate, test)?;
    assert_eq!(p.len(), 48);
    Ok(summarize(test, p))
}

pub(super) fn summarize(test: &[Trial], p: Vec<Prediction>) -> Scores {
    assert!(!test.is_empty() && test.len() % 4 == 0 && test.len() == p.len());
    let min_margin = p.iter().map(|x| x.margin).fold(f64::INFINITY, f64::min);
    let mut max_first_cue_change = 0f64;
    let mut complete_groups = 0;
    for (rows, group) in test.chunks_exact(4).zip(p.chunks_exact(4)) {
        complete_groups += usize::from(group.iter().all(|x| x.margin > 0.));
        // (++,-+) and (+-,--): change A only, keeping B and slots fixed.
        for (i, j) in [(0, 3), (1, 2)] {
            assert_ne!(rows[i][0], rows[j][0]);
            assert_eq!(rows[i][1..5], rows[j][1..5]);
            for (a, b) in group[i].logits.iter().zip(&group[j].logits) {
                max_first_cue_change = max_first_cue_change.max((a - b).abs());
            }
        }
    }
    Scores {
        unique: p.iter().filter(|x| x.margin > 0.).count(),
        complete_groups,
        min_margin,
        answers_pass: complete_groups == test.len() / 4 && min_margin >= 0.05,
        max_first_cue_change,
        mean_nll: p.iter().map(|x| x.nll).sum::<f64>() / p.len() as f64,
        predictions: p,
    }
}

#[derive(Serialize)]
pub(super) struct Change {
    pub(super) max_logit: f64,
    pub(super) max_probability: Option<f64>,
}

pub(super) fn change(a: &Scores, b: &Scores) -> Change {
    assert_eq!(a.predictions.len(), b.predictions.len());
    let mut max_logit = 0f64;
    let mut max_probability: Option<f64> = None;
    for (x, y) in a.predictions.iter().zip(&b.predictions) {
        for (u, v) in x.logits.iter().zip(&y.logits) {
            max_logit = max_logit.max((u - v).abs());
        }
        assert_eq!(x.first().is_some(), y.first().is_some());
        if let (Some(p), Some(q)) = (x.first(), y.first()) {
            max_probability = Some(max_probability.unwrap_or(0.).max((p - q).abs()));
        }
    }
    Change {
        max_logit,
        max_probability,
    }
}

pub fn report(run: bool) -> CausalLmResult<serde_json::Value> {
    let (model, arch, digest) = fixture::decoder(false)?;
    let (rotated, other, digest_rotated) = fixture::decoder(true)?;
    assert_eq!(arch, other);
    assert_ne!(digest, digest_rotated);
    let (train, test) = fixture::rows();
    let train = relative(&train);
    let test = relative(&test);
    let orders = [13, 47, 89].map(|seed| order(train.len(), seed));
    let bases = [Basis::Metric, Basis::Axis, Basis::Radial];
    let cfg = config(KEEP);
    let mut out = json!({"plan":{
        "config":arch,"archive_sha256":[digest,digest_rotated],"train":train,
        "test":test,"orders":orders,"batch":BATCH,"rate":RATE,"epochs":1,
        "decay":KEEP,"short_decay":0,"layer":cfg.layer,"curvature":cfg.curvature,
        "radius":cfg.radius,"raw_gain":cfg.raw_gain,"innovation_energy":[false,true],
        "bases":bases,"axis":0,"component_start":vec![0f32;WIDTH+1],"energy_start":[0.,0.],
        "updates":864,"predictions":2688,"frame_tolerance":TOL
    }});
    if !run {
        return Ok(out);
    }
    let base = measure(&model, None, &test)?;
    let transformed = measure(&rotated, None, &test)?;
    let ordinary = change(&base, &transformed);
    let mut invariant = ordinary.max_logit <= TOL;
    let mut axis_control = true;
    out["ordinary"] = json!({"original":base,"rotated":transformed,"change":ordinary});

    let mut arms = Vec::new();
    for energy in [false, true] {
        for basis in bases {
            let mut runs = Vec::new();
            let mut sufficient = true;
            for schedule in &orders {
                let start = basis.bind(
                    &model,
                    energy,
                    KEEP,
                    vec![0.; if energy { 2 } else { WIDTH + 1 }],
                )?;
                let (trained, losses) = fit(start, &train, schedule, false)?;
                let params = trained.parameters();
                let moved = basis.bind(&rotated, energy, KEEP, params.to_vec())?;
                let recent = basis.bind(&model, energy, 0., params.to_vec())?;
                let before = measure(&model, Some(&trained), &test)?;
                let after = measure(&rotated, Some(&moved), &test)?;
                let short = measure(&model, Some(&recent), &test)?;
                let delta = change(&before, &after);
                if energy {
                    let same = delta.max_probability.is_some_and(|x| x <= TOL);
                    match basis {
                        Basis::Axis => axis_control &= same && delta.max_logit > 1e-4,
                        _ => invariant &= same && delta.max_logit <= TOL,
                    }
                }
                let solved =
                    before.answers_pass && after.answers_pass && short.complete_groups == 0;
                sufficient &= solved;
                runs.push(json!({"seed":schedule.seed,"losses":losses,"parameters":params,
                    "original":before,"rotated":after,"short":short,"change":delta,"solved":solved}));
            }
            arms.push(json!({"innovation_energy":energy,"basis":basis,"runs":runs,"sufficient":sufficient}));
        }
    }
    out["arms"] = json!(arms);
    out["frame_invariant"] = json!(invariant);
    out["axis_control"] = json!(axis_control);
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shuffle_preserves_full_relative_sign_groups() {
        let (train, test) = fixture::rows();
        let train = relative(&train);
        assert_eq!((train.len(), relative(&test).len()), (192, 48));
        assert_eq!(
            train[..4],
            [
                [18, 6, 13, 18, 20, 0],
                [18, 6, 13, 19, 20, 1],
                [19, 6, 13, 19, 20, 0],
                [19, 6, 13, 18, 20, 1]
            ]
        );
        for seed in [13, 47, 89] {
            let mut order = order(train.len(), seed);
            for group in order.indices.chunks_exact(4) {
                assert_eq!(group[0] % 4, 0);
                assert!(group.windows(2).all(|p| p[1] == p[0] + 1));
            }
            order.indices.sort_unstable();
            assert_eq!(order.indices, (0..192).collect::<Vec<_>>());
        }
    }
}
