// SPDX-License-Identifier: AGPL-3.0-or-later
//! Separate role direction, source radius and the frame of the trained gate.
use super::*;
use expert_gain::GainStep;

const DIRECTIONS: [Basis; 4] = [
    Basis::Axis(0),
    Basis::SignedCosine,
    Basis::SignedTangent,
    Basis::SignedPoincare,
];
const RADII: [f32; 3] = [1., 0.25, 2.5];
const FIT_READS: usize = 2;

fn matched(basis: Basis) -> CausalLmResult<QueryGeometryConfig> {
    let magnitude = |raw| -> CausalLmResult<f64> {
        let mut sum = 0.;
        for &q in &PRESSURE_Q[..FIT_READS] {
            sum += channel_gap(basis, [1., -1., q], raw)?.abs();
        }
        Ok(sum / FIT_READS as f64)
    };
    // Match the mean absolute channel-zero gap before seeing any test read.
    // The antipodal pair gap is identical before rounding. Keep the exact
    // initial bits of the original signed-distance experiment.
    let raw_gain = if matches!(basis, Basis::OddPoincare | Basis::OddPoincarePast) {
        matched(Basis::SignedPoincare)?.raw_gain
    } else {
        let gain = std::f64::consts::LN_2 / magnitude(0.)?;
        gain.exp_m1().ln() as f32
    };
    let error = (magnitude(raw_gain)? - 1.).abs();
    if !error.is_finite() || error > 2e-6 {
        return Err("unmatched compass training gap".into());
    }
    Ok(QueryGeometryConfig {
        raw_gain,
        ..config(DECAY)
    })
}

fn rebind(
    model: &NativeCausalLm,
    gate: &QueryGeometryRouter,
    transport: bool,
) -> CausalLmResult<QueryGeometryRouter> {
    let mut basis = gate.score_basis();
    let mut p = gate.parameters().to_vec();
    if transport {
        // Only the oracle knows the quarter-turn. p[0] is the intercept.
        (p[1], p[3]) = (-p[3], p[1]);
        if basis == Basis::Axis(0) {
            basis = Basis::Axis(2);
        }
    }
    model
        .query_geometry(gate.config(), p)?
        .with_score_basis(basis)
}

fn read_frame(
    model: &NativeCausalLm,
    gate: Option<&QueryGeometryRouter>,
    test: &[Row],
    study: Study,
) -> CausalLmResult<Value> {
    let mut predictions = score::predictions_for::<V, 5>(model, gate, test)?;
    // The full 109-way margin and NLL have already been computed. Only
    // six symbol logits can be nonzero in this fixture; check before packing.
    for p in &mut predictions {
        if p.logits[6..].iter().any(|&v| v != 0.) {
            return Err("unexpected non-symbol logit".into());
        }
        p.logits.truncate(6);
    }
    let weights = gate.map(|_| {
        predictions
            .iter()
            .map(score::Prediction::first)
            .collect::<Vec<_>>()
    });
    // Both roles share the same two candidates, but can differ substantially
    // in probability even when every pair is correct. Use full-vocabulary NLL.
    let roles = if study == Study::Diagonal {
        let mut totals = [[0.; 2]; 2];
        for (pair, rows) in predictions.chunks_exact(2).zip(test.chunks_exact(2)) {
            if rows[0][0] != PRESSURE_CUE || rows[1][0] != PRESSURE_CUE + 1 {
                return Err("expected near and far prompts in order".into());
            }
            for (p, acc) in pair.iter().zip(&mut totals) {
                acc[0] += p.nll;
                acc[1] += (-p.nll).exp();
            }
        }
        let n = (test.len() / 2) as f64;
        Some(totals.map(|[loss, prob]| json!({"nll":loss / n,"mean_probability":prob / n})))
    } else {
        None
    };
    let mut summary = pair_summary(predictions, test);
    if let Some([near, far]) = roles {
        summary["roles"] = json!({"near":near, "far":far});
    }
    summary["channel_zero"] = json!(weights);
    Ok(summary)
}

const GAIN_SHARES: [f64; 3] = [0.25, 0.5, 0.75];

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Study {
    Standard,
    Split,
    Odd,
    Diagonal,
}

fn replay_basis(study: Study, basis: Basis) -> Option<Basis> {
    match (study, basis) {
        (Study::Odd, Basis::OddPoincare) => Some(Basis::SignedPoincare),
        (Study::Diagonal, Basis::OddPoincare) => Some(Basis::OddPoincarePast),
        (Study::Diagonal, Basis::OddPoincarePast) => Some(Basis::OddPoincare),
        _ => None,
    }
}

pub(crate) fn report(run: bool, study: Study) -> CausalLmResult<Value> {
    let bases: &[Basis] = match study {
        Study::Odd => &[Basis::OddPoincare],
        Study::Diagonal => &[Basis::OddPoincare, Basis::OddPoincarePast],
        _ => &DIRECTIONS,
    };
    let modes: &[GainStep] = match study {
        Study::Split => &GAIN_SHARES.map(GainStep::Split),
        Study::Diagonal => &[GainStep::Joint],
        _ => &[GainStep::Fixed, GainStep::Joint],
    };
    let train = rows(1, 0..FIT_READS);
    let test = rows(3, FIT_READS..PRESSURE_Q.len());
    let schedule = orders(train.len());
    let mut frames = vec![];
    let mut models = vec![];
    for a in RADII {
        for quarter in [false, true] {
            let (model, config, hash) = fixture::compass_decoder(a, quarter)?;
            frames.push(json!({"radius":a, "quarter":quarter, "sha256":hash, "config":config}));
            models.push(model);
        }
    }
    let mut starts = vec![];
    let mut fits = vec![];
    for &basis in bases {
        let cfg = matched(basis)?;
        starts.push(json!({"basis":basis.key(), "raw_gain":cfg.raw_gain}));
        if run {
            for order in &schedule {
                for &mode in modes {
                    let gate = models[0]
                        .query_geometry(cfg, vec![0.; WIDTH + 1])?
                        .with_score_basis(basis)?;
                    let (trained, trace) = expert_gain::fit(gate, &train, order, mode)?;
                    fits.push((order.seed, mode, trained.checkpoint()?, trace));
                }
            }
        }
    }
    let count = bases.len() * schedule.len() * modes.len();
    let replay_count = bases
        .iter()
        .filter(|&&b| replay_basis(study, b).is_some())
        .count()
        * schedule.len()
        * modes.len();
    let mut out = json!({"plan":{
        "schema":"st.query_compass.v1", "frames":frames, "training_archive":fixture::compass_training_archive()?,
        "train":train, "test":test, "orders":schedule, "starts":starts,
        "pair_mix":PAIR, "step":STEP, "batch":N, "updates":count * (train.len()/N),
        "predictions":(models.len() * (1 + replay_count) + count * RADII.len() * 3) * test.len(),
        "logits":"first six symbols; remaining vocabulary logits checked zero",
        "primary":"joint signed_cosine: both_pair and both_top1 perfect in every unassisted frame and order; lower NLL than joint axis:0 on every quarter turn"
    }});
    if study == Study::Split {
        let plan = &mut out["plan"];
        plan["schema"] = json!("st.query_compass_split.v1");
        plan["gain_shares"] = json!(GAIN_SHARES);
        plan["gate_only_batches"] = json!(1);
        plan["primary"] = json!("signed_poincare, share 0.5 vs compass joint: more complete pairs without losses and lower NLL per order on the two small-radius frames; no pair losses elsewhere");
    }
    if study == Study::Odd {
        let plan = &mut out["plan"];
        plan["schema"] = json!("st.query_compass_odd.v1");
        plan["replay_basis"] = json!(Basis::SignedPoincare.key());
        plan["primary"] = json!("joint odd_poincare vs compass joint signed_poincare: more complete pairs without losses and lower NLL per order on the two small-radius frames; no pair losses elsewhere");
    }
    if study == Study::Diagonal {
        let plan = &mut out["plan"];
        plan["schema"] = json!("st.query_compass_diagonal.v1");
        plan["joint"] = json!(true);
        plan["replay"] = json!("swap odd_poincare and odd_past at read time only");
        plan["primary"] = json!("joint odd_past vs joint odd_poincare: lower near and overall NLL per order pooling both radius 0.25 frames, no complete pair losses anywhere; report far NLL separately");
    }
    if !run {
        return Ok(out);
    }
    let read = |model: &NativeCausalLm, gate: Option<&QueryGeometryRouter>| {
        read_frame(model, gate, &test, study)
    };
    let mut ordinary = vec![];
    for model in &models {
        ordinary.push(read(model, None)?);
    }
    let mut trials = vec![];
    for (seed, mode, (bytes, id), trace) in fits {
        // A checkpoint is tied to its base. Restore it only on the training
        // decoder, then copy the policy (never its QKV) onto each new frame.
        let gate = models[0].restore_query_geometry(&bytes, &id)?;
        let mut direct = vec![];
        let mut oracle = vec![];
        let mut replay = vec![];
        let swap = replay_basis(study, gate.score_basis());
        for (frame, model) in models.iter().enumerate() {
            let policy = rebind(model, &gate, false)?;
            direct.push(read(model, Some(&policy))?);
            if let Some(basis) = swap {
                let switched = policy.with_score_basis(basis)?;
                replay.push(read(model, Some(&switched))?);
            }
            if frames[frame]["quarter"] == true {
                oracle.push(read(model, Some(&rebind(model, &gate, true)?))?);
            }
        }
        let mut trial = json!({
            "seed":seed, "basis":gate.score_basis().key(), "checkpoint":bytes,
            "id":id, "trace":trace, "direct":direct, "oracle":oracle
        });
        match mode {
            GainStep::Split(share) => trial["gain_share"] = json!(share),
            _ => trial["joint"] = json!(matches!(mode, GainStep::Joint)),
        }
        if study == Study::Odd {
            trial["signed_replay"] = Value::Array(replay);
        } else if let Some(basis) = swap {
            trial["replay_basis"] = json!(basis.key());
            trial["diagonal_replay"] = Value::Array(replay);
        }
        trials.push(trial);
    }
    out["ordinary"] = Value::Array(ordinary);
    out["trials"] = Value::Array(trials);
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use sha2::{Digest, Sha256};

    #[test]
    fn compass_plan_matches_only_training_gaps() -> CausalLmResult<()> {
        let out = report(false, Study::Standard)?;
        let plan = &out["plan"];
        assert!(out.get("trials").is_none());
        assert_eq!(plan["updates"], 1152);
        assert_eq!(plan["predictions"], 127872);
        assert_eq!(
            plan["frames"][0]["sha256"],
            format!("{:x}", Sha256::digest(fixture::compass_training_archive()?))
        );
        for basis in DIRECTIONS {
            let raw = matched(basis)?.raw_gain;
            let sign = if basis == Basis::Axis(0) { -1. } else { 1. };
            let sum =
                channel_gap(basis, [1., -1., 0.7], raw)? + channel_gap(basis, [1., -1., 1.3], raw)?;
            assert!((sum - 2. * sign).abs() < 4e-6);
        }
        let train = rows(1, 0..FIT_READS);
        let test = rows(3, FIT_READS..PRESSURE_Q.len());
        assert!(train.iter().all(|r| r[3] < PRESSURE_READ + FIT_READS));
        assert!(test.iter().all(|r| r[3] >= PRESSURE_READ + FIT_READS));
        assert!(test.chunks_exact(2).all(|p| p[0][4].abs_diff(p[1][4]) == 3));
        Ok(())
    }

    #[test]
    fn split_plan_changes_only_the_update_protocol() -> CausalLmResult<()> {
        let anchor = report(false, Study::Standard)?;
        let out = report(false, Study::Split)?;
        assert!(out.get("trials").is_none());
        let p = &out["plan"];
        for field in [
            "frames",
            "train",
            "test",
            "orders",
            "starts",
            "training_archive",
            "pair_mix",
            "step",
            "batch",
        ] {
            assert_eq!(p[field], anchor["plan"][field], "{field}");
        }
        assert_eq!(p["gain_shares"], json!([0.25, 0.5, 0.75]));
        assert_eq!(p["gate_only_batches"], 1);
        assert_eq!(p["updates"], 1728);
        assert_eq!(p["predictions"], 190080);
        Ok(())
    }

    #[test]
    fn odd_control_preserves_the_signed_gap_across_frames() -> CausalLmResult<()> {
        let plan = &report(false, Study::Odd)?["plan"];
        let raw = matched(Basis::SignedPoincare)?.raw_gain;
        assert_eq!(
            plan["starts"],
            json!([{"basis":"odd_poincare","raw_gain":raw}])
        );
        assert_eq!(plan["updates"], 288);
        assert_eq!(plan["predictions"], 55296);
        for a in RADII {
            for q in PRESSURE_Q {
                let old = channel_gap(Basis::SignedPoincare, [a, -a, q], raw)?;
                let odd = channel_gap(Basis::OddPoincare, [a, -a, q], raw)?;
                assert!(old > 0. && (old - odd).abs() < 2e-6);
            }
        }
        Ok(())
    }

    #[test]
    fn diagonal_control_changes_only_self_geometry() -> CausalLmResult<()> {
        let plan = &report(false, Study::Diagonal)?["plan"];
        let odd = &report(false, Study::Odd)?["plan"];
        for field in [
            "frames",
            "training_archive",
            "train",
            "test",
            "orders",
            "batch",
            "step",
            "pair_mix",
            "updates",
            "predictions",
        ] {
            assert_eq!(plan[field], odd[field], "{field}");
        }
        assert_eq!(plan["starts"][0], odd["starts"][0]);
        assert_eq!(plan["starts"][1]["raw_gain"], odd["starts"][0]["raw_gain"]);
        let (base, ..) = fixture::compass_decoder(0.25, false)?;
        let test = &rows(3, 2..3)[..8];
        let mut p = vec![0.; WIDTH + 1];
        p[0] = 2.;
        let original = base
            .query_geometry(matched(Basis::OddPoincare)?, p)?
            .with_score_basis(Basis::OddPoincare)?;
        let switched = original.with_score_basis(Basis::OddPoincarePast)?;
        let first = read_frame(&base, Some(&original), test, Study::Diagonal)?;
        let second = read_frame(&base, Some(&switched), test, Study::Diagonal)?;
        assert_eq!(first["channel_zero"], second["channel_zero"]);
        assert_ne!(first["logits"], second["logits"]);
        for summary in [first, second] {
            let avg = ["near", "far"]
                .map(|role| summary["roles"][role]["nll"].as_f64().unwrap())
                .iter()
                .sum::<f64>()
                / 2.;
            assert!((summary["nll"].as_f64().unwrap() - avg).abs() < 1e-12);
        }
        Ok(())
    }

    #[test]
    fn quarter_turn_requires_transporting_the_gate_too() -> CausalLmResult<()> {
        let read = |model: &NativeCausalLm, gate: Option<&QueryGeometryRouter>, rows: &[Row]| {
            read_frame(model, gate, rows, Study::Standard)
        };
        let (base, ..) = fixture::compass_decoder(1., false)?;
        let probe = &rows(1, 0..1)[..8];
        let ordinary = read(&base, None, probe)?;
        for radius in RADII {
            let (straight, ..) = fixture::compass_decoder(radius, false)?;
            let (turned, ..) = fixture::compass_decoder(radius, true)?;
            assert_eq!(read(&straight, None, probe)?, ordinary);
            assert_eq!(read(&turned, None, probe)?, ordinary);
            for basis in DIRECTIONS
                .into_iter()
                .chain([Basis::OddPoincare, Basis::OddPoincarePast])
            {
                let mut p = vec![0.; WIDTH + 1];
                p[..4].copy_from_slice(&[0.1, 1., -2., 0.3]);
                let gate = base
                    .query_geometry(matched(basis)?, p)?
                    .with_score_basis(basis)?;
                let reference = read(&straight, Some(&rebind(&straight, &gate, false)?), probe)?;
                let fixed = read(&turned, Some(&rebind(&turned, &gate, false)?), probe)?;
                let aligned = read(&turned, Some(&rebind(&turned, &gate, true)?), probe)?;
                assert_ne!(reference["channel_zero"], fixed["channel_zero"]);
                assert_eq!(reference, aligned);
                if basis == Basis::Axis(0) {
                    assert_eq!(fixed["both_pair"], 0);
                }
            }
        }
        Ok(())
    }
}
