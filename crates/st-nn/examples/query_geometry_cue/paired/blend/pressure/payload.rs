// SPDX-License-Identifier: AGPL-3.0-or-later
//! Does diagonal geometry help when the current value carries a required bit?
use super::*;
use decoder::{archive, samples, ANSWERS, RADIUS, SYMBOLS, VOCAB};
use expert_gain::GainStep;

mod decoder;
pub(crate) mod switch;

const ARMS: [Basis; 3] = [
    Basis::OddPoincare,
    Basis::OddPoincarePast,
    Basis::SignedCosine,
];

// Match the mean absolute training gap only on the antipodal reference.
// Keep exactly these raw gain bits when the roles turn or the bit moves.
fn initial(basis: Basis) -> CausalLmResult<QueryGeometryConfig> {
    let magnitude = |raw| -> CausalLmResult<f64> {
        let mut sum = 0.;
        for &q in &PRESSURE_Q[..2] {
            sum += channel_gap(basis, [RADIUS, -RADIUS, q], raw)?.abs();
        }
        Ok(sum / 2.)
    };
    let raw_gain = (std::f64::consts::LN_2 / magnitude(0.)?).exp_m1().ln() as f32;
    if !raw_gain.is_finite() || (magnitude(raw_gain)? - 1.).abs() > 2e-6 {
        return Err("unmatched payload baseline".into());
    }
    Ok(QueryGeometryConfig {
        raw_gain,
        ..config(DECAY)
    })
}

fn read(
    model: &NativeCausalLm,
    gate: Option<&QueryGeometryRouter>,
    test: &[Row],
) -> CausalLmResult<Value> {
    let mut scores = score::predictions_for::<VOCAB, 5>(model, gate, test)?;
    let mut totals = [[0.; 4]; 2];
    let mut channel = Vec::new();
    for (i, (p, row)) in scores.iter_mut().zip(test).enumerate() {
        if p.logits[ANSWERS..].iter().any(|&v| v != 0.) {
            return Err("unexpected non-answer logit".into());
        }
        // Full NLL and top-1 were computed before packing. Conditional losses
        // ask separately for the bank given the symbol, and the converse.
        p.logits.truncate(ANSWERS);
        let y = row[4];
        let target = p.logits[y];
        let bit_loss = (p.logits[y ^ SYMBOLS] - target).exp().ln_1p();
        let start = y / SYMBOLS * SYMBOLS;
        let item_loss = p.logits[start..start + SYMBOLS]
            .iter()
            .map(|&v| (v - target).exp())
            .sum::<f64>()
            .ln();
        let acc = &mut totals[i % 2];
        acc[0] += p.nll;
        acc[1] += bit_loss;
        acc[2] += item_loss;
        acc[3] += (-p.nll).exp();
        if let Some(weight) = p.first() {
            channel.push(weight);
        }
    }
    let n = (test.len() / 2) as f64;
    let [near, far] = totals.map(|[all, bank, symbol, prob]| {
        json!({
            "nll":all/n, "bank_given_symbol":bank/n, "symbol_given_bank":symbol/n,
            "mean_probability":prob/n
        })
    });
    let mut summary = pair_summary(scores, test);
    summary["roles"] = json!({"near":near, "far":far});
    summary["channel_zero"] = json!(channel);
    Ok(summary)
}

pub(crate) fn report(run: bool) -> CausalLmResult<Value> {
    compare(run, &ARMS, GainStep::Joint)
}

/// Reuse the payload fixtures and schedule. Compare against the saved
/// odd_past arm offline; never feed a test result into the new fits.
pub(crate) fn self_channel(run: bool) -> CausalLmResult<Value> {
    compare(run, &[Basis::OddPoincarePast], GainStep::JointWithSelf)
}

fn compare(run: bool, arms: &[Basis], step: GainStep) -> CausalLmResult<Value> {
    let train = samples(1, 0..2);
    let test = samples(2, 2..PRESSURE_Q.len());
    let schedule = orders(train.len());
    let mut starts = vec![];
    for &basis in arms {
        starts.push(json!({"basis":basis.key(),"raw_gain":initial(basis)?.raw_gain}));
    }
    let mut models = vec![];
    let mut frames = vec![];
    for oblique in [false, true] {
        for current in [false, true] {
            let bytes = archive(oblique, current)?;
            let (model, config, sha256) = fixture::load_decoder(VOCAB, bytes.clone())?;
            frames.push(json!({"oblique":oblique,"current":current,"archive":bytes,"config":config,"sha256":sha256}));
            models.push(model);
        }
    }
    let fits = models.len() * schedule.len() * arms.len();
    let train_self = matches!(step, GainStep::JointWithSelf);
    let replays = if train_self {
        fits
    } else {
        2 * models.len() * schedule.len()
    };
    let mut out = json!({"plan":{
        "schema":"st.query_compass_payload.v1", "frames":frames, "starts":starts,
        "train":train, "test":test, "orders":schedule, "radius":RADIUS,
        "direction_cosines":[-1.,-0.28], "batch":N,"step":STEP,"pair_mix":PAIR,
        "updates":fits * (train.len()/N),
        "predictions":(models.len() + fits + replays) * test.len(),
        "logits":"first eight (bank * 4 + symbol); all other vocabulary logits checked zero",
        "primary":"For both directions and each order, NLL(past) - NLL(inclusive) is higher with the bit in current V than in candidate V. Positive difference alone need not reverse the preference."
    }});
    if train_self {
        let plan = &mut out["plan"];
        plan["schema"] = json!("st.query_compass_self.v1");
        plan["initial_self_bias"] = json!(0.);
        plan["primary"] = json!("Lower NLL than saved odd_past with no lost correct pairs on both current-V frames in every order. Report candidate-V costs separately.");
        plan["control"] = json!("Set only self_bias to zero after training, preserving raw gain, gate, QKV and ordinary QK.");
    }
    if !run {
        return Ok(out);
    }
    let mut fitted = Vec::with_capacity(fits);
    for (frame, model) in models.iter().enumerate() {
        for &basis in arms {
            for order in &schedule {
                let gate = model
                    .query_geometry(initial(basis)?, vec![0.; WIDTH + 1])?
                    .with_score_basis(basis)?;
                let (trained, trace) = expert_gain::fit(gate, &train, order, step)?;
                fitted.push((frame, order.seed, trained.checkpoint()?, trace));
            }
        }
    }
    // Never choose a fitted policy in response to a test prediction.
    let mut ordinary = vec![];
    for model in &models {
        ordinary.push(read(model, None, &test)?);
    }
    let mut trials = vec![];
    for (frame, seed, (checkpoint, id), trace) in fitted {
        let model = &models[frame];
        let gate = model.restore_query_geometry(&checkpoint, &id)?;
        let basis = gate.score_basis();
        let mut trial = json!({
            "frame":frame,"seed":seed,"basis":basis.key(),"checkpoint":checkpoint,
            "id":id,"trace":trace,"direct":read(model,Some(&gate),&test)?
        });
        let swap = match basis {
            Basis::OddPoincare => Some(Basis::OddPoincarePast),
            Basis::OddPoincarePast => Some(Basis::OddPoincare),
            _ => None,
        };
        if train_self {
            trial["self_bias"] = json!(gate.self_bias());
            trial["zero_replay"] = read(model, Some(&gate.with_self_bias(0.)?), &test)?;
        } else if let Some(other) = swap {
            trial["replay_basis"] = json!(other.key());
            trial["diagonal_replay"] = read(model, Some(&gate.with_score_basis(other)?), &test)?;
        }
        trials.push(trial);
    }
    out["ordinary"] = Value::Array(ordinary);
    out["trials"] = Value::Array(trials);
    Ok(out)
}

#[cfg(test)]
mod tests;
