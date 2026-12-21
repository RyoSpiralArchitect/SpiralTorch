// SPDX-License-Identifier: AGPL-3.0-or-later
//! Train one set of experts, then isolate conditioning at a matched selector budget.
pub(crate) mod assignment;
pub(crate) mod pressure;
pub(crate) mod switch;

use super::*;
use serde_json::Value;
use st_nn::causal_lm::{QueryGeometryBlend, QueryGeometryRead};

const FIT: [f32; 3] = [0.60, 0.90, 1.30];
const PROBE: [f32; 3] = [0.68, 0.93, 1.15];
const PAIR: f64 = 0.5;
const ARMS: [&str; 8] = [
    "ordinary", "axis", "tangent", "poincare", "uniform", "static", "dynamic", "reversed",
];
type Experts = [QueryGeometryRouter; 3];

fn bind(model: &NativeCausalLm, source: Option<&Experts>) -> CausalLmResult<Experts> {
    let [a, b, c] = [0, 1, 2].map(|i| {
        let parameters = match source {
            None => vec![0.; WIDTH + 1],
            Some(frozen) => frozen[i].parameters().to_vec(),
        };
        let basis = BASES[i];
        model
            .query_geometry(calibrated(basis)?, parameters)?
            .with_score_basis(basis)
    });
    Ok([a?, b?, c?])
}

fn fit_experts(
    model: &NativeCausalLm,
    train: &[Row],
    order: &Order,
    batch_size: usize,
) -> CausalLmResult<(Experts, Vec<Value>)> {
    if batch_size == 0
        || !batch_size.is_multiple_of(2)
        || !order.indices.len().is_multiple_of(batch_size)
    {
        return Err("expert batches must contain complete pairs without a remainder".into());
    }
    let mut experts = bind(model, None)?;
    let mut history = Vec::new();
    for gate in &mut experts {
        let mut losses = Vec::new();
        for indices in order.indices.chunks_exact(batch_size) {
            let (ids, _) = batch(train, indices);
            let loss = gate.paired_loss_gradients(&ids, [batch_size, 5], PAIR)?;
            losses.push(loss.loss);
            *gate = loss.step_at_distance(STEP)?;
        }
        history.push(json!({"parameters":gate.parameters(),"losses":losses}));
    }
    Ok((experts, history))
}

fn fit_selector(
    bank: &[Experts],
    train: &[Row],
    order: &Order,
    intercepts_only: bool,
) -> CausalLmResult<(Vec<f32>, Vec<f32>)> {
    let mut parameters = vec![0.; bank[0][0].blend_parameter_count()?];
    let mut losses = Vec::new();
    for (batch_index, indices) in order.indices.chunks_exact(BATCH).enumerate() {
        let (ids, _) = batch(train, indices);
        // Rotate the last radius in each batch; identical schedule for both selectors.
        for offset in 0..bank.len() {
            let [a, b, c] = &bank[(batch_index + offset) % bank.len()];
            let blend = a.blend(b, c, parameters)?;
            let loss = blend.paired_loss_gradients(&ids, [BATCH, 5], PAIR)?;
            losses.push(loss.loss);
            parameters = loss
                .step_at_distance(STEP, intercepts_only)?
                .parameters()
                .to_vec();
        }
    }
    Ok((parameters, losses))
}

fn measure_blend(blend: &QueryGeometryBlend, test: &[Row]) -> CausalLmResult<Value> {
    measure_blend_for::<{ fixture::VOCAB }>(blend, test)
}

fn measure_blend_for<const V: usize>(
    blend: &QueryGeometryBlend,
    test: &[Row],
) -> CausalLmResult<Value> {
    Ok(read_blend::<V>(test, |_, prompt| blend.forward(prompt, [1, 4], true))?.summary(test))
}

struct BlendRead {
    predictions: Vec<score::Prediction>,
    weights: Vec<[f32; 3]>,
}

impl BlendRead {
    fn summary(self, test: &[Row]) -> Value {
        let mut stats = pair_summary(self.predictions, test);
        stats["read_weights"] = json!(self.weights);
        stats
    }
}

fn read_blend<const V: usize>(
    test: &[Row],
    mut forward: impl FnMut(usize, &[usize]) -> CausalLmResult<QueryGeometryRead>,
) -> CausalLmResult<BlendRead> {
    let mut predictions = Vec::new();
    let mut weights = Vec::new();
    for (i, row) in test.iter().enumerate() {
        let read = forward(i, &row[..4])?;
        predictions.push(score::predict::<V>(
            read.logits.data(),
            row[4],
            None,
            false,
        )?);
        // One head: log only the final query's three mixture probabilities.
        weights.push(
            read.weights
                .last_chunk::<3>()
                .ok_or("missing read weights")?
                .to_owned(),
        );
    }
    Ok(BlendRead {
        predictions,
        weights,
    })
}

pub fn report(run: bool) -> CausalLmResult<Value> {
    let (train, test) = fixture::rows();
    let orders = orders(train.len());
    let models = FIT
        .into_iter()
        .chain(PROBE)
        .map(fixture::radial_decoder)
        .collect::<CausalLmResult<Vec<_>>>()?;
    let (fit, probes) = models.split_at(FIT.len());
    let cfg = config(DECAY);
    let mut out = json!({"plan":{
        "schema":"st.query_blend_control.v1","fit_q":FIT,"expert_index":1,"probe_q":PROBE,
        "archives":models.iter().map(|m|&m.2).collect::<Vec<_>>(),"config":fit[1].1,
        "train":train,"test":test,"orders":orders,"batch":BATCH,"pair_mix":PAIR,"step":STEP,
        "layer":cfg.layer,"decay":cfg.decay,"radius":cfg.radius,"curvature":cfg.curvature,
        "basis":BASES.map(|b|b.key()),
        "raw_gain":BASES.into_iter().map(|b|calibrated(b).map(|c|c.raw_gain)).collect::<CausalLmResult<Vec<_>>>()?,
        "initial":"all zero","schedule":"radius_index=(batch_index+offset)%3",
        "arms":ARMS,"updates":orders.len()*(BASES.len()+2*FIT.len())*train.len()/BATCH,
        "predictions":orders.len()*probes.len()*ARMS.len()*test.len(),
        "primary":"dynamic vs static: lower pooled NLL and no fewer strict both_top1 pairs per order",
        "secondary":"same criterion vs axis and vs reversed, separately"
    }});
    if !run {
        return Ok(out);
    }
    let mut trials = Vec::new();
    for order in &orders {
        let (experts, history) = fit_experts(&fit[1].0, &train, order, BATCH)?;
        let bank = fit
            .iter()
            .map(|m| bind(&m.0, Some(&experts)))
            .collect::<CausalLmResult<Vec<_>>>()?;
        let (fixed, fixed_losses) = fit_selector(&bank, &train, order, true)?;
        let (dynamic, dynamic_losses) = fit_selector(&bank, &train, order, false)?;
        let mut reversed = dynamic.clone();
        for w in reversed.iter_mut().skip(1).step_by(2) {
            *w = -*w;
        }
        let uniform = vec![0.; dynamic.len()];
        let mut reads = Vec::new();
        for (model, _, _) in probes {
            let gates = bind(model, Some(&experts))?;
            let mut arms = vec![pair_summary(score::predictions(model, None, &test)?, &test)];
            for gate in &gates {
                arms.push(evaluate_pairs(model, gate, &test)?);
            }
            for p in [&uniform, &fixed, &dynamic, &reversed] {
                let blend = gates[0].blend(&gates[1], &gates[2], p.clone())?;
                arms.push(measure_blend(&blend, &test)?);
            }
            assert_eq!(arms.len(), ARMS.len());
            reads.push(arms);
        }
        trials.push(json!({"seed":order.seed,"experts":history,
            "static":{"parameters":fixed,"losses":fixed_losses},
            "dynamic":{"parameters":dynamic,"losses":dynamic_losses},"reads":reads}));
    }
    out["trials"] = json!(trials);
    Ok(out)
}

#[test]
fn plan_separates_radii_and_declares_the_full_budget() -> CausalLmResult<()> {
    let result = report(false)?;
    assert!(result.get("trials").is_none());
    assert_eq!(result["plan"]["updates"], 648);
    assert_eq!(result["plan"]["predictions"], 1728);
    assert_eq!(FIT[1], READS[1]);
    for q in PROBE {
        assert!(!FIT.contains(&q) && q > FIT[0] && q < FIT[2]);
    }
    Ok(())
}
