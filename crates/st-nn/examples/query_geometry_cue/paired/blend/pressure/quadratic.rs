// SPDX-License-Identifier: AGPL-3.0-or-later
//! Can a radius-dependent key slope learn the reversal between the training radii?
use super::*;
use std::io::Read;

const ARMS: [(&str, Option<f64>); 6] = [
    ("language", None),
    ("language_square", None),
    ("language_interaction", None),
    ("crossed", Some(0.5)),
    ("crossed_square", Some(0.5)),
    ("crossed_interaction", Some(0.5)),
];

fn branch(arm: &str, gate: &QueryGeometryBlend) -> CausalLmResult<QueryGeometryBlend> {
    match arm {
        "language" | "crossed" => Ok(gate.clone()),
        "language_square" | "crossed_square" => gate.with_quadratic_residual(&[0.; 3], true),
        "language_interaction" | "crossed_interaction" => {
            gate.with_quadratic_residual(&[0.; 3], false)
        }
        _ => Err("unknown quadratic arm".into()),
    }
}

pub fn plan() -> CausalLmResult<Value> {
    let source = teaching::plan()?;
    let p = &source["plan"];
    let orders = p["orders"]
        .as_array()
        .ok_or("missing matched orders")?
        .len();
    let train = rows(1, 0..2).len() * orders;
    let test = rows(adapter::study().distance, 2..PRESSURE_Q.len()).len() * orders;
    let teachers = ARMS.iter().filter(|(_, mix)| mix.is_some()).count();
    Ok(json!({"plan":{
        "schema":"st.query_quadratic_selector.v1","source_plan":p["source_plan"],
        "initial":"radial with zero signed key and optional zero quadratic column",
        "orders":p["orders"], "arms":ARMS,"batch":N,"pair_mix":PAIR,"step":STEP,
        "features":{"additive":["radius","tilt"],"square":["radius","tilt","radius^2"],
                    "interaction":["radius","tilt","radius*tilt"]},
        "updates":train*ARMS.len()/N, "predictions":test*ARMS.len()*2,
        "language_training_rows":train*(ARMS.len()-teachers),
        "individual_teacher_rows":train*teachers*SINGLES.len(),
        "primary":"selected crossed_interaction strictly beats both crossed and crossed_square on both_pair in every order",
        "mechanism":"at pressure 3 the mean inner minus outer tangent-axis selector gap is negative at training Q=0.7 and positive at training Q=1.3"
    }}))
}

pub fn run(reader: impl Read) -> CausalLmResult<Value> {
    teaching::compare_arms(reader, plan()?, &ARMS, branch)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn common_experts_common_orders_and_equal_size_nonlinear_branches() -> CausalLmResult<()> {
        let baseline = teaching::plan()?;
        let p = plan()?;
        assert!(p.get("trials").is_none());
        for key in ["source_plan", "orders", "batch", "pair_mix", "step"] {
            assert_eq!(p["plan"][key], baseline["plan"][key]);
        }
        assert_eq!(p["plan"]["updates"], 864);
        assert_eq!(p["plan"]["predictions"], 41472);
        assert_eq!(p["plan"]["individual_teacher_rows"], 20736);
        assert_eq!(p["plan"]["language_training_rows"], 6912);
        let (m, _, _) = fixture::pressure_decoder()?;
        let [a, b, c] = bind(&m, None)?;
        let signed = a
            .blend(&b, &c, vec![0.1, 0., 0., -0.1, 0., 0.])?
            .with_key_residual(&[0.; 3], false)?;
        for (arm, _) in ARMS {
            let g = branch(arm, &signed)?;
            if arm.contains('_') {
                assert_eq!(g.parameters().len(), 12);
                assert_eq!(
                    g.without_quadratic_residual()?.checkpoint()?,
                    signed.checkpoint()?
                );
            } else {
                assert_eq!(g.checkpoint()?, signed.checkpoint()?);
            }
        }
        assert!(branch("other", &signed).is_err());
        Ok(())
    }
}
