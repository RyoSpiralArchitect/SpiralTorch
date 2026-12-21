// SPDX-License-Identifier: AGPL-3.0-or-later
//! Separate the teacher's risk scale from feature scaling and interaction.
use super::*;
use std::io::Read;
use teaching::Direction;

const OFFSET: f64 = 1. / 256.;
const ARMS: [(&str, Option<f64>); 6] = [
    ("crossed_interaction", Some(0.5)),
    ("crossed_rms", Some(0.5)),
    ("log_interaction", Some(0.5)),
    ("log_rms", Some(0.5)),
    ("log_additive_rms", Some(0.5)),
    ("log_square_rms", Some(0.5)),
];

fn rule(arm: &str) -> CausalLmResult<(Direction, Option<f64>)> {
    match arm {
        "crossed_interaction" => Ok((Direction::Plain, None)),
        "crossed_rms" => Ok((Direction::Diagonal, None)),
        "log_interaction" => Ok((Direction::Plain, Some(OFFSET))),
        "log_rms" | "log_additive_rms" | "log_square_rms" => {
            Ok((Direction::Diagonal, Some(OFFSET)))
        }
        _ => Err("unknown relative risk arm".into()),
    }
}

fn branch(arm: &str, gate: &QueryGeometryBlend) -> CausalLmResult<QueryGeometryBlend> {
    match arm {
        "log_additive_rms" => Ok(gate.clone()),
        "log_square_rms" => gate.with_quadratic_residual(&[0.; 3], true),
        "crossed_interaction" | "crossed_rms" | "log_interaction" | "log_rms" => {
            gate.with_quadratic_residual(&[0.; 3], false)
        }
        _ => Err("unknown relative risk arm".into()),
    }
}

pub fn plan() -> CausalLmResult<Value> {
    let source = quadratic::plan()?;
    let p = &source["plan"];
    let orders = p["orders"]
        .as_array()
        .ok_or("missing matched orders")?
        .len();
    let train = rows(1, 0..2).len() * orders * ARMS.len();
    let test = rows(adapter::study().distance, 2..PRESSURE_Q.len()).len() * orders * ARMS.len();
    Ok(json!({"plan":{
        "schema":"st.query_expert_log_risk.v1", "source_plan":p["source_plan"],
        "initial":p["initial"],"orders":p["orders"], "arms":ARMS,
        "batch":N,"pair_mix":PAIR,"step":STEP,"features":p["features"],
        "offset":OFFSET,"damping":RMS_DAMPING,
        "targets":"log_* uses log((R_j+offset)/(R_i+offset)); crossed_* uses R_j-R_i",
        "directions":"*_rms uses diagonal RMS, otherwise plain",
        "basis":"interaction except log_additive_rms and log_square_rms",
        "updates":train/N,"predictions":test*2,
        "language_training_rows":0,"individual_teacher_rows":train*SINGLES.len(),
        "primary":"selected log_rms strictly beats selected crossed_rms on both_pair in every order without any lost pairs",
        "interaction":"selected log_rms strictly beats both log_additive_rms and log_square_rms in every order",
        "mechanism":p["mechanism"]
    }}))
}

pub fn run(reader: impl Read) -> CausalLmResult<Value> {
    teaching::compare_targets(reader, plan()?, &ARMS, branch, rule)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exact_crossed_controls_and_one_change_at_a_time() -> CausalLmResult<()> {
        let baseline = gram::plan()?;
        let p = plan()?;
        assert!(p.get("trials").is_none());
        for key in [
            "source_plan",
            "orders",
            "batch",
            "pair_mix",
            "step",
            "damping",
            "updates",
            "predictions",
            "mechanism",
        ] {
            assert_eq!(p["plan"][key], baseline["plan"][key]);
        }
        assert_eq!(p["plan"]["individual_teacher_rows"], 41472);
        assert_eq!(p["plan"]["language_training_rows"], 0);
        let (m, _, _) = fixture::pressure_decoder()?;
        let [a, b, c] = bind(&m, None)?;
        let signed = a
            .blend(&b, &c, vec![0.; 6])?
            .with_key_residual(&[0.; 3], false)?;
        let modes = [
            "radial_key_interaction",
            "radial_key_interaction",
            "radial_key_interaction",
            "radial_key_interaction",
            "radial_key_tilt",
            "radial_key_radius_squared",
        ];
        for (i, (arm, mix)) in ARMS.into_iter().enumerate() {
            assert_eq!(mix, Some(0.5));
            let (direction, offset) = rule(arm)?;
            assert_eq!(offset, (i >= 2).then_some(OFFSET));
            assert_eq!(direction == Direction::Plain, i == 0 || i == 2);
            let start = branch(arm, &signed)?;
            assert_eq!(start.feature_kind(), modes[i]);
            if i != 4 {
                assert_eq!(
                    start.without_quadratic_residual()?.checkpoint()?,
                    signed.checkpoint()?
                );
            }
        }
        assert!(rule("other").is_err());
        assert!(branch("other", &signed).is_err());
        Ok(())
    }
}
